use crate::{gst_pbutils, Error};
use cosmic::iced::widget::image as img;
use gstreamer as gst;
use gstreamer_app as gst_app;
use gstreamer_app::prelude::*;
use gstreamer_video as gst_video;
use gstreamer_video::prelude::*;
use std::num::NonZeroU8;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Position in the media.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Position {
    /// Position based on time.
    ///
    /// Not the most accurate format for videos.
    Time(Duration),
    /// Position based on nth frame.
    Frame(u64),
}

impl From<Position> for gst::GenericFormattedValue {
    fn from(pos: Position) -> Self {
        match pos {
            Position::Time(t) => gst::ClockTime::from_nseconds(t.as_nanos() as _).into(),
            Position::Frame(f) => gst::format::Default::from_u64(f).into(),
        }
    }
}

impl From<Duration> for Position {
    fn from(t: Duration) -> Self {
        Position::Time(t)
    }
}

impl From<u64> for Position {
    fn from(f: u64) -> Self {
        Position::Frame(f)
    }
}

fn is_valid_framerate(framerate: f64) -> bool {
    framerate.is_finite() && framerate >= 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A short video without a file. `None` if the plugins for it are not installed.
    fn test_video(source: &str) -> Option<Video> {
        gst::init().unwrap();
        gst::ElementFactory::find("videotestsrc")?;
        let pipeline = gst::parse::launch(&format!(
            "{source} ! appsink name=sink drop=true max-buffers=2 caps=video/x-raw,format=NV12"
        ))
        .unwrap()
        .downcast::<gst::Pipeline>()
        .unwrap();
        let sink = pipeline.by_name("sink").unwrap().downcast().unwrap();
        Some(Video::from_gst_pipeline(pipeline, sink, None).unwrap())
    }

    const SHORT: &str =
        "videotestsrc num-buffers=5 ! video/x-raw,width=64,height=64,framerate=50/1";

    #[test]
    fn the_end_is_noticed_without_a_window() {
        let Some(mut video) = test_video(SHORT) else {
            return;
        };
        video.take_bus();
        let end = |video: &Video| {
            video
                .bus()
                .timed_pop_filtered(gst::ClockTime::from_seconds(5), &[gst::MessageType::Eos])
                .expect("no end of the stream")
        };
        let msg = end(&video);
        assert!(matches!(
            video.handle_message(&msg),
            Some(BusEvent::EndOfStream)
        ));
        assert!(video.eos());
        // Playing on starts from the beginning, also without a window
        video.set_paused(false);
        assert!(!video.eos());
        video.set_looping(true);
        let msg = end(&video);
        assert!(video.handle_message(&msg).is_some());
        assert!(!video.eos());
    }

    #[test]
    fn frames_of_a_paused_video_are_reported() {
        let Some(mut video) = test_video(SHORT) else {
            return;
        };
        video.take_bus();
        video.set_paused(true);
        video.seek(Duration::from_millis(40), true).unwrap();
        let bus = video.bus();
        let mut events = std::iter::from_fn(|| {
            bus.timed_pop_filtered(gst::ClockTime::from_seconds(5), BUS_MESSAGES)
        });
        assert!(events.any(|x| matches!(video.handle_message(&x), Some(BusEvent::Frame))));
        assert!(video.read().frame.lock().unwrap().planes().is_some());
    }

    #[test]
    fn a_video_that_nobody_draws_is_hidden() {
        let source = "videotestsrc ! video/x-raw,width=64,height=64,framerate=20/1";
        let Some(mut video) = test_video(source) else {
            return;
        };
        video.take_bus();
        let bus = video.bus();
        let next = |seconds| {
            bus.timed_pop_filtered(
                gst::ClockTime::from_seconds(seconds),
                &[gst::MessageType::Application],
            )
        };
        video.read().drawn();
        assert!(next(2).is_none(), "still visible");
        let msg = next(5).expect("not noticed");
        assert!(matches!(video.handle_message(&msg), Some(BusEvent::Hidden)));
        assert!(next(1).is_none(), "told twice");
    }

    #[test]
    fn a_jump_is_no_pause() {
        let Some(mut video) = test_video(SHORT) else {
            return;
        };
        video.seek(Duration::ZERO, true).unwrap();
        // The pipeline is paused until the first frame after the jump
        assert!(!video.paused());
        video.set_paused(true);
        assert!(video.paused());
    }

    #[test]
    fn closing_does_not_wait_for_a_frame() {
        let Some(mut video) = test_video("videotestsrc ! video/x-raw,framerate=1/1") else {
            return;
        };
        video.set_paused(true);
        std::thread::sleep(FRAME_WAIT * 3);
        let start = Instant::now();
        drop(video);
        assert!(start.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn caps_of_dmabufs_are_understood() {
        gst::init().unwrap();
        let caps: gst::Caps = "video/x-raw(memory:DMABuf),format=DMA_DRM,drm-format=NV12,width=1920,height=1080,framerate=24/1"
            .parse()
            .unwrap();
        let info = frame_info(&caps).unwrap();
        assert_eq!(info.format(), gst_video::VideoFormat::Nv12);
        assert_eq!((info.width(), info.height()), (1920, 1080));
    }

    #[test]
    fn a_quarter_turn_swaps_the_sides() {
        assert_eq!(Turn::Right.size((1920, 1080)), (1080, 1920));
        assert_eq!(Turn::Left.size((1920, 1080)), (1080, 1920));
        assert_eq!(Turn::Half.size((1920, 1080)), (1920, 1080));
        assert_eq!(Turn::None.size((1920, 1080)), (1920, 1080));
    }

    #[test]
    fn variable_framerate_is_valid() {
        assert!(is_valid_framerate(0.0));
    }

    #[test]
    fn invalid_framerates_are_rejected() {
        assert!(!is_valid_framerate(f64::NAN));
        assert!(!is_valid_framerate(f64::INFINITY));
        assert!(!is_valid_framerate(-1.0));
    }
}

/// Caps of dmabufs name their format in another way. Only buffers with plain lines are asked for.
pub(crate) fn frame_info(caps: &gst::CapsRef) -> Option<gst_video::VideoInfo> {
    match gst_video::VideoInfo::from_caps(caps) {
        Ok(info) if info.format() != gst_video::VideoFormat::DmaDrm => return Some(info),
        _ => {}
    }
    gst_video::VideoInfoDmaDrm::from_caps(caps)
        .ok()?
        .to_video_info()
        .ok()
}

#[derive(Debug)]
pub(crate) struct Frame(pub(crate) gst::Sample);

impl Frame {
    pub fn new() -> Self {
        Self(gst::Sample::builder().build())
    }
    pub fn store(&mut self, sample: gst::Sample) -> Option<()> {
        if sample.buffer().is_some() {
            self.0 = sample;
            Some(())
        } else {
            None
        }
    }
    /// Map the frame with the strides that its buffer really has. Decoders in hardware align them.
    pub fn planes(&self) -> Option<gst_video::VideoFrameRef<&gst::BufferRef>> {
        let info = frame_info(self.0.caps()?)?;
        gst_video::VideoFrameRef::from_buffer_ref_readable(self.0.buffer()?, &info).ok()
    }
}

/// Place for an overlay that may only be known later, when there is a window
#[cfg(feature = "wayland")]
pub type OverlaySlot = Arc<Mutex<Option<Arc<crate::overlay::Overlay>>>>;

#[derive(Debug)]
pub(crate) struct Internal {
    pub(crate) id: u64,

    pub(crate) bus: gst::Bus,
    /// The application reads the bus, so the widget must not
    pub(crate) bus_taken: Arc<AtomicBool>,
    /// Whether it should play. The pipeline takes a moment to follow.
    pub(crate) wants_play: bool,
    pub(crate) source: gst::Pipeline,
    pub(crate) alive: Arc<AtomicBool>,
    pub(crate) worker: Option<std::thread::JoinHandle<()>>,
    pub(crate) ticks: mpsc::Sender<Tick>,

    pub(crate) has_video: bool,
    pub(crate) width: i32,
    pub(crate) height: i32,
    /// Done by the overlay. The size is that after the turn.
    pub(crate) turn: Turn,
    pub(crate) framerate: f64,
    pub(crate) duration: Duration,
    pub(crate) speed: f64,
    pub(crate) sync_av: bool,

    pub(crate) frame: Arc<Mutex<Frame>>,
    pub(crate) upload_frame: Arc<AtomicBool>,
    pub(crate) redrawing: Arc<AtomicBool>,
    pub(crate) last_report: Option<Instant>,
    pub(crate) last_frame_time: Arc<Mutex<Instant>>,
    /// When the window with the video was drawn, or playing began
    pub(crate) last_redraw: Arc<Mutex<Instant>>,
    pub(crate) looping: bool,
    pub(crate) is_eos: bool,
    pub(crate) sync_av_avg: u64,
    pub(crate) sync_av_counter: u64,

    pub(crate) subtitle_text: Arc<Mutex<Option<String>>>,
    pub(crate) upload_text: Arc<AtomicBool>,

    #[cfg(feature = "wayland")]
    pub(crate) overlay: OverlaySlot,
    /// Whether the widget has given the overlay its place. Until then no frame goes there.
    #[cfg(feature = "wayland")]
    pub(crate) placed: Arc<AtomicBool>,
    /// Whether the window was told that the overlay is in use
    pub(crate) overlay_reported: bool,

    #[cfg(not(feature = "wgpu"))]
    pub(crate) handle_opt: Option<img::Handle>,
}

impl Internal {
    pub(crate) fn seek(&self, position: impl Into<Position>, accurate: bool) -> Result<(), Error> {
        let position = position.into();

        // gstreamer complains if the start & end value types aren't the same
        match &position {
            Position::Time(_) => self.source.seek(
                self.speed,
                gst::SeekFlags::FLUSH
                    | if accurate {
                        gst::SeekFlags::ACCURATE
                    } else {
                        gst::SeekFlags::empty()
                    },
                gst::SeekType::Set,
                gst::GenericFormattedValue::from(position),
                gst::SeekType::Set,
                gst::ClockTime::NONE,
            )?,
            Position::Frame(_) => self.source.seek(
                self.speed,
                gst::SeekFlags::FLUSH
                    | if accurate {
                        gst::SeekFlags::ACCURATE
                    } else {
                        gst::SeekFlags::empty()
                    },
                gst::SeekType::Set,
                gst::GenericFormattedValue::from(position),
                gst::SeekType::Set,
                gst::format::Default::NONE,
            )?,
        };

        Ok(())
    }

    /// Seek to the key frame that is nearest to a position. Nothing before it has to be decoded.
    pub(crate) fn seek_near(&self, position: Duration) -> Result<(), Error> {
        self.source.seek(
            self.speed,
            gst::SeekFlags::FLUSH | gst::SeekFlags::KEY_UNIT | gst::SeekFlags::SNAP_NEAREST,
            gst::SeekType::Set,
            gst::ClockTime::from_nseconds(position.as_nanos() as _),
            gst::SeekType::Set,
            gst::ClockTime::NONE,
        )?;
        Ok(())
    }

    pub(crate) fn set_speed(&mut self, speed: f64) -> Result<(), Error> {
        let Some(position) = self.source.query_position::<gst::ClockTime>() else {
            return Err(Error::Caps);
        };
        if speed > 0.0 {
            self.source.seek(
                speed,
                gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE,
                gst::SeekType::Set,
                position,
                gst::SeekType::End,
                gst::ClockTime::from_seconds(0),
            )?;
        } else {
            self.source.seek(
                speed,
                gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE,
                gst::SeekType::Set,
                gst::ClockTime::from_seconds(0),
                gst::SeekType::Set,
                position,
            )?;
        }
        self.speed = speed;
        Ok(())
    }

    pub(crate) fn restart_stream(&mut self) -> Result<(), Error> {
        self.is_eos = false;
        self.set_paused(false);
        self.seek(0, false)?;
        Ok(())
    }

    pub(crate) fn set_paused(&mut self, paused: bool) {
        self.wants_play = !paused;
        if !paused {
            self.drawn();
        }
        self.source
            .set_state(if paused {
                gst::State::Paused
            } else {
                gst::State::Playing
            })
            .unwrap(/* state was changed in ctor; state errors caught there */);

        // Playing on after the end means from the beginning
        if self.is_eos && !paused {
            self.restart_or_log();
        }
    }

    /// The window is drawn now, so it is visible
    pub(crate) fn drawn(&self) {
        if let Ok(mut time) = self.last_redraw.lock() {
            *time = Instant::now();
        }
    }

    fn restart_or_log(&mut self) {
        if let Err(err) = self.restart_stream() {
            log::error!("cannot restart stream (can't seek): {err:#?}");
        }
    }

    /// Take note of a message from the bus: restart or stop at the end, and keep the duration.
    pub(crate) fn handle_message(&mut self, msg: &gst::MessageRef) -> Option<BusEvent> {
        match msg.view() {
            gst::MessageView::Application(x) => match x.structure()?.name().as_str() {
                FRAME => Some(BusEvent::Frame),
                HIDDEN => Some(BusEvent::Hidden),
                _ => None,
            },
            gst::MessageView::DurationChanged(_) => {
                self.duration = Duration::from_nanos(
                    self.source
                        .query_duration::<gst::ClockTime>()
                        .map(|duration| duration.nseconds())
                        .unwrap_or(0),
                );
                Some(BusEvent::DurationChanged(self.duration))
            }
            gst::MessageView::Error(err) => {
                log::error!("bus returned an error: {err}");
                Some(BusEvent::Error(err.error()))
            }
            gst::MessageView::Element(element) => gst_pbutils::MissingPluginMessage::is(element)
                .then(|| BusEvent::MissingPlugin(msg.to_owned())),
            gst::MessageView::Eos(_) => {
                if self.looping {
                    self.restart_or_log();
                } else {
                    self.is_eos = true;
                    self.set_paused(true);
                }
                Some(BusEvent::EndOfStream)
            }
            gst::MessageView::Tag(tag) => Some(BusEvent::Tags(tag.tags())),
            gst::MessageView::Warning(warn) => {
                log::warn!("bus returned a warning: {warn}");
                Some(BusEvent::Warning(warn.error()))
            }
            _ => None,
        }
    }

    #[cfg(feature = "wayland")]
    pub(crate) fn overlay(&self) -> Option<Arc<crate::overlay::Overlay>> {
        self.overlay.lock().ok()?.clone()
    }

    /// Whether the frames are shown below the window now
    pub(crate) fn overlaid(&self) -> bool {
        #[cfg(feature = "wayland")]
        return self.overlay().is_some_and(|x| x.shown());
        #[cfg(not(feature = "wayland"))]
        false
    }

    pub(crate) fn paused(&self) -> bool {
        self.source.state(gst::ClockTime::ZERO).1 == gst::State::Paused
    }

    /// Syncs audio with video when there is (inevitably) latency presenting the frame.
    pub(crate) fn set_av_offset(&mut self, offset: Duration) {
        if self.sync_av {
            self.sync_av_counter += 1;
            self.sync_av_avg = self.sync_av_avg * (self.sync_av_counter - 1) / self.sync_av_counter
                + offset.as_nanos() as u64 / self.sync_av_counter;
            if self.sync_av_counter % 128 == 0 {
                self.source
                    .set_property("av-offset", -(self.sync_av_avg as i64));
            }
        }
    }
}

/// What the thread that takes the frames waits for
#[derive(Debug)]
pub(crate) enum Tick {
    /// The first frame after a start or a jump, which also comes while the video is paused
    Preroll,
    Sample,
    End,
    Stop,
}

/// While frames come, buffers that the compositor gave back are looked for at least this often
const FRAME_WAIT: Duration = Duration::from_millis(100);

/// Name of the message on the bus that stands for [`BusEvent::Frame`]
const FRAME: &str = "iced-video-frame";
/// Name of the message on the bus that stands for [`BusEvent::Hidden`]
const HIDDEN: &str = "iced-video-hidden";
/// A window that is visible and shows a video is drawn at least about once a second.
const HIDDEN_AFTER: Duration = Duration::from_secs(3);

/// Longest time to wait for the frame of a thumbnail
const THUMBNAIL_WAIT: Duration = Duration::from_secs(5);

/// Longest time that a turned video waits for the overlay
#[cfg(feature = "wayland")]
const OVERLAY_WAIT: Duration = Duration::from_secs(1);

fn post(bus: &gst::Bus, name: &str) {
    let _ = bus.post(gst::message::Application::new(gst::Structure::new_empty(
        name,
    )));
}

/// What the pipeline reports, see [`Video::handle_message`].
#[derive(Debug, Clone)]
pub enum BusEvent {
    DurationChanged(Duration),
    /// A looping video starts again by itself, any other one is paused now.
    EndOfStream,
    Error(glib::Error),
    /// A frame came while the video is paused, for example after a jump. The window has to be drawn again.
    Frame,
    /// The video plays, but its window was not drawn for some seconds. Comes once for each such time.
    Hidden,
    MissingPlugin(gst::Message),
    Tags(gst::TagList),
    Warning(glib::Error),
}

/// The messages that [`Video::handle_message`] knows
pub const BUS_MESSAGES: &[gst::MessageType] = &[
    gst::MessageType::Application,
    gst::MessageType::DurationChanged,
    gst::MessageType::Error,
    gst::MessageType::Element,
    gst::MessageType::Eos,
    gst::MessageType::Tag,
    gst::MessageType::Warning,
];

/// A multimedia video loaded from a URI (e.g., a local file path or HTTP stream).
#[derive(Debug)]
pub struct Video(pub(crate) RwLock<Internal>);

/// How the frames have to be turned to stand upright. Phones store them as the sensor sees them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Turn {
    #[default]
    None,
    /// Clockwise by a quarter
    Right,
    Half,
    /// Counterclockwise by a quarter
    Left,
}

impl Turn {
    /// Mirrored pictures are not supported.
    #[cfg(feature = "wayland")]
    fn from_tag(orientation: &str) -> Option<Self> {
        match orientation {
            "rotate-0" => Some(Self::None),
            "rotate-90" => Some(Self::Right),
            "rotate-180" => Some(Self::Half),
            "rotate-270" => Some(Self::Left),
            _ => None,
        }
    }

    /// The size after the turn
    pub(crate) fn size<T>(self, (width, height): (T, T)) -> (T, T) {
        match self {
            Self::None | Self::Half => (width, height),
            Self::Right | Self::Left => (height, width),
        }
    }

    /// How the compositor has to turn the frames, if it can do that. Only the overlay turns them, so everything that
    /// would lead to copies rules it out.
    #[cfg(feature = "wayland")]
    fn for_overlay(
        pipeline: &gst::Pipeline,
        caps: Option<&gst::CapsRef>,
        overlay: &OverlaySlot,
    ) -> Self {
        let turn = pipeline
            .emit_by_name::<Option<gst::TagList>>("get-video-tags", &[&0i32])
            .and_then(|x| Self::from_tag(x.get::<gst::tags::ImageOrientation>()?.get()))
            .unwrap_or_default();
        let Some(caps) = caps.filter(|_| turn != Self::None) else {
            return Self::None;
        };
        let shared = caps
            .features(0)
            .is_some_and(|x| x.contains("memory:DMABuf"));
        let colors = frame_info(caps).is_some_and(|x| crate::overlay::wrong_colors(&x).is_none());
        // Subtitles are laid out for the frames as they are stored
        let subtitles = pipeline.property::<i32>("n-text") > 0;
        if !shared || !colors || subtitles {
            return Self::None;
        }
        // The first file of a program is open sooner than the window
        let start = Instant::now();
        loop {
            match overlay.lock().ok().and_then(|x| x.clone()) {
                Some(overlay) if overlay.usable() => return turn,
                Some(_) => return Self::None,
                None if start.elapsed() > OVERLAY_WAIT => return Self::None,
                None => std::thread::sleep(Duration::from_millis(10)),
            }
        }
    }
}

/// How a [`Video`] is made
#[derive(Debug, Clone, Default)]
pub struct VideoOptions {
    /// Let the compositor turn a video with a tag for its orientation, if the overlay can show it. Needs a `playbin`.
    /// If [`Video::turned`] is `false` afterwards, the pipeline has to turn the frames.
    #[cfg(feature = "wayland")]
    pub turn: bool,
    /// Where the frames find the overlay. If one is there when the window is drawn, it gets the first frame, too.
    ///
    /// All videos of a window can share the slot, but only one of them may play at a time.
    #[cfg(feature = "wayland")]
    pub overlay: OverlaySlot,
}

impl Internal {
    /// Take the video off the screen, and stop the thread that shows it
    fn stop_frames(&mut self) {
        self.alive.store(false, Ordering::SeqCst);
        let _ = self.ticks.send(Tick::Stop);
        // The decoder needs its frames back before it stops
        if let Some(worker) = self.worker.take() {
            worker.join().expect("failed to stop video thread");
        }
        #[cfg(feature = "wayland")]
        {
            if let Ok(mut frame) = self.frame.lock() {
                *frame = Frame::new();
            }
            if let Some(overlay) = self.overlay() {
                overlay.hide();
            }
            self.overlay = OverlaySlot::default();
        }
    }
}

impl Drop for Video {
    fn drop(&mut self) {
        let inner = self.0.get_mut().expect("failed to lock");
        inner.stop_frames();

        if let Err(err) = inner.source.set_state(gst::State::Null) {
            log::error!("failed to stop the video: {err}");
        }
    }
}

impl Video {
    /// Create a new video player from a given video which loads from `uri`.
    /// Note that live sources will report the duration to be zero.
    pub fn new(uri: &url::Url) -> Result<Self, Error> {
        gst::init()?;

        let pipeline = format!(
            "playbin uri=\"{}\" text-sink=\"appsink name=iced_text sync=true caps=text/x-raw\" video-sink=\"videoscale ! videoconvert ! appsink name=iced_video drop=true caps=video/x-raw,format=NV12,pixel-aspect-ratio=1/1\"",
            uri.as_str()
        );
        let pipeline = gst::parse::launch(pipeline.as_ref())?
            .downcast::<gst::Pipeline>()
            .map_err(|_| Error::Cast)?;

        let video_sink: gst::Element = pipeline.property("video-sink");
        let pad = video_sink.pads().first().cloned().unwrap();
        let pad = pad.dynamic_cast::<gst::GhostPad>().unwrap();
        let bin = pad
            .parent_element()
            .unwrap()
            .downcast::<gst::Bin>()
            .unwrap();
        let video_sink = bin.by_name("iced_video").unwrap();
        let video_sink = video_sink.downcast::<gst_app::AppSink>().unwrap();

        let text_sink: gst::Element = pipeline.property("text-sink");
        let text_sink = text_sink.downcast::<gst_app::AppSink>().unwrap();

        Self::from_gst_pipeline(pipeline, video_sink, Some(text_sink))
    }

    /// Creates a new video based on an existing GStreamer pipeline and appsink.
    /// Expects an `appsink` plugin with `caps=video/x-raw,format=NV12`.
    ///
    /// An optional `text_sink` can be provided, which enables subtitle messages
    /// to be emitted.
    ///
    /// **Note:** Many functions of [`Video`] assume a `playbin` pipeline.
    /// Non-`playbin` pipelines given here may not have full functionality.
    pub fn from_gst_pipeline(
        pipeline: gst::Pipeline,
        video_sink: gst_app::AppSink,
        text_sink: Option<gst_app::AppSink>,
    ) -> Result<Self, Error> {
        Self::with_options(pipeline, video_sink, text_sink, VideoOptions::default())
    }

    /// Like [`Video::from_gst_pipeline`], with a choice how frames are shown.
    #[cfg_attr(not(feature = "wayland"), allow(unused_variables))]
    pub fn with_options(
        pipeline: gst::Pipeline,
        video_sink: gst_app::AppSink,
        text_sink: Option<gst_app::AppSink>,
        options: VideoOptions,
    ) -> Result<Self, Error> {
        gst::init()?;
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::SeqCst);

        let pad = video_sink.pads().first().cloned().unwrap();

        let (ticks, receiver) = mpsc::channel();
        let (preroll, sample, end) = (ticks.clone(), ticks.clone(), ticks.clone());
        // Without this promise a decoder in hardware has to copy each frame to get rid of its strides.
        video_sink.set_callbacks(
            gst_app::AppSinkCallbacks::builder()
                .propose_allocation(|_, query| {
                    query.add_allocation_meta::<gst_video::VideoMeta>(None);
                    // Subtitles are only left out of the frames if the caps allow it
                    query.add_allocation_meta::<gst_video::VideoOverlayCompositionMeta>(None);
                    // Frames stay in use while they are on the screen. The decoder should have more of them.
                    let size = query
                        .get()
                        .0
                        .and_then(frame_info)
                        .map_or(0, |x| x.size() as u32);
                    query.add_allocation_pool(None::<&gst::BufferPool>, size, 4, 0);
                    true
                })
                .new_preroll(move |_| {
                    let _ = preroll.send(Tick::Preroll);
                    Ok(gst::FlowSuccess::Ok)
                })
                .new_sample(move |_| {
                    let _ = sample.send(Tick::Sample);
                    Ok(gst::FlowSuccess::Ok)
                })
                .eos(move |_| {
                    let _ = end.send(Tick::End);
                })
                .build(),
        );

        pipeline.set_state(gst::State::Playing)?;

        // wait for up to 5 seconds until the decoder gets the source capabilities
        pipeline.state(gst::ClockTime::from_seconds(5)).0?;

        // extract resolution and framerate
        // TODO(jazzfool): maybe we want to extract some other information too?
        let (width, height, framerate, has_video) = if let Some(caps) = pad.current_caps() {
            let s = caps.structure(0).ok_or(Error::Caps)?;
            let width = s.get::<i32>("width").map_err(|_| Error::Caps)?;
            let height = s.get::<i32>("height").map_err(|_| Error::Caps)?;
            // resolution should be mod4
            let width = ((width + 4 - 1) / 4) * 4;
            let framerate = s
                .get::<gst::Fraction>("framerate")
                .map_err(|_| Error::Caps)?;
            let framerate = framerate.numer() as f64 / framerate.denom() as f64;
            (width, height, framerate, true)
        } else {
            log::warn!("Video caps not found, falling back to audio only");
            (0, 0, 4.0, false)
        };

        #[cfg(feature = "wayland")]
        let turn = if options.turn && has_video {
            Turn::for_overlay(&pipeline, pad.current_caps().as_deref(), &options.overlay)
        } else {
            Turn::None
        };
        #[cfg(not(feature = "wayland"))]
        let turn = Turn::None;
        let (width, height) = turn.size((width, height));

        // GStreamer uses 0/1 to represent variable or unknown framerates.
        if !is_valid_framerate(framerate) {
            return Err(Error::Framerate(framerate));
        }

        let duration = Duration::from_nanos(
            pipeline
                .query_duration::<gst::ClockTime>()
                .map(|duration| duration.nseconds())
                .unwrap_or(0),
        );

        let sync_av = pipeline.has_property("av-offset");

        // NV12 = 12bpp
        let frame = Arc::new(Mutex::new(Frame::new()));
        let upload_frame = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));
        let last_frame_time = Arc::new(Mutex::new(Instant::now()));

        let frame_ref = Arc::clone(&frame);
        let upload_frame_ref = Arc::clone(&upload_frame);
        let alive_ref = Arc::clone(&alive);
        let last_frame_time_ref = Arc::clone(&last_frame_time);

        let subtitle_text = Arc::new(Mutex::new(None));
        let upload_text = Arc::new(AtomicBool::new(false));
        let subtitle_text_ref = Arc::clone(&subtitle_text);
        let upload_text_ref = Arc::clone(&upload_text);

        let pipeline_ref = pipeline.clone();
        #[cfg(feature = "wayland")]
        let overlay = options.overlay;
        #[cfg(feature = "wayland")]
        let overlay_ref = Arc::clone(&overlay);
        #[cfg(feature = "wayland")]
        let placed = Arc::new(AtomicBool::new(false));
        #[cfg(feature = "wayland")]
        let placed_ref = Arc::clone(&placed);

        let bus_taken = Arc::new(AtomicBool::new(false));
        let bus_taken_ref = Arc::clone(&bus_taken);
        let bus = pipeline.bus().ok_or(Error::Bus)?;

        let last_redraw = Arc::new(Mutex::new(Instant::now()));
        let last_redraw_ref = Arc::clone(&last_redraw);

        let work = move || {
            let playing = || pipeline_ref.state(gst::ClockTime::ZERO).1 == gst::State::Playing;
            let mut clear_subtitles_at = None;
            let mut logged = false;
            let mut ended = false;
            // Nothing came for a while, so the compositor has given back all it can
            let mut settled = false;
            let mut was_shown = false;
            let mut was_hidden = false;

            while alive_ref.load(Ordering::Acquire) {
                let tick = if settled && (ended || !playing()) {
                    receiver.recv().ok()
                } else {
                    receiver.recv_timeout(FRAME_WAIT).ok()
                };
                let sample = match tick {
                    Some(Tick::Preroll) => video_sink.try_pull_preroll(gst::ClockTime::ZERO),
                    Some(Tick::Sample) => video_sink.try_pull_sample(gst::ClockTime::ZERO),
                    Some(Tick::End) => {
                        ended = true;
                        continue;
                    }
                    Some(Tick::Stop) => break,
                    None => {
                        settled = true;
                        #[cfg(feature = "wayland")]
                        if let Some(overlay) = overlay_ref.lock().ok().and_then(|x| x.clone()) {
                            overlay.dispatch();
                        }
                        continue;
                    }
                };
                // The sink drops frames if they are not taken in time
                let Some(sample) = sample else {
                    continue;
                };
                ended = false;
                settled = false;

                match (|| -> Result<(), gst::FlowError> {
                    *last_frame_time_ref
                        .lock()
                        .map_err(|_| gst::FlowError::Error)? = Instant::now();

                    let buffer = sample.buffer().ok_or(gst::FlowError::Error)?;
                    if !logged {
                        logged = true;
                        let memory = (buffer.n_memory() > 0).then(|| buffer.peek_memory(0));
                        log::info!(
                            "frames come as {:?} in memory of the kind {:?}, with a video meta: {}",
                            sample.caps().map(ToString::to_string),
                            memory
                                .and_then(|x| x.allocator())
                                .map(|x| x.memory_type().to_string()),
                            buffer.meta::<gst_video::VideoMeta>().is_some()
                        );
                    }
                    let pts = buffer.pts().unwrap_or_default();
                    let shown = {
                        let mut frame_guard =
                            frame_ref.lock().map_err(|_| gst::FlowError::Error)?;
                        #[cfg(feature = "wayland")]
                        let overlay = overlay_ref.lock().ok().and_then(|x| x.clone());
                        #[cfg(feature = "wayland")]
                        let waits = overlay.is_some() && !placed_ref.load(Ordering::SeqCst);
                        #[cfg(not(feature = "wayland"))]
                        let waits = false;
                        #[cfg(feature = "wayland")]
                        let shown = !waits && overlay.is_some_and(|x| x.show(&sample, turn));
                        #[cfg(not(feature = "wayland"))]
                        let shown = false;
                        *frame_guard = if shown {
                            Frame::new()
                        } else if waits {
                            Frame(sample)
                        } else {
                            Frame(with_subtitles(sample))
                        };
                        shown
                    };

                    upload_frame_ref.swap(true, Ordering::SeqCst);

                    // A paused window is not drawn again by itself
                    if bus_taken_ref.load(Ordering::SeqCst) && (!shown || !was_shown) && !playing()
                    {
                        post(&bus, FRAME);
                    }
                    was_shown = shown;

                    let hidden = last_redraw_ref
                        .lock()
                        .is_ok_and(|x| x.elapsed() > HIDDEN_AFTER);
                    if hidden && !was_hidden && bus_taken_ref.load(Ordering::SeqCst) && playing() {
                        post(&bus, HIDDEN);
                    }
                    was_hidden = hidden;

                    if let Some(at) = clear_subtitles_at {
                        if pts >= at {
                            *subtitle_text_ref
                                .lock()
                                .map_err(|_| gst::FlowError::Error)? = None;
                            upload_text_ref.store(true, Ordering::SeqCst);
                            clear_subtitles_at = None;
                        }
                    }

                    let text = text_sink
                        .as_ref()
                        .and_then(|sink| sink.try_pull_sample(gst::ClockTime::from_seconds(0)));
                    if let Some(text) = text {
                        let text = text.buffer().ok_or(gst::FlowError::Error)?;
                        let pts = text.pts().unwrap_or_default();
                        let duration = text.duration().unwrap_or(gst::ClockTime::ZERO);
                        let map = text.map_readable().map_err(|_| gst::FlowError::Error)?;

                        let text = html_escape::decode_html_entities(
                            std::str::from_utf8(map.as_slice())
                                .map_err(|_| gst::FlowError::Error)?,
                        )
                        .to_string();
                        *subtitle_text_ref
                            .lock()
                            .map_err(|_| gst::FlowError::Error)? = Some(text);
                        upload_text_ref.store(true, Ordering::SeqCst);

                        clear_subtitles_at = Some(pts + duration);
                    }

                    Ok(())
                })() {
                    Ok(()) => {}
                    Err(err) => {
                        log::error!("error pulling frame: {err}");
                    }
                }
            }
        };
        // Without a video there is nothing to take from the sink
        let worker = has_video.then(|| std::thread::spawn(work));

        Ok(Video(RwLock::new(Internal {
            id,

            bus: pipeline.bus().unwrap(),
            bus_taken,
            wants_play: true,
            source: pipeline,
            alive,
            worker,
            ticks,

            has_video,
            width,
            height,
            turn,
            framerate,
            duration,
            speed: 1.0,
            sync_av,

            frame,
            upload_frame,
            redrawing: Arc::new(AtomicBool::new(false)),
            last_report: None,
            last_frame_time,
            last_redraw,
            looping: false,
            is_eos: false,
            sync_av_avg: 0,
            sync_av_counter: 0,

            subtitle_text,
            upload_text,

            #[cfg(feature = "wayland")]
            overlay,
            #[cfg(feature = "wayland")]
            placed,
            overlay_reported: false,

            #[cfg(not(feature = "wgpu"))]
            handle_opt: None,
        })))
    }

    pub(crate) fn read(&self) -> impl Deref<Target = Internal> + '_ {
        self.0.read().expect("lock")
    }

    pub(crate) fn write(&self) -> impl DerefMut<Target = Internal> + '_ {
        self.0.write().expect("lock")
    }

    pub(crate) fn get_mut(&mut self) -> impl DerefMut<Target = Internal> + '_ {
        self.0.get_mut().expect("lock")
    }

    /// Show the frames on an overlay below the window if the decoder and the compositor can do that.
    #[cfg(feature = "wayland")]
    pub fn set_overlay(&mut self, overlay: Option<Arc<crate::overlay::Overlay>>) {
        *self.get_mut().overlay.lock().expect("lock") = overlay;
    }

    /// Take the video off the screen for good. This is quick, while dropping the video waits for the decoder, which can be
    /// done in another thread then.
    pub fn stop_frames(&mut self) {
        self.get_mut().stop_frames();
    }

    /// Whether the compositor turns the frames. Then they cannot be drawn in the window.
    pub fn turned(&self) -> bool {
        self.read().turn != Turn::None
    }

    /// Whether the overlay should turn the frames, but cannot show them. The video has to be opened again without
    /// [`VideoOptions::turn`] then.
    pub fn turn_failed(&self) -> bool {
        #[cfg(feature = "wayland")]
        {
            let inner = self.read();
            return inner.turn != Turn::None
                && inner.placed.load(Ordering::SeqCst)
                && inner.overlay().is_some_and(|x| x.failed());
        }
        #[cfg(not(feature = "wayland"))]
        false
    }

    /// Whether the frames are shown below the window. The window has to be transparent there.
    pub fn overlaid(&self) -> bool {
        self.read().overlaid()
    }

    /// Why the frames are copied and drawn in the window, if they are
    pub fn copy_reason(&self) -> Option<String> {
        #[cfg(feature = "wayland")]
        return match self.read().overlay() {
            Some(overlay) => (!overlay.shown())
                .then(|| overlay.reason().unwrap_or_else(|| "no frame yet".into())),
            None => Some("there is no place below the window".into()),
        };
        #[cfg(not(feature = "wayland"))]
        Some("built without Wayland".into())
    }

    /// A number that no other video of this process has
    pub fn id(&self) -> u64 {
        self.read().id
    }

    /// Read the bus in the application instead of the widget, and pass each message to [`Video::handle_message`].
    ///
    /// The widget only reads it when its window is drawn, and the compositor does not let hidden windows draw. Then
    /// nobody would notice the end of the stream. The callbacks of the widget for messages of the bus stay silent.
    pub fn take_bus(&mut self) {
        let inner = self.get_mut();
        // The video may have been opened long before there was a window for it
        inner.drawn();
        inner.bus_taken.store(true, Ordering::SeqCst);
    }

    /// Get the bus of the pipeline, see [`Video::take_bus`].
    pub fn bus(&self) -> gst::Bus {
        self.read().bus.clone()
    }

    /// React to a message of the bus. Only needed after [`Video::take_bus`].
    pub fn handle_message(&mut self, msg: &gst::Message) -> Option<BusEvent> {
        self.get_mut().handle_message(msg)
    }

    pub fn has_video(&self) -> bool {
        self.read().has_video
    }

    /// Get the size/resolution of the video as `(width, height)`.
    pub fn size(&self) -> (i32, i32) {
        (self.read().width, self.read().height)
    }

    /// Get the framerate of the video as frames per second.
    ///
    /// Returns `0.0` when GStreamer reports a variable or unknown framerate.
    pub fn framerate(&self) -> f64 {
        self.read().framerate
    }

    /// Set the volume multiplier of the audio.
    /// `0.0` = 0% volume, `1.0` = 100% volume.
    ///
    /// This uses a linear scale, for example `0.5` is perceived as half as loud.
    pub fn set_volume(&mut self, volume: f64) {
        self.get_mut().source.set_property("volume", volume);
        self.set_muted(self.muted()); // for some reason gstreamer unmutes when changing volume?
    }

    /// Get the volume multiplier of the audio.
    pub fn volume(&self) -> f64 {
        self.read().source.property("volume")
    }

    /// Set if the audio is muted or not, without changing the volume.
    pub fn set_muted(&mut self, muted: bool) {
        self.get_mut().source.set_property("mute", muted);
    }

    /// Get if the audio is muted or not.
    pub fn muted(&self) -> bool {
        self.read().source.property("mute")
    }

    /// Get if the stream ended or not.
    pub fn eos(&self) -> bool {
        self.read().is_eos
    }

    /// Get if the media will loop or not.
    pub fn looping(&self) -> bool {
        self.read().looping
    }

    /// Set if the media will loop or not.
    pub fn set_looping(&mut self, looping: bool) {
        self.get_mut().looping = looping;
    }

    /// Set if the media is paused or not.
    pub fn set_paused(&mut self, paused: bool) {
        self.get_mut().set_paused(paused)
    }

    /// Get if the media is paused or not. This is what was asked for last. The pipeline needs a moment to follow, and is
    /// also paused for a short time after each jump.
    pub fn paused(&self) -> bool {
        !self.read().wants_play
    }

    /// Jumps to a specific position in the media.
    /// Passing `true` to the `accurate` parameter will result in more accurate seeking,
    /// however, it is also slower. For most seeks (e.g., scrubbing) this is not needed.
    pub fn seek(&mut self, position: impl Into<Position>, accurate: bool) -> Result<(), Error> {
        self.get_mut().seek(position, accurate)
    }

    /// Jumps to the key frame that is nearest to a position, which is much cheaper than [`Video::seek`].
    /// Key frames can be many seconds apart, so use it for previews only, like those while a slider moves.
    pub fn seek_near(&mut self, position: Duration) -> Result<(), Error> {
        self.get_mut().seek_near(position)
    }

    /// Set the playback speed of the media.
    /// The default speed is `1.0`.
    pub fn set_speed(&mut self, speed: f64) -> Result<(), Error> {
        self.get_mut().set_speed(speed)
    }

    /// Get the current playback speed.
    pub fn speed(&self) -> f64 {
        self.read().speed
    }

    /// Get the current playback position in time.
    pub fn position(&self) -> Duration {
        Duration::from_nanos(
            self.read()
                .source
                .query_position::<gst::ClockTime>()
                .map_or(0, |pos| pos.nseconds()),
        )
    }

    /// Get the media duration.
    pub fn duration(&self) -> Duration {
        self.read().duration
    }

    /// Restarts a stream; seeks to the first frame and unpauses, sets the `eos` flag to false.
    pub fn restart_stream(&mut self) -> Result<(), Error> {
        self.get_mut().restart_stream()
    }

    /// Set the subtitle URL to display.
    pub fn set_subtitle_url(&mut self, url: &url::Url) -> Result<(), Error> {
        let paused = self.paused();
        let mut inner = self.get_mut();
        inner.source.set_state(gst::State::Ready)?;
        inner.source.set_property("suburi", url.as_str());
        inner.set_paused(paused);
        Ok(())
    }

    /// Get the current subtitle URL.
    pub fn subtitle_url(&self) -> Option<url::Url> {
        url::Url::parse(&self.read().source.property::<String>("suburi")).ok()
    }

    /// Get the underlying GStreamer pipeline.
    pub fn pipeline(&self) -> gst::Pipeline {
        self.read().source.clone()
    }

    /// Generates a list of thumbnails based on a set of positions in the media, downscaled by a given factor.
    ///
    /// Positions in time take the nearest key frame. Fails if no frame comes for some seconds.
    ///
    /// Slow; only needs to be called once for each instance.
    /// It's best to call this at the very start of playback, otherwise the position may shift.
    pub fn thumbnails<I>(
        &mut self,
        positions: I,
        downscale: NonZeroU8,
    ) -> Result<Vec<img::Handle>, Error>
    where
        I: IntoIterator<Item = Position>,
    {
        let downscale = u8::from(downscale) as u32;

        let paused = self.paused();
        let muted = self.muted();
        let pos = self.position();

        self.set_paused(false);
        self.set_muted(true);

        let out = {
            let inner = self.read();
            let width = inner.width;
            let height = inner.height;
            positions
                .into_iter()
                .map(|pos| {
                    match pos {
                        Position::Time(time) => inner.seek_near(time)?,
                        Position::Frame(_) => inner.seek(pos, true)?,
                    }

                    inner.upload_frame.store(false, Ordering::SeqCst);

                    let start = Instant::now();
                    while !inner.upload_frame.load(Ordering::SeqCst)
                        && start.elapsed() < THUMBNAIL_WAIT
                    {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    let frame_guard = inner.frame.lock().map_err(|_| Error::Lock)?;
                    // Without a new frame an older one is still better than nothing
                    let frame = frame_guard.planes().ok_or(Error::Sync)?;

                    Ok(img::Handle::from_rgba(
                        inner.width as u32 / downscale,
                        inner.height as u32 / downscale,
                        yuv_to_rgba(&frame, width as _, height as _, downscale)
                            .ok_or(Error::Lock)?,
                    ))
                })
                .collect()
        };

        self.set_paused(paused);
        self.set_muted(muted);
        // The pictures are there, so this is no reason to fail
        if let Err(err) = self.seek(pos, true) {
            log::warn!("cannot go back to the position before the thumbnails: {err}");
        }

        out
    }
}

/// Draw the subtitles that came with a frame into it
fn with_subtitles(sample: gst::Sample) -> gst::Sample {
    let Some(composition) = sample
        .buffer()
        .and_then(|x| x.meta::<gst_video::VideoOverlayCompositionMeta>())
        .map(|x| x.overlay_owned())
    else {
        return sample;
    };
    let blended = (|| {
        let info = frame_info(sample.caps()?)?;
        // The decoder still needs the original
        let mut buffer = sample.buffer()?.copy_deep().ok()?;
        let mut frame =
            gst_video::VideoFrameRef::from_buffer_ref_writable(buffer.get_mut()?, &info).ok()?;
        composition.blend(&mut frame).ok()?;
        drop(frame);
        Some(
            gst::Sample::builder()
                .buffer(&buffer)
                .caps(&sample.caps_owned()?)
                .build(),
        )
    })();
    blended.unwrap_or(sample)
}

pub(crate) fn yuv_to_rgba(
    frame: &gst_video::VideoFrameRef<&gst::BufferRef>,
    width: u32,
    height: u32,
    downscale: u32,
) -> Option<Vec<u8>> {
    let (luma, chroma) = (frame.plane_data(0).ok()?, frame.plane_data(1).ok()?);
    let stride = frame.plane_stride();
    let (luma_stride, chroma_stride) = (stride[0] as u32, stride[1] as u32);
    let mut rgba = Vec::with_capacity((width / downscale * (height / downscale) * 4) as usize);

    for y in 0..height / downscale {
        for x in 0..width / downscale {
            let x_src = x * downscale;
            let y_src = y * downscale;

            let uv_i = (chroma_stride * (y_src / 2) + x_src / 2 * 2) as usize;

            let y = *luma.get((y_src * luma_stride + x_src) as usize)? as f32;
            let u = chroma.get(uv_i).copied().unwrap_or(128) as f32;
            let v = chroma.get(uv_i + 1).copied().unwrap_or(128) as f32;

            let r = 1.164 * (y - 16.0) + 1.596 * (v - 128.0);
            let g = 1.164 * (y - 16.0) - 0.813 * (v - 128.0) - 0.391 * (u - 128.0);
            let b = 1.164 * (y - 16.0) + 2.018 * (u - 128.0);

            rgba.extend([r as u8, g as u8, b as u8, 0xFF]);
        }
    }

    Some(rgba)
}
