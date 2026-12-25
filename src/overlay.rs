//! Hands the frames of a decoder straight to the compositor.
//!
//! A decoder in hardware writes its frames to buffers that can be shared as dmabufs. The compositor shows such a buffer
//! on a subsurface below the window, so that no frame is copied and the window is not drawn again for each of them.
//! The window has to be transparent where the video is; everything else in it stays above the video.
//!
//! The subsurface is not synchronised with the window: the thread that gets the frames also commits them. Only its
//! position depends on the window, which has to be drawn after [`Overlay::set_bounds`].

use crate::gst;
use crate::video::Turn;
use cosmic::iced::Rectangle;
use gstreamer_allocators as gst_allocators;
use gstreamer_video as gst_video;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use rustix::fs;
use std::{
    os::fd::{AsFd, BorrowedFd, OwnedFd},
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
};
use wayland_client::{
    Connection, Dispatch, EventQueue, Proxy, QueueHandle,
    backend::{Backend, ObjectId},
    delegate_noop, event_created_child,
    globals::{GlobalListContents, registry_queue_init},
    protocol::{
        wl_buffer::{self, WlBuffer},
        wl_compositor::WlCompositor,
        wl_output::Transform,
        wl_region::WlRegion,
        wl_registry::{self, WlRegistry},
        wl_shm::{self, WlShm},
        wl_shm_pool::WlShmPool,
        wl_subcompositor::WlSubcompositor,
        wl_subsurface::WlSubsurface,
        wl_surface::WlSurface,
    },
};
use wayland_protocols::wp::{
    linux_dmabuf::zv1::client::{
        zwp_linux_buffer_params_v1::{self, ZwpLinuxBufferParamsV1},
        zwp_linux_dmabuf_v1::{self, ZwpLinuxDmabufV1},
    },
    viewporter::client::{wp_viewport::WpViewport, wp_viewporter::WpViewporter},
};

const NV12: u32 = u32::from_le_bytes(*b"NV12");
const LINEAR: u64 = 0;
const INVALID: u64 = 0x00ff_ffff_ffff_ffff;
/// More buffers than a decoder has
const MAX_SLOTS: usize = 40;

/// The reason before the first frame
const NO_FRAME: &str = "no frame yet";

/// The place for a video below a window
pub struct Overlay {
    state: Mutex<State>,
    /// Shows frames as dmabufs. It stays off after the compositor refused one.
    usable: AtomicBool,
    shown: AtomicBool,
    /// Why the last frame was not shown here
    reason: Mutex<Option<String>>,
}

type Failure = Box<dyn std::error::Error>;

impl std::fmt::Debug for Overlay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Overlay")
            .field("usable", &self.usable)
            .field("shown", &self.shown)
            .finish_non_exhaustive()
    }
}

struct State {
    connection: Connection,
    queue: EventQueue<Events>,
    events: Events,
    dmabuf: Option<ZwpLinuxDmabufV1>,
    shm: WlShm,
    video: Layer,
    /// A child of the video, so that its position follows the frames
    text: Layer,
    parent: WlSurface,
    slots: Vec<Slot>,
    current: Option<Key>,
    bounds: Bounds,
    size: (u32, u32),
    turn: Turn,
    /// Whether the video covers the window
    above: bool,
    counts: Counts,
    /// Number of the subtitle that is shown
    subtitle: Option<(u32, Bounds, WlBuffer)>,
}

/// What the first frames cost, for the log
#[derive(Default)]
struct Counts {
    frames: u32,
    imports: u32,
    draws: u32,
}

/// Number of frames after which the counts are logged, once for each video
const COUNTED_FRAMES: u32 = 300;

struct Layer {
    surface: WlSurface,
    subsurface: WlSubsurface,
    viewport: WpViewport,
}

#[derive(Default)]
struct Events {
    modifiers: Vec<u64>,
    created: Option<WlBuffer>,
    released: Vec<WlBuffer>,
}

/// A buffer of the decoder that the compositor knows
struct Slot {
    key: Key,
    buffer: WlBuffer,
    /// Keeps the decoder from writing to it as long as the compositor reads it
    held: Option<gst::Buffer>,
}

/// The inode is the same for each descriptor of one dmabuf, and never used again.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Key {
    planes: Vec<(u64, u32, u32)>,
    size: (u32, u32),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Bounds {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl Bounds {
    /// Subsurfaces have whole coordinates.
    pub fn new(x: Rectangle) -> Self {
        let (left, top) = (x.x.round(), x.y.round());
        Self {
            x: left as i32,
            y: top as i32,
            width: ((x.x + x.width).round() - left).max(1.0) as i32,
            height: ((x.y + x.height).round() - top).max(1.0) as i32,
        }
    }

    /// Scale a part of the video from its own size to that of these bounds. The result is relative to them.
    fn scaled(&self, part: Bounds, size: (u32, u32)) -> Self {
        let x = self.width as f64 / size.0.max(1) as f64;
        let y = self.height as f64 / size.1.max(1) as f64;
        let (left, top) = (
            (part.x as f64 * x).round() as i32,
            (part.y as f64 * y).round() as i32,
        );
        Self {
            x: left,
            y: top,
            width: (((part.x + part.width) as f64 * x).round() as i32 - left).max(1),
            height: (((part.y + part.height) as f64 * y).round() as i32 - top).max(1),
        }
    }
}

/// Why the compositor would show wrong colors. It is only told the size and the format, and takes BT.709 for high
/// definition and BT.601 for the rest, both in the limited range. To mix up these two changes the colors a little, which
/// is no reason to copy each frame: decoders also claim BT.601 for videos that do not name their colors.
pub(crate) fn wrong_colors(info: &gst_video::VideoInfo) -> Option<String> {
    use gst_video::{VideoColorMatrix::*, VideoColorRange};
    let color = info.colorimetry();
    let known = matches!(color.matrix(), Bt709 | Bt601 | Unknown);
    (!known || color.range() == VideoColorRange::Range0_255)
        .then(|| format!("the compositor does not know the colors {color}"))
}

impl Overlay {
    /// `None` if the window is not one of a Wayland compositor with all that is needed.
    ///
    /// The overlay must not outlive the window.
    pub fn new(window: &(impl HasWindowHandle + HasDisplayHandle + ?Sized)) -> Option<Self> {
        let (RawDisplayHandle::Wayland(display), RawWindowHandle::Wayland(surface)) = (
            window.display_handle().ok()?.as_raw(),
            window.window_handle().ok()?.as_raw(),
        ) else {
            return None;
        };
        // SAFETY: The handles are valid now, and the application drops the overlay before it closes the window.
        let connection = Connection::from_backend(unsafe {
            Backend::from_foreign_display(display.display.as_ptr().cast())
        });
        let id =
            unsafe { ObjectId::from_ptr(WlSurface::interface(), surface.surface.as_ptr().cast()) }
                .ok()?;
        let parent = WlSurface::from_id(&connection, id).ok()?;
        match State::new(connection, &parent) {
            Ok(state) => {
                let usable = state.modifier().is_some() || cfg!(feature = "shm-test");
                if !usable {
                    log::info!("the compositor does not take NV12 dmabufs");
                }
                Some(Self {
                    state: Mutex::new(state),
                    usable: AtomicBool::new(usable),
                    shown: AtomicBool::new(false),
                    reason: Mutex::new(Some(if usable {
                        NO_FRAME.into()
                    } else {
                        "the compositor does not take NV12 dmabufs".into()
                    })),
                })
            }
            Err(err) => {
                log::warn!("no overlay for videos: {err}");
                None
            }
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|x| x.into_inner())
    }

    /// Whether the video is on the overlay now
    pub fn shown(&self) -> bool {
        self.shown.load(Ordering::SeqCst)
    }

    /// Whether it can show frames at all
    pub fn usable(&self) -> bool {
        self.usable.load(Ordering::SeqCst)
    }

    /// Whether the last frame could not be shown
    pub(crate) fn failed(&self) -> bool {
        !self.shown() && self.reason().is_some_and(|x| x != NO_FRAME)
    }

    /// Why frames are drawn in the window
    pub fn reason(&self) -> Option<String> {
        self.reason.lock().ok()?.clone()
    }

    /// Show a frame. If this is `false`, it has to be drawn in the window.
    pub(crate) fn show(&self, sample: &gst::Sample, turn: Turn) -> bool {
        #[cfg(not(feature = "shm-test"))]
        let show = State::show;
        #[cfg(feature = "shm-test")]
        let show = State::show_converted;
        if !self.usable.load(Ordering::SeqCst) {
            return false;
        }
        let result = {
            let mut state = self.lock();
            state.set_turn(turn);
            show(&mut state, sample)
        };
        let reason = match result {
            Ok(reason) => reason,
            Err(err) => {
                self.usable.store(false, Ordering::SeqCst);
                Some(err.to_string())
            }
        };
        let shown = reason.is_none();
        let mut last = self.reason.lock().unwrap_or_else(|x| x.into_inner());
        if *last != reason {
            if let Some(reason) = &reason {
                log::warn!("cannot show frames without copies: {reason}");
            }
            *last = reason;
        }
        drop(last);
        if shown {
            self.shown.store(true, Ordering::SeqCst);
        } else {
            self.hide();
        }
        shown
    }

    /// Remove the video, and give its buffers back
    pub fn hide(&self) {
        if self.shown.swap(false, Ordering::SeqCst) {
            self.lock().hide();
        }
    }

    /// Move the video. It gets there when the window is drawn.
    ///
    /// If the window has nothing to show over the video, the video goes above it. Then the compositor does not have to
    /// blend an empty window over each frame. Fingers and pointers reach the window either way.
    pub(crate) fn set_bounds(&self, bounds: Bounds, alone: bool) {
        self.lock().set_bounds(bounds, alone);
    }

    /// Give buffers back that the compositor no longer needs
    pub(crate) fn dispatch(&self) {
        if self.shown() {
            self.lock().dispatch();
        }
    }
}

impl Layer {
    fn new(
        compositor: &WlCompositor,
        subcompositor: &WlSubcompositor,
        viewporter: &WpViewporter,
        parent: &WlSurface,
        qh: &QueueHandle<Events>,
    ) -> Self {
        let surface = compositor.create_surface(qh, ());
        let subsurface = subcompositor.get_subsurface(&surface, parent, qh, ());
        subsurface.place_below(parent);
        // Fingers and pointers belong to the window
        let region = compositor.create_region(qh, ());
        surface.set_input_region(Some(&region));
        region.destroy();
        let viewport = viewporter.get_viewport(&surface, qh, ());
        Self {
            surface,
            subsurface,
            viewport,
        }
    }

    fn show(&self, buffer: &WlBuffer) {
        self.surface.attach(Some(buffer), 0, 0);
        self.surface.damage_buffer(0, 0, i32::MAX, i32::MAX);
    }

    fn destroy(&self) {
        self.viewport.destroy();
        self.subsurface.destroy();
        self.surface.destroy();
    }
}

impl State {
    fn new(connection: Connection, parent: &WlSurface) -> Result<Self, Failure> {
        let (globals, mut queue) = registry_queue_init::<Events>(&connection)?;
        let qh = queue.handle();
        let compositor: WlCompositor = globals.bind(&qh, 4..=6, ())?;
        let subcompositor: WlSubcompositor = globals.bind(&qh, 1..=1, ())?;
        let viewporter: WpViewporter = globals.bind(&qh, 1..=1, ())?;
        let shm: WlShm = globals.bind(&qh, 1..=1, ())?;
        // From version 4 on the formats come in another way
        let dmabuf: Option<ZwpLinuxDmabufV1> = globals.bind(&qh, 3..=3, ()).ok();

        let video = Layer::new(&compositor, &subcompositor, &viewporter, parent, &qh);
        video.subsurface.set_desync();
        let text = Layer::new(
            &compositor,
            &subcompositor,
            &viewporter,
            &video.surface,
            &qh,
        );
        text.subsurface.place_above(&video.surface);
        // Nothing below the video has to be drawn
        let region = compositor.create_region(&qh, ());
        region.add(0, 0, i32::MAX, i32::MAX);
        video.surface.set_opaque_region(Some(&region));
        region.destroy();

        let mut events = Events::default();
        queue.roundtrip(&mut events)?;
        Ok(Self {
            connection,
            queue,
            events,
            dmabuf,
            shm,
            video,
            text,
            parent: parent.clone(),
            slots: Vec::new(),
            current: None,
            bounds: Bounds::default(),
            size: (0, 0),
            turn: Turn::default(),
            above: false,
            counts: Counts::default(),
            subtitle: None,
        })
    }

    /// Decoders write plain lines. Compositors on old drivers know them only as buffers without a modifier.
    fn modifier(&self) -> Option<u64> {
        [LINEAR, INVALID]
            .into_iter()
            .find(|x| self.events.modifiers.contains(x))
    }

    fn dispatch(&mut self) {
        if let Err(err) = self.queue.dispatch_pending(&mut self.events) {
            log::warn!("failed to read events of the overlay: {err}");
        }
        for buffer in self.events.released.drain(..) {
            if let Some(slot) = self.slots.iter_mut().find(|x| x.buffer == buffer) {
                slot.held = None;
            }
        }
    }

    /// The result says why a frame has to be drawn in the window.
    fn show(&mut self, sample: &gst::Sample) -> Result<Option<String>, Failure> {
        self.dispatch();
        let (Some(buffer), Some(caps)) = (sample.buffer_owned(), sample.caps()) else {
            return Ok(Some("there is no frame".into()));
        };
        let info = crate::video::frame_info(caps).ok_or("unknown caps")?;
        if let Some(reason) = wrong_colors(&info) {
            return Ok(Some(reason));
        }
        let Some((key, planes)) = planes(&buffer, &info) else {
            let memory = buffer.peek_memory(0);
            let kind = memory
                .allocator()
                .map_or("unknown".into(), |x| x.memory_type().to_string());
            return Ok(Some(format!(
                "the frames are not in dmabufs but in memory of the kind {kind}, {caps}"
            )));
        };
        let known = self.slots.iter().position(|x| x.key == key);
        if known.is_some_and(|x| self.slots[x].held.is_some())
            && self.current.as_ref() == Some(&key)
        {
            // The same frame again, after a pause
            return Ok(None);
        }
        let slot = match known {
            Some(slot) => slot,
            None => self.import(key.clone(), &planes)?,
        };
        self.set_size(key.size);
        self.show_subtitle(&buffer)?;
        self.video.show(&self.slots[slot].buffer);
        self.slots[slot].held = Some(buffer);
        self.video.surface.commit();
        self.connection.flush()?;
        self.current = Some(key);
        self.count();
        Ok(None)
    }

    /// The compositor turns the frames. Takes effect with the next one.
    fn set_turn(&mut self, turn: Turn) {
        if self.turn != turn {
            self.turn = turn;
            self.video.surface.set_buffer_transform(match turn {
                Turn::None => Transform::Normal,
                Turn::Right => Transform::_90,
                Turn::Half => Transform::_180,
                Turn::Left => Transform::_270,
            });
        }
    }

    fn set_size(&mut self, size: (u32, u32)) {
        let size = self.turn.size(size);
        self.size = size;
        if self.bounds == Bounds::default() {
            // Until the window is drawn for the first time. An empty size would end the connection.
            self.bounds.width = size.0 as i32;
            self.bounds.height = size.1 as i32;
            self.place();
        }
    }

    fn count(&mut self) {
        self.counts.frames += 1;
        if self.counts.frames == COUNTED_FRAMES {
            let Counts { imports, draws, .. } = self.counts;
            log::info!(
                "{COUNTED_FRAMES} frames took {imports} new buffers, and the window was drawn {draws} times; the video is {} it",
                if self.above { "above" } else { "below" }
            );
        }
    }

    #[cfg(feature = "shm-test")]
    fn show_converted(&mut self, sample: &gst::Sample) -> Result<Option<String>, Failure> {
        self.dispatch();
        let info =
            crate::video::frame_info(sample.caps().ok_or("no caps")?).ok_or("unknown caps")?;
        let buffer = sample.buffer().ok_or("no buffer")?;
        let size = (info.width(), info.height());
        let mut pixels = {
            let frame = gst_video::VideoFrameRef::from_buffer_ref_readable(buffer, &info)?;
            crate::video::yuv_to_rgba(&frame, size.0, size.1, 1).ok_or("no pixels")?
        };
        pixels.chunks_exact_mut(4).for_each(|x| x.swap(0, 2));
        self.set_size(size);
        self.show_subtitle(buffer)?;
        let buffer = self.shm_buffer(&pixels, size)?;
        self.video.show(&buffer);
        self.video.surface.commit();
        self.connection.flush()?;
        buffer.destroy();
        self.current = Some(Key {
            planes: Vec::new(),
            size,
        });
        self.counts.imports += 1;
        self.count();
        Ok(None)
    }

    /// Make a buffer of the decoder known to the compositor, and wait for its answer
    fn import(
        &mut self,
        key: Key,
        planes: &[(BorrowedFd<'_>, u32, u32)],
    ) -> Result<usize, Failure> {
        let (Some(dmabuf), Some(modifier)) = (&self.dmabuf, self.modifier()) else {
            return Err("no support for dmabufs".into());
        };
        let size = key.size;
        let params = dmabuf.create_params(&self.queue.handle(), ());
        for (i, (fd, offset, stride)) in planes.iter().enumerate() {
            params.add(
                *fd,
                i as u32,
                *offset,
                *stride,
                (modifier >> 32) as u32,
                modifier as u32,
            );
        }
        params.create(
            size.0 as i32,
            size.1 as i32,
            NV12,
            zwp_linux_buffer_params_v1::Flags::empty(),
        );
        self.queue.roundtrip(&mut self.events)?;
        params.destroy();
        self.counts.imports += 1;
        let Some(buffer) = self.events.created.take() else {
            return Err(format!(
                "the compositor refused a buffer of {}x{}, {:?}",
                size.0, size.1, key.planes
            )
            .into());
        };
        if self.slots.len() >= MAX_SLOTS {
            // Decoders that do not reuse their buffers
            self.slots.remove(0).buffer.destroy();
        }
        self.slots.push(Slot {
            key,
            buffer,
            held: None,
        });
        Ok(self.slots.len() - 1)
    }

    fn set_bounds(&mut self, bounds: Bounds, alone: bool) {
        self.counts.draws += 1;
        // An empty surface above the window covers nothing, but wait for the first frame to keep the order simple
        let above = alone && self.current.is_some();
        if self.above != above {
            self.above = above;
            if above {
                self.video.subsurface.place_above(&self.parent);
            } else {
                self.video.subsurface.place_below(&self.parent);
            }
            // Takes effect with the next commit of the window, which is being drawn now
            let _ = self.connection.flush();
        }
        if self.bounds == bounds {
            return;
        }
        self.bounds = bounds;
        self.place();
        if self.current.is_some() {
            self.video.surface.commit();
        }
        let _ = self.connection.flush();
    }

    fn place(&self) {
        let Bounds {
            x,
            y,
            width,
            height,
        } = self.bounds;
        self.video.subsurface.set_position(x, y);
        self.video.viewport.set_destination(width, height);
        self.place_subtitle();
    }

    fn place_subtitle(&self) {
        if let Some((_, part, _)) = &self.subtitle {
            let part = self.bounds.scaled(*part, self.size);
            self.text.subsurface.set_position(part.x, part.y);
            self.text.viewport.set_destination(part.width, part.height);
            self.text.surface.commit();
        }
    }

    /// Subtitles come with each frame as pictures. They are shown together with the frame, by its commit.
    fn show_subtitle(&mut self, frame: &gst::BufferRef) -> Result<(), Failure> {
        let composition = frame
            .meta::<gst_video::VideoOverlayCompositionMeta>()
            .map(|x| x.overlay_owned());
        let number = composition.as_ref().map(|x| x.seqnum());
        if number == self.subtitle.as_ref().map(|x| x.0) {
            return Ok(());
        }
        let old = self.subtitle.take();
        match composition.and_then(|x| picture(&x)) {
            Some((part, pixels, size)) => {
                let buffer = self.shm_buffer(&pixels, size)?;
                self.text.show(&buffer);
                self.subtitle = number.map(|x| (x, part, buffer));
                self.place_subtitle();
            }
            None => {
                self.text.surface.attach(None, 0, 0);
                self.text.surface.commit();
            }
        }
        if let Some((_, _, buffer)) = old {
            buffer.destroy();
        }
        Ok(())
    }

    fn shm_buffer(&self, pixels: &[u8], (width, height): (u32, u32)) -> Result<WlBuffer, Failure> {
        let fd: OwnedFd = fs::memfd_create("subtitle", fs::MemfdFlags::CLOEXEC)?;
        fs::ftruncate(&fd, pixels.len() as u64)?;
        let mut done = 0;
        while done < pixels.len() {
            done += rustix::io::write(&fd, &pixels[done..])?;
        }
        let qh = self.queue.handle();
        let pool = self
            .shm
            .create_pool(fd.as_fd(), pixels.len() as i32, &qh, ());
        let buffer = pool.create_buffer(
            0,
            width as i32,
            height as i32,
            width as i32 * 4,
            wl_shm::Format::Argb8888,
            &qh,
            (),
        );
        pool.destroy();
        Ok(buffer)
    }

    fn hide(&mut self) {
        self.text.surface.attach(None, 0, 0);
        self.text.surface.commit();
        self.video.surface.attach(None, 0, 0);
        self.video.surface.commit();
        if let Some((_, _, buffer)) = self.subtitle.take() {
            buffer.destroy();
        }
        self.current = None;
        self.counts = Counts::default();
        for slot in self.slots.drain(..) {
            slot.buffer.destroy();
        }
        let _ = self.connection.flush();
        self.dispatch();
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.hide();
        self.text.destroy();
        self.video.destroy();
        let _ = self.connection.flush();
    }
}

/// Descriptor, offset and stride of both planes, if the frame is in dmabufs
fn planes<'a>(
    buffer: &'a gst::BufferRef,
    info: &gst_video::VideoInfo,
) -> Option<(Key, Vec<(BorrowedFd<'a>, u32, u32)>)> {
    let (offsets, strides) = match buffer.meta::<gst_video::VideoMeta>() {
        Some(meta) => (meta.offset().to_vec(), meta.stride().to_vec()),
        None => (info.offset().to_vec(), info.stride().to_vec()),
    };
    let mut key = Key {
        planes: Vec::with_capacity(2),
        size: (info.width() & !1, info.height() & !1),
    };
    let mut planes = Vec::with_capacity(2);
    for (offset, stride) in offsets.into_iter().zip(strides).take(2) {
        let (range, skip) = buffer.find_memory(offset..offset + 1)?;
        let memory = buffer.peek_memory(range.start);
        let fd = memory
            .downcast_memory_ref::<gst_allocators::DmaBufMemory>()?
            .fd();
        // SAFETY: The buffer keeps its memory, and that the descriptor.
        let fd = unsafe { BorrowedFd::borrow_raw(fd) };
        let offset = u32::try_from(memory.offset() + skip).ok()?;
        let stride = u32::try_from(stride).ok()?;
        key.planes
            .push((fs::fstat(fd).ok()?.st_ino, offset, stride));
        planes.push((fd, offset, stride));
    }
    (planes.len() == 2).then_some((key, planes))
}

/// All rectangles of a composition in one picture, with its place in the video
fn picture(
    composition: &gst_video::VideoOverlayCompositionRef,
) -> Option<(Bounds, Vec<u8>, (u32, u32))> {
    let flags = gst_video::VideoOverlayFormatFlags::PREMULTIPLIED_ALPHA;
    let rectangles: Vec<_> = composition.iter().collect();
    let part = |x: &gst_video::VideoOverlayRectangle| {
        let (x, y, width, height) = x.render_rectangle();
        Bounds {
            x,
            y,
            width: width as i32,
            height: height as i32,
        }
    };
    if let [one] = rectangles.as_slice() {
        let (pixels, size) = copy_pixels(&one.pixels_unscaled_argb(flags))?;
        return Some((part(one), pixels, size));
    }

    let left = rectangles.iter().map(|x| part(x).x).min()?;
    let top = rectangles.iter().map(|x| part(x).y).min()?;
    let right = rectangles.iter().map(|x| part(x).x + part(x).width).max()?;
    let bottom = rectangles
        .iter()
        .map(|x| part(x).y + part(x).height)
        .max()?;
    let whole = Bounds {
        x: left,
        y: top,
        width: right - left,
        height: bottom - top,
    };
    let (width, height) = (whole.width as usize, whole.height as usize);
    let mut canvas = vec![0; width * height * 4];
    for rectangle in &rectangles {
        let place = part(rectangle);
        let (pixels, (w, h)) = copy_pixels(&rectangle.pixels_argb(flags))?;
        let (x, y) = ((place.x - left) as usize, (place.y - top) as usize);
        let w = w as usize;
        for (row, line) in pixels.chunks_exact(w * 4).take(h as usize).enumerate() {
            let start = ((y + row) * width + x) * 4;
            let used = w.min(width - x) * 4;
            if let Some(target) = canvas.get_mut(start..start + used) {
                target.copy_from_slice(&line[..used]);
            }
        }
    }
    Some((whole, canvas, (width as u32, height as u32)))
}

/// Pixels without gaps between the lines
fn copy_pixels(buffer: &gst::BufferRef) -> Option<(Vec<u8>, (u32, u32))> {
    let meta = buffer.meta::<gst_video::VideoMeta>()?;
    let (width, height) = (meta.width(), meta.height());
    let (offset, stride) = (*meta.offset().first()?, *meta.stride().first()? as usize);
    let map = buffer.map_readable().ok()?;
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height as usize {
        let start = offset + row * stride;
        pixels.extend_from_slice(map.get(start..start + width as usize * 4)?);
    }
    Some((pixels, (width, height)))
}

impl Dispatch<WlRegistry, GlobalListContents> for Events {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwpLinuxDmabufV1, ()> for Events {
    fn event(
        state: &mut Self,
        _: &ZwpLinuxDmabufV1,
        event: zwp_linux_dmabuf_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zwp_linux_dmabuf_v1::Event::Modifier {
            format: NV12,
            modifier_hi,
            modifier_lo,
        } = event
        {
            state
                .modifiers
                .push((u64::from(modifier_hi) << 32) | u64::from(modifier_lo));
        }
    }
}

impl Dispatch<ZwpLinuxBufferParamsV1, ()> for Events {
    fn event(
        state: &mut Self,
        _: &ZwpLinuxBufferParamsV1,
        event: zwp_linux_buffer_params_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zwp_linux_buffer_params_v1::Event::Created { buffer } = event {
            state.created = Some(buffer);
        }
    }

    event_created_child!(Events, ZwpLinuxBufferParamsV1, [
        zwp_linux_buffer_params_v1::EVT_CREATED_OPCODE => (WlBuffer, ()),
    ]);
}

impl Dispatch<WlBuffer, ()> for Events {
    fn event(
        state: &mut Self,
        buffer: &WlBuffer,
        event: wl_buffer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_buffer::Event::Release = event {
            state.released.push(buffer.clone());
        }
    }
}

delegate_noop!(Events: WlCompositor);
delegate_noop!(Events: WlSubcompositor);
delegate_noop!(Events: WlSubsurface);
delegate_noop!(Events: WlRegion);
delegate_noop!(Events: WlShmPool);
delegate_noop!(Events: WpViewporter);
delegate_noop!(Events: WpViewport);
delegate_noop!(Events: ignore WlSurface);
delegate_noop!(Events: ignore WlShm);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_are_whole_and_leave_no_gap() {
        let above = Bounds::new(Rectangle::new([0.0, 0.0].into(), [800.0, 415.4].into()));
        let below = Bounds::new(Rectangle::new([0.0, 415.4].into(), [800.0, 449.3].into()));
        assert_eq!(above.y + above.height, below.y);
        assert_eq!(below.y + below.height, 865);
    }

    #[test]
    fn subtitles_scale_with_the_video() {
        let video = Bounds {
            x: 0,
            y: 40,
            width: 1280,
            height: 720,
        };
        let text = Bounds {
            x: 480,
            y: 900,
            width: 960,
            height: 90,
        };
        assert_eq!(
            video.scaled(text, (1920, 1080)),
            Bounds {
                x: 320,
                y: 600,
                width: 640,
                height: 60
            }
        );
    }

    #[test]
    fn unusual_colors_are_left_to_the_window() {
        gst::init().unwrap();
        let info = |height: u32, colorimetry: &str| {
            gst_video::VideoInfo::builder(gst_video::VideoFormat::Nv12, 640, height)
                .colorimetry(&colorimetry.parse().unwrap())
                .build()
                .unwrap()
        };
        assert_eq!(wrong_colors(&info(1080, "bt709")), None);
        assert_eq!(wrong_colors(&info(480, "bt601")), None);
        assert_eq!(wrong_colors(&info(1080, "bt601")), None);
        assert!(wrong_colors(&info(1080, "bt2020")).is_some());
        assert!(wrong_colors(&info(480, "1:4:0:0")).is_some());
    }
}
