//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours, until one of these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether single-record indirect calls (`max == 1`, `count == None`) are
/// batched in one compute pass with per-job `0/1` compaction counts
/// (`VICTORY_INDIRECT_BATCH`: default `1`; `0` off; `2` keeps open across
/// dispatches until a draw or sync).
fn batches() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    })
}

fn parse_batch_split(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1"))
}

// Opt-in only: batching split dispatches removes per-dispatch `uav_barrier()` on
// texture-UAV-only (`stores == false`) chains and triggers Arc A580 TDR in volumetric lighting.
fn batch_split_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_batch_split(std::env::var("VICTORY_INDIRECT_BATCH_SPLIT").ok().as_deref()))
}

/// Open batch of single-record indirect executions clamped & compacted together.
struct Batch {
    table: crate::indirect::batch::Table,
    args: ID3D12Resource,
    counts: ID3D12Resource,
    wrote: bool,
}

#[repr(usize)]
enum BatchClose {
    DispatchWrite,
    BindFailed,
    IndirectWrite,
    DrawWrite,
    Copy,
    Barrier,
    NewList,
    Miss,
    NonBatch,
    Reset,
}

static BATCH_HIT: AtomicU64 = AtomicU64::new(0);
static BATCH_OPEN: AtomicU64 = AtomicU64::new(0);
const BATCH_CLOSE_NAMES: [&str; 10] = [
    "dispatch_write", "bind_failed", "indirect_write", "draw_write", "copy",
    "barrier", "new_list", "miss", "non_batch", "reset",
];
static BATCH_CLOSED: [AtomicU64; BATCH_CLOSE_NAMES.len()] =
    [const { AtomicU64::new(0) }; BATCH_CLOSE_NAMES.len()];

pub(crate) fn take_batch_stats() -> (u64, u64, [(&'static str, u64); BATCH_CLOSE_NAMES.len()]) {
    (
        BATCH_HIT.swap(0, Ordering::Relaxed),
        BATCH_OPEN.swap(0, Ordering::Relaxed),
        std::array::from_fn(|i| (BATCH_CLOSE_NAMES[i], BATCH_CLOSED[i].swap(0, Ordering::Relaxed))),
    )
}


/// Recent argument buffer host copies seen across executions (up to `batch::SOURCES`).
fn argument_copies(
    current: &std::sync::Arc<crate::shadow::Shadow>,
) -> Vec<(u64, ID3D12Resource)> {
    static RECENT: std::sync::Mutex<Vec<(u64, std::sync::Weak<crate::shadow::Shadow>)>> =
        std::sync::Mutex::new(Vec::new());
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    let id = current.id();
    recent.retain(|(k, w)| *k != id && w.strong_count() > 0);
    recent.insert(0, (id, std::sync::Arc::downgrade(current)));
    recent.truncate(crate::indirect::batch::SOURCES);
    recent
        .iter()
        .filter_map(|(k, w)| w.upgrade().map(|s| (*k, s.buffer.clone())))
        .collect()
}

/// Unused tail of a per-list dynamic descriptor slab carved from `HostHeap`.
#[derive(Clone, Copy)]
struct DynSlab {
    heap: usize,
    host_id: u64,
    next: u32,
    left: u32,
}

/// Default dynamic slab size carved per command list to avoid per-draw lock contention.
const DYN_SLAB: u32 = 128;

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    bound_rtvs: Vec<(Option<ID3D12Resource>, Option<D3D12_RENDER_TARGET_VIEW_DESC>)>,
    bound_dsv: Option<(ID3D12Resource, Option<D3D12_DEPTH_STENCIL_VIEW_DESC>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// Open batch of single-record indirect executions ([`batches`]).
    batch: Option<Batch>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    /// Tables made afresh in this list: `(host_id, table, slot count, contents)` →
    /// first dynamic slot + `VICTORY_READY_ONCE` epoch/reader cache. Keying by
    /// `host_id` guarantees a remapped/recreated heap never hits a stale table.
    fresh_tables: crate::turbo::FastMap<(u64, u64, u32, u64), FreshTable>,
    /// The dynamic slots the list holds: `(title heap ptr, host heap id, first, count)`;
    /// given back in batch when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Unused tail of the current per-list dynamic slab (returned on close/refill/reset).
    dyn_slab: Option<DynSlab>,
    /// Root SRVs bound as one-view tables in this list: `(title heap ptr, host heap id,
    /// title address; 0 for none)` → dynamic slot + host copy.
    root_srv_slots: crate::turbo::FastMap<(usize, u64, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: crate::turbo::FastMap<(usize, u64, u64), RootSlot>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// Unique per-recording id for thread-local `ListViews` (`0` = none yet).
    recording: u64,
    /// Scoped per-recording invalidation channels for `VICTORY_TABLE_MEMO` and
    /// `ListViews` readiness (`0` is never matched).
    base_epoch: u64,
    static_tex_epoch: u64,
    tex_epoch: u64,
    buf_epoch: u64,
    any_buf_write_epoch: u64,
    any_epoch: u64,
    /// Per-shadow-buffer write generation (`shadow.buffer.as_raw() as usize -> gen`).
    buf_gens: crate::turbo::FastMap<usize, u64>,
    /// Shadow buffer pointers written during the current `bind_inner` call
    /// (applied after `bind_inner` returns so reads within the same draw see old gens).
    pending_buf_writes: Vec<usize>,
    /// Last seen global descriptor eviction epoch (`descriptor::host::eviction_epoch`).
    evict_epoch: u64,
    /// (`VICTORY_TABLE_MEMO`) Table entries already brought up to date in this
    /// recording: `key -> (channel_epoch, read_tested_depth, seen_copy)`.
    entry_memo: crate::turbo::FastMap<EntryKey, (u64, bool, Seen)>,
    /// (`VICTORY_TABLE_MEMO`) Root views brought up to date in this recording:
    /// `(address, srv) -> (buf_epoch, buf_ptr, buf_gen, host_gpu)`.
    view_memo: crate::turbo::FastMap<(u64, u8), (u64, usize, u64, Option<u64>)>,
    /// Command-list-scoped `CopyDescriptors` batch for `ListViews`, shared with
    /// the recording thread's [`ThreadBatchGuard`] so interleaved lists, thread
    /// migrations, or thread exit always flush before `ListViews` is cleared.
    copy_batch: Option<std::sync::Arc<std::sync::Mutex<PendingCopyBatch>>>,
    /// Thread tag that owns the `ListViews` handles currently queued in `copy_batch`.
    copy_batch_tid: u64,
    /// Reused per-draw batch of texture state transitions queued by `readable()`
    /// and submitted in one `ensure_states_batched` call per draw:
    /// `(title_resource, host_texture_ptr_or_0, wanted_state)`.
    read_barriers: Vec<(usize, usize, u32)>,
    /// Reused flat scratch buffer for per-stage fresh table offsets in `State::bind`.
    stages_made_buf: Vec<(u8, u32)>,
    /// True when the current `bind()` created at least one new fresh table
    /// whose COM refs need to be moved onto `HostList` via `keep_copy_batch`.
    copy_batch_dirty: bool,
    /// `(memo_epoch, list.texture_state_epoch(), tested_depth_read)` at which
    /// bound RTV/DSV states and placed-resource `init_if_needed` were last
    /// verified ready.
    targets_ready: (u64, u64, bool),
    /// `memo_epoch` and bound slot bitmask for host vertex buffers currently
    /// refreshed, transitioned to `BUFFER_READ`, and bound via `IASetVertexBuffers`.
    vb_ready_epoch: u64,
    vb_ready_mask: u32,
    /// `memo_epoch` at which the current index buffer was last refreshed,
    /// transitioned to `BUFFER_READ`, and bound via `IASetIndexBuffer`.
    ib_ready_epoch: u64,
    /// Dynamic descriptor tables made for the current ambient-hooked compute
    /// dispatch (`crate::ambient`): `(root_slot, start_bytes)`.
    ambient_tables: Vec<(u8, u32)>,
    /// Reason the most recent `bind_inner` / `prepare_for` failed.
    last_bind_failure: Option<DropReason>,
}

/// A fresh dynamic descriptor table cached in [`State::fresh_tables`].
struct FreshTable {
    first: u32,
    /// `State::current_epoch()` at which all entries read by `ready` readers
    /// were brought up to date, and whether each reader read the tested depth target.
    epoch: u64,
    /// `(used_ptr, used_len, table_slot, stores, tested_depth) -> read_tested_depth`.
    ready: Vec<((usize, usize, u8, bool, usize), bool)>,
}

/// Whether repeated draws binding the same unchanged fresh descriptor table in
/// the same epoch skip redundant per-entry `readable()` traversal
/// (`VICTORY_READY_ONCE=0` disables for A/B).
fn ready_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READY_ONCE").is_none_or(|v| v != "0"))
}

/// Command-list-scoped pending `CopyDescriptors` batch paired with the destination
/// shader-visible heaps it targets. Every instance only ever holds source handles
/// from ONE recording thread's `ListViews` CPU heap, and that thread's
/// [`ThreadBatchGuard`] holds a clone of the same `Arc` so the thread cannot clear
/// or drop its `ListViews` without flushing this batch first.
#[derive(Default)]
struct PendingCopyBatch {
    batch: crate::descriptor::host::CopyBatch,
    dest_heaps: Vec<ID3D12DescriptorHeap>,
    #[cfg(test)]
    test_pending: u64,
    #[cfg(test)]
    test_flushes: u64,
    #[cfg(test)]
    test_discards: u64,
}

impl PendingCopyBatch {
    fn retain_dest_heap(&mut self, heap: &ID3D12DescriptorHeap) {
        let raw = heap.as_raw();
        if self.dest_heaps.last().is_some_and(|h| h.as_raw() == raw)
            || self.dest_heaps.iter().any(|h| h.as_raw() == raw)
        {
            return;
        }
        self.dest_heaps.push(heap.clone());
    }

    fn flush(&mut self) {
        crate::descriptor::host::flush_copies(&mut self.batch);
        self.dest_heaps.clear();
        #[cfg(test)]
        if self.test_pending > 0 {
            self.test_flushes += 1;
            self.test_pending = 0;
        }
    }

    fn discard(&mut self) {
        self.batch = Default::default();
        self.dest_heaps.clear();
        #[cfg(test)]
        if self.test_pending > 0 {
            self.test_discards += 1;
            self.test_pending = 0;
        }
    }
}

struct ThreadBatchGuard {
    recording: u64,
    batch: Option<std::sync::Arc<std::sync::Mutex<PendingCopyBatch>>>,
}

impl Drop for ThreadBatchGuard {
    fn drop(&mut self) {
        if let Some(batch) = self.batch.take() {
            batch.lock().unwrap_or_else(|e| e.into_inner()).flush();
        }
    }
}

thread_local! {
    static THREAD_BATCH: std::cell::RefCell<ThreadBatchGuard> = const {
        std::cell::RefCell::new(ThreadBatchGuard {
            recording: 0,
            batch: None,
        })
    };
}

fn current_thread_tag() -> u64 {
    static NEXT_TID: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
    }
    TID.with(|&id| id)
}

/// Flushes any pending `CopyBatch` registered on the current thread for a
/// different recording id before `ListViews` on this thread can be cleared.
fn flush_thread_batch_if_other(recording: u64) {
    // Ensure `descriptor::host::LIST_VIEWS` TLS destructor is registered before
    // `THREAD_BATCH` so LIFO thread-exit teardown flushes `THREAD_BATCH` first.
    let _ = crate::descriptor::host::listed_view(0, [0, 0, 0]);
    THREAD_BATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.recording != recording {
            if let Some(prev) = guard.batch.take() {
                prev.lock().unwrap_or_else(|e| e.into_inner()).flush();
            }
            guard.recording = 0;
        }
    });
}

/// (`VICTORY_TABLE_MEMO`) A table entry key bound strictly to heap identity,
/// descriptor slot address, its 12-byte `[tag, index, generation]` record,
/// access kind, shader store flag, and tested depth target.
type EntryKey = (u64, u64, [u32; 3], ResourceType, bool, usize);

/// What [`State::entry_begin`] returns: skip the entry, or run it and report
/// back to [`State::entry_end`].
enum EntryMemo {
    Off,
    Skip,
    Do {
        key: EntryKey,
        hit: bool,
        epoch: u64,
        depth_before: (usize, bool),
        depth_hit: bool,
    },
}

/// (`VICTORY_TABLE_MEMO`) Scoped external dependency identity that a remembered
/// entry depends on:
/// - `Nothing`: constants/null descriptors (depends only on `base_epoch`).
/// - `StaticTexture`/`PlacedStatic`: title-filled, non-host-written, twinless
///   textures (depends on `static_tex_epoch` + `copy_stands`, surviving RT switches,
///   clears, UAV writes, and buffer barriers).
/// - `WritableTexture`/`PlacedWritable`: RT/DS/UAV/host-written/twinned textures
///   (depends on `tex_epoch` + `copy_stands`).
/// - `Buffer(buf_ptr, gen)`: buffer SRVs/UAVs (depends on `buf_epoch` + `buf_gens[buf_ptr]`,
///   or `any_buf_write_epoch` when `buf_ptr == 0`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seen {
    Nothing,
    StaticTexture(usize, usize),
    WritableTexture(usize, usize),
    PlacedStatic(usize, usize, u64),
    PlacedWritable(usize, usize, u64),
    Buffer(usize, u64),
}

fn copy_of(r: usize) -> usize {
    crate::resource::made_copy(r as This)
        .map_or(0, |c| std::sync::Arc::as_ptr(&c) as usize)
}

fn is_static_texture(r: usize) -> bool {
    crate::resource::title_fills(r as This)
        && !crate::texture::host_wrote(r)
        && crate::resource::twin(r as This).is_none()
}

fn aliased_view(view: &View) -> bool {
    let aliased = |r: usize| crate::resource::alias_of(r as This).is_some();
    match view {
        View::Shader(r, _) | View::Unordered(r, _, _) => aliased(*r),
        View::Placed(..) => matches!(
            crate::descriptor::host::placed_texture(view),
            Some(View::Shader(r, _) | View::Unordered(r, _, _)) if aliased(r)
        ),
        _ => false,
    }
}

fn uav_buffer_ptr(view: &View) -> usize {
    let placed = crate::descriptor::host::placed_texture(view);
    let resolved = placed.as_ref().unwrap_or(view);
    crate::descriptor::host::buffer_copy(resolved)
        .map_or(0, |(s, _, _)| s.buffer.as_raw() as usize)
}

fn clear_vec_keep_cap<T>(v: &mut Vec<T>) {
    v.clear();
    if v.capacity() > 8192 {
        v.shrink_to(0);
    }
}

fn clear_map_keep_cap<K: Eq + std::hash::Hash, V, S: std::hash::BuildHasher>(
    m: &mut std::collections::HashMap<K, V, S>,
) {
    m.clear();
    if m.capacity() > 8192 {
        m.shrink_to(0);
    }
}

fn parse_table_memo(val: Option<&str>) -> u8 {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false") => 0,
        Some("2" | "verify") => 2,
        _ => 1,
    }
}

/// `VICTORY_TABLE_MEMO`: `1` on (default), `0` off,
/// `2` / `verify` (runs the full path on hits and counts any state/depth divergence).
fn table_memo() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_table_memo(std::env::var("VICTORY_TABLE_MEMO").ok().as_deref()))
}

/// (`VICTORY_TABLE_MEMO`) Diagnostics counters:
/// `[0]` entries checked, `[1]` entry hits, `[2]` verify epoch mismatches,
/// `[3]` verify tested-depth mismatches, `[4]` root views checked,
/// `[5]` root view hits, `[6]` verify root-view address mismatches.
pub(crate) static TABLE_MEMO_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

impl Drop for State {
    fn drop(&mut self) {
        // Discard any unclosed/abandoned pending copies BEFORE releasing
        // dynamic slots so a thread-switch flush can never write into reused slots.
        // (Submitted lists already flushed in `close()` / `tables_done()`.)
        self.discard_pending_copies();
        self.release_slab();
        crate::descriptor::release_dynamic_batch(&self.dynamic);
    }
}

fn texture_stage_budget(
    stage: Option<&str>,
    queue: Option<&str>,
    default: u64,
    on_conflict: impl FnOnce(u64, u64),
) -> u64 {
    let parse = |v: &str| v.trim().parse::<u64>().ok();
    let stage = stage.and_then(parse);
    let queue = queue.and_then(parse);
    if let (Some(value), Some(alias)) = (stage, queue)
        && value != alias
    {
        on_conflict(value, alias);
    }
    stage.or(queue).unwrap_or(default)
}

fn texture_stage_setting(stage: &str, queue: &str, default: u64) -> u64 {
    texture_stage_budget(
        std::env::var(stage).ok().as_deref(),
        std::env::var(queue).ok().as_deref(),
        default,
        |value, alias_value| {
            tracing::warn!(source = stage, value, alias = queue, alias_value, "conflicting texture staging settings");
        },
    )
}

impl State {
    #[inline]
    fn ensure_epochs(&mut self) {
        if self.base_epoch == 0 {
            self.base_epoch = 1;
            self.static_tex_epoch = 1;
            self.tex_epoch = 1;
            self.buf_epoch = 1;
            self.any_buf_write_epoch = 1;
            self.any_epoch = 1;
        }
        let global = crate::descriptor::host::eviction_epoch();
        if self.evict_epoch != global {
            self.evict_epoch = global;
            self.bump_base();
        }
    }

    #[inline]
    fn current_epoch(&mut self) -> u64 {
        self.ensure_epochs();
        self.any_epoch
    }

    #[inline]
    fn buf_gen(&self, buf_ptr: usize) -> u64 {
        self.buf_gens.get(&buf_ptr).copied().unwrap_or(0)
    }

    #[inline]
    fn bump_any(&mut self) {
        self.any_epoch = self.any_epoch.wrapping_add(1).max(1);
    }

    #[inline]
    fn bump_base(&mut self) {
        self.base_epoch = self.base_epoch.wrapping_add(1).max(1);
        self.static_tex_epoch = self.static_tex_epoch.wrapping_add(1).max(1);
        self.tex_epoch = self.tex_epoch.wrapping_add(1).max(1);
        self.buf_epoch = self.buf_epoch.wrapping_add(1).max(1);
        self.any_buf_write_epoch = self.any_buf_write_epoch.wrapping_add(1).max(1);
        self.bump_any();
    }

    #[inline]
    fn bump_static_tex(&mut self) {
        self.static_tex_epoch = self.static_tex_epoch.wrapping_add(1).max(1);
        self.bump_any();
    }

    #[inline]
    fn bump_tex(&mut self) {
        self.tex_epoch = self.tex_epoch.wrapping_add(1).max(1);
        self.bump_any();
    }

    #[inline]
    fn bump_buf(&mut self) {
        self.buf_epoch = self.buf_epoch.wrapping_add(1).max(1);
        self.any_buf_write_epoch = self.any_buf_write_epoch.wrapping_add(1).max(1);
        self.bump_any();
    }

    #[inline]
    fn bump_buf_gen(&mut self, buf_ptr: usize) {
        if buf_ptr == 0 {
            self.bump_buf();
            return;
        }
        let bgen = self.buf_gens.entry(buf_ptr).or_insert(0);
        *bgen = bgen.wrapping_add(1).max(1);
        self.any_buf_write_epoch = self.any_buf_write_epoch.wrapping_add(1).max(1);
        self.bump_any();
    }

    /// What a remembered entry of `view` depends on ([`Seen`]); `None` means never memoize.
    fn memo_copy(&self, view: &View) -> Option<Seen> {
        if aliased_view(view) {
            return None;
        }
        let buf_seen = |v: &View| {
            let ptr = crate::descriptor::host::buffer_copy(v)
                .map_or(0, |(s, _, _)| s.buffer.as_raw() as usize);
            let bgen = if ptr != 0 {
                self.buf_gen(ptr)
            } else {
                self.any_buf_write_epoch
            };
            Seen::Buffer(ptr, bgen)
        };
        match view {
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                if crate::resource::buffer_bytes(*r as This).is_some() {
                    Some(buf_seen(view))
                } else {
                    let copy = copy_of(*r);
                    if is_static_texture(*r) {
                        Some(Seen::StaticTexture(*r, copy))
                    } else {
                        Some(Seen::WritableTexture(*r, copy))
                    }
                }
            }
            View::Constant(..) => Some(Seen::Nothing),
            View::Placed(_, resource, _) => match crate::descriptor::host::placed_texture(view) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => {
                    if crate::resource::buffer_bytes(r as This).is_some() {
                        Some(buf_seen(view))
                    } else {
                        let copy = copy_of(r);
                        let targets_ep = crate::resource::targets_epoch();
                        if is_static_texture(r) {
                            Some(Seen::PlacedStatic(r, copy, targets_ep))
                        } else {
                            Some(Seen::PlacedWritable(r, copy, targets_ep))
                        }
                    }
                }
                Some(_) => None,
                None => (resource[0] == 1).then(|| buf_seen(view)),
            },
            _ => None,
        }
    }

    #[inline]
    fn seen_epoch(&self, seen: Seen) -> u64 {
        match seen {
            Seen::Nothing => self.base_epoch,
            Seen::StaticTexture(..) | Seen::PlacedStatic(..) => self.static_tex_epoch,
            Seen::WritableTexture(..) | Seen::PlacedWritable(..) => self.tex_epoch,
            Seen::Buffer(0, _) => self.any_buf_write_epoch,
            Seen::Buffer(..) => self.buf_epoch,
        }
    }

    fn copy_stands(&self, seen: Seen) -> bool {
        match seen {
            Seen::Nothing => true,
            Seen::StaticTexture(r, copy) => copy_of(r) == copy && is_static_texture(r),
            Seen::WritableTexture(r, copy) => copy_of(r) == copy,
            Seen::PlacedStatic(r, copy, targets_ep) => {
                targets_ep == crate::resource::targets_epoch()
                    && copy_of(r) == copy
                    && is_static_texture(r)
            }
            Seen::PlacedWritable(r, copy, targets_ep) => {
                targets_ep == crate::resource::targets_epoch() && copy_of(r) == copy
            }
            Seen::Buffer(0, bgen) => bgen == self.any_buf_write_epoch,
            Seen::Buffer(ptr, bgen) => bgen == self.buf_gen(ptr),
        }
    }

    /// Clears all per-recording draw state in place for `IDLE_STATES` / `State::reset`,
    /// retaining steady-state table/vector allocations while shrinking extreme bursts (`> 8192`).
    pub(crate) fn recycle_clear(&mut self) {
        self.close_batch(BatchClose::Reset);
        self.discard_pending_copies();
        self.release_slab();
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&self.dynamic);
            self.dynamic.clear();
        }
        if self.dynamic.capacity() > 8192 {
            self.dynamic.shrink_to(0);
        }
        self.pipeline = 0;
        self.heaps = [0; 2];
        clear_vec_keep_cap(&mut self.graphics);
        clear_vec_keep_cap(&mut self.compute);
        self.vertex = [VertexView::default(); 32];
        self.index = IndexView::default();
        clear_vec_keep_cap(&mut self.targets);
        self.depth = 0;
        self.depth_state = 0;
        self.topology = 0;
        self.topology_set = false;
        clear_vec_keep_cap(&mut self.target_handles);
        self.depth_handle = 0;
        self.targets_set = false;
        clear_vec_keep_cap(&mut self.bound_rtvs);
        self.bound_dsv = None;
        clear_vec_keep_cap(&mut self.viewports);
        clear_vec_keep_cap(&mut self.scissors);
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.window = None;
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        clear_map_keep_cap(&mut self.fresh_tables);
        clear_map_keep_cap(&mut self.root_srv_slots);
        clear_map_keep_cap(&mut self.root_uav_slots);
        self.tables_gone = false;
        self.recording = 0;
        self.base_epoch = 0;
        self.static_tex_epoch = 0;
        self.tex_epoch = 0;
        self.buf_epoch = 0;
        self.any_buf_write_epoch = 0;
        self.any_epoch = 0;
        clear_map_keep_cap(&mut self.buf_gens);
        clear_vec_keep_cap(&mut self.pending_buf_writes);
        self.evict_epoch = 0;
        clear_map_keep_cap(&mut self.entry_memo);
        clear_map_keep_cap(&mut self.view_memo);
        clear_vec_keep_cap(&mut self.read_barriers);
        clear_vec_keep_cap(&mut self.stages_made_buf);
        self.copy_batch_dirty = false;
        self.targets_ready = (0, 0, false);
        self.vb_ready_epoch = 0;
        self.vb_ready_mask = 0;
        self.ib_ready_epoch = 0;
        clear_vec_keep_cap(&mut self.ambient_tables);
        self.last_bind_failure = None;
    }

    #[cfg(test)]
    pub(crate) fn memo_epoch(&self) -> u64 {
        self.any_epoch
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    fn record_dynamic(&mut self, heap: usize, host_id: u64, first: u32, n: u32) {
        if let Some(last) = self.dynamic.last_mut()
            && last.0 == heap
            && last.1 == host_id
            && last.2.saturating_add(last.3) == first
        {
            last.3 += n;
        } else {
            self.dynamic.push((heap, host_id, first, n));
        }
    }

    fn release_slab(&mut self) {
        if let Some(slab) = self.dyn_slab.take()
            && slab.left > 0
        {
            crate::descriptor::release_dynamic_unused(slab.heap, slab.host_id, slab.next, slab.left);
        }
    }

    fn alloc_dynamic(
        &mut self,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        n: u32,
    ) -> Option<u32> {
        let heap_ptr = std::ptr::from_ref(heap) as usize;
        let host_id = host.id();
        if let Some(slab) = &mut self.dyn_slab
            && slab.heap == heap_ptr
            && slab.host_id == host_id
            && slab.left >= n
        {
            let first = slab.next;
            slab.next += n;
            slab.left -= n;
            self.record_dynamic(heap_ptr, host_id, first, n);
            return Some(first);
        }
        self.release_slab();
        if n > DYN_SLAB {
            let first = host
                .dynamic(n)
                .or_else(|| crate::host::wait_for_slots(n, host.dynamic_cap(), || host.dynamic(n)))?;
            self.record_dynamic(heap_ptr, host_id, first, n);
            return Some(first);
        }
        let (first, granted) = host.dynamic_slab(n, DYN_SLAB).or_else(|| {
            crate::host::wait_for_slots(n, host.dynamic_cap(), || host.dynamic_slab(n, DYN_SLAB))
        })?;
        self.record_dynamic(heap_ptr, host_id, first, n);
        if granted > n {
            self.dyn_slab = Some(DynSlab {
                heap: heap_ptr,
                host_id,
                next: first + n,
                left: granted - n,
            });
        }
        Some(first)
    }

    /// Returns this recording's shared `PendingCopyBatch` bound to the current
    /// thread's `ListViews`. Flushes any previous thread's batch on migration and
    /// flushes any previous list's batch on this thread before `ListViews` resets.
    fn ensure_copy_batch(
        &mut self,
        recording: u64,
    ) -> std::sync::Arc<std::sync::Mutex<PendingCopyBatch>> {
        // Register `LIST_VIEWS` TLS before `THREAD_BATCH` for safe LIFO teardown.
        let _ = crate::descriptor::host::listed_view(0, [0, 0, 0]);
        let tid = current_thread_tag();
        if self.copy_batch_tid != 0 && self.copy_batch_tid != tid {
            if let Some(old) = self.copy_batch.take() {
                old.lock().unwrap_or_else(|e| e.into_inner()).flush();
            }
            self.copy_batch_tid = 0;
        }
        let batch = self
            .copy_batch
            .get_or_insert_with(|| {
                std::sync::Arc::new(std::sync::Mutex::new(PendingCopyBatch::default()))
            })
            .clone();
        self.copy_batch_tid = tid;
        THREAD_BATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let same = guard.recording == recording
                && guard
                    .batch
                    .as_ref()
                    .is_some_and(|b| std::sync::Arc::ptr_eq(b, &batch));
            if !same {
                if let Some(prev) = guard.batch.take() {
                    prev.lock().unwrap_or_else(|e| e.into_inner()).flush();
                }
                guard.recording = recording;
                guard.batch = Some(batch.clone());
            }
        });
        batch
    }

    /// Moves any newly queued COM resource refs from `copy_batch` onto `list`
    /// without flushing the deferred `CopyDescriptors` batch yet.
    fn keep_copy_batch(&mut self, list: &HostList) {
        if let Some(batch) = &self.copy_batch {
            let mut pending = batch.lock().unwrap_or_else(|e| e.into_inner());
            list.keep_batch(&mut pending.batch.keep);
        }
    }

    /// Flushes all pending `CopyDescriptors` queued for this command list.
    fn flush_pending_copies(&mut self) {
        if let Some(batch) = &self.copy_batch {
            batch.lock().unwrap_or_else(|e| e.into_inner()).flush();
        }
    }

    /// Discards any unclosed/abandoned `CopyDescriptors` under lock before
    /// dynamic slots are released back to the host heap.
    fn discard_pending_copies(&mut self) {
        if let Some(batch) = self.copy_batch.take() {
            batch.lock().unwrap_or_else(|e| e.into_inner()).discard();
        }
        self.copy_batch_tid = 0;
    }

    fn flush_copy_batch(&mut self, list: &HostList) {
        if let Some(batch) = &self.copy_batch {
            let mut pending = batch.lock().unwrap_or_else(|e| e.into_inner());
            pending.flush();
            list.keep_batch(&mut pending.batch.keep);
        }
    }

    fn flush_read_barriers(&mut self, list: &HostList) {
        if flush_read_barriers_vec(list, &mut self.read_barriers) {
            self.targets_ready = (0, 0, false);
        }
    }

    /// Drops un-flushed texture transitions (e.g. when a draw aborts mid-bind
    /// on dynamic-slot exhaustion) and invalidates `memo_epoch` so entries
    /// already marked ready for this epoch cannot skip transitioning on the
    /// next draw.
    fn drop_read_barriers(&mut self) {
        if !self.read_barriers.is_empty() {
            self.read_barriers.clear();
            self.bump_base();
        }
    }

    /// Flushes per-list batched `CopyDescriptors` and returns any untouched
    /// dynamic slab tail as soon as command recording finishes (`Close`).
    pub(crate) fn close(&mut self) {
        self.flush_pending_copies();
        self.read_barriers.clear();
        self.release_slab();
    }

    pub(crate) fn tables_done(&mut self) {
        // Flush any remaining copies BEFORE releasing dynamic slots (a no-op
        // after `close()`), then detach `copy_batch` so nothing can target freed slots.
        self.flush_pending_copies();
        self.copy_batch = None;
        self.copy_batch_tid = 0;
        self.read_barriers.clear();
        self.release_slab();
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        crate::descriptor::release_dynamic_batch(&self.dynamic);
        self.dynamic.clear();
        self.fresh_tables.clear();
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.entry_memo.clear();
        self.view_memo.clear();
        self.buf_gens.clear();
        self.pending_buf_writes.clear();
        self.recording = 0;
        self.bump_base();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DropReason {
    MissingPso = 0,
    SkippedPso = 1,
    BuilderOff = 2,
    SlotExhaustion = 3,
    OtherBind = 4,
    Other = 5,
}

static DROPPED_BY_REASON: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

/// Drops broken down by [`DropReason`] since the last call.
pub(crate) fn take_dropped_by_reason() -> [u64; 6] {
    std::array::from_fn(|i| DROPPED_BY_REASON[i].swap(0, Ordering::Relaxed))
}

#[inline]
fn record_dropped_reason(reason: DropReason) {
    DROPPED.fetch_add(1, Ordering::Relaxed);
    DROPPED_BY_REASON[reason as usize].fetch_add(1, Ordering::Relaxed);
    crate::profiler::add(crate::profiler::Metric::DroppedDraws, 1);
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static STREAM_QUEUE: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Per-frame `heap_textures` breakdown counters: `[0]` ahead_ok,
/// `[1]` direct_fallback, `[2]` sweep_reclaim_us, `[3]` last_rechecked_total.
static HEAP_TEXTURES_BREAKDOWN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Where the textures-by-index pass spends its time, for a log line every
/// 5 s: [0] the recheck fingerprints, [1] the mapping checks, [2] making and
/// staging a texture (`readable_resolved`), [3] its view (`mirror_or_defer`),
/// [4] the fingerprint after an upload, [5] the whole serving loop; counts beside.
static UPLOAD_PHASE: [[AtomicU64; 2]; 18] = [const { [const { AtomicU64::new(0) }; 2] }; 18];

/// [6..14) of [`UPLOAD_PHASE`]: the time since the last mark, then the mark moved on.
fn lap(i: usize, mark: &mut std::time::Instant) {
    upload_phase(i, *mark);
    *mark = std::time::Instant::now();
}

fn upload_phase(i: usize, since: std::time::Instant) {
    UPLOAD_PHASE[i][0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    UPLOAD_PHASE[i][1].fetch_add(1, Ordering::Relaxed);
}

fn log_upload_phases() {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        match *last {
            Some(t) if t.elapsed() < std::time::Duration::from_secs(5) => return,
            _ => *last = Some(std::time::Instant::now()),
        }
    }
    let take = |i: usize| {
        (
            UPLOAD_PHASE[i][0].swap(0, Ordering::Relaxed) as f64 / 1000.0,
            UPLOAD_PHASE[i][1].swap(0, Ordering::Relaxed),
        )
    };
    let p: Vec<(f64, u64)> = (0..18).map(take).collect();
    let laps: Vec<String> = (6..18).map(|i| format!("{}:{:.0}/{}", i, p[i].0, p[i].1)).collect();
    tracing::info!(
        serve_ms = format!("{:.0} in {} passes", p[5].0, p[5].1),
        make_and_stage_ms = format!("{:.0} for {}", p[2].0, p[2].1),
        view_ms = format!("{:.0} for {}", p[3].0, p[3].1),
        mapping_checks_ms = format!("{:.0} for {}", p[1].0, p[1].1),
        recheck_prints_ms = format!("{:.0} for {}", p[0].0, p[0].1),
        upload_prints_ms = format!("{:.0} for {}", p[4].0, p[4].1),
        laps_ms = laps.join(" "),
        "textures picked by index, the last 5 s: where the pass's time went"
    );
}

pub(crate) fn take_heap_textures_breakdown() -> (u64, u64, u64, u64) {
    let ahead_ok = HEAP_TEXTURES_BREAKDOWN[0].swap(0, Ordering::Relaxed);
    let direct_fallback = HEAP_TEXTURES_BREAKDOWN[1].swap(0, Ordering::Relaxed);
    let sweep_reclaim_us = HEAP_TEXTURES_BREAKDOWN[2].swap(0, Ordering::Relaxed);
    let rechecked_now = HEAP_TEXTURES_RECHECKED[0]
        .load(Ordering::Relaxed)
        .saturating_add(HEAP_TEXTURES_RECHECKED[1].load(Ordering::Relaxed));
    let prev = HEAP_TEXTURES_BREAKDOWN[3].swap(rechecked_now, Ordering::Relaxed);
    let rechecked = rechecked_now.saturating_sub(prev);
    (ahead_ok, direct_fallback, rechecked, sweep_reclaim_us)
}
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize, reason: DropReason) {
    match reason {
        DropReason::SlotExhaustion => {
            crate::pipeline::note_why("dynamic descriptor slots exhausted".to_owned());
        }
        DropReason::BuilderOff => {
            crate::pipeline::note_why(
                "a stage of the ray-tracing structure builder, which is off".to_owned(),
            );
        }
        DropReason::OtherBind => {
            crate::pipeline::note_why("descriptor/resource bind failed".to_owned());
        }
        DropReason::Other => {
            crate::pipeline::note_why("draw/dispatch dropped (other)".to_owned());
        }
        DropReason::MissingPso | DropReason::SkippedPso => {
            crate::pipeline::note_drop(pipeline as This);
        }
    }
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view_with_buf(list: &HostList, address: u64, srv: bool) -> (Option<u64>, usize, bool) {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let Some(shadow) = crate::shadow::find(address, 1) else {
        return (None, 0, true);
    };
    let buf_ptr = shadow.buffer.as_raw() as usize;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        list.buffer_state(&shadow.buffer, crate::host::BUFFER_READ);
        return (Some(gpu), buf_ptr, true);
    }
    if let Some(gpu) = list.place_cbv(address as usize, len as usize) {
        return (Some(gpu), buf_ptr, false);
    }
    let Some((gpu, to)) = list.scratch(len) else {
        return (None, buf_ptr, false);
    };
    list.defer_fill(to, address as *const u8, len as usize);
    (Some(gpu), buf_ptr, false)
}

#[cfg(test)]
#[allow(dead_code)]
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    root_view_with_buf(list, address, srv).0
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    /// The host list's pipeline, root signatures and heaps are unknown (host
    /// work bound its own): bind the title's again before the next command.
    pub(crate) fn forget_host(&mut self) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.targets_ready = (0, 0, false);
        self.vb_ready_epoch = 0;
        self.vb_ready_mask = 0;
        self.ib_ready_epoch = 0;
        self.bump_base();
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        self.recycle_clear();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut next = [0usize; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                next[usize::from(samplers)] = h as usize;
            }
        }
        if next == self.heaps {
            return;
        }
        self.flush_pending_copies();
        self.heaps = next;
        self.bump_base();
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, &v) in views.iter().enumerate() {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx)
                && *slot != v
            {
                *slot = v;
                if idx < 32 {
                    self.vb_ready_mask &= !(1u32 << idx);
                }
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let empty = VertexView::default();
        for (i, slot) in self
            .vertex
            .iter_mut()
            .enumerate()
            .skip(start as usize)
            .take(count as usize)
        {
            if *slot != empty {
                *slot = empty;
                if i < 32 {
                    self.vb_ready_mask &= !(1u32 << i);
                }
            }
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        if self.index != next {
            self.index = next;
            self.ib_ready_epoch = 0;
        }
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        self.bound_rtvs.clear();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    self.bound_rtvs.push((None, Some(desc)));
                }
                continue;
            };
            if crate::host::legal_state(&texture, 0x4) != 0x4 {
                once!(resource = ?record.resource, "title render target has no writable host view");
                continue;
            }
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            self.bound_rtvs.push((Some(texture), record.desc()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        self.bound_dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(&texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record.depth_desc()))
        });
        self.bind_targets(list);
        self.targets_ready = (0, 0, false);
    }

    fn bind_targets(&self, list: &HostList) {
        if list.matches_open_render_pass(&self.bound_rtvs, self.bound_dsv.as_ref()) {
            return;
        }
        list.end_render_pass();
        if list.uses_render_pass_for_views(&self.bound_rtvs, self.bound_dsv.is_some()) {
            return;
        }
        self.bind_targets_raw(list);
    }

    fn bind_targets_raw(&self, list: &HostList) {
        list.end_render_pass();
        let Some(host) = crate::host::host() else { return };
        let rtvs: Vec<_> = self.bound_rtvs.iter()
            .map(|(texture, desc)| host.rtv(texture.as_ref(), desc.as_ref()))
            .collect();
        let dsv = self.bound_dsv.as_ref()
            .map(|(texture, desc)| host.dsv(texture, desc.as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    fn begin_render_pass_for_draw(&self, list: &HostList) {
        list.flush_buffer_barriers();
        if list.render_pass_open() {
            if list.matches_open_render_pass(&self.bound_rtvs, self.bound_dsv.as_ref()) {
                return;
            }
            list.end_render_pass();
        }
        if !list.uses_render_pass_for_views(&self.bound_rtvs, self.bound_dsv.is_some()) {
            list.flush_pending_clears();
            return;
        }
        let mut rtv_copies = Vec::with_capacity(self.bound_rtvs.len());
        let mut target_idx = 0usize;
        for (res_opt, desc) in &self.bound_rtvs {
            if res_opt.is_some() {
                let copy = self
                    .targets
                    .get(target_idx)
                    .and_then(|&ptr| crate::resource::made_copy(ptr as This));
                target_idx += 1;
                rtv_copies.push((copy, *desc));
            } else {
                rtv_copies.push((None, *desc));
            }
        }
        let dsv_copy = self.bound_dsv.as_ref().and_then(|(_, desc)| {
            let copy = crate::resource::made_copy(self.depth as This)?;
            let demoted = crate::resource::is_demoted_d32(self.depth as This);
            Some((copy, desc.as_ref(), demoted))
        });
        let dsv_ref = dsv_copy.as_ref().map(|(c, d, dm)| (c, *d, *dm));
        if !list.begin_render_pass_if_needed(&rtv_copies, dsv_ref) {
            for &t in &self.targets {
                list.init_if_needed(t as This);
            }
            if self.depth != 0 && self.depth_state == DEPTH_WRITE {
                list.init_if_needed(self.depth as This);
            }
            self.bind_targets_raw(list);
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        // Flush descriptors for the part closed just before the cut and give
        // the continuation part a fresh `ListViews` recording id so it keeps
        // its own COM references independently.
        self.flush_copy_batch(list);
        self.copy_batch = None;
        self.copy_batch_tid = 0;
        self.recording = 0;
        self.read_barriers.clear();
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.targets_ready = (0, 0, false);
        self.vb_ready_epoch = 0;
        self.vb_ready_mask = 0;
        self.ib_ready_epoch = 0;
        self.bump_base();
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_GROUP_BASE, USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        // The title address of the buffer view at that dword of the table.
        let root = self.roots_ref(compute).get(usize::from(slot));
        let address = match root {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| {
                    crate::descriptor::host::buffer_range(&view)
                        .map(|range| range.0)
                        // An acceleration structure names its address itself (§5.9).
                        .or_else(|| crate::descriptor::acceleration_structure(&view))
                })
                .unwrap_or(0),
            _ => 0,
        };
        if address == 0 {
            // H2 (§5.7): is (slot, dword) a descriptor the title left null, or
            // one the layer holds but cannot name as a buffer? The first few
            // answers are enough to tell them apart.
            static MISSING: AtomicU64 = AtomicU64::new(0);
            let seen = MISSING.fetch_add(1, Ordering::Relaxed) + 1;
            if seen <= 8 {
                let handle = match root {
                    Some(&Root::Table(table)) => Some(table + u64::from(dword) * 4),
                    _ => None,
                };
                let record = handle.and_then(crate::descriptor::view_record);
                let words = record.as_ref().map(|r| r.words);
                let tagged = record.as_ref().map(|r| r.tagged);
                let in_heap = handle.is_some_and(|h| self.heap_of(h).is_some());
                let range = record
                    .as_ref()
                    .and_then(|r| r.view.as_ref().and_then(crate::descriptor::host::buffer_range));
                tracing::warn!(
                    slot,
                    dword,
                    seen,
                    compute,
                    pipeline = format_args!("{:#x}", self.pipeline),
                    root = ?root,
                    handle = ?handle,
                    in_heap,
                    words = ?words,
                    tagged = ?tagged,
                    record = ?record,
                    range = ?range,
                    "H2 diagnostic: a shader takes the address of a buffer view that is not there"
                );
            }
            once!(slot, dword, "a shader takes the address of a buffer view that is not there: it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// Whether compute pipeline `p` takes the address of a ray-tracing
    /// acceleration structure through its tables while the title's structure
    /// builder is off (§5.9). On unless `VICTORY_RT_UNBUILT_DROP=0`.
    fn reads_unbuilt_structure(&self, p: &HostPipeline) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_RT_UNBUILT_DROP").is_none_or(|v| v != "0")) {
            return false;
        }
        if crate::pipeline::builder_runs() {
            return false;
        }
        use victory_shader::emit::USER_VIEW_ADDRESS;
        p.stages.iter().any(|stage| {
            stage.translated().host.user_data.iter().any(|u| {
                matches!(u.root, RootType::Other(kind) if kind == USER_VIEW_ADDRESS)
                    && match self.roots_ref(true).get(usize::from(u.slot)) {
                        Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(u.dword) * 4)
                            .as_ref()
                            .and_then(crate::descriptor::acceleration_structure)
                            .is_some(),
                        _ => false,
                    }
            })
        })
    }

    /// Logs a dispatch [`Self::reads_unbuilt_structure`] left out: the first
    /// few, then at powers of two.
    fn note_rt_drop(&self, p: &HostPipeline, indirect: bool) {
        static RT_DROPPED: AtomicU64 = AtomicU64::new(0);
        let n = RT_DROPPED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::info!(
                pipeline = format_args!("{:#x}", self.pipeline),
                shaders = %p.name,
                indirect,
                dropped = n,
                "dispatch reading a ray-tracing structure the builder never made, dropped (VICTORY_RT_UNBUILT_DROP=0: run)"
            );
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(&self, list: &HostList, compute: bool, writes: bool) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        crate::memory::ready(list, heap, &addresses, &constants, writes)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; `None` if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> Option<&'static HostPipeline> {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(
        &mut self,
        list: &HostList,
        indexed: bool,
        mesh: bool,
    ) -> Option<&'static HostPipeline> {
        self.last_bind_failure = None;
        #[cfg(windows)]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            self.last_bind_failure = Some(DropReason::SkippedPso);
            return None;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            self.last_bind_failure = Some(DropReason::MissingPso);
            return None;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            self.last_bind_failure = Some(DropReason::Other);
            return None;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            if self.last_bind_failure.is_none() {
                self.last_bind_failure = Some(DropReason::OtherBind);
            }
            return None;
        }
        let l = &list.list;
        let epoch = self.current_epoch();
        // Vertex buffers the input layout reads.
        if p.slots != 0 && (self.vb_ready_epoch != epoch || (p.slots & !self.vb_ready_mask) != 0) {
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
                if p.slots & 1 << slot == 0 {
                    continue;
                }
                count = slot + 1;
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size));
                // After `bind`: a shader may have written the buffer before.
                list.buffer_state(&shadow.buffer, crate::host::BUFFER_READ);
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size,
                    StrideInBytes: v.stride,
                };
            }
            // SAFETY: an open list; the views name live host buffers.
            unsafe {
                if count > 0 {
                    l.IASetVertexBuffers(0, Some(&views[..count]));
                }
            }
            self.vb_ready_epoch = epoch;
            self.vb_ready_mask = p.slots;
        }
        if indexed && self.ib_ready_epoch != epoch {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                self.last_bind_failure = Some(DropReason::OtherBind);
                return None;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            list.buffer_state(&shadow.buffer, crate::host::BUFFER_READ);
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
            self.ib_ready_epoch = epoch;
        }
        const RENDER_TARGET: u32 = 0x4;
        let depth_read = self.depth != 0 && self.depth_state == DEPTH_READ && {
            let (tested, read) = TESTED_DEPTH.get();
            read && tested == self.depth
        };
        if self.targets_ready != (epoch, list.texture_state_epoch(), depth_read) {
            // Batch all render-target and depth-stencil transitions at the
            // render pass edge into a single `ResourceBarrier` call (ULC).
            let transitioned = if self.targets.len() <= 8 {
                let mut batch = [(std::ptr::null(), 0u32); 9];
                let mut n = 0usize;
                for &t in &self.targets {
                    batch[n] = (t as This, RENDER_TARGET);
                    n += 1;
                }
                if self.depth != 0 {
                    let state = if self.depth_state == DEPTH_READ {
                        if depth_read {
                            DEPTH_READ | SHADER_RESOURCE
                        } else {
                            DEPTH_READ
                        }
                    } else {
                        DEPTH_WRITE
                    };
                    batch[n] = (self.depth as This, state);
                    n += 1;
                }
                list.ensure_states_and_buffers_batched(&batch[..n])
            } else {
                let mut batch: Vec<(This, u32)> = Vec::with_capacity(self.targets.len() + 1);
                for &t in &self.targets {
                    batch.push((t as This, RENDER_TARGET));
                }
                if self.depth != 0 {
                    let state = if self.depth_state == DEPTH_READ {
                        if depth_read {
                            DEPTH_READ | SHADER_RESOURCE
                        } else {
                            DEPTH_READ
                        }
                    } else {
                        DEPTH_WRITE
                    };
                    batch.push((self.depth as This, state));
                }
                list.ensure_states_and_buffers_batched(&batch)
            };
            if transitioned {
                self.bump_tex();
                let new_epoch = self.current_epoch();
                if self.vb_ready_epoch == epoch {
                    self.vb_ready_epoch = new_epoch;
                }
                if self.ib_ready_epoch == epoch {
                    self.ib_ready_epoch = new_epoch;
                }
            }
            if !list.uses_render_pass_for_views(&self.bound_rtvs, self.bound_dsv.is_some()) {
                for &t in &self.targets {
                    list.init_if_needed(t as This);
                }
                if self.depth != 0 && self.depth_state == DEPTH_WRITE {
                    list.init_if_needed(self.depth as This);
                }
            }
            self.targets_ready = (self.current_epoch(), list.texture_state_epoch(), depth_read);
        }
        list.flush_buffer_barriers();
        Some(p)
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let mut saw_tex_write = false;
        let mut saw_bindless_buf_write = false;
        self.pending_buf_writes.clear();
        let ok = self.bind_inner(
            list,
            p,
            compute,
            &mut saw_tex_write,
            &mut saw_bindless_buf_write,
        );
        if saw_tex_write {
            self.bump_tex();
        }
        if saw_bindless_buf_write || self.pending_buf_writes.contains(&0) {
            self.pending_buf_writes.clear();
            self.bump_buf();
        } else if !self.pending_buf_writes.is_empty() {
            let count = self.pending_buf_writes.len();
            for i in 0..count {
                let ptr = self.pending_buf_writes[i];
                self.bump_buf_gen(ptr);
            }
            self.pending_buf_writes.clear();
        }
        ok
    }

    fn bind_inner(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        saw_tex_write: &mut bool,
        saw_bindless_buf_write: &mut bool,
    ) -> bool {
        self.last_bind_failure = None;
        list.begin_command();
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        // If a graphics pipeline enables stencil on a D32-demoted depth target,
        // promote the depth target back to full depth-stencil and rebind targets
        // before tables inspect resources and before selecting the matching PSO.
        if !compute
            && self.depth != 0
            && p.uses_stencil
            && crate::resource::mark_stencil_used(self.depth as This)
        {
            let handles = self.target_handles.clone();
            self.set_targets(list, &handles, self.depth_handle);
        }
        // Prepare descriptor tables and bindless heap views BEFORE binding
        // host heaps, root signatures, and PSO: `texture::alias` may run its
        // `CS_AliasRead` compute pass, which binds its own heap, compute root
        // signature, and PSO on `list`.
        // A draw of the far trees' stand-ins: the textures it reads keep a
        // larger size (`readable_resolved_in`, `resource::want_full`).
        STANDIN.set(!compute && p.stages.iter().any(|s| s.shader.standin));
        if !compute && tree_count_on() {
            tree_count(p.stages.iter().map(|s| s.shader.family).max().unwrap_or(0));
        }
        if compute && tree_count_on() {
            const WRITERS: [&str; 12] = [
                "55679a0547649d0b", // CS_Tree_BatchCull
                "89d08e561897d4e5", // CS_Tree_BatchCull_ImposterOnly
                "3b471c122be79b3e", // CS_BatchCullMeshlets
                "fc5e66f8f873d3bb", // CS_BatchCullMeshlets_Prev
                "4fb416369fc50b6e", // CS_BatchCullBatchCSMeshlets
                "9f017d9011377efa", // CS_BatchCullPreSkinnedMeshlets
                "9146291b38ea9ce1", // CS_BatchCullInitArgs
                "24317e785c8688e3", // CS_InitBatchCullDispatchArgs
                "c1488f485ad606fb", // CS_PackInstances
                "b83629b90cd2b7bc", // CS_AllocBatchCSCullOutput
                "91b10a73e48b2192", // CS_ClearCulledMeshletOffsets
                "1f32b2302bce7ce4", // CS_InitTotalCulledMeshlets
            ];
            // What the last of the chain's passes wrote, read back now that its dispatch is
            // recorded; then what this one will write, for the next bind.
            tree_chain_flush(list);
            if let Some(stage) = p.stages.iter().find(|s| {
                matches!(s.shader.hash.as_str(), "55679a0547649d0b" | "c1488f485ad606fb" | "4fb416369fc50b6e")
            }) {
                let roots = self.roots_ref(true);
                let mut views = Vec::new();
                for u in stage.translated().used.iter().filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Table) {
                    let wanted = match stage.shader.hash.as_str() {
                        "55679a0547649d0b" => matches!(u.lower_bound, 11 | 13),
                        _ => u.lower_bound == 8,
                    };
                    if wanted
                        && let Some(&Root::Table(t)) = roots.get(usize::from(u.slot))
                        && let Some(v) = crate::descriptor::view(t + u64::from(u.table_offset_dwords) * 4)
                        && let Some((shadow, a, l)) = crate::descriptor::host::buffer_copy(&v)
                    {
                        views.push((format!("{}:u{}", &stage.shader.hash[..8], u.lower_bound), shadow, a, l.min(0x10000)));
                    }
                }
                *TREE_CHAIN.lock().unwrap_or_else(|e| e.into_inner()) = views;
            }
            if let Some(stage) = p.stages.iter().find(|s| WRITERS.contains(&s.shader.hash.as_str())) {
                static LOGGED: std::sync::Mutex<Option<std::collections::HashSet<String>>> = std::sync::Mutex::new(None);
                let roots = self.roots_ref(true);
                let mut ranges = Vec::new();
                for u in stage.translated().used.iter().filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Table) {
                    if let Some(&Root::Table(t)) = roots.get(usize::from(u.slot))
                        && let Some(v) = crate::descriptor::view(t + u64::from(u.table_offset_dwords) * 4)
                        && let Some((_, a, l)) = crate::descriptor::host::buffer_copy(&v)
                    {
                        ranges.push(format!("u{}:{a:#x}+{l:#x}", u.lower_bound));
                    }
                }
                let line = format!("{} {}", stage.shader.hash, ranges.join(" "));
                let mut logged = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
                let set = logged.get_or_insert_with(Default::default);
                if set.len() < 200 && set.insert(line.clone()) {
                    tracing::info!("tree writer: {line}");
                }
            }
        }
        if compute && tree_lod_dump_on() && p.stages.iter().any(|s| s.shader.hash == "55679a0547649d0b") {
            let roots = self.roots_ref(true);
            if let (Some(&Root::Table(t4)), Some(&Root::Table(t5))) = (roots.first(), roots.get(1))
                && let Some(v20) = crate::descriptor::view(t4 + 688 * 4)
                && let Some((_, a20, l20)) = crate::descriptor::host::buffer_copy(&v20)
                && let Some(v105) = crate::descriptor::view(t5)
                && let Some((_, a105, l105)) = crate::descriptor::host::buffer_copy(&v105)
            {
                tree_lod_dump(a20, l20, a105, l105);
            }
        }
        if STANDIN.get() && standin_atlas_on() {
            static BOUND: std::sync::Mutex<Option<std::collections::HashSet<String>>> = std::sync::Mutex::new(None);
            let key: String = p.stages.iter().map(|s| s.shader.hash.as_str()).collect::<Vec<_>>().join(",");
            let mut bound = BOUND.lock().unwrap_or_else(|e| e.into_inner());
            if bound.get_or_insert_with(Default::default).insert(key.clone()) {
                tracing::info!(shaders = %key, "stand-in pipeline bound");
            }
        }
        let _ = crate::texture::take_compute_used();
        self.read_barriers.clear();
        self.copy_batch_dirty = false;
        let mut stages_made = std::mem::take(&mut self.stages_made_buf);
        stages_made.clear();
        let mut stage_ranges = [(0usize, 0usize); 4];
        let mut extra_ranges: Vec<(usize, usize)> = Vec::new();
        let mut needs_strides = false;
        for (stage_idx, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            STORES.set(t.stores);
            if STANDIN.get() {
                // The mid-distance stand-ins' atlas indices (`b25`), marked to
                // keep the larger size; logged with `VICTORY_STANDIN_ATLAS`.
                for u in t.used.iter().filter(|u| {
                    u.root == RootType::Table && u.kind == ResourceType::Cbv && u.lower_bound == 25
                }) {
                    if let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot))
                        && let Some(View::Constant(address, size)) =
                            crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                    {
                        standin_cbv_atlas(list, u.lower_bound, address, u64::from(size));
                    }
                }
            }
            let start = stages_made.len();
            self.tables_into(
                list,
                &t.used,
                &t.host.root_indexed_views,
                compute,
                &mut stages_made,
                saw_tex_write,
            );
            STORES.set(true);
            let end = stages_made.len();
            let made = &stages_made[start..end];
            if made.iter().any(|m| m.1 == u32::MAX) {
                self.stages_made_buf = stages_made;
                self.drop_read_barriers();
                self.flush_copy_batch(list);
                if crate::texture::take_compute_used() {
                    self.forget_host();
                }
                self.last_bind_failure = Some(DropReason::SlotExhaustion);
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            if stage.shader.ambient.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            if stage
                .root_srvs
                .iter()
                .any(|&(slot, _)| slot == victory_shader::emit::SLOT_STRIDES)
            {
                needs_strides = true;
                if t.stores || !write_skip() {
                    *saw_bindless_buf_write = true;
                }
            }
            if stage_idx < stage_ranges.len() {
                stage_ranges[stage_idx] = (start, end);
            } else {
                extra_ranges.push((start, end));
            }
        }
        self.flush_read_barriers(list);
        if self.copy_batch_dirty {
            self.keep_copy_batch(list);
            self.copy_batch_dirty = false;
        }
        let strides_gpu = if needs_strides {
            self.heap_buffers(list)
        } else {
            None
        };
        if !compute
            && self.depth != 0
            && list.twin_use(self.depth as This, false, self.depth_state != DEPTH_READ)
        {
            self.bump_tex();
        }
        let alias_pass = crate::texture::take_compute_used();
        if list.take_plane_bindings_dirty() {
            self.forget_host();
            self.host_heaps = [usize::MAX; 2];
            self.bind_targets(list);
            crate::draw::viewports(list, &self.viewports);
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
            if self.topology_set {
                self.set_topology(list, self.topology);
            }
        } else if alias_pass {
            self.forget_host();
        }
        if compute {
            // D3D12 forbids SetComputeRootSignature, SetComputeRoot*, and binding a compute PSO inside BeginRenderPass.
            list.end_render_pass();
            list.flush_pending_clears();
            list.flush_buffer_barriers();
        }
        let l = &list.list;
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let heaps: Vec<Option<ID3D12DescriptorHeap>> = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
                .map(|h| Some(h.heap.clone()))
                .collect();
            heaps.iter().flatten().for_each(|h| list.keep(h));
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        let pso = if !compute
            && self.depth != 0
            && crate::resource::is_demoted_d32(self.depth as This)
        {
            let Some(d32) = p.try_pso_for_d32() else {
                self.stages_made_buf = stages_made;
                self.last_bind_failure = Some(DropReason::MissingPso);
                return false;
            };
            d32
        } else {
            &p.pso
        };
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(pso) };
            self.host_pipeline = pso.as_raw() as usize;
            list.used_pipeline(&p.name);
            // The title may release the pipeline before it submits the list.
            list.keep(pso);
            list.keep(&p.root);
        }
        for (stage_idx, stage) in p.stages.iter().enumerate() {
            let (start, end) = if stage_idx < stage_ranges.len() {
                stage_ranges[stage_idx]
            } else {
                extra_ranges[stage_idx - stage_ranges.len()]
            };
            let made = &stages_made[start..end];
            let t = stage.translated();
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    self.stages_made_buf = stages_made;
                    self.last_bind_failure = Some(DropReason::OtherBind);
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                if writes {
                    *saw_bindless_buf_write = true;
                }
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                let mut stack = [0u32; 64];
                let mut heap_values = Vec::new();
                let values: &mut [u32] = if (dwords as usize) <= stack.len() {
                    &mut stack[..dwords as usize]
                } else {
                    heap_values.resize(dwords as usize, 0);
                    &mut heap_values
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match strides_gpu {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_TABLE_STRIDES {
                        // Ours: the shader inspects typed view kinds for its
                        // descriptor tables only (already mirrored by `tables`),
                        // so bind the strides buffer without sweeping the heap.
                        match strides_gpu.or_else(|| self.heap_strides(list)) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader inspects table view kinds without a view heap set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            self.stages_made_buf = stages_made;
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            self.stages_made_buf = stages_made;
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = self.root_view_memo(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    self.stages_made_buf = stages_made;
                    return false;
                }
            }
        }
        self.stages_made_buf = stages_made;
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            // Bound for unordered access, written or not.
            list.buffer_state(&s.buffer, crate::host::BUFFER_WRITE);
            if writes {
                s.gpu_writes(list, a, len, crate::host::WriteOrigin::RootUav);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                self.last_bind_failure = Some(DropReason::OtherBind);
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            self.pending_buf_writes.push(s.buffer.as_raw() as usize);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            self.last_bind_failure = Some(DropReason::OtherBind);
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let host_id = host.id();
        let key = (std::ptr::from_ref(heap) as usize, host_id, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = self.alloc_dynamic(heap, host, 1) else {
                    self.last_bind_failure = Some(DropReason::SlotExhaustion);
                    return false;
                };
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
            self.pending_buf_writes.push(s.buffer.as_raw() as usize);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            self.last_bind_failure = Some(DropReason::OtherBind);
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        let host_id = host.id();
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            host_id,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = self.alloc_dynamic(heap, host, 1) else {
                    self.last_bind_failure = Some(DropReason::SlotExhaustion);
                    return false;
                };
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
            list.buffer_state(&s.buffer, crate::host::BUFFER_READ);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        let host_id = host.id();
        // Stride buffers have aligned GPU addresses. Tag bit 0 so it is
        // distinct per host heap and distinct from aligned guest pointers.
        if !list.first_use(gpu as usize | 1) {
            return Some(gpu);
        }
        if crate::host::aside::on() && crate::host::aside::sweep_first() {
            list.picks_from(host_id);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        let frame = crate::frame::current();
        if crate::host::aside::on() {
            if !claim_heap_buffer_frame(host_id, frame) {
                return Some(gpu);
            }
            let backing = heap.backing();
            list.refreshes_coming(host_id, move || {
                let Some(host) = backing.host() else {
                    return Vec::new();
                };
                if host.id() != host_id {
                    return Vec::new();
                }
                heap_buffer_pass(&backing, host, frame)
            });
        } else {
            let Some(refreshes) = heap_buffer_pass_if_needed(heap, host, frame) else {
                return Some(gpu);
            };
            for (shadow, from, to) in refreshes {
                shadow.refresh(list, from, to - from);
            }
        }
        self.heap_textures(list, heap, host);
        Some(gpu)
    }

    /// The GPU address of the bound view heap's stride/kind table without
    /// running the bindless heap buffer/texture sweep (for shaders that only
    /// inspect descriptors already mirrored via their descriptor tables).
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Distinct from `heap_buffers`'s `ONCE` (`usize::MAX - 0x5e`).
        const ONCE: usize = usize::MAX - 0x5d;
        if list.first_use(ONCE)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    const MIN_TEXTURE_PROGRESS: usize = 16;

    fn bindless_pressure_interval_ms(hard_pressure: bool) -> u64 {
        if hard_pressure { 250 } else { 500 }
    }

    fn bindless_reclaim_scan_limit(hard_pressure: bool) -> usize {
        if hard_pressure { 512 } else { 256 }
    }

    fn bindless_evict_budget(critical_now: bool, _overshoot: u64) -> (u64, u64) {
        if critical_now {
            (120u64, 96u64 << 20)
        } else {
            (120u64, 64u64 << 20)
        }
    }

    fn texture_upload_time_exceeded(
        room: bool,
        uploaded_this_frame: usize,
        upload_elapsed: std::time::Duration,
        remaining: std::time::Duration,
        span: std::time::Duration,
        scans_past_cap: usize,
    ) -> bool {
        if upload_elapsed < remaining {
            return false;
        }
        if !room || uploaded_this_frame >= Self::MIN_TEXTURE_PROGRESS {
            return true;
        }
        let safety_cap = remaining
            .max(span)
            .max(std::time::Duration::from_millis(8))
            .saturating_mul(2);
        scans_past_cap >= 128 || upload_elapsed >= safety_cap
    }

    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        let tex_started = std::time::Instant::now();
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        /// Bytes of texture memory staged per frame.
        // `VICTORY_TEXTURE_STAGE_MB` (or `VICTORY_TEXTURE_QUEUE_MB`) sets it, 1024 by
        // default: at 3-4 fps the fork's 192 left thousands of textures waiting for minutes.
        static PER_FRAME_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let per_frame: u64 = *PER_FRAME_MB.get_or_init(|| {
            texture_stage_setting("VICTORY_TEXTURE_STAGE_MB", "VICTORY_TEXTURE_QUEUE_MB", 1024)
        }) << 20;
        #[derive(Default)]
        struct Budget {
            frame: u64,
            bytes: u64,
            elapsed: std::time::Duration,
            uploaded: usize,
            deferred: bool,
            settled_epoch: Option<u64>,
        }
        static BUDGET: std::sync::Mutex<Option<Budget>> = std::sync::Mutex::new(None);
        use crate::profiler::Metric;
        let diag = crate::profiler::stream_diag();
        let note = |metric, value| { if diag { crate::profiler::add(metric, value); } };
        let Ok(mut budget) = BUDGET.try_lock() else {
            note(Metric::StreamBusy, 1);
            return;
        };
        let frame = crate::frame::current();
        if budget.as_ref().is_none_or(|budget| budget.frame != frame) {
            *budget = Some(Budget { frame, ..Budget::default() });
        }
        let budget = budget.as_mut().unwrap();
        if budget.deferred {
            note(Metric::StreamDeferred, 1);
            return;
        }
        let queue_epoch = host.texture_queue_epoch();
        if budget.settled_epoch == Some(queue_epoch)
            && !crate::descriptor::host::has_remapped_or_reshown()
        {
            note(Metric::StreamSettled, 1);
            return;
        }
        note(Metric::StreamPass, 1);
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        let memory = crate::host::host().and_then(|h| h.video_memory());
        let mut room = crate::resource::room(memory);
        let mut since_asked = 0u64;
        let mut refused = 0;
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again. Throttle the full heap sweep
        // to every 4 frames while `!room` so blocked frames do not burn 40 ms
        // re-scanning already queued slots.
        host.texture_slots_remapped(frame);
        host.texture_views_remade();
        if room {
            host.texture_slots_waiting(frame);
        }
        if room || frame.is_multiple_of(4) {
            host.texture_sweep(heap, frame);
        }
        // Re-queue previously evicted live slots whenever VRAM is not critical so
        // evicted textures always recover instead of staying permanently missing.
        if room && (!crate::residency::vram_critical() || crate::residency::igpu_texture_allowance()) {
            host.requeue_evicted_bindless(frame, 256);
        }
        let (due, census) = host.texture_slots_due_classified(frame, 4096);
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Under 8 GB VRAM pressure, first reclaim dead, stale, or unmapped
        // bindless slots still pinned by `HostHeap.kept[]`. If headroom stays
        // pressured/full afterward, proactively evict older heavy world textures
        // (`>= VICTORY_BINDLESS_EVICT_MIN_KB`, leaving small textures, UI, LUTs,
        // 3D volumes, arrays, and lightmaps untouched).
        let unjam = crate::residency::tex_unjam_enabled();
        // (An iGPU's textures within their allowance are not evicted for the
        // ceiling: `igpu_texture_allowance`.)
        let vram_critical = crate::residency::vram_critical() && !crate::residency::igpu_texture_allowance();
        let vram_pressured = crate::residency::vram_pressured();
        let hard_pressure = !room || vram_critical;
        let pool_blocked_recent = unjam && crate::residency::pool_gate_recently_blocked(2_000);
        if hard_pressure || vram_pressured || pool_blocked_recent {
            static LAST_ROTATE_MS: AtomicU64 = AtomicU64::new(0);
            static FALLBACK_PHASE: AtomicU64 = AtomicU64::new(0);
            let now_ms = crate::host::now_ms();
            let prev = LAST_ROTATE_MS.load(Ordering::Relaxed);
            let interval_ms = Self::bindless_pressure_interval_ms(hard_pressure);
            if now_ms.saturating_sub(prev) >= interval_ms
                && LAST_ROTATE_MS
                    .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
            {
                let reclaim_scan = Self::bindless_reclaim_scan_limit(hard_pressure);
                let (reclaimed_slots, reclaimed_bytes) = host.reclaim_stale_bindless(heap, reclaim_scan);
                let mut idle_cleaned = false;
                if reclaimed_slots > 0 || hard_pressure {
                    crate::resource::let_go_idle();
                    idle_cleaned = true;
                    crate::pool::room(memory);
                }
                let fresh_mem = if reclaimed_slots > 0 || hard_pressure || pool_blocked_recent {
                    crate::host::host().and_then(|h| h.video_memory())
                } else {
                    memory
                };
                if reclaimed_slots > 0 || hard_pressure || pool_blocked_recent {
                    crate::residency::refresh(fresh_mem);
                    room = crate::resource::room(fresh_mem);
                }
                if !hard_pressure {
                    let (evicted_slots, evicted_bytes) =
                        if pool_blocked_recent && reclaimed_bytes < (16 << 20) {
                            let res = host.evict_bindless_lru(heap, frame, 180, 32 << 20, 32);
                            if res.0 > 0 {
                                if !idle_cleaned {
                                    crate::resource::let_go_idle();
                                }
                                crate::pool::room(fresh_mem);
                                let after_mem = crate::host::host().and_then(|h| h.video_memory());
                                crate::residency::refresh(after_mem);
                                room = crate::resource::room(after_mem);
                            }
                            res
                        } else {
                            (0, 0)
                        };
                    if reclaimed_slots > 0 || evicted_slots > 0 {
                        static LOGGED: AtomicU64 = AtomicU64::new(0);
                        let n = LOGGED.fetch_add(1, Ordering::Relaxed);
                        if n < 5 || n.is_multiple_of(30) {
                            tracing::info!(
                                frame,
                                reclaimed_slots,
                                reclaimed_mib = reclaimed_bytes >> 20,
                                evicted_slots,
                                evicted_mib = evicted_bytes >> 20,
                                waiting = census[0],
                                "reclaimed bindless textures to relieve soft VRAM pressure"
                            );
                        }
                    }
                } else {
                    let critical_now = !room
                        || (crate::residency::vram_critical() && !crate::residency::igpu_texture_allowance());
                    let overshoot = crate::resource::texture_budget_bytes().map_or(0, |budget| {
                        crate::resource::KINDS[1]
                            .load(Ordering::Relaxed)
                            .saturating_add(crate::tiles::given_total())
                            .saturating_sub(budget)
                    });
                    let (min_age, tick_target) = Self::bindless_evict_budget(critical_now, overshoot);
                    let (evicted_slots, evicted_bytes) =
                        if critical_now && reclaimed_bytes < tick_target / 2 {
                            const MAX_EVICT_SLOTS_PER_TICK: usize = 64;
                            let mut res = host.evict_bindless_lru(
                                heap,
                                frame,
                                min_age,
                                tick_target,
                                MAX_EVICT_SLOTS_PER_TICK,
                            );
                            if critical_now && res.0 == 0 {
                                let phase = FALLBACK_PHASE.fetch_add(1, Ordering::Relaxed);
                                let base_min = crate::resource::bindless_evict_min_bytes();
                                let (fb_age, fb_min) = if phase.is_multiple_of(2) {
                                    (90, base_min.min(128 << 10))
                                } else {
                                    (120, base_min.min(64 << 10))
                                };
                                res = host.evict_bindless_lru_with_min_bytes(
                                    heap,
                                    frame,
                                    fb_age,
                                    tick_target,
                                    MAX_EVICT_SLOTS_PER_TICK,
                                    fb_min,
                                );
                            }
                            if res.0 > 0 {
                                if !idle_cleaned {
                                    crate::resource::let_go_idle();
                                }
                                crate::pool::room(fresh_mem);
                                let after_mem = crate::host::host().and_then(|h| h.video_memory());
                                crate::residency::refresh(after_mem);
                                room = crate::resource::room(after_mem);
                            }
                            res
                        } else {
                            (0, 0)
                        };
                    if reclaimed_slots > 0 || evicted_slots > 0 {
                        static LOGGED: AtomicU64 = AtomicU64::new(0);
                        let n = LOGGED.fetch_add(1, Ordering::Relaxed);
                        if n < 5 || n.is_multiple_of(30) {
                            tracing::info!(
                                frame,
                                reclaimed_slots,
                                reclaimed_mib = reclaimed_bytes >> 20,
                                evicted_slots,
                                evicted_mib = evicted_bytes >> 20,
                                waiting = census[0],
                                "reclaimed bindless textures to relieve VRAM pressure"
                            );
                        }
                    }
                }
            }
        }
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per frame: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            texture_stage_setting("VICTORY_TEXTURE_STAGE_MS", "VICTORY_TEXTURE_QUEUE_MS", 1000)
        }));
        // Adaptive catch-up keyed to total queue backlog (`census[1]`): burst during
        // initial scene load (>= 12k due -> 32 ms, >= 6k -> 16 ms), then hold steady-state
        // streaming strictly at `VICTORY_TEXTURE_STAGE_MS` (8 ms) so cutscenes/gameplay
        // never burn 50 ms/frame on normal ~3-4k streaming churn.
        let total_due = if unjam {
            crate::descriptor::host::last_active_due()
        } else {
            census[1]
        };
        let span = if total_due >= 10_000 {
            span.max(std::time::Duration::from_millis(32))
        } else if total_due >= 4_000 {
            span.max(std::time::Duration::from_millis(16))
        } else {
            span
        };
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_some_and(|v| v != "0"));
        let (per_frame, span) = if catchup && due.len() >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // 128 MB a frame paces an 8 GB card's PCIe copies. An integrated
        // GPU's staging is a copy within system RAM: at ~1 fps the cap left
        // 30,000 textures waiting for minutes (Meteor Lake run log §5.17).
        // Memory pressure still lowers it (`prefetch_limit`).
        let base_cap = if crate::residency::is_8gb_class() && !crate::residency::is_integrated() {
            per_frame.min(128 << 20)
        } else {
            per_frame
        };
        // An iGPU is past its (low) ceiling all the time: what slows its
        // textures is the real end of its memory. At the critical 16 MB a
        // frame, counted at the textures' full size, 20-60 went up a frame
        // and 30,000 waited for minutes (run log 5.33).
        let (pressed, critical) = if crate::residency::is_integrated() {
            (crate::residency::starved(), crate::residency::starved())
        } else {
            (
                crate::residency::pressured() || crate::residency::vram_pressured(),
                crate::residency::vram_critical(),
            )
        };
        let per_frame = crate::residency::prefetch_limit(
            base_cap,
            pressed,
            crate::residency::critical_commit() || critical,
            crate::residency::limited_host_ram(),
            crate::texture::live_staging_bytes(),
        );
        struct ProbeTimer<'a>(&'a mut std::time::Duration, Option<std::time::Instant>);
        impl Drop for ProbeTimer<'_> {
            fn drop(&mut self) {
                if let Some(started) = self.1 {
                    *self.0 += started.elapsed();
                }
            }
        }
        HEAP_TEXTURES_BREAKDOWN[2].fetch_add(tex_started.elapsed().as_micros() as u64, Ordering::Relaxed);
        let remaining = span.saturating_sub(budget.elapsed);
        let upload_started = std::time::Instant::now();
        if diag {
            STREAM_QUEUE[6].store(span.as_millis() as u64, Ordering::Relaxed);
            STREAM_QUEUE[7].store(per_frame, Ordering::Relaxed);
            STREAM_QUEUE[8].store(frame, Ordering::Relaxed);
            note(Metric::StreamSetupUs, (upload_started-tex_started).as_micros() as u64);
        }
        let mut visited = 0;
        let mut scans_past_cap = 0usize;
        let mut pool_blocked = 0u32;
        let probe_cap = span / 4;
        let mut probe_elapsed = std::time::Duration::ZERO;
        let mut probes_skipped = false;
        let due_len = due.len();
        for (index, write, is_probe) in due {
            let upload_elapsed = upload_started.elapsed();
            if budget.bytes >= per_frame
                || Self::texture_upload_time_exceeded(
                    room,
                    budget.uploaded,
                    upload_elapsed,
                    remaining,
                    span,
                    scans_past_cap,
                )
            {
                note(if budget.bytes >= per_frame { Metric::StreamByteCap } else { Metric::StreamTimeCap }, 1);
                budget.deferred = true;
                break;
            }
            visited += 1;
            if upload_elapsed >= remaining {
                scans_past_cap += 1;
            }
            if is_probe && probe_elapsed >= probe_cap {
                note(Metric::StreamProbeSkip, 1);
                probes_skipped = true;
                continue;
            }
            let _probe_timer = ProbeTimer(
                &mut probe_elapsed,
                is_probe.then(std::time::Instant::now),
            );
            let mut mark = std::time::Instant::now();
            if index >= host.count() {
                continue;
            }
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            if let Some((at, len, print, looks, uploaded)) = host.texture_slot_checked(index) {
                let t0 = std::time::Instant::now();
                let same = crate::texture::fingerprint(at, len) == print;
                upload_phase(0, t0);
                if same {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                        Some(wait) => {
                            host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks + 1, uploaded)
                        }
                        None => host.texture_slot_done(index, write, None),
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    tracing::warn!(
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            lap(6, &mut mark);
            let Some(handle) = heap.handle(index) else {
                continue;
            };
            // Check residency before `VirtualQuery` (`mapped_bytes`) when `!room` so
            // full-budget frames do not burn 40 ms probing non-resident queued slots.
            let already_resident = host.texture_slot_made_from(index, handle);
            if !room && !already_resident {
                refused += 1;
                if refused > 64 {
                    break;
                }
                continue;
            }
            let Some(raw_view) = crate::descriptor::view(handle) else {
                if !crate::residency::admit_texture_pass(already_resident) {
                    note(Metric::StreamAdmission, 1);
                    break;
                }
                let _ = host.mirror(index, handle, true);
                host.texture_slot_done(index, write, None);
                continue;
            };
            lap(7, &mut mark);
            let mut partly = None;
            let mut placed_mapped: Option<(u64, u64)> = None;
            if let View::Placed(false, resource, desc) = &raw_view
                && resource[0] != 1
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                // Of the mips the view shows: what lies behind them is
                // another texture's.
                let len =
                    crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc))
                        .unwrap_or(1);
                let start = diag.then(std::time::Instant::now);
                let t0 = std::time::Instant::now();
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                upload_phase(1, t0);
                if let Some(start) = start { note(Metric::StreamMappedUs, start.elapsed().as_micros() as u64); }
                if mapped == 0 {
                    note(Metric::StreamUnmapped, 1);
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go after `AWAY_MS`.
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                host.texture_slot_here(index);
                placed_mapped = Some((mapped, len));
                if mapped < len {
                    if mapped <= host.texture_slot_mapped(index) {
                        note(Metric::StreamPartialWait, 1);
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            lap(8, &mut mark);
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let View::Shader(object, _) = &raw_view
                && crate::resource::buffer_bytes(*object as This).is_none()
                && !crate::resource::title_fills(*object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            // Gate new host texture creation / staging on pareto-residency commit &
            // VRAM reserve after `mapped == 0` reclamation has run.
            if !crate::residency::admit_texture_pass(already_resident) {
                note(Metric::StreamAdmission, 1);
                break;
            }
            let _ = crate::residency::take_staging_deferred();
            let _ = crate::residency::take_pool_block_deferred();
            let placed = crate::descriptor::host::placed_texture(&raw_view);
            if crate::residency::take_staging_deferred() || crate::residency::upload_refused() {
                note(Metric::StreamStageBlock, 1);
                host.texture_slot_later(index, write, frame, most);
                break;
            }
            if unjam && crate::residency::take_pool_block_deferred() {
                note(Metric::StreamStageBlock, 1);
                host.texture_slot_later(index, write, frame, most);
                refused += 1;
                pool_blocked += 1;
                if pool_blocked >= 32 {
                    break;
                }
                continue;
            }
            lap(9, &mut mark);
            let resource = match placed.as_ref().or(Some(&raw_view)) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    let _ = host.mirror(index, handle, true);
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            lap(14, &mut mark);
            let title_fills = crate::resource::host_resource(resource)
                .as_ref()
                .is_some_and(crate::texture::title_written);
            lap(15, &mut mark);
            if crate::residency::take_staging_deferred() || crate::residency::upload_refused() {
                note(Metric::StreamStageBlock, 1);
                host.texture_slot_later(index, write, frame, most);
                break;
            }
            if unjam && crate::residency::take_pool_block_deferred() {
                note(Metric::StreamStageBlock, 1);
                host.texture_slot_later(index, write, frame, most);
                refused += 1;
                pool_blocked += 1;
                if pool_blocked >= 32 {
                    break;
                }
                continue;
            }
            if !title_fills {
                // a render target, a depth or unordered access texture: the host's own
                let _ = host.mirror(index, handle, true);
                host.texture_slot_done(index, write, None);
                lap(16, &mut mark);
                continue;
            }
            lap(17, &mut mark);
            // Prefer the actual resident host copy size (including `Tiled` given bytes)
            // so dropped mips do not consume 4x-16x phantom budget and tiled textures
            // never bypass budget accounting with `bytes == 0`.
            let reserve = crate::resource::made_copy(resource)
                .map(|c| c.resident_bytes())
                .filter(|&b| b > 0)
                // Not made yet: the size it will be made at, not the title's.
                .or_else(|| crate::resource::planned_copy_bytes(resource))
                .unwrap_or(0);
            lap(10, &mut mark);
            if Self::texture_upload_time_exceeded(
                room,
                budget.uploaded,
                upload_started.elapsed(),
                remaining,
                span,
                scans_past_cap,
            ) {
                note(Metric::StreamTimeCap, 1);
                budget.deferred = true;
                break;
            }
            // Skip an oversized texture when remaining budget still fits smaller ones.
            if budget.bytes != 0 && reserve > per_frame.saturating_sub(budget.bytes) {
                note(Metric::StreamOversize, 1);
                continue;
            }
            budget.bytes = budget.bytes.saturating_add(reserve);
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            if tabled {
                crate::texture::upload_again(resource);
            }
            let placed_first = match placed.as_ref().unwrap_or(&raw_view) {
                View::Shader(_, Some(desc)) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let ahead_enq = if !tabled
                && crate::texture::ahead::on()
                && let Some(words) = crate::descriptor::record_at_direct(handle)
            {
                let key = u64::from(words[2]) << 32 | u64::from(words[1]);
                let backing = heap.backing();
                host.mark_pending_publish(index, key);
                let enq = crate::texture::ahead::enqueue(resource, placed_first, move |ok| {
                    if let Some(h) = backing.host() {
                        if ok {
                            let _ = h.publish_uploaded_words(index, handle, words);
                        } else {
                            h.cancel_pending_publish(index, key);
                        }
                    }
                });
                if enq.is_none() {
                    host.release_pending_publish(index, key);
                }
                enq
            } else {
                None
            };
            lap(11, &mut mark);
            let (staged_mem, bytes, whole, pool_block) = if let Some(enq) = ahead_enq {
                HEAP_TEXTURES_BREAKDOWN[0].fetch_add(1, Ordering::Relaxed);
                let staged_mem = enq.staged_mem.map(|(at, len)| (at as u64, len as u64));
                let (bytes, whole) = match placed_mapped {
                    Some((mapped, len)) => (enq.bytes, mapped >= len),
                    None => (enq.bytes, enq.whole),
                };
                (staged_mem, bytes, whole, enq.pool_block)
            } else {
                HEAP_TEXTURES_BREAKDOWN[1].fetch_add(1, Ordering::Relaxed);
                let _ = crate::residency::take_staging_deferred();
                let _ = crate::residency::take_pool_block_deferred();
                crate::texture::SPECULATIVE.with(|s| s.set(true));
                let t0 = std::time::Instant::now();
                // Not a stand-in draw's read, whatever draw this pass runs in.
                let standin = STANDIN.replace(false);
                readable_resolved(list, sampled.kind, placed.as_ref(), &raw_view);
                STANDIN.set(standin);
                upload_phase(2, t0);
                crate::texture::SPECULATIVE.with(|s| s.set(false));
                // A deferred or OOM-refused staging allocation leaves this slot due
                // so it retries once commit/VRAM headroom recovers, without exposing
                // unuploaded placed-pool mips in the live descriptor heap.
                if crate::residency::take_staging_deferred() || crate::residency::upload_refused() {
                    note(Metric::StreamStageBlock, 1);
                    budget.bytes = budget.bytes.saturating_sub(reserve);
                    break;
                }
                if unjam && crate::residency::take_pool_block_deferred() {
                    note(Metric::StreamStageBlock, 1);
                    budget.bytes = budget.bytes.saturating_sub(reserve);
                    host.texture_slot_later(index, write, frame, most);
                    refused += 1;
                    pool_blocked += 1;
                    if pool_blocked >= 32 {
                        break;
                    }
                    continue;
                }
                // Publish the host SRV only after the GPU `CopyTextureRegion` finishes
                // so in-flight frames and earlier command lists never sample uncopied
                // recycled pool VRAM or uncopied higher mips.
                let t0 = std::time::Instant::now();
                let view = mirror_or_defer_texture_resolved(
                    list,
                    heap,
                    host,
                    index,
                    handle,
                    placed.as_ref(),
                    &raw_view,
                );
                upload_phase(3, t0);
                // A texture view the host refuses removes the device: name it.
                static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !GONE.load(Ordering::Relaxed)
                    && let Some(why) = crate::descriptor::host::device_removed()
                {
                    GONE.store(true, Ordering::Relaxed);
                    let text: String = format!("{view:?}").chars().take(300).collect();
                    tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                    crate::host::log_removal_context();
                    break;
                }
                // If a `Tiled` texture still has no GPU-populated tiles (`first_shown().is_none()`)
                // and was neither deferred onto this list nor published, keep it due in
                // `TextureQueue` instead of unstaging and dropping it as `done`.
                let unshown_tiled = crate::resource::made_copy(resource)
                    .and_then(|c| c.tiled.as_ref().map(|t| t.first_shown().is_none()))
                    .unwrap_or(false);
                if unshown_tiled
                    && !host.has_pending_publish(index)
                    && !host.texture_slot_made_from(index, handle)
                {
                    note(Metric::StreamTiledWait, 1);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                let staged_mem = crate::texture::staged_memory(resource);
                let (bytes, whole) = match placed_mapped {
                    Some((mapped, len)) => (staged_mem.map_or(0, |(_, size)| size), mapped >= len),
                    None => crate::texture::staged(resource).unwrap_or((0, true)),
                };
                let pool_block = crate::resource::made_copy(resource).and_then(|c| c.pool_block);
                (staged_mem, bytes, whole, pool_block)
            };
            lap(12, &mut mark);
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            let memory_span = if again.is_none() && heap_recheck() {
                match (staged_mem, placed_mapped) {
                    (Some((at, size)), Some((_, len))) => Some((at, len.min(size))),
                    (other, _) => other,
                }
            } else {
                None
            };
            crate::texture::unstage(resource);
            host.note_bindless_uploaded_in_block(index, frame, bytes, pool_block);
            budget.uploaded += 1;
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            since_asked = since_asked.saturating_add(bytes);
            if since_asked >= 8 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            match memory_span {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let t0 = std::time::Instant::now();
                    let print = crate::texture::fingerprint(at, len);
                    upload_phase(4, t0);
                    host.texture_slot_recheck(index, write, frame + RECHECK_FRAMES[0], (at, len), print, 0, frame);
                }
                None => host.texture_slot_done(index, write, again),
            }
            lap(13, &mut mark);
        }
        // Charge only `upload_elapsed` against `budget.elapsed` so heavy sweep/reclaim
        // work during scene transitions never starves texture uploads to 0.
        let upload_elapsed = upload_started.elapsed();
        let total_elapsed = tex_started.elapsed();
        note(Metric::StreamSelected, due_len as u64);
        note(Metric::StreamVisited, visited);
        note(Metric::StreamNoRoom, refused as u64);
        note(Metric::StreamServeUs, upload_elapsed.as_micros() as u64);
        budget.elapsed += upload_elapsed;
        budget.deferred |= budget.bytes >= per_frame || budget.elapsed >= span;
        if !budget.deferred && !probes_skipped && due_len < 4096 {
            budget.settled_epoch = Some(host.texture_queue_epoch());
        } else {
            budget.settled_epoch = None;
        }
        crate::profiler::add(
            crate::profiler::Metric::TexUploadUs,
            total_elapsed.as_micros() as u64,
        );
        crate::profiler::add(crate::profiler::Metric::TexRefused, refused as u64);
        upload_phase(5, upload_started);
        log_upload_phases();
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    fn trace_targets_summary(&self) -> Option<String> {
        if !crate::pipeline::precompiled::trace_enabled() {
            return None;
        }
        let rts: Vec<i32> = self
            .bound_rtvs
            .iter()
            .map(|(tex, desc)| {
                desc.map(|d| d.Format.0)
                    .or_else(|| tex.as_ref().map(|r| unsafe { r.GetDesc() }.Format.0))
                    .unwrap_or(0)
            })
            .collect();
        let dsv = self
            .bound_dsv
            .as_ref()
            .and_then(|(tex, desc)| {
                desc.map(|d| d.Format.0)
                    .or_else(|| Some(unsafe { tex.GetDesc() }.Format.0))
            })
            .unwrap_or(0);
        let samp = self
            .bound_rtvs
            .iter()
            .find_map(|(tex, _)| tex.as_ref().map(|r| unsafe { r.GetDesc() }.SampleDesc.Count))
            .or_else(|| {
                self.bound_dsv
                    .as_ref()
                    .map(|(tex, _)| unsafe { tex.GetDesc() }.SampleDesc.Count)
            })
            .unwrap_or(0);
        Some(format!(
            "topo={} nrt={} rt={rts:?} dsv={dsv} samp={samp}",
            self.topology,
            rts.len()
        ))
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        let _encode_timer = EncodeTimer::start();
        #[cfg(windows)]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            record_dropped_reason(DropReason::SkippedPso);
            crate::pipeline::note_trace_drop(self.pipeline as This, false, "skipped_pso", || None);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            record_dropped_reason(DropReason::BuilderOff);
            crate::pipeline::note_trace_drop(self.pipeline as This, false, "builder_off", || None);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            record_dropped_reason(DropReason::MissingPso);
            crate::pipeline::note_trace_drop(self.pipeline as This, false, "missing_pso", || None);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            record_dropped_reason(DropReason::Other);
            crate::pipeline::note_trace_drop(self.pipeline as This, true, "not_compute", || None);
            return;
        }
        // §5.9: a shader that takes the address of a ray-tracing structure
        // while the structure builder is off would walk memory nothing
        // built. The name-based guard (`make::match_left_out`) misses some;
        // this catches them by what they read.
        if self.reads_unbuilt_structure(p) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            self.note_rt_drop(p, false);
            return;
        }
        let may_write = !write_skip() || p.stages.iter().any(|stage| stage.translated().stores);
        if may_write {
            self.window = None;
            self.buffers_written(BatchClose::DispatchWrite);
        }
        if !self.bind(list, p, true) {
            if !may_write {
                self.window = None;
                self.close_batch(BatchClose::BindFailed);
                self.bump_base();
            }
            let reason = self.last_bind_failure.take().unwrap_or(DropReason::OtherBind);
            record_dropped_reason(reason);
            crate::pipeline::note_trace_drop(
                self.pipeline as This,
                true,
                match reason {
                    DropReason::SlotExhaustion => "slot_exhaustion",
                    DropReason::MissingPso => "missing_d32",
                    _ => "bind_failed",
                },
                || None,
            );
            #[cfg(feature = "diagnostics")]
            match reason {
                DropReason::SlotExhaustion => {
                    crate::pipeline::note_why("dynamic descriptor slots exhausted".to_owned());
                }
                DropReason::MissingPso | DropReason::SkippedPso => {
                    crate::pipeline::note_drop(self.pipeline as This);
                }
                _ => {}
            }
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_off("one of its dispatches could not be bound");
            }
            return;
        }
        list.end_render_pass();
        list.flush_pending_clears();
        list.flush_buffer_barriers();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        list.record_op(crate::host::ListOp::Dispatch { x, y, z });
        let gpu_ev = list.prof_gpu_begin(p.prof_key);
        match group_base(p) {
            Some((param, dword)) if x > crate::indirect::PART => {
                // More than the host runs in one dimension: in parts.
                // SAFETY: an open list with everything set; the parameter
                // and dword are the pipeline's.
                unsafe {
                    let mut base = 0;
                    while base < x {
                        let groups = (x - base).min(crate::indirect::PART);
                        list.list.SetComputeRoot32BitConstant(param, base, dword);
                        list.note_dred(|| format!("dispatch {groups}x{y}x{z} base={base} {}", p.name));
                        list.list.Dispatch(groups, y, z);
                        base += crate::indirect::PART;
                    }
                    list.list.SetComputeRoot32BitConstant(param, 0, dword);
                }
            }
            // SAFETY: an open list with everything set.
            _ => {
                list.note_dred(|| format!("dispatch {x}x{y}x{z} {}", p.name));
                unsafe { list.list.Dispatch(x, y, z) };
            }
        }
        list.prof_gpu_end(gpu_ev);
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        crate::pipeline::note_trace_exec(self.pipeline as This, crate::frame::current(), || None);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on()
            && self.ambient(list, p, role)
        {
            if !may_write {
                self.window = None;
                self.buffers_written(BatchClose::DispatchWrite);
            }
            self.bump_tex();
            self.bump_buf();
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, RADIANCE, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let Some(heap) = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten()
        else {
            return false;
        };
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind
                    && u.root == RootType::Table
                    && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let resource = match crate::descriptor::view(table + u64::from(offset) * 4)? {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            Some((desc, heap.gpu_handle((start + offset * 4) / 32)))
        };
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
        };
        let image = entry(ResourceType::Uav, at);
        let depth = match role {
            Role::Resolve => entry(ResourceType::Srv, DEPTH),
            Role::Radiance | Role::Air => image,
        };
        let (Some((of, image)), Some((seen, depth))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            return false;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format
            || (seen.Width, seen.Height) != (of.Width, of.Height)
            || volume != (role == Role::Air)
        {
            once!(
                ?role,
                format = of.Format.0,
                "no stand-in for the indirect light: another image"
            );
            return false;
        }
        crate::ambient::after(
            list,
            role,
            &Views {
                image,
                depth,
                size: [of.Width as u32, of.Height],
                slices: u32::from(of.DepthOrArraySize),
            },
        )
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        text
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        let _encode_timer = EncodeTimer::start();
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        self.last_bind_failure = None;
        let prepared = if mesh_test() != 1 && mesh_kept(self.pipeline) {
            self.prepare_for(list, false, true)
        } else {
            self.last_bind_failure = Some(DropReason::SkippedPso);
            None
        };
        let ran = if let Some(hp) = prepared
            && let Some(l6) = list.list6.as_ref()
        {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("mesh {x}"), false));
            self.mesh_scissor(list, true);
            list.note_dred(|| format!("mesh {x} {}", hp.name));
            self.begin_render_pass_for_draw(list);
            let gpu_ev = list.prof_gpu_begin(hp.prof_key);
            // SAFETY: an open list with everything set.
            unsafe { l6.DispatchMesh(x, 1, 1) };
            list.prof_gpu_end(gpu_ev);
            list.note_dred_done();
            self.mesh_scissor(list, false);
            DRAWN.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        };
        if ran {
            crate::pipeline::note_trace_exec(self.pipeline as This, crate::frame::current(), || {
                self.trace_targets_summary()
            });
            self.drew(prepared);
        } else {
            let reason = self.last_bind_failure.take().unwrap_or(DropReason::Other);
            let bind_fail = !matches!(reason, DropReason::MissingPso | DropReason::SkippedPso | DropReason::BuilderOff);
            crate::pipeline::note_trace_drop(
                self.pipeline as This,
                bind_fail,
                match reason {
                    DropReason::MissingPso => "missing_pso",
                    DropReason::SkippedPso => "skipped_pso",
                    DropReason::BuilderOff => "builder_off",
                    DropReason::SlotExhaustion => "slot_exhaustion",
                    DropReason::OtherBind => "bind_failed",
                    DropReason::Other => "mesh_other",
                },
                || self.trace_targets_summary(),
            );
            record_dropped_reason(reason);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline, reason);
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn entry_begin(&mut self, host_id: u64, handle: u64, kind: ResourceType) -> EntryMemo {
        self.entry_begin_checked(host_id, handle, kind, true)
    }

    fn entry_begin_checked(
        &mut self,
        host_id: u64,
        handle: u64,
        kind: ResourceType,
        can_skip: bool,
    ) -> EntryMemo {
        if table_memo() == 0 || kind == ResourceType::Uav {
            return EntryMemo::Off;
        }
        let Some(words) = crate::descriptor::record_at_direct(handle) else {
            return EntryMemo::Off;
        };
        self.entry_begin_words(host_id, handle, words, kind, can_skip)
    }

    fn entry_begin_words(
        &mut self,
        host_id: u64,
        handle: u64,
        words: [u32; 3],
        kind: ResourceType,
        can_skip: bool,
    ) -> EntryMemo {
        let mode = table_memo();
        if mode == 0 || kind == ResourceType::Uav {
            return EntryMemo::Off;
        }
        self.ensure_epochs();
        let tested = TESTED_DEPTH.get();
        let key: EntryKey = (host_id, handle, words, kind, STORES.get(), tested.0);
        TABLE_MEMO_STATS[0].fetch_add(1, Ordering::Relaxed);
        let (hit, hit_epoch, depth_hit) = match self.entry_memo.get(&key).copied() {
            Some((e, depth, seen))
                if e == self.seen_epoch(seen) && self.copy_stands(seen) =>
            {
                (true, e, depth)
            }
            _ => (false, 0, false),
        };
        if hit {
            TABLE_MEMO_STATS[1].fetch_add(1, Ordering::Relaxed);
            if mode == 1 && can_skip {
                if depth_hit {
                    TESTED_DEPTH.set((tested.0, true));
                }
                return EntryMemo::Skip;
            }
        }
        TESTED_DEPTH.set((tested.0, false));
        EntryMemo::Do {
            key,
            hit,
            epoch: hit_epoch,
            depth_before: tested,
            depth_hit,
        }
    }

    fn entry_end(&mut self, memo: EntryMemo, view: Option<&View>) {
        let EntryMemo::Do {
            key,
            hit,
            epoch,
            depth_before,
            depth_hit,
        } = memo
        else {
            return;
        };
        let depth = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
        self.ensure_epochs();
        let now_seen = view.and_then(|v| self.memo_copy(v));
        if hit {
            let epoch_ok = now_seen.is_some_and(|s| self.seen_epoch(s) == epoch);
            if !epoch_ok {
                TABLE_MEMO_STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            if depth != depth_hit {
                TABLE_MEMO_STATS[3].fetch_add(1, Ordering::Relaxed);
            }
        }
        if self.entry_memo.len() >= 1 << 16 {
            self.entry_memo.clear();
        }
        match now_seen {
            Some(seen) => {
                let now_epoch = self.seen_epoch(seen);
                self.entry_memo.insert(key, (now_epoch, depth, seen));
            }
            None => {
                self.entry_memo.remove(&key);
            }
        }
    }

    fn root_view_memo(&mut self, list: &HostList, address: u64, srv: bool) -> Option<u64> {
        let mode = table_memo();
        if mode == 0 {
            return root_view_with_buf(list, address, srv).0;
        }
        self.ensure_epochs();
        let key = (address, u8::from(srv));
        TABLE_MEMO_STATS[4].fetch_add(1, Ordering::Relaxed);
        let known = self
            .view_memo
            .get(&key)
            .copied()
            .filter(|&(e, ptr, bgen, _)| {
                if ptr != 0 {
                    e == self.buf_epoch && bgen == self.buf_gen(ptr)
                } else {
                    e == self.any_buf_write_epoch
                }
            });
        if let Some((_, _, _, gpu)) = known {
            TABLE_MEMO_STATS[5].fetch_add(1, Ordering::Relaxed);
            if mode == 1 {
                return gpu;
            }
        }
        let (gpu, buf_ptr, deterministic) = root_view_with_buf(list, address, srv);
        if let Some((_, _, _, was)) = known
            && deterministic
            && was != gpu
        {
            TABLE_MEMO_STATS[6].fetch_add(1, Ordering::Relaxed);
        }
        if self.view_memo.len() >= 1 << 14 {
            self.view_memo.clear();
        }
        self.ensure_epochs();
        let (now_epoch, now_gen) = if buf_ptr != 0 {
            (self.buf_epoch, self.buf_gen(buf_ptr))
        } else {
            (self.any_buf_write_epoch, self.any_buf_write_epoch)
        };
        self.view_memo
            .insert(key, (now_epoch, buf_ptr, now_gen, gpu));
        gpu
    }

    fn note_uav_write(&mut self, view: &View, saw_tex_write: &mut bool) {
        let is_tex = match view {
            View::Unordered(r, _, _) | View::Shader(r, _) => {
                crate::resource::buffer_bytes(*r as This).is_none()
            }
            View::Placed(_, resource, _) => resource[0] != 1,
            _ => false,
        };
        if is_tex {
            *saw_tex_write = true;
        } else {
            self.pending_buf_writes.push(uav_buffer_ptr(view));
        }
    }

    fn table_entry(
        &mut self,
        list: &HostList,
        u: &UsedResource,
        compute: bool,
        barriers: &mut Vec<(usize, usize, u32)>,
        saw_tex_write: &mut bool,
    ) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        let words = crate::descriptor::record_at_direct(handle);
        let memo = match words {
            Some(words) => self.entry_begin_words(
                host.id(),
                handle,
                words,
                u.kind,
                host.is_mirrored(index, words),
            ),
            None => EntryMemo::Off,
        };
        if matches!(memo, EntryMemo::Skip) {
            return;
        }
        let raw = crate::descriptor::view(handle);
        if let Some(view) = &raw {
            readable_in(list, u.kind, view, Some(barriers));
        }
        // Diagnostic (`VICTORY_STANDIN_ATLAS`): the far trees' stand-ins pick
        // their atlases per pixel by index (`t258`, a buffer of heap slots the
        // shader multiplies by 32): each slot's texture as the title made it
        // and as the host holds it, once.
        // The mid-distance ones (`PS_Octa*`) bind theirs through the table
        // (`t254`): every texture a stand-in's table names, once each.
        if u.kind == ResourceType::Srv && STANDIN.get() && standin_atlas_on()
            && let Some(View::Shader(res, d)) = &raw
            && crate::resource::texture_memory(*res as This).is_some()
        {
            static SEEN: std::sync::Mutex<Option<std::collections::HashSet<(u32, usize)>>> = std::sync::Mutex::new(None);
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let set = seen.get_or_insert_with(Default::default);
            if set.len() < 300 && set.insert((u.lower_bound, *res)) {
                tracing::info!(
                    register = u.lower_bound,
                    first_viewed_level = d.map_or(0, |d| crate::resource::first_mip(&d)),
                    texture = %crate::resource::describe_texture(*res as This).unwrap_or_default(),
                    "stand-in table texture"
                );
            }
        }
        if u.kind == ResourceType::Srv && u.lower_bound == 258 && STANDIN.get() && standin_atlas_on() {
            if let Some(view) = &raw
                && let Some((_, address, len)) = crate::descriptor::host::buffer_copy(view)
            {
                static LOGGED: std::sync::Mutex<Option<std::collections::HashSet<u32>>> = std::sync::Mutex::new(None);
                let mut buf = vec![0u8; len.min(4096) as usize];
                if crate::host::read_into(address as *const u8, &mut buf) {
                    let mut logged = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
                    let set = logged.get_or_insert_with(Default::default);
                    for w in buf.chunks_exact(4) {
                        let slot = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                        if slot == 0 || set.len() >= 300 || !set.insert(slot) {
                            continue;
                        }
                        match heap.handle(slot).and_then(crate::descriptor::view) {
                            Some(View::Shader(res, d)) => tracing::info!(
                                slot,
                                first_viewed_level = d.map_or(0, |d| crate::resource::first_mip(&d)),
                                texture = %crate::resource::describe_texture(res as This).unwrap_or_else(|| "not a texture".into()),
                                "stand-in atlas"
                            ),
                            Some(_) => tracing::info!(slot, "stand-in index: not a shader resource view"),
                            None => tracing::info!(slot, "stand-in index: no view in the heap"),
                        }
                    }
                }
            }
        }
        // Fence-gate large-table (`offset >= 256`) texture SRVs too so an unuploaded
        // or unclamped `Tiled` texture is never published before its GPU copy finishes.
        let view = if u.kind == ResourceType::Srv
            && let Some(ref v) = raw
            && crate::descriptor::host::is_texture_view(v)
        {
            mirror_or_defer_texture(list, heap, host, index, handle, v)
        } else {
            host.mirror(index, handle, true)
        };
        if let Some(view) = &view {
            if raw.is_none() {
                readable_in(list, u.kind, view, Some(barriers));
            }
            if u.kind == ResourceType::Uav {
                self.note_uav_write(view, saw_tex_write);
            }
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(view) {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
        }
        self.entry_end(memo, view.as_ref());
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    fn tables_into(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        compute: bool,
        made: &mut Vec<(u8, u32)>,
        saw_tex_write: &mut bool,
    ) {
        let mut fresh_mask = 0u64;
        let mut fresh_extra: Vec<u8> = Vec::new();
        let has_fresh = |slot: u8, mask: u64, extra: &[u8]| {
            if slot < 64 {
                (mask & (1u64 << slot)) != 0
            } else {
                extra.contains(&slot)
            }
        };
        let add_fresh = |slot: u8, mask: &mut u64, extra: &mut Vec<u8>| {
            if slot < 64 {
                *mask |= 1u64 << slot;
            } else if !extra.contains(&slot) {
                extra.push(slot);
            }
        };
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        for u in used.iter().filter(tables) {
            if u.kind == ResourceType::Cbv {
                add_fresh(u.slot, &mut fresh_mask, &mut fresh_extra);
            }
        }
        // Tables reaching past a host heap smaller than the title's (the
        // host's limit, 1,000,000 views on Intel Arc/NVIDIA) are made afresh too:
        // the title's slots there have no host slot of their own.
        let mut cached_slot: Option<(u8, u64, &crate::descriptor::Heap, &crate::descriptor::host::HostHeap)> =
            None;
        for u in used.iter().filter(tables) {
            if has_fresh(u.slot, fresh_mask, &fresh_extra) {
                continue;
            }
            let (table, heap, host) = match cached_slot {
                Some((s, t, hp, ho)) if s == u.slot => (t, hp, ho),
                _ => {
                    let Some(&Root::Table(table)) =
                        self.roots_ref(compute).get(usize::from(u.slot))
                    else {
                        continue;
                    };
                    let Some(heap) = self.heap_of(table) else {
                        continue;
                    };
                    let Some(host) = heap.host() else {
                        continue;
                    };
                    cached_slot = Some((u.slot, table, heap, host));
                    (table, heap, host)
                }
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(index) = heap.index(end) else {
                continue;
            };
            if index >= host.count() {
                add_fresh(u.slot, &mut fresh_mask, &mut fresh_extra);
                continue;
            }
            if u.kind == ResourceType::Srv
                && u.table_offset_dwords / 8 < 256
                && !crate::descriptor::record_at_direct(end)
                    .is_some_and(|w| host.is_mirrored(index, w))
                && crate::descriptor::view(end).is_some_and(|v| view_needs_gpu_upload(&v))
            {
                add_fresh(u.slot, &mut fresh_mask, &mut fresh_extra);
            }
        }
        let mut barriers = std::mem::take(&mut self.read_barriers);
        for u in used.iter().filter(tables) {
            if !has_fresh(u.slot, fresh_mask, &fresh_extra) {
                self.table_entry(list, u, compute, &mut barriers, saw_tex_write);
            }
        }
        if !fresh_extra.is_empty() {
            fresh_extra.sort_unstable();
        }
        let mut fresh_slots = [0u8; 64];
        let mut fresh_len = 0usize;
        let mut rem = fresh_mask;
        while rem != 0 {
            let slot = rem.trailing_zeros() as u8;
            fresh_slots[fresh_len] = slot;
            fresh_len += 1;
            rem &= rem - 1;
        }
        for slot in fresh_slots[..fresh_len]
            .iter()
            .copied()
            .chain(fresh_extra.iter().copied())
        {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let host_id = host.id();
            let mut selected: Vec<u32> = Vec::new();
            if !indexed.is_empty() {
                for index in indexed.iter().filter(|index| index.table_slot == slot) {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    selected.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                if selected.len() > 1 {
                    selected.sort_unstable();
                    selected.dedup();
                }
            }
            let mut max_slot = selected.last().copied().unwrap_or(0);
            let mut has_uav = false;
            let mut non_cbv_count = 0u64;
            for u in used.iter().filter(|u| u.root == RootType::Table && u.slot == slot) {
                let s = u.table_offset_dwords / 8;
                if s > max_slot {
                    max_slot = s;
                }
                if u.kind == ResourceType::Uav {
                    has_uav = true;
                }
                if u.kind != ResourceType::Cbv {
                    non_cbv_count += 1;
                }
            }
            let n = max_slot + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // Key strictly by `(host_id, table, n, words_hash)` using fast FxHasher.
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = crate::turbo::FxHasher::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot inside the validated live heap span.
                    unsafe { (at as *const [u32; 3]).read_unaligned() }.hash(&mut h);
                }
                (host_id, table, n, h.finish())
            };
            let once = ready_once() && table_memo() != 2 && selected.is_empty() && !has_uav;
            let reader = (
                used.as_ptr() as usize,
                used.len(),
                slot,
                STORES.get(),
                TESTED_DEPTH.get().0,
            );
            if let Some(known) = self.fresh_tables.get(&key) {
                let first = known.first;
                let known_epoch = known.epoch;
                let ready_depth = once
                    .then(|| known.ready.iter().find(|(r, _)| *r == reader).map(|&(_, d)| d))
                    .flatten();
                let title_first = heap.index(table).filter(|first| first + n <= host.count());
                if let Some(depth) = ready_depth
                    && known_epoch == self.current_epoch()
                {
                    if depth {
                        TESTED_DEPTH.set((reader.4, true));
                    }
                    // Preserve Wave A: stamp title slots tabled-read (lock-free atomic
                    // check once stamped for the current frame).
                    if let Some(title) = title_first {
                        for u in used.iter().filter(|u| {
                            u.root == RootType::Table
                                && u.slot == slot
                                && u.kind != ResourceType::Cbv
                        }) {
                            host.texture_slot_tabled(title + u.table_offset_dwords / 8, true);
                        }
                    }
                    if table_memo() == 1 && non_cbv_count > 0 {
                        TABLE_MEMO_STATS[0].fetch_add(non_cbv_count, Ordering::Relaxed);
                        TABLE_MEMO_STATS[1].fetch_add(non_cbv_count, Ordering::Relaxed);
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = TESTED_DEPTH.get();
                if once {
                    TESTED_DEPTH.set((depth_before.0, false));
                }
                let mut can_cache_ready = once;
                for u in used.iter().filter(|u| {
                    u.root == RootType::Table && u.slot == slot && u.kind != ResourceType::Cbv
                }) {
                    let k = u.table_offset_dwords / 8;
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    let memo = self.entry_begin(host_id, handle, u.kind);
                    if matches!(memo, EntryMemo::Skip) {
                        if let Some(title) = title_first {
                            host.texture_slot_tabled(title + k, true);
                        }
                        continue;
                    }
                    let view = crate::descriptor::view(handle);
                    if let Some(view) = &view {
                        if aliased_view(view) {
                            can_cache_ready = false;
                        }
                        readable_in(list, u.kind, view, Some(&mut barriers));
                        if u.kind == ResourceType::Uav {
                            self.note_uav_write(view, saw_tex_write);
                        }
                        if let Some(title) = title_first {
                            if crate::descriptor::host::is_texture_view(view) {
                                host.texture_slot_tabled(title + k, true);
                            } else {
                                host.slot_tabled(title + k);
                            }
                        }
                    } else {
                        can_cache_ready = false;
                    }
                    self.entry_end(memo, view.as_ref());
                }
                for k in selected {
                    if used.iter().any(|u| {
                        u.root == RootType::Table
                            && u.slot == slot
                            && u.table_offset_dwords / 8 == k
                    }) {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        let memo = self.entry_begin(host_id, handle, kind);
                        if !matches!(memo, EntryMemo::Skip) {
                            readable_in(list, kind, &view, Some(&mut barriers));
                            if kind == ResourceType::Uav {
                                self.note_uav_write(&view, saw_tex_write);
                            }
                            self.entry_end(memo, Some(&view));
                        }
                        if let Some(title) = title_first {
                            if crate::descriptor::host::is_texture_view(&view) {
                                host.texture_slot_tabled(title + k, true);
                            } else {
                                host.slot_tabled(title + k);
                            }
                        }
                    }
                }
                if once {
                    let depth = TESTED_DEPTH.get().1;
                    TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                    if can_cache_ready {
                        let epoch = self.current_epoch();
                        if let Some(known) = self.fresh_tables.get_mut(&key) {
                            if known.epoch != epoch {
                                known.epoch = epoch;
                                known.ready.clear();
                            }
                            if known.ready.len() < 16
                                && !known.ready.iter().any(|(r, _)| *r == reader)
                            {
                                known.ready.push((reader, depth));
                            }
                        }
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = self.alloc_dynamic(heap, host, n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(
                key,
                FreshTable {
                    first,
                    epoch: 0,
                    ready: Vec::new(),
                },
            );
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                if n <= 64 {
                    for k in 0..n {
                        host.slot_tabled(title + k);
                    }
                } else {
                    for u in used.iter() {
                        if u.root == RootType::Table && u.slot == slot {
                            let k = u.table_offset_dwords / 8;
                            if k < n {
                                host.slot_tabled(title + k);
                            }
                        }
                    }
                }
            }
            let list_views_on = crate::descriptor::host::list_views();
            let batching = list_views_on && crate::descriptor::host::list_batch();
            if list_views_on && self.recording == 0 {
                static NEXT_REC: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT_REC.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            let pending_arc = if batching {
                self.copy_batch_dirty = true;
                Some(self.ensure_copy_batch(recording))
            } else {
                if list_views_on {
                    flush_thread_batch_if_other(recording);
                }
                None
            };
            let depth_before = TESTED_DEPTH.get();
            if once {
                TESTED_DEPTH.set((depth_before.0, false));
            }
            let mut can_cache_ready = once;
            let mut used_by_k: [Option<&UsedResource>; 256] = [None; 256];
            for u in used.iter() {
                if u.root == RootType::Table && u.slot == slot {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if k < used_by_k.len()
                        && used_by_k[k].is_none_or(|prev| {
                            prev.kind == ResourceType::Cbv && u.kind != ResourceType::Cbv
                        })
                    {
                        used_by_k[k] = Some(u);
                    }
                }
            }
            let mut pending_guard = pending_arc
                .as_ref()
                .map(|arc| arc.lock().unwrap_or_else(|e| e.into_inner()));
            let mut retained_dest_heap = false;
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let handle = table + u64::from(k) * 32;
                let used = if (k as usize) < used_by_k.len() {
                    used_by_k[k as usize]
                } else {
                    let mut found_used: Option<&UsedResource> = None;
                    for u in used.iter() {
                        if u.root == RootType::Table
                            && u.slot == slot
                            && u.table_offset_dwords / 8 == k
                        {
                            if u.kind != ResourceType::Cbv {
                                found_used = Some(u);
                                break;
                            } else if found_used.is_none() {
                                found_used = Some(u);
                            }
                        }
                    }
                    found_used
                };
                if list_views_on
                    && let Some(words) = crate::descriptor::record_at_direct(handle)
                    && let Some(mut listed) = if let Some(pending) = pending_guard.as_deref_mut() {
                        let out = host.make_listed_batched(
                            recording,
                            words,
                            index,
                            &mut pending.batch,
                        );
                        if out.is_some() && !retained_dest_heap {
                            pending.retain_dest_heap(&host.heap);
                            retained_dest_heap = true;
                        }
                        out
                    } else {
                        host.make_listed(recording, words, index)
                    }
                {
                    let kind = used
                        .map(|u| u.kind)
                        .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
                    let was = (listed.ready, listed.tabled);
                    let mut cached_view: Option<Option<View>> = None;
                    if let Some(kind) = kind {
                        let tested = TESTED_DEPTH.get();
                        let epoch = self.current_epoch();
                        let fast_ready = kind == ResourceType::Srv
                            && listed.ready.0 == epoch
                            && listed.ready.1 == tested.0
                            && (!listed.texture
                                || crate::descriptor::host::with_listed_view(
                                    recording,
                                    words,
                                    aliased_view,
                                ) != Some(true));
                        if fast_ready {
                            if listed.ready.2 {
                                TESTED_DEPTH.set((tested.0, true));
                            }
                        } else {
                            let memo = self.entry_begin_words(host_id, handle, words, kind, true);
                            if !matches!(memo, EntryMemo::Skip) {
                                let view = cached_view.get_or_insert_with(|| {
                                    crate::descriptor::host::listed_view(recording, words)
                                });
                                if let Some(view) = view.as_ref() {
                                    let is_aliased = listed.texture && aliased_view(view);
                                    if is_aliased {
                                        can_cache_ready = false;
                                    }
                                    let tested = TESTED_DEPTH.get();
                                    TESTED_DEPTH.set((tested.0, false));
                                    readable_in(list, kind, view, Some(&mut barriers));
                                    let depth = TESTED_DEPTH.get().1;
                                    TESTED_DEPTH.set((tested.0, tested.1 || depth));
                                    if kind == ResourceType::Uav {
                                        self.note_uav_write(view, saw_tex_write);
                                    } else if kind == ResourceType::Srv && !is_aliased {
                                        listed.ready = (self.current_epoch(), tested.0, depth);
                                    }
                                    self.entry_end(memo, Some(view));
                                } else {
                                    can_cache_ready = false;
                                    self.entry_end(memo, None);
                                }
                            }
                        }
                    }
                    if let Some(title) = title_first
                        && listed.texture
                        && listed.tabled != Some((title + k, kind.is_some()))
                    {
                        listed.tabled = Some((title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            let view = cached_view.get_or_insert_with(|| {
                                crate::descriptor::host::listed_view(recording, words)
                            });
                            if let Some(view) = view.as_ref() {
                                let _ = mirror_or_defer_texture(
                                    list,
                                    heap,
                                    host,
                                    title + k,
                                    handle,
                                    view,
                                );
                            } else {
                                host.mirror(title + k, handle, true);
                            }
                        }
                    }
                    if was != (listed.ready, listed.tabled) {
                        crate::descriptor::host::note_listed(recording, words, listed);
                    }
                    continue;
                }
                match crate::descriptor::view(handle) {
                    Some(View::Constant(address, size)) => {
                        if size == 0 && crate::descriptor::host::empty_constants_null() {
                            host.constant_at(index, 0, 0);
                            continue;
                        }
                        if crate::heapfeed::holds(address, u64::from(size))
                            && let Some(shadow) =
                                crate::heapfeed::copy_holding(address, u64::from(size))
                        {
                            let gpu = shadow.gpu(address);
                            if gpu.is_multiple_of(256)
                                && shadow.left(address) >= u64::from(size).next_multiple_of(256)
                            {
                                list.keep(&shadow.buffer);
                                list.buffer_state(&shadow.buffer, crate::host::BUFFER_READ);
                                host.constant_at(index, gpu, size);
                                crate::heapfeed::note_cbv_in_place();
                                continue;
                            }
                        }
                        if let Some(gpu) = list.place_cbv(address as usize, size as usize) {
                            host.constant_at(index, gpu, size);
                            continue;
                        }
                        let Some((gpu, to)) = list.scratch(u64::from(size)) else {
                            host.make_null(index);
                            continue;
                        };
                        list.defer_fill_table(to, address as *const u8, size as usize);
                        host.constant_at(index, gpu, size);
                    }
                    Some(view) => {
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            if aliased_view(&view) {
                                can_cache_ready = false;
                            }
                            let memo = self.entry_begin(host_id, handle, kind);
                            if !matches!(memo, EntryMemo::Skip) {
                                readable_in(list, kind, &view, Some(&mut barriers));
                                if kind == ResourceType::Uav {
                                    self.note_uav_write(&view, saw_tex_write);
                                }
                                self.entry_end(memo, Some(&view));
                            }
                        }
                        host.make_at(index, &view);
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                let _ = mirror_or_defer_texture(
                                    list,
                                    heap,
                                    host,
                                    title + k,
                                    handle,
                                    &view,
                                );
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            if used.is_some_and(|u| u.kind != ResourceType::Cbv) {
                                can_cache_ready = false;
                            }
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            drop(pending_guard);
            if once {
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if can_cache_ready {
                    let epoch = self.current_epoch();
                    if let Some(known) = self.fresh_tables.get_mut(&key) {
                        known.epoch = epoch;
                        known.ready.push((reader, depth));
                    }
                }
            }
            made.push((slot, first * 32));
        }
        self.read_barriers = barriers;
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        let _encode_timer = EncodeTimer::start();
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let prepared = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && prepared.is_some_and(|p| !p.rects);
        if rects {
            // `rectangles()` calls `IASetVertexBuffers` per slot before checking
            // later slots, so clear `vb_ready_mask` unconditionally before it runs.
            self.vb_ready_mask = 0;
        }
        let ran = if let Some(hp) = prepared
            && (!rects || self.rectangles(list, hp, vertices, first))
        {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            list.note_dred(|| format!("draw {count}x{instances} {}", hp.name));
            self.begin_render_pass_for_draw(list);
            let gpu_ev = list.prof_gpu_begin(hp.prof_key);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            list.prof_gpu_end(gpu_ev);
            DRAWN.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        };
        if ran {
            crate::pipeline::note_trace_exec(self.pipeline as This, crate::frame::current(), || {
                self.trace_targets_summary()
            });
            self.drew(prepared);
        } else {
            let reason = self.last_bind_failure.take().unwrap_or(DropReason::Other);
            let bind_fail = !matches!(reason, DropReason::MissingPso | DropReason::SkippedPso | DropReason::BuilderOff);
            crate::pipeline::note_trace_drop(
                self.pipeline as This,
                bind_fail,
                match reason {
                    DropReason::MissingPso => "missing_pso",
                    DropReason::SkippedPso => "skipped_pso",
                    DropReason::BuilderOff => "builder_off",
                    DropReason::SlotExhaustion => "slot_exhaustion",
                    DropReason::OtherBind => "bind_failed",
                    DropReason::Other => "draw_other",
                },
                || self.trace_targets_summary(),
            );
            record_dropped_reason(reason);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline, reason);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, p: &HostPipeline, count: u32, first: u32) -> bool {
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host(move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading(from, n * 3 * stride);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        let _encode_timer = EncodeTimer::start();
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        self.last_bind_failure = None;
        let prepared = if !lost {
            self.prepare(list, true)
        } else {
            None
        };
        if let Some(hp) = prepared {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            list.note_dred(|| format!("indexed {indices}x{instances} {}", hp.name));
            self.begin_render_pass_for_draw(list);
            let gpu_ev = list.prof_gpu_begin(hp.prof_key);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            list.prof_gpu_end(gpu_ev);
            DRAWN.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_trace_exec(self.pipeline as This, crate::frame::current(), || {
                self.trace_targets_summary()
            });
            self.drew(Some(hp));
        } else {
            let reason = self.last_bind_failure.take().unwrap_or(DropReason::Other);
            let bind_fail = !matches!(reason, DropReason::MissingPso | DropReason::SkippedPso | DropReason::BuilderOff);
            crate::pipeline::note_trace_drop(
                self.pipeline as This,
                bind_fail,
                match reason {
                    DropReason::MissingPso => "missing_pso",
                    DropReason::SkippedPso => "skipped_pso",
                    DropReason::BuilderOff => "builder_off",
                    DropReason::SlotExhaustion => "slot_exhaustion",
                    DropReason::OtherBind => "bind_failed",
                    DropReason::Other => if lost { "indexed_rects_uncompleted" } else { "indexed_other" },
                },
                || self.trace_targets_summary(),
            );
            record_dropped_reason(reason);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline, reason);
        }
    }
}

impl State {
    fn close_batch(&mut self, why: BatchClose) {
        if self.batch.take().is_some() {
            BATCH_CLOSED[why as usize].fetch_add(1, Ordering::Relaxed);
        }
    }

    fn buffers_written(&mut self, why: BatchClose) {
        if batches() == 2 {
            if let Some(batch) = &mut self.batch {
                batch.wrote = true;
            }
        } else {
            self.close_batch(why);
        }
    }

    fn drew(&mut self, p: Option<&HostPipeline>) {
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.close_batch(BatchClose::DrawWrite);
        }
    }

    /// A buffer was copied or written directly: invalidate cached windows/batches
    /// and buffer memoization (`buf_epoch`).
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.close_batch(BatchClose::Copy);
        self.bump_buf();
    }

    /// A texture was cleared, copied, or resolved: invalidate writable texture
    /// memoization (`tex_epoch`) without invalidating static textures or buffers.
    pub(crate) fn copied_texture(&mut self) {
        self.bump_tex();
    }

    /// The title recorded a barrier or pipeline sync: close a batch that saw writes
    /// and advance both texture and buffer memoization epochs.
    pub(crate) fn synced(&mut self) {
        self.synced_kind(true, true, false);
    }

    /// Scoped barrier invalidation: advance only the texture/static-texture/buffer
    /// channels actually touched by the barrier batch, and close any dirty batch.
    pub(crate) fn synced_kind(&mut self, tex: bool, buf: bool, static_tex: bool) {
        if tex {
            self.bump_tex();
        }
        if static_tex {
            self.bump_static_tex();
        }
        if buf {
            self.bump_buf();
        }
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.close_batch(BatchClose::Barrier);
        }
    }

    /// Before a non-dispatch indirect draw in `batched`: close the open batch
    /// and bump `buf_epoch` only when an earlier write occurred in the batch.
    fn finish_batch_before_draw(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.close_batch(BatchClose::Barrier);
            self.bump_buf();
        }
    }

    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<crate::indirect::Compacted> {
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        if list.first_use(BATCH_USE) {
            self.close_batch(BatchClose::NewList);
        }
        // A draw after dispatches waits for them: close the batch and advance
        // the memoization epoch ONLY if a write occurred since the batch opened.
        // Read-only indirect draws must not unconditionally invalidate
        // `VICTORY_TABLE_MEMO` / `FreshTable` epochs.
        if kind != DISPATCH && kind != crate::indirect::batch::KIND_SPLIT_DISPATCH {
            self.finish_batch_before_draw();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        let use_counts = crate::indirect::compact_enabled();
        if let Some(b) = &mut self.batch
            && let Some((args_off, count_off)) = b.table.place(id, offset, kind)
        {
            BATCH_HIT.fetch_add(1, Ordering::Relaxed);
            return Some(crate::indirect::Compacted {
                args: b.args.clone(),
                args_offset: args_off,
                count: use_counts.then(|| (b.counts.clone(), count_off)),
                managed: true,
            });
        }
        self.close_batch(BatchClose::Miss);
        let (mut table, args_buf, counts_buf) =
            crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let (args_off, count_off) = table.place(id, offset, kind)?;
        self.batch = Some(Batch {
            table,
            args: args_buf.clone(),
            counts: counts_buf.clone(),
            wrote: false,
        });
        BATCH_OPEN.fetch_add(1, Ordering::Relaxed);
        Some(crate::indirect::Compacted {
            args: args_buf,
            args_offset: args_off,
            count: use_counts.then_some((counts_buf, count_off)),
            managed: true,
        })
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        let _encode_timer = EncodeTimer::start();
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(windows)]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_trace_drop(self.pipeline as This, false, "indirect_skipped_pso", || {
                (kind != 2).then(|| self.trace_targets_summary()).flatten()
            });
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            crate::pipeline::note_trace_drop(self.pipeline as This, false, "indirect_builder_off", || None);
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            crate::pipeline::note_trace_drop(self.pipeline as This, false, "indirect_missing_pso", || {
                (kind != DISPATCH).then(|| self.trace_targets_summary()).flatten()
            });
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            crate::pipeline::note_trace_drop(self.pipeline as This, true, "indirect_kind_mismatch", || {
                (kind != DISPATCH).then(|| self.trace_targets_summary()).flatten()
            });
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        // §5.9: the same guard as `dispatch`, before the argument clamp.
        if kind == DISPATCH && self.reads_unbuilt_structure(p) {
            self.note_rt_drop(p, true);
            why("reads a ray-tracing structure the builder never made");
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            crate::pipeline::note_trace_drop(self.pipeline as This, true, "indirect_args_oob", || None);
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    crate::pipeline::note_trace_drop(self.pipeline as This, true, "indirect_count_oob", || None);
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        if tree_count_on() && kind != DISPATCH {
            let family = p.stages.iter().map(|s| s.shader.family).max().unwrap_or(0);
            if family != 0 {
                tree_indirect(family, kind, arguments, stride, max, count);
            }
        }
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        if max == 0 {
            return true;
        }
        let offset = args.offset(arguments);
        // A dispatch that may have more groups than the host runs in one
        // dimension, by a program that takes the number of its first group.
        let parts = if kind == DISPATCH && max == 1 && count.is_none() {
            group_base(p).zip(host_signature(DISPATCH, crate::indirect::PART_BYTES as u32))
        } else {
            None
        };
        let compact_on = crate::indirect::compact_enabled();
        let mut exec_signature = signature;
        // Fast path 1: single-record calls (including split dispatches via
        // `KIND_SPLIT_DISPATCH`) batched into one compute pass (`CS_BatchCompact`)
        // with per-job / per-part `0/1` compaction counts.
        let dispatch_may_write = kind == DISPATCH
            && (!write_skip() || p.stages.iter().any(|stage| stage.translated().stores));
        let batch_split = parts.is_some()
            && batch_split_enabled()
            && (batches() >= 2 || (batches() == 1 && (!dispatch_may_write || self.batch.is_some())));
        let batch_hit = if batches() > 0 && max == 1 && count.is_none() && (parts.is_none() || batch_split) {
            if parts.is_some() {
                args.refresh(list, arguments, len);
                self.batched(
                    list,
                    &args,
                    arguments,
                    crate::indirect::batch::KIND_SPLIT_DISPATCH,
                )
            } else if let Some(min_s) = crate::indirect::min_stride(kind)
                && let Some(batch_sig) = host_signature(kind, min_s)
            {
                args.refresh(list, arguments, len);
                let hit = self.batched(list, &args, arguments, kind);
                if hit.is_some() {
                    exec_signature = batch_sig;
                }
                hit
            } else {
                None
            }
        } else {
            None
        };
        if batch_hit.is_some() {
            self.window = None;
        }
        let compacted = match batch_hit {
            Some(c) => c,
            None if compact_on && !(windows() && batches() == 0 && kind != DISPATCH && max == 1 && count.is_none() && !p.stages.iter().any(|stage| stage.translated().stores)) => {
                self.window = None;
                self.close_batch(BatchClose::NonBatch);
                args.refresh(list, arguments, len);
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                let made = if parts.is_some() {
                    crate::indirect::bound_split_compact(list, (&args.buffer, offset))
                } else {
                    crate::indirect::bound_compact(
                        list,
                        (&args.buffer, offset),
                        count_arg,
                        (kind, stride, max),
                    )
                };
                let Some(made) = made else {
                    why("not compacted (no compactor, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                made
            }
            None => {
                self.close_batch(BatchClose::NonBatch);
                // Legacy uncompacted path (`VICTORY_INDIRECT_COMPACT=0` or explicit
                // `VICTORY_INDIRECT_WINDOW=1` with `VICTORY_INDIRECT_BATCH=0`).
                const WINDOW_USE: usize = usize::MAX - 0x77;
                let windowed = windows()
                    && kind != DISPATCH
                    && max == 1
                    && count.is_none()
                    && !p.stages.iter().any(|stage| stage.translated().stores);
                if !windowed || list.first_use(WINDOW_USE) {
                    self.window = None;
                }
                let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
                let hit = self
                    .window
                    .as_ref()
                    .filter(|w| same(w) && offset >= w.base)
                    .filter(|w| {
                        (offset - w.base) % u64::from(w.step) == 0
                            && (offset - w.base) / u64::from(w.step) < u64::from(w.records)
                    })
                    .map(|w| (w.scratch.clone(), offset - w.base));
                let (bounded, at) = match hit {
                    Some(hit) => hit,
                    None => {
                        let (step, records) = match &self.window {
                            Some(w) if windowed && same(w) => {
                                let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                                let step = offset.saturating_sub(last);
                                let walks = step >= u64::from(stride)
                                    && step <= 256
                                    && step % 4 == 0
                                    && (w.records == 1 || step == u64::from(w.step));
                                if walks {
                                    let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                                    (
                                        step as u32,
                                        (if w.records == 1 { 16 } else { w.records * 2 })
                                            .min(fit)
                                            .max(1),
                                    )
                                } else {
                                    (stride, max)
                                }
                            }
                            _ => (stride, max),
                        };
                        args.refresh(
                            list,
                            arguments,
                            len.max(u64::from(step) * u64::from(records)),
                        );
                        if let Some((s, at)) = &counter {
                            s.refresh(list, *at, 4);
                        }
                        let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                        let bounded = if parts.is_some() {
                            crate::indirect::bound_split(list, (&args.buffer, offset))
                        } else if windowed && records > 1 {
                            crate::indirect::bound_ahead(
                                list,
                                (&args.buffer, offset),
                                (kind, step, records),
                            )
                        } else {
                            crate::indirect::bound(
                                list,
                                (&args.buffer, offset),
                                count_arg,
                                (kind, step, records),
                            )
                        };
                        let Some(bounded) = bounded else {
                            self.window = None;
                            why("not bounded (no clamp, or arguments not 4-byte aligned)");
                            return false;
                        };
                        self.host_pipeline = 0;
                        self.host_roots[1] = 0;
                        self.window = windowed.then(|| Window {
                            copy: args.id(),
                            kind,
                            stride,
                            step,
                            base: offset,
                            records,
                            scratch: bounded.clone(),
                        });
                        (bounded, 0)
                    }
                };
                crate::indirect::Compacted {
                    args: bounded,
                    args_offset: at,
                    count: counter
                        .as_ref()
                        .map(|(s, c_at)| (s.buffer.clone(), s.offset(*c_at))),
                    managed: false,
                }
            }
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED).is_some(),
            MESH => self.prepare_for(list, false, true).is_some(),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            if !compacted.managed {
                crate::indirect::done(list, &compacted.args);
            }
            crate::pipeline::note_trace_drop(self.pipeline as This, true, "indirect_prepare_failed", || {
                (kind != DISPATCH).then(|| self.trace_targets_summary()).flatten()
            });
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(
                format!("indirect kind {kind} max {max} at {arguments:#x}"),
                kind == DISPATCH,
            )
        });
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // Only transition the title's original count buffer when ExecuteIndirect reads
        // directly from it (uncompacted path); compacted counts live in CompactionScratch.
        if !compacted.managed
            && let Some((s, _)) = &counter
        {
            list.buffer_state(&s.buffer, crate::host::BUFFER_READ);
        }
        if kind == DISPATCH {
            list.end_render_pass();
            list.flush_pending_clears();
            list.flush_buffer_barriers();
        } else {
            self.begin_render_pass_for_draw(list);
        }
        list.record_op(crate::host::ListOp::ExecuteIndirect {
            kind,
            max,
            compacted: compacted.managed,
            split: parts.is_some(),
        });
        let gpu_ev = list.prof_gpu_begin(p.prof_key);
        // SAFETY: an open list with everything set; the scratch buffer(s) and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            if let Some(((param, dword), part_sig)) = &parts {
                for part in 0..crate::indirect::SPLIT {
                    list.list.SetComputeRoot32BitConstant(
                        *param,
                        part * crate::indirect::PART,
                        *dword,
                    );
                    let at = compacted.args_offset + u64::from(part) * crate::indirect::PART_BYTES;
                    let (cbuf, coff) = match &compacted.count {
                        Some((buf, base)) => (Some(buf), base + u64::from(part) * 4),
                        None => (None, 0),
                    };
                    list.note_dred(|| {
                        format!("indirect k={kind} max={max} split#{part} {}", p.name)
                    });
                    list.list
                        .ExecuteIndirect(part_sig, 1, &compacted.args, at, cbuf, coff);
                }
                list.list.SetComputeRoot32BitConstant(*param, 0, *dword);
            } else {
                list.note_dred(|| format!("indirect k={kind} max={max} {}", p.name));
                list.list.ExecuteIndirect(
                    &exec_signature,
                    max,
                    &compacted.args,
                    compacted.args_offset,
                    compacted.count.as_ref().map(|(buf, _)| buf),
                    compacted.count.as_ref().map_or(0, |(_, off)| *off),
                )
            }
        };
        list.prof_gpu_end(gpu_ev);
        if tree_count_on() && kind != DISPATCH && parts.is_none() {
            let family = p.stages.iter().map(|s| s.shader.family).max().unwrap_or(0);
            if family == 1 || family == 3 {
                tree_read_back(list, family, kind, stride, max, &compacted.args, compacted.args_offset, compacted.managed);
                // The same records before compaction (the title memory's copy on the card).
                tree_read_back(list, family + 4, kind, stride, max, &args.buffer, offset, false);
            }
        }
        if kind == MESH {
            list.note_dred_done();
            self.mesh_scissor(list, false);
        }
        if !compacted.managed {
            crate::indirect::done(list, &compacted.args);
        }
        crate::pipeline::note_trace_exec(self.pipeline as This, crate::frame::current(), || {
            (kind != DISPATCH).then(|| self.trace_targets_summary()).flatten()
        });
        if kind == DISPATCH {
            if !write_skip() || p.stages.iter().any(|stage| stage.translated().stores) {
                self.buffers_written(BatchClose::IndirectWrite);
            }
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            self.drew(Some(p));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

struct EncodeTimer {
    started: std::time::Instant,
    other_before: u64,
}

impl EncodeTimer {
    fn start() -> Self {
        Self {
            started: std::time::Instant::now(),
            other_before: Self::other_us(),
        }
    }

    fn other_us() -> u64 {
        crate::profiler::get(crate::profiler::Metric::HeapBufUs)
            .saturating_add(crate::profiler::get(crate::profiler::Metric::TexUploadUs))
            .saturating_add(crate::profiler::get(crate::profiler::Metric::CompactUs))
    }
}

impl Drop for EncodeTimer {
    fn drop(&mut self) {
        let total = self.started.elapsed().as_micros() as u64;
        let other = Self::other_us().saturating_sub(self.other_before);
        crate::profiler::add(
            crate::profiler::Metric::DrawEncodeUs,
            total.saturating_sub(other),
        );
    }
}

/// Where a compute pipeline's program takes the number of its first thread
/// group (`victory_shader::emit::USER_GROUP_BASE`): the root parameter of
/// its user data and the dword in it.
fn group_base(p: &crate::pipeline::host::HostPipeline) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let base = RootType::Other(victory_shader::emit::USER_GROUP_BASE);
    let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
    Some((param, word.index))
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    {
        let made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
            return Some(s.clone());
        }
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // Create outside `MADE` lock: on Intel Arc `CreateCommandSignature` can
    // take seconds and would otherwise stall all recording threads.
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, existing)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(existing.clone());
    }
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

fn unready_texture_copy_resolved(
    placed: Option<&View>,
    view: &View,
) -> Option<std::sync::Arc<crate::resource::HostTexture>> {
    let inner = placed.unwrap_or(view);
    let View::Shader(resource, desc) = inner else {
        return None;
    };
    let wanted_first = desc.as_ref().map_or(0, |d| crate::resource::first_mip(d));
    let copy = crate::resource::made_copy(*resource as This)?;
    (!copy.mips_ready(wanted_first)).then_some(copy)
}

fn view_needs_gpu_upload(view: &View) -> bool {
    match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let wanted_first = crate::resource::first_mip(desc);
            match crate::resource::texture_at(address, resource) {
                Some(tex) => match crate::resource::made_copy(tex) {
                    Some(copy) => !copy.mips_ready(wanted_first),
                    None => crate::resource::title_fills(tex),
                },
                None => false,
            }
        }
        View::Shader(resource, desc)
            if crate::resource::buffer_bytes(*resource as This).is_none() =>
        {
            let wanted_first = desc.as_ref().map_or(0, |d| crate::resource::first_mip(d));
            match crate::resource::made_copy(*resource as This) {
                Some(copy) => !copy.mips_ready(wanted_first),
                None => crate::resource::title_fills(*resource as This),
            }
        }
        _ => false,
    }
}

fn mirror_or_defer_texture_resolved(
    list: &HostList,
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    handle: u64,
    placed: Option<&View>,
    view: &View,
) -> Option<View> {
    if let Some(copy) = unready_texture_copy_resolved(placed, view)
        && list.has_texture_upload(&copy.texture)
        && let Some(words) = crate::descriptor::record_at_direct(handle)
    {
        list.defer_texture_mirror(heap.backing(), index, handle, words, copy);
        return Some(view.clone());
    }
    host.mirror(index, handle, true)
}

fn mirror_or_defer_texture(
    list: &HostList,
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    handle: u64,
    view: &View,
) -> Option<View> {
    let placed = crate::descriptor::host::placed_texture(view);
    mirror_or_defer_texture_resolved(list, heap, host, index, handle, placed.as_ref(), view)
}

/// Inserts `(resource, host_ptr, state)` into `barriers`, deduplicating or
/// merging compatible read-only states (`DEPTH_READ | SHADER_RESOURCE`).
/// Returns `false` if an existing entry for the same resource has a conflicting
/// target state (caller must flush `barriers` before pushing the new entry).
fn push_read_barrier(
    barriers: &mut Vec<(usize, usize, u32)>,
    resource: usize,
    host_ptr: usize,
    state: u32,
) -> bool {
    const READ_MASK: u32 = DEPTH_READ | SHADER_RESOURCE;
    if let Some(existing) = barriers
        .iter_mut()
        .find(|(r, p, _)| *r == resource || (host_ptr != 0 && *p == host_ptr))
    {
        if existing.2 == state {
            return true;
        }
        if (existing.2 & !READ_MASK) == 0 && (state & !READ_MASK) == 0 {
            existing.2 |= state;
            return true;
        }
        return false;
    }
    barriers.push((resource, host_ptr, state));
    true
}

fn flush_read_barriers_vec(list: &HostList, barriers: &mut Vec<(usize, usize, u32)>) -> bool {
    if barriers.is_empty() {
        list.flush_buffer_barriers();
        return false;
    }
    // Common case: up to 32 textures per draw -> zero heap allocations on stack.
    let mut stack = [(std::ptr::null(), 0u32); 32];
    if barriers.len() <= stack.len() {
        let len = barriers.len();
        for (dst, &(r, _, s)) in stack[..len].iter_mut().zip(barriers.iter()) {
            *dst = (r as This, s);
        }
        barriers.clear();
        list.ensure_states_and_buffers_batched(&stack[..len])
    } else {
        let items: Vec<(This, u32)> = barriers.drain(..).map(|(r, _, s)| (r as This, s)).collect();
        list.ensure_states_and_buffers_batched(&items)
    }
}

fn queue_read_barrier(
    list: &HostList,
    barriers: &mut Vec<(usize, usize, u32)>,
    resource: usize,
    state: u32,
) {
    let host_ptr = crate::resource::made_copy(resource as This)
        .map_or(0, |c| c.texture.as_raw() as usize);
    if !push_read_barrier(barriers, resource, host_ptr, state) {
        flush_read_barriers_vec(list, barriers);
        barriers.push((resource, host_ptr, state));
    }
}

fn readable_in(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    barriers: Option<&mut Vec<(usize, usize, u32)>>,
) {
    let placed = crate::descriptor::host::placed_texture(view);
    readable_resolved_in(list, kind, placed.as_ref(), view, barriers);
}

/// `VICTORY_STANDIN_ATLAS`: the bindless indices a mid-distance stand-in
/// (`PS_Octa*`) reads from its constant buffer at 0x38/0x3C/0x40, each
/// slot's texture once.
/// Bindless slot `index` made again as a table's draw makes its slots: the
/// texture made and uploaded (`readable_in`, at the stand-ins' larger size
/// once `want_full` marked it) and the host slot published, after the upload
/// when one is still in flight. `want_full` lets a smaller copy go; a slot
/// picked by index kept naming it, and the trees drew neon (an empty texture).
fn standin_refresh_slot(list: &HostList, index: u32) {
    let Some((backing, handle)) = crate::descriptor::bindless_slot(index) else {
        return;
    };
    let Some(host) = backing.host() else {
        return;
    };
    let Some(view) = crate::descriptor::view(handle) else {
        return;
    };
    readable_in(list, ResourceType::Srv, &view, None);
    let placed = crate::descriptor::host::placed_texture(&view);
    if let Some(copy) = unready_texture_copy_resolved(placed.as_ref(), &view)
        && list.has_texture_upload(&copy.texture)
        && let Some(words) = crate::descriptor::record_at_direct(handle)
    {
        list.defer_texture_mirror(backing.clone(), index, handle, words, copy);
    } else {
        host.mirror(index, handle, true);
    }
}

fn standin_cbv_atlas(list: &HostList, register: u32, address: u64, size: u64) {
    if size < 0x44 {
        return;
    }
    let mut words = [0u8; 12];
    if !crate::host::read_into((address + 0x38) as *const u8, &mut words) {
        return;
    }
    let log = standin_atlas_on();
    // Slots already looked at (a slot keeps its texture until the title
    // frees it: `want_full` holds the texture, not the slot).
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u32>>> = std::sync::Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let set = seen.get_or_insert_with(Default::default);
    if set.len() > 200_000 {
        set.clear();
    }
    for (k, w) in words.chunks_exact(4).enumerate() {
        let index = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        if index == 0 || index > 4_000_000 || !set.insert(index) {
            continue;
        }
        let views = crate::descriptor::bindless_views(index);
        // The atlases keep the stand-ins' larger size (`resource::want_full`):
        // read by index, they never pass the table binds that mark the rest,
        // and a 2048 px atlas kept 128-256 px (16-32 px a view: the blobs).
        for v in &views {
            let placed = crate::descriptor::host::placed_texture(v);
            if let Some(View::Shader(res, _)) = placed.as_ref().or(Some(v))
                && crate::resource::texture_memory(*res as This).is_some()
            {
                crate::resource::want_full(*res as This);
                standin_refresh_slot(list, index);
                break;
            }
        }
        if !log || set.len() > 300 {
            continue;
        }
        let describe = |v: &View| match v {
            View::Shader(res, d) => crate::resource::describe_texture(*res as This)
                .map(|t| (d.map_or(0, |d| crate::resource::first_mip(&d)), t)),
            _ => None,
        };
        // A placed texture's view names the heap's memory: the texture it
        // shows is the one `placed_texture` finds there.
        let found = views.iter().find_map(|v| {
            crate::descriptor::host::placed_texture(v)
                .as_ref()
                .and_then(describe)
                .map(|(f, t)| (f, format!("placed: {t}")))
                .or_else(|| describe(v))
        });
        match found {
            Some((first, texture)) => tracing::info!(
                register, cbuffer_bytes = size, word = k, index,
                first_viewed_level = first, texture = %texture, "stand-in atlas"
            ),
            None => {
                let kinds: Vec<String> = views
                    .iter()
                    .map(|v| match v {
                        View::Shader(res, d) => format!(
                            "srv res={res:#x} desc={} title_memory={}",
                            d.is_some(),
                            crate::resource::texture_memory(*res as This).is_some()
                        ),
                        View::Constant(a, s) => format!("cbv {a:#x}+{s}"),
                        View::Unordered(..) => "uav".into(),
                        _ => "other".into(),
                    })
                    .collect();
                tracing::info!(register, word = k, index, views = ?kinds, "stand-in atlas index: no texture");
            }
        }
    }
}

/// The buffers the trees' chain (cull, pack, meshlet cull) writes, pending a read
/// back after the dispatch ([`tree_chain_flush`]).
type ChainView = (String, std::sync::Arc<crate::shadow::Shadow>, u64, u64);
static TREE_CHAIN: std::sync::Mutex<Vec<ChainView>> = std::sync::Mutex::new(Vec::new());
/// Read backs in flight: label and bytes (0xFF until the list ran).
static TREE_CHAIN_BACKS: std::sync::Mutex<Vec<(String, u64, Box<[u8]>)>> = std::sync::Mutex::new(Vec::new());
/// Title addresses of real foliage draws' argument records (`tree_indirect`).
static REAL_ARGS: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// One in 8 times: copies what the chain's last pass wrote to read-back memory,
/// and logs what earlier copies hold: for the cull's totals and counts, their
/// non-zero dwords; for the argument buffers, the records (12 bytes, mesh
/// groups) with work.
fn tree_chain_flush(list: &HostList) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let pending = std::mem::take(&mut *TREE_CHAIN.lock().unwrap_or_else(|e| e.into_inner()));
    static N: AtomicU64 = AtomicU64::new(0);
    if !pending.is_empty() && N.fetch_add(1, Relaxed) % 8 == 0 {
        let Some(host) = crate::host::host() else { return };
        list.end_render_pass();
        for (label, shadow, address, len) in pending {
            let Some(back) = host.read_back_buffer(len) else { continue };
            list.buffer_state(&shadow.buffer, crate::host::BUFFER_READ);
            list.flush_buffer_barriers();
            let mut dst = vec![0xFFu8; len as usize].into_boxed_slice();
            let at = dst.as_mut_ptr();
            // SAFETY: an open list outside a render pass, the copy in a read state;
            // the read-back buffer lives until the list is reset, `dst` in TREE_CHAIN_BACKS.
            unsafe { list.list.CopyBufferRegion(&back, 0, &shadow.buffer, shadow.offset(address), len) };
            list.defer_read_back(back, at, [len as usize, 1, len as usize]);
            let mut backs = TREE_CHAIN_BACKS.lock().unwrap_or_else(|e| e.into_inner());
            if backs.len() < 64 {
                backs.push((label, address, dst));
            }
        }
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < 5000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let mut backs = TREE_CHAIN_BACKS.lock().unwrap_or_else(|e| e.into_inner());
    let mut lines = Vec::new();
    let mut kept = Vec::new();
    let real = REAL_ARGS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for (label, base, data) in backs.drain(..) {
        let d = |i: usize| u32::from_le_bytes([data[i * 4], data[i * 4 + 1], data[i * 4 + 2], data[i * 4 + 3]]);
        let n = data.len() / 4;
        if n >= 2 && d(0) == u32::MAX && d(1) == u32::MAX && d(n - 1) == u32::MAX {
            kept.push((label, base, data));
            continue;
        }
        if label.ends_with(":u8") {
            let recs = data.len() / 12;
            let with = (0..recs).filter(|&r| d(r * 3) > 0 && d(r * 3) != u32::MAX).count();
            let groups: u64 = (0..recs).map(|r| u64::from(d(r * 3)).min(1 << 20)).sum();
            let at: Vec<String> = real
                .iter()
                .filter(|&&a| a >= base && a + 12 <= base + data.len() as u64)
                .map(|&a| { let i = ((a - base) / 4) as usize; format!("+{:#x}=[{},{},{}]", a - base, d(i), d(i + 1), d(i + 2)) })
                .collect();
            lines.push(format!("{label} records={recs} with_groups={with} groups={groups} real_trees: {}", at.join(" ")));
        } else {
            let nz: Vec<String> = (0..n).filter(|&i| d(i) != 0).take(12).map(|i| format!("[{i}]={}", d(i))).collect();
            let count = (0..n).filter(|&i| d(i) != 0).count();
            lines.push(format!("{label} nonzero={count}/{n} {}", nz.join(",")));
        }
    }
    *backs = kept;
    if !lines.is_empty() {
        tracing::info!("tree chain: {}", lines.join(" | "));
    }
}

fn tree_lod_dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TREE_LOD_DUMP").is_some())
}

/// `VICTORY_TREE_LOD_DUMP`: the records `CS_Tree_BatchCull` takes its levels'
/// distances from (`t20`, a raw buffer: fade ranges at +0x30, flags at +0x3c,
/// distances at +0x48 of a record), every 10 s: the most frequent groups of four
/// distances found (ascending, or -1 past the last level), with the fades.
fn tree_lod_dump(a20: u64, l20: u64, a105: u64, l105: u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < 10_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let read = |at: u64, n: usize| -> Option<Vec<u8>> {
        let mut b = vec![0u8; n];
        crate::host::read_into(at as *const u8, &mut b).then_some(b)
    };
    let u = |b: &[u8], o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let f = |b: &[u8], o: usize| f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let groups = (l105 / 4).min(4096) as usize;
    let Some(list) = read(a105, groups * 4) else {
        tracing::info!("tree levels: t105 not readable");
        return;
    };
    let mut batches: Vec<u32> = (0..groups).map(|g| u(&list, g * 4)).filter(|&o| u64::from(o) + 64 <= l20).collect();
    batches.sort_unstable();
    batches.dedup();
    let mut lines = Vec::new();
    let mut camera = None;
    for &s88 in batches.iter().take(40) {
        let Some(rec) = read(a20 + u64::from(s88), 64) else { continue };
        let (s32, s34) = (u(&rec, 0), u(&rec, 8));
        let count = u(&rec, 60);
        if camera.is_none() && u64::from(s32) + 0x378 <= l20
            && let Some(c) = read(a20 + u64::from(s32) + 0x368, 12)
        {
            camera = Some([f(&c, 0), f(&c, 4), f(&c, 8)]);
        }
        if u64::from(s34) + 0x58 > l20 {
            continue;
        }
        let Some(a) = read(a20 + u64::from(s34) + 0x30, 0x28) else { continue };
        lines.push(format!(
            "batch@{s88:#x} arch@{s34:#x} n={count} fade=[{:.1},{:.1},{:.1},{:.1}] flags={:#x} d=[{:.1},{:.1},{:.1},{:.1}]",
            f(&a, 0), f(&a, 4), f(&a, 8), f(&a, 12), u(&a, 0x14), f(&a, 0x18), f(&a, 0x1c), f(&a, 0x20), f(&a, 0x24)
        ));
    }
    lines.dedup();
    tracing::info!(
        groups,
        batches = batches.len(),
        camera = ?camera,
        "tree levels: {}",
        lines.iter().take(14).cloned().collect::<Vec<_>>().join(" | ")
    );
}

/// `VICTORY_TREE_COUNT`: graphics binds by tree family (`Shader::family`),
/// logged every 5 s, to tell whether the title asks for real trees at all.
pub(crate) fn tree_count_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TREE_COUNT").is_some())
}

/// Indirect draws of a tree family: the arguments as title memory holds
/// them (instances for draws, groups for mesh draws; the count buffer's
/// value when there is one), summed per family into [`TREE_INDIRECT`], and
/// the first one of each family logged raw.
static TREE_INDIRECT: std::sync::Mutex<[[u64; 4]; 4]> = std::sync::Mutex::new([[0; 4]; 4]);

fn tree_indirect(family: u8, kind: u32, arguments: u64, stride: u32, max: u32, count: Option<u64>) {
    if family == 3 && kind == 10 {
        let mut r = REAL_ARGS.lock().unwrap_or_else(|e| e.into_inner());
        if !r.contains(&arguments) {
            if r.len() >= 64 {
                r.remove(0);
            }
            r.push(arguments);
        }
    }
    {
        static ADDRS: std::sync::Mutex<Option<std::collections::HashSet<(u8, u64)>>> = std::sync::Mutex::new(None);
        let mut a = ADDRS.lock().unwrap_or_else(|e| e.into_inner());
        let set = a.get_or_insert_with(Default::default);
        // (the argument records by 64 KiB block, a few per family)
        if set.iter().filter(|e| e.0 == family).count() < 12 && set.insert((family, arguments >> 16)) {
            tracing::info!(family, kind, stride, max, counted = count.is_some(), "tree args at {arguments:#x}");
        }
    }
    let records = if let Some(at) = count {
        let mut c = [0u8; 4];
        if !crate::host::read_into(at as *const u8, &mut c) {
            return;
        }
        u32::from_le_bytes(c).min(max)
    } else {
        max
    };
    let n = records.min(256) as usize;
    let stride = stride.max(12) as usize;
    let mut buf = vec![0u8; stride * n.max(1)];
    if n > 0 && !crate::host::read_into(arguments as *const u8, &mut buf) {
        return;
    }
    let dw = |r: usize, i: usize| {
        let o = r * stride + i * 4;
        u64::from(u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]))
    };
    let mut work = 0u64;
    for r in 0..n {
        work += match kind {
            10 => dw(r, 0) * dw(r, 1).max(1) * dw(r, 2).max(1),
            _ => dw(r, 1),
        };
    }
    {
        let mut t = TREE_INDIRECT.lock().unwrap_or_else(|e| e.into_inner());
        let f = &mut t[usize::from(family.min(3))];
        f[0] += 1;
        f[1] += u64::from(records);
        f[2] += work;
        f[3] += u64::from(count.is_some());
    }
    static RAW: [std::sync::atomic::AtomicU32; 4] = [const { std::sync::atomic::AtomicU32::new(0) }; 4];
    if RAW[usize::from(family.min(3))].fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 600 {
        let first: Vec<u64> = (0..(stride / 4).min(8)).map(|i| if n > 0 { dw(0, i) } else { 0 }).collect();
        tracing::info!(family, kind, stride, max, records, counted = count.is_some(), first = ?first, "tree indirect sample");
    }
}

/// Read backs of tree draws' arguments as the card holds them (one in 16):
/// family, kind, stride, records, whether compacted, and the bytes, which
/// start as 0xFF until the list has run (`defer_read_back`).
type TreeBack = (u8, u32, u32, u32, bool, Box<[u8]>);
static TREE_BACKS: std::sync::Mutex<Vec<TreeBack>> = std::sync::Mutex::new(Vec::new());

#[allow(clippy::too_many_arguments)]
fn tree_read_back(
    list: &HostList,
    family: u8,
    kind: u32,
    stride: u32,
    max: u32,
    args: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    offset: u64,
    managed: bool,
) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) % 32 >= 2 {
        return;
    }
    let records = max.clamp(1, 64);
    let len = (stride.max(12) * records) as usize;
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(back) = host.read_back_buffer(len as u64) else {
        return;
    };
    let mut dst = vec![0xFFu8; len].into_boxed_slice();
    let at = dst.as_mut_ptr();
    list.end_render_pass();
    list.flush_buffer_barriers();
    // SAFETY: an open list outside a render pass; the arguments buffer is in
    // a read state after `ExecuteIndirect`; the read-back buffer is held by
    // the list until it is reset; `dst` lives in `TREE_BACKS` until read.
    unsafe { list.list.CopyBufferRegion(&back, 0, args, offset, len as u64) };
    list.defer_read_back(back, at, [len, 1, len]);
    let mut backs = TREE_BACKS.lock().unwrap_or_else(|e| e.into_inner());
    if backs.len() < 4096 {
        backs.push((family, kind, stride.max(12), records, managed, dst));
    }
}

/// What [`TREE_BACKS`] read so far: per family, read backs done, records,
/// records with work, total work (instances or mesh groups); and one sample.
fn tree_backs_summary() -> String {
    let mut backs = TREE_BACKS.lock().unwrap_or_else(|e| e.into_inner());
    let mut sum = [[0u64; 4]; 8];
    let mut sample: [Option<String>; 8] = Default::default();
    let mut kept = Vec::new();
    for b in backs.drain(..) {
        let (family, kind, stride, records, managed, ref data) = b;
        let dw = |r: usize, i: usize| {
            let o = r * stride as usize + i * 4;
            u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]])
        };
        if dw(0, 0) == u32::MAX && dw(0, 1) == u32::MAX {
            kept.push(b);
            continue;
        }
        let f = &mut sum[usize::from(family.min(7))];
        f[0] += 1;
        for r in 0..records as usize {
            let w = if kind == 10 {
                u64::from(dw(r, 0)) * u64::from(dw(r, 1).max(1)) * u64::from(dw(r, 2).max(1))
            } else {
                u64::from(dw(r, 1))
            };
            f[1] += 1;
            f[2] += u64::from(w > 0);
            f[3] += w;
        }
        let s = &mut sample[usize::from(family.min(7))];
        if s.is_none() {
            *s = Some(format!(
                "k{kind} s{stride} n{records} m{} [{},{},{}]",
                u8::from(managed),
                dw(0, 0),
                dw(0, 1),
                dw(0, 2)
            ));
        }
    }
    if kept.len() < 4096 {
        *backs = kept;
    }
    let one = |k: usize| format!("backs={} records={} with_work={} work={} e.g. {}", sum[k][0], sum[k][1], sum[k][2], sum[k][3], sample[k].as_deref().unwrap_or("-"));
    format!("octa({}) real({}) octa_src({}) real_src({})", one(1), one(3), one(5), one(7))
}

/// Draws of a tree family dropped (`pipeline::note_trace_drop`), by reason,
/// logged with the binds.
static TREE_DROPS: std::sync::Mutex<Option<std::collections::HashMap<(u8, String), u64>>> =
    std::sync::Mutex::new(None);

pub(crate) fn tree_drop(family: u8, reason: &str) {
    let mut d = TREE_DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *d.get_or_insert_with(Default::default).entry((family, reason.to_owned())).or_insert(0) += 1;
}

fn tree_count(family: u8) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static LAST: AtomicU64 = AtomicU64::new(0);
    COUNTS[usize::from(family.min(3))].fetch_add(1, Relaxed);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if last == 0 {
        LAST.store(now, Relaxed);
    } else if now.saturating_sub(last) >= 5000 && LAST.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
        let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
        let drops = TREE_DROPS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut drops: Vec<String> = drops.into_iter().map(|((f, r), n)| format!("f{f}:{r}={n}")).collect();
        drops.sort();
        let ind = std::mem::take(&mut *TREE_INDIRECT.lock().unwrap_or_else(|e| e.into_inner()));
        tracing::info!(
            octa_calls = ind[1][0], octa_records = ind[1][1], octa_work = ind[1][2], octa_counted = ind[1][3],
            real_calls = ind[3][0], real_records = ind[3][1], real_work = ind[3][2], real_counted = ind[3][3],
            "tree indirect"
        );
        tracing::info!(card = %tree_backs_summary(), "tree indirect on the card");
        tracing::info!(
            other = c[0], octa_standin = c[1], foliage_standin = c[2], real_foliage = c[3],
            drops = %drops.join(" "), seconds = (now - last) / 1000, "tree binds"
        );
    }
}

/// `VICTORY_STANDIN_ATLAS`: log the stand-ins' atlases (`bind` of `t258`).
fn standin_atlas_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_STANDIN_ATLAS").is_some())
}

thread_local! {
    /// The draw being bound is one of the far trees' stand-ins (`bind_inner`).
    static STANDIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn readable_resolved(list: &HostList, kind: ResourceType, placed: Option<&View>, view: &View) {
    readable_resolved_in(list, kind, placed, view, None);
}

fn readable_resolved_in(
    list: &HostList,
    kind: ResourceType,
    placed: Option<&View>,
    view: &View,
    mut barriers: Option<&mut Vec<(usize, usize, u32)>>,
) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let is_placed = placed.is_some();
    let view = placed.unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        list.buffer_state(
            &shadow.buffer,
            if kind == ResourceType::Uav {
                crate::host::BUFFER_WRITE
            } else {
                crate::host::BUFFER_READ
            },
        );
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.gpu_writes(list, address, len, crate::host::WriteOrigin::ViewUav);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, desc), ResourceType::Srv) => {
            if STANDIN.get() {
                crate::resource::want_full(*resource as This);
                if standin_atlas_on() && crate::resource::texture_memory(*resource as This).is_some() {
                    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<usize>>> = std::sync::Mutex::new(None);
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    let set = seen.get_or_insert_with(Default::default);
                    if set.len() < 300 && set.insert(*resource) {
                        tracing::info!(
                            first_viewed_level = desc.map_or(0, |d| crate::resource::first_mip(&d)),
                            texture = %crate::resource::describe_texture(*resource as This).unwrap_or_default(),
                            "stand-in read texture"
                        );
                    }
                }
            }
            if let Some(copy) = crate::resource::made_copy(*resource as This) {
                copy.note_read();
            }
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This).is_some_and(|source| {
                if let Some(copy) = crate::resource::made_copy(source) {
                    copy.note_read();
                }
                if let Some(b) = barriers.as_deref_mut() {
                    flush_read_barriers_vec(list, b);
                }
                list.end_render_pass();
                list.flush_pending_clears();
                list.flush_buffer_barriers();
                crate::texture::alias(list, *resource as This, source)
            });
            if !aliased
                && let Some(t) = crate::resource::host_resource(*resource as This)
                && crate::texture::title_written(&t)
            {
                // Of a texture the title placed, the mips the view shows.
                let first = match (is_placed, view) {
                    (true, View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                if list.needs_texture_upload(&t, first) {
                    if let Some(b) = barriers.as_deref_mut() {
                        flush_read_barriers_vec(list, b);
                    }
                    list.end_render_pass();
                    list.flush_pending_clears();
                    list.flush_buffer_barriers();
                }
                crate::texture::upload_from(list, *resource as This, &t, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            if crate::resource::twin(*resource as This).is_some() {
                if let Some(b) = barriers.as_deref_mut() {
                    flush_read_barriers_vec(list, b);
                }
                list.twin_use(*resource as This, false, false);
            }
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            if let Some(b) = barriers {
                queue_read_barrier(list, b, *resource, state);
            } else {
                crate::list::ensure_state(list, *resource as This, state);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(t) = crate::resource::host_resource(*resource as This) {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            if let Some(copy) = crate::resource::made_copy(*resource as This) {
                copy.note_read();
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            let has_twin = crate::resource::twin(*resource as This).is_some();
            if has_twin && let Some(b) = barriers.as_deref_mut() {
                flush_read_barriers_vec(list, b);
            }
            if !has_twin || !list.twin_use(*resource as This, true, true) {
                if let Some(b) = barriers {
                    queue_read_barrier(list, b, *resource, UNORDERED_ACCESS);
                } else {
                    crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
                }
            }
        }
        _ => {}
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Some(l1) = list.list1.as_ref()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// Dense per-slot cache of `(host_copy, from, to)` for [`State::heap_buffers`].
struct HeapRanges<T>(Vec<Option<(T, u64, u64)>>);

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> HeapRanges<T> {
    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let slot = slot as usize;
        if range.is_none() && slot >= self.0.len() {
            return;
        }
        if slot >= self.0.len() {
            self.0.resize_with(slot + 1, || None);
        }
        self.0[slot] = range;
    }

    fn get(&self, slot: u32) -> Option<&(T, u64, u64)> {
        self.0.get(slot as usize)?.as_ref()
    }

    #[cfg(test)]
    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.0.iter().flatten()
    }
}

struct ShadowSpan {
    id: u64,
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    from: u64,
    to: u64,
    slots: Vec<u32>,
    dirty: bool,
}

/// Per-`HostHeap` state for [`State::heap_buffers`].
struct BufferSweep {
    last_frame: u64,
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    records: Vec<Option<[u32; 3]>>,
    spans: Vec<ShadowSpan>,
    span_index: crate::turbo::FastMap<u64, usize>,
    slot_pos: Vec<u32>,
    total_views: u32,
    any_dirty: bool,
}

impl Default for BufferSweep {
    fn default() -> Self {
        Self {
            last_frame: u64::MAX,
            passes: 0,
            ranges: HeapRanges::default(),
            records: Vec::new(),
            spans: Vec::new(),
            span_index: Default::default(),
            slot_pos: Vec::new(),
            total_views: 0,
            any_dirty: false,
        }
    }
}

impl BufferSweep {
    fn clear_all(&mut self) {
        self.ranges.0.clear();
        self.records.clear();
        self.spans.clear();
        self.span_index.clear();
        self.slot_pos.clear();
        self.total_views = 0;
        self.any_dirty = false;
    }

    fn set_slot_pos(&mut self, slot: u32, pos: u32) {
        let idx = slot as usize;
        if idx >= self.slot_pos.len() {
            self.slot_pos.resize(idx + 1, 0);
        }
        self.slot_pos[idx] = pos;
    }

    fn detach_slot(&mut self, slot: u32, shadow_id: u64, old_from: u64, old_to: u64) {
        self.total_views -= 1;
        let Some(&span_idx) = self.span_index.get(&shadow_id) else {
            return;
        };
        let pos = self.slot_pos[slot as usize] as usize;
        let span = &mut self.spans[span_idx];
        let last = span.slots.pop().expect("detached slot must exist in span");
        if pos < span.slots.len() {
            span.slots[pos] = last;
            self.slot_pos[last as usize] = pos as u32;
        }
        if span.slots.is_empty() {
            self.span_index.remove(&shadow_id);
            self.spans.swap_remove(span_idx);
            if span_idx < self.spans.len() {
                let moved_id = self.spans[span_idx].id;
                self.span_index.insert(moved_id, span_idx);
            }
        } else if old_from <= span.from || old_to >= span.to {
            span.dirty = true;
            self.any_dirty = true;
        }
    }

    fn attach_slot(
        &mut self,
        slot: u32,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        from: u64,
        to: u64,
    ) {
        self.total_views += 1;
        let id = shadow.id();
        if let Some(&span_idx) = self.span_index.get(&id) {
            let span = &mut self.spans[span_idx];
            let pos = span.slots.len() as u32;
            span.slots.push(slot);
            span.from = span.from.min(from);
            span.to = span.to.max(to);
            self.set_slot_pos(slot, pos);
        } else {
            let span_idx = self.spans.len();
            self.spans.push(ShadowSpan {
                id,
                shadow: shadow.clone(),
                from,
                to,
                slots: vec![slot],
                dirty: false,
            });
            self.span_index.insert(id, span_idx);
            self.set_slot_pos(slot, 0);
        }
    }

    fn set_range(
        &mut self,
        slot: u32,
        next: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    ) {
        match (self.ranges.get(slot), next) {
            (None, None) => {}
            (Some((old_s, old_f, old_t)), Some((new_s, new_f, new_t)))
                if std::sync::Arc::ptr_eq(old_s, &new_s) && *old_f == new_f && *old_t == new_t => {}
            (Some((old_s, old_f, old_t)), Some((new_s, new_f, new_t)))
                if std::sync::Arc::ptr_eq(old_s, &new_s) =>
            {
                let id = old_s.id();
                let (old_f, old_t) = (*old_f, *old_t);
                if let Some(Some((_, f, t))) = self.ranges.0.get_mut(slot as usize) {
                    *f = new_f;
                    *t = new_t;
                }
                if let Some(&span_idx) = self.span_index.get(&id) {
                    let span = &mut self.spans[span_idx];
                    if (old_f <= span.from && new_f > old_f) || (old_t >= span.to && new_t < old_t) {
                        span.dirty = true;
                        self.any_dirty = true;
                    }
                    span.from = span.from.min(new_f);
                    span.to = span.to.max(new_t);
                }
            }
            (Some((old_s, old_f, old_t)), next) => {
                let (old_id, old_f, old_t) = (old_s.id(), *old_f, *old_t);
                self.detach_slot(slot, old_id, old_f, old_t);
                if let Some((ref new_s, new_f, new_t)) = next {
                    self.attach_slot(slot, new_s, new_f, new_t);
                }
                self.ranges.set(slot, next);
            }
            (None, Some((new_s, new_f, new_t))) => {
                self.attach_slot(slot, &new_s, new_f, new_t);
                self.ranges.set(slot, Some((new_s, new_f, new_t)));
            }
        }
    }

    fn flush_dirty_spans(&mut self) {
        if !self.any_dirty {
            return;
        }
        for span in &mut self.spans {
            if !span.dirty {
                continue;
            }
            let mut from = u64::MAX;
            let mut to = 0u64;
            for &slot in &span.slots {
                if let Some((_, f, t)) = self.ranges.get(slot) {
                    from = from.min(*f);
                    to = to.max(*t);
                }
            }
            span.from = from;
            span.to = to;
            span.dirty = false;
        }
        self.any_dirty = false;
    }

    fn set_record(&mut self, slot: u32, record: Option<[u32; 3]>) {
        let slot = slot as usize;
        if record.is_none() && slot >= self.records.len() {
            return;
        }
        if slot >= self.records.len() {
            self.records.resize(slot + 1, None);
        }
        self.records[slot] = record;
    }

    fn prune_absent_slots(&mut self, active_slots: &[u32]) {
        let len = self.ranges.0.len().max(self.records.len());
        if len == 0 {
            return;
        }
        let mut present = vec![false; len];
        for &slot in active_slots {
            if let Some(entry) = present.get_mut(slot as usize) {
                *entry = true;
            }
        }
        for (idx, alive) in present.into_iter().enumerate() {
            if !alive {
                self.set_range(idx as u32, None);
                self.set_record(idx as u32, None);
            }
        }
    }
}

fn claim_heap_buffer_frame(host_id: u64, frame: u64) -> bool {
    static CLAIMED: std::sync::Mutex<Option<crate::turbo::FastMap<u64, u64>>> =
        std::sync::Mutex::new(None);
    let mut claimed = CLAIMED.lock().unwrap_or_else(|e| e.into_inner());
    let map = claimed.get_or_insert_with(Default::default);
    let entry = map.entry(host_id).or_insert(u64::MAX);
    if *entry == frame {
        return false;
    }
    *entry = frame;
    true
}

static HEAP_BUFFER_RANGES: std::sync::Mutex<Option<crate::turbo::FastMap<u64, BufferSweep>>> =
    std::sync::Mutex::new(None);

/// The ids of the copies the heap buffer passes hold (a slot of a view
/// heap views them), for the log of what keeps windows alive.
pub(crate) fn heap_held_ids() -> std::collections::HashSet<u64> {
    let kept = HEAP_BUFFER_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    kept.iter()
        .flat_map(|m| m.values())
        .flat_map(|s| s.spans.iter().map(|span| span.id))
        .collect()
}

fn heap_buffer_pass_if_needed(
    heap: &crate::descriptor::HeapBacking,
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
) -> Option<Vec<crate::host::aside::Refresh>> {
    {
        let mut kept = HEAP_BUFFER_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let sweep = kept
            .get_or_insert_with(Default::default)
            .entry(host.id())
            .or_default();
        if sweep.last_frame == frame {
            return None;
        }
        sweep.last_frame = frame;
    }
    Some(heap_buffer_pass(heap, host, frame))
}

fn heap_buffer_pass(
    heap: &crate::descriptor::HeapBacking,
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    let (skip, verify) = heap_skip();
    let changed = host.buffer_changes();
    struct LookupJob {
        index: u32,
        handle: u64,
        record: Option<[u32; 3]>,
        again: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    }
    enum LookupOutcome {
        Null,
        Kept,
        Updated(Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>),
    }

    let (slots_len, to_lookup) = {
        let mut kept = HEAP_BUFFER_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let sweep = kept
            .get_or_insert_with(Default::default)
            .entry(host.id())
            .or_default();
        sweep.last_frame = frame;
        let full_pass = is_full_heap_sweep(sweep.passes, heap_full_every());
        let slots = if full_pass {
            let active = host.buffer_slots();
            if skip && !verify {
                sweep.prune_absent_slots(&active);
            } else {
                sweep.clear_all();
            }
            active
        } else {
            changed
        };
        sweep.passes += 1;

        let mut skipped_fast = 0u64;
        let mut to_lookup = Vec::new();
        for &index in &slots {
            if host.copied_tabled(index, frame) {
                sweep.set_range(index, None);
                if skip {
                    sweep.set_record(index, None);
                }
                continue;
            }
            let Some(handle) = heap.handle(index) else {
                sweep.set_range(index, None);
                if skip {
                    sweep.set_record(index, None);
                }
                continue;
            };
            let record = if skip {
                crate::descriptor::record_at_direct(handle)
            } else {
                None
            };
            if skip {
                let same_record = record.is_some()
                    && sweep.ranges.get(index).is_some()
                    && sweep.records.get(index as usize).and_then(Option::as_ref) == record.as_ref();
                if !verify
                    && same_record
                    && let Some(words) = record
                    && host.is_mirrored(index, words)
                    && crate::descriptor::record_still_live(words)
                {
                    skipped_fast += 1;
                    continue;
                }
            }
            let again = if skip {
                kept_if_same(
                    sweep.ranges.get(index),
                    sweep.records.get(index as usize).and_then(Option::as_ref),
                    record,
                )
            } else {
                None
            };
            to_lookup.push(LookupJob {
                index,
                handle,
                record,
                again,
            });
        }
        if skipped_fast > 0 {
            HEAP_SKIPPED[0].fetch_add(skipped_fast, Ordering::Relaxed);
        }
        (slots.len(), to_lookup)
    };

    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = std::sync::atomic::AtomicBool::new(
        !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none(),
    );
    let run_one = |n: usize, job: &LookupJob| -> LookupOutcome {
        let Some(view) = host.mirror(job.index, job.handle, true) else {
            return LookupOutcome::Null;
        };
        if alive.load(Ordering::Relaxed)
            && n % 64 == 63
            && let Some(why) = crate::descriptor::host::device_removed()
        {
            alive.store(false, Ordering::Relaxed);
            if !GONE.swap(true, Ordering::Relaxed) {
                let from_i = n.saturating_sub(63);
                let last: Vec<String> = to_lookup[from_i..=n]
                    .iter()
                    .filter_map(|j| {
                        crate::descriptor::view(j.handle).map(|v| format!("{}: {v:?}", j.index))
                    })
                    .map(|s| s.chars().take(200).collect())
                    .collect();
                tracing::error!(
                    why,
                    slot = job.index,
                    "the host device went while buffer views of the heap were made; one of: {last:#?}"
                );
                crate::host::log_removal_context();
            }
        }
        if job.again.is_some() {
            HEAP_SKIPPED[0].fetch_add(1, Ordering::Relaxed);
            if !verify {
                return LookupOutcome::Kept;
            }
        }
        let found = crate::descriptor::host::buffer_copy(&view).map(|(shadow, address, len)| {
            #[cfg(feature = "diagnostics")]
            if host.shows(job.index, &shadow.buffer) == Some(false) {
                HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            }
            (shadow, address, address + len)
        });
        if let Some(kept_range) = &job.again
            && !verify_heap_skip_match_arc(kept_range, found.as_ref())
        {
            let mismatches = HEAP_SKIPPED[1].fetch_add(1, Ordering::Relaxed) + 1;
            if mismatches.is_power_of_two() {
                tracing::warn!(
                    mismatches,
                    index = job.index,
                    "KLBF_HEAP_SKIP_VERIFY: a slot with the same record would have kept a range that changed"
                );
            }
        }
        LookupOutcome::Updated(found)
    };

    let outcomes: Vec<LookupOutcome> = if to_lookup.len() > 256 {
        const LOOKUP_CHUNK: usize = 64;
        let chunk_count = to_lookup.len().div_ceil(LOOKUP_CHUNK);
        let chunks_out: Vec<std::sync::OnceLock<Vec<LookupOutcome>>> =
            (0..chunk_count).map(|_| std::sync::OnceLock::new()).collect();
        crate::turbo::parallel_for(chunk_count, |c| {
            let lo = c * LOOKUP_CHUNK;
            let hi = (lo + LOOKUP_CHUNK).min(to_lookup.len());
            let mut local = Vec::with_capacity(hi - lo);
            for (offset, job) in to_lookup[lo..hi].iter().enumerate() {
                local.push(run_one(lo + offset, job));
            }
            let _ = chunks_out[c].set(local);
        });
        let mut all = Vec::with_capacity(to_lookup.len());
        for slot in chunks_out {
            if let Some(mut chunk) = slot.into_inner() {
                all.append(&mut chunk);
            }
        }
        all
    } else {
        to_lookup
            .iter()
            .enumerate()
            .map(|(n, job)| run_one(n, job))
            .collect()
    };

    let (views, copies, bytes, refreshes) = {
        let mut kept = HEAP_BUFFER_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let sweep = kept
            .get_or_insert_with(Default::default)
            .entry(host.id())
            .or_default();
        for (job, outcome) in to_lookup.into_iter().zip(outcomes) {
            match outcome {
                LookupOutcome::Null => {
                    sweep.set_range(job.index, None);
                    if skip {
                        sweep.set_record(job.index, None);
                    }
                }
                LookupOutcome::Kept => {}
                LookupOutcome::Updated(found) => {
                    if skip {
                        sweep.set_record(job.index, found.is_some().then_some(job.record).flatten());
                    }
                    sweep.set_range(job.index, found);
                }
            }
        }
        sweep.flush_dirty_spans();
        let views = sweep.total_views;
        let copies = sweep.spans.len();
        let bytes: u64 = sweep.spans.iter().map(|s| s.to - s.from).sum();
        static WHOLE: std::sync::Mutex<Option<crate::turbo::FastMap<u64, u64>>> =
            std::sync::Mutex::new(None);
        let mut whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
        let whole = whole.get_or_insert_with(Default::default);
        static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let every = *EVERY.get_or_init(|| {
            std::env::var("VICTORY_UNWATCHED_FRAMES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1)
        });
        let mut out = Vec::with_capacity(copies);
        for span in &sweep.spans {
            if span.shadow.unwatched() {
                match whole.get(&span.id) {
                    Some(&last) if frame < last + every => continue,
                    _ => {
                        whole.insert(span.id, frame);
                    }
                }
            }
            let (s_start, s_len) = span.shadow.span();
            let to = span.to.min(s_start + s_len);
            if to > span.from {
                out.push((span.shadow.clone(), span.from, to));
            }
        }
        (views, copies, bytes, out)
    };

    let hb_us = started.elapsed().as_micros() as u64;
    HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
    HEAP_BUFFER_MICROS.fetch_add(hb_us, Ordering::Relaxed);
    crate::profiler::add(crate::profiler::Metric::HeapBufUs, hb_us);
    crate::profiler::add(crate::profiler::Metric::HeapBufLooked, slots_len as u64);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots_len,
            views,
            copies,
            mb = bytes >> 20,
            ms = hb_us / 1000,
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    refreshes
}

fn parse_heap_full_every(raw: Option<&std::ffi::OsStr>) -> u64 {
    raw.and_then(|s| s.to_str())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(256)
}

fn heap_full_every() -> u64 {
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| parse_heap_full_every(std::env::var_os("VICTORY_HEAP_FULL_EVERY").as_deref()))
}

fn is_full_heap_sweep(passes: u64, every: u64) -> bool {
    if every == 0 {
        passes == 0
    } else {
        passes.is_multiple_of(every)
    }
}

fn heap_skip_flags(
    skip: Option<&std::ffi::OsStr>,
    verify: Option<&std::ffi::OsStr>,
) -> (bool, bool) {
    let on = |v: Option<&std::ffi::OsStr>| v.is_some_and(|s| s == "1");
    (on(skip), on(verify))
}

/// `KLBF_HEAP_SKIP=1` (opt-in default `0`): keeps a written slot's cached
/// buffer copy/range when its `[tag, index, generation]` record is unchanged.
/// `KLBF_HEAP_SKIP_VERIFY=1` (with it): runs the full lookup anyway and counts
/// + logs any mismatch in [`HEAP_SKIPPED`][1].
fn heap_skip() -> (bool, bool) {
    static ON: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        heap_skip_flags(
            std::env::var_os("KLBF_HEAP_SKIP").as_deref(),
            std::env::var_os("KLBF_HEAP_SKIP_VERIFY").as_deref(),
        )
    })
}

/// (`KLBF_HEAP_SKIP`) `[0]`: slots kept without lookup; `[1]`: verify mismatches.
pub(crate) static HEAP_SKIPPED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn kept_if_same<T: Clone>(
    range: Option<&(T, u64, u64)>,
    was: Option<&[u32; 3]>,
    now: Option<[u32; 3]>,
) -> Option<(T, u64, u64)> {
    let (record, range) = (was?, range?);
    (now? == *record).then(|| range.clone())
}

#[cfg(test)]
fn verify_heap_skip_match<T: PartialEq>(
    kept: &(T, u64, u64),
    found: Option<&(T, u64, u64)>,
) -> bool {
    found.is_some_and(|f| f.0 == kept.0 && f.1 == kept.1 && f.2 == kept.2)
}

fn verify_heap_skip_match_arc(
    kept: &(std::sync::Arc<crate::shadow::Shadow>, u64, u64),
    found: Option<&(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
) -> bool {
    found.is_some_and(|(s, f, t)| std::sync::Arc::ptr_eq(s, &kept.0) && (*f, *t) == (kept.1, kept.2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_stage_floor_guarantees_progress_past_sweep_overhead() {
        let span = std::time::Duration::from_millis(8);
        let zero = std::time::Duration::ZERO;
        let past_cap = std::time::Duration::from_millis(9);
        assert!(!State::texture_upload_time_exceeded(true, 0, zero, zero, span, 0));
        assert!(!State::texture_upload_time_exceeded(true, 15, past_cap, span, span, 10));
        assert!(State::texture_upload_time_exceeded(true, 16, past_cap, span, span, 0));
        assert!(State::texture_upload_time_exceeded(false, 0, past_cap, span, span, 0));
        assert!(State::texture_upload_time_exceeded(true, 3, past_cap, span, span, 128));
        assert!(State::texture_upload_time_exceeded(
            true,
            3,
            std::time::Duration::from_millis(16),
            span,
            span,
            0
        ));
    }

    #[test]
    fn texture_stage_reports_only_conflicting_values_that_both_parse() {
        let mut conflict = None;
        let value = texture_stage_budget(Some(" 128 "), Some("256"), 1024, |stage, queue| {
            conflict = Some((stage, queue));
        });
        assert_eq!(value, 128);
        assert_eq!(conflict, Some((128, 256)));

        let unexpected = |_, _| panic!("no conflicting values");
        assert_eq!(texture_stage_budget(Some("128"), Some("128"), 1024, unexpected), 128);
        assert_eq!(texture_stage_budget(Some("invalid"), Some("256"), 1024, unexpected), 256);
        assert_eq!(texture_stage_budget(None, None, 1024, unexpected), 1024);
    }

    static DROPPED_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn dispatch_without_a_pipeline_preserves_the_batch() {
        let _guard = DROPPED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::indirect::batch::{TABLE, Table};
        let Some(host) = crate::host::host() else { return };
        let list = host.new_list().unwrap();
        let (_, jobs) = list.scratch(TABLE).unwrap();
        let buffer = host.uav_buffer(512).unwrap();
        let mut state = State::default();
        state.batch = Some(Batch {
            // SAFETY: the list retains the mapped table until cancellation or reset.
            table: unsafe { Table::new(jobs, 0, 0, Default::default()) },
            args: buffer.clone(),
            counts: buffer,
            wrote: false,
        });

        state.dispatch(&list, 1, 1, 1);
        assert!(state.batch.as_ref().is_some_and(|batch| !batch.wrote));
        state.copied();
        assert!(state.batch.is_none());
    }

    #[test]
    fn heap_skip_flags_default_off_and_verify_detects_mismatches() {
        use std::ffi::OsStr;
        assert_eq!(heap_skip_flags(None, None), (false, false));
        assert_eq!(heap_skip_flags(Some(OsStr::new("0")), Some(OsStr::new("0"))), (false, false));
        assert_eq!(heap_skip_flags(Some(OsStr::new("1")), None), (true, false));
        assert_eq!(heap_skip_flags(Some(OsStr::new("1")), Some(OsStr::new("1"))), (true, true));

        let mut ranges = HeapRanges::default();
        ranges.set(4, Some(("shadow_a", 0x100u64, 0x200u64)));
        let rec = [0x5649_4557u32, 7, 12];
        assert_eq!(
            kept_if_same(ranges.get(4), Some(&rec), Some(rec)),
            Some(("shadow_a", 0x100, 0x200))
        );
        assert_eq!(
            kept_if_same(ranges.get(4), Some(&rec), Some([0x5649_4557, 7, 13])),
            None,
            "generation change must invalidate"
        );
        assert_eq!(kept_if_same(ranges.get(4), Some(&rec), None), None);
        assert_eq!(kept_if_same(ranges.get(4), None, Some(rec)), None);
        ranges.0.clear();
        assert_eq!(kept_if_same(ranges.get(4), Some(&rec), Some(rec)), None);

        let kept = ("shadow_a", 0x100u64, 0x200u64);
        assert!(verify_heap_skip_match(&kept, Some(&("shadow_a", 0x100, 0x200))));
        assert!(!verify_heap_skip_match(&kept, Some(&("shadow_b", 0x100, 0x200))));
        assert!(!verify_heap_skip_match(&kept, Some(&("shadow_a", 0x100, 0x300))));
        assert!(!verify_heap_skip_match(&kept, None));
    }

    #[test]
    fn heap_full_every_and_prune_absent_slots_keep_live_records() {
        use std::ffi::OsStr;
        assert_eq!(parse_heap_full_every(None), 256);
        assert_eq!(parse_heap_full_every(Some(OsStr::new("0"))), 0);
        assert_eq!(parse_heap_full_every(Some(OsStr::new("64"))), 64);
        assert_eq!(parse_heap_full_every(Some(OsStr::new("bad"))), 256);

        assert!(is_full_heap_sweep(0, 0));
        assert!(!is_full_heap_sweep(16, 0));
        assert!(is_full_heap_sweep(0, 256));
        assert!(!is_full_heap_sweep(16, 256));
        assert!(is_full_heap_sweep(256, 256));

        let mut sweep = BufferSweep::default();
        sweep.set_record(1, Some([1, 2, 3]));
        sweep.set_record(4, Some([4, 5, 6]));
        sweep.prune_absent_slots(&[4, 99]);
        assert_eq!(sweep.records.get(1).copied().flatten(), None);
        assert_eq!(sweep.records.get(4).copied().flatten(), Some([4, 5, 6]));
    }

    #[test]
    fn buffer_sweep_incremental_spans_match_full_scan_on_all_mutations() {
        let Some(_host) = crate::host::host() else {
            return;
        };
        let mut backing_a = vec![0u8; 64 << 10];
        let mut backing_b = vec![0u8; 64 << 10];
        let addr_a = backing_a.as_mut_ptr() as u64;
        let addr_b = backing_b.as_mut_ptr() as u64;
        let tag_a = 0x5A1D_0001usize;
        let tag_b = 0x5A1D_0002usize;
        crate::shadow::register(tag_a, addr_a, 64 << 10);
        crate::shadow::register(tag_b, addr_b, 64 << 10);
        let sa = crate::shadow::find(addr_a, 4096).expect("shadow a");
        let sb = crate::shadow::find(addr_b, 4096).expect("shadow b");

        let assert_matches_scan = |sweep: &BufferSweep| {
            let mut expected: crate::turbo::FastMap<u64, (u64, u64)> = Default::default();
            let mut count = 0u32;
            for (shadow, from, to) in sweep.ranges.ranges() {
                count += 1;
                let entry = expected.entry(shadow.id()).or_insert((*from, *to));
                entry.0 = entry.0.min(*from);
                entry.1 = entry.1.max(*to);
            }
            assert_eq!(sweep.total_views, count);
            assert_eq!(sweep.spans.len(), expected.len());
            for span in &sweep.spans {
                assert!(!span.dirty);
                assert_eq!(expected.get(&span.id), Some(&(span.from, span.to)));
            }
        };

        let mut sweep = BufferSweep::default();
        // Inserts across two shadows.
        sweep.set_range(0, Some((sa.clone(), addr_a + 100, addr_a + 300)));
        sweep.set_range(1, Some((sa.clone(), addr_a + 200, addr_a + 500)));
        sweep.set_range(2, Some((sa.clone(), addr_a + 250, addr_a + 350)));
        sweep.set_range(3, Some((sb.clone(), addr_b + 64, addr_b + 128)));
        sweep.flush_dirty_spans();
        assert_matches_scan(&sweep);

        // Interior update does not mark dirty and keeps exact span.
        sweep.set_range(2, Some((sa.clone(), addr_a + 260, addr_a + 340)));
        assert!(!sweep.any_dirty);
        sweep.flush_dirty_spans();
        assert_matches_scan(&sweep);

        // Widen left & right boundaries in O(1) without dirty rebuild.
        sweep.set_range(0, Some((sa.clone(), addr_a + 50, addr_a + 300)));
        sweep.set_range(1, Some((sa.clone(), addr_a + 200, addr_a + 600)));
        assert!(!sweep.any_dirty);
        sweep.flush_dirty_spans();
        assert_matches_scan(&sweep);

        // Shrink boundary slot -> triggers dirty rebuild to exact min/max.
        sweep.set_range(0, Some((sa.clone(), addr_a + 180, addr_a + 300)));
        assert!(sweep.any_dirty);
        sweep.flush_dirty_spans();
        assert_matches_scan(&sweep);

        // Replace slot 1 (upper boundary) with shadow B -> shrinks A and widens B.
        sweep.set_range(1, Some((sb.clone(), addr_b + 32, addr_b + 512)));
        sweep.flush_dirty_spans();
        assert_matches_scan(&sweep);

        // Remove slot 3 and prune absent slots (drops slot 2, leaving 0 on A and 1 on B).
        sweep.set_range(3, None);
        sweep.flush_dirty_spans();
        assert_matches_scan(&sweep);

        sweep.prune_absent_slots(&[0]);
        sweep.flush_dirty_spans();
        assert_matches_scan(&sweep);

        // Clear remaining slot -> spans empty.
        sweep.set_range(0, None);
        sweep.flush_dirty_spans();
        assert_matches_scan(&sweep);

        crate::shadow::unregister(tag_b, addr_b);
        crate::shadow::unregister(tag_a, addr_a);
    }

    #[test]
    fn table_memo_hits_and_invalidates_on_epoch_heap_id_or_record_change() {
        assert_eq!(parse_table_memo(None), 1);
        assert_eq!(parse_table_memo(Some("0")), 0);
        assert_eq!(parse_table_memo(Some("off")), 0);
        assert_eq!(parse_table_memo(Some("1")), 1);
        assert_eq!(parse_table_memo(Some("verify")), 2);
        assert_eq!(parse_table_memo(Some("2")), 2);

        let mut st = State::default();
        let e1 = st.current_epoch();
        let tex_e1 = st.tex_epoch;
        let buf_e1 = st.buf_epoch;
        let key1: EntryKey = (10, 0x1000, [1, 2, 3], ResourceType::Srv, false, 0);
        let seen_w = Seen::WritableTexture(0x3000, 0x4000);
        st.entry_memo.insert(key1, (tex_e1, false, seen_w));

        // Hit on exact `(host_id, handle, record, kind, stores, tested_depth)` + scoped epoch.
        assert!(
            st.entry_memo
                .get(&key1)
                .is_some_and(|&(e, _, seen)| e == st.seen_epoch(seen))
        );

        // Different host_id (remapped/recreated heap) must miss.
        let key_other_heap: EntryKey = (11, 0x1000, [1, 2, 3], ResourceType::Srv, false, 0);
        assert!(!st.entry_memo.contains_key(&key_other_heap));

        // Overwritten descriptor record words must miss.
        let key_overwritten: EntryKey = (10, 0x1000, [1, 2, 4], ResourceType::Srv, false, 0);
        assert!(!st.entry_memo.contains_key(&key_overwritten));

        // Barrier / sync bumps scoped epochs -> invalidates writable texture & buffer view memo.
        st.view_memo.insert((0x4000, 1), (buf_e1, 0x5000, 0, Some(0x8000)));
        st.synced();
        let e2 = st.current_epoch();
        assert_ne!(e1, e2);
        assert!(
            !st.entry_memo
                .get(&key1)
                .is_some_and(|&(e, _, seen)| e == st.seen_epoch(seen))
        );
        assert!(
            !st.view_memo
                .get(&(0x4000, 1))
                .is_some_and(|&(e, ptr, bgen, _)| e == st.buf_epoch && bgen == st.buf_gen(ptr))
        );

        // `tables_done` clears memos, `fresh_tables`, and resets recording id.
        st.recording = 42;
        st.fresh_tables.insert(
            (10, 0x2000, 4, 0xabcd),
            FreshTable {
                first: 128,
                epoch: e2,
                ready: vec![((0x1234, 2, 0, false, 0), true)],
            },
        );
        st.tables_done();
        assert!(st.entry_memo.is_empty());
        assert!(st.view_memo.is_empty());
        assert!(st.fresh_tables.is_empty());
        assert_eq!(st.recording, 0);
    }

    #[test]
    fn deferred_copy_batch_flushes_on_close_switch_migration_and_discards_on_drop() {
        // 1. Multiple draws on one list coalesce into a single flush at `close()`.
        let mut st_a = State::default();
        let batch_a = st_a.ensure_copy_batch(101);
        batch_a.lock().unwrap().test_pending += 3;
        let batch_a_again = st_a.ensure_copy_batch(101);
        assert!(std::sync::Arc::ptr_eq(&batch_a, &batch_a_again));
        batch_a_again.lock().unwrap().test_pending += 5;
        assert_eq!(batch_a.lock().unwrap().test_flushes, 0);
        st_a.close();
        assert_eq!(batch_a.lock().unwrap().test_flushes, 1);
        assert_eq!(batch_a.lock().unwrap().test_pending, 0);

        // 2. Interleaving a second list on the SAME thread flushes the first
        //    list BEFORE `ListViews` for the thread can be cleared.
        let mut st_1 = State::default();
        let b1 = st_1.ensure_copy_batch(201);
        b1.lock().unwrap().test_pending += 4;
        let mut st_2 = State::default();
        let b2 = st_2.ensure_copy_batch(202);
        assert_eq!(
            b1.lock().unwrap().test_flushes,
            1,
            "switching recordings on the same thread must flush prior pending copies"
        );
        b2.lock().unwrap().test_pending += 2;
        let epoch_before = st_2.memo_epoch();
        st_2.set_heaps(&[]);
        assert_eq!(
            b2.lock().unwrap().test_flushes,
            0,
            "redundant set_heaps with unchanged heaps must not flush"
        );
        assert_eq!(
            st_2.memo_epoch(),
            epoch_before,
            "redundant set_heaps must not bump memo_epoch"
        );
        st_2.heaps = [0x1234, 0];
        st_2.set_heaps(&[]);
        assert_eq!(
            b2.lock().unwrap().test_flushes,
            1,
            "changing heaps in set_heaps must flush"
        );
        assert_ne!(
            st_2.memo_epoch(),
            epoch_before,
            "changing heaps in set_heaps must bump memo_epoch"
        );

        // 3. Cross-thread migration of the same State flushes old thread's Arc
        //    and creates a fresh Arc so each Arc owns only one thread's ListViews.
        let mut st_m = State::default();
        let bm_old = st_m.ensure_copy_batch(301);
        bm_old.lock().unwrap().test_pending += 6;
        let (st_m, bm_new) = std::thread::spawn(move || {
            let new_arc = st_m.ensure_copy_batch(301);
            (st_m, new_arc)
        })
        .join()
        .unwrap();
        assert!(!std::sync::Arc::ptr_eq(&bm_old, &bm_new));
        assert_eq!(
            bm_old.lock().unwrap().test_flushes,
            1,
            "migrating threads must flush the previous thread's batch first"
        );
        drop(st_m);

        // 4. Unclosed/abandoned State discards pending copies on Drop so a later
        //    thread-switch flush can never write into released dynamic slots.
        let b_abandoned = {
            let mut st_drop = State::default();
            let arc = st_drop.ensure_copy_batch(401);
            arc.lock().unwrap().test_pending += 7;
            arc
        };
        assert_eq!(b_abandoned.lock().unwrap().test_discards, 1);
        assert_eq!(b_abandoned.lock().unwrap().test_pending, 0);
        // Switching to a new recording afterwards must not spuriously flush discarded work.
        let mut st_next = State::default();
        let _ = st_next.ensure_copy_batch(402);
        assert_eq!(b_abandoned.lock().unwrap().test_flushes, 0);
        st_next.tables_done();
    }

    #[test]
    fn read_barriers_deduplicate_merge_read_states_and_split_conflicts() {
        let mut barriers = Vec::new();
        assert!(push_read_barrier(&mut barriers, 0x1000, 0xA000, SHADER_RESOURCE));
        // Duplicate exact state is a no-op.
        assert!(push_read_barrier(&mut barriers, 0x1000, 0xA000, SHADER_RESOURCE));
        assert_eq!(barriers.len(), 1);
        // Compatible read-only depth+SRV merges on the same resource (or same host ptr).
        assert!(push_read_barrier(
            &mut barriers,
            0x2000,
            0xA000,
            DEPTH_READ | SHADER_RESOURCE
        ));
        assert_eq!(barriers.len(), 1);
        assert_eq!(barriers[0].2, DEPTH_READ | SHADER_RESOURCE);
        // Distinct texture appends cleanly.
        assert!(push_read_barrier(&mut barriers, 0x3000, 0xB000, SHADER_RESOURCE));
        assert_eq!(barriers.len(), 2);
        // Conflicting write state (UAV = 0x8) returns false so caller flushes first.
        assert!(!push_read_barrier(&mut barriers, 0x1000, 0xA000, 0x8));

        // Dropping un-flushed barriers on mid-bind draw abort must bump memo_epoch.
        let mut st = State::default();
        let _ = st.current_epoch();
        let e1 = st.memo_epoch();
        st.drop_read_barriers();
        assert_eq!(st.memo_epoch(), e1, "empty drop_read_barriers is a no-op");
        st.read_barriers.push((0x1000, 0xA000, SHADER_RESOURCE));
        st.drop_read_barriers();
        assert!(st.read_barriers.is_empty());
        assert_ne!(
            st.memo_epoch(),
            e1,
            "dropping queued read_barriers must bump memo_epoch"
        );
    }

    #[test]
    fn finish_batch_before_draw_preserves_memo_epoch_when_readonly() {
        let mut st = State::default();
        let _ = st.current_epoch();
        let e1 = st.memo_epoch();
        // No open batch -> read-only indirect draw must NOT bump memo_epoch.
        st.finish_batch_before_draw();
        assert_eq!(st.memo_epoch(), e1);

        let Some(host) = crate::host::host() else {
            return;
        };
        use crate::indirect::batch::{TABLE, Table};
        let list = host.new_list().unwrap();
        let (_, jobs) = list.scratch(TABLE).unwrap();
        let buffer = host.uav_buffer(512).unwrap();
        st.batch = Some(Batch {
            // SAFETY: the list retains the mapped table until drop.
            table: unsafe { Table::new(jobs, 0, 0, Default::default()) },
            args: buffer.clone(),
            counts: buffer,
            wrote: false,
        });
        // Open read-only batch (`wrote == false`) must stay open & keep memo_epoch.
        st.finish_batch_before_draw();
        assert!(st.batch.is_some());
        assert_eq!(st.memo_epoch(), e1);

        // Once a write happened (`wrote == true`), non-dispatch draw closes batch & bumps epoch.
        st.batch.as_mut().unwrap().wrote = true;
        st.finish_batch_before_draw();
        assert!(st.batch.is_none());
        assert_ne!(st.memo_epoch(), e1);
    }

    #[test]
    fn entry_end_none_preserves_tested_depth_and_dynamic_coalesces() {
        let mut st = State::default();
        let key: EntryKey = (7, 0x2000, [1, 2, 3], ResourceType::Srv, false, 0xCAFE);
        let e1 = st.current_epoch();
        st.entry_memo.insert(key, (e1, true, Seen::Nothing));

        // Simulate prior entry setting `TESTED_DEPTH.1 = true`, then `entry_begin`
        // clearing it before `listed_view(...)` returns `None`.
        TESTED_DEPTH.set((0xCAFE, false));
        st.entry_end(
            EntryMemo::Do {
                key,
                hit: false,
                epoch: e1,
                depth_before: (0xCAFE, true),
                depth_hit: false,
            },
            None,
        );
        assert_eq!(TESTED_DEPTH.get(), (0xCAFE, true));
        assert!(!st.entry_memo.contains_key(&key));
        TESTED_DEPTH.set((0, false));

        // Coalescing adjacent dynamic slab allocations merges into one range per slab.
        st.record_dynamic(0x100, 1, 1000, 4);
        st.record_dynamic(0x100, 1, 1004, 8);
        st.record_dynamic(0x100, 1, 1012, 2);
        st.record_dynamic(0x100, 1, 1050, 4);
        st.record_dynamic(0x200, 2, 1054, 4);
        assert_eq!(
            st.dynamic,
            vec![(0x100, 1, 1000, 14), (0x100, 1, 1050, 4), (0x200, 2, 1054, 4)]
        );
        st.dynamic.clear();
    }

    #[test]
    fn vertex_and_index_dirty_tracking_preserves_ready_state_on_redundant_sets() {
        let mut st = State::default();
        let vb0 = VertexView { address: 0x1000, size: 256, stride: 16 };
        let vb1 = VertexView { address: 0x2000, size: 512, stride: 32 };
        let ib = IndexView { address: 0x3000, size: 128, format: 57 };

        st.set_vertex_buffers(0, &[vb0, vb1]);
        st.set_index_buffer(Some(&ib));
        let epoch = st.current_epoch();
        st.vb_ready_epoch = epoch;
        st.vb_ready_mask = 0b11;
        st.ib_ready_epoch = epoch;

        // Re-setting identical views preserves cached ready masks/epochs.
        st.set_vertex_buffers(0, &[vb0, vb1]);
        st.set_index_buffer(Some(&ib));
        assert_eq!(st.vb_ready_mask, 0b11);
        assert_eq!(st.ib_ready_epoch, epoch);

        // Changing slot 1 only clears bit 1; slot 0 stays ready.
        let vb1_alt = VertexView { address: 0x4000, size: 512, stride: 32 };
        st.set_vertex_buffers(1, &[vb1_alt]);
        assert_eq!(st.vb_ready_mask, 0b01);

        // Clearing slot 0 clears bit 0; changing index clears ib_ready_epoch.
        st.clear_vertex_buffers(0, 1);
        assert_eq!(st.vb_ready_mask, 0);
        st.set_index_buffer(None);
        assert_eq!(st.ib_ready_epoch, 0);
    }

    #[test]
    fn targets_ready_key_invalidates_when_host_list_texture_state_epoch_bumps() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().expect("host list");
        let tex = crate::resource::test_texture_2d(64, 64, 28, 1, 1);

        // First transition initializes tracking (prelude handles it); second
        // transition changes state mid-list and MUST bump `texture_state_epoch`.
        assert!(list.transition(tex, 0x4).is_none());
        let t0 = list.texture_state_epoch();
        let mut st = State::default();
        let epoch = st.current_epoch();
        st.targets_ready = (epoch, t0, false);

        assert!(list.transition(tex, SHADER_RESOURCE).is_some());
        let t1 = list.texture_state_epoch();
        assert_ne!(t1, t0, "mid-list texture transition must bump texture_state_epoch");
        assert_ne!(
            st.targets_ready,
            (epoch, t1, false),
            "targets_ready must miss after mid-bind texture transition at unchanged memo_epoch"
        );

        list.close();
        let release = crate::object::slot::<extern "system" fn(This) -> u32>(tex, 0x10);
        let _ = release(tex);
    }

    #[test]
    fn batch_split_defaults_off_and_opts_in_only_on_one() {
        assert!(!parse_batch_split(None));
        assert!(!parse_batch_split(Some("0")));
        assert!(!parse_batch_split(Some("")));
        assert!(parse_batch_split(Some("1")));
        assert!(parse_batch_split(Some(" 1 ")));
    }

    #[test]
    fn deferred_write_bump_keeps_same_bind_srv_memo_and_invalidates_after_bind() {
        if table_memo() != 1 {
            return;
        }
        let mut st = State::default();
        let words = [0x11, 0x22, 0x33];
        let key: EntryKey = (9, 0x4000, words, ResourceType::Srv, STORES.get(), 0);
        let _ = st.current_epoch();
        let buf_e0 = st.buf_epoch;
        st.entry_memo.insert(key, (buf_e0, false, Seen::Buffer(0x9000, 0)));

        let mut saw_write = true;
        TESTED_DEPTH.set((0, false));
        assert!(matches!(
            st.entry_begin_words(9, 0x4000, words, ResourceType::Srv, true),
            EntryMemo::Skip
        ));
        if saw_write {
            st.bump_buf();
            saw_write = false;
        }
        assert!(!saw_write);
        assert_ne!(st.buf_epoch, buf_e0);
        assert!(matches!(
            st.entry_begin_words(9, 0x4000, words, ResourceType::Srv, true),
            EntryMemo::Do { hit: false, .. }
        ));
    }

    #[test]
    fn scoped_memo_channels_survive_and_invalidate_soundly() {
        let mut st = State::default();
        let _ = st.current_epoch();

        let static_tex = Seen::StaticTexture(0x1001, 0);
        let placed_static = Seen::PlacedStatic(0x1002, 0, 1);
        let writable_tex = Seen::WritableTexture(0x2001, 0);
        let placed_writable = Seen::PlacedWritable(0x2002, 0, 1);
        let buf_a: usize = 0xA000;
        let buf_b: usize = 0xB000;
        let seen_buf_a = Seen::Buffer(buf_a, st.buf_gen(buf_a));
        let seen_buf_b = Seen::Buffer(buf_b, st.buf_gen(buf_b));
        let seen_buf_unknown = Seen::Buffer(0, st.any_buf_write_epoch);
        let seen_nothing = Seen::Nothing;

        let e_static = st.seen_epoch(static_tex);
        let e_writable = st.seen_epoch(writable_tex);
        let e_buf_a = st.seen_epoch(seen_buf_a);
        let e_buf_b = st.seen_epoch(seen_buf_b);
        let e_buf_unk = st.seen_epoch(seen_buf_unknown);
        let e_nothing = st.seen_epoch(seen_nothing);

        let vm_filter = |st: &State, vm: (u64, usize, u64, Option<u64>)| {
            if vm.1 != 0 {
                vm.0 == st.buf_epoch && vm.2 == st.buf_gen(vm.1)
            } else {
                vm.0 == st.any_buf_write_epoch
            }
        };
        let vm_a = (st.buf_epoch, buf_a, st.buf_gen(buf_a), Some(0xAA00));
        let vm_b = (st.buf_epoch, buf_b, st.buf_gen(buf_b), Some(0xBB00));
        let vm_unk = (st.any_buf_write_epoch, 0usize, 0u64, Some(0xCC00));

        // 1. RT transition (`bump_tex`) & texture clear/copy (`copied_texture`) invalidate
        //    ONLY writable textures; static textures, buffers, view_memo, and Nothing survive!
        st.copied_texture();
        assert_eq!(st.seen_epoch(static_tex), e_static);
        assert_eq!(st.seen_epoch(placed_static), e_static);
        assert_ne!(st.seen_epoch(writable_tex), e_writable);
        assert_ne!(st.seen_epoch(placed_writable), e_writable);
        assert_eq!(st.seen_epoch(seen_buf_a), e_buf_a);
        assert!(st.copy_stands(seen_buf_a));
        assert_eq!(st.seen_epoch(seen_buf_b), e_buf_b);
        assert_eq!(st.seen_epoch(seen_buf_unknown), e_buf_unk);
        assert_eq!(st.seen_epoch(seen_nothing), e_nothing);
        assert!(vm_filter(&st, vm_a));
        assert!(vm_filter(&st, vm_b));

        // 2. Re-capture writable texture, then UAV-write buffer A ONLY (`bump_buf_gen(buf_a)`).
        //    ONLY buffer A (entry + view_memo) and unknown buffer invalidates;
        //    buffer B, static texture, writable texture, and Nothing ALL survive!
        let e_writable2 = st.seen_epoch(writable_tex);
        st.bump_buf_gen(buf_a);
        assert!(!st.copy_stands(seen_buf_a));
        assert!(!vm_filter(&st, vm_a));
        assert_ne!(st.seen_epoch(seen_buf_unknown), e_buf_unk);
        assert!(!vm_filter(&st, vm_unk));

        assert_eq!(st.seen_epoch(seen_buf_b), e_buf_b);
        assert!(st.copy_stands(seen_buf_b));
        assert!(vm_filter(&st, vm_b));
        assert_eq!(st.seen_epoch(static_tex), e_static);
        assert_eq!(st.seen_epoch(writable_tex), e_writable2);
        assert_eq!(st.seen_epoch(seen_nothing), e_nothing);

        // 3. Bindless-store / buffer copy / buffer barrier (`bump_buf` / `copied`) invalidates
        //    ALL buffers & view_memo, while static/writable textures and Nothing survive!
        st.copied();
        assert_ne!(st.seen_epoch(seen_buf_b), e_buf_b);
        assert!(!vm_filter(&st, vm_b));
        assert_eq!(st.seen_epoch(static_tex), e_static);
        assert_eq!(st.seen_epoch(writable_tex), e_writable2);
        assert_eq!(st.seen_epoch(seen_nothing), e_nothing);

        // 4. Scoped barrier `synced_kind(true, true, false)` preserves StaticTexture and Nothing.
        st.synced_kind(true, true, false);
        assert_eq!(st.seen_epoch(static_tex), e_static);
        assert_ne!(st.seen_epoch(writable_tex), e_writable2);
        assert_eq!(st.seen_epoch(seen_nothing), e_nothing);

        // 5. `synced_kind(false, false, true)` invalidates StaticTexture while Nothing survives,
        //    and `forget_host` (`bump_base`) invalidates Nothing too.
        st.synced_kind(false, false, true);
        assert_ne!(st.seen_epoch(static_tex), e_static);
        assert_eq!(st.seen_epoch(seen_nothing), e_nothing);
        st.forget_host();
        assert_ne!(st.seen_epoch(seen_nothing), e_nothing);

        // 6. `recycle_clear` clears all state cleanly and shrinks only burst capacities (> 8192).
        st.targets.push(0x11);
        st.ambient_tables.reserve(9000);
        st.ambient_tables.push((0, 0));
        st.entry_memo.insert(
            (1, 0x100, [1, 2, 3], ResourceType::Srv, false, 0),
            (1, false, Seen::Nothing),
        );
        st.view_memo.insert((0x200, 1), vm_b);
        st.pending_buf_writes.push(buf_a);
        st.host_pipeline = 0xDEAD;
        st.vb_ready_mask = 0b111;
        st.ib_ready_epoch = 42;
        st.targets_ready = (1, 2, true);
        st.recycle_clear();
        assert!(st.entry_memo.is_empty());
        assert!(st.view_memo.is_empty());
        assert!(st.buf_gens.is_empty());
        assert!(st.pending_buf_writes.is_empty());
        assert!(st.targets.is_empty());
        assert!(st.targets.capacity() <= 8192 && st.targets.capacity() > 0);
        assert!(st.ambient_tables.is_empty());
        assert_eq!(st.ambient_tables.capacity(), 0);
        assert_eq!(st.host_pipeline, 0);
        assert_eq!(st.vb_ready_mask, 0);
        assert_eq!(st.ib_ready_epoch, 0);
        assert_eq!(st.targets_ready, (0, 0, false));
        assert_eq!(st.base_epoch, 0);
        assert_eq!(st.tex_epoch, 0);
        assert_eq!(st.buf_epoch, 0);
    }

    #[test]
    fn drop_reason_counters_track_categories_and_match_total() {
        let _guard = DROPPED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = take_dropped();
        let _ = take_dropped_by_reason();

        record_dropped_reason(DropReason::MissingPso);
        record_dropped_reason(DropReason::MissingPso);
        record_dropped_reason(DropReason::SlotExhaustion);
        record_dropped_reason(DropReason::SlotExhaustion);
        record_dropped_reason(DropReason::SlotExhaustion);
        record_dropped_reason(DropReason::SkippedPso);
        record_dropped_reason(DropReason::BuilderOff);
        record_dropped_reason(DropReason::OtherBind);
        record_dropped_reason(DropReason::Other);

        let by = take_dropped_by_reason();
        let total = take_dropped();
        assert_eq!(by[DropReason::MissingPso as usize], 2);
        assert_eq!(by[DropReason::SkippedPso as usize], 1);
        assert_eq!(by[DropReason::BuilderOff as usize], 1);
        assert_eq!(by[DropReason::SlotExhaustion as usize], 3);
        assert_eq!(by[DropReason::OtherBind as usize], 1);
        assert_eq!(by[DropReason::Other as usize], 1);
        assert_eq!(total, by.iter().sum::<u64>());
    }

    #[test]
    fn heap_textures_breakdown_swaps_and_resets_counters() {
        let _guard = DROPPED_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = take_heap_textures_breakdown();
        HEAP_TEXTURES_BREAKDOWN[0].fetch_add(11, Ordering::Relaxed);
        HEAP_TEXTURES_BREAKDOWN[1].fetch_add(3, Ordering::Relaxed);
        HEAP_TEXTURES_RECHECKED[0].fetch_add(4, Ordering::Relaxed);
        HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
        HEAP_TEXTURES_BREAKDOWN[2].fetch_add(250, Ordering::Relaxed);
        assert_eq!(take_heap_textures_breakdown(), (11, 3, 5, 250));
        assert_eq!(take_heap_textures_breakdown(), (0, 0, 0, 0));
    }

    #[test]
    fn bindless_pressure_policy_caps_per_tick_work() {
        assert_eq!(State::bindless_pressure_interval_ms(false), 500);
        assert_eq!(State::bindless_pressure_interval_ms(true), 250);
        assert_eq!(State::bindless_reclaim_scan_limit(false), 256);
        assert_eq!(State::bindless_reclaim_scan_limit(true), 512);
        assert_eq!(State::bindless_evict_budget(false, 512 << 20), (120, 64 << 20));
        assert_eq!(State::bindless_evict_budget(true, 512 << 20), (120, 96 << 20));
    }
}
