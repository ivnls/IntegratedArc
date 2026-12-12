//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    backing: std::sync::Arc<HeapBacking>,
}

pub(crate) struct HeapBacking {
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    _memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap: tracks raw CPU `memcpy`
    /// copies of descriptor records made without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

// SAFETY: the backing owns the address range without exposing Rust references to its bytes.
unsafe impl Send for HeapBacking {}
// SAFETY: shared bookkeeping is synchronized; scans read descriptor bytes via the host helpers.
unsafe impl Sync for HeapBacking {}

impl Heap {
    #[cfg(windows)]
    pub(crate) fn backing(&self) -> std::sync::Arc<HeapBacking> {
        self.backing.clone()
    }
}

impl std::ops::Deref for Heap {
    type Target = HeapBacking;

    fn deref(&self) -> &Self::Target {
        &self.backing
    }
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl HeapBacking {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }

    /// Whether this heap owns its CPU backing allocation (cannot be unmapped while alive).
    #[cfg(windows)]
    pub(crate) fn is_owned(&self) -> bool {
        self._memory.is_some()
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap. Held shared by `mirror`, `make_waiting`, and `sync_heaps`,
/// and exclusively only when heaps are created or dropped.
#[cfg(windows)]
struct RegisteredHeap {
    end: u64,
    object: usize,
    backing: std::sync::Arc<HeapBacking>,
}

#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<RegisteredHeap>> = std::sync::RwLock::new(Vec::new());

#[cfg(windows)]
fn shader_heap_snapshot() -> Vec<(u64, std::sync::Arc<HeapBacking>)> {
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner())
        .iter().map(|heap| (heap.end, heap.backing.clone())).collect()
}

/// For diagnostics: the view at bindless `index` of each shader-visible view
/// heap (the title's shaders read `heap + index * 32`), largest heap first.
#[cfg(windows)]
pub(crate) fn bindless_views(index: u32) -> Vec<View> {
    let mut heaps: Vec<_> = shader_heap_snapshot().into_iter().filter(|(_, b)| !b.samplers()).collect();
    heaps.sort_by_key(|(_, b)| std::cmp::Reverse(b.desc.count));
    heaps.iter().filter_map(|(_, b)| b.handle(index).and_then(view)).collect()
}

/// The largest shader-visible view heap and the address of its descriptor
/// `index` (a bindless slot), if it has one.
#[cfg(windows)]
pub(crate) fn bindless_slot(index: u32) -> Option<(std::sync::Arc<HeapBacking>, u64)> {
    let (_, backing) = shader_heap_snapshot()
        .into_iter()
        .filter(|(_, b)| !b.samplers())
        .max_by_key(|(_, b)| b.desc.count)?;
    let handle = backing.handle(index)?;
    Some((backing, handle))
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` read-locked so `Heap::drop`
/// cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(heap) = heaps.iter().find(|h| (h.backing.start..h.end).contains(&handle)) else {
        return;
    };
    let heap = &heap.backing;
    let Some(index) = heap.index(handle) else {
        return;
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Immediately removes a slot freed via `desc_view_pool_free` from pending
/// texture-upload, span, and buffer queues while its live host descriptor stays
/// intact for in-flight submissions until `view_slots_returning`.
#[cfg(windows)]
pub(crate) fn view_slot_freed(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(h) = heaps.iter().find(|h| (h.backing.start..h.end).contains(&handle)) else {
        return;
    };
    let Some(index) = h.backing.index(handle) else {
        return;
    };
    if let Some(Some(host)) = h.backing.host.get() {
        host.slot_freed(index);
    }
}

/// Batch-clears host descriptors for view slots `crate::slotfree` is about to
/// return to the title's free list (after their tags were zeroed and all
/// in-flight lists landed), dropping stale kept host resources immediately.
#[cfg(windows)]
pub(crate) fn view_slots_returning(handles: &[u64]) {
    if handles.is_empty() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.is_empty() {
        return;
    }
    let mut by_heap: Vec<Vec<u32>> = vec![Vec::new(); heaps.len()];
    for &handle in handles {
        if let Some((hi, h)) = heaps
            .iter()
            .enumerate()
            .find(|(_, h)| (h.backing.start..h.end).contains(&handle))
            && let Some(index) = h.backing.index(handle)
        {
            by_heap[hi].push(index);
        }
    }
    for (hi, indices) in by_heap.into_iter().enumerate() {
        if !indices.is_empty()
            && let Some(Some(host)) = heaps[hi].backing.host.get()
        {
            host.clear_slots_batch(&indices);
        }
    }
}

/// Whether `handle` still lies in a live shader-visible heap.
#[cfg(windows)]
fn has_shader_slot(handle: u64) -> bool {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .find(|h| (h.backing.start..h.end).contains(&handle))
        .is_some_and(|h| h.backing.index(handle).is_some())
}

/// Whether [`sync_heaps`] is enabled (`VICTORY_HEAP_SYNC=0` disables it).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether [`sync_heaps`] fans out dirty-page scanning and mirroring across the
/// persistent `turbo` worker pool (`VICTORY_HEAP_SYNC_PARALLEL=0` disables for A/B).
#[cfg(windows)]
fn sync_parallel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_PARALLEL").is_none_or(|v| v != "0"))
}

/// Sorts and merges overlapping or touching `[from, to)` byte ranges so
/// page chunks passed to parallel `Copied::changes` are strictly disjoint.
#[cfg(windows)]
fn join_byte_ranges(ranges: &mut Vec<(usize, usize)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Per-chunk results collected by one parallel worker in [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    nulls: Vec<u32>,
    make: Vec<(u32, [u32; 3])>,
    wait: Vec<u32>,
    kinds: [u64; 5],
}

#[cfg(windows)]
const SYNC_BEFORE_CHUNK: usize = 16;
#[cfg(windows)]
const SYNC_MAKE_CHUNK: usize = 16;

/// Mirrors descriptor records copied directly into placed shader-visible heaps
/// as plain CPU bytes (without `Create*View` or `CopyDescriptors`).
/// Upstream VIctory `86a5ed6` / PR #305 found 1,300–40,000 such slots per frame
/// whose host slots otherwise stayed null or stale.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut kinds = [0u64; 5];
    let frame = crate::frame::current();
    let parallel = sync_parallel();
    let heaps = shader_heap_snapshot();
    let mut nulls: Vec<u32> = Vec::new();
    let mut make: Vec<(u32, [u32; 3])> = Vec::new();
    let mut wait: Vec<u32> = Vec::new();
    let mut parts: Vec<(usize, usize)> = Vec::new();
    for (end, heap) in heaps {
        let start = heap.start;
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps reserve slots at `host.count()..` for per-draw tables;
        // never mirror raw writes past `host.count()`.
        let mirrored_count = heap.desc.count.min(host.count());
        let before = host.copied_before(frame);
        if !before.is_empty() {
            let owned = heap.is_owned();
            let of_tables = std::sync::atomic::AtomicU64::new(0);
            let run_before = |chunk: &[u32]| {
                let mut local_tabled = 0u64;
                for &index in chunk {
                    if host.copied_tabled(index, frame) {
                        local_tabled += 1;
                    } else if owned {
                        host.mirror(index, start + u64::from(index) * step, false);
                    } else {
                        // Safe read: delayed slots may belong to a page unmapped since.
                        host.mirror_safe(index, start + u64::from(index) * step, false);
                    }
                }
                if local_tabled != 0 {
                    of_tables.fetch_add(local_tabled, Relaxed);
                }
            };
            if parallel && before.len() > SYNC_BEFORE_CHUNK {
                let chunks = before.len().div_ceil(SYNC_BEFORE_CHUNK);
                crate::turbo::parallel_for(chunks, |n| {
                    let lo = n * SYNC_BEFORE_CHUNK;
                    let hi = (lo + SYNC_BEFORE_CHUNK).min(before.len());
                    run_before(&before[lo..hi]);
                });
            } else {
                run_before(&before);
            }
            let of_tables = of_tables.into_inner();
            tabled += of_tables;
            let done = before.len() as u64 - of_tables;
            mirrored += done;
            kinds[4] += done;
        }
        nulls.clear();
        make.clear();
        wait.clear();
        parts.clear();
        let mut taken = written.take(start as usize, end as usize);
        join_byte_ranges(&mut taken);
        for (range_from, range_end) in taken {
            let mut at = range_from;
            while at < range_end {
                let next_page = (at & !(crate::watch::PAGE - 1)) + crate::watch::PAGE;
                parts.push((at, next_page.min(range_end)));
                at = next_page;
            }
        }
        if parts.is_empty() {
            continue;
        }
        let samplers = heap.samplers();
        let copied = host.copied_begin(step as usize);
        let scan_chunk = |chunk: &[(usize, usize)]| -> SyncPart {
            let mut out = SyncPart::default();
            let mut page_bytes: Vec<u8> = Vec::new();
            let mut changed: Vec<u32> = Vec::new();
            #[cfg(feature = "diagnostics")]
            let mut last_guard: Option<(usize, bool)> = None;
            for &(from, to) in chunk {
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                let first = ((from - start as usize) as u64)
                    .div_ceil(step)
                    .max(slots.start);
                let avail_bytes = to.saturating_sub((start + first * step) as usize);
                let count = (avail_bytes as u64 / step).min(slots.end.saturating_sub(first));
                if count == 0 {
                    continue;
                }
                if !samplers && host.all_tabled_and_empty(first..first + count, frame) {
                    out.pages += 1;
                    out.looked += count;
                    out.tabled += count;
                    continue;
                }
                page_bytes.resize(to - from, 0);
                if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                    continue;
                }
                out.pages += 1;
                #[cfg(feature = "diagnostics")]
                {
                    let block = from / crate::watch::PAGE;
                    let guarded = match last_guard {
                        Some((b, g)) if b == block => g,
                        _ => {
                            let g = crate::watch::guarded(from, to);
                            last_guard = Some((block, g));
                            g
                        }
                    };
                    out.views += u64::from(guarded);
                }
                out.bytes += (to - from) as u64;
                let Some(records) = page_bytes.get((start + first * step) as usize - from..) else {
                    continue;
                };
                out.looked += count;
                changed.clear();
                // SAFETY: `parts` came from merged non-overlapping ranges and each
                // record lies wholly in one range (`[first .. first + count)` is disjoint).
                unsafe {
                    copied.changes(first as u32, &records[..(count * step) as usize], &mut changed);
                }
                for &index in &changed {
                    let at_off = (u64::from(index) - first) as usize * step as usize;
                    let word = |n: usize| {
                        records
                            .get(at_off + 4 * n..at_off + 4 * n + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    let words = [word(0), word(1), word(2)];
                    if words[0] != VIEW_TAG {
                        if host.shows_none(index) {
                            out.nothing += 1;
                        } else if !crate::slotfree::is_waiting(start + u64::from(index) * step) {
                            out.nulls.push(index);
                            out.kinds[if samplers { 3 } else { 0 }] += 1;
                        }
                        continue;
                    }
                    if !samplers {
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        if matches!(words[2] >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    out.make.push((index, words));
                    out.kinds[if samplers {
                        3
                    } else if words[2] >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
            }
            out
        };
        let total_bytes: usize = parts.iter().map(|&(f, t)| t - f).sum();
        let found: Vec<SyncPart> = if parallel && parts.len() > 1 && total_bytes >= (16 << 10) {
            let target_chunks = 24usize.min(parts.len());
            let chunk_bytes = (total_bytes / target_chunks).clamp(16 << 10, 128 << 10);
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(target_chunks);
            let mut start_i = 0usize;
            let mut acc = 0usize;
            for (i, &(f, t)) in parts.iter().enumerate() {
                acc += t - f;
                if acc >= chunk_bytes || i + 1 == parts.len() {
                    ranges.push((start_i, i + 1));
                    start_i = i + 1;
                    acc = 0;
                }
            }
            let slots_out: Vec<std::sync::OnceLock<SyncPart>> =
                (0..ranges.len()).map(|_| std::sync::OnceLock::new()).collect();
            crate::turbo::parallel_for(ranges.len(), |n| {
                let (a, b) = ranges[n];
                let _ = slots_out[n].set(scan_chunk(&parts[a..b]));
            });
            slots_out
                .into_iter()
                .filter_map(|slot| slot.into_inner())
                .collect()
        } else {
            vec![scan_chunk(&parts)]
        };
        drop(copied);
        for mut part in found {
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += (part.nulls.len() + part.make.len()) as u64;
            nulls.append(&mut part.nulls);
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
        }
        if !nulls.is_empty() {
            host.clear_slots_batch(&nulls);
        }
        if !make.is_empty() {
            let run_make = |chunk: &[(u32, [u32; 3])]| {
                for &(index, words) in chunk {
                    host.mirror_words(index, start + u64::from(index) * step, words, false);
                }
            };
            if parallel && make.len() > SYNC_MAKE_CHUNK {
                let chunks = make.len().div_ceil(SYNC_MAKE_CHUNK);
                crate::turbo::parallel_for(chunks, |n| {
                    let lo = n * SYNC_MAKE_CHUNK;
                    let hi = (lo + SYNC_MAKE_CHUNK).min(make.len());
                    run_make(&make[lo..hi]);
                });
            } else {
                run_make(&make);
            }
        }
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    let micros = started.elapsed().as_micros() as u64;
    crate::profiler::add(crate::profiler::Metric::SyncHeapsUs, micros);
    crate::profiler::add(crate::profiler::Metric::SyncPages, pages);
    crate::profiler::add(crate::profiler::Metric::SyncReadBytes, bytes);
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    SYNCED_BYTES[0].fetch_add(views, Relaxed);
    SYNCED_BYTES[1].fetch_add(bytes, Relaxed);
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
}

/// Since the last frame line: changed heap pages, slots looked at, slots
/// mirrored, microseconds, tabled slots skipped, delayed slots.
#[cfg(windows)]
static SYNCED: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
#[cfg(windows)]
static SYNCED_BYTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] mirrored per frame over `frames`.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [pages, looked, mirrored, micros, tabled, later] = [0, 1, 2, 3, 4, 5].map(|i| SYNCED[i].swap(0, Relaxed));
    let [views, bytes] = [0, 1].map(|i| SYNCED_BYTES[i].swap(0, Relaxed));
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, Relaxed) as f64 / frames);
    if pages == 0 {
        return;
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: off): per frame \
         {:.1} changed heap pages ({:.1} guarded, {:.1} MB read), {:.0} slots looked at, {:.1} mirrored, \
         {:.1} of tables left to draws, {:.1} waited, {:.2} ms; kinds: {:.0} none, {:.0} objects, {:.0} inline, {:.0} samplers, {:.0} after wait",
        pages as f64 / frames,
        views as f64 / frames,
        bytes as f64 / (1 << 20) as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
    );
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

#[cfg(windows)]
fn dynamic_backing(heap: usize, id: u64) -> Option<std::sync::Arc<HeapBacking>> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let backing = &heaps.iter().find(|h| h.object == heap)?.backing;
    let host = backing.host.get()?.as_ref()?;
    (host.id() == id).then(|| backing.clone())
}

/// Groups `(heap, id, first, n)` dynamic slot allocations by `(heap, id)`.
fn group_release_batches(items: &[(usize, u64, u32, u32)]) -> Vec<((usize, u64), Vec<(u32, u32)>)> {
    let mut grouped: Vec<((usize, u64), Vec<(u32, u32)>)> = Vec::new();
    for &(heap, id, first, n) in items {
        if let Some((_, list)) = grouped.iter_mut().find(|(k, _)| *k == (heap, id)) {
            list.push((first, n));
        } else {
            grouped.push(((heap, id), vec![(first, n)]));
        }
    }
    grouped
}

/// Returns an untouched dynamic slab tail immediately under the ABA heap-id check.
#[cfg(windows)]
pub(crate) fn release_dynamic_unused(heap: usize, id: u64, first: u32, n: u32) {
    if n == 0 {
        return;
    }
    if let Some(backing) = dynamic_backing(heap, id)
        && let Some(Some(host)) = backing.host.get()
    {
        host.release_unused(first, n);
    }
}

/// Gives back a whole list's dynamic slot allocations under a single
/// backing snapshot per heap. Entries whose `id` no longer matches are ignored.
#[cfg(windows)]
pub(crate) fn release_dynamic_batch(items: &[(usize, u64, u32, u32)]) {
    if items.is_empty() {
        return;
    }
    let (first_heap, first_id) = (items[0].0, items[0].1);
    if items.iter().all(|&(h, id, _, _)| h == first_heap && id == first_id) {
        if let Some(backing) = dynamic_backing(first_heap, first_id)
            && let Some(Some(host)) = backing.host.get()
        {
            let mut ranges = [(0u32, 0u32); 64];
            let mut idx = 0;
            while idx < items.len() {
                let take = (items.len() - idx).min(ranges.len());
                for (dst, &(_, _, first, n)) in ranges[..take].iter_mut().zip(&items[idx..idx + take]) {
                    *dst = (first, n);
                }
                host.release_batch(&ranges[..take]);
                idx += take;
            }
        }
        return;
    }
    for ((heap, id), ranges) in group_release_batches(items) {
        if let Some(backing) = dynamic_backing(heap, id)
            && let Some(Some(host)) = backing.host.get()
        {
            host.release_batch(&ranges);
        }
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|h| h.object != at);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    /// When `VICTORY_DEPTH_DROP_STENCIL` demoted the backing texture to
    /// `D32_FLOAT`, rewrites the DSV format to `D32_FLOAT` and strips the
    /// `READ_ONLY_STENCIL` flag so D3D12 validation stays clean.
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        let mut d: windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC =
            self.host_desc(TEXTURE_2D)?;
        if crate::resource::is_demoted_d32(self.resource) {
            d.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT;
            d.Flags &= !windows::Win32::Graphics::Direct3D12::D3D12_DSV_FLAG_READ_ONLY_STENCIL;
        }
        Some(d)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) => true,
            View::Placed(true, resource, _) if resource[0] != 1 => false,
            View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    /// Frame when each table entry was last created or looked up (for stale
    /// unowned overflow entry reclamation in [`purge_stale_views`]). Atomic so
    /// concurrent [`view_at`] / [`Views::entry_of`] lookups need only a shared
    /// read lock on [`VIEWS`].
    last_used: Vec<std::sync::atomic::AtomicU64>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape), a released resource, or a stale-view purge takes it alone.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    last_used: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
});

// Sample on the calling thread, avoiding a shared counter on every lookup.
fn sample_views_lock() -> Option<std::time::Instant> {
    thread_local! { static SEQUENCE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) }; }
    if !crate::profiler::stream_diag() { return None; }
    let next = SEQUENCE.get().wrapping_add(1);
    SEQUENCE.set(next);
    (next % 256 == 1).then(std::time::Instant::now)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    let started = sample_views_lock();
    let guard = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(started) = started {
        let ns = started.elapsed().as_nanos() as u64;
        use crate::profiler::{add, Metric};
        add(Metric::ViewReadNs, ns);
        add(Metric::ViewReadSamples, 1);
    }
    guard
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    let started = sample_views_lock();
    let guard = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    if let Some(started) = started {
        let ns = started.elapsed().as_nanos() as u64;
        use crate::profiler::{add, Metric};
        add(Metric::ViewWriteNs, ns);
        add(Metric::ViewWriteSamples, 1);
    }
    guard
}
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one (shared read
    /// lock path; refreshes `last_used` via a relaxed atomic store).
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        self.last_used[i as usize]
            .store(crate::frame::current(), std::sync::atomic::Ordering::Relaxed);
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let now = crate::frame::current();
        let i = match self.index.get(&view) {
            Some(&i) => {
                *self.last_used[i as usize].get_mut() = now;
                i
            }
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        *self.last_used[i as usize].get_mut() = now;
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.last_used.push(std::sync::atomic::AtomicU64::new(now));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before: probe
                    // under a shared read lock before escalating to a write lock.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| views_write().shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation under a shared read lock.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<
    Vec<(usize, Option<std::sync::Weak<crate::resource::HostTexture>>)>,
> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(
    resource: usize,
    copy: Option<&std::sync::Arc<crate::resource::HostTexture>>,
) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((resource, copy.map(std::sync::Arc::downgrade)));
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if let Some(copy) = crate::resource::made_copy(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource, Some(&copy));
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    if made.is_empty() {
        return;
    }
    let heaps = shader_heap_snapshot();
    for (resource, weak) in made {
        let Some(handles) = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource)
        else {
            continue;
        };
        let (copy, dropped_copy) = match weak {
            Some(w) => match w.upgrade() {
                Some(c) => (Some(c), false),
                None => (None, true),
            },
            None => (None, false),
        };
        let mut defer = Vec::new();
        for handle in handles {
            let Some((_, heap)) = heaps.iter().find(|(end, h)| handle >= h.start && handle < *end)
            else {
                continue;
            };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let current = view(handle);
            let same = match &current {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => *r == resource,
                Some(v @ View::Placed(false, res, _)) if res[0] != 1 => {
                    matches!(host::placed_texture(v), Some(View::Shader(r, _)) if r == resource)
                }
                _ => false,
            };
            if same {
                let wanted_first = match &current {
                    Some(View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    Some(View::Placed(false, _, desc)) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                if dropped_copy || copy.as_ref().is_some_and(|c| !c.mips_ready(wanted_first)) {
                    defer.push(handle);
                    continue;
                }
                if let Some(Some(host)) = heap.host.get() {
                    host.mirror(index, handle, true);
                }
            }
        }
        if !defer.is_empty() {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            let slots = waiting.entry(resource).or_default();
            for handle in defer {
                if !slots.contains(&handle) {
                    slots.push(handle);
                }
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].0 = View::Constant(0, 0);
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        *views.last_used[i as usize].get_mut() = 0;
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// Reclaims stale unowned overflow view records (`View::Constant` and
/// `View::Placed` entries that did not fit inline or under `VICTORY_VIEW_INLINE=0`)
/// and prunes dead `WAITING` / empty `by_resource` entries.
/// Called from the once-per-second submission sweep to prevent unbounded
/// host RAM growth across long play sessions.
#[cfg(windows)]
pub(crate) fn purge_stale_views() {
    // Only reclaim unowned overflow entries when the table actually grows
    // large (with inline encoding enabled, almost all `Constant`/`Placed`
    // views live in the record words, and a 10-frame timeout could nuke a
    // static heap descriptor that is only read once at mirror time).
    let list_len = views_read().list.len();
    let purged = if list_len > 65_536 {
        purge_stale_views_at(crate::frame::current(), 600)
    } else {
        0
    };
    let pruned_waiting = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let before = waiting.len();
        waiting.retain(|_, handles| {
            handles.retain(|&h| has_shader_slot(h));
            !handles.is_empty()
        });
        before.saturating_sub(waiting.len())
    };
    if purged > 0 || pruned_waiting > 0 {
        tracing::debug!(purged, pruned_waiting, "purged stale view records");
    }
}

fn purge_stale_views_at(now_frame: u64, max_age: u64) -> usize {
    let mut views = views_write();
    let mut purged = 0usize;
    for i in 0..views.list.len() {
        let is_unowned = matches!(views.list[i].0, View::Constant(..) | View::Placed(..));
        if !is_unowned {
            continue;
        }
        let used = *views.last_used[i].get_mut();
        if used == 0 || now_frame.saturating_sub(used) < max_age {
            continue;
        }
        let view = views.list[i].0.clone();
        if views.index.get(&view) != Some(&(i as u32)) {
            continue;
        }
        views.index.remove(&view);
        let generation = views.list[i].1;
        views.list[i].0 = View::Constant(0, 0);
        views.list[i].1 = ((generation + 1) & GENERATIONS).max(1);
        *views.last_used[i].get_mut() = 0;
        views.free.push(i as u32);
        purged += 1;
    }
    views.by_resource.retain(|_, list| !list.is_empty());
    purged
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            if *current == generation {
                views.last_used[i as usize]
                    .store(crate::frame::current(), std::sync::atomic::Ordering::Relaxed);
                Some(view.clone())
            } else {
                None
            }
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// Fast liveness check for a previously mirrored `[VIEW_TAG, i, generation]`
/// header without cloning the `View`. Inline `CONSTANT`/`PLACED` records
/// never become stale (shapes are append-only), taking zero locks; table
/// entries take only a shared read lock on [`VIEWS`] and refresh `last_used`
/// via a relaxed atomic store so skipped bindless slots stay live across
/// [`purge_stale_views`].
#[cfg(windows)]
#[inline]
pub(crate) fn record_still_live([tag, i, generation]: [u32; 3]) -> bool {
    if tag != VIEW_TAG {
        return false;
    }
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            if views
                .list
                .get(i as usize)
                .is_some_and(|(_, current)| *current == generation)
            {
                views.last_used[i as usize]
                    .store(crate::frame::current(), std::sync::atomic::Ordering::Relaxed);
                true
            } else {
                false
            }
        }
        CONSTANT | PLACED => true,
        _ => false,
    }
}

/// Safely reads the `[VIEW_TAG, index, generation]` record header at `handle`
/// via `ReadProcessMemory` so concurrent title unmap/remap cannot fault.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    let mut raw = [0u8; 12];
    if !crate::host::read_into(handle as *const u8, &mut raw) {
        return None;
    }
    let words = [
        u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
    ];
    (words[0] == VIEW_TAG).then_some(words)
}

/// Fast read of the `[VIEW_TAG, index, generation]` record header at `handle`
/// inside a descriptor heap slot already validated by the caller.
#[cfg(windows)]
#[inline]
pub(crate) fn record_at_direct(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: caller validated `handle` lies inside a live descriptor heap.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// The title address of a ray-tracing acceleration structure view
/// (`D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`: no resource,
/// the structure's address in the description), if `view` is one (§5.9).
pub(crate) fn acceleration_structure(view: &View) -> Option<u64> {
    match view {
        View::Shader(0, Some(desc)) if desc[1] == 11 => Some(u64::from(desc[4]) | u64::from(desc[5]) << 32),
        _ => None,
    }
}

/// The raw record at `handle`, for telling a title's own (null) descriptor
/// from a view the layer failed to resolve (`draw::host_word`'s H2 probe).
#[derive(Debug)]
pub(crate) struct ViewRecord {
    pub words: [u32; 3],
    pub tagged: bool,
    pub view: Option<View>,
}

/// The record words at `handle` and the view they name, if any.
pub(crate) fn view_record(handle: u64) -> Option<ViewRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    let tagged = words[0] == VIEW_TAG;
    Some(ViewRecord {
        words,
        tagged,
        view: if tagged { view_at(words[1], words[2]) } else { None },
    })
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Whether a raw SRV/UAV description (`[u32; 10]`) explicitly accesses a
/// stencil format or plane slice 1.
#[cfg(windows)]
fn desc_requests_stencil(desc: Option<&[u32; 10]>, uav: bool) -> bool {
    let Some(d) = desc else {
        return false;
    };
    if matches!(d[0], 22 | 47 | 120) {
        return true;
    }
    let dim = d[1];
    if uav {
        // UAV Texture2D: [0]=fmt, [1]=dim, [2]=mip, [3]=plane
        // UAV Texture2DArray: [0]=fmt, [1]=dim, [2]=mip, [3]=first_slice, [4]=array_size, [5]=plane
        (dim == 4 && d[3] == 1) || (dim == 5 && d[5] == 1)
    } else {
        // SRV Texture2D: [0]=fmt, [1]=dim, [2]=mapping, [3]=pad, [4]=mip, [5]=levels, [6]=plane
        // SRV Texture2DArray: [4]=mip, [5]=levels, [6]=first_slice, [7]=array_size, [8]=plane
        (dim == 4 && d[6] == 1) || (dim == 5 && d[8] == 1)
    }
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let desc = words(desc);
    #[cfg(windows)]
    if !resource.is_null() && desc_requests_stencil(desc.as_ref(), false) {
        crate::resource::mark_stencil_used(resource);
    }
    record(handle, View::Shader(resource as usize, desc));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let desc = words(desc);
    #[cfg(windows)]
    if !resource.is_null() && desc_requests_stencil(desc.as_ref(), true) {
        crate::resource::mark_stencil_used(resource);
    }
    let view = View::Unordered(resource as usize, counter as usize, desc);
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        backing: std::sync::Arc::new(HeapBacking {
            desc,
            start,
            _memory: memory,
            #[cfg(windows)]
            host: std::sync::OnceLock::new(),
            #[cfg(windows)]
            pending: Default::default(),
            #[cfg(windows)]
            written: (placed && visible)
                .then(|| crate::watch::track(start as usize, size as usize, true))
                .flatten(),
        }),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push(RegisteredHeap { end: start + size, object: at, backing: heap.backing.clone() });
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn shader_heap_snapshot_owns_memory_after_unregistering() {
        let mut object = std::ptr::null();
        assert_eq!(create(
            HeapDesc { kind: VIEWS_KIND, count: 4, flags: SHADER_VISIBLE, nodes: 1 },
            Placement { address: 0, size: 0 },
            &mut object,
        ), S_OK);
        let heap = heap(object);
        let start = heap.start;
        let (_, backing) = shader_heap_snapshot().into_iter()
            .find(|(_, backing)| std::sync::Arc::ptr_eq(backing, &heap.backing)).unwrap();
        assert_eq!(release(object), 0);
        assert!(!has_shader_slot(start));
        let mut record = [0xFF; 32];
        assert!(crate::host::read_into(backing.start as *const u8, &mut record));
        assert_eq!(record, [0; 32]);
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[test]
    fn group_release_batches_separates_heap_ids_and_preserves_ranges() {
        // Same pointer address (`0x1000`) with two different `HostHeap::id`s
        // (ABA recreation) must never merge into the same release batch.
        let items = [
            (0x1000usize, 1u64, 100u32, 8u32),
            (0x1000, 2, 200, 4),
            (0x1000, 1, 120, 16),
            (0x2000, 3, 50, 2),
        ];
        let grouped = group_release_batches(&items);
        assert_eq!(
            grouped,
            vec![
                ((0x1000, 1), vec![(100, 8), (120, 16)]),
                ((0x1000, 2), vec![(200, 4)]),
                ((0x2000, 3), vec![(50, 2)]),
            ]
        );
    }

    #[cfg(windows)]
    #[test]
    fn release_dynamic_ignores_unregistered_or_foreign_id() {
        // Unregistered heap pointer and mismatched id must be safe no-ops.
        release_dynamic_batch(&[(0xdead_beef, 999, 0, 4)]);
        release_dynamic_batch(&[(0xdead_beef, 999, 0, 4), (0xdead_beef, 1000, 4, 8)]);
    }

    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || views_read().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || views_read().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    #[test]
    fn purge_stale_views_reclaims_unowned_overflow_entries() {
        use std::sync::atomic::Ordering::Relaxed;
        let mut views = views_write();
        // Insert an unowned overflow Constant entry (size = 4 MiB does not fit inline)
        // with a known frame timestamp, then purge it once old enough.
        let v = View::Constant(0x7_7770_0000, 1 << 22);
        let [i, generation] = views.entry(v.clone());
        *views.last_used[i as usize].get_mut() = 100;
        drop(views);

        assert_eq!(view_at(i, generation), Some(v.clone()));
        #[cfg(windows)]
        assert!(record_still_live([VIEW_TAG, i, generation]));
        // Re-pin timestamp to 100 (`view_at` updated it to current frame).
        views_read().last_used[i as usize].store(100, Relaxed);
        assert_eq!(purge_stale_views_at(120, 60), 0, "must not purge before max_age");
        assert!(purge_stale_views_at(170, 60) >= 1, "must purge aged overflow entry");
        assert_eq!(view_at(i, generation), None, "purged entry generation must invalidate old handle");
        #[cfg(windows)]
        assert!(!record_still_live([VIEW_TAG, i, generation]));
    }

    #[test]
    fn views_rwlock_supports_concurrent_readers_and_atomic_last_used() {
        use std::sync::Barrier;
        use std::sync::atomic::Ordering::Relaxed;
        let resource = 0x7788_0000usize;
        let v = View::Shader(resource, None);
        let [i, generation] = words_for(v.clone());
        // Pin `last_used` to a sentinel value distinct from `frame::current()`.
        views_read().last_used[i as usize].store(u64::MAX, Relaxed);
        // Exercise concurrent shared readers updating atomic `last_used` in parallel
        // (never hold a read guard across thread join, since Windows SRWLock blocks
        // new readers behind any concurrent writer in another parallel unit test).
        let start = Barrier::new(4);
        std::thread::scope(|s| {
            for _ in 0..4 {
                let expected = v.clone();
                let start = &start;
                s.spawn(move || {
                    start.wait();
                    for _ in 0..256 {
                        assert_eq!(view_at(i, generation), Some(expected.clone()));
                        assert_eq!(words_for(expected.clone()), [i, generation]);
                    }
                });
            }
        });
        assert_ne!(
            views_read().last_used[i as usize].load(Relaxed),
            u64::MAX,
            "concurrent view_at readers must update atomic last_used under read lock"
        );
        #[cfg(windows)]
        {
            // `record_still_live` must also refresh `last_used` under a shared read
            // lock so `KLBF_HEAP_SKIP=1` never lets `purge_stale_views` reclaim an
            // actively skipped bindless overflow entry.
            views_read().last_used[i as usize].store(u64::MAX, Relaxed);
            assert!(record_still_live([VIEW_TAG, i, generation]));
            assert_ne!(
                views_read().last_used[i as usize].load(Relaxed),
                u64::MAX,
                "record_still_live must refresh atomic last_used for live table entries"
            );
        }
        forget(resource);
        assert_eq!(view_at(i, generation), None);
        #[cfg(windows)]
        assert!(!record_still_live([VIEW_TAG, i, generation]));
    }
}
