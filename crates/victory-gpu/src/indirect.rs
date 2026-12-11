//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! shortcut: the bounds (2^24 vertices, 2^26 vertex instances, 65,535
//! groups per dimension and 2^20 per dispatch, one-dimensional mesh
//! dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{BUFFER_READ, HostList, host, transition};

pub(crate) mod batch;

/// Threshold for single-workgroup ordered compaction (`<= 4096` records run in
/// one compute dispatch with zero staging buffers and 100% strict draw order;
/// `> 4096` records use the 3-pass exact-order prefix-sum compaction).
pub(crate) const COMPACT_ORDERED_MAX: u32 = 4096;

/// Whether GPU indirect stream compaction is active (`VICTORY_INDIRECT_COMPACT=0`
/// falls back to uncompacted 1-to-1 clamping for A/B benchmarking).
pub(crate) fn compact_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_INDIRECT_COMPACT").is_none_or(|v| v != "0")
    })
}

/// Opt-in (`VICTORY_INDIRECT_COALESCE=1`, default `0`) indirect compaction
/// coalescing: pools per-size UAV scratch buffers to eliminate steady-state
/// `CreateCommittedResource` stalls, retains warm scratch on idle lists, and
/// batches single-record split dispatches with safe UAV barrier ordering.
pub(crate) fn coalesce_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_COALESCE").is_some_and(|v| v == "1"))
}

/// (`KLBF_TREE_FIX=1`, opt-in default `0`: `2^27` off, `2^30` on) Per-host-list
/// indirect work budget as a power of two. Raises the cap from `2^27` to `2^30`
/// so dense instanced vegetation lists do not exhaust the list budget and drop
/// valid foliage records while still guarding against GPU hangs (< 2s TDR).
pub(crate) fn budget_shift() -> u32 {
    static SHIFT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *SHIFT.get_or_init(|| budget_shift_for(std::env::var_os("KLBF_TREE_FIX").as_deref()))
}

fn budget_shift_for(switch: Option<&std::ffi::OsStr>) -> u32 {
    if switch.is_some_and(|v| v == "1") {
        30
    } else {
        27
    }
}

/// Maximum size (bytes) of a single per-list compaction scratch buffer kept
/// across `HostList::reset`; spike allocations above this cap are retired back
/// through `host::retire` -> `reaper` so idle command lists do not pin VRAM on
/// 8 GB GPUs.
const MAX_KEPT_SCRATCH_BYTES: u64 = 4 << 20;
/// Maximum number of `batch_args`/`batch_counts` chunks (`144 KiB` each) kept
/// across `HostList::reset`.
const MAX_KEPT_BATCH_CHUNKS: usize = 2;
const UAV_POOL_MAX_BYTES: u64 = 32 << 20;

#[derive(Default)]
struct UavBufferPool {
    buckets: Vec<(u64, Vec<ID3D12Resource>)>,
    total_bytes: u64,
}

impl UavBufferPool {
    fn take(&mut self, alloc: u64) -> Option<ID3D12Resource> {
        let key = alloc.max(512).next_multiple_of(512);
        let (_, list) = self.buckets.iter_mut().find(|(k, v)| *k == key && !v.is_empty())?;
        let buf = list.pop()?;
        self.total_bytes = self.total_bytes.saturating_sub(key);
        SCRATCH_LIVE_BYTES.fetch_sub(key, std::sync::atomic::Ordering::Relaxed);
        Some(buf)
    }

    fn give(&mut self, buf: ID3D12Resource, cap: u64) -> bool {
        let key = cap.max(512).next_multiple_of(512);
        if key > MAX_KEPT_SCRATCH_BYTES || self.total_bytes.saturating_add(key) > UAV_POOL_MAX_BYTES {
            POOL_REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        POOL_GIVEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Some((_, list)) = self.buckets.iter_mut().find(|(k, _)| *k == key) {
            list.push(buf);
        } else {
            self.buckets.push((key, vec![buf]));
        }
        self.total_bytes = self.total_bytes.saturating_add(key);
        let live = SCRATCH_LIVE_BYTES.fetch_add(key, std::sync::atomic::Ordering::Relaxed) + key;
        SCRATCH_PEAK_BYTES.fetch_max(live, std::sync::atomic::Ordering::Relaxed);
        true
    }
}

fn uav_pool() -> &'static std::sync::Mutex<UavBufferPool> {
    static POOL: std::sync::Mutex<UavBufferPool> = std::sync::Mutex::new(UavBufferPool {
        buckets: Vec::new(),
        total_bytes: 0,
    });
    &POOL
}

static POOL_GIVEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static POOL_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static POOL_DRAINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static POOL_TAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn alloc_uav_scratch(size: u64) -> Option<ID3D12Resource> {
    let pooled = if coalesce_enabled() {
        let mut pool = uav_pool().lock().unwrap_or_else(|e| e.into_inner());
        let had = pool.total_bytes;
        pool.take(size).map_or(Err(had), Ok)
    } else {
        Err(0)
    };
    match pooled {
        Ok(buf) => {
            POOL_TAKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(buf)
        }
        Err(pool_bytes) => {
            let started = std::time::Instant::now();
            let buf = host()?.uav_buffer(size);
            note_made(size, started.elapsed(), pool_bytes);
            buf
        }
    }
}

/// Scratch buffers made new (not from the pool), for the log: how many, of
/// what sizes, how long `CreateCommittedResource` took, and what the pool held.
fn note_made(size: u64, took: std::time::Duration, pool_bytes: u64) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    static US: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    static SMALL: AtomicU64 = AtomicU64::new(0);
    static BIG: AtomicU64 = AtomicU64::new(0);
    static POOL: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    US.fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    BYTES.fetch_add(size, Ordering::Relaxed);
    POOL.fetch_add(pool_bytes, Ordering::Relaxed);
    if size <= 64 << 10 {
        SMALL.fetch_add(1, Ordering::Relaxed);
    } else if size > MAX_KEPT_SCRATCH_BYTES {
        BIG.fetch_add(1, Ordering::Relaxed);
    }
    if n % 500 == 0 {
        let (us, bytes, pool) = (US.swap(0, Ordering::Relaxed), BYTES.swap(0, Ordering::Relaxed), POOL.swap(0, Ordering::Relaxed));
        tracing::info!(
            made = 500,
            ms = us as f64 / 1000.0,
            avg_kib = bytes / 500 / 1024,
            up_to_64k = SMALL.swap(0, Ordering::Relaxed),
            over_kept_cap = BIG.swap(0, Ordering::Relaxed),
            pool_mib_avg = pool / 500 / (1 << 20),
            pool_taken = POOL_TAKEN.swap(0, Ordering::Relaxed),
            pool_given = POOL_GIVEN.swap(0, Ordering::Relaxed),
            pool_refused = POOL_REFUSED.swap(0, Ordering::Relaxed),
            pool_drains = POOL_DRAINS.swap(0, Ordering::Relaxed),
            "indirect scratch buffers made new (not from the pool)"
        );
    }
}

fn return_uav_scratch(buf: ID3D12Resource, cap: u64) {
    if coalesce_enabled() && uav_pool().lock().unwrap_or_else(|e| e.into_inner()).give(buf.clone(), cap) {
        return;
    }
    crate::host::retire(buf);
}

/// Seconds between drains of the pool when card memory is critical
/// (`VICTORY_INDIRECT_POOL_DRAIN_S`, default 30; 0: never). On an iGPU
/// memory reads critical about once a second; each drain gave back at most
/// the pool's 32 MiB, and the next second's lists made the same ~500 buffers
/// again at 1-2 ms each (`CreateCommittedResource`): 20-30 ms a frame of
/// the recording threads (run log 5.45).
fn drain_spacing() -> Option<std::time::Duration> {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let s = *S.get_or_init(|| {
        std::env::var("VICTORY_INDIRECT_POOL_DRAIN_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(30)
    });
    (s > 0).then(|| std::time::Duration::from_secs(s))
}

pub(crate) fn drain_uav_pool() {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let Some(spacing) = drain_spacing() else { return };
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| t.elapsed() < spacing) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    POOL_DRAINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let drained: Vec<ID3D12Resource> = {
        let mut pool = uav_pool().lock().unwrap_or_else(|e| e.into_inner());
        if pool.total_bytes == 0 {
            return;
        }
        SCRATCH_LIVE_BYTES.fetch_sub(pool.total_bytes, std::sync::atomic::Ordering::Relaxed);
        pool.total_bytes = 0;
        let mut out = Vec::new();
        for (_, list) in &mut pool.buckets {
            out.append(list);
        }
        out
    };
    for buf in drained {
        crate::host::retire(buf);
    }
}

fn next_scratch_alloc(prev: u64, size: u64, min_alloc: u64) -> u64 {
    let needed = size.max(min_alloc);
    prev.saturating_mul(2)
        .max(needed)
        .next_multiple_of(min_alloc)
}

static SCRATCH_LIVE_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static SCRATCH_PEAK_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(crate) fn compaction_scratch_live_bytes() -> u64 {
    SCRATCH_LIVE_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn compaction_scratch_peak_bytes() -> u64 {
    SCRATCH_PEAK_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Device-local scratch buffers owned per [`HostList`] for indirect draw/dispatch
/// stream compaction and batched single-record argument clamping.
#[derive(Default)]
pub(crate) struct CompactionScratch {
    args: Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)>,
    counts: Option<(ID3D12Resource, D3D12_RESOURCE_STATES)>,
    stage_args: Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)>,
    rec_costs: Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)>,
    group_meta: Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)>,
    batch_args: Vec<ID3D12Resource>,
    batch_counts: Vec<ID3D12Resource>,
    batch_used: u32,
    tracked_bytes: u64,
}

impl Drop for CompactionScratch {
    fn drop(&mut self) {
        if self.tracked_bytes > 0 {
            SCRATCH_LIVE_BYTES.fetch_sub(
                self.tracked_bytes,
                std::sync::atomic::Ordering::Relaxed,
            );
            self.tracked_bytes = 0;
        }
    }
}

/// Output of a compaction or batch pass handed to `ExecuteIndirect`.
pub(crate) struct Compacted {
    pub(crate) args: ID3D12Resource,
    pub(crate) args_offset: u64,
    pub(crate) count: Option<(ID3D12Resource, u64)>,
    /// True when states are managed by [`CompactionScratch`] and returned to
    /// `COMMON` once at [`HostList::close`].
    pub(crate) managed: bool,
}

type ScratchBuffer = (ID3D12Resource, u64, D3D12_RESOURCE_STATES);

struct CompactBuffers {
    args: ScratchBuffer,
    counts: (ID3D12Resource, D3D12_RESOURCE_STATES),
}

struct LargeStage {
    stage_args: ScratchBuffer,
    rec_costs: ScratchBuffer,
    group_meta: ScratchBuffer,
}

impl CompactionScratch {
    fn spares() -> &'static std::sync::Mutex<Vec<Self>> {
        static SPARES: std::sync::Mutex<Vec<CompactionScratch>> = std::sync::Mutex::new(Vec::new());
        &SPARES
    }

    fn take_landed_matching(&mut self, prefer: impl Fn(&CompactionScratch) -> bool) {
        if self.tracked_bytes != 0 || coalesce_enabled() {
            return;
        }
        let mut spares = Self::spares().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = spares.iter().rposition(&prefer) {
            *self = spares.swap_remove(pos);
        } else if let Some(spare) = spares.pop() {
            *self = spare;
        }
    }

    fn take_landed_for_compact(&mut self) {
        self.take_landed_matching(|s| s.args.is_some());
    }

    fn take_landed_for_batch(&mut self) {
        self.take_landed_matching(|s| !s.batch_args.is_empty());
    }

    pub(crate) fn recycle_landed(&mut self) {
        if self.tracked_bytes == 0 {
            return;
        }
        if coalesce_enabled() {
            let args = self.args.take();
            let counts = self.counts.take();
            let batch_args = std::mem::take(&mut self.batch_args);
            let batch_counts = std::mem::take(&mut self.batch_counts);
            let stage = [
                self.stage_args.take(),
                self.rec_costs.take(),
                self.group_meta.take(),
            ];
            self.batch_used = 0;
            self.update_scratch_accounting();
            if let Some((buf, cap, _)) = args {
                return_uav_scratch(buf, cap);
            }
            if let Some((buf, _)) = counts {
                return_uav_scratch(buf, 512);
            }
            let args_chunk = u64::from(batch::BATCHES * batch::JOBS * batch::SLOT);
            let counts_chunk = u64::from(batch::BATCHES * batch::JOBS * batch::COUNT_SLOT);
            for buf in batch_args {
                return_uav_scratch(buf, args_chunk);
            }
            for buf in batch_counts {
                return_uav_scratch(buf, counts_chunk);
            }
            for (buf, _, _) in stage.into_iter().flatten() {
                crate::host::retire(buf);
            }
            return;
        }
        if self.stage_args.is_some() {
            return;
        }
        self.reset();
        let mut spares = Self::spares().lock().unwrap_or_else(|e| e.into_inner());
        if spares.len() < 128
            && spares.iter().map(|s| s.tracked_bytes).sum::<u64>() + self.tracked_bytes <= 16 << 20
        {
            spares.push(std::mem::take(self));
        }
    }

    fn ensure_buf(slot: &Option<ScratchBuffer>, size: u64, min_alloc: u64) -> Option<ScratchBuffer> {
        let needed = size.max(min_alloc);
        if let Some(buf) = slot
            && buf.1 >= needed
        {
            return Some(buf.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap, _)| *cap);
        let alloc = next_scratch_alloc(prev, size, min_alloc);
        Some((alloc_uav_scratch(alloc)?, alloc, D3D12_RESOURCE_STATE_COMMON))
    }

    fn prepare_compact(&self, args_bytes: u64) -> Option<CompactBuffers> {
        let args = Self::ensure_buf(&self.args, args_bytes, 64 << 10)?;
        let counts = match &self.counts {
            Some(counts) => counts.clone(),
            None => (alloc_uav_scratch(512)?, D3D12_RESOURCE_STATE_COMMON),
        };
        Some(CompactBuffers { args, counts })
    }

    fn prepare_large_stage(&self, args_bytes: u64, records: u32) -> Option<LargeStage> {
        let groups = records.div_ceil(256);
        Some(LargeStage {
            stage_args: Self::ensure_buf(&self.stage_args, args_bytes, 64 << 10)?,
            rec_costs: Self::ensure_buf(&self.rec_costs, u64::from(records) * 4, 16 << 10)?,
            group_meta: Self::ensure_buf(&self.group_meta, u64::from(groups) * 16, 4 << 10)?,
        })
    }

    fn commit_buf(
        slot: &mut Option<ScratchBuffer>,
        list: &HostList,
        (buf, capacity, _): ScratchBuffer,
        state: D3D12_RESOURCE_STATES,
    ) {
        if let Some((old, old_capacity, _)) = slot.replace((buf, capacity, state))
            && old_capacity != capacity
        {
            list.keep(&old);
        }
    }

    fn commit_compact(&mut self, list: &HostList, buffers: CompactBuffers, stage: Option<LargeStage>) {
        let indirect = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        Self::commit_buf(&mut self.args, list, buffers.args, indirect);
        self.counts = Some((buffers.counts.0, indirect));
        if let Some(stage) = stage {
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            Self::commit_buf(&mut self.stage_args, list, stage.stage_args, uav);
            Self::commit_buf(&mut self.rec_costs, list, stage.rec_costs, uav);
            Self::commit_buf(&mut self.group_meta, list, stage.group_meta, uav);
        }
        self.update_scratch_accounting();
    }

    pub(crate) fn batch_place(
        &mut self,
    ) -> Option<(
        ID3D12Resource,
        u32,
        ID3D12Resource,
        u32,
        D3D12_RESOURCE_STATES,
    )> {
        use batch::{BATCHES, COUNT_SLOT, JOBS, SLOT};
        let chunk = (self.batch_used / BATCHES) as usize;
        let idx = self.batch_used % BATCHES;
        if chunk == self.batch_args.len() {
            let args = alloc_uav_scratch(u64::from(BATCHES * JOBS * SLOT))?;
            let counts = alloc_uav_scratch(u64::from(BATCHES * JOBS * COUNT_SLOT))?;
            self.batch_args.push(args);
            self.batch_counts.push(counts);
        }
        self.batch_used += 1;
        let before = if idx == 0 {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        };
        let out = Some((
            self.batch_args[chunk].clone(),
            idx * JOBS * SLOT,
            self.batch_counts[chunk].clone(),
            idx * JOBS * COUNT_SLOT,
            before,
        ));
        self.update_scratch_accounting();
        out
    }

    /// Finalizes per-list scratch buffer state tracking before closing the
    /// host command list without emitting parasitic `-> COMMON` barriers:
    /// - `args`, `counts`, `batch_args`, and `batch_counts` finish in
    ///   `INDIRECT_ARGUMENT` (read-only on a buffer), which D3D12 implicitly
    ///   decays to `COMMON` at the end of `ExecuteCommandLists`.
    /// - `stage_args`, `rec_costs`, and `group_meta` finish in
    ///   `UNORDERED_ACCESS` (write state), which persists across
    ///   `ExecuteCommandLists` so the next recording reuses them with zero
    ///   transition barriers.
    pub(crate) fn transition_to_common(&mut self, _cmd: &ID3D12GraphicsCommandList) {
        if let Some((_, _, state)) = self.args.as_mut() {
            *state = D3D12_RESOURCE_STATE_COMMON;
        }
        if let Some((_, state)) = self.counts.as_mut() {
            *state = D3D12_RESOURCE_STATE_COMMON;
        }
        self.batch_used = 0;
    }

    /// Resets per-recording tracking on [`HostList::reset`] while keeping
    /// steady-state device-local buffers allocated for zero-allocation reuse,
    /// and retiring oversized spike scratch / extra batch chunks back through
    /// `host::retire` -> `reaper` so 8 GB VRAM is not hoarded by idle lists.
    /// Read-only `INDIRECT_ARGUMENT` buffers decayed to `COMMON` at
    /// `ExecuteCommandLists` end; write-only `UNORDERED_ACCESS` large-stage
    /// buffers preserve their `UNORDERED_ACCESS` state across submissions.
    pub(crate) fn reset(&mut self) {
        fn trim_slot(
            slot: &mut Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)>,
            max_bytes: u64,
        ) {
            if slot.as_ref().is_some_and(|(_, cap, _)| *cap > max_bytes)
                && let Some((buf, _, _)) = slot.take()
            {
                crate::host::retire(buf);
            }
        }
        trim_slot(&mut self.args, MAX_KEPT_SCRATCH_BYTES);
        trim_slot(&mut self.stage_args, MAX_KEPT_SCRATCH_BYTES);
        trim_slot(&mut self.rec_costs, MAX_KEPT_SCRATCH_BYTES);
        trim_slot(&mut self.group_meta, MAX_KEPT_SCRATCH_BYTES);
        if let Some((_, _, state)) = self.args.as_mut() {
            *state = D3D12_RESOURCE_STATE_COMMON;
        }
        if let Some((_, state)) = self.counts.as_mut() {
            *state = D3D12_RESOURCE_STATE_COMMON;
        }
        let extra_args: Vec<_> = if self.batch_args.len() > MAX_KEPT_BATCH_CHUNKS {
            self.batch_args.drain(MAX_KEPT_BATCH_CHUNKS..).collect()
        } else {
            Vec::new()
        };
        let extra_counts: Vec<_> = if self.batch_counts.len() > MAX_KEPT_BATCH_CHUNKS {
            self.batch_counts.drain(MAX_KEPT_BATCH_CHUNKS..).collect()
        } else {
            Vec::new()
        };
        self.batch_used = 0;
        self.update_scratch_accounting();
        let args_chunk = u64::from(batch::BATCHES * batch::JOBS * batch::SLOT);
        let counts_chunk = u64::from(batch::BATCHES * batch::JOBS * batch::COUNT_SLOT);
        for buf in extra_args {
            return_uav_scratch(buf, args_chunk);
        }
        for buf in extra_counts {
            return_uav_scratch(buf, counts_chunk);
        }
    }

    fn allocated_bytes(&self) -> u64 {
        let slot_b = |s: &Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)>| {
            s.as_ref().map_or(0, |(_, cap, _)| *cap)
        };
        slot_b(&self.args)
            + self.counts.as_ref().map_or(0, |_| 512)
            + slot_b(&self.stage_args)
            + slot_b(&self.rec_costs)
            + slot_b(&self.group_meta)
            + (self.batch_args.len() as u64) * u64::from(batch::BATCHES * batch::JOBS * batch::SLOT)
            + (self.batch_counts.len() as u64)
                * u64::from(batch::BATCHES * batch::JOBS * batch::COUNT_SLOT)
    }

    fn update_scratch_accounting(&mut self) {
        let now = self.allocated_bytes();
        if now == self.tracked_bytes {
            return;
        }
        let prev = self.tracked_bytes;
        self.tracked_bytes = now;
        if now >= prev {
            let delta = now - prev;
            let live = SCRATCH_LIVE_BYTES
                .fetch_add(delta, std::sync::atomic::Ordering::Relaxed)
                + delta;
            SCRATCH_PEAK_BYTES.fetch_max(live, std::sync::atomic::Ordering::Relaxed);
        } else {
            SCRATCH_LIVE_BYTES.fetch_sub(prev - now, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Single-workgroup ordered indirect stream compaction (`records <= 4096` and
/// `IN_PARTS` split dispatches): clamps records, applies the list budget in
/// exact record order, strips all records with `instanceCount == 0` /
/// `vertexCount == 0` / `groups == 0`, preserves strict draw order, and stores
/// the compacted count directly into `out_count`.
const COMPACT_ORDERED_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: has_src_count. Bit 1: ahead. Bit 2: split (IN_PARTS).
    uint flags;
    uint src_count_offset;
    uint out_count_offset;
    uint dst_args_offset;
};
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer src_count_buf : register(t1);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer out_count : register(u1);
RWByteAddressBuffer budget : register(u2);
#ifndef BUDGET_SHIFT
#define BUDGET_SHIFT 27
#endif
static const uint BUDGET = 1u << BUDGET_SHIFT;
static const uint MOST_DRAW = 1u << 23;
static const uint GROUPS = 1u << 20;
static const uint SPLIT = 2u;
groupshared uint s_cost[256];
groupshared uint s_fit[256];
groupshared uint s_out_idx[256];
groupshared uint s_total;
groupshared uint s_eff_count;
groupshared uint s_largest_mesh;
groupshared uint s_all_mesh;
[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint gi : SV_GroupIndex) {
    bool split = (flags & 4u) != 0u;
    bool ahead = (flags & 2u) != 0u;
    if (gi == 0u) {
        uint eff = records;
        if ((flags & 1u) != 0u) {
            eff = min(eff, src_count_buf.Load(src_count_offset));
        }
        s_eff_count = eff;
        s_total = 0u;
        s_largest_mesh = 0u;
        s_all_mesh = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (split && gi == 0u) {
        uint3 g = uint3(0u, 0u, 0u);
        if (s_eff_count > 0u) {
            uint3 asked = src_args.Load3(args_offset);
            g = min(asked, uint3(65535u, 65535u, 65535u));
            if (g.y <= 1u && g.z <= 1u && asked.x <= SPLIT * 65535u) {
                g.x = asked.x;
            }
            if (g.z != 0u && g.x * g.y > GROUPS / g.z) {
                g = uint3(0u, 0u, 0u);
            }
            uint cost = g.x * g.y * g.z * 64u;
            bool over = false;
            if (cost > 0u) {
                uint before;
                budget.InterlockedOr(0u, 0u, before);
                [allow_uav_condition]
                while (before < BUDGET) {
                    uint next = (BUDGET - before <= cost) ? BUDGET : (before + cost);
                    uint prev;
                    budget.InterlockedCompareExchange(0u, before, next, prev);
                    if (prev == before) break;
                    before = prev;
                }
                over = before >= BUDGET || BUDGET - before < cost;
            }
            if (over) {
                g = uint3(0u, 0u, 0u);
            }
        }
        for (uint part = 0u; part < SPLIT; part++) {
            uint before_x = part * 65535u;
            uint x = g.x > before_x ? min(g.x - before_x, 65535u) : 0u;
            dst_args.Store3(dst_args_offset + part * 12u, uint3(x, g.yz));
            bool live = (x > 0u && g.y > 0u && g.z > 0u);
            out_count.Store(out_count_offset + part * 4u, live ? 1u : 0u);
        }
    }
    uint eff_count = s_eff_count;
    // Loop bound depends strictly on cbuffer constants (`flags`, `records`) so
    // FXC cs_5_1 proves all GroupMemoryBarrierWithGroupSync calls are uniform.
    uint chunks = split ? 0u : ((records + 255u) / 256u);
    for (uint ch = 0u; ch < chunks; ch++) {
        uint base_idx = ch * 256u;
        uint idx = base_idx + gi;
        bool active = idx < eff_count;
        uint src_at = args_offset + idx * stride;
        uint cost = 0u;
        uint asked_mesh = 0u;
        uint2 draw_counts = uint2(0u, 0u);
        uint3 groups = uint3(0u, 0u, 0u);
        if (active) {
            if (kind <= 1u) {
                uint2 asked = src_args.Load2(src_at);
                if (ahead && (asked.x > (1u << 24) || asked.y > (1u << 24))) {
                    asked = uint2(0u, 0u);
                }
                if (asked.x >= MOST_DRAW) {
                    asked = uint2(0u, 0u);
                }
                uint count = asked.x;
                uint instances = min(asked.y, (1u << 26) / max(count, 1u));
                draw_counts = uint2(count, instances);
                cost = (count > 0u && instances > 0u) ? (count * instances) : 0u;
            } else if (kind == 2u) {
                uint3 asked = src_args.Load3(src_at);
                uint3 g = min(asked, uint3(65535u, 65535u, 65535u));
                if ((g.y != 0u && g.x > GROUPS / g.y) || (g.z != 0u && g.x * g.y > GROUPS / g.z)) {
                    g = uint3(0u, 0u, 0u);
                }
                groups = g;
                cost = (g.x > 0u && g.y > 0u && g.z > 0u) ? (g.x * g.y * g.z * 64u) : 0u;
            } else {
                uint3 g = src_args.Load3(src_at);
                // Unfilled console mesh slots hold all-ones (0xFFFFFFFF): reject
                // > 65535 groups unconditionally so the GPU never launches 65,535
                // garbage meshlet groups reading out-of-bounds buffers.
                if (g.x > 65535u) {
                    g = uint3(0u, 0u, 0u);
                }
                asked_mesh = g.x;
                // Console DispatchMesh indirect args are 1D (`X` only; e.g. `CS_CalcChunkOffsets` writes `(X, 0, 0, 0)`).
                g = (g.x > 0u) ? uint3(g.x, 1u, 1u) : uint3(0u, min(g.y, 1u), min(g.z, 1u));
                groups = g;
                cost = (g.x > 0u) ? (g.x * 128u) : 0u;
            }
        }
        s_cost[gi] = cost;
        GroupMemoryBarrierWithGroupSync();
        if (active && kind > 2u && asked_mesh > 0u) {
            uint was;
            InterlockedMax(s_largest_mesh, asked_mesh, was);
            InterlockedAdd(s_all_mesh, min(asked_mesh, 1u << 24), was);
        }
        uint chunk_n = (eff_count > base_idx) ? min(256u, eff_count - base_idx) : 0u;
        if (gi == 0u && chunk_n > 0u) {
            uint before;
            budget.InterlockedOr(0u, 0u, before);
            [allow_uav_condition]
            while (before < BUDGET) {
                uint next = before;
                for (uint j = 0u; j < chunk_n; j++) {
                    uint c = s_cost[j];
                    if (c > 0u && next < BUDGET && BUDGET - next >= c) {
                        next += c;
                    }
                }
                if (next == before) break;
                uint prev;
                budget.InterlockedCompareExchange(0u, before, next, prev);
                if (prev == before) break;
                before = prev;
            }
            uint at = before;
            uint base_out = s_total;
            uint kept = 0u;
            for (uint k = 0u; k < chunk_n; k++) {
                uint c = s_cost[k];
                uint keep = 0u;
                if (c > 0u) {
                    bool fits = (at < BUDGET && BUDGET - at >= c);
                    if (fits) {
                        keep = 1u;
                        at += c;
                    }
                }
                s_fit[k] = keep;
                s_out_idx[k] = base_out + kept;
                kept += keep;
            }
            s_total = base_out + kept;
        }
        GroupMemoryBarrierWithGroupSync();
        if (active && s_fit[gi] != 0u) {
            uint dst_at = dst_args_offset + s_out_idx[gi] * stride;
            if (kind <= 1u) {
                dst_args.Store2(dst_at, draw_counts);
                for (uint off = 8u; off < stride; off += 4u) {
                    dst_args.Store(dst_at + off, src_args.Load(src_at + off));
                }
            } else {
                dst_args.Store3(dst_at, groups);
                for (uint off = 12u; off < stride; off += 4u) {
                    dst_args.Store(dst_at + off, src_args.Load(src_at + off));
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (!split && gi == 0u) {
        out_count.Store(out_count_offset, s_total);
        if (s_all_mesh > 0u) {
            uint was;
            budget.InterlockedMax(4u, s_largest_mesh, was);
            budget.InterlockedAdd(8u, s_all_mesh, was);
        }
    }
}
"#;

/// Large-stream exact-order compaction (`records > 4096`), Pass 1: clamps each
/// record in parallel into `stage_args`, writes per-record `rec_costs` (0 for
/// empty/zero-instance records), and writes per-group `(live, sat_cost, 0, 0)`.
const LARGE_STAGE_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2), UAV(u3)"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    uint flags;
    uint src_count_offset;
    uint out_count_offset;
    uint dst_args_offset;
};
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer src_count_buf : register(t1);
RWByteAddressBuffer stage_args : register(u0);
RWByteAddressBuffer rec_costs : register(u1);
RWByteAddressBuffer group_meta : register(u2);
RWByteAddressBuffer budget : register(u3);
#ifndef BUDGET_SHIFT
#define BUDGET_SHIFT 27
#endif
static const uint BUDGET = 1u << BUDGET_SHIFT;
static const uint MOST_DRAW = 1u << 23;
static const uint GROUPS = 1u << 20;
groupshared uint s_cost[256];
groupshared uint s_largest_mesh;
groupshared uint s_all_mesh;
[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    if ((flags & 1u) != 0u) {
        eff_count = min(eff_count, src_count_buf.Load(src_count_offset));
    }
    bool ahead = (flags & 2u) != 0u;
    if (gi == 0u) {
        s_largest_mesh = 0u;
        s_all_mesh = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint idx = dtid.x;
    bool active = idx < eff_count;
    uint cost = 0u;
    uint asked_mesh = 0u;
    if (active) {
        uint src_at = args_offset + idx * stride;
        uint stg_at = idx * stride;
        if (kind <= 1u) {
            uint2 asked = src_args.Load2(src_at);
            if (ahead && (asked.x > (1u << 24) || asked.y > (1u << 24))) {
                asked = uint2(0u, 0u);
            }
            if (asked.x >= MOST_DRAW) {
                asked = uint2(0u, 0u);
            }
            uint count = asked.x;
            uint instances = min(asked.y, (1u << 26) / max(count, 1u));
            cost = (count > 0u && instances > 0u) ? (count * instances) : 0u;
            if (cost > 0u) {
                stage_args.Store2(stg_at, uint2(count, instances));
                for (uint off = 8u; off < stride; off += 4u) {
                    stage_args.Store(stg_at + off, src_args.Load(src_at + off));
                }
            }
        } else if (kind == 2u) {
            uint3 asked = src_args.Load3(src_at);
            uint3 g = min(asked, uint3(65535u, 65535u, 65535u));
            if ((g.y != 0u && g.x > GROUPS / g.y) || (g.z != 0u && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0u, 0u, 0u);
            }
            cost = (g.x > 0u && g.y > 0u && g.z > 0u) ? (g.x * g.y * g.z * 64u) : 0u;
            if (cost > 0u) {
                stage_args.Store3(stg_at, g);
                for (uint off = 12u; off < stride; off += 4u) {
                    stage_args.Store(stg_at + off, src_args.Load(src_at + off));
                }
            }
        } else {
            uint3 g = src_args.Load3(src_at);
            if (g.x > 65535u) {
                g = uint3(0u, 0u, 0u);
            }
            asked_mesh = g.x;
            g = (g.x > 0u) ? uint3(g.x, 1u, 1u) : uint3(0u, min(g.y, 1u), min(g.z, 1u));
            cost = (g.x > 0u) ? (g.x * 128u) : 0u;
            if (cost > 0u) {
                stage_args.Store3(stg_at, g);
                for (uint off = 12u; off < stride; off += 4u) {
                    stage_args.Store(stg_at + off, src_args.Load(src_at + off));
                }
            }
        }
        rec_costs.Store(idx * 4u, cost);
    } else if (idx < records) {
        rec_costs.Store(idx * 4u, 0u);
    }
    s_cost[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 2u && asked_mesh > 0u) {
        uint was;
        InterlockedMax(s_largest_mesh, asked_mesh, was);
        InterlockedAdd(s_all_mesh, min(asked_mesh, 1u << 24), was);
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0u) {
        uint base = gtid.x * 256u;
        uint n = eff_count > base ? min(256u, eff_count - base) : 0u;
        uint glive = 0u;
        uint gcost = 0u;
        for (uint j = 0u; j < n; j++) {
            uint c = s_cost[j];
            if (c > 0u) {
                glive++;
                gcost = (gcost > BUDGET || BUDGET - gcost < c) ? (BUDGET + 1u) : (gcost + c);
            }
        }
        group_meta.Store4(gtid.x * 16u, uint4(glive, gcost, 0u, 0u));
        if (s_all_mesh > 0u) {
            uint was;
            budget.InterlockedMax(4u, s_largest_mesh, was);
            budget.InterlockedAdd(8u, s_all_mesh, was);
        }
    }
}
"#;

/// Large-stream exact-order compaction (`records > 4096`), Pass 2: ordered
/// prefix scan across groups, deterministic budget reservation (including exact
/// trimming of at most one boundary group), and direct write of `out_count`.
const LARGE_SCAN_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2), UAV(u3)"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    uint flags;
    uint src_count_offset;
    uint out_count_offset;
    uint dst_args_offset;
};
ByteAddressBuffer src_count_buf : register(t0);
RWByteAddressBuffer rec_costs : register(u0);
RWByteAddressBuffer group_meta : register(u1);
RWByteAddressBuffer out_count : register(u2);
RWByteAddressBuffer budget : register(u3);
#ifndef BUDGET_SHIFT
#define BUDGET_SHIFT 27
#endif
static const uint BUDGET = 1u << BUDGET_SHIFT;
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint eff_count = records;
    if ((flags & 1u) != 0u) {
        eff_count = min(eff_count, src_count_buf.Load(src_count_offset));
    }
    uint num_groups = (eff_count + 255u) / 256u;
    uint before;
    budget.InterlockedOr(0u, 0u, before);
    uint at = before;
    uint running_out = 0u;
    for (uint g = 0u; g < num_groups; g++) {
        uint4 meta = group_meta.Load4(g * 16u);
        uint live = meta.x;
        uint gcost = meta.y;
        if (live == 0u || at >= BUDGET) {
            group_meta.Store2(g * 16u + 8u, uint2(running_out, 2u));
        } else if (gcost <= BUDGET && BUDGET - at >= gcost) {
            at += gcost;
            group_meta.Store2(g * 16u + 8u, uint2(running_out, 0u));
            running_out += live;
        } else {
            uint base = g * 256u;
            uint limit = min(256u, eff_count - base);
            uint kept = 0u;
            for (uint k = 0u; k < limit; k++) {
                uint c = rec_costs.Load((base + k) * 4u);
                if (c > 0u) {
                    if (at < BUDGET && BUDGET - at >= c) {
                        at += c;
                        kept++;
                    } else {
                        rec_costs.Store((base + k) * 4u, 0u);
                    }
                }
            }
            group_meta.Store2(g * 16u + 8u, uint2(running_out, kept == 0u ? 2u : 0u));
            running_out += kept;
        }
    }
    if (at > before) {
        uint dummy;
        budget.InterlockedMax(0u, at, dummy);
    }
    out_count.Store(out_count_offset, running_out);
}
"#;

/// Large-stream exact-order compaction (`records > 4096`), Pass 3: parallel
/// per-group double-buffered Hillis-Steele exclusive scan and ordered scatter
/// from `stage_args` into `dst_args`.
const LARGE_SCATTER_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2), UAV(u3)"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    uint flags;
    uint src_count_offset;
    uint out_count_offset;
    uint dst_args_offset;
};
ByteAddressBuffer src_count_buf : register(t0);
RWByteAddressBuffer stage_args : register(u0);
RWByteAddressBuffer rec_costs : register(u1);
RWByteAddressBuffer group_meta : register(u2);
RWByteAddressBuffer dst_args : register(u3);
groupshared uint s_a[256];
groupshared uint s_b[256];
[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    if ((flags & 1u) != 0u) {
        eff_count = min(eff_count, src_count_buf.Load(src_count_offset));
    }
    bool group_in = gtid.x * 256u < eff_count;
    uint4 meta = group_in ? group_meta.Load4(gtid.x * 16u) : uint4(0u, 0u, 0u, 2u);
    bool group_live = group_in && (meta.w != 2u) && (meta.x != 0u);
    uint idx = dtid.x;
    bool keep = group_live && (idx < eff_count) && (rec_costs.Load(idx * 4u) > 0u);
    s_a[gi] = keep ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint step = 0u; step < 8u; step++) {
        uint d = 1u << step;
        if ((step & 1u) == 0u) {
            uint v = s_a[gi];
            s_b[gi] = (gi >= d) ? (v + s_a[gi - d]) : v;
        } else {
            uint v = s_b[gi];
            s_a[gi] = (gi >= d) ? (v + s_b[gi - d]) : v;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (keep) {
        uint local_off = s_a[gi] - 1u;
        uint dst_at = dst_args_offset + (meta.z + local_off) * stride;
        uint stg_at = idx * stride;
        for (uint off = 0u; off < stride; off += 4u) {
            dst_args.Store(dst_at + off, stage_args.Load(stg_at + off));
        }
    }
}
"#;

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 1: the records are a
    // window clamped ahead of their draws: one that asks for more than can
    // run is left empty and costs nothing. Bit 2: one dispatch, written as
    // SPLIT records of at most 65,535 groups in x each.
    uint has_count;
    uint count_offset;
};
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWByteAddressBuffer budget : register(u1);
#ifndef BUDGET_SHIFT
#define BUDGET_SHIFT 27
#endif
static const uint BUDGET = 1u << BUDGET_SHIFT;
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
static const uint SPLIT = 2;
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint eff_count = records;
    bool ahead = (has_count & 2u) != 0;
    bool split = (has_count & 4u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf.Load(count_offset));
    }
    if (id.x >= eff_count) return;
    uint src_at = args_offset + id.x * stride;
    uint dst_at = id.x * stride;
    uint cost;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    if (kind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 asked = src_args.Load2(src_at);
        if (ahead && (asked.x > (1u << 24) || asked.y > (1u << 24))) {
            asked = uint2(0, 0);
        }
        if (asked.x >= MOST_DRAW) {
            asked = uint2(0, 0);
        }
        uint count = asked.x;
        uint instances = min(asked.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (kind == 2) {
        uint3 asked = src_args.Load3(src_at);
        uint3 g = min(asked, uint3(65535u, 65535u, 65535u));
        // In parts: one dimension, and not the garbage of an argument
        // nothing wrote.
        if (split && g.y <= 1u && g.z <= 1u && asked.x <= SPLIT * 65535u) {
            g.x = asked.x;
        }
        // x * y fits 32 bits where checked; the whole count may not.
        if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = src_args.Load3(src_at);
        // A record over the most a dispatch runs is a slot the title has not
        // filled (all ones): empty and not counted below either.
        if (g.x > 65535u) {
            g = uint3(0, 0, 0);
        }
        // Diagnostics, in the budget buffer's next words: the largest
        // group count a mesh record asked for, and the groups asked in all.
        uint was;
        budget.InterlockedMax(4, g.x, was);
        budget.InterlockedAdd(8, min(g.x, 1u << 24), was);
        g = (g.x > 0u) ? uint3(g.x, 1u, 1u) : uint3(0u, min(g.y, 1u), min(g.z, 1u));
        cost = (g.x > 0u) ? (g.x * 128u) : 0u;
        groups = g;
    }
    bool over = false;
    if (cost > 0) {
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET && BUDGET - before >= cost) {
            uint next = before + cost;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        over = before >= BUDGET || BUDGET - before < cost;
    }
    if (kind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args.Store2(dst_at, draw_counts);
        for (uint off = 8; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (split) {
            for (uint part = 0; part < SPLIT; part++) {
                uint before = part * 65535u;
                uint x = groups.x > before ? min(groups.x - before, 65535u) : 0u;
                dst_args.Store3(dst_at + part * 12u, uint3(x, groups.yz));
            }
            return;
        }
        dst_args.Store3(dst_at, groups);
        for (uint off = 12; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

fn make() -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, SOURCE, "clamp")
}

fn make_from(device: &ID3D12Device, source: &str, label: &str) -> windows::core::Result<Clamp> {
    let defined = format!("#define BUDGET_SHIFT {}\n{source}", budget_shift());
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    let cname = std::ffi::CString::new(label).unwrap_or_else(|_| std::ffi::CString::new("cs").unwrap());
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            defined.as_ptr().cast(),
            defined.len(),
            windows::core::PCSTR(cname.as_ptr().cast()),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            let msg = String::from_utf8_lossy(text);
            tracing::warn!("{label}: {msg}");
            #[cfg(test)]
            eprintln!("D3DCompile({label}) error:\n{msg}");
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

struct Compactors {
    ordered: Clamp,
    large_stage: Clamp,
    large_scan: Clamp,
    large_scatter: Clamp,
    batch: Clamp,
}

impl Compactors {
    fn make_for(device: &ID3D12Device) -> windows::core::Result<Self> {
        Ok(Self {
            ordered: make_from(device, COMPACT_ORDERED_SOURCE, "compact_ordered")?,
            large_stage: make_from(device, LARGE_STAGE_SOURCE, "compact_large_stage")?,
            large_scan: make_from(device, LARGE_SCAN_SOURCE, "compact_large_scan")?,
            large_scatter: make_from(device, LARGE_SCATTER_SOURCE, "compact_large_scatter")?,
            batch: make_from(device, batch::SOURCE, "compact_batch")?,
        })
    }
}

fn compactors() -> Option<&'static Compactors> {
    static MADE: std::sync::OnceLock<Option<Compactors>> = std::sync::OnceLock::new();
    MADE.get_or_init(|| {
        let device = &host()?.device;
        match Compactors::make_for(device) {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no indirect compaction pipeline; falling back to uncompacted clamp");
                None
            }
        }
    })
    .as_ref()
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
pub(crate) fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// Records, in `list`, the non-destructive clamp of up to `records` records of
/// `kind` (PC argument numbering) `stride` bytes apart from `src` (and bounded
/// by the 32-bit count in `count` when given) into a device-local scratch
/// buffer, leaving that scratch buffer in `INDIRECT_ARGUMENT` at offset `0`.
/// Replaces the list's compute root signature and pipeline (callers bind
/// theirs after). `None` if the clamp or alignment is not available.
pub(crate) fn bound(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> Option<ID3D12Resource> {
    let bytes = validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    let (c, budget, dst) = (clamp()?, list.budget()?, list.indirect_scratch(bytes)?);
    list.end_render_pass();
    list.flush_pending_clears();
    sources_read(list, src, count);
    list.flush_buffer_barriers();
    record_clamp(c, &list.list, &dst, budget, src, count, spec).then_some(dst)
}

/// [`bound`] for a window of records clamped ahead of the draws that will
/// read them (`crate::draw`'s windows; no count buffer). The records past
/// the ones the title filled are whatever the buffer holds, and each
/// record clamped charges the list's budget when it is clamped: a slot of
/// all ones, clamped to the most a mesh dispatch runs (65,535 groups),
/// charged a sixteenth of the budget, so sixteen of them emptied every
/// draw of the list after them (run 93: "the largest group count asked for
/// 4294967295", 43 to 153 such records a frame). Here a record that asks
/// for more than can run is left empty and charges nothing; a record
/// clamped alone is clamped and charged as before.
pub(crate) fn bound_ahead(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    spec: (u32, u32, u32),
) -> Option<ID3D12Resource> {
    let bytes = validate_layout(spec, src.1, None)?;
    let (c, budget, dst) = (clamp()?, list.budget()?, list.indirect_scratch(bytes)?);
    list.end_render_pass();
    list.flush_pending_clears();
    sources_read(list, src, None);
    list.flush_buffer_barriers();
    record_clamp_as(c, &list.list, &dst, budget, src, None, spec, AHEAD).then_some(dst)
}

/// The parts [`bound_split`] makes of a dispatch, the most groups of each,
/// and the bytes between them.
pub(crate) const SPLIT: u32 = 2;
pub(crate) const PART: u32 = 65_535;
pub(crate) const PART_BYTES: u64 = 12;

/// [`bound`] for one dispatch that a program with a group base runs
/// (`victory_shader::emit::USER_GROUP_BASE`): [`SPLIT`] records follow each
/// other in the scratch buffer, of which the first has the first [`PART`]
/// groups in x and the next the ones after (empty if there are none). The
/// console runs 115,200 groups in one dispatch (the title's final
/// gather of indirect light: 8 for each 16x16 tile of 2560x1440); clamped
/// to what the host runs, the tiles at the bottom of the screen kept what
/// they showed before.
pub(crate) fn bound_split(list: &HostList, src: (&ID3D12Resource, u64)) -> Option<ID3D12Resource> {
    let spec = (2, 12, 1);
    validate_layout(spec, src.1, None)?;
    let (c, budget) = (clamp()?, list.budget()?);
    let dst = list.indirect_scratch(u64::from(SPLIT) * PART_BYTES)?;
    list.end_render_pass();
    list.flush_pending_clears();
    sources_read(list, src, None);
    list.flush_buffer_barriers();
    record_clamp_as(c, &list.list, &dst, budget, src, None, spec, IN_PARTS).then_some(dst)
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum CompactPath {
    BatchOpen,
    Split,
    Ordered,
    Large,
}

const COMPACT_PATHS: [&str; 4] = ["batch_open", "split", "ordered", "large"];

struct CompactProfile {
    calls: std::sync::atomic::AtomicU64,
    us: std::sync::atomic::AtomicU64,
    mutex_us: std::sync::atomic::AtomicU64,
    scratch_us: std::sync::atomic::AtomicU64,
    source_us: std::sync::atomic::AtomicU64,
    record_us: std::sync::atomic::AtomicU64,
    slow_at: std::sync::atomic::AtomicU64,
}

impl CompactProfile {
    const fn new() -> Self {
        use std::sync::atomic::AtomicU64;
        Self {
            calls: AtomicU64::new(0),
            us: AtomicU64::new(0),
            mutex_us: AtomicU64::new(0),
            scratch_us: AtomicU64::new(0),
            source_us: AtomicU64::new(0),
            record_us: AtomicU64::new(0),
            slow_at: AtomicU64::new(0),
        }
    }
}

static COMPACT_PROFILE: [CompactProfile; COMPACT_PATHS.len()] =
    [const { CompactProfile::new() }; COMPACT_PATHS.len()];

fn compact_path(how: u32, records: u32) -> CompactPath {
    if how == IN_PARTS {
        CompactPath::Split
    } else if records > COMPACT_ORDERED_MAX {
        CompactPath::Large
    } else {
        CompactPath::Ordered
    }
}

pub(crate) fn take_compact_profile() -> [(&'static str, [u64; 6]); COMPACT_PATHS.len()] {
    use std::sync::atomic::Ordering::Relaxed;
    std::array::from_fn(|i| {
        let p = &COMPACT_PROFILE[i];
        (COMPACT_PATHS[i], [&p.calls, &p.us, &p.mutex_us, &p.scratch_us, &p.source_us, &p.record_us]
            .map(|v| v.swap(0, Relaxed)))
    })
}

fn note_compact(
    path: CompactPath,
    list: &HostList,
    records: u32,
    started: std::time::Instant,
    times: [std::time::Duration; 4],
) {
    use std::sync::atomic::Ordering::Relaxed;
    let p = &COMPACT_PROFILE[path as usize];
    let elapsed_us = started.elapsed().as_micros() as u64;
    p.calls.fetch_add(1, Relaxed);
    p.us.fetch_add(elapsed_us, Relaxed);
    for (counter, elapsed) in [&p.mutex_us, &p.scratch_us, &p.source_us, &p.record_us].into_iter().zip(times) {
        counter.fetch_add(elapsed.as_micros() as u64, Relaxed);
    }
    crate::profiler::add(crate::profiler::Metric::CompactUs, elapsed_us);
    crate::profiler::add(crate::profiler::Metric::CompactCalls, 1);
    if elapsed_us >= 5_000 {
        let now = crate::host::now_ms();
        let last = p.slow_at.load(Relaxed);
        if (last == 0 || now.saturating_sub(last) >= 1_000)
            && p.slow_at.compare_exchange(last, now.max(1), Relaxed, Relaxed).is_ok()
        {
            tracing::warn!(
                path = COMPACT_PATHS[path as usize],
                frame = crate::frame::current(),
                list = ?windows::core::Interface::as_raw(&list.list),
                thread = ?std::thread::current().id(),
                input_records = records,
                elapsed_us,
                "slow indirect compaction"
            );
        }
    }
}

/// Compacts up to `records` indirect records into the list's [`CompactionScratch`],
/// stripping all records with `instanceCount == 0`, `vertexCount == 0`, or
/// `groupCount == 0` while preserving exact original draw order for all stream
/// sizes (`<= 4096` in 1 dispatch, `> 4096` via 3-pass exact-order prefix scan).
pub(crate) fn bound_compact(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> Option<Compacted> {
    bound_compact_inner(list, src, count, spec, 0)
}

/// [`bound_split`] with per-part `0/1` compaction counts so DG2 skips part 1
/// completely when `groups.x <= 65535`.
pub(crate) fn bound_split_compact(list: &HostList, src: (&ID3D12Resource, u64)) -> Option<Compacted> {
    bound_compact_inner(list, src, None, (2, 12, 1), IN_PARTS)
}

fn bound_compact_inner(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    how: u32,
) -> Option<Compacted> {
    let started = std::time::Instant::now();
    let source = prepare_compact_sources(src, count, spec)?;
    let path = compact_path(how, spec.2);
    let comp = compactors()?;
    let scratch_started = std::time::Instant::now();
    let budget = list.budget()?;
    if !budget.is_multiple_of(4) {
        return None;
    }
    let args_bytes = if how == IN_PARTS { u64::from(SPLIT) * PART_BYTES } else { source.bytes };
    let waiting = std::time::Instant::now();
    let mut scratch = list.compaction.lock().unwrap_or_else(|e| e.into_inner());
    let mutex = waiting.elapsed();
    scratch.take_landed_for_compact();
    let buffers = scratch.prepare_compact(args_bytes)?;
    let stage = if matches!(path, CompactPath::Large) {
        Some(scratch.prepare_large_stage(source.bytes, spec.2)?)
    } else {
        None
    };
    let args = (&buffers.args.0, buffers.args.2);
    let counts = (&buffers.counts.0, buffers.counts.1);
    let scratch_time = scratch_started.elapsed().saturating_sub(mutex);

    let states_started = std::time::Instant::now();
    list.end_render_pass();
    list.flush_pending_clears();
    sources_read(list, src, count);
    list.flush_buffer_barriers();
    let states_time = states_started.elapsed();
    let recording = std::time::Instant::now();
    let gpu_ev = list.prof_gpu_begin(crate::profiler::GpuOpKey::HostIndirectCompact);
    let recorded = if let Some(stage) = &stage {
        record_compact_large(comp, &list.list, args, counts, stage, budget, &source, spec, how)
    } else {
        record_compact_ordered(&comp.ordered, &list.list, args, counts, budget, &source, spec, how)
    };
    list.prof_gpu_end(gpu_ev);
    let record_time = recording.elapsed();
    if !recorded {
        return None;
    }

    let result = Compacted {
        args: buffers.args.0.clone(),
        args_offset: 0,
        count: Some((buffers.counts.0.clone(), 0)),
        managed: true,
    };
    scratch.commit_compact(list, buffers, stage);
    drop(scratch);
    note_compact(path, list, spec.2, started, [mutex, scratch_time, states_time, record_time]);
    Some(result)
}

/// Opens a batched single-record compaction pass (`<= 256` jobs across up to 4
/// source buffers) in `list`, returning the CPU-filled [`batch::Table`] plus
/// the device-local `batch_args` and `batch_counts` scratch buffers.
pub(crate) fn open_batch(
    list: &HostList,
    source: (u64, &ID3D12Resource),
    recent: &[(u64, ID3D12Resource)],
) -> Option<(batch::Table, ID3D12Resource, ID3D12Resource)> {
    let started = std::time::Instant::now();
    let gpu = |b: &ID3D12Resource| {
        // SAFETY: live D3D12 buffer resource.
        Some(unsafe { b.GetGPUVirtualAddress() }).filter(|a| a.is_multiple_of(4))
    };
    let mut ids = [0u64; batch::SOURCES];
    let mut sources = [gpu(source.1)?; batch::SOURCES];
    ids[0] = source.0;
    let comp = compactors()?;
    let scratch_started = std::time::Instant::now();
    let budget = list.budget()?;
    if !budget.is_multiple_of(4) {
        return None;
    }
    let mut mutex = std::time::Duration::ZERO;
    let (jobs, at) = list.scratch_with_wait(batch::TABLE, Some(&mut mutex))?;
    let waiting = std::time::Instant::now();
    let mut scratch = list.compaction.lock().unwrap_or_else(|e| e.into_inner());
    mutex += waiting.elapsed();
    scratch.take_landed_for_batch();
    let (dst_args, args_base, dst_counts, counts_base, before) = scratch.batch_place()?;
    drop(scratch);
    let scratch_time = scratch_started.elapsed().saturating_sub(mutex);

    let states_started = std::time::Instant::now();
    list.end_render_pass();
    list.flush_pending_clears();
    list.begin_command();
    list.buffer_state(source.1, BUFFER_READ);
    let others = recent
        .iter()
        .filter(|r| r.0 != source.0)
        .take(batch::SOURCES - 1);
    for (i, (id, buffer)) in others.enumerate() {
        if let Some(addr) = gpu(buffer) {
            list.keep(buffer);
            list.buffer_state(buffer, BUFFER_READ);
            (ids[i + 1], sources[i + 1]) = (*id, addr);
        }
    }
    list.flush_buffer_barriers();
    let states_time = states_started.elapsed();
    let recording = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    let gpu_ev = list.prof_gpu_begin(crate::profiler::GpuOpKey::HostIndirectCompact);
    batch::record(
        &comp.batch,
        &list.list,
        &dst_args,
        &dst_counts,
        before,
        budget,
        sources,
        jobs,
    );
    list.prof_gpu_end(gpu_ev);
    note_compact(CompactPath::BatchOpen, list, 1, started,
        [mutex, scratch_time, states_time, recording.elapsed()]);
    // SAFETY: `at` points to `batch::TABLE` bytes of mapped upload scratch alive
    // until `HostList::reset`.
    let table = unsafe { batch::Table::new(at, args_base, counts_base, ids) };
    Some((table, dst_args, dst_counts))
}

/// Bits of the clamp/compactor flags word.
const AHEAD: u32 = 2;
const IN_PARTS: u32 = 4;

/// The clamp is a command of its own that reads the title's arguments and
/// count from their host copies (upstream VIctory #334's state tracking).
fn sources_read(list: &HostList, src: (&ID3D12Resource, u64), count: Option<(&ID3D12Resource, u64)>) {
    list.begin_command();
    list.buffer_state(src.0, BUFFER_READ);
    if let Some((c, _)) = count {
        list.buffer_state(c, BUFFER_READ);
    }
}

fn record_clamp(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: &ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> bool {
    record_clamp_as(c, l, dst, budget, src, count, spec, 0)
}

/// [`record_clamp`]; `how`: [`AHEAD`], the records are a window clamped
/// ahead of their draws ([`bound_ahead`]); [`IN_PARTS`], one dispatch in
/// parts ([`bound_split`]).
#[allow(clippy::too_many_arguments)]
fn record_clamp_as(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: &ID3D12Resource,
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    how: u32,
) -> bool {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return false;
    };
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress()) };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [kind, stride, records, args_offset, has_count | how, count_offset];
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` are
    // in `GENERIC_READ` (`sources_read`, host lists) while `dst`
    // transitions `COMMON -> UNORDERED_ACCESS -> INDIRECT_ARGUMENT`.
    // Diagnostics: counted; `VICTORY_BARRIER_TEST=indirect` leaves the two
    // waits for every earlier shader write out (the state changes stay).
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    #[cfg(feature = "diagnostics")]
    let waits = crate::copystat::barrier_test() & 2 == 0;
    #[cfg(not(feature = "diagnostics"))]
    let waits = true;
    let first = [
        uav_barrier(),
        transition(
            dst,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ];
    let second = [
        uav_barrier(),
        transition(
            dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    let skip = usize::from(!waits);
    unsafe {
        // Earlier shader writes (the title's argument and count passes) first.
        l.ResourceBarrier(&first[skip..]);
        if records > 0 {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.SetComputeRootUnorderedAccessView(4, budget);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
        l.ResourceBarrier(&second[skip..]);
    }
    true
}

#[derive(Debug, PartialEq, Eq)]
struct PreparedCompact {
    bytes: u64,
    src_gpu: u64,
    args_offset: u32,
    count_gpu: u64,
    has_count: u32,
    count_offset: u32,
}

fn prepare_compact_sources(
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> Option<PreparedCompact> {
    let bytes = validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    // SAFETY: live D3D12 buffers.
    let gpu = |(buffer, offset): (&ID3D12Resource, u64)| {
        (unsafe { buffer.GetGPUVirtualAddress() }, offset)
    };
    rebase_addresses(gpu(src), bytes, count.map(gpu))
}

fn rebase_addresses(
    (base, offset): (u64, u64),
    bytes: u64,
    count: Option<(u64, u64)>,
) -> Option<PreparedCompact> {
    let rebase = |base: u64, offset: u64, bytes: u64| {
        if !base.is_multiple_of(4) || !offset.is_multiple_of(4) {
            return None;
        }
        let end = offset.checked_add(bytes)?;
        base.checked_add(end)?;
        if end <= u64::from(u32::MAX) {
            Some((base, offset as u32))
        } else {
            Some((base + offset, 0))
        }
    };
    let (src_gpu, args_offset) = rebase(base, offset, bytes)?;
    let (count_gpu, has_count, count_offset) = match count {
        Some((base, offset)) => {
            let (gpu, offset) = rebase(base, offset, 4)?;
            (gpu, 1, offset)
        }
        None => (src_gpu, 0, 0),
    };
    Some(PreparedCompact { bytes, src_gpu, args_offset, count_gpu, has_count, count_offset })
}

#[allow(clippy::too_many_arguments)]
fn record_compact_ordered(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst_args, args_before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    (dst_counts, counts_before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    source: &PreparedCompact,
    (kind, stride, records): (u32, u32, u32),
    how: u32,
) -> bool {
    let PreparedCompact { src_gpu, args_offset, count_gpu, has_count, count_offset, .. } = *source;
    // SAFETY: live D3D12 buffers.
    let (dst_args_gpu, dst_counts_gpu) =
        unsafe { (dst_args.GetGPUVirtualAddress(), dst_counts.GetGPUVirtualAddress()) };
    if !dst_args_gpu.is_multiple_of(4)
        || !dst_counts_gpu.is_multiple_of(4)
        || !budget.is_multiple_of(4)
    {
        return false;
    }
    let constants = [
        kind,
        stride,
        records,
        args_offset,
        has_count | how,
        count_offset,
        0u32,
        0u32,
    ];
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    let mut pre = [uav_barrier(), uav_barrier(), uav_barrier()];
    let mut pre_len = 1usize;
    if args_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
        pre[pre_len] = transition(
            dst_args,
            args_before,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        pre_len += 1;
    }
    if counts_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
        pre[pre_len] = transition(
            dst_counts,
            counts_before,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        pre_len += 1;
    }
    let post = [
        transition(
            dst_args,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        transition(
            dst_counts,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    // SAFETY: open command list, live pipelines and resources.
    unsafe {
        l.ResourceBarrier(&pre[..pre_len]);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, count_gpu);
        l.SetComputeRootUnorderedAccessView(3, dst_args_gpu);
        l.SetComputeRootUnorderedAccessView(4, dst_counts_gpu);
        l.SetComputeRootUnorderedAccessView(5, budget);
        l.Dispatch(1, 1, 1);
        l.ResourceBarrier(&post);
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn record_compact_large(
    comp: &Compactors,
    l: &ID3D12GraphicsCommandList,
    (dst_args, args_before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    (dst_counts, counts_before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    stage: &LargeStage,
    budget: u64,
    source: &PreparedCompact,
    (kind, stride, records): (u32, u32, u32),
    how: u32,
) -> bool {
    let PreparedCompact { src_gpu, args_offset, count_gpu, has_count, count_offset, .. } = *source;
    // SAFETY: live D3D12 buffers.
    let (dst_args_gpu, dst_counts_gpu, stage_gpu, costs_gpu, meta_gpu) = unsafe {
        (
            dst_args.GetGPUVirtualAddress(),
            dst_counts.GetGPUVirtualAddress(),
            stage.stage_args.0.GetGPUVirtualAddress(),
            stage.rec_costs.0.GetGPUVirtualAddress(),
            stage.group_meta.0.GetGPUVirtualAddress(),
        )
    };
    if !dst_args_gpu.is_multiple_of(4)
        || !dst_counts_gpu.is_multiple_of(4)
        || !stage_gpu.is_multiple_of(4)
        || !costs_gpu.is_multiple_of(4)
        || !meta_gpu.is_multiple_of(4)
        || !budget.is_multiple_of(4)
    {
        return false;
    }
    let constants = [
        kind,
        stride,
        records,
        args_offset,
        has_count | how,
        count_offset,
        0u32,
        0u32,
    ];
    let groups = records.div_ceil(256).max(1);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    let mut pre = [
        uav_barrier(),
        uav_barrier(),
        uav_barrier(),
        uav_barrier(),
        uav_barrier(),
        uav_barrier(),
    ];
    let mut pre_len = 1usize;
    for (buf, before) in [
        (dst_args, args_before),
        (dst_counts, counts_before),
        (&stage.stage_args.0, stage.stage_args.2),
        (&stage.rec_costs.0, stage.rec_costs.2),
        (&stage.group_meta.0, stage.group_meta.2),
    ] {
        if before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            pre[pre_len] = transition(buf, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            pre_len += 1;
        }
    }
    let post = [
        transition(
            dst_args,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
        transition(
            dst_counts,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    // SAFETY: open command list, live pipelines and resources.
    unsafe {
        l.ResourceBarrier(&pre[..pre_len]);
        // Pass 1: parallel clamp + stage + per-group live/cost summary.
        l.SetComputeRootSignature(&comp.large_stage.root);
        l.SetPipelineState(&comp.large_stage.pso);
        l.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, count_gpu);
        l.SetComputeRootUnorderedAccessView(3, stage_gpu);
        l.SetComputeRootUnorderedAccessView(4, costs_gpu);
        l.SetComputeRootUnorderedAccessView(5, meta_gpu);
        l.SetComputeRootUnorderedAccessView(6, budget);
        l.Dispatch(groups, 1, 1);

        l.ResourceBarrier(&[uav_barrier()]);
        // Pass 2: exact ordered prefix scan across groups + deterministic budget.
        l.SetComputeRootSignature(&comp.large_scan.root);
        l.SetPipelineState(&comp.large_scan.pso);
        l.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, count_gpu);
        l.SetComputeRootUnorderedAccessView(2, costs_gpu);
        l.SetComputeRootUnorderedAccessView(3, meta_gpu);
        l.SetComputeRootUnorderedAccessView(4, dst_counts_gpu);
        l.SetComputeRootUnorderedAccessView(5, budget);
        l.Dispatch(1, 1, 1);

        // Pass 3 reads only `stage_args` (written in Pass 1), `rec_costs`, and
        // `group_meta` (written in Pass 2) — targeted UAV barriers avoid a
        // full-pipeline NULL UAV flush.
        l.ResourceBarrier(&[
            uav_barrier_for(&stage.rec_costs.0),
            uav_barrier_for(&stage.group_meta.0),
        ]);
        // Pass 3: parallel in-group exclusive scan + exact ordered scatter.
        l.SetComputeRootSignature(&comp.large_scatter.root);
        l.SetPipelineState(&comp.large_scatter.pso);
        l.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, count_gpu);
        l.SetComputeRootUnorderedAccessView(2, stage_gpu);
        l.SetComputeRootUnorderedAccessView(3, costs_gpu);
        l.SetComputeRootUnorderedAccessView(4, meta_gpu);
        l.SetComputeRootUnorderedAccessView(5, dst_args_gpu);
        l.Dispatch(groups, 1, 1);

        l.ResourceBarrier(&post);
    }
    true
}

/// After indirect execution (or if preparation failed after [`bound`]):
/// returns the scratch buffer to the common state for the next call.
pub(crate) fn done(list: &HostList, scratch: &ID3D12Resource) {
    list.end_render_pass();
    list.flush_pending_clears();
    list.flush_buffer_barriers();
    done_on(&list.list, scratch);
}

fn done_on(list: &ID3D12GraphicsCommandList, scratch: &ID3D12Resource) {
    // SAFETY: an open list and a live scratch buffer in INDIRECT_ARGUMENT.
    unsafe {
        list.ResourceBarrier(&[transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        )])
    };
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

fn uav_barrier_for(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: borrowed pointer matching `host::transition`; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    const WORKER_CS: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer hits : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint prev;
    hits.InterlockedAdd(0, 1, prev);
}
"#;

    struct WarpHarness {
        _warp_lock: std::sync::MutexGuard<'static, ()>,
        device: ID3D12Device,
        _factory: Option<ID3D12DeviceFactory>,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        clamp: Clamp,
        worker: Clamp,
    }

    impl WarpHarness {
        fn new() -> Option<Self> {
            let warp_lock = crate::agility::WARP_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // SAFETY: plain DXGI WARP query and D3D12 test harness setup.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                    return None;
                }
                let created =
                    crate::agility::create_device(Some(&adapter), false, false, false).ok()?;
                let device = created.device;
                let _factory = created.factory;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                let clamp = make_for(&device).expect("clamp shader must compile on WARP");
                let worker = compile_cs(&device, WORKER_CS).expect("worker shader must compile");
                Some(Self {
                    _warp_lock: warp_lock,
                    device,
                    _factory,
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    clamp,
                    worker,
                })
            }
        }

        /// CPU-mapped L0 write-back buffer matching `Shadow`'s heap type.
        fn shared_buffer(&self, size: u64) -> (ID3D12Resource, *mut u8, u64) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(4),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            // SAFETY: plain buffer creation and persistent CPU mapping.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
                let buffer = buffer.unwrap();
                buffer.Map(0, None, Some(&mut data)).unwrap();
                let gpu = buffer.GetGPUVirtualAddress();
                (buffer, data.cast(), gpu)
            }
        }

        /// Device-local `DEFAULT`-heap UAV scratch buffer.
        fn default_uav(&self, size: u64) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(64 << 10),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain device-local buffer creation.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        }

        fn signature(&self, kind: u32, stride: u32) -> ID3D12CommandSignature {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: valid single-argument command signature description.
            unsafe {
                self.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        }

        fn submit_and_wait(&mut self) {
            self.submitted += 1;
            // SAFETY: closing, executing, waiting on fence, and resetting our list.
            unsafe {
                self.list.Close().unwrap();
                let cmd: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence
                    .SetEventOnCompletion(self.submitted, self.event)
                    .unwrap();
                WaitForSingleObject(self.event, INFINITE);
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }
    }

    fn compile_cs(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: source and entry names outlive `D3DCompile`.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("worker"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(Clamp { root, pso })
        }
    }

    /// The compare of copies in the card's memory (`crate::host`), on the
    /// software adapter. Told 1 it flags the pieces whose bytes are not
    /// what was hashed last and leaves the hashes: a piece a shader changed
    /// and a later one changed back then looks untouched, which is right
    /// only if the piece was fetched after both. Told 2 (submissions sent
    /// ahead with the relay, whose pieces are fetched flight by flight) it
    /// stores the hash it made: each compare flags what changed since the
    /// compare before it, also a change back.
    #[test]
    fn compact_preparation_rebases_large_offsets_before_recording() {
        let large = 1u64 << 32;
        assert_eq!(
            rebase_addresses((0x1000, large), 32, Some((0x2000, large - 4))),
            Some(PreparedCompact {
                bytes: 32,
                src_gpu: 0x1000 + large,
                args_offset: 0,
                count_gpu: 0x2000 + large - 4,
                has_count: 1,
                count_offset: 0,
            })
        );
        let split = rebase_addresses((0x1000, 16), 12, None).unwrap();
        assert_eq!((split.args_offset, split.count_gpu, split.has_count), (16, 0x1000, 0));
        assert!(rebase_addresses((0x1000, 2), 12, None).is_none());
        assert!(rebase_addresses((0x1000, 4), 12, Some((0x2001, 0))).is_none());
        assert!(rebase_addresses((u64::MAX - 3, 4), 12, None).is_none());
        assert_eq!(COMPACT_PATHS[compact_path(IN_PARTS, 1) as usize], "split");
        assert_eq!(COMPACT_PATHS[compact_path(0, COMPACT_ORDERED_MAX) as usize], "ordered");
        assert_eq!(COMPACT_PATHS[compact_path(0, COMPACT_ORDERED_MAX + 1) as usize], "large");
    }

    #[test]
    fn warp_card_compare_stores_the_hash_it_made_when_told() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let compare = compile_cs(&warp.device, crate::host::CARD_COMPARE).expect("the card compare must compile on WARP");
        const PIECE: usize = 64 << 10;
        const PIECES: u32 = 3;
        let size = PIECE * PIECES as usize;
        let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
        let (_hashes, _, hashes_gpu) = warp.shared_buffer(16 * u64::from(PIECES));
        let (_differs, differs_ptr, differs_gpu) = warp.shared_buffer(64);
        let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
        // SAFETY: the mapping holds `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size) };
        // One pass over the three pieces; what it left in `differs` (7s
        // where it stored nothing).
        let run = |warp: &mut WarpHarness, mode: u32| -> [u32; 3] {
            // SAFETY: our open list, live buffers, the compare's own root
            // signature; the mappings hold what is read and written.
            unsafe {
                for piece in 0..PIECES as usize {
                    differs_ptr.cast::<u32>().add(piece).write_volatile(7);
                }
                warp.list.SetComputeRootSignature(&compare.root);
                warp.list.SetPipelineState(&compare.pso);
                let constants = [0u32, 0, size as u32, PIECES, 0, mode];
                warp.list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                warp.list.Dispatch(PIECES, 1, 1);
            }
            warp.submit_and_wait();
            // SAFETY: as above.
            [0, 1, 2].map(|piece| unsafe { differs_ptr.cast::<u32>().add(piece).read_volatile() })
        };
        let at = PIECE + 1234;
        // SAFETY (each): inside the mapping.
        let set = |value: u8| unsafe { now_ptr.add(at).write_volatile(value) };
        // 0: the hashes are stored, nothing is flagged.
        assert_eq!(run(&mut warp, 0), [7, 7, 7]);
        assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        // A change in the second piece: flagged, and with 1 flagged again
        // (the hash stays the old one).
        set(content[at] ^ 0x40);
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        // Changed back: with 1 the piece looks untouched.
        set(content[at]);
        assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        // With 2 the change is flagged once, and the hash is the new one.
        set(content[at] ^ 0x40);
        assert_eq!(run(&mut warp, 2), [0, 1, 0]);
        assert_eq!(run(&mut warp, 2), [0, 0, 0]);
        // Changed back: flagged, where 1 saw nothing.
        set(content[at]);
        assert_eq!(run(&mut warp, 2), [0, 1, 0]);
        assert_eq!(run(&mut warp, 2), [0, 0, 0]);
        // Every lane's slice is hashed: first byte of piece 0 (lane 0),
        // last byte of piece 2 (lane 63), and swapping two 16-byte blocks
        // across lanes in piece 1 must all be detected.
        for &(offset, expected) in &[
            (0usize, [1, 0, 0]),
            (PIECE * 3 - 1, [0, 0, 1]),
            (63 * 16 + 7, [1, 0, 0]),
        ] {
            // SAFETY: offset is inside the mapped buffer.
            unsafe { now_ptr.add(offset).write_volatile(content[offset] ^ 0x01) };
            assert_eq!(run(&mut warp, 1), expected);
            // SAFETY: restore original byte.
            unsafe { now_ptr.add(offset).write_volatile(content[offset]) };
            assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        }
        // Swap lane 0's first 16 bytes with lane 1's first 16 bytes in piece 1.
        // SAFETY: both 16-byte blocks are inside piece 1 of the mapped buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(content[PIECE + 16..PIECE + 32].as_ptr(), now_ptr.add(PIECE), 16);
            std::ptr::copy_nonoverlapping(content[PIECE..PIECE + 16].as_ptr(), now_ptr.add(PIECE + 16), 16);
        }
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        // Restore piece 1, then flip the sign bit of the first u32 in both
        // lane 0's and lane 32's final 16-byte loads of piece 0 (offsets
        // 64,512 and 65,024). The asymmetric reduction must not let the pair
        // cancel out.
        // SAFETY: all offsets are inside the mapped buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(content[PIECE..PIECE + 32].as_ptr(), now_ptr.add(PIECE), 32);
            now_ptr.add(64_512 + 3).write_volatile(content[64_512 + 3] ^ 0x80);
            now_ptr.add(65_024 + 3).write_volatile(content[65_024 + 3] ^ 0x80);
        }
        assert_eq!(run(&mut warp, 1), [1, 0, 0]);
    }

    /// The clamp compiles with the system's compiler and the host takes it.
    #[test]
    fn argument_clamp_builds() {
        if super::host().is_none() {
            return; // no host GPU here
        }
        assert!(super::clamp().is_some());
    }

    #[test]
    fn rejects_unaligned_or_undersized_layouts() {
        assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
        assert_eq!(validate_layout((1, 20, 4), 64, Some(128)), Some(80));
        assert_eq!(validate_layout((2, 12, 0), 0, Some(0)), Some(0));
        assert_eq!(validate_layout((10, 16, 2), 8, None), Some(32));
        // Undersized strides for each kind.
        assert_eq!(validate_layout((0, 12, 1), 0, None), None);
        assert_eq!(validate_layout((1, 16, 1), 0, None), None);
        assert_eq!(validate_layout((2, 8, 1), 0, None), None);
        assert_eq!(validate_layout((10, 8, 1), 0, None), None);
        // Unknown kind.
        assert_eq!(validate_layout((3, 16, 1), 0, None), None);
        // Unaligned stride, source offset, or count offset.
        assert_eq!(validate_layout((0, 18, 1), 0, None), None);
        assert_eq!(validate_layout((0, 16, 1), 2, None), None);
        assert_eq!(validate_layout((0, 16, 1), 0, Some(6)), None);
        // Total byte size exceeding 32-bit ByteAddressBuffer indexing.
        assert_eq!(validate_layout((1, 20, u32::MAX), 0, None), None);
    }

    /// WARP D3D12 execution test proving:
    /// (a) `countBuffer` with a small count (`3`) and `4,093` garbage tail slots
    ///     (`max = 4096`) does NOT blow `BUDGET` or zero valid dispatches in
    ///     this or subsequent `ExecuteIndirect` calls in the same list,
    /// (b) `src_args` (and `count_buf`) are NOT mutated in-place, and
    /// (c) full `stride` bytes (`stride = 24` > `12`) are copied for active
    ///     records into `dst_args` at offset `0`.
    #[test]
    fn warp_count_buffer_ignores_garbage_tail_and_preserves_source() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 24; // 6 dwords: 3 dispatch group counts + 3 extra payload dwords
        const MAX: u32 = 4096;
        const ARGS_OFFSET: usize = 64; // non-zero offset with sentinel prefix
        const COUNT_OFFSET_1: usize = 128;
        const COUNT_OFFSET_2: usize = 192;

        let src_bytes = ARGS_OFFSET + (STRIDE as usize) * (MAX as usize) + 64;
        let (src_buf, src_ptr, _) = warp.shared_buffer(src_bytes as u64);
        let (count_buf, count_ptr, _) = warp.shared_buffer(512);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer((STRIDE * 8) as u64);
        let dst_buf = warp.default_uav(u64::from(STRIDE) * u64::from(MAX));
        let sig = warp.signature(KIND_DISPATCH, STRIDE);

        // Fill the entire source buffer with non-zero sentinel bytes, then
        // populate 3 valid records at `ARGS_OFFSET` and 4,093 huge garbage
        // records in `3..MAX` that would exhaust `BUDGET` ~2,000x over if read.
        let mut initial_src = vec![0xA5u8; src_bytes];
        let write_record = |buf: &mut [u8], idx: usize, words: [u32; 6]| {
            let base = ARGS_OFFSET + idx * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                buf[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        };
        write_record(
            &mut initial_src,
            0,
            [3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666],
        );
        write_record(
            &mut initial_src,
            1,
            [5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC],
        );
        // Record 2 exceeds 65,535 in X -> clamped to (65535, 1, 1).
        write_record(
            &mut initial_src,
            2,
            [100_000, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567],
        );
        for slot in 3..MAX as usize {
            // Each garbage slot would clamp to 65535 * 16 * 1 = 1,048,560 groups
            // (`cost = 67,107,840 ~= BUDGET / 2`), exhausting `BUDGET` immediately!
            write_record(
                &mut initial_src,
                slot,
                [0xFFFF_FFFF, 16, 1, 0xDEAD_BEEF, 0xBAD0_C0DE, slot as u32],
            );
        }

        // Second indirect call's source records (at offset 0 of a second buffer,
        // or later in `count_buf`): put 2 active records + garbage tail in a
        // second range to run back-to-back in the SAME command list.
        let mut initial_count = vec![0x5Au8; 512];
        initial_count[COUNT_OFFSET_1..COUNT_OFFSET_1 + 4].copy_from_slice(&3u32.to_le_bytes());
        initial_count[COUNT_OFFSET_2..COUNT_OFFSET_2 + 4].copy_from_slice(&2u32.to_le_bytes());

        // SAFETY: buffers are mapped with exact capacities above.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, src_bytes);
            std::ptr::copy_nonoverlapping(initial_count.as_ptr(), count_ptr, 512);
            (budget_ptr as *mut u32).write_volatile(0);
            (hits_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, (STRIDE * 8) as usize);
        }

        // Record Call #1 (`eff_count = 3` out of `MAX = 4096`), copy the first
        // 5 records of `dst_buf` out for inspection, then record Call #2
        // (`eff_count = 2` out of `MAX = 4096`) reusing `dst_buf` in the same list!
        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_1 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_1 as u64,
            );
        }
        done_on(&warp.list, &dst_buf);

        // Snapshot `dst_buf` after Call #1 (from `COMMON`, copy 5 * STRIDE bytes,
        // then return `dst_buf` to `COMMON` before Call #2).
        // SAFETY: open command list; `dst_buf` returned to `COMMON` by `done_on`.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, u64::from(STRIDE * 5));
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }

        // Call #2 in the SAME command list (`eff_count = 2` -> records 0 and 1:
        // 6 + 5 = 11 groups). Would run empty if Call #1's tail blew `BUDGET`!
        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_2 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_2 as u64,
            );
        }
        done_on(&warp.list, &dst_buf);

        warp.submit_and_wait();

        // SAFETY: GPU execution finished; read mapped host results.
        let (hits, spent, after_src, after_count, clamped_words) = unsafe {
            let hits = (hits_ptr as *const u32).read_volatile();
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), src_bytes).to_vec();
            let after_count = std::slice::from_raw_parts(count_ptr.cast_const(), 512).to_vec();
            let words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                (STRIDE as usize / 4) * 5,
            )
            .to_vec();
            (hits, spent, after_src, after_count, words)
        };

        // Call #1: (3*2*1) + (5*1*1) + (65535*1*1) = 65,546 groups.
        // Call #2: (3*2*1) + (5*1*1) = 11 groups.
        let expected_groups = (6 + 5 + 65_535) + (6 + 5);
        assert_eq!(
            hits, expected_groups,
            "valid indirect dispatches must all execute"
        );
        assert_eq!(
            spent,
            expected_groups * 64,
            "budget must reflect only active records below countBuffer"
        );
        assert_eq!(
            after_src, initial_src,
            "src_args must never be mutated in-place"
        );
        assert_eq!(
            after_count, initial_count,
            "count_buf must never be mutated"
        );

        // Check `dst_args` records 0..3: clamped group counts + preserved extra stride words.
        assert_eq!(
            &clamped_words[0..6],
            &[3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666]
        );
        assert_eq!(
            &clamped_words[6..12],
            &[5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC]
        );
        assert_eq!(
            &clamped_words[12..18],
            &[65_535, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567]
        );
        // Inactive slot 3 was never copied from `src_args`.
        assert_ne!(clamped_words[21], 0xDEAD_BEEF);
    }

    /// WARP D3D12 test proving `BUDGET` saturates without 32-bit unsigned
    /// wraparound across >64 huge indexed-draw records (`count = None`), while
    /// preserving `StartIndexLocation`, `BaseVertexLocation`,
    /// `StartInstanceLocation`, and custom stride padding, and leaving
    /// `src_args` untouched.
    /// One dispatch in parts: groups past what the host runs in one
    /// dimension go into the second record; what nothing wrote stays
    /// clamped, or empty.
    #[test]
    fn warp_large_dispatch_is_made_in_parts() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let cases: [([u32; 3], [u32; 6]); 6] = [
            ([115_200, 1, 1], [65_535, 1, 1, 49_665, 1, 1]),
            ([65_535, 1, 1], [65_535, 1, 1, 0, 1, 1]),
            ([65_536, 1, 1], [65_535, 1, 1, 1, 1, 1]),
            ([5, 3, 2], [5, 3, 2, 0, 3, 2]),
            ([0, 1, 1], [0, 1, 1, 0, 1, 1]),
            // Past both parts: as before, what one dispatch runs.
            ([200_000, 1, 1], [65_535, 1, 1, 0, 1, 1]),
        ];
        for (asked, parts) in cases {
            let (src_buf, src_ptr, _) = warp.shared_buffer(16);
            let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
            let (readback_buf, readback_ptr, _) = warp.shared_buffer(64);
            let dst_buf = warp.default_uav(64);
            // SAFETY: mapped buffers of these sizes.
            unsafe {
                std::ptr::copy_nonoverlapping(asked.as_ptr().cast(), src_ptr, 12);
                std::ptr::write_bytes(budget_ptr, 0, 256);
                std::ptr::write_bytes(readback_ptr, 0, 64);
            }
            assert!(record_clamp_as(
                &warp.clamp,
                &warp.list,
                &dst_buf,
                budget_gpu,
                (&src_buf, 0),
                None,
                (2, 12, 1),
                IN_PARTS,
            ));
            done_on(&warp.list, &dst_buf);
            // SAFETY: an open list and live buffers.
            unsafe { warp.list.CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, 24) };
            warp.submit_and_wait();
            // SAFETY: the mapping holds 24 bytes the copy wrote.
            let made: [u32; 6] = unsafe { readback_ptr.cast::<[u32; 6]>().read_volatile() };
            assert_eq!(made, parts, "{asked:?}");
        }
    }

    /// A window of mesh records clamped ahead: the filled ones come out as
    /// they are and are charged, the slots of all ones come out empty and
    /// charge nothing; clamped as single records the same slots are clamped
    /// to the most and spend the budget.
    #[test]
    fn warp_window_leaves_unfilled_slots_empty_and_uncharged() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_MESH: u32 = 10;
        const STRIDE: u32 = 32;
        const RECORDS: u32 = 16;
        let filled = [5u32, 0, 519];
        let total = (STRIDE * RECORDS) as usize;
        let mut src = vec![0xffu8; total];
        for (i, groups) in filled.into_iter().enumerate() {
            let words = [groups, 1, 1, 0xAB00 + i as u32];
            for (w, word) in words.into_iter().enumerate() {
                let at = i * STRIDE as usize + w * 4;
                src[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        for ahead in [true, false] {
            let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
            let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
            let (readback_buf, readback_ptr, _) = warp.shared_buffer(total as u64);
            let dst_buf = warp.default_uav(total as u64);
            // SAFETY: mapped buffers of these sizes.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), src_ptr, total);
                std::ptr::write_bytes(budget_ptr, 0, 256);
                std::ptr::write_bytes(readback_ptr, 0, total);
            }
            assert!(record_clamp_as(
                &warp.clamp,
                &warp.list,
                &dst_buf,
                budget_gpu,
                (&src_buf, 0),
                None,
                (KIND_MESH, STRIDE, RECORDS),
                if ahead { AHEAD } else { 0 },
            ));
            done_on(&warp.list, &dst_buf);
            // SAFETY: an open list; the scratch buffer is copied for the check.
            unsafe {
                warp.list.ResourceBarrier(&[transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                warp.list.CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total as u64);
                warp.list.ResourceBarrier(&[transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
            warp.submit_and_wait();
            // SAFETY: the work is done; mapped buffers.
            let (spent, largest, out) = unsafe {
                (
                    (budget_ptr as *const u32).read_volatile(),
                    (budget_ptr as *const u32).add(1).read_volatile(),
                    std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), total / 4).to_vec(),
                )
            };
            for (i, groups) in filled.into_iter().enumerate() {
                let rec = &out[i * 8..i * 8 + 4];
                assert_eq!(rec, [groups, u32::from(groups > 0).max(1).min(1), 1, 0xAB00 + i as u32], "filled record {i}, ahead {ahead}");
            }
            let charged_filled = (5 + 519) * 128;
            for i in filled.len()..RECORDS as usize {
                assert_eq!(out[i * 8..i * 8 + 3], [0, 0, 0], "unfilled slot {i} must come out empty (ahead={ahead})");
                assert_eq!(out[i * 8 + 3], u32::MAX, "the words after the record are copied as they are");
            }
            assert_eq!(spent, charged_filled, "unfilled slots charge nothing (ahead={ahead})");
            assert_eq!(largest, 519, "and are not counted as asked for (ahead={ahead})");
        }
    }

    #[test]
    fn warp_budget_saturates_without_wraparound_and_preserves_draw_fields() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_INDEXED: u32 = 1;
        const STRIDE: u32 = 24; // 5 indexed-draw words + 1 trailing custom word
        const RECORDS: u32 = 128; // 2 waves of 64: old InterlockedAdd wrapped 2^32 at 64!
        const BUDGET_CAP: u32 = 1 << 27;

        let total_bytes = (STRIDE * RECORDS) as usize;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let dst_buf = warp.default_uav(total_bytes as u64);

        let mut initial_src = vec![0u8; total_bytes];
        for i in 0..RECORDS as usize {
            let words: [u32; 6] = [
                1 << 22,                     // IndexCount (< MOST_DRAW): valid large draw
                u32::MAX,                    // InstanceCount -> clamps to 16 (cost = 1 << 26)
                1000 + i as u32,             // StartIndexLocation
                (-200i32 + i as i32) as u32, // BaseVertexLocation
                5000 + i as u32,             // StartInstanceLocation
                0xCAFE_0000 | (i as u32),    // Extra stride word
            ];
            let base = i * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                initial_src[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        }

        // SAFETY: mapped buffers have sufficient capacity.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, total_bytes);
            (budget_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, total_bytes);
        }

        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_INDEXED, STRIDE, RECORDS),
        ));
        done_on(&warp.list, &dst_buf);

        // SAFETY: open command list; copy clamped scratch buffer for verification.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total_bytes as u64);
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        warp.submit_and_wait();

        // SAFETY: GPU work completed.
        let (spent, after_src, out_words) = unsafe {
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), total_bytes).to_vec();
            let out_words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                total_bytes / 4,
            )
            .to_vec();
            (spent, after_src, out_words)
        };

        assert_eq!(
            spent, BUDGET_CAP,
            "budget must saturate at BUDGET without wrapping"
        );
        assert_eq!(after_src, initial_src, "src_args must remain untouched");

        let mut kept = 0usize;
        let mut zeroed = 0usize;
        for i in 0..RECORDS as usize {
            let rec = &out_words[i * 6..(i + 1) * 6];
            if rec[0] == (1 << 22) && rec[1] == 16 {
                kept += 1;
            } else {
                assert_eq!((rec[0], rec[1]), (0, 0), "excess draw must be zeroed");
                zeroed += 1;
            }
            assert_eq!(rec[2], 1000 + i as u32);
            assert_eq!(rec[3], (-200i32 + i as i32) as u32);
            assert_eq!(rec[4], 5000 + i as u32);
            assert_eq!(rec[5], 0xCAFE_0000 | (i as u32));
        }
        assert_eq!((kept, zeroed), (2, (RECORDS as usize) - 2));
    }

    /// Exercises `HostList::indirect_scratch`, `bound`, `done`, `Host::execute`,
    /// and `HostList::reset` end-to-end on the host device.
    #[test]
    fn host_list_reuses_and_grows_scratch_across_submissions() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let Some((src_buf, src_ptr)) = host.shared_buffer(256 << 10) else {
            return;
        };
        let Some((count_buf, count_ptr)) = host.shared_buffer(256) else {
            return;
        };
        // SAFETY: mapped host buffers.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0x7F, 256 << 10);
            (count_ptr as *mut u32).write_volatile(2);
        }

        // First two calls fit inside the initial 64 KiB scratch buffer and
        // must reuse the exact same `ID3D12Resource`.
        let b1 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (0, 16, 64)).unwrap();
        done(&list, &b1);
        let b2 = bound(&list, (&src_buf, 64), Some((&count_buf, 0)), (1, 20, 128)).unwrap();
        done(&list, &b2);
        assert_eq!(
            b1.as_raw(),
            b2.as_raw(),
            "scratch buffer within capacity must be reused"
        );

        // A call needing >64 KiB grows the scratch buffer mid-list while keeping
        // `b1` alive until reset.
        let b3 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 5000)).unwrap();
        done(&list, &b3);
        assert_ne!(
            b3.as_raw(),
            b1.as_raw(),
            "larger request must grow scratch buffer"
        );

        list.close();
        host.execute(&[&list]);
        list.reset();

        // After reset, requests up to the grown high-water mark reuse `b3` with
        // zero new allocations.
        let b4 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 4096)).unwrap();
        done(&list, &b4);
        assert_eq!(
            b4.as_raw(),
            b3.as_raw(),
            "grown scratch buffer must persist across reset"
        );
        list.close();
        host.execute(&[&list]);
        list.reset();
    }

    /// Single-workgroup ordered compaction (`<= 4096` records) must strip every
    /// `instanceCount == 0` / `vertexCount == 0` record, preserve all payload
    /// words, and keep strict original draw order.
    #[test]
    fn warp_compaction_strips_zero_instance_draws_and_preserves_order() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let comp = Compactors::make_for(&warp.device).expect("compactors must compile on WARP");
        const KIND_INDEXED: u32 = 1;
        const STRIDE: u32 = 24; // 20B DrawIndexed + 4B payload
        const RECORDS: u32 = 300; // > 256 -> exercises multi-chunk single-group loop
        let total_bytes = (STRIDE * RECORDS) as usize;

        let (src_buf, src_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (read_args, read_args_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let (read_cnt, read_cnt_ptr, _) = warp.shared_buffer(256);
        let dst_args = warp.default_uav(total_bytes as u64);
        let dst_cnt = warp.default_uav(512);

        let mut expected: Vec<[u32; 6]> = Vec::new();
        // SAFETY: mapped buffers have sufficient capacity.
        unsafe {
            let words = std::slice::from_raw_parts_mut(src_ptr.cast::<u32>(), total_bytes / 4);
            for i in 0..RECORDS {
                let rec = match i % 5 {
                    0 => [36, 0, i, 0, i, 0xDEAD_0000 | i], // instanceCount == 0 -> strip
                    1 => [0, 4, i, 0, i, 0xBEEF_0000 | i],  // indexCount == 0 -> strip
                    2 => [0, 0, i, 0, i, 0x0000_0000],      // both 0 -> strip
                    _ => {
                        let r = [
                            12 + (i % 7),
                            1 + (i % 3),
                            100 + i,
                            (-50i32 + i as i32) as u32,
                            500 + i,
                            0xCAFE_0000 | i,
                        ];
                        expected.push(r);
                        r
                    }
                };
                words[i as usize * 6..(i as usize + 1) * 6].copy_from_slice(&rec);
            }
            (budget_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(read_args_ptr, 0xCC, total_bytes);
            (read_cnt_ptr as *mut u32).write_volatile(0xFFFF_FFFF);
        }

        assert!(record_compact_ordered(
            &comp.ordered,
            &warp.list,
            (&dst_args, D3D12_RESOURCE_STATE_COMMON),
            (&dst_cnt, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            &prepare_compact_sources((&src_buf, 0), None, (KIND_INDEXED, STRIDE, RECORDS)).unwrap(),
            (KIND_INDEXED, STRIDE, RECORDS),
            0,
        ));
        // SAFETY: open command list; copy compacted args & count for verification.
        unsafe {
            warp.list.ResourceBarrier(&[
                transition(
                    &dst_args,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
                transition(
                    &dst_cnt,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
            ]);
            warp.list
                .CopyBufferRegion(&read_args, 0, &dst_args, 0, total_bytes as u64);
            warp.list.CopyBufferRegion(&read_cnt, 0, &dst_cnt, 0, 4);
            warp.list.ResourceBarrier(&[
                transition(
                    &dst_args,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    &dst_cnt,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
            ]);
        }
        warp.submit_and_wait();

        // SAFETY: GPU completed.
        let (out_count, out_words) = unsafe {
            let cnt = (read_cnt_ptr as *const u32).read_volatile();
            let words = std::slice::from_raw_parts(
                read_args_ptr.cast::<u32>().cast_const(),
                total_bytes / 4,
            )
            .to_vec();
            (cnt, words)
        };
        assert_eq!(out_count as usize, expected.len(), "compacted count mismatch");
        for (idx, want) in expected.iter().enumerate() {
            let got = &out_words[idx * 6..(idx + 1) * 6];
            assert_eq!(
                got, want,
                "compacted record {idx} out of order or payload corrupted"
            );
        }
    }

    /// Large-stream 3-pass prefix-sum compaction (`records > COMPACT_ORDERED_MAX`,
    /// 5,000 records) must strip all empty draws, preserve 100% strict original
    /// draw order across 20 workgroups, and trim exact budget boundary cleanly.
    #[test]
    fn warp_compaction_large_stream_preserves_exact_order_and_budget() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let comp = Compactors::make_for(&warp.device).expect("compactors must compile on WARP");
        const KIND_DRAW: u32 = 0;
        const STRIDE: u32 = 16;
        const RECORDS: u32 = 5_000; // > 4096 -> exercises 3-pass exact-order scan
        const BUDGET_CAP: u32 = 1 << 27;
        let total_bytes = u64::from(STRIDE) * u64::from(RECORDS);

        let (src_buf, src_ptr, _) = warp.shared_buffer(total_bytes);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (read_args, read_args_ptr, _) = warp.shared_buffer(total_bytes);
        let (read_cnt, read_cnt_ptr, _) = warp.shared_buffer(256);
        let dst_args = warp.default_uav(total_bytes);
        let dst_cnt = warp.default_uav(512);
        let stage = LargeStage {
            stage_args: (warp.default_uav(total_bytes), total_bytes, D3D12_RESOURCE_STATE_COMMON),
            rec_costs: (
                warp.default_uav(u64::from(RECORDS) * 4),
                u64::from(RECORDS) * 4,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            group_meta: (
                warp.default_uav(u64::from(RECORDS.div_ceil(256)) * 16),
                u64::from(RECORDS.div_ceil(256)) * 16,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        };

        // Populate 5000 draws: ~70% have instanceCount == 0; surviving draws
        // each cost 100_000 vertices -> budget (134_217_728) fits 1342 draws,
        // forcing an exact mid-group boundary trim!
        let mut expected: Vec<[u32; 4]> = Vec::new();
        let mut budget_used = 0u32;
        // SAFETY: mapped buffers have sufficient capacity.
        unsafe {
            let words =
                std::slice::from_raw_parts_mut(src_ptr.cast::<u32>(), total_bytes as usize / 4);
            for i in 0..RECORDS {
                let rec = if i % 10 < 7 {
                    [100_000, 0, i, 0x9000_0000 | i] // instanceCount == 0 -> dropped
                } else {
                    let r = [50_000, 2, i, 0xA000_0000 | i]; // cost = 100_000
                    if BUDGET_CAP - budget_used >= 100_000 {
                        budget_used += 100_000;
                        expected.push(r);
                    } else {
                        budget_used = BUDGET_CAP;
                    }
                    r
                };
                words[i as usize * 4..(i as usize + 1) * 4].copy_from_slice(&rec);
            }
            (budget_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(read_args_ptr, 0, total_bytes as usize);
            (read_cnt_ptr as *mut u32).write_volatile(0xFFFF_FFFF);
        }
        assert!(expected.len() > 1000 && expected.len() < 1500);

        assert!(record_compact_large(
            &comp,
            &warp.list,
            (&dst_args, D3D12_RESOURCE_STATE_COMMON),
            (&dst_cnt, D3D12_RESOURCE_STATE_COMMON),
            &stage,
            budget_gpu,
            &prepare_compact_sources((&src_buf, 0), None, (KIND_DRAW, STRIDE, RECORDS)).unwrap(),
            (KIND_DRAW, STRIDE, RECORDS),
            0,
        ));
        // SAFETY: open command list; copy outputs and reset states.
        unsafe {
            warp.list.ResourceBarrier(&[
                transition(
                    &dst_args,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
                transition(
                    &dst_cnt,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
            ]);
            warp.list
                .CopyBufferRegion(&read_args, 0, &dst_args, 0, total_bytes);
            warp.list.CopyBufferRegion(&read_cnt, 0, &dst_cnt, 0, 4);
            warp.list.ResourceBarrier(&[
                transition(
                    &dst_args,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    &dst_cnt,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    &stage.stage_args.0,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    &stage.rec_costs.0,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    &stage.group_meta.0,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
            ]);
        }
        warp.submit_and_wait();

        // SAFETY: GPU completed.
        let (out_count, spent, out_words) = unsafe {
            let cnt = (read_cnt_ptr as *const u32).read_volatile();
            let spent = (budget_ptr as *const u32).read_volatile();
            let words = std::slice::from_raw_parts(
                read_args_ptr.cast::<u32>().cast_const(),
                total_bytes as usize / 4,
            )
            .to_vec();
            (cnt, spent, words)
        };
        assert_eq!(out_count as usize, expected.len(), "large compacted count mismatch");
        assert_eq!(
            spent,
            (expected.len() as u32) * 100_000,
            "budget must reflect exact accepted work without poisoning remainder"
        );
        for (idx, want) in expected.iter().enumerate() {
            let got = &out_words[idx * 4..(idx + 1) * 4];
            assert_eq!(
                got, want,
                "large stream compacted record {idx} broke strict draw order"
            );
        }
    }

    /// Batched single-record compaction (`CS_BatchCompact`) must write `0/1`
    /// counts per job, deduplicate repeated slots, and skip zero-group dispatches
    /// when executed via `ExecuteIndirect(..., Some(&batch_counts), ...)`.
    #[test]
    fn warp_batch_compact_elides_empty_records_and_deduplicates_jobs() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let comp = Compactors::make_for(&warp.device).expect("compactors must compile on WARP");
        const KIND_DISPATCH: u32 = 2;

        let (src0, src0_ptr, src0_gpu) = warp.shared_buffer(256);
        let (jobs_buf, jobs_ptr, jobs_gpu) = warp.shared_buffer(batch::TABLE);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let (read_cnt, read_cnt_ptr, _) = warp.shared_buffer(256);
        let dst_args = warp.default_uav(u64::from(batch::JOBS * batch::SLOT));
        let dst_counts = warp.default_uav(u64::from(batch::JOBS * batch::COUNT_SLOT));
        let sig = warp.signature(KIND_DISPATCH, 12);

        // 4 records in src0: [live(3,1,1), empty(0,1,1), live(2,1,1), empty(4,0,1)]
        // SAFETY: mapped buffers have sufficient capacity.
        let (p0, p1, p2, p3, p0_dup) = unsafe {
            let w = std::slice::from_raw_parts_mut(src0_ptr.cast::<u32>(), 12);
            w[0..3].copy_from_slice(&[3, 1, 1]); // offset 0 -> live (3 hits)
            w[3..6].copy_from_slice(&[0, 1, 1]); // offset 12 -> empty (0 hits, count=0)
            w[6..9].copy_from_slice(&[2, 1, 1]); // offset 24 -> live (2 hits)
            w[9..12].copy_from_slice(&[4, 0, 1]); // offset 36 -> empty (0 hits, count=0)
            (budget_ptr as *mut u32).write_volatile(0);
            (hits_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(read_cnt_ptr, 0xFF, 64);

            let mut table = batch::Table::new(jobs_ptr, 0, 0, [10, 0, 0, 0, 0, 0, 0, 0]);
            let p0 = table.place(10, 0, KIND_DISPATCH).unwrap();
            let p1 = table.place(10, 12, KIND_DISPATCH).unwrap();
            let p2 = table.place(10, 24, KIND_DISPATCH).unwrap();
            let p3 = table.place(10, 36, KIND_DISPATCH).unwrap();
            let p0_dup = table.place(10, 0, KIND_DISPATCH).unwrap();
            assert_eq!(p0, p0_dup, "duplicate record must reuse slot and count");
            (p0, p1, p2, p3, p0_dup)
        };
        let _ = (&src0, &jobs_buf);

        batch::record(
            &comp.batch,
            &warp.list,
            &dst_args,
            &dst_counts,
            D3D12_RESOURCE_STATE_COMMON,
            budget_gpu,
            [src0_gpu; batch::SOURCES],
            jobs_gpu,
        );
        // SAFETY: open command list; run ExecuteIndirect for every job using `dst_counts`.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            for (arg_off, cnt_off) in [p0, p1, p2, p3, p0_dup] {
                warp.list.ExecuteIndirect(
                    &sig,
                    1,
                    &dst_args,
                    arg_off,
                    Some(&dst_counts),
                    cnt_off,
                );
            }
            warp.list.ResourceBarrier(&[transition(
                &dst_counts,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list.CopyBufferRegion(
                &read_cnt,
                0,
                &dst_counts,
                0,
                u64::from(4 * batch::COUNT_SLOT),
            );
            warp.list.ResourceBarrier(&[
                transition(
                    &dst_args,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    &dst_counts,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
            ]);
        }
        warp.submit_and_wait();

        // SAFETY: GPU completed.
        let (hits, counts) = unsafe {
            let hits = (hits_ptr as *const u32).read_volatile();
            let c = std::slice::from_raw_parts(read_cnt_ptr.cast::<u32>().cast_const(), 8);
            (hits, vec![c[0], c[2], c[4], c[6]])
        };
        assert_eq!(counts, vec![1, 0, 1, 0], "batch counts must elide empty jobs");
        assert_eq!(hits, 3 + 2 + 3, "only live batched jobs (including dup) must execute");
    }

    /// Unfilled `0xFFFF_FFFF` mesh and draw slots must be unconditionally
    /// rejected to zero (`count = 0`, zero budget spent) in both `CS_BatchCompact`
    /// and `COMPACT_ORDERED_SOURCE` so the GPU never launches 65,535 garbage
    /// meshlet groups or 16M-vertex draws.
    #[test]
    fn warp_compactors_reject_unfilled_all_ones_mesh_and_draw_slots() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let comp = Compactors::make_for(&warp.device).expect("compactors must compile on WARP");
        const KIND_DRAW: u32 = 0;
        const KIND_MESH: u32 = 10;

        let (src_buf, src_ptr, src_gpu) = warp.shared_buffer(256);
        let (jobs_buf, jobs_ptr, jobs_gpu) = warp.shared_buffer(batch::TABLE);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (read_cnt, read_cnt_ptr, _) = warp.shared_buffer(256);
        let dst_args = warp.default_uav(u64::from(batch::JOBS * batch::SLOT));
        let dst_counts = warp.default_uav(u64::from(batch::JOBS * batch::COUNT_SLOT));
        let ord_args = warp.default_uav(256);
        let ord_cnt = warp.default_uav(512);

        // SAFETY: mapped buffers have sufficient capacity.
        unsafe {
            let w = std::slice::from_raw_parts_mut(src_ptr.cast::<u32>(), 16);
            w[0..4].copy_from_slice(&[u32::MAX, u32::MAX, 0, 0]); // offset 0: unfilled mesh/draw
            w[4..8].copy_from_slice(&[12, 1, 1, 0]);              // offset 16: valid mesh (12 groups)
            w[8..12].copy_from_slice(&[1 << 23, 1, 0, 0]);        // offset 32: >= MOST_DRAW -> reject
            w[12..16].copy_from_slice(&[64, 2, 0, 0]);            // offset 48: valid draw (128 verts)
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(read_cnt_ptr, 0xAA, 64);

            let mut table = batch::Table::new(jobs_ptr, 0, 0, [7, 0, 0, 0, 0, 0, 0, 0]);
            assert!(table.place(7, 0, KIND_MESH).is_some());
            assert!(table.place(7, 16, KIND_MESH).is_some());
            assert!(table.place(7, 32, KIND_DRAW).is_some());
            assert!(table.place(7, 48, KIND_DRAW).is_some());
        }
        let _ = &jobs_buf;

        batch::record(
            &comp.batch,
            &warp.list,
            &dst_args,
            &dst_counts,
            D3D12_RESOURCE_STATE_COMMON,
            budget_gpu,
            [src_gpu; batch::SOURCES],
            jobs_gpu,
        );
        assert!(record_compact_ordered(
            &comp.ordered,
            &warp.list,
            (&ord_args, D3D12_RESOURCE_STATE_COMMON),
            (&ord_cnt, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            &prepare_compact_sources((&src_buf, 0), None, (KIND_MESH, 16, 2)).unwrap(),
            (KIND_MESH, 16, 2),
            0,
        ));
        // SAFETY: open command list; copy counts back for verification.
        unsafe {
            warp.list.ResourceBarrier(&[
                transition(
                    &dst_counts,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
                transition(
                    &ord_cnt,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
            ]);
            let batch_cnt_bytes = u64::from(4 * batch::COUNT_SLOT);
            warp.list.CopyBufferRegion(&read_cnt, 0, &dst_counts, 0, batch_cnt_bytes);
            warp.list.CopyBufferRegion(&read_cnt, batch_cnt_bytes, &ord_cnt, 0, 4);
            warp.list.ResourceBarrier(&[
                transition(
                    &dst_args,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    &dst_counts,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    &ord_args,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    &ord_cnt,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
            ]);
        }
        warp.submit_and_wait();

        // SAFETY: GPU completed.
        let (batch_counts, ordered_count, spent, largest_mesh) = unsafe {
            let r = std::slice::from_raw_parts(read_cnt_ptr.cast::<u32>().cast_const(), 9);
            let b = std::slice::from_raw_parts(budget_ptr.cast::<u32>().cast_const(), 3);
            ([r[0], r[2], r[4], r[6]], r[8], b[0], b[1])
        };
        assert_eq!(batch_counts, [0, 1, 0, 1], "batch must reject 0xFFFF_FFFF mesh & >=MOST_DRAW");
        assert_eq!(ordered_count, 1, "ordered compactor must strip 0xFFFF_FFFF mesh slot");
        assert_eq!(spent, (12 * 128) + 128 + (12 * 128), "rejected slots must spend zero budget");
        assert_eq!(largest_mesh, 12, "rejected 0xFFFF_FFFF mesh slot must not poison mesh telemetry");
    }

    #[test]
    fn warp_1d_mesh_dispatch_promotes_zero_yz_to_one() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let comp = Compactors::make_for(&warp.device).expect("compactors must compile on WARP");
        const KIND_MESH: u32 = 10;
        const STRIDE: u32 = 32;

        let (src_buf, src_ptr, src_gpu) = warp.shared_buffer(256);
        let (jobs_buf, jobs_ptr, jobs_gpu) = warp.shared_buffer(batch::TABLE);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (read_buf, read_ptr, _) = warp.shared_buffer(512);
        let batch_args = warp.default_uav(u64::from(batch::JOBS * batch::SLOT));
        let batch_cnt = warp.default_uav(u64::from(batch::JOBS * batch::COUNT_SLOT));
        let ord_args = warp.default_uav(256);
        let ord_cnt = warp.default_uav(512);
        let clamp_args = warp.default_uav(256);

        // SAFETY: mapped buffers have sufficient capacity.
        unsafe {
            let w = std::slice::from_raw_parts_mut(src_ptr.cast::<u32>(), 24);
            w.fill(0);
            w[0..4].copy_from_slice(&[7, 0, 0, 0]);
            w[8..12].copy_from_slice(&[0, 0, 0, 0]);
            w[16..20].copy_from_slice(&[u32::MAX, 0, 0, 0]);
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(read_ptr, 0xCC, 512);

            let mut table = batch::Table::new(jobs_ptr, 0, 0, [7, 0, 0, 0, 0, 0, 0, 0]);
            assert!(table.place(7, 0, KIND_MESH).is_some());
            assert!(table.place(7, 32, KIND_MESH).is_some());
            assert!(table.place(7, 64, KIND_MESH).is_some());
        }
        let _ = &jobs_buf;

        batch::record(
            &comp.batch,
            &warp.list,
            &batch_args,
            &batch_cnt,
            D3D12_RESOURCE_STATE_COMMON,
            budget_gpu,
            [src_gpu; batch::SOURCES],
            jobs_gpu,
        );
        assert!(record_compact_ordered(
            &comp.ordered,
            &warp.list,
            (&ord_args, D3D12_RESOURCE_STATE_COMMON),
            (&ord_cnt, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            &prepare_compact_sources((&src_buf, 0), None, (KIND_MESH, STRIDE, 3)).unwrap(),
            (KIND_MESH, STRIDE, 3),
            0,
        ));
        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            &clamp_args,
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_MESH, STRIDE, 3),
            0,
        ));
        done_on(&warp.list, &clamp_args);
        // SAFETY: open command list; copy results to readback buffer.
        unsafe {
            warp.list.ResourceBarrier(&[
                transition(&batch_args, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&batch_cnt, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&ord_args, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&ord_cnt, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&clamp_args, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            warp.list.CopyBufferRegion(&read_buf, 0, &batch_args, 0, 96);
            warp.list.CopyBufferRegion(&read_buf, 96, &batch_cnt, 0, 24);
            warp.list.CopyBufferRegion(&read_buf, 128, &ord_args, 0, 32);
            warp.list.CopyBufferRegion(&read_buf, 160, &ord_cnt, 0, 4);
            warp.list.CopyBufferRegion(&read_buf, 192, &clamp_args, 0, 96);
        }
        warp.submit_and_wait();

        // SAFETY: GPU completed.
        let r = unsafe { std::slice::from_raw_parts(read_ptr.cast::<u32>().cast_const(), 128) };
        assert_eq!(&r[0..3], &[7, 1, 1], "batch must promote (7,0,0) -> (7,1,1)");
        assert_eq!(&r[8..11], &[0, 0, 0], "batch must keep (0,0,0) empty");
        assert_eq!(&r[16..19], &[0, 0, 0], "batch must reject (u32::MAX,0,0)");
        assert_eq!([r[24], r[26], r[28]], [1, 0, 0], "batch counts for (7,0,0), (0,0,0), (MAX,0,0)");
        assert_eq!(&r[32..35], &[7, 1, 1], "ordered must promote (7,0,0) -> (7,1,1)");
        assert_eq!(r[40], 1, "ordered count must keep (7,0,0)");
        assert_eq!(&r[48..51], &[7, 1, 1], "clamp must promote (7,0,0) -> (7,1,1)");
        assert_eq!(&r[56..59], &[0, 0, 0], "clamp must keep (0,0,0) empty");
        assert_eq!(&r[64..67], &[0, 0, 0], "clamp must reject (u32::MAX,0,0)");
    }

    /// `bound_split_compact` (`IN_PARTS`) must emit per-part `0/1` counts so the
    /// second ExecuteIndirect is skipped when `groups.x <= 65535` and runs when `> 65535`.
    #[test]
    fn warp_split_compact_skips_empty_second_part() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let comp = Compactors::make_for(&warp.device).expect("compactors must compile on WARP");
        let (src_buf, src_ptr, _) = warp.shared_buffer(256);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let (read_cnt, read_cnt_ptr, _) = warp.shared_buffer(256);
        let dst_args = warp.default_uav(u64::from(SPLIT) * PART_BYTES);
        let dst_cnt = warp.default_uav(512);
        let sig = warp.signature(2, PART_BYTES as u32);

        for (ask_x, want_counts) in [(500u32, [1u32, 0u32]), (70_000u32, [1u32, 1u32])] {
            // SAFETY: mapped buffers.
            unsafe {
                let w = std::slice::from_raw_parts_mut(src_ptr.cast::<u32>(), 3);
                w.copy_from_slice(&[ask_x, 1, 1]);
                (budget_ptr as *mut u32).write_volatile(0);
                (hits_ptr as *mut u32).write_volatile(0);
            }
            assert!(record_compact_ordered(
                &comp.ordered,
                &warp.list,
                (&dst_args, D3D12_RESOURCE_STATE_COMMON),
                (&dst_cnt, D3D12_RESOURCE_STATE_COMMON),
                budget_gpu,
                &prepare_compact_sources((&src_buf, 0), None, (2, 12, 1)).unwrap(),
                (2, 12, 1),
                IN_PARTS,
            ));
            // SAFETY: open command list.
            unsafe {
                warp.list.SetComputeRootSignature(&warp.worker.root);
                warp.list.SetPipelineState(&warp.worker.pso);
                warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                for part in 0..SPLIT {
                    warp.list.ExecuteIndirect(
                        &sig,
                        1,
                        &dst_args,
                        u64::from(part) * PART_BYTES,
                        Some(&dst_cnt),
                        u64::from(part) * 4,
                    );
                }
                warp.list.ResourceBarrier(&[transition(
                    &dst_cnt,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                warp.list.CopyBufferRegion(&read_cnt, 0, &dst_cnt, 0, 8);
                warp.list.ResourceBarrier(&[
                    transition(
                        &dst_args,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COMMON,
                    ),
                    transition(
                        &dst_cnt,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    ),
                ]);
            }
            warp.submit_and_wait();
            // SAFETY: GPU completed.
            let (hits, got_counts) = unsafe {
                let hits = (hits_ptr as *const u32).read_volatile();
                let c0 = (read_cnt_ptr as *const u32).read_volatile();
                let c1 = (read_cnt_ptr as *const u32).add(1).read_volatile();
                (hits, [c0, c1])
            };
            assert_eq!(got_counts, want_counts, "per-part counts for ask_x={ask_x}");
            assert_eq!(hits, ask_x, "total worker invocations for ask_x={ask_x}");
        }
    }

    /// `batch::KIND_SPLIT_DISPATCH` must split each batched dispatch record into
    /// two parts (`[min(x, 65535), y, z]` + `[min(x.saturating_sub(65535), 65535), y, z]`)
    /// with per-part `0/1` counts at `count_off + 0` and `count_off + 4`, clamping
    /// `x > 131_070` cleanly and eliding empty parts/jobs.
    #[test]
    fn warp_batch_split_compact_handles_small_large_and_empty_dispatches() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let comp = Compactors::make_for(&warp.device).expect("compactors must compile on WARP");

        let (src0, src0_ptr, src0_gpu) = warp.shared_buffer(256);
        let (jobs_buf, jobs_ptr, jobs_gpu) = warp.shared_buffer(batch::TABLE);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let (read_args, read_args_ptr, _) = warp.shared_buffer(256);
        let (read_cnt, read_cnt_ptr, _) = warp.shared_buffer(256);
        let dst_args = warp.default_uav(u64::from(batch::JOBS * batch::SLOT));
        let dst_counts = warp.default_uav(u64::from(batch::JOBS * batch::COUNT_SLOT));
        let sig = warp.signature(2, PART_BYTES as u32);

        // 6 split-dispatch records (matching `COMPACT_ORDERED_SOURCE` `IN_PARTS`):
        //  0: (500, 1, 1)     -> part0=(500,1,1) cnt=1, part1=(0,1,1) cnt=0
        //  1: (70_000, 1, 1)  -> part0=(65535,1,1) cnt=1, part1=(4465,1,1) cnt=1
        //  2: (0, 1, 1)       -> empty: cnt=[0, 0]
        //  3: (65_535, 1, 1)  -> exact 1-part boundary: part0=(65535,1,1) cnt=1, part1 cnt=0
        //  4: (131_070, 1, 1) -> exact 2-part max: part0=(65535,1,1), part1=(65535,1,1), cnt=[1,1]
        //  5: (200_000, 1, 1) -> > 2*65535 clamped to 1 part (65535,1,1), cnt=[1,0]
        // SAFETY: mapped buffers have sufficient capacity.
        let (p0, p1, p2, p3, _p4, _p5) = unsafe {
            let w = std::slice::from_raw_parts_mut(src0_ptr.cast::<u32>(), 18);
            w[0..3].copy_from_slice(&[500, 1, 1]);
            w[3..6].copy_from_slice(&[70_000, 1, 1]);
            w[6..9].copy_from_slice(&[0, 1, 1]);
            w[9..12].copy_from_slice(&[65_535, 1, 1]);
            w[12..15].copy_from_slice(&[131_070, 1, 1]);
            w[15..18].copy_from_slice(&[200_000, 1, 1]);
            (budget_ptr as *mut u32).write_volatile(0);
            (hits_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(read_args_ptr, 0xEE, 256);
            std::ptr::write_bytes(read_cnt_ptr, 0xFF, 256);

            let mut table = batch::Table::new(jobs_ptr, 0, 0, [11, 0, 0, 0, 0, 0, 0, 0]);
            let p0 = table.place(11, 0, batch::KIND_SPLIT_DISPATCH).unwrap();
            let p1 = table.place(11, 12, batch::KIND_SPLIT_DISPATCH).unwrap();
            let p2 = table.place(11, 24, batch::KIND_SPLIT_DISPATCH).unwrap();
            let p3 = table.place(11, 36, batch::KIND_SPLIT_DISPATCH).unwrap();
            let p4 = table.place(11, 48, batch::KIND_SPLIT_DISPATCH).unwrap();
            let p5 = table.place(11, 60, batch::KIND_SPLIT_DISPATCH).unwrap();
            (p0, p1, p2, p3, p4, p5)
        };
        let _ = (&src0, &jobs_buf);

        batch::record(
            &comp.batch,
            &warp.list,
            &dst_args,
            &dst_counts,
            D3D12_RESOURCE_STATE_COMMON,
            budget_gpu,
            [src0_gpu; batch::SOURCES],
            jobs_gpu,
        );
        // SAFETY: open command list; execute first 4 jobs (both parts each) and read back all 6.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            for (arg_off, cnt_off) in [p0, p1, p2, p3] {
                for part in 0..SPLIT {
                    warp.list.ExecuteIndirect(
                        &sig,
                        1,
                        &dst_args,
                        arg_off + u64::from(part) * PART_BYTES,
                        Some(&dst_counts),
                        cnt_off + u64::from(part) * 4,
                    );
                }
            }
            warp.list.ResourceBarrier(&[
                transition(
                    &dst_args,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
                transition(
                    &dst_counts,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
            ]);
            warp.list.CopyBufferRegion(&read_args, 0, &dst_args, 0, u64::from(6 * batch::SLOT));
            warp.list.CopyBufferRegion(
                &read_cnt,
                0,
                &dst_counts,
                0,
                u64::from(6 * batch::COUNT_SLOT),
            );
            warp.list.ResourceBarrier(&[
                transition(
                    &dst_args,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                transition(
                    &dst_counts,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
            ]);
        }
        warp.submit_and_wait();

        // SAFETY: GPU completed.
        let (hits, counts, args) = unsafe {
            let hits = (hits_ptr as *const u32).read_volatile();
            let c = std::slice::from_raw_parts(read_cnt_ptr.cast::<u32>().cast_const(), 12).to_vec();
            let a = std::slice::from_raw_parts(read_args_ptr.cast::<u32>().cast_const(), 48).to_vec();
            (hits, c, a)
        };
        assert_eq!(
            counts,
            vec![1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0],
            "split batch per-part counts must match [500, 70k, 0, 65535, 131070, 200k]"
        );
        // Slot 1 (70_000): part0=(65535,1,1), part1=(4465,1,1).
        assert_eq!(&args[8..14], &[65_535, 1, 1, 4_465, 1, 1]);
        // Slot 4 (131_070): exact 2-part max.
        assert_eq!(&args[32..38], &[65_535, 1, 1, 65_535, 1, 1]);
        // Slot 5 (200_000 > 2*65535): clamped to 1 part matching COMPACT_ORDERED_SOURCE.
        assert_eq!(&args[40..46], &[65_535, 1, 1, 0, 1, 1]);
        assert_eq!(
            hits,
            500 + 70_000 + 65_535,
            "batched split ExecuteIndirect must execute exact live group count"
        );
    }

    /// Exercises `HostList` + `CompactionScratch` (`bound_compact`, `open_batch`,
    /// `close`, `execute`, `reset`) end-to-end on the real host device.
    #[test]
    fn host_list_compaction_scratch_reuses_and_transitions_cleanly() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let Some((src_buf, src_ptr)) = host.shared_buffer(128 << 10) else {
            return;
        };
        // SAFETY: mapped host buffer.
        unsafe {
            let words = std::slice::from_raw_parts_mut(src_ptr.cast::<u32>(), 64);
            for i in 0..16 {
                words[i * 4..i * 4 + 4].copy_from_slice(&[3, u32::from(i % 2 == 0), 0, i as u32]);
            }
        }
        let c1 = bound_compact(&list, (&src_buf, 0), None, (0, 16, 16)).unwrap();
        assert!(c1.managed);
        assert!(c1.count.is_some());
        let c2 = bound_compact(&list, (&src_buf, 0), None, (0, 16, 32)).unwrap();
        assert_eq!(c1.args.as_raw(), c2.args.as_raw(), "compaction args must reuse");

        let (mut table, b_args, b_cnt) = open_batch(&list, (1, &src_buf), &[]).unwrap();
        assert!(table.place(1, 0, 0).is_some());
        let _ = (b_args, b_cnt);

        list.close();
        host.execute(&[&list]);
        list.reset();

        let c3 = bound_compact(&list, (&src_buf, 0), None, (0, 16, 16)).unwrap();
        assert_eq!(c1.args.as_raw(), c3.args.as_raw(), "compaction args persist across reset");
        list.close();
        host.execute(&[&list]);
        list.reset();
    }

    #[test]
    fn tree_fix_raises_budget_shift_only_when_enabled_across_all_shaders() {
        use std::ffi::OsStr;
        assert_eq!(budget_shift_for(None), 27);
        assert_eq!(budget_shift_for(Some(OsStr::new("0"))), 27);
        assert_eq!(budget_shift_for(Some(OsStr::new(""))), 27);
        assert_eq!(budget_shift_for(Some(OsStr::new("1"))), 30);
        for source in [
            COMPACT_ORDERED_SOURCE,
            LARGE_STAGE_SOURCE,
            LARGE_SCAN_SOURCE,
            SOURCE,
            batch::SOURCE,
        ] {
            for line in [
                "#ifndef BUDGET_SHIFT",
                "#define BUDGET_SHIFT 27",
                "static const uint BUDGET = 1u << BUDGET_SHIFT;",
            ] {
                assert!(source.contains(line), "missing `{line}` in indirect shader");
            }
        }
        // Full 2^30 budget plus largest single record (2^26) stays below 2^32.
        assert!((1u64 << budget_shift_for(Some(OsStr::new("1")))) + (1 << 26) < (1u64 << 32));
    }

    #[test]
    fn compaction_scratch_growth_and_trim_bounds_are_aligned_and_capped() {
        assert_eq!(next_scratch_alloc(0, 128, 64 << 10), 64 << 10);
        assert_eq!(next_scratch_alloc(64 << 10, 80 << 10, 64 << 10), 128 << 10);
        assert_eq!(next_scratch_alloc(128 << 10, 300 << 10, 64 << 10), 320 << 10);
        assert_eq!(MAX_KEPT_SCRATCH_BYTES, 4 << 20);
        assert_eq!(MAX_KEPT_BATCH_CHUNKS, 2);
        // Empty scratch reset is an idempotent no-op.
        let mut s = CompactionScratch::default();
        s.reset();
        assert_eq!(s.batch_used, 0);
        assert!(s.args.is_none());
    }

    #[test]
    fn uav_buffer_pool_reuses_exact_size_and_supports_8_sources() {
        assert_eq!(batch::SOURCES, 8);
        assert_eq!(batch::job(7, 2, 1) & 0xF, 7);
        assert_eq!((batch::job(7, 2, 1) >> 4) & 0xF, 2);
        let Some(host) = host() else {
            return;
        };
        let b1 = host.uav_buffer(64 << 10).expect("uav 64 KiB");
        let raw1 = b1.as_raw();
        let mut pool = UavBufferPool::default();
        assert!(pool.give(b1, 64 << 10));
        assert_eq!(pool.total_bytes, 64 << 10);
        assert!(pool.take(128 << 10).is_none());
        let popped = pool.take(64 << 10).expect("reuse 64 KiB");
        assert_eq!(popped.as_raw(), raw1);
        assert_eq!(pool.total_bytes, 0);
        // Oversized buffer above `MAX_KEPT_SCRATCH_BYTES` is rejected cleanly.
        assert!(!pool.give(popped, MAX_KEPT_SCRATCH_BYTES + 512));
    }
}
