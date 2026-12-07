//! Lightweight lock-free frame profiler (`VICTORY_FRAME_PROF`) + sampled/continuous
//! D3D12 GPU timestamp Top-10 tracker (`VICTORY_GPU_PROF=auto|1|0`).
//!
//! Logs a multi-line structured `[FRAME PROFILE ...]` block every `N` frames
//! (`VICTORY_FRAME_PROF_EVERY`, default `60`) OR immediately on a frame spike
//! `>= VICTORY_FRAME_SPIKE_MS` (default `150` ms).
//!
//! Uses monotonic `AtomicU64` accumulators exclusively so it never swaps or
//! resets `Meter`'s existing 1-second / 5-second telemetry.

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[repr(usize)]
#[derive(Clone, Copy)]
pub(crate) enum Metric {
    CpuPrepUs = 0,
    WatchUs,
    WatchCalls,
    WatchFailed,
    WatchReused,
    WatchViewSkipped,
    CpuCopyUs,
    CpuCopyBytes,
    CpuTexUs,
    CpuTexBytes,
    SyncHeapsUs,
    SyncPages,
    SyncReadBytes,
    HeapBufUs,
    HeapBufLooked,
    DrawEncodeUs,
    TexUploadUs,
    TexRefused,
    CompactUs,
    CompactCalls,
    CopyBackUs,
    CopyBackBytes,
    GpuWaitUs,
    PresentWaitUs,
    CardIdleUs,
    CardStoodUs,
    SettleCount,
    SettleStaleUs,
    SettleSyncUs,
    DroppedDraws,
    IndirectCalls,
    PsoWaitUs,
    PsoBuildUs,
    ReaperResetUs,
    ReaperDropUs,
    PrepStaleUs,
    PrepDeferredUs,
    PrepPreludeUs,
    PrepTiledUs,
    PrepSnapUs,
    PrepCardBeforeUs,
    PreludeCreated,
    WorkerCardStepsUs,
    WorkerPreSubmitUs,
    WorkerSweepUs,
    WorkerExecListsUs,
    WorkerPostSubmitUs,
    StreamPass,
    StreamBusy,
    StreamDeferred,
    StreamSettled,
    StreamSelected,
    StreamVisited,
    StreamProbeSkip,
    StreamTimeCap,
    StreamByteCap,
    StreamOversize,
    StreamNoRoom,
    StreamAdmission,
    StreamStageBlock,
    StreamUnmapped,
    StreamPartialWait,
    StreamTiledWait,
    StreamScanUs,
    StreamLockUs,
    StreamSortUs,
    StreamSetupUs,
    StreamServeUs,
    StreamMappedUs,
    ShadowRefresh,
    ShadowZero,
    ShadowRefreshUs,
    ShadowZeroUs,
    ShadowRequested,
    ShadowCopied,
    SubmitLockUs,
    FrontReadonlySkipped,
    SubmitFrontUs,
    SubmitListsUs,
    SubmitFlushUs,
    ViewReadNs,
    ViewWriteNs,
    ViewReadSamples,
    ViewWriteSamples,

    Count,
}

pub(crate) fn stream_diag() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_STREAM_DIAG").as_deref() == Ok("1"))
}

const N: usize = Metric::Count as usize;
static ACC: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

static SUBMITTED_LISTS: AtomicU64 = AtomicU64::new(0);
static LAST_SINGLE_SUBMIT: AtomicBool = AtomicBool::new(false);
static LIST_VIEWS_PEAK: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn add(m: Metric, v: u64) {
    if v != 0 {
        ACC[m as usize].fetch_add(v, Relaxed);
    }
}

#[inline]
pub(crate) fn sub(m: Metric, v: u64) {
    if v != 0 {
        ACC[m as usize].fetch_sub(v, Relaxed);
    }
}

#[inline]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn get(m: Metric) -> u64 {
    ACC[m as usize].load(Relaxed)
}

#[inline]
pub(crate) fn note_lists_submitted(lists: u64, single_submit: bool) {
    if lists != 0 {
        SUBMITTED_LISTS.fetch_add(lists, Relaxed);
    }
    LAST_SINGLE_SUBMIT.store(single_submit, Relaxed);
}

#[inline]
pub(crate) fn note_list_views_used(used: u64) {
    LIST_VIEWS_PEAK.fetch_max(used, Relaxed);
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRAME_PROF").is_none_or(|v| v != "0"))
}

fn every_frames() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_FRAME_PROF_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(60)
    })
}

fn spike_threshold_ms() -> f64 {
    static SPIKE: OnceLock<f64> = OnceLock::new();
    *SPIKE.get_or_init(|| {
        std::env::var("VICTORY_FRAME_SPIKE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(150) as f64
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuProfMode {
    Off,
    Sample(u64),
    EveryFrame,
}

pub(crate) fn parse_gpu_prof_mode(raw: Option<&str>, every: u64) -> GpuProfMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false") => GpuProfMode::Off,
        Some("1" | "all" | "true") => GpuProfMode::EveryFrame,
        Some("auto") | None => GpuProfMode::Sample(every.max(1)),
        Some(other) => match other.parse::<u64>() {
            Ok(n) if n > 1 => GpuProfMode::Sample(n),
            Ok(1) => GpuProfMode::EveryFrame,
            _ => GpuProfMode::Sample(every.max(1)),
        },
    }
}

pub(crate) fn gpu_prof_mode() -> GpuProfMode {
    static MODE: OnceLock<GpuProfMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        parse_gpu_prof_mode(
            std::env::var("VICTORY_GPU_PROF").ok().as_deref(),
            every_frames(),
        )
    })
}

/// Returns true on frames where lightweight per-command D3D12 `TIMESTAMP` queries
/// should be emitted. Under default `Sample(60)`, records on frame `(k * 60 - 1)`
/// so even `VICTORY_LATE_WAIT=1` async lists finish and harvest before the `60F`
/// profile prints on frame `k * 60`.
#[inline]
pub(crate) fn gpu_sample_active_for_frame(frame: u64) -> bool {
    if !enabled() {
        return false;
    }
    match gpu_prof_mode() {
        GpuProfMode::Off => false,
        GpuProfMode::EveryFrame => true,
        GpuProfMode::Sample(n) => n <= 1 || frame.saturating_add(1).is_multiple_of(n),
    }
}

#[inline]
pub(crate) fn gpu_sample_active() -> bool {
    gpu_sample_active_for_frame(crate::frame::current())
}

/// Compact `Copy` key identifying a shader/pipeline or host pass for GPU timestamp aggregation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GpuOpKey {
    Compute(u64),
    Graphics(u64, u64),
    Mesh(u64, u64),
    HostIndirectCompact,
    #[cfg(feature = "xess")]
    HostXessSr,
    #[cfg(feature = "xess")]
    HostXessSanitize,
}

impl GpuOpKey {
    pub(crate) fn format_label(self) -> String {
        match self {
            GpuOpKey::Compute(h) => format!("[cs {h:016x}]"),
            GpuOpKey::Graphics(vs, ps) => match (vs, ps) {
                (0, 0) => "[gfx unknown]".to_owned(),
                (vs, 0) => format!("[vs {:08x}..]", vs >> 32),
                (0, ps) => format!("[ps {:08x}..]", ps >> 32),
                (vs, ps) => format!("[vs {:06x}.. / ps {:06x}..]", vs >> 40, ps >> 40),
            },
            GpuOpKey::Mesh(ms, ps) => match ps {
                0 => format!("[ms {:08x}..]", ms >> 32),
                ps => format!("[ms {:06x}.. / ps {:06x}..]", ms >> 40, ps >> 40),
            },
            GpuOpKey::HostIndirectCompact => "[host: indirect_compact]".to_owned(),
            #[cfg(feature = "xess")]
            GpuOpKey::HostXessSr => "[host: xess_sr]".to_owned(),
            #[cfg(feature = "xess")]
            GpuOpKey::HostXessSanitize => "[host: xess_sanitize]".to_owned(),
        }
    }
}

#[derive(Default)]
struct GpuWindow {
    totals: HashMap<GpuOpKey, (u64, u64)>,
    sample_frames: Vec<u64>,
}

static GPU_WINDOW: Mutex<Option<GpuWindow>> = Mutex::new(None);

pub(crate) fn record_gpu_events(sample_frame: u64, events: &[(GpuOpKey, u64)]) {
    if events.is_empty() {
        return;
    }
    let mut guard = GPU_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let win = guard.get_or_insert_with(GpuWindow::default);
    if !win.sample_frames.contains(&sample_frame) {
        win.sample_frames.push(sample_frame);
    }
    for &(key, ns) in events {
        let entry = win.totals.entry(key).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(ns);
        entry.1 = entry.1.saturating_add(1);
    }
}

fn take_gpu_window() -> GpuWindow {
    let mut guard = GPU_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    guard.take().unwrap_or_default()
}

#[derive(Clone, Copy)]
struct Snapshot {
    acc: [u64; N],
    drawn: u64,
    dispatched: u64,
    submitted_lists: u64,
    heap_skipped: u64,
    heap_verify_diff: u64,
    memo_queries: u64,
    memo_hits: u64,
    copy_batches: u64,
    pso_made: u64,
    pso_loaded: u64,
    tex_uploaded: u64,
    tex_upload_bytes: u64,
    evict_slots: u64,
    evict_bytes: u64,
}

#[cfg(test)]
impl Default for Snapshot {
    fn default() -> Self {
        Self {
            acc: [0; N],
            drawn: 0,
            dispatched: 0,
            submitted_lists: 0,
            heap_skipped: 0,
            heap_verify_diff: 0,
            memo_queries: 0,
            memo_hits: 0,
            copy_batches: 0,
            pso_made: 0,
            pso_loaded: 0,
            tex_uploaded: 0,
            tex_upload_bytes: 0,
            evict_slots: 0,
            evict_bytes: 0,
        }
    }
}

impl Snapshot {
    fn take() -> Self {
        let mut acc = [0u64; N];
        for (dst, src) in acc.iter_mut().zip(ACC.iter()) {
            *dst = src.load(Relaxed);
        }
        let [pso_loaded, pso_made, _] = crate::pipeline::library_counts();
        Self {
            acc,
            drawn: crate::draw::drawn(),
            dispatched: crate::draw::dispatched(),
            submitted_lists: SUBMITTED_LISTS.load(Relaxed),
            heap_skipped: crate::draw::HEAP_SKIPPED[0].load(Relaxed),
            heap_verify_diff: crate::draw::HEAP_SKIPPED[1].load(Relaxed),
            memo_queries: crate::draw::TABLE_MEMO_STATS[0].load(Relaxed),
            memo_hits: crate::draw::TABLE_MEMO_STATS[1].load(Relaxed),
            copy_batches: crate::descriptor::host::LIST_FLUSHES.load(Relaxed),
            pso_made,
            pso_loaded,
            tex_uploaded: crate::draw::HEAP_TEXTURES.load(Relaxed),
            tex_upload_bytes: crate::draw::HEAP_TEXTURE_BYTES.load(Relaxed),
            evict_slots: crate::descriptor::host::EVICTED_BINDLESS[0].load(Relaxed),
            evict_bytes: crate::descriptor::host::EVICTED_BINDLESS[1].load(Relaxed),
        }
    }

    fn delta(self, prev: Self) -> Self {
        let mut acc = [0u64; N];
        for i in 0..N {
            acc[i] = self.acc[i].saturating_sub(prev.acc[i]);
        }
        Self {
            acc,
            drawn: self.drawn.saturating_sub(prev.drawn),
            dispatched: self.dispatched.saturating_sub(prev.dispatched),
            submitted_lists: self.submitted_lists.saturating_sub(prev.submitted_lists),
            heap_skipped: self.heap_skipped.saturating_sub(prev.heap_skipped),
            heap_verify_diff: self.heap_verify_diff.saturating_sub(prev.heap_verify_diff),
            memo_queries: self.memo_queries.saturating_sub(prev.memo_queries),
            memo_hits: self.memo_hits.saturating_sub(prev.memo_hits),
            copy_batches: self.copy_batches.saturating_sub(prev.copy_batches),
            pso_made: self.pso_made.saturating_sub(prev.pso_made),
            pso_loaded: self.pso_loaded.saturating_sub(prev.pso_loaded),
            tex_uploaded: self.tex_uploaded.saturating_sub(prev.tex_uploaded),
            tex_upload_bytes: self.tex_upload_bytes.saturating_sub(prev.tex_upload_bytes),
            evict_slots: self.evict_slots.saturating_sub(prev.evict_slots),
            evict_bytes: self.evict_bytes.saturating_sub(prev.evict_bytes),
        }
    }
}

pub(crate) struct FrameProfiler {
    total_frames: u64,
    last_frame_at: Instant,
    prev_frame: Snapshot,
    window_start: Instant,
    window_frames: u64,
    window_max_ms: f64,
    prev_window: Snapshot,
}

impl FrameProfiler {
    pub(crate) fn new() -> Self {
        let now = Instant::now();
        let snap = Snapshot::take();
        Self {
            total_frames: 0,
            last_frame_at: now,
            prev_frame: snap,
            window_start: now,
            window_frames: 0,
            window_max_ms: 0.0,
            prev_window: snap,
        }
    }

    pub(crate) fn on_frame(&mut self) {
        if !enabled() {
            return;
        }
        let now = Instant::now();
        let frame_ms = now.duration_since(self.last_frame_at).as_secs_f64() * 1000.0;
        self.last_frame_at = now;
        self.total_frames += 1;
        self.window_frames += 1;
        if frame_ms > self.window_max_ms {
            self.window_max_ms = frame_ms;
        }

        let snap = Snapshot::take();
        let frame_delta = snap.delta(self.prev_frame);
        self.prev_frame = snap;

        let spike = self.total_frames > 1 && frame_ms >= spike_threshold_ms();
        let periodic = self.window_frames >= every_frames();

        if spike {
            let gpu_win = if matches!(gpu_prof_mode(), GpuProfMode::EveryFrame) && !periodic {
                Some(take_gpu_window())
            } else {
                None
            };
            emit_report("SPIKE", self.total_frames, frame_ms, frame_ms, 1.0, &frame_delta, gpu_win);
        }
        if periodic {
            let win_ms = now.duration_since(self.window_start).as_secs_f64() * 1000.0;
            let count = self.window_frames as f64;
            let win_delta = snap.delta(self.prev_window);
            let gpu_win = Some(take_gpu_window());
            emit_report(
                "60F",
                self.total_frames,
                win_ms / count,
                self.window_max_ms,
                count,
                &win_delta,
                gpu_win,
            );
            self.prev_window = snap;
            self.window_start = now;
            self.window_frames = 0;
            self.window_max_ms = 0.0;
        }
    }
}

fn emit_report(
    kind: &'static str,
    frame: u64,
    avg_ms: f64,
    max_ms: f64,
    frames: f64,
    d: &Snapshot,
    gpu_win: Option<GpuWindow>,
) {
    let us_ms = |m: Metric| d.acc[m as usize] as f64 / 1000.0 / frames;
    let mb = |m: Metric| d.acc[m as usize] as f64 / (1024.0 * 1024.0) / frames;
    let cnt = |m: Metric| d.acc[m as usize] as f64 / frames;

    let fps = if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 };
    let idle_ms = us_ms(Metric::CardIdleUs);
    let busy_pct = if avg_ms > 0.0 {
        (100.0 * (1.0 - idle_ms / avg_ms)).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let gpu_est_ms = (avg_ms - idle_ms).max(0.0);

    let cpu_prep_ms = us_ms(Metric::CpuPrepUs);
    let present_ms = us_ms(Metric::PresentWaitUs);
    let fence_wait_ms = us_ms(Metric::GpuWaitUs);
    let wait_total_ms = present_ms + fence_wait_ms;

    let sync_ms = us_ms(Metric::SyncHeapsUs);
    let sync_pages = cnt(Metric::SyncPages);
    let sync_read_mb = mb(Metric::SyncReadBytes);

    let heap_buf_ms = us_ms(Metric::HeapBufUs);
    let hb_looked = d.acc[Metric::HeapBufLooked as usize];
    let skipped_pct = if hb_looked > 0 {
        (d.heap_skipped as f64 * 100.0 / hb_looked as f64).min(100.0)
    } else {
        0.0
    };

    let draw_encode_ms = us_ms(Metric::DrawEncodeUs);
    let memo_pct = if d.memo_queries > 0 {
        d.memo_hits as f64 * 100.0 / d.memo_queries as f64
    } else {
        0.0
    };
    let list_views_used = if kind == "60F" {
        LIST_VIEWS_PEAK.swap(0, Relaxed)
    } else {
        LIST_VIEWS_PEAK.load(Relaxed)
    };
    let list_views_cap = crate::descriptor::host::LIST_VIEWS_SLOTS;
    let copy_batches = d.copy_batches as f64 / frames;

    let copy_ms = us_ms(Metric::CpuCopyUs);
    let copy_mb = mb(Metric::CpuCopyBytes);
    let back_ms = us_ms(Metric::CopyBackUs);
    let back_mb = mb(Metric::CopyBackBytes);

    let compact_ms = us_ms(Metric::CompactUs);
    let compacted = cnt(Metric::CompactCalls);
    let compact_paths = crate::indirect::take_compact_profile();
    let (batch_hit, batch_open, batch_closed) = crate::draw::take_batch_stats();
    let scratch_peak_mb = crate::indirect::compaction_scratch_peak_bytes() as f64 / (1024.0 * 1024.0);
    let scratch_live_mb = crate::indirect::compaction_scratch_live_bytes() >> 20;

    let tex_up_ms = us_ms(Metric::TexUploadUs);
    let tex_uploaded = d.tex_uploaded as f64 / frames;
    let tex_up_mb = d.tex_upload_bytes as f64 / (1024.0 * 1024.0) / frames;
    let tex_refused = cnt(Metric::TexRefused);

    let [q_all, q_due, _q_wait_mem, _, _] =
        [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Relaxed));

    let pso_making = crate::pipeline::making();
    let [pso_total_loaded, pso_total_made, _] = crate::pipeline::library_counts();
    let [b_hits, b_misses, ..] = crate::pipeline::blob_cache_stats();

    let [local_b, local_u, shared_b, shared_u] =
        crate::host::host().and_then(|h| h.video_memory()).unwrap_or([0; 4]);
    let local_pct = if local_b > 0 {
        local_u as f64 * 100.0 / local_b as f64
    } else {
        0.0
    };
    let tex_world_live = crate::resource::KINDS[0].load(Relaxed);
    let tex_world_mb = crate::resource::KINDS[1].load(Relaxed) >> 20;
    let host_tex_mb = crate::resource::HOST_TEXTURES[1].load(Relaxed);
    let tiled_mb = crate::tiles::given_total() >> 20;
    let tile_heaps_mb = crate::tiles::pool_heap_bytes() >> 20;
    let targets_mb = host_tex_mb.saturating_sub(crate::resource::KINDS[1].load(Relaxed)) >> 20;
    let shadow_card_mb = crate::shadow::card_live_bytes() >> 20;
    let xess_mb = crate::residency::xess_vram_reserve() >> 20;
    let (pool_total, pool_sparse, rest_count, rest_bytes) = crate::pool::texture_pool_stats();
    let pool_held_mb = crate::pool::held_bytes() >> 20;
    let pool_committed_mb = crate::pool::committed_bytes() >> 20;
    let (reaper_cnt, reaper_bytes) = crate::host::retired_pending_stats();

    let single_submit = LAST_SINGLE_SUBMIT.load(Relaxed);
    let draws_avg = d.drawn as f64 / frames;
    let disp_avg = d.dispatched as f64 / frames;
    let lists_avg = d.submitted_lists as f64 / frames;

    let mut out = String::with_capacity(2048);
    let _ = writeln!(
        out,
        "=== FRAME PROFILE #{frame} [{kind}] | {avg_ms:.1} ms ({fps:.1} fps, max={max_ms:.1} ms) | draws={draws_avg:.0} disp={disp_avg:.0} lists={lists_avg:.1} single_submit={single_submit} (drop={:.0}, indirect={:.0}) ===",
        cnt(Metric::DroppedDraws),
        cnt(Metric::IndirectCalls),
    );
    let prep_stale_ms = us_ms(Metric::PrepStaleUs);
    let prep_def_ms = us_ms(Metric::PrepDeferredUs);
    let prep_prel_ms = us_ms(Metric::PrepPreludeUs);
    let prep_tiled_ms = us_ms(Metric::PrepTiledUs);
    let prep_snap_ms = us_ms(Metric::PrepSnapUs);
    let prep_card_ms = us_ms(Metric::PrepCardBeforeUs);
    let prep_new = cnt(Metric::PreludeCreated);
    let prep_other_ms = (cpu_prep_ms
        - prep_stale_ms
        - prep_def_ms
        - prep_prel_ms
        - prep_tiled_ms
        - prep_snap_ms
        - prep_card_ms)
        .max(0.0);
    let w_cs_ms = us_ms(Metric::WorkerCardStepsUs);
    let w_pre_ms = us_ms(Metric::WorkerPreSubmitUs);
    let w_sweep_ms = us_ms(Metric::WorkerSweepUs);
    let w_exec_ms = us_ms(Metric::WorkerExecListsUs);
    let w_post_ms = us_ms(Metric::WorkerPostSubmitUs);
    let w_tot_ms = w_cs_ms + w_pre_ms + w_exec_ms + w_post_ms;
    if stream_diag() {
        use Metric::*;
        let [fresh, retry, recheck, partial, overdue, slot, span_ms, cap_bytes, sample_frame] =
            std::array::from_fn(|i| crate::draw::STREAM_QUEUE[i].load(Relaxed));
        let _ = writeln!(out, "  stream_queue(last heap sample frame={sample_frame}) total={q_all} due={q_due} due_fresh={fresh} due_retry={retry} due_recheck={recheck} due_partial={partial} partial_all={} looks_nonzero_unmapped_incl_rechecks={} oldest_write_age_frames={} max_overdue_frames={overdue} overdue_slot={slot} cap_ms={span_ms} cap_MiB={:.1}",
            crate::draw::HEAP_TEXTURES_QUEUE[3].load(Relaxed), crate::draw::HEAP_TEXTURES_QUEUE[2].load(Relaxed),
            crate::draw::HEAP_TEXTURES_QUEUE[4].load(Relaxed), cap_bytes as f64 / 1048576.0);
        let _ = writeln!(out, "  stream_work(/frame) passes={:.1} busy_lock_skips={:.1} deferred_frame_skips={:.1} settled_skips={:.1} selected={:.1} visited={:.1} probe_skips={:.1}",
            cnt(StreamPass),cnt(StreamBusy),cnt(StreamDeferred),cnt(StreamSettled),cnt(StreamSelected),cnt(StreamVisited),cnt(StreamProbeSkip));
        let _ = writeln!(out, "  stream_limits(/frame) time_stops={:.1} byte_stops={:.1} oversized_skips={:.1} no_room_slots={:.1} admission_stops={:.1} staging_stops={:.1} unmapped={:.1} partial_no_growth={:.1} tiled_unshown={:.1}",
            cnt(StreamTimeCap),cnt(StreamByteCap),cnt(StreamOversize),cnt(StreamNoRoom),cnt(StreamAdmission),cnt(StreamStageBlock),cnt(StreamUnmapped),cnt(StreamPartialWait),cnt(StreamTiledWait));
        let _ = writeln!(out, "  stream_time(ms/frame) setup={:.2} (queue_lock={:.2} census={:.2} order={:.2}) serve={:.2} (mapping_checks={:.2})",
            us_ms(StreamSetupUs),us_ms(StreamLockUs),us_ms(StreamScanUs),us_ms(StreamSortUs),us_ms(StreamServeUs),us_ms(StreamMappedUs));
        let _ = writeln!(out, "  stream_submit(ms/frame) submit_lock_acquire={:.2} front={:.2} lists={:.2} flush={:.2} front_readonly_ranges_skipped={:.1}",
            us_ms(SubmitLockUs), us_ms(SubmitFrontUs), us_ms(SubmitListsUs), us_ms(SubmitFlushUs), cnt(FrontReadonlySkipped));
        let avg_ns = |ns, samples| d.acc[ns as usize] as f64 / d.acc[samples as usize].max(1) as f64;
        let _ = writeln!(out, "  descriptor_view_lock(sampled 1/256 per thread) read_samples={} read_mean_ns={:.0} write_samples={} write_mean_ns={:.0}",
            d.acc[ViewReadSamples as usize], avg_ns(ViewReadNs, ViewReadSamples),
            d.acc[ViewWriteSamples as usize], avg_ns(ViewWriteNs, ViewWriteSamples));
        let _ = writeln!(out, "  shadow_refresh(/frame) calls={:.1} zero_copy={:.1} requested_MiB={:.2} copied_MiB={:.2} total_ms={:.2} zero_copy_ms={:.2}",
            cnt(ShadowRefresh),cnt(ShadowZero),cnt(ShadowRequested)/1048576.0,cnt(ShadowCopied)/1048576.0,us_ms(ShadowRefreshUs),us_ms(ShadowZeroUs));
    }
    let _ = writeln!(out, "[CPU {cpu_prep_ms:.1} ms + WAIT {wait_total_ms:.1} ms]");
    let _ = writeln!(
        out,
        "  submit_prep      {cpu_prep_ms:5.1} ms  (stale={prep_stale_ms:.1}, deferred={prep_def_ms:.1}, prelude={prep_prel_ms:.1} [new={prep_new:.1}], tiled={prep_tiled_ms:.1}, snap={prep_snap_ms:.1}, card={prep_card_ms:.1}, other={prep_other_ms:.1})"
    );
    let _ = writeln!(
        out,
        "  worker_other     {w_tot_ms:5.1} ms  (card_steps={w_cs_ms:.1}, pre={w_pre_ms:.1} [sweep={w_sweep_ms:.1}], exec={w_exec_ms:.1}, post={w_post_ms:.1})"
    );
    let _ = writeln!(
        out,
        "  sync_heaps       {sync_ms:5.1} ms  (pages={sync_pages:.0}, read={sync_read_mb:.1} MB)"
    );
    let _ = writeln!(
        out,
        "  heap_buffers     {heap_buf_ms:5.1} ms  (skipped={skipped_pct:.0}%, verify_diff={})",
        d.heap_verify_diff
    );
    let _ = writeln!(
        out,
        "  draw_encode(thr) {draw_encode_ms:5.1} ms  (memo_hit={memo_pct:.0}%, list_views={list_views_used}/{list_views_cap}, copy_batches={copy_batches:.0})"
    );
    let _ = writeln!(
        out,
        "  buffer_copies    {copy_ms:5.1} ms  (host->gpu={copy_mb:.1} MB, write_watch={:.1} ms, readback={back_ms:.1} ms/{back_mb:.1} MB, watch_calls={:.0}, watch_failed={:.0}, watch_reused={:.0}, watch_view_skipped={:.0})",
        us_ms(Metric::WatchUs),
        cnt(Metric::WatchCalls),
        cnt(Metric::WatchFailed),
        cnt(Metric::WatchReused),
        cnt(Metric::WatchViewSkipped),
    );
    let _ = writeln!(
        out,
        "  indirect_compact {compact_ms:5.1} ms  (compacted={compacted:.0}, scratch_peak={scratch_peak_mb:.1} MB)"
    );
    for (path, [calls, total, mutex, scratch, sources, record]) in compact_paths {
        if calls != 0 {
            let ms = |us| us as f64 / (1_000.0 * frames);
            let _ = writeln!(
                out,
                "    {path:<10} {:5.1} ms  (calls={:.1}, mutex={:.2}, scratch={:.2}, sources={:.2}, record={:.2} ms/frame)",
                ms(total), calls as f64 / frames, ms(mutex), ms(scratch), ms(sources), ms(record),
            );
        }
    }
    if batch_hit != 0 || batch_open != 0 || batch_closed.iter().any(|&(_, n)| n != 0) {
        let rate = batch_hit as f64 / (batch_hit + batch_open).max(1) as f64 * 100.0;
        let _ = write!(out, "    batch_hit={batch_hit} batch_open={batch_open} hit_rate={rate:.0}%");
        for (reason, count) in batch_closed {
            if count != 0 {
                let _ = write!(out, " closed_{reason}={count}");
            }
        }
        let _ = writeln!(out);
    }
    let _ = writeln!(
        out,
        "  textures_upload  {tex_up_ms:5.1} ms  (uploaded={tex_uploaded:.0}/{tex_up_mb:.1} MB, deferred={q_due}, refused={tex_refused:.0}, evict={}/{} MB)",
        d.evict_slots,
        d.evict_bytes >> 20
    );
    let _ = writeln!(
        out,
        "  reaper_bg        {:5.1} ms  (reset={:.1} ms + drop={:.1} ms) | pso_build={:.1} ms (wait={:.1} ms, live={}, making={pso_making}, +made={}, +loaded={}, blob={b_hits}/{b_misses})",
        us_ms(Metric::ReaperResetUs) + us_ms(Metric::ReaperDropUs),
        us_ms(Metric::ReaperResetUs),
        us_ms(Metric::ReaperDropUs),
        us_ms(Metric::PsoBuildUs),
        us_ms(Metric::PsoWaitUs),
        pso_total_loaded + pso_total_made,
        d.pso_made,
        d.pso_loaded,
    );
    let _ = writeln!(
        out,
        "  gpu_sync_wait    {wait_total_ms:5.1} ms  (present={present_ms:.1} ms, fence_wait={fence_wait_ms:.1} ms, settles={:.1}, stale={:.1} ms, sync={:.1} ms)",
        cnt(Metric::SettleCount),
        us_ms(Metric::SettleStaleUs),
        us_ms(Metric::SettleSyncUs),
    );

    // GPU section
    match gpu_win {
        Some(win) if !win.totals.is_empty() => {
            let sample_div = win.sample_frames.len().max(1) as f64;
            let total_gpu_ns: u64 = win.totals.values().map(|&(ns, _)| ns).sum();
            let total_gpu_ms = total_gpu_ns as f64 / 1e6 / sample_div;
            let sample_tag = match win.sample_frames.as_slice() {
                [only] => format!("sampled #{only}"),
                many => format!("avg over {} sampled frames", many.len()),
            };
            let _ = writeln!(
                out,
                "[GPU {total_gpu_ms:.1} ms (dxgi_active~{gpu_est_ms:.1} ms) | busy={busy_pct:.0}% | idle_gap={idle_ms:.1} ms]  (Top-10 by GPU time, {sample_tag})"
            );
            let mut ranked: Vec<(GpuOpKey, u64, u64)> = win
                .totals
                .into_iter()
                .map(|(k, (ns, calls))| (k, ns, calls))
                .collect();
            ranked.sort_by_key(|a| std::cmp::Reverse(a.1));
            let top_n = ranked.len().min(10);
            let mut top_ns = 0u64;
            for (rank, &(op_key, ns, calls)) in ranked[..top_n].iter().enumerate() {
                top_ns = top_ns.saturating_add(ns);
                let ms = ns as f64 / 1e6 / sample_div;
                let pct = if total_gpu_ns > 0 {
                    ns as f64 * 100.0 / total_gpu_ns as f64
                } else {
                    0.0
                };
                let avg_call = if calls > 0 {
                    (ns as f64 / 1e6) / calls as f64
                } else {
                    0.0
                };
                let calls_f = calls as f64 / sample_div;
                let tag = if rank == 0 && pct >= 15.0 {
                    "  <-- BOTTLENECK"
                } else {
                    ""
                };
                let calls_str = if calls_f >= 10.0 {
                    format!("{calls_f:5.0}")
                } else {
                    format!("{calls_f:5.1}")
                };
                let _ = writeln!(
                    out,
                    "  {:2}. {:<26} {:5.1} ms ({:4.1}%) | calls={calls_str} | avg={:.2} ms{tag}",
                    rank + 1,
                    op_key.format_label(),
                    ms,
                    pct,
                    avg_call
                );
            }
            if ranked.len() > top_n {
                let rest_cnt = ranked.len() - top_n;
                let rest_ms = total_gpu_ns.saturating_sub(top_ns) as f64 / 1e6 / sample_div;
                let _ = writeln!(out, "  ... (other {rest_cnt} pipelines: {rest_ms:.1} ms)");
            }
        }
        _ => {
            let note = match gpu_prof_mode() {
                GpuProfMode::Off => "disabled via VICTORY_GPU_PROF=0",
                GpuProfMode::Sample(_) => "per-shader Top-10 sampled on 60F boundaries",
                GpuProfMode::EveryFrame => "no GPU timestamps recorded on this frame",
            };
            let _ = writeln!(
                out,
                "[GPU ~{gpu_est_ms:.1} ms | busy={busy_pct:.0}% | idle_gap={idle_ms:.1} ms]  ({note})"
            );
        }
    }

    let _ = writeln!(out, "[VRAM & SHARED (DXGI + Engine Pools)]");
    let _ = writeln!(
        out,
        "  DXGI Dedicated: {} / {} MiB ({local_pct:.1}%) | Shared (PCIe): {} / {} MiB",
        local_u >> 20,
        local_b >> 20,
        shared_u >> 20,
        shared_b >> 20,
    );
    let _ = writeln!(
        out,
        "  KINDS[0] targets/RT: {:6} MiB | KINDS[1] world tex: {} MiB (tiled={tiled_mb} MiB/{tile_heaps_mb} MiB heaps, live={tex_world_live}, queued={q_all}/{q_due} due)",
        targets_mb,
        tex_world_mb + tiled_mb
    );
    let _ = writeln!(
        out,
        "  Card shadow buffers: {:6} MiB | CompactionScratch: {scratch_live_mb} MiB | XeSS: ~{xess_mb} MiB",
        shadow_card_mb
    );
    let [sized, whole] = crate::shadow::window_use();
    let _ = writeln!(
        out,
        "  title windows: with a length {} ({} MiB, {} asked for) | without {} ({} MiB, {} asked for) | all copies {} MiB",
        sized[0], sized[1], sized[2], whole[0], whole[1], whole[2],
        crate::shadow::live_span_bytes() >> 20
    );
    let _ = writeln!(
        out,
        "  pool.rs heaps:       {:6} total (held={pool_held_mb}/{pool_committed_mb} MiB) | {pool_sparse} half-empty (<25% used) | {rest_count} waiting in REST ({} MiB)",
        pool_total,
        rest_bytes >> 20
    );
    let _ = write!(
        out,
        "  reaper.rs pending:   {:6} MiB ({reaper_cnt} resources)",
        reaper_bytes >> 20
    );

    tracing::info!(target: "victory_gpu::profiler", "\n{out}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_snapshot_deltas_never_underflow_and_do_not_reset() {
        let before = get(Metric::CpuCopyUs);
        add(Metric::CpuCopyUs, 2500);
        add(Metric::CpuCopyUs, 500);
        let after = get(Metric::CpuCopyUs);
        assert!(after.saturating_sub(before) >= 3000);
        let s1 = Snapshot {
            acc: [100; N],
            drawn: 50,
            ..Default::default()
        };
        let s2 = Snapshot {
            acc: [160; N],
            drawn: 90,
            ..Default::default()
        };
        let d = s2.delta(s1);
        assert_eq!(d.acc[0], 60);
        assert_eq!(d.drawn, 40);
        let back = s1.delta(s2);
        assert_eq!(back.acc[0], 0);
        assert_eq!(back.drawn, 0);
    }

    #[test]
    fn gpu_prof_mode_parses_and_samples_before_period() {
        assert_eq!(parse_gpu_prof_mode(Some("0"), 60), GpuProfMode::Off);
        assert_eq!(parse_gpu_prof_mode(Some("1"), 60), GpuProfMode::EveryFrame);
        assert_eq!(parse_gpu_prof_mode(Some("auto"), 60), GpuProfMode::Sample(60));
        assert_eq!(parse_gpu_prof_mode(None, 60), GpuProfMode::Sample(60));
        assert_eq!(parse_gpu_prof_mode(Some("30"), 60), GpuProfMode::Sample(30));

        assert!(!gpu_prof_should_hit(58, 60));
        assert!(gpu_prof_should_hit(59, 60));
        assert!(!gpu_prof_should_hit(60, 60));
    }

    fn gpu_prof_should_hit(frame: u64, n: u64) -> bool {
        n <= 1 || frame.saturating_add(1).is_multiple_of(n)
    }

    #[test]
    fn gpu_op_key_labels_match_expected_format() {
        assert_eq!(
            GpuOpKey::Compute(0x08055d95e9ee79c0).format_label(),
            "[cs 08055d95e9ee79c0]"
        );
        assert_eq!(
            GpuOpKey::Graphics(0x2ddb112233445566, 0x5ad3aabbccddeeff).format_label(),
            "[vs 2ddb11.. / ps 5ad3aa..]"
        );
        #[cfg(feature = "xess")]
        assert_eq!(
            GpuOpKey::HostXessSr.format_label(),
            "[host: xess_sr]"
        );
    }
}
