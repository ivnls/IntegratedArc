//! Host-RAM/commit and local-VRAM residency admission (`pareto-residency`),
//! calibrated for 8 GB VRAM / 8 MB L2 GPUs (Intel Arc A580 on Windows 10)
//! as well as 32 GiB host-RAM systems.
//!
//! Tracks both:
//! - Host physical RAM & Windows commit headroom (`GlobalMemoryStatusEx`),
//!   ported from `_ref_cgbj/crates/victory-gpu/src/residency.rs`, with
//!   500 ms backoff after `E_OUTOFMEMORY`.
//! - Local VRAM residency ceiling (`6.6 GiB` soft / `7.0 GiB` hard on `<= 8.5 GiB`
//!   cards, further capped to `min(ceiling, dxgi_budget - 256 MiB)` to leave
//!   Windows 10 DWM + driver headroom), accounting for CPU-Visible VRAM buffers
//!   inside the same overall VRAM budget.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

pub(crate) const MIB: u64 = 1 << 20;
pub(crate) const GIB: u64 = 1 << 30;

/// Dedicated VRAM threshold below which the 8 GB class profile (Arc A580) activates.
const CLASS_8GB_MAX: u64 = 8_704 * MIB; // 8.5 GiB
/// Default soft residency ceiling on 8 GB class cards (6.6 GiB).
const DEFAULT_8GB_SOFT_MIB: u64 = 6_758;
/// Default hard residency ceiling on 8 GB class cards (7.0 GiB).
const DEFAULT_8GB_HARD_MIB: u64 = 7_168;
/// Safety reserve subtracted from DXGI local budget for Win10 DWM + driver overhead.
const DXGI_DWM_RESERVE: u64 = 256 * MIB;
/// Default CPU-Visible VRAM write-only dynamic buffer quota on 8 GB cards (256 MiB).
const DEFAULT_CPU_VISIBLE_VRAM_MIB: u64 = 256;
/// Default Intel XeSS-SR XMX weight + scratch heap reserve (256 MiB) when
/// `xessGetProperties` / DXGI delta cannot observe full permanent weights yet.
#[cfg(feature = "xess")]
const DEFAULT_XESS_VRAM_RESERVE_MIB: u64 = 256;

static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

static ADAPTER_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);
static XESS_VRAM_RESERVE_BYTES: AtomicU64 = AtomicU64::new(0);
static VRAM_PRESSURED: AtomicBool = AtomicBool::new(false);
static VRAM_CRITICAL: AtomicBool = AtomicBool::new(false);
static VRAM_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
/// Live bytes allocated in CPU-Visible VRAM (counted inside the overall VRAM ceiling).
static CPU_VISIBLE_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);
static LAST_POOL_GATE_MS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static POOL_BLOCK_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn tex_unjam_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEX_UNJAM").is_some_and(|v| v == "1"))
}

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

/// Records the active adapter's dedicated VRAM size (`DXGI_ADAPTER_DESC1::DedicatedVideoMemory`).
pub(crate) fn set_adapter_vram(dedicated_bytes: u64) {
    if dedicated_bytes > 0 {
        ADAPTER_VRAM_BYTES.store(dedicated_bytes, Ordering::Relaxed);
    }
}

/// True when the active adapter is an 8 GB class discrete GPU (e.g. Intel Arc A580 8 GB).
pub(crate) fn is_8gb_class() -> bool {
    let vram = ADAPTER_VRAM_BYTES.load(Ordering::Relaxed);
    vram > 0 && vram <= CLASS_8GB_MAX
}

/// Default XeSS-SR VRAM safety reserve in bytes (`256 MiB`).
#[cfg(feature = "xess")]
pub(crate) fn default_xess_vram_reserve() -> u64 {
    DEFAULT_XESS_VRAM_RESERVE_MIB * MIB
}

/// Optional explicit XeSS VRAM reserve override in bytes (`VICTORY_XESS_VRAM_RESERVE_MB`).
fn configured_xess_vram_reserve() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_XESS_VRAM_RESERVE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb * MIB)
    })
}

/// Records the active Intel XeSS VRAM reserve (`xessGetProperties` heaps + DXGI init delta).
#[cfg(feature = "xess")]
pub(crate) fn set_xess_vram_reserve(reserve_bytes: u64) {
    if reserve_bytes > 0 {
        XESS_VRAM_RESERVE_BYTES.store(reserve_bytes, Ordering::Relaxed);
    }
}

/// Effective XeSS VRAM reserve in bytes (`VICTORY_XESS_VRAM_RESERVE_MB` or measured/fallback).
pub(crate) fn xess_vram_reserve() -> u64 {
    configured_xess_vram_reserve().unwrap_or_else(|| XESS_VRAM_RESERVE_BYTES.load(Ordering::Relaxed))
}

/// True when the adapter reports under 1 GiB of dedicated memory: an
/// integrated GPU (Meteor Lake reports 128 MiB), whose "video memory" is
/// system RAM. It also passes [`is_8gb_class`], whose memory-saving
/// defaults suit it, but limits that pace copies over PCIe do not apply.
pub(crate) fn is_integrated() -> bool {
    let vram = ADAPTER_VRAM_BYTES.load(Ordering::Relaxed);
    vram > 0 && vram < GIB
}

/// Optional explicit VRAM ceiling override in bytes (`VICTORY_VRAM_CEILING_MB`).
fn configured_vram_ceiling() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("VICTORY_VRAM_CEILING_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb >= 1024)
            .map(|mb| mb * MIB)
    })
}

/// Whether R1 physical-VRAM drain and pool-slack accounting are enabled
/// (`VICTORY_VRAM_R1=1` by default; `0` reverts `resource::room` / `let_go_idle`
/// to the previous formula).
pub(crate) fn vram_r1_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VRAM_R1").is_none_or(|v| v != "0"))
}

/// Pure helper computing `(soft_ceiling, hard_ceiling)` in bytes for a given
/// DXGI local budget, dedicated adapter VRAM, XeSS reserve, and optional explicit override.
///
/// - On `<= 8.5 GiB` GPUs (Arc A580): preserves the `6.6 GiB` / `7.0 GiB` profile
///   (and `85% / 89%` of `dedicated_vram - xess_reserve` when XeSS is active),
///   always clamped to `dxgi_budget - 256 MiB`.
/// - On `> 8.5 GiB` GPUs (Arc B580 12 GB, Arc A770 16 GB): scales dynamically to
///   `88% / 92%` of `(dedicated_vram - xess_reserve)`, clamped to `dxgi_budget - 256 MiB`
///   without artificial 7 GiB clamping.
pub(crate) fn compute_vram_ceilings_for(
    dxgi_budget: u64,
    dedicated_vram: u64,
    xess_reserve: u64,
    override_bytes: Option<u64>,
) -> (u64, u64) {
    let safe_dxgi = if dxgi_budget > 2 * DXGI_DWM_RESERVE {
        dxgi_budget.saturating_sub(DXGI_DWM_RESERVE)
    } else {
        dxgi_budget
    };
    let clamp_dxgi = |v: u64| if safe_dxgi > 0 { v.min(safe_dxgi) } else { v };
    if let Some(override_hard) = override_bytes {
        let hard = clamp_dxgi(override_hard);
        let soft = clamp_dxgi((override_hard / 100).saturating_mul(94));
        return (soft, hard);
    }
    let avail_vram = dedicated_vram.saturating_sub(xess_reserve);
    if dedicated_vram > 0 && dedicated_vram <= CLASS_8GB_MAX {
        let (soft, hard) = if xess_reserve > 0 {
            (
                (avail_vram / 100).saturating_mul(85),
                (avail_vram / 100).saturating_mul(89),
            )
        } else {
            (DEFAULT_8GB_SOFT_MIB * MIB, DEFAULT_8GB_HARD_MIB * MIB)
        };
        // Keep 8 GB soft ceiling <= 92% of DXGI budget so a ~300 MiB soft-to-hard
        // cushion stays below DXGI 100% even when Win10 reports a tight ~7000 MiB budget.
        let soft_dxgi = if dxgi_budget > 0 {
            soft.min((dxgi_budget / 100).saturating_mul(92))
        } else {
            soft
        };
        let hard_clamped = clamp_dxgi(hard);
        (clamp_dxgi(soft_dxgi).min(hard_clamped), hard_clamped)
    } else if avail_vram > 0 {
        let soft = (avail_vram / 100).saturating_mul(88);
        let hard = (avail_vram / 100).saturating_mul(92);
        (clamp_dxgi(soft), clamp_dxgi(hard))
    } else if safe_dxgi > 0 {
        // Fallback if dedicated VRAM was unavailable: leave 256 MiB DWM headroom, soft at 90%.
        ((safe_dxgi / 100).saturating_mul(90), safe_dxgi)
    } else {
        (DEFAULT_8GB_SOFT_MIB * MIB, DEFAULT_8GB_HARD_MIB * MIB)
    }
}

/// Pure helper computing `(soft_ceiling, hard_ceiling)` in bytes without extra XeSS reserve.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn compute_vram_ceilings(
    dxgi_budget: u64,
    dedicated_vram: u64,
    override_bytes: Option<u64>,
) -> (u64, u64) {
    compute_vram_ceilings_for(dxgi_budget, dedicated_vram, 0, override_bytes)
}

/// Effective `(soft_ceiling, hard_ceiling)` in bytes for the active adapter,
/// dynamically scaling from dedicated VRAM minus active XeSS reserve.
pub(crate) fn vram_ceilings(dxgi_budget: u64) -> (u64, u64) {
    compute_vram_ceilings_for(
        dxgi_budget,
        ADAPTER_VRAM_BYTES.load(Ordering::Relaxed),
        xess_vram_reserve(),
        configured_vram_ceiling(),
    )
}

/// Effective local VRAM budget used for texture admission (`min(soft, dxgi - 256 MiB)`).
pub(crate) fn effective_vram_soft_ceiling(dxgi_budget: u64) -> u64 {
    vram_ceilings(dxgi_budget).0
}

/// Fallback soft ceiling when DXGI video memory query is unavailable.
pub(crate) fn fallback_vram_soft_ceiling() -> u64 {
    effective_vram_soft_ceiling(0)
}

static CPU_VISIBLE_VRAM_PEAK: AtomicU64 = AtomicU64::new(0);
static CPU_VISIBLE_VRAM_ALLOCS: AtomicU64 = AtomicU64::new(0);
static CPU_VISIBLE_VRAM_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Configured quota for write-only CPU-Visible VRAM buffers (`VICTORY_CPU_VISIBLE_VRAM_MB`,
/// default `256 MiB` on 8 GB class cards, `512 MiB` on larger cards; `0` disables).
pub(crate) fn cpu_visible_vram_quota() -> u64 {
    static QUOTA: OnceLock<u64> = OnceLock::new();
    *QUOTA.get_or_init(|| {
        if let Some(mb) = std::env::var("VICTORY_CPU_VISIBLE_VRAM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        {
            return mb * MIB;
        }
        if is_8gb_class() {
            DEFAULT_CPU_VISIBLE_VRAM_MIB * MIB
        } else {
            512 * MIB
        }
    })
}

/// Live bytes currently allocated in CPU-Visible VRAM.
pub(crate) fn cpu_visible_vram_used() -> u64 {
    CPU_VISIBLE_VRAM_BYTES.load(Ordering::Relaxed)
}

/// Tracks a new CPU-Visible VRAM allocation; returns false if quota or overall VRAM ceiling
/// would be exceeded (caller falls back to `UPLOAD` + `DEFAULT`).
pub(crate) fn reserve_cpu_visible_vram(bytes: u64, video_memory: Option<[u64; 4]>) -> bool {
    let quota = cpu_visible_vram_quota();
    if bytes == 0 || quota == 0 || upload_refused() || vram_critical() {
        return false;
    }
    if let Some([dxgi_budget, used, ..]) = video_memory {
        let soft = effective_vram_soft_ceiling(dxgi_budget);
        if used.saturating_add(bytes) > soft {
            return false;
        }
    }
    let prev = CPU_VISIBLE_VRAM_BYTES.fetch_add(bytes, Ordering::Relaxed);
    let new_used = prev.saturating_add(bytes);
    if new_used > quota {
        CPU_VISIBLE_VRAM_BYTES.fetch_sub(bytes, Ordering::Relaxed);
        return false;
    }
    CPU_VISIBLE_VRAM_PEAK.fetch_max(new_used, Ordering::Relaxed);
    true
}

/// Releases a previously reserved CPU-Visible VRAM byte count.
pub(crate) fn release_cpu_visible_vram(bytes: u64) {
    let _ = CPU_VISIBLE_VRAM_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
}

pub(crate) fn note_cpu_visible_vram_alloc() {
    CPU_VISIBLE_VRAM_ALLOCS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn note_cpu_visible_vram_fallback() {
    CPU_VISIBLE_VRAM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// `(live_bytes, peak_bytes, alloc_count, fallback_count)` for CPU-Visible VRAM.
pub(crate) fn cpu_visible_vram_stats() -> (u64, u64, u64, u64) {
    (
        CPU_VISIBLE_VRAM_BYTES.load(Ordering::Relaxed),
        CPU_VISIBLE_VRAM_PEAK.load(Ordering::Relaxed),
        CPU_VISIBLE_VRAM_ALLOCS.load(Ordering::Relaxed),
        CPU_VISIBLE_VRAM_FALLBACKS.load(Ordering::Relaxed),
    )
}

/// Called on any D3D12 resource/heap allocation error to trigger a 500 ms upload backoff on OOM.
pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn note_pool_block_deferred() {
    POOL_BLOCK_DEFERRED.set(true);
}

pub(crate) fn take_pool_block_deferred() -> bool {
    POOL_BLOCK_DEFERRED.replace(false)
}

pub(crate) fn note_pool_gate_blocked() {
    LAST_POOL_GATE_MS.store(crate::host::coarse_ms().max(1), Ordering::Relaxed);
}

pub(crate) fn pool_gate_recently_blocked(window_ms: u64) -> bool {
    let last = LAST_POOL_GATE_MS.load(Ordering::Relaxed);
    last != 0 && crate::host::coarse_ms().saturating_sub(last) <= window_ms
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh upload pool block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    if !bake && vram_critical() && !igpu_texture_allowance() {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// An iGPU near the end of what Windows gives it: [`starved`].
static STARVED: AtomicBool = AtomicBool::new(false);

/// The next state of [`starved`]: from 900 MiB left until 1,200 MiB are
/// (`VICTORY_STARVE_MB=<on>,<off>` sets both). Starved, no texture is
/// admitted: in a 26-minute play standing in the city it held from 886 MiB
/// left to the end, ~18 minutes with no upload and ~30,000 textures waiting
/// (run log 5.54), once the stream budget had stopped the copies' growth.
fn next_starved(was: bool, budget: u64, used: u64) -> bool {
    let (on, off) = starve_margins();
    budget > 0 && budget.saturating_sub(used) < if was { off } else { on }
}

fn starve_margins() -> (u64, u64) {
    static MARGINS: OnceLock<(u64, u64)> = OnceLock::new();
    *MARGINS.get_or_init(|| {
        let parsed = std::env::var("VICTORY_STARVE_MB").ok().and_then(|v| {
            let mut it = v.split(',').map(|p| p.trim().parse::<u64>().ok());
            let on = it.next()??;
            let off = it.next().flatten().unwrap_or(on + 300);
            Some((on * MIB, off.max(on) * MIB))
        });
        parsed.unwrap_or((900 * MIB, 1200 * MIB))
    })
}

/// Whether an iGPU is close to its DXGI budget, past which a command list
/// fails to close and the run ends. While moving through the world the card's
/// memory grew by up to 800 MB within seconds (5,700 to 7,687 of 7,630 MiB in
/// two minutes, run log 5.31): then the sweep runs four times a second, idle
/// copies of title memory go at once and no texture is admitted.
pub(crate) fn starved() -> bool {
    STARVED.load(Ordering::Relaxed)
}

/// On an integrated GPU, whether the textures the title fills are still
/// within their own allowance (`VICTORY_IGPU_TEXTURE_MB`, default 768; 0:
/// none), which the card ceiling's critical state does not stop or evict.
/// There everything the layer allocates counts as card memory: the world
/// began at 4,775 MiB with 119 MiB of textures, past a 4,608 MiB ceiling, and
/// no texture was admitted for the rest of the run (black scenery, run log
/// §5.24). The host-RAM gates (commit reserve, `upload_refused`) still apply.
pub(crate) fn igpu_texture_allowance() -> bool {
    static BYTES: OnceLock<u64> = OnceLock::new();
    let bytes = *BYTES.get_or_init(|| {
        std::env::var("VICTORY_IGPU_TEXTURE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(768)
            << 20
    });
    is_integrated() && !starved() && crate::resource::KINDS[1].load(Ordering::Relaxed) < bytes
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    allow_staging_growth_with_pending(bake, 0)
}

pub(crate) fn allow_staging_growth_with_pending(bake: bool, pending: u64) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now).saturating_sub(pending), bake)
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Computes `(vram_pressured, vram_critical)` with hysteresis against BOTH
/// physical DXGI Dedicated usage (`raw_used`, which includes committed pool/tile
/// heaps and XeSS weights) and pool-slack-adjusted `accounted` usage so fragmented
/// heap slack can never hide a real DXGI overflow while avoiding eviction churn.
fn next_vram_pressure(
    was_pressured: bool,
    was_critical: bool,
    raw_used: u64,
    accounted: u64,
    soft_ceiling: u64,
    hard_ceiling: u64,
) -> (bool, bool) {
    if soft_ceiling == 0 || hard_ceiling == 0 {
        return (false, false);
    }
    let critical = if was_critical {
        raw_used >= soft_ceiling || accounted >= soft_ceiling
    } else {
        raw_used >= hard_ceiling || accounted >= hard_ceiling
    };
    let enter = (soft_ceiling / 100).saturating_mul(92);
    let leave = (soft_ceiling / 100).saturating_mul(84);
    let pressured = critical
        || if was_pressured {
            raw_used >= enter || accounted >= leave
        } else {
            raw_used >= soft_ceiling || accounted >= enter
        };
    (pressured, critical)
}

/// Idle eviction policy `(idle_ms, max_evict_bytes)` calibrated for 8 GB VRAM
/// (`6.6 GiB` soft / `7.0 GiB` hard) vs larger cards.
pub(crate) fn vram_keep_for_with_xess(
    dxgi_budget: u64,
    used: u64,
    dedicated_vram: u64,
    xess_reserve: u64,
    override_bytes: Option<u64>,
) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const KEPT_8GB_MS: u64 = 60_000;
    const GENTLE_8GB_MS: u64 = 15_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 1_500;

    let (soft, hard) =
        compute_vram_ceilings_for(dxgi_budget, dedicated_vram, xess_reserve, override_bytes);
    if soft == 0 || hard == 0 {
        return (IDLE_MS, u64::MAX);
    }
    if dedicated_vram > 0 && dedicated_vram <= CLASS_8GB_MAX {
        // 8 GB Arc A580: avoid premature idle churn below 95% of `soft` (~6.27 GiB)
        // where tile/pool heaps cannot collapse, then ramp eviction cleanly at soft/hard.
        let warn_line = (soft / 100).saturating_mul(95);
        let target_line = (soft / 100).saturating_mul(90);
        if used < warn_line {
            (KEPT_8GB_MS, u64::MAX)
        } else if used < soft {
            (GENTLE_8GB_MS, used.saturating_sub(target_line))
        } else if used < hard {
            (IDLE_MS, used.saturating_sub(target_line))
        } else {
            (SHORT_MS, used.saturating_sub(target_line))
        }
    } else {
        let share = |percent: u64| hard / 100 * percent;
        if used < share(88) {
            (KEPT_MS, u64::MAX)
        } else if used < share(95) {
            (IDLE_MS, used.saturating_sub(share(85)))
        } else {
            (SHORT_MS, used.saturating_sub(share(85)))
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn vram_keep_for(
    dxgi_budget: u64,
    used: u64,
    dedicated_vram: u64,
    override_bytes: Option<u64>,
) -> (u64, u64) {
    vram_keep_for_with_xess(dxgi_budget, used, dedicated_vram, 0, override_bytes)
}

pub(crate) fn vram_keep(dxgi_budget: u64, used: u64) -> (u64, u64) {
    vram_keep_for_with_xess(
        dxgi_budget,
        used,
        ADAPTER_VRAM_BYTES.load(Ordering::Relaxed),
        xess_vram_reserve(),
        configured_vram_ceiling(),
    )
}

/// Eviction plan for title-filled host textures under the R1 physical-VRAM policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrainPlan {
    pub(crate) idle_ms: u64,
    pub(crate) target_bytes: u64,
    pub(crate) drain: bool,
    pub(crate) empties_only: bool,
}

/// Candidate idle host texture evaluated by [`drain_order`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrainCandidate {
    pub(crate) at: usize,
    pub(crate) block: Option<usize>,
    pub(crate) bytes: u64,
    pub(crate) idle_ticks: u64,
}

/// Pure R1 drain planner against physical DXGI `physical_used` and `(soft, hard)`
/// ceilings (which already incorporate `xess_reserve`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drain_plan_for(
    dxgi_budget: u64,
    physical_used: u64,
    kept: u64,
    usable_free: u64,
    pending_reclaim: u64,
    sparse_holes: u64,
    sparse_threshold: u64,
    dedicated_vram: u64,
    xess_reserve: u64,
    override_bytes: Option<u64>,
) -> DrainPlan {
    let (soft, hard) =
        compute_vram_ceilings_for(dxgi_budget, dedicated_vram, xess_reserve, override_bytes);
    let wanted = physical_used.saturating_add(kept);
    if soft > 0 && wanted > soft {
        let idle_ms = if physical_used >= hard { 1_000 } else { 2_500 };
        let target_bytes = (wanted - soft).saturating_sub(pending_reclaim);
        return DrainPlan {
            idle_ms,
            target_bytes,
            drain: true,
            empties_only: false,
        };
    }
    if soft > 0
        && physical_used <= soft
        && u128::from(physical_used) * 100 >= u128::from(soft) * 80
        && sparse_holes >= sparse_threshold
    {
        return DrainPlan {
            idle_ms: 5_000,
            target_bytes: (sparse_holes / 2).min(64 << 20),
            drain: true,
            empties_only: true,
        };
    }
    let (idle_ms, target_bytes) = vram_keep_for_with_xess(
        dxgi_budget,
        physical_used.saturating_sub(usable_free).saturating_add(kept),
        dedicated_vram,
        xess_reserve,
        override_bytes,
    );
    DrainPlan {
        idle_ms,
        target_bytes,
        drain: false,
        empties_only: false,
    }
}

/// Active-adapter wrapper for [`drain_plan_for`].
pub(crate) fn drain_plan(
    dxgi_budget: u64,
    physical_used: u64,
    kept: u64,
    usable_free: u64,
    pending_reclaim: u64,
    sparse_holes: u64,
) -> DrainPlan {
    let dedicated = ADAPTER_VRAM_BYTES.load(Ordering::Relaxed);
    let sparse_threshold = if dedicated > 0 && dedicated <= CLASS_8GB_MAX {
        64 * MIB
    } else {
        256 * MIB
    };
    drain_plan_for(
        dxgi_budget,
        physical_used,
        kept,
        usable_free,
        pending_reclaim,
        sparse_holes,
        sparse_threshold,
        dedicated,
        xess_vram_reserve(),
        configured_vram_ceiling(),
    )
}

/// Orders drain candidates across size-tiered blocks (`block_sizes`), returning
/// `(at, credit_bytes)` pairs:
/// - Priority 0: candidates that empty an entire pool block `b`, ordered by
///   `(live_by_block[b], b, Reverse(idle_ticks))`; credit is each candidate's
///   proportional share of `block_sizes[b]` (at least `c.bytes`).
/// - Priority 1: non-pooled (`block == None`), ordered by `Reverse(idle_ticks)`;
///   credit is `c.bytes`.
/// - Priority 2: remaining pooled candidates, ordered by block occupancy in
///   eighths `(live_by_block[b] * 8 / block_sizes[b].max(1))` ascending then
///   `Reverse(idle_ticks)`; credit is `c.bytes`.
///
/// When `empties_only` is true, only Priority 0 candidates are returned.
pub(crate) fn drain_order(
    candidates: &[DrainCandidate],
    live_by_block: &[u64],
    block_sizes: &[u64],
    empties_only: bool,
) -> Vec<(usize, u64)> {
    use std::cmp::Reverse;

    let mut evictable = vec![0u64; live_by_block.len()];
    for c in candidates {
        if let Some(b) = c.block
            && let Some(sum) = evictable.get_mut(b)
        {
            *sum = sum.saturating_add(c.bytes);
        }
    }
    let empties = |b: usize| {
        live_by_block
            .get(b)
            .is_some_and(|&live| live > 0 && evictable.get(b).is_some_and(|&ev| ev >= live))
    };

    let mut keyed: Vec<((u8, u64, usize, Reverse<u64>), usize, u64)> = candidates
        .iter()
        .filter_map(|c| match c.block {
            Some(b) if empties(b) => {
                let live = live_by_block[b];
                let block_size = block_sizes.get(b).copied().unwrap_or(0);
                let credit = ((u128::from(c.bytes) * u128::from(block_size)) / u128::from(live))
                    .max(u128::from(c.bytes))
                    .min(u128::from(u64::MAX)) as u64;
                Some(((0, live, b, Reverse(c.idle_ticks)), c.at, credit))
            }
            None if !empties_only => Some(((1, 0, 0, Reverse(c.idle_ticks)), c.at, c.bytes)),
            Some(b) if !empties_only => {
                let live = live_by_block.get(b).copied().unwrap_or(0);
                let block_size = block_sizes.get(b).copied().unwrap_or(0).max(1);
                let eighths = live.saturating_mul(8) / block_size;
                Some(((2, eighths, 0, Reverse(c.idle_ticks)), c.at, c.bytes))
            }
            _ => None,
        })
        .collect();
    keyed.sort_by_key(|item| item.0);
    keyed.into_iter().map(|(_, at, credit)| (at, credit)).collect()
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh(video_memory: Option<[u64; 4]>) {
    if let Some([dxgi_budget, used, ..]) = video_memory {
        let (soft, hard) = vram_ceilings(dxgi_budget);
        // Subtract capped reusable texture-pool and tile-heap credit, while passing
        // physical DXGI `used` into `next_vram_pressure` so fragmented pool/tile heaps
        // can never mask real Dedicated VRAM overflow past `hard`.
        let accounted = used
            .saturating_sub(crate::pool::texture_room())
            .saturating_sub(crate::tiles::free_bytes());
        VRAM_HEADROOM.store(hard.saturating_sub(used), Ordering::Relaxed);
        let was = starved();
        let now = is_integrated() && next_starved(was, dxgi_budget, used);
        STARVED.store(now, Ordering::Relaxed);
        if now != was {
            let (windows, window_bytes) = crate::shadow::windows();
            tracing::warn!(
                starved = now,
                used_mib = used >> 20,
                budget_mib = dxgi_budget >> 20,
                copies_mib = crate::shadow::live_span_bytes() >> 20,
                windows,
                windows_mib = window_bytes >> 20,
                targets_mib = crate::resource::KINDS[0].load(Ordering::Relaxed) >> 20,
                textures_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                staging_mib = crate::texture::live_staging_bytes() >> 20,
                scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                "the iGPU's memory is close to its budget (starved=false: no longer)"
            );
        }
        let was_vram = vram_pressured();
        let was_critical = vram_critical();
        let (now_pressured, now_critical) =
            next_vram_pressure(was_vram, was_critical, used, accounted, soft, hard);
        VRAM_CRITICAL.store(now_critical, Ordering::Relaxed);
        VRAM_PRESSURED.store(now_pressured, Ordering::Relaxed);
        if now_pressured != was_vram || now_critical != was_critical {
            if now_pressured {
                tracing::warn!(
                    frame = crate::frame::current(),
                    vram_used_mib = used >> 20,
                    vram_accounted_mib = accounted >> 20,
                    dxgi_budget_mib = dxgi_budget >> 20,
                    soft_ceiling_mib = soft >> 20,
                    hard_ceiling_mib = hard >> 20,
                    xess_reserve_mib = xess_vram_reserve() >> 20,
                    pool_committed_mib = crate::pool::committed_bytes() >> 20,
                    pool_held_mib = crate::pool::held_bytes() >> 20,
                    tile_heaps_mib = crate::tiles::pool_heap_bytes() >> 20,
                    tile_given_mib = crate::tiles::given_total() >> 20,
                    cpu_visible_vram_mib = cpu_visible_vram_used() >> 20,
                    game_filled_gpu_texture_mib = crate::resource::KINDS[1]
                        .load(Ordering::Relaxed)
                        .saturating_add(crate::tiles::given_total())
                        >> 20,
                    critical = now_critical,
                    "local VRAM pressure: throttling texture prefetch and reclaiming idle blocks"
                );
            } else {
                tracing::info!(
                    vram_used_mib = used >> 20,
                    vram_accounted_mib = accounted >> 20,
                    soft_ceiling_mib = soft >> 20,
                    "local VRAM pressure cleared"
                );
            }
        }
    }

    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure(was, physical, commit);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1]
                    .load(Ordering::Relaxed)
                    .saturating_add(crate::tiles::given_total())
                    >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                "host memory pressure cleared"
            );
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

pub(crate) fn vram_pressured() -> bool {
    VRAM_PRESSURED.load(Ordering::Relaxed)
}

pub(crate) fn vram_critical() -> bool {
    VRAM_CRITICAL.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// Opt-in (`KLBF_EMERGENCY_RECLAIM=1`, off by default) emergency memory pressure
/// signal: triggers when free OS commit drops under 2.5 GiB or shared GPU
/// memory reaches 88% of its DXGI budget.
pub(crate) fn emergency_pressure(shared: Option<(u64, u64)>) -> bool {
    let shared_full = shared
        .is_some_and(|(budget, used)| budget > 0 && u128::from(used) * 100 >= u128::from(budget) * 88);
    sample_commit(crate::host::coarse_ms()) < 2560 * MIB || shared_full
}

/// Effective idle timeout (ms) for host-RAM caches (staging buffers, loose
/// shadow windows), calibrated for `<= 32 GiB` hosts and OS commit headroom.
pub(crate) fn ram_idle_ms() -> u64 {
    let avail = headroom().or_else(crate::host::available_physical_ram);
    let Some(avail) = avail else {
        return 10_000;
    };
    if limited_host_ram() {
        if avail < 3 * GIB {
            2_000
        } else if avail < 6 * GIB {
            5_000
        } else {
            10_000
        }
    } else {
        crate::host::ram_idle_ms(Some(avail))
    }
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(
    bytes: u64,
    pressure: bool,
    critical: bool,
    limited: bool,
    staging: u64,
) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    /// Starved from 900 MiB left, until 1,200 MiB are again.
    #[test]
    fn starved_has_a_gap() {
        let budget = 7600 << 20;
        assert!(!super::next_starved(false, budget, 6600 << 20));
        assert!(super::next_starved(false, budget, 6800 << 20));
        assert!(super::next_starved(true, budget, 6600 << 20));
        assert!(!super::next_starved(true, budget, 6300 << 20));
        assert!(super::next_starved(false, budget, 7700 << 20));
        assert!(!super::next_starved(false, 0, 0));
    }

    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }

    #[test]
    fn arc_a580_8gb_ceilings_clamp_to_6_6_and_7_0_gib_minus_dwm_reserve() {
        // Typical Win10 Arc A580: 8192 MiB dedicated, 7329 MiB DXGI budget.
        // Soft stays <= 92% of DXGI budget (6742 MiB); hard clamps to DXGI - 256 MiB (7073 MiB).
        let (soft, hard) = compute_vram_ceilings(7329 * MIB, 8192 * MIB, None);
        assert_eq!(soft, (7329 * MIB / 100) * 92);
        assert_eq!(hard, (7329 - 256) * MIB);

        // When DXGI budget is generous (e.g. 7600 MiB), soft=6758 MiB and hard=7168 MiB.
        let (soft2, hard2) = compute_vram_ceilings(7600 * MIB, 8192 * MIB, None);
        assert_eq!(soft2, 6758 * MIB);
        assert_eq!(hard2, 7168 * MIB);

        // When DXGI budget is tight (e.g. 6800 MiB), soft caps at 92% (6256 MiB) while hard
        // stays at 6800 - 256 = 6544 MiB, preserving a ~288 MiB soft-to-hard hysteresis band.
        let (soft3, hard3) = compute_vram_ceilings(6800 * MIB, 8192 * MIB, None);
        assert_eq!(soft3, (6800 * MIB / 100) * 92);
        assert_eq!(hard3, (6800 - 256) * MIB);
        assert!(soft3 < hard3);

        // Explicit override still respects DXGI - 256 MiB safety margin.
        let (soft4, hard4) = compute_vram_ceilings(7329 * MIB, 8192 * MIB, Some(6400 * MIB));
        assert_eq!(hard4, 6400 * MIB);
        assert_eq!(soft4, (6400 * MIB / 100) * 94);

        // Tight Win10 DXGI budget (e.g. 5981 MiB on 8 GB Arc A580) with explicit 7168 MiB
        // override must not double-penalize soft below safe_dxgi = 5725 MiB.
        let (soft5, hard5) = compute_vram_ceilings(5981 * MIB, 8098 * MIB, Some(7168 * MIB));
        assert_eq!(hard5, (5981 - 256) * MIB);
        assert_eq!(soft5, (5981 - 256) * MIB);
    }

    #[test]
    fn raw_vram_overflow_triggers_critical_despite_pool_slack_with_hysteresis() {
        // Live A580 telemetry scenario: 8098 MiB VRAM, 7000 MiB DXGI budget, 256 MiB XeSS.
        let (soft, hard) = compute_vram_ceilings_for(7000 * MIB, 8098 * MIB, 256 * MIB, None);
        assert_eq!(soft, (7000 * MIB / 100) * 92); // 6440 MiB (92.0%)
        assert_eq!(hard, (7000 - 256) * MIB); // 6744 MiB (96.3%)

        // Even if fragmented pool/tile slack lowers `accounted` to 6360 MiB, physical DXGI
        // `raw_used = 7229 MiB >= hard` MUST trip `critical = true`!
        let (p1, c1) = next_vram_pressure(false, false, 7229 * MIB, 6360 * MIB, soft, hard);
        assert!(p1 && c1);

        // While dropping back down through the hysteresis band (6550 MiB, between soft & hard),
        // `critical` stays latched until raw_used clears below `soft` (6440 MiB).
        let (p2, c2) = next_vram_pressure(true, true, 6550 * MIB, 6450 * MIB, soft, hard);
        assert!(p2 && c2);

        // Once sparse heaps collapse and `raw_used` drops below `soft` (6350 MiB), `critical`
        // clears cleanly and does NOT re-trigger until `raw_used >= hard` (6744 MiB).
        let (p3, c3) = next_vram_pressure(true, true, 6350 * MIB, 6250 * MIB, soft, hard);
        assert!(p3 && !c3);
        let (p4, c4) = next_vram_pressure(true, false, 6600 * MIB, 6500 * MIB, soft, hard);
        assert!(p4 && !c4, "must not re-enter critical inside hysteresis band");
    }

    #[test]
    fn arc_a580_vram_keep_evicts_aggressively_past_soft_and_hard_ceilings() {
        let budget = 7500 * MIB;
        let vram = 8192 * MIB;
        // Below 95% of 6.6 GiB (~6.27 GiB): retain 60 s (no premature 5 s churn cliff).
        assert_eq!(vram_keep_for(budget, 5000 * MIB, vram, None), (60_000, u64::MAX));
        assert_eq!(vram_keep_for(budget, 6200 * MIB, vram, None), (60_000, u64::MAX));
        // Between 95% of soft (~6.27 GiB) and soft (6.6 GiB): 15 s gentle reclaim.
        let (ms_mid, bytes_mid) = vram_keep_for(budget, 6500 * MIB, vram, None);
        assert_eq!(ms_mid, 15_000);
        assert!(bytes_mid > 0);
        // Between soft (6.6 GiB) and hard (7.0 GiB): 5 s idle eviction.
        let (ms_high, bytes_high) = vram_keep_for(budget, 6900 * MIB, vram, None);
        assert_eq!(ms_high, 5_000);
        assert!(bytes_high > 0);
        // At/above 7.0 GiB hard ceiling: 1.5 s critical eviction.
        let (ms_crit, bytes_crit) = vram_keep_for(budget, 7200 * MIB, vram, None);
        assert_eq!(ms_crit, 1_500);
        assert!(bytes_crit > 0);
    }

    #[test]
    fn cpu_visible_vram_reservation_stays_within_overall_vram_ceiling() {
        let prev_vram = ADAPTER_VRAM_BYTES.swap(8192 * MIB, Ordering::Relaxed);
        let prev_used = CPU_VISIBLE_VRAM_BYTES.swap(0, Ordering::Relaxed);
        let prev_crit = VRAM_CRITICAL.swap(false, Ordering::Relaxed);

        // With plenty of room under 6.6 GiB soft ceiling, reservation succeeds.
        assert!(reserve_cpu_visible_vram(64 * MIB, Some([7500 * MIB, 4000 * MIB, 0, 0])));
        assert_eq!(cpu_visible_vram_used(), 64 * MIB);

        // If adding `bytes` would push total VRAM past 6.6 GiB soft ceiling, refuse!
        assert!(!reserve_cpu_visible_vram(64 * MIB, Some([7500 * MIB, 6720 * MIB, 0, 0])));
        assert_eq!(cpu_visible_vram_used(), 64 * MIB);

        // Release brings usage back to 0.
        release_cpu_visible_vram(64 * MIB);
        assert_eq!(cpu_visible_vram_used(), 0);

        note_cpu_visible_vram_alloc();
        note_cpu_visible_vram_fallback();
        let (live, peak, allocs, fallbacks) = cpu_visible_vram_stats();
        assert_eq!(live, 0);
        assert!(peak >= 64 * MIB);
        assert!(allocs >= 1);
        assert!(fallbacks >= 1);

        ADAPTER_VRAM_BYTES.store(prev_vram, Ordering::Relaxed);
        CPU_VISIBLE_VRAM_BYTES.store(prev_used, Ordering::Relaxed);
        VRAM_CRITICAL.store(prev_crit, Ordering::Relaxed);
    }

    #[test]
    fn dynamic_vram_ceilings_account_for_xess_and_do_not_clamp_12_to_16gb_cards() {
        // 8 GB Arc A580 with 256 MiB XeSS reserve keeps ~6.6 GiB / ~6.9 GiB target.
        let (soft_8g, hard_8g) =
            compute_vram_ceilings_for(7600 * MIB, 8192 * MIB, 256 * MIB, None);
        assert_eq!(soft_8g, (7936 * MIB / 100) * 85); // 6745 MiB (~6.59 GiB)
        assert_eq!(hard_8g, (7936 * MIB / 100) * 89); // 7063 MiB (~6.90 GiB)

        // 12 GB Arc B580 (12288 MiB dedicated, ~11400 MiB DXGI budget, 256 MiB XeSS):
        // scales dynamically well past 7 GiB instead of artificial 8 GB clamping.
        let (soft_12g, hard_12g) =
            compute_vram_ceilings_for(11_400 * MIB, 12_288 * MIB, 256 * MIB, None);
        assert_eq!(soft_12g, (12_032 * MIB / 100) * 88); // ~10.34 GiB
        assert_eq!(hard_12g, (12_032 * MIB / 100) * 92); // ~10.81 GiB
        assert!(hard_12g > 10 * GIB && hard_12g <= (11_400 - 256) * MIB);

        // 16 GB Arc A770 (16384 MiB dedicated, ~15400 MiB DXGI budget, 320 MiB XeSS):
        let (soft_16g, hard_16g) =
            compute_vram_ceilings_for(15_400 * MIB, 16_384 * MIB, 320 * MIB, None);
        assert_eq!(soft_16g, (16_064 * MIB / 100) * 88); // ~13.80 GiB
        assert_eq!(hard_16g, (16_064 * MIB / 100) * 92); // ~14.43 GiB
        assert!(hard_16g > 14 * GIB && hard_16g <= (15_400 - 256) * MIB);
    }

    #[test]
    fn pool_block_deferral_stays_distinct_from_staging_deferral() {
        let _ = take_staging_deferred();
        let _ = take_pool_block_deferred();
        note_pool_block_deferred();
        assert!(!take_staging_deferred());
        assert!(take_pool_block_deferred());
        assert!(!take_pool_block_deferred());
        LAST_POOL_GATE_MS.store(0, Ordering::Relaxed);
        assert!(!pool_gate_recently_blocked(2_000));
        note_pool_gate_blocked();
        assert!(pool_gate_recently_blocked(2_000));
        LAST_POOL_GATE_MS.store(0, Ordering::Relaxed);
    }

    #[test]
    fn emergency_pressure_checks_shared_gpu_memory_and_commit() {
        assert!(emergency_pressure(Some((4096 * MIB, 3605 * MIB)))); // >= 88%
        assert!(emergency_pressure(Some((1000 * MIB, 880 * MIB)))); // exact 88%
        let _ = emergency_pressure(Some((16_384 * MIB, 1024 * MIB)));
    }

    #[test]
    fn r1_drain_plan_triggers_above_soft_ignoring_sparse_holes_and_subtracts_only_pending() {
        let budget = 7600 * MIB;
        let dedicated = 8192 * MIB;
        let xess = 256 * MIB;
        let (soft, hard) = compute_vram_ceilings_for(budget, dedicated, xess, None);

        // Above `soft` with huge sparse holes (2 GiB) and usable_free (512 MiB):
        // physical drain MUST still activate, ignore holes, subtract ONLY `pending_reclaim`,
        // and NOT double-subtract `xess`.
        let physical_used = soft + 300 * MIB;
        let kept = 100 * MIB;
        let pending = 150 * MIB;
        let plan = drain_plan_for(
            budget,
            physical_used,
            kept,
            512 * MIB,
            pending,
            2048 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert_eq!(
            plan,
            DrainPlan {
                idle_ms: 2_500,
                target_bytes: 250 * MIB,
                drain: true,
                empties_only: false,
            }
        );

        // When pending_reclaim already covers `wanted - soft`, target_bytes clamps to 0.
        let covered = drain_plan_for(
            budget,
            physical_used,
            kept,
            0,
            500 * MIB,
            0,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert_eq!(
            covered,
            DrainPlan {
                idle_ms: 2_500,
                target_bytes: 0,
                drain: true,
                empties_only: false,
            }
        );

        // At/above `hard`, idle_ms drops to 1_000 ms.
        let crit = drain_plan_for(
            budget,
            hard + 50 * MIB,
            0,
            512 * MIB,
            20 * MIB,
            1024 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert_eq!(crit.idle_ms, 1_000);
        assert!(crit.drain && !crit.empties_only);
        assert_eq!(crit.target_bytes, (hard + 50 * MIB - soft) - 20 * MIB);

        // Between 80% and 100% of `soft` with high sparse holes >= threshold: empties_only activates.
        let eighty_five = (soft / 100) * 85;
        let evac = drain_plan_for(
            budget,
            eighty_five,
            0,
            0,
            0,
            100 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert_eq!(
            evac,
            DrainPlan {
                idle_ms: 5_000,
                target_bytes: 50 * MIB,
                drain: true,
                empties_only: true,
            }
        );
        let evac_capped = drain_plan_for(
            budget,
            eighty_five,
            0,
            0,
            0,
            200 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert_eq!(evac_capped.target_bytes, 64 * MIB);

        // Below 80% of `soft` or sparse_holes < threshold: falls back to non-drain keep plan.
        let low = drain_plan_for(
            budget,
            (soft / 100) * 79,
            0,
            0,
            0,
            200 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert!(!low.drain && !low.empties_only);
        let few_holes = drain_plan_for(
            budget,
            eighty_five,
            0,
            0,
            0,
            60 * MIB,
            64 * MIB,
            dedicated,
            xess,
            None,
        );
        assert!(!few_holes.drain && !few_holes.empties_only);
    }

    #[test]
    fn r1_drain_order_handles_mixed_size_tiers_whole_blocks_standalone_and_sparsest() {
        let block_sizes = [4 * MIB, 16 * MIB, 4 * MIB, 16 * MIB];
        // Block 0 (4 MiB): 1 MiB live, both 512 KiB candidates -> empties!
        // Block 1 (16 MiB): 2 MiB live, single 2 MiB candidate -> empties!
        // Block 2 (4 MiB): 2 MiB live (4/8 full), 1 MiB candidate -> partial.
        // Block 3 (16 MiB): 3 MiB live (1/8 full), 1 MiB candidate -> partial, sparser than Block 2!
        let live_by_block = [MIB, 2 * MIB, 2 * MIB, 3 * MIB];
        let c = |at, block, bytes, idle_ticks| DrainCandidate {
            at,
            block,
            bytes,
            idle_ticks,
        };
        let candidates = [
            c(1, Some(0), 512 << 10, 10),
            c(2, Some(0), 512 << 10, 20),
            c(3, Some(1), 2 * MIB, 5),
            c(4, None, 4 * MIB, 5),
            c(5, None, 2 * MIB, 30),
            c(6, Some(2), MIB, 100),
            c(7, Some(3), MIB, 50),
        ];

        let order = drain_order(&candidates, &live_by_block, &block_sizes, false);
        let ats: Vec<usize> = order.iter().map(|&(at, _)| at).collect();
        // Priority 0: Block 0 (1 MiB live, older first: 2 then 1), Block 1 (2 MiB live: 3);
        // Priority 1: standalone older first (5 then 4);
        // Priority 2: sparsest in eighths (Block 3 at 1/8 = 7, then Block 2 at 4/8 = 6).
        assert_eq!(ats, [2, 1, 3, 5, 4, 7, 6]);
        // Whole-block collapse credits proportional share of each tier's block size.
        assert_eq!(order[0].1, 2 * MIB);
        assert_eq!(order[1].1, 2 * MIB);
        assert_eq!(order[2].1, 16 * MIB);
        assert_eq!(order[3].1, 2 * MIB);
        assert_eq!(order[4].1, 4 * MIB);
        assert_eq!(order[5].1, MIB);
        assert_eq!(order[6].1, MIB);

        let empties = drain_order(&candidates, &live_by_block, &block_sizes, true);
        assert_eq!(empties, [(2, 2 * MIB), (1, 2 * MIB), (3, 16 * MIB)]);
    }
}
