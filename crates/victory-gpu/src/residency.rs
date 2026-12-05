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

static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

static ADAPTER_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);
static VRAM_PRESSURED: AtomicBool = AtomicBool::new(false);
static VRAM_CRITICAL: AtomicBool = AtomicBool::new(false);
static VRAM_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
/// Live bytes allocated in CPU-Visible VRAM (counted inside the overall VRAM ceiling).
static CPU_VISIBLE_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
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

/// Pure helper computing `(soft_ceiling, hard_ceiling)` in bytes for a given
/// DXGI local budget, dedicated adapter VRAM, and optional explicit override.
///
/// On 8 GB class GPUs (Win10 DWM + driver reserve):
/// - Soft ceiling defaults to `6.6 GiB` (`6758 MiB`)
/// - Hard ceiling defaults to `7.0 GiB` (`7168 MiB`)
/// - Both are further clamped to `dxgi_budget - 256 MiB` when DXGI reports a budget.
pub(crate) fn compute_vram_ceilings(
    dxgi_budget: u64,
    dedicated_vram: u64,
    override_bytes: Option<u64>,
) -> (u64, u64) {
    let safe_dxgi = if dxgi_budget > 2 * DXGI_DWM_RESERVE {
        dxgi_budget.saturating_sub(DXGI_DWM_RESERVE)
    } else {
        dxgi_budget
    };
    if let Some(override_hard) = override_bytes {
        let hard = if safe_dxgi > 0 { override_hard.min(safe_dxgi) } else { override_hard };
        let soft = (override_hard / 100).saturating_mul(94);
        let soft = if safe_dxgi > 0 { soft.min(safe_dxgi) } else { soft };
        return (soft, hard);
    }
    if dedicated_vram > 0 && dedicated_vram <= CLASS_8GB_MAX {
        let soft = DEFAULT_8GB_SOFT_MIB * MIB;
        let hard = DEFAULT_8GB_HARD_MIB * MIB;
        if safe_dxgi > 0 {
            (soft.min(safe_dxgi), hard.min(safe_dxgi))
        } else {
            (soft, hard)
        }
    } else if safe_dxgi > 0 {
        // Larger GPUs (> 8.5 GiB): leave 256 MiB DWM headroom, soft at 90%.
        ((safe_dxgi / 100).saturating_mul(90), safe_dxgi)
    } else {
        (DEFAULT_8GB_SOFT_MIB * MIB, DEFAULT_8GB_HARD_MIB * MIB)
    }
}

/// Effective `(soft_ceiling, hard_ceiling)` in bytes for the active adapter.
pub(crate) fn vram_ceilings(dxgi_budget: u64) -> (u64, u64) {
    compute_vram_ceilings(
        dxgi_budget,
        ADAPTER_VRAM_BYTES.load(Ordering::Relaxed),
        configured_vram_ceiling(),
    )
}

/// Effective local VRAM budget used for texture admission (`min(soft, dxgi - 256 MiB)`).
pub(crate) fn effective_vram_soft_ceiling(dxgi_budget: u64) -> u64 {
    vram_ceilings(dxgi_budget).0
}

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
    if prev.saturating_add(bytes) > quota {
        CPU_VISIBLE_VRAM_BYTES.fetch_sub(bytes, Ordering::Relaxed);
        return false;
    }
    true
}

/// Releases a previously reserved CPU-Visible VRAM byte count.
pub(crate) fn release_cpu_visible_vram(bytes: u64) {
    let _ = CPU_VISIBLE_VRAM_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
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
    is_integrated() && crate::resource::KINDS[1].load(Ordering::Relaxed) < bytes
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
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

fn next_vram_pressure(was: bool, used: u64, soft_ceiling: u64, hard_ceiling: u64) -> (bool, bool) {
    if soft_ceiling == 0 || hard_ceiling == 0 {
        return (false, false);
    }
    let critical = used >= hard_ceiling;
    let enter = (soft_ceiling / 100).saturating_mul(92);
    let leave = (soft_ceiling / 100).saturating_mul(84);
    let pressured = if was { used >= leave } else { used >= enter } || critical;
    (pressured, critical)
}

/// Idle eviction policy `(idle_ms, max_evict_bytes)` calibrated for 8 GB VRAM
/// (`6.6 GiB` soft / `7.0 GiB` hard) vs larger cards.
pub(crate) fn vram_keep_for(
    dxgi_budget: u64,
    used: u64,
    dedicated_vram: u64,
    override_bytes: Option<u64>,
) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const KEPT_8GB_MS: u64 = 60_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 1_500;
    const CRITICAL_MS: u64 = 1_000;

    let (soft, hard) = compute_vram_ceilings(dxgi_budget, dedicated_vram, override_bytes);
    if soft == 0 || hard == 0 {
        return (IDLE_MS, u64::MAX);
    }
    if dedicated_vram > 0 && dedicated_vram <= CLASS_8GB_MAX {
        // 8 GB Arc A580: keep residency strictly below 6.6 / 7.0 GiB so VidMm never spills over PCIe.
        let warn_line = (soft / 100).saturating_mul(85); // ~5.6 GiB
        let target_line = (soft / 100).saturating_mul(80); // ~5.3 GiB
        if used < warn_line {
            (KEPT_8GB_MS, u64::MAX)
        } else if used < soft {
            (IDLE_MS, used.saturating_sub(target_line))
        } else if used < hard {
            (SHORT_MS, used.saturating_sub(target_line))
        } else {
            (CRITICAL_MS, used.saturating_sub(target_line))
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

pub(crate) fn vram_keep(dxgi_budget: u64, used: u64) -> (u64, u64) {
    vram_keep_for(
        dxgi_budget,
        used,
        ADAPTER_VRAM_BYTES.load(Ordering::Relaxed),
        configured_vram_ceiling(),
    )
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh(video_memory: Option<[u64; 4]>) {
    if let Some([dxgi_budget, used, ..]) = video_memory {
        let (soft, hard) = vram_ceilings(dxgi_budget);
        // H2 / change 6: what budget the card really reports, and the ceilings
        // this layer derives from it (iGPUs report a tiny dedicated slice).
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            tracing::info!(
                dxgi_budget_mib = dxgi_budget >> 20,
                vram_used_mib = used >> 20,
                dedicated_mib = ADAPTER_VRAM_BYTES.load(Ordering::Relaxed) >> 20,
                soft_ceiling_mib = soft >> 20,
                hard_ceiling_mib = hard >> 20,
                is_8gb_class = is_8gb_class(),
                "the card's local budget and the residency ceilings it sets"
            );
        });
        // Subtract immediately reusable free texture-pool space, matching
        // `resource::room()` so `vram_critical()` and `room()` never deadlock
        // in opposite states.
        let accounted = used.saturating_sub(crate::pool::texture_room());
        VRAM_HEADROOM.store(hard.saturating_sub(accounted), Ordering::Relaxed);
        let was_vram = vram_pressured();
        let (now_pressured, now_critical) = next_vram_pressure(was_vram, accounted, soft, hard);
        VRAM_CRITICAL.store(now_critical, Ordering::Relaxed);
        if now_pressured != was_vram {
            VRAM_PRESSURED.store(now_pressured, Ordering::Relaxed);
            if now_pressured {
                tracing::warn!(
                    frame = crate::frame::current(),
                    vram_used_mib = used >> 20,
                    vram_accounted_mib = accounted >> 20,
                    dxgi_budget_mib = dxgi_budget >> 20,
                    soft_ceiling_mib = soft >> 20,
                    hard_ceiling_mib = hard >> 20,
                    cpu_visible_vram_mib = cpu_visible_vram_used() >> 20,
                    game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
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
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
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
        let (soft, hard) = compute_vram_ceilings(7329 * MIB, 8192 * MIB, None);
        assert_eq!(soft, 6758 * MIB);
        // 7329 - 256 = 7073 MiB < 7168 MiB -> clamped to DXGI - 256 MiB!
        assert_eq!(hard, (7329 - 256) * MIB);

        // When DXGI budget is generous (e.g. 7600 MiB), hard ceiling stays at 7.0 GiB (7168 MiB).
        let (soft2, hard2) = compute_vram_ceilings(7600 * MIB, 8192 * MIB, None);
        assert_eq!(soft2, 6758 * MIB);
        assert_eq!(hard2, 7168 * MIB);

        // When DXGI budget is tight (e.g. 6800 MiB), both soft and hard clamp to 6800 - 256 = 6544 MiB.
        let (soft3, hard3) = compute_vram_ceilings(6800 * MIB, 8192 * MIB, None);
        assert_eq!(soft3, (6800 - 256) * MIB);
        assert_eq!(hard3, (6800 - 256) * MIB);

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
    fn arc_a580_vram_keep_evicts_aggressively_past_soft_and_hard_ceilings() {
        let budget = 7500 * MIB;
        let vram = 8192 * MIB;
        // Below 85% of 6.6 GiB (~5.6 GiB): retain 60 s.
        assert_eq!(vram_keep_for(budget, 5000 * MIB, vram, None), (60_000, u64::MAX));
        // Between 5.75 GiB and 6.6 GiB: 5 s idle eviction.
        let (ms_mid, bytes_mid) = vram_keep_for(budget, 6200 * MIB, vram, None);
        assert_eq!(ms_mid, 5_000);
        assert!(bytes_mid > 0);
        // Between 6.6 GiB and 7.0 GiB: 1.5 s eviction.
        let (ms_high, _) = vram_keep_for(budget, 6900 * MIB, vram, None);
        assert_eq!(ms_high, 1_500);
        // At/above 7.0 GiB hard ceiling: 1.0 s critical eviction.
        let (ms_crit, _) = vram_keep_for(budget, 7200 * MIB, vram, None);
        assert_eq!(ms_crit, 1_000);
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

        ADAPTER_VRAM_BYTES.store(prev_vram, Ordering::Relaxed);
        CPU_VISIBLE_VRAM_BYTES.store(prev_used, Ordering::Relaxed);
        VRAM_CRITICAL.store(prev_crit, Ordering::Relaxed);
    }
}
