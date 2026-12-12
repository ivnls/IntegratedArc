//! The title's streaming pool budget lowered (`VICTORY_STREAM_BUDGET_MB`),
//! with its own budget lent back while it holds its streaming pause.
//!
//! The title sizes its pool of streamed textures and geometry for a console
//! (`xmem_set_stream_budgets` at its graphics init: 6236 MB as a Series X,
//! 3977 MB as a Series S) and asks the system nothing. On the Meteor Lake
//! iGPU the layer keeps a copy of what lies in that pool (the view heap's
//! buffer passes hold it, run log 5.49), so the pool's growth to its console
//! size ran the card's memory out after ~50 minutes of play (5.47). A lower
//! budget is the title's own means to stream less: its fit lowers the level
//! caps of the lowest-priority owners of a category over its budget, so it
//! stops loading the levels the layer would drop anyway (textures here stop
//! at 128 or 256 px).
//!
//! The idea, the addresses and the loan are LARP-no-rtx v1.3.8's
//! (`larp-gpu/src/pager.rs` `lower_budget` and its loan; GPL-3.0-or-later,
//! as this project); LARP replaces the title's pager, this keeps it.
//!
//! - At the title's graphics init the budgets go from zero to the title's;
//!   a thread watching them lowers the pool's to the one asked for and each
//!   category's in the same ratio, before the first hand-out.
//! - While the title holds the game until the streaming around a point is in
//!   (its streaming pause, bit 1 of `g_sys_pause_q`), a pool full of what it
//!   may not give back is a deadlock it breaks into the debugger on (LARP
//!   #1523): there the pool's budget is the title's own.
//! - Out of the pause the budget goes back to the lowered one, never under
//!   the pool's use (so what was lent is repaid as the title gives back).
//!
//! The budget is written without the title's lock: an aligned eight-byte
//! store, which a hand-out reads whole, before or after.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The build these offsets are for (BLAKE3 of the executable).
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
/// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget` (eight bytes each),
/// `g_mem_stream_category_budgets` (ten of eight bytes) and `g_sys_pause_q`
/// (a byte), in the image (LARP's table for this build).
const USED: usize = 0x98D_26D8;
const BUDGET: usize = 0x9C3_E060;
const CATEGORIES: usize = 0x98D_26E0;
const CATEGORY_COUNT: usize = 10;
const PAUSE: usize = 0x744_6278;
/// The pause bit of a streaming wait (`STREAMING_PAUSE`).
const STREAMING_PAUSE: u8 = 1 << 1;
const K64: u64 = 64 << 10;

/// For the frame lines: the title's own budget, the lowered one, loans begun.
pub static STATE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn asked() -> Option<u64> {
    let mb = std::env::var("VICTORY_STREAM_BUDGET_MB").ok()?.trim().parse::<u64>().ok()?;
    (mb > 0).then_some((mb << 20) & !(K64 - 1))
}

pub fn install(blake3_hex: &str, base: usize) {
    let Some(asked) = asked() else { return };
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        tracing::warn!(hash = blake3_hex, "stream budget (VICTORY_STREAM_BUDGET_MB): no offsets for this build; the title's stays");
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("victory-stream-budget".into())
        .spawn(move || watch(base, asked));
    if let Err(e) = spawned {
        tracing::warn!(%e, "stream budget: no thread; the title's stays");
    }
}

fn read(at: usize) -> u64 {
    // SAFETY: an eight-byte-aligned counter in the title's mapped image.
    unsafe { (at as *const u64).read_volatile() }
}

fn write(at: usize, v: u64) {
    // SAFETY: as `read`; an aligned eight-byte store is whole to its readers.
    unsafe { (at as *mut u64).write_volatile(v) }
}

fn paused(base: usize) -> bool {
    // SAFETY: the title's pause byte in its mapped image.
    let byte = unsafe { ((base + PAUSE) as *const u8).read_volatile() };
    byte & STREAMING_PAUSE != 0
}

/// Each category's budget lowered in the ratio `asked / own`; what they
/// were and are, in MB.
fn lower_categories(base: usize, asked: u64, own: u64) -> (Vec<u64>, Vec<u64>) {
    // `VICTORY_STREAM_KEEP_CATEGORIES=1`: the categories keep the title's own
    // budgets, only the pool's is lowered (lowered in the same ratio, the
    // trees' models found no room and drew as stand-ins a few metres away).
    let keep = std::env::var("VICTORY_STREAM_KEEP_CATEGORIES").is_ok_and(|v| v.trim() == "1");
    let mut was = Vec::with_capacity(CATEGORY_COUNT);
    let mut now = Vec::with_capacity(CATEGORY_COUNT);
    for i in 0..CATEGORY_COUNT {
        let at = base + CATEGORIES + i * 8;
        let c = read(at);
        let lowered = if keep { c } else { ((u128::from(c) * u128::from(asked) / u128::from(own)) as u64) & !(K64 - 1) };
        write(at, lowered);
        was.push(c >> 20);
        now.push(lowered >> 20);
    }
    (was, now)
}

fn watch(base: usize, asked: u64) {
    let (used_at, budget_at) = (base + USED, base + BUDGET);
    // The title's init sets the budgets once; wait for it (a few minutes at
    // most: the menus come after it).
    let started = std::time::Instant::now();
    let own = loop {
        let own = read(budget_at);
        if own != 0 {
            break own;
        }
        if started.elapsed() > std::time::Duration::from_secs(600) {
            tracing::warn!("stream budget: the title set no pool budget in 10 minutes; nothing lowered");
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    };
    if asked >= own {
        tracing::info!(asked_mb = asked >> 20, title_mb = own >> 20, "stream budget: not below the title's, which stays");
        return;
    }
    let (was, now) = lower_categories(base, asked, own);
    write(budget_at, asked);
    let mut written = asked;
    STATE[0].store(own, Relaxed);
    STATE[1].store(asked, Relaxed);
    tracing::info!(
        title_mb = own >> 20,
        lowered_mb = asked >> 20,
        categories_mb = ?was,
        lowered_categories_mb = ?now,
        used_mb = read(used_at) >> 20,
        after_ms = started.elapsed().as_millis() as u64,
        "stream budget (VICTORY_STREAM_BUDGET_MB): the title's pool budget lowered"
    );
    let mut in_pause = false;
    let mut last_line = std::time::Instant::now();
    let mut peak = 0u64;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(50));
        let pause = paused(base);
        let used = read(used_at);
        peak = peak.max(used);
        let mut current = read(budget_at);
        if current != written && current == own && !pause {
            // The title set its budgets again (a new init): lowered again.
            let (_, now) = lower_categories(base, asked, own);
            tracing::info!(lowered_categories_mb = ?now, "stream budget: the title set its own budgets again; lowered again");
            current = own;
        }
        let target = if pause { own } else { asked.max(used.next_multiple_of(K64)).min(own) };
        // Out of the pause only ever down toward the lowered one (the title
        // gives back what was lent as it can); in it straight to its own.
        let next = if pause { target } else { target.min(current.max(asked)) };
        if next != current {
            write(budget_at, next);
        }
        written = next;
        if pause != in_pause {
            in_pause = pause;
            if pause {
                STATE[2].fetch_add(1, Relaxed);
            }
            tracing::info!(
                pause,
                used_mb = used >> 20,
                budget_mb = next >> 20,
                "stream budget: the title's streaming pause {}",
                if pause { "began: its own budget lent" } else { "ended: back toward the lowered one" }
            );
        }
        if last_line.elapsed() >= std::time::Duration::from_secs(30) {
            last_line = std::time::Instant::now();
            tracing::info!(
                used_mb = used >> 20,
                peak_mb = peak >> 20,
                budget_mb = read(budget_at) >> 20,
                lowered_mb = asked >> 20,
                pauses = STATE[2].load(Relaxed),
                "stream budget: the title's pool"
            );
        }
    }
}
