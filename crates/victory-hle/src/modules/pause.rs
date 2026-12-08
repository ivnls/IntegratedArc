//! `VICTORY_REST_SPINS=1`: a title thread that polls with `Sleep(0)` rests.
//!
//! The title waits for its frame in a loop around `Sleep(0)`. On the console that costs
//! nothing; on a PC whose CPU and GPU share one power budget it keeps a core at its highest
//! clock at the GPU's expense. Once a thread has called `Sleep(0)` over and over for
//! [`PATIENCE`], each further call sleeps a millisecond.
#![allow(non_snake_case)]

use std::cell::Cell;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// Short waits (a lock about to be let go) keep their `Sleep(0)`.
const PATIENCE: Duration = Duration::from_micros(200);
/// Calls further apart than this have work between them.
const GAP: Duration = Duration::from_micros(100);

/// A thread's run of `Sleep(0)` calls: when it began and when its last call returned.
#[derive(Clone, Copy)]
struct Run {
    began: Instant,
    last: Instant,
}

thread_local! {
    static RUN: Cell<Option<Run>> = const { Cell::new(None) };
}

/// The run that a call at `now` belongs to, and whether that call should rest.
fn next(run: Option<Run>, now: Instant) -> (Run, bool) {
    match run {
        Some(r) if now.duration_since(r.last) < GAP => (r, now.duration_since(r.began) > PATIENCE),
        _ => (Run { began: now, last: now }, false),
    }
}

pub extern "system" fn Sleep(ms: u32) {
    static ON: OnceLock<bool> = OnceLock::new();
    let sleep = host!("kernel32.dll", "Sleep": extern "system" fn(u32));
    if ms != 0 || !*ON.get_or_init(|| std::env::var("VICTORY_REST_SPINS").is_ok_and(|v| v.trim() == "1")) {
        return sleep(ms);
    }
    let (run, rest) = next(RUN.get(), Instant::now());
    sleep(rest.into());
    RUN.set(Some(Run { last: Instant::now(), ..run }));
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "pause",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![hle_export!(Sleep)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_long_run_of_calls_rests() {
        let start = Instant::now();
        let at = |us| start + Duration::from_micros(us);
        let (run, rest) = next(None, at(0));
        assert!(!rest);
        assert!(!next(Some(Run { last: at(150), ..run }), at(160)).1);
        assert!(next(Some(Run { last: at(290), ..run }), at(300)).1);
        // work between the calls: a new run
        assert!(!next(Some(Run { last: at(290), ..run }), at(900)).1);
    }
}
