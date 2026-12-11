//! Streamed resource physical chunks (`VICTORY_HOOK_STREAM_FINAL=1`):
//! tracks placement and release events from the title's streaming pager
//! so `crate::finals` skips redundant WriteWatch/memcpy refreshes on static chunks.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use crate::finals::{Class, Ended};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Windows {
    pub cpu: usize,
    pub size: usize,
    pub gpu: usize,
}

impl Windows {
    pub(crate) fn bound(&self, at: usize) -> usize {
        if at >= self.cpu && at - self.cpu < self.size {
            at - self.cpu + self.gpu
        } else {
            at
        }
    }
}

static WINDOWS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

fn windows() -> Option<Windows> {
    let w = Windows {
        cpu: WINDOWS[0].load(Relaxed),
        size: WINDOWS[1].load(Relaxed),
        gpu: WINDOWS[2].load(Relaxed),
    };
    (w.size != 0).then_some(w)
}

fn note_windows(w: Windows) {
    if WINDOWS[1].load(Relaxed) == w.size
        && WINDOWS[0].load(Relaxed) == w.cpu
        && WINDOWS[2].load(Relaxed) == w.gpu
    {
        return;
    }
    WINDOWS[0].store(w.cpu, Relaxed);
    WINDOWS[2].store(w.gpu, Relaxed);
    WINDOWS[1].store(w.size, Relaxed);
    tracing::info!(
        cpu = format_args!("{:#x}", w.cpu),
        gpu = format_args!("{:#x}", w.gpu),
        size = format_args!("{:#x}", w.size),
        "streamed chunks (VICTORY_HOOK_STREAM_FINAL=1): pager windows captured"
    );
}

/// Whether `[from, to)` lies in the streaming pager's windows (its CPU
/// window or the GPU one it is bound to).
pub(crate) fn in_pager(from: usize, to: usize) -> bool {
    windows().is_some_and(|w| {
        let inside = |base: usize| from >= base && to <= base + w.size;
        inside(w.cpu) || inside(w.gpu)
    })
}

pub(crate) fn alias(at: usize) -> Option<usize> {
    let w = windows()?;
    let bound = w.bound(at);
    (bound != at).then_some(bound)
}

pub fn placed(windows: Windows, chunks: &[(usize, usize)]) {
    note_windows(windows);
    for &(title, size) in chunks {
        if title == 0 || size == 0 {
            continue;
        }
        let start = windows.bound(title);
        let Some(end) = start.checked_add(size) else {
            continue;
        };
        crate::finals::make(Class::Streamed, start, end, title);
    }
}

pub fn released(windows: Windows, address: usize, size: usize, in_map: bool) {
    if address == 0 || size == 0 {
        return;
    }
    note_windows(windows);
    let start = windows.bound(address);
    let Some(end) = start.checked_add(size) else {
        return;
    };
    let why = if in_map { Ended::ReleasedInMap } else { Ended::Released };
    crate::finals::end(start, end, why);
}

pub fn filled(windows: Windows, memory: usize, len: usize) {
    if memory == 0 || len == 0 {
        return;
    }
    note_windows(windows);
    let start = windows.bound(memory);
    let Some(end) = start.checked_add(len) else {
        return;
    };
    crate::finals::make(Class::Streamed, start, end, memory);
}
