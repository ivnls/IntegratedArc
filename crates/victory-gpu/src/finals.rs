//! Final ranges of title memory (`VICTORY_HOOK_STREAM_FINAL=1` and future `wcheap`):
//! bytes the title declared immutable until a matching release/lock/overwrite event.
//! Host shadow copies upload each final range once per generation and then skip
//! kernel WriteWatch queries, guard faults, and redundant memcpy refreshes.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Class {
    Streamed = 0,
    WcHeap = 1,
}

const CLASSES: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Ended {
    Replaced,
    Released,
    ReleasedInMap,
    CopiedBack,
    Written,
    LockOpened,
    BufferReleased,
    Allocated,
}

pub(crate) struct Final {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) generation: u64,
    pub(crate) class: Class,
    pub(crate) origin: usize,
}

static FINALS: RwLock<BTreeMap<usize, Arc<Final>>> = RwLock::new(BTreeMap::new());
static SPAN: [AtomicUsize; 2] = [AtomicUsize::new(usize::MAX), AtomicUsize::new(0)];
static GENERATION: AtomicU64 = AtomicU64::new(1);

// Per-class telemetry: [0]=made, [1]=alive, [2]=alive_bytes, [3]=skipped_bytes, [4]=uploaded_bytes, [5]=ended
static STATS: [[AtomicU64; 6]; CLASSES] =
    [[const { AtomicU64::new(0) }; 6], [const { AtomicU64::new(0) }; 6]];

fn finals() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<Final>>> {
    FINALS.read().unwrap_or_else(|e| e.into_inner())
}

fn finals_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<Final>>> {
    FINALS.write().unwrap_or_else(|e| e.into_inner())
}

#[inline]
pub(crate) fn touches(from: usize, to: usize) -> bool {
    from < to && from < SPAN[1].load(Relaxed) && to > SPAN[0].load(Relaxed)
}

fn overlapping(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> Vec<Arc<Final>> {
    let mut v: Vec<Arc<Final>> = map
        .range(..to)
        .rev()
        .take_while(|(_, f)| f.end > from)
        .map(|(_, f)| f.clone())
        .collect();
    v.reverse();
    v
}

fn end_in(map: &mut BTreeMap<usize, Arc<Final>>, from: usize, to: usize, _why: Ended) {
    let gone = overlapping(map, from, to);
    if gone.is_empty() {
        return;
    }
    for f in &gone {
        map.remove(&f.start);
        let c = f.class as usize;
        STATS[c][1].fetch_sub(1, Relaxed);
        STATS[c][2].fetch_sub((f.end - f.start) as u64, Relaxed);
        STATS[c][5].fetch_add(1, Relaxed);
    }
}

/// Whether a final range of class alive now overlaps `[from, to)`.
pub(crate) fn alive_over(class: Class, from: usize, to: usize) -> bool {
    touches(from, to) && overlapping(&finals(), from, to).iter().any(|f| f.class == class)
}

pub(crate) fn end(from: usize, to: usize, why: Ended) {
    if !touches(from, to) {
        return;
    }
    if overlapping(&finals(), from, to).is_empty() {
        return;
    }
    end_in(&mut finals_mut(), from, to, why);
}

pub(crate) fn end_origin(class: Class, origin: usize, _why: Ended) {
    if !touches(origin, usize::MAX) {
        return;
    }
    let mine = |map: &BTreeMap<usize, Arc<Final>>| -> Vec<usize> {
        map.range(origin..)
            .take_while(|(_, f)| f.class == class && f.origin == origin)
            .map(|(&start, _)| start)
            .collect()
    };
    if mine(&finals()).is_empty() {
        return;
    }
    let mut map = finals_mut();
    let starts = mine(&map);
    let c = class as usize;
    for s in starts {
        if let Some(f) = map.remove(&s) {
            STATS[c][1].fetch_sub(1, Relaxed);
            STATS[c][2].fetch_sub((f.end - f.start) as u64, Relaxed);
            STATS[c][5].fetch_add(1, Relaxed);
        }
    }
}

pub(crate) fn make(class: Class, start: usize, end: usize, origin: usize) -> u64 {
    if start >= end {
        return 0;
    }
    let generation = GENERATION.fetch_add(1, Relaxed);
    let mut map = finals_mut();
    end_in(&mut map, start, end, Ended::Replaced);
    map.insert(
        start,
        Arc::new(Final {
            start,
            end,
            generation,
            class,
            origin,
        }),
    );
    SPAN[0].fetch_min(start, Relaxed);
    SPAN[1].fetch_max(end, Relaxed);
    let c = class as usize;
    STATS[c][0].fetch_add(1, Relaxed);
    STATS[c][1].fetch_add(1, Relaxed);
    STATS[c][2].fetch_add((end - start) as u64, Relaxed);
    generation
}

/// Invalidates any final range overlapped by a layer write into title memory
/// `[at, at + len)` (including its streaming pager window-B alias).
pub(crate) fn written(at: usize, len: usize, copy_back: bool) {
    if len == 0 {
        return;
    }
    let why = if copy_back { Ended::CopiedBack } else { Ended::Written };
    let to = at.saturating_add(len);
    end(at, to, why);
    if let Some(bound) = crate::streamed::alias(at) {
        end(bound, bound.saturating_add(len), why);
    }
}

/// Per-shadow record of final ranges already copied at their current generation.
#[derive(Default)]
pub(crate) struct Held(Mutex<BTreeMap<usize, (u64, Vec<(usize, usize)>)>>);

impl Held {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<usize, (u64, Vec<(usize, usize)>)>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn mark(&self, f: &Final, a: usize, b: usize) {
        let mut held = self.lock();
        let entry = held.entry(f.start).or_insert_with(|| (f.generation, Vec::new()));
        if entry.0 != f.generation {
            return;
        }
        let parts = &mut entry.1;
        parts.push((a, b));
        parts.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::with_capacity(parts.len());
        for &(x, y) in parts.iter() {
            match joined.last_mut() {
                Some(last) if x <= last.1 => last.1 = last.1.max(y),
                _ => joined.push((x, y)),
            }
        }
        *parts = joined;
    }
}

fn missing(parts: &[(usize, usize)], a: usize, b: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = a;
    for &(x, y) in parts {
        if y <= at {
            continue;
        }
        if x >= b {
            break;
        }
        if x > at {
            out.push((at, x));
        }
        at = at.max(y);
        if at >= b {
            break;
        }
    }
    if at < b {
        out.push((at, b));
    }
    out
}

/// Brings `[from, to)` up to date across overlapping final ranges: copies each
/// uncached part once per generation via `copy` and returns `(plain_pieces, copied_bytes)`.
/// Returns `None` if no final range meets `[from, to)`.
pub(crate) fn refresh(
    held: &Held,
    from: usize,
    to: usize,
    mut copy: impl FnMut(usize, usize) -> usize,
) -> Option<(Vec<(usize, usize)>, usize)> {
    if !touches(from, to) {
        return None;
    }
    let list = overlapping(&finals(), from, to);
    if list.is_empty() {
        return None;
    }
    let mut plain = Vec::new();
    let mut upload: Vec<(usize, usize, &Arc<Final>)> = Vec::new();
    let mut skipped = [0usize; CLASSES];
    {
        let mut h = held.lock();
        h.retain(|&start, (generation, _)| {
            !(from <= start && start < to)
                || list.iter().any(|f| f.start == start && f.generation == *generation)
        });
        let mut at = from;
        for f in &list {
            let (a, b) = (f.start.max(from), f.end.min(to));
            if at < a {
                plain.push((at, a));
            }
            let entry = h.entry(f.start).or_insert_with(|| (f.generation, Vec::new()));
            if entry.0 != f.generation {
                *entry = (f.generation, Vec::new());
            }
            let wanted = missing(&entry.1, a, b);
            let taking: usize = wanted.iter().map(|r| r.1 - r.0).sum();
            skipped[f.class as usize] += (b - a).saturating_sub(taking);
            upload.extend(wanted.into_iter().map(|(x, y)| (x, y, f)));
            at = b;
        }
        if at < to {
            plain.push((at, to));
        }
    }
    let mut copied = 0usize;
    let mut uploaded = [0usize; CLASSES];
    for &(a, b, f) in &upload {
        let n = copy(a, b);
        copied += n;
        uploaded[f.class as usize] += b - a;
        held.mark(f, a, b);
    }
    for c in 0..CLASSES {
        if skipped[c] != 0 {
            STATS[c][3].fetch_add(skipped[c] as u64, Relaxed);
        }
        if uploaded[c] != 0 {
            STATS[c][4].fetch_add(uploaded[c] as u64, Relaxed);
        }
    }
    Some((plain, copied))
}

pub(crate) fn log_telemetry(frames: f64) {
    const NAMES: [&str; CLASSES] = ["streamed", "wcheap"];
    let f = frames.max(1.0);
    for (c, name) in NAMES.iter().enumerate() {
        let made = STATS[c][0].load(Relaxed);
        if made == 0 {
            continue;
        }
        let alive = STATS[c][1].load(Relaxed);
        let alive_mib = STATS[c][2].load(Relaxed) as f64 / (1024.0 * 1024.0);
        let skipped_mib = STATS[c][3].swap(0, Relaxed) as f64 / (1024.0 * 1024.0) / f;
        let uploaded_mib = STATS[c][4].swap(0, Relaxed) as f64 / (1024.0 * 1024.0) / f;
        let ended = STATS[c][5].load(Relaxed);
        tracing::info!(
            "finals ({name}): made={made} alive={alive} ({alive_mib:.1}MiB) ended={ended} skipped={skipped_mib:.2}MiB/f uploaded={uploaded_mib:.2}MiB/f"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_range_copies_once_then_skips_until_invalidated() {
        let base = 0x7000_0000_0000usize;
        let held = Held::default();
        make(Class::Streamed, base + 0x1000, base + 0x3000, base + 0x1000);
        // First refresh spanning [0x0000, 0x4000): uploads [0x1000, 0x3000), returns two plain ends.
        let mut calls = Vec::new();
        let (plain, copied) = refresh(&held, base, base + 0x4000, |a, b| {
            calls.push((a - base, b - base));
            b - a
        })
        .unwrap();
        assert_eq!(calls, vec![(0x1000, 0x3000)]);
        assert_eq!(copied, 0x2000);
        assert_eq!(plain, vec![(base, base + 0x1000), (base + 0x3000, base + 0x4000)]);
        // Second refresh: 0 bytes copied inside the final range.
        let mut calls2 = 0usize;
        let (plain2, copied2) = refresh(&held, base + 0x1000, base + 0x3000, |a, b| {
            calls2 += 1;
            b - a
        })
        .unwrap();
        assert_eq!(calls2, 0);
        assert_eq!(copied2, 0);
        assert!(plain2.is_empty());
        // Layer write invalidates it -> refresh returns None.
        written(base + 0x1800, 0x100, false);
        assert!(refresh(&held, base + 0x1000, base + 0x3000, |a, b| b - a).is_none());
    }
}
