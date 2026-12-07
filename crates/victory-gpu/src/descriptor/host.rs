//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;
use crate::turbo::{FastMap, FastSet};

/// Lock-free atomic bitset over a heap's title slots (one bit per slot).
/// Replaces `Mutex<BTreeSet<u32>>` / `Mutex<HashSet<u32>>` on `buffers` and
/// `changed` so parallel `sync_heaps` and recording threads never contend.
struct Slots(Vec<AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1u64 << (slot % 64), Ordering::AcqRel);
        }
    }

    /// Clears `slot` and returns whether it was set.
    fn remove(&self, slot: u32) -> bool {
        let bit = 1u64 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Ordering::Acquire) & bit != 0
                && bits.fetch_and(!bit, Ordering::AcqRel) & bit != 0
        })
    }

    fn collect_word(word_idx: usize, mut bits: u64, out: &mut Vec<u32>) {
        while bits != 0 {
            let slot = (word_idx as u32) * 64 + bits.trailing_zeros();
            bits &= bits - 1;
            out.push(slot);
        }
    }

    /// All set slot indices in ascending order.
    fn all(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            let v = bits.load(Ordering::Acquire);
            if v != 0 {
                Self::collect_word(n, v, &mut out);
            }
        }
        out
    }

    /// Takes and clears all set slot indices in ascending order.
    fn take(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Ordering::Acquire) != 0 {
                Self::collect_word(n, bits.swap(0, Ordering::AcqRel), &mut out);
            }
        }
        out
    }
}

/// The record (view index and generation) each slot was last made from,
/// protected by 512 striped locks with lock-free atomic reads (`shows_none`,
/// `mirror` fast path, parallel `sync_heaps`).
struct Made {
    keys: Vec<AtomicU64>,
    locks: [Mutex<()>; Self::LOCKS],
}

impl Made {
    const LOCKS: usize = 512;

    fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        Made {
            keys,
            locks: [const { Mutex::new(()) }; Self::LOCKS],
        }
    }

    /// Acquires the stripe lock protecting slot `index`.
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.locks[index as usize % Self::LOCKS]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(Ordering::Acquire))
    }

    /// Updates slot `index`'s key (caller holds `self.lock(index)`).
    #[inline]
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, Ordering::Release);
        }
    }
}

/// Retained host resources per descriptor slot, sharded into 256 independent
/// mutexes by 256-slot blocks so parallel `sync_heaps` chunks and recording
/// threads never serialize on one global lock, while contiguous dynamic-slot
/// releases touch only 1–2 shards.
struct KeptSlots {
    total: usize,
    shards: Box<[Mutex<Vec<Option<ID3D12Resource>>>]>,
}

impl KeptSlots {
    const SHARDS: usize = 256;

    fn new(total: usize) -> Self {
        let total_blocks = total.div_ceil(256);
        let shards = (0..Self::SHARDS)
            .map(|s| {
                let blocks = if s < total_blocks {
                    (total_blocks - 1 - s) / Self::SHARDS + 1
                } else {
                    0
                };
                Mutex::new(vec![None; blocks * 256])
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        KeptSlots { total, shards }
    }

    #[inline]
    fn loc(index: usize) -> (usize, usize) {
        let block = index >> 8;
        let shard = block & (Self::SHARDS - 1);
        let local = ((block >> 8) << 8) | (index & 0xff);
        (shard, local)
    }

    fn replace(&self, index: u32, resource: Option<ID3D12Resource>) -> Option<ID3D12Resource> {
        let idx = index as usize;
        if idx >= self.total {
            return None;
        }
        let (shard, local) = Self::loc(idx);
        let mut guard = self.shards[shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard
            .get_mut(local)
            .and_then(|slot| std::mem::replace(slot, resource))
    }

    fn is_some(&self, index: u32) -> bool {
        let idx = index as usize;
        if idx >= self.total {
            return false;
        }
        let (shard, local) = Self::loc(idx);
        let guard = self.shards[shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.get(local).is_some_and(Option::is_some)
    }

    #[cfg(feature = "diagnostics")]
    fn get_cloned(&self, index: u32) -> Option<ID3D12Resource> {
        let idx = index as usize;
        if idx >= self.total {
            return None;
        }
        let (shard, local) = Self::loc(idx);
        let guard = self.shards[shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.get(local).and_then(Option::clone)
    }

    fn take_range(&self, first: u32, n: u32) -> Vec<ID3D12Resource> {
        let start = (first as usize).min(self.total);
        let end = start.saturating_add(n as usize).min(self.total);
        if start >= end {
            return Vec::new();
        }
        let mut released = Vec::new();
        let mut cur = start;
        while cur < end {
            let block_end = ((cur >> 8) + 1) << 8;
            let chunk_end = end.min(block_end);
            let (shard, local_start) = Self::loc(cur);
            let local_end = local_start + (chunk_end - cur);
            let mut guard = self.shards[shard]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(slice) = guard.get_mut(local_start..local_end) {
                released.extend(slice.iter_mut().filter_map(Option::take));
            }
            cur = chunk_end;
        }
        released
    }
}

/// Safely reads the 12-byte `[tag, index, generation]` header of a title
/// descriptor slot via `ReadProcessMemory` so concurrent title unmap/remap
/// cannot raise `0xc0000005`.
#[inline]
fn read_slot_words(handle: u64) -> Option<[u32; 3]> {
    let mut raw = [0u8; 12];
    if !crate::host::read_into(handle as *const u8, &mut raw) {
        return None;
    }
    Some([
        u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
    ])
}

/// Whether `HostHeap::mirror` checks its lock-free `quick` mirror cache before
/// acquiring a `Made` stripe lock (`VICTORY_QUICK_MIRROR=0` disables for A/B).
fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUICK_MIRROR").is_none_or(|v| v != "0"))
}

/// Whether `sync_heaps` pre-skips kernel `ReadProcessMemory` on pages where
/// every slot is recently tabled and currently empty (`VICTORY_HEAP_SYNC_SKIP_TABLED=0`
/// disables for A/B).
fn sync_skip_tabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_SKIP_TABLED").is_none_or(|v| v != "0"))
}

/// Compact bitset ring allocator for dynamic shader-visible descriptor slots
/// (`0` = free, `1` = taken). Uses 32 KiB for `DYNAMIC = 262_144` slots.
struct DynamicRing {
    next: u32,
    cap: u32,
    free: u32,
    too_long: u32,
    words: Vec<u64>,
}

impl DynamicRing {
    fn new(cap: u32) -> Self {
        let word_count = (cap as usize).div_ceil(64);
        let mut words = vec![0u64; word_count];
        let rem = cap & 63;
        if rem != 0 {
            words[word_count - 1] = !0u64 << rem;
        }
        Self {
            next: 0,
            cap,
            free: cap,
            too_long: u32::MAX,
            words,
        }
    }

    fn scan(&self, start: u32, end: u32, min_n: u32, want_n: u32) -> Option<(u32, u32)> {
        let mut pos = start;
        while pos < end {
            let wi = (pos / 64) as usize;
            let bit = pos & 63;
            let ones = (self.words[wi] >> bit).trailing_ones();
            if ones >= 64 - bit {
                pos = ((wi as u32) + 1) * 64;
                continue;
            }
            pos += ones;
            if pos >= end {
                break;
            }
            let run_start = pos;
            let limit = end.min(run_start.saturating_add(want_n));
            while pos < limit {
                let w = (pos / 64) as usize;
                let b = pos & 63;
                let rem = (64 - b).min(limit - pos);
                let zeros = (self.words[w] >> b).trailing_zeros().min(rem);
                pos += zeros;
                if zeros < rem {
                    break;
                }
            }
            let run_len = pos - run_start;
            if run_len >= min_n {
                return Some((run_start, run_len));
            }
        }
        None
    }

    fn set_range(&mut self, first: u32, n: u32) {
        let mut pos = first;
        let end = first + n;
        while pos < end {
            let wi = (pos / 64) as usize;
            let b = pos & 63;
            let take = (64 - b).min(end - pos);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << b
            };
            self.words[wi] |= mask;
            pos += take;
        }
    }

    fn alloc_range(&mut self, min_n: u32, want_n: u32) -> Option<(u32, u32)> {
        if min_n == 0 || min_n > self.cap || self.free < min_n || min_n >= self.too_long {
            return None;
        }
        let want_n = want_n.max(min_n).min(self.cap);
        let found = self.scan(self.next, self.cap, min_n, want_n).or_else(|| {
            if self.next == 0 {
                None
            } else {
                let wrap_end = self.next.saturating_add(want_n.saturating_sub(1)).min(self.cap);
                self.scan(0, wrap_end, min_n, want_n)
            }
        });
        let Some((first, granted)) = found else {
            self.too_long = self.too_long.min(min_n);
            return None;
        };
        self.set_range(first, granted);
        self.free -= granted;
        self.next = (first + granted) % self.cap;
        Some((first, granted))
    }

    fn release(&mut self, first: u32, n: u32) -> u32 {
        let start = first.min(self.cap);
        let end = first.saturating_add(n).min(self.cap);
        let mut pos = start;
        let mut freed = 0u32;
        while pos < end {
            let wi = (pos / 64) as usize;
            let b = pos & 63;
            let take = (64 - b).min(end - pos);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << b
            };
            freed += (self.words[wi] & mask).count_ones();
            self.words[wi] &= !mask;
            pos += take;
        }
        if freed > 0 {
            self.free += freed;
            self.too_long = u32::MAX;
        }
        freed
    }
}

#[derive(Default)]
struct PendingPublish(crate::turbo::FastMap<u32, (u64, u32)>);

impl PendingPublish {
    fn mark(&mut self, index: u32, key: u64) {
        if key == 0 {
            return;
        }
        match self.0.entry(index) {
            std::collections::hash_map::Entry::Occupied(mut e) if e.get().0 == key => {
                e.get_mut().1 = e.get().1.saturating_add(1);
            }
            std::collections::hash_map::Entry::Occupied(mut e) => {
                *e.get_mut() = (key, 1);
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert((key, 1));
            }
        }
    }

    fn release(&mut self, index: u32, key: u64) -> bool {
        if key == 0 {
            return false;
        }
        match self.0.entry(index) {
            std::collections::hash_map::Entry::Occupied(mut e) if e.get().0 == key => {
                if e.get().1 <= 1 {
                    e.remove();
                } else {
                    e.get_mut().1 -= 1;
                }
                true
            }
            _ => false,
        }
    }

    fn matches(&self, index: u32, key: u64) -> bool {
        key != 0 && self.0.get(&index).is_some_and(|&(k, _)| k == key)
    }

    fn contains(&self, index: u32) -> bool {
        self.0.contains_key(&index)
    }

    fn clear(&mut self, index: u32) {
        self.0.remove(&index);
    }
}

pub(crate) struct HostHeap {
    /// Monotonic identity of this host heap instance (guards `release_dynamic`
    /// and per-recording table memoization against ABA heap address reuse).
    id: u64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// Lock-free mirror cache for settled slots (`0` while transitioning or null).
    quick: Vec<AtomicU64>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: KeptSlots,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<DynamicRing>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): a strictly write-only buffer of
    /// `SLOT_STRIDES_COUNT` dwords (CPU-Visible VRAM via `igdext64.dll` when
    /// ReBAR is active, else `D3D12_HEAP_TYPE_UPLOAD` fallback).
    strides: Option<crate::igdext::WriteOnlyMappedBuffer>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    /// Monotonic counter bumped whenever slots are added or made due in `textures`.
    queue_epoch: AtomicU64,
    /// Upload-order history of non-tabled bindless texture slots uploaded by
    /// `draw::heap_textures`. Under VRAM pressure, dead/stale/unmapped slots are
    /// reclaimed first; only under hard `!room` exhaustion are old live slots
    /// evicted, and those are recorded in `evicted_live` for automatic recovery.
    bindless_lru: Mutex<BindlessLru>,
    /// Live bindless slots evicted under hard `!room` pressure so they are
    /// re-queued into `textures` (`due`) as soon as VRAM room returns.
    evicted_live: Mutex<EvictedLive>,
    /// Records of the title's placed heap as [`crate::descriptor::sync_heaps`]
    /// last saw them (`count * step` bytes), allocated on first sync.
    copied: Mutex<Vec<u8>>,
    /// Bindless texture slots whose `CopyTextureRegion` upload is queued/in-flight
    /// on the GPU and whose live SRV publication is deferred until that GPU fence
    /// completes: `slot -> (descriptor_key, in_flight_count)`.
    pending_publish: Mutex<PendingPublish>,
    /// Slots of newly raw-copied `CONSTANT` / `PLACED` records waiting
    /// [`COPIED_GRACE`] frames before mirroring in case a draw table reads them.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// Slots whose placed texture memory was found unmapped, with `(key, first_seen_ms)`,
    /// so transient streaming moves wait [`AWAY_MS`] before unmaking the live descriptor.
    away: Mutex<FastMap<u32, (u64, u64)>>,
}

#[derive(Default)]
struct BindlessLru {
    /// Upload-order history `(slot_index, uploaded_frame, bytes)`.
    queue: std::collections::VecDeque<(u32, u64, u64)>,
    /// Latest `(uploaded_frame, bytes)` per tracked slot (deduplicates re-uploads).
    latest: FastMap<u32, (u64, u64)>,
    /// Optional `pool::TEXTURES` block index backing the slot's current `HostTexture`.
    blocks: FastMap<u32, u32>,
    /// Round-robin scan cursor for stale/unmapped reclamation.
    cursor: usize,
}

impl BindlessLru {
    fn compact(&mut self) {
        let latest = &self.latest;
        self.queue
            .retain(|&(slot, frame, bytes)| latest.get(&slot) == Some(&(frame, bytes)));
        if self.queue.is_empty() {
            self.cursor = 0;
        } else {
            self.cursor %= self.queue.len();
        }
    }
}

#[derive(Default)]
struct EvictedLive {
    queue: std::collections::VecDeque<u32>,
    set: FastSet<u32>,
}

impl EvictedLive {
    fn push(&mut self, index: u32) {
        if self.set.insert(index) {
            self.queue.push_back(index);
        }
    }

    fn pop_batch(&mut self, max_slots: usize) -> Vec<u32> {
        let n = max_slots.min(self.queue.len());
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let Some(slot) = self.queue.pop_front() else {
                break;
            };
            self.set.remove(&slot);
            out.push(slot);
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BindlessState {
    /// Host slot is already null (`made[index] == 0`).
    Unmade,
    /// Title descriptor no longer points to `made[index]`, view was retired, or
    /// another newer texture superseded this memory span in `Spans`.
    Stale { drop_from_queue: bool },
    /// Placed texture whose backing memory is currently unmapped (`mapped_bytes == 0`).
    Unmapped,
    /// Still live: title descriptor matches `made[index]`, view exists, and any
    /// placed texture memory is still mapped and owned.
    Live,
}

/// Title memory by the placed texture views that describe it: per texture
/// start address, its full-size end and the title slots holding a view of it.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where the
/// larger ones would be. Under [`Rule::Start`], what is there of a texture ends
/// where the next one starts, and only a texture starting within [`HEAD`] bytes
/// of an older one (or at the same start with another full length) makes it
/// stale. No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: FastMap<u32, u64>,
    /// The level each slot's view starts at, and where the memory of that and
    /// smaller levels ends ([`Spans::shows`]).
    first: FastMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes at full size, by resource description.
    sizes: FastMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address with
    /// another full length, or within the older one's first [`HEAD`] bytes
    /// (or the older within its own). A view that only reaches into the address
    /// range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (`VICTORY_STALE_TEXTURES=overlap`).
    Overlap,
    /// Never; a view that would clash under [`Rule::Overlap`] is left out of
    /// the spans instead (`VICTORY_STALE_TEXTURES=0`).
    Never,
}

/// The first bytes of a placed texture that are its own under [`Rule::Start`]:
/// the 4 KiB block its smallest levels share.
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource description
    /// `desc` takes at full size (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        const MAX_CACHED_SIZES: usize = 32_768;
        if self.sizes.len() >= MAX_CACHED_SIZES {
            self.sizes.clear();
        }
        *self
            .sizes
            .entry(*desc)
            .or_insert_with(|| crate::resource::placed_bytes(desc))
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to end
    /// where the next one starts: the last span that starts before `start`, if
    /// it reaches past it at full size, and every span that starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(at, _)| *at))
            .collect()
    }

    /// The starts of spans that clash with `[start, end)` under `self.rule`.
    fn clashing(&self, start: u64, end: u64) -> Vec<u64> {
        match self.rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        }
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`: the
    /// title wrote it now, so the slots whose views cannot be there with it
    /// ([`Rule`]) are stale: they are returned, and forgotten. Otherwise (a
    /// draw made the slot from what it held), and under [`Rule::Never`], a
    /// view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| {
            span.is_some_and(|s| s.0 == end)
        };
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        let clashing = self.clashing(start, end);
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    self.first.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start
            .entry(start)
            .or_insert_with(|| (end, Default::default()))
            .1
            .insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// What the spans say of a view of a texture in `[start, end)` in slot
    /// `index`, and the first span that speaks against it.
    fn claim(&self, index: u32, start: u64, end: u64) -> (Claim, Option<(u64, u64)>) {
        if self.by_slot.get(&index) == Some(&start)
            && self.by_start.get(&start).is_some_and(|s| s.0 == end)
        {
            return (Claim::Own, None);
        }
        let mut against: Vec<(u64, u64)> = Vec::new();
        for at in self.clashing(start, end) {
            if let Some(&(span_end, _)) = self.by_start.get(&at)
                && !(at == start && span_end == end)
            {
                against.push((at, span_end));
            }
        }
        match against.first() {
            None => (Claim::Free, None),
            Some(&span) if against.iter().all(|s| s.0 == start) => (Claim::SameStart, Some(span)),
            Some(&span) => (Claim::Other, Some(span)),
        }
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start
            .get(&start)
            .map(|span| span.1.iter().copied().collect())
            .unwrap_or_default()
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start
            .get(&start)?
            .1
            .iter()
            .filter_map(|slot| self.first.get(slot))
            .map(|&(first, _)| first)
            .min()
    }

    /// The first span that starts inside `[start, end)` past the first [`HEAD`]
    /// bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        let lo = start.saturating_add(HEAD);
        if lo >= end {
            return None;
        }
        self.by_start.range(lo..end).next().map(|(at, _)| *at)
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a write
    /// there: like [`Spans::slots_in`], but when a texture starts at `start`
    /// itself the one before it is left out (it ends where that one starts).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start
                .range(..start)
                .next_back()
                .filter(|(_, span)| span.0 > start)
                .map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }
}

/// Whose the memory of a texture view is, by [`Spans`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Claim {
    /// The slot's own.
    Own,
    /// No other texture's.
    Free,
    /// Another texture's that starts at the same address.
    SameStart,
    /// Another texture's.
    Other,
}

/// What the last whole look at the heap's placed texture views found
/// ([`HostHeap::texture_sweep`]): views; of them shown by their host slot;
/// in the queue; read through tables lately; without memory; then the ones
/// with memory that nothing brings up to date, by [`Claim`] (own, free,
/// same start, other), and of all those the ones whose host slot shows
/// another view. And since the start: the ones put back into the queue.
pub(crate) static SWEPT: [std::sync::atomic::AtomicU64; 11] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// A look at the heap under way: the next slot, what it counted, and when
/// (milliseconds) it went on last.
static SWEEP: Mutex<(u32, [u64; 10], u64)> = Mutex::new((0, [0; 10], 0));

static SPANS_HEAPS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static RESHOWN_PENDING: AtomicU64 = AtomicU64::new(0);
static REMAPPED_PENDING: AtomicU64 = AtomicU64::new(0);
static PAGE_WRITTEN_PENDING: AtomicU64 = AtomicU64::new(0);
static WAITING_LEVELS: Mutex<std::collections::BTreeMap<u64, u64>> =
    Mutex::new(std::collections::BTreeMap::new());

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title has
/// them mapped; `crate::watch::title_memory_written`), since a texture pass
/// last took the ranges ([`page_written`]).
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: ranges kept for a pass; ranges dropped because no pass
/// took them; slots of placed textures that held bytes of them when a pass
/// took them; of those, slots uploaded before the write.
#[allow(dead_code)]
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its slots.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at, at + len)`:
/// placed textures there changed with no descriptor written and nothing mapped.
/// Kept for the next texture pass ([`HostHeap::texture_slots_page_written`]);
/// locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    PAGE_WRITTEN_PENDING.fetch_add(1, Ordering::Release);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

pub(crate) fn placed_mip_hint(start: u64, end: u64) -> (Option<u32>, bool) {
    let heaps: Vec<std::sync::Arc<Mutex<Spans>>> = {
        let mut reg = SPANS_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        reg.retain(|w| w.strong_count() > 0);
        reg.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    let mut min_first: Option<u32> = None;
    let mut has_next = false;
    for s in &heaps {
        let g = s.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = g.first_viewed(start) {
            min_first = Some(min_first.map_or(f, |cur| cur.min(f)));
        }
        if !has_next && g.next_start(start, end).is_some() {
            has_next = true;
        }
    }
    (min_first, has_next)
}

pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps: Vec<std::sync::Arc<Mutex<Spans>>> = {
        let mut reg = SPANS_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        reg.retain(|w| w.strong_count() > 0);
        reg.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    heaps
        .iter()
        .filter_map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps: Vec<std::sync::Arc<Mutex<Spans>>> = {
        let mut reg = SPANS_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        reg.retain(|w| w.strong_count() > 0);
        reg.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    heaps
        .iter()
        .filter_map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

pub(crate) fn levels_changed(start: u64) {
    if start != 0 {
        RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
        RESHOWN_PENDING.fetch_add(1, Ordering::Release);
    }
}

#[inline]
pub(crate) fn has_remapped_or_reshown() -> bool {
    RESHOWN_PENDING.load(Ordering::Acquire) != 0
        || REMAPPED_PENDING.load(Ordering::Acquire) != 0
        || PAGE_WRITTEN_PENDING.load(Ordering::Acquire) != 0
        || OVERFLOWED.load(Ordering::Relaxed)
}

pub(crate) fn levels_waiting(start: u64) {
    if start != 0 {
        WAITING_LEVELS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(start)
            .or_insert_with(|| crate::host::moment().max(1));
    }
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// More ranges came than [`REMAPPED`] keeps: the next texture pass looks
/// at every placed slot once instead ([`HostHeap::texture_slots_remapped`]).
static OVERFLOWED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never; `VICTORY_STALE_TEXTURES=overlap`:
/// wherever their spans overlap.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 20;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    REMAPPED_PENDING.fetch_add(1, Ordering::Release);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the ranges go, and the next pass looks at every placed slot. Lost,
        // a texture streamed in there stayed stale or null for the run.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        OVERFLOWED.store(true, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Coalesces overlapping or touching `[start, end)` ranges so `Spans::slots_in`
/// is queried once per merged span instead of thousands of duplicate page notices
/// (`klbf-lab` `e77a7d9`).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a draw's table slot stays skipped by raw heap sync (`sync_heaps`).
const COPIED_FRAMES: u32 = 8;

/// Frames newly raw-copied `CONSTANT` / `PLACED` records wait before mirroring
/// in case a draw's descriptor table reads them first.
const COPIED_GRACE: u64 = 4;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static LAST_ACTIVE_DUE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn last_active_due() -> u64 {
    LAST_ACTIVE_DUE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: FastMap<u32, Waiting>,
    writes: u64,
}

/// Collected due slots from [`TextureQueue::due_and_census`] so sorting runs
/// outside the `textures` mutex.
#[derive(Default)]
struct Due {
    oldest_due: Option<(u64, u32)>,
    /// Unmapped retries (`looks > 0`, not uploaded yet, not post-upload recheck).
    again: Vec<(u64, u32, u64)>,
    /// Post-upload fingerprint rechecks (`checked.0 != 0`).
    recheck: Vec<(u64, u32, u64)>,
    /// Fresh writes never looked at yet (`looks == 0 && mapped == 0 && checked.0 == 0`).
    fresh: Vec<(u64, u32, u64)>,
    /// Textures mapped in part (mip levels still arriving, `mapped > 0`).
    urgent: Vec<(u64, u32, u64)>,
}

/// `KLBF_TEX_FIFO=0` switches retry/partly ordering from oldest-due-first to
/// newest-write-first for A/B testing, while keeping `again + recheck` probes
/// interleaved (1 per 3 fresh, `<= 25%`) so `fresh` slots always drain every frame.
fn tex_fifo(default: bool) -> bool {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ON.get_or_init(|| std::env::var_os("KLBF_TEX_FIFO").map(|v| v == "1"))
        .unwrap_or(default)
}

impl Due {
    fn push_with(&mut self, index: u32, w: &Waiting, fifo: bool) {
        if w.checked.0 != 0 {
            self.recheck
                .push((if fifo { w.due } else { w.written }, index, w.write));
        } else if w.mapped > 0 {
            self.urgent
                .push((if fifo { w.due } else { w.written }, index, w.write));
        } else if w.looks > 0 {
            self.again
                .push((if fifo { w.due } else { w.written }, index, w.write));
        } else {
            self.fresh.push((w.written, index, w.write));
        }
    }

    /// Returns `(slot, write, is_probe)` ordered so `fresh` slots always drain
    /// even under heavy unmapped-retry (`again`) or `RECHECK_FRAMES` (`recheck`)
    /// backlogs, regardless of `KLBF_TEX_FIFO`.
    fn order_with_flags(self, max: usize, fifo: bool) -> Vec<(u32, u64, bool)> {
        let Due {
            mut again,
            mut recheck,
            mut fresh,
            mut urgent,
            ..
        } = self;
        // By the number of the write, counted over the run.
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        let oldest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| a.2.cmp(&b.2);
        let oldest_due_first =
            |a: &(u64, u32, u64), b: &(u64, u32, u64)| (a.0, a.2).cmp(&(b.0, b.2));
        let mut turns = Vec::with_capacity(fresh.len().min(max));
        if fresh.len() > max && max > 0 {
            let top = max.div_ceil(2);
            let bot = max - top;
            fresh.select_nth_unstable_by(top, newest_first);
            let (newest, rest) = fresh.split_at_mut(top);
            newest.sort_unstable_by(newest_first);
            let oldest = if bot > 0 {
                if rest.len() > bot {
                    rest.select_nth_unstable_by(bot, oldest_first);
                }
                let slice = &mut rest[..bot];
                slice.sort_unstable_by(oldest_first);
                slice
            } else {
                &mut rest[..0]
            };
            for i in 0..top {
                turns.push((newest[i].1, newest[i].2, false));
                if i < oldest.len() {
                    turns.push((oldest[i].1, oldest[i].2, false));
                }
            }
        } else {
            fresh.sort_unstable_by(newest_first);
            let (mut new, mut old) = (0, fresh.len());
            while new < old {
                turns.push((fresh[new].1, fresh[new].2, false));
                new += 1;
                if new < old {
                    old -= 1;
                    turns.push((fresh[old].1, fresh[old].2, false));
                }
            }
        }
        let had_fresh = !turns.is_empty();
        // Partly-mapped textures first, reserving half the batch for `fresh` when present.
        let urgent_cap = if had_fresh {
            max.saturating_sub(turns.len().min(max / 2))
        } else {
            max
        };
        let probe_limit = if had_fresh {
            (max / 4).max(1)
        } else {
            max
        };
        fn select_sort(
            v: &mut Vec<(u64, u32, u64)>,
            limit: usize,
            cmp: impl Fn(&(u64, u32, u64), &(u64, u32, u64)) -> std::cmp::Ordering,
        ) {
            if limit == 0 {
                v.clear();
                return;
            }
            if v.len() > limit {
                v.select_nth_unstable_by(limit, &cmp);
                v.truncate(limit);
            }
            v.sort_unstable_by(cmp);
        }
        if fifo {
            select_sort(&mut urgent, urgent_cap, oldest_due_first);
            select_sort(&mut again, probe_limit, oldest_due_first);
            select_sort(&mut recheck, probe_limit.saturating_sub(again.len()), oldest_due_first);
        } else {
            select_sort(&mut urgent, urgent_cap, newest_first);
            select_sort(&mut again, probe_limit, newest_first);
            select_sort(&mut recheck, probe_limit.saturating_sub(again.len()), newest_first);
        }
        let mut order: Vec<(u32, u64, bool)> = urgent
            .into_iter()
            .take(urgent_cap)
            .map(|(_, index, write)| (index, write, false))
            .collect();
        // Interleave background probes (`again` before `recheck`) at 1 per 3 fresh (`<= 25%`)
        // in BOTH FIFO and newest-first modes so retries/rechecks can never starve fresh slots.
        let mut probes = again
            .into_iter()
            .chain(recheck)
            .map(|(_, index, write)| (index, write, true));
        let mut fresh_iter = turns.into_iter();
        let mut probes_emitted = 0usize;
        loop {
            let mut any = false;
            if probes_emitted < probe_limit
                && let Some(p) = probes.next()
            {
                order.push(p);
                probes_emitted += 1;
                any = true;
            }
            for x in fresh_iter.by_ref().take(3) {
                order.push(x);
                any = true;
            }
            if !any || order.len() >= max {
                break;
            }
        }
        order.truncate(max);
        order
    }

    #[cfg(test)]
    fn order_with(self, max: usize, fifo: bool) -> Vec<(u32, u64)> {
        self.order_with_flags(max, fifo)
            .into_iter()
            .map(|(index, write, _)| (index, write))
            .collect()
    }
}

impl TextureQueue {
    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.slots.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    fn remove(&mut self, index: u32) {
        self.slots.remove(&index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them.
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        self.due_with(frame, max, tex_fifo(false))
    }

    #[cfg(test)]
    fn due_with(&self, frame: u64, max: usize, fifo: bool) -> Vec<(u32, u64)> {
        let mut due = Due::default();
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.due <= frame) {
            due.push_with(index, w, fifo);
        }
        due.order_with(max, fifo)
    }

    /// Fresh/ready slots actively due for upload now or next frame, excluding
    /// unmapped-memory retry backlogs (`looks > 0`), post-upload fingerprint
    /// rechecks (`checked.0 != 0`), and future `TABLED_GRACE` writes so bloated
    /// unmapped retries cannot starve `texture_sweep` `Claim::Free` recovery.
    fn active_len(&self, frame: u64) -> usize {
        self.slots
            .values()
            .filter(|w| {
                w.checked.0 == 0 && w.looks == 0 && w.due <= frame.saturating_add(1)
            })
            .count()
    }

    /// Single-pass scan collecting both due slots (unsorted) and queue census
    /// so the `textures` mutex is released before sorting.
    fn due_and_census(&self, frame: u64, want_due: bool, fifo: bool) -> (Due, [u64; 5]) {
        let mut due = Due::default();
        let diagnose = want_due && crate::profiler::stream_diag();
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        for (&index, w) in &self.slots {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
                if want_due {
                    if diagnose && due.oldest_due.is_none_or(|old| (w.due, index) < old) {
                        due.oldest_due = Some((w.due, index));
                    }
                    due.push_with(index, w, fifo);
                }
            }
        }
        (due, c)
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.slots.remove(&index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.slots.insert(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0) });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    #[cfg(test)]
    fn census(&self, frame: u64) -> [u64; 5] {
        self.due_and_census(frame, false, false).1
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (
                b.StructureByteStride,
                b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
                d.Format.0 as u32,
            )
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (
                b.StructureByteStride,
                b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
                d.Format.0 as u32,
            )
        }
    })
}

/// Bytes per element and typed integer format bits of a buffer view, decoded
/// in a single pass over the view descriptor; `(None, 0)` if not a buffer view.
fn view_stride_and_kind(view: &View) -> (Option<u32>, u32) {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let Some((stride, raw, format)) = view_elements(view) else {
        return (None, 0);
    };
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let kind = if stride == 0 && !raw {
        match format {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        }
    } else {
        0
    };
    (Some(bytes), kind)
}

#[cfg(test)]
fn view_kind(view: &View) -> u32 {
    view_stride_and_kind(view).1
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, structured views on a
/// multiple of 16 (turned raw via [`raw_window`]) or of `stride`, and typed
/// views on a multiple of `element`.
fn off_elements(offset: u64, stride: u32, raw: bool, element: u64) -> bool {
    if raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the
/// one its buffer has, or one of the view's own bytes ([`off_elements`]).
fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> std::sync::Arc<crate::shadow::Shadow> {
    if shadow.fed() {
        return shadow;
    }
    let Some(offset) = shadow.offset_in(start).map(|_| shadow.offset(start)) else {
        return shadow;
    };
    if !view_bytes() {
        return shadow;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    if !off_elements(offset, stride, raw, element) {
        return shadow;
    }
    crate::shadow::exact(start, len).unwrap_or(shadow)
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

fn view_count(portable: bool, requested: Option<u32>, fits: impl Fn(u32) -> bool) -> u32 {
    let max = if portable { PORTABLE_VIEWS } else { UNCAPPED_VIEWS };
    if let Some(count) = requested.map(|v| v.clamp(DYNAMIC + 1, max))
        && fits(count)
    {
        count
    } else if !portable && fits(max) {
        max
    } else {
        PORTABLE_VIEWS
    }
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let requested = std::env::var("VICTORY_VIEW_LIMIT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok());
        let views = view_count(host.is_arc_a580(), requested, fits);
        tracing::info!(
            views,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// Minimum free dynamic descriptor slots observed since the last telemetry
/// reset (`[0]`, `u32::MAX` if none asked) and the heap's total dynamic cap (`[1]`).
pub(crate) static DYNAMIC_LOW: [AtomicU32; 2] = [AtomicU32::new(u32::MAX), AtomicU32::new(0)];

/// Monotonic epoch bumped whenever dynamic descriptor slots are actually
/// returned to any `HostHeap` ring.
static DYNAMIC_RELEASED_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Current dynamic-slot release epoch.
pub(crate) fn dynamic_released_epoch() -> u64 {
    DYNAMIC_RELEASED_EPOCH.load(Ordering::Acquire)
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        let extra = if sampler { 0 } else { DYNAMIC };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`); a sampler heap always backs 2048 slots with a
        // null sentinel at 2047 matching `victory-shader`'s `umin(index, 2047)`.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            2047
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let (heap, count, size) = if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, sampler, "host descriptor heap capped at {size}; slots past it read a null slot");
                null - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        crate::host::name(&heap, || if sampler { "sampler heap".to_owned() } else { "view heap".to_owned() });
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::indexed_slots()) * 4;
                let buffer = host.write_only_gpu_buffer(bytes)?;
                buffer.zero_range(0, bytes as usize);
                crate::host::name(buffer.resource(), || {
                    "element strides by view heap slot".to_owned()
                });
                Some(buffer)
            })
            .flatten();
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let h = HostHeap {
            id,
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            made: Made::new(count as usize),
            quick: (0..count).map(|_| AtomicU64::new(0)).collect(),
            kept: KeptSlots::new((count + extra) as usize),
            next: Mutex::new(DynamicRing::new(extra)),
            free: AtomicU32::new(extra),
            too_long: AtomicU32::new(u32::MAX),
            strides,
            buffers: Slots::new(if sampler { 0 } else { count as usize }),
            changed: Slots::new(if sampler { 0 } else { count as usize }),
            textures: Mutex::default(),
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::new(Mutex::new(Spans {
                    rule: stale_rule(),
                    ..Default::default()
                }));
                if !sampler {
                    SPANS_HEAPS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            queue_epoch: AtomicU64::new(1),
            bindless_lru: Mutex::default(),
            evicted_live: Mutex::default(),
            copied: Mutex::default(),
            pending_publish: Mutex::default(),
            waiting: Mutex::default(),
            away: Mutex::default(),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// Total dynamic descriptor slots available on this heap (`0` for sampler heaps).
    pub(crate) fn dynamic_cap(&self) -> u32 {
        if self.sampler { 0 } else { self.dynamic }
    }

    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release_batch`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        self.dynamic_slab(n, n).map(|(first, _)| first)
    }

    /// Up to `want_n` (and at least `min_n`) consecutive free dynamic slots,
    /// returning `(first_slot_index, granted_count)`. Never refuses if at least
    /// `min_n` consecutive slots exist anywhere in `0..self.dynamic`.
    pub(crate) fn dynamic_slab(&self, min_n: u32, want_n: u32) -> Option<(u32, u32)> {
        if self.sampler || min_n == 0 || min_n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= min_n
            && min_n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let (found, free_now) = if enough {
            let mut ring = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let res = ring.alloc_range(min_n, want_n);
            self.free.store(ring.free, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(ring.too_long, std::sync::atomic::Ordering::Relaxed);
            (res, ring.free)
        } else {
            (None, self.free.load(std::sync::atomic::Ordering::Relaxed))
        };
        DYNAMIC_LOW[0].fetch_min(free_now, std::sync::atomic::Ordering::Relaxed);
        DYNAMIC_LOW[1].store(self.dynamic, std::sync::atomic::Ordering::Relaxed);
        let Some((first, granted)) = found else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n = min_n, "no free dynamic descriptor slots: a table is not made"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        Some((self.count + first, granted))
    }

    /// Returns an untouched dynamic slab tail `[first, first + n)` back to the
    /// ring immediately (slots were never written or exposed to the GPU).
    pub(crate) fn release_unused(&self, first: u32, n: u32) {
        if n == 0 {
            return;
        }
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        if at >= self.dynamic {
            return;
        }
        let freed = {
            let mut ring = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let freed = ring.release(at, n.min(self.dynamic - at));
            if freed > 0 {
                self.free.store(ring.free, std::sync::atomic::Ordering::Release);
                self.too_long.store(ring.too_long, std::sync::atomic::Ordering::Release);
            }
            freed
        };
        if freed > 0 {
            DYNAMIC_RELEASED_EPOCH.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.gpu_va())
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| s.resource())
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number and whether it is a background probe (`again` or
    /// `recheck`), in the order to serve them, plus the queue's census.
    pub(crate) fn texture_slots_due_classified(
        &self,
        frame: u64,
        max: usize,
    ) -> (Vec<(u32, u64, bool)>, [u64; 5]) {
        let fifo = tex_fifo(true);
        #[cfg(feature = "xess")]
        let max = if fifo {
            max.saturating_sub(crate::xess::sr::reserved_descriptors())
        } else {
            max
        };
        let diag = crate::profiler::stream_diag();
        let before = diag.then(std::time::Instant::now);
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        let acquired = diag.then(std::time::Instant::now);
        let (due, census) = textures.due_and_census(frame, max > 0, fifo);
        drop(textures);
        LAST_ACTIVE_DUE.store((due.fresh.len() + due.urgent.len()) as u64, Ordering::Relaxed);
        let scanned = diag.then(std::time::Instant::now);
        if diag {
            let (overdue, slot) = due.oldest_due.map_or((0, 0), |(at, slot)| (frame - at, u64::from(slot)));
            for (counter, value) in crate::draw::STREAM_QUEUE.iter().zip([
                due.fresh.len() as u64, due.again.len() as u64, due.recheck.len() as u64,
                due.urgent.len() as u64, overdue, slot,
            ]) {
                counter.store(value, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let ordered = if max == 0 { Vec::new() } else { due.order_with_flags(max, fifo) };
        if let (Some(before), Some(acquired), Some(scanned)) = (before, acquired, scanned) {
            use crate::profiler::{add, Metric};
            add(Metric::StreamLockUs, (acquired-before).as_micros() as u64);
            add(Metric::StreamScanUs, (scanned-acquired).as_micros() as u64);
            add(Metric::StreamSortUs, scanned.elapsed().as_micros() as u64);
        }
        (ordered, census)
    }

    #[cfg(test)]
    fn texture_slots_due_with_budget(&self, frame: u64, max: usize, fifo: bool) -> (Vec<(u32, u64)>, [u64; 5]) {
        let (due, census) = {
            let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            textures.due_and_census(frame, max > 0, fifo)
        };
        (if max == 0 { Vec::new() } else { due.order_with(max, fifo) }, census)
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. After ranges were dropped ([`OVERFLOWED`]) it
    /// makes every placed slot due, once. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        let mut ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        REMAPPED_PENDING.store(0, Ordering::Release);
        // Taken once: the flag is set again only by another overflow.
        let all = OVERFLOWED.swap(false, Relaxed);
        if ranges.is_empty() && !all {
            return 0;
        }
        if !all {
            join(&mut ranges);
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            if all {
                placed.by_slot.keys().copied().collect()
            } else {
                ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
            }
        };
        if all {
            tracing::info!("remapped ranges overflowed: full rescan of {} slots", slots.len());
        }
        slots.sort_unstable();
        slots.dedup();
        // A table's slot waits for its draw, as a write of it does: the
        // draw takes it out again. Left out altogether, a slot that shaders
        // also pick by index kept what it showed before.
        let lately: Vec<bool> = slots.iter().map(|&slot| self.tabled_lately(slot, frame)).collect();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for (&slot, lately) in slots.iter().zip(lately) {
            textures.changed(slot, frame, frame + if lately { TABLED_GRACE } else { 1 });
        }
        if !slots.is_empty() {
            self.queue_epoch.fetch_add(1, Relaxed);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Takes ranges of title memory written behind the guards' back ([`page_written`])
    /// and finds placed-texture slots holding bytes of them ([`Spans::slots_holding`]).
    /// Counted always; makes previously uploaded slots due again [`PAGE_WRITE_AFTER`]
    /// frames on when `VICTORY_PAGE_WRITES` enables bit 2.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let mut ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        PAGE_WRITTEN_PENDING.store(0, Ordering::Release);
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let due = crate::watch::page_writes() & 2 != 0;
        self.slots_written_under(&ranges, frame, due)[2]
    }

    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        if !slots.is_empty() {
            self.queue_epoch.fetch_add(1, Relaxed);
        }
        [held, slots.len(), slots.len()]
    }

    #[inline]
    pub(crate) fn texture_queue_epoch(&self) -> u64 {
        self.queue_epoch.load(Ordering::Acquire)
    }

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        if RESHOWN_PENDING.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let mut starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        RESHOWN_PENDING.store(0, Ordering::Release);
        if starts.is_empty() {
            return 0;
        }
        starts.sort_unstable();
        starts.dedup();
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some(kept) = make(&view, self.at(slot)) {
                self.put(slot);
                self.keep(slot, kept);
                remade += 1;
            }
        }
        remade
    }

    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        const WAITING_A_PASS: usize = 128;
        let now = crate::host::moment();
        let starts: Vec<u64> = {
            let mut waiting = WAITING_LEVELS.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let ready: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| now.saturating_sub(since) >= 1000)
                .map(|(&start, _)| start)
                .take(WAITING_A_PASS)
                .collect();
            for s in &ready {
                waiting.remove(s);
            }
            ready
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        if !slots.is_empty() {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &slot in &slots {
                textures.changed(slot, frame, frame + 1);
            }
            self.queue_epoch.fetch_add(1, Ordering::Relaxed);
            crate::tiles::STATS[10].fetch_add(slots.len() as u64, Ordering::Relaxed);
        }
        slots.len()
    }

    /// Goes on with a look at all of the heap's placed texture views, a
    /// part at a time: a view whose memory is there, whose host slot shows
    /// nothing (or another view) and which is not in the queue will stay
    /// that way until the title writes it again, and a shader that picks it
    /// reads black. One whose memory no newer view describes otherwise goes
    /// back into the queue; the others are counted ([`SWEPT`]).
    /// `VICTORY_TEXTURE_SWEEP=0` turns it off, `count` only counts.
    pub(crate) fn texture_sweep(&self, heap: &super::Heap, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        /// Slots looked at at a time, and the least time between.
        const SLOTS: u32 = 1 << 15;
        const EVERY_MS: u64 = 100;
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("VICTORY_TEXTURE_SWEEP").as_deref() {
            Ok("0") => 0,
            Ok("count") => 1,
            _ => 2,
        });
        if mode == 0 || self.sampler {
            return;
        }
        let now = crate::host::now_ms();
        let Ok(mut sweep) = SWEEP.try_lock() else {
            return;
        };
        let every = if crate::draw::HEAP_TEXTURES_QUEUE[1].load(Relaxed) >= 4_000 {
            500
        } else {
            EVERY_MS
        };
        if now.saturating_sub(sweep.2) < every {
            return;
        }
        sweep.2 = now;
        let (from, mut counts) = (sweep.0.min(self.count), sweep.1);
        let to = from.saturating_add(SLOTS).min(self.count);
        self.sweep_part(from..to, |index| heap.handle(index), frame, mode == 2, &mut counts);
        sweep.0 = to;
        sweep.1 = counts;
        if to >= self.count {
            for (to, counted) in SWEPT.iter().zip(counts) {
                to.store(counted, Relaxed);
            }
            (sweep.0, sweep.1) = (0, [0; 10]);
        }
    }

    /// [`HostHeap::texture_sweep`] of some slots, `handle` saying where the
    /// title's descriptors lie.
    fn sweep_part(
        &self,
        slots: std::ops::Range<u32>,
        handle: impl Fn(u32) -> Option<u64>,
        frame: u64,
        put_back: bool,
        counts: &mut [u64; 10],
    ) {
        use std::sync::atomic::Ordering::Relaxed;
        /// Put back per part, and only while the queue is shorter than
        /// this: a view the title forgot to clear may be among them, and
        /// the queue serves the newest first.
        const MOST: u32 = 2048;
        const SHORT: usize = 4_000;
        let mut back = 0;
        // The slots whose host slot does not show what the title's says.
        // Read each 4 KiB page safely via `read_into` once (no TOCTOU crash if
        // the title unmaps/remaps a heap page) and fast-skip all-zero pages via AVX2.
        let mut unmade = Vec::new();
        let mut page_addr = u64::MAX;
        let mut page_ok = false;
        let mut page_zero = false;
        let mut page_buf = [0u8; 4096];
        for index in slots {
            let Some(handle) = handle(index) else {
                break;
            };
            let p = handle & !4095;
            if page_addr != p {
                page_addr = p;
                page_ok = crate::host::read_into(p as *const u8, &mut page_buf);
                page_zero = page_ok && crate::turbo::is_all_zero(&page_buf);
            }
            if !page_ok || page_zero {
                continue;
            }
            let off = (handle & 4095) as usize;
            let [tag, i, generation] = if off + 12 <= page_buf.len() {
                [
                    u32::from_le_bytes([page_buf[off], page_buf[off + 1], page_buf[off + 2], page_buf[off + 3]]),
                    u32::from_le_bytes([page_buf[off + 4], page_buf[off + 5], page_buf[off + 6], page_buf[off + 7]]),
                    u32::from_le_bytes([page_buf[off + 8], page_buf[off + 9], page_buf[off + 10], page_buf[off + 11]]),
                ]
            } else {
                let Some(words) = read_slot_words(handle) else {
                    continue;
                };
                words
            };
            if tag != VIEW_TAG || generation >> super::KIND_SHIFT == super::CONSTANT {
                continue;
            }
            let key = u64::from(generation) << 32 | u64::from(i);
            let shown = self.made.get(index).unwrap_or(0);
            if shown == key {
                counts[0] += 1;
                counts[1] += 1;
            } else {
                unmade.push((index, i, generation, shown != 0));
            }
        }
        let mut put_back_slots: Vec<u32> = Vec::new();
        for (index, i, generation, other) in unmade {
            let Some(View::Placed(false, resource, desc)) = view_at(i, generation) else {
                continue;
            };
            if resource[0] == 1 {
                continue;
            }
            counts[0] += 1;
            let key = u64::from(generation) << 32 | u64::from(i);
            let queued = {
                let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                textures.slots.contains_key(&index)
            } || self.is_pending_publish(index, key);
            if queued {
                counts[2] += 1;
                continue;
            }
            if self.tabled_lately(index, frame) {
                counts[3] += 1;
                continue;
            }
            let start = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            if !crate::texture::committed(start as *const u8, 1) {
                counts[4] += 1;
                continue;
            }
            let (claim, against) = {
                let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
                let Some(bytes) = placed.bytes(&resource) else {
                    continue;
                };
                placed.claim(index, start, start.saturating_add(bytes))
            };
            counts[5 + claim as usize] += 1;
            counts[9] += u64::from(other);
            static SAID: [std::sync::atomic::AtomicU32; 4] = [const { std::sync::atomic::AtomicU32::new(0) }; 4];
            if SAID[claim as usize].fetch_add(1, Relaxed) < 12 {
                let (width, height, format) = (resource[4], resource[6], resource[8]);
                tracing::info!(
                    "a texture view nothing brings up to date: slot {index}, {claim:?}, {width}x{height} f{format} \
                     mips {} at {start:#x}, shows {}; against {against:x?}; its view {:x?}",
                    resource[7] >> 16,
                    if other { "another view" } else { "nothing" },
                    &desc[..10]
                );
            }
            if put_back && back < MOST && matches!(claim, Claim::Own | Claim::Free) {
                put_back_slots.push(index);
                back += 1;
            }
        }
        if !put_back_slots.is_empty() && !crate::residency::vram_critical() {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            let mut active = textures.active_len(frame);
            let mut added = false;
            for index in put_back_slots {
                if active >= SHORT {
                    break;
                }
                if !textures.slots.contains_key(&index) {
                    textures.written(index, frame, frame + 1, false);
                    active += 1;
                    added = true;
                    SWEPT[10].fetch_add(1, Relaxed);
                }
            }
            if added {
                self.queue_epoch.fetch_add(1, Relaxed);
            }
        }
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was unmade.
    ///
    /// Waits `AWAY_MS` (3000 ms, overridable via `VICTORY_TEXTURE_AWAY_MS`)
    /// after first seeing the memory away so transient streaming moves do not
    /// flash textures black in between.
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(AWAY_MS)
        });
        let (old, unmade) = {
            let _held = self.made.lock(index);
            let Some(key) = self.made.get(index).filter(|&k| k != 0) else {
                return false;
            };
            let now = crate::host::now_ms();
            {
                let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
                match away.get(&index) {
                    Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => {
                        return false;
                    }
                    Some(&(was, _)) if was == key => {
                        away.remove(&index);
                    }
                    _ if wait == 0 => {}
                    _ => {
                        away.insert(index, (key, now));
                        return false;
                    }
                }
            }
            (self.unmake_locked_take(index).0, true)
        };
        if let Some(old) = old {
            crate::host::retire(old);
        }
        if unmade {
            bump_eviction_epoch();
        }
        STALE[4].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// The memory of the texture title slot `index` views is mapped (again):
    /// clears any pending [`HostHeap::texture_slot_gone`] grace timer.
    pub(crate) fn texture_slot_here(&self, index: u32) {
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() {
            away.remove(&index);
        }
    }

    /// Records a newly uploaded non-tabled bindless texture slot so dead, stale,
    /// or unmapped slots can be safely reclaimed under VRAM pressure (and, only
    /// under hard `!room` exhaustion, old live slots can be rotated recoverably).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn note_bindless_uploaded(&self, index: u32, frame: u64, bytes: u64) {
        self.note_bindless_uploaded_in_block(index, frame, bytes, None);
    }

    pub(crate) fn note_bindless_uploaded_in_block(
        &self,
        index: u32,
        frame: u64,
        bytes: u64,
        pool_block: Option<u32>,
    ) {
        if self.sampler || index >= self.count {
            return;
        }
        let mut lru = self.bindless_lru.lock().unwrap_or_else(|e| e.into_inner());
        lru.latest.insert(index, (frame, bytes));
        if let Some(block) = pool_block {
            lru.blocks.insert(index, block);
        } else {
            lru.blocks.remove(&index);
        }
        lru.queue.push_back((index, frame, bytes));
        if lru.queue.len() > lru.latest.len().saturating_mul(2).max(4096) {
            lru.compact();
        }
    }

    /// Classifies whether tracked bindless slot `index` (currently mirroring `key`)
    /// is still live or safe to reclaim because its descriptor changed, its view
    /// was retired, its memory was superseded in `Spans`, or its pages were unmapped.
    fn classify_bindless_slot(
        &self,
        index: u32,
        key: u64,
        handle: impl Fn(u32) -> Option<u64>,
    ) -> BindlessState {
        if key == 0 {
            if self.has_pending_publish(index) {
                return BindlessState::Live;
            }
            return BindlessState::Unmade;
        }
        let old_view = view_at(key as u32, (key >> 32) as u32);
        let Some(h) = handle(index) else {
            return BindlessState::Stale { drop_from_queue: true };
        };
        let Some([tag, i, generation]) = read_slot_words(h) else {
            return BindlessState::Stale { drop_from_queue: true };
        };
        if tag != VIEW_TAG {
            if crate::slotfree::is_waiting(h) {
                return BindlessState::Live;
            }
            return BindlessState::Stale { drop_from_queue: true };
        }
        let title_key = u64::from(generation) << 32 | u64::from(i);
        if title_key != key {
            if keep_views()
                && old_view
                    .as_ref()
                    .zip(view_at(i, generation).as_ref())
                    .is_some_and(|(old, new)| {
                        let k = kin(old, new);
                        k == Kin::Same || (is_texture_view(old) && k.kept(keep_shown()))
                    })
            {
                return BindlessState::Live;
            }
            // The title wrote a newer view to this slot: unmake the old host view
            // without deleting the newer write from `textures`.
            return BindlessState::Stale { drop_from_queue: false };
        }
        let Some(view) = old_view else {
            return BindlessState::Stale { drop_from_queue: true };
        };
        if let View::Placed(false, resource, desc) = view
            && resource[0] != 1
        {
            let start = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let full_len = crate::resource::placed_bytes(&resource).unwrap_or(1);
            let claim = {
                let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
                placed.claim(index, start, start.saturating_add(full_len)).0
            };
            if matches!(claim, Claim::Other | Claim::SameStart) {
                return BindlessState::Stale { drop_from_queue: true };
            }
            let held_len =
                crate::resource::placed_bytes_from(&resource, crate::resource::first_mip(&desc))
                    .unwrap_or(1);
            if crate::texture::mapped_bytes(start as *const u8, held_len as usize) == 0 {
                return BindlessState::Unmapped;
            }
        }
        BindlessState::Live
    }

    /// Safe non-destructive reclamation pass: scans up to `max_scan` tracked
    /// bindless slots (round-robin) and unmakes ONLY dead, stale, or unmapped
    /// slots still holding COM refs in `HostHeap.kept[]`. Live committed room
    /// textures are never touched.
    pub(crate) fn reclaim_stale_bindless(&self, heap: &super::Heap, max_scan: usize) -> (u32, u64) {
        self.reclaim_stale_bindless_with(max_scan, |index, key| {
            self.classify_bindless_slot(index, key, |s| heap.handle(s))
        })
    }

    fn reclaim_stale_bindless_with(
        &self,
        max_scan: usize,
        mut classify: impl FnMut(u32, u64) -> BindlessState,
    ) -> (u32, u64) {
        if self.sampler || max_scan == 0 {
            return (0, 0);
        }
        let sample: Vec<(u32, u64, u64)> = {
            let mut lru = self.bindless_lru.lock().unwrap_or_else(|e| e.into_inner());
            let total = lru.queue.len();
            if total == 0 {
                return (0, 0);
            }
            let scan = max_scan.min(total);
            let start = lru.cursor % total;
            let mut out = Vec::with_capacity(scan.min(256));
            for offset in 0..scan {
                let entry = lru.queue[(start + offset) % total];
                if lru.latest.get(&entry.0) == Some(&(entry.1, entry.2)) {
                    out.push(entry);
                }
            }
            lru.cursor = (start + scan) % total;
            out
        };
        if sample.is_empty() {
            return (0, 0);
        }
        let keys: Vec<u64> = sample
            .iter()
            .map(|&(index, _, _)| self.made.get(index).unwrap_or(0))
            .collect();
        let mut drop_lru: Vec<(u32, u64, u64)> = Vec::new();
        let mut to_reclaim: Vec<(u32, u64, u64, bool)> = Vec::new();
        for (&(index, uploaded_frame, bytes), key) in sample.iter().zip(keys) {
            match classify(index, key) {
                BindlessState::Unmade => drop_lru.push((index, uploaded_frame, bytes)),
                BindlessState::Stale { drop_from_queue } => {
                    drop_lru.push((index, uploaded_frame, bytes));
                    to_reclaim.push((index, key, bytes, drop_from_queue));
                }
                BindlessState::Unmapped => {
                    drop_lru.push((index, uploaded_frame, bytes));
                    to_reclaim.push((index, key, bytes, false));
                }
                BindlessState::Live => {}
            }
        }
        let mut reclaimed_slots = 0u32;
        let mut reclaimed_bytes = 0u64;
        let mut drop_from_textures = Vec::new();
        let mut retired_kept = Vec::new();
        let mut evict_targets = Vec::new();
        for (index, expected_key, bytes, drop_from_queue) in to_reclaim {
            let (old, view) = {
                let _held = self.made.lock(index);
                if self.made.get(index).unwrap_or(0) != expected_key {
                    continue;
                }
                self.unmake_locked_take(index)
            };
            if let Some(old) = old {
                retired_kept.push(old);
            }
            if let Some(view) = view
                && let Some(target) = evict_copy_target(&view)
            {
                evict_targets.push(target);
            }
            if drop_from_queue {
                drop_from_textures.push(index);
            }
            reclaimed_slots += 1;
            reclaimed_bytes = reclaimed_bytes.saturating_add(bytes);
        }
        if !drop_from_textures.is_empty() {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for index in drop_from_textures {
                textures.remove(index);
            }
        }
        if !drop_lru.is_empty() {
            let mut lru = self.bindless_lru.lock().unwrap_or_else(|e| e.into_inner());
            for (index, uploaded_frame, bytes) in drop_lru {
                if lru.latest.get(&index) == Some(&(uploaded_frame, bytes)) {
                    lru.latest.remove(&index);
                    lru.blocks.remove(&index);
                }
            }
            lru.compact();
        }
        if reclaimed_slots > 0 {
            bump_eviction_epoch();
            EVICTED_BINDLESS[0]
                .fetch_add(u64::from(reclaimed_slots), std::sync::atomic::Ordering::Relaxed);
            EVICTED_BINDLESS[1].fetch_add(reclaimed_bytes, std::sync::atomic::Ordering::Relaxed);
        }
        retire_unmade_outside_locks(retired_kept, evict_targets);
        (reclaimed_slots, reclaimed_bytes)
    }

    /// Last-resort eviction under VRAM pressure: evicts up to `target_bytes` /
    /// `max_slots` of older heavy live bindless slots (`age >= min_age_frames`,
    /// `bytes >= min_bytes`, not small/UI/lightmap/3D/array, not recently tabled).
    /// Any evicted `Live` slot is recorded in `evicted_live` so
    /// [`HostHeap::requeue_evicted_bindless`] puts it back into `TextureQueue`
    /// (`due`) once VRAM room returns.
    pub(crate) fn evict_bindless_lru(
        &self,
        heap: &super::Heap,
        current_frame: u64,
        min_age_frames: u64,
        target_bytes: u64,
        max_slots: usize,
    ) -> (u32, u64) {
        self.evict_bindless_lru_with_min_bytes(
            heap,
            current_frame,
            min_age_frames,
            target_bytes,
            max_slots,
            crate::resource::bindless_evict_min_bytes(),
        )
    }

    pub(crate) fn evict_bindless_lru_with_min_bytes(
        &self,
        heap: &super::Heap,
        current_frame: u64,
        min_age_frames: u64,
        target_bytes: u64,
        max_slots: usize,
        min_bytes: u64,
    ) -> (u32, u64) {
        let sparse = crate::pool::sparse_texture_blocks(75);
        let policy = EvictPolicy {
            current_frame,
            min_age_frames,
            target_bytes,
            max_slots,
            min_bytes,
        };
        self.evict_bindless_lru_with_sparse(
            policy,
            (!sparse.is_empty()).then_some(&sparse),
            |index, key| self.classify_bindless_slot(index, key, |s| heap.handle(s)),
            |_index, key, bytes| allow_heavy_live_evict(key, bytes, min_bytes),
        )
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn evict_bindless_lru_with(
        &self,
        current_frame: u64,
        min_age_frames: u64,
        target_bytes: u64,
        max_slots: usize,
        classify: impl FnMut(u32, u64) -> BindlessState,
    ) -> (u32, u64) {
        let policy = EvictPolicy {
            current_frame,
            min_age_frames,
            target_bytes,
            max_slots,
            min_bytes: 0,
        };
        self.evict_bindless_lru_with_sparse(policy, None, classify, |_, _, _| true)
    }

    fn evict_bindless_lru_with_sparse(
        &self,
        policy: EvictPolicy,
        sparse_blocks: Option<&FastSet<usize>>,
        mut classify: impl FnMut(u32, u64) -> BindlessState,
        mut allow_live: impl FnMut(u32, u64, u64) -> bool,
    ) -> (u32, u64) {
        let EvictPolicy {
            current_frame,
            min_age_frames,
            target_bytes,
            max_slots,
            min_bytes,
        } = policy;
        if self.sampler || target_bytes == 0 || max_slots == 0 {
            return (0, 0);
        }
        let mut candidates = Vec::new();
        {
            let mut lru = self.bindless_lru.lock().unwrap_or_else(|e| e.into_inner());
            let mut planned_bytes = 0u64;
            // Phase A (defrag): evict heavy aged entries residing in sparse (>=75% free)
            // 16 MiB pool blocks first so whole blocks collapse back to D3D12 quickly.
            if let Some(sparse) = sparse_blocks.filter(|s| !s.is_empty()) {
                let scan_limit = lru.queue.len();
                let mut kept_front: Vec<(u32, u64, u64)> = Vec::new();
                for _ in 0..scan_limit {
                    if candidates.len() >= max_slots || planned_bytes >= target_bytes {
                        break;
                    }
                    let Some(&(index, uploaded_frame, bytes)) = lru.queue.front() else {
                        break;
                    };
                    if lru.latest.get(&index) != Some(&(uploaded_frame, bytes)) {
                        let _ = lru.queue.pop_front();
                        continue;
                    }
                    if current_frame.saturating_sub(uploaded_frame) < min_age_frames {
                        break;
                    }
                    let _ = lru.queue.pop_front();
                    if self.tabled_lately(index, current_frame) {
                        lru.latest.insert(index, (current_frame, bytes));
                        lru.queue.push_back((index, current_frame, bytes));
                        continue;
                    }
                    let in_sparse = lru
                        .blocks
                        .get(&index)
                        .is_some_and(|&b| sparse.contains(&(b as usize)));
                    if bytes >= min_bytes && in_sparse {
                        candidates.push((index, uploaded_frame, bytes));
                        planned_bytes = planned_bytes.saturating_add(bytes);
                    } else {
                        kept_front.push((index, uploaded_frame, bytes));
                    }
                }
                for entry in kept_front.into_iter().rev() {
                    lru.queue.push_front(entry);
                }
            }
            // Phase B (FIFO LRU): fill any remaining eviction budget in upload order.
            let limit = lru.queue.len();
            let mut inspected = 0usize;
            let mut skipped_small: Vec<(u32, u64, u64)> = Vec::new();
            while inspected < limit && candidates.len() < max_slots && planned_bytes < target_bytes {
                let Some(&(index, uploaded_frame, bytes)) = lru.queue.front() else {
                    break;
                };
                if lru.latest.get(&index) != Some(&(uploaded_frame, bytes)) {
                    let _ = lru.queue.pop_front();
                    inspected += 1;
                    continue;
                }
                if current_frame.saturating_sub(uploaded_frame) < min_age_frames {
                    break;
                }
                let _ = lru.queue.pop_front();
                inspected += 1;
                if self.tabled_lately(index, current_frame) {
                    lru.latest.insert(index, (current_frame, bytes));
                    lru.queue.push_back((index, current_frame, bytes));
                    continue;
                }
                if bytes < min_bytes {
                    // Preserve original upload age so smaller fallback tiers can evict it.
                    skipped_small.push((index, uploaded_frame, bytes));
                    continue;
                }
                candidates.push((index, uploaded_frame, bytes));
                planned_bytes = planned_bytes.saturating_add(bytes);
            }
            for entry in skipped_small.into_iter().rev() {
                lru.queue.push_front(entry);
            }
        }
        if candidates.is_empty() {
            return (0, 0);
        }
        let keys: Vec<u64> = candidates
            .iter()
            .map(|&(index, _, _)| self.made.get(index).unwrap_or(0))
            .collect();
        let mut actions: Vec<(u32, u64, u64, BindlessState)> = Vec::with_capacity(candidates.len());
        let mut drop_lru_entries: Vec<(u32, u64, u64)> = Vec::new();
        let mut push_back_protected: Vec<(u32, u64)> = Vec::new();
        for (&(index, uploaded_frame, bytes), key) in candidates.iter().zip(keys) {
            let state = classify(index, key);
            match state {
                BindlessState::Unmade => {
                    drop_lru_entries.push((index, uploaded_frame, bytes));
                }
                BindlessState::Live if !allow_live(index, key, bytes) => {
                    push_back_protected.push((index, bytes));
                }
                _ => {
                    drop_lru_entries.push((index, uploaded_frame, bytes));
                    actions.push((index, key, bytes, state));
                }
            }
        }
        let mut evicted_slots = 0u32;
        let mut evicted_bytes = 0u64;
        let mut live_to_restore: Vec<u32> = Vec::new();
        let mut drop_from_textures: Vec<u32> = Vec::new();
        let mut retired_kept: Vec<ID3D12Resource> = Vec::new();
        let mut evict_targets: Vec<crate::resource::EvictCopyTarget> = Vec::new();
        for (index, expected_key, bytes, state) in actions {
            let (old, view) = {
                let _held = self.made.lock(index);
                if self.made.get(index).unwrap_or(0) != expected_key {
                    continue;
                }
                self.unmake_locked_take(index)
            };
            if let Some(old) = old {
                retired_kept.push(old);
            }
            if let Some(view) = view
                && let Some(target) = evict_copy_target(&view)
            {
                evict_targets.push(target);
            }
            match state {
                BindlessState::Stale { drop_from_queue: true } => {
                    drop_from_textures.push(index);
                }
                BindlessState::Stale { drop_from_queue: false } | BindlessState::Unmapped => {}
                BindlessState::Live => {
                    // Drop any stale recheck entry so re-queuing uploads cleanly.
                    drop_from_textures.push(index);
                    live_to_restore.push(index);
                }
                BindlessState::Unmade => continue,
            }
            evicted_slots += 1;
            evicted_bytes = evicted_bytes.saturating_add(bytes);
        }
        if !drop_from_textures.is_empty() {
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for index in drop_from_textures {
                textures.remove(index);
            }
        }
        if !drop_lru_entries.is_empty() || !push_back_protected.is_empty() {
            let mut lru = self.bindless_lru.lock().unwrap_or_else(|e| e.into_inner());
            for (index, uploaded_frame, bytes) in drop_lru_entries {
                if lru.latest.get(&index) == Some(&(uploaded_frame, bytes)) {
                    lru.latest.remove(&index);
                    lru.blocks.remove(&index);
                }
            }
            for (index, bytes) in push_back_protected {
                lru.latest.insert(index, (current_frame, bytes));
                lru.queue.push_back((index, current_frame, bytes));
            }
        }
        if !live_to_restore.is_empty() {
            let mut evicted = self.evicted_live.lock().unwrap_or_else(|e| e.into_inner());
            for index in live_to_restore {
                evicted.push(index);
            }
        }
        if evicted_slots > 0 {
            bump_eviction_epoch();
            EVICTED_BINDLESS[0]
                .fetch_add(u64::from(evicted_slots), std::sync::atomic::Ordering::Relaxed);
            EVICTED_BINDLESS[1].fetch_add(evicted_bytes, std::sync::atomic::Ordering::Relaxed);
        }
        retire_unmade_outside_locks(retired_kept, evict_targets);
        (evicted_slots, evicted_bytes)
    }

    /// Re-queues up to `max_slots` previously evicted live bindless slots back
    /// into `TextureQueue` (`due`) once VRAM room returns, skipping slots that
    /// were already remade (e.g., via a table read or descriptor rewrite).
    pub(crate) fn requeue_evicted_bindless(&self, frame: u64, max_slots: usize) -> usize {
        if self.sampler || max_slots == 0 {
            return 0;
        }
        let slots = {
            let mut evicted = self.evicted_live.lock().unwrap_or_else(|e| e.into_inner());
            if evicted.queue.is_empty() {
                return 0;
            }
            evicted.pop_batch(max_slots)
        };
        let mut restored = 0usize;
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for index in slots {
            if self.made.get(index).unwrap_or(0) == 0 {
                textures.written(index, frame, frame, true);
                restored += 1;
            }
        }
        if restored > 0 {
            self.queue_epoch.fetch_add(1, Ordering::Relaxed);
        }
        restored
    }

    /// Whether host slot `index` already mirrors the exact view at `handle` and
    /// retains a live host GPU resource (`kept.is_some(index)`). Updating such
    /// a texture in place takes zero new VRAM and is safe even when `!room`.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if self.sampler || index >= self.count {
            return false;
        }
        let Some([tag, i, generation]) = read_slot_words(handle) else {
            return false;
        };
        if tag != VIEW_TAG {
            return false;
        }
        let key = u64::from(generation) << 32 | u64::from(i);
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _held = self.made.lock(index);
        self.made.get(index) == Some(key) && self.kept.is_some(index)
    }

    /// Makes host slot `index` null again and returns any detached COM handle + view
    /// without calling `host::retire` inside `Made` or `KeptSlots` locks.
    fn unmake_locked_take(&self, index: u32) -> (Option<ID3D12Resource>, Option<View>) {
        let Some(key) = self.made.get(index).filter(|&k| k != 0) else {
            return (None, None);
        };
        self.quick_is(index, 0);
        self.made.set(index, 0);
        let view = view_at(key as u32, (key >> 32) as u32);
        match &view {
            Some(v) => null_for(v, self.at(index)),
            None => null_view(self.at(index)),
        }
        self.put(index);
        self.write_stride(index, 0);
        (self.kept.replace(index, None), view)
    }

    /// Unmakes stale slots after releasing the caller's own `made` stripe lock
    /// so no two stripe locks are ever held simultaneously, CAS-checking that
    /// each slot is still made from `key` (captured under `placed`) before
    /// nulling and retiring released COM resources strictly outside locks.
    fn unmake_stale(&self, skip: u32, stale: Vec<(u32, u64)>) {
        let mut retired = Vec::new();
        for (slot, key) in stale {
            if slot == skip || key == 0 {
                continue;
            }
            let old = {
                let _held = self.made.lock(slot);
                if self.made.get(slot) == Some(key) {
                    self.unmake_locked_take(slot).0
                } else {
                    None
                }
            };
            if let Some(old) = old {
                retired.push(old);
            }
        }
        if !retired.is_empty() {
            bump_eviction_epoch();
            // Chunk COM disposal so stale batch releases fan across reaper workers.
            while !retired.is_empty() {
                let split = retired.len().saturating_sub(16);
                let chunk = retired.split_off(split);
                crate::host::retire(chunk);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// Title slot `index` belongs to a descriptor table bound by a draw
    /// (buffers and constants as well as textures), so `sync_heaps` and
    /// `heap_buffers` can let the draw's table path keep it up to date.
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.slots.remove(&index).is_some() {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        if texture && !read_now {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
            self.queue_epoch.fetch_add(1, Ordering::Relaxed);
        } else {
            textures.remove(index);
        }
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each paired with the descriptor key it held under
    /// `placed` so [`HostHeap::unmake_stale`] can CAS-check before nulling.
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        self.note_buffer_with(index, view, seen, true)
    }

    fn note_buffer_with(
        &self,
        index: u32,
        view: Option<&View>,
        seen: bool,
        queue_tex: bool,
    ) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        };
        if queue_tex {
            self.queue_texture(index, texture, seen, crate::frame::current());
        }
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                let start = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(desc);
                let held = crate::resource::placed_bytes_from(resource, first)
                    .map_or(u64::MAX, |bytes| start.saturating_add(bytes));
                Some((resource, start, first, held))
            }
            _ => None,
        };
        let stale: Vec<(u32, u64)> = {
            use std::sync::atomic::Ordering::Relaxed;
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    // Capture expected key under `placed` lock so a slot
                    // rewritten meanwhile is never clobbered by `unmake_stale`.
                    stale
                        .into_iter()
                        .map(|slot| (slot, self.made.get(slot).unwrap_or(0)))
                        .collect()
                }
                None => {
                    placed.forget(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &(slot, _) in &stale {
                textures.remove(slot);
            }
        }
        let (stride, kind) = view.map_or((None, 0), view_stride_and_kind);
        self.write_stride(index, Self::encode_stride(view, stride.map(|s| s | kind)));
        let was = if stride.is_some() {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was {
            self.changed.put(index);
        }
        stale
    }

    /// Unique monotonic identity of this host descriptor heap.
    #[inline]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Clears each retired slot before making it available to recorders.
    pub(crate) fn release_batch(&self, ranges: &[(u32, u32)]) {
        if ranges.is_empty() {
            return;
        }
        let span = |first: u32, n: u32| {
            let at = first.checked_sub(self.count)?.min(self.dynamic);
            let end = at.saturating_add(n).min(self.dynamic);
            (at < end).then_some(at..end)
        };
        // The slots still belong to this list. Clear their metadata outside
        // the allocator lock, before a new list can take them.
        for &(first, n) in ranges {
            if let Some(slots) = span(first, n) {
                for old in self.kept.take_range(first, slots.end - slots.start) {
                    crate::host::retire(old);
                }
                for slot in slots {
                    self.write_stride(self.count + slot, 0);
                }
            }
        }
        let given_total = {
            let mut ring = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let mut given_total = 0u32;
            for &(first, n) in ranges {
                if let Some(slots) = span(first, n) {
                    given_total += ring.release(slots.start, slots.end - slots.start);
                }
            }
            if given_total > 0 {
                self.free.store(ring.free, std::sync::atomic::Ordering::Release);
                self.too_long.store(ring.too_long, std::sync::atomic::Ordering::Release);
            }
            given_total
        };
        if given_total > 0 {
            DYNAMIC_RELEASED_EPOCH.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
    }

    fn encode_stride_with(view: Option<&View>, stride: Option<u32>, use_cbv_tag: bool) -> u32 {
        if use_cbv_tag && matches!(view, Some(View::Constant(..))) {
            victory_shader::emit::STRIDE_CBV
        } else {
            stride.unwrap_or(0)
        }
    }

    fn encode_stride(view: Option<&View>, stride: Option<u32>) -> u32 {
        Self::encode_stride_with(view, stride, victory_shader::emit::stride_cbv())
    }

    fn write_stride(&self, index: u32, encoded: u32) {
        if let Some(strides) = &self.strides
            && index < victory_shader::emit::indexed_slots()
        {
            strides.write_u32_volatile(index as usize, encoded);
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let kept = make(view, self.at(index));
        if kept.is_none() {
            null_for(view, self.at(index));
        }
        self.put(index);
        let (stride, kind) = view_stride_and_kind(view);
        self.write_stride(
            index,
            Self::encode_stride(Some(view), stride.map(|s| s | kind)),
        );
        self.keep(index, kept.flatten());
    }

    /// Makes slot `index` (a dynamic one) from this thread's per-recording
    /// [`ListViews`] CPU descriptor cache for `words`, copying directly via
    /// `CopyDescriptorsSimple`. Unaligned raw/structured/typed views continue
    /// through `make` -> `view_home` -> `shadow::exact` (`VICTORY_VIEW_BYTES=1`)
    /// without any AMD `move_raw` descriptor-bit patching.
    pub(crate) fn make_listed(&self, recording: u64, words: [u32; 3], index: u32) -> Option<Listed> {
        self.make_listed_in(recording, words, index, None)
    }

    /// As [`HostHeap::make_listed`], appending descriptor copies to `batch` so
    /// an entire table flushes with one `CopyDescriptors` call ([`flush_copies`])
    /// and retains each view's COM resource once per recording on `HostList`.
    pub(crate) fn make_listed_batched(
        &self,
        recording: u64,
        words: [u32; 3],
        index: u32,
        batch: &mut CopyBatch,
    ) -> Option<Listed> {
        self.make_listed_in(recording, words, index, Some(batch))
    }

    fn make_listed_in(
        &self,
        recording: u64,
        words: [u32; 3],
        index: u32,
        batch: Option<&mut CopyBatch>,
    ) -> Option<Listed> {
        if self.sampler {
            return None;
        }
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            if views.recording != recording {
                views.recording = recording;
                views.made.clear();
            }
            let heap = &views.heap;
            let start = views.start;
            let step = views.step;
            let next_at = views.made.len() as u32;
            let (made, inserted_len) = match views.made.entry(words) {
                std::collections::hash_map::Entry::Occupied(e) => (e.into_mut(), None),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let view = super::view_at(words[1], words[2])?;
                    // Constant buffers get per-draw scratch upload addresses.
                    if next_at >= ListViews::SLOTS || matches!(view, View::Constant(..)) {
                        return None;
                    }
                    let kept = make(&view, ListViews::slot_at(heap, start, step, next_at))?;
                    let (stride, kind) = view_stride_and_kind(&view);
                    let stride_word = Self::encode_stride(Some(&view), stride.map(|s| s | kind));
                    let listed = Listed {
                        kind: crate::draw::view_kind(&view),
                        texture: is_texture_view(&view),
                        ready: (0, 0, false),
                        tabled: None,
                    };
                    let made = e.insert(ListView {
                        view,
                        at: next_at,
                        stride_word,
                        kept,
                        listed,
                        list_kept: false,
                    });
                    (made, Some(next_at as u64 + 1))
                }
            };
            let slot0 = ListViews::slot_at(heap, start, step, made.at);
            match batch {
                None => {
                    self.copy_from(index, slot0);
                    self.write_stride(index, made.stride_word);
                    self.keep(index, made.kept.clone());
                }
                Some(batch) => {
                    batch.copies.push((self.cpu(index), slot0));
                    self.write_stride(index, made.stride_word);
                    if !made.list_kept {
                        made.list_kept = true;
                        if let Some(kept) = &made.kept {
                            batch.keep.push(kept.clone());
                        }
                    }
                }
            }
            let listed = made.listed;
            if let Some(len) = inserted_len {
                crate::profiler::note_list_views_used(len);
            }
            Some(listed)
        })
    }

    fn copy_from(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        let Some(host) = host() else { return };
        // SAFETY: `self.cpu(to)` is in our shader-visible heap; `from` is in
        // this thread's CPU-only `ListViews` heap.
        unsafe {
            host.device.CopyDescriptorsSimple(
                1,
                self.cpu(to),
                from,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            )
        };
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.at(index));
            self.put(index);
        }
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// Removes a title-freed slot from bindless upload, placed-span, pending-publish,
    /// and buffer queues immediately on `desc_view_pool_free` while keeping its live
    /// host descriptor intact for in-flight command lists until `clear_slots_batch`.
    pub(crate) fn slot_freed(&self, index: u32) {
        if self.sampler || index >= self.count {
            return;
        }
        self.pending_publish
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear(index);
        self.textures
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(index);
        self.placed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .forget(index);
        if self.buffers.remove(index) {
            self.changed.put(index);
        }
    }

    /// Batch-clears non-view slots (`words[0] != VIEW_TAG`) grouped by 256-slot
    /// `KeptSlots` shard so each shard lock, `CopyDescriptors`, `placed`,
    /// `textures`, and `retire` run once per block/batch instead of per slot.
    pub(crate) fn clear_slots_batch(&self, indices: &[u32]) {
        let mut sorted: Vec<u32> = indices
            .iter()
            .copied()
            .filter(|&i| i < self.count)
            .collect();
        if sorted.is_empty() {
            return;
        }
        sorted.sort_unstable();
        sorted.dedup();

        let need_null: Vec<u32> = sorted
            .iter()
            .copied()
            .filter(|&i| !self.shows_none(i))
            .collect();

        let mut retired: Vec<ID3D12Resource> = Vec::new();
        if !need_null.is_empty() {
            let null_src = staged(self.sampler, 0);
            if let Some(src) = null_src {
                if self.sampler {
                    null_sampler(src);
                } else {
                    null_view(src);
                }
            }
            let host_opt = host();
            let kind = if self.sampler {
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
            } else {
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            };
            let mut active: Vec<u32> = Vec::with_capacity(256);
            let mut dest_starts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::with_capacity(256);
            let mut dest_sizes: Vec<u32> = Vec::with_capacity(256);

            let mut pos = 0usize;
            while pos < need_null.len() {
                let block = need_null[pos] >> 8;
                let mut end = pos + 1;
                while end < need_null.len() && (need_null[end] >> 8) == block {
                    end += 1;
                }
                let block_slots = &need_null[pos..end];
                pos = end;

                // Slots in one 256-slot block have distinct `slot % 512` in ascending order.
                let _made_guards: Vec<_> = block_slots.iter().map(|&i| self.made.lock(i)).collect();
                active.clear();
                for &idx in block_slots {
                    if self.made.get(idx).unwrap_or(0) != 0 {
                        self.quick_is(idx, 0);
                        self.made.set(idx, 0);
                        self.write_stride(idx, 0);
                        active.push(idx);
                    }
                }
                if active.is_empty() {
                    continue;
                }

                {
                    let shard = (block as usize) & (KeptSlots::SHARDS - 1);
                    let mut guard = self.kept.shards[shard]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    for &idx in &active {
                        let (_, local) = KeptSlots::loc(idx as usize);
                        if let Some(old) = guard.get_mut(local).and_then(Option::take) {
                            retired.push(old);
                        }
                    }
                }

                match (null_src, host_opt) {
                    (Some(src), Some(host)) => {
                        dest_starts.clear();
                        dest_sizes.clear();
                        let mut last_end: Option<u32> = None;
                        for &idx in &active {
                            if let Some(prev_end) = last_end
                                && idx == prev_end
                            {
                                *dest_sizes.last_mut().expect("non-empty dest_sizes") += 1;
                                last_end = Some(idx + 1);
                            } else {
                                dest_starts.push(self.cpu(idx));
                                dest_sizes.push(1);
                                last_end = Some(idx + 1);
                            }
                        }
                        let src_starts = [src; 256];
                        // SAFETY: all `dest_starts` lie in our shader-visible heap and
                        // `src` is a live null descriptor in this thread's staging heap.
                        unsafe {
                            host.device.CopyDescriptors(
                                dest_starts.len() as u32,
                                dest_starts.as_ptr(),
                                Some(dest_sizes.as_ptr()),
                                active.len() as u32,
                                src_starts.as_ptr(),
                                None,
                                kind,
                            )
                        };
                    }
                    _ => {
                        for &idx in &active {
                            if self.sampler {
                                null_sampler(self.cpu(idx));
                            } else {
                                null_view(self.cpu(idx));
                            }
                        }
                    }
                }
            }
        }

        if !self.sampler {
            {
                let mut pending = self.pending_publish.lock().unwrap_or_else(|e| e.into_inner());
                for &idx in &sorted {
                    pending.clear(idx);
                }
            }
            {
                let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
                for &idx in &sorted {
                    placed.forget(idx);
                }
            }
            {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                for &idx in &sorted {
                    textures.remove(idx);
                }
            }
            {
                let mut lru = self.bindless_lru.lock().unwrap_or_else(|e| e.into_inner());
                for &idx in &sorted {
                    lru.latest.remove(&idx);
                    lru.blocks.remove(&idx);
                }
            }
            for &idx in &sorted {
                if self.buffers.remove(idx) {
                    self.changed.put(idx);
                }
            }
        }

        if !retired.is_empty() {
            crate::host::retire(retired);
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        // A running submission may still read the old resource through
        // this slot: retire outside the shard lock.
        if let Some(old) = self.kept.replace(index, resource) {
            crate::host::retire(old);
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of this thread's staging heap (or our heap) and a live buffer.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.at(index));
        self.put(index);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of this thread's staging heap (or our heap) and a live buffer.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of this thread's staging heap (or our heap); a null resource is allowed.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.keep(index, None);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory (the list's own, which it holds).
    pub(crate) fn constant_at(&self, index: u32, gpu: u64, size: u32) {
        let encoded = if victory_shader::emit::stride_cbv() {
            victory_shader::emit::STRIDE_CBV
        } else {
            0
        };
        self.write_stride(index, encoded);
        let Some(host) = host() else { return };
        let desc = constant_desc(gpu, size);
        // SAFETY: a slot of this thread's staging heap (or our heap); the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.at(index))
        };
        self.put(index);
        self.keep(index, None);
    }

    /// Where a descriptor for slot `index` is made before [`HostHeap::put`]:
    /// a thread-local CPU-only staging descriptor so in-flight GPU shaders
    /// never observe half-written descriptors in the shader-visible heap.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// Copies the staged descriptor this thread just built via [`HostHeap::at`]
    /// atomically into shader-visible slot `index` via `CopyDescriptorsSimple`.
    fn put(&self, index: u32) {
        self.copy_to(index, 0);
    }

    fn copy_to(&self, to: u32, which: u32) {
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: `self.cpu(to)` is in our shader-visible heap; `from` is in
        // this thread's CPU-only staging heap.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// Lock-free check that title slot `index` is currently mirrored in this
    /// host heap for the exact title descriptor header `words`.
    #[inline]
    pub(crate) fn is_mirrored(&self, index: u32, [tag, i, generation]: [u32; 3]) -> bool {
        if tag != VIEW_TAG || index >= self.count {
            return false;
        }
        let key = u64::from(generation) << 32 | u64::from(i);
        self.quick
            .get(index as usize)
            .is_some_and(|k| k.load(Ordering::Acquire) == key)
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            self.warn_past_heap(index, for_draw);
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        self.mirror_words(index, handle, words, for_draw)
    }

    /// Safe variant of [`HostHeap::mirror`] that reads the 12-byte title slot
    /// header via `ReadProcessMemory` so a concurrently unmapped/remapped heap
    /// page never faults with `0xc0000005`.
    pub(crate) fn mirror_safe(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        if index >= self.count {
            self.warn_past_heap(index, for_draw);
            return None;
        }
        let words = read_slot_words(handle)?;
        self.mirror_words(index, handle, words, for_draw)
    }

    /// Records that bindless slot `index` has a pending GPU texture upload for
    /// descriptor `key` whose live SRV write is deferred until upload completion.
    pub(crate) fn mark_pending_publish(&self, index: u32, key: u64) {
        if self.sampler || index >= self.count || key == 0 {
            return;
        }
        self.pending_publish
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mark(index, key);
    }

    /// Releases one pending upload reference for `(index, key)`. Returns `true`
    /// if `key` is still the latest pending upload for `index` (not superseded).
    pub(crate) fn release_pending_publish(&self, index: u32, key: u64) -> bool {
        if self.sampler || index >= self.count || key == 0 {
            return false;
        }
        self.pending_publish
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(index, key)
    }

    /// Cancels a pending deferred SRV publication (e.g. a dropped/reset list or
    /// a `Tiled` upload with no mapped levels yet) and re-queues `index` into
    /// `TextureQueue` so the slot never stays permanently null.
    pub(crate) fn cancel_pending_publish(&self, index: u32, key: u64) {
        if self.sampler || index >= self.count || key == 0 {
            return;
        }
        if !self.release_pending_publish(index, key) {
            return;
        }
        if self.has_pending_publish(index) {
            return;
        }
        if self.made.get(index) == Some(key) && self.kept.is_some(index) {
            return;
        }
        let frame = crate::frame::current();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.written(index, frame, frame.saturating_add(1), true);
        self.queue_epoch.fetch_add(1, Ordering::Relaxed);
    }

    fn is_pending_publish(&self, index: u32, key: u64) -> bool {
        if self.sampler || key == 0 {
            return false;
        }
        self.pending_publish
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .matches(index, key)
    }

    pub(crate) fn has_pending_publish(&self, index: u32) -> bool {
        if self.sampler {
            return false;
        }
        self.pending_publish
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(index)
    }

    /// Publishes a texture descriptor into live slot `index` after its GPU
    /// `CopyTextureRegion` upload completed, without re-queuing `index` into
    /// `self.textures`. Skips if superseded or if the title overwrote `handle`.
    pub(crate) fn publish_uploaded_words(
        &self,
        index: u32,
        handle: u64,
        words: [u32; 3],
    ) -> Option<View> {
        let [tag, i, generation] = words;
        if tag != VIEW_TAG || index >= self.count {
            return None;
        }
        let key = u64::from(generation) << 32 | u64::from(i);
        if !self.release_pending_publish(index, key) {
            return None;
        }
        if read_slot_words(handle) != Some(words) {
            return None;
        }
        self.mirror_words_inner(index, handle, words, true, false)
    }

    /// Mirrors host slot `index` from pre-read title slot header `[tag, i, generation]`
    /// without re-reading title memory (used directly by `sync_heaps`).
    pub(crate) fn mirror_words(
        &self,
        index: u32,
        handle: u64,
        words: [u32; 3],
        for_draw: bool,
    ) -> Option<View> {
        self.mirror_words_inner(index, handle, words, for_draw, true)
    }

    fn mirror_words_inner(
        &self,
        index: u32,
        handle: u64,
        [tag, i, generation]: [u32; 3],
        for_draw: bool,
        queue_tex: bool,
    ) -> Option<View> {
        if index >= self.count {
            self.warn_past_heap(index, for_draw);
            return None;
        }
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Lock-free fast path for non-view records when the host slot is
        // already null and no draw-side table cleanup is needed.
        if tag != VIEW_TAG && !for_draw && self.shows_none(index) {
            return None;
        }
        // Lock-free fast path for settled slots (saves mutex contention across
        // recording threads and parallel `sync_heaps` workers).
        if tag == VIEW_TAG
            && quick_mirror()
            && self
                .quick
                .get(index as usize)
                .is_some_and(|k| k.load(Ordering::Acquire) == key)
            && let Some(view) = view_at(i, generation)
        {
            return Some(view);
        }
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read. Keep held `slotfree` slots
            // alive until `view_slots_returning` after in-flight lists land.
            if shown != 0 {
                if crate::slotfree::is_waiting(handle) {
                    return None;
                }
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.make_null(index);
                let _ = self.note_buffer(index, None, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return None;
        };
        if shown != key {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held (unmade after releasing `held`).
            let stale = self.note_buffer_with(index, Some(&view), for_draw, queue_tex);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            let keep_compatible_old = || -> bool {
                if !keep_views() {
                    return false;
                }
                let Some(old) = view_at(shown as u32, (shown >> 32) as u32) else {
                    return false;
                };
                let kin = kin(&old, &view);
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, Ordering::Relaxed);
                    return true;
                }
                // Keep `Kin::Moved | Kin::Sized` descriptors visible across slot
                // rewrites until upload completes and flips the live slot.
                if is_texture_view(&old) {
                    let kept = kin.kept(keep_shown());
                    rewritten(kin, kept);
                    return kept;
                }
                false
            };
            if later && keep_compatible_old() {
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            let kept = if later {
                None
            } else {
                make(&view, self.at(index))
            };
            if !later
                && kept.is_none()
                && let Some(tiled_res) = unshown_tiled_resource(&view)
            {
                // `Tiled` reserved texture has not finished its first GPU tile
                // upload yet (`first_shown().is_none()`): never poison `made`/`quick`
                // to `key` (which would stick the slot permanently as NULL).
                // Keep any compatible texture descriptor visible; otherwise write
                // null with `made = 0` and register `handle` to wake on `commit_shown()`.
                if !keep_compatible_old() {
                    self.quick_is(index, 0);
                    self.made.set(index, 0);
                    if !self.sampler {
                        null_for(&view, self.at(index));
                        self.put(index);
                    }
                    self.keep(index, None);
                }
                drop(held);
                super::wait_for(tiled_res, handle);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            self.quick_is(index, 0);
            self.made.set(index, if later { 0 } else { key });
            if kept.is_none() && !self.sampler {
                null_for(&view, self.at(index));
            }
            if kept.is_some() || !self.sampler {
                self.put(index);
            }
            self.keep(index, kept.flatten());
            self.quick_is(index, if later { 0 } else { key });
            drop(held);
            self.unmake_stale(index, stale);
        }
        Some(view)
    }

    fn warn_past_heap(&self, index: u32, for_draw: bool) {
        // Diagnostic (capped host heap): the highest title slot past the
        // host heap seen so far.
        static HIGHEST: AtomicU32 = AtomicU32::new(0);
        if HIGHEST.fetch_max(index, Ordering::Relaxed) < index {
            tracing::warn!(
                index,
                count = self.count,
                for_draw,
                "title slot past the host heap"
            );
        }
    }

    #[inline]
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, Ordering::Release);
        }
    }

    /// The records last seen of the title's placed heap (`step` bytes each),
    /// held while [`crate::descriptor::sync_heaps`] scans disjoint changed
    /// pages in parallel.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            copied.resize(self.count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied {
            at,
            len,
            step,
            _held: copied,
        }
    }

    /// Whether newly raw-copied `CONSTANT` / `PLACED` records wait
    /// [`COPIED_GRACE`] frames for a draw table before mirroring
    /// (`VICTORY_HEAP_SYNC=all`: mirror immediately).
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the last
    /// [`COPIED_FRAMES`] frames before `frame`.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && (now.wrapping_sub(stamp) & !TABLED_READ) <= COPIED_FRAMES
    }

    /// Returns true if every slot in `slots` was recently read through a draw
    /// table AND currently shows no host view (`shows_none`), allowing
    /// `sync_heaps` to skip the kernel `ReadProcessMemory` syscall for pure
    /// per-draw table pages with zero behavioral change.
    pub(crate) fn all_tabled_and_empty(&self, slots: std::ops::Range<u64>, frame: u64) -> bool {
        if self.sampler || !self.copied_waits() || !sync_skip_tabled() || slots.is_empty() {
            return false;
        }
        let start = slots.start.min(u64::from(self.count)) as u32;
        let end = slots.end.min(u64::from(self.count)) as u32;
        if start >= end {
            return false;
        }
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let tabled = &self.tabled[start as usize..end as usize];
        let keys = &self.made.keys[start as usize..end as usize];
        for (stamp_atom, key_atom) in tabled.iter().zip(keys.iter()) {
            let stamp = stamp_atom.load(std::sync::atomic::Ordering::Relaxed) & !TABLED_READ;
            if stamp == 0
                || (now.wrapping_sub(stamp) & !TABLED_READ) > COPIED_FRAMES
                || key_atom.load(Ordering::Acquire) != 0
            {
                return false;
            }
        }
        true
    }

    /// Delays newly raw-copied slots until `frame + COPIED_GRACE`.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        self.waiting
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back((frame, slots));
    }

    /// Drains slots that have waited at least [`COPIED_GRACE`] frames, deduplicated.
    pub(crate) fn copied_before(&self, frame: u64) -> Vec<u32> {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while waiting
            .front()
            .is_some_and(|(written, _)| written + COPIED_GRACE <= frame)
        {
            out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
        }
        drop(waiting);
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Whether host slot `index` currently shows no view (`made[index] == 0`), lock-free.
    #[inline]
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Whether slot `index` currently holds a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept.get_cloned(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Thread-local CPU-only staging descriptors (two CBV/SRV/UAV and two Sampler
/// slots per thread): views are created in non-shader-visible memory and copied
/// atomically into the live shader-visible heap via `CopyDescriptorsSimple` so
/// concurrent GPU shaders never read half-written descriptors (`VICTORY_VIEW_COPY=0`
/// falls back to in-place writes).
fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread owns disjoint slots.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make_heap = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain CPU-only descriptor heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no CPU staging heap for views: writing in place"))
                .ok()
            };
            let kinds = [
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            ];
            let heaps = [make_heap(kinds[0])?, make_heap(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage {
                starts,
                steps,
                _heaps: heaps,
            })
        })
        .as_ref()?;
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((view_home(shadow, address, len, view_elements(view)?), address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let mut shadow = crate::shadow::find(address, len)?;
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    {
        // SAFETY: a buffer view's union member.
        let own = unsafe { &mut desc.Anonymous.Buffer };
        if let (Some(start), Some(byte_len)) = (
            own.FirstElement
                .checked_mul(unit)
                .and_then(|d| address.checked_add(d)),
            u64::from(own.NumElements).checked_mul(unit),
        ) {
            let kind = (
                own.StructureByteStride,
                own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
                desc.Format.0 as u32,
            );
            let home = view_home(shadow.clone(), start, byte_len, kind);
            if !std::sync::Arc::ptr_eq(&home, &shadow) {
                // Its own bytes: it begins where they do.
                (shadow, offset) = (home, 0);
                own.FirstElement = 0;
            }
        }
    }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a live buffer.
    let mut resource = shadow.buffer.clone();
    let mut width = unsafe { resource.GetDesc() }.Width;
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 {
            once!(offset, element, "buffer view not on an element of its host copy");
            return None;
        }
        if offset % element != 0 {
            if let Some((grid_buf, grid_offset, grid_width)) = shadow.on_element(address, element) {
                resource = grid_buf;
                offset = grid_offset;
                width = grid_width;
            } else {
                once!(
                    offset,
                    element,
                    "buffer view not on an element of its host copy"
                );
                return None;
            }
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&resource, Some(&desc), at)
    };
    Some(Some(resource))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    mut address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let mut shadow = crate::shadow::find(address, len)?;
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    {
        // SAFETY: a buffer view's union member.
        let own = unsafe { &mut desc.Anonymous.Buffer };
        if let (Some(start), Some(byte_len)) = (
            own.FirstElement
                .checked_mul(unit)
                .and_then(|d| address.checked_add(d)),
            u64::from(own.NumElements).checked_mul(unit),
        ) {
            let kind = (
                own.StructureByteStride,
                own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
                desc.Format.0 as u32,
            );
            let home = view_home(shadow.clone(), start, byte_len, kind);
            if !std::sync::Arc::ptr_eq(&home, &shadow) {
                // Its own bytes: it begins where they do.
                (shadow, address) = (home, start);
                own.FirstElement = 0;
            }
        }
    }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(
    texture: &ID3D12Resource,
    casts: &[u32],
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    if view != own && casts.contains(&view) {
        return true;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        crate::formatviews::add(crate::formatviews::N::OtherFamily, 1);
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

fn srv_plane_slice(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u32 {
    // SAFETY: union variant matches `ViewDimension`.
    unsafe {
        match desc.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE2D => desc.Anonymous.Texture2D.PlaneSlice,
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => desc.Anonymous.Texture2DArray.PlaneSlice,
            _ => 0,
        }
    }
}

fn uav_requests_stencil(desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> bool {
    if matches!(desc.Format.0, 22 | 47 | 60..=65) {
        return true;
    }
    // SAFETY: union variant matches `ViewDimension`.
    unsafe {
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => desc.Anonymous.Texture2D.PlaneSlice == 1,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => desc.Anonymous.Texture2DArray.PlaneSlice == 1,
            _ => false,
        }
    }
}

/// Adjusts `MostDetailedMip` and `MipLevels` of an SRV whose host texture
/// dropped `base` top mips via `VICTORY_TEXTURE_DROP_MIPS`.
fn srv_from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32, host_mips: u32) {
    let shift = |first: &mut u32, levels: &mut u32| {
        let orig_first = *first;
        let new_first = orig_first.saturating_sub(base).min(host_mips.saturating_sub(1));
        if *levels != u32::MAX && *levels != 0 {
            let cut = base.saturating_sub(orig_first);
            *levels = levels.saturating_sub(cut).clamp(1, host_mips.saturating_sub(new_first).max(1));
        }
        *first = new_first;
    };
    // SAFETY: union variant matches `ViewDimension`.
    unsafe {
        match desc.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                shift(
                    &mut desc.Anonymous.Texture2D.MostDetailedMip,
                    &mut desc.Anonymous.Texture2D.MipLevels,
                );
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                shift(
                    &mut desc.Anonymous.Texture2DArray.MostDetailedMip,
                    &mut desc.Anonymous.Texture2DArray.MipLevels,
                );
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                shift(
                    &mut desc.Anonymous.TextureCube.MostDetailedMip,
                    &mut desc.Anonymous.TextureCube.MipLevels,
                );
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                shift(
                    &mut desc.Anonymous.TextureCubeArray.MostDetailedMip,
                    &mut desc.Anonymous.TextureCubeArray.MipLevels,
                );
            }
            _ => {}
        }
    }
}

/// `VICTORY_EMPTY_CONSTANTS` (default `null`; `0`/`off`/`raw` restores legacy):
/// map size-0 CBVs to a D3D12 null CBV (`BufferLocation=0, SizeInBytes=0`) so Intel Arc
/// reads zero instead of leftover memory at a real scratch/buffer address (clip planes).
pub(crate) fn empty_constants_null() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_EMPTY_CONSTANTS")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
            .is_none_or(|v| !matches!(v, "0" | "off" | "false" | "raw"))
    })
}

fn constant_desc_with(gpu: u64, size: u32, null_empty: bool) -> D3D12_CONSTANT_BUFFER_VIEW_DESC {
    if size == 0 && null_empty {
        return D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
    }
    D3D12_CONSTANT_BUFFER_VIEW_DESC {
        BufferLocation: gpu,
        SizeInBytes: constant_bytes(size),
    }
}

fn constant_desc(gpu: u64, size: u32) -> D3D12_CONSTANT_BUFFER_VIEW_DESC {
    constant_desc_with(gpu, size, empty_constants_null())
}

/// The bytes of a host constant buffer view for a title's of `size`:
/// whole 256s, capped at D3D12's 64 KiB CBV limit so oversized unused slots
/// never cause device removal.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let bytes = constant_bytes(size);
            if bytes == 0 {
                return None;
            }
            let shadow = crate::shadow::find(address, u64::from(bytes))?;
            let gpu = shadow.gpu(address);
            if !gpu.is_multiple_of(256) {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = constant_desc(gpu, size);
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, raw_desc) => {
            let resource = *resource as crate::object::This;
            if let Some(mut texture) = crate::resource::host_resource(resource) {
                let mut desc = raw_desc.as_ref().map(srv_desc);
                // If this depth-stencil texture was demoted to D32, either promote
                // it back when a shader requests the stencil plane, or rewrite
                // depth-plane SRV formats (`21`/`46`) to `R32_FLOAT` (`41`).
                if crate::resource::is_demoted_d32(resource)
                    && let Some(d) = desc.as_mut()
                {
                    let wants_stencil = d.Format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
                        || d.Format == DXGI_FORMAT_X24_TYPELESS_G8_UINT
                        || srv_plane_slice(d) == 1;
                    if wants_stencil {
                        crate::resource::mark_stencil_used(resource);
                        if crate::resource::is_demoted_d32(resource) {
                            return None;
                        }
                        texture = crate::resource::host_resource(resource)?;
                    } else if d.Format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
                        || d.Format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS
                    {
                        d.Format = DXGI_FORMAT_R32_FLOAT;
                    }
                }
                // Shift `MostDetailedMip` / `MipLevels` when `VICTORY_TEXTURE_DROP_MIPS`
                // dropped top mips from the host texture, then clamp to `tiles::first_shown`
                // so shaders never sample unmapped reserved-resource mip tiles.
                let copy = crate::resource::made_copy(resource);
                let base = copy.as_ref().map_or(0, |c| c.base);
                // SAFETY: a live resource.
                let own_desc = unsafe { texture.GetDesc() };
                let host_mips = u32::from(own_desc.MipLevels);
                if base > 0
                    && let Some(d) = desc.as_mut()
                {
                    srv_from_base(d, base, host_mips);
                }
                if let Some(tiled) = copy.as_ref().and_then(|c| c.tiled.as_ref()) {
                    // Never publish an unclamped SRV over unmapped reserved-resource tiles.
                    let first = tiled.first_shown()?;
                    if first > 0 {
                        let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: own_desc.Format,
                            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            Shader4ComponentMapping: 5768,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2D: D3D12_TEX2D_SRV {
                                    MostDetailedMip: 0,
                                    MipLevels: u32::MAX,
                                    PlaneSlice: 0,
                                    ResourceMinLODClamp: 0.0,
                                },
                            },
                        };
                        crate::tiles::show_from(desc.get_or_insert(whole), first, host_mips);
                    }
                }
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *raw_desc)) {
                            seen.push((own, *raw_desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?raw_desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let casts = copy.as_ref().map_or(&[][..], |c| c.casts());
                if !fits(&texture, casts, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        &texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some(Some(texture))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), raw_desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(mut texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            if crate::resource::is_demoted_d32(resource)
                && let Some(d) = desc.as_ref()
                && uav_requests_stencil(d)
            {
                crate::resource::mark_stencil_used(resource);
                if crate::resource::is_demoted_d32(resource) {
                    return None;
                }
                texture = crate::resource::host_resource(resource)?;
            }
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => &texture,
            };
            if !fits(texture, &[], desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture_with(view, true) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(dimension = resource[0], "placed unordered texture view not mirrored");
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct EvictPolicy {
    current_frame: u64,
    min_age_frames: u64,
    target_bytes: u64,
    max_slots: usize,
    min_bytes: u64,
}

/// Monotonic epoch bumped whenever bindless slots are unmade/evicted so command
/// lists invalidate `State::memo_epoch` cleanly across all recording threads.
static EVICTION_EPOCH: AtomicU64 = AtomicU64::new(0);

pub(crate) fn eviction_epoch() -> u64 {
    EVICTION_EPOCH.load(Ordering::Acquire)
}

pub(crate) fn bump_eviction_epoch() {
    EVICTION_EPOCH.fetch_add(1, Ordering::Release);
}

fn allow_heavy_live_evict(key: u64, bytes: u64, min_bytes: u64) -> bool {
    if bytes < min_bytes || key == 0 {
        return false;
    }
    let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
        return true;
    };
    crate::resource::is_heavy_bindless_view(&view, bytes, min_bytes)
}

fn evict_copy_target(view: &View) -> Option<crate::resource::EvictCopyTarget> {
    match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let addr = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some(crate::resource::EvictCopyTarget::Placed(addr, *resource))
        }
        View::Shader(ptr, _) if *ptr != 0 => Some(crate::resource::EvictCopyTarget::Direct(*ptr)),
        _ => None,
    }
}

/// Detaches eligible host texture copies and sends all released COM objects to
/// `host::retire` strictly outside `Made`, `KeptSlots`, `bindless_lru`, and
/// `TEXTURES` locks.
fn retire_unmade_outside_locks(
    retired_kept: Vec<ID3D12Resource>,
    evict_targets: Vec<crate::resource::EvictCopyTarget>,
) {
    if retired_kept.is_empty() && evict_targets.is_empty() {
        return;
    }
    let held_raws: Vec<usize> = retired_kept
        .iter()
        .map(|r| windows::core::Interface::as_raw(r) as usize)
        .collect();
    let retired_hosts = if evict_targets.is_empty() {
        Vec::new()
    } else {
        crate::resource::take_evicted_host_copies(&evict_targets, &held_raws)
    };
    if !retired_kept.is_empty() || !retired_hosts.is_empty() {
        let pending_res = (retired_kept.len().max(retired_hosts.len()) as u64).max(1);
        let pending_bytes: u64 = retired_hosts.iter().map(|h| h.resident_bytes()).sum();
        crate::host::retire_counted(pending_res, pending_bytes, (retired_kept, retired_hosts));
    }
}

/// Bindless texture slots rotated out under VRAM pressure: `[slots, bytes]`.
pub(crate) static EVICTED_BINDLESS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of its kind).
    Moved,
    /// One of the same format and aspect ratio in another size (streamed mip upgrade/downgrade).
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the old one can read.
    None,
}

impl Kin {
    /// Whether the slot keeps showing the old descriptor across rewrite, by [`keep_shown`].
    fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of `old` (currently shown in a slot) and `new` (written into the slot).
fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if from[0] == to[0] && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc))
            if crate::resource::buffer_bytes(*r as crate::object::This).is_none() =>
        {
            desc[1]
        }
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot written with a view of another texture keeps showing the old
/// one until the new one uploads (`VICTORY_KEEP_SHOWN`, default `1`):
/// `0`: never; `1`: `Kin::Moved | Kin::Sized`; `2`: any of the same dimension.
fn keep_shown() -> u8 {
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SHOWN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1)
    })
}

/// Slots that showed a texture and were written with another, by [`Kin`]
/// (moved, sized, other, none) and total kept.
static REWRITTEN: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        tracing::info!(
            "slots rewritten with another texture: {} moved, {} sized, {} other, {} incompatible; {} kept meanwhile (VICTORY_KEEP_SHOWN)",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed)
        );
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            resource[0] != 1 && resource == other && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader or unordered access view of a texture the title placed in memory
/// itself, as a view of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    placed_texture_with(view, false)
}

fn placed_texture_with(view: &View, making: bool) -> Option<View> {
    const BUFFER: u32 = 1;
    match view {
        View::Placed(false, resource, desc) if resource[0] != BUFFER => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: Option<[u32; 10]> = desc[..10].try_into().ok();
            let format = if desc[0] != 0 { desc[0] } else { resource[8] };
            match crate::resource::cast_at(address, resource, format) {
                Some(Ok((written, copy))) => {
                    if making {
                        crate::formatviews::add(crate::formatviews::N::Views, 1);
                        copy.note_cast_view();
                    }
                    return Some(View::Shader(written as usize, words));
                }
                Some(Err(why)) if making => {
                    use crate::formatviews::{N, add};
                    add(
                        match why {
                            crate::resource::CastLeft::Shape => N::LeftShape,
                            crate::resource::CastLeft::NotCastable => N::LeftNotCastable,
                        },
                        1,
                    );
                }
                _ => {}
            }
            let texture = crate::resource::texture_at(address, resource)?;
            Some(View::Shader(texture as usize, words))
        }
        View::Placed(true, resource, desc) if resource[0] != BUFFER => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let (texture, reused) = crate::resource::unordered_texture_at(address, resource)?;
            log_placed_uav_texture(address, resource, desc, reused);
            Some(View::Unordered(texture as usize, 0, desc[..10].try_into().ok()))
        }
        _ => None,
    }
}

fn log_placed_uav_texture(address: u64, resource: &[u32; 14], desc: &[u32; 16], reused: bool) {
    static SEEN: Mutex<Vec<(u64, u32, u32)>> = Mutex::new(Vec::new());
    let key = (address, resource[8], desc[0]);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 32 && !seen.contains(&key) {
        seen.push(key);
        let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
        tracing::info!(
            address = format_args!("{address:#x}"),
            dim = resource[0],
            width,
            height = resource[6],
            layers = resource[7] & 0xffff,
            mips = resource[7] >> 16,
            res_fmt = resource[8],
            flags = format_args!("{:#x}", resource[12]),
            view_fmt = desc[0],
            view_dim = desc[1],
            mip_slice = desc[2],
            first_slice = desc[3],
            reused_target = reused,
            "placed unordered texture view mirrored"
        );
    }
}

/// If `view` refers to a `Tiled` reserved texture whose first GPU tile upload
/// has not completed yet (`first_shown().is_none()`), returns its title resource
/// handle so [`HostHeap::mirror_words_inner`] avoids poisoning `made`/`quick` to
/// a null SRV and registers the slot to wake once `commit_shown()` lands.
fn unshown_tiled_resource(view: &View) -> Option<usize> {
    let resource = match view {
        View::Shader(r, _) => *r,
        View::Placed(false, res, desc) if res[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::resource::texture_at(address, res)? as usize
        }
        _ => return None,
    };
    let copy = crate::resource::made_copy(resource as crate::object::This)?;
    copy.tiled
        .as_ref()
        .is_some_and(|t| t.first_shown().is_none())
        .then_some(resource)
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// The records last seen of a placed heap, held while [`crate::descriptor::sync_heaps`]
/// scans disjoint changed pages in parallel ([`HostHeap::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: bytes are accessed only through `changes`, whose callers guarantee
// disjoint slot ranges from disjoint merged heap pages; `_held` stays on the
// owning thread for the lifetime of the parallel sweep.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// Pushes slots in `records` (starting at `first`) that differ from the
    /// last-seen snapshot into `out` and updates the snapshot.
    ///
    /// # Safety
    /// No other concurrent call on `self` may access any slot in
    /// `first..first + records.len() / self.step`.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: `[at..end]` lies within `self.len` and is disjoint across callers.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }
}

/// Compares `last` and `records` (`step` bytes/slot, starting at `first`),
/// pushing differing slot indices into `out` and updating `last`.
/// Fast-skips unchanged chunks in a single vectorized `memcmp` pass before
/// filtering differing `>= 4 KiB` chunks at 4 KiB then 16-slot granularity.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    let len = last.len().min(records.len());
    let (last, records) = (&mut last[..len], &records[..len]);
    if last == records {
        return;
    }
    const AT_A_TIME: usize = 16;
    let sub_block = AT_A_TIME * step;
    let coarse_slots = 4096usize
        .checked_div(step)
        .map_or(0, |s| (s / AT_A_TIME) * AT_A_TIME);
    let coarse_block = coarse_slots * step;
    if len > coarse_block && coarse_block > sub_block {
        for (c, (c_old, c_new)) in last
            .chunks_mut(coarse_block)
            .zip(records.chunks(coarse_block))
            .enumerate()
        {
            if c_old == c_new {
                continue;
            }
            changed_records_16(c_old, c_new, step, first + (c * coarse_slots) as u32, out);
        }
    } else {
        changed_records_16(last, records, step, first, out);
    }
}

fn changed_records_16(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arc_view_limit_stays_portable_even_if_driver_accepts_more() {
        let fits = |count| {
            assert!(count <= PORTABLE_VIEWS);
            true
        };
        assert_eq!(view_count(true, Some(u32::MAX), fits), PORTABLE_VIEWS);
        assert_eq!(view_count(true, None, fits), PORTABLE_VIEWS);
        assert_eq!(view_count(true, Some(800_000), fits), 800_000);
        assert_eq!(view_count(true, Some(0), fits) - 1, DYNAMIC);
        assert_eq!(view_count(false, None, |_| true), UNCAPPED_VIEWS);
        assert_eq!(view_count(false, Some(800_000), |_| false), PORTABLE_VIEWS);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn placed_2d_uav_texture_is_mirrored() {
        let Some(host) = host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        // 64x64 R16_UINT Texture2D with ALLOW_UNORDERED_ACCESS (flags = 4).
        let res = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 57, 1, 0, 0, 4, 0];
        let mut desc = [0u32; 16];
        desc[0] = 57; // DXGI_FORMAT_R16_UINT
        desc[1] = 4; // D3D12_UAV_DIMENSION_TEXTURE2D
        let addr: u64 = 0x1_7000_0000;
        desc[10] = addr as u32;
        desc[11] = (addr >> 32) as u32;
        let view = View::Placed(true, res, desc);
        assert!(matches!(placed_texture(&view), Some(View::Unordered(_, 0, Some(_)))));
        let made = make(&view, heap.cpu(0));
        assert!(made.as_ref().is_some_and(Option::is_some), "placed 2D UAV must produce a host texture");
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// Under `Rule::Overlap` (`VICTORY_STALE_TEXTURES=overlap`), a view written
    /// over memory that older views describe otherwise makes those stale; views
    /// of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans {
            rule: Rule::Overlap,
            ..Default::default()
        };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Under `Rule::Start` (`HEAD = 4096`), packed neighbours starting >= 4 KiB
    /// apart do not kill each other as stale, while a texture written at the
    /// same start with another length or within `HEAD` bytes replaces the old
    /// one; `reaches()` and `slots_holding()` respect each texture's held range.
    #[test]
    fn rule_start_packed_neighbours_are_not_stale_and_same_head_is_stale() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0x7_0000_0000u64;
        // Three 512x256 textures packed 0x2000 and 0x6000 apart (full size 0x2c000 each).
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        assert_eq!(spans.next_start(at, at + 0x2c000), Some(at + 0x2000));
        assert_eq!(spans.next_start(at + 0x2000, at + 0x2e000), Some(at + 0x6000));

        // `shows` + `reaches`: slot 1 holds only up to `at + 0x2000`, so a
        // write at `at + 0x2000` does NOT reach slot 1, and `slots_holding`
        // names slot 2 alone.
        spans.shows(1, 3, at + 0x2000);
        spans.shows(2, 2, at + 0x6000);
        assert_eq!(spans.first_viewed(at), Some(3));
        assert!(!spans.reaches(1, at + 0x2000));
        assert!(spans.reaches(1, at + 0x1000));
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);

        // Another length from the same start replaces slot 1, leaving slot 2 & 3 intact.
        assert_eq!(spans.note(4, at, at + 0xb000, true), [1]);
        assert!(!spans.first.contains_key(&1));
        // A start inside the first 4 KiB (`HEAD`) replaces slot 4; a start just
        // before slot 2 (`at + 0x1800`) replaces slot 2.
        assert_eq!(spans.note(5, at + 0x800, at + 0x1800, true), [4]);
        assert_eq!(spans.note(6, at + 0x1800, at + 0x4800, true), [2]);
        // Exactly 4 KiB apart: both stay.
        assert!(spans.note(7, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view (`newer = false`) that clashes is ignored, nothing stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
    }

    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans {
            rule: Rule::Never,
            ..Default::default()
        };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    #[test]
    fn kin_classifies_same_moved_sized_other_and_none() {
        let texture = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let mut twice = texture;
        (twice[4], twice[6]) = (1024, 512);
        let mut square = texture;
        square[6] = 512;
        let view = |resource: [u32; 14], fmt: u32, dim: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[10], desc[11]) = (fmt, dim, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let old = view(texture, 98, 4, 0x1000_0000);
        let mut buffer = texture;
        buffer[0] = 1;
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x1000_0000)), Kin::Same);
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x2000_0000)), Kin::Moved);
        assert_eq!(kin(&old, &view(twice, 98, 4, 0x2000_0000)), Kin::Sized);
        assert_eq!(kin(&old, &view(square, 98, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(twice, 83, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(texture, 98, 9, 0x2000_0000)), Kin::None);
        assert_eq!(kin(&old, &view(buffer, 98, 1, 0x2000_0000)), Kin::None);
        for (k, expected) in [
            (Kin::Same, [true, true, true]),
            (Kin::Moved, [false, true, true]),
            (Kin::Sized, [false, true, true]),
            (Kin::Other, [false, false, true]),
            (Kin::None, [false, false, false]),
        ] {
            assert_eq!([0, 1, 2].map(|keep| k.kept(keep)), expected, "{k:?}");
        }
    }

    /// Whose the memory of a view is: the slot's own span, no other's, or
    /// one that says otherwise.
    #[test]
    fn spans_say_whose_memory_a_view_is() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.claim(1, 0x1000, 0x3000), (Claim::Own, None));
        // Another slot's view of the same texture, or >= HEAD away.
        assert_eq!(spans.claim(2, 0x1000, 0x3000), (Claim::Free, None));
        assert_eq!(spans.claim(2, 0x5000, 0x6000), (Claim::Free, None));
        // The same start with another length; another start within HEAD.
        assert_eq!(spans.claim(2, 0x1000, 0x2000), (Claim::SameStart, Some((0x1000, 0x3000))));
        assert_eq!(spans.claim(2, 0x800, 0x2000), (Claim::Other, Some((0x1000, 0x3000))));
    }

    /// A view that fell out of the queue with its memory there and nothing
    /// to show for it goes back; one a newer view speaks against does not.
    #[test]
    fn a_texture_sweep_finds_views_nothing_brings_up_to_date() {
        let Some(host) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        // Below 2^40, as a title's memory is.
        // SAFETY: new memory, left to the process.
        let at = unsafe {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            VirtualAlloc(0x7d_4000_0000usize as *const _, 1 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as u64
        };
        if at == 0 {
            return; // taken
        }
        let mut slots = vec![[0u32; 8]; 8];
        let base = slots.as_mut_ptr() as u64;
        let handle = |index: u32| Some(base + u64::from(index) * 32);
        let resource = [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |width: u32, address: u64| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            let mut resource = resource;
            resource[4] = width;
            View::Placed(false, resource, desc)
        };
        super::super::record(handle(1).unwrap(), view(64, at));
        super::super::record(handle(2).unwrap(), view(64, at + 0x8_0000));
        // A newer, wider texture in the second one's memory.
        host.note_buffer(5, Some(&view(128, at + 0x8_0000)), false);
        let queued = || -> Vec<u32> { host.texture_slots_due_with_budget(u64::MAX, 8, true).0.into_iter().map(|d| d.0).collect() };
        for slot in queued() {
            host.textures.lock().unwrap().remove(slot);
        }
        let mut counts = [0; 10];
        host.sweep_part(0..8, handle, 50, false, &mut counts);
        assert_eq!(counts, [2, 0, 0, 0, 0, 0, 1, 1, 0, 0]);
        assert_eq!(queued(), []);
        host.sweep_part(0..8, handle, 50, true, &mut counts);
        assert_eq!(queued(), [1]);
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let _one = REMAPPED_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due_with_budget(at, 8, true).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due_with_budget(u64::MAX, 8, true).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> {
            heap.texture_slots_due_with_budget(at, 8, true)
                .0
                .into_iter()
                .map(|d| d.0)
                .collect()
        };
        let at = 0x7fec_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Still waiting for first upload: held, not uploaded before, nothing made due.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due_with_budget(u64::MAX, 8, true).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Outside range: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under range, count-only (`due = false`): stays out of queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under range, `due = true`: due `PAGE_WRITE_AFTER` frames later.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// The tests that take [`REMAPPED`] and [`OVERFLOWED`], one at a time.
    static REMAPPED_TESTS: Mutex<()> = Mutex::new(());

    /// Ranges dropped on overflow make every placed slot due at the next
    /// pass, once; the pass after has nothing to do.
    #[test]
    fn overflowed_ranges_make_every_placed_slot_due_once() {
        let _one = REMAPPED_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due_with_budget(at, 8, true).0.into_iter().map(|d| d.0).collect() };
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(3, Some(&view), false).is_empty());
        let (queued, write) = heap.texture_slots_due_with_budget(u64::MAX, 8, true).0[0];
        assert_eq!(queued, 3);
        heap.texture_slot_done(3, write, None);
        REMAPPED.lock().unwrap().clear();
        OVERFLOWED.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(51), [3]);
        assert_eq!(heap.texture_slots_remapped(52), 0);
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due_with_budget(at, 8, true).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release_batch(&[(a, 50)]);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn host_heap_release_clears_kept_com_references() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let Some(buf) = host.uav_buffer(4096) else {
            return;
        };
        let slot = heap.dynamic(2).expect("2 dynamic slots");
        assert_eq!(crate::host::references(&buf), 1);
        heap.keep(slot, Some(buf.clone()));
        assert_eq!(crate::host::references(&buf), 2, "slot must hold COM ref while active");
        heap.release_batch(&[(slot, 2)]);
        // Other GPU tests may have submissions in flight, so retirement can still hold the resource.
        assert!(!heap.kept.is_some(slot));
    }

    #[test]
    fn encode_stride_distinguishes_cbv_buffer_and_non_buffer() {
        let cbv = View::Constant(0x1000, 256);
        assert_eq!(
            HostHeap::encode_stride_with(Some(&cbv), None, true),
            victory_shader::emit::STRIDE_CBV
        );
        assert_eq!(HostHeap::encode_stride_with(Some(&cbv), None, false), 0);
        assert_eq!(HostHeap::encode_stride_with(None, None, true), 0);
        let srv_tex = View::Shader(0, None);
        assert_eq!(HostHeap::encode_stride_with(Some(&srv_tex), None, true), 0);
        assert_eq!(HostHeap::encode_stride_with(Some(&srv_tex), Some(16), true), 16);
    }

    #[test]
    fn bindless_reclaim_keeps_live_slots_and_eviction_requeues_on_room_recovery() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let Some(buf_live_old) = host.uav_buffer(4096) else {
            return;
        };
        let Some(buf_live_new) = host.uav_buffer(4096) else {
            return;
        };
        let Some(buf_stale) = host.uav_buffer(4096) else {
            return;
        };
        heap.made.set(0, 1);
        heap.made.set(1, 2);
        heap.made.set(2, 3);
        heap.keep(0, Some(buf_live_old.clone()));
        heap.keep(1, Some(buf_live_new.clone()));
        heap.keep(2, Some(buf_stale.clone()));
        // Slot 0 uploaded at frame 10, slot 1 uploaded at 10 then re-uploaded at 50 (dedup),
        // slot 2 uploaded at 12 and later unmapped.
        heap.note_bindless_uploaded(0, 10, 64 << 20);
        heap.note_bindless_uploaded(1, 10, 64 << 20);
        heap.note_bindless_uploaded(2, 12, 32 << 20);
        heap.note_bindless_uploaded(1, 50, 64 << 20);
        assert_eq!(crate::host::references(&buf_live_old), 2);
        assert_eq!(crate::host::references(&buf_live_new), 2);
        assert_eq!(crate::host::references(&buf_stale), 2);

        // Phase 1 (safe reclaim): ONLY unmapped/stale slot 2 is unmade; live slots 0 and 1 stay intact.
        let (reclaimed, reclaimed_bytes) = heap.reclaim_stale_bindless_with(8, |index, key| {
            if key == 0 {
                BindlessState::Unmade
            } else if index == 2 {
                BindlessState::Unmapped
            } else {
                BindlessState::Live
            }
        });
        assert_eq!((reclaimed, reclaimed_bytes), (1, 32 << 20));
        assert!(!heap.kept.is_some(2));
        assert_eq!(crate::host::references(&buf_live_old), 2);
        assert_eq!(crate::host::references(&buf_live_new), 2);

        // Phase 2 (hard `!room` last resort at frame 60, min_age=32):
        // slot 0 (age 50) is evicted and saved in `evicted_live`;
        // slot 1 (re-uploaded at 50, age 10) is NOT fooled by its stale frame-10 entry.
        let (slots, bytes) =
            heap.evict_bindless_lru_with(60, 32, 128 << 20, 8, |_, key| {
                if key == 0 { BindlessState::Unmade } else { BindlessState::Live }
            });
        assert_eq!((slots, bytes), (1, 64 << 20));
        assert!(!heap.kept.is_some(0));
        assert_eq!(
            crate::host::references(&buf_live_new),
            2,
            "recently re-uploaded bindless slot must not be evicted"
        );

        // Once VRAM room recovers, evicted live slot 0 is put back into `due` (never permanent NULL).
        assert_eq!(heap.requeue_evicted_bindless(65, 8), 1);
        let (due, _) = heap.texture_slots_due_with_budget(65, 8, true);
        assert_eq!(
            due.iter().map(|&(slot, _)| slot).collect::<Vec<_>>(),
            vec![0],
            "evicted live bindless slot must return to TextureQueue once VRAM room recovers"
        );
        // Fallback eviction with lower min_age=4 when min_age=24 yields 0 under `!room`:
        heap.note_bindless_uploaded(2, 62, 64 << 20);
        let (none, _) = heap.evict_bindless_lru_with(68, 24, 128 << 20, 8, |_, _| BindlessState::Live);
        assert_eq!(none, 0);
        let (fell_back, fell_bytes) =
            heap.evict_bindless_lru_with(68, 4, 128 << 20, 8, |_, _| BindlessState::Live);
        assert_eq!((fell_back, fell_bytes), (2, 128 << 20));
    }

    #[test]
    fn bindless_evict_protects_small_and_protected_slots_clears_quick_and_bumps_epoch() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let Some(buf_small) = host.uav_buffer(4096) else {
            return;
        };
        let Some(buf_protected) = host.uav_buffer(4096) else {
            return;
        };
        let Some(buf_heavy) = host.uav_buffer(4096) else {
            return;
        };
        for (slot, key, buf) in [(0, 11, &buf_small), (1, 12, &buf_protected), (2, 13, &buf_heavy)] {
            heap.made.set(slot, key);
            heap.quick_is(slot, key);
            heap.keep(slot, Some(buf.clone()));
        }
        heap.note_bindless_uploaded(0, 10, 128 << 10); // small < 512 KiB
        heap.note_bindless_uploaded(1, 10, 4 << 20);   // protected (UI/lightmap/etc.)
        heap.note_bindless_uploaded(2, 10, 8 << 20);   // heavy streamed world texture

        let epoch_before = eviction_epoch();
        let policy = EvictPolicy {
            current_frame: 60,
            min_age_frames: 24,
            target_bytes: 16 << 20,
            max_slots: 16,
            min_bytes: 512 << 10,
        };
        let (evicted, bytes) = heap.evict_bindless_lru_with_sparse(
            policy,
            None,
            |_, key| if key == 0 { BindlessState::Unmade } else { BindlessState::Live },
            |_slot, key, _| key != 12,
        );
        assert_eq!((evicted, bytes), (1, 8 << 20));
        assert!(eviction_epoch() > epoch_before, "eviction must bump global eviction epoch");
        assert_eq!(heap.quick[0].load(Ordering::Acquire), 11);
        assert_eq!(heap.quick[1].load(Ordering::Acquire), 12);
        assert_eq!(heap.quick[2].load(Ordering::Acquire), 0, "evicted slot must zero quick cache");
        assert_eq!(heap.made.get(2), Some(0));
        assert_eq!(crate::host::references(&buf_small), 2);
        assert_eq!(crate::host::references(&buf_protected), 2);
        assert!(!heap.kept.is_some(2));
    }

    #[test]
    fn bindless_evict_prioritizes_sparse_pool_blocks_before_dense_fifo() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let Some(buf_dense) = host.uav_buffer(4096) else {
            return;
        };
        let Some(buf_sparse) = host.uav_buffer(4096) else {
            return;
        };
        heap.made.set(0, 101);
        heap.made.set(1, 102);
        heap.keep(0, Some(buf_dense.clone()));
        heap.keep(1, Some(buf_sparse.clone()));
        heap.note_bindless_uploaded_in_block(0, 10, 8 << 20, Some(1));
        heap.note_bindless_uploaded_in_block(1, 20, 8 << 20, Some(7));

        let mut sparse = FastSet::default();
        sparse.insert(7);
        let policy = EvictPolicy {
            current_frame: 60,
            min_age_frames: 24,
            target_bytes: 8 << 20,
            max_slots: 1,
            min_bytes: 512 << 10,
        };
        let (evicted, bytes) = heap.evict_bindless_lru_with_sparse(
            policy,
            Some(&sparse),
            |_, key| if key == 0 { BindlessState::Unmade } else { BindlessState::Live },
            |_, _, _| true,
        );
        assert_eq!((evicted, bytes), (1, 8 << 20));
        assert!(!heap.kept.is_some(1), "sparse block slot must evict first");
        assert_eq!(crate::host::references(&buf_dense), 2, "dense block slot must stay intact");
    }

    #[test]
    fn evict_bindless_lru_preserves_age_of_smaller_entries_for_fallback() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let Some(buf_med) = host.uav_buffer(4096) else {
            return;
        };
        heap.made.set(0, 201);
        heap.keep(0, Some(buf_med.clone()));
        heap.note_bindless_uploaded_in_block(0, 10, 256 << 10, None);

        // First tier (>= 512 KiB) must skip the 256 KiB slot WITHOUT resetting its age.
        let p512 = EvictPolicy {
            current_frame: 60,
            min_age_frames: 24,
            target_bytes: 1 << 20,
            max_slots: 8,
            min_bytes: 512 << 10,
        };
        assert_eq!(
            heap.evict_bindless_lru_with_sparse(p512, None, |_, _| BindlessState::Live, |_, _, _| true),
            (0, 0)
        );
        // Immediate fallback tier (>= 128 KiB) at the same frame must see age 50 >= 16 and evict it.
        let p128 = EvictPolicy {
            current_frame: 60,
            min_age_frames: 16,
            target_bytes: 1 << 20,
            max_slots: 8,
            min_bytes: 128 << 10,
        };
        assert_eq!(
            heap.evict_bindless_lru_with_sparse(p128, None, |_, _| BindlessState::Live, |_, _, _| true),
            (1, 256 << 10)
        );
        assert!(!heap.kept.is_some(0));
    }

    #[test]
    fn views_off_their_elements_are_told() {
        // Raw view 8 bytes into its host copy (colour-bake parameter block).
        assert!(off_elements(8, 0, true, 4));
        assert!(!off_elements(0, 0, true, 4));
        assert!(!off_elements(48, 0, true, 4));
        // Structured view off both 16 bytes and its stride (456-byte culling constants).
        assert!(!off_elements(456, 456, false, 0));
        assert!(!off_elements(32, 456, false, 0));
        assert!(off_elements(100, 456, false, 0));
        assert!(off_elements(8, 32, false, 0));
        assert!(!off_elements(8, 8, false, 0));
        // 12-byte typed elements (`R32G32B32_FLOAT`) on 16-byte ring offsets not divisible by 12.
        assert!(off_elements(15_151_232, 0, false, 12));
        assert!(!off_elements(48, 0, false, 12));
        assert!(!off_elements(12, 0, false, 4));
        assert!(off_elements(12, 0, false, 8));
    }

    #[test]
    fn views_off_their_elements_get_a_copy_of_their_bytes() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let memory = vec![0u64; 1 << 13];
        let start = (memory.as_ptr() as u64).next_multiple_of(4096);
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        let view = |address: u64, words: [u32; 10], width_bytes: u32| {
            let resource: [u32; 14] = [1, 0, 0, 0, width_bytes, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |v: &View| {
            let made = make(v, at).expect("a view").expect("a buffer");
            // SAFETY: a live buffer.
            unsafe { made.GetDesc() }.Width
        };
        // `shadow::find` places loose memory on a 4 MiB window, so make the
        // test offsets deterministic against the actual window offset regardless
        // of OS heap ASLR (e.g. `4096 + 8 == 9 * 456`, and `8192 + 16 == 684 * 12`).
        let base_off = start & ((4 << 20) - 1);
        let bad_456 = if (base_off + 8).is_multiple_of(456) { 24 } else { 8 };
        let bad_12 = [0u64, 16, 32]
            .into_iter()
            .find(|&o| !(base_off + o).is_multiple_of(12))
            .unwrap();
        let ok_12 = [0u64, 16, 32]
            .into_iter()
            .find(|&o| (base_off + o).is_multiple_of(12))
            .unwrap();
        // Misaligned raw (offset 8), structured (stride 456), and 12-byte typed (`R32G32B32_FLOAT`=6).
        for (off, words, len) in [
            (8u64, [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0], 128u64),
            (bad_456, [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0], 4 * 456),
            (bad_12, [6, 1, 5768, 0, 0, 0, 16, 0, 0, 0], 16 * 12),
        ] {
            let v = view(start + off, words, len as u32);
            assert_eq!(width(&v), len.max(512).next_multiple_of(512));
            let (copy, address, bytes) = buffer_copy(&v).unwrap();
            assert_eq!(
                (copy.span(), address, bytes),
                ((start + off, len), start + off, len)
            );
        }
        // Aligned views continue to use the buffer's shared host copy.
        for (off, words, len) in [
            (16u64, [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0], 128u64),
            (32u64, [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0], 4 * 456),
            (ok_12, [6, 1, 5768, 0, 0, 0, 16, 0, 0, 0], 16 * 12),
        ] {
            let v = view(start + off, words, len as u32);
            let (copy, ..) = buffer_copy(&v).unwrap();
            assert_ne!(copy.span().0, start + off, "its buffer's copy");
            // SAFETY: a live buffer.
            assert_eq!(width(&v), unsafe { copy.buffer.GetDesc() }.Width);
        }
    }

    #[test]
    fn constant_bytes_clamps_to_64k_and_view_kind_tags_integers() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        assert_eq!(constant_bytes(0), 0);
        assert_eq!(constant_bytes(480), 512);
        assert_eq!(constant_bytes(64 << 10), 64 << 10);
        assert_eq!(constant_bytes(u32::MAX), 64 << 10);
        let null_cbv = constant_desc_with(0x1000_0000, 0, true);
        assert_eq!((null_cbv.BufferLocation, null_cbv.SizeInBytes), (0, 0));
        let raw_cbv = constant_desc_with(0x1000_0000, 0, false);
        assert_eq!((raw_cbv.BufferLocation, raw_cbv.SizeInBytes), (0x1000_0000, 0));
        let live_cbv = constant_desc_with(0x1000_0000, 480, true);
        assert_eq!((live_cbv.BufferLocation, live_cbv.SizeInBytes), (0x1000_0000, 512));
        let uav = |format: u32, stride: u32, flags: u32| {
            let resource: [u32; 14] = [1, 0, 0, 0, 64, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            desc[0] = format;
            desc[1] = 1;
            desc[4] = 8;
            desc[5] = stride;
            desc[7] = flags;
            View::Placed(true, resource, desc)
        };
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(12, 8, 0)), 0, "structured buffer");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw buffer");
        let (stride, kind) = view_stride_and_kind(&uav(12, 0, 0));
        assert_eq!(stride.map(|s| s | kind), Some(8 | VIEW_INTEGER));
    }

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed
                    .wrapping_mul(0x5851_F42D_4C95_7F2D)
                    .wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut expected = Vec::new();
            for i in 0..count {
                if random() % 11 == 0 {
                    now[i * step + random() % step] ^= 1;
                    expected.push(100 + i as u32);
                }
            }
            let mut found = Vec::new();
            changed_records(&mut last, &now, step, 100, &mut found);
            assert_eq!(found, expected);
            assert_eq!(last, now);
        }
        // Untouched all-zero page hits the fast equality path cleanly.
        let mut zeros_last = vec![0u8; 4096];
        let zeros_now = vec![0u8; 4096];
        let mut found = Vec::new();
        changed_records(&mut zeros_last, &zeros_now, 32, 0, &mut found);
        assert!(found.is_empty());

        // Identical non-zero 64 KiB page hits fast equality path with zero allocations/diffs.
        let non_zero: Vec<u8> = (0..65536usize).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
        let mut same_last = non_zero.clone();
        changed_records(&mut same_last, &non_zero, 32, 1000, &mut found);
        assert!(found.is_empty());

        // Sparse single-slot and multi-slot changes across 4 KiB sub-blocks on a 64 KiB page.
        let mut sparse_last = non_zero.clone();
        let mut sparse_now = non_zero.clone();
        // Change 1 slot in 4 KiB block 0 (slot 3), 0 in blocks 1..4, 2 slots in block 5, 1 in last block.
        sparse_now[3 * 32 + 4] ^= 0x55;
        let b5 = 5 * 4096;
        sparse_now[b5 + 10 * 32] ^= 0x11;
        sparse_now[b5 + 127 * 32 + 31] ^= 0x80;
        let b15 = 15 * 4096;
        sparse_now[b15 + 127 * 32] ^= 0x01;
        changed_records(&mut sparse_last, &sparse_now, 32, 2000, &mut found);
        assert_eq!(
            found,
            vec![2000 + 3, 2000 + 5 * 128 + 10, 2000 + 5 * 128 + 127, 2000 + 15 * 128 + 127]
        );
        assert_eq!(sparse_last, sparse_now);
    }

    #[cfg(windows)]
    #[test]
    fn clear_slots_batch_clears_made_buffers_and_kept_across_shards() {
        let Some(host_heap) = HostHeap::new(false, 600) else {
            return;
        };
        let buf = crate::host::host().and_then(|h| h.uav_buffer(256));
        let Some(buf) = buf else {
            return;
        };
        let slots = [0u32, 1, 2, 5, 255, 256, 257, 512];
        for &idx in &slots {
            let key = 0x0001_0000_0001u64 + u64::from(idx);
            let _held = host_heap.made.lock(idx);
            host_heap.made.set(idx, key);
            host_heap.quick_is(idx, key);
            host_heap.buffers.put(idx);
            host_heap.keep(idx, Some(buf.clone()));
        }
        // Unuploaded (`made == 0`) queued slots must also be purged from `textures`,
        // `bindless_lru`, and `pending_publish` so freed slots never clog the queue.
        host_heap.textures.lock().unwrap().written(300, 1, 0, false);
        host_heap.note_bindless_uploaded(300, 1, 1 << 20);
        host_heap.mark_pending_publish(300, 777);
        host_heap.clear_slots_batch(&[0, 1, 2, 5, 255, 256, 257, 300, 512, 9999]);
        for &idx in &slots {
            assert!(host_heap.shows_none(idx), "slot {idx} should be null");
            assert!(!host_heap.kept.is_some(idx), "slot {idx} kept should be cleared");
        }
        assert!(host_heap.buffer_slots().is_empty());
        assert!(!host_heap.has_pending_publish(300));
        assert!(host_heap.texture_slots_due_classified(2, 16).0.is_empty());
        assert!(!host_heap.bindless_lru.lock().unwrap().latest.contains_key(&300));
    }

    #[test]
    fn dynamic_ring_alloc_slab_wrap_release_and_fragmentation() {
        // Non-multiple-of-64 capacity ensures trailing bits past `cap` stay sealed.
        let mut ring = DynamicRing::new(150);
        assert_eq!(ring.alloc_range(4, 128), Some((0, 128)));
        assert_eq!(ring.free, 22);
        // Only 22 slots left at tail: slab shrinks cleanly to 22 instead of refusing.
        assert_eq!(ring.alloc_range(8, 128), Some((128, 22)));
        assert_eq!(ring.free, 0);
        assert_eq!(ring.alloc_range(1, 16), None);
        assert_eq!(ring.too_long, u32::MAX, "too_long only records fragmentation when free >= min_n");

        // Fragment into two 5-slot holes (`free == 10` total, max contiguous = 5):
        // asking for 6 fails and records `too_long == 6`; double release is idempotent.
        assert_eq!(ring.release(20, 5), 5);
        assert_eq!(ring.release(60, 5), 5);
        assert_eq!(ring.release(60, 5), 0, "double release must be idempotent");
        assert_eq!(ring.free, 10);
        assert_eq!(ring.too_long, u32::MAX);
        assert_eq!(ring.alloc_range(6, 16), None);
        assert_eq!(ring.too_long, 6);
        assert_eq!(ring.alloc_range(5, 16), Some((20, 5)));
        assert_eq!(ring.alloc_range(5, 16), Some((60, 5)));
        assert_eq!(ring.free, 0);

        // Wrap-around across `next` boundary: release `[10..20)` + `[20..30)` and advance cursor.
        assert_eq!(ring.release(140, 10), 10);
        assert_eq!(ring.alloc_range(10, 10), Some((140, 10)));
        assert_eq!(ring.next, 0);
        assert_eq!(ring.release(0, 150), 150);
        assert_eq!(ring.free, 150);
        // Out-of-bounds release cannot inflate `free` past `cap`.
        assert_eq!(ring.release(145, 32), 0);
        assert_eq!(ring.free, 150);
        assert_eq!(ring.alloc_range(150, 150), Some((0, 150)));
        assert_eq!(ring.alloc_range(1, 1), None);
    }

    #[test]
    fn tex_fifo_serves_partly_mapped_first_and_interleaves_retries_with_fresh() {
        let mut q = TextureQueue::default();
        // 6 fresh slots written at frames 1..6.
        for i in 0..6u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        // Two retry slots (`looks > 0`): slot 20 due earlier (frame 10) than slot 21 (frame 12).
        q.written(20, 1, 0, false);
        q.written(21, 2, 0, false);
        let w20 = q.due_with(u64::MAX, 32, false).iter().find(|d| d.0 == 20).unwrap().1;
        let w21 = q.due_with(u64::MAX, 32, false).iter().find(|d| d.0 == 21).unwrap().1;
        q.later(20, w20, 9, 4); // due at 10
        q.later(21, w21, 11, 4); // due at 12
        // Two partly-mapped slots (`mapped > 0`): slot 30 due at 10, slot 31 due at 11.
        q.written(30, 3, 0, false);
        q.written(31, 4, 0, false);
        let w30 = q.due_with(u64::MAX, 32, false).iter().find(|d| d.0 == 30).unwrap().1;
        let w31 = q.due_with(u64::MAX, 32, false).iter().find(|d| d.0 == 31).unwrap().1;
        q.partly(30, w30, 10, 4096);
        q.partly(31, w31, 11, 4096);

        let order: Vec<u32> = q.due_with(20, 20, true).into_iter().map(|d| d.0).collect();
        // Partly-mapped first (oldest due first: 30 then 31), then 1 retry (20) + 3 fresh,
        // then next retry (21) + remaining 3 fresh.
        assert_eq!(&order[..2], &[30, 31]);
        assert_eq!(order[2], 20);
        assert_eq!(&order[3..6], &[15, 10, 14]);
        assert_eq!(order[6], 21);
        assert_eq!(&order[7..10], &[11, 13, 12]);
        // At frame 9, retry slots 20/21 (`looks > 0`, due 10/12) are excluded from `active_len`,
        // while the 6 fresh slots (`due = 0`) and slot 30 (`looks == 0`, `due = 10 == frame + 1`)
        // remain counted; slot 31 (`due = 11 > frame + 1`) and future `TABLED_GRACE` writes do not
        // starve `texture_sweep`.
        assert_eq!(q.active_len(9), 7);
        q.written(40, 9, 9 + TABLED_GRACE, false);
        assert_eq!(q.active_len(9), 7);
        q.recheck(10, 1, 50, (0x1000, 4096), 0xdeadbeef, 0, 9);
        assert_eq!(q.active_len(9), 6);
    }

    #[test]
    fn slots_bitset_and_join_ranges_behave_deterministically() {
        let s = Slots::new(1000);
        for &i in &[0u32, 63, 64, 65, 511, 999] {
            s.put(i);
        }
        assert_eq!(s.all(), vec![0, 63, 64, 65, 511, 999]);
        assert!(s.remove(64));
        assert!(!s.remove(64));
        assert_eq!(s.take(), vec![0, 63, 65, 511, 999]);
        assert!(s.all().is_empty());

        let mut ranges = vec![(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x3500), (0x8000, 0x9000)];
        join(&mut ranges);
        assert_eq!(ranges, vec![(0x1000, 0x4000), (0x8000, 0x9000)]);
    }

    #[test]
    fn kept_slots_shards_cover_block_boundaries() {
        let kept = KeptSlots::new(600);
        assert!(!kept.is_some(0));
        assert!(!kept.is_some(255));
        assert!(!kept.is_some(256));
        assert!(!kept.is_some(599));
        assert!(!kept.is_some(600));
        assert!(kept.take_range(250, 20).is_empty());
    }

    #[test]
    fn copy_batch_coalesces_contiguous_destinations_and_splits_gaps() {
        let step = 32usize;
        let copies = [
            (D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1000 }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x5000 }),
            (D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1020 }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x5040 }),
            (D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1040 }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x5080 }),
            (D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1080 }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x50c0 }),
            (D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x10a0 }, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x5100 }),
        ];
        let (mut starts, mut sizes) = (Vec::new(), Vec::new());
        coalesce_copy_ranges(&copies, step, &mut starts, &mut sizes);
        assert_eq!(starts.iter().map(|h| h.ptr).collect::<Vec<_>>(), vec![0x1000, 0x1080]);
        assert_eq!(sizes, vec![3, 2]);
    }

    #[test]
    fn unaligned_raw_structured_and_typed_views_trigger_exact_shadow_path() {
        // Intel Arc invariant: no AMD `move_raw` bit-patching; unaligned raw,
        // structured, and typed views all route through `off_elements` -> `view_home` -> `shadow::exact`.
        assert!(off_elements(4, 0, true, 0), "raw view at +4B (not 16B aligned)");
        assert!(!off_elements(16, 0, true, 0), "raw view at +16B aligned");
        assert!(off_elements(4, 24, false, 0), "structured view not stride-aligned");
        assert!(!off_elements(48, 24, false, 0), "structured view stride-aligned");
        assert!(off_elements(2, 0, false, 4), "typed 4B view at +2B");
        assert!(!off_elements(8, 0, false, 4), "typed 4B view at +8B");
    }

    #[test]
    fn pending_publish_tracks_refcounts_cancellation_and_superseding() {
        let mut p = PendingPublish::default();
        p.mark(7, 100);
        p.mark(7, 100);
        assert!(p.matches(7, 100));
        assert!(p.contains(7));
        // Unsubmitted duplicate cancels without losing the active upload.
        assert!(p.release(7, 100));
        assert!(p.matches(7, 100));
        // Active upload completes and clears the slot.
        assert!(p.release(7, 100));
        assert!(!p.contains(7));
        assert!(!p.release(7, 100));
        // Newer descriptor key supersedes older in-flight upload.
        p.mark(7, 101);
        p.mark(7, 202);
        assert!(!p.release(7, 101));
        assert!(p.matches(7, 202));
        assert!(p.release(7, 202));
        assert!(!p.contains(7));
    }

    #[test]
    fn texture_queue_fresh_never_starved_by_retries_or_rechecks() {
        let mut q = TextureQueue::default();
        // 200 unmapped retries (`looks > 0`), 200 post-upload rechecks (`checked.0 != 0`),
        // and 60 fresh writes (`looks == 0`) all due at frame 100.
        for i in 0..200u32 {
            q.written(1000 + i, 1, 0, false);
            let w = q.slots[&(1000 + i)].write;
            q.later(1000 + i, w, 10, 4);
        }
        for i in 0..200u32 {
            q.written(2000 + i, 2, 0, false);
            let w = q.slots[&(2000 + i)].write;
            q.recheck(2000 + i, w, 20, (0x10000 + u64::from(i) * 4096, 4096), 0xabc1, 0, 2);
        }
        for i in 0..60u32 {
            q.written(3000 + i, 50 + u64::from(i), 0, false);
        }
        // `active_len` must count ONLY the 60 fresh slots, ignoring the 200 due retries
        // and 200 due rechecks so `texture_sweep` `put_back` is never starved.
        assert_eq!(q.active_len(100), 60);

        // Both `KLBF_TEX_FIFO=0` (`fifo = false`) and `KLBF_TEX_FIFO=1` (`fifo = true`)
        // must drain all 60 fresh slots within a batch of 80 (<= 25% probes, >= 75% fresh),
        // and place unmapped retries (`1000..`) before fingerprint rechecks (`2000..`).
        for fifo in [false, true] {
            let due = q.due_and_census(100, true, fifo).0.order_with_flags(80, fifo);
            assert_eq!(due.len(), 80);
            let fresh_count = due.iter().filter(|&&(slot, _, probe)| !probe && slot >= 3000).count();
            let probe_count = due.iter().filter(|&&(_, _, probe)| probe).count();
            assert_eq!(fresh_count, 60, "fifo={fifo}: all 60 fresh slots must drain");
            assert_eq!(probe_count, 20, "fifo={fifo}: probes capped at <=25% of batch");
            assert!(
                due.iter()
                    .filter(|&&(_, _, probe)| probe)
                    .all(|&(slot, _, _)| (1000..2000).contains(&slot)),
                "fifo={fifo}: unmapped retries should precede recheck probes"
            );
        }
    }

    #[test]
    fn unmake_stale_cas_and_cancel_pending_publish_requeue() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let Some(buf) = host.uav_buffer(4096) else {
            return;
        };
        // Slot 1 currently holds key 200; stale list names older key 100 -> CAS must preserve slot 1.
        heap.made.set(1, 200);
        heap.keep(1, Some(buf.clone()));
        heap.unmake_stale(0, vec![(1, 100)]);
        assert_eq!(heap.made.get(1), Some(200));
        assert!(heap.kept.is_some(1));
        // Matching key 200 -> CAS unmakes slot 1.
        heap.unmake_stale(0, vec![(1, 200)]);
        assert_eq!(heap.made.get(1), Some(0));
        assert!(!heap.kept.is_some(1));

        // Cancelling a pending deferred mirror re-queues slot 3 into `TextureQueue`.
        heap.mark_pending_publish(3, 555);
        heap.cancel_pending_publish(3, 555);
        assert!(!heap.has_pending_publish(3));
        let due: Vec<u32> = heap
            .texture_slots_due_with_budget(u64::MAX, 8, true)
            .0
            .into_iter()
            .map(|d| d.0)
            .collect();
        assert_eq!(due, vec![3]);
    }

    #[test]
    fn tiled_make_returns_none_before_first_shown_and_succeeds_after() {
        let Some(host) = host() else {
            return;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain feature query.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if ok.is_err() || options.TiledResourcesTier.0 < 2 {
            return;
        }
        // SAFETY: plain CPU-only descriptor heap of 1 slot.
        let cpu_heap: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: live heap.
        let at = unsafe { cpu_heap.GetCPUDescriptorHandleForHeapStart() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 10,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: valid reserved 2D texture creation.
        unsafe {
            host.device
                .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut tex)
                .unwrap();
        }
        let tex = tex.unwrap();
        let tiled = crate::tiles::Tiled::make(&host.device, &tex, 10).unwrap();
        let copy = std::sync::Arc::new(crate::resource::HostTexture::new_tiled_for_test(tex, tiled));
        let title_res = crate::resource::wrap_test_host_texture(copy.clone());
        let view = View::Shader(
            title_res as usize,
            Some([DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 4, 5768, 0, 0, 10, 0, 0, 0, 0]),
        );
        // Before any tiles finish uploading (`first_shown() == None`), `make` MUST refuse
        // instead of publishing an unclamped MostDetailedMip=0 SRV over unmapped tiles.
        assert!(make(&view, at).is_none());
        // Once mip 3 tiles are committed, `make` succeeds cleanly.
        let small = copy.tiled.as_ref().unwrap().every_level() & !0b111;
        let (_, shown, _) = copy
            .tiled
            .as_ref()
            .unwrap()
            .uploaded_on(host.queue(), &host.device, &copy.texture, small, true);
        assert_eq!(shown, 3);
        assert!(make(&view, at).is_none(), "still fence-gated before commit_shown");
        assert!(copy.tiled.as_ref().unwrap().commit_shown(shown));
        assert!(make(&view, at).is_some(), "succeeds after commit_shown");
        crate::resource::drop_test_host_texture(title_res);
    }

    #[test]
    fn mirror_words_does_not_poison_unshown_tiled_slot_and_recovers_after_commit() {
        let Some(host) = host() else {
            return;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain feature query.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if ok.is_err() || options.TiledResourcesTier.0 < 2 {
            return;
        }
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 10,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            ..Default::default()
        };
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: valid reserved 2D texture creation.
        unsafe {
            host.device
                .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut tex)
                .unwrap();
        }
        let tex = tex.unwrap();
        let tiled = crate::tiles::Tiled::make(&host.device, &tex, 10).unwrap();
        let copy = std::sync::Arc::new(crate::resource::HostTexture::new_tiled_for_test(tex, tiled));
        let title_res = crate::resource::wrap_test_host_texture(copy.clone());
        let mut slot_mem = [0u32; 8];
        let handle = slot_mem.as_mut_ptr() as u64;
        let view = View::Shader(
            title_res as usize,
            Some([DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32, 4, 5768, 0, 0, 10, 0, 0, 0, 0]),
        );
        super::super::record(handle, view);
        let words = [slot_mem[0], slot_mem[1], slot_mem[2]];
        let key = u64::from(words[2]) << 32 | u64::from(words[1]);

        // Before `commit_shown`, `mirror_words(..., for_draw = true)` MUST NOT poison
        // `made`/`quick` to `key` or leave the slot falsely reporting `is_mirrored`.
        assert!(heap.mirror_words(2, handle, words, true).is_some());
        assert_eq!(heap.made.get(2), Some(0));
        assert!(!heap.is_mirrored(2, words));
        assert!(!heap.kept.is_some(2));

        // Once tiles commit, a subsequent `mirror_words(..., for_draw = true)` builds
        // the clamped SRV and publishes `made`/`quick`/`kept` cleanly.
        let small = copy.tiled.as_ref().unwrap().every_level() & !0b111;
        let (_, shown, _) = copy
            .tiled
            .as_ref()
            .unwrap()
            .uploaded_on(host.queue(), &host.device, &copy.texture, small, true);
        assert!(copy.tiled.as_ref().unwrap().commit_shown(shown));
        assert!(heap.mirror_words(2, handle, words, true).is_some());
        assert_eq!(heap.made.get(2), Some(key));
        assert!(heap.is_mirrored(2, words));
        assert!(heap.kept.is_some(2));

        heap.make_null(2);
        crate::resource::drop_test_host_texture(title_res);
    }

    #[test]
    fn dynamic_ring_exhaustion_wrap_too_long_and_released_epoch() {
        let mut ring = DynamicRing::new(100);
        assert_eq!(ring.alloc_range(60, 60), Some((0, 60)));
        assert_eq!(ring.alloc_range(40, 40), Some((60, 40)));
        assert_eq!(ring.free, 0);
        // Full ring: exhausted, cannot allocate even 1 slot.
        assert_eq!(ring.alloc_range(1, 1), None);
        // Release `[10..20)` and `[50..60)` -> free=20, max contiguous=10.
        assert_eq!(ring.release(10, 10), 10);
        assert_eq!(ring.release(50, 10), 10);
        assert_eq!(ring.too_long, u32::MAX);
        // Asking for 15 sets `too_long = 15`.
        assert_eq!(ring.alloc_range(15, 15), None);
        assert_eq!(ring.too_long, 15);
        // Release `[20..30)` so `[10..30)` forms 20 contiguous slots and clears `too_long`.
        assert_eq!(ring.release(20, 10), 10);
        assert_eq!(ring.too_long, u32::MAX, "release must clear too_long");
        // Advance `next` to 60, then release `[10..30)` and verify wrap-around allocation.
        assert_eq!(ring.alloc_range(10, 10), Some((10, 10)));
        assert_eq!(ring.alloc_range(10, 10), Some((20, 10)));
        assert_eq!(ring.alloc_range(10, 10), Some((50, 10)));
        assert_eq!(ring.next, 60);
        assert_eq!(ring.release(10, 20), 20);
        assert_eq!(ring.alloc_range(20, 20), Some((10, 20)));
        assert_eq!(ring.next, 30);

        // Verify `HostHeap::dynamic_cap`, `DYNAMIC_LOW`, and `DYNAMIC_RELEASED_EPOCH` when a host exists.
        if let Some(heap) = HostHeap::new(false, 64) {
            let cap = heap.dynamic_cap();
            assert!(cap > 0);
            let sampler = HostHeap::new(true, 64).unwrap();
            assert_eq!(sampler.dynamic_cap(), 0);

            let (first, granted) = heap.dynamic_slab(4, 128).expect("fresh heap has dynamic slots");
            assert!(granted >= 4);
            assert_eq!(DYNAMIC_LOW[1].load(Ordering::Relaxed), cap);

            let e0 = dynamic_released_epoch();
            heap.release_unused(first + 1, granted - 1);
            if granted > 1 {
                assert!(dynamic_released_epoch() > e0);
            }
            let e1 = dynamic_released_epoch();
            heap.release_batch(&[(first, 1)]);
            assert!(dynamic_released_epoch() > e1);
            // Idempotent re-release does not bump epoch.
            let e2 = dynamic_released_epoch();
            heap.release_batch(&[(first, 1)]);
            assert_eq!(dynamic_released_epoch(), e2);
        }
    }
}

/// Per-recording cached metadata for a view built in [`ListViews`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::ResourceType>,
    pub(crate) texture: bool,
    /// `(memo_epoch, tested_depth_resource, read_tested_depth)` when last made
    /// readable as an SRV in this recording.
    pub(crate) ready: (u64, usize, bool),
    /// Title slot last marked tabled for this view in this recording, and
    /// whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

struct ListView {
    view: View,
    at: u32,
    stride_word: u32,
    kept: Kept,
    listed: Listed,
    list_kept: bool,
}

/// Batched `(dst, src)` CPU descriptor copies for one fresh descriptor table,
/// flushed with a single `ID3D12Device::CopyDescriptors` call ([`flush_copies`]).
#[derive(Default)]
pub(crate) struct CopyBatch {
    copies: Vec<(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)>,
    dest_starts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    dest_sizes: Vec<u32>,
    src_starts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub(crate) keep: Vec<ID3D12Resource>,
}

/// Per-recording CPU view cache (`VICTORY_LIST_VIEWS=0` disables for A/B).
pub(crate) fn list_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_VIEWS").is_none_or(|v| v != "0"))
}

/// Batched `CopyDescriptors` per fresh table (`VICTORY_LIST_BATCH=0` disables for A/B).
pub(crate) fn list_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_BATCH").is_none_or(|v| v != "0"))
}

pub(crate) static LIST_BATCHED: AtomicU64 = AtomicU64::new(0);
pub(crate) static LIST_FLUSHES: AtomicU64 = AtomicU64::new(0);

fn coalesce_copy_ranges(
    copies: &[(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE)],
    step: usize,
    dest_starts: &mut Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    dest_sizes: &mut Vec<u32>,
) {
    dest_starts.clear();
    dest_sizes.clear();
    for &(dst, _) in copies {
        match (dest_starts.last(), dest_sizes.last_mut()) {
            (Some(&D3D12_CPU_DESCRIPTOR_HANDLE { ptr }), Some(size))
                if ptr + *size as usize * step == dst.ptr =>
            {
                *size += 1;
            }
            _ => {
                dest_starts.push(dst);
                dest_sizes.push(1);
            }
        }
    }
}

/// Flushes all pending `(dst, src)` descriptor copies in `batch` in one
/// `ID3D12Device::CopyDescriptors` call with coalesced destination ranges.
pub(crate) fn flush_copies(batch: &mut CopyBatch) {
    if batch.copies.is_empty() {
        return;
    }
    let Some(host) = host() else {
        batch.copies.clear();
        return;
    };
    static STEP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: plain device query.
    let step = *STEP.get_or_init(|| unsafe {
        host.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize
    });
    coalesce_copy_ranges(&batch.copies, step, &mut batch.dest_starts, &mut batch.dest_sizes);
    batch.src_starts.clear();
    batch.src_starts.extend(batch.copies.iter().map(|c| c.1));
    // SAFETY: destinations live in our shader-visible `HostHeap` and sources
    // live in this thread's CPU-only `ListViews` heap.
    unsafe {
        host.device.CopyDescriptors(
            batch.dest_starts.len() as u32,
            batch.dest_starts.as_ptr(),
            Some(batch.dest_sizes.as_ptr()),
            batch.src_starts.len() as u32,
            batch.src_starts.as_ptr(),
            None,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        )
    };
    LIST_FLUSHES.fetch_add(1, Ordering::Relaxed);
    LIST_BATCHED.fetch_add(batch.copies.len() as u64, Ordering::Relaxed);
    batch.copies.clear();
}

/// Thread-local non-shader-visible CPU descriptor heap caching descriptors
/// built during a single command-list recording.
struct ListViews {
    recording: u64,
    heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    made: crate::turbo::FastMap<[u32; 3], ListView>,
}

pub(crate) const LIST_VIEWS_SLOTS: u32 = ListViews::SLOTS;

impl ListViews {
    const SLOTS: u32 = 8192;

    fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain CPU-only descriptor heap creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host
                .device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(ListViews {
                recording: 0,
                heap,
                step,
                start,
                made: Default::default(),
            })
        }
    }

    fn slot_at(
        heap: &ID3D12DescriptorHeap,
        start: usize,
        step: usize,
        i: u32,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::SLOTS && !windows::core::Interface::as_raw(heap).is_null());
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + i as usize * step,
        }
    }
}

thread_local! {
    static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn with_listed_view<R>(
    recording: u64,
    words: [u32; 3],
    f: impl FnOnce(&View) -> R,
) -> Option<R> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        views.made.get(&words).map(|m| f(&m.view))
    })
}

/// Returns the cached [`View`] for `words` in `recording`, if built on this thread.
pub(crate) fn listed_view(recording: u64, words: [u32; 3]) -> Option<View> {
    with_listed_view(recording, words, Clone::clone)
}

/// Updates cached readiness / tabled metadata for `words` in `recording`.
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut().filter(|v| v.recording == recording)
            && let Some(made) = views.made.get_mut(&words)
        {
            made.listed = listed;
        }
    });
}
