//! Pooled D3D12 heaps for title-filled textures (`CreatePlacedResource`) and
//! staging upload buffers, ported from `_ref_cgbj/crates/victory-gpu/src/pool.rs`
//! and calibrated for 8 GB VRAM GPUs (Intel Arc A580).
//!
//! Key 8 GB Arc A580 calibrations vs upstream `_ref_cgbj`:
//! - Uses `16 MiB` blocks on `<= 8.5 GiB` VRAM cards (instead of `64 MiB`),
//!   eliminating hundreds of MiB of block fragmentation.
//! - Caps idle spare texture blocks at `SPARE_8GB = 2` (`<= 32 MiB`) instead of
//!   `64` (`4 GiB`!), and drops to `0` under VRAM or host RAM pressure.
//! - Caps idle staging blocks on `<= 32 GiB` RAM hosts (`2` normal, `1` under
//!   pressure, `0` under critical commit).
//! - Marks every placed texture with whether its slice was reused (`reused`) so
//!   the caller emits an Aliasing Barrier and full initialization (`Copy` /
//!   `DiscardResource`) to preserve Intel Xe-HPG ULC compression.
//! - `VICTORY_TEXTURE_POOL=0` disables pooling and uses committed resources.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Block size for `<= 8.5 GiB` VRAM GPUs (16 MiB -> low fragmentation).
const BLOCK_8GB: u64 = 16 << 20;
/// Block size for larger GPUs (64 MiB).
const BLOCK_LARGE: u64 = 64 << 20;

/// Minimum empty texture blocks kept under normal conditions.
const SPARE_MIN: usize = 1;
/// Max empty texture blocks kept on 8 GB VRAM GPUs (`2 * 16 MiB = 32 MiB`).
const SPARE_8GB_MAX: usize = 2;
/// Max empty texture blocks kept on `> 8.5 GiB` GPUs (`16 * 64 MiB = 1 GiB`).
const SPARE_LARGE_MAX: usize = 16;
/// Max empty staging upload blocks kept on limited-RAM (`<= 32 GiB`) hosts.
const STAGING_LIMITED_MAX: usize = 2;
/// Max empty staging upload blocks kept on `> 32 GiB` hosts.
const STAGING_LARGE_MAX: usize = 6;

static SPARES: AtomicUsize = AtomicUsize::new(SPARE_MIN);

/// Active block size (locked once on first pool allocation so every block in a
/// pool has a uniform size).
fn block_bytes() -> u64 {
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| {
        if crate::residency::is_8gb_class() {
            BLOCK_8GB
        } else {
            BLOCK_LARGE
        }
    })
}

/// Updates empty-block retention limits and trims idle blocks once per second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let host_pressure = crate::residency::pressured();
    let vram_pressure = crate::residency::vram_pressured();
    let keep = crate::host::keep_freed() && !host_pressure && !vram_pressure;
    let limit = spares(memory, keep, crate::residency::is_8gb_class());
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    let block_size = block_bytes();
    if let Ok(mut pool) = TEXTURES.try_lock() {
        pool.reclaim(tick, limit, true, block_size);
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        let staging_cap = if crate::residency::limited_host_ram() {
            STAGING_LIMITED_MAX
        } else {
            STAGING_LARGE_MAX
        };
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if host_pressure {
            1
        } else {
            limit.min(staging_cap)
        };
        pool.reclaim(tick, staging_limit, true, block_size);
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool, is_8gb: bool) -> usize {
    if !keep {
        return 0;
    }
    match memory {
        Some([dxgi_budget, used, ..]) => {
            let soft = crate::residency::effective_vram_soft_ceiling(dxgi_budget);
            if soft > 0 && u128::from(used) * 100 < u128::from(soft) * 85 {
                if is_8gb { SPARE_8GB_MAX } else { SPARE_LARGE_MAX }
            } else if is_8gb {
                0
            } else {
                SPARE_MIN
            }
        }
        None => {
            if is_8gb {
                SPARE_MIN
            } else {
                SPARE_8GB_MAX
            }
        }
    }
}

/// Milliseconds a freed piece rests before reuse so in-flight GPU work finishes.
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// Free byte ranges within a single pool block, always coalesced.
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges(BTreeMap::from([(0, size)]))
    }

    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.0.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            (at.checked_add(len).is_some_and(|end| end <= start + size)).then_some((start, size, at))
        })?;
        self.0.remove(&start);
        if at > start {
            self.0.insert(start, at - start);
        }
        if at + len < start + size {
            self.0.insert(at + len, start + size - at - len);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&before, &size)) = self.0.range(..start).next_back()
            && before + size == start
        {
            self.0.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.0.remove(&(start + len)) {
            len += size;
        }
        self.0.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.0.get(&0) == Some(&size)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// End of highest offset ever allocated in this block (above it: virgin memory).
    used_to: u64,
}

struct Pool<B> {
    blocks: Vec<Option<Block<B>>>,
    resting: VecDeque<(u64, Piece)>,
    spare: usize,
    most: usize,
    retry_growth_at: u64,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Pool {
            blocks: Vec::new(),
            resting: VecDeque::new(),
            spare: 0,
            most,
            retry_growth_at: 0,
        }
    }

    fn take(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        block_size: u64,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        if len == 0 || len > block_size / 2 {
            return None;
        }
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false, block_size);
        let mut found = None;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            if let Some(block) = block
                && let Some(start) = block.free.take(len, align)
            {
                found = Some((i, start));
                break;
            }
        }
        let (i, start) = match found {
            Some(found) => found,
            None => {
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, block_size);
                (i, self.blocks[i].as_mut()?.free.take(len, align)?)
            }
        };
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, block_size: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block {
            memory,
            free: Ranges::new(block_size),
            used_to: 0,
        });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.resting.push_back((now + REST, piece));
    }

    fn resting_bytes(&self) -> u64 {
        self.resting.iter().map(|(_, p)| p.len).sum()
    }

    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool, block_size: u64) {
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks.get_mut(piece.block).and_then(Option::as_mut) {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(block_size);
            }
        }
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if sweep || any || most < previous {
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(block_size)) {
                    spare += 1;
                    if spare > most {
                        *block = None;
                    }
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }
}

#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: each piece has a single owner writing its exclusive subrange.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_LARGE_MAX));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_LARGE_MAX));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

static HELD: AtomicU64 = AtomicU64::new(0);

/// Immediately reusable free bytes inside already-allocated texture pool blocks
/// (excluding resting slices not yet ready for reuse, so `resource::room()` never
/// triggers premature 16 MiB heap growth while freed slices are still resting).
pub(crate) fn texture_room() -> u64 {
    let block_size = block_bytes();
    let pool = lock(&TEXTURES);
    let total = pool.blocks() as u64 * block_size;
    let unavailable = HELD.load(Ordering::Relaxed).saturating_add(pool.resting_bytes());
    total.saturating_sub(unavailable)
}

/// Owned sub-allocation from a pooled staging upload buffer; returned to pool on `Drop`.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

/// Allocates `bytes` (512-byte aligned) of zeroed staging upload memory from the staging pool.
pub(crate) fn staging(
    host: &crate::host::Host,
    bytes: u64,
    speculative: bool,
) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    let bytes = bytes.max(512).next_multiple_of(512);
    let block_size = block_bytes();
    let (piece, memory, again) = lock(&STAGING).take(bytes, 512, now(), block_size, || {
        if speculative && !crate::residency::allow_staging_growth(false) {
            crate::residency::note_staging_deferred();
            return None;
        }
        let (buffer, data) = host.upload_buffer(block_size)?;
        crate::host::name(&buffer, || "staging of textures (pool block)".into());
        Some(Upload(buffer, data))
    })?;
    let owned = StagingPiece(piece);
    // SAFETY: `piece.start + bytes <= block_size` inside the persistently mapped upload block.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // SAFETY: exclusive slice owned by `StagingPiece`.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
}

struct Methods([*const (); 3]);
// SAFETY: function pointers only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: standard COM QueryInterface contract.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: live `Reclaim` instance.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: last reference frees the boxed `Reclaim` and returns its pool piece.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
            lock(&TEXTURES).give(gone.piece, now());
        }
        left
    }
}

fn give_back_with(texture: &ID3D12Resource, piece: Piece) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let made = Box::into_raw(Box::new(Reclaim {
        methods: &RECLAIM.0,
        references: AtomicU32::new(1),
        piece,
    }));
    // SAFETY: COM wrapper with refcount 1; `SetPrivateDataInterface` adds its own ref.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            std::mem::forget(object);
        }
    }
}

/// Allocates a non-RT/DS/UAV title-filled texture as a `CreatePlacedResource` inside
/// a pooled `DEFAULT` heap. Returns `(resource, reused)` where `reused == true`
/// indicates the backing range was previously occupied (caller emits Aliasing Barrier
/// + full initialization / `DiscardResource`).
///
/// # Safety
/// `desc` must point to a valid `D3D12_RESOURCE_DESC` without RT/DS/UAV flags.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, bool)> {
    if !on() {
        return None;
    }
    // SAFETY: caller guarantees valid `desc`.
    let mut d = unsafe { *desc };
    // Never use 4 KiB small placement on RT/DS textures; only allowed on non-RT/DS textures.
    if d.Flags.0 & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0 {
        return None;
    }
    d.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
    // SAFETY: plain device allocation-info query.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    let block_size = block_bytes();
    let (piece, heap, again) =
        lock(&TEXTURES).take(info.SizeInBytes, info.Alignment.max(1), now(), block_size, || {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: block_size,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain heap creation.
            if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, block_mib = block_size >> 20, "no block of texture memory");
            }
            if let Some(heap) = &heap {
                crate::host::name(heap, || "block of the texture pool".to_owned());
            }
            heap
        })?;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: `piece` is uniquely owned; `heap` stays alive while any piece is held.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(&made, piece);
            Some((made, again))
        }
        _ => {
            lock(&TEXTURES).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1 << 20);
        let a = r.take(4096, 4096).unwrap();
        let b = r.take(65536, 65536).unwrap();
        let c = r.take(4096, 4096).unwrap();
        assert_eq!((a, b, c), (0, 65536, 4096));
        r.give(b, 65536);
        r.give(a, 4096);
        assert!(!r.whole(1 << 20));
        r.give(c, 4096);
        assert!(r.whole(1 << 20));
    }

    #[test]
    fn failed_block_backs_off_for_500ms() {
        let mut pool: Pool<usize> = Pool::new(2);
        let mut calls = 0usize;
        for t in [100u64, 150, 300, 599] {
            assert!(pool.take(4096, 4096, t, BLOCK_8GB, || {
                calls += 1;
                None
            }).is_none());
        }
        assert_eq!(calls, 1, "backoff prevents repeated driver alloc attempts within 500 ms");
        assert!(pool.take(4096, 4096, 600, BLOCK_8GB, || {
            calls += 1;
            Some(1)
        }).is_some());
        assert_eq!(calls, 2);
    }

    #[test]
    fn reclaim_drops_idle_blocks_above_8gb_spare_cap() {
        let mut pool: Pool<usize> = Pool::new(SPARE_8GB_MAX);
        let mut id = 0usize;
        // Fill 3 separate 16 MiB blocks (each piece = 8 MiB -> 2 pieces/block).
        let mut pieces = Vec::new();
        for _ in 0..6 {
            let (p, _, _) = pool
                .take(8 << 20, 65536, 1000, BLOCK_8GB, || {
                    id += 1;
                    Some(id)
                })
                .unwrap();
            pieces.push(p);
        }
        assert_eq!(pool.blocks(), 3);
        for p in pieces {
            pool.give(p, 1000);
        }
        // Before REST elapses, blocks stay pinned.
        pool.reclaim(1000 + REST - 1, 1, true, BLOCK_8GB);
        assert_eq!(pool.blocks(), 3);
        // After REST, reclaim trims down to limit=1, then pressure limit=0.
        pool.reclaim(1000 + REST, 1, true, BLOCK_8GB);
        assert_eq!(pool.blocks(), 1);
        pool.reclaim(1000 + REST, 0, true, BLOCK_8GB);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn spares_respects_8gb_cap_and_pressure() {
        assert_eq!(spares(Some([7329 << 20, 4000 << 20, 0, 0]), true, true), SPARE_8GB_MAX);
        assert_eq!(spares(Some([7329 << 20, 6000 << 20, 0, 0]), true, true), 0);
        assert_eq!(spares(Some([7329 << 20, 4000 << 20, 0, 0]), false, true), 0);
    }
}
