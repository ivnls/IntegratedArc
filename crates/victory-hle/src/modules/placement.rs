#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

const CONSOLE_PROCESSORS: usize = 14;
const CORE: u32 = 0;
const CACHE: u32 = 2;
const CREATE_SUSPENDED: u32 = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Fast,
    Slow,
    Title,
    Free,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_CORES").as_deref().map(str::trim) {
            Ok("fast") => Mode::Fast,
            Ok("slow") => Mode::Slow,
            Ok("free") => Mode::Free,
            Ok("title") => Mode::Title,
            Ok("off") | Ok("") | Err(_) => Mode::Off,
            Ok(other) => {
                tracing::warn!("thread placement: VICTORY_CORES={other} invalid; leaving host affinity untouched");
                Mode::Off
            }
        };
        if mode == Mode::Free {
            tracing::info!("thread placement: VICTORY_CORES=free; dropping console affinity masks");
        }
        mode
    })
}

fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

fn classed_cores() -> Option<Vec<(u8, u64)>> {
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE)? {
        if entry.len() < ENTRY || word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return None;
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Some(found)
}

/// The processors under the largest last-level cache. On Meteor Lake the
/// two low-power E-cores of the SoC tile (16-17 on a Core Ultra 5 125H) lie
/// outside it: slower, and away from the other cores' cache.
fn main_cache() -> u64 {
    const ENTRY: usize = 56;
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|e| e.len() >= ENTRY && e[8] == 3 && word(e, 48, 2) == 0)
        .map(|e| (word(e, 12, 4), word(e, 40, 8)))
        .collect();
    let largest = caches.iter().map(|c| c.0).max();
    caches.iter().filter(|c| Some(c.0) == largest).fold(0, |a, c| a | c.1)
}

/// The low-power cores the title is kept off (16-17 on a Core Ultra 5 125H):
/// the slowest class outside the main cache, while the title's placement
/// leaves them out; 0 when there are none or the title may use them. Work of
/// the layer's no title thread waits on at once goes there (the audio
/// decoder's, `apu.rs`).
pub(crate) fn idle_low_power() -> u64 {
    static MASK: OnceLock<u64> = OnceLock::new();
    *MASK.get_or_init(|| {
        if low_power_too() || mode() != Mode::Slow {
            return 0;
        }
        let Some(better) = better() else { return 0 };
        let main = main_cache();
        if main == 0 {
            return 0;
        }
        let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
        let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
        let (mut allowed, mut system) = (0usize, 0usize);
        if get(process, &mut allowed, &mut system) == 0 {
            return 0;
        }
        allowed as u64 & !better & !main
    })
}

/// `VICTORY_LP_CORES=1`: in `slow` mode the title may run on the low-power
/// cores too (as before); otherwise only on the E-cores under the main cache.
fn low_power_too() -> bool {
    std::env::var_os("VICTORY_LP_CORES").is_some_and(|v| v == "1")
}

fn better() -> Option<u64> {
    const ENTRY: usize = 56;
    let cores = classed_cores()?;
    let fastest = cores.iter().map(|c| c.0).max()?;
    let fast = cores.iter().filter(|c| c.0 == fastest).fold(0, |a, c| a | c.1);
    let caches: Vec<(u64, u64)> = described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|e| e.len() >= ENTRY && e[8] == 3 && word(e, 48, 2) == 0)
        .map(|e| (word(e, 12, 4), word(e, 40, 8)))
        .filter(|c| c.1 & fast != 0)
        .collect();
    let largest = caches.iter().map(|c| c.0).max();
    let under = caches.iter().filter(|c| Some(c.0) == largest).fold(0, |a, c| a | c.1);
    Some(if under & fast != 0 { under & fast } else { fast })
}

fn listed(mask: u64) -> String {
    let mut out = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

fn bound_to() -> Option<usize> {
    static BOUND: OnceLock<Option<usize>> = OnceLock::new();
    *BOUND.get_or_init(|| {
        let slow = mode() == Mode::Slow;
        if mode() != Mode::Fast && !slow {
            return None;
        }
        let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
        let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
        let (mut allowed, mut system) = (0usize, 0usize);
        if get(process, &mut allowed, &mut system) == 0 {
            return None;
        }
        let better = better()?;
        let better = better & allowed as u64;
        let mut wanted = if slow { allowed as u64 & !better } else { better };
        if slow && !low_power_too() {
            let main = main_cache() & wanted;
            if main != 0 {
                wanted = main;
            }
        }
        if wanted == 0 || wanted == allowed as u64 {
            tracing::info!(
                processors = listed(allowed as u64),
                mode = if slow { "slow" } else { "fast" },
                "thread placement: uniform host cores, dropping console affinity masks"
            );
            return None;
        }
        tracing::info!(
            bound = listed(wanted),
            free = listed(allowed as u64 & !wanted),
            mode = if slow { "slow" } else { "fast" },
            "thread placement: binding title threads to one kind of core"
        );
        Some(wanted as usize)
    })
}

fn host_cores() -> Option<[u64; CONSOLE_PROCESSORS]> {
    static CORES: OnceLock<Option<[u64; CONSOLE_PROCESSORS]>> = OnceLock::new();
    *CORES.get_or_init(|| {
        let found = classed_cores()?;
        let fastest = found.iter().map(|c| c.0).max()?;
        let mut masks: Vec<u64> = found.iter().filter(|c| c.0 == fastest && c.1 != 0).map(|c| c.1).collect();
        masks.sort_unstable_by_key(|m| m.trailing_zeros());
        if masks.len() < CONSOLE_PROCESSORS {
            tracing::info!(
                cores = masks.len(),
                "thread placement: VICTORY_CORES=title; fewer than {CONSOLE_PROCESSORS} host cores, dropping console masks"
            );
            return None;
        }
        Some(std::array::from_fn(|k| masks[k]))
    })
}

pub fn start() {
    let _ = mode();
    let _ = bound_to();
}

static BOUND_REFUSED: AtomicU64 = AtomicU64::new(0);

fn bind(thread: *mut c_void) {
    let Some(mask) = bound_to() else { return };
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 && BOUND_REFUSED.fetch_add(1, Relaxed) == 0 {
        tracing::warn!(error = %std::io::Error::last_os_error(), "thread placement: SetThreadAffinityMask refused");
    }
}

pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    if bound_to().is_none() {
        return create(attributes, stack, start, parameter, flags, id);
    }
    let thread = create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, id);
    if thread.is_null() {
        return thread;
    }
    bind(thread);
    if flags & CREATE_SUSPENDED == 0 {
        host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread);
    }
    thread
}

pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    match bound_to() {
        Some(bound) => bound,
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn said(mask: u64, host_mask: Option<u64>) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host_mask {
        Some(h) => tracing::info!(console = listed(mask), host = listed(h), "thread placement: translated console group affinity"),
        None => tracing::info!(console = listed(mask), "thread placement: dropped console group affinity"),
    }
}

pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if mode() == Mode::Off || affinity.is_null() {
        return set(thread, affinity, previous);
    }
    let asked = unsafe { affinity.read_unaligned() };
    let mask = asked.mask as u64;
    if mode() == Mode::Title
        && mask != 0
        && mask >> CONSOLE_PROCESSORS == 0
        && let Some(cores) = host_cores()
    {
        let translated = (0..CONSOLE_PROCESSORS)
            .filter(|k| mask >> k & 1 == 1)
            .fold(0u64, |acc, k| acc | cores[k]);
        let host_aff = GroupAffinity { mask: translated as usize, ..asked };
        said(mask, Some(translated));
        return set(thread, &host_aff, previous);
    }
    said(mask, None);
    if previous.is_null() {
        return 1;
    }
    let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
    get(thread, previous)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(CreateThread),
        ],
    }
}
