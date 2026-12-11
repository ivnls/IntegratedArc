//! Fewer pedestrians and vehicles (`VICTORY_CROWD`, `VICTORY_TRAFFIC`, and
//! live by the lines `@crowd=` and `@traffic=` of the file
//! `VICTORY_SKIP_FILE` names): the title's population density getters
//! detoured, their results scaled.
//!
//! The frame on this host is bound by the processor (run log 5.45: the card
//! idle ~50 ms a frame behind the title's submissions); the city's ambient
//! pedestrians and traffic are the title's own simulation and AI work, and
//! their draws. Ported from VODKA v0.5.0 (`apps/larp/src/hooks.rs`
//! `population`, `larp-hle/src/population.rs`, larpcity #2563;
//! GPL-3.0-or-later, as this project), offsets for the same build.
//!
//! Each getter is a leaf returning an `f32` multiplier in `xmm0`; the detour
//! calls it and multiplies the result by a scale kept here. Crowd scales the
//! ambient and scenario pedestrian densities, and the desired active
//! pedestrian fraction (that one at most 1); traffic the road and parked
//! vehicle densities. Scales 0 to 1.5; 1 leaves the title's.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use victory_loader::detour;

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

struct Getter {
    name: &'static str,
    rva: usize,
    entry: &'static [u8],
}

// `sub rsp, 48h; vmovaps [rsp+30h], xmm7`.
const PED_DESIRED_SCALE: Getter = Getter {
    name: "ped desired scale",
    rva: 0x4_0580,
    entry: &[0x48, 0x83, 0xEC, 0x48, 0xC5, 0xF8, 0x29, 0x7C, 0x24, 0x30],
};
// `vmovss xmm0, [rip+disp32]` each (the displacement at byte 4).
const PED_DENSITY: Getter = Getter {
    name: "ped density",
    rva: 0x4ED_4F00,
    entry: &[0xC5, 0xFA, 0x10, 0x05, 0x78, 0x09, 0xF0, 0x01],
};
const PED_SCENARIO_DENSITY: Getter = Getter {
    name: "ped scenario density",
    rva: 0xE_9F40,
    entry: &[0xC5, 0xFA, 0x10, 0x05, 0x3C, 0xB9, 0xCE, 0x06],
};
const VEHICLE_DENSITY: Getter = Getter {
    name: "vehicle density",
    rva: 0x513_F300,
    entry: &[0xC5, 0xFA, 0x10, 0x05, 0x0C, 0x8A, 0x36, 0x05],
};
const VEHICLE_PARKED_DENSITY: Getter = Getter {
    name: "vehicle parked density",
    rva: 0x4F5_66A0,
    entry: &[0xC5, 0xFA, 0x10, 0x05, 0x78, 0x16, 0x55, 0x05],
};

static ORIG_PED_DESIRED_SCALE: AtomicUsize = AtomicUsize::new(0);
static ORIG_PED_DENSITY: AtomicUsize = AtomicUsize::new(0);
static ORIG_PED_SCENARIO_DENSITY: AtomicUsize = AtomicUsize::new(0);
static ORIG_VEHICLE_DENSITY: AtomicUsize = AtomicUsize::new(0);
static ORIG_VEHICLE_PARKED_DENSITY: AtomicUsize = AtomicUsize::new(0);

/// The scales the detours multiply by (`f32` bits).
static CROWD_CAP: AtomicU32 = AtomicU32::new(0x3F80_0000);
static CROWD: AtomicU32 = AtomicU32::new(0x3F80_0000);
static TRAFFIC: AtomicU32 = AtomicU32::new(0x3F80_0000);

macro_rules! scaled_getter {
    ($name:ident, $orig:ident, $scale:ident) => {
        #[unsafe(naked)]
        extern "C" fn $name() {
            core::arch::naked_asm!(
                "pushfq",
                "sub rsp, 0x20",
                "call qword ptr [rip + {orig}]",
                "vmulss xmm0, xmm0, dword ptr [rip + {scale}]",
                "add rsp, 0x20",
                "popfq",
                "ret",
                orig = sym $orig,
                scale = sym $scale,
            )
        }
    };
}

scaled_getter!(ped_desired_scale_hook, ORIG_PED_DESIRED_SCALE, CROWD_CAP);
scaled_getter!(ped_density_hook, ORIG_PED_DENSITY, CROWD);
scaled_getter!(ped_scenario_density_hook, ORIG_PED_SCENARIO_DENSITY, CROWD);
scaled_getter!(vehicle_density_hook, ORIG_VEHICLE_DENSITY, TRAFFIC);
scaled_getter!(vehicle_parked_density_hook, ORIG_VEHICLE_PARKED_DENSITY, TRAFFIC);

fn clamp(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.5) } else { 1.0 }
}

fn set(crowd: f32, traffic: f32) {
    let (crowd, traffic) = (clamp(crowd), clamp(traffic));
    CROWD_CAP.store(crowd.min(1.0).to_bits(), Ordering::Release);
    CROWD.store(crowd.to_bits(), Ordering::Release);
    TRAFFIC.store(traffic.to_bits(), Ordering::Release);
}

fn current() -> (f32, f32) {
    (f32::from_bits(CROWD.load(Ordering::Acquire)), f32::from_bits(TRAFFIC.load(Ordering::Acquire)))
}

fn env_scale(name: &str) -> Option<f32> {
    std::env::var(name).ok()?.trim().replace(',', ".").parse().ok()
}

/// The `@crowd=` and `@traffic=` lines of the live skip file, if any.
fn live(text: &str) -> (Option<f32>, Option<f32>) {
    let value = |key: &str| {
        text.lines()
            .find_map(|l| l.trim().strip_prefix(key)?.trim().replace(',', ".").parse::<f32>().ok())
    };
    (value("@crowd="), value("@traffic="))
}

/// Detours the getters (before the title runs) when a scale is asked for by
/// the environment or a live file is named; scales follow the file's lines.
pub fn install(blake3_hex: &str, base: usize) {
    let (crowd, traffic) = (env_scale("VICTORY_CROWD"), env_scale("VICTORY_TRAFFIC"));
    let file = std::env::var_os("VICTORY_SKIP_FILE").filter(|v| !v.is_empty());
    if crowd.is_none() && traffic.is_none() && file.is_none() {
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        tracing::warn!(hash = blake3_hex, "population: no offsets for this build; crowd and traffic stay the title's");
        return;
    }
    set(crowd.unwrap_or(1.0), traffic.unwrap_or(1.0));
    let getters: [(Getter, usize, &AtomicUsize); 5] = [
        (PED_DESIRED_SCALE, ped_desired_scale_hook as *const () as usize, &ORIG_PED_DESIRED_SCALE),
        (PED_DENSITY, ped_density_hook as *const () as usize, &ORIG_PED_DENSITY),
        (PED_SCENARIO_DENSITY, ped_scenario_density_hook as *const () as usize, &ORIG_PED_SCENARIO_DENSITY),
        (VEHICLE_DENSITY, vehicle_density_hook as *const () as usize, &ORIG_VEHICLE_DENSITY),
        (VEHICLE_PARKED_DENSITY, vehicle_parked_density_hook as *const () as usize, &ORIG_VEHICLE_PARKED_DENSITY),
    ];
    let mut placed = 0;
    for (g, hook, original) in getters {
        let rip: &[usize] = if g.entry[0] == 0xC5 { &[4] } else { &[] };
        // SAFETY: the build is verified by its hash and the entry bytes are
        // compared by `detour`; the image is mapped at `base` and no title
        // code runs yet; the hook keeps the getter's ABI (an f32 in xmm0).
        match unsafe { detour(base + g.rva, g.entry, rip, hook, original) } {
            Ok(()) => placed += 1,
            Err(e) => {
                tracing::warn!(name = g.name, rva = format_args!("{:#x}", g.rva), %e, "population: a getter not detoured");
                // A getter not detoured returns its own value: the scale
                // is then not wholly applied, nothing else.
            }
        }
    }
    let (c, t) = current();
    tracing::info!(placed, crowd = c, traffic = t, "population (VICTORY_CROWD / VICTORY_TRAFFIC): density getters detoured");
    if let Some(file) = file {
        let _ = std::thread::Builder::new().name("victory-population".into()).spawn(move || {
            let mut last = String::new();
            loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                let Ok(text) = std::fs::read_to_string(&file) else { continue };
                if text == last {
                    continue;
                }
                let (crowd, traffic) = live(&text);
                let (c0, t0) = current();
                let (c, t) = (crowd.unwrap_or(c0), traffic.unwrap_or(t0));
                if (c, t) != (c0, t0) {
                    set(c, t);
                    let (c, t) = current();
                    tracing::info!(crowd = c, traffic = t, "population: scales from the live skip file");
                }
                last = text;
            }
        });
    }
}
