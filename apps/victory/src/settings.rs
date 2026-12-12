//! The title's own graphics settings, set by the layer (ported from larp,
//! `crates/larp-game/src/settings.rs`, `crates/larp-hle/src/settings.rs` and
//! `apps/larp/src/hooks.rs`, GPL-3.0-or-later; offsets for the retail build
//! 1.0.2.1, blake3 `b99f876bÔÇª`, the one this fork runs).
//!
//! `frame_settings_mgr_apply(manager, block, flag)` copies a settings block
//! (0x6F8 bytes) over the manager's current one and applies it: the boot
//! preset and every later change go through it. A detour on it writes our
//! values into the block first, so every reader of a setting reads ours.
//!
//! - `VICTORY_OUTPUT=WxH`: the title's output size (its window, back buffers
//!   and the targets sized from it; the render size is a part of it, see
//!   `VICTORY_FFX_SCALE`). One of the title's own list: 3840x2160,
//!   2560x1440, 1920x1080, 1664x936, 1280x720. The UI memory pool is sized
//!   for it (the title asserts at `+0x247AF2D` on a pool that does not fit).
//! - `VICTORY_GAME_SETTINGS=key=value,...`: fields of the block by name
//!   ([`FIELDS`]; qualities are 0 low to 3 ultra). Most were mapped by larp
//!   and are marked untested there: what each changes is the title's.
//!
//! The detour compares the function's first bytes with the image before it
//! writes, so another build is left as it is.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Bool,
    I32,
    U32,
    F32,
}

/// Fields of the settings block: name, offset, type (larp's map).
const FIELDS: &[(&str, usize, Kind)] = &[
    ("gamma", 0x490, Kind::U32),
    ("directional_shadow_quality", 0x4a0, Kind::I32),
    ("global_illumination_quality", 0x4a8, Kind::I32),
    ("lighting_quality", 0x4b4, Kind::I32),
    ("local_shadow_quality", 0x4b8, Kind::I32),
    ("mirror_quality", 0x4bc, Kind::I32),
    ("particle_quality", 0x4c0, Kind::I32),
    ("reflection_quality", 0x4c4, Kind::I32),
    ("subsurface_scatter_quality", 0x4c8, Kind::I32),
    ("taa", 0x4cc, Kind::I32),
    ("tessellation", 0x4d0, Kind::I32),
    ("texture_quality", 0x4d4, Kind::I32),
    ("volumetrics_quality", 0x4d8, Kind::I32),
    ("water_quality", 0x4dc, Kind::I32),
    ("async_compute_enabled", 0x4f0, Kind::Bool),
    ("alpha_transmission", 0x4f4, Kind::I32),
    ("bvh_quality", 0x4f8, Kind::I32),
    ("damage_models_enabled", 0x4fc, Kind::Bool),
    ("decal_quality", 0x500, Kind::I32),
    ("decoration_resolution_shift", 0x504, Kind::I32),
    ("deepsurface_quality", 0x508, Kind::I32),
    ("directional_screen_space_shadow_quality", 0x50c, Kind::F32),
    ("fur_display_quality", 0x514, Kind::I32),
    ("grass_lod", 0x518, Kind::F32),
    ("hair_gpu_memory_budget", 0x51c, Kind::I32),
    ("hair_simulation_quality", 0x520, Kind::I32),
    ("lod_scale", 0x524, Kind::F32),
    ("tex_lod_scale_global", 0x528, Kind::F32),
    ("tex_lod_scale_mat_high", 0x52c, Kind::F32),
    ("tex_lod_scale_mat_med", 0x530, Kind::F32),
    ("tex_lod_scale_mat_low", 0x534, Kind::F32),
    ("tex_lod_scale_buildings", 0x538, Kind::F32),
    ("tex_lod_scale_objects", 0x53c, Kind::F32),
    ("tex_lod_scale_hd", 0x540, Kind::F32),
    ("tex_lod_scale_orphan_hd", 0x544, Kind::F32),
    ("tex_lod_scale_lod", 0x548, Kind::F32),
    ("tex_lod_scale_slod1", 0x54c, Kind::F32),
    ("tex_lod_scale_slod2", 0x550, Kind::F32),
    ("tex_lod_scale_slod3", 0x554, Kind::F32),
    ("tex_lod_scale_slod4", 0x558, Kind::F32),
    ("small_cull_threshold", 0x55c, Kind::F32),
    ("max_tex_upgrades_per_frame", 0x560, Kind::I32),
    ("texture_streaming_quality", 0x564, Kind::I32),
    ("lens_flares_screen_res_div_exponent", 0x568, Kind::I32),
    ("motion_blur", 0x56c, Kind::Bool),
    ("motion_blur_limit", 0x570, Kind::F32),
    ("motion_blur_scale", 0x574, Kind::F32),
    ("ped_max_texture_quality", 0x57c, Kind::I32),
    ("ped_prop_max_texture_quality", 0x580, Kind::I32),
    ("pom_quality", 0x584, Kind::I32),
    ("rt_directional_shadows", 0x588, Kind::I32),
    ("rt_local_shadows", 0x58c, Kind::I32),
    ("rt_lod_light_shadows", 0x590, Kind::Bool),
    ("rt_dynamic_shadows", 0x591, Kind::Bool),
    ("scaling_mode", 0x594, Kind::I32),
    ("shadow_alpha_shadow_quality", 0x59c, Kind::I32),
    ("shadow_alpha_tinted_shadows", 0x5a0, Kind::Bool),
    ("shadow_grass_shadows", 0x5a4, Kind::I32),
    ("shadow_long_shadows", 0x5a8, Kind::Bool),
    ("shadow_particle_shadows", 0x5a9, Kind::Bool),
    ("shadow_soft_shadows", 0x5ac, Kind::I32),
    ("ssro_sample_count", 0x5b8, Kind::I32),
    ("transfer_queues_enabled", 0x5c4, Kind::Bool),
    ("tree_quality", 0x5c8, Kind::I32),
    ("tree_tessellation_enabled", 0x5cc, Kind::Bool),
    ("imposter_quality", 0x5d0, Kind::I32),
    ("vehicle_lod_bias", 0x5d4, Kind::F32),
    ("vehicle_max_texture_quality", 0x5d8, Kind::I32),
    ("vehicle_hd_count", 0x5dc, Kind::I32),
    ("volumetrics_lighting_quality", 0x5e0, Kind::I32),
    ("volumetrics_raymarch_resolution_unclamped", 0x5e8, Kind::Bool),
    ("water_lighting_quality", 0x5ec, Kind::I32),
    ("water_reflection_res_x", 0x5f0, Kind::I32),
    ("water_reflection_res_y", 0x5f4, Kind::I32),
    ("water_reflection_ssr", 0x5f8, Kind::Bool),
    ("water_simulation_quality", 0x604, Kind::I32),
    ("water_surface_wave_sim_quality", 0x608, Kind::I32),
    ("water_tessellation_quality", 0x60c, Kind::I32),
    ("weapon_max_texture_quality", 0x610, Kind::I32),
    ("world_height_shadow_quality", 0x614, Kind::F32),
    ("map_msaa", 0x618, Kind::Bool),
    ("vrs_enabled", 0x619, Kind::Bool),
    ("timecycle_quality", 0x61c, Kind::I32),
    ("frame_rate", 0x660, Kind::U32),
    ("sync_interval", 0x664, Kind::U32),
];

/// The output size's fields (`video.resolutionFullscreen`).
const OUTPUT_AT: (usize, usize) = (0x654, 0x658);
/// The sizes the title has a mode for.
const OUTPUTS: [(u32, u32); 5] = [(3840, 2160), (2560, 1440), (1920, 1080), (1664, 936), (1280, 720)];

/// `frame_settings_mgr_apply`: offset and first bytes (push r15, r14, r13,
/// r12, rsi, rdi, rbp, rbx).
const APPLY: (usize, &[u8]) = (0x1D7_0C40, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53]);
/// The Series S UI memory pool's size, `mov eax, 0x05200000` (82 MiB).
const UI_POOL_S: (usize, [u8; 5]) = (0x247_AD45, [0xB8, 0x00, 0x00, 0x20, 0x05]);
/// The other branch's size, `mov ecx, 0x04000000` (64 MiB), the one a
/// console check right before picks as a Series X: at 1280x720 (72 MiB) the
/// title asserted at `+0x247AF2D` 9 s in (`--console series-x`).
const UI_POOL_X: (usize, [u8; 5]) = (0x247_AD4A, [0xB9, 0x00, 0x00, 0x00, 0x04]);

/// A value of ours for a field: offset, type, value.
type Write = (usize, Kind, f64);

static WRITES: Mutex<Vec<(String, Write)>> = Mutex::new(Vec::new());
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// `VICTORY_GAME_SETTINGS`' items, by [`FIELDS`]' names; unknown names and
/// values that are not numbers (or on/off) are left out, and said.
fn parse(spec: &str) -> (Vec<(String, Write)>, Vec<String>) {
    let (mut writes, mut bad) = (Vec::new(), Vec::new());
    for item in spec.split([',', ';']).map(str::trim).filter(|s| !s.is_empty()) {
        let Some((key, value)) = item.split_once('=') else {
            bad.push(item.to_owned());
            continue;
        };
        let (key, value) = (key.trim().to_ascii_lowercase(), value.trim().to_ascii_lowercase());
        let number = match value.as_str() {
            "on" | "true" => Some(1.0),
            "off" | "false" => Some(0.0),
            "low" => Some(0.0),
            "medium" => Some(1.0),
            "high" => Some(2.0),
            "ultra" => Some(3.0),
            v => v.parse::<f64>().ok().filter(|v| v.is_finite()),
        };
        match (FIELDS.iter().find(|f| f.0 == key), number) {
            (Some(&(name, at, kind)), Some(v)) => writes.push((name.to_owned(), (at, kind, v))),
            _ => bad.push(item.to_owned()),
        }
    }
    (writes, bad)
}

/// The output size `VICTORY_OUTPUT` names, if it is one of [`OUTPUTS`].
fn output(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    OUTPUTS.contains(&size).then_some(size)
}

/// The UI memory pool for two 3840x2160 legacy UI surfaces and two `w x h`
/// RGBA8 targets in 64 KiB tiles (128x128 pixels), on 2 MiB (larp,
/// `ui_pool_bytes_for`; 1920x1080 gives the title's own 82 MiB).
fn ui_pool_bytes(w: u32, h: u32) -> u32 {
    let tiles = |w: u32, h: u32| u64::from(w.div_ceil(128)) * u64::from(h.div_ceil(128)) * 65_536;
    (tiles(3840, 2160) * 2 + tiles(w, h) * 2).next_multiple_of(2 << 20) as u32
}

/// The Series X branch's UI pool: its own 64 MiB scaled from 3840x2160 to
/// `w x h` by pixels, on 512 KiB, plus 1 MiB (the title asserts past 2 MiB
/// left over; 1280x720 used ~7.5 MiB and gets 8.5).
fn ui_pool_x_bytes(w: u32, h: u32) -> u32 {
    let scaled = (64u64 << 20) * u64::from(w) * u64::from(h) / (3840 * 2160);
    (scaled.next_multiple_of(512 << 10) + (1 << 20)) as u32
}

/// Reads a field of the block.
///
/// # Safety
/// `block` is the title's settings block.
unsafe fn get(block: *const u8, (at, kind, _): Write) -> f64 {
    // SAFETY: inside the block (offsets below 0x6F8).
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => f64::from(p.read()),
            Kind::I32 => f64::from(p.cast::<i32>().read_unaligned()),
            Kind::U32 => f64::from(p.cast::<u32>().read_unaligned()),
            Kind::F32 => f64::from(p.cast::<f32>().read_unaligned()),
        }
    }
}

/// Writes a field of the block.
///
/// # Safety
/// `block` is the title's settings block, writable.
unsafe fn put(block: *mut u8, (at, kind, v): Write) {
    // SAFETY: inside the block (offsets below 0x6F8).
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => p.write(u8::from(v != 0.0)),
            Kind::I32 => p.cast::<i32>().write_unaligned(v as i32),
            Kind::U32 => p.cast::<u32>().write_unaligned(v as u32),
            Kind::F32 => p.cast::<f32>().write_unaligned(v as f32),
        }
    }
}

/// In place of `frame_settings_mgr_apply(manager, block, flag)`: our values
/// into the block, then the function as it was.
extern "system" fn applied(manager: usize, block: usize, flag: u32) -> u64 {
    static FIRST: std::sync::Once = std::sync::Once::new();
    {
        let writes = WRITES.lock().unwrap_or_else(|e| e.into_inner());
        let mut said = Vec::new();
        for (name, w) in writes.iter() {
            // SAFETY: the title's block, which it is about to read whole on
            // this thread.
            let was = unsafe { get(block as *const u8, *w) };
            // SAFETY: as above, writable.
            unsafe { put(block as *mut u8, *w) };
            said.push(format!("{name} {} (the title's {was})", w.2));
        }
        FIRST.call_once(|| {
            tracing::info!(settings = %said.join(", "), "the title's first settings apply, with ours");
            eprintln!("VIctory: the title's settings: {}", said.join(", "));
            // Every mapped field as the title had it, to choose from.
            let all: Vec<String> = FIELDS
                .iter()
                .map(|&(name, at, kind)| {
                    // SAFETY: as above; read before ours went in where we wrote.
                    let v = unsafe { get(block as *const u8, (at, kind, 0.0)) };
                    let was = said.iter().find(|s| s.starts_with(&format!("{name} "))).map_or(v.to_string(), |s| {
                        s.rsplit_once("(the title's ").map_or(v.to_string(), |(_, t)| t.trim_end_matches(')').to_owned())
                    });
                    format!("{name}={was}")
                })
                .collect();
            tracing::info!(fields = %all.join(","), "the title's own settings (larp's map)");
        });
    }
    // SAFETY: the function as it was, with its own arguments.
    let original: extern "system" fn(usize, usize, u32) -> u64 =
        unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    original(manager, block, flag)
}

/// Places the settings hook (and the UI pool's size for another output) in
/// the image at `base` if `VICTORY_OUTPUT` or `VICTORY_GAME_SETTINGS` asks
/// for something. Call before the title runs.
pub fn settings(base: usize) {
    let mut writes = Vec::new();
    if let Ok(spec) = std::env::var("VICTORY_GAME_SETTINGS") {
        let (ok, bad) = parse(&spec);
        if !bad.is_empty() {
            eprintln!("VIctory: VICTORY_GAME_SETTINGS: left out (unknown name or value): {}", bad.join(", "));
        }
        writes.extend(ok);
    }
    if let Ok(spec) = std::env::var("VICTORY_OUTPUT") {
        match output(&spec) {
            Some((w, h)) => {
                writes.push(("output_width".to_owned(), (OUTPUT_AT.0, Kind::U32, f64::from(w))));
                writes.push(("output_height".to_owned(), (OUTPUT_AT.1, Kind::U32, f64::from(h))));
                if (w, h) != (1920, 1080) {
                    let pool = ui_pool_bytes(w, h).to_le_bytes();
                    let new = [0xB8, pool[0], pool[1], pool[2], pool[3]];
                    // SAFETY: mapped code compared before it is written; no
                    // title code runs yet.
                    match unsafe { victory_loader::patch(base + UI_POOL_S.0, &UI_POOL_S.1, &new) } {
                        Ok(()) => {
                            eprintln!(
                                "VIctory: UI memory pool at title+{:#x} sized for {w}x{h}: {} MiB",
                                UI_POOL_S.0,
                                u32::from_le_bytes(pool) >> 20
                            );
                            // The Series X branch's size too: its 64 MiB is for
                            // 3840x2160 and the title asserts when more than 2 MiB
                            // of the pool are left over (`+0x247AF25`); at 1280x720
                            // it used ~7.5 MiB (64 MiB left 56.5, 72 left 64.5).
                            let pool_x = ui_pool_x_bytes(w, h).to_le_bytes();
                            let new_x = [0xB9, pool_x[0], pool_x[1], pool_x[2], pool_x[3]];
                            // SAFETY: as above.
                            if let Err(e) = unsafe { victory_loader::patch(base + UI_POOL_X.0, &UI_POOL_X.1, &new_x) } {
                                eprintln!("VIctory: the Series X UI pool size at title+{:#x} left as it is ({e})", UI_POOL_X.0);
                            }
                        }
                        Err(e) => {
                            eprintln!("VIctory: VICTORY_OUTPUT={spec}: the UI pool is not this build's ({e}); output left as it is");
                            writes.retain(|(n, _)| !n.starts_with("output_"));
                        }
                    }
                }
            }
            None => eprintln!(
                "VIctory: VICTORY_OUTPUT={spec}: not one of the title's sizes (3840x2160, 2560x1440, 1920x1080, 1664x936, 1280x720)"
            ),
        }
    }
    if writes.is_empty() {
        return;
    }
    *WRITES.lock().unwrap_or_else(|e| e.into_inner()) = writes;
    // SAFETY: the image is mapped at `base`, the bytes are compared before
    // anything is written, and no title code runs yet.
    match unsafe { victory_loader::detour(base + APPLY.0, APPLY.1, &[], applied as *const () as usize, &ORIGINAL) } {
        Ok(()) => eprintln!("VIctory: settings hook at title+{:#x} (frame_settings_mgr_apply)", APPLY.0),
        Err(e) => eprintln!("VIctory: settings hook not placed ({e}); the title's settings are its own"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_pool_matches_larps_sizes() {
        assert_eq!(ui_pool_bytes(1920, 1080), 0x0520_0000);
        assert_eq!(ui_pool_bytes(1664, 936), 0x04E0_0000);
        assert_eq!(ui_pool_bytes(1280, 720), 0x0480_0000);
        // Series X branch: 7.11 MiB on 512 KiB is 7.5, plus 1 MiB.
        assert_eq!(ui_pool_x_bytes(1280, 720), 0x0088_0000);
        assert_eq!(ui_pool_x_bytes(3840, 2160), 0x0410_0000);
    }

    #[test]
    fn settings_parse_by_name() {
        let (ok, bad) = parse("lod_scale=0.5, volumetrics_quality=low, motion_blur=off, nope=1, taa=x");
        let got: Vec<(&str, f64)> = ok.iter().map(|(n, w)| (n.as_str(), w.2)).collect();
        assert_eq!(got, [("lod_scale", 0.5), ("volumetrics_quality", 0.0), ("motion_blur", 0.0)]);
        assert_eq!(bad, ["nope=1", "taa=x"]);
        assert_eq!(output("1280x720"), Some((1280, 720)));
        assert_eq!(output("1600x900"), None);
    }
}
