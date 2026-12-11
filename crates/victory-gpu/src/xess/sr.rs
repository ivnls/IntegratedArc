//! Intel XeSS-SR (XMX) upscaler backend intercepting console FidelityFX calls
//! (`amd_fidelityfx_upscaler_xbox.dll` / `amd_fidelityfx_loader_xbox.dll`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::sync::atomic::{AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::ffx::{CreateUpscale, DispatchUpscale, Header, rgb9e5};
use crate::object::This;

use super::abi::{
    XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE, XESS_INIT_FLAG_EXPOSURE_SCALE_TEXTURE,
    XESS_INIT_FLAG_EXTERNAL_DESCRIPTOR_HEAP,
    XESS_INIT_FLAG_HIGH_RES_MV, XESS_INIT_FLAG_INVERTED_DEPTH, XESS_INIT_FLAG_JITTERED_MV,
    XESS_INIT_FLAG_LDR_INPUT_COLOR, XESS_INIT_FLAG_NONE, XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK,
    XESS_RESULT_SUCCESS, XESS_RESULT_WARNING_OLD_DRIVER, XeSSLib, Xess2d, XessContextHandle,
    XessD3d12ExecuteParams, XessD3d12InitParams, XessProperties, XessQualitySetting, XessVersion,
    load_xess,
};

const OK: u32 = 0;
const ERROR: u32 = 1;
const ERROR_PARAMETER: u32 = 6;

/// High tag bits distinguishing an opaque XeSS context handle from AMD FFX or `SIMPLE_CONTEXT`.
const XESS_CONTEXT_TAG: usize = 0x58E5_0000_0000_0000;

/// Console FidelityFX `FfxApiCreateContextUpscaleFlagBits` (covers both FFX API 1.x/FSR3
/// bit `1<<3` and alternate `1<<2` layout observed across title SDK versions).
const FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE: u32 = 1 << 0;
const FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS: u32 = 1 << 1;
const FFX_UPSCALE_ENABLE_DEPTH_INVERTED_ALT: u32 = 1 << 2;
const FFX_UPSCALE_ENABLE_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION: u32 = 1 << 4;
const FFX_UPSCALE_ENABLE_AUTO_EXPOSURE: u32 = 1 << 5;

const HOST_UNORDERED_ACCESS: u32 = 0x8;
const HOST_NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;

const QUERY_GET_VERSIONS: u64 = 4;
const QUERY_PROVIDER_VERSION: u64 = 6;
const QUERY_JITTER_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;

static SYNTHETIC_VERSION_NAME: &[u8] = b"Intel XeSS-SR (XMX)\0";

pub(crate) struct XeSSGeneration {
    lib: &'static XeSSLib,
    ctx: usize,
    max_upscale: [u32; 2],
    init_flags: u32,
    quality: XessQualitySetting,
    required_descriptor_count: u32,
}

struct XeSSInstance {
    generation: Arc<XeSSGeneration>,
    ffx_flags: u32,
    last_mv_scale: Option<[f32; 2]>,
    sanitizer: Option<super::sanitize::Scratch>,
}

type Instance = Arc<Mutex<XeSSInstance>>;
type SdkJob = Box<dyn FnOnce() + Send>;

thread_local! {
    static ON_SDK_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn sdk<R: Send + 'static>(call: impl FnOnce() -> R + Send + 'static) -> R {
    if ON_SDK_THREAD.get() {
        return call();
    }
    static WORKER: OnceLock<mpsc::Sender<SdkJob>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        let (send, receive) = mpsc::channel::<SdkJob>();
        std::thread::Builder::new()
            .name("victory-xess-sr".into())
            .spawn(move || {
                ON_SDK_THREAD.set(true);
                for job in receive {
                    job();
                }
            })
            .expect("XeSS-SR SDK worker");
        send
    });
    let (send, receive) = mpsc::sync_channel(1);
    worker.send(Box::new(move || { let _ = send.send(call()); }))
        .expect("XeSS-SR SDK worker stopped");
    receive.recv().expect("XeSS-SR SDK call failed")
}

impl Drop for XeSSGeneration {
    fn drop(&mut self) {
        let (lib, ctx) = (self.lib, self.ctx);
        let result = sdk(move || {
            // SAFETY: no recorded or in-flight command list still holds this context.
            unsafe { (lib.destroy_context)(ctx as XessContextHandle) }
        });
        if result == XESS_RESULT_SUCCESS {
            LIVE_DESCRIPTORS.fetch_sub(self.required_descriptor_count as usize, Ordering::Relaxed);
        } else {
            tracing::warn!(result, "xess-sr: xessDestroyContext failed");
        }
    }
}

static LIVE_DESCRIPTORS: AtomicUsize = AtomicUsize::new(0);
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
static CONTEXTS: Mutex<Option<HashMap<usize, Instance>>> = Mutex::new(None);

fn contexts() -> std::sync::MutexGuard<'static, Option<HashMap<usize, Instance>>> {
    CONTEXTS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn reserved_descriptors() -> usize {
    LIVE_DESCRIPTORS.load(Ordering::Relaxed)
}

fn external_descriptor_heap_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_XESS_EXTERNAL_DESCRIPTOR_HEAP").is_some_and(|v| v == "1"))
}

struct SdkExecute(XessD3d12ExecuteParams);

// SAFETY: the synchronous SDK call borrows pointers held by the recording list.
unsafe impl Send for SdkExecute {}

impl SdkExecute {
    fn record(
        self,
        lib: &XeSSLib,
        ctx: usize,
        list: &ID3D12GraphicsCommandList,
        velocity: Option<[f32; 2]>,
    ) -> i32 {
        let ctx = ctx as XessContextHandle;
        // SAFETY: the SDK thread owns the live context; the recording thread waits for this call.
        unsafe {
            if let Some([x, y]) = velocity && let Some(set_vel) = lib.set_velocity_scale {
                let _ = set_vel(ctx, x, y);
            }
            (lib.d3d12_execute)(ctx, list.as_raw(), &self.0)
        }
    }
}

pub(crate) fn is_xess_handle(raw: *mut c_void) -> bool {
    let v = raw as usize;
    (v & 0xFFFF_0000_0000_0000) == XESS_CONTEXT_TAG
}

fn inverted_depth_override() -> Option<bool> {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        match std::env::var("VICTORY_XESS_INVERTED_DEPTH")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("1" | "on" | "true") => Some(true),
            Some("0" | "off" | "false") => Some(false),
            _ => None,
        }
    })
}

/// Maps console FidelityFX `CreateUpscale.flags` + optional reactive/exposure presence
/// into Intel `xess_init_flags_t`.
pub(crate) fn map_ffx_flags_to_xess(
    ffx_flags: u32,
    has_exposure_tex: bool,
    has_reactive_tex: bool,
) -> u32 {
    let mut flags = XESS_INIT_FLAG_NONE;
    if (ffx_flags & FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE) == 0 {
        flags |= XESS_INIT_FLAG_LDR_INPUT_COLOR;
    }
    if (ffx_flags & FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS) != 0 {
        flags |= XESS_INIT_FLAG_HIGH_RES_MV;
    }
    let inverted = inverted_depth_override().unwrap_or(
        (ffx_flags & (FFX_UPSCALE_ENABLE_DEPTH_INVERTED | FFX_UPSCALE_ENABLE_DEPTH_INVERTED_ALT))
            != 0,
    );
    if inverted {
        flags |= XESS_INIT_FLAG_INVERTED_DEPTH;
    }
    if (ffx_flags & FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION) != 0 {
        flags |= XESS_INIT_FLAG_JITTERED_MV;
    }
    if (ffx_flags & FFX_UPSCALE_ENABLE_AUTO_EXPOSURE) != 0 {
        flags |= XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE;
    } else if has_exposure_tex {
        flags |= XESS_INIT_FLAG_EXPOSURE_SCALE_TEXTURE;
    }
    if has_reactive_tex {
        flags |= XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK;
    }
    flags
}

/// Picks `XessQualitySetting` from explicit `VICTORY_XESS_QUALITY` or infers it
/// cleanly from the title's `(max_render, max_upscale)` ratio.
pub(crate) fn pick_quality(render: [u32; 2], upscale: [u32; 2]) -> XessQualitySetting {
    if let Some(q) = super::configured_quality() {
        return q;
    }
    let ratio = if upscale[0] > 0 {
        render[0] as f32 / upscale[0] as f32
    } else {
        0.6667
    };
    if ratio >= 0.95 {
        XessQualitySetting::Aa
    } else if ratio >= 0.74 {
        XessQualitySetting::UltraQuality
    } else if ratio >= 0.63 {
        XessQualitySetting::Quality
    } else if ratio >= 0.55 {
        XessQualitySetting::Balanced
    } else if ratio >= 0.43 {
        XessQualitySetting::Performance
    } else {
        XessQualitySetting::UltraPerformance
    }
}

/// Recommended Halton jitter phase count for temporal convergence at `(render_w -> display_w)`.
pub(crate) fn jitter_phase_count(render_w: u32, display_w: u32) -> i32 {
    if render_w == 0 || display_w == 0 {
        return 8;
    }
    let scale = display_w as f32 / render_w as f32;
    ((8.0 * scale * scale).ceil() as i32).clamp(8, 64)
}

/// Halton radical-inverse value in `[0, 1)` shifted to `[-0.5, 0.5]`.
pub(crate) fn halton_jitter(index: i32, phase_count: i32) -> (f32, f32) {
    let phase = phase_count.max(1);
    let i = ((index.rem_euclid(phase)) + 1) as u32;
    let radical = |mut n: u32, base: u32| -> f32 {
        let mut f = 1.0f32;
        let mut r = 0.0f32;
        while n > 0 {
            f /= base as f32;
            r += f * (n % base) as f32;
            n /= base;
        }
        r - 0.5
    };
    (radical(i, 2), radical(i, 3))
}

/// Signs given while the title runs by the line `@xess=<jx>,<jy>,<mx>,<my>`
/// of the file `VICTORY_SKIP_FILE` names (each `1` or `-1`): the jitter's x
/// and y and the motion vectors' scale x and y as handed to XeSS. Without the
/// line all are `1` (the motion vectors' still times `VICTORY_XESS_MV_SCALE_SIGN`).
/// A way to try the conventions the console's FidelityFX and XeSS might not
/// share without a restart.
static LIVE_SIGNS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Reads the `@xess=` line of the live skip file's `text`.
pub(crate) fn read_live(text: &str) {
    let mut bits = 0u32;
    if let Some(rest) = text.lines().find_map(|l| l.trim().strip_prefix("@xess=")) {
        for (k, v) in rest.split(',').take(4).enumerate() {
            if v.trim().parse::<f32>().is_ok_and(|s| s < 0.0) {
                bits |= 1 << k;
            }
        }
    }
    let was = LIVE_SIGNS.swap(bits, Ordering::Relaxed);
    if was != bits {
        tracing::info!(
            jitter_x = sign_of(bits, 0), jitter_y = sign_of(bits, 1),
            mv_x = sign_of(bits, 2), mv_y = sign_of(bits, 3),
            "xess-sr: signs from the live skip file (@xess=)"
        );
    }
}

fn sign_of(bits: u32, k: u32) -> f32 {
    if bits & (1 << k) != 0 { -1.0 } else { 1.0 }
}

/// What XeSS was handed over a stretch of frames, for the log.
#[derive(Default)]
struct Seen {
    frames: u32,
    resets: u32,
    jitter_min: [f32; 2],
    jitter_max: [f32; 2],
    jitter_zero: u32,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

fn note_dispatch(d: &DispatchUpscale, ffx_flags: u32, init_flags: u32, mv_scale: [f32; 2], jitter: [f32; 2]) {
    let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.get_or_insert_with(|| Seen {
        jitter_min: [f32::MAX; 2],
        jitter_max: [f32::MIN; 2],
        ..Seen::default()
    });
    s.frames += 1;
    s.resets += u32::from(d.reset);
    if jitter == [0.0, 0.0] {
        s.jitter_zero += 1;
    }
    for k in 0..2 {
        s.jitter_min[k] = s.jitter_min[k].min(jitter[k]);
        s.jitter_max[k] = s.jitter_max[k].max(jitter[k]);
    }
    if s.frames >= 120 {
        tracing::info!(
            frames = s.frames,
            resets = s.resets,
            jitter_x = format!("{:.3}..{:.3}", s.jitter_min[0], s.jitter_max[0]),
            jitter_y = format!("{:.3}..{:.3}", s.jitter_min[1], s.jitter_max[1]),
            jitter_zero = s.jitter_zero,
            mv_scale = ?mv_scale,
            ffx_flags = format!("{ffx_flags:#x}"),
            init_flags = format!("{init_flags:#x}"),
            render = ?d.render_size,
            upscale = ?d.upscale_size,
            pre_exposure = d.pre_exposure,
            "xess-sr: what it was handed"
        );
        *g = None;
    }
}

fn mv_scale_sign() -> f32 {
    static SIGN: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *SIGN.get_or_init(|| {
        std::env::var("VICTORY_XESS_MV_SCALE_SIGN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&s| s == 1.0 || s == -1.0)
            .unwrap_or(1.0)
    })
}

fn init_instance(inst: &mut XeSSGeneration) -> bool {
    let ctx = inst.ctx as XessContextHandle;
    let out_res = Xess2d {
        x: inst.max_upscale[0],
        y: inst.max_upscale[1],
    };
    let host = crate::host::host();
    let before_used = host
        .as_ref()
        .and_then(|h| h.video_memory())
        .map(|[_, used, ..]| used);
    let mut props_bytes = 0u64;
    let mut required_descriptor_count = 0;
    if let Some(get_props) = inst.lib.get_properties {
        let mut props = XessProperties::default();
        // SAFETY: live context and valid output pointers.
        if unsafe { get_props(ctx, &out_res, &mut props) } == XESS_RESULT_SUCCESS {
            required_descriptor_count = props.required_descriptor_count;
            props_bytes = props
                .temp_buffer_heap_size
                .saturating_add(props.temp_texture_heap_size);
            tracing::info!(
                output = ?inst.max_upscale,
                quality = ?inst.quality,
                temp_buf_mib = props.temp_buffer_heap_size >> 20,
                temp_tex_mib = props.temp_texture_heap_size >> 20,
                descriptors = props.required_descriptor_count,
                "xess-sr: queried internal resource footprint"
            );
        }
    }
    let mut init_flags = inst.init_flags;
    if external_descriptor_heap_enabled() && required_descriptor_count != 0 {
        init_flags |= XESS_INIT_FLAG_EXTERNAL_DESCRIPTOR_HEAP;
    }
    if let Some(build) = inst.lib.d3d12_build_pipelines {
        // SAFETY: live context before `xessD3D12Init`.
        let _ = unsafe { build(ctx, std::ptr::null_mut(), false, init_flags) };
    }
    let params = XessD3d12InitParams {
        output_resolution: out_res,
        quality_setting: inst.quality as u32,
        init_flags,
        ..Default::default()
    };
    // SAFETY: live XeSS context and valid init params.
    let res = unsafe { (inst.lib.d3d12_init)(ctx, &params) };
    if res != XESS_RESULT_SUCCESS {
        tracing::error!(
            result = res,
            output = ?inst.max_upscale,
            quality = ?inst.quality,
            init_flags = format_args!("{init_flags:#x}"),
            "xess-sr: xessD3D12Init failed"
        );
        return false;
    }
    let after_used = host
        .as_ref()
        .and_then(|h| h.video_memory())
        .map(|[_, used, ..]| used);
    let delta_bytes = before_used
        .zip(after_used)
        .map_or(0, |(before, after)| after.saturating_sub(before));
    // `xessGetProperties` only reports temporary scratch heaps (~40-80 MiB), while
    // `xessD3D12Init` allocates persistent XMX model weights (~150-250 MiB).
    let measured = if delta_bytes >= 128 * (1 << 20) {
        delta_bytes.max(props_bytes)
    } else {
        props_bytes.saturating_add(delta_bytes)
    };
    let reserve = measured.max(crate::residency::default_xess_vram_reserve());
    crate::residency::set_xess_vram_reserve(reserve);
    tracing::info!(
        props_mib = props_bytes >> 20,
        dxgi_delta_mib = delta_bytes >> 20,
        effective_reserve_mib = crate::residency::xess_vram_reserve() >> 20,
        "xess-sr: updated VRAM residency reserve"
    );
    inst.init_flags = init_flags;
    inst.required_descriptor_count = required_descriptor_count;
    LIVE_DESCRIPTORS.fetch_add(required_descriptor_count as usize, Ordering::Relaxed);
    true
}

fn new_generation(
    lib: &'static XeSSLib,
    max_upscale: [u32; 2],
    init_flags: u32,
    quality: XessQualitySetting,
) -> Option<Arc<XeSSGeneration>> {
    sdk(move || {
        let host = crate::host::host()?;
        let mut ctx = std::ptr::null_mut();
        // SAFETY: the device is live and the SDK receives a valid output pointer.
        let res = unsafe { (lib.d3d12_create_context)(host.device.as_raw(), &mut ctx) };
        if res != XESS_RESULT_SUCCESS || ctx.is_null() {
            tracing::warn!(result = res, "xess-sr: xessD3D12CreateContext failed");
            return None;
        }
        let mut generation = XeSSGeneration {
            lib,
            ctx: ctx as usize,
            max_upscale,
            init_flags,
            quality,
            required_descriptor_count: 0,
        };
        init_instance(&mut generation).then(|| Arc::new(generation))
    })
}

/// Handles intercepted `ffxCreateContext` for Intel XeSS-SR (XMX).
/// Returns `Some(ReturnCode)` if handled by XeSS, or `None` to fall back cleanly.
pub(crate) fn create_context(context_out: *mut *mut c_void, upscale: &CreateUpscale) -> Option<u32> {
    let lib = load_xess()?;
    let host = crate::host::host()?;
    let quality = pick_quality(upscale.max_render, upscale.max_upscale);
    let flags = map_ffx_flags_to_xess(upscale.flags, false, false);
    let generation = new_generation(lib, upscale.max_upscale, flags, quality)?;
    let (ctx, init_flags) = (generation.ctx, generation.init_flags);
    let (optimal, xefx_ver) = sdk(move || {
        let ctx = ctx as XessContextHandle;
        // SAFETY: the generation remains live while the SDK thread queries it.
        unsafe {
            let optimal = lib.is_optimal_driver.map_or(XESS_RESULT_SUCCESS, |f| f(ctx));
            let mut version = XessVersion::default();
            if let Some(get_version) = lib.get_xefx_version {
                let _ = get_version(ctx, &mut version);
            }
            (optimal, version)
        }
    });
    let xmx = host.intel_ext().is_some_and(|e| e.xmx_enabled());
    let handle = XESS_CONTEXT_TAG | NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let instance = Arc::new(Mutex::new(XeSSInstance {
        generation,
        ffx_flags: upscale.flags,
        last_mv_scale: None,
        sanitizer: None,
    }));
    contexts().get_or_insert_with(HashMap::new).insert(handle, instance);
    // SAFETY: caller validated `context_out` non-null.
    unsafe { *context_out = handle as *mut c_void };

    tracing::info!(
        render = ?upscale.max_render,
        upscale = ?upscale.max_upscale,
        ?quality,
        ffx_flags = format_args!("{:#x}", upscale.flags),
        xess_flags = format_args!("{:#x}", init_flags),
        xmx_hw = xmx,
        optimal_driver = (optimal == XESS_RESULT_SUCCESS),
        old_driver_warn = (optimal == XESS_RESULT_WARNING_OLD_DRIVER),
        xefx = format_args!("{}.{}.{}", xefx_ver.major, xefx_ver.minor, xefx_ver.patch),
        xell_enabled = super::xell_enabled(),
        fg_enabled = super::fg_enabled(),
        "xess-sr: Intel XeSS-SR (XMX) context created in place of console FSR 4.1"
    );
    Some(OK)
}

pub(crate) fn destroy_context(context: *mut *mut c_void) -> u32 {
    if context.is_null() {
        return ERROR_PARAMETER;
    }
    // SAFETY: caller's context slot.
    let raw = unsafe { *context };
    let instance = contexts().as_mut().and_then(|map| map.remove(&(raw as usize)));
    drop(instance);
    // SAFETY: clear handle after removal.
    unsafe { *context = std::ptr::null_mut() };
    OK
}

pub(crate) fn configure(_context: *mut *mut c_void, _desc: *const Header) -> u32 {
    OK
}

/// Answers FidelityFX `ffxQuery` descriptors when XeSS-SR is active.
pub(crate) fn query(desc: *mut Header) -> u32 {
    if desc.is_null() {
        return ERROR_PARAMETER;
    }
    // SAFETY: caller's descriptor header.
    let kind = unsafe { (*desc).kind };
    match kind {
        QUERY_GET_VERSIONS => {
            #[repr(C)]
            struct GetVersions {
                kind: u64,
                next: *mut Header,
                create_kind: u64,
                device: *mut c_void,
                count: *mut u64,
                ids: *mut u64,
                names: *mut *const i8,
            }
            // SAFETY: descriptor layout matches `ffxQueryDescGetVersions`.
            let q = unsafe { &mut *desc.cast::<GetVersions>() };
            if !q.count.is_null() {
                unsafe { *q.count = 1 };
            }
            if !q.ids.is_null() {
                unsafe { *q.ids = 0x0002_0000_0001 };
            }
            if !q.names.is_null() {
                unsafe { *q.names = SYNTHETIC_VERSION_NAME.as_ptr().cast() };
            }
            OK
        }
        QUERY_PROVIDER_VERSION => {
            #[repr(C)]
            struct ProviderVersion {
                kind: u64,
                next: *mut Header,
                id: u64,
                name: *const i8,
            }
            // SAFETY: descriptor layout matches `ffxQueryDescGetProviderVersion`.
            let q = unsafe { &mut *desc.cast::<ProviderVersion>() };
            q.id = 0x0002_0000_0001;
            q.name = SYNTHETIC_VERSION_NAME.as_ptr().cast();
            OK
        }
        QUERY_JITTER_PHASE_COUNT => {
            #[repr(C)]
            struct JitterPhaseCount {
                kind: u64,
                next: *mut Header,
                render_width: u32,
                display_width: u32,
                out: *mut i32,
            }
            // SAFETY: descriptor layout matches `ffxQueryDescUpscaleGetJitterPhaseCount`.
            let q = unsafe { &*desc.cast::<JitterPhaseCount>() };
            if !q.out.is_null() {
                let count = jitter_phase_count(q.render_width, q.display_width);
                unsafe { *q.out = count };
            }
            OK
        }
        QUERY_JITTER_OFFSET => {
            #[repr(C)]
            struct JitterOffset {
                kind: u64,
                next: *mut Header,
                index: i32,
                phase_count: i32,
                out_x: *mut f32,
                out_y: *mut f32,
            }
            // SAFETY: descriptor layout matches `ffxQueryDescUpscaleGetJitterOffset`.
            let q = unsafe { &*desc.cast::<JitterOffset>() };
            let (jx, jy) = halton_jitter(q.index, q.phase_count);
            if !q.out_x.is_null() {
                unsafe { *q.out_x = jx };
            }
            if !q.out_y.is_null() {
                unsafe { *q.out_y = jy };
            }
            OK
        }
        _ => OK,
    }
}

/// Executes Intel XeSS-SR (XMX) on the open host command list, transparently supporting
/// RGB9E5 output conversion and tagging inputs for optional 1:1 XeSS-FG.
pub(crate) fn dispatch(
    handle_raw: *mut c_void,
    list: &crate::host::HostList,
    title_list: This,
    d: &DispatchUpscale,
    output_title: This,
    destination: &ID3D12Resource,
    packed_output: Option<&'static rgb9e5::Output>,
) -> u32 {
    let instance = contexts().as_ref().and_then(|map| map.get(&(handle_raw as usize)).cloned());
    let Some(instance) = instance else { return ERROR_PARAMETER };
    list.end_render_pass();
    list.flush_pending_clears();
    list.flush_buffer_barriers();
    let mut inst = instance.lock().unwrap_or_else(|e| e.into_inner());

    let resolve_in = |slot: usize| {
        let raw = d.resources[slot].resource;
        if raw.is_null() {
            return None;
        }
        let title = raw as This;
        let tex = crate::resource::host_copy(title)?;
        list.keep(&tex.texture);
        crate::list::ensure_state(list, title, HOST_NON_PIXEL_SHADER_RESOURCE);
        Some(tex)
    };

    let Some(color_tex) = resolve_in(0) else {
        return ERROR_PARAMETER;
    };
    let depth_tex = resolve_in(1);
    let Some(mv_tex) = resolve_in(2) else {
        return ERROR_PARAMETER;
    };
    let exposure_tex = resolve_in(3);
    let reactive_tex = resolve_in(4);
    let color_tex = &color_tex.texture;
    let mv_tex = &mv_tex.texture;
    let depth_tex = depth_tex.as_ref().map(|tex| &tex.texture);
    let exposure_tex = exposure_tex.as_ref().map(|tex| &tex.texture);
    let reactive_tex = reactive_tex.as_ref().map(|tex| &tex.texture);

    let out_tex = match packed_output {
        Some(p) => p.float(list),
        None => {
            crate::list::ensure_state(list, output_title, HOST_UNORDERED_ACCESS);
            destination
        }
    };

    let desired_flags = map_ffx_flags_to_xess(inst.ffx_flags, exposure_tex.is_some(), reactive_tex.is_some());
    let current = &inst.generation;
    if desired_flags != current.init_flags & !XESS_INIT_FLAG_EXTERNAL_DESCRIPTOR_HEAP
        || d.upscale_size != current.max_upscale
    {
        let Some(generation) = new_generation(current.lib, d.upscale_size, desired_flags, current.quality)
        else {
            return ERROR;
        };
        inst.generation = generation;
        inst.last_mv_scale = None;
        inst.sanitizer = None;
    }
    let generation = inst.generation.clone();
    let descriptor_heap = if generation.init_flags & XESS_INIT_FLAG_EXTERNAL_DESCRIPTOR_HEAP != 0 {
        let Some(host) = crate::host::host() else { return ERROR };
        // SAFETY: a dedicated shader-visible heap gives this execution its own full range.
        let heap: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: generation.required_descriptor_count,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
        };
        match heap {
            Ok(heap) => {
                list.keep(&heap);
                Some(heap)
            }
            Err(error) => {
                tracing::warn!(%error, "xess-sr: external descriptor heap allocation failed");
                return ERROR;
            }
        }
    } else {
        None
    };

    let sign = mv_scale_sign();
    let live = LIVE_SIGNS.load(Ordering::Relaxed);
    let mv_scale = [
        d.motion_vector_scale[0] * sign * sign_of(live, 2),
        d.motion_vector_scale[1] * sign * sign_of(live, 3),
    ];
    let jitter = [d.jitter[0] * sign_of(live, 0), d.jitter[1] * sign_of(live, 1)];
    note_dispatch(d, inst.ffx_flags, generation.init_flags, mv_scale, jitter);
    let velocity = (inst.last_mv_scale != Some(mv_scale)).then_some(mv_scale);
    inst.last_mv_scale = Some(mv_scale);

    let sanitized_tex =
        super::sanitize::record_color(list, &mut inst.sanitizer, color_tex, d.render_size);
    let sanitized_used = sanitized_tex.is_some();
    let effective_color = sanitized_tex.unwrap_or(color_tex);

    if let Some(ext) = crate::host::host().and_then(|h| h.intel_ext())
        && ext.breadcrumbs_enabled()
    {
        ext.set_event_marker(&list.list, crate::igdext::INTC_EVENT_MARKER_BEGIN, "xess-sr-dispatch");
    }

    let exec_params = XessD3d12ExecuteParams {
        color_texture: effective_color.as_raw(),
        velocity_texture: mv_tex.as_raw(),
        depth_texture: depth_tex.map_or(std::ptr::null_mut(), |t| t.as_raw()),
        exposure_scale_texture: if (generation.init_flags & XESS_INIT_FLAG_EXPOSURE_SCALE_TEXTURE) != 0 {
            exposure_tex.map_or(std::ptr::null_mut(), |t| t.as_raw())
        } else {
            std::ptr::null_mut()
        },
        responsive_pixel_mask_texture: if (generation.init_flags & XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK)
            != 0
        {
            reactive_tex.map_or(std::ptr::null_mut(), |t| t.as_raw())
        } else {
            std::ptr::null_mut()
        },
        output_texture: out_tex.as_raw(),
        jitter_offset_x: jitter[0],
        jitter_offset_y: jitter[1],
        exposure_scale: if d.pre_exposure > 0.0 {
            d.pre_exposure
        } else {
            1.0
        },
        reset_history: u32::from(d.reset),
        input_width: d.render_size[0],
        input_height: d.render_size[1],
        descriptor_heap: descriptor_heap.as_ref().map_or(std::ptr::null_mut(), Interface::as_raw),
        descriptor_heap_offset: 0, // Byte offset into this execution's dedicated heap.
        ..Default::default()
    };

    list.keep_xess_generation(generation.clone());
    list.keep(out_tex);
    let command_list = list.list.clone();
    let exec_params = SdkExecute(exec_params);
    let (lib, ctx) = (generation.lib, generation.ctx);
    let xess_ev = list.prof_gpu_begin(crate::profiler::GpuOpKey::HostXessSr);
    let res = sdk(move || exec_params.record(lib, ctx, &command_list, velocity));
    list.prof_gpu_end(xess_ev);

    if let Some(tex) = sanitized_tex {
        super::sanitize::restore_uav(list, tex);
    }
    drop(inst);

    if let Some(ext) = crate::host::host().and_then(|h| h.intel_ext())
        && ext.breadcrumbs_enabled()
    {
        ext.set_event_marker(&list.list, crate::igdext::INTC_EVENT_MARKER_END, "xess-sr-dispatch");
    }

    if res == XESS_RESULT_SUCCESS {
        // Feed hudless color + depth + motion vectors to optional 1:1 XeSS-FG before RGB9E5 packing.
        super::fg::tag_upscale_frame(
            &list.list,
            depth_tex.map(|t| (t, HOST_NON_PIXEL_SHADER_RESOURCE as i32)),
            Some((mv_tex, HOST_NON_PIXEL_SHADER_RESOURCE as i32)),
            (out_tex, HOST_UNORDERED_ACCESS as i32),
            d.render_size,
            d.upscale_size,
            d.jitter,
            mv_scale,
            d.camera,
            d.reset,
            d.frame_time_delta,
        );
        if let Some(packed) = packed_output {
            packed.copy_to(list, output_title, destination);
        }
        crate::texture::host_written(output_title);
        #[cfg(feature = "diagnostics")]
        {
            crate::capture::note_target(d.resources[0].resource as This);
            crate::capture::note_target(output_title);
        }
    } else {
        tracing::warn!(
            result = res,
            render = ?d.render_size,
            upscale = ?d.upscale_size,
            "xess-sr: xessD3D12Execute failed"
        );
    }

    // XeSS binds its own descriptor heaps, root signature, and compute pipelines.
    crate::list::forget_host_bindings(title_list);

    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        // SAFETY: live D3D12 texture pointers for this command list recording.
        let fmt = |res: &ID3D12Resource| unsafe { res.GetDesc() }.Format.0;
        tracing::info!(
            render = ?d.render_size,
            upscale = ?d.upscale_size,
            result = res,
            packed_rgb9e5 = packed_output.is_some(),
            mv_scale = ?mv_scale,
            jitter = ?d.jitter,
            dispatch_flags = format_args!("{:#x}", d.flags),
            init_flags = format_args!("{:#x}", generation.init_flags),
            color_fmt = fmt(color_tex),
            depth_fmt = depth_tex.map(fmt),
            mv_fmt = fmt(mv_tex),
            out_fmt = fmt(out_tex),
            has_exposure = exposure_tex.is_some(),
            has_reactive = reactive_tex.is_some(),
            sanitized_color = sanitized_used,
            "xess-sr: first Intel XeSS-SR (XMX) upscale recorded on host GPU"
        );
    });

    if res == XESS_RESULT_SUCCESS { OK } else { ERROR }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaced_and_removed_generations_follow_recorded_lists() {
        static DESTROYED: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn destroy(_: XessContextHandle) -> i32 {
            DESTROYED.fetch_add(1, Ordering::Relaxed);
            XESS_RESULT_SUCCESS
        }
        static LIB: XeSSLib = XeSSLib::mock(destroy);

        let Some(host) = crate::host::host() else { return };
        let baseline = reserved_descriptors();
        let generation = |width| new_generation(&LIB, [width, 720], 0, XessQualitySetting::Quality).unwrap();
        let first = generation(1280);
        let second = generation(1600);
        assert_ne!(first.ctx, second.ctx);
        assert_eq!(reserved_descriptors(), baseline + 46);

        let handle = XESS_CONTEXT_TAG | NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let instance = Arc::new(Mutex::new(XeSSInstance {
            generation: first.clone(),
            ffx_flags: 0,
            last_mv_scale: None,
            sanitizer: None,
        }));
        contexts().get_or_insert_with(HashMap::new).insert(handle, instance.clone());

        let pending = host.new_list().unwrap();
        let submitted = host.new_list().unwrap();
        pending.keep_xess_generation(first.clone());
        submitted.keep_xess_generation(first.clone());
        pending.keep_xess_generation(second.clone());
        instance.lock().unwrap().generation = second;
        drop((first, instance));

        let mut context = handle as *mut c_void;
        assert_eq!(destroy_context(&mut context), OK);
        assert!(context.is_null());
        assert_eq!(DESTROYED.load(Ordering::Relaxed), 0);

        submitted.close();
        host.execute(&[&submitted]);
        let landed = submitted.take_held();
        pending.close();
        pending.reset();
        assert_eq!(DESTROYED.load(Ordering::Relaxed), 1);
        assert_eq!(reserved_descriptors(), baseline + 23);
        drop(landed);
        assert_eq!(DESTROYED.load(Ordering::Relaxed), 2);
        assert_eq!(reserved_descriptors(), baseline);
    }
}
