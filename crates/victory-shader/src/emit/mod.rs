//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A
//!   descriptor table is the byte offset of its first descriptor in its
//!   heap: the descriptor index times 32 for CBV/SRV/UAV tables, times 16
//!   for sampler tables (the console's descriptor sizes; the code adds
//!   offsets in those units). The heap bases of dynamic resources are 0
//!   and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`, at the index the console address gives, so
//!   the host heaps keep the title's descriptor order. The root signature
//!   needs `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
//!   `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling (added 2026-11-23): an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch** (added 2026-11-23). The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

mod bitcode;
mod container;
mod counted;
#[cfg(all(test, windows))]
mod diff_tests;
#[cfg(all(test, windows))]
mod intersect_tests;
#[cfg(all(windows, any(test, feature = "host")))]
pub mod host;
mod lower;
mod made;
mod meet;
mod own_bits;
mod rect;
mod sampler;
mod shader;
mod threading;
#[cfg(windows)]
pub mod validator;
#[cfg(all(test, windows))]
mod valu_tests;
mod water_light_writers;
mod water_patch;
mod water_tile_append;
#[cfg(all(test, windows))]
mod waterfall_tests;
#[cfg(all(test, windows))]
mod wave64_tests;
mod wave;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use bitcode::census;
pub use sampler::StaticSampler;
pub use lower::{
    WaveSizeMode, WaveSizeReport, host_barycentrics, host_doubles, host_max_wave, host_min_wave,
    host_pixel_wave, host_settings, set_host_barycentrics, set_host_doubles, set_host_max_wave,
    set_host_min_wave, set_host_pixel_wave, wave_size_mode, wave_size_report, wave_size_stats,
};
pub use rect::rect_list_gs;
pub use shader::{
    MEMORY_FAULTS, MEMORY_PAGES, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_MEMORY,
    SLOT_STRIDES, SLOT_STRIDES_COUNT, SLOT_TABLE_STRIDES, USER_DATA_SPACE, USER_GROUP_BASE,
    USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS, VIEW_INTEGER, VIEW_SIGNED,
    VIEW_STRIDE_BITS, heap_views, indexed_slots, set_view_heap_limit, view_heap_limit,
};

/// Sentinel written into the host `SLOT_STRIDES` buffer for constant buffer
/// views (`View::Constant`) so dynamically indexed heap loads read a slot as a
/// CBV **only** when it actually holds one (`DexNom` PR #66).
///
/// Encoding in `SLOT_STRIDES`:
/// - `0`: empty slot or texture (neither raw buffer nor CBV -> read returns `0`)
/// - `1..=2048` (low 30 bits, plus optional [`VIEW_INTEGER`] / [`VIEW_SIGNED`]):
///   raw/typed/structured buffer element stride in bytes and integer view kind
/// - `STRIDE_CBV` (`u32::MAX`): constant buffer view (`cbufferLoadLegacy`)
pub const STRIDE_CBV: u32 = u32::MAX;

/// ABI version of the `SLOT_STRIDES` table encoding (bumped when `STRIDE_CBV`
/// or `VIEW_INTEGER` / `SLOT_TABLE_STRIDES` changed the table ABI so disk
/// shader/PSO caches never reuse older translations).
pub const STRIDE_ABI_VERSION: u32 = 3;

/// Whether dynamically indexed `ResourceHeap` scalar loads require `STRIDE_CBV`
/// (`u32::MAX`) in `SLOT_STRIDES` before issuing `cbufferLoadLegacy`
/// (`VICTORY_STRIDE_CBV`, default on unless `"0"`/`"off"`/`"false"`).
///
/// Setting `VICTORY_STRIDE_CBV=0` restores the legacy ABI v1 behaviour
/// (`stride == 0` falls back to `cbufferLoadLegacy`) for A/B isolation.
/// Part of the translation: shader and PSO caches key on [`stride_abi_version`].
pub fn stride_cbv() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_stride_cbv(std::env::var("VICTORY_STRIDE_CBV").ok().as_deref()))
}

fn parse_stride_cbv(value: Option<&str>) -> bool {
    !matches!(
        value.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Active `SLOT_STRIDES` ABI version (`2` with `VICTORY_STRIDE_CBV=1`, `1` with `=0`).
pub fn stride_abi_version() -> u32 {
    if stride_cbv() { STRIDE_ABI_VERSION } else { 1 }
}

/// Default cumulative loop-iteration budget shared across all nested loops of a
/// single pixel shader invocation (`VICTORY_PIXEL_LOOP_BUDGET`). Prevents
/// multiplicative blow-ups (`128 * 128 * 128 = 2M` iterations/pixel) when a
/// pixel shader has nested loops while giving normal clustered lighting passes
/// enough room.
pub const DEFAULT_PIXEL_LOOP_BUDGET: u32 = 256;

/// Cumulative iteration budget shared across all nested loops in one pixel
/// shader invocation.
///
/// `VICTORY_PIXEL_LOOP_BUDGET` (decimal or `0x` hex, at least 1) overrides it;
/// otherwise, when `VICTORY_SHADER_LOOP_LIMIT` is explicitly overridden, scales
/// to `2 * loop_limit()`, else [`DEFAULT_PIXEL_LOOP_BUDGET`].
pub fn pixel_loop_budget() -> u32 {
    static BUDGET: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        parse_pixel_loop_budget(
            std::env::var("VICTORY_PIXEL_LOOP_BUDGET").ok().as_deref(),
            loop_limit(),
        )
    })
}

/// The loop limit without an override: 2^20.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

thread_local! {
    /// Back edges whose iteration cap leaves through `ret`, counted on the
    /// translating thread ([`take_loop_aborts`]).
    static LOOP_ABORTS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(crate) fn note_loop_abort() {
    LOOP_ABORTS.with(|c| c.set(c.get() + 1));
}

/// How many loop back edges of the translations made on this thread since
/// the last call leave the program through `ret` when they reach the
/// iteration cap (instead of the loop's own exit): in a mesh or compute
/// program those lanes never reach a later group barrier.
pub fn take_loop_aborts() -> u32 {
    LOOP_ABORTS.with(|c| c.replace(0))
}

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// `VICTORY_SHADER_LOOP_LIMIT` (decimal or `0x` hex, at least 1) overrides it
/// in both release and diagnostics builds. The value is part of the
/// translation, so shader and PSO caches key on it.
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        parse_loop_limit(std::env::var("VICTORY_SHADER_LOOP_LIMIT").ok().as_deref())
    })
}

/// Whether a pixel shader's helper lane takes its own value in `first_lane`
/// (`VICTORY_HELPER_OWN`, on by default unless `"0"`). Prevents helper lanes
/// along triangle edges from spinning to the loop limit in waterfall loops
/// when host wave ops exclude helper lanes.
///
/// Part of the translation: shader and PSO caches key on it.
pub fn helper_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_helper_own(std::env::var("VICTORY_HELPER_OWN").ok().as_deref()))
}

fn parse_helper_own(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// Which of a translated program's group barriers wait for the whole
/// group (`GroupMemoryBarrierWithGroupSync`); the others keep their memory
/// fence and lose the wait. A wait that some thread of the group never
/// reaches is undefined on the host, and NVIDIA's/Intel's wait is for every
/// thread: the group stands until Windows resets the card. (The console's
/// barrier is the wave's, whatever lanes are live, and a wave that ended
/// is not waited for.) `VICTORY_GROUP_SYNC`:
/// - unset or `2`: every barrier waits, as before.
/// - `1`: the title's `s_barrier` waits only in a block every lane runs,
///   in a program no lane can be cut out of at the iteration limit.
/// - `3`: as `2`, and compute shaders' barriers that not every thread is sure to reach
///   wait in shared memory as the console does ([`meet`]).
/// - `0`: no barrier waits, neither the title's nor the ones the
///   translation adds (wave64 programs in two host waves exchange through
///   them, so such programs compute wrong values). For one run that tells
///   whether a barrier is what stops the card: with it no run can stand in
///   a barrier.
///
/// Part of the translation: shader and PSO caches key on it.
pub fn group_sync() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_GROUP_SYNC").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        Some("3") => 3,
        _ => 2,
    })
}

/// Whether experimental WIDE lowering is limited to explicit compute SRV/UAV loads.
/// The runtime optimization mask excludes WIDE.
pub fn wide_cs_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_CS_ONLY").is_none_or(|v| v != "0"))
}

/// Whether post-`DEAD` safe 16B-aligned 4-dword `rawBufferLoad` coalescing is
/// enabled (`VICTORY_WIDE_SAFE`, default `1`; `0` disables for A/B).
pub fn safe_wide_loads_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_SAFE").is_none_or(|v| v != "0"))
}

/// Packs every translation-affecting discriminator into a stable 3-word key
/// for disk shader caches, pipeline libraries, and per-PSO `.pso` caches:
/// - `[0]`: `loop_limit` (`VICTORY_SHADER_LOOP_LIMIT`)
/// - `[1]`: `group_sync` (bits 0..8) | `helper_own` (bit 8) | `wide_cs_only` (bit 9 when WIDE) | `STRIDE_ABI_VERSION` (bits 16..32)
/// - `[2]`: `shader_opt` (`VICTORY_SHADER_OPT`)
pub fn pack_translation_discriminators(
    loop_limit: u32,
    group_sync: u8,
    helper_own: bool,
    stride_abi: u32,
    shader_opt: u32,
) -> [u32; 3] {
    pack_translation_discriminators_with_wide_mode(
        loop_limit,
        group_sync,
        helper_own,
        stride_abi,
        shader_opt,
        false,
    )
}

fn pack_translation_discriminators_with_wide_mode(
    loop_limit: u32,
    group_sync: u8,
    helper_own: bool,
    stride_abi: u32,
    shader_opt: u32,
    wide_cs_only_active: bool,
) -> [u32; 3] {
    let cs_wide_bit = u32::from(wide_cs_only_active && (shader_opt & bitcode::opt::WIDE != 0));
    [
        loop_limit,
        u32::from(group_sync)
            | (u32::from(helper_own) << 8)
            | (cs_wide_bit << 9)
            | (stride_abi << 16),
        shader_opt,
    ]
}

#[cfg(test)]
thread_local! {
    static TEST_BVH_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn with_bvh_enabled<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_BVH_ENABLED.with(|c| c.replace(Some(on)));
    struct Reset(Option<bool>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_BVH_ENABLED.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(prev);
    f()
}

/// Whether `image_bvh*_intersect_ray` emits title-memory BVH traversal
/// (`VICTORY_BVH_BUILDER=1`). Outside tests this defaults to `false`, lowering
/// BVH node tests to constant misses so shadow-mask passes still emit
/// unshadowed (`1.0`) outputs without faulting or looping on unbuilt TLAS memory.
pub fn bvh_enabled() -> bool {
    #[cfg(test)]
    {
        TEST_BVH_ENABLED.with(|c| c.get()).unwrap_or(true)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
    }
}

pub fn water_licm() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_WATER_LICM").as_deref() == Ok("1"))
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_PHASE1_FLAGS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

pub(crate) const P1_MULTI_WAVE_QUAD: u32 = 1 << 0;
pub(crate) const P1_SINGLE_WRITER: u32 = 1 << 1;
pub(crate) const P1_SHADER_LICM: u32 = 1 << 2;
pub(crate) const P1_WAVE_UNPIN: u32 = 1 << 3;
pub(crate) const P1_GUARD_SIMP: u32 = 1 << 4;
pub(crate) const P4B_COUNTED_LOOPS: u32 = 1 << 5;
pub(crate) const P4B_LANE_PAIRS: u32 = 1 << 6;
pub(crate) const P4B_WATER_PATCH: u32 = 1 << 7;
pub(crate) const P5A_MADE_SCALARS: u32 = 1 << 8;

fn phase1_flag(bit: u32, env_name: &str, cell: &std::sync::OnceLock<bool>) -> bool {
    #[cfg(test)]
    if let Some(mask) = TEST_PHASE1_FLAGS.get() {
        return mask & bit != 0;
    }
    let _ = bit;
    *cell.get_or_init(|| std::env::var(env_name).as_deref() == Ok("1"))
}

pub fn multi_wave_quad_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    phase1_flag(P1_MULTI_WAVE_QUAD, "VICTORY_MULTI_WAVE_QUAD", &ON)
}

pub fn single_writer_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    phase1_flag(P1_SINGLE_WRITER, "VICTORY_SINGLE_WRITER", &ON)
}

pub fn shader_licm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    phase1_flag(P1_SHADER_LICM, "VICTORY_SHADER_LICM", &ON)
}

pub fn wave_unpin_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    phase1_flag(P1_WAVE_UNPIN, "VICTORY_WAVE_UNPIN", &ON)
}

pub fn guard_simp_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    phase1_flag(P1_GUARD_SIMP, "VICTORY_GUARD_SIMP", &ON)
}

pub fn counted_loops_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    phase1_flag(P4B_COUNTED_LOOPS, "VICTORY_COUNTED_LOOPS", &ON)
}

pub fn lane_pairs_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    phase1_flag(P4B_LANE_PAIRS, "VICTORY_LANE_PAIRS", &ON)
}

pub fn water_patch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    phase1_flag(P4B_WATER_PATCH, "VICTORY_WATER_PATCH", &ON)
}

pub fn made_scalars_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    phase1_flag(P5A_MADE_SCALARS, "VICTORY_MADE_SCALARS", &ON)
}

/// Whether `container`'s DXBC digest is one of the two water light compute
/// shaders eligible for `VICTORY_WATER_LICM`.
pub fn is_water_licm_target(container: &[u8]) -> bool {
    Container::parse(container).is_ok_and(|c| {
        matches!(c.digest, water_light_writers::TILED | water_light_writers::LOCAL_LIGHTS)
    })
}

/// Whether `VICTORY_WATER_LICM` is active for `container`.
pub fn water_licm_active_for(container: &[u8]) -> bool {
    water_licm() && is_water_licm_target(container)
}

/// Mixes the `VICTORY_WATER_LICM` discriminator bit only when `licm_on` is true
/// and `container` matches one of the two target water compute digests.
pub fn translation_discriminators_with_water_licm(
    container: &[u8],
    mut base: [u32; 3],
    licm_on: bool,
) -> [u32; 3] {
    if licm_on && is_water_licm_target(container) {
        base[1] |= 1 << 7;
    }
    base
}

/// Exact 16-byte DXBC digests of the 6 `CS_ShadowRenderTiledCascades*` compute
/// shaders eligible for `VICTORY_LANE_PAIRS=1` (matching `cnf/by_hash/whole.rs`).
const LANE_PAIRS_TARGETS: [[u8; 16]; 6] = [
    [0xe3, 0x87, 0xb8, 0x4f, 0xdc, 0x0c, 0xf2, 0x23, 0x89, 0xa6, 0xf8, 0x91, 0x95, 0xb7, 0x21, 0x76], // f133e35efed2a48a AlphaCBPPPC
    [0x80, 0xfc, 0x24, 0xc8, 0x5c, 0x81, 0x3d, 0xec, 0x7e, 0xe6, 0x33, 0xd1, 0xce, 0x45, 0x12, 0x93], // 922e1d0ee1e19a85 AlphaCB
    [0x96, 0x14, 0x55, 0x50, 0xa0, 0xc6, 0x7e, 0x48, 0xd3, 0xe7, 0x5f, 0x0b, 0x06, 0x01, 0x1f, 0x7e], // 20b78ee12ecdb57d CBPPPC
    [0x5e, 0x9f, 0xce, 0xf8, 0x72, 0x0e, 0xce, 0xee, 0x9c, 0xcd, 0x9a, 0xa1, 0xee, 0x0b, 0x1a, 0x8a], // be6ce5d849d51127 CB
    [0x39, 0xd2, 0x98, 0x3b, 0x3f, 0x1a, 0x41, 0xe0, 0x93, 0x90, 0x7e, 0x21, 0x8a, 0x8d, 0x11, 0x77], // ce79e9eba7ae0348 PPPC
    [0x68, 0xbf, 0x77, 0x35, 0x1a, 0xdc, 0x9d, 0x64, 0xac, 0xb7, 0x45, 0xb2, 0x2d, 0x0b, 0xe9, 0xd3], // fa0bd10a35bfef3c MiscAlphaPPPC
];

fn is_lane_pairs_target(digest: &[u8; 16]) -> bool {
    LANE_PAIRS_TARGETS.contains(digest)
}

/// Returns per-container `d[2]` discriminator bits (`13..=16`) for Phase 4B/5A
/// passes that can alter `container`, keeping unrelated cached pipelines warm.
pub fn phase4b_container_bits(container: &[u8]) -> u32 {
    let counted = counted_loops_on();
    let pairs = lane_pairs_on();
    let water = water_patch_on();
    let made = made_scalars_on();
    if !(counted || pairs || water || made) {
        return 0;
    }
    let Ok(c) = Container::parse(container) else {
        return 0;
    };
    let mut bits = 0u32;
    if pairs && is_lane_pairs_target(&c.digest) {
        bits |= 1 << 14;
    }
    if !(counted || water || made) {
        return bits;
    }
    let Some(dxil) = c.part(FourCC::DXIL) else {
        return bits;
    };
    let Ok(programs) = crate::native_programs(dxil.data) else {
        return bits;
    };
    let Some(native) = programs.into_iter().find(|p| {
        matches!(
            p.stage,
            HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
        )
    }) else {
        return bits;
    };
    if counted
        && native.code.chunks_exact(4).any(|ch| {
            let w = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            let op = w >> 16;
            (op == 0xBF84 || op == 0xBF85) && (w as i16) < 0
        })
    {
        bits |= 1 << 13;
    }
    if water && water_patch::matches(&native, lower::host_max_wave() == 32) {
        bits |= 1 << 15;
    }
    if made && native.stage == HwStage::Cs && native.wave64 {
        bits |= 1 << 16;
    }
    bits
}

/// Mixes all per-container discriminator bits (`VICTORY_WATER_LICM` and Phase 4B
/// passes) into `base` without invalidating unrelated cached pipelines.
pub fn translation_discriminators_for_container(
    container: &[u8],
    base: [u32; 3],
    licm_on: bool,
) -> [u32; 3] {
    let mut d = translation_discriminators_with_water_licm(container, base, licm_on);
    d[2] |= phase4b_container_bits(container);
    d
}

/// Active runtime translation discriminators for shader & PSO cache keys.
pub fn translation_discriminators() -> [u32; 3] {
    let mut d = pack_translation_discriminators_with_wide_mode(
        loop_limit(),
        group_sync(),
        helper_own(),
        stride_abi_version(),
        shader_opt(),
        wide_cs_only(),
    );
    d[1] |= (u32::from(!bvh_enabled()) << 10)
        | (u32::from(safe_wide_loads_on()) << 11)
        | (u32::from(lower::wave_agnostic_group_on()) << 12)
        | (u32::from(water_tile_append::on()) << 13)
        | (u32::from(water_light_writers::on()) << 14)
        | (u32::from(water_tile_append::local_plain()) << 15);
    d[2] |= (u32::from(multi_wave_quad_on()) << 8)
        | (u32::from(single_writer_on()) << 9)
        | (u32::from(shader_licm_on()) << 10)
        | (u32::from(wave_unpin_on()) << 11)
        | (u32::from(guard_simp_on()) << 12);
    d
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `VICTORY_SHADER_OPT`:
/// - unset: default passes (`63`).
/// - `0`: none (the module as the lowering made it).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///
/// Bit 64 (`WIDE`) is ignored because it corrupts textures on Arc A580.
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    #[cfg(test)]
    if let Some(passes) = TEST_SHADER_OPT.get() {
        return passes;
    }
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(std::env::var("VICTORY_SHADER_OPT").ok().as_deref()))
}

#[cfg(test)]
thread_local! {
    /// A test's `VICTORY_SHADER_OPT` override, for its thread only.
    pub(super) static TEST_SHADER_OPT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_SHADER_OPT`'s value; [`bitcode::opt::DEFAULT`] (`63`) when it is
/// unset or unreadable, or `n & bitcode::opt::DEFAULT` when parsed. Pure, for testing.
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(bitcode::opt::DEFAULT, |n| n & bitcode::opt::DEFAULT)
}

/// `VICTORY_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0. Pure, for testing.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// `VICTORY_PIXEL_LOOP_BUDGET`'s value; falls back to `2 * loop_limit` when
/// `VICTORY_SHADER_LOOP_LIMIT` was explicitly overridden, else
/// [`DEFAULT_PIXEL_LOOP_BUDGET`]. Pure, for testing.
fn parse_pixel_loop_budget(value: Option<&str>, active_loop_limit: u32) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ if active_loop_limit != lower::LOOP_LIMIT => {
            active_loop_limit.saturating_mul(2).max(active_loop_limit)
        }
        _ => DEFAULT_PIXEL_LOOP_BUDGET,
    }
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
}

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

thread_local! {
    /// Per-shader override enabling exact `WAVE64-WIDE` branch widening
    /// without widening unrelated shaders globally.
    static FORCE_WAVE_WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with exact `WAVE64-WIDE` branch widening forced on (`on = true`)
/// for the current shader translation on this thread.
pub fn with_wave_wide<R>(on: bool, f: impl FnOnce() -> R) -> R {
    FORCE_WAVE_WIDE.with(|cell| {
        let prev = cell.replace(on);
        struct Reset<'a>(&'a std::cell::Cell<bool>, bool);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _reset = Reset(cell, prev);
        f()
    })
}

fn parse_wave_wide_limit(val: Option<&str>) -> Option<usize> {
    let v = val?.trim();
    if v == "1" {
        Some(usize::MAX)
    } else if let Some(n) = v.strip_prefix("max:") {
        n.trim().parse::<usize>().ok().filter(|&n| n > 0)
    } else {
        None
    }
}

fn wave_wide_limit() -> Option<usize> {
    if FORCE_WAVE_WIDE.with(|c| c.get()) {
        return Some(usize::MAX);
    }
    static LIMIT: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| parse_wave_wide_limit(std::env::var("VICTORY_WAVE_WIDE").ok().as_deref()))
}

/// Applies targeted wave32-host ISA patches (`F1` water tile append, `F2` water tiled
/// light writers) to a decoded console `NativeProgram` before IR building. Shared by
/// runtime [`translate`] and offline `victory translate`.
pub fn patch_native(digest: &[u8; 16], native: &mut NativeProgram) -> Result<(), ShaderError> {
    let wave32 = lower::host_max_wave() == 32;
    if water_patch_on() {
        water_patch::rewrite(native, wave32);
    }
    if !wave32 {
        return Ok(());
    }
    if *digest == water_tile_append::CONTAINER_ID {
        if water_tile_append::on() {
            water_tile_append::rewrite(native)?;
        }
        if water_tile_append::local_plain() {
            water_tile_append::local_to_plain(native)?;
        }
    }
    if water_light_writers::on() {
        water_light_writers::rewrite(digest, native);
    }
    Ok(())
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let mut native = crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })?;
    patch_native(&c.digest, &mut native)?;
    let p = crate::spill::build(&native)?;
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, &native)?;
    let st = st?;
    emit(&c, &native, &p, &st, &io, &res)
}

/// How a console wave64 compute program is taken on a host of 32-lane waves
/// before the general forms ([`emit`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaveRule {
    /// The program as it is, no skip left out, with the branches around its
    /// cross-lane code taken by the whole console wave ([`widen`]). For a
    /// program whose wave is its unit of work (a tile): each half on its own
    /// gives half-tile results. (The rule is larp's `WaveWide`.)
    Wide,
    /// The program as it is, no skip left out, each host wave on its own
    /// ([`lower::with_local_waves`]). For programs of independent pixels that
    /// only ask the wave whether to take more samples: a half asks for
    /// itself. The exact form leaves every skip out, so every pixel walks
    /// every path: ~200 ms a frame for the sun's cascades on a Meteor Lake
    /// iGPU.
    Local,
}

/// Programs by the first 8 bytes of their container's BLAKE3 (the hash the
/// layer's log names them by).
const WAVE_RULES: &[(u64, WaveRule)] = &[
    (0x0a5ecfee6b79e13b, WaveRule::Wide),  // the hair's shadow masks
    (0x191ecaed66eea3b1, WaveRule::Local), // the sun's cascades, per tile
    (0xab5455fc6abb804f, WaveRule::Local), // the same, alpha
    (0xd7db57731ada919b, WaveRule::Local), // the same, alpha, finer filter
    (0x240cb516c1af0bc3, WaveRule::Local), // the same for hair
    (0x1d44a723bdebbf27, WaveRule::Local),
    (0xb4b0427232707598, WaveRule::Local),
    (0xabd7a22106898c66, WaveRule::Local),
    (0xbe6ce5d849d51127, WaveRule::Local), // checkerboard: all tiles without hair
    (0x20b78ee12ecdb57d, WaveRule::Local),
    (0x922e1d0ee1e19a85, WaveRule::Local),
    (0xf133e35efed2a48a, WaveRule::Local),
    (0xce79e9eba7ae0348, WaveRule::Local), // full resolution, finer filter
];

/// The rule for the program in `c`. `VICTORY_WAVE_RULES=0`: none; `all`: the
/// [`WaveRule::Wide`] ones too, off otherwise: Intel's compiler took 111 s
/// over the hair masks' wide form (12 s over the general one), and a title
/// that waits 30 s for a pipeline ends itself.
fn wave_rule(c: &Container) -> Option<WaveRule> {
    static SET: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    let (on, wide) = *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_WAVE_RULES").unwrap_or_default();
        (set.trim() != "0", set.trim() == "all")
    });
    if !on {
        return None;
    }
    let h = blake3::hash(c.raw);
    let h = u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"));
    WAVE_RULES.iter().find(|r| r.0 == h).map(|r| r.1).filter(|&r| wide || r != WaveRule::Wide)
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let (shader, wave) = emit_inner(c, native, p, st, io, res)?;
    if let Some(t) = wave {
        lower::record_wave_telemetry(t);
    }
    Ok(shader)
}

fn emit_inner(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<lower::WaveTelemetry>), ShaderError> {
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    let original = emit_program(c, native, p, st, io, res);
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => wave.and_then(|t| t.wave_size) == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    if stuck && native.stage == HwStage::Cs && native.wave64 && lower::host_max_wave() == 32 {
        let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
        let report = |what: &str, r: &Result<(HostShader, Option<lower::WaveTelemetry>), ShaderError>| {
            if why {
                match r {
                    Ok((_, wave)) => eprintln!("WAVE64-RETRY {what}: wave {:?}", wave.and_then(|t| t.wave_size)),
                    Err(e) => eprintln!("WAVE64-RETRY {what}: {e}"),
                }
            }
        };
        let done = |r: &Result<(HostShader, Option<lower::WaveTelemetry>), ShaderError>| {
            matches!(r, Ok((_, wave)) if wave.and_then(|t| t.wave_size) != Some(64))
        };
        if lane_pairs_on() && is_lane_pairs_target(&c.digest) {
            let paired = lane_pairs(c, native, p);
            report("lane pairs", &paired);
            if done(&paired) {
                return paired;
            }
        }
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs.
        let local_on = std::env::var_os("VICTORY_WAVE_LOCAL").is_none_or(|v| v != "0");
        // Where the wave operations are the allocation idiom
        // ([`lower::wave_local`]) that is exact. Other programs are taken
        // the same way last of all, each half-wave giving its own results
        // (approximate: a tile-wide result becomes two half-tile ones);
        // `VICTORY_WAVE_LOCAL=idiom` refuses those instead.
        let strict = std::env::var_os("VICTORY_WAVE_LOCAL").is_some_and(|v| v == "idiom");
        let idiom = |p: &ir::Program, st: &structure::Structured| match lower::wave_local(p, st) {
            Ok(()) => true,
            Err((offset, what)) => {
                if why {
                    eprintln!("WAVE64-RETRY local waves: not the allocation idiom at {offset:#x}: {what}");
                }
                false
            }
        };
        // A program [`wave_rule`] names: its own form before the general ones.
        let ruled = match wave_rule(c) {
            Some(WaveRule::Wide) => Some(widen(c, native, p, why, usize::MAX)),
            Some(WaveRule::Local) => Some(lower::with_local_waves(|| emit_program(c, native, p, st, io, res))),
            None => None,
        };
        if let Some(r) = ruled {
            report("by rule", &r);
            if done(&r) {
                return r;
            }
        }
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        let form = |p: Option<ir::Program>| {
            p.and_then(|p| {
                let st = structure::structure(&p).ok()?;
                let io = io::raise(&p, native).ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        let forms = [
            ("without early-outs", form(ir::without_early_outs(p))),
            ("without skips", form(ir::without_skips(p, false))),
        ];
        for (name, f) in &forms {
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                report(name, &again);
                if done(&again) {
                    return again;
                }
            }
        }
        // Off unless asked for (`VICTORY_WAVE_WIDE=1`, `max:<N>`, or targeted
        // per-shader hash list via `with_wave_wide`), for a console wave run as
        // two host waves: this form puts group barriers inside branches and
        // loops, and runs 121-124 lost the card in a submission of two programs
        // that had just moved to it (`ptfx_CS_lightAtlas_Sprite` and `_Trail`).
        // The 32-lane programs' form below, which has no barrier, stays on.
        let wide_limit = wave_wide_limit();
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        let mut deep_heavy: Option<(HostShader, Option<lower::WaveTelemetry>)> = None;
        for exact in [true, false] {
            if !exact {
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                // (`VICTORY_WAVE_DEEP_SKIPS=0` and `VICTORY_WAVE_WIDE=0` turn the two off.)
                let deep_on = std::env::var_os("VICTORY_WAVE_DEEP_SKIPS").is_none_or(|v| v != "0");
                let deep = if deep_on { form(ir::without_skips(p, true)) } else { None };
                if let Some((p, st, io, res)) = &deep {
                    // Never let `VICTORY_MADE_SCALARS` unlock `without_skips(true)` for a shader
                    // that otherwise falls through to barrier-free `local waves (wave=None)`.
                    let base = lower::without_made(|| emit_program(c, native, p, st, io, res));
                    let again = if made_scalars_on() && done(&base) {
                        let opt = emit_program(c, native, p, st, io, res);
                        if done(&opt) { opt } else { base }
                    } else {
                        base
                    };
                    report("without skips, scalars followed", &again);
                    if let Ok((shader, wave)) = again
                        && wave.and_then(|t| t.wave_size) != Some(64)
                    {
                        // Huge deep-flattened DXIL (>180 KB) with cross-half barriers
                        // hangs Intel IGC for >240s; prefer barrier-free local waves
                        // when allowed and keep this exact form as fallback.
                        if !strict && local_on && !exact_only && shader.dxil.len() > 180_000 {
                            deep_heavy = Some((shader, wave));
                        } else {
                            return Ok((shader, wave));
                        }
                    }
                }
                // Still stopped where not every lane runs: the per-lane branches around
                // those places taken as the console takes them, by the whole wave at once
                // ([`widen`]), at two group barriers per such branch.
                if deep_heavy.is_none()
                    && let Some(max_wide) = wide_limit
                {
                    let bases = [
                        deep.as_ref().map(|f| &f.0),
                        forms[1].1.as_ref().map(|f| &f.0),
                        forms[0].1.as_ref().map(|f| &f.0),
                        Some(p),
                    ];
                    if let Some(base) = bases.into_iter().flatten().next() {
                        let again = widen(c, native, base, why, max_wide);
                        report("wave-wide branches", &again);
                        if done(&again) {
                            return again;
                        }
                    }
                }
                if strict {
                    break;
                }
            }
            if !local_on || exact_only {
                continue;
            }
            for (name, f) in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                    report(&format!("local waves ({}), {name}", if exact { "idiom" } else { "APPROXIMATE" }), &local);
                    if done(&local) {
                        return local;
                    }
                }
            }
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                report(if exact { "local waves (idiom)" } else { "local waves (APPROXIMATE)" }, &local);
                if done(&local) {
                    return local;
                }
            }
        }
        if local_on && !exact_only {
            // Last: every mask and lane read per host wave.
            if !strict {
                for (name, f) in &forms {
                    if let Some((p, st, io, res)) = f {
                        let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                        report(&format!("local waves (APPROXIMATE, any mask), {name}"), &local);
                        if done(&local) {
                            return local;
                        }
                    }
                }
                let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                report("local waves (APPROXIMATE, any mask)", &local);
                if done(&local) {
                    return local;
                }
            }
        }
        if let Some(deep) = deep_heavy {
            return Ok(deep);
        }
    }
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs): right once the wave takes that skip together ([`widen`]; the
    // lowering has named the skipped blocks).
    let original = match original {
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs
                && what == lower::LANE_MASK
                && std::env::var_os("VICTORY_WAVE_WIDE").is_none_or(|v| v != "0") =>
        {
            let again = widen(c, native, p, std::env::var_os("VICTORY_WAVE_WHY").is_some(), usize::MAX);
            match again {
                Ok(_) => again,
                Err(_) => emit_program(c, native, p, st, io, res),
            }
        }
        other => other,
    };
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return original;
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return original;
    }
    let p = ir::thread_edges(p, &edges)?;
    let st = structure::structure(&p)?;
    let io = io::raise(&p, native)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    emit_program(c, native, &p, &st, &io, &res)
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    why: bool,
    max_wide: usize,
) -> Result<(HostShader, Option<lower::WaveTelemetry>), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && lower::host_max_wave() == 32) => {}
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() <= 64 => {}
        crate::native::StageIo::Cs(cs) => {
            if why {
                eprintln!("WAVE64-WIDE not tried: thread groups of {:?}", cs.threads);
            }
            return Err(NOT);
        }
        _ => return Err(NOT),
    }
    let mut wide = std::collections::HashSet::new();
    loop {
        let st = structure::structure_wide(p, &wide)?;
        let io = io::raise(p, native)?;
        let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
        lower::take_needs();
        let r = emit_program(c, native, p, &st, &io, &res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK && !needs.is_empty())
            || matches!(&r, Ok((_, wave)) if wave.and_then(|t| t.wave_size) == Some(64)) && !needs.is_empty();
        if !stuck {
            if why {
                eprintln!("WAVE64-WIDE {} branches taken wave-wide", wide.len());
            }
            return r;
        }
        let more: Vec<usize> = lower::branches_around(&st, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() || wide.len() + more.len() > max_wide {
            if why {
                eprintln!(
                    "WAVE64-WIDE stopped with {} branches wave-wide (limit {max_wide}): a branch around it cannot be",
                    wide.len()
                );
            }
            return r;
        }
        wide.extend(more);
    }
}

/// Exact wave64-on-wave32 compute lowering via lane pairs (2 console lanes per host thread).
fn lane_pairs(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
) -> Result<(HostShader, Option<lower::WaveTelemetry>), ShaderError> {
    const REJECT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "lane pairs: not an LDS-free barrier-free wave64 compute program",
    };
    let crate::native::StageIo::Cs(cs) = native.io else {
        return Err(REJECT);
    };
    let group: u32 = cs.threads.iter().product();
    if group == 0 || !group.is_multiple_of(64) || cs.lds_bytes() > 0 {
        return Err(REJECT);
    }
    let has_lds_or_barrier = p.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            i.name() == "s_barrier"
                || (matches!(i.fields, crate::gfx10::Fields::Ds { .. })
                    && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute")))
        })
    });
    if has_lds_or_barrier {
        return Err(REJECT);
    }
    let per_lane = structure::structure(p)?;
    let wide: std::collections::HashSet<usize> = (0..p.blocks.len())
        .filter(|&b| per_lane.wave_any.get(b).copied().flatten().is_some())
        .collect();
    let st = structure::structure_wide(p, &wide)?;
    let io = io::raise(p, native)?;
    let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
    lower::take_needs();
    let r = lower::with_lane_pairs(|| emit_program(c, native, p, &st, &io, &res));
    lower::take_needs();
    r
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<lower::WaveTelemetry>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    if pixel && !lower::host_barycentrics() {
        inputs.retain(|e| e.kind != 28);
    }
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as DXC declares it by default; pixel inputs that are
    // read get the mode their barycentrics say.
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            e.interp = 5;
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let licm = matches!(c.digest, water_light_writers::TILED | water_light_writers::LOCAL_LIGHTS)
        && native.stage == HwStage::Cs && water_licm();
    let l = lower::lower_with_water_licm(&lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
    }, licm)?;
    let wave = l.wave_telemetry;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
    };
    Ok((shader, wave))
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::bitcode::Attr;
    use super::lower::LOOP_LIMIT;
    use super::parse_loop_limit;

    #[test]
    fn the_clean_up_switch_parses_and_excludes_wide() {
        let def = super::bitcode::opt::DEFAULT;
        let all = super::bitcode::opt::ALL;
        assert_eq!(def, 63);
        assert_eq!(all, 127);
        assert_eq!(parse_shader_opt(None), def);
        assert_eq!(parse_shader_opt(Some("0")), 0);
        assert_eq!(parse_shader_opt(Some(" 1 ")), 1);
        assert_eq!(parse_shader_opt(Some("0x1")), 1);
        assert_eq!(parse_shader_opt(Some("64")), 0);
        assert_eq!(parse_shader_opt(Some("65")), 1);
        assert_eq!(parse_shader_opt(Some("127")), def);
        assert_eq!(parse_shader_opt(Some("0x7f")), def);
        assert_eq!(parse_shader_opt(Some("0xffffffff")), def);
        assert_eq!(parse_shader_opt(Some("on")), def);
        assert_eq!(
            pack_translation_discriminators_with_wide_mode(1 << 20, 2, true, 2, def, true),
            pack_translation_discriminators(1 << 20, 2, true, 2, def),
            "DEFAULT (63) cache key must remain unchanged regardless of wide_cs_only"
        );
        assert_ne!(
            pack_translation_discriminators_with_wide_mode(1 << 20, 2, true, 2, all, true),
            pack_translation_discriminators(1 << 20, 2, true, 2, all),
            "OPT=127 with wide_cs_only=true must use a distinct cache key from legacy all-stage 127"
        );
    }

    #[test]
    fn the_loop_limit_switch_parses_or_falls_back() {
        assert_eq!(parse_loop_limit(None), LOOP_LIMIT);
        assert_eq!(parse_loop_limit(Some("4096")), 4096);
        assert_eq!(parse_loop_limit(Some(" 0x1000 ")), 4096);
        assert_eq!(parse_loop_limit(Some("1")), 1);
        for bad in ["", "0", "-5", "lots", "0x", "4294967296"] {
            assert_eq!(parse_loop_limit(Some(bad)), LOOP_LIMIT, "{bad:?}");
        }
    }

    #[test]
    fn water_licm_discriminator_scopes_strictly_to_two_target_digests() {
        let fake_dxbc = |digest: [u8; 16]| {
            let mut out = vec![0u8; 32];
            out[0..4].copy_from_slice(b"DXBC");
            out[4..20].copy_from_slice(&digest);
            out[24..28].copy_from_slice(&32u32.to_le_bytes());
            out
        };
        let base = translation_discriminators();
        let normal = fake_dxbc([0x11; 16]);
        let tiled = fake_dxbc(water_light_writers::TILED);
        let local = fake_dxbc(water_light_writers::LOCAL_LIGHTS);
        assert!(!is_water_licm_target(&normal));
        assert!(is_water_licm_target(&tiled));
        assert!(is_water_licm_target(&local));
        assert_eq!(translation_discriminators_with_water_licm(&normal, base, false), base);
        assert_eq!(translation_discriminators_with_water_licm(&normal, base, true), base);
        assert_eq!(translation_discriminators_with_water_licm(&tiled, base, false), base);
        assert_ne!(translation_discriminators_with_water_licm(&tiled, base, true), base);
        assert_ne!(translation_discriminators_with_water_licm(&local, base, true), base);
    }
    use super::container::SigElement;
    use super::shader::Shader;
    use super::*;
    use crate::native::{ComputeIo, StageIo};

    /// A pixel shader writing SV_StencilRef (channel y of `exp mrtz`).
    /// DXC sets ShaderFlags.StencilRef (bit 11) for a pixel shader whose
    /// output signature has SV_StencilRef, and the feature bit
    /// D3D_SHADER_FEATURE_STENCIL_REF (0x200) in SFI0; the validator checks
    /// both against the module.
    #[test]
    fn a_stencil_export_declares_the_stencil_ref_feature() {
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_0285,    // v_mov_b32 v1, 5
            0xF800_1883,
            0x0000_0100, // exp mrtz v0, v1, off, off done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let el = |name: &str, kind, comp| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let osg1 =
            container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
        // dxil.dll, where there is one, checks the flags against the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        let host = Container::parse(&out.dxil).unwrap();
        let sfi0 = host.part(FourCC::SFI0).unwrap().data;
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x200, 0, "SFI0 {features:#x}: no StencilRef");
    }

    /// A wave64 compute program that writes only EXEC's high dword
    /// (`s_mov_b32 exec_hi, 0`) before a vector instruction. The new mask was
    /// opaque and keyed by the unchanged low dword, so building its lane bit
    /// needed the mask's own value: lowering recursed until the stack
    /// overflowed, which takes the whole process down (found by
    /// random-input testing). Now that low dword, seen with two high
    /// dwords, has no mask, and the instruction fails like any other that
    /// cannot be expressed: its result is missing, and only a side effect
    /// that uses it would stop the translation.
    #[test]
    fn an_exec_high_write_does_not_overflow_the_stack() {
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, v0; s_endpgm
        let words = [0xBEFF_0380u32, 0x7E02_0300, 0xBF81_0000];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        if let Err(e) = emit(&c, &native, &p, &st, &io, &res) {
            assert!(e.to_string().contains("its own value"), "{e}");
        }
    }

    /// A wave64 compute program: `body`, then a store of v1 to a UAV.
    fn stores_v1(body: &[u32]) -> Result<(), ShaderError> {
        use crate::native::RootParam;
        use crate::{ResourceType, RootType, UsedResource};
        // s_mov_b32 s1, 0; s_load_dwordx4 s[8:11], s[0:1], 0
        let mut words = vec![0xBE81_0380, 0xF408_0200, 0xFA00_0000];
        words.extend_from_slice(body);
        // v_lshlrev_b32 v3, 2, v0; buffer_store_dword v1, v3, s[8:11], 0 offen;
        // s_endpgm
        words.extend_from_slice(&[0x3406_0082, 0xE070_1000, 0x8002_0103, 0xBF81_0000]);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        emit(&c, &native, &p, &st, &io, &res).map(|_| ())
    }

    /// The high dword of a wave64 mask rewritten alone (`s_mov_b32 vcc_hi`
    /// or `exec_hi`): lanes 32-63 took the mask the low dword was first
    /// written with (the compare's, EXEC's on entry). Now the store refuses;
    /// without the write it translates.
    #[test]
    fn a_mask_whose_high_dword_is_rewritten_is_refused() {
        // v_cmp_eq_u32 vcc, 0, v0; v_mov_b32 v2, 11; v_cndmask_b32 v1, 0, v2, vcc
        let select = [0x7D84_0080, 0x7E04_028B, 0x0202_0480];
        // The same with v_add_co_ci_u32 v1, vcc, 0, v2, vcc.
        let carry = [0x7D84_0080, 0x7E04_028B, 0x5002_0480];
        // v_mov_b32 v1, 7
        let mov = [0x7E02_0287];
        for body in [&select[..], &carry, &mov] {
            stores_v1(body).unwrap();
        }
        // s_mov_b32 vcc_hi, 0 after the compare.
        let select_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x0202_0480];
        let carry_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x5002_0480];
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, 7, then the same after
        // s_mov_b64 s[2:3], exec.
        let exec_hi = [0xBEFF_0380, 0x7E02_0287];
        let exec_hi_saved = [0xBE82_047E, 0xBEFF_0380, 0x7E02_0287];
        for body in [&select_hi[..], &carry_hi, &exec_hi, &exec_hi_saved] {
            assert!(stores_v1(body).is_err(), "{body:x?}");
        }
    }

    /// `ds_bpermute_b32` stores nothing: each lane reads the lane its address
    /// names. It stopped as "LDS the program does not allocate" (sticky lips)
    /// or "an LDS operation" (the checkerboard shadow masks).
    #[test]
    fn a_backward_permute_reads_the_lane_its_address_names() {
        // v_mov_b32 v2, 11; ds_bpermute_b32 v1, v0, v2
        stores_v1(&[0x7E04_028B, 0xDACC_0000, 0x0100_0200]).unwrap();
    }

    /// A carry-in reading a join of compares after a divergent branch. A
    /// lane that skipped the inner compare has VCC clear there (VOPC clears
    /// inactive lanes), not the first compare's bit, so the join is no
    /// per-lane phi: lowering refuses it.
    #[test]
    fn a_carry_in_from_a_divergent_join_is_refused() {
        let body = [
            0x7E04_028B, // v_mov_b32 v2, 11
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE82_376A, // s_andn1_saveexec_b64 s[2:3], vcc
            0xBF88_0001, // s_cbranch_execz 1
            0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
            0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
            0x5002_0480, // v_add_co_ci_u32 v1, vcc, 0, v2, vcc
        ];
        let e = stores_v1(&body).unwrap_err().to_string();
        assert!(e.contains("a carry-in from an untracked mask"), "{e}");
    }

    /// A pixel shader writing a constant colour.
    #[cfg(windows)]
    fn constant_color() -> Vec<u8> {
        let mut s = Shader::new(true);
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        let b = s.entry;
        for (c, v) in [1.0f32, 0.5, 0.25, 1.0].into_iter().enumerate() {
            let args = [
                s.m.i32(0),
                s.m.i32(0),
                s.m.i8(c as u8),
                s.m.f32(v.to_bits()),
            ];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, super::bitcode::Term::Ret);
        s.finish()
    }

    #[test]
    #[cfg(windows)]
    fn stub_pipeline_is_created() {
        let Ok(host) = super::host::Host::new(false) else {
            eprintln!("no SM 6.6 device; skipped");
            return;
        };
        let ps = super::HostShader {
            stage: crate::HwStage::Ps,
            dxil: constant_color(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
        };
        let file = |var: &str, stage| {
            std::env::var(var).ok().map(|p| super::HostShader {
                stage,
                dxil: std::fs::read(p).unwrap(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
            })
        };
        let ps = file("VICTORY_REF_PS", crate::HwStage::Ps).unwrap_or(ps);
        let vs = file("VICTORY_REF_VS", crate::HwStage::Vs)
            .unwrap_or_else(|| super::host::stub_vs(&ps).unwrap());
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut vs.dxil.clone()).unwrap();
        }
        host.pipeline(&vs, &ps).unwrap();
        // The runtime checks the container hash: no hash or a wrong one is
        // refused. (Recent runtimes also take sixteen 0x01 bytes, a bypass
        // value; ours works with older ones too.)
        let mut wrong = ps.dxil[4..20].to_vec();
        wrong[0] ^= 1;
        for digest in [&[0u8; 16][..], &wrong] {
            let mut other = ps.clone();
            other.dxil[4..20].copy_from_slice(digest);
            assert!(
                host.pipeline(&vs, &other).is_err(),
                "digest {digest:02x?} accepted"
            );
        }
    }

    #[test]
    #[cfg(windows)]
    fn constant_color_validates() {
        let mut c = constant_color();
        let path = super::validator::Validator::default_path();
        let Ok(mut v) = super::validator::Validator::load(path.as_deref()) else {
            eprintln!("no dxil.dll; skipped");
            return;
        };
        let ours = c[4..20].to_vec();
        v.validate(&mut c).unwrap();
        assert_eq!(c[4..20], ours[..], "our hash differs from the validator's");
    }

    /// A pixel shader interpolating at sample positions (PERSP_SAMPLE
    /// barycentrics, `SPI_PS_INPUT_ADDR` bit 0) runs at sample frequency:
    /// DXC's PSV0 says so in PSInfo.SampleFrequency (runtime info byte 1)
    /// whenever an input is interpolated per sample.
    #[test]
    fn sample_interpolated_inputs_set_psv_sample_frequency() {
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let psv_of = |input_addr: u32| {
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: false,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half: false,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res =
                crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
            // dxil.dll, where there is one, checks PSV0 against the module.
            #[cfg(windows)]
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut out.dxil.clone()).unwrap();
            }
            let host = super::Container::parse(&out.dxil).unwrap();
            host.part(super::FourCC::PSV0).unwrap().data.to_vec()
        };
        // Runtime info starts after its size; PSInfo is {DepthOutput, SampleFrequency}.
        let center = psv_of(1 << 1);
        assert_eq!(center[4 + 1], 0, "center interpolation is per pixel");
        let sample = psv_of(1 << 0);
        assert_eq!(sample[4 + 1], 1, "PSInfo.SampleFrequency");
    }

    /// The LLVM text `dxc -dumpbin` prints for a DXIL container, when dxc
    /// is installed.
    #[cfg(windows)]
    fn dump_dxil(container: &[u8]) -> Option<String> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => std::path::PathBuf::from(p),
            None => super::validator::Validator::default_path()?.with_file_name("dxc.exe"),
        };
        if !dxc.exists() {
            return None;
        }
        let file = std::env::temp_dir().join(format!("victory-interp-{}.dxil", std::process::id()));
        std::fs::write(&file, container).ok()?;
        let out = std::process::Command::new(dxc)
            .arg("-dumpbin")
            .arg(&file)
            .output()
            .ok()?;
        let _ = std::fs::remove_file(&file);
        assert!(
            out.status.success(),
            "dxc -dumpbin failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    #[cfg(windows)]
    #[test]
    fn interpolated_f16_writes_the_op_sel_half_with_modifiers() {
        // p1_f32 v2, v0, attr0.x; then a p2_f16 completing it into v2.
        let p2 = |dst_high: bool, omod: u32, clamp: bool| {
            let vgpr = |n: u32| 256 + n;
            let mut w0 = 0x35u32 << 26 | 0x35au32 << 16 | 2;
            if dst_high {
                w0 |= 1 << 14; // op_sel[3]: the high destination half.
            }
            if clamp {
                w0 |= 1 << 15;
            }
            let w1 = vgpr(1) << 9 | vgpr(2) << 18;
            [w0, w1 | omod << 27]
        };
        let dump = |dst_high: bool, omod: u32, clamp: bool| {
            let [w0, w1] = p2(dst_high, omod, clamp);
            let words = [
                0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
                w0,
                w1, // v_interp_p2_f16 v2, attr0, v1, v0
                0xF800_180F,
                0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
                0xBF81_0000,
            ];
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: true,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr: 2,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage, half| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0, true)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15, false)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            super::emit(&c, &native, &p, &st, &io, &res).unwrap().dxil
        };
        let (Some(low), Some(high)) = (
            dump_dxil(&dump(false, 0, false)),
            dump_dxil(&dump(true, 1, true)),
        ) else {
            eprintln!("no dxc.exe; DXIL check skipped");
            return;
        };
        // The low-half write stays in the low half (this tree reads the
        // destination's old value as zero here, so no -65536 mask shows).
        assert!(!low.contains("shl i32"), "a low write is not shifted");
        // The high-half write shifts the result up by 16.
        assert!(high.contains("shl i32"), "op_sel[3] writes the high half");
        // omod mul:2 and clamp (dx.op.unary.f32, opcode 7) are applied.
        assert!(high.contains("2.000000e+00"), "omod multiplies by two");
        assert!(
            high.contains("dx.op.unary.f32(i32 7"),
            "clamp saturates the result"
        );
        assert!(!low.contains("dx.op.unary.f32(i32 7"));
    }

    #[test]
    fn reading_a_packed_input_padding_half_yields_zero() {
        // v_interp_p1ll_f16 v4, v0, attr0.y high
        // v_interp_p2_f16 v4, v1, attr0.y, v4 high
        // exp mrt0, v4, v4, v4, v4 done compr vm
        // s_endpgm
        let words = [
            0xD742_0004u32,
            0x0002_0140,
            0xD75A_0004,
            0x0412_0340,
            0xF800_180F,
            0x0404_0404,
            0xBF81_0000,
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 5,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b0011,
                    attr: 0,
                    flat: false,
                    fp16: true,
                    pack2: true,
                    row2: 0,
                }],
                input_addr: 2,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let tex = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 3,
            usage: 0b0111,
            half: true,
        };
        let mrt = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[tex], true);
        let osg1 = super::container::signature(&[mrt], false);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
    }

    /// A pixel shader reading channel z of an input whose element starts at
    /// w. Looking the channel up subtracted the element's first channel
    /// before checking the channel lies in it, so in a build with overflow
    /// checks (tests, debug) any read below an element that starts at z or
    /// w panicked, whichever row it was in (found by random-input testing).
    #[test]
    fn reading_a_channel_below_an_input_element_does_not_underflow() {
        // v_interp_mov_f32 v3, p0, attr0.z; s_endpgm
        let words = [0xC80E_0202u32, 0xBF81_0000];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b1000,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let w_only = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 3,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[w_only], true);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        // Translated or refused with a reason; it must not panic.
        let _ = super::emit(&c, &native, &p, &st, &io, &res);
    }

    #[test]
    fn valu_div_f32_sequence_executes_on_gpu() {
        let words: &[u32] = &[
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0x340E_0083, // v_lshlrev_b32 v7, 3, v0
            0xE034_1000,
            0x8002_0107, // buffer_load_dwordx2 v[1:2], v7, s[8:11], 0 offen
            0xD56D_6A03,
            0x0406_0502, // v_div_scale_f32 v3, vcc_lo, v2, v2, v1
            0xD56D_1008,
            0x0406_0501, // v_div_scale_f32 v8, s16, v1, v2, v1
            0x7E08_5503, // v_rcp_f32 v4, v3
            0xD54B_0005,
            0x23CA_0903, // v_fma_f32 v5, -v3, v4, 1.0
            0xD54B_0004,
            0x0412_0905, // v_fma_f32 v4, v5, v4, v4
            0x100A_0908, // v_mul_f32 v5, v8, v4
            0xD54B_0006,
            0x2422_0B03, // v_fma_f32 v6, -v3, v5, v8
            0xD56F_0004,
            0x0416_0906, // v_div_fmas_f32 v4, v6, v4, v5
            0xD55F_0001,
            0x0406_0504, // v_div_fixup_f32 v1, v4, v2, v1
            0x340E_0082, // v_lshlrev_b32 v7, 2, v0
            0xE070_1000,
            0x8003_0107, // buffer_store_dword v1, v7, s[12:15], 0 offen
            0xBF81_0000, // s_endpgm
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Cs,
            wave64: false,
            vgprs: 9,
            layout: vec![
                crate::RootParam {
                    root: crate::RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                crate::RootParam {
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![
                crate::UsedResource {
                    kind: crate::ResourceType::Srv,
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                crate::UsedResource {
                    kind: crate::ResourceType::Uav,
                    root: crate::RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: crate::native::StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 5 << 1,
                threads: [7, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = super::lower::lower(&super::lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .unwrap();
        let mut dxil = l.dxil;
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut dxil).unwrap();
        }
        #[cfg(windows)]
        if let Ok(host) = super::host::Host::new(false) {
            let cs = super::HostShader {
                stage: super::HwStage::Cs,
                dxil,
                user_data: l.user_data,
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: l.root_cbvs,
                root_srvs: l.root_srvs,
                root_uavs: l.root_uavs,
                root_indexed_views: Vec::new(),
            };
            let (root, pso) = host.compute_pipeline(&cs).unwrap();
            let inputs: Vec<u32> = [
                7.0f32, 3.0, -1.0, 1e-40, 1.0, 1e35, 1e-35, 1e-36, 0.0, 0.0, -1.0, 0.0, -1e35, 1e35,
            ]
            .into_iter()
            .map(f32::to_bits)
            .collect();
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &super::host::Dispatch {
                        roots: vec![(0, super::host::Root::Constants(vec![0, 0, 0, 0, 0]))],
                        views: &[
                            super::host::View::Buffer {
                                data: &inputs,
                                stride: super::host::Stride::Raw,
                            },
                            super::host::View::RawUav(64),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap();
            let got: Vec<f32> = out[0][..7].iter().copied().map(f32::from_bits).collect();
            assert!((got[0] - (7.0f32 / 3.0)).abs() < 1e-6, "got {:?}", got);
            assert_eq!(out[0][1], (-1.0f32 / 1e-40).to_bits());
            assert!(
                (got[2] - 1e-35).abs() <= 1e-40,
                "lane 2 got {:?} ({:#x})",
                got[2],
                out[0][2]
            );
            assert!(
                (got[3] - 10.0).abs() < 1e-5,
                "lane 3 got {:?} ({:#x})",
                got[3],
                out[0][3]
            );
            assert_eq!(out[0][4], 0xFFC0_0000);
            assert_eq!(out[0][5], (-1.0f32 / 0.0).to_bits());
            assert!(
                (got[6] - (-1.0)).abs() < 1e-6,
                "lane 6 got {:?} ({:#x})",
                got[6],
                out[0][6]
            );
        }
    }
}

#[cfg(test)]
mod atomic_tests {
    use super::*;
    use crate::native::{ComputeIo, RootParam, StageIo};

    #[test]
    fn heap_texture_atomic_widths() {
        // A synthetic compute shader loads a 2D UAV from a root table,
        // compares or adds at (0, 0), then uses the returned register(s).
        for (opcode, mask, wide) in [
            (16u32, 3, false),
            (16, 15, true),
            (17, 1, false),
            (17, 3, true),
        ] {
            let words = [
                0xBE81_0380, // s_mov_b32 s1, 0 (table address high)
                0xF40C_0200,
                0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
                0x7E00_0280,
                0x7E02_0280, // v0, v1 = coordinates
                0x7E04_0281,
                0x7E06_0282,
                0x7E08_0283,
                0x7E0A_0284, // v2..v5 = 1..4
                0xF000_2008 | opcode << 18 | mask << 8,
                0x0002_0200,
                // Use the old value in a second atomic at the same location.
                0xF044_0008 | (if wide { 3 } else { 1 }) << 8,
                0x0002_0200,
                0xBF81_0000,
            ];
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 6,
                layout: vec![RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 2,
                    threads: [32, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, false, native.vgprs).unwrap();
            let bytes = crate::dxbc::build(&[]);
            let shader = emit(
                &Container::parse(&bytes).unwrap(),
                &native,
                &p,
                &structure::structure(&p).unwrap(),
                &io::raise(&p, &native).unwrap(),
                &resource::track(&p, &native.layout, native.stage, None).unwrap(),
            )
            .unwrap();
            let container = Container::parse(&shader.dxil).unwrap();
            let features = u64::from_le_bytes(
                container
                    .part(FourCC::SFI0)
                    .unwrap()
                    .data
                    .try_into()
                    .unwrap(),
            );
            let required = 0x1040_8000; // heap atomics, typed atomics, Int64Ops
            assert_eq!(features & required, if wide { required } else { 0 });
            #[cfg(windows)]
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                v.validate(&mut shader.dxil.clone()).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod barycentric_tests {
    use super::container::SigElement;
    use super::*;
    use crate::native::{PsInput, StageIo, Usage};

    /// `SPI_PS_INPUT_ADDR` bits: PERSP_CENTER, LINEAR_CENTER.
    const PERSP_CENTER: u32 = 1 << 1;
    const LINEAR_CENTER: u32 = 1 << 5;

    /// `exp mrt0, v<r>, v<r>, v<r>, v<r> done vm`.
    fn exp_mrt0(r: u32) -> [u32; 2] {
        [0xF800_180F, r * 0x0101_0101]
    }

    /// VOP2 `v_add_f32 v<dst>, v<a>, v<b>`.
    fn v_add_f32(dst: u32, a: u32, b: u32) -> u32 {
        3 << 25 | dst << 17 | b << 9 | (256 + a)
    }

    fn element(name: &str, kind: u8, row: u32) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }
    }

    /// Translates a pixel program with the input VGPRs `input_addr`
    /// enables and one float4 TEXCOORD0 attribute (attr 0, row 0).
    fn pixel(words: &[u32], input_addr: u32) -> Result<HostShader, ShaderError> {
        pixel_with_layout(words, input_addr, vec![])
    }

    fn pixel_with_layout(
        words: &[u32],
        input_addr: u32,
        layout: Vec<crate::RootParam>,
    ) -> Result<HostShader, ShaderError> {
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout,
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![PsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 0b1111,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut target = element("SV_Target", 16, 0);
        target.usage = 15;
        let isg1 = container::signature(&[element("TEXCOORD", 0, 0)], true);
        let osg1 = container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let res = resource::track(&p, &native.layout, native.stage, None)?;
        let io = io::raise(&p, &native)?;
        let st = structure::structure(&p)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// The translation's `SFI0` features and `ISG1` rows.
    fn parts(shader: &HostShader) -> (u64, Vec<SigElement>) {
        let c = Container::parse(&shader.dxil).unwrap();
        let sfi0 = c.part(FourCC::SFI0).unwrap().data.try_into().unwrap();
        (
            u64::from_le_bytes(sfi0),
            signature(c.part(FourCC::ISG1).unwrap().data).unwrap(),
        )
    }

    fn validate(shader: &HostShader) {
        #[cfg(windows)]
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone()).unwrap();
        }
        let _ = shader;
    }

    #[test]
    fn gfx10_pixel_descriptor_words_read_as_dimensions() {
        use crate::{RootParam, RootType};
        let cases: [(&str, u8, u8, &[u32]); 2] = [
            ("e5b2121a02f4f741", 86, 12, &[
                0x8F0C_850C, 0xF40C_052B, 0x1800_0000,
                0x900C_9E15, 0x8F14_8216, 0x938F_FF16, 0x0010_000E,
                0x8814_140C, 0x938C_FF17, 0x0004_000C, 0x8714_FF14, 0x0000_FFFF,
                0x810F_810F, 0x8114_8114, 0x900F_0C0F, 0x900C_0C14,
                0x7E00_020F, 0x7E02_020C,
            ]),
            ("c8df7216c69cecbd", 56, 20, &[
                0x8F00_8514, 0xF40C_001C, 0x0000_0000,
                0x9000_9E01, 0x8F04_8202, 0x9381_FF02, 0x0010_000E,
                0x8802_0400, 0x9380_FF03, 0x0004_000C, 0x8702_FF02, 0x0000_FFFF,
                0x8101_8101, 0x8102_8102, 0x9001_0001, 0x9000_0002,
                0x7E00_0201, 0x7E02_0200,
            ]),
        ];
        for (hash, heap, index, dimensions) in cases {
            let mut words = vec![0xBE80_0380 | (u32::from(heap + 1) << 16)];
            words.extend_from_slice(dimensions);
            words.extend([
                0xF40C_0800 | u32::from(heap / 2), 0xFA00_0020, // second descriptor
                0xF000_0108, 0x0008_0200, // image_load v2, v[0:1], s[32:39], 2d
            ]);
            words.extend(exp_mrt0(2));
            words.push(0xBF81_0000);
            let root = |root, user_data, sgprs, slot| RootParam {
                root, user_data, sgprs, slot, base_register: 0, table_offset_dwords: 0,
            };
            let shader = pixel_with_layout(&words, 0, vec![
                root(RootType::ResourceHeap, heap, 1, 0),
                root(RootType::Constants, index, 1, 1),
            ]).unwrap_or_else(|e| panic!("{hash}: {e}"));
            validate(&shader);
        }
    }

    /// A wave32 pixel program counting the lanes of a compare (`s_bcnt1` of VCC): on a host
    /// that may run it in waves of 64 the count is of this lane's half (a different, valid
    /// translation), elsewhere of the host wave as before.
    #[test]
    fn a_wave32_pixel_ballot_on_a_64_lane_host_is_taken_per_half() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x7C08_00F0, // v_cmp_gt_f32 vcc, 0.5, v0
            0xBE80_0F6A, // s_bcnt1_i32_b32 s0, vcc_lo
            0x7E04_0200, // v_mov_b32 v2, s0
            e0,
            e1,
            0xBF81_0000,
        ];
        let plain = pixel(&words, PERSP_CENTER).unwrap();
        // (a global: pixel tests running meanwhile may get the per-half form, also valid)
        lower::set_host_pixel_wave(64);
        let halves = pixel(&words, PERSP_CENTER);
        lower::set_host_pixel_wave(0);
        let halves = halves.unwrap();
        validate(&plain);
        validate(&halves);
        assert_ne!(plain.dxil, halves.dxil, "no per-half ballot");
    }

    /// Custom interpolation reads I and J (v0, v1 with PERSP_CENTER) as
    /// plain floats: they are channels y and z of `SV_Barycentrics`, the
    /// weights of vertices 1 and 2.
    #[test]
    fn barycentrics_read_as_values_are_sv_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [v_add_f32(2, 0, 1), e0, e1, 0xBF81_0000];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        let bary: Vec<_> = inputs.iter().filter(|e| e.kind == 28).collect();
        assert_eq!(bary.len(), 1, "{inputs:?}");
        assert_eq!((bary[0].index, bary[0].col, bary[0].cols), (0, 0, 3));
        // Not packed: the validator wants packing location -1.
        assert_eq!(bary[0].row, None);
        // Only y and z (I and J) are read.
        let isg1 = Container::parse(&shader.dxil).unwrap();
        let isg1 = isg1.part(FourCC::ISG1).unwrap().data;
        let rw: Vec<u8> = (0..2).map(|k| isg1[8 + 32 * k + 25]).collect();
        assert!(rw.contains(&0b110), "{rw:?}");
        validate(&shader);
    }

    /// Two kinds of barycentrics read directly: one element per mode.
    #[test]
    fn two_barycentric_modes_get_two_elements() {
        // v0-v1 perspective i, j; v2-v3 linear i, j.
        let [e0, e1] = exp_mrt0(4);
        let words = [v_add_f32(4, 0, 3), e0, e1, 0xBF81_0000];
        let shader = pixel(&words, PERSP_CENTER | LINEAR_CENTER).unwrap();
        let (_, inputs) = parts(&shader);
        let mut indices: Vec<u32> = inputs
            .iter()
            .filter(|e| e.kind == 28)
            .map(|e| e.index)
            .collect();
        indices.sort();
        assert_eq!(indices, [0, 1], "{inputs:?}");
        validate(&shader);
    }

    /// I and J only fed to `v_interp_*` stay host interpolation: no
    /// barycentrics are declared.
    #[test]
    fn interpolation_alone_declares_no_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_eq!(features & 0x2_0000, 0);
        assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
        validate(&shader);
    }

    /// Both: the attribute is interpolated and J is used as a value.
    #[test]
    fn interpolation_and_a_barycentric_value_together() {
        let [e0, e1] = exp_mrt0(3);
        let words = [
            0xC808_0000,        // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,        // v_interp_p2_f32 v2, v1, attr0.x
            v_add_f32(3, 2, 1), // v3 = attribute + j
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        validate(&shader);
    }
    /// The `PSV0` interpolation mode of TEXCOORD0 (row 0, x-w, float).
    fn texcoord_mode(shader: &HostShader) -> u8 {
        let c = Container::parse(&shader.dxil).unwrap();
        let psv = c.part(FourCC::PSV0).unwrap().data;
        let row = [1, 0, 0x44, 0, 3];
        let at = psv.windows(5).position(|w| w == row).unwrap();
        psv[at + 5]
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// An interpolation whose i is computed (`v_mul_f32 v3, 0.5, v0`) reads
    /// the attribute's vertices: TEXCOORD0 becomes constant, read with
    /// `attributeAtVertex`; i and j are `SV_Barycentrics` values.
    #[test]
    fn computed_barycentrics_read_the_vertices() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x1006_00F0, // v_mul_f32 v3, 0.5, v0
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// Weights from constants alone: the vertices, no `SV_Barycentrics`.
    #[test]
    fn constant_weights_need_no_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x7E06_02F0, // v_mov_b32 v3, 0.5
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// The same attribute interpolated with the loaded i and j and with a
    /// computed j: both from its vertices, the first weighed with
    /// `SV_Barycentrics`.
    #[test]
    fn computed_and_loaded_barycentrics_on_one_attribute() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC810_0100, // v_interp_p1_f32 v4, v0, attr0.y
            0xC811_0101, // v_interp_p2_f32 v4, v1, attr0.y
            0x1006_02F0, // v_mul_f32 v3, 0.5, v1
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (_, inputs) = parts(&shader);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// P10 of an attribute the program interpolates is P1 - P0.
    #[test]
    fn p10_of_an_interpolated_attribute() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0xC812_0000, // v_interp_mov_f32 v4, p10, attr0.x
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
        // Alone, what the hardware holds is not known.
        let [e0, e1] = exp_mrt0(4);
        let words = [0xC812_0000, e0, e1, S_ENDPGM];
        assert!(pixel(&words, PERSP_CENTER).is_err());
    }

    /// Verifies `VICTORY_SHADER_OPT=63` (`DEFAULT`) vs `127` (`ALL` with `opt::WIDE`)
    /// produce distinct valid DXIL and identical bit-for-bit outputs on WARP across
    /// `s_buffer_load_dwordx8`, `x4`, and `x16` including reads straddling the view end.
    #[test]
    #[cfg(windows)]
    fn scalar_buffer_loads_read_the_same_dwords_one_call_or_four() {
        const LOADS: [(u32, u32); 3] = [(16, 8), (24, 4), (32, 16)];
        let mut words: Vec<u32> = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (SRV)
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (UAV)
            0xF42C_0404,
            0x0000_0000, // s_buffer_load_dwordx8 s[16:23], s[8:11], s0
            0xF428_0604,
            0xFA00_0008, // s_buffer_load_dwordx4 s[24:27], s[8:11], 0x8
            0xF430_0804,
            0x0200_0004, // s_buffer_load_dwordx16 s[32:47], s[8:11], s1, 0x4
        ];
        let mut out_dword = 0u32;
        for (first, n) in LOADS {
            for k in 0..n {
                words.push(0x7E00_0000 | 1 << 17 | 0x001 << 9 | (first + k));
                words.push(0x38 << 26 | 0x1C << 18 | (4 * out_dword));
                words.push(0x80 << 24 | (12 >> 2) << 16 | 1 << 8);
                out_dword += 1;
            }
        }
        words.push(0xBF81_0000); // s_endpgm
        let table = |kind, at| crate::UsedResource {
            kind,
            root: crate::RootType::Table,
            table_offset_dwords: at,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let native = super::NativeProgram {
            stage: super::HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![
                crate::RootParam {
                    root: crate::RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                crate::RootParam {
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![
                table(crate::ResourceType::Srv, 0),
                table(crate::ResourceType::Uav, 8),
            ],
            io: crate::native::StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 5 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();

        let lower_opt = |opt: u32| {
            let prev = super::TEST_SHADER_OPT.replace(Some(opt));
            let l = super::lower::lower(&super::lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            });
            super::TEST_SHADER_OPT.set(prev);
            let mut l = l.unwrap();
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut l.dxil).unwrap();
            }
            l
        };

        let l63 = lower_opt(super::bitcode::opt::DEFAULT);
        let l127 = lower_opt(super::bitcode::opt::ALL);
        assert_ne!(
            l63.dxil, l127.dxil,
            "VICTORY_SHADER_OPT=127 (opt::WIDE) must emit coalesced rawBufferLoad DXIL"
        );
        assert!(
            l127.dxil.len() < l63.dxil.len(),
            "coalesced 4-dword loads should emit smaller DXIL ({} vs {})",
            l127.dxil.len(),
            l63.dxil.len()
        );

        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Ok(host) = super::host::Host::new(true) else {
            eprintln!("no software adapter; dispatch check skipped");
            return;
        };
        let data: Vec<u32> = (0..12u32)
            .map(|i| 0x1111_1111u32.wrapping_mul(i + 1) ^ 0x8000_0000)
            .collect();
        let dword = |byte: u64| -> u32 {
            if byte.is_multiple_of(4) && byte + 4 <= 4 * data.len() as u64 {
                data[(byte / 4) as usize]
            } else {
                0
            }
        };
        for (label, l) in [("opt=63", l63), ("opt=127", l127)] {
            let cs = super::HostShader {
                stage: super::HwStage::Cs,
                dxil: l.dxil,
                user_data: l.user_data,
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: l.root_cbvs,
                root_srvs: l.root_srvs,
                root_uavs: l.root_uavs,
                root_indexed_views: Vec::new(),
            };
            let (root, pso) = host.compute_pipeline(&cs).unwrap();
            for (s0, s1) in [(0u32, 0u32), (16, 0), (24, 4), (40, 28), (48, 44), (8, 12)] {
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &super::host::Dispatch {
                            roots: vec![(0, super::host::Root::Constants(vec![s0, s1, 0, 0, 0]))],
                            views: &[
                                super::host::View::Buffer {
                                    data: &data,
                                    stride: super::host::Stride::Raw,
                                },
                                super::host::View::RawUav(32),
                            ],
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap();
                let mut expected = Vec::new();
                for (base, n) in [(u64::from(s0), 8u64), (8u64, 4), (u64::from(s1) + 4, 16)] {
                    for k in 0..n {
                        expected.push(dword(base + 4 * k));
                    }
                }
                assert_eq!(
                    &out[0][..expected.len()],
                    &expected[..],
                    "{label}: mismatch for s0={s0}, s1={s1}"
                );
            }
        }
    }

    #[test]
    fn parse_stride_cbv_defaults_on_and_discriminates_abi() {
        assert!(super::parse_stride_cbv(None));
        assert!(super::parse_stride_cbv(Some("1")));
        assert!(super::parse_stride_cbv(Some("true")));
        assert!(!super::parse_stride_cbv(Some("0")));
        assert!(!super::parse_stride_cbv(Some("off")));
        assert!(!super::parse_stride_cbv(Some("FALSE")));
        let d_on = super::pack_translation_discriminators(1 << 20, 2, true, 2, 63);
        let d_off = super::pack_translation_discriminators(1 << 20, 2, true, 1, 63);
        assert_ne!(d_on, d_off);
    }

    #[test]
    fn parse_pixel_loop_budget_defaults_and_scales_with_loop_limit() {
        let def = super::DEFAULT_LOOP_LIMIT;
        assert_eq!(
            super::parse_pixel_loop_budget(None, def),
            super::DEFAULT_PIXEL_LOOP_BUDGET
        );
        assert_eq!(super::parse_pixel_loop_budget(Some("512"), def), 512);
        assert_eq!(super::parse_pixel_loop_budget(Some(" 0x80 "), def), 128);
        assert_eq!(super::parse_pixel_loop_budget(None, 64), 128);
        for bad in ["", "0", "-5", "lots", "0x"] {
            assert_eq!(
                super::parse_pixel_loop_budget(Some(bad), def),
                super::DEFAULT_PIXEL_LOOP_BUDGET,
                "{bad:?}"
            );
        }
    }

    #[cfg(windows)]
    fn fullscreen_pass_vs() -> super::HostShader {
        use super::bitcode::{Attr, Term};
        let pos_in = SigElement {
            name: "POSITION".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let pos_out = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        };
        let mut vs = super::shader::Shader::new(false);
        vs.inputs = vec![pos_in];
        vs.outputs = vec![pos_out];
        let b = vs.entry;
        for col in 0..4 {
            let args = [vs.m.i32(0), vs.m.i32(0), vs.m.i8(col), vs.m.undef(vs.t.i32)];
            let v = vs.op(b, "loadInput.f32", Attr::ReadNone, vs.t.f32, 4, &args);
            let args = [vs.m.i32(0), vs.m.i32(0), vs.m.i8(col), v];
            vs.op(b, "storeOutput.f32", Attr::NoUnwind, vs.t.void, 5, &args);
        }
        vs.m.terminate(b, Term::Ret);
        super::HostShader {
            stage: super::HwStage::Vs,
            dxil: vs.finish(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
        }
    }

    /// Regression test for Frame-1304 `PS_Textured_Eight` GPU hang (cause #2):
    /// a pixel shader with nested loops (40 * 40 = 1,600 inner iterations, each
    /// individually below the 128 per-loop pixel cap) shares a cumulative
    /// `[1 x i32]` `alloca` iteration budget across all loop backedges, validates
    /// under `dxil.dll`, and stops cleanly at `<= DEFAULT_PIXEL_LOOP_BUDGET` on
    /// both Intel Arc hardware and WARP.
    #[test]
    #[cfg(windows)]
    fn nested_pixel_loops_share_cumulative_budget_on_gpu() {
        let words: &[u32] = &[
            0xBE80_0380, // 0: s_mov_b32 s0, 0         (outer = 0)
            0x7E00_0280, // 1: v_mov_b32 v0, 0         (count = 0)
            // outer_header (word 2):
            0xBE81_0380, // 2: s_mov_b32 s1, 0         (inner = 0)
            // inner_header (word 3):
            0x4A00_0081, // 3: v_add_nc_u32 v0, 1, v0  (count += 1)
            0x8001_8101, // 4: s_add_u32 s1, s1, 1     (inner += 1)
            0xBF0A_A801, // 5: s_cmp_lt_u32 s1, 40     (inner < 40)
            0xBF85_FFFC, // 6: s_cbranch_scc1 -4       (-> inner_header)
            0x8000_8100, // 7: s_add_u32 s0, s0, 1     (outer += 1)
            0xBF0A_A800, // 8: s_cmp_lt_u32 s0, 40     (outer < 40)
            0xBF85_FFF8, // 9: s_cbranch_scc1 -8       (-> outer_header)
            0x7E00_0D00, // 10: v_cvt_f32_u32 v0, v0
            0xF800_180F,
            0x0000_0000, // 11..12: exp mrt0, v0, v0, v0, v0 done vm
            0xBF81_0000, // 13: s_endpgm
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mrt = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let osg1 = super::container::signature(&[mrt], false);
        let bytes = crate::dxbc::build(&[(super::FourCC::OSG1, &osg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let ps = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
        let vs = fullscreen_pass_vs();
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut vs.dxil.clone()).unwrap();
            v.validate(&mut ps.dxil.clone())
                .expect("nested-loop pixel shader DXIL validation failed");
        }
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let budget = super::pixel_loop_budget() as f32;
        let vertices = [
            -1.0f32, -1.0, 0.5, 1.0, //
            3.0, -1.0, 0.5, 1.0, //
            -1.0, 3.0, 0.5, 1.0,
        ];
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = super::host::Host::new(warp) else {
                continue;
            };
            let (root, pso) = host.pipeline(&vs, &ps).unwrap_or_else(|e| {
                panic!("{label}: graphics pipeline failed: {e}");
            });
            let pixels = host
                .draw(
                    &root,
                    &pso,
                    &super::host::Draw {
                        roots: vec![],
                        textures: &[],
                        samplers: &[],
                        vertices: &vertices,
                        stride: 16,
                        size: (4, 4),
                        mesh_groups: 0,
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: draw failed: {e}"));
            for (idx, px) in pixels.iter().enumerate() {
                assert!(
                    px[0] > 0.0 && px[0] <= budget,
                    "{label}: pixel {idx} ran {} inner iterations (expected in 1..={budget}, uncapped would be 1600)",
                    px[0]
                );
            }
        }
    }

    /// Regression test for Frame-1304 `PS_Textured_Eight` GPU hang (cause #1):
    /// whole-wave reductions (`WaveActiveBitOr` / `WaveActiveMin` / `WaveActiveMax`)
    /// lowered through `Lower::shape` in a pixel shader must guard helper lanes
    /// with `dx.op.isHelperLane.i1` under `VICTORY_HELPER_OWN`, validate under
    /// `dxil.dll`, and render the active lanes' reduction cleanly on GPU.
    #[test]
    #[cfg(windows)]
    fn pixel_wave_reduction_guards_helper_lanes_on_gpu() {
        let words: &[u32] = &[
            0x7E0E_0F00, // v_cvt_u32_f32 v7, v0      (floor(SV_Position.x) in 0..3)
            0x380E_0E84, // v_or_b32 v7, 4, v7        (4..7, non-constant per lane)
            0xBE84_3DC1, // s_or_saveexec_b32 s4, -1
            0xD501_0001,
            0x0012_0E80, // v_cndmask_b32 v1, 0, v7, s4
            0x3802_02E9,
            0xDE54_C101, // v_or_b32 v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
            0x3802_02E9,
            0x9360_1201, // v_or_b32 v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]
            0x3802_02E9,
            0x0009_2401, // v_or_b32 v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]
            0x3802_02FA,
            0xFF09_4001, // v_or_b32 v1, v1, v1 row_mirror bound_ctrl:1
            0xD778_0002,
            0x0201_0101, // v_permlanex16_b32 v2, v1, 0, 0
            0x3802_0302, // v_or_b32 v1, v2, v1
            0xD760_0007,
            0x0001_0101, // v_readlane_b32 s7, v1, 0
            0xBEFE_0304, // s_mov_b32 exec_lo, s4
            0x7E00_0C07, // v_cvt_f32_u32 v0, s7
            0xF800_180F,
            0x0000_0000, // exp mrt0, v0, v0, v0, v0 done vm
            0xBF81_0000, // s_endpgm
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![],
                input_addr: 1 << 8,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let pos = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 1,
            half: false,
        };
        let mrt = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[pos], true);
        let osg1 = super::container::signature(&[mrt], false);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let secs = super::wave::sections(&p, 0);
        assert!(
            secs.values().any(|sec| {
                sec.shapes
                    .values()
                    .any(|sh| matches!(sh, super::wave::Shape::Active(super::wave::Op::Or, ..)))
            }),
            "expected synthetic pixel shader to match WaveActiveBitOr shape"
        );
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let ps = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
        let vs = fullscreen_pass_vs();
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut ps.dxil.clone())
                .expect("pixel wave reduction DXIL validation failed");
        }
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Diagonal triangle covering half the 4x4 target so edge quads exercise
        // real hardware pixel helper lanes alongside active lanes.
        let vertices = [
            -1.0f32, -1.0, 0.5, 1.0, //
            1.0, -1.0, 0.5, 1.0, //
            -1.0, 1.0, 0.5, 1.0,
        ];
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = super::host::Host::new(warp) else {
                continue;
            };
            let (root, pso) = host.pipeline(&vs, &ps).unwrap_or_else(|e| {
                panic!("{label}: graphics pipeline failed: {e}");
            });
            let pixels = host
                .draw(
                    &root,
                    &pso,
                    &super::host::Draw {
                        roots: vec![],
                        textures: &[],
                        samplers: &[],
                        vertices: &vertices,
                        stride: 16,
                        size: (4, 4),
                        mesh_groups: 0,
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: draw failed: {e}"));
            let covered = pixels.iter().filter(|px| px[0] != 0.0).count();
            assert!(covered > 0, "{label}: expected covered pixels in diagonal draw");
            for (idx, px) in pixels.iter().enumerate() {
                assert!(
                    px[0] == 0.0 || (4.0..=7.0).contains(&px[0]),
                    "{label}: pixel {idx} expected 0 or OR in 4..=7, got {}",
                    px[0]
                );
            }
        }
    }

    /// Regression test for `run#11` `PS_Textured_Eight` hang:
    /// quad-local `ds_swizzle_b32` operations in pixel shaders (broadcast,
    /// `QuadReadAcrossX`, `QuadReadAcrossY`, and general quad permute) must
    /// lower to DXIL quad intrinsics (`quadReadLaneAt` / `quadOp`) rather than
    /// non-uniform `waveReadLaneAt`, validate under `dxil.dll`, and produce
    /// exact neighbour/helper-lane results on diagonal edge quads on GPU.
    #[test]
    #[cfg(windows)]
    fn pixel_quad_swizzles_lower_to_quad_intrinsics_on_gpu() {
        // v0 = SV_Position.x (0.5, 1.5, 2.5, 3.5), v1 = SV_Position.y (0.5..3.5).
        // v6 = floor(x) + (floor(y) << 2) -> unique per pixel in 4x4 target:
        //   row 0 = [0,1,2,3], row 1 = [4,5,6,7], ...
        // Export (ReadLaneAt(1), ReadAcrossX, ReadAcrossY, permute[0,0,2,2]) to mrt0.
        let words: &[u32] = &[
            0x7E0C_0F00, // v_cvt_u32_f32 v6, v0       (x)
            0x7E0E_0F01, // v_cvt_u32_f32 v7, v1       (y)
            0x340E_0E82, // v_lshlrev_b32 v7, 2, v7    (y * 4)
            0x4A0C_0F06, // v_add_nc_u32 v6, v6, v7    (v6 = y*4 + x)
            0xD8D4_8055,
            0x0200_0006, // ds_swizzle_b32 v2, v6 offset:0x8055 (QuadReadLaneAt 1)
            0xD8D4_80B1,
            0x0300_0006, // ds_swizzle_b32 v3, v6 offset:0x80B1 (QuadReadAcrossX)
            0xD8D4_804E,
            0x0400_0006, // ds_swizzle_b32 v4, v6 offset:0x804E (QuadReadAcrossY)
            0xD8D4_80A0,
            0x0500_0006, // ds_swizzle_b32 v5, v6 offset:0x80A0 (general [0,0,2,2])
            0x7E04_0D02, // v_cvt_f32_u32 v2, v2
            0x7E06_0D03, // v_cvt_f32_u32 v3, v3
            0x7E08_0D04, // v_cvt_f32_u32 v4, v4
            0x7E0A_0D05, // v_cvt_f32_u32 v5, v5
            0xF800_180F,
            0x0504_0302, // exp mrt0, v2, v3, v4, v5 done vm
            0xBF81_0000, // s_endpgm
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![],
                input_addr: (1 << 8) | (1 << 9),
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let pos = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0b0011,
            half: false,
        };
        let mrt = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[pos], true);
        let osg1 = super::container::signature(&[mrt], false);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let ps = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
        let vs = fullscreen_pass_vs();
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut ps.dxil.clone())
                .expect("pixel quad-swizzle DXIL validation failed");
        }
        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Diagonal triangle so edge quads mix active and helper pixels!
        let vertices = [
            -1.0f32, -1.0, 0.5, 1.0, //
            1.0, -1.0, 0.5, 1.0, //
            -1.0, 1.0, 0.5, 1.0,
        ];
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = super::host::Host::new(warp) else {
                continue;
            };
            let (root, pso) = host.pipeline(&vs, &ps).unwrap_or_else(|e| {
                panic!("{label}: graphics pipeline failed: {e}");
            });
            let pixels = host
                .draw(
                    &root,
                    &pso,
                    &super::host::Draw {
                        roots: vec![],
                        textures: &[],
                        samplers: &[],
                        vertices: &vertices,
                        stride: 16,
                        size: (4, 4),
                        mesh_groups: 0,
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: draw failed: {e}"));
            let mut covered = 0;
            for y in 0..4usize {
                for x in 0..4usize {
                    let px = pixels[y * 4 + x];
                    if px == [0.0; 4] {
                        continue;
                    }
                    covered += 1;
                    let qx = x & !1;
                    let qy = y & !1;
                    let want_lane1 = (qy * 4 + (qx | 1)) as f32;
                    let want_x = (y * 4 + (x ^ 1)) as f32;
                    let want_y = ((y ^ 1) * 4 + x) as f32;
                    let want_gen = (y * 4 + qx) as f32; // [0,0,2,2] picks left column of this row!
                    assert_eq!(
                        px,
                        [want_lane1, want_x, want_y, want_gen],
                        "{label}: pixel ({x},{y}) mismatch"
                    );
                }
            }
            assert!(covered >= 6, "{label}: expected diagonal coverage, got {covered}");
        }
    }

    /// Regression test for `list 11` `PS_Textured_Eight` Arc A580 hang:
    /// exercises pixel helper lanes (diagonal edge quads) + `discard` (killing
    /// an active pixel inside a quad) + `createHandleFromHeap` with divergent
    /// per-lane texture indices (`0` vs `1`) in the same wave, covering BOTH:
    /// 1. Clustered `WaveActiveBitOr` scalarized loop (`nonUniformIndex=false`):
    ///    helper lanes receive the reduction identity (`0`) and skip the loop
    ///    in 0 iterations, so active lanes execute `createHandleFromHeap` with
    ///    strictly wave-uniform indices and zero hidden IGC waterfall loops.
    /// 2. Explicit console descriptor waterfall (`nonUniformIndex=true`):
    ///    proves Intel IGC does not deadlock on helper lanes + `discard` +
    ///    divergent per-lane heap indices.
    #[test]
    #[cfg(windows)]
    fn pixel_helper_discard_and_wave_heap_handles_on_gpu() {
        use crate::native::{ResourceType, RootParam, RootType, UsedResource};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_SAMPLER_DESC, D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        };

        let table = |user_data: u8| RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot: user_data,
        };
        let range = |kind, table_offset_dwords, dwords, user_data| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data,
            slot: user_data,
        };
        let pos = SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 1,
            half: false,
        };
        let mrt = SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[pos], true);
        let osg1 = super::container::signature(&[mrt], false);
        let container_bytes =
            crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
        let container = super::Container::parse(&container_bytes).unwrap();
        let vs = fullscreen_pass_vs();

        let lower_ps = |words: &[u32], want_nonuniform: u32, expect_wave_or: bool| {
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 20,
                layout: vec![table(0), table(1)],
                used: vec![
                    range(ResourceType::Srv, 0, 8, 0),
                    range(ResourceType::Sampler, 0, 4, 1),
                ],
                io: crate::native::StageIo::Ps {
                    inputs: vec![],
                    input_addr: 1 << 8,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs)
                .expect("ir::build");
            if expect_wave_or {
                let secs = super::wave::sections(&p, 0);
                assert!(
                    secs.values().any(|sec| {
                        sec.shapes
                            .values()
                            .any(|sh| matches!(sh, super::wave::Shape::Active(super::wave::Op::Or, ..)))
                    }),
                    "expected clustered PS to match WaveActiveBitOr shape"
                );
            }
            let st = crate::structure::structure(&p).expect("structure");
            let res =
                crate::resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
            let io = crate::io::raise(&p, &native).expect("io::raise");
            let lowered = super::lower::lower(&super::lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: super::signature(container.part(super::FourCC::ISG1).unwrap().data).unwrap(),
                outputs: super::signature(container.part(super::FourCC::OSG1).unwrap().data).unwrap(),
                prims: Vec::new(),
                mesh_stride: 0,
            })
            .expect("lower");
            assert_eq!(
                lowered.nonuniform_handles, want_nonuniform,
                "unexpected nonuniform handle count"
            );
            let ps = super::emit(&container, &native, &p, &st, &io, &res).expect("emit");
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut ps.dxil.clone())
                    .expect("DXIL validation failed");
            }
            ps
        };

        // Case 1: Clustered `WaveActiveBitOr` loop + `discard` on pixel (0,0) +
        // uniform `createHandleFromHeap(..., nonUniform=false)` reading tex0/tex1.
        let clustered: Vec<u32> = vec![
            0xBE84_0300, // 0:  s_mov_b32 s4, s0           (view table base)
            0xBE85_0380, // 1:  s_mov_b32 s5, 0
            0xBE86_0301, // 2:  s_mov_b32 s6, s1           (sampler table base)
            0xBE87_0380, // 3:  s_mov_b32 s7, 0
            0xF408_0203,
            0xFA00_0000, // 4:  s_load_dwordx4 s[8:11], s[6:7], 0x0
            0xBF8C_C07F, // 6:  s_waitcnt lgkmcnt(0)
            0x7E08_0F00, // 7:  v_cvt_u32_f32 v4, v0       (floor(x))
            0x7E0A_0F01, // 8:  v_cvt_u32_f32 v5, v1       (floor(y))
            0x380C_0B04, // 9:  v_or_b32 v6, v4, v5        (0 iff pixel (0,0))
            0x7DAA_0C80, // 10: v_cmpx_ne_u32 exec_lo, 0, v6 (discard pixel (0,0))
            0x360E_0881, // 11: v_and_b32 v7, 1, v4        (x & 1)
            0x7E12_0281, // 12: v_mov_b32 v9, 1
            0x3410_1307, // 13: v_lshlrev_b32 v8, v7, v9   (1 << (x & 1))
            0x7E04_0280, // 14: v_mov_b32 v2, 0            (u = 0.0)
            0x7E06_0280, // 15: v_mov_b32 v3, 0            (v = 0.0)
            0x7E14_0280, // 16: v_mov_b32 v10, 0           (output = 0.0)
            // WaveActiveBitOr(v8) -> s25 (helper lanes receive identity 0)
            0xBE98_3DC1, // 17: s_or_saveexec_b32 s24, -1
            0xD501_0001,
            0x0062_1080, // 18: v_cndmask_b32 v1, 0, v8, s24
            0x3802_02E9,
            0xDE54_C101, // 20: v_or_b32 v1, v1, v1 dpp8:[1,0,3,2,5,4,7,6]
            0x3802_02E9,
            0x9360_1201, // 22: v_or_b32 v1, v1, v1 dpp8:[2,2,0,0,6,6,4,4]
            0x3802_02E9,
            0x0009_2401, // 24: v_or_b32 v1, v1, v1 dpp8:[4,4,4,4,0,0,0,0]
            0x3802_02FA,
            0xFF09_4001, // 26: v_or_b32 v1, v1, v1 row_mirror bound_ctrl:1
            0xD778_0002,
            0x0201_0101, // 28: v_permlanex16_b32 v2, v1, 0, 0
            0x3802_0302, // 30: v_or_b32 v1, v2, v1
            0xD760_0019,
            0x0001_0101, // 31: v_readlane_b32 s25, v1, 0
            0xBEFE_0318, // 33: s_mov_b32 exec_lo, s24
            0x7E04_0280, // 34: v_mov_b32 v2, 0            (restore u = 0.0)
            0xBF06_8019, // 35: s_cmp_eq_u32 s25, 0
            0xBF85_000F, // 36: s_cbranch_scc1 -> exp mrt0 (index 52: 52 - 37 = 15)
            // loop @ 37:
            0xBE94_1319, // 37: s_ff1_i32_b32 s20, s25     (bit index: 0 or 1)
            0x8F15_1481, // 38: s_lshl_b32 s21, 1, s20     (bit mask)
            0x8919_1519, // 39: s_xor_b32 s25, s25, s21    (clear bit)
            0x8F16_8514, // 40: s_lshl_b32 s22, s20, 5     (table byte offset)
            0xF40C_0302,
            0x2C00_0000, // 41: s_load_dwordx8 s[12:19], s[4:5], s22
            0xBF8C_C07F, // 43: s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x0043_0C02, // 44: image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11]
            0xBF8C_3F70, // 46: s_waitcnt vmcnt(0)
            0x3620_1015, // 47: v_and_b32 v16, s21, v8
            0x7D8A_2080, // 48: v_cmp_ne_u32 vcc_lo, 0, v16
            0x0214_190A, // 49: v_cndmask_b32 v10, v10, v12, vcc_lo
            0xBF07_8019, // 50: s_cmp_lg_u32 s25, 0
            0xBF85_FFF1, // 51: s_cbranch_scc1 -> loop (index 37: 37 - 52 = -15)
            0xF800_180F,
            0x000A_0A0A, // 52: exp mrt0, v10, v10, v10, v10 done vm
            0xBF81_0000, // 54: s_endpgm
        ];

        // Case 2: Pixel console descriptor waterfall (`nonUniformIndex=true`) +
        // early `discard` on pixel (0,0) + diagonal helper lanes reading tex0/tex1.
        let mut waterfall: Vec<u32> = vec![
            0xBE84_0300, // 0:  s_mov_b32 s4, s0
            0xBE85_0380, // 1:  s_mov_b32 s5, 0
            0xBE86_0301, // 2:  s_mov_b32 s6, s1
            0xBE87_0380, // 3:  s_mov_b32 s7, 0
            0xF408_0203,
            0xFA00_0000, // 4:  s_load_dwordx4 s[8:11], s[6:7], 0x0
            0xBF8C_C07F, // 6:  s_waitcnt lgkmcnt(0)
            0x7E08_0F00, // 7:  v_cvt_u32_f32 v4, v0
            0x7E0A_0F01, // 8:  v_cvt_u32_f32 v5, v1
            0x380C_0B04, // 9:  v_or_b32 v6, v4, v5
            0x7DAA_0C80, // 10: v_cmpx_ne_u32 exec_lo, 0, v6 (discard pixel (0,0))
            0xBF88_0000, // 11: s_cbranch_execz -> s_endpgm (patched below -> early discard)
            0x360E_0881, // 12: v_and_b32 v7, 1, v4
            0x340E_0E85, // 13: v_lshlrev_b32 v7, 5, v7      ((x & 1) * 32)
            0x7E04_0280, // 14: v_mov_b32 v2, 0
            0x7E06_0280, // 15: v_mov_b32 v3, 0
            0xBE97_037E, // 16: s_mov_b32 s23, exec_lo
            0xBE95_037E, // 17: s_mov_b32 s21, exec_lo
            // loop @ 18:
            0x7E28_0507, // 18: v_readfirstlane_b32 s20, v7
            0x7DA4_0E14, // 19: v_cmpx_eq_u32 exec_lo, s20, v7
            0xF40C_0302,
            0x2800_0000, // 20: s_load_dwordx8 s[12:19], s[4:5], s20
            0xBF8C_C07F, // 22: s_waitcnt lgkmcnt(0)
            0xF09C_0F08,
            0x0043_0C02, // 23: image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11]
            0xBF8C_3F70, // 25: s_waitcnt vmcnt(0)
            0xBE95_4715, // 26: s_andn2_wrexec_b32 s21, s21
            0xBF89_FFF6, // 27: s_cbranch_execnz -> loop (18 - 28 = -10)
            0xBEFE_0317, // 28: s_mov_b32 exec_lo, s23
            0xF800_180F,
            0x000C_0C0C, // 29: exp mrt0, v12, v12, v12, v12 done vm
            0xBF81_0000, // 31: s_endpgm (normal exit)
            0xBF81_0000, // 32: s_endpgm (dedicated discard exit for killed lanes)
        ];
        let w_end = waterfall.len() - 1;
        waterfall[11] = 0xBF88_0000 | u32::from((w_end - 12) as u16);

        let ps_clustered = lower_ps(&clustered, 0, true);
        let ps_waterfall = lower_ps(&waterfall, 1, false);

        let tex0 = [[10.0f32, 0.0, 0.0, 1.0]];
        let tex1 = [[20.0f32, 0.0, 0.0, 1.0]];
        let textures = [(1u32, 1u32, &tex0[..]), (1u32, 1u32, &tex1[..])];
        let samplers = [D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxAnisotropy: 1,
            MaxLOD: f32::MAX,
            ..Default::default()
        }];
        // Diagonal triangle covering half the 8x8 target so quad (0..1, 0..1)
        // mixes all four roles at once: (0,0) discarded, (1,0) hardware helper
        // lane, (0,1) active sampling tex0 (10.0), (1,1) active sampling tex1 (20.0).
        let vertices = [
            -1.0f32, -1.0, 0.5, 1.0, //
            1.0, -1.0, 0.5, 1.0, //
            -1.0, 1.0, 0.5, 1.0,
        ];

        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (case_name, ps) in [
            ("clustered_wave_bitor_uniform", &ps_clustered),
            ("pixel_waterfall_nonuniform", &ps_waterfall),
        ] {
            let ud = vec![0u32; ps.user_data_dwords().max(1) as usize];
            for (label, warp) in [("hardware", false), ("warp", true)] {
                let Ok(host) = super::host::Host::new(warp) else {
                    continue;
                };
                let (root, pso) = host.pipeline(&vs, ps).unwrap_or_else(|e| {
                    panic!("{case_name}/{label}: graphics pipeline failed: {e}");
                });
                let pixels = host
                    .draw(
                        &root,
                        &pso,
                        &super::host::Draw {
                            roots: vec![(1, super::host::Root::Constants(ud.clone()))],
                            textures: &textures,
                            samplers: &samplers,
                            vertices: &vertices,
                            stride: 16,
                            size: (8, 8),
                            mesh_groups: 0,
                        },
                    )
                    .unwrap_or_else(|e| panic!("{case_name}/{label}: draw failed: {e}"));
                assert_eq!(
                    pixels[0], [0.0; 4],
                    "{case_name}/{label}: pixel (0,0) must be discarded"
                );
                let mut even_hits = 0usize;
                let mut odd_hits = 0usize;
                for y in 0..8usize {
                    for x in 0..8usize {
                        let px = pixels[y * 8 + x];
                        if px == [0.0; 4] {
                            continue;
                        }
                        let want = if x & 1 == 0 {
                            even_hits += 1;
                            10.0
                        } else {
                            odd_hits += 1;
                            20.0
                        };
                        assert_eq!(
                            px[0], want,
                            "{case_name}/{label}: pixel ({x},{y}) expected {want}, got {}",
                            px[0]
                        );
                    }
                }
                assert!(
                    even_hits >= 8 && odd_hits >= 8,
                    "{case_name}/{label}: expected both even and odd active lanes to run (even={even_hits}, odd={odd_hits}) sample_row1={:?}",
                    &pixels[8..16]
                );
            }
        }
    }

    #[test]
    fn phase1_flags_isolate_translation_discriminators() {
        let prev = super::TEST_PHASE1_FLAGS.replace(Some(0));
        let base = super::translation_discriminators();
        let all_bits = [
            (super::P1_MULTI_WAVE_QUAD, 1u32 << 8),
            (super::P1_SINGLE_WRITER, 1u32 << 9),
            (super::P1_SHADER_LICM, 1u32 << 10),
            (super::P1_WAVE_UNPIN, 1u32 << 11),
            (super::P1_GUARD_SIMP, 1u32 << 12),
        ];
        for (flag, bit) in all_bits {
            super::TEST_PHASE1_FLAGS.set(Some(flag));
            let d = super::translation_discriminators();
            assert_eq!(d[0], base[0]);
            assert_eq!(d[1], base[1]);
            assert_eq!(d[2], base[2] | bit);
        }
        // Phase 4B flags are per-container so global discriminators stay stable.
        super::TEST_PHASE1_FLAGS.set(Some(
            super::P4B_COUNTED_LOOPS | super::P4B_LANE_PAIRS | super::P4B_WATER_PATCH,
        ));
        assert_eq!(super::translation_discriminators(), base);
        assert_eq!(super::phase4b_container_bits(&[]), 0);
        super::TEST_PHASE1_FLAGS.set(prev);
    }

}
