//! IR to DXIL, one machine instruction at a time (decision 0003).
//!
//! Every register dword is an `i32` (SCC an `i1`); float operations bitcast
//! their operands. Lane masks exist only as the per-lane booleans of
//! structurisation; branches and guards are built from them. A value the
//! emitter cannot express is `Missing` with a reason, and only fails the
//! program when something with an effect (an export, a branch) needs it.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::UserData;
use super::bitcode::{Attr, Bin, Cast, Rmw, Tag, Term, V, pred};
use super::container::SigElement;
use super::shader::{Shader, flags};
use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, Usage, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// The ray-tracing node test (`image_bvh_intersect_ray`), a child module so
/// it shares the emitter's state.
#[path = "intersect.rs"]
pub(super) mod intersect;

type Why = &'static str;

/// How an interpolation evaluates an input channel.
#[derive(Debug, Clone, Copy)]
enum Eval {
    /// Loaded with this DXIL interpolation mode (1: constant, P0).
    Mode(u8),
    /// From the vertex values of a constant element: P0 when `p0`, plus
    /// i (P1 - P0), plus j (P2 - P0), weights as floats.
    Weights {
        p0: bool,
        i: Option<V>,
        j: Option<V>,
    },
}

#[derive(Debug, Clone, Copy)]
enum Val {
    I32(V),
    Bit(V),
    Missing(Why),
}

pub(crate) struct Lowered {
    pub dxil: Vec<u8>,
    /// Bit n: immediate sampler n is used for comparisons.
    pub cmp_samplers: u64,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    /// The wave size the shader requires of the host, if any.
    #[cfg(test)]
    pub wave_size: Option<u32>,
    /// Compute shader wave-size classification and pin reasons.
    pub wave_telemetry: Option<WaveTelemetry>,
    /// Heap handles made with a non-uniform index.
    #[cfg(test)]
    pub nonuniform_handles: u32,
    /// Whether the program uses wave operations.
    #[cfg(test)]
    pub wave_ops: bool,
    /// Resource properties of each heap handle made, in creation order.
    #[cfg(test)]
    pub heap_props: Vec<(u32, u32)>,
    /// Whether the module declared `@dx.op.dot4AddPacked.i32`.
    #[cfg(test)]
    pub uses_dot4_op: bool,
    /// Post-optimisation structural DXIL metrics for unit tests.
    #[cfg(test)]
    pub stats: super::bitcode::opt::TestStats,
}

pub(crate) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    /// Mesh: what the group id arrives multiplied by.
    pub mesh_stride: u32,
}

enum Stop {
    /// A phi whose incoming value has no DXIL form was read: redo with it missing.
    Retry(Value, Why),
    Fail(ShaderError),
}

#[cfg(test)]
pub(crate) fn lower(parts: &Parts) -> Result<Lowered, ShaderError> {
    lower_with_water_licm(parts, false)
}

pub(crate) fn lower_with_water_licm(parts: &Parts, licm: bool) -> Result<Lowered, ShaderError> {
    let mut bad = HashMap::new();
    let mut allow_group_any = true;
    loop {
        match Lower::new(parts, &bad, allow_group_any).run(licm) {
            Ok(l) => return Ok(l),
            Err(Stop::Retry(v, why)) => {
                if bad.insert(v, why).is_some() {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a phi that does not settle",
                    });
                }
            }
            Err(Stop::Fail(ShaderError::Unsupported { what, .. }))
                if allow_group_any && what == GROUP_ANY_FALLBACK =>
            {
                allow_group_any = false;
                bad.clear();
            }
            Err(Stop::Fail(e)) => return Err(e),
        }
    }
}

const GROUP_ANY_FALLBACK: &str = "wave-agnostic group fallback";

const TWO_PI: f32 = std::f32::consts::TAU;
/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
const GS_ALLOC_REQ: u16 = 9;

/// The f16 bits of inline float constant `c` (240..=248: 0.5, -0.5, 1.0,
/// -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2 pi)).
fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 buffer format (the unified format of typed buffer loads): the
/// channel widths from the lowest bits up, and how the channels convert.
/// Formats are numbered in families (`8`, `16`, `8_8`, ...: AMD names
/// list channels from the highest bits), each with its numeric formats in
/// the order unorm, snorm, uscaled, sscaled, uint, sint, float.
fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    // Numbers and order from LLVM's `UfmtGFX10` (`SIDefines.h`); the GFX10
    // buffer formats have no 5_9_9_9. Channel order from Mesa
    // (`ac_formats.c`): R11G11B10_FLOAT is 10_11_11, and 10_10_10_2 has
    // its 2-bit channel in the lowest bits.
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),     // 10_11_11
        (&[10, 11, 11], ALL),     // 11_11_10
        (&[2, 10, 10, 10], NORM), // 10_10_10_2
        (&[10, 10, 10, 2], NORM), // 2_10_10_10
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// How far a float channel of `width` bits (16, or the unsigned 11- and
/// 10-bit floats of the packed formats) shifts up to be a half:
/// the small floats are a half's exponent (5 bits, biased 15) and the top
/// of its mantissa, without the sign, so `legacyF16ToF32` widens them
/// exactly, denormals, infinities and NaNs included.
fn half_shift(width: u32) -> u32 {
    debug_assert!(matches!(width, 10 | 11 | 16), "{width}-bit float");
    if width == 16 { 0 } else { 15 - width }
}

/// LDS layout for a console wave64 compute program run as pairs of 32-lane host
/// waves exchanging values through shared memory.
struct ExchangePlan {
    /// First LDS dword of bank 0.
    slot: u32,
    /// True when the workgroup has <= 32 threads (no upper half-wave).
    small: bool,
    /// Multi-wave exchange max host wave count per 64-thread group (`0` = fixed Wave32 2-half mode).
    multi_waves: u32,
    /// Per IR block: whether every lane of the wave runs it.
    all: Vec<bool>,
    /// Value pairs (or multi-wave arrays) per console wave per bank.
    bank_slots: u32,
    /// Number of ping-pong LDS banks (`1..=4`).
    num_banks: u32,
    /// Dwords between consecutive banks (`slot_stride * bank_slots * waves`).
    bank_stride: u32,
}

impl ExchangePlan {
    fn slot_stride(&self) -> u32 {
        if self.multi_waves > 0 {
            self.multi_waves
        } else {
            2
        }
    }
}

struct Lower<'a> {
    s: Shader,
    x: &'a Parts<'a>,
    bad: &'a HashMap<Value, Why>,
    lane_fail: HashMap<Value, Why>,
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    bools: HashMap<(usize, Bool), V>,
    lane_bits: HashMap<Value, V>,
    /// IR phi location by value.
    phi_at: HashMap<Value, (usize, usize)>,
    /// Descriptor dwords with no host value (addresses, formats, all of a constant
    /// buffer's): no program reads them as numbers ([`Self::dead`]).
    stale: HashSet<Value>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    read_phis: HashSet<Value>,
    params: HashMap<Value, (usize, u32)>,
    user_data: Option<V>,
    user_reads: BTreeMap<u32, UserData>,
    samplers: Vec<[u32; 4]>,
    descriptors: HashMap<(Site, bool), &'a Source>,
    scalar: HashMap<Site, Address>,
    /// Tracked descriptor addresses stored to or modified atomically.
    written_uavs: HashSet<(usize, u32, Option<Value>)>,
    /// Tracked descriptor addresses accessed with `glc` and never sampled.
    glc_uavs: HashSet<(usize, u32, Option<Value>)>,
    exports: HashMap<Site, &'a Export>,
    interps: HashMap<Site, &'a Interp>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    /// Element strides read from the host's table by heap slot
    /// ([`super::shader::SLOT_STRIDES`]), by block and descriptor load.
    strides: HashMap<(usize, Site, u8), V>,
    /// Blocks splitting the edge from one IR block to another.
    edges: HashMap<(usize, usize), usize>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: Vec<usize>,
    /// DXIL block each IR block ends in (guarded stores split blocks).
    tail: Vec<Option<usize>>,
    /// The program writes UAVs: barriers fence them too.
    writes_uavs: bool,
    /// src0 of the current instruction as DPP fetched it.
    src0: Option<V>,
    /// Compute code that reads other lanes: thread ids follow the host
    /// lanes, so lane n is console lane n.
    console_lanes: bool,
    /// Mesh: the thread index in the group (made in the entry block).
    flat: Option<V>,
    /// Mesh: IR blocks whose `s_barrier` is left out.
    no_barrier: HashSet<usize>,
    /// IR blocks whose `s_barrier` not every lane is sure to reach (a lane
    /// branch lies between the entry and the block, or the program has a
    /// loop a lane can be cut out of): the barrier there keeps its fences
    /// and does not wait for the group ([`super::group_sync`]).
    fence_only: HashSet<usize>,
    /// The title's barriers that wait for the group.
    title_waits: HashSet<u32>,
    /// Program-allocated LDS dwords before host-private `exchange`/`halves` slots are appended.
    program_lds_dwords: u32,
    /// Minimal CFG-placed group barriers for a console wave64 shader split across host waves
    /// (`compute_split_lds_plan`): only placed at conflicting RAW/WAR/atomic LDS transitions.
    split_lds: Option<SplitLdsPlan>,
    /// DXIL `(block, barrier_inst)` records emitted by [`Self::lds_meeting`] for post-exchange
    /// redundant barrier pruning.
    split_lds_barriers: Vec<(usize, u32)>,
    /// Host-private `@lds` access instruction IDs (`wave_base` init/atomic and cross-half
    /// exchange stores/loads) excluded from program-LDS conflict checks.
    non_program_lds: HashSet<u32>,
    /// Per `(dxil_block, guard_i1)` memoized `(any_i1, lane_i32)` for guarded `first_live_lane`.
    first_lane_guard: HashMap<(usize, V), (V, V)>,
    /// Per `(dxil_block, any_i1)` memoized `zext i1 any to i32` for cross-half guarded first-lane.
    zext_guard: HashMap<(usize, V), V>,
    /// Single-wave/intra-wave LDS without `s_barrier` between write and read: emit TGSM
    /// memory fences (`dx.op.barrier(80, 8)`) so DXIL/Intel IGC cannot hoist LDS loads
    /// across lane branches or reorder async SLM writes past subsequent reads.
    intra_wave_lds: bool,
    /// Per-block LDS fence state for [`Self::intra_wave_lds`].
    lds_fence: LdsFenceState,
    /// A console wave64 program run as two host waves of 32 that exchange through LDS.
    exchange: Option<ExchangePlan>,
    /// Wave-size-agnostic 1-dword group-LDS `any` mode for 1-console-wave (`<=64`)
    /// Wave64 compute shaders with zero program LDS and only group-wide `any` + quad ops:
    /// `(lds_slot, all_lane_blocks, needs_trailing_release)`.
    group_any_lds: Option<(u32, Vec<bool>, bool)>,
    /// Cross-half exchange sites emitted during lowering for post-lowering
    /// ping-pong bank assignment and race-free trailing barrier elimination.
    exchanges: Vec<super::bitcode::opt::ExchangeSite>,
    /// With `exchange`: nothing is exchanged, each host wave acts as a wave
    /// of its own ([`with_local_waves`]).
    local: bool,
    /// The instruction being lowered may read a lane mask as a number under
    /// `local` (a bit count, a first set bit, `v_mbcnt`).
    local_ok: bool,
    /// With `local`: every mask read and lane read is taken per host wave
    /// ([`with_local_waves_any`]).
    local_any: bool,
    /// With `exchange`: VGPR values every lane holds alike ([`Self::compute_uniform_sets`]);
    /// a first-lane read of one needs nothing from the other host wave.
    uniform: HashSet<Value>,
    /// With `exchange`: SGPR/SCC values positively proven wave64-uniform across all 64 lanes
    /// ([`Self::compute_uniform_sets`]).
    scalar_uniform: HashSet<Value>,
    /// With `exchange`: the wave ORs that only steer a loop over each lane's own bits, which
    /// a host wave takes over its own lanes wherever they stand ([`super::own_bits`]).
    own_bits: super::own_bits::OwnBits,
    /// The console lane (0..63) of this thread, made in the entry block.
    clane: Option<V>,
    /// The first exchange dword of this thread's console wave ([`Self::exchange_pair`]).
    pair: Option<V>,
    /// A console wave64 program in host waves of 32: the LDS dword counting the console threads
    /// handed to host waves (`wave_base`), and the base made in the entry block.
    halves: Option<u32>,
    wave_base: Option<V>,
    wave_info: Option<(V, V)>,
    /// Vertex and mesh outputs holding 16-bit values: row, whether two per
    /// dword, and the row packed after it.
    half_outputs: HashMap<u8, (bool, Option<u8>)>,
    /// How lane masks become data.
    mask_data: MaskData,
    /// A console wave32 pixel or vertex program on a host that may run it in waves of 64 (AMD):
    /// each 32-lane half of a host wave is a console wave of its own. Ballots, lane numbers from
    /// masks, `v_mbcnt` and lane reads are taken per half; without this the upper half saw the
    /// lower half's mask (a scalarized loop left early, a test of "no lane" true).
    // Whole-wave reductions and sum prefixes are taken per half too (two host reductions).
    half_waves: bool,
    /// The instruction being lowered may read lane masks as data.
    mask_ok: bool,
    /// Ballots of masks read as data, by low dword: (low, high).
    ballots: HashMap<Value, (V, V)>,
    /// Masks whose ballot is being built: a mask whose lane bit needs its
    /// own value as a number (an opaque mask keyed by a dword it shares
    /// with another) would otherwise recurse until the stack overflows.
    balloting: HashSet<Value>,
    /// Block writing each value.
    def_block: HashMap<Value, usize>,
    /// IR block being lowered.
    cur_ir: usize,
    /// Whole-wave sections by block and start index.
    sections: HashMap<usize, HashMap<usize, super::wave::Section>>,
    /// Values written in a section that code outside it reads.
    section_out: HashSet<Value>,
    /// The program's constant table (the code from the first byte read
    /// through `s_getpc_b64` on): global, first byte, dwords.
    code_table: Option<(V, u32, u32)>,
    /// Loop headers' iteration counters (see [`LOOP_LIMIT`]): the phi by
    /// IR block, and its incoming (value, DXIL block) pairs.
    counters: HashMap<usize, (V, Vec<(V, usize)>)>,
    /// Immediate dominator per IR block (`usize::MAX` if unreachable), and
    /// entry IR block index, used to hoist `LOOP_LIMIT` checks off
    /// single-predecessor `LaneExit::Jump` backedge latches onto the
    /// predecessor's `LaneExit::Branch` so capped lanes take the normal loop
    /// exit instead of `abort_block` (avoiding post-loop barrier deadlocks).
    idom: Vec<usize>,
    entry_ir: usize,
    /// Single-predecessor `LaneExit::Jump` backedge latches whose iteration
    /// count was already checked in their sole predecessor: maps
    /// `latch_ir -> (header_ir, next_counter_value)`.
    deferred_backedge: HashMap<usize, (usize, V)>,
    /// Thread-local `i32*` counter (from an entry-block `[1 x i32]` `alloca`)
    /// enforcing a cumulative iteration budget across nested pixel-shader loops.
    pixel_budget: Option<V>,
    /// The block a loop stopped by [`LOOP_LIMIT`] leaves the program from.
    abort: Option<usize>,
    /// Active compute-shader coalesced `if (guard)` region: instructions whose
    /// IR guard equals this `Bool` run only on active lanes and emit direct
    /// writes without per-instruction guard `select`s.
    active_guard: Option<Bool>,
    /// Per SSA `Value`, its last reading instruction index within its defining
    /// IR block, or `usize::MAX` if read in another block, phi, or metadata.
    value_max_use: HashMap<Value, usize>,
    /// Memoized `(r_lo, r_hi)` results of [`Self::active_f64_sum`] so low and high
    /// words share one wave reduction and one cross-half exchange.
    f64_sums: HashMap<(usize, Value, Value, Value), (V, V)>,
    /// Exact `f32` bit representations of integer-valued `(lo, hi)` `f64` wave sums
    /// (`0..=64`), letting `v_cvt_f32_f64` bypass 60-op software bit unpacking.
    f64_exact_f32: HashMap<(V, V), V>,
    /// Cached wave64 `any(b)` results across `wave_wide` and `scc_some`, keyed by
    /// canonical BDD `Bool` with `(def_ir, def_dxil, result_i1)` for dominance reuse.
    wave64_any: HashMap<Bool, Vec<(usize, usize, V)>>,
    /// Cached wave64 cross-half ballot `(lo, hi)` results in `mask_dword`, keyed by
    /// canonical BDD `Bool` with `(def_ir, def_dxil, (lo, hi))` for dominance reuse.
    wave64_ballots: HashMap<Bool, Vec<(usize, usize, (V, V))>>,
    /// Nesting depth of `begin_guarded`..`end_guarded` conditional diamonds inside
    /// the current IR block (`0` means `self.cur` is on the block's unconditional spine).
    guard_depth: u32,
    /// Per reachable IR block, `(guard, expect_true)` facts proven to hold on at
    /// least one lane of the 64-lane console wave (`waveAnyTrue(guard == expect_true)`)
    /// via dominating wave-wide or `scc_some` branch edges.
    known_some: Vec<Vec<(Bool, bool)>>,
    /// VGPR IR values proven wave64-uniform on every lane where their guard `Bool`
    /// holds (in all-lanes wave64-emulated compute blocks).
    guarded_uniform_plan: HashMap<Value, Bool>,
    /// Unconditional wave64-uniform DXIL `i32` mirror for each IR `Value` in
    /// [`Self::guarded_uniform_plan`] (pre-select RHS or companion scalar phi).
    guarded_uniform_val: HashMap<Value, V>,
    /// Companion wave64-uniform phis `(dxil_phi, ir_block, phi_idx)` filled in
    /// [`Self::fill_phis`].
    uniform_phis: Vec<(V, usize, usize)>,
    /// `v_cmp` low-dword values whose unguarded [`Atom::Lane`] comparison result is
    /// unconditionally wave64-uniform across all 64 lanes.
    uniform_lane_atoms: HashSet<Value>,
    /// Unconditional spine DXIL `i1` values for [`Self::uniform_lane_atoms`].
    uniform_lane_val: HashMap<Value, V>,
    /// 32-bit `v_cmp` low-dword values whose unguarded comparison equals a companion
    /// wave64-uniform `i1` whenever their guard `Bool` holds.
    guarded_uniform_cmp_plan: HashMap<Value, Bool>,
    /// Companion unconditional wave64-uniform DXIL `i1` values for
    /// [`Self::guarded_uniform_cmp_plan`].
    guarded_uniform_cmp_val: HashMap<Value, V>,
    /// Scoped flag enabled while lowering a single-write guarded-uniform VALU so
    /// guarded-uniform VGPR source operands read their unconditional uniform mirrors.
    use_guarded_uniform: bool,
    /// Values proven made of wave-uniform scalars (`VICTORY_MADE_SCALARS=1`, `made.rs`).
    scalars: super::made::Made,
    free: HashMap<Value, V>,
    free_bits: HashSet<Value>,
    free_phis: Vec<(V, usize, usize)>,
    free_on: bool,
    /// Whether the last [`Self::memory`] lookup hit a mapped page (`copy != 0`).
    page_there: Option<V>,
    /// Compute shader wave-size telemetry recorded when emission completes.
    wave_telemetry: Option<WaveTelemetry>,
    /// `local=true` Wave64 shader unpinned to variable host wave width (SIMD8/16/32).
    local_var_wave: bool,
    /// Native Wave32 shader unpinned via wave-size-agnostic allocation idiom.
    w32_var_wave: bool,
}

/// Iterations after which a loop is left (per entry into it), unless
/// [`super::loop_limit`] says otherwise. The console runs a loop as long as
/// its data says; data the host has not mirrored yet (a null view reads
/// zeros) can make that four billion iterations, which hangs the host GPU
/// until the driver resets it. A lane that reaches the limit leaves the
/// program as killed (a pixel discards).
// shortcut: a genuine loop of more iterations than this is cut short too.
pub(super) const LOOP_LIMIT: u32 = 1 << 20;

/// Lane masks read as numbers (`s_bcnt1`, `s_ff1`, `v_mbcnt`, scalar
/// compares, bit tests) are ballots of the lanes' booleans, taken where the
/// mask is written: structurisation's `active` masks hold only lanes that
/// reach that block, so the ballot misses none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskData {
    /// Compute: host lane n is console lane n (the program declares the
    /// console's wave size), so ballots are the console's masks bit for bit
    /// and any use is exact.
    Console,
    /// Pixel and vertex programs: ballots over the host's wave, whatever its
    /// size. Only uses that mean the same on any wave are allowed: counts,
    /// the first lane, the count below a lane, equality (the HLSL wave
    /// operations the console compiler expands). Lane numbers stay host
    /// lanes throughout (`v_mbcnt`, `v_readlane` at a computed lane).
    Host,
    /// Mesh programs: their lanes and waves (LDS per console wave) are the
    /// console's but no host wave size can be declared.
    None,
}

/// What a value holding a lane mask read as a number stops with.
pub(super) const LANE_MASK: Why = "a lane mask read as data";
/// A mask with lanes outside EXEC where it is written, read as a number where the lanes that
/// run that block are not all of the wave.
pub(super) const MASK_ELSEWHERE: Why = "a lane mask holding lanes elsewhere read as data";

/// Instructions that read a lane mask (not EXEC implicitly, not a lane's
/// bit) as a number.
/// Per IR block: every lane of the wave that started the program runs it – no per-lane branch
/// separates it from the entry (it lies in no lane branch's region: the blocks reachable from
/// the branch that do not post-dominate it). None with an indirect exit (not followed).
fn all_lane_blocks(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions(st)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions. None with an indirect exit.
pub(super) fn lane_regions(st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // Blocks that can reach a program exit (`End`); a block trapped in an exitless
    // cycle has no real post-dominator so its `pdom` bitset must not filter anything out.
    let mut preds_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, s) in succ.iter().enumerate() {
        for &t in s {
            preds_of[t].push(b);
        }
    }
    let mut reaches_end = vec![false; n];
    let mut rev_stack: Vec<usize> = (0..n).filter(|&b| succ[b].is_empty()).collect();
    for &b in &rev_stack {
        reaches_end[b] = true;
    }
    while let Some(b) = rev_stack.pop() {
        for &p in &preds_of[b] {
            if !reaches_end[p] {
                reaches_end[p] = true;
                rev_stack.push(p);
            }
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n)
        .map(|b| {
            if succ[b].is_empty() {
                let mut v = vec![0; words];
                v[b / 64] |= 1 << (b % 64);
                v
            } else {
                full.clone()
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if succ[b].is_empty() || !reaches_end[b] {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ[b] {
                if !reaches_end[t] {
                    continue;
                }
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut regions = Vec::new();
    for (d, e) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *e else { continue };
        if st.wide.contains(&d) || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))) {
            continue; // a wave-wide or uniform branch: all lanes go the same way
        }
        // Blocks reachable from the lane branch that do not strictly post-dominate it.
        // Using strict post-dominance (`b != d`) ensures that when `d` is a divergent loop
        // exit/latch reachable from its own successors, `d` itself is included in the region
        // (on iteration 2+ only the lanes that stayed in the loop execute `d`, so no group
        // barrier or cross-wave exchange may be placed inside `d`).
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = succ[d].clone();
        while let Some(b) = stack.pop() {
            if seen[b] || (b != d && reaches_end[d] && pdom[d][b / 64] >> (b % 64) & 1 == 1) {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        regions.push((d, seen));
    }
    Some(regions)
}

/// The per-lane branches (by block) whose regions hold a block of `needs` (blocks where two
/// host waves must meet, [`take_needs`]): the ones to take wave-wide
/// ([`crate::structure::structure_wide`]) so that every lane runs those blocks. None if one
/// of them is a branch whose wave-wide meaning is not known ([`Structured::wave_any`]).
pub(super) fn branches_around(st: &Structured, needs: &[usize]) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for (d, region) in lane_regions(st)? {
        if needs.iter().any(|&b| region.get(b).copied().unwrap_or(false)) {
            st.wave_any.get(d).copied().flatten()?;
            out.push(d);
        }
    }
    Some(out)
}

/// Whether a refusal is of code that needs every lane of the wave where it stands (two host
/// waves meeting there), which the other forms of the program may give it.
pub(super) fn needs_every_lane(what: &str) -> bool {
    what.ends_with("where not every lane runs") || what == MASK_ELSEWHERE
}

/// The blocks where the last lowering on this thread wanted every lane and did not have it
/// (its "... where not every lane runs" refusals), which it forgets.
pub(super) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

/// Recursively checks whether a descriptor [`Source`] is guaranteed wave64-uniform across
/// both 32-lane halves (no per-lane selection/fetch, no waterfall/coherent load, no
/// dynamic/raw-memory non-uniform index, and no non-`all_lanes` phi join).
#[allow(clippy::too_many_arguments)]
fn source_is_wave64_uniform(
    src: &Source,
    p: &Program,
    st: &Structured,
    all: Option<&[bool]>,
    res: &Resources,
    scalar_map: &HashMap<Site, Address>,
    scalar_uniform: &HashSet<Value>,
    block: &[Option<usize>],
) -> bool {
    match src {
        Source::Constant(_) => true,
        Source::Loaded { load, .. } => {
            if res.waterfall.loads.contains(load) {
                return false;
            }
            let (lb, li) = *load;
            if let Some(a) = all
                && !a.get(lb).copied().unwrap_or(false)
            {
                return false;
            }
            let inst = &p.blocks[lb].insts[li];
            if let Fields::Smem { cache, .. } = &inst.fields
                && cache.glc
            {
                return false;
            }
            scalar_map.get(load).is_some_and(|addr| {
                if addr.param != crate::resource::MEMORY {
                    addr.dynamic
                        .is_none_or(|dv| scalar_uniform.contains(&dv))
                } else {
                    matches!(&inst.fields, Fields::Smem { cache, .. } if !cache.glc)
                        && !inst.name().contains("store")
                        && !inst.name().contains("atomic")
                        && inst.reads.iter().all(|&(r, rv)| {
                            matches!(r, Reg::S(_) | Reg::Scc)
                                && !st.masks.contains_key(&rv)
                                && !st.highs.contains_key(&rv)
                                && scalar_uniform.contains(&rv)
                        })
                }
            })
        }
        Source::Built { address, .. } => {
            address.param != crate::resource::MEMORY
                && address
                    .dynamic
                    .is_none_or(|dv| scalar_uniform.contains(&dv))
        }
        Source::Phi {
            block: pb,
            args,
        } => {
            all.is_none_or(|a| a.get(*pb).copied().unwrap_or(false))
                && p.blocks[*pb]
                    .preds
                    .iter()
                    .enumerate()
                    .filter(|&(_, &q)| block.get(q).copied().flatten().is_some())
                    .all(|(n, &q)| {
                        all.is_none_or(|a| a.get(q).copied().unwrap_or(false))
                            && args.get(n).is_some_and(|a| {
                                source_is_wave64_uniform(
                                    a,
                                    p,
                                    st,
                                    all,
                                    res,
                                    scalar_map,
                                    scalar_uniform,
                                    block,
                                )
                            })
                    })
        }
        Source::Select { scc, args } => {
            scalar_uniform.contains(scc)
                && args.iter().all(|a| {
                    source_is_wave64_uniform(a, p, st, all, res, scalar_map, scalar_uniform, block)
                })
        }
        Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => false,
    }
}

/// What a register value holds, for [`wave_local`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wave {
    /// Nothing that depends on how the threads are divided into waves.
    Plain,
    /// The number of the wave's first lane in a mask (`s_ff1`).
    First,
    /// A reduction over the wave's lanes: a count, a sum, a minimum...
    Total(super::wave::Op),
    /// A count or sum over the lanes below this one.
    Prefix,
    /// Derived from what a first-lane atomic returned: the slots the wave reserved.
    Base,
    /// A mix the idiom does not make.
    Mixed,
}

/// Whether a console wave64 program may run with each host wave as a wave of its own
/// ([`with_local_waves`]): its wave-wide values are used only as the allocation idiom uses
/// them, which does not care how the threads are divided into waves. A first-lane number only
/// picks the first lane; a count or sum only goes into that lane's atomic on a shared counter;
/// a prefix only goes onto the base that atomic returned; the first lane does nothing else.
/// Anything else done with them takes one wave to be the whole thread group (a tile's result,
/// say) and is refused, with the offset and what was found.
/// Lane masks read as numbers by other instructions and lane reads outside whole-wave sections
/// are stopped by the lowering itself.
// shortcut: `v_readfirstlane` of a value that differs between lanes is taken as it is (this
// host wave's first lane), and a guarded write of a plain value over a wave-dependent one is
// the only mix of old and new lanes that is looked at.
pub(super) fn wave_local(p: &Program, st: &Structured) -> Result<(), (usize, &'static str)> {
    use super::wave::{Op, Shape};
    const FIRST: Why = "a wave's first-lane number used as data";
    const TOTAL: Why = "a count or sum over the wave used as data";
    const PREFIX: Why = "a count or sum over the lanes below used without a reserved base";
    const MIXED: Why = "a value that depends on the wave on some paths only";
    const EFFECT: Why = "a write by the wave's first lane other than its reservation";
    fn of(kind: &HashMap<Value, Wave>, v: Option<Value>) -> Wave {
        v.and_then(|v| kind.get(&v).copied()).unwrap_or(Wave::Plain)
    }
    fn put(kind: &mut HashMap<Value, Wave>, v: Value, k: Wave) {
        if k == Wave::Plain {
            kind.remove(&v);
        } else {
            kind.insert(v, k);
        }
    }
    let wild = |k: Wave| !matches!(k, Wave::Plain | Wave::Base);
    let why = |k: Wave| match k {
        Wave::First => FIRST,
        Wave::Total(_) => TOTAL,
        Wave::Prefix => PREFIX,
        _ => MIXED,
    };
    // a mask (by its low dword) under which only a wave's first lane runs
    let first_mask = |firsts: &HashSet<Value>, m: Option<Value>| {
        m.and_then(|m| st.masks.get(&m)).is_some_and(|&b| {
            st.bools
                .support(b)
                .iter()
                .any(|a| matches!(a, Atom::Lane(v) if firsts.contains(v)))
        })
    };
    // One instruction outside a section: the kind of what it writes, and whether it is a
    // first lane's reservation.
    let step = |inst: &Inst, kind: &HashMap<Value, Wave>, firsts: &mut HashSet<Value>| -> Result<(Wave, bool), Why> {
        let name = inst.name();
        let val = |op: &Operand| match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
            _ => None,
        };
        let ops: Vec<Operand> = match &inst.fields {
            Fields::Valu(v) => v.src.clone(),
            Fields::Sop { dst, src, .. } => {
                let mut o = src.clone();
                if matches!(name, "s_addk_i32" | "s_mulk_i32") {
                    o.extend(dst.iter().copied());
                }
                o
            }
            Fields::Buffer { data, .. } if name.contains("_atomic_") || name.contains("_store_") => {
                data.iter().copied().collect()
            }
            _ => Vec::new(),
        };
        let kinds: Vec<Wave> = ops.iter().map(|o| of(kind, val(o))).collect();
        // Everything else it reads (addresses, descriptors, SCC, the high dwords of wide
        // operands) must not depend on the wave. Not EXEC, and not the old value of a VGPR it
        // writes, which only the lanes outside EXEC keep.
        let named: Vec<Value> = ops.iter().filter_map(&val).collect();
        for &(r, v) in &inst.reads {
            let kept = matches!(r, Reg::V(_)) && inst.writes.iter().any(|w| w.0 == r);
            if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || kept || named.contains(&v) {
                continue;
            }
            let k = of(kind, Some(v));
            if wild(k) {
                return Err(why(k));
            }
        }
        let w = kinds.iter().copied().find(|&k| wild(k)).unwrap_or(Wave::Mixed);
        let sum = |k: Wave| k == Wave::Total(Op::AddU);
        let is_mask = |o: &Operand| {
            val(o).is_some_and(|v| st.masks.contains_key(&v) || st.highs.contains_key(&v))
        };
        let mut reserved = false;
        let out = match (name, &kinds[..]) {
            ("s_ff1_i32_b64" | "s_ff1_i32_b32", _) if ops.first().is_some_and(is_mask) => Wave::First,
            ("s_bcnt1_i32_b64" | "s_bcnt1_i32_b32", _) if ops.first().is_some_and(is_mask) => {
                Wave::Total(Op::AddU)
            }
            // bits of a mask below the lane; with -1 for the mask, the lane's number
            ("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32", [_, b]) => {
                match (matches!(ops[0], Operand::Scalar { .. }), *b) {
                    (_, Wave::Prefix) | (true, Wave::Plain | Wave::Base) => Wave::Prefix,
                    (false, Wave::Plain | Wave::Base) => Wave::Plain,
                    (_, k) => return Err(why(k)),
                }
            }
            // nothing wave-dependent goes in; what derives from a reserved base stays marked
            _ if !kinds.iter().any(|&k| wild(k)) => {
                let derives = matches!(inst.fields, Fields::Valu(_) | Fields::Sop { .. });
                if derives && kinds.contains(&Wave::Base) { Wave::Base } else { Wave::Plain }
            }
            ("v_mov_b32" | "s_mov_b32", [k]) => *k,
            ("v_cmp_eq_i32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmpx_eq_u32", [a, b]) => {
                // the lane whose own number is the first lane's
                let lane = match (*a, *b) {
                    (Wave::First, k) if !wild(k) => &ops[1],
                    (k, Wave::First) if !wild(k) => &ops[0],
                    _ => return Err(why(w)),
                };
                if !matches!(lane, Operand::Vector { .. }) {
                    return Err(FIRST);
                }
                let mask = match &inst.fields {
                    _ if name.starts_with("v_cmpx") => inst.write(Reg::S(EXEC)),
                    Fields::Valu(v) => match v.dst {
                        Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(code)),
                        _ => None,
                    },
                    _ => None,
                };
                firsts.extend(mask);
                Wave::Plain
            }
            ("v_add_nc_u32" | "s_add_i32", [a, b]) => match (*a, *b) {
                (Wave::Prefix, Wave::Base) | (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain | Wave::Prefix) | (Wave::Plain, Wave::Prefix) => Wave::Prefix,
                (x, y) if sum(x) && sum(y) => x,
                _ => return Err(why(w)),
            },
            ("v_sub_nc_u32" | "s_sub_i32", [a, b]) => match (*a, *b) {
                (Wave::Base, Wave::Prefix) => Wave::Base,
                (Wave::Prefix, Wave::Plain) => Wave::Prefix,
                (Wave::Plain, y) if sum(y) && matches!(ops[0], Operand::Const(128)) => y,
                _ => return Err(why(w)),
            },
            ("s_mul_i32" | "v_mul_lo_u32" | "v_mul_u32_u24", [a, b]) => match (*a, *b) {
                (x, Wave::Plain) | (Wave::Plain, x) if sum(x) || x == Wave::Prefix => x,
                _ => return Err(why(w)),
            },
            ("s_lshl_b32", [x, Wave::Plain]) | ("v_lshlrev_b32", [Wave::Plain, x])
                if sum(*x) || *x == Wave::Prefix =>
            {
                *x
            }
            ("v_lshl_add_u32", [Wave::Prefix, Wave::Plain, c]) if !wild(*c) => {
                if *c == Wave::Base { Wave::Base } else { Wave::Prefix }
            }
            // the reservation: the first lane adds its wave's total to a shared counter
            (_, [Wave::Total(op)]) if name.contains("_atomic_") => {
                let want = match op {
                    Op::AddU => "buffer_atomic_add",
                    Op::MinU => "buffer_atomic_umin",
                    Op::MaxU => "buffer_atomic_umax",
                    Op::MinI => "buffer_atomic_smin",
                    Op::MaxI => "buffer_atomic_smax",
                    Op::Or => "buffer_atomic_or",
                    Op::And => "buffer_atomic_and",
                    Op::Xor => "buffer_atomic_xor",
                    _ => "",
                };
                if name != want || !first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err(TOTAL);
                }
                reserved = true;
                Wave::Base
            }
            _ => return Err(why(w)),
        };
        Ok((out, reserved))
    };
    let sections: Vec<_> = (0..p.blocks.len()).map(|b| super::wave::sections(p, b)).collect();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let pass = |kind: &mut HashMap<Value, Wave>, firsts: &mut HashSet<Value>, check: bool| -> Result<(), (usize, Why)> {
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                let mut k = Wave::Plain;
                for (n, &a) in phi.args.iter().enumerate() {
                    let x = of(kind, Some(a));
                    k = match (k, x) {
                        _ if n == 0 => x,
                        (k, x) if k == x => k,
                        (Wave::Plain, m @ (Wave::Base | Wave::Prefix))
                        | (m @ (Wave::Base | Wave::Prefix), Wave::Plain) => m,
                        _ => Wave::Mixed,
                    };
                }
                put(kind, phi.value, k);
            }
            for (i, inst) in block.insts.iter().enumerate() {
                // inside a whole-wave section: what the simulation found each value to be
                if let Some((_, sec)) = sections[b].iter().find(|(s, sec)| i > **s && i < sec.end) {
                    for &(_, w) in &inst.writes {
                        let k = match sec.shapes.get(&w) {
                            None => Wave::Mixed,
                            Some(&Shape::K(_)) => Wave::Plain,
                            Some(&Shape::Value(v)) => of(kind, Some(v)),
                            Some(&Shape::Masked(src, _, _)) => of(kind, Some(src)),
                            Some(&Shape::Active(op, src, mask, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Total(op),
                                // the first lane's own sum of a total is that total
                                Wave::Total(o) if o == op && first_mask(firsts, Some(mask)) => Wave::Total(op),
                                _ => Wave::Mixed,
                            },
                            Some(&Shape::Prefix(Op::AddU, src, mask, _, _)) => match of(kind, Some(src)) {
                                Wave::Plain | Wave::Base => Wave::Prefix,
                                Wave::Total(Op::AddU) if first_mask(firsts, Some(mask)) => Wave::Prefix,
                                _ => Wave::Mixed,
                            },
                            Some(_) => Wave::Mixed,
                        };
                        put(kind, w, k);
                    }
                    continue;
                }
                let name = inst.name();
                if name.starts_with("s_cbranch") {
                    continue; // with the block's exit, below
                }
                let (k, reserved) = match step(inst, kind, firsts) {
                    Ok(r) => r,
                    Err(why) if check => return Err((inst.machine.offset, why)),
                    Err(_) => (Wave::Mixed, false),
                };
                // the same test as `Lower::inst`'s `effect`
                let effect = matches!(inst.fields, Fields::Exp { .. })
                    || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
                    || name.contains("store")
                    || name.contains("atomic")
                    || matches!(inst.fields, Fields::Ds { .. })
                        && !(name.starts_with("ds_read")
                            || name.starts_with("ds_swizzle")
                            || name.contains("permute"));
                if check && effect && !reserved && first_mask(firsts, inst.read(Reg::S(EXEC))) {
                    return Err((inst.machine.offset, EFFECT));
                }
                let guarded = st.guards[b][i].is_some();
                for &(r, w) in &inst.writes {
                    let mut kw = match r {
                        // "some lane is counted" keeps the count's kind; any other SCC is one bit of data
                        Reg::Scc if !name.starts_with("s_bcnt1") => {
                            if wild(k) { Wave::Mixed } else { Wave::Plain }
                        }
                        _ => k,
                    };
                    // a guarded write leaves the old value in the lanes outside EXEC
                    if guarded
                        && matches!(r, Reg::V(_))
                        && kw == Wave::Plain
                        && matches!(of(kind, inst.read(r)), Wave::First | Wave::Total(_) | Wave::Prefix)
                    {
                        kw = Wave::Mixed;
                    }
                    put(kind, w, kw);
                }
            }
            // a branch on "some lane is counted": fine where the structure made it the lane's
            // own bit (the mask is EXEC under a scalar condition)
            if check
                && let Some(last) = block.insts.last()
                && last.name().starts_with("s_cbranch_scc")
                && let Some(scc) = last.read(Reg::Scc)
                && wild(of(kind, Some(scc)))
            {
                let own = matches!(st.exits[b], LaneExit::Branch { when, .. }
                    if !st.bools.support(when).iter().any(|a| matches!(a, Atom::Uniform(v) if *v == scc)));
                if !own {
                    return Err((last.machine.offset, TOTAL));
                }
            }
        }
        Ok(())
    };
    let mut kind: HashMap<Value, Wave> = HashMap::new();
    let mut firsts: HashSet<Value> = HashSet::new();
    // to a fixpoint (values carried around loops), then once more to say what is wrong
    let mut settled = false;
    for _ in 0..16 {
        let before = (kind.clone(), firsts.len());
        pass(&mut kind, &mut firsts, false)?;
        if (&before.0, before.1) == (&kind, firsts.len()) {
            settled = true;
            break;
        }
    }
    if !settled {
        return Err((0, MIXED));
    }
    pass(&mut kind, &mut firsts, true)
}

/// The mode of a group barrier the translation adds (host waves meeting):
/// a wait for the group with a shared-memory fence; the fence alone with
/// `VICTORY_GROUP_SYNC=0` ([`super::group_sync`]).
fn meeting_mode() -> u32 {
    if super::group_sync() == 0 { 8 } else { 1 | 8 }
}

/// LDS accesses of a console wave run as two host waves, where some sit in blocks that only
/// some lanes run (`all` is [`all_lane_blocks`]): per IR block, whether the host waves meet (a
/// group barrier) at its start and before its exit. `None` if barriers cannot keep the
/// console's order.
///
/// The console runs the wave's lanes in step, so an LDS write is seen by every later read. Two
/// host waves keep that order if they meet between any two accesses of which one writes. A
/// barrier must be run by every thread, so it cannot stand in a lane branch's region; but
/// every way into and out of such a region passes a block all lanes run, and the waves meet
/// there: before the exit of an all-lane block into a region with LDS accesses, and at the
/// start of an all-lane block entered from one. Accesses in all-lane blocks get their own
/// barrier as before. What that cannot order is a write and a read inside one region (blocks
/// joined without an all-lane block between them): refused.
/// shortcut: two writes in one region are taken not to hit the same dword from both halves.
const LDS_READ: u8 = 1;
const LDS_WRITE: u8 = 2;
const LDS_ATOMIC: u8 = 4;

fn lds_access_mask(i: &Inst) -> u8 {
    match lds_mem_access(i) {
        Some((true, false)) => LDS_READ,
        Some((false, true)) => LDS_WRITE,
        Some((true, true)) => LDS_ATOMIC,
        _ => 0,
    }
}

#[inline]
fn lds_conflicts(prev: u8, cur: u8) -> bool {
    (prev & LDS_WRITE != 0 && cur & (LDS_READ | LDS_ATOMIC) != 0)
        || (prev & LDS_READ != 0 && cur & (LDS_WRITE | LDS_ATOMIC) != 0)
        || (prev & LDS_ATOMIC != 0 && cur & (LDS_READ | LDS_WRITE) != 0)
}

struct SplitLdsPlan {
    block_entry: Vec<bool>,
    block_exit: Vec<bool>,
    before_inst: HashSet<(usize, usize)>,
}

/// Validates that no divergent (`!all[b]`) connected region contains conflicting LDS
/// accesses (e.g. both reads and writes without an all-lane reconvergence point).
fn lds_regions_valid(p: &crate::ir::Program, st: &Structured, all: &[bool]) -> bool {
    let n = st.exits.len().min(p.blocks.len());
    let mut region: Vec<usize> = (0..n).collect();
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        if all[b] {
            continue;
        }
        let mut join = |t: usize| {
            if t < n && !all[t] {
                let (x, y) = (find(&mut region, b), find(&mut region, t));
                region[x] = y;
            }
        };
        match st.exits[b] {
            LaneExit::Jump(t) => join(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                join(taken);
                join(not_taken);
            }
            LaneExit::End | LaneExit::Indirect => {}
        }
    }
    let mut mask = vec![0u8; n];
    for (b, block) in p.blocks.iter().enumerate().take(n) {
        if all[b] {
            continue;
        }
        let r = find(&mut region, b);
        for i in &block.insts {
            mask[r] |= lds_access_mask(i);
        }
    }
    // Divergent regions with `ds_add*` + `ds_write*` (append/compaction to disjoint slots)
    // are valid without an intra-region barrier; only mixing `ds_read*` with writes/atomics
    // in the same divergent region can observe unsynchronized cross-half LDS state.
    !(0..n).any(|r| (mask[r] & LDS_READ) != 0 && (mask[r] & (LDS_WRITE | LDS_ATOMIC)) != 0)
}

/// Computes minimal deadlock-free group-barrier placement for a Wave64 shader with LDS
/// split across Wave32/SIMD16 host waves. Places `lds_meeting()` only in `all[b]` blocks
/// at actual RAW/WAR/atomic transitions and hoists loop-entry conflicts out of read-only
/// inner loops (e.g. `CS_SmallMatMul*`). Shaders already synchronized by `s_barrier` get
/// zero extra barriers.
fn compute_split_lds_plan(
    p: &crate::ir::Program,
    st: &Structured,
    all: &[bool],
    no_barrier: &HashSet<usize>,
    fence_only: &HashSet<usize>,
) -> SplitLdsPlan {
    let n = st.exits.len().min(p.blocks.len());
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in 0..n {
        let mut add = |t: usize| {
            if t < n {
                succ[b].push(t);
                preds[t].push(b);
            }
        };
        match st.exits[b] {
            LaneExit::Jump(t) => add(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                add(taken);
                if not_taken != taken {
                    add(not_taken);
                }
            }
            LaneExit::End | LaneExit::Indirect => {}
        }
    }
    let mut region: Vec<usize> = (0..n).collect();
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        if !all[b] {
            for &t in &succ[b] {
                if !all[t] {
                    let (x, y) = (find(&mut region, b), find(&mut region, t));
                    region[x] = y;
                }
            }
        }
    }
    let mut region_access = vec![0u8; n];
    for (b, block) in p.blocks.iter().enumerate().take(n) {
        if !all[b] {
            let r = find(&mut region, b);
            for inst in &block.insts {
                region_access[r] |= lds_access_mask(inst);
            }
        }
    }
    let rpo: Vec<usize> = crate::ir::reverse_postorder(&p.blocks)
        .into_iter()
        .filter(|&b| b < n)
        .collect();
    let is_s_barrier = |b: usize, inst: &Inst| {
        inst.name() == "s_barrier"
            && !no_barrier.contains(&b)
            && (super::group_sync() != 1 || !fence_only.contains(&b))
    };
    let mut plan = SplitLdsPlan {
        block_entry: vec![false; n],
        block_exit: vec![false; n],
        before_inst: HashSet::new(),
    };
    loop {
        let mut in_state = vec![0u8; n];
        let mut out_state = vec![0u8; n];
        let mut work: Vec<usize> = rpo.iter().rev().copied().collect();
        let mut queued = vec![true; n];
        while let Some(b) = work.pop() {
            queued[b] = false;
            let mut s = if plan.block_entry[b] { 0 } else { in_state[b] };
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if is_s_barrier(b, inst) || plan.before_inst.contains(&(b, i)) {
                    s = 0;
                    continue;
                }
                s |= lds_access_mask(inst);
            }
            if plan.block_exit[b] {
                s = 0;
            }
            out_state[b] = s;
            for &t in &succ[b] {
                let merged = in_state[t] | s;
                if merged != in_state[t] {
                    in_state[t] = merged;
                    if !queued[t] {
                        queued[t] = true;
                        work.push(t);
                    }
                }
            }
        }
        let mut added = false;
        // 1. Place exit barriers on `all[b]` blocks before entering conflicting `!all[t]` regions.
        for &b in &rpo {
            if !all[b] || plan.block_exit[b] || out_state[b] == 0 {
                continue;
            }
            let conflicts_region = succ[b].iter().any(|&t| {
                !all[t] && lds_conflicts(out_state[b], region_access[find(&mut region, t)])
            });
            if conflicts_region {
                plan.block_exit[b] = true;
                added = true;
            }
        }
        if added {
            continue;
        }
        // 2. Resolve conflicts inside `all[b]` blocks, hoisting loop-entry conflicts out to
        //    conflicting `all[p]` predecessors when non-conflicting predecessors (e.g. read-only
        //    loop backedges) exist.
        'blocks: for &b in &rpo {
            if !all[b] {
                continue;
            }
            let mut s = if plan.block_entry[b] { 0 } else { in_state[b] };
            let mut seen_in_b = false;
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if is_s_barrier(b, inst) || plan.before_inst.contains(&(b, i)) {
                    s = 0;
                    seen_in_b = true;
                    continue;
                }
                let acc = lds_access_mask(inst);
                if acc == 0 {
                    continue;
                }
                if lds_conflicts(s, acc) {
                    if !seen_in_b && !plan.block_entry[b] {
                        let conflict_preds: Vec<usize> = preds[b]
                            .iter()
                            .copied()
                            .filter(|&pred| lds_conflicts(out_state[pred], acc))
                            .collect();
                        if !conflict_preds.is_empty()
                            && conflict_preds.len() < preds[b].len()
                            && conflict_preds.iter().all(|&pred| all[pred])
                        {
                            for pred in conflict_preds {
                                plan.block_exit[pred] = true;
                            }
                            added = true;
                            break 'blocks;
                        }
                    }
                    plan.before_inst.insert((b, i));
                    s = acc;
                    added = true;
                } else {
                    s |= acc;
                }
                seen_in_b = true;
            }
        }
        if !added {
            break;
        }
    }
    plan
}

/// Whether boolean expression `root` (following lane-mask phis) depends on a
/// constant or opaque lane mask bit.
fn bool_has_lane_constant(st: &Structured, root: Bool) -> bool {
    let mut work = vec![root];
    let (mut seen, mut joins) = (HashSet::new(), HashSet::new());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in st.bools.support(g) {
            match a {
                Atom::Opaque(_) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(edges) = st.phi_masks.get(&id) {
                        work.extend(edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Masks held as numbers or constant lane sets in guards or lane branches: the lane tests its
/// own bit by its console lane.
fn lane_constant_masks(st: &Structured) -> bool {
    let whens = st.exits.iter().filter_map(|e| match *e {
        LaneExit::Branch { when, .. } => Some(when),
        _ => None,
    });
    let mut work: Vec<Bool> = st.guards.iter().flatten().flatten().copied().chain(whens).collect();
    // Through lane-mask joins too: an edge that brings a number or a constant lane set needs
    // the lane's own bit of it.
    let (mut seen, mut joins) = (HashSet::new(), HashSet::new());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in st.bools.support(g) {
            match a {
                Atom::Opaque(_) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(edges) = st.phi_masks.get(&id) {
                        work.extend(edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// The narrowest wave the host GPU runs (`WaveLaneCountMin`, e.g. 8 on Intel Arc A580; 0: unknown).
static HOST_MIN_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Sets the host GPU's `WaveLaneCountMin` (`D3D12_FEATURE_DATA_D3D12_OPTIONS1`).
pub fn set_host_min_wave(lanes: u32) {
    HOST_MIN_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

/// The host GPU's `WaveLaneCountMin` (0 if not probed).
pub fn host_min_wave() -> u32 {
    #[cfg(test)]
    if let Some(lanes) = TEST_HOST_MIN_WAVE.get() {
        return lanes;
    }
    HOST_MIN_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Policy controlling `[WaveSize(32)]` emission for compute shaders (`VICTORY_WAVE_SIZE_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WaveSizeMode {
    /// Static analysis + `WaveLaneCountMin` + post-opt pruning: omit `[WaveSize(32)]` on
    /// independent shaders so Intel IGC can select SIMD16/SIMD8 against GRF spilling.
    Auto = 0,
    /// A/B baseline: force `[WaveSize(32)]` on every compute shader (when supported by host).
    Force32 = 1,
    /// Pre-Phase-2 heuristic (`console_lanes || one_wave && lds_dwords > 0`) for A/B isolation.
    Legacy = 2,
}

fn parse_wave_size_mode(value: Option<&str>) -> WaveSizeMode {
    match value.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("force32" | "32" | "wave32") => WaveSizeMode::Force32,
        Some("legacy" | "old") => WaveSizeMode::Legacy,
        _ => WaveSizeMode::Auto,
    }
}

/// Active `[WaveSize]` emission mode (`VICTORY_WAVE_SIZE_MODE`: `auto` | `force32` | `legacy`).
pub fn wave_size_mode() -> WaveSizeMode {
    #[cfg(test)]
    if let Some(mode) = TEST_WAVE_SIZE_MODE.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<WaveSizeMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        parse_wave_size_mode(std::env::var("VICTORY_WAVE_SIZE_MODE").ok().as_deref())
    })
}

/// Whether wave-size-agnostic group lowering (1-dword group-LDS `any` for 1-wave
/// Wave64 shaders and Wave32 `WaveActiveBitOr` scalarized loops without `[WaveSize(32)]`)
/// is enabled (`VICTORY_WAVE_AGNOSTIC_GROUP`, default `1`; `0` disables for A/B).
pub fn wave_agnostic_group_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WAVE_AGNOSTIC_GROUP").is_none_or(|v| v != "0")
    })
}

/// Compute shader `[WaveSize]` emission counters: `[omitted, fixed32, fixed64]`.
static WAVE_SIZE_STATS: [std::sync::atomic::AtomicU64; 3] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

const WAVE_FLAG_OMITTED_GROUP_ANY: u32 = 1 << 0;
const WAVE_FLAG_OMITTED_SPLIT_LDS: u32 = 1 << 1;
const WAVE_FLAG_PIN_FORCE32: u32 = 1 << 2;
const WAVE_FLAG_PIN_LDS_ONLY: u32 = 1 << 3;
const WAVE_FLAG_PIN_LANES_ONLY: u32 = 1 << 4;
const WAVE_FLAG_PIN_BOTH: u32 = 1 << 5;
const WAVE_FLAG_EXCHANGE: u32 = 1 << 6;
const WAVE_FLAG_LOCAL_WAVES: u32 = 1 << 7;
const WAVE_FLAG_NATIVE_W64: u32 = 1 << 8;
const WAVE_FLAG_OMITTED_W32_AG: u32 = 1 << 9;
const WAVE_FLAG_OMITTED_MULTI_WAVE: u32 = 1 << 10;
const WAVE_FLAG_OMITTED_DCE: u32 = 1 << 11;
const WAVE_FLAG_OMITTED_LOCAL_VAR: u32 = 1 << 12;

const WAVE_CAUSE_MBCNT: u32 = 1 << 0;
const WAVE_CAUSE_LANE_RW: u32 = 1 << 1;
const WAVE_CAUSE_PERMUTE: u32 = 1 << 2;
const WAVE_CAUSE_MASK_DATA: u32 = 1 << 3;
const WAVE_CAUSE_CNDMASK: u32 = 1 << 4;
const WAVE_CAUSE_LANE_CONST: u32 = 1 << 5;
const WAVE_CAUSE_WIDE_BRANCH: u32 = 1 << 6;
const WAVE_CAUSE_INTRA_HALF: u32 = 1 << 7;
const WAVE_CAUSE_LDS_W32_BARRIERED: u32 = 1 << 8;
const WAVE_CAUSE_LDS_UNBARRIERED: u32 = 1 << 9;
const WAVE_CAUSE_LDS_W64_ONE_WAVE: u32 = 1 << 10;

static WAVE_PIN_STATS: [std::sync::atomic::AtomicU64; 24] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 24];

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WaveTelemetry {
    pub wave_size: Option<u32>,
    pub flags: u32,
    pub causes: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WaveSizeReport {
    pub omitted: u64,
    pub fixed32: u64,
    pub fixed64: u64,
    pub omitted_group_any: u64,
    pub omitted_split_lds: u64,
    pub omitted_w32_ag: u64,
    pub omitted_multi_wave: u64,
    pub omitted_local_var: u64,
    pub omitted_dce: u64,
    pub pin_force32: u64,
    pub pin_lds_only: u64,
    pub pin_lanes_only: u64,
    pub pin_both: u64,
    pub exchange: u64,
    pub local_waves: u64,
    pub native_w64: u64,
    pub cause_mbcnt: u64,
    pub cause_lane_rw: u64,
    pub cause_permute: u64,
    pub cause_mask_data: u64,
    pub cause_cndmask: u64,
    pub cause_lane_const: u64,
    pub cause_wide_branch: u64,
    pub cause_intra_half: u64,
    pub cause_lds_w32_barriered: u64,
    pub cause_lds_unbarriered: u64,
    pub cause_lds_w64_one_wave: u64,
}

impl std::fmt::Display for WaveSizeReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "omitted={} (group_any={}, split_lds={}, w32_ag={}, multi_wave={}, local_var={}, dce={}) fixed32={} fixed64={} native_w64={} [pin: lds_only={} lanes_only={} both={} force32={} | exch={} local={} | lanes: mbcnt={} lane_rw={} perm={} mask_data={} cndmask={} lane_const={} wide={} intra_half={} | lds: w32_bar={} unbar={} w64_1w={}]",
            self.omitted,
            self.omitted_group_any,
            self.omitted_split_lds,
            self.omitted_w32_ag,
            self.omitted_multi_wave,
            self.omitted_local_var,
            self.omitted_dce,
            self.fixed32,
            self.fixed64,
            self.native_w64,
            self.pin_lds_only,
            self.pin_lanes_only,
            self.pin_both,
            self.pin_force32,
            self.exchange,
            self.local_waves,
            self.cause_mbcnt,
            self.cause_lane_rw,
            self.cause_permute,
            self.cause_mask_data,
            self.cause_cndmask,
            self.cause_lane_const,
            self.cause_wide_branch,
            self.cause_intra_half,
            self.cause_lds_w32_barriered,
            self.cause_lds_unbarriered,
            self.cause_lds_w64_one_wave,
        )
    }
}

pub(super) fn record_wave_telemetry(t: WaveTelemetry) {
    let bucket = match t.wave_size {
        None => 0,
        Some(32) => 1,
        Some(_) => 2,
    };
    WAVE_SIZE_STATS[bucket].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    for bit in 0..13 {
        if t.flags & (1 << bit) != 0 {
            WAVE_PIN_STATS[bit].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if t.wave_size.is_some() {
        for bit in 0..11 {
            if t.causes & (1 << bit) != 0 {
                WAVE_PIN_STATS[13 + bit].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

/// Returns `[omitted, fixed32, fixed64]` counts of lowered compute shaders.
pub fn wave_size_stats() -> [u64; 3] {
    [
        WAVE_SIZE_STATS[0].load(std::sync::atomic::Ordering::Relaxed),
        WAVE_SIZE_STATS[1].load(std::sync::atomic::Ordering::Relaxed),
        WAVE_SIZE_STATS[2].load(std::sync::atomic::Ordering::Relaxed),
    ]
}

/// Returns detailed `[WaveSize]` emission and pin-reason counts for finalized compute shaders.
pub fn wave_size_report() -> WaveSizeReport {
    let s = wave_size_stats();
    let p = |i: usize| WAVE_PIN_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
    WaveSizeReport {
        omitted: s[0],
        fixed32: s[1],
        fixed64: s[2],
        omitted_group_any: p(0),
        omitted_split_lds: p(1),
        pin_force32: p(2),
        pin_lds_only: p(3),
        pin_lanes_only: p(4),
        pin_both: p(5),
        exchange: p(6),
        local_waves: p(7),
        native_w64: p(8),
        omitted_w32_ag: p(9),
        omitted_multi_wave: p(10),
        omitted_dce: p(11),
        omitted_local_var: p(12),
        cause_mbcnt: p(13),
        cause_lane_rw: p(14),
        cause_permute: p(15),
        cause_mask_data: p(16),
        cause_cndmask: p(17),
        cause_lane_const: p(18),
        cause_wide_branch: p(19),
        cause_intra_half: p(20),
        cause_lds_w32_barriered: p(21),
        cause_lds_unbarriered: p(22),
        cause_lds_w64_one_wave: p(23),
    }
}

/// Static analysis of a compute program's reachable blocks for wave-size sensitivity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct WaveRequirements {
    /// Reachable cross-lane intrinsics (`ds_swizzle`, `ds_(b)permute`, `v_permlane*`,
    /// `v_mbcnt`, `v_readlane/writelane`, DPP), mask-as-data reads, constant/opaque lane
    /// masks, or wave-wide branches (`!st.wide.is_empty()`).
    pub console_lanes: bool,
    /// Cross-lane operations that cross 32-lane halves on console wave64.
    pub crosses_half: bool,
    /// Reachable LDS instructions read and write (or atomically update) shared memory.
    pub lds_reads_and_writes: bool,
    /// Implicit single-wave LDS ordering requires a fixed wave size (`group > min_wave`).
    pub unbarriered_one_wave_lds: bool,
    /// Reachable CFG path from an LDS write/atomic to an LDS read/atomic with no `s_barrier`.
    pub unbarriered_lds_rw: bool,
    /// Bitmask of `WAVE_CAUSE_*` reasons contributing to `console_lanes` / `unbarriered_one_wave_lds`.
    pub causes: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LdsFenceState {
    Entry,
    Fenced,
    AfterRead,
    AfterWrite,
}

/// Real LDS memory instruction (excluding `ds_swizzle` and `ds_(b)permute`): `(reads, writes)`.
fn lds_mem_access(i: &Inst) -> Option<(bool, bool)> {
    let n = i.name();
    if !matches!(i.fields, Fields::Ds { .. }) || n.starts_with("ds_swizzle") || n.contains("permute")
    {
        return None;
    }
    if n.starts_with("ds_read") || n.starts_with("ds_load") {
        Some((true, false))
    } else if n.starts_with("ds_write") || n.starts_with("ds_store") {
        Some((false, true))
    } else {
        Some((true, true))
    }
}

/// Whether any CFG path reaches an LDS read/atomic from an LDS write/atomic without passing
/// through an emitted `s_barrier`.
fn has_unbarriered_lds_rw(
    p: &crate::ir::Program,
    st: &Structured,
    no_barrier: &HashSet<usize>,
) -> bool {
    let n = st.exits.len().min(p.blocks.len());
    let mut dirty_in = vec![false; n];
    let mut work: Vec<usize> = (0..n).collect();
    let mut queued = vec![true; n];
    while let Some(b) = work.pop() {
        queued[b] = false;
        let mut dirty = dirty_in[b];
        for inst in &p.blocks[b].insts {
            if inst.name() == "s_barrier" && !no_barrier.contains(&b) {
                dirty = false;
            } else if let Some((reads, writes)) = lds_mem_access(inst) {
                if reads && dirty {
                    return true;
                }
                if writes {
                    dirty = true;
                }
            }
        }
        if dirty {
            let mut push = |t: usize| {
                if t < n && !dirty_in[t] {
                    dirty_in[t] = true;
                    if !queued[t] {
                        queued[t] = true;
                        work.push(t);
                    }
                }
            };
            match st.exits[b] {
                LaneExit::Jump(t) => push(t),
                LaneExit::Branch { taken, not_taken, .. } => {
                    push(taken);
                    push(not_taken);
                }
                LaneExit::End | LaneExit::Indirect => {}
            }
        }
    }
    false
}

fn analyze_wave_requirements(
    p: &crate::ir::Program,
    st: &Structured,
    wave: u32,
    group: u32,
    lds_dwords: u32,
    min_wave: u32,
) -> WaveRequirements {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut req = WaveRequirements::default();
    let mut lds_read = false;
    let mut lds_write = false;
    for &b in &order {
        for i in &p.blocks[b].insts {
            let n = i.name();
            let mask_data = reads_mask_as_data(st, i);
            let untracked_cndmask = n == "v_cndmask_b32"
                && matches!(
                    &i.fields,
                    Fields::Valu(v) if match v.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => i
                            .read(Reg::S(code))
                            .is_some_and(|m| match st.masks.get(&m) {
                                None => true,
                                Some(&b) => bool_has_lane_constant(st, b),
                            }),
                        _ => false,
                    }
                );
            let is_mbcnt = n.starts_with("v_mbcnt");
            let is_lane_rw = matches!(n, "v_readlane_b32" | "v_writelane_b32");
            let is_permute = n.starts_with("ds_permute") || n.starts_with("ds_bpermute");
            let crosses = is_mbcnt || is_lane_rw || is_permute || mask_data || untracked_cndmask;
            let intra_half = n.starts_with("ds_swizzle")
                || n.contains("permute")
                || n.starts_with("v_permlane")
                || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some());
            if is_mbcnt {
                req.causes |= WAVE_CAUSE_MBCNT;
            }
            if is_lane_rw {
                req.causes |= WAVE_CAUSE_LANE_RW;
            }
            if is_permute {
                req.causes |= WAVE_CAUSE_PERMUTE;
            }
            if mask_data {
                req.causes |= WAVE_CAUSE_MASK_DATA;
            }
            if untracked_cndmask {
                req.causes |= WAVE_CAUSE_CNDMASK;
            }
            if crosses {
                req.crosses_half = true;
                req.console_lanes = true;
            } else if intra_half {
                req.console_lanes = true;
                req.causes |= WAVE_CAUSE_INTRA_HALF;
            }
            if matches!(i.fields, Fields::Ds { .. })
                && !(n.starts_with("ds_swizzle") || n.contains("permute"))
            {
                if n.starts_with("ds_read") || n.starts_with("ds_load") {
                    lds_read = true;
                } else if n.starts_with("ds_write") || n.starts_with("ds_store") {
                    lds_write = true;
                } else {
                    // LDS atomics / RMW both read and write shared memory.
                    lds_read = true;
                    lds_write = true;
                }
            }
        }
    }
    if lane_constant_masks(st) {
        req.console_lanes = true;
        req.crosses_half = true;
        req.causes |= WAVE_CAUSE_LANE_CONST;
    }
    if !st.wide.is_empty() {
        req.console_lanes = true;
        req.crosses_half = true;
        req.causes |= WAVE_CAUSE_WIDE_BRANCH;
    }
    req.lds_reads_and_writes = lds_read && lds_write;
    req.unbarriered_lds_rw =
        lds_dwords > 0 && req.lds_reads_and_writes && has_unbarriered_lds_rw(p, st, &HashSet::new());
    let one_wave = group <= wave;
    let min_floor = if min_wave > 0 { min_wave } else { 1 };
    req.unbarriered_one_wave_lds = lds_dwords > 0
        && group > min_floor
        && ((one_wave && req.lds_reads_and_writes) || (wave == 32 && req.unbarriered_lds_rw));
    if req.unbarriered_one_wave_lds {
        if req.unbarriered_lds_rw {
            req.causes |= WAVE_CAUSE_LDS_UNBARRIERED;
        } else if wave == 32 && one_wave && req.lds_reads_and_writes {
            req.causes |= WAVE_CAUSE_LDS_W32_BARRIERED;
        }
        if wave == 64 && one_wave && req.lds_reads_and_writes {
            req.causes |= WAVE_CAUSE_LDS_W64_ONE_WAVE;
        }
    }
    req
}

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// See [`take_needs`].
    static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_local_waves`].
    static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_lane_pairs`].
    static LANE_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`without_made`].
    static ALLOW_MADE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

pub(super) fn without_made<R>(f: impl FnOnce() -> R) -> R {
    let was = ALLOW_MADE.replace(false);
    let r = f();
    ALLOW_MADE.set(was);
    r
}

pub(super) fn with_lane_pairs<R>(f: impl FnOnce() -> R) -> R {
    let was = LANE_PAIRS.replace(true);
    let r = f();
    LANE_PAIRS.set(was);
    r
}

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(super) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_ANY.replace(true);
    let r = with_local_waves(f);
    LOCAL_ANY.set(was);
    r
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(super) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_WAVES.replace(true);
    let r = f();
    LOCAL_WAVES.set(was);
    r
}

/// `VICTORY_F16_NEAREST=1`: the results of 16-bit float operations (`v_add_f16`,
/// `v_mul_f16`, `v_cvt_f16_f32` ...) are rounded to nearest as the console rounds them
/// ([`Lower::f16_nearest`]) instead of as the host's `f32tof16` does (toward zero on NVIDIA:
/// the last place of a result that is not exact is then one lower than the console's).
/// Off by default: it is exact but untried in a game run, and adds instructions to every
/// such operation. The wave sum of 16-bit floats ([`Lower::half_sum`]) is always exact.
fn f16_nearest_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_NEAREST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_F16_NEAREST").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_nearest_on`], for its thread only.
    pub(super) static TEST_F16_NEAREST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_WAVE_OWN_BITS=0`: a wave OR where not every lane runs is refused as before
/// ([`super::own_bits`]).
fn own_bits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_OWN_BITS").is_none_or(|v| v != "0"))
}

pub fn host_max_wave() -> u32 {
    if LANE_PAIRS.get() {
        return 64;
    }
    #[cfg(test)]
    if let Some(lanes) = TEST_HOST_WAVE.get() {
        return lanes;
    }
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's host max wave size, for its thread only ([`set_host_max_wave`] is the process's).
    pub(super) static TEST_HOST_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// A test's host min wave size, for its thread only ([`set_host_min_wave`] is the process's).
    pub(super) static TEST_HOST_MIN_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// A test's `[WaveSize]` mode, for its thread only.
    pub(super) static TEST_WAVE_SIZE_MODE: std::cell::Cell<Option<WaveSizeMode>> = const { std::cell::Cell::new(None) };
    /// A test's host FP64 (`DoublePrecisionFloatShaderOps`) flag, for its thread only.
    pub(super) static TEST_HOST_DOUBLES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The widest wave the host may run pixel and vertex programs in (AMD: 64); see
/// [`set_host_pixel_wave`].
static HOST_PIXEL_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's `WaveLaneCountMax` for pixel and vertex programs, whose wave size cannot be
/// declared: over 32, console wave32 programs there take each half of a host wave as a console
/// wave of its own (`Lower::half_waves`). `VICTORY_PS_HALVES=0` turns that off.
pub fn set_host_pixel_wave(lanes: u32) {
    HOST_PIXEL_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

pub fn host_pixel_wave() -> u32 {
    HOST_PIXEL_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

static HOST_BARYCENTRICS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Tells the translator whether the host GPU supports `SV_Barycentrics` /
/// `attributeAtVertex` (`D3D12_FEATURE_DATA_D3D12_OPTIONS3::BarycentricsSupported`).
pub fn set_host_barycentrics(on: bool) {
    HOST_BARYCENTRICS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the host GPU supports `SV_Barycentrics` / `attributeAtVertex`.
pub fn host_barycentrics() -> bool {
    HOST_BARYCENTRICS.load(std::sync::atomic::Ordering::Relaxed)
}

static HOST_DOUBLES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Tells the translator whether the host GPU supports hardware `f64` shader ops
/// (`D3D12_FEATURE_DATA_D3D12_OPTIONS::DoublePrecisionFloatShaderOps`).
pub fn set_host_doubles(on: bool) {
    HOST_DOUBLES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the host GPU supports hardware `f64` shader ops.
pub fn host_doubles() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_HOST_DOUBLES.with(|c| c.get()) {
        return v;
    }
    HOST_DOUBLES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Host capabilities affecting translated DXIL, for shader cache keys and
/// pipeline-library tags: `[heap_views, compute_max_wave, pixel_max_wave, flags_word]`
/// where `flags_word` packs `barycentrics | (min_wave << 1) | (wave_size_mode << 9) | (doubles << 11)`.
pub fn host_settings() -> [u32; 4] {
    let flags_word = u32::from(host_barycentrics())
        | ((host_min_wave() & 0xFF) << 1)
        | (((wave_size_mode() as u32) & 0x3) << 9)
        | (u32::from(host_doubles()) << 11);
    [
        super::shader::heap_views(),
        host_max_wave(),
        host_pixel_wave(),
        flags_word,
    ]
}

pub(super) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}

/// The parameters packing 16-bit rows two per dword and where each lays
/// its elements out: (first row, [(dword, register, column, columns)]).
///
/// The console gives every 16-bit element whole dwords. A parameter leads
/// with the first element of its first row, then the first element of its
/// second row. An element that shares a register behind another one (the
/// signature packs a short element into the free columns of an earlier
/// register) is NOT in that row's halves: it follows in the first
/// parameter, in row order, that has whole dwords left.
/// The title's packed pedestrian shaders show both cases: TEXCOORD7 (register 1,
/// columns 2-3, behind the two columns of TEXCOORD0) is exported in dword 3
/// of parameter 0, after TEXCOORD1's two dwords; TEXCOORD6 (register 4,
/// column 3, behind the three columns of TEXCOORD4) in dword 3 of
/// parameter 3, after TEXCOORD5 and TEXCOORD7, while the high half of
/// TEXCOORD4's second dword stays zero.
type PackedLayout = Vec<(u8, Vec<(u8, u8, u8, u8)>)>;

fn packed_layout(elements: &[SigElement], packs: &[(u8, Option<u8>)]) -> PackedLayout {
    let of_row = |r: u8| {
        let mut of: Vec<&SigElement> = elements
            .iter()
            .filter(|e| e.row == Some(u32::from(r)))
            .collect();
        of.sort_by_key(|e| e.col);
        of
    };
    let mut packs = packs.to_vec();
    packs.sort_unstable();
    packs.dedup_by_key(|p| p.0);
    // Per parameter: its first row, the dwords used, the elements.
    let mut layout: Vec<(u8, u8, Vec<(u8, u8, u8, u8)>)> = Vec::new();
    let mut behind = Vec::new();
    for &(a, b) in &packs {
        let mut placed = Vec::new();
        let mut at = 0u8;
        if !of_row(a).is_empty() {
            for r in [Some(a), b].into_iter().flatten() {
                let of = of_row(r);
                let Some((lead, more)) = of.split_first() else {
                    continue;
                };
                placed.push((at, r, lead.col, lead.cols));
                at += lead.cols.div_ceil(2);
                behind.extend(more.iter().map(|e| (r, e.col, e.cols)));
            }
        }
        layout.push((a, at, placed));
    }
    behind.sort_unstable();
    for (r, col, cols) in behind {
        let need = cols.div_ceil(2);
        if let Some(p) = layout.iter_mut().find(|p| p.1 + need <= 4) {
            p.2.push((p.1, r, col, cols));
            p.1 += need;
        }
    }
    layout.into_iter().map(|(a, _, of)| (a, of)).collect()
}

/// Where half `h` (dword h / 2, the high half when odd) of the parameter
/// whose first 16-bit row is `a` comes from: a register and column of
/// `elements`, none for padding ([`packed_layout`]; `packs` lists every
/// parameter packing two 16-bit rows per dword).
fn packed_half(
    elements: &[SigElement],
    packs: &[(u8, Option<u8>)],
    a: u8,
    h: u8,
) -> Option<(u8, u8)> {
    let layout = packed_layout(elements, packs);
    let (_, of) = layout.iter().find(|p| p.0 == a)?;
    of.iter().find_map(|&(dword, row, col, cols)| {
        let k = h.checked_sub(2 * dword)?;
        (k < cols).then_some((row, col + k))
    })
}

/// The pixel inputs packing two 16-bit rows per dword, as (first row,
/// second row) ([`packed_layout`]).
fn input_packs(io: &StageIo, inputs: &[SigElement]) -> Vec<(u8, Option<u8>)> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return Vec::new();
    };
    let partners = half_input_partners(io, inputs);
    entries
        .iter()
        .filter(|i| i.fp16 && i.pack2)
        .map(|i| {
            let b = if i.row2 != i.row {
                Some(i.row2)
            } else {
                partners.get(&i.row).copied()
            };
            (i.row, b)
        })
        .collect()
}

/// Vertex or mesh outputs of 16-bit values (see [`Lower::half_outputs`]):
/// a packed row's partner is the next 16-bit row of the signature that no
/// output entry names, taken in row order.
fn half_outputs(io: &StageIo, outputs: &[SigElement]) -> HashMap<u8, (bool, Option<u8>)> {
    let entries = match io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return HashMap::new(),
    };
    let per_vertex = || entries.iter().filter(|o| o.param & 0x80 == 0);
    let mut free: Vec<u8> = outputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !per_vertex().any(|o| o.row == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut halves: Vec<_> = per_vertex().filter(|o| o.fp16).collect();
    halves.sort_by_key(|o| o.row);
    halves
        .into_iter()
        .map(|o| {
            let b = o
                .pack2
                .then(|| free.iter().position(|&r| r > o.row))
                .flatten();
            (o.row, (o.pack2, b.map(|i| free.remove(i))))
        })
        .collect()
}

/// Pixel inputs packing two 16-bit rows per dword whose second row the
/// metadata leaves out (`row2` = `row`): as for outputs
/// ([`half_outputs`]), the next 16-bit row of the signature that no input
/// entry names, taken in row order (rows the metadata does give are taken
/// first).
fn half_input_partners(io: &StageIo, inputs: &[SigElement]) -> HashMap<u8, u8> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return HashMap::new();
    };
    let packed = || entries.iter().filter(|i| i.fp16 && i.pack2);
    let mut free: Vec<u8> = inputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !entries.iter().any(|i| i.row == r))
        .filter(|&r| !packed().any(|i| i.row2 != i.row && i.row2 == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut missing: Vec<_> = packed().filter(|i| i.row2 == i.row).collect();
    missing.sort_by_key(|i| i.row);
    let mut partners = HashMap::new();
    for i in missing {
        if let Some(k) = free.iter().position(|&r| r > i.row) {
            partners.insert(i.row, free.remove(k));
        }
    }
    partners
}

const UAV_PROP: u32 = 0x1000;
const GLOBALLY_COHERENT_PROP: u32 = 0x4000;

fn uav_bits(uav: bool, glc: bool) -> u32 {
    if !uav {
        0
    } else if glc {
        UAV_PROP | GLOBALLY_COHERENT_PROP
    } else {
        UAV_PROP
    }
}

fn unsupported(offset: usize, what: Why) -> Stop {
    Stop::Fail(ShaderError::Unsupported { offset, what })
}

/// Returns the tracked 64-bit lane mask read by `s_bcnt1_i32_b64` when both
/// halves of its source SGPR pair belong to the same tracked mask.
fn bcnt1_mask(inst: &Inst, st: &Structured) -> Option<Bool> {
    if inst.name() != "s_bcnt1_i32_b64" {
        return None;
    }
    let Fields::Sop { src, .. } = &inst.fields else {
        return None;
    };
    let Some(&Operand::Scalar { code, .. }) = src.first() else {
        return None;
    };
    let lo = inst.read(Reg::S(code))?;
    let hi = inst.read(Reg::S(code + 1))?;
    if st.highs.get(&hi) != Some(&lo) {
        return None;
    }
    st.masks.get(&lo).copied()
}

/// Checks whether a 1-console-wave (`group <= 64`) Wave64 compute shader with zero
/// program LDS can lower its only cross-half `any` (`s_bcnt1_i32_b64` with dead SGPR
/// or `st.wide` `wave_any`) through a 1-dword wave-size-agnostic group LDS flag,
/// dropping `halves`, `exchange`, and `[WaveSize(32)]` so Intel IGC can pick SIMD16/SIMD8.
/// Returns `Some((all_lane_blocks, needs_trailing_release))`.
fn can_use_wave_agnostic_group(
    p: &Program,
    st: &Structured,
    threads: [u32; 3],
    program_lds_dwords: u32,
) -> Option<(Vec<bool>, bool)> {
    let group = threads.iter().product::<u32>();
    if !wave_agnostic_group_on()
        || wave_size_mode() != WaveSizeMode::Auto
        || super::group_sync() == 0
        || (host_min_wave() != 0 && host_min_wave() < 4)
        || host_min_wave() >= 32
        || group > 64
        || program_lds_dwords != 0
        || lane_constant_masks(st)
    {
        return None;
    }
    let all = all_lane_blocks(st)?;
    let quad_1d = threads[1] == 1 && threads[2] == 1;
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut place = vec![usize::MAX; p.blocks.len()];
    for (idx, &b) in order.iter().enumerate() {
        place[b] = idx;
    }
    let mut used_vals: HashSet<Value> = HashSet::new();
    for &b in &order {
        for phi in &p.blocks[b].phis {
            for &a in &phi.args {
                used_vals.insert(a);
            }
        }
        for inst in &p.blocks[b].insts {
            for &(_, rv) in &inst.reads {
                used_vals.insert(rv);
            }
        }
    }
    let mut any_sites = 0usize;
    let mut in_loop = false;
    let is_in_loop = |b: usize| -> bool {
        p.blocks[b]
            .preds
            .iter()
            .any(|&pr| place.get(pr).copied().unwrap_or(usize::MAX) >= place[b])
    };
    for &b in &order {
        if st.wide.contains(&b) {
            if !all.get(b).copied().unwrap_or(false)
                || st.wave_any.get(b).copied().flatten().is_none()
            {
                return None;
            }
            any_sites += 1;
            in_loop |= is_in_loop(b);
        }
        for i in &p.blocks[b].insts {
            let n = i.name();
            if n.starts_with("v_mbcnt")
                || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                || n.starts_with("ds_permute")
                || n.starts_with("ds_bpermute")
                || n.starts_with("ds_swizzle")
                || n.contains("permute")
                || n.starts_with("v_permlane")
            {
                return None;
            }
            if let Fields::Valu(v) = &i.fields {
                if let Some(dpp) = v.dpp {
                    let is_quad = matches!(
                        dpp,
                        Dpp::Row {
                            ctrl: 0..=0xFF,
                            row_mask: 0xF,
                            bank_mask: 0xF,
                            ..
                        }
                    );
                    if !is_quad || !quad_1d {
                        return None;
                    }
                }
                if n == "v_cndmask_b32"
                    && matches!(
                        v.src.get(2),
                        Some(&Operand::Scalar { code, .. }) if i
                            .read(Reg::S(code))
                            .is_some_and(|m| match st.masks.get(&m) {
                                None => true,
                                Some(&mb) => bool_has_lane_constant(st, mb),
                            })
                    )
                {
                    return None;
                }
            }
            if reads_mask_as_data(st, i) {
                if n != "s_bcnt1_i32_b64" || !all.get(b).copied().unwrap_or(false) {
                    return None;
                }
                let Fields::Sop { dst, .. } = &i.fields else {
                    return None;
                };
                let lo = match dst {
                    Some(Operand::Scalar { code, .. }) => i.write(Reg::S(*code)),
                    _ => None,
                };
                let scc = i.write(Reg::Scc)?;
                let m = st
                    .scc_some
                    .get(&scc)
                    .copied()
                    .or_else(|| bcnt1_mask(i, st))?;
                if lo.is_some_and(|v| used_vals.contains(&v)) || bool_has_lane_constant(st, m) {
                    return None;
                }
                any_sites += 1;
                in_loop |= is_in_loop(b);
            }
        }
    }
    if any_sites == 0 {
        return None;
    }
    let needs_release = any_sites > 1 || in_loop;
    Some((all, needs_release))
}

impl<'a> Lower<'a> {
    fn new(x: &'a Parts<'a>, bad: &'a HashMap<Value, Why>, allow_group_any: bool) -> Self {
        let p = x.p;
        let mut phi_at = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        s.stage = x.native.stage;
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        let scalar: HashMap<Site, Address> = x.res.scalar.iter().copied().collect();
        let desc_addr = |load: Site, first: u8| {
            let a = scalar.get(&load)?;
            Some((
                a.param,
                a.offset.wrapping_add(4 * u32::from(first)),
                a.dynamic,
            ))
        };
        let mut written_uavs = HashSet::new();
        let mut glc_uavs = HashSet::new();
        let mut sampled = HashSet::new();
        for d in x
            .res
            .descriptors
            .iter()
            .filter(|d| d.role == Role::Resource)
        {
            let inst = &p.blocks[d.site.0].insts[d.site.1];
            let name = inst.name();
            let is_sample = matches!(
                &inst.fields,
                Fields::Image {
                    sampler: Some(_),
                    ..
                }
            );
            let is_write = name.contains("store") || name.contains("atomic");
            let is_glc = match &inst.fields {
                Fields::Buffer {
                    cache,
                    format: None,
                    ..
                } => cache.glc,
                Fields::Image {
                    cache,
                    sampler: None,
                    ..
                } => cache.glc && (is_write || name == "image_load"),
                Fields::Smem { cache, .. } => cache.glc && name.starts_with("s_buffer_load_"),
                _ => false,
            };
            for leaf in d.source.leaves() {
                if let &(Source::Loaded { load, first } | Source::Fetched { load, first }) = leaf
                    && let Some(addr) = desc_addr(load, first)
                {
                    if is_sample {
                        sampled.insert(addr);
                    }
                    if is_write {
                        written_uavs.insert(addr);
                    } else if is_glc {
                        glc_uavs.insert(addr);
                    }
                }
            }
        }
        glc_uavs.retain(|a| !sampled.contains(a));
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let writes_uavs = insts().any(|i| {
            matches!(i.fields, Fields::Image { .. } | Fields::Buffer { .. })
                && (i.name().contains("store") || i.name().contains("atomic"))
        }) || (x.native.stage == HwStage::Cs
            && (!written_uavs.is_empty() || !glc_uavs.is_empty()));
        let mut console_lanes = false;
        // With `split_lds`, per-block all-lane flags for minimal CFG barrier placement.
        let mut split_lds_all: Option<Vec<bool>> = None;
        // a console wave64 program in two host waves of 32 (`exchange`)
        let mut exchange: Option<ExchangePlan> = None;
        let mut group_any_lds: Option<(u32, Vec<bool>, bool)> = None;
        // a console wave64 program in host waves of 32: the LDS dword of `wave_base`'s counter
        let mut halves: Option<u32> = None;
        // Console program's own LDS allocation (dwords) before host-private `exchange`/`halves`
        // slots are appended; console `ds_*` accesses are bounds-checked against this limit.
        let mut program_lds_dwords = 0u32;
        let mut wave_telemetry: Option<WaveTelemetry> = None;
        if let StageIo::Cs(cs) = x.native.io {
            s.threads = Some(cs.threads);
            program_lds_dwords = cs.lds_bytes() / 4;
            s.lds_dwords = program_lds_dwords;
            let mut wave = if x.native.wave64 { 64 } else { 32 };
            let group = cs.threads.iter().product::<u32>();
            let one_wave = group <= wave;
            let mode = wave_size_mode();
            let req = analyze_wave_requirements(
                p,
                x.st,
                wave,
                group,
                s.lds_dwords,
                host_min_wave(),
            );
            console_lanes = req.console_lanes;
            let one_wave_lds = match mode {
                WaveSizeMode::Legacy => one_wave && s.lds_dwords > 0,
                WaveSizeMode::Auto | WaveSizeMode::Force32 => req.unbarriered_one_wave_lds,
            };
            // A host whose waves are at most 32 lanes (Intel Arc A580 8..32, NVIDIA 32..32)
            // refuses `WaveSize(64)`. A console wave64 program whose cross-lane code stays
            // inside 32-lane halves – DPP rows, `ds_swizzle`, `v_permlane16` / `v_permlanex16` –
            // runs in waves of 32: thread relabelling makes each host wave one half of a console
            // wave (lanes 32k..32k+31). Cross-half ops or intra-wave LDS over 32 threads use
            // `exchange` / `split_lds`.
            if wave == 64 && host_max_wave() == 32 && (console_lanes || one_wave_lds) {
                let crosses = req.crosses_half;
                if allow_group_any
                    && crosses
                    && !one_wave_lds
                    && !LOCAL_WAVES.get()
                    && let Some((all, needs_release)) =
                        can_use_wave_agnostic_group(p, x.st, cs.threads, program_lds_dwords)
                {
                    let slot = s.lds_dwords;
                    s.lds_dwords += 1;
                    group_any_lds = Some((slot, all, needs_release));
                    console_lanes = false;
                    wave = 32;
                } else if !crosses && (s.lds_dwords == 0 || group <= 32 || !req.lds_reads_and_writes) {
                    wave = 32;
                } else {
                    // (Groups of several console waves too: each console wave is two host
                    // waves, which exchange through their own pair of dwords.)
                    // LDS the console shares within its one wave without barriers: split into
                    // two waves of 32, a group barrier before every LDS access keeps their order
                    // – where every thread of the group gets there (no lane branch around it,
                    // no guard), else a barrier would hang the group
                    let lds = |i: &Inst| {
                        matches!(i.fields, Fields::Ds { .. })
                            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
                    };
                    if let Some(all) = all_lane_blocks(x.st) {
                        let ok = p.blocks.iter().enumerate().all(|(b, blk)| {
                            blk.insts.iter().all(|inst| {
                                !lds(inst) || all.get(b).copied().unwrap_or(false)
                            })
                        });
                        let mut lds_ok = !(s.lds_dwords > 0 && group > 32) || ok;
                        if !lds_ok && lds_regions_valid(p, x.st, &all) {
                            lds_ok = true;
                        }
                        if !lds_ok {
                            // (the blocks whose LDS accesses not every lane runs: with the
                            // branches around them taken wave-wide they get their barriers)
                            for (b, blk) in p.blocks.iter().enumerate() {
                                if !all.get(b).copied().unwrap_or(false) && blk.insts.iter().any(lds) {
                                    need(b);
                                }
                            }
                        }
                        if lds_ok {
                            wave = 32;
                            if s.lds_dwords > 0 && group > 32 {
                                split_lds_all = Some(all.clone());
                            }
                            if crosses {
                                // lanes 32..63 are the other host wave: masks, lane reads and lane
                                // numbers go through host-private exchange banks past the program's LDS.
                                // Stay within D3D12's 32 KiB (8192 dword) TGSM limit, reserving 1 dword
                                // for the `halves` wave counter allocated below.
                                let waves = group.div_ceil(64).max(1);
                                let small = group <= 32;
                                let rem = 8192u32.saturating_sub(s.lds_dwords + 1);
                                let (bank_slots, num_banks) = if small {
                                    (1, 1)
                                } else if rem >= 64 * waves {
                                    (8, 4)
                                } else if rem >= 48 * waves {
                                    (8, 3)
                                } else if rem >= 24 * waves {
                                    (4, 3)
                                } else if rem >= 16 * waves {
                                    (4, 2)
                                } else if rem >= 8 * waves {
                                    (2, 2)
                                } else if rem >= 4 * waves {
                                    (2, 1)
                                } else {
                                    (1, 1)
                                };
                                let bank_stride = 2 * bank_slots * waves;
                                exchange = Some(ExchangePlan {
                                    slot: s.lds_dwords,
                                    small,
                                    multi_waves: 0,
                                    all,
                                    bank_slots,
                                    num_banks,
                                    bank_stride,
                                });
                                s.lds_dwords += num_banks * bank_stride;
                            }
                        }
                    }
                }
                // `VICTORY_WAVE_WHY=1`: why a program keeps 64-lane waves (one line per reason)
                if wave == 64 && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    let mut why: Vec<&str> = Vec::new();
                    for i in insts() {
                        let n = i.name();
                        let r = if n.starts_with("v_mbcnt") {
                            "v_mbcnt"
                        } else if n == "v_readlane_b32" {
                            "v_readlane"
                        } else if n == "v_writelane_b32" {
                            "v_writelane"
                        } else if n.starts_with("ds_permute") || n.starts_with("ds_bpermute") {
                            "ds_(b)permute"
                        } else if reads_mask_as_data(x.st, i) {
                            "mask as data"
                        } else {
                            continue;
                        };
                        if !why.contains(&r) {
                            why.push(r);
                        }
                    }
                    if lane_constant_masks(x.st) {
                        why.push("lane-constant mask");
                    }
                    if s.lds_dwords > 0 && group > 32 {
                        why.push("LDS in a group over 32");
                        match all_lane_blocks(x.st) {
                            None => why.push("an indirect exit"),
                            Some(all) if !lds_regions_valid(p, x.st, &all) => {
                                why.push("an LDS read and write in one lane-branch region")
                            }
                            Some(_) => {}
                        }
                    }
                    why.sort_unstable();
                    eprintln!("WAVE64-WHY group={group} lds={} [{}]", s.lds_dwords > 0, why.join(", "));
                }
            }
            // When `split_lds` inserts explicit threadgroup sync barriers (`group_sync != 0`),
            // cross-thread LDS ordering holds for any SIMD width (SIMD8/16/32), so shaders
            // without wave intrinsics (`!console_lanes`) do not need `[WaveSize(32)]` pinning
            // and avoid Intel Arc SIMD32 GRF spilling into 8 MB L2 (e.g. `CS_SmallMatMul*`).
            let needs_fixed_wave =
                one_wave_lds && !(split_lds_all.is_some() && super::group_sync() != 0);
            if wave == 32 && x.native.wave64 && (console_lanes || needs_fixed_wave) {
                // console threads go to host waves in the order the waves take them (`wave_base`)
                halves = Some(s.lds_dwords);
                s.lds_dwords += 1;
            }
            let mut force32 = false;
            if console_lanes || needs_fixed_wave || LANE_PAIRS.get() {
                s.wave_size = Some(wave);
                s.fixed_wave_lds = needs_fixed_wave || LANE_PAIRS.get();
                console_lanes |= LANE_PAIRS.get();
            } else if mode == WaveSizeMode::Force32
                && (host_max_wave() == 0 || host_max_wave() >= 32)
            {
                // A/B baseline (`VICTORY_WAVE_SIZE_MODE=force32`): force SIMD32 even on
                // lane-independent compute shaders to measure IGC register spilling vs `auto`.
                s.wave_size = Some(32);
                force32 = true;
            }
            let mut flags = 0u32;
            if x.native.wave64 {
                flags |= WAVE_FLAG_NATIVE_W64;
            }
            if group_any_lds.is_some() {
                flags |= WAVE_FLAG_OMITTED_GROUP_ANY;
            }
            if s.wave_size.is_none() && one_wave_lds && split_lds_all.is_some() {
                flags |= WAVE_FLAG_OMITTED_SPLIT_LDS;
            }
            if exchange.is_some() {
                flags |= WAVE_FLAG_EXCHANGE;
                if LOCAL_WAVES.get() {
                    flags |= WAVE_FLAG_LOCAL_WAVES;
                }
            }
            if force32 {
                flags |= WAVE_FLAG_PIN_FORCE32;
            } else if console_lanes && needs_fixed_wave {
                flags |= WAVE_FLAG_PIN_BOTH;
            } else if console_lanes {
                flags |= WAVE_FLAG_PIN_LANES_ONLY;
            } else if needs_fixed_wave {
                flags |= WAVE_FLAG_PIN_LDS_ONLY;
            }
            let mut active_causes = 0u32;
            if console_lanes {
                active_causes |= req.causes & 0xFF;
            }
            if needs_fixed_wave {
                active_causes |= req.causes & !0xFF;
            }
            if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!(
                    "WAVE-PIN threads={:?} native_w64={} lds_dw={} wave={:?} lanes={} lds_pin={} exch={} local={} causes={:#x}",
                    cs.threads,
                    x.native.wave64,
                    program_lds_dwords,
                    s.wave_size,
                    console_lanes,
                    needs_fixed_wave,
                    exchange.is_some(),
                    exchange.is_some() && LOCAL_WAVES.get(),
                    active_causes,
                );
            }
            wave_telemetry = Some(WaveTelemetry {
                wave_size: s.wave_size,
                flags,
                causes: active_causes,
            });
        }
        // The title's barriers a thread of the group may never reach, which
        // leaves the others waiting on the host: those in blocks some lanes
        // do not run, and all of them in a program with a loop closed by a
        // plain jump (a lane still in it at the iteration limit leaves the
        // program there, `abort_block`).
        let fence_only: HashSet<usize> = if insts().any(|i| i.name() == "s_barrier") {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut place = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                place[b] = n;
            }
            let back = |from: usize, to: usize| {
                let at = |b: usize| place.get(b).copied().unwrap_or(usize::MAX);
                at(from) != usize::MAX && at(to) <= at(from)
            };
            let cut_short = x
                .st
                .exits
                .iter()
                .enumerate()
                .any(|(b, e)| matches!(*e, LaneExit::Jump(t) if back(b, t)));
            let all = all_lane_blocks(x.st);
            (0..p.blocks.len())
                .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
                .filter(|&b| {
                    cut_short
                        || all
                            .as_ref()
                            .is_none_or(|all| !all.get(b).copied().unwrap_or(false))
                })
                .collect()
        } else {
            HashSet::new()
        };
        let mut no_barrier = HashSet::new();
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            program_lds_dwords = ms.lds_bytes.div_ceil(4);
            s.lds_dwords = program_lds_dwords;
            s.mesh = Some(super::shader::Mesh {
                max_vertices: ms.max_vertices,
                max_primitives: ms.max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        let split_lds = split_lds_all.as_deref().map(|all| {
            compute_split_lds_plan(p, x.st, all, &no_barrier, &fence_only)
        });
        let intra_wave_lds = split_lds.is_none()
            && program_lds_dwords > 0
            && has_unbarriered_lds_rw(p, x.st, &no_barrier);
        Lower {
            s,
            x,
            bad,
            lane_fail: HashMap::new(),
            vals: HashMap::new(),
            floats: HashMap::new(),
            block: vec![None; p.blocks.len()],
            cur: 0,
            bools: HashMap::new(),
            lane_bits: HashMap::new(),
            phi_at,
            mask_phis: HashMap::new(),
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: HashSet::new(),
            stale: HashSet::new(),
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            user_data: None,
            user_reads: BTreeMap::new(),
            samplers: Vec::new(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            scalar,
            written_uavs,
            glc_uavs,
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: {
                let mut m: HashMap<Site, &Interp> = x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half whose result is also read as data (an f16 second half keeps
                // the other half of its dst, PS_DeferredTextured): evaluated as the pair it
                // starts. Approximate for those other bits (P0 + i P10 on the console); a
                // first half only the second half reads is gone before lowering.
                if std::env::var_os("VICTORY_FIRST_HALF").is_none_or(|v| v != "0") {
                    for (_, i) in &x.io.interps {
                        if let Interp::Interpolated { first, .. } = i {
                            for s in first {
                                m.entry(*s).or_insert(i);
                            }
                        }
                    }
                }
                m
            },
            handles: HashMap::new(),
            strides: HashMap::new(),
            edges: HashMap::new(),
            exported: vec![false; p.blocks.len()],
            rpo: vec![usize::MAX; p.blocks.len()],
            tail: vec![None; p.blocks.len()],
            writes_uavs,
            src0: None,
            console_lanes,
            program_lds_dwords,
            split_lds,
            split_lds_barriers: Vec::new(),
            non_program_lds: HashSet::new(),
            first_lane_guard: HashMap::new(),
            zext_guard: HashMap::new(),
            intra_wave_lds,
            lds_fence: LdsFenceState::Entry,
            local: exchange.is_some() && LOCAL_WAVES.get(),
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            uniform: HashSet::new(),
            scalar_uniform: HashSet::new(),
            own_bits: match &exchange {
                Some(e) if !e.small && !LOCAL_WAVES.get() && own_bits_on() => {
                    super::own_bits::find(p, x.st, std::env::var_os("VICTORY_WAVE_WHY").is_some())
                }
                _ => Default::default(),
            },
            scalars: match &exchange {
                Some(e)
                    if !e.small
                        && !LOCAL_WAVES.get()
                        && ALLOW_MADE.get()
                        && super::made_scalars_on() =>
                {
                    super::made::find(p, x.st, &e.all)
                }
                _ => Default::default(),
            },
            free: HashMap::new(),
            free_bits: HashSet::new(),
            free_phis: Vec::new(),
            free_on: false,
            exchange,
            group_any_lds,
            exchanges: Vec::new(),
            clane: None,
            pair: None,
            halves,
            wave_base: None,
            wave_info: None,
            flat: None,
            no_barrier,
            fence_only,
            title_waits: HashSet::new(),
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs => MaskData::Host,
                _ => MaskData::None,
            },
            half_waves: matches!(x.native.stage, HwStage::Ps | HwStage::Vs)
                && !x.native.wave64
                && host_pixel_wave() > 32
                && std::env::var_os("VICTORY_PS_HALVES").is_none_or(|v| v != "0"),
            mask_ok: false,
            ballots: HashMap::new(),
            balloting: HashSet::new(),
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            cur_ir: 0,
            sections: HashMap::new(),
            section_out: HashSet::new(),
            code_table: None,
            counters: HashMap::new(),
            idom: Vec::new(),
            entry_ir: 0,
            deferred_backedge: HashMap::new(),
            pixel_budget: None,
            abort: None,
            active_guard: None,
            value_max_use: HashMap::new(),
            f64_sums: HashMap::new(),
            f64_exact_f32: HashMap::new(),
            wave64_any: HashMap::new(),
            wave64_ballots: HashMap::new(),
            guard_depth: 0,
            known_some: Vec::new(),
            guarded_uniform_plan: HashMap::new(),
            guarded_uniform_val: HashMap::new(),
            uniform_phis: Vec::new(),
            uniform_lane_atoms: HashSet::new(),
            uniform_lane_val: HashMap::new(),
            guarded_uniform_cmp_plan: HashMap::new(),
            guarded_uniform_cmp_val: HashMap::new(),
            use_guarded_uniform: false,
            page_there: None,
            wave_telemetry,
            local_var_wave: false,
            w32_var_wave: false,
        }
    }

    /// The dword of the program's code at byte `byte` (a constant table
    /// the compiler appends to the code), as an internal constant array.
    // shortcut: an index outside the table reads its last dword (the
    // console would read whatever memory follows the code).
    fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        let (g, base, len) = match self.code_table {
            Some(t) => t,
            None => {
                let first = self
                    .x
                    .res
                    .scalar
                    .iter()
                    .map(|s| s.1)
                    .chain(self.x.res.descriptors.iter().flat_map(|d| {
                        d.source.leaves().into_iter().filter_map(|l| match l {
                            Source::Built { address, .. } => Some(*address),
                            _ => None,
                        })
                    }))
                    .filter(|a| a.param == CODE)
                    .map(|a| a.offset & !3)
                    .min()
                    .ok_or("a code table")?;
                let code = &self.x.native.code;
                let words: Vec<u32> = code
                    .get(first as usize..)
                    .ok_or("a code table past the code")?
                    .chunks(4)
                    .map(|c| {
                        let mut w = [0u8; 4];
                        w[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(w)
                    })
                    .collect();
                if words.is_empty() {
                    return Err("a code table past the code");
                }
                let elems: Vec<V> = words.iter().map(|&w| self.s.m.i32(w)).collect();
                let arr = self.s.m.array(words.len() as u32, self.s.t.i32);
                let init = self.s.m.aggregate(arr, &elems);
                let g = self.s.m.constant_global("code", init);
                let t = (g, first, words.len() as u32);
                self.code_table = Some(t);
                t
            }
        };
        let c = self.cur;
        let k = self.s.m.i32(base);
        let rel = self.s.m.bin(c, Bin::Sub, byte, k);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, rel, two);
        let last = self.s.m.i32(len - 1);
        let over = self.s.m.cmp(c, pred::IUGT, index, last);
        let index = self.s.m.select(c, over, last, index);
        let at = self.s.m.element(c, g, index);
        Ok(self.s.m.load(c, at))
    }

    /// A global memory load (`global_load_*`): from the program's constant
    /// table, or from a root SRV at the address the title sets.
    fn flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat { dst, .. } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if self.scalar.get(&(b, i)).is_some_and(|a| a.param == MEMORY) {
            return self.memory_flat(inst, b, i);
        }
        let rest = name
            .strip_prefix("global_load_")
            .ok_or("a global memory write")?;
        let (n, sub) = match rest {
            "dword" => (1, None),
            "dwordx2" => (2, None),
            "dwordx3" => (3, None),
            "dwordx4" => (4, None),
            "ubyte" => (1, Some((8, false))),
            "sbyte" => (1, Some((8, true))),
            "ushort" => (1, Some((16, false))),
            "sshort" => (1, Some((16, true))),
            _ => return Err(name),
        };
        let a = *self
            .scalar
            .get(&(b, i))
            .ok_or("an untracked global address")?;
        let guard = self.guard(b, i)?;
        let Some(Operand::Vector { reg, .. }) = *dst else {
            return Err("a global load result");
        };
        let c = self.cur;
        let mut off = self.s.m.i32(a.offset);
        if let Some(d) = a.dynamic {
            let d = self.i32_of(d)?;
            off = self.s.m.bin(c, Bin::Add, off, d);
        }
        let h = if a.param == CODE {
            None
        } else {
            let src = Source::Built {
                address: a,
                bits: 0,
                words: [0, 0],
            };
            if let Some(bias) = self.root_bias(a.param) {
                off = self.s.m.bin(c, Bin::Add, off, bias);
            }
            Some(self.handle((b, i), &src, false, (11, 0))?)
        };
        let dword = |l: &mut Self, byte: V| -> Result<V, Why> {
            match h {
                None => l.code_dword(byte),
                Some(h) => {
                    let c = l.cur;
                    let (u, mask, al) = (l.s.m.undef(l.s.t.i32), l.s.m.i8(1), l.s.m.i32(4));
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, byte, u, mask, al],
                    );
                    let x = l.s.m.extract(c, r, 0);
                    Ok(l.as_int(x))
                }
            }
        };
        for k in 0..n {
            let x = match sub {
                None => {
                    let four = self.s.m.i32(4 * k);
                    let at = self.s.m.bin(c, Bin::Add, off, four);
                    dword(self, at)?
                }
                Some((width, signed)) => {
                    // shortcut: the field is taken not to cross a dword.
                    let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
                    let at = self.s.m.bin(c, Bin::And, off, not3);
                    let w = dword(self, at)?;
                    let byte = self.s.m.bin(c, Bin::And, off, three);
                    let sh = self.s.m.bin(c, Bin::Shl, byte, three);
                    let x = self.s.m.bin(c, Bin::LShr, w, sh);
                    let left = self.s.m.i32(32 - width);
                    let x = self.s.m.bin(c, Bin::Shl, x, left);
                    self.s
                        .m
                        .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, left)
                }
            };
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// Finds the whole-wave sections and the values they leave.
    fn find_sections(&mut self) {
        let p = self.x.p;
        let mut inside: HashMap<Value, (usize, usize, usize)> = HashMap::new();
        for b in 0..p.blocks.len() {
            let found = super::wave::sections(p, b);
            for (&start, sec) in &found {
                for i in start + 1..sec.end {
                    for &(_, w) in &p.blocks[b].insts[i].writes {
                        inside.insert(w, (b, start, sec.end));
                    }
                }
            }
            if !found.is_empty() {
                self.sections.insert(b, found);
            }
        }
        if inside.is_empty() {
            return;
        }
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                self.section_out
                    .extend(phi.args.iter().filter(|a| inside.contains_key(a)));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, r) in &inst.reads {
                    if let Some(&(sb, start, end)) = inside.get(&r)
                        && !(sb == b && i > start && i < end)
                    {
                        self.section_out.insert(r);
                    }
                }
            }
        }
    }

    /// An instruction inside a whole-wave section: the values that leave
    /// the section are made from what the simulation found them to be.
    fn section_inst(&mut self, b: usize, i: usize, start: usize) {
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let val = if self.section_out.contains(&w) {
                let shape = self.sections[&b][&start].shapes.get(&w).copied();
                let own = self.own_bits.totals.contains(&w);
                match shape.ok_or(UNKNOWN).and_then(|sh| self.shape(sh, own)) {
                    Ok(x) => Val::I32(x),
                    Err(why) => Val::Missing(why),
                }
            } else {
                Val::Missing(UNKNOWN)
            };
            self.vals.insert(w, val);
        }
    }

    /// A value a whole-wave section leaves, as DXIL wave operations over the
    /// host's active lanes: the console's result with console lanes; on
    /// another wave size, what the HLSL wave operation the console compiler
    /// expanded gives on that wave.
    ///
    /// `own`: a wave OR that only steers a loop over each lane's own bits
    /// ([`super::own_bits`]); where two host waves cannot exchange their halves' ORs it is
    /// this host wave's.
    fn shape(&mut self, shape: super::wave::Shape, own: bool) -> Result<V, Why> {
        use super::wave::{Op, Shape};
        let (op, src, mask, ident, prefix) = match shape {
            Shape::K(k) => return Ok(self.s.m.i32(k)),
            Shape::Value(v) => return self.i32_of(v),
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            Shape::ActiveF64(lo, hi, mask, high) => {
                return self.active_f64_sum(lo, hi, mask, high);
            }
            Shape::Masked(src, mask, ident) => {
                let c = self.cur;
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let on = self.boolean(m, c)?;
                let x = self.i32_of(src)?;
                let id = self.s.m.i32(ident);
                return Ok(self.s.m.select(c, on, x, id));
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                (op, src, mask, ident, Some(inclusive))
            }
        };
        // Mesh: no host wave size can be declared, so a reduction is over this host wave
        // only. A minimum or maximum is taken that way: the compiler's "next distinct
        // value" loop (the wave's minimum, then the lanes that hold it) serves every
        // lane however the lanes are divided into waves. A sum, a bit reduction or a
        // prefix would be of part of a console wave: still refused.
        if self.mask_data == MaskData::None
            && (prefix.is_some()
                || !matches!(
                    op,
                    Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
                ))
        {
            return Err("a wave reduction in a mesh shader");
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        let x = self.s.m.select(c, on, x, id);
        self.s.flags |= flags::WAVE_OPS;
        if op == Op::AddH {
            return match prefix {
                Some(_) => Err("a wave prefix of an operation other than a sum"),
                None => self.half_sum(x),
            };
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let arg = if float { self.as_float(x) } else { x };
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        let r = if self.half_waves {
            // each 32-lane half its own console wave: the other half gives the identity (a prefix
            // only needs the lower half left out of the upper half's)
            let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
            let k32 = self.s.m.i32(32);
            let upper = self.s.m.cmp(c, pred::IUGE, lane, k32);
            let idv = if float { self.as_float(id) } else { id };
            let up_arg = self.s.m.select(c, upper, arg, idv);
            let r_up = self.wave_reduce(c, op, prefix, up_arg, ty, sfx)?;
            let lo_arg = if prefix.is_some() { arg } else { self.s.m.select(c, upper, idv, arg) };
            let r_lo = self.wave_reduce(c, op, prefix, lo_arg, ty, sfx)?;
            self.s.m.select(c, upper, r_up, r_lo)
        } else {
            self.wave_reduce(c, op, prefix, arg, ty, sfx)?
        };
        // two host waves of 32 hold the console's 64 lanes: their results combine
        let r = if self.local || self.exchange.as_ref().is_some_and(|e| e.small) {
            // this host wave's own result (and prefix): each wave on its own, or a group of
            // 32 threads or fewer, which one host wave holds whole (combining with the 0 a
            // missing half "gives" broke AND, MIN and signed MAX)
            r
        } else if own && prefix.is_none() && op == Op::Or && !self.all_lanes(self.cur_ir) {
            // each thread walks the bits of this value and works only at its own, which the
            // host wave's OR holds: the same run as with the console wave's OR
            r
        } else if let Some(plan) = &self.exchange {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let multi_waves = plan.multi_waves;
            let bits = |l: &mut Self, v: V| if float { l.as_int(v) } else { v };
            let back = |l: &mut Self, v: V| if float { l.as_float(v) } else { v };
            if multi_waves > 0 {
                debug_assert!(prefix.is_none());
                let rb = bits(self, r);
                self.exchange_multi_reduce(self.cur, op, rb, ident)?
            } else {
                match prefix {
                    Some(_) => {
                        // the upper half adds the lower half's total to its prefix
                        let (k0, ku) = (self.s.m.i8(0), self.s.m.i8(u8::from(!float)));
                        let total = self.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[arg, k0, ku]);
                        let tb = bits(self, total);
                        let c = self.cur;
                        let (lo, _) = self.exchange_halves(c, tb);
                        let lo = back(self, lo);
                        let cl = self.console_lane();
                        let k32 = self.s.m.i32(32);
                        let upper = self.s.m.cmp(c, pred::IUGE, cl, k32);
                        let zero = if float { self.s.m.f32(0) } else { self.s.m.i32(0) };
                        let add = self.s.m.select(c, upper, lo, zero);
                        self.s.m.bin(c, Bin::Add, r, add)
                    }
                    None => {
                        let rb = bits(self, r);
                        let c = self.cur;
                        let (lo, hi) = self.exchange_halves(c, rb);
                        let (lo, hi) = (back(self, lo), back(self, hi));
                        match op {
                            Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
                            Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
                            Op::And => self.s.m.bin(c, Bin::And, lo, hi),
                            Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
                            _ => {
                                // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                                let code = match op {
                                    Op::MaxF => 35,
                                    Op::MinF => 36,
                                    Op::MinU => 40,
                                    Op::MaxU => 39,
                                    Op::MinI => 38,
                                    _ => 37,
                                };
                                self.s.op(c, &format!("binary.{sfx}"), Attr::ReadNone, ty, code, &[lo, hi])
                            }
                        }
                    }
                }
            }
        } else {
            r
        };
        // Host wave reductions exclude pixel helper lanes (giving them undefined
        // values per SM 6.0+ spec, which corrupts helper-lane loop bounds and
        // active-bit masks on triangle edges). Under `VICTORY_HELPER_OWN`, give
        // helper lanes the reduction identity (`ident` for active reductions, `0`
        // for prefix scans) instead of their own extrapolated input:
        // - `WaveActiveUMin` -> `u32::MAX`, `WaveActiveUMax` -> `0`: empty
        //   `[min, max]` range so helper lanes exit clustered light/decal loops
        //   in 0 iterations instead of diverging onto different light structs.
        // - `WaveActiveBitOr` -> `0`: empty bitmask so bit-walk loops exit in 0
        //   iterations.
        // This preserves wave-uniform `createHandleFromHeap(..., nonUniform=false)`
        // for active lanes without emitting `nonUniform=true` (which would cause
        // Intel IGC to emit a hidden backend waterfall loop).
        let r = if self.s.pixel && super::helper_own() {
            let helper = self.helper_lane();
            let c = self.cur;
            let neutral = if prefix.is_some() {
                if float { self.s.m.f32(0) } else { self.s.m.i32(0) }
            } else if float {
                self.as_float(id)
            } else {
                id
            };
            self.s.m.select(c, helper, neutral, r)
        } else {
            r
        };
        Ok(if float { self.as_int(r) } else { r })
    }

    /// `WaveActiveSum` of 64-bit floats (`f64(lo, hi)` in active lanes, `+0.0` elsewhere),
    /// returning the low (`!high`) or high (`high`) 32-bit word.
    fn active_f64_sum(
        &mut self,
        lo_val: Value,
        hi_val: Value,
        mask: Value,
        high: bool,
    ) -> Result<V, Why> {
        if self.mask_data == MaskData::None {
            return Err("a wave reduction in a mesh shader");
        }
        if let Some(&(r_lo, r_hi)) = self.f64_sums.get(&(self.cur_ir, lo_val, hi_val, mask)) {
            return Ok(if high { r_hi } else { r_lo });
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let lo_raw = self.i32_of(lo_val)?;
        let hi_raw = self.i32_of(hi_val)?;
        let z = self.s.m.i32(0);
        // Fast path: summing constant `1.0_f64` (`lo=0, hi=0x3FF0_0000`) over up to 64
        // active lanes is the exact integer count `n in 0..=64` whose binary64 low word
        // is always `0` and whose high word is `(f32_bits(n) >> 3) + 0x3800_0000` (for n>0).
        if !self.half_waves
            && self.s.m.known_i32_when(lo_raw, on) == Some(0)
            && self.s.m.known_i32_when(hi_raw, on) == Some(0x3FF0_0000)
        {
            self.s.flags |= flags::WAVE_OPS;
            let i32t = self.s.t.i32;
            let one_i32 = self.s.m.cast(c, Cast::ZExt, on, i32t);
            let (k0, ku) = (self.s.m.i8(0), self.s.m.i8(1));
            let mut cnt =
                self.s
                    .op(c, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[one_i32, k0, ku]);
            if !self.local && self.exchange.as_ref().is_some_and(|e| !e.small) {
                if !self.all_lanes(self.cur_ir) {
                    need(self.cur_ir);
                    return Err("a wave reduction where not every lane runs");
                }
                if self.multi_waves() > 0 {
                    cnt = self.exchange_multi_reduce(self.cur, super::wave::Op::AddU, cnt, 0)?;
                } else {
                    let (c0, c1) = self.exchange_halves(c, cnt);
                    cnt = self.s.m.bin(c, Bin::Add, c0, c1);
                }
            }
            let f = self.s.m.cast(c, Cast::UiToFp, cnt, self.s.t.f32);
            let mut fbits = self.as_int(f);
            let is_zero = self.s.m.cmp(c, pred::EQ, cnt, z);
            let k3 = self.s.m.i32(3);
            let exp_bias = self.s.m.i32(0x3800_0000);
            let shifted = self.s.m.bin(c, Bin::LShr, fbits, k3);
            let hi_nz = self.s.m.bin(c, Bin::Add, shifted, exp_bias);
            let mut r_hi = self.s.m.select(c, is_zero, z, hi_nz);
            let r_lo = z;
            if self.s.pixel && super::helper_own() {
                let helper = self.helper_lane();
                r_hi = self.s.m.select(c, helper, z, r_hi);
                fbits = self.s.m.select(c, helper, z, fbits);
            }
            self.f64_sums
                .insert((self.cur_ir, lo_val, hi_val, mask), (r_lo, r_hi));
            self.f64_exact_f32.insert((r_lo, r_hi), fbits);
            return Ok(if high { r_hi } else { r_lo });
        }
        let lo = self.s.m.select(c, on, lo_raw, z);
        let hi = self.s.m.select(c, on, hi_raw, z);
        let (mut r_lo, mut r_hi) = if host_doubles() {
            self.s.flags |= flags::WAVE_OPS | flags::DOUBLES;
            let f64t = self.s.m.double();
            let i32t = self.s.t.i32;
            let split_ty = self
                .s
                .m
                .named_struct("dx.types.splitdouble", vec![i32t, i32t]);
            let arg = self
                .s
                .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo, hi]);
            let (k0, k0b) = (self.s.m.i8(0), self.s.m.i8(0));
            let sum = self
                .s
                .op(c, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, &[arg, k0, k0b]);
            let split = self
                .s
                .op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[sum]);
            let r_lo = self.s.m.extract(c, split, 0);
            let r_hi = self.s.m.extract(c, split, 1);
            if self.exchange.is_some() {
                if !self.all_lanes(self.cur_ir) {
                    need(self.cur_ir);
                    return Err("a wave reduction where not every lane runs");
                }
                if self.multi_waves() > 0 {
                    let mw = self.multi_waves();
                    let (pair, bank_add, sync) = self.begin_multi_wave_exchange(self.cur, &[r_lo, r_hi]);
                    let c = self.cur;
                    let (_, active, off) = self.multi_wave_lane_off(c);
                    let lds = self.s.lds();
                    let idx0 = self.s.m.bin(c, Bin::Add, pair, off);
                    let ptr0 = self.s.m.element(c, lds, idx0);
                    let lo_raw = self.s.m.load(c, ptr0);
                    if let V::Inst(id) = lo_raw {
                        self.non_program_lds.insert(id);
                    }
                    let slot1_off = self.s.m.i32(mw);
                    let slot1_base = self.s.m.bin(c, Bin::Add, pair, slot1_off);
                    let idx1 = self.s.m.bin(c, Bin::Add, slot1_base, off);
                    let ptr1 = self.s.m.element(c, lds, idx1);
                    let hi_raw = self.s.m.load(c, ptr1);
                    if let V::Inst(id) = hi_raw {
                        self.non_program_lds.insert(id);
                    }
                    let lo_w = self.s.m.select(c, active, lo_raw, z);
                    let hi_w = self.s.m.select(c, active, hi_raw, z);
                    let d = self
                        .s
                        .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo_w, hi_w]);
                    let total = self
                        .s
                        .op(c, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, &[d, k0, k0b]);
                    let split = self
                        .s
                        .op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[total]);
                    let out = (self.s.m.extract(c, split, 0), self.s.m.extract(c, split, 1));
                    self.finish_multi_wave_exchange(c, bank_add, sync, 2);
                    out
                } else {
                    let exchanged = self.exchange_halves_multi(self.cur, &[r_lo, r_hi]);
                    let (lo0, lo1) = exchanged[0];
                    let (hi0, hi1) = exchanged[1];
                    let c = self.cur;
                    let d0 = self
                        .s
                        .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo0, hi0]);
                    let d1 = self
                        .s
                        .op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, &[lo1, hi1]);
                    let total = self.s.m.bin(c, Bin::Add, d0, d1);
                    let split = self
                        .s
                        .op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, &[total]);
                    (self.s.m.extract(c, split, 0), self.s.m.extract(c, split, 1))
                }
            } else {
                (r_lo, r_hi)
            }
        } else {
            // Pure-i32 IEEE-754 binary64 wave sum (no `DOUBLES` / `INT64` feature flags).
            self.s.flags |= flags::WAVE_OPS;
            let (mut r_lo, mut r_hi) = self.soft_active_f64_sum(lo, hi);
            if self.exchange.is_some() {
                if !self.all_lanes(self.cur_ir) {
                    need(self.cur_ir);
                    return Err("a wave reduction where not every lane runs");
                }
                if self.multi_waves() > 0 {
                    let mw = self.multi_waves();
                    let (pair, bank_add, sync) = self.begin_multi_wave_exchange(self.cur, &[r_lo, r_hi]);
                    let c = self.cur;
                    let (_, active, off) = self.multi_wave_lane_off(c);
                    let lds = self.s.lds();
                    let idx0 = self.s.m.bin(c, Bin::Add, pair, off);
                    let ptr0 = self.s.m.element(c, lds, idx0);
                    let lo_raw = self.s.m.load(c, ptr0);
                    if let V::Inst(id) = lo_raw {
                        self.non_program_lds.insert(id);
                    }
                    let slot1_off = self.s.m.i32(mw);
                    let slot1_base = self.s.m.bin(c, Bin::Add, pair, slot1_off);
                    let idx1 = self.s.m.bin(c, Bin::Add, slot1_base, off);
                    let ptr1 = self.s.m.element(c, lds, idx1);
                    let hi_raw = self.s.m.load(c, ptr1);
                    if let V::Inst(id) = hi_raw {
                        self.non_program_lds.insert(id);
                    }
                    let lo_w = self.s.m.select(c, active, lo_raw, z);
                    let hi_w = self.s.m.select(c, active, hi_raw, z);
                    (r_lo, r_hi) = self.soft_active_f64_sum(lo_w, hi_w);
                    self.finish_multi_wave_exchange(self.cur, bank_add, sync, 2);
                } else {
                    let exchanged = self.exchange_halves_multi(self.cur, &[r_lo, r_hi]);
                    let (lo0, lo1) = exchanged[0];
                    let (hi0, hi1) = exchanged[1];
                    (r_lo, r_hi) = self.soft_f64_add(lo0, hi0, lo1, hi1);
                }
            }
            (r_lo, r_hi)
        };
        if self.s.pixel && super::helper_own() {
            let helper = self.helper_lane();
            let c = self.cur;
            r_lo = self.s.m.select(c, helper, z, r_lo);
            r_hi = self.s.m.select(c, helper, z, r_hi);
        }
        self.f64_sums
            .insert((self.cur_ir, lo_val, hi_val, mask), (r_lo, r_hi));
        Ok(if high { r_hi } else { r_lo })
    }

    /// Decomposes an IEEE-754 binary64 `(lo, hi)` into integer components without `f64` ops:
    /// `(sign_bit, eff_exp, m_hi, m_lo, is_nan, is_pos_inf, is_neg_inf, is_finite_nz, is_pos_zero)`.
    fn soft_f64_decompose(&mut self, lo: V, hi: V) -> [V; 9] {
        let c = self.cur;
        let k0 = self.s.m.i32(0);
        let k1 = self.s.m.i32(1);
        let k20 = self.s.m.i32(20);
        let k7ff = self.s.m.i32(0x7FF);
        let sign_mask = self.s.m.i32(0x8000_0000);
        let frac_mask = self.s.m.i32(0x000F_FFFF);
        let imp_bit = self.s.m.i32(0x0010_0000);
        let ktrue = self.s.m.bool(true);

        let sign_raw = self.s.m.bin(c, Bin::And, hi, sign_mask);
        let sign_bit = self.s.m.cmp(c, pred::NE, sign_raw, k0);
        let not_sign = self.s.m.bin(c, Bin::Xor, sign_bit, ktrue);

        let exp = self.s.m.bin(c, Bin::LShr, hi, k20);
        let exp = self.s.m.bin(c, Bin::And, exp, k7ff);
        let frac_hi = self.s.m.bin(c, Bin::And, hi, frac_mask);
        let frac_any = self.s.m.bin(c, Bin::Or, frac_hi, lo);
        let frac_nz = self.s.m.cmp(c, pred::NE, frac_any, k0);
        let frac_zero = self.s.m.bin(c, Bin::Xor, frac_nz, ktrue);

        let is_special = self.s.m.cmp(c, pred::EQ, exp, k7ff);
        let not_special = self.s.m.bin(c, Bin::Xor, is_special, ktrue);
        let is_nan = self.s.m.bin(c, Bin::And, is_special, frac_nz);
        let is_inf = self.s.m.bin(c, Bin::And, is_special, frac_zero);
        let is_pos_inf = self.s.m.bin(c, Bin::And, is_inf, not_sign);
        let is_neg_inf = self.s.m.bin(c, Bin::And, is_inf, sign_bit);

        let exp_zero = self.s.m.cmp(c, pred::EQ, exp, k0);
        let is_zero = self.s.m.bin(c, Bin::And, exp_zero, frac_zero);
        let not_zero = self.s.m.bin(c, Bin::Xor, is_zero, ktrue);
        let is_pos_zero = self.s.m.bin(c, Bin::And, is_zero, not_sign);
        let is_sub = self.s.m.bin(c, Bin::And, exp_zero, frac_nz);
        let is_finite_nz = self.s.m.bin(c, Bin::And, not_special, not_zero);

        let eff_exp_nz = self.s.m.select(c, is_sub, k1, exp);
        let eff_exp = self.s.m.select(c, is_finite_nz, eff_exp_nz, k0);
        let imp_hi = self.s.m.bin(c, Bin::Or, frac_hi, imp_bit);
        let m_hi_nz = self.s.m.select(c, is_sub, frac_hi, imp_hi);
        let m_hi = self.s.m.select(c, is_finite_nz, m_hi_nz, k0);
        let m_lo = self.s.m.select(c, is_finite_nz, lo, k0);
        [
            sign_bit,
            eff_exp,
            m_hi,
            m_lo,
            is_nan,
            is_pos_inf,
            is_neg_inf,
            is_finite_nz,
            is_pos_zero,
        ]
    }

    /// Shifts a 53-bit significand `(m_hi, m_lo)` left by 4 guard bits (57 bits)
    /// and right by unsigned `shift` without shift-by-32 UB.
    fn soft_f64_shift_57(&mut self, m_hi: V, m_lo: V, shift: V) -> (V, V) {
        let c = self.cur;
        let k0 = self.s.m.i32(0);
        let k4 = self.s.m.i32(4);
        let k28 = self.s.m.i32(28);
        let k32 = self.s.m.i32(32);
        let k64 = self.s.m.i32(64);

        let hi4 = self.s.m.bin(c, Bin::Shl, m_hi, k4);
        let lo_top = self.s.m.bin(c, Bin::LShr, m_lo, k28);
        let raw_hi = self.s.m.bin(c, Bin::Or, hi4, lo_top);
        let raw_lo = self.s.m.bin(c, Bin::Shl, m_lo, k4);

        let is_lt32 = self.s.m.cmp(c, pred::IULT, shift, k32);
        let is_ge32 = self.s.m.cmp(c, pred::IUGE, shift, k32);
        let is_lt64 = self.s.m.cmp(c, pred::IULT, shift, k64);
        let is_mid = self.s.m.bin(c, Bin::And, is_ge32, is_lt64);

        let sh_small = self.s.m.select(c, is_lt32, shift, k0);
        let sh_zero = self.s.m.cmp(c, pred::EQ, sh_small, k0);
        let inv_raw = self.s.m.bin(c, Bin::Sub, k32, sh_small);
        let inv_small = self.s.m.select(c, sh_zero, k0, inv_raw);
        let hi_lt32 = self.s.m.bin(c, Bin::LShr, raw_hi, sh_small);
        let lo_sh = self.s.m.bin(c, Bin::LShr, raw_lo, sh_small);
        let hi_carry = self.s.m.bin(c, Bin::Shl, raw_hi, inv_small);
        let hi_carry = self.s.m.select(c, sh_zero, k0, hi_carry);
        let lo_lt32 = self.s.m.bin(c, Bin::Or, lo_sh, hi_carry);

        let mid_raw = self.s.m.bin(c, Bin::Sub, shift, k32);
        let sh_mid = self.s.m.select(c, is_mid, mid_raw, k0);
        let lo_mid = self.s.m.bin(c, Bin::LShr, raw_hi, sh_mid);

        let s_hi = self.s.m.select(c, is_lt32, hi_lt32, k0);
        let lo_ge32 = self.s.m.select(c, is_lt64, lo_mid, k0);
        let s_lo = self.s.m.select(c, is_lt32, lo_lt32, lo_ge32);
        (s_hi, s_lo)
    }

    /// Packs a signed 64-bit fixed-point value `(tot_hi, tot_lo) * 2^(base_exp - 1075)`
    /// into IEEE-754 binary64 `(r_lo, r_hi)` with round-to-nearest-even.
    #[allow(clippy::too_many_arguments)]
    fn soft_f64_pack(
        &mut self,
        tot_hi: V,
        tot_lo: V,
        base_exp: V,
        any_nan: V,
        any_pos_inf: V,
        any_neg_inf: V,
        neg_zero_if_zero: V,
    ) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k0 = self.s.m.i32(0);
        let k1 = self.s.m.i32(1);
        let k20 = self.s.m.i32(20);
        let k31 = self.s.m.i32(31);
        let k32 = self.s.m.i32(32);
        let k52 = self.s.m.i32(52);
        let k63 = self.s.m.i32(63);
        let k64 = self.s.m.i32(64);
        let k2047 = self.s.m.i32(2047);
        let sign_mask = self.s.m.i32(0x8000_0000);
        let frac_mask = self.s.m.i32(0x000F_FFFF);
        let imp_bit = self.s.m.i32(0x0010_0000);
        let ovf_bit = self.s.m.i32(0x0020_0000);
        let inf_exp = self.s.m.i32(0x7FF0_0000);
        let qnan_hi = self.s.m.i32(0x7FF8_0000);

        // Sign and 64-bit two's-complement magnitude.
        let res_neg = self.s.m.cmp(c, pred::SLT, tot_hi, k0);
        let neg_lo = self.s.m.bin(c, Bin::Sub, k0, tot_lo);
        let lo_nz = self.s.m.cmp(c, pred::NE, tot_lo, k0);
        let borrow = self.s.m.select(c, lo_nz, k1, k0);
        let neg_hi = self.s.m.bin(c, Bin::Sub, k0, tot_hi);
        let neg_hi = self.s.m.bin(c, Bin::Sub, neg_hi, borrow);
        let abs_lo = self.s.m.select(c, res_neg, neg_lo, tot_lo);
        let abs_hi = self.s.m.select(c, res_neg, neg_hi, tot_hi);
        let any_mag = self.s.m.bin(c, Bin::Or, abs_hi, abs_lo);
        let is_zero_mag = self.s.m.cmp(c, pred::EQ, any_mag, k0);

        // MSB position in 0..=63 via DXIL `FirstbitHi` (opcode 33: bit index from top).
        let hi_nz = self.s.m.cmp(c, pred::NE, abs_hi, k0);
        let lz_hi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 33, &[abs_hi]);
        let lz_lo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 33, &[abs_lo]);
        let msb_hi = self.s.m.bin(c, Bin::Sub, k63, lz_hi);
        let msb_lo = self.s.m.bin(c, Bin::Sub, k31, lz_lo);
        let msb_nz = self.s.m.select(c, hi_nz, msb_hi, msb_lo);
        let msb = self.s.m.select(c, is_zero_mag, k0, msb_nz);

        // Target biased exponent when normalized to bit 52.
        let exp_out = self.s.m.bin(c, Bin::Add, base_exp, msb);
        let exp_out = self.s.m.bin(c, Bin::Sub, exp_out, k52);
        let is_norm = self.s.m.cmp(c, pred::SGE, exp_out, k1);

        // Signed right-shift (> 0 right-shift in 1..=11; <= 0 left-shift in 0..=52).
        let rsh_norm = self.s.m.bin(c, Bin::Sub, msb, k52);
        let rsh_sub = self.s.m.bin(c, Bin::Sub, k1, base_exp);
        let shift_right = self.s.m.select(c, is_norm, rsh_norm, rsh_sub);
        let do_rsh = self.s.m.cmp(c, pred::SGT, shift_right, k0);

        // Right-shift path with round-to-nearest-even (`rsh` in 1..=11 for any non-zero sum).
        let rsh_lt32 = self.s.m.cmp(c, pred::IULT, shift_right, k32);
        let rsh_ok = self.s.m.bin(c, Bin::And, do_rsh, rsh_lt32);
        let r = self.s.m.select(c, rsh_ok, shift_right, k1);
        let inv_r = self.s.m.bin(c, Bin::Sub, k32, r);
        let q_hi = self.s.m.bin(c, Bin::LShr, abs_hi, r);
        let q_lo_a = self.s.m.bin(c, Bin::LShr, abs_lo, r);
        let q_lo_b = self.s.m.bin(c, Bin::Shl, abs_hi, inv_r);
        let q_lo = self.s.m.bin(c, Bin::Or, q_lo_a, q_lo_b);
        let rem = self.s.m.bin(c, Bin::Shl, abs_lo, inv_r);
        let gt_half = self.s.m.cmp(c, pred::IUGT, rem, sign_mask);
        let eq_half = self.s.m.cmp(c, pred::EQ, rem, sign_mask);
        let q_bit0 = self.s.m.bin(c, Bin::And, q_lo, k1);
        let q_odd = self.s.m.cmp(c, pred::NE, q_bit0, k0);
        let tie_up = self.s.m.bin(c, Bin::And, eq_half, q_odd);
        let round_up = self.s.m.bin(c, Bin::Or, gt_half, tie_up);
        let inc = self.s.m.select(c, round_up, k1, k0);
        let r_m_lo = self.s.m.bin(c, Bin::Add, q_lo, inc);
        let r_lo_zero = self.s.m.cmp(c, pred::EQ, r_m_lo, k0);
        let carry_lo = self.s.m.bin(c, Bin::And, round_up, r_lo_zero);
        let carry_inc = self.s.m.select(c, carry_lo, k1, k0);
        let r_m_hi = self.s.m.bin(c, Bin::Add, q_hi, carry_inc);

        // Left-shift path (`lsh` in 0..=52, exact).
        let lsh_raw = self.s.m.bin(c, Bin::Sub, k0, shift_right);
        let lsh = self.s.m.select(c, do_rsh, k0, lsh_raw);
        let lsh_lt32 = self.s.m.cmp(c, pred::IULT, lsh, k32);
        let lsh_ge32 = self.s.m.cmp(c, pred::IUGE, lsh, k32);
        let lsh_lt64 = self.s.m.cmp(c, pred::IULT, lsh, k64);
        let lsh_mid = self.s.m.bin(c, Bin::And, lsh_ge32, lsh_lt64);
        let lsh_s = self.s.m.select(c, lsh_lt32, lsh, k0);
        let lsh_zero = self.s.m.cmp(c, pred::EQ, lsh_s, k0);
        let inv_l_raw = self.s.m.bin(c, Bin::Sub, k32, lsh_s);
        let inv_l = self.s.m.select(c, lsh_zero, k0, inv_l_raw);
        let l_hi_a = self.s.m.bin(c, Bin::Shl, abs_hi, lsh_s);
        let l_hi_b = self.s.m.bin(c, Bin::LShr, abs_lo, inv_l);
        let l_hi_b = self.s.m.select(c, lsh_zero, k0, l_hi_b);
        let l_hi_small = self.s.m.bin(c, Bin::Or, l_hi_a, l_hi_b);
        let l_lo_small = self.s.m.bin(c, Bin::Shl, abs_lo, lsh_s);
        let lsh_big_raw = self.s.m.bin(c, Bin::Sub, lsh, k32);
        let lsh_big = self.s.m.select(c, lsh_mid, lsh_big_raw, k0);
        let l_hi_big = self.s.m.bin(c, Bin::Shl, abs_lo, lsh_big);
        let l_hi_big = self.s.m.select(c, lsh_lt64, l_hi_big, k0);
        let l_m_hi = self.s.m.select(c, lsh_lt32, l_hi_small, l_hi_big);
        let l_m_lo = self.s.m.select(c, lsh_lt32, l_lo_small, k0);

        let m_hi = self.s.m.select(c, do_rsh, r_m_hi, l_m_hi);
        let m_lo = self.s.m.select(c, do_rsh, r_m_lo, l_m_lo);

        // Rounding carry adjustment and exponent packing.
        let m_ovf = self.s.m.bin(c, Bin::And, m_hi, ovf_bit);
        let carry_norm = self.s.m.cmp(c, pred::NE, m_ovf, k0);
        let exp_norm_inc = self.s.m.select(c, carry_norm, k1, k0);
        let final_exp_norm = self.s.m.bin(c, Bin::Add, exp_out, exp_norm_inc);
        let m_imp = self.s.m.bin(c, Bin::And, m_hi, imp_bit);
        let prom_sub = self.s.m.cmp(c, pred::NE, m_imp, k0);
        let final_exp_sub = self.s.m.select(c, prom_sub, k1, k0);
        let final_exp = self.s.m.select(c, is_norm, final_exp_norm, final_exp_sub);

        let frac_raw = self.s.m.bin(c, Bin::And, m_hi, frac_mask);
        let carry_and_norm = self.s.m.bin(c, Bin::And, is_norm, carry_norm);
        let frac_hi = self.s.m.select(c, carry_and_norm, k0, frac_raw);
        let pack_lo = self.s.m.select(c, carry_and_norm, k0, m_lo);
        let sign_word = self.s.m.select(c, res_neg, sign_mask, k0);
        let exp_sh = self.s.m.bin(c, Bin::Shl, final_exp, k20);
        let exp_frac = self.s.m.bin(c, Bin::Or, exp_sh, frac_hi);
        let pack_hi = self.s.m.bin(c, Bin::Or, sign_word, exp_frac);

        // Overflow -> signed Inf; zero magnitude -> signed zero.
        let is_over = self.s.m.cmp(c, pred::SGE, final_exp, k2047);
        let over_hi = self.s.m.bin(c, Bin::Or, sign_word, inf_exp);
        let fin_hi = self.s.m.select(c, is_over, over_hi, pack_hi);
        let fin_lo = self.s.m.select(c, is_over, k0, pack_lo);

        let zero_hi = self.s.m.select(c, neg_zero_if_zero, sign_mask, k0);
        let fin_hi = self.s.m.select(c, is_zero_mag, zero_hi, fin_hi);
        let fin_lo = self.s.m.select(c, is_zero_mag, k0, fin_lo);

        // Special values: NaN / Inf + (-Inf) -> qNaN, +Inf -> +Inf, -Inf -> -Inf.
        let both_inf = self.s.m.bin(c, Bin::And, any_pos_inf, any_neg_inf);
        let out_nan = self.s.m.bin(c, Bin::Or, any_nan, both_inf);
        let neg_inf_hi = self.s.m.i32(0xFFF0_0000);
        let r_hi = self.s.m.select(c, any_neg_inf, neg_inf_hi, fin_hi);
        let r_lo = self.s.m.select(c, any_neg_inf, k0, fin_lo);
        let r_hi = self.s.m.select(c, any_pos_inf, inf_exp, r_hi);
        let r_lo = self.s.m.select(c, any_pos_inf, k0, r_lo);
        let r_hi = self.s.m.select(c, out_nan, qnan_hi, r_hi);
        let r_lo = self.s.m.select(c, out_nan, k0, r_lo);
        (r_lo, r_hi)
    }

    /// Divergence-safe wave-wide IEEE-754 binary64 sum using `WaveActiveMax(u32)` +
    /// three signed 20-bit limbs reduced with `WaveActiveSum(i32)` (no hardware FP64).
    fn soft_active_f64_sum(&mut self, lo: V, hi: V) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k0 = self.s.m.i32(0);
        let k1 = self.s.m.i32(1);
        let k2 = self.s.m.i32(2);
        let k4 = self.s.m.i32(4);
        let k8 = self.s.m.i32(8);
        let k12 = self.s.m.i32(12);
        let k16 = self.s.m.i32(16);
        let k20 = self.s.m.i32(20);
        let mask20 = self.s.m.i32(0x000F_FFFF);
        let mask12 = self.s.m.i32(0x0000_0FFF);
        let mask8 = self.s.m.i32(0x0000_00FF);

        let [sign_bit, eff_exp, m_hi, m_lo, is_nan, is_pos_inf, is_neg_inf, is_finite_nz, is_pos_zero] =
            self.soft_f64_decompose(lo, hi);

        let b0 = self.s.m.select(c, is_nan, k1, k0);
        let b1 = self.s.m.select(c, is_pos_inf, k2, k0);
        let b2 = self.s.m.select(c, is_neg_inf, k4, k0);
        let b3 = self.s.m.select(c, is_finite_nz, k8, k0);
        let b4 = self.s.m.select(c, is_pos_zero, k16, k0);
        let spec = self.s.m.bin(c, Bin::Or, b0, b1);
        let spec = self.s.m.bin(c, Bin::Or, spec, b2);
        let spec = self.s.m.bin(c, Bin::Or, spec, b3);
        let spec = self.s.m.bin(c, Bin::Or, spec, b4);

        let op_or = self.s.m.i8(1);
        let any_spec = self
            .s
            .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[spec, op_or]);
        let op_max = self.s.m.i8(3);
        let u1 = self.s.m.i8(1);
        let max_exp = self
            .s
            .op(c, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[eff_exp, op_max, u1]);

        let shift = self.s.m.bin(c, Bin::Sub, max_exp, eff_exp);
        let (s_hi, s_lo) = self.soft_f64_shift_57(m_hi, m_lo, shift);

        // Split 57-bit `(s_hi, s_lo)` into three 20-bit limbs so up to 64 lanes never overflow i32.
        let l0 = self.s.m.bin(c, Bin::And, s_lo, mask20);
        let s_lo_20 = self.s.m.bin(c, Bin::LShr, s_lo, k20);
        let l1_lo = self.s.m.bin(c, Bin::And, s_lo_20, mask12);
        let s_hi_8 = self.s.m.bin(c, Bin::And, s_hi, mask8);
        let l1_hi = self.s.m.bin(c, Bin::Shl, s_hi_8, k12);
        let l1 = self.s.m.bin(c, Bin::Or, l1_lo, l1_hi);
        let s_hi_shr8 = self.s.m.bin(c, Bin::LShr, s_hi, k8);
        let l2 = self.s.m.bin(c, Bin::And, s_hi_shr8, mask20);

        let neg_l0 = self.s.m.bin(c, Bin::Sub, k0, l0);
        let neg_l1 = self.s.m.bin(c, Bin::Sub, k0, l1);
        let neg_l2 = self.s.m.bin(c, Bin::Sub, k0, l2);
        let a0 = self.s.m.select(c, sign_bit, neg_l0, l0);
        let a1 = self.s.m.select(c, sign_bit, neg_l1, l1);
        let a2 = self.s.m.select(c, sign_bit, neg_l2, l2);

        let op_add = self.s.m.i8(0);
        let s0 = self.s.m.i8(0);
        let sum0 = self.s.op(c, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[a0, op_add, s0]);
        let sum1 = self.s.op(c, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[a1, op_add, s0]);
        let sum2 = self.s.op(c, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[a2, op_add, s0]);

        // Recombine signed limbs with exact two's-complement carry propagation into `(tot_hi, tot_lo)`.
        let r0 = self.s.m.bin(c, Bin::And, sum0, mask20);
        let c0 = self.s.m.bin(c, Bin::AShr, sum0, k20);
        let t1 = self.s.m.bin(c, Bin::Add, sum1, c0);
        let r1 = self.s.m.bin(c, Bin::And, t1, mask20);
        let c1 = self.s.m.bin(c, Bin::AShr, t1, k20);
        let t2 = self.s.m.bin(c, Bin::Add, sum2, c1);

        let r1_shl20 = self.s.m.bin(c, Bin::Shl, r1, k20);
        let tot_lo = self.s.m.bin(c, Bin::Or, r0, r1_shl20);
        let r1_shr12 = self.s.m.bin(c, Bin::LShr, r1, k12);
        let t2_shl8 = self.s.m.bin(c, Bin::Shl, t2, k8);
        let tot_hi = self.s.m.bin(c, Bin::Or, r1_shr12, t2_shl8);

        let spec_nan = self.s.m.bin(c, Bin::And, any_spec, k1);
        let any_nan = self.s.m.cmp(c, pred::NE, spec_nan, k0);
        let spec_pinf = self.s.m.bin(c, Bin::And, any_spec, k2);
        let any_pos_inf = self.s.m.cmp(c, pred::NE, spec_pinf, k0);
        let spec_ninf = self.s.m.bin(c, Bin::And, any_spec, k4);
        let any_neg_inf = self.s.m.cmp(c, pred::NE, spec_ninf, k0);
        let k24 = self.s.m.i32(24);
        let spec_fnz_pz = self.s.m.bin(c, Bin::And, any_spec, k24);
        let any_fnz_or_pz = self.s.m.cmp(c, pred::NE, spec_fnz_pz, k0);
        let ktrue = self.s.m.bool(true);
        let neg_zero_if_zero = self.s.m.bin(c, Bin::Xor, any_fnz_or_pz, ktrue);
        let base_exp = self.s.m.bin(c, Bin::Sub, max_exp, k4);
        self.soft_f64_pack(tot_hi, tot_lo, base_exp, any_nan, any_pos_inf, any_neg_inf, neg_zero_if_zero)
    }

    /// Two-operand software IEEE-754 binary64 addition (`(lo0, hi0) + (lo1, hi1)`),
    /// used to combine Wave64 halves when host lacks hardware FP64.
    fn soft_f64_add(&mut self, lo0: V, hi0: V, lo1: V, hi1: V) -> (V, V) {
        let c = self.cur;
        let k0 = self.s.m.i32(0);
        let k1 = self.s.m.i32(1);
        let k4 = self.s.m.i32(4);

        let [s0, e0, mh0, ml0, nan0, pinf0, ninf0, fnz0, pz0] = self.soft_f64_decompose(lo0, hi0);
        let [s1, e1, mh1, ml1, nan1, pinf1, ninf1, fnz1, pz1] = self.soft_f64_decompose(lo1, hi1);

        let e0_ge = self.s.m.cmp(c, pred::IUGE, e0, e1);
        let max_exp = self.s.m.select(c, e0_ge, e0, e1);
        let d0 = self.s.m.bin(c, Bin::Sub, max_exp, e0);
        let d1 = self.s.m.bin(c, Bin::Sub, max_exp, e1);
        let (sh0_hi, sh0_lo) = self.soft_f64_shift_57(mh0, ml0, d0);
        let (sh1_hi, sh1_lo) = self.soft_f64_shift_57(mh1, ml1, d1);

        let signed64 = |l: &mut Self, neg: V, hi: V, lo: V| -> (V, V) {
            let n_lo = l.s.m.bin(c, Bin::Sub, k0, lo);
            let lo_nz = l.s.m.cmp(c, pred::NE, lo, k0);
            let brw = l.s.m.select(c, lo_nz, k1, k0);
            let neg_hi0 = l.s.m.bin(c, Bin::Sub, k0, hi);
            let n_hi = l.s.m.bin(c, Bin::Sub, neg_hi0, brw);
            (l.s.m.select(c, neg, n_hi, hi), l.s.m.select(c, neg, n_lo, lo))
        };
        let (a_hi, a_lo) = signed64(self, s0, sh0_hi, sh0_lo);
        let (b_hi, b_lo) = signed64(self, s1, sh1_hi, sh1_lo);

        let tot_lo = self.s.m.bin(c, Bin::Add, a_lo, b_lo);
        let lo_wrap = self.s.m.cmp(c, pred::IULT, tot_lo, a_lo);
        let carry = self.s.m.select(c, lo_wrap, k1, k0);
        let hi_sum = self.s.m.bin(c, Bin::Add, a_hi, b_hi);
        let tot_hi = self.s.m.bin(c, Bin::Add, hi_sum, carry);

        let any_nan = self.s.m.bin(c, Bin::Or, nan0, nan1);
        let any_pos_inf = self.s.m.bin(c, Bin::Or, pinf0, pinf1);
        let any_neg_inf = self.s.m.bin(c, Bin::Or, ninf0, ninf1);
        let any_fnz = self.s.m.bin(c, Bin::Or, fnz0, fnz1);
        let any_pz = self.s.m.bin(c, Bin::Or, pz0, pz1);
        let any_pos_or_nz = self.s.m.bin(c, Bin::Or, any_fnz, any_pz);
        let ktrue = self.s.m.bool(true);
        let neg_zero_if_zero = self.s.m.bin(c, Bin::Xor, any_pos_or_nz, ktrue);
        let base_exp = self.s.m.bin(c, Bin::Sub, max_exp, k4);
        self.soft_f64_pack(tot_hi, tot_lo, base_exp, any_nan, any_pos_inf, any_neg_inf, neg_zero_if_zero)
    }

    /// The sum of two 16-bit floats (the low halves of `a` and `b`) as the console's
    /// `v_add_f16` gives it: added in f32 and rounded to 16 bits, to nearest
    /// ([`Self::f16_nearest`]).
    fn add_halves(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let f32t = self.s.t.f32;
        let low = self.s.m.i32(0xFFFF);
        let wide = |l: &mut Self, x: V| {
            let h = l.s.m.bin(c, Bin::And, x, low);
            l.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h])
        };
        let (fa, fb) = (wide(self, a), wide(self, b));
        let f = self.s.m.bin(c, Bin::Add, fa, fb);
        self.f16_nearest(f)
    }

    /// `WaveActiveSum` of 16-bit floats (`x`: each lane's term in its low half, +0 in the
    /// lanes outside the mask), bit for bit as the console adds it: every addition rounds to
    /// 16 bits, so the order counts, and the compiler's is the balanced tree over the lanes
    /// in their order (lanes 2k and 2k+1, then pairs, ... then the wave's two halves;
    /// [`super::wave::buddies`]). Each lane adds its partner's partial sum, read from the
    /// lane whose number differs in one bit, step by step; two host waves of 32 then exchange
    /// their halves' sums for the last addition. The high half of the result is lane 0's,
    /// which no `v_add_f16` writes.
    /// That needs every lane of a full wave there to be read: refused where not every lane
    /// runs, in a thread group that does not fill its waves, and for each half-wave on its
    /// own (half a sum is no sum).
    fn half_sum(&mut self, x: V) -> Result<V, Why> {
        const WHERE: Why = "a wave sum of 16-bit floats where not every lane runs";
        let threads = self.s.threads.ok_or("a wave sum of 16-bit floats outside compute")?;
        if threads.iter().product::<u32>() % 64 != 0 {
            return Err("a wave sum of 16-bit floats in a wave that is not full");
        }
        if self.local {
            return Err("a wave sum of 16-bit floats in a half-wave");
        }
        // two host waves of 32 that exchange, or one host wave of 64 lanes
        let halves = match (&self.exchange, self.s.wave_size) {
            (Some(e), _) if !e.small => true,
            (None, Some(64)) if self.x.p.wave64 => false,
            _ => return Err("a wave sum of 16-bit floats on these waves"),
        };
        let every = if halves {
            self.all_lanes(self.cur_ir)
        } else {
            all_lane_blocks(self.x.st).is_some_and(|all| all.get(self.cur_ir).copied().unwrap_or(false))
        };
        if !every {
            if halves {
                need(self.cur_ir);
            }
            return Err(WHERE);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let mut sum = x;
        for step in 0..if halves { 5 } else { 6 } {
            let bit = self.s.m.i32(1 << step);
            let partner = self.s.m.bin(c, Bin::Xor, lane, bit);
            let theirs = self.read_lane(sum, partner);
            sum = self.add_halves(sum, theirs);
        }
        let (high, low, zero) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF), self.s.m.i32(0));
        let first = self.read_lane(x, zero);
        let first = self.s.m.bin(c, Bin::And, first, high);
        let sum = self.s.m.bin(c, Bin::And, sum, low);
        let mine = self.s.m.bin(c, Bin::Or, first, sum);
        if !halves {
            return Ok(mine);
        }
        let (lo, hi) = self.exchange_halves(c, mine);
        let c = self.cur;
        let total = self.add_halves(lo, hi);
        let total = self.s.m.bin(c, Bin::And, total, low);
        let first = self.s.m.bin(c, Bin::And, lo, high);
        Ok(self.s.m.bin(c, Bin::Or, first, total))
    }

    /// A whole-wave reduction (or sum prefix) of `arg` over the host wave.
    fn wave_reduce(
        &mut self,
        c: usize,
        op: super::wave::Op,
        prefix: Option<bool>,
        arg: V,
        ty: super::bitcode::Ty,
        sfx: &str,
    ) -> Result<V, Why> {
        use super::wave::Op;
        let i32t = self.s.t.i32;
        Ok(match (op, prefix) {
            (Op::AddU | Op::AddF, Some(inclusive)) => {
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    self.s.m.bin(c, Bin::Add, r, arg)
                } else {
                    r
                }
            }
            (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
            (Op::Or | Op::And | Op::Xor, None) => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s
                    .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            (_, None) => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(
                    c,
                    &format!("waveActiveOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    119,
                    &[arg, k, u],
                )
            }
        })
    }

    fn run(mut self, licm: bool) -> Result<Lowered, Stop> {
        let p = self.x.p;
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        for (n, &b) in order.iter().enumerate() {
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Immediate dominators over reachable IR blocks (Cooper-Harvey-Kennedy).
        let entry = order[0];
        self.entry_ir = entry;
        self.idom = vec![usize::MAX; p.blocks.len()];
        self.idom[entry] = entry;
        let intersect = |idom: &[usize], rpo: &[usize], mut a: usize, mut b: usize| {
            while a != b {
                while rpo[a] > rpo[b] {
                    a = idom[a];
                }
                while rpo[b] > rpo[a] {
                    b = idom[b];
                }
            }
            a
        };
        let mut dom_changed = true;
        while dom_changed {
            dom_changed = false;
            for &b in order.iter().skip(1) {
                let mut new_idom = usize::MAX;
                for &q in &p.blocks[b].preds {
                    if self.block[q].is_some() && self.idom[q] != usize::MAX {
                        new_idom = if new_idom == usize::MAX {
                            q
                        } else {
                            intersect(&self.idom, &self.rpo, q, new_idom)
                        };
                    }
                }
                if new_idom != usize::MAX && new_idom != self.idom[b] {
                    self.idom[b] = new_idom;
                    dom_changed = true;
                }
            }
        }
        // Loop headers count iterations (`LOOP_LIMIT`), except compile-time
        // counted scalar loops when `VICTORY_COUNTED_LOOPS=1`.
        let counted_on = super::counted_loops_on();
        let mut counted = None;
        for &b in &order {
            let back = |q: usize| self.block[q].is_some() && self.rpo[b] <= self.rpo[q];
            let header = p.blocks[b].preds.iter().copied().any(back);
            if header
                && (!counted_on
                    || counted
                        .get_or_insert_with(|| super::counted::Counted::new(p))
                        .passes(b, back)
                        .is_none())
            {
                let blk = self.block[b].expect("reachable");
                let phi = self.s.m.phi(blk, self.s.t.i32);
                self.counters.insert(b, (phi, Vec::new()));
            }
        }
        // Pixel shaders with nested loops share a cumulative iteration budget
        // across all loop backedges so multiplicative loop depths (e.g.
        // 128 * 128 * 128) cannot hang the GPU on stale/unbounded light lists.
        if self.s.pixel
            && self.counters.len() >= 2
            && !self.counters.contains_key(&entry)
            && self.has_nested_loops()
        {
            let alloc = self.s.m.alloca_array(self.s.entry, self.s.t.i32, 1);
            let zero = self.s.m.i32(0);
            let ptr = self.s.m.element(self.s.entry, alloc, zero);
            self.s.m.store(self.s.entry, ptr, zero);
            self.pixel_budget = Some(ptr);
        }
        self.cur = self.s.entry;
        self.find_sections();
        self.compute_uniform_sets(&order);
        self.compute_known_some_and_guarded_uniform(&order);
        self.compute_value_uses();
        if !LANE_PAIRS.get() {
            if self.is_wave_size_agnostic_w32(&order) {
                self.console_lanes = false;
                self.s.wave_size = None;
                if let Some(t) = &mut self.wave_telemetry {
                    t.wave_size = None;
                    t.flags &= !(WAVE_FLAG_PIN_FORCE32
                        | WAVE_FLAG_PIN_LDS_ONLY
                        | WAVE_FLAG_PIN_LANES_ONLY
                        | WAVE_FLAG_PIN_BOTH);
                    t.flags |= WAVE_FLAG_OMITTED_W32_AG;
                }
            } else if self.can_use_w32_wave_local(&order) {
                self.console_lanes = false;
                self.w32_var_wave = true;
                self.s.wave_size = None;
                if let Some(t) = &mut self.wave_telemetry {
                    t.wave_size = None;
                    t.flags &= !(WAVE_FLAG_PIN_FORCE32
                        | WAVE_FLAG_PIN_LDS_ONLY
                        | WAVE_FLAG_PIN_LANES_ONLY
                        | WAVE_FLAG_PIN_BOTH);
                    t.flags |= WAVE_FLAG_OMITTED_W32_AG;
                }
            }
            let had_wave_before_mw = self.s.wave_size.is_some();
            self.try_enable_multi_wave_exchange(&order);
            if had_wave_before_mw && self.s.wave_size.is_none()
                && let Some(t) = &mut self.wave_telemetry
            {
                t.wave_size = None;
                t.flags &= !(WAVE_FLAG_PIN_FORCE32
                    | WAVE_FLAG_PIN_LDS_ONLY
                    | WAVE_FLAG_PIN_LANES_ONLY
                    | WAVE_FLAG_PIN_BOTH);
                t.flags |= WAVE_FLAG_OMITTED_MULTI_WAVE;
            } else if self.can_use_local_variable_wave(&order) {
                self.local_var_wave = true;
                self.s.wave_size = None;
                if let Some(t) = &mut self.wave_telemetry {
                    t.wave_size = None;
                    t.flags &= !(WAVE_FLAG_PIN_FORCE32
                        | WAVE_FLAG_PIN_LDS_ONLY
                        | WAVE_FLAG_PIN_LANES_ONLY
                        | WAVE_FLAG_PIN_BOTH);
                    t.flags |= WAVE_FLAG_OMITTED_LOCAL_VAR;
                }
            }
        }
        self.inputs()?;
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
            self.block[order[0]] = Some(self.cur);
        }
        for &b in &order {
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, b, i));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, b, i));
                        if self.guarded_uniform_plan.contains_key(&phi.value) {
                            let uv = self.s.m.phi(self.cur, self.s.t.i32);
                            self.uniform_phis.push((uv, b, i));
                            self.guarded_uniform_val.insert(phi.value, uv);
                        }
                        if self.scalars.needed.contains(&phi.value)
                            && !self.bad.contains_key(&phi.value)
                        {
                            let fv = self.s.m.phi(self.cur, self.s.t.i32);
                            self.free_phis.push((fv, b, i));
                            self.free.insert(phi.value, fv);
                        }
                        Val::I32(v)
                    }
                };
                self.vals.insert(phi.value, val);
            }
            if self.split_lds.as_ref().is_some_and(|p| p.block_entry[b]) {
                self.lds_meeting();
            }
            self.lds_fence = LdsFenceState::Entry;
            let mut i = 0;
            while i < p.blocks[b].insts.len() {
                if self.s.threads.is_some()
                    && self.s.mesh.is_none()
                    && let Some(next_i) = self.try_coalesce_guarded_cs_run(b, i)?
                {
                    i = next_i;
                    continue;
                }
                if let Some(next_i) = self.try_batch_readfirstlane(b, i)? {
                    i = next_i;
                    continue;
                }
                self.inst(b, i)?;
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    for j in i + 1..end {
                        self.section_inst(b, j, i);
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            self.mask_ok = self.mask_data == MaskData::Console;
            if self.split_lds.as_ref().is_some_and(|p| p.block_exit[b]) {
                self.lds_meeting();
            }
            self.tail[b] = Some(self.cur);
            self.exit(b)?;
        }
        self.fill_phis()?;
        if let Some(plan) = &self.exchange
            && !plan.small
            && !self.local
        {
            let bank_slots = plan.bank_slots;
            let slot_stride = plan.slot_stride();
            let num_banks = plan.num_banks;
            let bank_stride = plan.bank_stride;
            self.s
                .m
                .fuse_exchanges(&mut self.exchanges, bank_slots, slot_stride);
            self.s
                .m
                .optimize_exchanges(&self.exchanges, num_banks, bank_stride);
        }
        if !self.split_lds_barriers.is_empty() {
            let mut all_dxil: HashSet<usize> = HashSet::new();
            for ir_b in 0..p.blocks.len() {
                if self.all_lanes(ir_b) {
                    if let Some(db) = self.block.get(ir_b).copied().flatten() {
                        all_dxil.insert(db);
                    }
                    if let Some(db) = self.tail.get(ir_b).copied().flatten() {
                        all_dxil.insert(db);
                    }
                }
            }
            self.s.m.prune_redundant_split_lds_barriers(
                &self.split_lds_barriers,
                &self.non_program_lds,
                self.program_lds_dwords,
                &all_dxil,
            );
        }
        if super::group_sync() == 3 && self.x.native.stage == HwStage::Cs && !LANE_PAIRS.get() {
            // (The number of this host wave, where they come in pairs of 32 lanes.)
            let pairs = self.halves.is_some() && self.s.wave_size == Some(32);
            let base = if pairs { self.wave_base() } else { None };
            super::meet::lower(&mut self.s, &self.title_waits, base);
        }
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        let root_srvs = self.s.root_srvs.iter().map(|r| r.0).collect();
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let cmp_samplers = self.s.cmp_samplers;
        if LANE_PAIRS.get() {
            self.s
                .pair_lanes(meeting_mode())
                .map_err(|w| unsupported(0, w))?;
        }
        let had_wave_before_opt = self.s.wave_size.is_some();
        self.s.optimise_module();
        if licm {
            let moved = self.s.m.hoist_water_handles();
            eprintln!("water LICM: {moved} loop-header instructions moved");
        }
        if let Some(t) = &mut self.wave_telemetry {
            if had_wave_before_opt && self.s.wave_size.is_none() {
                t.flags &= !(WAVE_FLAG_PIN_FORCE32
                    | WAVE_FLAG_PIN_LDS_ONLY
                    | WAVE_FLAG_PIN_LANES_ONLY
                    | WAVE_FLAG_PIN_BOTH);
                t.flags |= WAVE_FLAG_OMITTED_DCE;
            }
            t.wave_size = self.s.wave_size;
            if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                eprintln!(
                    "WAVE-FINAL wave={:?} flags={:#x} causes={:#x}",
                    t.wave_size, t.flags, t.causes
                );
            }
        }
        #[cfg(test)]
        let wave_size = self.s.wave_size;
        let wave_telemetry = self.wave_telemetry;
        Ok(Lowered {
            #[cfg(test)]
            wave_size,
            wave_telemetry,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            #[cfg(test)]
            nonuniform_handles: self.s.nonuniform_handles,
            #[cfg(test)]
            wave_ops: self.s.flags & flags::WAVE_OPS != 0,
            #[cfg(test)]
            heap_props: self.s.heap_props.clone(),
            #[cfg(test)]
            uses_dot4_op: self.s.m.has_func("dx.op.dot4AddPacked.i32"),
            #[cfg(test)]
            stats: self.s.m.test_stats(),
            dxil: self.s.finish(),
            user_data,
            samplers: self.samplers,
        })
    }

    fn exported_out(&self, b: usize) -> bool {
        self.exported[b] || self.has_done_export(b)
    }

    fn has_done_export(&self, b: usize) -> bool {
        (0..self.x.p.blocks[b].insts.len())
            .any(|i| self.exports.get(&(b, i)).is_some_and(|e| e.done))
    }

    /// Values of the program's input registers.
    fn inputs(&mut self) -> Result<(), Stop> {
        let io_inputs: HashMap<Value, Input> = self.x.io.inputs.iter().copied().collect();
        for &(reg, v) in &self.x.p.inputs {
            let val = match reg {
                Reg::S(_) if self.params.contains_key(&v) => continue, // loaded on first use
                // Most programs only interpolate with them: loaded on first
                // use as a value (`get`).
                Reg::V(_) if matches!(io_inputs.get(&v), Some(Input::Barycentric { .. })) => {
                    continue;
                }
                Reg::S(n) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Above the SGPRs the hardware initializes, a register
                    // holds what the last wave left, so no program depends
                    // on it: a read the paths only seem to allow (a branch
                    // past the write, taken only with one past the read)
                    // reads zero, as VGPRs do.
                    None if n <= 105 && self.x.io.initialized_sgprs.is_some_and(|k| n >= k) => {
                        Val::I32(self.s.m.i32(0))
                    }
                    // A scalar parked in a VGPR lane (`ir::unspill`), read where the
                    // paths only seem to allow it before any save: the lane of a VGPR
                    // nobody wrote, and VGPRs nobody set read as zero.
                    None if n >= crate::ir::PARKED => Val::I32(self.s.m.i32(0)),
                    None => Val::Missing("a hardware SGPR input"),
                },
                Reg::Scc => Val::Missing("SCC on entry"),
                Reg::V(_) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Registers no one set read as zero (the validator
                    // refuses reads of undef).
                    None => Val::I32(self.s.m.i32(0)),
                },
            };
            self.vals.insert(v, val);
        }
        Ok(())
    }

    fn input(&mut self, input: Input) -> Val {
        let (kind, col) = match input {
            Input::VertexId => (1, 0),
            Input::InstanceId => (2, 0),
            Input::Position(c) => (3, c),
            Input::Attribute { row, channel } => {
                return match self.find_input(row, channel) {
                    Some((id, col)) => self.load_input(id, col),
                    None => Val::Missing("a vertex input the signature lacks"),
                };
            }
            Input::Barycentric { kind, index } => return self.barycentric(kind, index),
            Input::PrimitiveId => return Val::Missing("the primitive id"),
            // The console code tests it against 0 (`v_cmp_ne_u32`), as the
            // host's value can be.
            Input::FrontFace => (13, 0),
            Input::ThreadIdInGroup(c) => return self.thread_id(c),
            Input::GroupId(c) => {
                let id = self.compute_id("groupId.i32", 94, c);
                if !self.one_dimensional() {
                    return id;
                }
                let Val::I32(id) = id else { unreachable!() };
                let base = self.host_word(RootType::Other(super::shader::USER_GROUP_BASE), 0, 0);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Add, id, base));
            }
            Input::GroupInfo => return Val::Missing("the thread-group info SGPR"),
            Input::MeshGroup => {
                let Val::I32(g) = self.compute_id("groupId.i32", 94, 0) else {
                    unreachable!()
                };
                let n = self.s.m.i32(self.x.mesh_stride);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Mul, g, n));
            }
            Input::MergedWaveInfo => {
                // shortcut: only the wave index (bits 24-27) is set; the
                // console's other bits (lane counts) are read by no program.
                let f = self.mesh_thread();
                let shift = self.s.m.i32(self.wave().trailing_zeros());
                let w = self.s.m.bin(self.s.entry, Bin::LShr, f, shift);
                let k24 = self.s.m.i32(24);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Shl, w, k24));
            }
            _ => return Val::Missing("a pixel system input"),
        };
        let free = self
            .s
            .inputs
            .iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        let id = match self.s.inputs.iter().position(|e| e.kind == kind) {
            Some(id) => {
                if kind != 3 {
                    self.s.inputs[id].row.get_or_insert(free);
                }
                id
            }
            None if kind >= 3 => return Val::Missing("a pixel system input the signature lacks"),
            None => {
                // The console signature leaves out vertex and instance ids; PC
                // gives them a row after the others.
                let row = self
                    .s
                    .inputs
                    .iter()
                    .filter_map(|e| e.row)
                    .map(|r| r + 1)
                    .max()
                    .unwrap_or(0);
                self.s.inputs.push(SigElement {
                    name: ["", "SV_VertexID", "SV_InstanceID"][kind as usize].into(),
                    index: 0,
                    kind,
                    comp: 5,
                    interp: 0,
                    row: Some(row),
                    col: 0,
                    cols: 1,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        self.load_input(id, col)
    }

    /// Whether the program is a compute program that reads its group's
    /// number in x alone, with room for a dword of the host's among its user data
    /// (the host's root signature holds 64 dwords, views included).
    fn one_dimensional(&self) -> bool {
        const MOST: u32 = 20;
        let reads = |c| self.x.io.inputs.iter().any(|i| i.1 == Input::GroupId(c));
        let words = self.x.native.layout.iter().map(|e| u32::from(e.user_data) + e.sgprs).max().unwrap_or(0);
        matches!(self.x.native.io, StageIo::Cs(_)) && reads(0) && !reads(1) && !reads(2) && words <= MOST && !crate::spill::is_spilled(self.x.native)
    }

    /// A component of a compute thread or group id, read in the entry block.
    fn compute_id(&mut self, name: &str, opcode: u32, c: u8) -> Val {
        let (entry, c) = (self.s.entry, self.s.m.i32(u32::from(c)));
        Val::I32(
            self.s
                .op(entry, name, Attr::ReadNone, self.s.t.i32, opcode, &[c]),
        )
    }

    fn find_input(&self, row: u8, channel: u8) -> Option<(usize, u8)> {
        self.s.inputs.iter().enumerate().find_map(|(id, e)| {
            let r = e.row?;
            // `then`, not `then_some`: the channel is only past `col` when
            // the condition holds.
            (r == u32::from(row) && channel >= e.col && channel < e.col + e.cols)
                .then(|| (id, channel - e.col))
        })
    }

    fn load_input(&mut self, id: usize, col: u8) -> Val {
        if self.s.inputs[id].half {
            // shortcut: 16-bit vertex inputs (the fetch routine's) are not
            // unpacked; pixel inputs are (`interp`).
            return Val::Missing("a 16-bit input");
        }
        self.load_any_input(id, col)
    }

    /// An input element's channel as declared (16-bit ones as 32-bit floats).
    fn load_any_input(&mut self, id: usize, col: u8) -> Val {
        let e = &mut self.s.inputs[id];
        e.usage |= 1 << col;
        let (int, bit) = (e.comp != 9, e.comp == 1);
        let ty = if bit {
            self.s.t.i1
        } else if int {
            self.s.t.i32
        } else {
            self.s.t.f32
        };
        let suffix = if bit {
            ".i1"
        } else if int {
            ".i32"
        } else {
            ".f32"
        };
        let entry = self.s.entry;
        let args = [
            self.s.m.i32(id as u32),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.undef(self.s.t.i32),
        ];
        let v = self.s.op(
            entry,
            &format!("loadInput{suffix}"),
            Attr::ReadNone,
            ty,
            4,
            &args,
        );
        if bit {
            let z = self.s.m.cast(entry, Cast::ZExt, v, self.s.t.i32);
            Val::I32(z)
        } else if int {
            Val::I32(v)
        } else {
            Val::I32(self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.i32))
        }
    }

    /// The DXIL form of an IR value.
    fn get(&mut self, v: Value) -> Result<Val, Why> {
        if self.phi_at.contains_key(&v) {
            self.read_phis.insert(v);
        }
        if self.free_on
            && let Some(&f) = self.free.get(&v)
        {
            return Ok(Val::I32(f));
        }
        let is_mask = self.x.st.masks.contains_key(&v) || self.x.st.highs.contains_key(&v);
        match self.vals.get(&v) {
            Some(&Val::Missing(_)) | None if self.mask_ok && is_mask => {
                return self.mask_dword(v).map(Val::I32);
            }
            Some(&Val::Missing(w)) => return Err(w),
            Some(&val) => return Ok(val),
            None => {}
        }
        if let Some(&(param, dword)) = self.params.get(&v) {
            let val = self.user(param, dword);
            self.vals.insert(v, val);
            return Ok(val);
        }
        if let Some(loaded) = self.lazy_barycentric(v) {
            loaded?;
            return Ok(self.vals[&v]);
        }
        Err("a value defined after its use")
    }

    /// Loads `v` if it is a barycentric input VGPR not loaded yet (see
    /// `inputs`): `None` if it is not one.
    fn lazy_barycentric(&mut self, v: Value) -> Option<Result<(), Why>> {
        let (kind, index) = self.x.io.inputs.iter().find_map(|&(w, i)| match i {
            Input::Barycentric { kind, index } if w == v => Some((kind, index)),
            _ => None,
        })?;
        let val = self.barycentric(kind, index);
        self.vals.insert(v, val);
        Some(match val {
            Val::Missing(w) => Err(w),
            _ => Ok(()),
        })
    }

    /// Barycentric `index` (0 i, 1 j) of `kind` as a value: a channel of
    /// `SV_Barycentrics` declared with the same interpolation mode.
    ///
    /// GFX10 interpolates P0 + i (P1 - P0) + j (P2 - P0), so i and j are
    /// the weights of vertices 1 and 2. The host's weights (x, y, z) are
    /// those of vertices 0, 1 and 2, vertex 0 being the provoking vertex,
    /// which is the console's P0 (`v_interp_mov` P0 is lowered to a flat
    /// input): i is y and j is z.
    /// shortcut: triangles only; on lines and points the console's i and j
    /// are not checked against the host's weights.
    fn barycentric(&mut self, kind: Barycentric, index: u8) -> Val {
        let Some(mode) = interp_mode(kind) else {
            return Val::Missing("pull-model barycentrics");
        };
        if index > 1 {
            return Val::Missing("pull-model barycentrics");
        }
        if !host_barycentrics() {
            return Val::I32(self.s.m.i32((1.0f32 / 3.0).to_bits()));
        }
        // One element per interpolation mode (the console's own, if its
        // signature declares one): DXIL allows two.
        let bary = |e: &SigElement| e.kind == 28;
        let id = match self
            .s
            .inputs
            .iter()
            .position(|e| bary(e) && (e.interp == mode || e.usage == 0))
        {
            Some(id) => id,
            None => {
                let index = self.s.inputs.iter().filter(|e| bary(e)).count() as u32;
                if index >= 2 {
                    return Val::Missing("barycentrics of a third interpolation mode");
                }
                // A system value the validator wants unpacked (packing
                // location -1), like other non-packed system values.
                self.s.inputs.push(SigElement {
                    name: "SV_Barycentrics".into(),
                    index,
                    kind: 28,
                    comp: 9,
                    interp: mode,
                    row: None,
                    col: 0,
                    cols: 3,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        let e = &mut self.s.inputs[id];
        if e.col != 0 || e.cols < 3 {
            return Val::Missing("a console barycentrics element without i and j");
        }
        e.row = None;
        e.interp = mode;
        self.s.flags |= flags::BARYCENTRICS;
        self.load_any_input(id, index + 1)
    }

    fn i32_of(&mut self, v: Value) -> Result<V, Why> {
        if self.free_on
            && let Some(&f) = self.free.get(&v)
        {
            return Ok(f);
        }
        if self.use_guarded_uniform
            && let Some(&u) = self.guarded_uniform_val.get(&v)
        {
            return Ok(u);
        }
        match self.get(v)? {
            Val::I32(x) => Ok(x),
            Val::Bit(x) => Ok(self.s.m.cast(self.cur, Cast::ZExt, x, self.s.t.i32)),
            Val::Missing(w) => Err(w),
        }
    }

    /// A user-data dword: a root parameter's value.
    fn user(&mut self, param: usize, dword: u32) -> Val {
        let rp = self.x.native.layout[param];
        match rp.root {
            RootType::ResourceHeap | RootType::SamplerHeap => return Val::I32(self.s.m.i32(0)),
            RootType::Constants | RootType::Table => {}
            _ => return Val::Missing("a root descriptor"),
        }
        let index = u32::from(rp.user_data) + dword - self.user_first();
        self.user_reads.insert(
            index,
            UserData {
                index,
                slot: rp.slot,
                root: rp.root,
                dword,
            },
        );
        Val::I32(self.user_at(index))
    }

    /// The user-data index that is dword 0 of the host's user data: 0, or
    /// 16 for a program with a spilled user-data table, whose parameters
    /// all sit at 16 and above. (The host's root signature has 64 dwords:
    /// a builder stage with constants up to index 45, eight root views,
    /// their biases and the memory directory would not fit with 16 dwords
    /// nothing reads in front.)
    fn user_first(&self) -> u32 {
        if crate::spill::is_spilled(self.x.native) {
            16
        } else {
            0
        }
    }

    /// A user-data dword no register of the console's holds: one the host
    /// computes when it binds (`root` says what, an `Other` code of
    /// `shader.rs`), placed after the layout's own dwords.
    fn host_word(&mut self, root: RootType, slot: u8, dword: u32) -> V {
        let known = self
            .user_reads
            .values()
            .find(|u| u.root == root && u.slot == slot && u.dword == dword)
            .map(|u| u.index);
        let index = match known {
            Some(index) => index,
            None => {
                let first = self.user_first();
                let layout = &self.x.native.layout;
                let mut index = layout
                    .iter()
                    .map(|e| u32::from(e.user_data) + e.sgprs)
                    .max()
                    .unwrap_or(0)
                    .saturating_sub(first);
                while self.user_reads.contains_key(&index) {
                    index += 1;
                }
                self.user_reads.insert(
                    index,
                    UserData {
                        index,
                        slot,
                        root,
                        dword,
                    },
                );
                index
            }
        };
        self.user_at(index)
    }

    /// User-data dword `index`, loaded in the entry block.
    fn user_at(&mut self, index: u32) -> V {
        self.s.user_data = self.s.user_data.max(index + 1);
        let h = match self.user_data {
            Some(h) => h,
            None => {
                let h = self.s.user_data_handle();
                self.user_data = Some(h);
                h
            }
        };
        let entry = self.s.entry;
        let row = self.s.m.i32(index / 4);
        let r = self.s.op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, row],
        );
        self.s.m.extract(entry, r, index % 4)
    }

    /// Whether some instruction computes with `v` (scalar or vector
    /// arithmetic), rather than only naming it in a descriptor operand,
    /// moving it (at most `depth` moves are followed) or comparing it: a
    /// waterfall loop keeps a descriptor's dwords per lane, reads the first
    /// lane's back and compares the lanes' with them.
    fn computed_with(&self, v: Value, depth: u32) -> bool {
        self.x.p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            if !i.reads.iter().any(|r| r.1 == v) {
                return false;
            }
            let name = i.name();
            let moves = matches!(
                name,
                "s_mov_b32"
                    | "s_mov_b64"
                    | "v_mov_b32"
                    | "v_readfirstlane_b32"
                    | "v_readlane_b32"
                    | "v_writelane_b32"
                    | "v_cndmask_b32"
            );
            match &i.fields {
                Fields::Sop { .. } | Fields::Valu(_) if moves => {
                    depth > 0 && i.writes.iter().any(|w| self.computed_with(w.1, depth - 1))
                }
                Fields::Sop { .. } | Fields::Valu(_) => {
                    !(name.starts_with("v_cmp") || name.starts_with("s_cmp"))
                }
                _ => false,
            }
        })
    }

    /// The title address (low dword, bits from 32 up) of the buffer view
    /// whose descriptor the scalar load at `site` reads from the start of
    /// a table entry, as the host tells it when it binds (`shader.rs`
    /// `USER_VIEW_ADDRESS`); none for anything else. (The console's
    /// descriptor holds more in the second dword, the stride from bit 16
    /// up; code that takes the address masks those away.)
    fn view_address(&mut self, site: Site) -> Option<(V, V)> {
        use super::shader::USER_VIEW_ADDRESS;
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return None;
        }
        let dword = a.offset / 4;
        let used = self
            .x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)?;
        if used.dwords != 4 || !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(USER_VIEW_ADDRESS), rp.slot, dword);
        let hi = self.host_word(RootType::Other(USER_VIEW_ADDRESS + 1), rp.slot, dword);
        Some((lo, hi))
    }

    /// `lo`, `hi` plus the instruction's byte offset `off`, with the carry.
    fn address_plus(&mut self, lo: V, hi: V, off: i32) -> (V, V) {
        if off == 0 {
            return (lo, hi);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = self.s.m.i32(off as u32);
        let sum = self.s.m.bin(c, Bin::Add, lo, k);
        // Up: a carry when the sum wrapped below `lo`. Down: a borrow when
        // it wrapped above.
        let wrapped = self
            .s
            .m
            .cmp(c, if off > 0 { pred::IULT } else { pred::IUGT }, sum, lo);
        let one = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let hi = self.s.m.bin(c, if off > 0 { Bin::Add } else { Bin::Sub }, hi, one);
        (sum, hi)
    }

    /// Title memory at the 40-bit address `lo`, `hi` (`shader.rs`
    /// `SLOT_MEMORY`): the handle of the raw view of the host copy holding
    /// it and the byte in that view. A page without a copy reads zeros
    /// (and drops writes) through the null view at the first slot, and its
    /// number is left for the host, for lanes that run (`guard`).
    fn memory(&mut self, lo: V, hi: V, guard: Option<V>) -> (V, V) {
        use super::shader::{MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE};
        let c = self.cur;
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k16, k8) = (k(self, 16), k(self, 0xFF));
        let low = self.s.m.bin(c, Bin::LShr, lo, k16);
        let high = self.s.m.bin(c, Bin::And, hi, k8);
        let high = self.s.m.bin(c, Bin::Shl, high, k16);
        let page = self.s.m.bin(c, Bin::Or, low, high);
        // Inside the directory whatever the address (lanes that do not run
        // compute one too); its last entry is never filled.
        let last = k(self, MEMORY_PAGES - 1);
        let page = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
        self.s.m.tag(page, Tag::Clamp);
        let k3 = k(self, 3);
        let at = self.s.m.bin(c, Bin::Shl, page, k3);
        let directory = self.s.root_srv_handle(SLOT_MEMORY);
        let (iu, both, align) = (self.s.m.undef(i32t), self.s.m.i8(3), k(self, 4));
        let entry = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res,
            139,
            &[directory, at, iu, both, align],
        );
        let (copy, start) = (self.s.m.extract(c, entry, 0), self.s.m.extract(c, entry, 1));
        let (copy, start) = (self.as_int(copy), self.as_int(start));
        // A page without a copy: record its number in `SLOT_FAULTS` only on the
        // cold fault path (`missing == true`), skipping `URem` and the UAV store
        // when the page copy is already mapped (or the lane is masked off).
        let zero = k(self, 0);
        let mut missing = self.s.m.cmp(c, pred::EQ, copy, zero);
        if let Some(g) = guard {
            missing = self.s.m.bin(c, Bin::And, missing, g);
        }
        let faults = self.s.root_uav_handle(SLOT_FAULTS);
        let at = self.begin_guarded(Some(missing));
        let fc = self.cur;
        let places = k(self, MEMORY_FAULTS - 1);
        let place = self.s.m.bin(fc, Bin::URem, page, places);
        let one = k(self, 1);
        let place = self.s.m.bin(fc, Bin::Add, place, one);
        let k2 = k(self, 2);
        let place = self.s.m.bin(fc, Bin::Shl, place, k2);
        let void = self.s.t.void;
        let mask = self.s.m.i8(1);
        self.s.op(
            fc,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[faults, place, iu, page, iu, iu, iu, mask, align],
        );
        self.end_guarded(at, &[]);
        let c = self.cur;
        self.page_there = Some(self.s.m.cmp(c, pred::NE, copy, zero));
        let base = self.host_word(RootType::Other(USER_MEMORY_BASE), 0, 0);
        let slot = self.s.m.bin(c, Bin::Add, base, copy);
        let h = self.s.heap_handle(c, slot, false, true, (11 | 0x1000, 0));
        let k64k = k(self, 0xFFFF);
        let within = self.s.m.bin(c, Bin::And, lo, k64k);
        let byte = self.s.m.bin(c, Bin::Add, start, within);
        (h, byte)
    }

    /// `global_load_*`, `global_store_*` and `global_atomic_*` on title
    /// memory by address (`resource::MEMORY`): the address is the VGPR
    /// pair, each lane its own.
    fn memory_flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            lds,
            cache,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *lds || !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
            return Err("a global address with a scalar base");
        }
        let Some(Operand::Vector { reg: areg, .. }) = *addr else {
            return Err("a global address not in VGPRs");
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + k)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let (lo, hi) = self.address_plus(lo, hi, i32::from(*offset));
        let guard = self.guard(b, i)?;
        let (i32t, res, void) = (self.s.t.i32, self.s.t.res_ret, self.s.t.void);
        let iu = self.s.m.undef(i32t);
        let align = self.s.m.i32(4);
        let name = inst.name();
        let count = |rest: &str| match rest {
            "dword" => Ok(1u8),
            "dwordx2" => Ok(2),
            "dwordx3" => Ok(3),
            "dwordx4" => Ok(4),
            _ => Err(name),
        };
        if let Some(rest) = name.strip_prefix("global_load_") {
            let n = count(rest)?;
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err("a global load result");
            };
            let (h, byte) = self.memory(lo, hi, guard);
            let c = self.cur;
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res,
                139,
                &[h, byte, iu, mask, align],
            );
            for k in 0..n {
                let x = self.s.m.extract(c, r, u32::from(k));
                let x = self.as_int(x);
                self.write(inst, Reg::V(reg + k), x, guard);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("global_store_") {
            let n = count(rest)?;
            let d = data.as_ref().ok_or("global store data")?;
            let vals = self.vgprs(inst, d, n)?;
            let (h, byte) = self.memory(lo, hi, guard);
            let mut args = vec![h, byte, iu];
            args.extend(&vals);
            args.resize(3 + 4, iu);
            args.push(self.s.m.i8((1u8 << n) - 1));
            args.push(align);
            let at = self.begin_guarded(guard);
            self.s
                .op(self.cur, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let Some(op) = name.strip_prefix("global_atomic_") else {
            return Err(name);
        };
        let d = data.as_ref().ok_or("global atomic data")?;
        let v = self.vgprs(inst, d, 1)?[0];
        // With `glc` the value from before comes back, in the result
        // register the instruction names.
        let back = match (*dst, cache.glc) {
            (Some(Operand::Vector { reg, .. }), true) => Some(reg),
            _ => None,
        };
        let old = match back.and_then(|reg| inst.read(Reg::V(reg))) {
            Some(x) => self.i32_of(x)?,
            None => self.s.m.i32(0),
        };
        let (h, byte) = self.memory(lo, hi, guard);
        let c = self.cur;
        // DXIL's atomic operations: add 0, and 1, or 2, xor 3, signed
        // minimum 4 and maximum 5, unsigned 6 and 7, exchange 8.
        let simple = match op {
            "add" => Some((0, v)),
            "sub" => {
                let zero = self.s.m.i32(0);
                Some((0, self.s.m.bin(c, Bin::Sub, zero, v)))
            }
            "and" => Some((1, v)),
            "or" => Some((2, v)),
            "xor" => Some((3, v)),
            "smin" => Some((4, v)),
            "smax" => Some((5, v)),
            "umin" => Some((6, v)),
            "umax" => Some((7, v)),
            "swap" => Some((8, v)),
            "fmin" | "fmax" => None,
            _ => return Err(name),
        };
        let at = self.begin_guarded(guard);
        let was = match simple {
            Some((code, x)) => {
                let code = self.s.m.i32(code);
                self.s.op(
                    self.cur,
                    "atomicBinOp.i32",
                    Attr::NoUnwind,
                    i32t,
                    78,
                    &[h, code, byte, iu, iu, x],
                )
            }
            None => {
                // A float minimum or maximum has no atomic operation on
                // the host: the dword is exchanged for the smaller (larger)
                // of itself and the value until no other thread got in
                // between. Each failed pass means another one's succeeded;
                // the limit only keeps a broken card from hanging.
                let head = self.cur;
                let mask = self.s.m.i8(1);
                let first = self.s.op(
                    head,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    res,
                    139,
                    &[h, byte, iu, mask, align],
                );
                let first = self.s.m.extract(head, first, 0);
                let first = self.as_int(first);
                let (pass, done) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(head, Term::Br(pass));
                self.cur = pass;
                let seen = self.s.m.phi(pass, i32t);
                let n = self.s.m.phi(pass, i32t);
                let (f32t, fv) = (self.s.t.f32, self.as_float(v));
                let fseen = self.as_float(seen);
                // `dx.op.binary`: FMax 35, FMin 36.
                let pick = if op == "fmin" { 36 } else { 35 };
                let wanted = self
                    .s
                    .op(pass, "binary.f32", Attr::ReadNone, f32t, pick, &[fseen, fv]);
                let wanted = self.as_int(wanted);
                let found = self.s.op(
                    pass,
                    "atomicCompareExchange.i32",
                    Attr::NoUnwind,
                    i32t,
                    79,
                    &[h, byte, iu, iu, seen, wanted],
                );
                let one = self.s.m.i32(1);
                let n1 = self.s.m.bin(pass, Bin::Add, n, one);
                let lost = self.s.m.cmp(pass, pred::NE, found, seen);
                let limit = self.s.m.i32(1 << 16);
                let more = self.s.m.cmp(pass, pred::IULT, n1, limit);
                let again = self.s.m.bin(pass, Bin::And, lost, more);
                self.s.m.terminate(pass, Term::CondBr(again, pass, done));
                let zero = self.s.m.i32(0);
                self.s.m.set_phi(seen, vec![(first, head), (found, pass)]);
                self.s.m.set_phi(n, vec![(zero, head), (n1, pass)]);
                self.cur = done;
                found
            }
        };
        let was = self.end_guarded(at, &[(was, old)])[0];
        if let Some(reg) = back {
            self.write(inst, Reg::V(reg), was, None);
        }
        Ok(())
    }

    /// `s_load_dword*` from title memory by address (`resource::MEMORY`):
    /// the SGPR pair plus the instruction's offsets.
    fn memory_smem(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            base: Operand::Scalar { code: base, .. },
            offset,
            soffset,
            ..
        } = inst.fields
        else {
            return Err("a scalar load from memory");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u8,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar memory access by address"),
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(base + k)).ok_or("an address not in SGPRs")?;
            l.i32_of(v)
        };
        let (mut lo, mut hi) = (word(self, 0)?, word(self, 1)?);
        let c = self.cur;
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            // An offset register counts up from the address.
            let so = self.operand(inst, &soffset)?;
            let sum = self.s.m.bin(c, Bin::Add, lo, so);
            let carry = self.s.m.cmp(c, pred::IULT, sum, lo);
            let carry = self.s.m.cast(c, Cast::ZExt, carry, i32t);
            hi = self.s.m.bin(c, Bin::Add, hi, carry);
            lo = sum;
        }
        let (iu, align) = (self.s.m.undef(i32t), self.s.m.i32(4));
        for first in (0..count).step_by(4) {
            let n = (count - first).min(4);
            let (lo, hi) = self.address_plus(lo, hi, offset + 4 * i32::from(first));
            let (h, byte) = self.memory(lo, hi, None);
            let c = self.cur;
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res,
                139,
                &[h, byte, iu, mask, align],
            );
            for k in 0..n {
                let x = self.s.m.extract(c, r, u32::from(k));
                let x = self.as_int(x);
                self.write(inst, Reg::S(code + first + k), x, None);
            }
        }
        Ok(())
    }

    /// A dword of a lane mask as a number: the ballot of the lanes' bits,
    /// taken in the block that writes the mask (see [`MaskData`]).
    fn mask_dword(&mut self, v: Value) -> Result<V, Why> {
        debug_assert!(
            self.active_guard.is_none(),
            "mask_dword emitted inside coalesced per-lane guard"
        );
        let (lo, high) = match self.x.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        // A mask that holds lanes outside EXEC where it is written (the complement of one,
        // say) is the ballot of the lanes that are there: all of them, where two exchanging
        // host waves know every lane runs that block.
        let made = self.def_block.get(&lo).copied();
        let whole = self.exchange.is_some() && !self.local && made.is_none_or(|b| self.all_lanes(b));
        if !self.x.st.active.contains(&lo) && !whole {
            if self.exchange.is_some() && !self.local {
                need(made.unwrap_or(0));
            }
            return Err(MASK_ELSEWHERE);
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let at = match self.def_block.get(&lo) {
                    // Program inputs (EXEC on entry).
                    None => self.s.entry,
                    Some(&b) if b == self.cur_ir => self.cur,
                    Some(&b) => self.tail[b].ok_or("a lane mask written after its use")?,
                };
                let target_ir = made.unwrap_or(self.entry_ir);
                let cross_half = !self.s.pixel
                    && !self.local
                    && !self.half_waves
                    && self.exchange.as_ref().is_some_and(|e| !e.small);
                if cross_half {
                    if !made.is_none_or(|b| self.all_lanes(b)) {
                        need(made.unwrap_or(0));
                        return Err("a lane mask exchanged where not every lane runs");
                    }
                    if let Some(cached) = self.lookup_wave64_ballot(m, target_ir, at) {
                        self.ballots.insert(lo, cached);
                        return Ok(if high { cached.1 } else { cached.0 });
                    }
                }
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                let bit = self.boolean(m, at);
                self.balloting.remove(&lo);
                let bit = bit?;
                let i32t = self.s.t.i32;
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let r = self
                    .s
                    .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
                self.s.flags |= flags::WAVE_OPS;
                let mut xy = (self.s.m.extract(at, r, 0), self.s.m.extract(at, r, 1));
                if self.half_waves {
                    // this half's 32 bits
                    xy = (self.half_word(at, xy.0, xy.1), self.s.m.i32(0));
                }
                if self.exchange.is_some() {
                    // a host wave's ballot is its half's 32 bits: the halves exchange them
                    let b = self.def_block.get(&lo).copied();
                    if self.local {
                        if !self.local_ok && !self.local_any {
                            return Err("a lane mask read as data in a half-wave");
                        }
                    } else if !self.exchange.as_ref().is_some_and(|e| e.small)
                        && !b.is_none_or(|b| self.all_lanes(b))
                    {
                        // (a group of 32 or fewer has no other half to exchange with)
                        need(b.unwrap_or(0));
                        return Err("a lane mask exchanged where not every lane runs");
                    }
                    xy = self.exchange_halves(at, xy.0);
                }
                if cross_half && (made != Some(self.cur_ir) || self.guard_depth == 0) {
                    let key = self.canonical_bool(m);
                    self.wave64_ballots
                        .entry(key)
                        .or_default()
                        .push((target_ir, at, xy));
                }
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }

    // ---- operands ----

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Ok(self.s.m.i32(0)),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Const(c) => crate::resource::inline(c)
                .map(|x| self.s.m.i32(x))
                .ok_or("a special operand (vccz, execz, scc, lds_direct)"),
            Operand::Literal(x) => Ok(self.s.m.i32(x)),
            Operand::Attr { .. } => Err("an attribute operand"),
        }
    }

    /// An operand read as f16 data: GFX10 puts an inline f16 constant in
    /// the low half of the operand (upstream PR #637, checked there against
    /// the instruction encodings; the half-and-half reading taken from PR
    /// #458 gave the high half the constant too).
    fn f16_operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Const(c @ 240..=248) => Ok(self.s.m.i32(inline_f16(c))),
            _ => self.operand(inst, op),
        }
    }

    fn as_float(&mut self, x: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, x, self.s.t.f32)
    }

    fn as_int(&mut self, f: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, f, self.s.t.i32)
    }

    /// The SDWA operand selection of source `k`: a byte or word of the
    /// dword, zero- or sign-extended (none: the whole dword).
    fn sdwa_src(inst: &Inst, k: usize) -> Option<(u8, bool)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        let sel = *s.src_sel.get(k)?;
        let sext = s.sext >> k & 1 != 0;
        (sel < 6).then_some((sel, sext))
    }

    /// Bits `sel` (0-3 a byte, 4-5 a word) of `x`, extended.
    fn select_bits(&mut self, x: V, sel: u8, sext: bool) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8, 8 * sel)
        } else {
            (16, 16 * (sel - 4))
        };
        let left = self.s.m.i32(u32::from(32 - width - at));
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - u32::from(width));
        let op = if sext { Bin::AShr } else { Bin::LShr };
        self.s.m.bin(c, op, t, right)
    }

    /// A float source with its abs/neg modifiers.
    fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let selected = Self::sdwa_src(inst, k);
        let mut f = match op {
            _ if selected.is_some() => {
                let (sel, sext) = selected.expect("checked");
                let x = self.operand(inst, &op)?;
                let x = self.select_bits(x, sel, sext);
                self.as_float(x)
            }
            _ if k == 0 && self.src0.is_some() => {
                let x = self.src0.expect("checked");
                self.as_float(x)
            }
            Operand::Vector { reg, .. } | Operand::Scalar { code: reg, .. }
                if !matches!(op, Operand::Scalar { code: NULL, .. }) =>
            {
                let r = if matches!(op, Operand::Vector { .. }) {
                    Reg::V(reg)
                } else {
                    Reg::S(reg)
                };
                let val = inst.read(r).ok_or("an unread operand")?;
                match self.floats.get(&val) {
                    Some(&f) => f,
                    None => {
                        let x = self.i32_of(val)?;
                        self.as_float(x)
                    }
                }
            }
            _ => {
                let x = self.operand(inst, &op)?;
                self.as_float(x)
            }
        };
        if v.abs >> k & 1 != 0 {
            f = self.unary(6, f);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f32(0x8000_0000);
            f = self.s.m.bin(self.cur, Bin::Sub, z, f);
        }
        Ok(f)
    }

    fn src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
            return Err("integer operand modifiers");
        }
        match self.src0 {
            Some(x) if k == 0 => Ok(x),
            _ => {
                let x = self.operand(inst, &op)?;
                Ok(match Self::sdwa_src(inst, k) {
                    Some((sel, sext)) => self.select_bits(x, sel, sext),
                    None => x,
                })
            }
        }
    }

    fn unary(&mut self, op: u32, f: V) -> V {
        self.s.op(
            self.cur,
            "unary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[f],
        )
    }

    fn binary(&mut self, op: u32, a: V, b: V) -> V {
        self.s.op(
            self.cur,
            "binary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[a, b],
        )
    }

    /// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
    /// FMax/FMin, but -0 orders below +0 (RDNA2 ISA, `v_max_f32`), where
    /// the compare and select DXIL specifies gives either zero.
    fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        let (ia, ib) = (self.as_int(a), self.as_int(b));
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let magnitude = self.s.m.i32(0x7FFF_FFFF);
        let either = self.s.m.bin(c, Bin::And, either, magnitude);
        let zero = self.s.m.i32(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        // Of two zeros, +0 unless both are -0 (max), -0 unless neither (min).
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.as_float(sign);
        self.s.m.select(c, zeros, signed, r)
    }

    fn fmad(&mut self, a: V, b: V, c: V) -> V {
        self.s.op(
            self.cur,
            "tertiary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            46,
            &[a, b, c],
        )
    }

    /// `f` as an f16 in the low bits, rounded toward zero: the nearest-even
    /// conversion, one step back toward zero where it rounded away (which
    /// also turns an overflow to infinity into the largest finite half).
    fn f16_toward_zero(&mut self, f: V) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let h = self
            .s
            .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f]);
        let back = self
            .s
            .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[h]);
        let (fa, ba) = (self.unary(6, f), self.unary(6, back));
        // Ordered: never for NaN.
        let away = self.s.m.cmp(c, pred::OGT, ba, fa);
        let one = self.s.m.i32(1);
        let stepped = self.s.m.bin(c, Bin::Sub, h, one);
        self.s.m.select(c, away, stepped, h)
    }

    /// `f` as an f16 in the low bits, rounded to nearest, ties to even, as the console's
    /// 16-bit float operations round, whatever the host's own conversion does: D3D lets
    /// `f32tof16` round toward zero, and the NVIDIA driver's does (measured on an RTX 4070:
    /// `wave64_tests`). The conversion toward zero, or the next half away from zero where
    /// that one is nearer, or as near and the first one odd. Past the largest half the next
    /// one counts as 2^16, the bound IEEE rounds by, so 65520 and up become infinity.
    /// (`f` is an f32 result of two halves here; rounding it again to 16 bits gives the
    /// rounding of the exact result, 24 bits being more than twice 11 and two.)
    fn f16_nearest(&mut self, f: V) -> V {
        let c = self.cur;
        let f32t = self.s.t.f32;
        let lo = self.f16_toward_zero(f);
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let hi = self.s.m.bin(c, Bin::Add, lo, one);
        let size = |l: &mut Self, h: V| {
            let w = l.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
            l.unary(6, w)
        };
        let (below, above) = (size(self, lo), size(self, hi));
        let (magnitude, infinity) = (self.s.m.i32(0x7FFF), self.s.m.i32(0x7C00));
        let m = self.s.m.bin(c, Bin::And, hi, magnitude);
        let top = self.s.m.cmp(c, pred::EQ, m, infinity);
        let bound = self.s.m.f32(65536.0f32.to_bits());
        let above = self.s.m.select(c, top, bound, above);
        let fa = self.unary(6, f);
        // (both differences are exact: the three values lie within one half's step)
        let under = self.s.m.bin(c, Bin::Sub, fa, below);
        let over = self.s.m.bin(c, Bin::Sub, above, fa);
        // Ordered: never for NaN, which stays what the conversion made of it.
        let nearer = self.s.m.cmp(c, pred::OLT, over, under);
        let tie = self.s.m.cmp(c, pred::OEQ, over, under);
        let odd = self.s.m.bin(c, Bin::And, lo, one);
        let odd = self.s.m.cmp(c, pred::NE, odd, zero);
        let tie = self.s.m.bin(c, Bin::And, tie, odd);
        let up = self.s.m.bin(c, Bin::Or, nearer, tie);
        self.s.m.select(c, up, hi, lo)
    }

    /// `(a >> off[4:0]) & ((1 << width) - 1)`, sign-extended from the field's
    /// top bit when `signed`; widths from 32 on take every bit. A signed
    /// field that runs past bit 31 extends from bit 31, as the hardware
    /// does: the shift is arithmetic then.
    fn bfe(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        let c = self.cur;
        let (k31, k32, zero, one, ones) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.i32(u32::MAX),
        );
        let off = self.s.m.bin(c, Bin::And, off, k31);
        let shift = if signed { Bin::AShr } else { Bin::LShr };
        let shifted = self.s.m.bin(c, shift, a, off);
        let full = self.s.m.cmp(c, pred::IUGE, width, k32);
        let w = self.s.m.bin(c, Bin::And, width, k31);
        let mask = self.s.m.bin(c, Bin::Shl, one, w);
        let mask = self.s.m.bin(c, Bin::Sub, mask, one);
        let mask = self.s.m.select(c, full, ones, mask);
        let r = self.s.m.bin(c, Bin::And, shifted, mask);
        if !signed {
            return r;
        }
        // Sign-extend a field narrower than 32 bits (none for width 0).
        let left = self.s.m.bin(c, Bin::Sub, k32, w);
        let left = self.s.m.bin(c, Bin::And, left, k31);
        let t = self.s.m.bin(c, Bin::Shl, r, left);
        let t = self.s.m.bin(c, Bin::AShr, t, left);
        let is0 = self.s.m.cmp(c, pred::EQ, w, zero);
        let keep = self.s.m.bin(c, Bin::Or, full, is0);
        self.s.m.select(c, keep, r, t)
    }

    /// Whether an f32 value is NaN, tested in integer arithmetic so host
    /// drivers (such as NVIDIA) do not fold `fcmp uno` away under fast-math.
    fn is_nan_f32(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i32(0x7F80_0000);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// The median of three. With a NaN among them the hardware gives the
    /// minimum of the three instead (the host's minimum skips NaNs, so that
    /// is the smallest number among them).
    ///
    /// Performs the NaN selection in integer bits (`i32`) before bitcasting
    /// back to `f32` so Intel IGC cannot fold a float `select` into `FMNMX`.
    fn med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        let lo = self.binary(36, a, b);
        let hi = self.binary(35, a, b);
        let t = self.binary(36, hi, third);
        let median = self.binary(35, lo, t);
        let least = self.binary(36, lo, third);
        let nan_a = self.is_nan_f32(a);
        let nan_b = self.is_nan_f32(b);
        let nan_3 = self.is_nan_f32(third);
        let nan_ab = self.s.m.bin(c, Bin::Or, nan_a, nan_b);
        let nan = self.s.m.bin(c, Bin::Or, nan_ab, nan_3);
        let least_bits = self.as_int(least);
        let median_bits = self.as_int(median);
        let picked = self.s.m.select(c, nan, least_bits, median_bits);
        self.as_float(picked)
    }

    /// VOP3P half selection: `lo` picks whether the low 16 bits come from `x`'s
    /// high half; `hi` picks whether the high 16 bits come from `x`'s high half.
    /// Folds compile-time constants directly so downstream `dot4` checks see them.
    fn vop3p_half_select(&mut self, x: V, lo: bool, hi: bool) -> V {
        if (lo, hi) == (false, true) {
            return x;
        }
        if let Some(k) = self.s.m.eval_u32(x) {
            let low = k & 0xFFFF;
            let top = k >> 16;
            let out_lo = if lo { top } else { low };
            let out_hi = if hi { top } else { low };
            return self.s.m.i32(out_lo | (out_hi << 16));
        }
        let c = self.cur;
        let (k16, low_mask) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
        let top = self.s.m.bin(c, Bin::LShr, x, k16);
        let bottom = self.s.m.bin(c, Bin::And, x, low_mask);
        let hi_part = self.s.m.bin(c, Bin::Shl, if hi { top } else { bottom }, k16);
        self.s.m.bin(c, Bin::Or, if lo { top } else { bottom }, hi_part)
    }

    /// Packed 4x8-bit dot product + 32-bit wrapping accumulate (`v_dot4c_i32_i8`,
    /// `v_dot4_i32_i8`, `v_dot4_u32_u8`).
    ///
    /// Workaround for an Intel IGC constant-folding bug in `@dx.op.dot4AddPacked`
    /// where a compile-time constant multiplicand has its low 16-bit half replicated
    /// across both halves: whenever either multiplicand evaluates to a compile-time
    /// constant (`Module::eval_u32` / `known_i32`), expand manually into scalar ops
    /// over its non-zero bytes instead of emitting `dot4AddPacked`. Dynamic pairs
    /// keep SM 6.4 `@dx.op.dot4AddPacked.i32` (opcodes 163 signed / 164 unsigned).
    fn dot4_add_packed(&mut self, acc: V, a: V, b: V, signed: bool) -> V {
        let c = self.cur;
        let eval = |v: V| {
            if signed {
                self.s.m.known_i32(v).map(|x| x as u32)
            } else {
                self.s.m.eval_u32(v)
            }
        };
        let ka = eval(a);
        let kb = eval(b);
        match (ka, kb) {
            (Some(ca), Some(cb)) => {
                let mut sum = 0u32;
                for i in 0..4u32 {
                    let ba = (ca >> (i * 8)) & 0xFF;
                    let bb = (cb >> (i * 8)) & 0xFF;
                    let prod = if signed {
                        i32::from(ba as i8).wrapping_mul(i32::from(bb as i8)) as u32
                    } else {
                        ba.wrapping_mul(bb)
                    };
                    sum = sum.wrapping_add(prod);
                }
                if sum == 0 {
                    acc
                } else {
                    let k = self.s.m.i32(sum);
                    self.s.m.bin(c, Bin::Add, acc, k)
                }
            }
            (Some(k), None) | (None, Some(k)) => {
                let x = if ka.is_some() { b } else { a };
                let mut res = acc;
                let k24 = self.s.m.i32(24);
                let mask_ff = self.s.m.i32(0xFF);
                for i in 0..4u32 {
                    let raw = (k >> (i * 8)) & 0xFF;
                    if raw == 0 {
                        continue;
                    }
                    let lane = if signed {
                        let sh = 24 - i * 8;
                        let shifted = if sh == 0 {
                            x
                        } else {
                            let s = self.s.m.i32(sh);
                            self.s.m.bin(c, Bin::Shl, x, s)
                        };
                        self.s.m.bin(c, Bin::AShr, shifted, k24)
                    } else {
                        let shifted = if i == 0 {
                            x
                        } else {
                            let s = self.s.m.i32(i * 8);
                            self.s.m.bin(c, Bin::LShr, x, s)
                        };
                        if i == 3 {
                            shifted
                        } else {
                            self.s.m.bin(c, Bin::And, shifted, mask_ff)
                        }
                    };
                    if signed {
                        let w = i32::from(raw as i8);
                        res = match w {
                            1 => self.s.m.bin(c, Bin::Add, res, lane),
                            -1 => self.s.m.bin(c, Bin::Sub, res, lane),
                            _ => {
                                let kw = self.s.m.i32(w as u32);
                                let term = self.s.m.bin(c, Bin::Mul, lane, kw);
                                self.s.m.bin(c, Bin::Add, res, term)
                            }
                        };
                    } else {
                        res = if raw == 1 {
                            self.s.m.bin(c, Bin::Add, res, lane)
                        } else {
                            let kw = self.s.m.i32(raw);
                            let term = self.s.m.bin(c, Bin::Mul, lane, kw);
                            self.s.m.bin(c, Bin::Add, res, term)
                        };
                    }
                }
                res
            }
            (None, None) => {
                let i32_ty = self.s.t.i32;
                let opcode = if signed { 163 } else { 164 };
                self.s.op(
                    c,
                    "dot4AddPacked.i32",
                    Attr::ReadNone,
                    i32_ty,
                    opcode,
                    &[acc, a, b],
                )
            }
        }
    }

    /// `a - floor(a)`, which on the hardware never reaches 1.0: where it
    /// would round to it (a tiny negative `a`), the result is `below_one`,
    /// the largest value under 1.0 in the operation's width. Hosts differ
    /// here (some give 1.0). Comparing against a `threshold` distinct from
    /// `below_one` prevents drivers (observed on NVIDIA) from folding
    /// `r > k ? k : r` into `minNum` (`FMNMX`) and swallowing NaN.
    fn fract(&mut self, a: V, threshold: f32, below_one: f32) -> V {
        let c = self.cur;
        let r = self.unary(22, a);
        let limit = self.s.m.f32(threshold.to_bits());
        let k = self.s.m.f32(below_one.to_bits());
        let over = self.s.m.cmp(c, pred::OGE, r, limit);
        self.s.m.select(c, over, k, r)
    }

    /// Sine, or cosine, of an angle in turns, as the hardware takes it. The
    /// whole turns are taken off first (`x - round_even(x)`, exact, within
    /// half a turn), so a large angle keeps its fraction; scaling to radians
    /// first rounds it away. A zero passes unreduced (the sine of -0 is -0).
    /// The sine of a half turn and the cosine of a quarter turn are exactly
    /// +0 on the hardware, where the host's function of the rounded angle
    /// gives about 1e-7. Infinities and NaN give NaN.
    /// shortcut: below 2^-12 turns the hardware scales by a slightly
    /// different constant than 2π (a last-place difference).
    fn trig_turns(&mut self, x: V, cosine: bool) -> V {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        let whole = self.unary(26, x);
        let part = self.s.m.bin(c, Bin::Sub, x, whole);
        let is_zero = self.s.m.cmp(c, pred::OEQ, x, zero);
        let part = self.s.m.select(c, is_zero, x, part);
        let k = self.s.m.f32(TWO_PI.to_bits());
        let angle = self.s.m.bin(c, Bin::Mul, part, k);
        let r = self.unary(if cosine { 12 } else { 13 }, angle);
        let at = if cosine { 0.25f32 } else { 0.5 };
        let at = self.s.m.f32(at.to_bits());
        let size = self.unary(6, part);
        let exact = self.s.m.cmp(c, pred::OEQ, size, at);
        self.s.m.select(c, exact, zero, r)
    }

    /// The high dword of a 32 × 32-bit product.
    fn mul_hi(&mut self, a: V, b: V, signed: bool) -> V {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let ext = if signed { Cast::SExt } else { Cast::ZExt };
        let a = self.s.m.cast(c, ext, a, i64t);
        let b = self.s.m.cast(c, ext, b, i64t);
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let k32 = self.s.m.int_const(i64t, 32);
        let hi = self.s.m.bin(c, Bin::LShr, m, k32);
        self.s.flags |= flags::INT64;
        self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32)
    }

    /// `VICTORY_NAN_GUARD` (on unless `0`): a float a pixel program exports to a colour
    /// target, or a store writes to a typed image or buffer, with NaN made 0 and an infinity
    /// ±65504, so one bad pixel does not stay in a history the title blends into each frame.
    /// `strict` (float targets): every NaN. Otherwise only the NaNs the GPU makes (0x7FC00000,
    /// either sign) and infinities: a typed store may carry an integer's bits, and all-ones or
    /// other NaN patterns are common integers.
    // shortcut: raw buffer stores are left as they are (no type to go by).
    fn nan_guard(&mut self, f: V, strict: bool) -> V {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_NAN_GUARD").is_none_or(|v| v != "0")) {
            return f;
        }
        let c = self.cur;
        let bits = self.as_int(f);
        let mag = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mag);
        let inf_bits = self.s.m.i32(0x7F80_0000);
        let nan = if strict {
            self.s.m.cmp(c, pred::IUGT, abs, inf_bits)
        } else {
            let quiet = self.s.m.i32(0x7FC0_0000);
            self.s.m.cmp(c, pred::EQ, abs, quiet)
        };
        let inf = self.s.m.cmp(c, pred::EQ, abs, inf_bits);
        let sign_bit = self.s.m.i32(0x8000_0000);
        let sign = self.s.m.bin(c, Bin::And, bits, sign_bit);
        let big = self.s.m.i32(65504f32.to_bits());
        let big = self.s.m.bin(c, Bin::Or, sign, big);
        let zero = self.s.m.i32(0);
        let r = self.s.m.select(c, inf, big, bits);
        let r = self.s.m.select(c, nan, zero, r);
        self.as_float(r)
    }

    /// `0 × anything = 0`, as in D3D9.
    fn legacy_mul(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        if self.s.m.float_k(a) == Some(0.0) || self.s.m.float_k(b) == Some(0.0) {
            return zero;
        }
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        // `0 * anything = 0` differs from IEEE `a * b` only when one factor is
        // zero and the other is NaN or infinity: never for `a == b`, never when
        // both factors are provably finite (`bounded`), and never when either
        // factor is a finite non-zero constant.
        let (fa, fb) = (
            self.s.m.bounded(a, 12).is_some(),
            self.s.m.bounded(b, 12).is_some(),
        );
        if a == b
            || (fa && fb)
            || self.s.m.finite_normal_nonzero(a, 12)
            || self.s.m.finite_normal_nonzero(b, 12)
        {
            return m;
        }
        // When only one factor is provably finite, only that factor being zero
        // can multiply an unknown infinity/NaN; otherwise test `min(|a|, |b|) == 0`
        // (IEEE `minNum` ignores NaN, so `min(|0|, |NaN|) = 0` and `min(|0|, |Inf|) = 0`).
        let asked = match (fa, fb) {
            (true, _) => a,
            (_, true) => b,
            _ => {
                let (aa, ab) = (self.unary(6, a), self.unary(6, b));
                self.binary(36, aa, ab)
            }
        };
        let z = self.s.m.cmp(c, pred::OEQ, asked, zero);
        self.s.m.select(c, z, zero, m)
    }

    // ---- lane booleans ----

    fn boolean(&mut self, b: Bool, at: usize) -> Result<V, Why> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(self.s.m.bool(b == Bool::TRUE));
        }
        if let Some(&v) = self.bools.get(&(at, b)) {
            return Ok(v);
        }
        let (atom, lo, hi) = self.x.st.bools.node(b).expect("not a constant");
        let a = self.atom(atom, at)?;
        let m = &mut self.s.m;
        let v = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => {
                let t = m.bool(true);
                m.bin(at, Bin::Xor, a, t)
            }
            (Bool::FALSE, h) => {
                let h = self.boolean(h, at)?;
                self.s.m.bin(at, Bin::And, a, h)
            }
            (l, Bool::TRUE) => {
                let l = self.boolean(l, at)?;
                self.s.m.bin(at, Bin::Or, a, l)
            }
            (l, h) => {
                let l = self.boolean(l, at)?;
                let h = self.boolean(h, at)?;
                self.s.m.select(at, a, h, l)
            }
        };
        self.bools.insert((at, b), v);
        Ok(v)
    }

    fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                self.lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry")
            }),
            Atom::Uniform(v) => match self.get(v)? {
                Val::Bit(x) => Ok(x),
                Val::I32(x) => {
                    let z = self.s.m.i32(0);
                    Ok(self.s.m.cmp(at, pred::NE, x, z))
                }
                Val::Missing(w) => Err(w),
            },
            Atom::Phi(id) => {
                if let Some(&v) = self.mask_phis.get(&id) {
                    return Ok(v);
                }
                let &(b, i) = self
                    .phi_at
                    .get(&id)
                    .ok_or("a lane-mask join without a phi")?;
                let blk = self.block[b].ok_or("an unreachable join")?;
                let v = self.s.m.phi(blk, self.s.t.i1);
                self.mask_phis.insert(id, v);
                self.pending_masks.push((v, b, i));
                Ok(v)
            }
            // shortcut: "some lane of the quad is set" is taken as true: the
            // lanes it adds only feed derivatives, and exports keep their own
            // masks. Wrong if such a section had a side effect.
            Atom::Quad(_) => Ok(self.s.m.bool(true)),
            // With console lanes, a mask held as a number is the console's:
            // the lane tests its own bit.
            Atom::Opaque(v) if self.console_lanes => {
                let hi = match self.pair_high(v) {
                    Some(h) => Some(self.get(h)?),
                    None => None,
                };
                let lo = self.get(v)?;
                let word = |w: Val| match w {
                    Val::I32(x) => Ok(x),
                    _ => Err("an opaque lane mask"),
                };
                let lo = word(lo)?;
                let hi = hi.map(word).transpose()?;
                Ok(self.lane_bit(at, lo, hi))
            }
            Atom::Constant(k) if self.console_lanes => {
                let lo = self.s.m.i32(k as u32);
                let hi = self
                    .x
                    .native
                    .wave64
                    .then(|| self.s.m.i32((k >> 32) as u32));
                Ok(self.lane_bit(at, lo, hi))
            }
            Atom::Opaque(_) => Err("an opaque lane mask"),
            Atom::Constant(_) => Err("a constant lane mask"),
        }
    }

    /// A console wave64 program in host waves of 32: the first console thread of this host wave
    /// (0, 32, 64, ...). A GPU need not give a host wave consecutive thread indices (NVIDIA's
    /// 8 x 8 groups), so each wave takes the next 32 from an LDS counter instead: every thread
    /// zeroes it, the group meets, each wave's first lane adds 32 and the wave takes what it
    /// found. Branch-free, in the entry block, which every thread runs.
    fn wave_base(&mut self) -> Option<V> {
        let slot = self.halves?;
        if let Some(v) = self.wave_base {
            return Some(v);
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let lds = self.s.lds();
        let k = self.s.m.i32(slot);
        let ptr = self.s.m.element(e, lds, k);
        let zero = self.s.m.i32(0);
        self.s.m.store(e, ptr, zero);
        if let Some(id) = self.s.m.last_inst(e) {
            self.non_program_lds.insert(id);
        }
        self.group_sync(e);
        let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let first = self.s.m.cmp(e, pred::EQ, lane, zero);
        let step = if self.multi_waves() > 0 || self.local_var_wave {
            self.s.op(e, "waveGetLaneCount", Attr::ReadOnly, i32t, 112, &[])
        } else {
            self.s.m.i32(32)
        };
        let add = self.s.m.select(e, first, step, zero);
        let ptr = self.s.m.element(e, lds, k);
        let old = self.s.m.atomic(e, Rmw::Add, ptr, add);
        if let V::Inst(id) = old {
            self.non_program_lds.insert(id);
        }
        let base = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
        self.s.flags |= flags::WAVE_OPS;
        self.wave_base = Some(base);
        Some(base)
    }

    fn multi_waves(&self) -> u32 {
        self.exchange.as_ref().map_or(0, |e| e.multi_waves)
    }

    /// Returns `(wave_id, wave_count)` in the entry block for multi-wave `(group == 64)` lowering.
    fn wave_info(&mut self) -> (V, V) {
        if let Some(info) = self.wave_info {
            return info;
        }
        let base = self.wave_base().expect("wave_info requires halves");
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let w = self.s.op(e, "waveGetLaneCount", Attr::ReadOnly, i32t, 112, &[]);
        let shift = self.s.op(e, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[w]);
        let wave_id = self.s.m.bin(e, Bin::LShr, base, shift);
        let k64 = self.s.m.i32(64);
        let wave_count = self.s.m.bin(e, Bin::LShr, k64, shift);
        self.s.flags |= flags::WAVE_OPS;
        let info = (wave_id, wave_count);
        self.wave_info = Some(info);
        info
    }

    fn multi_wave_lane_off(&mut self, at: usize) -> (V, V, V) {
        let (_, wave_count) = self.wave_info();
        let lane = self.lane_index();
        let zero = self.s.m.i32(0);
        let active = self.s.m.cmp(at, pred::IULT, lane, wave_count);
        let off = self.s.m.select(at, active, lane, zero);
        (lane, active, off)
    }

    fn begin_multi_wave_exchange(&mut self, at: usize, values: &[V]) -> (V, u32, u32) {
        let plan = self.exchange.as_ref().expect("exchange");
        let slot = plan.slot;
        let bank_slots = plan.bank_slots;
        let mw = plan.multi_waves;
        let (wave_id, _) = self.wave_info();
        let base_pair = self.exchange_pair(slot, bank_slots);
        let zero = self.s.m.i32(0);
        let pair = self.s.m.bin(at, Bin::Add, base_pair, zero);
        let V::Inst(bank_add) = pair else {
            unreachable!()
        };
        let lds = self.s.lds();
        for (m, &mine) in values.iter().enumerate() {
            let slot_base = if m == 0 {
                pair
            } else {
                let off = self.s.m.i32((m as u32) * mw);
                self.s.m.bin(at, Bin::Add, pair, off)
            };
            let idx = self.s.m.bin(at, Bin::Add, slot_base, wave_id);
            let ptr = self.s.m.element(at, lds, idx);
            self.s.m.store(at, ptr, mine);
            if let Some(id) = self.s.m.last_inst(at) {
                self.non_program_lds.insert(id);
            }
        }
        let sync_barrier = self.group_sync(at);
        (pair, bank_add, sync_barrier)
    }

    fn finish_multi_wave_exchange(&mut self, at: usize, bank_add: u32, sync_barrier: u32, slots: u32) {
        let release_barrier = self.group_sync(at);
        self.exchanges.push(super::bitcode::opt::ExchangeSite {
            bank_add,
            read_block: at,
            sync_barrier,
            release_barrier,
            slots,
        });
    }

    fn exchange_any(&mut self, at: usize, some_i1: V) -> V {
        let i32t = self.s.t.i32;
        let some = self.s.m.cast(at, Cast::ZExt, some_i1, i32t);
        if self.multi_waves() == 0 {
            let (lo, hi) = self.exchange_halves(at, some);
            let c = self.cur;
            let both = self.s.m.bin(c, Bin::Or, lo, hi);
            let z = self.s.m.i32(0);
            return self.s.m.cmp(c, pred::NE, both, z);
        }
        self.s.flags |= flags::WAVE_OPS;
        let (pair, bank_add, sync) = self.begin_multi_wave_exchange(at, &[some]);
        let (_, _, off) = self.multi_wave_lane_off(at);
        let lds = self.s.lds();
        let idx = self.s.m.bin(at, Bin::Add, pair, off);
        let ptr = self.s.m.element(at, lds, idx);
        let loaded = self.s.m.load(at, ptr);
        if let V::Inst(id) = loaded {
            self.non_program_lds.insert(id);
        }
        let zero = self.s.m.i32(0);
        let nz = self.s.m.cmp(at, pred::NE, loaded, zero);
        let res = self.s.op(at, "waveAnyTrue", Attr::NoUnwind, self.s.t.i1, 113, &[nz]);
        self.finish_multi_wave_exchange(at, bank_add, sync, 1);
        res
    }

    fn exchange_multi_reduce(
        &mut self,
        at: usize,
        op: super::wave::Op,
        rb: V,
        ident: u32,
    ) -> Result<V, Why> {
        use super::wave::Op;
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let ty = if float { self.s.t.f32 } else { self.s.t.i32 };
        let sfx = if float { "f32" } else { "i32" };
        self.s.flags |= flags::WAVE_OPS;
        let (pair, bank_add, sync) = self.begin_multi_wave_exchange(at, &[rb]);
        let (_, active, off) = self.multi_wave_lane_off(at);
        let lds = self.s.lds();
        let idx = self.s.m.bin(at, Bin::Add, pair, off);
        let ptr = self.s.m.element(at, lds, idx);
        let loaded = self.s.m.load(at, ptr);
        if let V::Inst(id) = loaded {
            self.non_program_lds.insert(id);
        }
        let reduced_in = if matches!(op, Op::AddU | Op::AddF | Op::Xor) {
            let pad = self.s.m.i32(if op == Op::AddF { 0x8000_0000 } else { ident });
            self.s.m.select(at, active, loaded, pad)
        } else {
            loaded
        };
        let typed_in = if float { self.as_float(reduced_in) } else { reduced_in };
        let res = self.wave_reduce(at, op, None, typed_in, ty, sfx)?;
        self.finish_multi_wave_exchange(at, bank_add, sync, 1);
        Ok(res)
    }

    fn exchange_first_lanes(
        &mut self,
        at: usize,
        fast_unguarded: bool,
        vals: &[V],
        guard_any: Option<V>,
    ) -> Vec<V> {
        let mw = self.multi_waves();
        let (i32t, z) = (self.s.t.i32, self.s.m.i32(0));
        if mw == 0 {
            if fast_unguarded {
                return self
                    .exchange_halves_multi(at, vals)
                    .into_iter()
                    .map(|(lo, _)| lo)
                    .collect();
            }
            let any = guard_any.expect("guarded first-lane requires any");
            let has = *self
                .zext_guard
                .entry((at, any))
                .or_insert_with(|| self.s.m.cast(at, Cast::ZExt, any, i32t));
            let mut mines = Vec::with_capacity(1 + vals.len());
            mines.push(has);
            mines.extend_from_slice(vals);
            let exchanged = self.exchange_halves_multi(at, &mines);
            let (lo_has, hi_has) = exchanged[0];
            let in_lo = self.s.m.cmp(at, pred::NE, lo_has, z);
            let in_hi = self.s.m.cmp(at, pred::NE, hi_has, z);
            return exchanged[1..]
                .iter()
                .map(|&(lo, hi)| {
                    let hi = self.s.m.select(at, in_hi, hi, lo);
                    self.s.m.select(at, in_lo, lo, hi)
                })
                .collect();
        }
        self.s.flags |= flags::WAVE_OPS;
        let bank_slots = self.exchange.as_ref().expect("exchange").bank_slots as usize;
        let lds = self.s.lds();
        let mut out = Vec::with_capacity(vals.len());
        if fast_unguarded {
            for chunk in vals.chunks(bank_slots) {
                let (pair, bank_add, sync) = self.begin_multi_wave_exchange(at, chunk);
                for m in 0..chunk.len() {
                    let idx = if m == 0 {
                        pair
                    } else {
                        let off = self.s.m.i32((m as u32) * mw);
                        self.s.m.bin(at, Bin::Add, pair, off)
                    };
                    let ptr = self.s.m.element(at, lds, idx);
                    let v = self.s.m.load(at, ptr);
                    if let V::Inst(id) = v {
                        self.non_program_lds.insert(id);
                    }
                    out.push(v);
                }
                self.finish_multi_wave_exchange(at, bank_add, sync, chunk.len() as u32);
            }
            return out;
        }
        let any = guard_any.expect("guarded first-lane requires any");
        let has = *self
            .zext_guard
            .entry((at, any))
            .or_insert_with(|| self.s.m.cast(at, Cast::ZExt, any, i32t));
        let mut win_wave: Option<V> = None;
        let step = (bank_slots - 1).max(1);
        for chunk in vals.chunks(step) {
            let need_has = win_wave.is_none();
            let mut mines = Vec::with_capacity(usize::from(need_has) + chunk.len());
            if need_has {
                mines.push(has);
            }
            mines.extend_from_slice(chunk);
            let (pair, bank_add, sync) = self.begin_multi_wave_exchange(at, &mines);
            let ww = match win_wave {
                Some(w) => w,
                None => {
                    let (_, active, off) = self.multi_wave_lane_off(at);
                    let idx = self.s.m.bin(at, Bin::Add, pair, off);
                    let ptr = self.s.m.element(at, lds, idx);
                    let hw = self.s.m.load(at, ptr);
                    if let V::Inst(id) = hw {
                        self.non_program_lds.insert(id);
                    }
                    let nz = self.s.m.cmp(at, pred::NE, hw, z);
                    let hb = self.s.m.bin(at, Bin::And, active, nz);
                    let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                    let bal_r = self.s.op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[hb]);
                    let bal = self.s.m.extract(at, bal_r, 0);
                    let any_w = self.s.m.cmp(at, pred::NE, bal, z);
                    let fw = self.s.op(at, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[bal]);
                    let w = self.s.m.select(at, any_w, fw, z);
                    win_wave = Some(w);
                    w
                }
            };
            let base_m = usize::from(need_has);
            for k in 0..chunk.len() {
                let slot_base = if base_m + k == 0 {
                    pair
                } else {
                    let off = self.s.m.i32(((base_m + k) as u32) * mw);
                    self.s.m.bin(at, Bin::Add, pair, off)
                };
                let idx = self.s.m.bin(at, Bin::Add, slot_base, ww);
                let ptr = self.s.m.element(at, lds, idx);
                let v = self.s.m.load(at, ptr);
                if let V::Inst(id) = v {
                    self.non_program_lds.insert(id);
                }
                out.push(v);
            }
            self.finish_multi_wave_exchange(at, bank_add, sync, mines.len() as u32);
        }
        out
    }

    /// The console thread index of this thread in the group: `wave_base` plus the host lane
    /// (host waves of 32), else the wave's first thread index rounded down plus the lane.
    fn console_thread(&mut self) -> V {
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        if let Some(base) = self.wave_base() {
            return self.s.m.bin(e, Bin::Add, base, lane);
        }
        let flat = self.s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let first = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[flat]);
        let wave = self.s.wave_size.unwrap_or(32);
        let mask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(e, Bin::And, first, mask);
        self.s.m.bin(e, Bin::Add, base, lane)
    }

    /// This thread's console lane (0..63): its relabelled thread index (`thread_id`), whose host
    /// wave holds a 32-aligned run of console lanes whenever a console wave64 runs in two Wave32
    /// host waves (`exchange` or `halves`). Otherwise: the host lane.
    fn console_lane(&mut self) -> V {
        if self.exchange.is_none() && self.halves.is_none() {
            return self.lane_index();
        }
        if let Some(v) = self.clane {
            return v;
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let f = self.console_thread();
        let _ = i32t;
        let k63 = self.s.m.i32(63);
        let cl = self.s.m.bin(e, Bin::And, f, k63);
        self.s.flags |= flags::WAVE_OPS;
        self.clane = Some(cl);
        cl
    }

    /// A group barrier with an LDS fence in `block`; returns its instruction id.
    fn group_sync(&mut self, block: usize) -> u32 {
        debug_assert!(
            self.active_guard.is_none(),
            "group_sync emitted inside coalesced per-lane guard"
        );
        let mode = self.s.m.i32(meeting_mode());
        let void = self.s.t.void;
        let V::Inst(id) = self.s.op(block, "barrier", Attr::NoDuplicate, void, 80, &[mode]) else {
            unreachable!()
        };
        id
    }

    /// `exchange`: each host wave gives `mine` (the same in all its lanes) for its half; both get
    /// (lower half's, upper half's). A group with no upper half gets 0 for it.
    fn exchange_halves(&mut self, at: usize, mine: V) -> (V, V) {
        self.exchange_halves_multi(at, &[mine])[0]
    }

    /// Exchanges `mines` between the two 32-lane halves of each console wave64,
    /// packing up to `ExchangePlan::bank_slots` values per single sync barrier and
    /// recording each exchange site for post-lowering ping-pong bank assignment
    /// and race-free trailing barrier elimination.
    fn exchange_halves_multi(&mut self, at: usize, mines: &[V]) -> Vec<(V, V)> {
        let Some((slot, small, bank_slots)) = self
            .exchange
            .as_ref()
            .map(|e| (e.slot, e.small, e.bank_slots))
        else {
            let z = self.s.m.i32(0);
            return mines.iter().map(|&m| (m, z)).collect();
        };
        if small {
            let z = self.s.m.i32(0);
            return mines.iter().map(|&m| (m, z)).collect();
        }
        if self.local_var_wave {
            let z = self.s.m.i32(0);
            return mines.iter().map(|&mine| (mine, z)).collect();
        }
        if self.local {
            // each host wave on its own: its half holds `mine`, the other nothing
            let cl = self.console_lane();
            let (k32, z) = (self.s.m.i32(32), self.s.m.i32(0));
            let upper = self.s.m.cmp(at, pred::IUGE, cl, k32);
            return mines
                .iter()
                .map(|&mine| {
                    let lo = self.s.m.select(at, upper, z, mine);
                    let hi = self.s.m.select(at, upper, mine, z);
                    (lo, hi)
                })
                .collect();
        }
        let base_pair = self.exchange_pair(slot, bank_slots);
        let cl = self.console_lane();
        let five = self.s.m.i32(5);
        let half = self.s.m.bin(at, Bin::LShr, cl, five);
        let lds = self.s.lds();
        let zero = self.s.m.i32(0);
        let mut out = Vec::with_capacity(mines.len());
        for chunk in mines.chunks(bank_slots as usize) {
            // Patched to `bank * bank_stride` in `Module::optimize_exchanges`.
            let pair = self.s.m.bin(at, Bin::Add, base_pair, zero);
            let V::Inst(bank_add) = pair else {
                unreachable!()
            };
            for (m, &mine) in chunk.iter().enumerate() {
                let slot_base = if m == 0 {
                    pair
                } else {
                    let off = self.s.m.i32(2 * m as u32);
                    self.s.m.bin(at, Bin::Add, pair, off)
                };
                let index = self.s.m.bin(at, Bin::Add, slot_base, half);
                let ptr = self.s.m.element(at, lds, index);
                self.s.m.store(at, ptr, mine);
                if let Some(id) = self.s.m.last_inst(at) {
                    self.non_program_lds.insert(id);
                }
            }
            let sync_barrier = self.group_sync(at);
            for m in 0..chunk.len() {
                let k0 = if m == 0 {
                    pair
                } else {
                    let off = self.s.m.i32(2 * m as u32);
                    self.s.m.bin(at, Bin::Add, pair, off)
                };
                let off1 = self.s.m.i32(2 * m as u32 + 1);
                let k1 = self.s.m.bin(at, Bin::Add, pair, off1);
                let p0 = self.s.m.element(at, lds, k0);
                let p1 = self.s.m.element(at, lds, k1);
                let lo = self.s.m.load(at, p0);
                let hi = self.s.m.load(at, p1);
                if let V::Inst(id) = lo {
                    self.non_program_lds.insert(id);
                }
                if let V::Inst(id) = hi {
                    self.non_program_lds.insert(id);
                }
                out.push((lo, hi));
            }
            // Trailing release barrier: removed post-lowering by `optimize_exchanges`
            // whenever ping-pong bank assignment proves no path overwrites this bank
            // before a subsequent waiting group barrier.
            let release_barrier = self.group_sync(at);
            self.exchanges.push(super::bitcode::opt::ExchangeSite {
                bank_add,
                read_block: at,
                sync_barrier,
                release_barrier,
                slots: chunk.len() as u32,
            });
        }
        out
    }

    /// The first bank-0 exchange dword of this thread's console wave (made in the entry
    /// block): a group of several console waves has `2 * bank_slots` dwords per wave per bank.
    fn exchange_pair(&mut self, slot: u32, bank_slots: u32) -> V {
        if let Some(v) = self.pair {
            return v;
        }
        let e = self.s.entry;
        if self.multi_waves() > 0 {
            let v = self.s.m.i32(slot);
            self.pair = Some(v);
            return v;
        }
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let shift = self.s.m.i32((2 * bank_slots).trailing_zeros());
        let scaled = self.s.m.bin(e, Bin::Shl, wave, shift);
        let base = self.s.m.i32(slot);
        let v = self.s.m.bin(e, Bin::Add, base, scaled);
        self.pair = Some(v);
        v
    }

    /// Batches consecutive independent `v_readfirstlane_b32` instructions with the
    /// same guard in an all-lanes wave64 exchange block into a single multi-value
    /// `exchange_halves_multi` call (sharing one sync barrier and, when guarded,
    /// one `has_any` ballot slot).
    fn try_batch_readfirstlane(&mut self, b: usize, i: usize) -> Result<Option<usize>, Stop> {
        let Some(bank_slots) = self
            .exchange
            .as_ref()
            .filter(|e| !e.small && e.bank_slots >= 2)
            .map(|e| e.bank_slots)
        else {
            return Ok(None);
        };
        if self.local || !self.all_lanes(b) {
            return Ok(None);
        }
        let can_batch = |k: usize| -> Option<(u8, u8)> {
            if self.sections.get(&b).is_some_and(|m| m.contains_key(&k)) {
                return None;
            }
            if self
                .split_lds
                .as_ref()
                .is_some_and(|p| p.before_inst.contains(&(b, k)))
            {
                return None;
            }
            let inst = &self.x.p.blocks[b].insts[k];
            if inst.name() != "v_readfirstlane_b32" {
                return None;
            }
            if inst
                .writes
                .first()
                .is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1))
            {
                return None;
            }
            let Fields::Valu(v) = &inst.fields else {
                return None;
            };
            if v.dpp.is_some()
                || v.sdwa.is_some()
                || v.abs != 0
                || v.neg != 0
                || v.clamp
                || v.omod != 0
            {
                return None;
            }
            let Some(&Operand::Vector { reg: src_v, .. }) = v.src.first() else {
                return None;
            };
            let Some(Operand::Scalar { code: dst_s, .. }) = v.dst else {
                return None;
            };
            let src_val = inst.read(Reg::V(src_v))?;
            if self.own_bits.alike.contains(&src_val)
                || self.uniform.contains(&src_val)
                || (self.scalars.reads.contains(&(b, k)) && self.free.contains_key(&src_val))
                || self.guarded_uniform_for_rfl(b, k, src_val).is_some()
            {
                return None;
            }
            Some((src_v, dst_s))
        };
        let Some(first_pair) = can_batch(i) else {
            return Ok(None);
        };
        let g = self.x.st.guards[b][i];
        let fast_unguarded =
            g.is_none() && super::shader_opt() & super::bitcode::opt::FIRST != 0;
        let max_batch = if fast_unguarded {
            bank_slots as usize
        } else {
            (bank_slots - 1) as usize
        };
        if max_batch < 2 {
            return Ok(None);
        }
        let mut items = vec![(i, first_pair.0, first_pair.1)];
        let len = self.x.p.blocks[b].insts.len();
        while items.len() < max_batch && i + items.len() < len {
            let k = i + items.len();
            if self.x.st.guards[b][k] != g {
                break;
            }
            let Some((src_v, dst_s)) = can_batch(k) else {
                break;
            };
            items.push((k, src_v, dst_s));
        }
        let count = items.len();
        if count < 2 {
            return Ok(None);
        }
        // Resolve guard and source VGPRs; fall back to normal `inst()` on any missing operand.
        let Ok(guard) = self.guard(b, i) else {
            return Ok(None);
        };
        let mut srcs = Vec::with_capacity(items.len());
        for &(k, src_v, _) in &items {
            let inst = &self.x.p.blocks[b].insts[k];
            let Some(val) = inst.read(Reg::V(src_v)) else {
                return Ok(None);
            };
            let Ok(v) = self.i32_of(val) else {
                return Ok(None);
            };
            srcs.push(v);
        }
        let c = self.cur;
        let (vals, first_any) = if fast_unguarded {
            (
                srcs.iter().map(|&a| self.first_lane(a, None).0).collect(),
                None,
            )
        } else {
            let mut first_any = None;
            let mut vals = Vec::with_capacity(items.len());
            for a in srcs {
                let (mine, any) = self.first_lane(a, guard);
                first_any.get_or_insert(any);
                vals.push(mine);
            }
            (vals, first_any)
        };
        let picked = self.exchange_first_lanes(c, fast_unguarded, &vals, first_any);
        for ((k, _, dst_s), val) in items.into_iter().zip(picked) {
            let inst = &self.x.p.blocks[b].insts[k];
            self.write(inst, Reg::S(dst_s), val, None);
        }
        Ok(Some(i + count))
    }

    /// The console's decision of the branch closing IR block `b`, which the wave takes
    /// together ([`Structured::wide`]): `when` is the lane's own bit, and the branch is taken
    /// when some lane's `when` holds (`execnz`, `vccnz`, SCC of a mask operation set) or
    /// when every lane's does (`execz`, `vccz`, that SCC clear), [`Structured::wave_any`].
    /// Each host wave asks its lanes and the halves exchange the answers, so both go the
    /// same way and can meet again inside the branch.
    /// SCC of a mask operation as data ([`Structured::scc_some`]): whether some lane of the
    /// console wave has its bit of the result, asked where the operation stands. The lanes
    /// that are elsewhere have no bit (the result is ANDed with EXEC or is EXEC), so with
    /// the console's waves the host wave's answer is the console's; two host waves of 32
    /// exchange theirs, which needs every lane there.
    /// Unwraps a pure mask-phi web (`Atom::Phi` SCC) whose reachable incoming edges
    /// all resolve to one unique dominating `Bool` `ext` (e.g. a loop-invariant `EXEC`
    /// carried across nested loops). Returns `b` unchanged otherwise.
    fn canonical_bool(&self, b: Bool) -> Bool {
        let st = self.x.st;
        let Some((Atom::Phi(root_id), Bool::FALSE, Bool::TRUE)) = st.bools.node(b) else {
            return b;
        };
        let mut visited: Vec<Value> = vec![root_id];
        let mut visited_blocks: Vec<usize> = Vec::new();
        let mut stack: Vec<Value> = vec![root_id];
        let mut external: Option<Bool> = None;
        while let Some(id) = stack.pop() {
            let Some(&(pb, pi)) = self.phi_at.get(&id) else {
                return b;
            };
            if !visited_blocks.contains(&pb) {
                visited_blocks.push(pb);
            }
            let block = &self.x.p.blocks[pb];
            let phi = &block.phis[pi];
            let phi_edges = st.phi_masks.get(&id);
            for (n, &q) in block.preds.iter().enumerate() {
                if self.block.get(q).copied().flatten().is_none() {
                    continue;
                }
                let ab = st
                    .masks
                    .get(&phi.args[n])
                    .copied()
                    .or_else(|| {
                        (self.all_lanes(pb) && self.all_lanes(q))
                            .then(|| phi_edges.and_then(|e| e.get(n).copied()))
                            .flatten()
                    });
                let Some(ab) = ab else {
                    return b;
                };
                if let Some((Atom::Phi(next_id), Bool::FALSE, Bool::TRUE)) = st.bools.node(ab) {
                    if !visited.contains(&next_id) {
                        if visited.len() >= 32 {
                            return b;
                        }
                        visited.push(next_id);
                        stack.push(next_id);
                    }
                } else {
                    match external {
                        None => external = Some(ab),
                        Some(prev) if prev == ab => {}
                        Some(_) => return b,
                    }
                }
            }
        }
        let Some(ext) = external else {
            return b;
        };
        // Every atom in `ext` must be defined strictly dominating every phi block in
        // `visited_blocks`, proving `ext` is loop-invariant across the entire phi web.
        let inv = st.bools.support(ext).into_iter().all(|atom| {
            let def_b = match atom {
                Atom::Lane(v) | Atom::Uniform(v) | Atom::Opaque(v) => {
                    self.def_block.get(&v).copied()
                }
                Atom::Phi(pid) => self.phi_at.get(&pid).map(|&(pb, _)| pb),
                Atom::Constant(_) | Atom::Quad(_) => None,
            };
            match def_b {
                None => true,
                Some(db) => visited_blocks
                    .iter()
                    .all(|&pb| db != pb && self.dominates(db, pb)),
            }
        });
        if inv { ext } else { b }
    }

    fn lookup_wave64_any(&self, key: Bool, target_ir: usize, at_dxil: usize) -> Option<V> {
        let key = self.canonical_bool(key);
        self.wave64_any.get(&key)?.iter().find_map(|&(def_ir, def_dxil, v)| {
            ((def_ir != target_ir && self.dominates(def_ir, target_ir))
                || (def_ir == target_ir && def_dxil == at_dxil))
            .then_some(v)
        })
    }

    fn lookup_wave64_ballot(
        &self,
        key: Bool,
        target_ir: usize,
        at_dxil: usize,
    ) -> Option<(V, V)> {
        let key = self.canonical_bool(key);
        self.wave64_ballots
            .get(&key)?
            .iter()
            .find_map(|&(def_ir, def_dxil, xy)| {
                ((def_ir != target_ir && self.dominates(def_ir, target_ir))
                    || (def_ir == target_ir && def_dxil == at_dxil))
                .then_some(xy)
            })
    }

    /// Computes wave64 `any(b)` in an all-lanes exchanging compute block, using
    /// dominating `known_some` proofs and factoring wave64-uniform conjuncts
    /// (`any(u & rest) == u & any(rest)`) so uniform loop-exit tests avoid barriers.
    fn wave64_any_exchanged(
        &mut self,
        b: Bool,
        target_ir: usize,
        at: usize,
        record_dominating: bool,
    ) -> Result<V, Why> {
        let b = self.canonical_bool(b);
        if self.is_known_some(target_ir, b) {
            return Ok(self.s.m.bool(true));
        }
        if let Some(cached) = self.lookup_wave64_any(b, target_ir, at) {
            return Ok(cached);
        }
        if let Some((lo, hi)) = self.lookup_wave64_ballot(b, target_ir, at) {
            let bits = self.s.m.bin(at, Bin::Or, lo, hi);
            let z = self.s.m.i32(0);
            let any = self.s.m.cmp(at, pred::NE, bits, z);
            if record_dominating {
                self.wave64_any
                    .entry(b)
                    .or_default()
                    .push((target_ir, at, any));
            }
            return Ok(any);
        }
        let st = self.x.st;
        let (factors, rest) = st.bools.factor_and(b, |atom, rest| match atom {
            Atom::Uniform(v) => {
                self.scalar_uniform.contains(&v)
                    && (!st.scc_some.contains_key(&v)
                        || matches!(self.vals.get(&v), Some(Val::Bit(_) | Val::I32(_))))
            }
            Atom::Lane(v) => {
                if self.uniform_lane_val.contains_key(&v) {
                    true
                } else if let Some(&g_cmp) = self.guarded_uniform_cmp_plan.get(&v)
                    && self.guarded_uniform_cmp_val.contains_key(&v)
                {
                    let rest_c = self.canonical_bool(rest);
                    let g_cmp_c = self.canonical_bool(g_cmp);
                    g_cmp_c == Bool::TRUE
                        || rest_c == g_cmp_c
                        || !st.bools.meet(&[(rest_c, true), (g_cmp_c, false)])
                } else {
                    false
                }
            }
            _ => false,
        });
        if !factors.is_empty() {
            let mut acc = if rest == Bool::FALSE {
                return Ok(self.s.m.bool(false));
            } else if rest == Bool::TRUE {
                self.s.m.bool(true)
            } else {
                self.wave64_any_exchanged(rest, target_ir, at, record_dominating)?
            };
            let yes = self.s.m.bool(true);
            for (atom, expect_true) in factors {
                let mut u = match atom {
                    Atom::Lane(v) => {
                        if let Some(&uv) = self.uniform_lane_val.get(&v) {
                            uv
                        } else if let Some(&uv) = self.guarded_uniform_cmp_val.get(&v) {
                            uv
                        } else {
                            self.atom(atom, at)?
                        }
                    }
                    _ => self.atom(atom, at)?,
                };
                if !expect_true {
                    u = self.s.m.bin(at, Bin::Xor, u, yes);
                }
                acc = self.s.m.bin(at, Bin::And, acc, u);
            }
            if record_dominating {
                let key = self.canonical_bool(b);
                self.wave64_any
                    .entry(key)
                    .or_default()
                    .push((target_ir, at, acc));
            }
            return Ok(acc);
        }
        let bit = self.boolean(b, at)?;
        let i1t = self.s.t.i1;
        let some = self.s.op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        let res = self.exchange_any(at, some);
        if record_dominating {
            let key = self.canonical_bool(b);
            self.wave64_any
                .entry(key)
                .or_default()
                .push((target_ir, at, res));
        }
        Ok(res)
    }

    /// Wave-size-agnostic group-wide `any(b)` via 1-dword TGSM `atomicrmw or`,
    /// valid for any host SIMD width (SIMD8/SIMD16/SIMD32) on 1-console-wave (`<=64`)
    /// compute groups with zero program LDS.
    fn group_any_via_lds(
        &mut self,
        b: Bool,
        target_ir: usize,
        at: usize,
        record_dominating: bool,
    ) -> Result<V, Why> {
        let Some((slot, _, needs_release)) = self.group_any_lds else {
            return Err(LANE_MASK);
        };
        let b = self.canonical_bool(b);
        if self.is_known_some(target_ir, b) {
            return Ok(self.s.m.bool(true));
        }
        if let Some(cached) = self.lookup_wave64_any(b, target_ir, at) {
            return Ok(cached);
        }
        let bit = self.boolean(b, at)?;
        let lds = self.s.lds();
        let idx = self.s.m.i32(slot);
        let ptr = self.s.m.element(at, lds, idx);
        let zero = self.s.m.i32(0);
        self.s.m.store(at, ptr, zero);
        if let Some(id) = self.s.m.last_inst(at) {
            self.non_program_lds.insert(id);
        }
        self.group_sync(at);
        let bit_i32 = self.s.m.cast(at, Cast::ZExt, bit, self.s.t.i32);
        let old = self.s.m.atomic(at, Rmw::Or, ptr, bit_i32);
        if let V::Inst(id) = old {
            self.non_program_lds.insert(id);
        }
        self.group_sync(at);
        let val = self.s.m.load(at, ptr);
        if let V::Inst(id) = val {
            self.non_program_lds.insert(id);
        }
        if needs_release {
            self.group_sync(at);
        }
        let res = self.s.m.cmp(at, pred::NE, val, zero);
        if record_dominating {
            self.wave64_any
                .entry(b)
                .or_default()
                .push((target_ir, at, res));
        }
        Ok(res)
    }

    fn scc_some(&mut self, scc: Value) -> Result<V, Why> {
        let &m = self.x.st.scc_some.get(&scc).ok_or(LANE_MASK)?;
        self.wave_any_for_scc(scc, m)
    }

    fn wave_any_for_scc(&mut self, scc: Value, m: Bool) -> Result<V, Why> {
        debug_assert!(
            self.active_guard.is_none(),
            "scc_some emitted inside coalesced per-lane guard"
        );
        let made = self.def_block.get(&scc).copied();
        let at = match made {
            None => self.s.entry,
            Some(b) if b == self.cur_ir => self.cur,
            Some(b) => self.tail[b].ok_or("a lane mask written after its use")?,
        };
        let target_ir = made.unwrap_or(self.entry_ir);
        if self.group_any_lds.is_some() {
            if !made.is_none_or(|b| self.all_lanes(b)) {
                return Err(GROUP_ANY_FALLBACK);
            }
            let record = made != Some(self.cur_ir) || self.guard_depth == 0;
            return self.group_any_via_lds(m, target_ir, at, record);
        }
        // (not for a console wave cut into host waves that do not exchange)
        if !self.console_lanes || self.local || self.exchange.is_none() && self.halves.is_some() {
            return Err(LANE_MASK);
        }
        let needs_exchange = self.exchange.as_ref().is_some_and(|e| !e.small);
        if needs_exchange {
            if !made.is_none_or(|b| self.all_lanes(b)) {
                need(made.unwrap_or(0));
                return Err("a lane mask exchanged where not every lane runs");
            }
            if !self.s.pixel && !self.half_waves {
                let record = made != Some(self.cur_ir) || self.guard_depth == 0;
                return self.wave64_any_exchanged(m, target_ir, at, record);
            }
        }
        let bit = self.boolean(m, at)?;
        let i1t = self.s.t.i1;
        let some = self.s.op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[bit]);
        let some = if self.s.pixel && super::helper_own() {
            let helper = self.s.op(at, "isHelperLane.i1", Attr::ReadOnly, i1t, 221, &[]);
            self.s.m.select(at, helper, bit, some)
        } else {
            some
        };
        self.s.flags |= flags::WAVE_OPS;
        if !needs_exchange {
            return Ok(some);
        }
        Ok(self.exchange_any(at, some))
    }

    fn wave_wide(&mut self, b: usize, when: Bool) -> Result<V, Why> {
        const WHY: Why = "a wave-wide branch where not every lane runs";
        let any = self.x.st.wave_any.get(b).copied().flatten().ok_or("a wave-wide branch on a scalar condition")?;
        if self.group_any_lds.is_some() {
            if !self.all_lanes(b) {
                return Err(GROUP_ANY_FALLBACK);
            }
            let key = if any {
                when
            } else {
                self.x.st.bools.complement(when).ok_or(GROUP_ANY_FALLBACK)?
            };
            let c = self.cur;
            let any_res = self.group_any_via_lds(key, b, c, self.guard_depth == 0)?;
            return if any {
                Ok(any_res)
            } else {
                let t = self.s.m.bool(true);
                Ok(self.s.m.bin(c, Bin::Xor, any_res, t))
            };
        }
        if self.exchange.is_none() && self.halves.is_none() && self.console_lanes && self.mask_data == MaskData::Console {
            // The host's waves are the console's: the wave's own answer. The lanes that are
            // elsewhere have no bit set, as on the console, so "some lane" needs no one but
            // the lanes here, and "every lane's bit is clear" is true of the others anyway.
            let c = self.cur;
            let mine = self.boolean(when, c)?;
            let i1t = self.s.t.i1;
            self.s.flags |= flags::WAVE_OPS;
            let (name, code) = if any { ("waveAnyTrue", 113) } else { ("waveAllTrue", 114) };
            let r = self.s.op(c, name, Attr::NoUnwind, i1t, code, &[mine]);
            let r = if self.s.pixel && super::helper_own() {
                let helper = self.helper_lane();
                self.s.m.select(c, helper, mine, r)
            } else {
                r
            };
            return Ok(r);
        }
        if self.local || !self.exchange.as_ref().is_some_and(|e| !e.small) {
            return Err(WHY);
        }
        if !self.all_lanes(b) {
            need(b);
            return Err(WHY);
        }
        let c = self.cur;
        let key = if any {
            Some(when)
        } else {
            self.x.st.bools.complement(when)
        };
        if !self.s.pixel
            && !self.half_waves
            && let Some(k) = key
        {
            let any_res = self.wave64_any_exchanged(k, b, c, self.guard_depth == 0)?;
            return if any {
                Ok(any_res)
            } else {
                let t = self.s.m.bool(true);
                Ok(self.s.m.bin(c, Bin::Xor, any_res, t))
            };
        }
        // what the halves exchange is "some lane speaks against" either way (for `any`:
        // some lane's `when` holds; else: some lane's does not), so a half with no lane says
        // nothing
        let set = if let Some(k) = key {
            self.boolean(k, c)?
        } else {
            let mine = self.boolean(when, c)?;
            let t = self.s.m.bool(true);
            self.s.m.bin(c, Bin::Xor, mine, t)
        };
        let i1t = self.s.t.i1;
        let some = self.s.op(c, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[set]);
        self.s.flags |= flags::WAVE_OPS;
        let any_res = self.exchange_any(c, some);
        let c = self.cur;
        Ok(if any {
            any_res
        } else {
            let t = self.s.m.bool(true);
            self.s.m.bin(c, Bin::Xor, any_res, t)
        })
    }

    /// Whether every lane runs IR block `b` (always true without `exchange`/`group_any_lds`).
    fn all_lanes(&self, b: usize) -> bool {
        if let Some((_, ref all, _)) = self.group_any_lds {
            return all.get(b).copied().unwrap_or(false);
        }
        self.exchange
            .as_ref()
            .is_none_or(|e| e.all.get(b).copied().unwrap_or(false))
    }

    /// This lane's bit of the mask `lo`, `hi` (wave64).
    fn lane_bit(&mut self, at: usize, lo: V, hi: Option<V>) -> V {
        self.s.flags |= flags::WAVE_OPS;
        // On a Wave32 host running a console wave64 shader, raw `waveGetLaneIndex`
        // is always `0..31`, which would make `lane < 32` constant-fold to true and
        // drop lanes `32..63`. `exchange` or `halves` must always be active so
        // `console_lane()` supplies the relabelled `0..63` console lane (emitted in
        // `self.s.entry`, dominating any block `at`).
        debug_assert!(
            !(self.x.native.wave64
                && hi.is_some()
                && self.s.wave_size.is_some_and(|w| w <= 32)
                && self.exchange.is_none()
                && self.halves.is_none()),
            "wave64 EXEC/lane mask tested with raw Wave32 lane index"
        );
        let lane = if self.exchange.is_some() || self.halves.is_some() {
            self.console_lane()
        } else {
            self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[])
        };
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let word = match hi {
            Some(hi) => {
                let low = self.s.m.cmp(at, pred::IULT, lane, k32);
                self.s.m.select(at, low, lo, hi)
            }
            None => lo,
        };
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// `half_waves`: of a host ballot's dwords `lo`, `hi`, the one of this lane's half.
    fn half_word(&mut self, at: usize, lo: V, hi: V) -> V {
        let lane = self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[]);
        let k32 = self.s.m.i32(32);
        let low = self.s.m.cmp(at, pred::IULT, lane, k32);
        self.s.m.select(at, low, lo, hi)
    }

    /// `half_waves`: host lane 32 of this lane's half (0 or 32).
    fn half_base(&mut self, at: usize) -> V {
        let lane = self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[]);
        let k32 = self.s.m.i32(32);
        self.s.m.bin(at, Bin::And, lane, k32)
    }

    /// The value of the high dword of the wave64 register pair whose low
    /// dword holds `lo` (none in wave32).
    fn pair_high(&self, lo: Value) -> Option<Value> {
        if !self.x.native.wave64 {
            return None;
        }
        let p = self.x.p;
        let pick = |reg: Reg| match reg {
            Reg::S(c) => Some(Reg::S(c + 1)),
            _ => None,
        };
        if let Some(&(reg, _)) = p.inputs.iter().find(|i| i.1 == lo) {
            let h = pick(reg)?;
            return p.inputs.iter().find(|i| i.0 == h).map(|i| i.1);
        }
        if let Some(&(b, i)) = self.phi_at.get(&lo) {
            let h = pick(p.blocks[b].phis[i].reg)?;
            return p.blocks[b]
                .phis
                .iter()
                .find(|q| q.reg == h)
                .map(|q| q.value);
        }
        let b = *self.def_block.get(&lo)?;
        let inst = p.blocks[b]
            .insts
            .iter()
            .find(|i| i.writes.iter().any(|w| w.1 == lo))?;
        let &(reg, _) = inst.writes.iter().find(|w| w.1 == lo)?;
        inst.write(pick(reg)?)
    }

    fn guard(&mut self, b: usize, i: usize) -> Result<Option<V>, Why> {
        match self.x.st.guards[b][i] {
            None => Ok(None),
            Some(g) if self.active_guard == Some(g) => Ok(None),
            Some(g) => Ok(Some(self.boolean(g, self.cur)?)),
        }
    }

    // ---- results ----

    fn set(&mut self, v: Option<Value>, val: Val) {
        if let Some(v) = v {
            self.vals.insert(v, val);
        }
    }

    /// Writes VGPR `reg` (or the SGPR of a lane read), under `guard`.
    fn write(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let x = match (Self::sdwa_dst(inst), reg) {
            (Some((sel, unused)), Reg::V(_)) => self.place_bits(inst, reg, x, sel, unused),
            _ => x,
        };
        self.write_placed(inst, reg, x, guard);
    }

    /// [`Self::write`] of a dword already placed (SDWA applied).
    fn write_placed(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let Some(new) = inst.write(reg) else { return };
        let free = std::mem::replace(&mut self.free_on, false);
        if free
            && self.active_guard.is_none()
            && self.guard_depth == 0
            && matches!(reg, Reg::V(_))
        {
            self.free.insert(new, x);
        }
        let was_uniform = std::mem::replace(&mut self.use_guarded_uniform, false);
        if was_uniform
            && self.active_guard.is_none()
            && self.guard_depth == 0
            && self.guarded_uniform_plan.contains_key(&new)
        {
            self.guarded_uniform_val.insert(new, x);
        }
        let x = match (guard, reg) {
            (Some(g), Reg::V(_)) => {
                let old = match inst.read(reg).map(|o| self.i32_of(o)) {
                    Some(Ok(o)) => o,
                    // The validator refuses reads of undef.
                    _ => self.s.m.i32(0),
                };
                let v = self.s.m.select(self.cur, g, x, old);
                self.s.m.tag(v, Tag::Guard);
                v
            }
            _ => x,
        };
        self.use_guarded_uniform = was_uniform;
        self.free_on = free;
        self.vals.insert(new, Val::I32(x));
    }

    /// The SDWA destination selection: a byte or word, and what the other
    /// bits get (0 zeros, 1 the sign above the field, 2 the old bits).
    fn sdwa_dst(inst: &Inst) -> Option<(u8, u8)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        (s.dst_sel < 6).then_some((s.dst_sel, s.dst_unused))
    }

    /// The low byte or word of `x` placed at `sel` in VGPR `reg`.
    fn place_bits(&mut self, inst: &Inst, reg: Reg, x: V, sel: u8, unused: u8) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8u32, 8 * u32::from(sel))
        } else {
            (16, 16 * u32::from(sel - 4))
        };
        let left = self.s.m.i32(32 - width);
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - width - at);
        if unused == 1 {
            // Bits below the field shift in as zeros.
            return self.s.m.bin(c, Bin::AShr, t, right);
        }
        let field = self.s.m.bin(c, Bin::LShr, t, right);
        if unused != 2 {
            return field;
        }
        let old = match inst.read(reg).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let keep = self.s.m.i32(!((((1u64 << width) - 1) as u32) << at));
        let old = self.s.m.bin(c, Bin::And, old, keep);
        self.s.m.bin(c, Bin::Or, old, field)
    }

    fn write_f(&mut self, inst: &Inst, f: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let mut f = f;
        match v.omod {
            0 => {}
            k => {
                let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                let c = self.s.m.f32(factor.to_bits());
                f = self.s.m.bin(self.cur, Bin::Mul, f, c);
            }
        }
        if v.clamp {
            f = self.unary(7, f);
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a float result outside a VGPR");
        };
        let x = self.as_int(f);
        self.write(inst, Reg::V(reg), x, guard);
        if guard.is_none()
            && Self::sdwa_dst(inst).is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.floats.insert(new, f);
        }
        Ok(())
    }

    fn write_i(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.clamp || v.omod != 0 {
            return Err("integer output modifiers");
        }
        match v.dst {
            Some(Operand::Vector { reg, .. }) => self.write(inst, Reg::V(reg), x, guard),
            Some(Operand::Scalar { code, .. }) => self.write(inst, Reg::S(code), x, None),
            _ => return Err("a result without a register"),
        }
        Ok(())
    }

    /// Starts code only the lanes where `guard` holds run (a store under a
    /// lane guard): returns where it started and the join block.
    fn begin_guarded(&mut self, guard: Option<V>) -> Option<(usize, usize)> {
        let g = guard?;
        if self.s.m.int_value(g).is_some_and(|v| v != 0) {
            return None;
        }
        let (then, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(g, then, join));
        let head = self.cur;
        self.cur = then;
        self.guard_depth += 1;
        Some((head, join))
    }

    /// Ends guarded code; each (value inside, value outside) becomes a phi.
    fn end_guarded(&mut self, at: Option<(usize, usize)>, values: &[(V, V)]) -> Vec<V> {
        let Some((head, join)) = at else {
            return values.iter().map(|v| v.0).collect();
        };
        self.guard_depth -= 1;
        let then = self.cur;
        self.s.m.terminate(then, Term::Br(join));
        self.cur = join;
        values
            .iter()
            .map(|&(inside, outside)| {
                let ty = self.s.m.type_of(inside);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(inside, then), (outside, head)]);
                phi
            })
            .collect()
    }

    /// Whether IR instruction `(b, i)` lies inside a whole-wave section (`s <= i < sec.end`).
    fn is_in_section(&self, b: usize, i: usize) -> bool {
        self.sections
            .get(&b)
            .is_some_and(|m| m.iter().any(|(&s, sec)| i >= s && i < sec.end))
    }

    /// Whether every atom in `canonical_bool(b)` is defined strictly dominating IR block
    /// `target` (proving `b` is loop-invariant across `target`).
    fn bool_strictly_dominates(&self, b: Bool, target: usize) -> bool {
        let b = self.canonical_bool(b);
        self.x.st.bools.support(b).into_iter().all(|atom| {
            let def_b = match atom {
                Atom::Lane(v) | Atom::Uniform(v) | Atom::Opaque(v) => {
                    self.def_block.get(&v).copied()
                }
                Atom::Phi(pid) => self.phi_at.get(&pid).map(|&(pb, _)| pb),
                Atom::Constant(_) | Atom::Quad(_) => None,
            };
            match def_b {
                None => true,
                Some(db) => db != target && self.dominates(db, target),
            }
        })
    }

    /// Positive monotone fixed-point computing both:
    /// - `self.scalar_uniform`: SGPR/SCC values provably identical across all 64 lanes, and
    /// - `self.uniform`: VGPR (and unguarded uniform compare mask) values provably identical
    ///   across all 64 lanes.
    fn compute_uniform_sets(&mut self, order: &[usize]) {
        use super::wave::Shape;
        let native_w32 = self.exchange.is_none()
            && self.x.native.stage == HwStage::Cs
            && !self.x.native.wave64
            && !self.local
            && !self.s.pixel
            && !self.half_waves;
        let all: Option<Vec<bool>> = if let Some((_, ref all, _)) = self.group_any_lds {
            Some(all.clone())
        } else if let Some(e) = self
            .exchange
            .as_ref()
            .filter(|e| !e.small && !self.local && !self.s.pixel && !self.half_waves)
        {
            Some(e.all.clone())
        } else if native_w32 {
            None
        } else {
            return;
        };
        let p = self.x.p;
        let st = self.x.st;
        let res = self.x.res;
        let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
        let local_own_bits = self.own_bits.totals.iter().any(|v| {
            self.def_block
                .get(v)
                .is_none_or(|&db| all.as_deref().is_some_and(|a| !a.get(db).copied().unwrap_or(false)))
        });

        let mut scalar_uniform: HashSet<Value> = HashSet::new();
        for &v in self.params.keys() {
            if !self.bad.contains_key(&v) && !is_mask(v) {
                scalar_uniform.insert(v);
            }
        }
        for &(v, input) in &self.x.io.inputs {
            if matches!(input, Input::GroupId(_))
                && !self.bad.contains_key(&v)
                && !is_mask(v)
            {
                scalar_uniform.insert(v);
            }
        }
        let mut same: HashSet<Value> = HashSet::new();
        let mut uniform_cmps: HashSet<Value> = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order {
                if let Some(a) = all.as_deref()
                    && !a.get(b).copied().unwrap_or(false)
                {
                    continue;
                }
                let block = &p.blocks[b];
                let reachable_preds: Vec<usize> = block
                    .preds
                    .iter()
                    .enumerate()
                    .filter(|&(_, &q)| self.block.get(q).copied().flatten().is_some())
                    .map(|(n, _)| n)
                    .collect();
                let whole = !reachable_preds.is_empty()
                    && if let Some(a) = all.as_deref() {
                        reachable_preds
                            .iter()
                            .all(|&n| a.get(block.preds[n]).copied().unwrap_or(false))
                    } else {
                        reachable_preds.iter().all(|&n| {
                            let q = block.preds[n];
                            st.reach[q] == st.reach[b]
                                && match st.exits[q] {
                                    LaneExit::Jump(_) => true,
                                    LaneExit::Branch {
                                        when,
                                        taken,
                                        not_taken,
                                    } => {
                                        taken == not_taken
                                            || st.wide.contains(&q)
                                            || st.bools.support(when).iter().all(|atom| match *atom {
                                                Atom::Uniform(uv) => scalar_uniform.contains(&uv),
                                                Atom::Lane(lv) => uniform_cmps.contains(&lv),
                                                _ => false,
                                            })
                                    }
                                    LaneExit::End | LaneExit::Indirect => false,
                                }
                        })
                    };
                if whole {
                    for phi in &block.phis {
                        if self.bad.contains_key(&phi.value) {
                            continue;
                        }
                        match phi.reg {
                            Reg::S(_) | Reg::Scc if !is_mask(phi.value) => {
                                if !scalar_uniform.contains(&phi.value)
                                    && reachable_preds
                                        .iter()
                                        .filter(|&&n| phi.args[n] != phi.value)
                                        .all(|&n| scalar_uniform.contains(&phi.args[n]))
                                    && reachable_preds.iter().any(|&n| phi.args[n] != phi.value)
                                {
                                    scalar_uniform.insert(phi.value);
                                    changed = true;
                                }
                            }
                            Reg::V(_) => {
                                if !same.contains(&phi.value)
                                    && reachable_preds
                                        .iter()
                                        .filter(|&&n| phi.args[n] != phi.value)
                                        .all(|&n| same.contains(&phi.args[n]))
                                    && reachable_preds.iter().any(|&n| phi.args[n] != phi.value)
                                {
                                    same.insert(phi.value);
                                    changed = true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let b_secs = self.sections.get(&b);
                for (i, inst) in block.insts.iter().enumerate() {
                    if let Some((&s, sec)) = b_secs
                        .and_then(|m| m.iter().find(|&(&s, sec)| i >= s && i < sec.end))
                    {
                        if i > s {
                            for &(r, w) in &inst.writes {
                                if !self.section_out.contains(&w) || self.bad.contains_key(&w) {
                                    continue;
                                }
                                let uniform_shape = match sec.shapes.get(&w) {
                                    Some(Shape::K(_))
                                    | Some(Shape::Active(..))
                                    | Some(Shape::ActiveF64(..)) => true,
                                    Some(Shape::Value(v)) => {
                                        same.contains(v) || scalar_uniform.contains(v)
                                    }
                                    _ => false,
                                };
                                if uniform_shape {
                                    match r {
                                        Reg::V(_) => {
                                            if same.insert(w) {
                                                changed = true;
                                            }
                                        }
                                        Reg::S(_) | Reg::Scc if !is_mask(w) => {
                                            if scalar_uniform.insert(w) {
                                                changed = true;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let name = inst.name();
                    match &inst.fields {
                        Fields::Sop { dst, src, .. } => {
                            if name.starts_with("s_cbranch")
                                || name.contains("sendmsg")
                                || name.starts_with("s_getreg")
                                || name.starts_with("s_setreg")
                                || name.starts_with("s_memtime")
                                || name.starts_with("s_memrealtime")
                            {
                                continue;
                            }
                            for &(r, w) in &inst.writes {
                                if r == Reg::Scc
                                    && (st.scc_some.contains_key(&w)
                                        || bcnt1_mask(inst, st).is_some())
                                    && !self.bad.contains_key(&w)
                                    && scalar_uniform.insert(w)
                                {
                                    changed = true;
                                }
                            }
                            let reads_m0 = src
                                .iter()
                                .chain(dst.iter())
                                .any(|op| matches!(*op, Operand::Scalar { code: 124, .. }));
                            if reads_m0 {
                                continue;
                            }
                            let reads_ok = inst.reads.iter().all(|&(r, rv)| match r {
                                Reg::S(_) | Reg::Scc => {
                                    if is_mask(rv) {
                                        self.def_block.get(&rv).is_none_or(|&db| {
                                            all.as_deref().is_none_or(|a| {
                                                a.get(db).copied().unwrap_or(false)
                                            })
                                        })
                                    } else {
                                        scalar_uniform.contains(&rv)
                                    }
                                }
                                Reg::V(_) => false,
                            });
                            if reads_ok {
                                for &(r, w) in &inst.writes {
                                    if matches!(r, Reg::S(_) | Reg::Scc)
                                        && !is_mask(w)
                                        && !self.bad.contains_key(&w)
                                        && !res.waterfall.reads.contains(&w)
                                        && scalar_uniform.insert(w)
                                    {
                                        changed = true;
                                    }
                                }
                            }
                        }
                        Fields::Smem { base, cache, .. } => {
                            if cache.glc
                                || res.waterfall.loads.contains(&(b, i))
                                || name.contains("store")
                                || name.contains("atomic")
                            {
                                continue;
                            }
                            let is_buf = name.starts_with("s_buffer_load");
                            let desc_ok = !is_buf
                                || self.descriptors.get(&((b, i), false)).is_some_and(|src| {
                                    source_is_wave64_uniform(
                                        src,
                                        p,
                                        st,
                                        all.as_deref(),
                                        res,
                                        &self.scalar,
                                        &scalar_uniform,
                                        &self.block,
                                    )
                                });
                            let addr_ok = self.scalar.get(&(b, i)).is_none_or(|addr| {
                                addr.dynamic
                                    .is_none_or(|dv| scalar_uniform.contains(&dv))
                            });
                            let skip_base = match *base {
                                Operand::Scalar { code, .. } if is_buf && desc_ok => {
                                    Some((code, code.saturating_add(4)))
                                }
                                Operand::Scalar { code, .. }
                                    if !is_buf
                                        && self.scalar.get(&(b, i)).is_some_and(|a| {
                                            a.param != crate::resource::MEMORY
                                        }) =>
                                {
                                    Some((code, code.saturating_add(2)))
                                }
                                _ => None,
                            };
                            let reads_ok = inst.reads.iter().all(|&(r, rv)| match r {
                                Reg::S(c)
                                    if skip_base.is_some_and(|(lo, hi)| c >= lo && c < hi) =>
                                {
                                    true
                                }
                                Reg::S(_) | Reg::Scc => {
                                    !is_mask(rv) && scalar_uniform.contains(&rv)
                                }
                                Reg::V(_) => false,
                            });
                            if reads_ok && desc_ok && addr_ok {
                                for &(r, w) in &inst.writes {
                                    if matches!(r, Reg::S(_))
                                        && !is_mask(w)
                                        && !self.bad.contains_key(&w)
                                        && scalar_uniform.insert(w)
                                    {
                                        changed = true;
                                    }
                                }
                            }
                        }
                        Fields::Valu(v) if name == "v_readfirstlane_b32" => {
                            if let Some(&(Reg::S(_), w)) = inst.writes.first()
                                && !is_mask(w)
                                && !self.bad.contains_key(&w)
                                && !res.waterfall.reads.contains(&w)
                            {
                                let src_v = match v.src.first() {
                                    Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                                    _ => None,
                                };
                                let local_alike = local_own_bits
                                    && src_v.is_some_and(|x| self.own_bits.alike.contains(&x));
                                let w32_src_ok = !native_w32
                                    || src_v.is_none_or(|x| {
                                        same.contains(&x) || self.own_bits.alike.contains(&x)
                                    });
                                if !local_alike && w32_src_ok && scalar_uniform.insert(w) {
                                    changed = true;
                                }
                            }
                        }
                        Fields::Buffer {
                            addr,
                            rsrc,
                            idxen,
                            offen,
                            lds,
                            tfe,
                            cache,
                            ..
                        } if st.guards[b][i].is_none()
                            && !*lds
                            && !*tfe
                            && !cache.glc
                            && (name.starts_with("buffer_load_")
                                || name.starts_with("tbuffer_load_"))
                            && !name.contains("atomic")
                            && !name.contains("store") =>
                        {
                            let desc_ok =
                                self.descriptors.get(&((b, i), false)).is_some_and(|src| {
                                    source_is_wave64_uniform(
                                        src,
                                        p,
                                        st,
                                        all.as_deref(),
                                        res,
                                        &self.scalar,
                                        &scalar_uniform,
                                        &self.block,
                                    )
                                });
                            let vaddr_ok = if !*idxen && !*offen {
                                true
                            } else if let Operand::Vector { reg, dwords } = *addr {
                                let hi = reg.saturating_add(dwords);
                                let read: Vec<Value> = inst
                                    .reads
                                    .iter()
                                    .filter(|r| matches!(r.0, Reg::V(x) if x >= reg && x < hi))
                                    .map(|r| r.1)
                                    .collect();
                                !read.is_empty() && read.iter().all(|x| same.contains(x))
                            } else {
                                false
                            };
                            let rsrc_range = match *rsrc {
                                Operand::Scalar { code, .. } if desc_ok => {
                                    Some((code, code.saturating_add(4)))
                                }
                                _ => None,
                            };
                            let is_addr_v = |vr: u8| {
                                (*idxen || *offen)
                                    && matches!(*addr, Operand::Vector { reg, dwords } if vr >= reg && vr < reg.saturating_add(dwords))
                            };
                            let reads_ok = inst.reads.iter().all(|&(r, rv)| match r {
                                Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                                Reg::S(c)
                                    if rsrc_range.is_some_and(|(lo, hi)| c >= lo && c < hi) =>
                                {
                                    true
                                }
                                Reg::S(_) | Reg::Scc => {
                                    !is_mask(rv) && scalar_uniform.contains(&rv)
                                }
                                Reg::V(vr) => {
                                    if is_addr_v(vr) {
                                        same.contains(&rv)
                                    } else if !name.contains("_d16")
                                        && inst.writes.iter().any(|w| w.0 == Reg::V(vr))
                                    {
                                        true
                                    } else {
                                        same.contains(&rv)
                                    }
                                }
                            });
                            if desc_ok && vaddr_ok && reads_ok {
                                for &(r, w) in &inst.writes {
                                    if matches!(r, Reg::V(_))
                                        && !self.bad.contains_key(&w)
                                        && same.insert(w)
                                    {
                                        changed = true;
                                    }
                                }
                            }
                        }
                        Fields::Valu(v)
                            if st.guards[b][i].is_none()
                                && v.dpp.is_none()
                                && v.sdwa.is_none()
                                && !name.starts_with("v_mbcnt")
                                && !name.starts_with("v_cmpx")
                                && !name.contains("lane")
                                && !name.starts_with("v_movrel")
                                && !name.starts_with("v_swap") =>
                        {
                            let all_vsrc_defined = v.src.iter().all(|op| match *op {
                                Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).is_some(),
                                _ => true,
                            });
                            let full_overwrite_dst = !name.starts_with("v_fmac")
                                && !name.starts_with("v_mac")
                                && !name.starts_with("v_dot")
                                && !name.starts_with("v_fma_mix")
                                && !name.ends_with("_f16")
                                && !name.ends_with("_u16")
                                && !name.ends_with("_i16")
                                && !name.ends_with("_b16")
                                && !name.contains("_hi_");
                            let is_kept_v = |vr: u8| {
                                full_overwrite_dst
                                    && inst.writes.iter().any(|w| w.0 == Reg::V(vr))
                                    && !v.src.iter().any(|op| {
                                        matches!(*op, Operand::Vector { reg, dwords } if vr >= reg && vr < reg.saturating_add(dwords))
                                    })
                            };
                            let reads_ok = all_vsrc_defined
                                && inst.reads.iter().all(|&(r, rv)| match r {
                                    Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                                    Reg::V(vr) if is_kept_v(vr) => true,
                                    Reg::V(_) => same.contains(&rv),
                                    Reg::S(_) | Reg::Scc => {
                                        if is_mask(rv) {
                                            same.contains(&rv)
                                        } else {
                                            scalar_uniform.contains(&rv)
                                        }
                                    }
                                });
                            if reads_ok {
                                if native_w32
                                    && name.starts_with("v_cmp_")
                                    && let Some(Operand::Scalar { code, .. }) = v.dst
                                    && let Some(lo) = inst.write(Reg::S(code))
                                    && !self.bad.contains_key(&lo)
                                    && uniform_cmps.insert(lo)
                                {
                                    changed = true;
                                }
                                for &(r, w) in &inst.writes {
                                    if r != Reg::Scc && !self.bad.contains_key(&w) && same.insert(w)
                                    {
                                        changed = true;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        // Optimistic greatest-fixed-point refinement to prove uniform loop-carried
        // induction phis (`phi(init, phi + step)`) and mutual cycles that bottom-up
        // propagation cannot bootstrap.
        let mut opt_s = scalar_uniform.clone();
        let mut opt_v = same.clone();
        let mut opt_cmp = uniform_cmps.clone();
        let mut cand_phis: Vec<(usize, usize)> = Vec::new();
        let mut cand_insts: Vec<(usize, usize)> = Vec::new();
        let mut block_rpreds: Vec<Vec<usize>> = vec![Vec::new(); p.blocks.len()];
        for &b in order {
            if let Some(a) = all.as_deref()
                && !a.get(b).copied().unwrap_or(false)
            {
                continue;
            }
            let block = &p.blocks[b];
            block_rpreds[b] = block
                .preds
                .iter()
                .enumerate()
                .filter(|&(_, &q)| self.block.get(q).copied().flatten().is_some())
                .map(|(n, _)| n)
                .collect();
            for (pi, phi) in block.phis.iter().enumerate() {
                if self.bad.contains_key(&phi.value) {
                    continue;
                }
                match phi.reg {
                    Reg::S(_) | Reg::Scc if !is_mask(phi.value) => {
                        if !scalar_uniform.contains(&phi.value) && opt_s.insert(phi.value) {
                            cand_phis.push((b, pi));
                        }
                    }
                    Reg::V(_) => {
                        if !same.contains(&phi.value) && opt_v.insert(phi.value) {
                            cand_phis.push((b, pi));
                        }
                    }
                    _ => {}
                }
            }
            let b_secs = self.sections.get(&b);
            for (i, inst) in block.insts.iter().enumerate() {
                if let Some((&s, sec)) =
                    b_secs.and_then(|m| m.iter().find(|&(&s, sec)| i >= s && i < sec.end))
                {
                    if i > s {
                        let mut added = false;
                        for &(r, w) in &inst.writes {
                            if !self.section_out.contains(&w) || self.bad.contains_key(&w) {
                                continue;
                            }
                            if matches!(sec.shapes.get(&w), Some(Shape::Value(_))) {
                                match r {
                                    Reg::V(_) if !same.contains(&w) => {
                                        added |= opt_v.insert(w);
                                    }
                                    Reg::S(_) | Reg::Scc
                                        if !is_mask(w) && !scalar_uniform.contains(&w) =>
                                    {
                                        added |= opt_s.insert(w);
                                    }
                                    _ => {}
                                }
                            }
                        }
                        if added {
                            cand_insts.push((b, i));
                        }
                    }
                    continue;
                }
                let name = inst.name();
                let mut added = false;
                match &inst.fields {
                    Fields::Sop { dst, src, .. }
                        if !name.starts_with("s_cbranch")
                            && !name.contains("sendmsg")
                            && !name.starts_with("s_getreg")
                            && !name.starts_with("s_setreg")
                            && !name.starts_with("s_memtime")
                            && !name.starts_with("s_memrealtime")
                            && !src
                                .iter()
                                .chain(dst.iter())
                                .any(|op| matches!(*op, Operand::Scalar { code: 124, .. })) =>
                    {
                        for &(r, w) in &inst.writes {
                            if matches!(r, Reg::S(_) | Reg::Scc)
                                && !is_mask(w)
                                && !self.bad.contains_key(&w)
                                && !res.waterfall.reads.contains(&w)
                                && !scalar_uniform.contains(&w)
                            {
                                added |= opt_s.insert(w);
                            }
                        }
                    }
                    Fields::Smem { cache, .. }
                        if !cache.glc
                            && !res.waterfall.loads.contains(&(b, i))
                            && !name.contains("store")
                            && !name.contains("atomic") =>
                    {
                        for &(r, w) in &inst.writes {
                            if matches!(r, Reg::S(_))
                                && !is_mask(w)
                                && !self.bad.contains_key(&w)
                                && !scalar_uniform.contains(&w)
                            {
                                added |= opt_s.insert(w);
                            }
                        }
                    }
                    Fields::Valu(v) if name == "v_readfirstlane_b32" => {
                        if let Some(&(Reg::S(_), w)) = inst.writes.first()
                            && !is_mask(w)
                            && !self.bad.contains_key(&w)
                            && !res.waterfall.reads.contains(&w)
                            && !scalar_uniform.contains(&w)
                        {
                            let src_v = match v.src.first() {
                                Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                                _ => None,
                            };
                            let local_alike = local_own_bits
                                && src_v.is_some_and(|x| self.own_bits.alike.contains(&x));
                            if !local_alike {
                                added |= opt_s.insert(w);
                            }
                        }
                    }
                    Fields::Buffer {
                        lds, tfe, cache, ..
                    } if st.guards[b][i].is_none()
                        && !*lds
                        && !*tfe
                        && !cache.glc
                        && (name.starts_with("buffer_load_")
                            || name.starts_with("tbuffer_load_"))
                        && !name.contains("atomic")
                        && !name.contains("store") =>
                    {
                        for &(r, w) in &inst.writes {
                            if matches!(r, Reg::V(_))
                                && !self.bad.contains_key(&w)
                                && !same.contains(&w)
                            {
                                added |= opt_v.insert(w);
                            }
                        }
                    }
                    Fields::Valu(v)
                        if st.guards[b][i].is_none()
                            && v.dpp.is_none()
                            && v.sdwa.is_none()
                            && !name.starts_with("v_mbcnt")
                            && !name.starts_with("v_cmpx")
                            && !name.contains("lane")
                            && !name.starts_with("v_movrel")
                            && !name.starts_with("v_swap") =>
                    {
                        let all_vsrc_defined = v.src.iter().all(|op| match *op {
                            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).is_some(),
                            _ => true,
                        });
                        if all_vsrc_defined {
                            if native_w32
                                && name.starts_with("v_cmp_")
                                && let Some(Operand::Scalar { code, .. }) = v.dst
                                && let Some(lo) = inst.write(Reg::S(code))
                                && !self.bad.contains_key(&lo)
                                && !uniform_cmps.contains(&lo)
                            {
                                added |= opt_cmp.insert(lo);
                            }
                            for &(r, w) in &inst.writes {
                                if r != Reg::Scc
                                    && !self.bad.contains_key(&w)
                                    && !same.contains(&w)
                                {
                                    added |= opt_v.insert(w);
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if added {
                    cand_insts.push((b, i));
                }
            }
        }
        let mut pruned = !cand_phis.is_empty() || !cand_insts.is_empty();
        while pruned {
            pruned = false;
            for &(b, pi) in &cand_phis {
                let block = &p.blocks[b];
                let phi = &block.phis[pi];
                let in_set = match phi.reg {
                    Reg::S(_) | Reg::Scc => opt_s.contains(&phi.value),
                    Reg::V(_) => opt_v.contains(&phi.value),
                };
                if !in_set {
                    continue;
                }
                let rpreds = &block_rpreds[b];
                let single_loop_hdr = rpreds.len() == 2
                    && {
                        let (q0, q1) = (block.preds[rpreds[0]], block.preds[rpreds[1]]);
                        self.dominates(b, q0) ^ self.dominates(b, q1)
                    };
                let whole = !rpreds.is_empty()
                    && if let Some(a) = all.as_deref() {
                        rpreds
                            .iter()
                            .all(|&n| a.get(block.preds[n]).copied().unwrap_or(false))
                    } else {
                        single_loop_hdr
                            || rpreds.iter().all(|&n| {
                                let q = block.preds[n];
                                st.reach[q] == st.reach[b]
                                    && match st.exits[q] {
                                        LaneExit::Jump(_) => true,
                                        LaneExit::Branch {
                                            when,
                                            taken,
                                            not_taken,
                                        } => {
                                            taken == not_taken
                                                || st.wide.contains(&q)
                                                || st.bools.support(when).iter().all(|atom| {
                                                    match *atom {
                                                        Atom::Uniform(uv) => opt_s.contains(&uv),
                                                        Atom::Lane(lv) => opt_cmp.contains(&lv),
                                                        _ => false,
                                                    }
                                                })
                                        }
                                        LaneExit::End | LaneExit::Indirect => false,
                                    }
                            })
                    };
                let ok = whole
                    && rpreds.iter().any(|&n| phi.args[n] != phi.value)
                    && rpreds.iter().all(|&n| match phi.reg {
                        Reg::S(_) | Reg::Scc => opt_s.contains(&phi.args[n]),
                        Reg::V(_) => opt_v.contains(&phi.args[n]),
                    });
                if !ok {
                    match phi.reg {
                        Reg::S(_) | Reg::Scc => {
                            opt_s.remove(&phi.value);
                        }
                        Reg::V(_) => {
                            opt_v.remove(&phi.value);
                        }
                    }
                    pruned = true;
                }
            }
            for &(b, i) in &cand_insts {
                let inst = &p.blocks[b].insts[i];
                if let Some((_, sec)) = self
                    .sections
                    .get(&b)
                    .and_then(|m| m.iter().find(|&(&s, sec)| i > s && i < sec.end))
                {
                    for &(r, w) in &inst.writes {
                        let Some(Shape::Value(v)) = sec.shapes.get(&w) else {
                            continue;
                        };
                        let ok = opt_v.contains(v) || opt_s.contains(v);
                        if !ok {
                            match r {
                                Reg::V(_) if !same.contains(&w) && opt_v.remove(&w) => {
                                    pruned = true;
                                }
                                Reg::S(_) | Reg::Scc
                                    if !scalar_uniform.contains(&w) && opt_s.remove(&w) =>
                                {
                                    pruned = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    continue;
                }
                let still_live = inst.writes.iter().any(|&(r, w)| match r {
                    Reg::S(_) | Reg::Scc => {
                        (!scalar_uniform.contains(&w) && opt_s.contains(&w))
                            || (!uniform_cmps.contains(&w) && opt_cmp.contains(&w))
                            || (!same.contains(&w) && opt_v.contains(&w))
                    }
                    Reg::V(_) => !same.contains(&w) && opt_v.contains(&w),
                });
                if !still_live {
                    continue;
                }
                let name = inst.name();
                let ok = match &inst.fields {
                    Fields::Sop { .. } => inst.reads.iter().all(|&(r, rv)| match r {
                        Reg::S(_) | Reg::Scc => {
                            if is_mask(rv) {
                                self.def_block.get(&rv).is_none_or(|&db| {
                                    all.as_deref()
                                        .is_none_or(|a| a.get(db).copied().unwrap_or(false))
                                })
                            } else {
                                opt_s.contains(&rv)
                            }
                        }
                        Reg::V(_) => false,
                    }),
                    Fields::Smem { base, .. } => {
                        let is_buf = name.starts_with("s_buffer_load");
                        let desc_ok = !is_buf
                            || self.descriptors.get(&((b, i), false)).is_some_and(|src| {
                                source_is_wave64_uniform(
                                    src,
                                    p,
                                    st,
                                    all.as_deref(),
                                    res,
                                    &self.scalar,
                                    &opt_s,
                                    &self.block,
                                )
                            });
                        let addr_ok = self.scalar.get(&(b, i)).is_none_or(|addr| {
                            addr.dynamic.is_none_or(|dv| opt_s.contains(&dv))
                        });
                        let skip_base = match *base {
                            Operand::Scalar { code, .. } if is_buf && desc_ok => {
                                Some((code, code.saturating_add(4)))
                            }
                            Operand::Scalar { code, .. }
                                if !is_buf
                                    && self
                                        .scalar
                                        .get(&(b, i))
                                        .is_some_and(|a| a.param != crate::resource::MEMORY) =>
                            {
                                Some((code, code.saturating_add(2)))
                            }
                            _ => None,
                        };
                        let reads_ok = inst.reads.iter().all(|&(r, rv)| match r {
                            Reg::S(c) if skip_base.is_some_and(|(lo, hi)| c >= lo && c < hi) => {
                                true
                            }
                            Reg::S(_) | Reg::Scc => !is_mask(rv) && opt_s.contains(&rv),
                            Reg::V(_) => false,
                        });
                        desc_ok && addr_ok && reads_ok
                    }
                    Fields::Valu(v) if name == "v_readfirstlane_b32" => {
                        let src_v = match v.src.first() {
                            Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)),
                            _ => None,
                        };
                        !native_w32
                            || src_v.is_none_or(|x| {
                                opt_v.contains(&x) || self.own_bits.alike.contains(&x)
                            })
                    }
                    Fields::Buffer {
                        addr,
                        rsrc,
                        idxen,
                        offen,
                        ..
                    } => {
                        let desc_ok =
                            self.descriptors.get(&((b, i), false)).is_some_and(|src| {
                                source_is_wave64_uniform(
                                    src,
                                    p,
                                    st,
                                    all.as_deref(),
                                    res,
                                    &self.scalar,
                                    &opt_s,
                                    &self.block,
                                )
                            });
                        let vaddr_ok = if !*idxen && !*offen {
                            true
                        } else if let Operand::Vector { reg, dwords } = *addr {
                            let hi = reg.saturating_add(dwords);
                            let read: Vec<Value> = inst
                                .reads
                                .iter()
                                .filter(|r| matches!(r.0, Reg::V(x) if x >= reg && x < hi))
                                .map(|r| r.1)
                                .collect();
                            !read.is_empty() && read.iter().all(|x| opt_v.contains(x))
                        } else {
                            false
                        };
                        let rsrc_range = match *rsrc {
                            Operand::Scalar { code, .. } if desc_ok => {
                                Some((code, code.saturating_add(4)))
                            }
                            _ => None,
                        };
                        let is_addr_v = |vr: u8| {
                            (*idxen || *offen)
                                && matches!(*addr, Operand::Vector { reg, dwords } if vr >= reg && vr < reg.saturating_add(dwords))
                        };
                        let reads_ok = inst.reads.iter().all(|&(r, rv)| match r {
                            Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                            Reg::S(c)
                                if rsrc_range.is_some_and(|(lo, hi)| c >= lo && c < hi) =>
                            {
                                true
                            }
                            Reg::S(_) | Reg::Scc => !is_mask(rv) && opt_s.contains(&rv),
                            Reg::V(vr) => {
                                if is_addr_v(vr) {
                                    opt_v.contains(&rv)
                                } else if !name.contains("_d16")
                                    && inst.writes.iter().any(|w| w.0 == Reg::V(vr))
                                {
                                    true
                                } else {
                                    opt_v.contains(&rv)
                                }
                            }
                        });
                        desc_ok && vaddr_ok && reads_ok
                    }
                    Fields::Valu(v) => {
                        let full_overwrite_dst = !name.starts_with("v_fmac")
                            && !name.starts_with("v_mac")
                            && !name.starts_with("v_dot")
                            && !name.starts_with("v_fma_mix")
                            && !name.ends_with("_f16")
                            && !name.ends_with("_u16")
                            && !name.ends_with("_i16")
                            && !name.ends_with("_b16")
                            && !name.contains("_hi_");
                        let is_kept_v = |vr: u8| {
                            full_overwrite_dst
                                && inst.writes.iter().any(|w| w.0 == Reg::V(vr))
                                && !v.src.iter().any(|op| {
                                    matches!(*op, Operand::Vector { reg, dwords } if vr >= reg && vr < reg.saturating_add(dwords))
                                })
                        };
                        inst.reads.iter().all(|&(r, rv)| match r {
                            Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                            Reg::V(vr) if is_kept_v(vr) => true,
                            Reg::V(_) => opt_v.contains(&rv),
                            Reg::S(_) | Reg::Scc => {
                                if is_mask(rv) {
                                    opt_v.contains(&rv)
                                } else {
                                    opt_s.contains(&rv)
                                }
                            }
                        })
                    }
                    _ => false,
                };
                if !ok {
                    for &(_, w) in &inst.writes {
                        if !scalar_uniform.contains(&w) && opt_s.remove(&w) {
                            pruned = true;
                        }
                        if !same.contains(&w) && opt_v.remove(&w) {
                            pruned = true;
                        }
                        if !uniform_cmps.contains(&w) && opt_cmp.remove(&w) {
                            pruned = true;
                        }
                    }
                }
            }
        }
        self.scalar_uniform = opt_s;
        self.uniform = opt_v;
    }

    /// Precomputes (1) per-block wave-non-empty guards (`known_some`) from dominating
    /// wave-wide and `scc_some` branch edges, (2) unconditionally uniform `v_cmp`
    /// lane atoms (`uniform_lane_atoms`), (3) VGPR values / phis that hold an
    /// unconditional wave64-uniform value on all lanes where their guard holds
    /// (`guarded_uniform_plan`), and (4) 32-bit `v_cmp` results guarded-uniform
    /// under a guard (`guarded_uniform_cmp_plan`).
    fn compute_known_some_and_guarded_uniform(&mut self, order: &[usize]) {
        let Some(all) = self
            .group_any_lds
            .as_ref()
            .map(|(_, all, _)| all.clone())
            .or_else(|| {
                self.exchange
                    .as_ref()
                    .filter(|e| !e.small && !self.local && !self.s.pixel && !self.half_waves)
                    .map(|e| e.all.clone())
            })
        else {
            return;
        };
        let p = self.x.p;
        let st = self.x.st;
        let n_blocks = p.blocks.len();
        let mut edge_some: HashMap<(usize, usize), Vec<(Bool, bool)>> = HashMap::new();
        let mut push_edge = |from: usize, to: usize, fact: (Bool, bool)| {
            if self.block.get(to).copied().flatten().is_some() {
                let v = edge_some.entry((from, to)).or_default();
                if !v.contains(&fact) {
                    v.push(fact);
                }
            }
        };
        let mut bcnt1_sccs: HashMap<Value, Bool> = HashMap::new();
        for &b in order {
            for inst in &p.blocks[b].insts {
                if let Some(m) = bcnt1_mask(inst, st)
                    && let Some(scc) = inst.write(Reg::Scc)
                {
                    bcnt1_sccs.insert(scc, m);
                }
            }
        }
        let scc_any_mask = |scc: Value| -> Option<Bool> {
            st.scc_some
                .get(&scc)
                .copied()
                .or_else(|| bcnt1_sccs.get(&scc).copied())
        };
        for &q in order {
            let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = st.exits[q]
            else {
                continue;
            };
            if taken == not_taken {
                continue;
            }
            if st.wide.contains(&q) {
                let Some(any) = st.wave_any.get(q).copied().flatten() else {
                    continue;
                };
                if any {
                    push_edge(q, taken, (self.canonical_bool(when), true));
                } else {
                    push_edge(q, taken, (self.canonical_bool(when), true));
                    push_edge(q, not_taken, (self.canonical_bool(when), false));
                }
            } else {
                // Non-wide scalar branch on `scc_some` (e.g. `s_and_saveexec_b64` +
                // `s_cbranch_scc0/1`): `scc == true` proves `waveAnyTrue(st.scc_some[scc])`.
                match st.bools.node(when) {
                    Some((Atom::Uniform(scc), Bool::FALSE, Bool::TRUE)) => {
                        if let Some(m) = scc_any_mask(scc) {
                            push_edge(q, taken, (self.canonical_bool(m), true));
                        }
                    }
                    Some((Atom::Uniform(scc), Bool::TRUE, Bool::FALSE)) => {
                        if let Some(m) = scc_any_mask(scc) {
                            push_edge(q, not_taken, (self.canonical_bool(m), true));
                        }
                    }
                    _ => {
                        let (factors, _) = st.bools.factor_and(when, |a, _| {
                            matches!(a, Atom::Uniform(v) if scc_any_mask(v).is_some())
                        });
                        for (a, expect_true) in factors {
                            if expect_true
                                && let Atom::Uniform(scc) = a
                                && let Some(m) = scc_any_mask(scc)
                            {
                                push_edge(q, taken, (self.canonical_bool(m), true));
                            }
                        }
                    }
                }
            }
        }
        // Index every `Atom::Phi(id)` single-atom `Bool` node appearing in `st` so multi-pred
        // loop headers and merges can propagate `known_some` through `Atom::Phi`.
        let mut phi_bools: HashMap<Value, Bool> = HashMap::new();
        let mut record_phi_bool = |b: Bool| {
            if let Some((Atom::Phi(id), Bool::FALSE, Bool::TRUE)) = st.bools.node(b) {
                phi_bools.entry(id).or_insert(b);
            }
        };
        for &m in st.masks.values() {
            record_phi_bool(m);
        }
        for &r in &st.reach {
            record_phi_bool(r);
        }
        for gs in &st.guards {
            for &g in gs.iter().flatten() {
                record_phi_bool(g);
            }
        }
        for e in &st.exits {
            if let LaneExit::Branch { when, .. } = *e {
                record_phi_bool(when);
            }
        }
        for edges in st.phi_masks.values() {
            for &m in edges {
                record_phi_bool(m);
            }
        }
        let mut phis_by_block: Vec<Vec<(Value, Bool)>> = vec![Vec::new(); n_blocks];
        for (&id, &pb) in &phi_bools {
            if st.phi_masks.contains_key(&id)
                && let Some(&(blk, _)) = self.phi_at.get(&id)
                && blk < n_blocks
            {
                phis_by_block[blk].push((id, self.canonical_bool(pb)));
            }
        }
        for list in &mut phis_by_block {
            list.sort_unstable_by_key(|&(id, _)| id.0);
        }
        // Inductive lane-mask implication `p_sub => p_sup` between sibling `Atom::Phi`s
        // at the same block `b` (e.g. saved mask phi tracking `EXEC` phi in a loop).
        let mut phi_implies: Vec<(usize, Bool, Bool)> = Vec::new();
        for (pb, list) in phis_by_block.iter().enumerate() {
            if list.len() < 2 {
                continue;
            }
            let rpreds: Vec<usize> = p.blocks[pb]
                .preds
                .iter()
                .enumerate()
                .filter(|&(_, &q)| self.block.get(q).copied().flatten().is_some())
                .map(|(n, _)| n)
                .collect();
            if rpreds.is_empty() {
                continue;
            }
            for &(id_sub, b_sub) in list {
                let Some(e_sub) = st.phi_masks.get(&id_sub) else {
                    continue;
                };
                for &(id_sup, b_sup) in list {
                    if b_sub == b_sup {
                        continue;
                    }
                    let Some(e_sup) = st.phi_masks.get(&id_sup) else {
                        continue;
                    };
                    let ok = rpreds.iter().all(|&n| {
                        let (Some(&asub), Some(&asup)) = (e_sub.get(n), e_sup.get(n)) else {
                            return false;
                        };
                        let asub = self.canonical_bool(asub);
                        let asup = self.canonical_bool(asup);
                        !st.bools.meet(&[(asub, true), (asup, false), (b_sub, false)])
                            && !st.bools.meet(&[(asub, true), (asup, false), (b_sup, true)])
                    });
                    if ok {
                        phi_implies.push((pb, b_sub, b_sup));
                    }
                }
            }
        }
        let edge_proves = |from: usize,
                           ks_from: &[(Bool, bool)],
                           ef: Option<&Vec<(Bool, bool)>>,
                           goal: Bool,
                           goal_expect: bool|
         -> bool {
            let goal = self.canonical_bool(goal);
            if goal_expect && goal == Bool::TRUE {
                return true;
            }
            if !goal_expect && goal == Bool::FALSE {
                return true;
            }
            ks_from.iter().chain(ef.into_iter().flatten()).any(|&(k, expect)| {
                if !st.bools.meet(&[(k, expect), (goal, !goal_expect)]) {
                    return true;
                }
                phi_implies.iter().any(|&(pb, p_sub, p_sup)| {
                    self.dominates(pb, from)
                        && !st.bools.meet(&[(k, expect), (goal, !goal_expect), (p_sub, false)])
                        && !st.bools.meet(&[(k, expect), (goal, !goal_expect), (p_sup, true)])
                })
            })
        };
        let mut known_some: Vec<Vec<(Bool, bool)>> = vec![Vec::new(); n_blocks];
        let mut ks_changed = true;
        while ks_changed {
            ks_changed = false;
            for &b in order {
                if b != self.entry_ir && self.idom[b] != usize::MAX && self.idom[b] != b {
                    let dom = known_some[self.idom[b]].clone();
                    for k in dom {
                        if !known_some[b].contains(&k) {
                            known_some[b].push(k);
                            ks_changed = true;
                        }
                    }
                }
                let rpreds: Vec<(usize, usize)> = p.blocks[b]
                    .preds
                    .iter()
                    .enumerate()
                    .filter(|&(_, &q)| self.block.get(q).copied().flatten().is_some())
                    .map(|(n, &q)| (n, q))
                    .collect();
                if rpreds.is_empty() {
                    continue;
                }
                if rpreds.len() == 1 {
                    let q = rpreds[0].1;
                    if let Some(ef) = edge_some.get(&(q, b)) {
                        for &k in ef {
                            if !known_some[b].contains(&k) {
                                known_some[b].push(k);
                                ks_changed = true;
                            }
                        }
                    }
                } else {
                    // Multi-pred merge / loop header: a dominating fact proven on every
                    // reachable non-self incoming edge holds on entry to `b`.
                    let first_q = rpreds
                        .iter()
                        .map(|&(_, q)| q)
                        .find(|&q| q != b && !self.dominates(b, q))
                        .unwrap_or(rpreds[0].1);
                    let mut cands: Vec<(Bool, bool)> = known_some[first_q].clone();
                    if let Some(ef) = edge_some.get(&(first_q, b)) {
                        for &k in ef {
                            if !cands.contains(&k) {
                                cands.push(k);
                            }
                        }
                    }
                    for &(k, expect) in &cands {
                        if known_some[b].contains(&(k, expect))
                            || !self.bool_strictly_dominates(k, b)
                        {
                            continue;
                        }
                        if rpreds.iter().all(|&(_, q)| {
                            q == b
                                || edge_proves(q, &known_some[q], edge_some.get(&(q, b)), k, expect)
                        }) {
                            known_some[b].push((k, expect));
                            ks_changed = true;
                        }
                    }
                }
                // Propagate `known_some` through `Atom::Phi` defined at `b`: if every
                // reachable non-self incoming edge proves its phi-arg mask is non-empty,
                // the phi mask itself is non-empty on entry to `b`.
                for &(id, phi_b) in &phis_by_block[b] {
                    if known_some[b].contains(&(phi_b, true)) {
                        continue;
                    }
                    let Some(edges) = st.phi_masks.get(&id) else {
                        continue;
                    };
                    let mut saw_non_self = false;
                    let all_ok = rpreds.iter().all(|&(n, q)| {
                        let Some(&arg) = edges.get(n) else {
                            return false;
                        };
                        let arg = self.canonical_bool(arg);
                        if arg == phi_b {
                            return true;
                        }
                        saw_non_self = true;
                        edge_proves(q, &known_some[q], edge_some.get(&(q, b)), arg, true)
                    });
                    if saw_non_self && all_ok {
                        known_some[b].push((phi_b, true));
                        ks_changed = true;
                    }
                }
            }
        }
        self.known_some = known_some;

        // Collect unconditionally wave64-uniform `v_cmp` lane atoms (ignoring `EXEC`
        // guard since `Atom::Lane` represents the unguarded comparison outcome).
        let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
        let is_uniform_scalar = |v: Value| {
            !is_mask(v) && self.scalar_uniform.contains(&v) && !self.bad.contains_key(&v)
        };
        let mut uniform_lane_atoms: HashSet<Value> = HashSet::new();
        for &b in order {
            if !all.get(b).copied().unwrap_or(false) {
                continue;
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if self.is_in_section(b, i)
                    || self
                        .split_lds
                        .as_ref()
                        .is_some_and(|pl| pl.before_inst.contains(&(b, i)))
                {
                    continue;
                }
                let name = inst.name();
                if !name.starts_with("v_cmp_") {
                    continue;
                }
                let Fields::Valu(v) = &inst.fields else {
                    continue;
                };
                if v.dpp.is_some() || v.sdwa.is_some() {
                    continue;
                }
                let Some(Operand::Scalar { code, .. }) = v.dst else {
                    continue;
                };
                let Some(lo) = inst.write(Reg::S(code)) else {
                    continue;
                };
                if self.bad.contains_key(&lo) {
                    continue;
                }
                let all_reads_uniform = inst.reads.iter().all(|&(r, rv)| match r {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                    Reg::V(_) => self.uniform.contains(&rv) && !self.bad.contains_key(&rv),
                    Reg::S(_) | Reg::Scc => is_uniform_scalar(rv),
                });
                let all_vsrc_defined = v.src.iter().all(|op| match *op {
                    Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).is_some(),
                    _ => true,
                });
                if all_reads_uniform && all_vsrc_defined {
                    uniform_lane_atoms.insert(lo);
                }
            }
        }
        self.uniform_lane_atoms = uniform_lane_atoms;

        let is_uniform_mask = |v: Value| {
            self.uniform.contains(&v)
                || st.masks.get(&v).is_some_and(|&mb| {
                    st.bools.support(mb).iter().all(|a| match *a {
                        Atom::Uniform(uv) => self.scalar_uniform.contains(&uv),
                        Atom::Lane(lv) => self.uniform_lane_atoms.contains(&lv),
                        _ => false,
                    })
                })
        };
        let implies = |a: Bool, b: Bool| -> bool {
            let (a, b) = (self.canonical_bool(a), self.canonical_bool(b));
            b == Bool::TRUE || a == b || !st.bools.meet(&[(a, true), (b, false)])
        };

        // Monotone fixed-point over guarded 32-bit VALUs and VGPR phis in all-lanes blocks.
        let mut plan: HashMap<Value, Bool> = HashMap::new();
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order {
                if !all.get(b).copied().unwrap_or(false) {
                    continue;
                }
                let reachable_preds: Vec<usize> = p.blocks[b]
                    .preds
                    .iter()
                    .enumerate()
                    .filter(|&(_, &q)| self.block[q].is_some())
                    .map(|(n, _)| n)
                    .collect();
                if !reachable_preds.is_empty()
                    && reachable_preds
                        .iter()
                        .all(|&n| all.get(p.blocks[b].preds[n]).copied().unwrap_or(false))
                {
                    for phi in &p.blocks[b].phis {
                        if !matches!(phi.reg, Reg::V(_))
                            || self.bad.contains_key(&phi.value)
                            || self.uniform.contains(&phi.value)
                            || plan.contains_key(&phi.value)
                        {
                            continue;
                        }
                        let mut guards: Vec<Bool> = Vec::new();
                        let mut ok = true;
                        for &n in &reachable_preds {
                            let arg = phi.args[n];
                            if arg == phi.value {
                                continue;
                            }
                            if self.uniform.contains(&arg) && !self.bad.contains_key(&arg) {
                                guards.push(Bool::TRUE);
                            } else if let Some(&ga) = plan.get(&arg) {
                                guards.push(ga);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok || guards.is_empty() {
                            continue;
                        }
                        let cand = guards
                            .iter()
                            .copied()
                            .find(|&g| {
                                g != Bool::TRUE
                                    && self.bool_strictly_dominates(g, b)
                                    && guards.iter().all(|&ga| implies(g, ga))
                            })
                            .or_else(|| {
                                guards
                                    .iter()
                                    .all(|&ga| ga == Bool::TRUE)
                                    .then_some(Bool::TRUE)
                            });
                        if let Some(g_phi) = cand {
                            plan.insert(phi.value, g_phi);
                            changed = true;
                        }
                    }
                }
                for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                    let Some(g) = st.guards[b][i] else {
                        continue;
                    };
                    if g == Bool::TRUE || g == Bool::FALSE {
                        continue;
                    }
                    if self.is_in_section(b, i)
                        || self
                            .split_lds
                            .as_ref()
                            .is_some_and(|pl| pl.before_inst.contains(&(b, i)))
                    {
                        continue;
                    }
                    let Fields::Valu(v) = &inst.fields else {
                        continue;
                    };
                    let name = inst.name();
                    // Exclude implicit-accumulator, partial-dst/16-bit, M0-relative,
                    // packed, 64-bit, cross-lane, compare, and interpolation VALUs.
                    if v.dpp.is_some()
                        || v.sdwa.is_some()
                        || name.starts_with("v_mbcnt")
                        || name.starts_with("v_cmp")
                        || name.starts_with("v_interp")
                        || name.starts_with("v_fmac")
                        || name.starts_with("v_mac")
                        || name.starts_with("v_dot")
                        || name.starts_with("v_fma_mix")
                        || name.starts_with("v_movrel")
                        || name.starts_with("v_swap")
                        || name.starts_with("v_pk_")
                        || name.starts_with("v_cvt_f16_")
                        || name.starts_with("v_cvt_u16_")
                        || name.starts_with("v_cvt_i16_")
                        || name.starts_with("v_cvt_norm_")
                        || name.starts_with("v_cvt_pk")
                        || name.contains("lane")
                        || name.contains("_b64")
                        || name.contains("_i64")
                        || name.contains("_u64")
                        || name.contains("_f64")
                        || name.ends_with("_f16")
                        || name.ends_with("_u16")
                        || name.ends_with("_i16")
                        || name.ends_with("_b16")
                        || name.contains("_hi_")
                    {
                        continue;
                    }
                    let [(Reg::V(dst_reg), w)] = inst.writes[..] else {
                        continue;
                    };
                    if self.bad.contains_key(&w)
                        || self.uniform.contains(&w)
                        || plan.contains_key(&w)
                    {
                        continue;
                    }
                    let dst_also_src = v
                        .src
                        .iter()
                        .any(|op| matches!(*op, Operand::Vector { reg, .. } if reg == dst_reg));
                    let all_vsrc_defined = v.src.iter().all(|op| match *op {
                        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).is_some(),
                        Operand::Const(_) | Operand::Literal(_) | Operand::Scalar { .. } => true,
                        _ => false,
                    });
                    if !all_vsrc_defined {
                        continue;
                    }
                    let reads_ok = inst.reads.iter().all(|&(r, rv)| match r {
                        Reg::S(c) if c == EXEC || c == EXEC + 1 => true,
                        Reg::V(reg) if reg == dst_reg && !dst_also_src => true,
                        Reg::V(_) => {
                            !self.bad.contains_key(&rv)
                                && (self.uniform.contains(&rv)
                                    || plan.get(&rv).is_some_and(|&grv| implies(g, grv)))
                        }
                        Reg::S(_) | Reg::Scc => {
                            if is_mask(rv) {
                                is_uniform_mask(rv)
                            } else {
                                is_uniform_scalar(rv)
                            }
                        }
                    });
                    if reads_ok {
                        plan.insert(w, g);
                        changed = true;
                    }
                }
            }
        }
        // Collect 32-bit integer `v_cmp_*_u32/i32` comparisons whose operands are
        // uniform or guarded-uniform (with at least one guarded-uniform VGPR).
        let mut cmp_plan: HashMap<Value, Bool> = HashMap::new();
        for &b in order {
            if !all.get(b).copied().unwrap_or(false) {
                continue;
            }
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if self.is_in_section(b, i)
                    || self
                        .split_lds
                        .as_ref()
                        .is_some_and(|pl| pl.before_inst.contains(&(b, i)))
                {
                    continue;
                }
                let name = inst.name();
                if !name.starts_with("v_cmp_")
                    || !(name.ends_with("_u32") || name.ends_with("_i32"))
                {
                    continue;
                }
                let Fields::Valu(v) = &inst.fields else {
                    continue;
                };
                if v.dpp.is_some() || v.sdwa.is_some() || v.src.len() != 2 {
                    continue;
                }
                let Some(Operand::Scalar { code, .. }) = v.dst else {
                    continue;
                };
                let Some(lo) = inst.write(Reg::S(code)) else {
                    continue;
                };
                if self.bad.contains_key(&lo) || self.uniform_lane_atoms.contains(&lo) {
                    continue;
                }
                let all_vsrc_defined = v.src.iter().all(|op| match *op {
                    Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).is_some(),
                    Operand::Const(_) | Operand::Literal(_) | Operand::Scalar { .. } => true,
                    _ => false,
                });
                if !all_vsrc_defined {
                    continue;
                }
                let mut guards: Vec<Bool> = Vec::new();
                let mut ok = true;
                for &(r, rv) in &inst.reads {
                    match r {
                        Reg::S(c) if c == EXEC || c == EXEC + 1 => {}
                        Reg::V(_) => {
                            if self.uniform.contains(&rv) && !self.bad.contains_key(&rv) {
                                guards.push(Bool::TRUE);
                            } else if let Some(&grv) = plan.get(&rv) {
                                guards.push(grv);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        Reg::S(_) | Reg::Scc => {
                            if !is_uniform_scalar(rv) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if !ok || guards.is_empty() {
                    continue;
                }
                if let Some(g_cmp) = guards
                    .iter()
                    .copied()
                    .find(|&g| g != Bool::TRUE && guards.iter().all(|&ga| implies(g, ga)))
                {
                    cmp_plan.insert(lo, g_cmp);
                }
            }
        }
        self.guarded_uniform_plan = plan;
        self.guarded_uniform_cmp_plan = cmp_plan;
    }

    /// Whether at least one lane of the 64-lane console wave is proven to satisfy
    /// `g` on entry to IR block `b` via dominating wave-wide or `scc_some` edges.
    fn is_known_some(&self, b: usize, g: Bool) -> bool {
        let g = self.canonical_bool(g);
        if g == Bool::TRUE {
            return true;
        }
        let st = self.x.st;
        self.known_some.get(b).is_some_and(|ks| {
            ks.iter()
                .any(|&(k, expect)| !st.bools.meet(&[(k, expect), (g, false)]))
        })
    }

    /// Whether every guarded-uniform VGPR source operand of `inst` already has its
    /// unconditional wave64-uniform mirror recorded in [`Self::guarded_uniform_val`].
    fn guarded_uniform_inputs_ready(&self, inst: &Inst) -> bool {
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        v.src.iter().all(|op| match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).is_some_and(|rv| {
                self.uniform.contains(&rv) || self.guarded_uniform_val.contains_key(&rv)
            }),
            _ => true,
        })
    }

    /// If `src_val` is proven wave64-uniform on all active lanes at `(b, i)` and at
    /// least one lane of the 64-lane console wave is proven active (`known_some`),
    /// returns its unconditional wave64-uniform DXIL `i32` value (avoiding any
    /// cross-half LDS exchange barrier in `v_readfirstlane_b32`).
    fn guarded_uniform_for_rfl(&self, b: usize, i: usize, src_val: Value) -> Option<V> {
        if self.local
            || self.s.pixel
            || self.half_waves
            || !self.exchange.as_ref().is_some_and(|e| !e.small)
            || !self.all_lanes(b)
        {
            return None;
        }
        let &g_src = self.guarded_uniform_plan.get(&src_val)?;
        let &u_dxil = self.guarded_uniform_val.get(&src_val)?;
        let st = self.x.st;
        let g_use = st.guards[b][i].unwrap_or(Bool::TRUE);
        let implies = |a: Bool, b: Bool| -> bool {
            let (a, b) = (self.canonical_bool(a), self.canonical_bool(b));
            b == Bool::TRUE || a == b || !st.bools.meet(&[(a, true), (b, false)])
        };
        if !implies(g_use, g_src) {
            return None;
        }
        self.is_known_some(b, g_use).then_some(u_dxil)
    }

    fn multi_wave_reject_reason(&self, order: &[usize]) -> Option<&'static str> {
        use super::wave::{Op as WaveOp, Shape};
        if !wave_agnostic_group_on()
            || wave_size_mode() != WaveSizeMode::Auto
            || super::group_sync() == 0
            || self.local
            || self.x.native.stage != HwStage::Cs
            || !self.x.native.wave64
            || self.s.mesh.is_some()
            || self.s.pixel
            || self.group_any_lds.is_some()
            || self.s.fixed_wave_lds
            || self.s.wave_size != Some(32)
            || !self.exchange.as_ref().is_some_and(|e| !e.small)
        {
            return Some("precondition");
        }
        let min_w = host_min_wave();
        if host_max_wave() != 32 || !(8..32).contains(&min_w) {
            return Some("host_wave");
        }
        let threads = self.s.threads?;
        if threads.iter().product::<u32>() != 64 {
            return Some("group!=64");
        }
        let max_waves = 64 / min_w;
        if 8192u32.saturating_sub(self.program_lds_dwords + 1) < 2 * max_waves {
            return Some("lds_limit");
        }
        let p = self.x.p;
        let st = self.x.st;
        if lane_constant_masks(st) {
            return Some("lane_const_mask");
        }
        for &wb in &st.wide {
            if !self.all_lanes(wb) {
                return Some("wide_not_all_lanes");
            }
            if st.wave_any.get(wb).copied().flatten().is_none() {
                return Some("wide_no_wave_any");
            }
        }
        let mut used_vals: HashSet<Value> = HashSet::new();
        for &b in order {
            for phi in &p.blocks[b].phis {
                used_vals.extend(phi.args.iter().copied());
            }
            for inst in &p.blocks[b].insts {
                used_vals.extend(inst.reads.iter().map(|&(_, rv)| rv));
            }
        }
        let quad_1d = threads[1] == 1 && threads[2] == 1;
        for &b in order {
            let b_secs = self.sections.get(&b);
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if let Some((&s, sec)) =
                    b_secs.and_then(|m| m.iter().find(|&(&s, sec)| i >= s && i < sec.end))
                {
                    if i == s {
                        for (&w, &shape) in &sec.shapes {
                            if !self.section_out.contains(&w) {
                                continue;
                            }
                            match shape {
                                Shape::K(_) | Shape::Value(_) | Shape::Masked(..) => {}
                                Shape::ActiveF64(..)
                                    if super::multi_wave_quad_on() && self.all_lanes(b) => {}
                                Shape::Active(op, _, _, _)
                                    if op != WaveOp::AddH
                                        && (self.all_lanes(b)
                                            || (op == WaveOp::Or
                                                && self.own_bits.totals.contains(&w))) => {}
                                _ => return Some("section_shape"),
                            }
                        }
                    }
                    continue;
                }
                let n = inst.name();
                if n.starts_with("v_mbcnt") {
                    return Some("v_mbcnt");
                }
                if n == "v_readlane_b32" {
                    return Some("v_readlane");
                }
                if n == "v_writelane_b32" {
                    return Some("v_writelane");
                }
                if n.starts_with("ds_permute")
                    || n.starts_with("ds_bpermute")
                    || n.contains("permute")
                    || n.starts_with("v_permlane")
                {
                    return Some("permute");
                }
                if n == "ds_swizzle_b32"
                    && let Fields::Ds { offset0, offset1, .. } = &inst.fields
                {
                    let offset = u32::from(*offset0) | (u32::from(*offset1) << 8);
                    let quad = offset & 0x8000 != 0
                        || (offset & 0x1C == 0x1C
                            && offset & 0x380 == 0
                            && ((offset >> 10) & 0x1F) < 4);
                    if !quad {
                        return Some("swizzle_non_quad");
                    }
                } else if n.starts_with("ds_swizzle") {
                    return Some("swizzle_other");
                }
                if let Fields::Valu(v) = &inst.fields {
                    if let Some(dpp) = v.dpp {
                        let is_quad = matches!(
                            dpp,
                            Dpp::Row {
                                ctrl: 0..=0xFF,
                                row_mask: 0xF,
                                bank_mask: 0xF,
                                ..
                            }
                        );
                        if !is_quad || (!quad_1d && !super::multi_wave_quad_on()) {
                            return Some("dpp");
                        }
                    }
                    if n == "v_cndmask_b32"
                        && matches!(
                            v.src.get(2),
                            Some(&Operand::Scalar { code, .. }) if inst
                                .read(Reg::S(code))
                                .is_some_and(|m| match st.masks.get(&m) {
                                    None => true,
                                    Some(&mb) => bool_has_lane_constant(st, mb),
                                })
                        )
                    {
                        return Some("cndmask");
                    }
                }
                if reads_mask_as_data(st, inst) {
                    if n != "s_bcnt1_i32_b64" || !self.all_lanes(b) {
                        return Some("mask_data");
                    }
                    let Fields::Sop { dst, .. } = &inst.fields else {
                        return Some("mask_data_sop");
                    };
                    let lo = match dst {
                        Some(Operand::Scalar { code, .. }) => inst.write(Reg::S(*code)),
                        _ => None,
                    };
                    let Some(scc) = inst.write(Reg::Scc) else {
                        return Some("mask_data_scc");
                    };
                    let Some(m) = st
                        .scc_some
                        .get(&scc)
                        .copied()
                        .or_else(|| bcnt1_mask(inst, st))
                    else {
                        return Some("mask_data_bcnt");
                    };
                    if lo.is_some_and(|v| used_vals.contains(&v)) || bool_has_lane_constant(st, m)
                    {
                        return Some("mask_data_used");
                    }
                }
            }
        }
        None
    }

    fn try_enable_multi_wave_exchange(&mut self, order: &[usize]) {
        if let Some(reason) = self.multi_wave_reject_reason(order) {
            if std::env::var_os("VICTORY_WAVE_WHY").is_some()
                && self.exchange.as_ref().is_some_and(|e| !e.small)
                && !self.local
            {
                eprintln!("MULTI-WAVE-REJECT: {reason}");
            }
            return;
        }
        let max_waves = 64 / host_min_wave().max(8);
        let rem = 8192u32.saturating_sub(self.program_lds_dwords + 1);
        let (bank_slots, num_banks) = if rem >= 24 * max_waves {
            (8, 3)
        } else if rem >= 12 * max_waves {
            (4, 3)
        } else if rem >= 8 * max_waves {
            (4, 2)
        } else if rem >= 4 * max_waves {
            (2, 2)
        } else {
            (2, 1)
        };
        let bank_stride = max_waves * bank_slots;
        let slot = self.program_lds_dwords;
        let Some(plan) = &mut self.exchange else {
            return;
        };
        plan.slot = slot;
        plan.multi_waves = max_waves;
        plan.bank_slots = bank_slots;
        plan.num_banks = num_banks;
        plan.bank_stride = bank_stride;
        self.s.lds_dwords = self.program_lds_dwords + num_banks * bank_stride;
        self.halves = Some(self.s.lds_dwords);
        self.s.lds_dwords += 1;
        self.s.wave_size = None;
    }

    /// Whether a `local=true` console Wave64 shader can omit `[WaveSize(32)]`
    /// and run at any host wave width (`SIMD8`/`16`/`32`) with dynamic
    /// `waveGetLaneCount()` stepping in `wave_base()` and wave-local masks/lanes.
    fn can_use_local_variable_wave(&self, order: &[usize]) -> bool {
        if !super::wave_unpin_on()
            || !wave_agnostic_group_on()
            || wave_size_mode() != WaveSizeMode::Auto
            || !self.local
            || self.x.native.stage != HwStage::Cs
            || !self.x.native.wave64
            || self.s.mesh.is_some()
            || self.s.pixel
            || self.s.fixed_wave_lds
            || self.s.wave_size != Some(32)
            || self.halves.is_none()
        {
            return false;
        }
        let min_w = host_min_wave();
        if host_max_wave() != 32 || !(8..32).contains(&min_w) {
            return false;
        }
        let p = self.x.p;
        let st = self.x.st;
        if lane_constant_masks(st) {
            return false;
        }
        for &b in order {
            let b_secs = self.sections.get(&b);
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if b_secs.is_some_and(|m| m.iter().any(|(&s, sec)| i >= s && i < sec.end)) {
                    continue;
                }
                let n = inst.name();
                if n == "v_writelane_b32"
                    || n.starts_with("ds_permute")
                    || n.starts_with("ds_bpermute")
                    || n.contains("permute")
                    || n.starts_with("v_permlane")
                {
                    return false;
                }
                if n == "v_readlane_b32"
                    && let Fields::Valu(v) = &inst.fields
                {
                    match v.src.get(1) {
                        Some(&Operand::Const(k)) => {
                            let val = if (128..=192).contains(&k) {
                                Some(u32::from(k - 128))
                            } else {
                                None
                            };
                            if val.is_none_or(|l| l >= min_w) {
                                return false;
                            }
                        }
                        Some(&Operand::Literal(l)) if l >= min_w => return false,
                        _ => {}
                    }
                }
                if n == "ds_swizzle_b32"
                    && let Fields::Ds { offset0, offset1, .. } = &inst.fields
                {
                    let offset = u32::from(*offset0) | (u32::from(*offset1) << 8);
                    let quad = offset & 0x8000 != 0
                        || (offset & 0x1C == 0x1C
                            && offset & 0x380 == 0
                            && ((offset >> 10) & 0x1F) < 4);
                    if !quad {
                        return false;
                    }
                } else if n.starts_with("ds_swizzle") {
                    return false;
                }
                if let Fields::Valu(v) = &inst.fields {
                    if let Some(dpp) = v.dpp {
                        let is_quad = matches!(
                            dpp,
                            Dpp::Row {
                                ctrl: 0..=0xFF,
                                row_mask: 0xF,
                                bank_mask: 0xF,
                                ..
                            }
                        );
                        if !is_quad {
                            return false;
                        }
                    }
                    if n == "v_cndmask_b32"
                        && matches!(
                            v.src.get(2),
                            Some(&Operand::Scalar { code, .. }) if inst
                                .read(Reg::S(code))
                                .is_some_and(|m| match st.masks.get(&m) {
                                    None => true,
                                    Some(&mb) => bool_has_lane_constant(st, mb),
                                })
                        )
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Whether a native Wave32 compute shader satisfies the exact HLSL wave-local
    /// allocation idiom (`wave_local`) with no fixed-wave LDS or cross-lane index
    /// assumptions, so `[WaveSize(32)]` can be omitted on SIMD8/16 hosts.
    fn can_use_w32_wave_local(&self, order: &[usize]) -> bool {
        if !super::wave_unpin_on()
            || !wave_agnostic_group_on()
            || wave_size_mode() != WaveSizeMode::Auto
            || host_min_wave() >= 32
            || host_min_wave() < 8
            || self.x.native.stage != HwStage::Cs
            || self.x.native.wave64
            || self.s.fixed_wave_lds
            || self.s.wave_size != Some(32)
            || self.exchange.is_some()
            || self.halves.is_some()
            || self.group_any_lds.is_some()
        {
            return false;
        }
        let p = self.x.p;
        let st = self.x.st;
        if lane_constant_masks(st) || !st.wide.is_empty() || wave_local(p, st).is_err() {
            return false;
        }
        for &b in order {
            let b_secs = self.sections.get(&b);
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if b_secs.is_some_and(|m| m.iter().any(|(&s, sec)| i >= s && i < sec.end)) {
                    continue;
                }
                let n = inst.name();
                if matches!(n, "v_readlane_b32" | "v_writelane_b32")
                    || n.starts_with("ds_permute")
                    || n.starts_with("ds_bpermute")
                    || n.contains("permute")
                    || n.starts_with("v_permlane")
                {
                    return false;
                }
                if n == "ds_swizzle_b32"
                    && let Fields::Ds { offset0, offset1, .. } = &inst.fields
                {
                    let offset = u32::from(*offset0) | (u32::from(*offset1) << 8);
                    let quad = offset & 0x8000 != 0
                        || (offset & 0x1C == 0x1C
                            && offset & 0x380 == 0
                            && ((offset >> 10) & 0x1F) < 4);
                    if !quad || !self.quad_layout_matches() {
                        return false;
                    }
                } else if n.starts_with("ds_swizzle") {
                    return false;
                }
                if let Fields::Valu(v) = &inst.fields
                    && let Some(dpp) = v.dpp
                {
                    let is_quad = matches!(
                        dpp,
                        Dpp::Row {
                            ctrl: 0..=0xFF,
                            row_mask: 0xF,
                            bank_mask: 0xF,
                            ..
                        }
                    );
                    if !is_quad || !self.quad_layout_matches() {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Whether a native Wave32 compute shader with zero LDS has ONLY wave-size-agnostic
    /// cross-lane operations (uniform `v_readfirstlane_b32`, 1D `quad_perm`, and
    /// read-only scalarized `WaveActiveBitOr` bit/range loops), so `[WaveSize(32)]`
    /// and `console_thread()` relabelling can be omitted to unlock Intel Arc SIMD16/SIMD8.
    fn is_wave_size_agnostic_w32(&self, order: &[usize]) -> bool {
        use super::wave::{Op as WaveOp, Shape};
        if !wave_agnostic_group_on()
            || wave_size_mode() != WaveSizeMode::Auto
            || host_min_wave() >= 32
            || self.x.native.stage != HwStage::Cs
            || self.x.native.wave64
            || (self.program_lds_dwords != 0 && !super::wave_unpin_on())
            || self.s.fixed_wave_lds
            || self.s.wave_size != Some(32)
            || self.exchange.is_some()
            || self.halves.is_some()
            || self.group_any_lds.is_some()
        {
            return false;
        }
        let p = self.x.p;
        let st = self.x.st;
        let res = self.x.res;
        if lane_constant_masks(st) || !st.wide.is_empty() {
            return false;
        }
        let mut or_vals: HashSet<Value> = HashSet::new();
        let mut or_blocks: Vec<usize> = Vec::new();
        for &b in order {
            let b_secs = self.sections.get(&b);
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if let Some((&s, sec)) =
                    b_secs.and_then(|m| m.iter().find(|&(&s, sec)| i >= s && i < sec.end))
                {
                    if i == s {
                        for (&w, &shape) in &sec.shapes {
                            if !self.section_out.contains(&w) {
                                continue;
                            }
                            match shape {
                                Shape::K(_) | Shape::Value(_) => {}
                                Shape::Active(WaveOp::Or, _, _, 0) => {
                                    or_vals.insert(w);
                                    if !or_blocks.contains(&b) {
                                        or_blocks.push(b);
                                    }
                                }
                                _ => return false,
                            }
                        }
                    }
                    continue;
                }
                let n = inst.name();
                if n.starts_with("v_mbcnt")
                    || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                    || n.starts_with("ds_permute")
                    || n.starts_with("ds_bpermute")
                    || n.contains("permute")
                    || n.starts_with("v_permlane")
                    || reads_mask_as_data(st, inst)
                {
                    return false;
                }
                if n == "ds_swizzle_b32"
                    && super::wave_unpin_on()
                    && let Fields::Ds { offset0, offset1, .. } = &inst.fields
                {
                    let offset = u32::from(*offset0) | (u32::from(*offset1) << 8);
                    let quad = offset & 0x8000 != 0
                        || (offset & 0x1C == 0x1C
                            && offset & 0x380 == 0
                            && ((offset >> 10) & 0x1F) < 4);
                    if !quad || !self.quad_layout_matches() {
                        return false;
                    }
                } else if n.starts_with("ds_swizzle") {
                    return false;
                }
                if n == "v_readfirstlane_b32" {
                    let wf = inst
                        .writes
                        .first()
                        .is_some_and(|w| res.waterfall.reads.contains(&w.1));
                    let uniform_src = match &inst.fields {
                        Fields::Valu(v) => match v.src.first() {
                            Some(&Operand::Vector { reg, .. }) => inst.read(Reg::V(reg)).is_some_and(
                                |x| self.uniform.contains(&x) || self.own_bits.alike.contains(&x),
                            ),
                            _ => true,
                        },
                        _ => false,
                    };
                    if !wf && !uniform_src {
                        return false;
                    }
                }
                if let Fields::Valu(v) = &inst.fields {
                    if let Some(dpp) = v.dpp {
                        let is_quad = matches!(
                            dpp,
                            Dpp::Row {
                                ctrl: 0..=0xFF,
                                row_mask: 0xF,
                                bank_mask: 0xF,
                                ..
                            }
                        );
                        if !is_quad || !self.quad_layout_matches() {
                            return false;
                        }
                    }
                    if n == "v_cndmask_b32"
                        && matches!(
                            v.src.get(2),
                            Some(&Operand::Scalar { code, .. }) if inst
                                .read(Reg::S(code))
                                .is_some_and(|m| match st.masks.get(&m) {
                                    None => true,
                                    Some(&mb) => bool_has_lane_constant(st, mb),
                                })
                        )
                    {
                        return false;
                    }
                }
            }
        }
        // Verify every `WaveActiveBitOr` result only feeds pure bit-loop inspection
        // and never steers a loop containing memory writes, atomics, LDS, or barriers.
        if !or_vals.is_empty() {
            let mut derived = or_vals.clone();
            let mut cmp_derived: HashSet<Value> = HashSet::new();
            let mut cand_headers: HashSet<usize> = HashSet::new();
            let mut changed = true;
            while changed {
                changed = false;
                for &b in order {
                    let is_hdr = p.blocks[b]
                        .preds
                        .iter()
                        .any(|&pr| self.block[pr].is_some() && self.dominates(b, pr));
                    for phi in &p.blocks[b].phis {
                        if !self.value_max_use.contains_key(&phi.value) {
                            continue;
                        }
                        if phi.args.iter().any(|a| derived.contains(a)) {
                            if is_hdr {
                                cand_headers.insert(b);
                            }
                            if derived.insert(phi.value) {
                                changed = true;
                            }
                        }
                    }
                    for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                        if self.is_in_section(b, i) {
                            continue;
                        }
                        let is_kept = |r: Reg| -> bool {
                            let Reg::V(vr) = r else { return false };
                            let Fields::Valu(v) = &inst.fields else {
                                return false;
                            };
                            st.guards[b][i].is_none()
                                && inst.writes.iter().any(|w| w.0 == Reg::V(vr))
                                && !v.src.iter().any(|op| {
                                    matches!(*op, Operand::Vector { reg, dwords } if vr >= reg && vr < reg.saturating_add(dwords))
                                })
                        };
                        let reads_or = inst
                            .reads
                            .iter()
                            .any(|&(r, rv)| !is_kept(r) && or_vals.contains(&rv));
                        let reads_der = inst
                            .reads
                            .iter()
                            .any(|&(r, rv)| !is_kept(r) && derived.contains(&rv));
                        if !reads_der {
                            continue;
                        }
                        let n = inst.name();
                        if n.contains("store")
                            || n.contains("atomic")
                            || matches!(inst.fields, Fields::Ds { .. })
                        {
                            return false;
                        }
                        if reads_or {
                            let ok_use = matches!(
                                n,
                                "s_cmp_eq_u32"
                                    | "s_cmp_lg_u32"
                                    | "s_cmp_eq_i32"
                                    | "s_cmp_lg_i32"
                                    | "v_cmp_ne_u32"
                                    | "v_cmp_eq_u32"
                                    | "v_cmp_lg_u32"
                                    | "v_cmp_ne_i32"
                                    | "v_cmp_eq_i32"
                                    | "s_ff1_i32_b32"
                                    | "s_flbit_i32_b32"
                                    | "s_xor_b32"
                                    | "s_andn2_b32"
                                    | "v_mov_b32"
                                    | "s_mov_b32"
                                    | "v_readfirstlane_b32"
                            );
                            if !ok_use {
                                return false;
                            }
                        }
                        if n.starts_with("s_cmp_") || n.starts_with("v_cmp_") {
                            for &(_, w) in &inst.writes {
                                if cmp_derived.insert(w) {
                                    changed = true;
                                }
                            }
                        }
                        if matches!(
                            n,
                            "s_ff1_i32_b32"
                                | "s_flbit_i32_b32"
                                | "s_xor_b32"
                                | "s_andn2_b32"
                                | "v_mov_b32"
                                | "s_mov_b32"
                                | "v_readfirstlane_b32"
                                | "v_cndmask_b32"
                                | "v_sub_nc_u32"
                        ) {
                            for &(_, w) in &inst.writes {
                                if derived.insert(w) {
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            let natural_loop = |h: usize| -> Vec<bool> {
                let mut inside = vec![false; p.blocks.len()];
                inside[h] = true;
                let mut stack: Vec<usize> = p.blocks[h]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&pr| self.block[pr].is_some() && self.dominates(h, pr))
                    .collect();
                while let Some(u) = stack.pop() {
                    if inside[u] {
                        continue;
                    }
                    inside[u] = true;
                    for &pr in &p.blocks[u].preds {
                        if self.block[pr].is_some() && !inside[pr] {
                            stack.push(pr);
                        }
                    }
                }
                inside
            };
            let mut loop_headers: Vec<usize> = Vec::new();
            for &h in &cand_headers {
                let strictly_encloses_all_or =
                    or_blocks.iter().all(|&ob| ob != h && self.dominates(h, ob));
                if !strictly_encloses_all_or {
                    loop_headers.push(h);
                    continue;
                }
                let inside = natural_loop(h);
                let exit_depends_on_or = inside.iter().enumerate().any(|(u, &in_l)| {
                    if !in_l {
                        return false;
                    }
                    let LaneExit::Branch {
                        when,
                        taken,
                        not_taken,
                    } = st.exits[u]
                    else {
                        return false;
                    };
                    let exits_loop = !inside.get(taken).copied().unwrap_or(false)
                        || !inside.get(not_taken).copied().unwrap_or(false);
                    exits_loop
                        && st.bools.support(when).iter().any(|a| match *a {
                            Atom::Uniform(v) | Atom::Lane(v) => {
                                derived.contains(&v) || cmp_derived.contains(&v)
                            }
                            _ => false,
                        })
                });
                if exit_depends_on_or {
                    loop_headers.push(h);
                }
            }
            if loop_headers.is_empty() {
                return false;
            }
            // Collect all blocks in natural loops headed by `loop_headers` and ensure
            // zero side effects (stores, atomics, LDS, barriers) occur inside them.
            let mut in_or_loop = vec![false; p.blocks.len()];
            for &h in &loop_headers {
                for (b, &in_l) in natural_loop(h).iter().enumerate() {
                    in_or_loop[b] |= in_l;
                }
            }
            for (b, &inside) in in_or_loop.iter().enumerate() {
                if !inside {
                    continue;
                }
                for inst in &p.blocks[b].insts {
                    let n = inst.name();
                    if n == "s_barrier"
                        || n.contains("store")
                        || n.contains("atomic")
                        || matches!(inst.fields, Fields::Ds { .. })
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Precomputes the last reading instruction index within its defining IR block
    /// for every SSA `Value` (`usize::MAX` when read in another block, a phi, a
    /// descriptor/address side table, or a whole-wave section).
    fn compute_value_uses(&mut self) {
        let p = self.x.p;
        let mut max_use: HashMap<Value, usize> = HashMap::new();
        let mark_ext = |map: &mut HashMap<Value, usize>, v: Value| {
            map.insert(v, usize::MAX);
        };
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                for &a in &phi.args {
                    mark_ext(&mut max_use, a);
                }
            }
            for (k, inst) in block.insts.iter().enumerate() {
                for &(_, r) in &inst.reads {
                    if self.def_block.get(&r).copied() == Some(b) {
                        max_use
                            .entry(r)
                            .and_modify(|m| *m = (*m).max(k))
                            .or_insert(k);
                    } else {
                        mark_ext(&mut max_use, r);
                    }
                }
            }
        }
        for &(_, a) in &self.x.res.scalar {
            if let Some(d) = a.dynamic {
                mark_ext(&mut max_use, d);
            }
        }
        fn mark_source_values(src: &Source, map: &mut HashMap<Value, usize>) {
            match src {
                Source::Built { address, .. } => {
                    if let Some(d) = address.dynamic {
                        map.insert(d, usize::MAX);
                    }
                }
                Source::Phi { args, .. } => {
                    for a in args {
                        mark_source_values(a, map);
                    }
                }
                Source::Select { scc, args } => {
                    map.insert(*scc, usize::MAX);
                    for a in args {
                        mark_source_values(a, map);
                    }
                }
                Source::Lanes { mask, args } => {
                    map.insert(*mask, usize::MAX);
                    for a in args {
                        mark_source_values(a, map);
                    }
                }
                Source::LanePhi { args, .. } => {
                    for a in args.iter().flatten() {
                        mark_source_values(a, map);
                    }
                }
                Source::Loaded { .. } | Source::Constant(_) | Source::Fetched { .. } => {}
            }
        }
        for d in &self.x.res.descriptors {
            mark_source_values(&d.source, &mut max_use);
        }
        for sec_map in self.sections.values() {
            for sec in sec_map.values() {
                for sh in sec.shapes.values() {
                    use super::wave::Shape;
                    match *sh {
                        Shape::K(_) => {}
                        Shape::Value(v) => mark_ext(&mut max_use, v),
                        Shape::Active(_, v, m, _)
                        | Shape::Masked(v, m, _)
                        | Shape::Prefix(_, v, m, _, _) => {
                            mark_ext(&mut max_use, v);
                            mark_ext(&mut max_use, m);
                        }
                        Shape::ActiveF64(lo, hi, m, _) => {
                            mark_ext(&mut max_use, lo);
                            mark_ext(&mut max_use, hi);
                            mark_ext(&mut max_use, m);
                        }
                    }
                }
            }
        }
        self.value_max_use = max_use;
    }

    fn is_live_out(&self, v: Value, end: usize) -> bool {
        self.value_max_use
            .get(&v)
            .copied()
            .is_some_and(|u| u >= end)
    }

    /// Whether evaluating `b` with [`Self::boolean`] cannot lazily trigger wave
    /// operations (`mask_dword` / `scc_some`) or cross-wave barriers.
    fn bool_is_wave_free(&self, b: Bool) -> bool {
        self.x.st.bools.support(b).into_iter().all(|atom| match atom {
            Atom::Lane(_) | Atom::Phi(_) | Atom::Quad(_) | Atom::Constant(_) => true,
            Atom::Uniform(v) => {
                !self.x.st.scc_some.contains_key(&v)
                    && !self.x.st.masks.contains_key(&v)
                    && !self.x.st.highs.contains_key(&v)
                    && matches!(self.vals.get(&v), Some(Val::I32(_) | Val::Bit(_)))
            }
            Atom::Opaque(v) => {
                !self.x.st.masks.contains_key(&v)
                    && !self.x.st.highs.contains_key(&v)
                    && matches!(self.vals.get(&v), Some(Val::I32(_)))
            }
        })
    }

    /// Whether lowering a handle for `src` cannot lazily emit wave operations or
    /// cross-wave barriers.
    fn source_is_wave_free(&self, src: &Source) -> bool {
        match src {
            Source::Loaded { load, .. } => self
                .scalar
                .get(load)
                .and_then(|a| a.dynamic)
                .is_none_or(|d| {
                    !self.x.st.masks.contains_key(&d)
                        && !self.x.st.highs.contains_key(&d)
                        && !self.x.st.scc_some.contains_key(&d)
                }),
            Source::Constant(_) | Source::Built { .. } | Source::Fetched { .. } => true,
            Source::Phi { args, .. } => args.iter().all(|a| self.source_is_wave_free(a)),
            Source::LanePhi { args, .. } => {
                args.iter().flatten().all(|a| self.source_is_wave_free(a))
            }
            Source::Select { scc, args } => {
                !self.x.st.scc_some.contains_key(scc)
                    && matches!(self.vals.get(scc), Some(Val::Bit(_) | Val::I32(_)))
                    && args.iter().all(|a| self.source_is_wave_free(a))
            }
            Source::Lanes { mask, args } => {
                self.x
                    .st
                    .masks
                    .get(mask)
                    .is_some_and(|&m| self.bool_is_wave_free(m))
                    && args.iter().all(|a| self.source_is_wave_free(a))
            }
        }
    }

    /// Whether IR instruction `(b, k)` is safe to include inside a coalesced
    /// compute-shader `if (g)` block (strictly per-lane, wave-op-free, barrier-free).
    fn can_coalesce_in_cs_guard(&self, b: usize, k: usize, g: Bool) -> bool {
        if self.is_in_section(b, k) {
            return false;
        }
        if self
            .split_lds
            .as_ref()
            .is_some_and(|p| p.before_inst.contains(&(b, k)))
        {
            return false;
        }
        let inst = &self.x.p.blocks[b].insts[k];
        if inst.writes.iter().any(|&(_, w)| {
            self.guarded_uniform_plan.contains_key(&w)
                || self.uniform_lane_atoms.contains(&w)
                || self.guarded_uniform_cmp_plan.contains_key(&w)
        }) {
            return false;
        }
        if self.intra_wave_lds && lds_mem_access(inst).is_some() {
            return false;
        }
        let name = inst.name();
        // No-op SOPPs (`s_waitcnt`, `s_nop`, `s_clause`) lower to nothing and
        // frequently sit between guarded image fetches and their consumers.
        if matches!(inst.fields, Fields::Sopp { .. })
            && name != "s_barrier"
            && inst.writes.is_empty()
        {
            return true;
        }
        if self.x.st.guards[b][k] != Some(g) {
            return false;
        }
        let cndmask_code = if name == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && let Some(&Operand::Scalar { code, .. }) = v.src.get(2)
        {
            Some(code)
        } else {
            None
        };
        for &(reg, r) in &inst.reads {
            if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                continue;
            }
            if self.x.st.scc_some.contains_key(&r) {
                return false;
            }
            if self.x.st.masks.contains_key(&r) || self.x.st.highs.contains_key(&r) {
                let ok_cnd = cndmask_code.is_some_and(|code| {
                    (reg == Reg::S(code) || reg == Reg::S(code + 1))
                        && inst
                            .read(Reg::S(code))
                            .and_then(|lo| self.x.st.masks.get(&lo).copied())
                            .is_some_and(|m| self.bool_is_wave_free(m))
                });
                if !ok_cnd {
                    return false;
                }
            }
        }
        match &inst.fields {
            Fields::Valu(v) => {
                if v.dpp.is_some()
                    || self.x.res.waterfall.compares.contains(&(b, k))
                    || self.scalars.compares.contains(&(b, k))
                    || inst
                        .writes
                        .iter()
                        .any(|(_, w)| self.scalars.needed.contains(w))
                    || name.starts_with("v_interp_")
                    || name.starts_with("v_cmpx_")
                    || matches!(
                        name,
                        "v_readfirstlane_b32"
                            | "v_readlane_b32"
                            | "v_writelane_b32"
                            | "v_mbcnt_lo_u32_b32"
                            | "v_mbcnt_hi_u32_b32"
                            | "v_permlane16_b32"
                            | "v_permlanex16_b32"
                    )
                {
                    return false;
                }
                if name == "v_cndmask_b32" {
                    let Some(code) = cndmask_code else {
                        return false;
                    };
                    if !inst
                        .read(Reg::S(code))
                        .and_then(|lo| self.x.st.masks.get(&lo).copied())
                        .is_some_and(|m| self.bool_is_wave_free(m))
                    {
                        return false;
                    }
                }
                if name.starts_with("v_cmp_") {
                    matches!(v.dst, Some(Operand::Scalar { .. }))
                        && inst.writes.iter().all(|(r, _)| !matches!(r, Reg::V(_)))
                } else {
                    inst.writes.iter().all(|(r, _)| matches!(r, Reg::V(_)))
                }
            }
            Fields::Image { .. } => {
                !name.starts_with("image_bvh")
                    && self
                        .descriptors
                        .get(&((b, k), false))
                        .is_none_or(|s| self.source_is_wave_free(s))
                    && self
                        .descriptors
                        .get(&((b, k), true))
                        .is_none_or(|s| self.source_is_wave_free(s))
            }
            Fields::Buffer { .. } => self
                .descriptors
                .get(&((b, k), false))
                .is_none_or(|s| self.source_is_wave_free(s)),
            Fields::Flat { .. } => name.starts_with("global_"),
            _ => false,
        }
    }

    /// Coalesces a consecutive run of same-guard, wave-op-free, barrier-free
    /// compute-shader instructions starting at `(b, i)` into a single `if (guard)`
    /// block so inactive lanes skip explicit-LOD texture/buffer fetches and ALU
    /// work without carrying dead old-register live ranges across the run.
    fn try_coalesce_guarded_cs_run(&mut self, b: usize, i: usize) -> Result<Option<usize>, Stop> {
        let Some(g) = self.x.st.guards[b][i] else {
            return Ok(None);
        };
        if g == Bool::TRUE || g == Bool::FALSE {
            return Ok(None);
        }
        if !self.can_coalesce_in_cs_guard(b, i, g) {
            return Ok(None);
        }
        let len = self.x.p.blocks[b].insts.len();
        let mut end = i;
        let mut last_guarded = i;
        let mut has_mem = false;
        while end < len && self.can_coalesce_in_cs_guard(b, end, g) {
            let inst = &self.x.p.blocks[b].insts[end];
            if !matches!(inst.fields, Fields::Sopp { .. }) {
                last_guarded = end + 1;
                if matches!(
                    inst.fields,
                    Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. }
                ) {
                    has_mem = true;
                }
            }
            end += 1;
        }
        end = last_guarded;
        // Branch only when skipping guarded texture/buffer/global memory ops;
        // pure-ALU diamonds bloat IGC compile time and SIMD32 divergence.
        if !has_mem {
            return Ok(None);
        }
        let Ok(g_val) = self.boolean(g, self.cur) else {
            return Ok(None);
        };
        if self.s.m.int_value(g_val).is_some_and(|v| v != 0) {
            return Ok(None);
        }
        // Track each VGPR write's pre-run old value so live-out values join
        // cleanly at `end_guarded` without emitting inner guard `select`s.
        let mut root_old: HashMap<Value, Option<Value>> = HashMap::new();
        let mut vgpr_writes: Vec<Value> = Vec::new();
        let mut cmp_writes: Vec<Value> = Vec::new();
        for k in i..end {
            let inst = &self.x.p.blocks[b].insts[k];
            if matches!(inst.fields, Fields::Sopp { .. }) {
                continue;
            }
            if let Fields::Valu(v) = &inst.fields
                && inst.name().starts_with("v_cmp_")
            {
                if let Some(Operand::Scalar { code, .. }) = v.dst
                    && let Some(lo) = inst.write(Reg::S(code))
                {
                    cmp_writes.push(lo);
                }
                continue;
            }
            for &(reg, w) in &inst.writes {
                if matches!(reg, Reg::V(_)) {
                    let prev = inst.read(reg);
                    let base = match prev.and_then(|p| root_old.get(&p)) {
                        Some(&b_old) => b_old,
                        None => prev,
                    };
                    root_old.insert(w, base);
                    vgpr_writes.push(w);
                }
            }
        }
        // Resolve pre-run outside values in `head` BEFORE branching so every
        // incoming PHI operand dominates `join`.
        let mut live_outs: Vec<(Value, V)> = Vec::new();
        for &w in &vgpr_writes {
            if self.is_live_out(w, end) {
                let outside = root_old
                    .get(&w)
                    .copied()
                    .flatten()
                    .and_then(|o| self.i32_of(o).ok())
                    .unwrap_or_else(|| self.s.m.i32(0));
                live_outs.push((w, outside));
            }
        }
        let at = self.begin_guarded(Some(g_val));
        self.active_guard = Some(g);
        let mut run_res = Ok(());
        for k in i..end {
            if let Err(e) = self.inst(b, k) {
                run_res = Err(e);
                break;
            }
        }
        self.active_guard = None;
        if let Err(e) = run_res {
            self.end_guarded(at, &[]);
            return Err(e);
        }
        let mut phi_pairs: Vec<(V, V)> = Vec::new();
        let mut phi_vgprs: Vec<Value> = Vec::new();
        for (w, outside) in live_outs {
            if let Some(&Val::I32(inside)) = self.vals.get(&w) {
                phi_pairs.push((inside, outside));
                phi_vgprs.push(w);
            }
        }
        let mut phi_cmps: Vec<Value> = Vec::new();
        let false_v = self.s.m.bool(false);
        for lo in cmp_writes {
            if let Some(&bit) = self.lane_bits.get(&lo) {
                phi_pairs.push((bit, false_v));
                phi_cmps.push(lo);
            }
        }
        let merged = self.end_guarded(at, &phi_pairs);
        let n_vgprs = phi_vgprs.len();
        for (w, phi) in phi_vgprs.into_iter().zip(&merged[..n_vgprs]) {
            self.vals.insert(w, Val::I32(*phi));
        }
        for (lo, phi) in phi_cmps.into_iter().zip(&merged[n_vgprs..]) {
            self.lane_bits.insert(lo, *phi);
        }
        // Clear any float-view values produced inside `then` so post-join
        // consumers read the joined `i32` PHI rather than a non-dominating value.
        for w in vgpr_writes {
            self.floats.remove(&w);
        }
        Ok(Some(end))
    }

    /// Code that depends on the lane layout: wave operations, and in compute
    /// the console's wave size (lanes are thread ids in group order there).
    /// Pixel lanes match only within a quad.
    fn cross_lane(&mut self, quad: bool) -> Result<(), Why> {
        debug_assert!(
            self.active_guard.is_none(),
            "cross_lane emitted inside coalesced per-lane guard"
        );
        if self.s.mesh.is_some() {
            // shortcut: no wave size for mesh shaders in SM 6.6, so host
            // lanes cannot follow the console's; emulate through group-shared
            // memory if mesh programs turn out to need these.
            return Err("a cross-lane operation in a mesh shader");
        }
        if self.s.threads.is_none() && !(quad && self.s.pixel) {
            return Err("a cross-lane operation outside compute");
        }
        debug_assert!(
            self.s.threads.is_none()
                || self.console_lanes
                || self.w32_var_wave
                || (quad && (self.group_any_lds.is_some() || self.quad_layout_matches()))
        );
        self.s.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// Component `c` of the thread id in the group. With console lanes, the
    /// thread is relabelled so that its host lane is its console lane: the
    /// flat id is the wave's first lane's, rounded down to the wave size,
    /// plus the lane index. (A bijection while each host wave holds a
    /// wave-aligned run of flat ids, as the console's waves do.)
    fn thread_id(&mut self, c: u8) -> Val {
        if !self.console_lanes {
            return self.compute_id("threadIdInGroup.i32", 95, c);
        }
        let [x, y, _] = self.s.threads.expect("compute");
        let e = self.s.entry;
        let i32t = self.s.t.i32;
        if self.halves.is_some() {
            let f = self.console_thread();
            self.s.flags |= flags::WAVE_OPS;
            let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
            return Val::I32(match c {
                0 => self.s.m.bin(e, Bin::URem, f, xk),
                1 => {
                    let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                    self.s.m.bin(e, Bin::URem, t, yk)
                }
                _ => self.s.m.bin(e, Bin::UDiv, f, xy),
            });
        }
        let flat = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let first = self.s.op(
            e,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[flat],
        );
        let wave = self.s.wave_size.expect("set with console lanes");
        let mask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(e, Bin::And, first, mask);
        let lane = self.lane_index();
        let f = self.s.m.bin(e, Bin::Add, base, lane);
        self.s.flags |= flags::WAVE_OPS;
        let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
        Val::I32(match c {
            0 => self.s.m.bin(e, Bin::URem, f, xk),
            1 => {
                let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                self.s.m.bin(e, Bin::URem, t, yk)
            }
            _ => self.s.m.bin(e, Bin::UDiv, f, xy),
        })
    }

    /// Mesh: the counts and the primitives no lane exports. The console's
    /// counts come from one lane's allocation request, which DXIL cannot
    /// express (one call, dominating every output write).
    // shortcut: the counts are the declared maxima and each lane first culls
    // its primitive (all indices 0, zero area), so primitives past the
    // program's count are culled and vertices past it unused; this costs
    // the host the unused vertex and primitive slots. Pass the program's own
    // counts if that shows in frame time.
    fn mesh_prologue(&mut self, mut mesh: super::shader::Mesh) -> Result<(), Why> {
        let threads = self.s.threads.expect("mesh")[0];
        if mesh.topology != 2 {
            return Err("a mesh shader not drawing triangles");
        }
        if threads > 128 || mesh.max_vertices > 256 || mesh.max_primitives > 256 {
            return Err("a mesh shader beyond the host's limits");
        }
        // D3D12 caps the outputs of the declared maxima at 32 KiB. Lane n
        // writes only vertex n and primitive n, so maxima past the lanes are
        // never reached: they come down to the lane count when the outputs
        // do not fit.
        use super::container::{MESH_OUTPUT_LIMIT, mesh_output_bytes};
        let (outputs, prims) = (&self.s.outputs, &self.s.prims);
        let fits = |m: super::shader::Mesh| {
            mesh_output_bytes(outputs, prims, m.max_vertices, m.max_primitives) <= MESH_OUTPUT_LIMIT
        };
        if !fits(mesh) {
            mesh.max_vertices = mesh.max_vertices.min(threads);
            mesh.max_primitives = mesh.max_primitives.min(threads);
            // shortcut: outputs past the cap even at the lane count are
            // still emitted with the lower maxima (drivers take them);
            // refuse them here if one hangs.
            // Experiment (`VICTORY_MESH_OUTPUT_STRICT=1`): they are refused.
            if !fits(mesh) && std::env::var_os("VICTORY_MESH_OUTPUT_STRICT").is_some() {
                return Err("a mesh shader whose outputs pass the host's 32 KiB");
            }
            self.s.mesh = Some(mesh);
        }
        let e = self.s.entry;
        let void = self.s.t.void;
        let (v, p) = (
            self.s.m.i32(mesh.max_vertices),
            self.s.m.i32(mesh.max_primitives),
        );
        self.s
            .op(e, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        // Every primitive of the declared count starts culled, also those
        // past the lanes (a count of 256 with 128 lanes): lane n culls
        // primitives n, n + lanes, ... The host draws all it was promised,
        // and one never written has whatever indices its memory held: long
        // triangles over the whole target, each pixel of them shaded.
        let passes = mesh.max_primitives.div_ceil(threads.max(1));
        for pass in 0..passes {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(self.cur, Bin::Add, flat, past)
            };
            let guard = ((pass + 1) * threads > mesh.max_primitives)
                .then(|| self.s.m.cmp(self.cur, pred::IULT, index, p));
            let at = self.begin_guarded(guard);
            self.s.op(
                self.cur,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[index, z, z, z],
            );
            self.end_guarded(at, &[]);
        }
        Ok(())
    }

    /// Mesh: the thread's index in the group, which is its vertex and
    /// primitive index.
    fn mesh_thread(&mut self) -> V {
        if let Some(f) = self.flat {
            return f;
        }
        let e = self.s.entry;
        let f = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            self.s.t.i32,
            96,
            &[],
        );
        self.flat = Some(f);
        f
    }

    /// The console wave size.
    fn wave(&self) -> u32 {
        if self.x.native.wave64 { 64 } else { 32 }
    }

    fn lane_index(&mut self) -> V {
        if self.s.mesh.is_some() {
            // The console's lane: mesh code reads no other lanes, so host
            // waves need not match the console's.
            let f = self.mesh_thread();
            let m = self.s.m.i32(self.wave() - 1);
            return self.s.m.bin(self.s.entry, Bin::And, f, m);
        }
        self.s.op(
            self.cur,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        )
    }

    /// Permutes `x` across the four lanes of this lane's quad (`map[l]` is the
    /// quad lane `0..=3` that lane `l` reads from) using DXIL quad intrinsics
    /// (`quadReadLaneAt` / `quadOp`) instead of non-uniform `waveReadLaneAt`.
    ///
    /// Using quad intrinsics is mandatory in pixel shaders: `waveReadLaneAt`
    /// excludes pixel helper lanes (SM 6.0+ UB) and its non-uniform `(lane & -4) | k`
    /// index forces Intel IGC to emit a `WaveReadLaneFirst` waterfall loop that
    /// spins indefinitely on helper / post-`discard` quads (`PS_Textured_Eight`
    /// in `run#11`). Quad intrinsics are explicitly defined for helper lanes and
    /// lower to single hardware instructions.
    fn quad_swizzle(&mut self, x: V, map: [u32; 4]) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        if map == [0, 1, 2, 3] {
            return x;
        }
        self.s.flags |= flags::WAVE_OPS;
        if map[0] == map[1] && map[0] == map[2] && map[0] == map[3] {
            let k = self.s.m.i32(map[0]);
            return self
                .s
                .op(c, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, &[x, k]);
        }
        let quad_op = match map {
            [1, 0, 3, 2] => Some(0u8), // ReadAcrossX
            [2, 3, 0, 1] => Some(1u8), // ReadAcrossY
            [3, 2, 1, 0] => Some(2u8), // ReadAcrossDiagonal
            _ => None,
        };
        if let Some(op) = quad_op {
            let kop = self.s.m.i8(op);
            return self
                .s
                .op(c, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[x, kop]);
        }
        let lane = self.lane_index();
        let three = self.s.m.i32(3);
        let q = self.s.m.bin(c, Bin::And, lane, three);
        let mut vals: [Option<V>; 4] = [None; 4];
        for &src_lane in &map {
            let idx = src_lane as usize;
            if vals[idx].is_none() {
                let k = self.s.m.i32(src_lane);
                let v = self
                    .s
                    .op(c, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, &[x, k]);
                vals[idx] = Some(v);
            }
        }
        let mut r = vals[map[0] as usize].expect("populated");
        for (l, &src_lane) in map.iter().enumerate().skip(1) {
            if src_lane != map[0] {
                let kl = self.s.m.i32(l as u32);
                let is = self.s.m.cmp(c, pred::EQ, q, kl);
                let v = vals[src_lane as usize].expect("populated");
                r = self.s.m.select(c, is, v, r);
            }
        }
        r
    }

    /// Whether DXIL quad intrinsics (`quadReadLaneAt` / `quadOp`) share the
    /// exact 4-lane quad layout of RDNA2 lanes `4n..4n+3` in this shader stage:
    /// always true for pixel shaders (2x2 quads, incl. helper lanes), mesh
    /// shaders (1D groups), and 1D compute groups (`threads.y == 1 && threads.z == 1`).
    fn quad_layout_matches(&self) -> bool {
        self.s.pixel
            || self.s.mesh.is_some()
            || self.s.threads.is_some_and(|t| t[1] == 1 && t[2] == 1)
    }

    /// `x` in the first lane of this host wave where `guard` holds, and whether it has such a
    /// lane: the console reads the first lane of EXEC, and a lane that got here with EXEC clear
    /// (a guard, not a branch) is not one. With none, `x` of the wave's first lane here.
    ///
    /// A helper lane of a pixel shader takes its own value (`VICTORY_HELPER_OWN`, default on):
    /// the console's whole-quad mode has helper lanes in EXEC, so a waterfall loop serves them
    /// too, whereas host wave operations exclude helper lanes. Without this, helper lanes along
    /// triangle edges never match and spin to the iteration limit.
    fn first_lane(&mut self, x: V, guard: Option<V>) -> (V, V) {
        let (first, any) = self.first_live_lane(x, guard);
        if !self.s.pixel || !super::helper_own() {
            return (first, any);
        }
        let helper = self.helper_lane();
        let c = self.cur;
        let yes = self.s.m.bool(true);
        (
            self.s.m.select(c, helper, x, first),
            self.s.m.select(c, helper, yes, any),
        )
    }

    /// Whether this lane of a pixel shader is a helper lane.
    fn helper_lane(&mut self) -> V {
        let i1t = self.s.t.i1;
        self.s.op(self.cur, "isHelperLane.i1", Attr::ReadOnly, i1t, 221, &[])
    }

    fn first_live_lane(&mut self, x: V, guard: Option<V>) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        self.s.flags |= flags::WAVE_OPS;
        let first = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]);
        let guard = match guard {
            None if self.half_waves => Some(self.s.m.bool(true)),
            g => g,
        };
        let Some(g) = guard else {
            return (first, self.s.m.bool(true));
        };
        if !self.half_waves && host_max_wave() <= 32 {
            // On <=32-lane waves (Intel Arc Xe-HPG), `ballot.y` is always zero.
            let (any, lane) = if let Some(&cached) = self.first_lane_guard.get(&(c, g)) {
                cached
            } else {
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let r = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[g]);
                let lo = self.s.m.extract(c, r, 0);
                let z = self.s.m.i32(0);
                let flo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
                let any = self.s.m.cmp(c, pred::NE, lo, z);
                let me = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
                let lane = self.s.m.select(c, any, flo, me);
                self.first_lane_guard.insert((c, g), (any, lane));
                (any, lane)
            };
            let at = self.read_lane(x, lane);
            return (self.s.m.select(c, any, at, first), any);
        }
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[g]);
        let (mut lo, mut hi) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        let base = if self.half_waves {
            // the first lane of this half: its dword alone, then back to host lanes
            lo = self.half_word(c, lo, hi);
            hi = self.s.m.i32(0);
            Some(self.half_base(c))
        } else {
            None
        };
        let (z, k32) = (self.s.m.i32(0), self.s.m.i32(32));
        // FirstbitLo (dx.op 32): the lowest set bit
        let flo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let fhi = self.s.m.bin(c, Bin::Add, fhi, k32);
        let in_lo = self.s.m.cmp(c, pred::NE, lo, z);
        let in_hi = self.s.m.cmp(c, pred::NE, hi, z);
        let any = self.s.m.bin(c, Bin::Or, in_lo, in_hi);
        let lane = self.s.m.select(c, in_lo, flo, fhi);
        let lane = match base {
            Some(b) => self.s.m.bin(c, Bin::Add, lane, b),
            None => lane,
        };
        // no lane in EXEC: read this lane (one that is here); the read is not used
        // (lane pairs: lane 0, which is always active so the read stays wave-uniform)
        let me = if LANE_PAIRS.get() {
            z
        } else {
            self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[])
        };
        let lane = self.s.m.select(c, any, lane, me);
        let at = self.read_lane(x, lane);
        (self.s.m.select(c, any, at, first), any)
    }

    fn read_lane(&mut self, x: V, lane: V) -> V {
        self.s.op(
            self.cur,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            117,
            &[x, lane],
        )
    }

    /// The float value of a register value.
    fn float_of(&mut self, v: Value) -> Result<V, Why> {
        if self.free_on
            && let Some(&f) = self.free.get(&v)
        {
            return Ok(self.as_float(f));
        }
        if let Some(&f) = self.floats.get(&v) {
            return Ok(f);
        }
        let x = self.i32_of(v)?;
        Ok(self.as_float(x))
    }

    /// The values of VGPRs `reg..reg + n` as `inst` reads them.
    fn vgprs(&mut self, inst: &Inst, op: &Operand, n: u8) -> Result<Vec<V>, Why> {
        let Operand::Vector { reg, .. } = *op else {
            return Err("a vector operand");
        };
        (0..n)
            .map(|k| {
                let v = inst.read(Reg::V(reg + k)).ok_or("an unread operand")?;
                self.i32_of(v)
            })
            .collect()
    }

    /// LDS (thread-group shared memory) and `ds_swizzle`.
    fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *gds {
            return Err("GDS");
        }
        let name = inst.name();
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        if name == "ds_swizzle_b32" {
            // Bit 15 set: each lane of a quad picks a lane of it; else lanes
            // of each group of 32 combine their index with and/or/xor masks.
            let quad = offset & 0x8000 != 0
                || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4;
            // Mesh: host quads are threads 4n..4n+3 of a 1D group, as the
            // console's, so quad-local swizzles read through quad operations.
            let mesh_quad = self.s.mesh.is_some() && quad;
            if !mesh_quad {
                self.cross_lane(quad)?;
            }
            // The source sits in the address field.
            let x = self.vgprs(inst, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            let r = if quad && self.quad_layout_matches() {
                let map = if offset & 0x8000 != 0 {
                    [0, 1, 2, 3].map(|l| (offset >> (2 * l)) & 3)
                } else {
                    let and = offset & 3;
                    let or = (offset >> 5) & 3;
                    let xor = (offset >> 10) & 3;
                    [0, 1, 2, 3].map(|l| ((l & and) | or) ^ xor)
                };
                self.quad_swizzle(x, map)
            } else {
                let lane = self.lane_index();
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let src = if offset & 0x8000 != 0 {
                    let (three, one) = (k(self, 3), k(self, 1));
                    let sel = self.s.m.bin(c, Bin::And, lane, three);
                    let sh = self.s.m.bin(c, Bin::Shl, sel, one);
                    let pattern = k(self, offset & 0xFF);
                    let pick = self.s.m.bin(c, Bin::LShr, pattern, sh);
                    let pick = self.s.m.bin(c, Bin::And, pick, three);
                    let not3 = k(self, !3);
                    let base = self.s.m.bin(c, Bin::And, lane, not3);
                    self.s.m.bin(c, Bin::Or, base, pick)
                } else {
                    let and = k(self, offset & 0x1F | !0x1F);
                    let or = k(self, offset >> 5 & 0x1F);
                    let xor = k(self, offset >> 10 & 0x1F);
                    let t = self.s.m.bin(c, Bin::And, lane, and);
                    let t = self.s.m.bin(c, Bin::Or, t, or);
                    self.s.m.bin(c, Bin::Xor, t, xor)
                };
                self.read_lane(x, src)
            };
            let reg = dst_reg.ok_or("a swizzle result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name == "ds_bpermute_b32" {
            // Backward permute: no LDS is touched. Each lane takes the data
            // register of the lane its address names, (address + offset) / 4
            // within the wave; a source lane outside EXEC gives 0. (
            // the title's checkerboard shadow-mask generators read their
            // neighbours' samples with it; without them every shadowed light
            // was multiplied by an empty mask.)
            // shortcut: a source lane that is not at this instruction on the
            // host (it left through a branch, not a guard) is read as the
            // host gives it; the console reads 0.
            self.cross_lane(false)?;
            if self.exchange.as_ref().is_some_and(|e| !e.small) {
                // a console wave of 64 run as two host waves: the lane named
                // may be in the other one
                return Err("a lane permute across two host waves");
            }
            let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, at, o);
            let two = self.s.m.i32(2);
            let src = self.s.m.bin(c, Bin::LShr, at, two);
            let last = self.s.m.i32(self.wave() - 1);
            let src = self.s.m.bin(c, Bin::And, src, last);
            let x = match guard {
                Some(g) => {
                    let z = self.s.m.i32(0);
                    self.s.m.select(c, g, x, z)
                }
                None => x,
            };
            let r = self.read_lane(x, src);
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if self.program_lds_dwords == 0 {
            return Err("LDS the program does not allocate");
        }
        let a = self.vgprs(inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
        // Match RDNA2 hardware LDS bounds checking against the console program's own
        // allocation (`program_lds_dwords`, excluding appended host `exchange`/`halves`
        // slots): out-of-bounds reads return 0 and out-of-bounds writes/atomics are dropped
        // so shaders like `CS_SortRayTiles` never smash host-private SLM or neighbouring
        // threadgroups on Xe-HPG.
        let dword = |l: &mut Self, bytes: u32| -> (V, V) {
            let c = l.cur;
            let o = l.s.m.i32(bytes);
            let at = l.s.m.bin(c, Bin::Add, a, o);
            let two = l.s.m.i32(2);
            let index = l.s.m.bin(c, Bin::LShr, at, two);
            let limit = l.s.m.i32(l.program_lds_dwords);
            let ok = l.s.m.cmp(c, pred::IULT, index, limit);
            let zero = l.s.m.i32(0);
            let safe = l.s.m.select(c, ok, index, zero);
            let lds = l.s.lds();
            (l.s.m.element(c, lds, safe), ok)
        };
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            vec![
                (u32::from(*offset0) * scale, w),
                (u32::from(*offset1) * scale, w),
            ]
        };
        // Bytes and halves: the dword holding them, and their bit position
        // in it (naturally aligned, so they never straddle dwords).
        // `_d16` reads fill a register's low half (`_d16_hi` its high half)
        // and keep the other; `_d16_hi` writes take the data's high half.
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        };
        let sub = sub.filter(|_| {
            base == name
                || name.ends_with("_d16") && base.starts_with("ds_read")
                || name.ends_with("_d16_hi")
        });
        if let Some(bits) = sub {
            let (p, in_bounds) = dword(self, offset);
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, a, o);
            let three = self.s.m.i32(3);
            let byte = self.s.m.bin(c, Bin::And, at, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            let mask = self.s.m.i32((1u32 << bits) - 1);
            if name.starts_with("ds_read") {
                let reg = dst_reg.ok_or("an LDS read result")?;
                let raw = self.s.m.load(c, p);
                let zero = self.s.m.i32(0);
                let w = self.s.m.select(c, in_bounds, raw, zero);
                let x = self.s.m.bin(c, Bin::LShr, w, sh);
                let x = if base.contains("_i") {
                    let k = self.s.m.i32(32 - bits);
                    let x = self.s.m.bin(c, Bin::Shl, x, k);
                    self.s.m.bin(c, Bin::AShr, x, k)
                } else {
                    self.s.m.bin(c, Bin::And, x, mask)
                };
                let x = if base == name {
                    x
                } else {
                    let old = match inst.read(Reg::V(reg)) {
                        Some(v) => self.i32_of(v)?,
                        None => self.s.m.i32(0),
                    };
                    let half = self.s.m.i32(0xFFFF);
                    let x = self.s.m.bin(c, Bin::And, x, half);
                    let (x, keep) = if name.ends_with("_hi") {
                        let k16 = self.s.m.i32(16);
                        (self.s.m.bin(c, Bin::Shl, x, k16), half)
                    } else {
                        (x, self.s.m.i32(0xFFFF_0000))
                    };
                    let old = self.s.m.bin(c, Bin::And, old, keep);
                    self.s.m.bin(c, Bin::Or, old, x)
                };
                self.write(inst, Reg::V(reg), x, guard);
            } else {
                // Clear, then set: two atomics, so lanes writing other
                // bytes of the dword keep theirs.
                let mut x = self.vgprs(inst, data.first().ok_or("an LDS write")?, 1)?[0];
                if name != base {
                    // The data's high half.
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let x = self.s.m.bin(c, Bin::And, x, mask);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let m = self.s.m.bin(c, Bin::Shl, mask, sh);
                let ones = self.s.m.i32(u32::MAX);
                let keep = self.s.m.bin(c, Bin::Xor, m, ones);
                use super::bitcode::Rmw;
                let wguard = match guard {
                    Some(g) => Some(self.s.m.bin(c, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                };
                let at = self.begin_guarded(wguard);
                self.s.m.atomic(self.cur, Rmw::And, p, keep);
                self.s.m.atomic(self.cur, Rmw::Or, p, x);
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS read of bytes or halves");
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            let zero = self.s.m.i32(0);
            let mut n = 0;
            for (off, w) in elements {
                for k in 0..w {
                    let (p, in_bounds) = dword(self, off + 4 * k);
                    let raw = self.s.m.load(self.cur, p);
                    let x = self.s.m.select(self.cur, in_bounds, raw, zero);
                    self.write(inst, Reg::V(reg + n), x, guard);
                    n += 1;
                }
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS write of bytes or halves");
            };
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            if stores.len() == 1 {
                let (off, x) = stores[0];
                let (p, in_bounds) = dword(self, off);
                let wguard = match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                };
                let at = self.begin_guarded(wguard);
                self.s.m.store(self.cur, p, x);
                self.end_guarded(at, &[]);
            } else {
                let at = self.begin_guarded(guard);
                for (off, x) in stores {
                    let (p, in_bounds) = dword(self, off);
                    let inner = self.begin_guarded(Some(in_bounds));
                    self.s.m.store(self.cur, p, x);
                    self.end_guarded(inner, &[]);
                }
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        // Atomics: the old value returns with `_rtn`.
        let op = name
            .strip_prefix("ds_")
            .map(|n| n.replace("_rtn", ""))
            .ok_or("an LDS operation")?;
        use super::bitcode::Rmw;
        let rmw = match op.as_str() {
            "add_u32" => Some(Rmw::Add),
            "sub_u32" => Some(Rmw::Sub),
            "and_b32" => Some(Rmw::And),
            "or_b32" => Some(Rmw::Or),
            "xor_b32" => Some(Rmw::Xor),
            "min_i32" => Some(Rmw::Min),
            "max_i32" => Some(Rmw::Max),
            "min_u32" => Some(Rmw::UMin),
            "max_u32" => Some(Rmw::UMax),
            "wrxchg_b32" => Some(Rmw::Xchg),
            "cmpst_b32" | "max_f32" | "min_f32" => None,
            _ => return Err("an LDS operation"),
        };
        let v0 = self.vgprs(inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
        let v1 = match data.get(1) {
            Some(d) => Some(self.vgprs(inst, d, 1)?[0]),
            None => None,
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| (r, v)));
        let outside = match old_reg {
            Some((_, v)) => self.i32_of(v).unwrap_or(self.s.m.i32(0)),
            None => self.s.m.i32(0),
        };
        let (p, in_bounds) = dword(self, offset);
        let zero = self.s.m.i32(0);
        let (aguard, fallback) = match guard {
            Some(g) => (
                Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                self.s.m.select(self.cur, g, zero, outside),
            ),
            None => (Some(in_bounds), zero),
        };
        if let Some(max) = match op.as_str() {
            "max_f32" => Some(true),
            "min_f32" => Some(false),
            _ => None,
        } {
            let at = self.begin_guarded(aguard);
            let r = self.lds_float_min_max(p, v0, max);
            let r = self.end_guarded(at, &[(r, fallback)])[0];
            if let Some(reg) = dst_reg {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        let at = self.begin_guarded(aguard);
        let r = match rmw {
            Some(op) => self.s.m.atomic(self.cur, op, p, v0),
            // Compare with data0, store data1.
            None => self
                .s
                .m
                .cmpxchg(self.cur, p, v0, v1.ok_or("an LDS compare")?),
        };
        let r = self.end_guarded(at, &[(r, fallback)])[0];
        if let Some(reg) = dst_reg {
            self.write(inst, Reg::V(reg), r, None);
        }
        Ok(())
    }

    /// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with
    /// the float bits `data`; the old bits return.
    ///
    /// DXIL has no float atomics on group-shared memory, so this is a
    /// compare-exchange loop around [`Lower::lds_float_pick`], which gives
    /// what RDNA2 writes (measured on gfx1036, reported on the pull
    /// request): an sNaN, data first, then memory, is written quieted;
    /// otherwise a NaN loses to a number (two quiet NaNs give the data);
    /// numbers compare as floats with -0 below +0.
    // shortcut: f32 denormals compare as kept; with the console's MODE
    // flushing them they would order as ±0 first (MODE is not modelled).
    fn lds_float_min_max(&mut self, p: V, data: V, max: bool) -> V {
        let pre = self.cur;
        let init = self.s.m.load(pre, p);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        self.cur = lp;
        let new = self.lds_float_pick(old, data, max);
        let prev = self.s.m.cmpxchg(lp, p, old, new);
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; see [`Lower::lds_float_min_max`]).
    fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (abs_mask, inf, quiet, zero) = (
            k(self, 0x7FFF_FFFF),
            k(self, 0x7F80_0000),
            k(self, 0x40_0000),
            k(self, 0),
        );
        let nan = |l: &mut Self, x: V| {
            let m = l.s.m.bin(c, Bin::And, x, abs_mask);
            l.s.m.cmp(c, pred::IUGT, m, inf)
        };
        let snan = |l: &mut Self, x: V| {
            let n = nan(l, x);
            let q = l.s.m.bin(c, Bin::And, x, quiet);
            let sig = l.s.m.cmp(c, pred::EQ, q, zero);
            l.s.m.bin(c, Bin::And, n, sig)
        };
        // A total order of the numbers as signed integers, -0 below +0:
        // negative floats' magnitude bits reversed.
        let key = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            let sign = l.s.m.bin(c, Bin::AShr, x, k31);
            let flip = l.s.m.bin(c, Bin::And, sign, abs_mask);
            l.s.m.bin(c, Bin::Xor, x, flip)
        };
        let (dk, mk) = (key(self, data), key(self, mem));
        let take = self
            .s
            .m
            .cmp(c, if max { pred::SGT } else { pred::SLT }, dk, mk);
        let r = self.s.m.select(c, take, data, mem);
        let (dn, mn) = (nan(self, data), nan(self, mem));
        // One NaN: the number; two quiet NaNs: the data.
        let r = self.s.m.select(c, mn, data, r);
        let both = self.s.m.bin(c, Bin::And, dn, mn);
        let only_data = {
            let t = self.s.m.bool(true);
            let not_both = self.s.m.bin(c, Bin::Xor, both, t);
            self.s.m.bin(c, Bin::And, dn, not_both)
        };
        let r = self.s.m.select(c, only_data, mem, r);
        // Signalling NaNs win, quieted: the data's first.
        let qm = self.s.m.bin(c, Bin::Or, mem, quiet);
        let sm = snan(self, mem);
        let r = self.s.m.select(c, sm, qm, r);
        let qd = self.s.m.bin(c, Bin::Or, data, quiet);
        let sd = snan(self, data);
        self.s.m.select(c, sd, qd, r)
    }

    // ---- instructions ----
    // ---- instructions ----

    fn inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        let name = inst.name();
        self.local_ok = name.starts_with("s_bcnt1_i32_")
            || name.starts_with("s_ff1_i32_")
            || name.starts_with("v_mbcnt_");
        self.mask_ok = match self.mask_data {
            MaskData::Console => true,
            MaskData::Host => {
                name.starts_with("s_bcnt1_i32_")
                    || name.starts_with("s_ff1_i32_")
                    || name.starts_with("v_mbcnt_")
                    || matches!(
                        name,
                        "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
                    )
            }
            // Mesh: only "do all lanes hold the first lane's value?" (`uniform_test`), which
            // each host wave answers for itself.
            MaskData::None => self.uniform_test(inst),
        };
        let effect = matches!(inst.fields, Fields::Exp { .. })
            || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
            || name.contains("store")
            || name.contains("atomic")
            || name == "s_barrier"
            || matches!(inst.fields, Fields::Ds { .. })
                && !(name.starts_with("ds_read")
                    || name.starts_with("ds_swizzle")
                    || name.contains("permute"));
        let lds_access = if self.intra_wave_lds {
            lds_mem_access(inst)
        } else {
            None
        };
        if let Some((reads, writes)) = lds_access {
            let need_pre = match (reads, writes) {
                (true, false) => !matches!(self.lds_fence, LdsFenceState::Fenced | LdsFenceState::AfterRead),
                (false, true) => !matches!(self.lds_fence, LdsFenceState::Fenced | LdsFenceState::AfterWrite),
                _ => self.lds_fence != LdsFenceState::Fenced,
            };
            if need_pre {
                self.tgsm_fence();
            }
        }
        if self
            .split_lds
            .as_ref()
            .is_some_and(|p| p.before_inst.contains(&(b, i)))
        {
            self.lds_meeting();
        }
        let r = match &inst.fields {
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { .. } if name == "s_barrier" && self.no_barrier.contains(&b) => Ok(()),
            Fields::Sopp { .. } if name == "s_barrier" => {
                // Thread-group sync with a shared-memory fence, and a UAV
                // fence when the program writes UAVs (the waits before an
                // s_barrier make those writes visible on the console).
                let mut mode = if self.writes_uavs { 1 | 2 | 8 } else { 1 | 8 };
                // Without the wait for the group (bit 0) where not every
                // lane arrives, or where the switch says so.
                let waits = match super::group_sync() {
                    0 => false,
                    1 => !self.fence_only.contains(&b),
                    _ => true,
                };
                if !waits {
                    mode &= !1;
                }
                let mode = self.s.m.i32(mode);
                let void = self.s.t.void;
                let barrier = self
                    .s
                    .op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
                if let V::Inst(id) = barrier
                    && waits
                {
                    self.title_waits.insert(id);
                }
                self.lds_fence = LdsFenceState::Fenced;
                Ok(())
            }
            Fields::Sopp { .. } => Ok(()),
            Fields::Smem { .. } => self.smem(inst, (b, i)),
            Fields::Valu(_) if name.starts_with("v_interp_") => self.interp(inst, (b, i)),
            Fields::Valu(_) => {
                let guarded_u = self.active_guard.is_none()
                    && self.guard_depth == 0
                    && matches!(
                        inst.writes[..],
                        [(Reg::V(_), w)] if self.guarded_uniform_plan.contains_key(&w)
                    )
                    && self.guarded_uniform_inputs_ready(inst);
                self.use_guarded_uniform = guarded_u;
                let res = self.valu(inst, b, i);
                self.use_guarded_uniform = false;
                res
            }
            Fields::Vintrp { .. } => self.interp(inst, (b, i)),
            // The ray and node test. A failure is a refusal at once: an
            // instruction without a side effect otherwise only stops the
            // program where its results are needed, and two trace programs
            // came out without their test that way.
            Fields::Image { .. } if name.starts_with("image_bvh") => {
                return self
                    .bvh(inst, b, i)
                    .map_err(|why| unsupported(offset, why));
            }
            Fields::Image { .. } => self.image(inst, b, i),
            Fields::Buffer { .. } => self.buffer(inst, b, i),
            Fields::Exp { .. } => self.export(b, i),
            Fields::Ds { .. } => self.ds(inst, b, i),
            Fields::Flat { .. } if name.starts_with("global_") => self.flat(inst, b, i),
            Fields::Flat { .. } => Err("flat memory"),
        };
        match r {
            Ok(()) => {
                if let Some((reads, writes)) = lds_access {
                    if writes {
                        let next = self.x.p.blocks[b].insts[i + 1..].iter().find_map(|ni| {
                            if ni.name() == "s_barrier" && !self.no_barrier.contains(&b) {
                                Some(Ok(()))
                            } else {
                                lds_mem_access(ni).map(Err)
                            }
                        });
                        match next {
                            Some(Err((false, true))) | Some(Ok(())) => {
                                self.lds_fence = LdsFenceState::AfterWrite;
                            }
                            _ => {
                                self.tgsm_fence();
                                self.lds_fence = LdsFenceState::Fenced;
                            }
                        }
                    } else if reads {
                        self.lds_fence = LdsFenceState::AfterRead;
                    }
                }
                Ok(())
            }
            Err(why) if effect => Err(unsupported(offset, why)),
            Err(why) => {
                for &(_, v) in &inst.writes {
                    self.vals.insert(v, Val::Missing(why));
                }
                Ok(())
            }
        }
    }

    /// Thread-group shared-memory fence without thread-group execution sync (`GroupMemoryBarrier`).
    /// Safe in divergent branches and multi-wave workgroups; blocks LLVM/IGC `LoadPRE` across
    /// lane branches and flushes Intel Xe-HPG async SLM stores before subsequent lane reads.
    fn tgsm_fence(&mut self) {
        let mode = self.s.m.i32(8);
        let void = self.s.t.void;
        self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// The two host waves of a console wave meet (a group barrier with a shared-memory
    /// fence): LDS writes before are seen by reads after.
    fn lds_meeting(&mut self) {
        let mode = self.s.m.i32(meeting_mode());
        let void = self.s.t.void;
        if let V::Inst(id) = self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]) {
            self.split_lds_barriers.push((self.cur, id));
        }
    }

    /// Whether `v` is a register no program reads as a number: a descriptor dword without
    /// a host value ([`Self::stale`]), a lane mask's dword (outside compute, where a ballot
    /// gives the mask as data), or a join of only such values. Compiled code joins numbers
    /// with numbers: where one of these meets numbers at a join, the register is dead on
    /// that path (a variable set in one arm of a branch, its use behind a flag kept in a
    /// VGPR).
    fn dead(&self, v: Value, seen: &mut Vec<Value>) -> bool {
        if self.stale.contains(&v) {
            return true;
        }
        let st = self.x.st;
        if self.mask_data != MaskData::Console
            && (st.masks.contains_key(&v) || st.highs.contains_key(&v))
        {
            return true;
        }
        let Some(&(b, i)) = self.phi_at.get(&v) else {
            return false;
        };
        if seen.contains(&v) {
            return true;
        }
        seen.push(v);
        self.x.p.blocks[b].phis[i]
            .args
            .iter()
            .all(|&a| self.dead(a, seen))
    }

    /// `s_bcnt1_i32_b*` of the lanes that differ from the first lane's value:
    /// `v_readfirstlane_b32 s, v`, `v_cmp_eq_u32 m, s, v`, `s_xor_b* d, m, exec`. The
    /// compiler tests a value for being the same in the whole wave this way, to take a
    /// scalar path; both paths give each lane the same result, so the lanes of a host
    /// wave may ask it of their own first lane, whatever the wave's size.
    fn uniform_test(&self, inst: &Inst) -> bool {
        let p = self.x.p;
        let writer = |v: Value| -> Option<&'a Inst> {
            let b = *self.def_block.get(&v)?;
            p.blocks[b]
                .insts
                .iter()
                .find(|i| i.writes.iter().any(|w| w.1 == v))
        };
        let scalar = |i: &Inst, op: &Operand| match *op {
            Operand::Scalar { code, .. } if code != NULL && code != EXEC => i.read(Reg::S(code)),
            _ => None,
        };
        if !inst.name().starts_with("s_bcnt1_i32_") {
            return false;
        }
        let Fields::Sop { src, .. } = &inst.fields else {
            return false;
        };
        let Some(xor) = src.first().and_then(|o| scalar(inst, o)).and_then(writer) else {
            return false;
        };
        let Fields::Sop { src, .. } = &xor.fields else {
            return false;
        };
        if !matches!(xor.name(), "s_xor_b64" | "s_xor_b32")
            || !src
                .iter()
                .any(|o| matches!(o, Operand::Scalar { code: EXEC, .. }))
        {
            return false;
        }
        let Some(cmp) = src.iter().find_map(|o| scalar(xor, o)).and_then(writer) else {
            return false;
        };
        let Fields::Valu(f) = &cmp.fields else {
            return false;
        };
        if !matches!(cmp.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32") || f.sdwa.is_some() || f.dpp.is_some() {
            return false;
        }
        let lanes = f.src.iter().find_map(|o| match *o {
            Operand::Vector { reg, .. } => cmp.read(Reg::V(reg)),
            _ => None,
        });
        let first = f.src.iter().find_map(|o| scalar(cmp, o)).and_then(writer);
        lanes.is_some()
            && first.is_some_and(|fl| {
                fl.name() == "v_readfirstlane_b32"
                    && matches!(&fl.fields, Fields::Valu(g)
                        if matches!(g.src.first(), Some(&Operand::Vector { reg, .. })
                            if fl.read(Reg::V(reg)) == lanes))
            })
    }

    fn is_mask(&self, v: Option<Value>) -> bool {
        v.is_some_and(|v| self.x.st.masks.contains_key(&v))
    }

    fn sop(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let scc = inst.write(Reg::Scc);
        let dst_code = match dst {
            Some(Operand::Scalar { code, .. }) => Some(*code),
            _ => None,
        };
        let lo = dst_code.and_then(|c| inst.write(Reg::S(c)));
        if inst.write(Reg::S(EXEC)).is_some() || self.is_mask(lo) {
            return Err(LANE_MASK);
        }
        if matches!(
            name,
            "s_setreg_imm32_b32" | "s_setreg_b32" | "s_swappc_b64" | "s_version"
        ) || name.starts_with("s_waitcnt")
        {
            // shortcut: the float MODE register is not modelled; s_swappc_b64 is the
            // vertex fetch call, whose results arrive as inputs.
            return Err("a register the emitter does not model");
        }
        if name == "s_getpc_b64" {
            // The address of the next instruction is no number the host has: tables in
            // the code are read by their tracked address. As a number the counter is
            // that instruction's offset in the code, so an address paths join before
            // one load is the byte in the code, whichever table each path took
            // (resource tracking gives such a join as the computed term, with no base).
            let z = self.s.m.i32(0);
            let at = self.s.m.i32(inst.machine.offset as u32 + 4);
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            self.set(lo, Val::I32(at));
            self.set(hi, Val::I32(z));
            return Ok(());
        }
        let c = self.cur;
        let src32 = |l: &mut Self, k: usize| -> Result<V, Why> {
            // SOPK arithmetic reads its destination as the first source.
            if k == 0 && matches!(name, "s_addk_i32" | "s_mulk_i32") {
                let d = dst.as_ref().ok_or("a missing operand")?;
                return l.operand(inst, d);
            }
            let op = src.get(k).ok_or("a missing operand")?;
            l.operand(inst, op)
        };
        let sext16 = |l: &mut Self| l.s.m.i32(i32::from(imm.unwrap_or(0) as i16) as u32);
        // Dword `h` of 64-bit source `k` (inline constants sign-extend).
        let half = |l: &mut Self, k: usize, h: u8| -> Result<V, Why> {
            match src.get(k) {
                Some(&Operand::Scalar { code, .. }) if code != NULL => {
                    let v = inst.read(Reg::S(code + h)).ok_or("an unread operand")?;
                    l.i32_of(v)
                }
                Some(op) if h == 0 => l.operand(inst, op),
                Some(Operand::Const(k)) => {
                    let x = crate::resource::inline(*k).ok_or("a special operand")?;
                    Ok(l.s.m.i32(if (x as i32) < 0 { u32::MAX } else { 0 }))
                }
                _ => Ok(l.s.m.i32(0)),
            }
        };
        if let Some(op) = name.strip_prefix("s_bitcmp") {
            // SCC is whether bit src1 (mod 32, or mod 64 for the 64-bit form)
            // of src0 is clear (bitcmp0) or set (bitcmp1).
            let (bit, k31) = (src32(self, 1)?, self.s.m.i32(31));
            let idx = self.s.m.bin(c, Bin::And, bit, k31);
            let word = if op.ends_with("_b64") {
                let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                let k32 = self.s.m.i32(32);
                let upper = self.s.m.bin(c, Bin::And, bit, k32);
                let z = self.s.m.i32(0);
                let upper = self.s.m.cmp(c, pred::NE, upper, z);
                self.s.m.select(c, upper, b, a)
            } else {
                src32(self, 0)?
            };
            let shifted = self.s.m.bin(c, Bin::LShr, word, idx);
            let one = self.s.m.i32(1);
            let tested = self.s.m.bin(c, Bin::And, shifted, one);
            let want = self.s.m.i32(u32::from(op.starts_with('1')));
            let r = self.s.m.cmp(c, pred::EQ, tested, want);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmp_").filter(|o| o.ends_with("_u64")) {
            // eq and lg only: both dwords.
            let mut r = None;
            for h in 0..2 {
                let (a, b) = (half(self, 0, h)?, half(self, 1, h)?);
                let e = self.s.m.cmp(c, pred::EQ, a, b);
                r = Some(match r {
                    Some(x) => self.s.m.bin(c, Bin::And, x, e),
                    None => e,
                });
            }
            let mut r = r.expect("two dwords");
            if op.starts_with("lg") {
                let t = self.s.m.bool(true);
                r = self.s.m.bin(c, Bin::Xor, r, t);
            }
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_")) {
            let (a, b) = if name.starts_with("s_cmpk_") {
                let b = if op.ends_with("_i32") {
                    sext16(self)
                } else {
                    self.s.m.i32(u32::from(imm.unwrap_or(0)))
                };
                (src32(self, 0)?, b)
            } else {
                if op.ends_with("64") {
                    return Err("a 64-bit scalar compare");
                }
                (src32(self, 0)?, src32(self, 1)?)
            };
            let signed = op.ends_with("_i32");
            let p = match &op[..2] {
                "eq" => pred::EQ,
                "lg" => pred::NE,
                "gt" if signed => pred::SGT,
                "ge" if signed => pred::SGE,
                "lt" if signed => pred::SLT,
                "le" if signed => pred::SLE,
                "gt" => pred::IUGT,
                "ge" => pred::IUGE,
                "lt" => pred::IULT,
                "le" => pred::IULE,
                _ => return Err("a scalar compare"),
            };
            let r = self.s.m.cmp(c, p, a, b);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
        if wide {
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            let nonzero = |l: &mut Self, a: V, b: V| {
                let o = l.s.m.bin(c, Bin::Or, a, b);
                let z = l.s.m.i32(0);
                l.s.m.cmp(c, pred::NE, o, z)
            };
            return match name {
                "s_bcnt1_i32_b64" => {
                    let can_wave_any = !self.local
                        && (self.group_any_lds.is_some()
                            || (self.console_lanes
                                && self.mask_data == MaskData::Console
                                && !(self.exchange.is_none() && self.halves.is_some())));
                    if can_wave_any
                        && lo.is_none_or(|v| !self.value_max_use.contains_key(&v))
                        && let Some(scc_v) = scc
                        && let Some(m) = self.x.st.scc_some.get(&scc_v).copied().or_else(|| {
                            (self.group_any_lds.is_some()
                                || (self.all_lanes(self.cur_ir)
                                    && self.value_max_use.contains_key(&scc_v)))
                            .then(|| bcnt1_mask(inst, self.x.st))
                            .flatten()
                        })
                    {
                        let s = self.wave_any_for_scc(scc_v, m)?;
                        self.set(scc, Val::Bit(s));
                        return Ok(());
                    }
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let i32t = self.s.t.i32;
                    let na = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[a]);
                    let nb = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[b]);
                    let r = self.s.m.bin(c, Bin::Add, na, nb);
                    self.set(lo, Val::I32(r));
                    let z = self.s.m.i32(0);
                    let s = self.s.m.cmp(c, pred::NE, r, z);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_ff1_i32_b64" => {
                    // The lowest set bit; -1 for none (as DXIL's first bit low).
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let i32t = self.s.t.i32;
                    let fa = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[a]);
                    let fb = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[b]);
                    let (z, k32) = (self.s.m.i32(0), self.s.m.i32(32));
                    let fb32 = self.s.m.bin(c, Bin::Add, fb, k32);
                    let none = self.s.m.cmp(c, pred::EQ, b, z);
                    let fb = self.s.m.select(c, none, fb, fb32);
                    let low = self.s.m.cmp(c, pred::NE, a, z);
                    let r = self.s.m.select(c, low, fa, fb);
                    self.set(lo, Val::I32(r));
                    Ok(())
                }
                "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
                | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_not_b64" => {
                    let ones = self.s.m.i32(u32::MAX);
                    let mut r = Vec::new();
                    for h in 0..2u8 {
                        let a = half(self, 0, h)?;
                        let x = if name == "s_not_b64" {
                            self.s.m.bin(c, Bin::Xor, a, ones)
                        } else {
                            let mut b = half(self, 1, h)?;
                            if name.contains("n2") {
                                b = self.s.m.bin(c, Bin::Xor, b, ones);
                            }
                            let op = match &name[2..5] {
                                "and" | "nan" => Bin::And,
                                "or_" | "orn" | "nor" => Bin::Or,
                                _ => Bin::Xor,
                            };
                            let x = self.s.m.bin(c, op, a, b);
                            if matches!(name, "s_nand_b64" | "s_nor_b64" | "s_xnor_b64") {
                                self.s.m.bin(c, Bin::Xor, x, ones)
                            } else {
                                x
                            }
                        };
                        r.push(x);
                    }
                    self.set(lo, Val::I32(r[0]));
                    self.set(hi, Val::I32(r[1]));
                    let s = nonzero(self, r[0], r[1]);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let n = src32(self, 1)?;
                    let i64t = self.s.m.int(64);
                    self.s.flags |= flags::INT64;
                    let a = self.s.m.cast(c, Cast::ZExt, a, i64t);
                    let b = self.s.m.cast(c, Cast::ZExt, b, i64t);
                    let k32 = self.s.m.int_const(i64t, 32);
                    let b = self.s.m.bin(c, Bin::Shl, b, k32);
                    let x = self.s.m.bin(c, Bin::Or, a, b);
                    let k63 = self.s.m.i32(63);
                    let n = self.s.m.bin(c, Bin::And, n, k63);
                    let n = self.s.m.cast(c, Cast::ZExt, n, i64t);
                    let op = match name {
                        "s_lshl_b64" => Bin::Shl,
                        "s_lshr_b64" => Bin::LShr,
                        _ => Bin::AShr,
                    };
                    let r = self.s.m.bin(c, op, x, n);
                    let rl = self.s.m.cast(c, Cast::Trunc, r, self.s.t.i32);
                    let rh = self.s.m.bin(c, Bin::LShr, r, k32);
                    let rh = self.s.m.cast(c, Cast::Trunc, rh, self.s.t.i32);
                    self.set(lo, Val::I32(rl));
                    self.set(hi, Val::I32(rh));
                    let s = nonzero(self, rl, rh);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_mov_b64" => {
                    // Each half by itself: two numbers that travel as a pair (two scalars
                    // parked in neighbouring VGPR lanes, say) need not both have a value.
                    for (h, v) in [(0, lo), (1, hi)] {
                        let val = match half(self, 0, h) {
                            Ok(a) => Val::I32(a),
                            Err(why) => Val::Missing(why),
                        };
                        self.set(v, val);
                    }
                    Ok(())
                }
                "s_cselect_b64" => {
                    let cond = self.scc_in(inst)?;
                    for (h, v) in [(0, lo), (1, hi)] {
                        let (a, b) = (half(self, 0, h)?, half(self, 1, h)?);
                        let r = self.s.m.select(c, cond, a, b);
                        self.set(v, Val::I32(r));
                    }
                    Ok(())
                }
                _ => Err(name),
            };
        }
        let m = &mut self.s.m;
        let _ = m;
        let (r, carry): (V, Option<V>) = match name {
            "s_mov_b32" => (src32(self, 0)?, None),
            "s_movk_i32" => (sext16(self), None),
            "s_cselect_b32" => {
                let cond = self.scc_in(inst)?;
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.s.m.select(c, cond, a, b), None)
            }
            "s_brev_b32" => {
                let a = src32(self, 0)?;
                let r = self
                    .s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a]);
                (r, None)
            }
            "s_not_b32" => {
                let a = src32(self, 0)?;
                let ones = self.s.m.i32(u32::MAX);
                (self.s.m.bin(c, Bin::Xor, a, ones), None)
            }
            "s_add_u32" | "s_add_i32" | "s_addk_i32" => {
                let a = src32(self, 0)?;
                let b = if name == "s_addk_i32" {
                    sext16(self)
                } else {
                    src32(self, 1)?
                };
                let r = self.s.m.bin(c, Bin::Add, a, b);
                let carry = if name == "s_add_u32" {
                    Some(self.s.m.cmp(c, pred::IULT, r, a))
                } else {
                    None
                };
                (r, carry)
            }
            "s_sub_u32" | "s_sub_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let r = self.s.m.bin(c, Bin::Sub, a, b);
                let carry = (name == "s_sub_u32").then(|| self.s.m.cmp(c, pred::IULT, a, b));
                (r, carry)
            }
            "s_addc_u32" | "s_subb_u32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let cin = self.scc_in(inst)?;
                let (r, carry) = self.add_sub_carry(c, name == "s_addc_u32", a, b, Some(cin));
                (r, Some(carry))
            }
            "s_mul_i32" | "s_mulk_i32" => {
                let a = src32(self, 0)?;
                let b = if name == "s_mulk_i32" {
                    sext16(self)
                } else {
                    src32(self, 1)?
                };
                (self.s.m.bin(c, Bin::Mul, a, b), None)
            }
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.mul_hi(a, b, name.ends_with("i32")), None)
            }
            "s_flbit_i32_b32" | "s_flbit_i32" => {
                // The first bit from the top (differing from the sign for
                // the signed form), -1 for none: DXIL's first-bit-high.
                let a = src32(self, 0)?;
                let op = if name == "s_flbit_i32_b32" { 33 } else { 34 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                (r, None)
            }
            "s_ff1_i32_b32" | "s_bcnt1_i32_b32" => {
                // First set bit (-1 for zero, as DXIL's), or the bit count.
                let a = src32(self, 0)?;
                let op = if name == "s_ff1_i32_b32" { 32 } else { 31 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                (r, None)
            }
            "s_bfe_u32" | "s_bfe_i32" => {
                // src1: offset in bits 0-4, width in bits 16-22.
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let (k16, k127) = (self.s.m.i32(16), self.s.m.i32(0x7F));
                let w = self.s.m.bin(c, Bin::LShr, b, k16);
                let w = self.s.m.bin(c, Bin::And, w, k127);
                (self.bfe(a, b, w, name == "s_bfe_i32"), None)
            }
            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
            | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" => {
                let (a, mut b) = (src32(self, 0)?, src32(self, 1)?);
                let ones = self.s.m.i32(u32::MAX);
                if name.contains("n2") {
                    b = self.s.m.bin(c, Bin::Xor, b, ones);
                }
                let op = match &name[2..5] {
                    "and" | "nan" => Bin::And,
                    "or_" | "orn" | "nor" => Bin::Or,
                    _ => Bin::Xor,
                };
                let mut r = self.s.m.bin(c, op, a, b);
                if matches!(name, "s_nand_b32" | "s_nor_b32" | "s_xnor_b32") {
                    r = self.s.m.bin(c, Bin::Xor, r, ones);
                }
                (r, None)
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k31 = self.s.m.i32(31);
                let b = self.s.m.bin(c, Bin::And, b, k31);
                let op = match name {
                    "s_lshl_b32" => Bin::Shl,
                    "s_lshr_b32" => Bin::LShr,
                    _ => Bin::AShr,
                };
                (self.s.m.bin(c, op, a, b), None)
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k = self.s.m.i32(u32::from(name.as_bytes()[6] - b'0'));
                let t = self.s.m.bin(c, Bin::Shl, a, k);
                (self.s.m.bin(c, Bin::Add, t, b), None)
            }
            "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let p = match name {
                    "s_min_u32" => pred::IULT,
                    "s_max_u32" => pred::IUGT,
                    "s_min_i32" => pred::SLT,
                    _ => pred::SGT,
                };
                let t = self.s.m.cmp(c, p, a, b);
                (self.s.m.select(c, t, a, b), None)
            }
            "s_abs_i32" => {
                let a = src32(self, 0)?;
                let z = self.s.m.i32(0);
                let neg = self.s.m.cmp(c, pred::SLT, a, z);
                let n = self.s.m.bin(c, Bin::Sub, z, a);
                (self.s.m.select(c, neg, n, a), None)
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                // Sets (clears) bit src[4:0] of the destination it reads.
                let old = self.operand(inst, dst.as_ref().ok_or("a missing operand")?)?;
                let a = src32(self, 0)?;
                let (k31, one) = (self.s.m.i32(31), self.s.m.i32(1));
                let a = self.s.m.bin(c, Bin::And, a, k31);
                let bit = self.s.m.bin(c, Bin::Shl, one, a);
                if name == "s_bitset1_b32" {
                    (self.s.m.bin(c, Bin::Or, old, bit), None)
                } else {
                    let ones = self.s.m.i32(u32::MAX);
                    let nb = self.s.m.bin(c, Bin::Xor, bit, ones);
                    (self.s.m.bin(c, Bin::And, old, nb), None)
                }
            }
            "s_bfm_b32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k31 = self.s.m.i32(31);
                let one = self.s.m.i32(1);
                let a = self.s.m.bin(c, Bin::And, a, k31);
                let b = self.s.m.bin(c, Bin::And, b, k31);
                let m = self.s.m.bin(c, Bin::Shl, one, a);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                (self.s.m.bin(c, Bin::Shl, m, b), None)
            }
            _ => return Err(name),
        };
        self.set(lo, Val::I32(r));
        if let Some(scc) = scc {
            let val = match carry {
                Some(k) => Val::Bit(k),
                None if matches!(
                    name,
                    "s_mov_b32"
                        | "s_movk_i32"
                        | "s_cselect_b32"
                        | "s_brev_b32"
                        | "s_mul_i32"
                        | "s_mulk_i32"
                ) =>
                {
                    return Ok(());
                }
                None if name.starts_with("s_add") || name.starts_with("s_sub") => {
                    Val::Missing("the carry of a scalar operation")
                }
                None => {
                    let z = self.s.m.i32(0);
                    Val::Bit(self.s.m.cmp(c, pred::NE, r, z))
                }
            };
            self.vals.insert(scc, val);
        }
        Ok(())
    }

    /// `a + b (+ cin)` or `a - b (- cin)` with the carry (borrow) out, as the
    /// scalar and vector add-with-carry instructions set it.
    fn add_sub_carry(&mut self, c: usize, add: bool, a: V, b: V, cin: Option<V>) -> (V, V) {
        let op = if add { Bin::Add } else { Bin::Sub };
        let mut r = self.s.m.bin(c, op, a, b);
        // Without a carry in: a + b wraps below a; a - b borrows when a < b.
        let mut carry = if add {
            self.s.m.cmp(c, pred::IULT, r, a)
        } else {
            self.s.m.cmp(c, pred::IULT, a, b)
        };
        if let Some(cin) = cin {
            let one = self.s.m.cast(c, Cast::ZExt, cin, self.s.t.i32);
            let t = r;
            r = self.s.m.bin(c, op, t, one);
            // The carry in carries on when the partial result is all ones
            // (add) or zero (sub).
            let edge = self.s.m.i32(if add { u32::MAX } else { 0 });
            let at_edge = self.s.m.cmp(c, pred::EQ, t, edge);
            let more = self.s.m.bin(c, Bin::And, cin, at_edge);
            carry = self.s.m.bin(c, Bin::Or, carry, more);
        }
        (r, carry)
    }

    fn scc_in(&mut self, inst: &Inst) -> Result<V, Why> {
        let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
        match self.get(v)? {
            Val::Bit(x) => Ok(x),
            _ => Err("SCC without a value"),
        }
    }

    /// Whether the dwords of one console scalar buffer load are coalesced into
    /// 4-dword `rawBufferLoad.f32` calls in experimental WIDE lowering (`bitcode::opt::WIDE`).
    fn wide_loads(&self, picked: bool) -> bool {
        if super::shader_opt() & super::bitcode::opt::WIDE == 0 {
            return false;
        }
        if super::wide_cs_only() {
            return !picked && self.x.native.stage == HwStage::Cs;
        }
        true
    }

    /// Reads `count` dwords from byte `addr` of raw view `h` in chunks of up to 4 dwords.
    fn raw_dwords(&mut self, h: V, addr: V, count: u32) -> Vec<V> {
        let c = self.cur;
        let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mut out = Vec::with_capacity(count as usize);
        for first in (0..count).step_by(4) {
            let n = (count - first).min(4);
            let off = self.s.m.i32(4 * first);
            let a = self.s.m.bin(c, Bin::Add, addr, off);
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[h, a, u, mask, al],
            );
            for k in 0..n {
                let x = self.s.m.extract(c, r, k);
                out.push(self.as_int(x));
            }
        }
        out
    }

    fn smem(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let Fields::Smem {
            data,
            offset,
            soffset,
            cache,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if let Some(a) = self.scalar.get(&site).copied().filter(|a| a.param == CODE) {
            return self.code_smem(inst, a);
        }
        if self.scalar.get(&site).is_some_and(|a| a.param == MEMORY) {
            return self.memory_smem(inst);
        }
        let Some(rest) = name.strip_prefix("s_buffer_load_dword") else {
            return self.descriptor_data(inst, site);
        };
        let count = match rest {
            "" => 1,
            "x2" => 2,
            "x4" => 4,
            "x8" => 8,
            "x16" => 16,
            _ => return Err("a scalar buffer load"),
        };
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err("a scalar buffer load");
        };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked descriptor")?;
        let kind = self.used_kind(src);
        let c = self.cur;
        let (base, extra) = self.built_offset(src)?;
        let offset = &((*offset as u32).wrapping_add(base) as i32);
        let mut addr = self.s.m.i32(*offset as u32);
        if let Some(x) = extra {
            addr = self.s.m.bin(c, Bin::Add, addr, x);
        }
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(inst, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        if matches!(src, Source::Built { address, .. } if address.param == CODE) {
            // A descriptor built around a table in the code.
            for k in 0..count {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
                let x = self.code_dword(a)?;
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        // A buffer the program picks from the view heap by an index it
        // computes (`ResourceHeap`) has no used-resource entry, and the
        // heap holds a buffer view there, not a constant buffer: read as
        // raw bytes, as a table's SRV is below. Read as a constant buffer
        // (the host's validation: "Descriptor Type in Heap: SRV, Register
        // Type: CBV", heap index 17) the loads gave nothing:
        // the title's meshlet culling (BatchCullMeshlets,
        // BatchCullPreSkinnedMeshlets, BatchCullBatchCSMeshlets) reads its
        // batch records, mesh headers and instance transforms this way, so
        // it passed no meshlet and every indirect mesh draw ran empty.
        // The host's table of strides by heap slot tells a buffer view
        // (not 0) from anything else, which is still read as a constant
        // buffer; only the load that fits the slot runs.
        // A view the program writes, or reads with glc, is a UAV: read
        // through a UAV handle below, not picked as a buffer view.
        let uav = self.is_uav(src);
        let picked = match kind {
            None if !uav => self.slot_word(src, false)?,
            None => None,
            Some(_) => None,
        };
        if let Some(stride) = picked {
            let zero = self.s.m.i32(0);
            let use_cbv_tag = super::stride_cbv();
            let cbv_tag = self.s.m.i32(super::STRIDE_CBV);
            let nz = self.s.m.cmp(self.cur, pred::NE, stride, zero);
            let is_buffer = if use_cbv_tag {
                let not_cbv = self.s.m.cmp(self.cur, pred::NE, stride, cbv_tag);
                self.s.m.bin(self.cur, Bin::And, nz, not_cbv)
            } else {
                nz
            };
            let at = self.begin_guarded(Some(is_buffer));
            let h = self.handle(site, src, false, (11, 0))?;
            let mut raw = Vec::new();
            let wide = self.wide_loads(true);
            if wide {
                let dwords = self.raw_dwords(h, addr, count);
                raw.extend(dwords.into_iter().map(|x| (x, zero)));
            }
            for k in 0..if wide { 0 } else { count } {
                let b = self.cur;
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(b, Bin::Add, addr, off);
                let mask = self.s.m.i8(1);
                let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
                let r = self.s.op(
                    b,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    139,
                    &[h, a, u, mask, al],
                );
                let x = self.s.m.extract(b, r, 0);
                let x = self.as_int(x);
                raw.push((x, zero));
            }
            let raw = self.end_guarded(at, &raw);
            // When `VICTORY_STRIDE_CBV=1` (default), only read as a CBV when
            // the host explicitly tagged this heap slot with `STRIDE_CBV`;
            // empty/texture slots (`stride == 0`) return 0 safely. With `=0`,
            // fall back to the legacy `stride == 0` CBV check for A/B isolation.
            let is_cbv = if use_cbv_tag {
                self.s.m.cmp(self.cur, pred::EQ, stride, cbv_tag)
            } else {
                self.s.m.cmp(self.cur, pred::EQ, stride, zero)
            };
            let at = self.begin_guarded(Some(is_cbv));
            let h = self.handle(site, src, false, (13, 0x1_0000))?;
            let mut both = Vec::new();
            for (k, &r) in raw.iter().enumerate() {
                let b = self.cur;
                let off = self.s.m.i32(4 * k as u32);
                let a = self.s.m.bin(b, Bin::Add, addr, off);
                let x = self.cbuffer_dword(h, a);
                both.push((x, r));
            }
            let both = self.end_guarded(at, &both);
            for (k, x) in both.into_iter().enumerate() {
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        if uav || matches!(kind, Some(u) if u.kind == ResourceType::Srv) {
            let h = self.handle(site, src, false, (11 | uav_bits(uav, cache.glc), 0))?;
            if self.wide_loads(false) {
                for (k, x) in self.raw_dwords(h, addr, count).into_iter().enumerate() {
                    self.write(inst, Reg::S(code + k as u8), x, None);
                }
                return Ok(());
            }
            for k in 0..count {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
                let mask = self.s.m.i8(1);
                let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
                let r = self.s.op(
                    c,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    139,
                    &[h, a, u, mask, al],
                );
                let x = self.s.m.extract(c, r, 0);
                let x = self.as_int(x);
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        let h = self.handle(site, src, false, (13, 0x1_0000))?;
        let constant = match addr {
            V::Const(_)
                if matches!(soffset, Operand::Scalar { code: NULL, .. }) && extra.is_none() =>
            {
                Some(*offset as u32)
            }
            _ => None,
        };
        let mut rows: HashMap<u32, V> = HashMap::new();
        for k in 0..count {
            let x = match constant {
                Some(base) => {
                    let byte = base + 4 * k;
                    let row = match rows.get(&(byte >> 4)) {
                        Some(&r) => r,
                        None => {
                            let ri = self.s.m.i32(byte >> 4);
                            let r = self.s.op(
                                c,
                                "cbufferLoadLegacy.i32",
                                Attr::ReadOnly,
                                self.s.t.cbuf_ret,
                                59,
                                &[h, ri],
                            );
                            rows.insert(byte >> 4, r);
                            r
                        }
                    };
                    self.s.m.extract(c, row, (byte >> 2) & 3)
                }
                None => {
                    let off = self.s.m.i32(4 * k);
                    let a = self.s.m.bin(c, Bin::Add, addr, off);
                    self.cbuffer_dword(h, a)
                }
            };
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(())
    }

    fn reads_2d_descriptor_dimensions(&self, inst: &Inst, site: Site, code: u8) -> bool {
        let [Some(width), Some(extent), Some(level)] =
            [1, 2, 3].map(|word| inst.write(Reg::S(code + word)))
        else {
            return false;
        };
        let mut fields = 0;
        for reader in &self.x.p.blocks[site.0].insts[site.1 + 1..] {
            match &reader.fields {
                Fields::Image { dim: 1, .. } => fields |= 16,
                Fields::Sop { src, .. } => {
                    let [Operand::Scalar { code, .. }, bits] = src.as_slice() else {
                        continue;
                    };
                    let Some(value) = reader.read(Reg::S(*code)) else {
                        continue;
                    };
                    fields |= match (value, reader.name(), bits) {
                        (v, "s_lshr_b32", Operand::Const(158)) if v == width => 1,
                        (v, "s_lshl_b32", Operand::Const(130)) if v == extent => 2,
                        (v, "s_bfe_u32", Operand::Literal(0x0010_000e)) if v == extent => 4,
                        (v, "s_bfe_u32", Operand::Literal(0x0004_000c)) if v == level => 8,
                        _ => 0,
                    };
                }
                _ => {}
            }
        }
        fields == 31
    }

    /// A descriptor load (`s_load_dword*` from a table or heap) whose dwords
    /// the code also reads as numbers: the console compiler computes sizes
    /// from descriptor bits (an image's width, height, depth, levels; a
    /// buffer's record count) instead of querying them. Those fields are
    /// rebuilt from the host view's dimensions in the GFX10 layout (image
    /// dword 1 bits 30-31 and dword 2 bits 0-13 width - 1, dword 2 bits
    /// 14-29 height - 1, dword 3 identity swizzle, last level at 16, type at
    /// 28, dword 4 depth or layers - 1; buffer dword 2 the record count).
    // shortcut: the base level reads 0 (the host view starts at its own
    // level 0, so sizes the code shifts by it come out right) and the other
    // dwords (addresses, formats, tiling) have no host value: reading them
    // stops the program.
    fn descriptor_data(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        const OTHER: Why = "a descriptor's address or format read as data";
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            return Err("a scalar memory read as data");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u32,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar memory read as data"),
        };
        // How the program uses the descriptor tells the view's kind: an image or buffer
        // instruction before a scalar buffer load, which reads any buffer.
        let x = self.x;
        let uses = |of: Site| {
            x.res
                .descriptors
                .iter()
                .filter(|d| d.role == Role::Resource)
                .filter_map(move |d| {
                    d.source.leaves().into_iter().find_map(|l| match *l {
                        Source::Loaded { load, first } if load == of => Some((d.site, first)),
                        _ => None,
                    })
                })
        };
        let by_scalar_load = |u: &(Site, u8)| {
            matches!(x.p.blocks[u.0.0].insts[u.0.1].fields, Fields::Smem { .. })
        };
        let use_of = |of: Site| uses(of).find(|u| !by_scalar_load(u)).or_else(|| uses(of).next());
        // The console compiler loads a descriptor again wherever it needs it, and for a
        // size it reads the dwords of a load that nothing uses as a descriptor (a texture
        // picked from the heap by an index held per lane: one load for its width, one for
        // its base level, one for each read of the image). Another load of as many dwords
        // from the same address reads the same descriptor, so what uses that one tells
        // this one's kind. The handle is still made from this load's own operands, which
        // hold here.
        let address = self.scalar.get(&site).copied();
        let twin = || {
            let a = address?;
            let same = |s: Site| x.p.blocks[s.0].insts[s.1].name() == inst.name();
            x.res
                .scalar
                .iter()
                .filter(|(s, b)| *s != site && *b == a && same(*s))
                .find_map(|(s, _)| use_of(*s))
        };
        let use_at = use_of(site).or_else(twin);
        // The dimensions can come from a different heap entry than the 2D image access.
        let image_dimensions = use_at.is_none()
            && count == 8
            && address.is_some_and(|a| {
                a.offset.is_multiple_of(32)
                    && x.native.layout.get(a.param).is_some_and(|p| p.root == RootType::ResourceHeap)
            })
            && self.reads_2d_descriptor_dimensions(inst, site, code);
        if use_at.is_none() && !image_dimensions {
            // A descriptor kept per lane in VGPRs (`Resources::lane_copied`): the code only
            // copies its dwords and compares them, lane against first lane, and every load
            // that reaches those lanes reads one address. Each dword stands in as its place
            // in the table, so the lanes compare equal as they do on the console.
            if self.x.res.lane_copied.contains(&site)
                && let Some(a) = self.scalar.get(&site).copied()
            {
                for k in 0..count {
                    let x = self.s.m.i32(a.offset / 4 + k);
                    self.write(inst, Reg::S(code + k as u8), x, None);
                }
                return Ok(());
            }
            // A sampler's descriptor: no program reads its dwords as numbers, so where one
            // meets numbers at a join the register is dead on that path (`dead`), as a
            // descriptor's address or format is.
            let sampler = x.res.descriptors.iter().any(|d| {
                d.role == Role::Sampler
                    && d.source.leaves().into_iter().any(
                        |l| matches!(*l, Source::Loaded { load, .. } if load == site),
                    )
            });
            if sampler {
                self.stale.extend(inst.writes.iter().map(|w| w.1));
                return Err("a sampler's descriptor read as data");
            }
            // A buffer view the code only takes the address of, to walk
            // the memory behind it (a ray-tracing structure): the address
            // from the host, the other dwords have no value.
            if count <= 4
                && let Some((lo, hi)) = self.view_address(site)
            {
                for k in 0..count {
                    let reg = Reg::S(code + k as u8);
                    match k {
                        0 => self.write(inst, reg, lo, None),
                        1 => self.write(inst, reg, hi, None),
                        _ => {
                            if let Some(v) = inst.write(reg) {
                                self.vals.insert(v, Val::Missing(OTHER));
                                self.stale.insert(v);
                            }
                        }
                    }
                }
                return Ok(());
            }
            if std::env::var_os("VICTORY_DESC_WHY").is_some() {
                eprintln!(
                    "DESC-WHY {:#x} {} scalar={:?} lane_copied={}",
                    inst.machine.offset,
                    inst.name(),
                    address,
                    self.x.res.lane_copied.contains(&site)
                );
            }
            return Err("a descriptor read only as data");
        }
        let first = use_at.map_or(0, |(_, first)| first);
        let src = Source::Loaded { load: site, first };
        let used = self.used_kind(&src);
        let (props, image) = if let Some((at, _)) = use_at {
            let ui = &self.x.p.blocks[at.0].insts[at.1];
            let un = ui.name();
            let uav = un.contains("store") || un.contains("atomic") || self.is_uav(&src);
            let u = uav_bits(uav, false);
            match &ui.fields {
                // A ray-tracing structure in a buffer of the host: read raw.
                Fields::Image { .. } if un.starts_with("image_bvh") => ((11, 0), None),
                Fields::Image { dim, .. } => {
                    let kind = match dim {
                        0 => 1,
                        1 => 2,
                        2 => 4,
                        4 => 6,
                        5 => 7,
                        _ => return Err("an image dimension (cube or MSAA)"),
                    };
                    ((kind | u, 0x409), Some(kind))
                }
                Fields::Buffer { idxen, format, .. } => {
                    let stride = used.map_or(0, |u| u.stride);
                    let props = if un.starts_with("buffer_load_format")
                        || un.starts_with("buffer_store_format")
                    {
                        (10 | u, 0x409)
                    } else if *idxen && format.is_none() && stride >= 4 && stride.is_multiple_of(4) {
                        (12 | u, stride)
                    } else {
                        (11 | u, 0)
                    };
                    if used.is_some_and(|u| u.kind == ResourceType::Cbv) {
                        self.stale.extend(inst.writes.iter().map(|w| w.1));
                        return Err("a constant buffer's descriptor read as data");
                    }
                    (props, None)
                }
                // Read by scalar buffer loads alone: the raw view `smem` reads it through.
                Fields::Smem { .. } if used.is_some_and(|u| u.kind == ResourceType::Srv) => {
                    ((11, 0), None)
                }
                // A constant buffer: nothing of its descriptor is a number.
                Fields::Smem { .. } => {
                    self.stale.extend(inst.writes.iter().map(|w| w.1));
                    return Err("a constant buffer's descriptor read as data");
                }
                _ => return Err("a scalar memory read as data"),
            }
        } else {
            ((2, 0x409), Some(2))
        };
        let uav = props.0 & 0x1000 != 0;
        let h = self.handle(site, &src, false, props)?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let mip = if image.is_some() && !uav {
            self.s.m.i32(0)
        } else {
            self.s.m.undef(i32t)
        };
        let d = self
            .s
            .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
        let field = |l: &mut Self, k: u32| l.s.m.extract(c, d, k);
        let words: Vec<(u32, V)> = match image {
            Some(kind) => {
                let one = self.s.m.i32(1);
                let w = field(self, 0);
                let (height, depth) = match kind {
                    1 => (one, one),
                    2 => (field(self, 1), one),
                    6 => (one, field(self, 1)),
                    _ => (field(self, 1), field(self, 2)),
                };
                let levels = if uav { one } else { field(self, 3) };
                let less = |l: &mut Self, x: V| l.s.m.bin(c, Bin::Sub, x, one);
                let (w, height, depth, levels) = (
                    less(self, w),
                    less(self, height),
                    less(self, depth),
                    less(self, levels),
                );
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let (k30, k2, k14, k16, mask) = (
                    k(self, 30),
                    k(self, 2),
                    k(self, 14),
                    k(self, 16),
                    k(self, 0x3FFF),
                );
                let d1 = self.s.m.bin(c, Bin::Shl, w, k30);
                let hi = self.s.m.bin(c, Bin::LShr, w, k2);
                let hi = self.s.m.bin(c, Bin::And, hi, mask);
                let ht = self.s.m.bin(c, Bin::Shl, height, k14);
                let d2 = self.s.m.bin(c, Bin::Or, hi, ht);
                let ty = [0, 8, 9, 0, 10, 0, 12, 13][kind as usize];
                let base = k(self, 0xFAC | ty << 28);
                let last = self.s.m.bin(c, Bin::Shl, levels, k16);
                let d3 = self.s.m.bin(c, Bin::Or, base, last);
                vec![(1, d1), (2, d2), (3, d3), (4, depth)]
            }
            None => {
                // A raw view counts bytes; the descriptor's record count is in elements.
                let n = field(self, 0);
                let stride = used.map_or(0, |u| u.stride);
                let n = if props.0 & 0xFF == 11 && stride > 1 {
                    let k = self.s.m.i32(stride);
                    self.s.m.bin(c, Bin::UDiv, n, k)
                } else {
                    n
                };
                let mut words = vec![(2, n)];
                // Its address too, where the code computes with it and the
                // host can tell it.
                let computed = (0..2u8).any(|k| {
                    inst.write(Reg::S(code + first + k))
                        .is_some_and(|v| self.computed_with(v, 6))
                });
                if first == 0
                    && computed
                    && let Some((lo, hi)) = self.view_address(site)
                {
                    words.extend([(0, lo), (1, hi)]);
                }
                words
            }
        };
        for k in 0..count {
            let rel = k.wrapping_sub(u32::from(first));
            match words.iter().find(|w| w.0 == rel) {
                Some(&(_, x)) => self.write(inst, Reg::S(code + k as u8), x, None),
                None => {
                    if let Some(v) = inst.write(Reg::S(code + k as u8)) {
                        self.vals.insert(v, Val::Missing(OTHER));
                        self.stale.insert(v);
                    }
                }
            }
        }
        Ok(())
    }

    /// `s_load_dword*` from the program's constant table.
    fn code_smem(&mut self, inst: &Inst, a: Address) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            return Err("a scalar load");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u32,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar load from the code"),
        };
        let c = self.cur;
        let mut addr = self.s.m.i32(a.offset);
        if let Some(value) = a.dynamic {
            let mut d = self.i32_of(value)?;
            // A term held per lane reached the address through
            // `v_readfirstlane_b32`: the first lane's.
            let per_lane = self.def_block.get(&value).is_some_and(|&b| {
                let writes = |i: &Inst| i.writes.iter().any(|w| w.1 == value && matches!(w.0, Reg::V(_)));
                self.x.p.blocks[b].insts.iter().any(writes)
            });
            if per_lane {
                d = self.first_lane(d, None).0;
            }
            addr = self.s.m.bin(c, Bin::Add, addr, d);
        }
        for k in 0..count {
            let off = self.s.m.i32(4 * k);
            let at = self.s.m.bin(c, Bin::Add, addr, off);
            let x = self.code_dword(at)?;
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(())
    }

    /// The dword at a computed byte address of a constant buffer.
    fn cbuffer_dword(&mut self, h: V, a: V) -> V {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let ri = self.s.m.bin(c, Bin::LShr, a, four);
        let r = self.s.op(
            c,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, ri],
        );
        let two = self.s.m.i32(2);
        let three = self.s.m.i32(3);
        let comp = self.s.m.bin(c, Bin::LShr, a, two);
        let comp = self.s.m.bin(c, Bin::And, comp, three);
        let mut x = self.s.m.extract(c, r, 0);
        for j in 1..4 {
            let e = self.s.m.extract(c, r, j);
            let jc = self.s.m.i32(j);
            let is = self.s.m.cmp(c, pred::EQ, comp, jc);
            x = self.s.m.select(c, is, e, x);
        }
        x
    }

    /// `channels` channels of the element at byte `off` of raw buffer `h`,
    /// converted from the GFX10 buffer format `format` as the hardware's
    /// typed loads do (channels past the format's read 0, 0, 0, 1).
    // shortcut: the descriptor's channel swizzle is taken as the identity
    // (it is for raw views and the descriptors code builds), elements of 4
    // bytes or more as dword-aligned. Norm formats divide, which the AMD
    // driver does 1 ULP off the hardware's correctly rounded conversion for
    // some values; correct it with an integer check if a title compares
    // converted values exactly.
    fn format_load(&mut self, h: V, off: V, format: u8, channels: u32) -> Result<Vec<V>, Why> {
        let (bits, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let c = self.cur;
        let total: u32 = bits.iter().sum();
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let load = |l: &mut Self, at: V, n: u32| -> Vec<V> {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                l.s.t.res_ret,
                139,
                &[h, at, u, mask, align],
            );
            (0..n)
                .map(|k| {
                    let x = l.s.m.extract(c, r, k);
                    l.as_int(x)
                })
                .collect()
        };
        let words = if total < 32 {
            // A byte or half inside the dword that holds it.
            let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
            let at = self.s.m.bin(c, Bin::And, off, not3);
            let w = load(self, at, 1)[0];
            let byte = self.s.m.bin(c, Bin::And, off, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            vec![self.s.m.bin(c, Bin::LShr, w, sh)]
        } else {
            load(self, off, total / 32)
        };
        let float = |l: &mut Self, f: V| l.as_int(f);
        let mut out = Vec::new();
        let mut at = 0;
        for &w in bits {
            let word = words[(at / 32) as usize];
            let field = if w == 32 {
                word
            } else {
                let sh = self.s.m.i32(at % 32);
                let t = self.s.m.bin(c, Bin::LShr, word, sh);
                let m = self.s.m.i32((1 << w) - 1);
                self.s.m.bin(c, Bin::And, t, m)
            };
            at += w;
            // Sign-extended from the field's top bit.
            let signed = |l: &mut Self| {
                if w == 32 {
                    return field;
                }
                let k = l.s.m.i32(32 - w);
                let t = l.s.m.bin(c, Bin::Shl, field, k);
                l.s.m.bin(c, Bin::AShr, t, k)
            };
            let f32t = self.s.t.f32;
            let x = match numeric {
                Numeric::Unorm => {
                    let f = self.s.m.cast(c, Cast::UiToFp, field, f32t);
                    let max = self.s.m.f32((((1u64 << w) - 1) as f32).to_bits());
                    let q = self.s.m.bin(c, Bin::SDiv, f, max);
                    float(self, q)
                }
                Numeric::Snorm => {
                    let s = signed(self);
                    let f = self.s.m.cast(c, Cast::SiToFp, s, f32t);
                    let max = self.s.m.f32((((1u64 << (w - 1)) - 1) as f32).to_bits());
                    let q = self.s.m.bin(c, Bin::SDiv, f, max);
                    let lo = self.s.m.f32((-1.0f32).to_bits());
                    let q = self.binary(35, q, lo);
                    float(self, q)
                }
                Numeric::Uscaled => {
                    let f = self.s.m.cast(c, Cast::UiToFp, field, f32t);
                    float(self, f)
                }
                Numeric::Sscaled => {
                    let s = signed(self);
                    let f = self.s.m.cast(c, Cast::SiToFp, s, f32t);
                    float(self, f)
                }
                Numeric::Uint => field,
                Numeric::Sint => signed(self),
                Numeric::Float if w == 32 => field,
                Numeric::Float => {
                    let h = match half_shift(w) {
                        0 => field,
                        k => {
                            let sh = self.s.m.i32(k);
                            self.s.m.bin(c, Bin::Shl, field, sh)
                        }
                    };
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
                    float(self, f)
                }
            };
            out.push(x);
        }
        let one = match numeric {
            Numeric::Uint | Numeric::Sint => 1,
            _ => 1.0f32.to_bits(),
        };
        for k in out.len() as u32..channels {
            out.push(self.s.m.i32(if k == 3 { one } else { 0 }));
        }
        out.truncate(channels as usize);
        Ok(out)
    }

    /// The byte offset a buffer descriptor built around a root descriptor adds
    /// (constant and computed parts); none for other descriptors.
    fn built_offset(&mut self, src: &Source) -> Result<(u32, Option<V>), Why> {
        match src {
            Source::Built { address, .. } => {
                let mut x = match address.dynamic {
                    Some(v) => Some(self.i32_of(v)?),
                    None => None,
                };
                if let Some(bias) = self.root_bias(address.param) {
                    x = Some(match x {
                        Some(d) => self.s.m.bin(self.cur, Bin::Add, d, bias),
                        None => bias,
                    });
                }
                Ok((address.offset, x))
            }
            _ => Ok((0, None)),
        }
    }

    /// For a root view the host binds as a raw view that may begin before
    /// the title's address (`shader.rs` `USER_VIEW_BIAS`): the bytes to add
    /// to offsets through it. Every root UAV, and the root SRVs of programs
    /// with a spilled user-data table (the others keep the views they
    /// have).
    fn root_bias(&mut self, param: usize) -> Option<V> {
        use super::shader::USER_VIEW_BIAS;
        let rp = *self.x.native.layout.get(param)?;
        if rp.root != RootType::Descriptor {
            return None;
        }
        let kind = self
            .x
            .native
            .used
            .iter()
            .find(|u| u.user_data == rp.user_data)
            .map(|u| u.kind);
        let biased = match kind {
            Some(ResourceType::Uav) => true,
            Some(ResourceType::Srv) => crate::spill::is_spilled(self.x.native),
            _ => false,
        };
        biased.then(|| self.host_word(RootType::Other(USER_VIEW_BIAS), rp.slot, 0))
    }

    fn desc_addr(&self, load: Site, first: u8) -> Option<(usize, u32, Option<Value>)> {
        let a = self.scalar.get(&load)?;
        Some((
            a.param,
            a.offset.wrapping_add(4 * u32::from(first)),
            a.dynamic,
        ))
    }

    fn is_uav(&self, src: &Source) -> bool {
        let leaves = src.leaves();
        let in_set = |set: &HashSet<(usize, u32, Option<Value>)>| {
            leaves.iter().any(|l| match **l {
                Source::Loaded { load, first } | Source::Fetched { load, first } => self
                    .desc_addr(load, first)
                    .is_some_and(|a| set.contains(&a)),
                _ => false,
            })
        };
        if in_set(&self.written_uavs) {
            return true;
        }
        match self.used_kind(src) {
            Some(u) => u.kind == ResourceType::Uav,
            None => in_set(&self.glc_uavs),
        }
    }

    /// The used-resource entry a descriptor loaded from a table falls in.
    fn used_kind(&self, src: &Source) -> Option<&'a UsedResource> {
        if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } =
            src
        {
            return self.used_kind(args.first()?);
        }
        if let Source::LanePhi { args, .. } = src {
            return args.iter().flatten().find_map(|a| self.used_kind(a));
        }
        if let Source::Built { address, .. } = src {
            let rp = self.x.native.layout.get(address.param)?;
            return self
                .x
                .native
                .used
                .iter()
                .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
        }
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table {
            return None;
        }
        let dword = (a.offset / 4) + u32::from(*first);
        self.x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)
    }

    /// A handle for the descriptor `src` read at `site`.
    fn handle(
        &mut self,
        site: Site,
        src: &Source,
        sampler: bool,
        props: (u32, u32),
    ) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => {
                let key = (self.cur, *load, *first, sampler, props);
                if let Some(&h) = self.handles.get(&key) {
                    return Ok(h);
                }
                let index = self.heap_index(*load, *first, sampler)?;
                // A waterfall loop's load at the first lane's offset reads
                // each lane's own entry (see `resource::Waterfall`).
                let per_lane = self.x.res.waterfall.loads.contains(load);
                let h = self
                    .s
                    .heap_handle(self.cur, index, sampler, per_lane, props);
                self.handles.insert(key, h);
                Ok(h)
            }
            Source::Constant(words) if sampler => {
                let words: [u32; 4] = words
                    .get(..4)
                    .and_then(|w| w.try_into().ok())
                    .ok_or("a sampler constant")?;
                let n = match self.samplers.iter().position(|w| *w == words) {
                    Some(n) => n,
                    None => {
                        self.samplers.push(words);
                        self.samplers.len() - 1
                    }
                };
                if props.0 & 0x8000 != 0 {
                    // shortcut: one sampler used with and without comparison
                    // would need two static samplers; it becomes a comparison one.
                    self.s.cmp_samplers |= 1 << n;
                }
                Ok(self.s.sampler_handle(self.cur, n as u32))
            }
            Source::Constant(_) => Err("a constant resource descriptor"),
            Source::Built { address, .. } => {
                let rp = *self
                    .x
                    .native
                    .layout
                    .get(address.param)
                    .ok_or("a descriptor built around a table in the code")?;
                let kind = self
                    .x
                    .native
                    .used
                    .iter()
                    .find(|u| u.user_data == rp.user_data)
                    .map(|u| u.kind);
                match (rp.root, kind, props.0) {
                    (RootType::Descriptor, Some(ResourceType::Cbv) | None, 13) => {
                        Ok(self.s.root_cbv_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 11) => {
                        Ok(self.s.root_srv_handle(rp.slot))
                    }
                    // A root UAV: a raw buffer whether the access reads
                    // (11) or writes (11 with the UAV bit). Indexed
                    // accesses reach here as raw ones at index times the
                    // entry's stride (`buffer`).
                    (RootType::Descriptor, Some(ResourceType::Uav), 11 | 0x100b) => {
                        Ok(self.s.root_uav_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 0x100b) => {
                        Err("a write through a root SRV")
                    }
                    _ => Err("a typed root view"),
                }
            }
            Source::Phi { block, args } => {
                let _ = site;
                let phi = self.descriptor_phi(*block, args, sampler, 8)?;
                Ok(self.s.heap_handle(self.cur, phi, sampler, false, props))
            }
            Source::Select { scc, args } => {
                // The heap index of each choice, picked by SCC (uniform).
                let [
                    Source::Loaded { load: a, first: fa },
                    Source::Loaded { load: b, first: fb },
                ] = args[..]
                else {
                    return Err("a descriptor chosen by a condition");
                };
                let cond = match self.get(*scc)? {
                    Val::Bit(x) => x,
                    _ => return Err("SCC without a value"),
                };
                let set = self.heap_index(a, fa, sampler)?;
                let clear = self.heap_index(b, fb, sampler)?;
                let index = self.s.m.select(self.cur, cond, set, clear);
                Ok(self.s.heap_handle(self.cur, index, sampler, false, props))
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                // A descriptor each lane has its own of (a waterfall loop
                // reads it from the first active lane): each lane's heap
                // index, non-uniform.
                let index = self.lane_heap_index(src, sampler)?;
                Ok(self.s.heap_handle(self.cur, index, sampler, true, props))
            }
        }
    }

    /// The heap index a descriptor phi picks. Each predecessor computes its
    /// heap index at its end and the join picks one with a phi; a
    /// predecessor whose descriptor is itself chosen by control flow (a
    /// phi of an earlier join, which dominates it) gives that join's phi,
    /// at most `depth` joins deep.
    fn descriptor_phi(
        &mut self,
        block: usize,
        args: &[Source],
        sampler: bool,
        depth: u32,
    ) -> Result<V, Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let index = match arg {
                Source::Loaded { load, first } => {
                    let here = std::mem::replace(&mut self.cur, at);
                    let index = self.heap_index(*load, *first, sampler);
                    self.cur = here;
                    index?
                }
                Source::Phi { block: inner, args: inner_args } if depth > 0 => {
                    self.descriptor_phi(*inner, inner_args, sampler, depth - 1)?
                }
                _ => return Err(WHY),
            };
            incoming.push((index, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// Channels of buffer format `format`, as [`Self::format_load`] gives
    /// them, as d16 data: 16 bits each, two per dword, low half first (an
    /// odd last high half 0). Integer formats keep their low 16 bits; the
    /// others become f16.
    fn d16_channels(&mut self, format: u8, channels: Vec<V>) -> Result<Vec<V>, Why> {
        let (_, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let c = self.cur;
        let mut halves = Vec::new();
        for x in channels {
            halves.push(if matches!(numeric, Numeric::Uint | Numeric::Sint) {
                let m = self.s.m.i32(0xFFFF);
                self.s.m.bin(c, Bin::And, x, m)
            } else {
                let (f, i32t) = (self.as_float(x), self.s.t.i32);
                self.s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
            });
        }
        let mut out = Vec::new();
        for pair in halves.chunks(2) {
            out.push(match *pair {
                [lo, hi] => {
                    let k16 = self.s.m.i32(16);
                    let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                    self.s.m.bin(c, Bin::Or, lo, hi)
                }
                [lo] => lo,
                _ => unreachable!("chunks of one or two"),
            });
        }
        Ok(out)
    }

    /// Whether the typed buffer view `src` names is one of an integer format,
    /// and whether a signed one (`ResourceHeap` or `Table`).
    fn integer_view(&mut self, src: &Source) -> Result<Option<(V, V)>, Why> {
        let Some(word) = self.slot_word(src, true)? else {
            return Ok(None);
        };
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let [int, signed] = [super::shader::VIEW_INTEGER, super::shader::VIEW_SIGNED].map(|bit| {
            let bit = self.s.m.i32(bit);
            let x = self.s.m.bin(c, Bin::And, word, bit);
            self.s.m.cmp(c, pred::NE, x, zero)
        });
        Ok(Some((int, signed)))
    }

    /// The host's raw word for the buffer view `src` names: its stride,
    /// format kind bits ([`super::shader::VIEW_INTEGER`] / [`super::shader::VIEW_SIGNED`]),
    /// or [`super::STRIDE_CBV`] (`u32::MAX`) for CBVs. Uses
    /// [`super::shader::SLOT_STRIDES`] for `ResourceHeap` and
    /// [`super::shader::SLOT_TABLE_STRIDES`] for `Table` when `allow_table`.
    fn slot_word(&mut self, src: &Source, allow_table: bool) -> Result<Option<V>, Why> {
        let Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        let srv_slot = match self
            .scalar
            .get(load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .map(|p| p.root)
        {
            Some(RootType::ResourceHeap) => super::shader::SLOT_STRIDES,
            Some(RootType::Table) if allow_table => super::shader::SLOT_TABLE_STRIDES,
            _ => return Ok(None),
        };
        let key = (self.cur, *load, *first);
        if let Some(&v) = self.strides.get(&key) {
            return Ok(Some(v));
        }
        let c = self.cur;
        let slot = self.heap_index(*load, *first, false)?;
        // Inside the table whatever the index (lanes that do not run
        // compute one too): a root view has no bounds of its own.
        // Synced with `indexed_slots()` so clamped heaps (1,000,000 on Intel Arc)
        // never read past the host's `strides` buffer.
        let last = self.s.m.i32(super::shader::indexed_slots() - 1);
        let i32t = self.s.t.i32;
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(srv_slot);
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let f = self.s.m.extract(c, r, 0);
        let v = self.as_int(f);
        self.strides.insert(key, v);
        Ok(Some(v))
    }

    /// The heap index of a descriptor that may differ between lanes,
    /// computed in the current block (or, chosen by control flow, at the
    /// join).
    fn lane_heap_index(&mut self, src: &Source, sampler: bool) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
            Source::Fetched { load, first } => self.fetched_index(*load, *first, sampler),
            Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
                let [a, b] = &args[..] else {
                    return Err("a descriptor chosen per lane");
                };
                let cond = if matches!(src, Source::Lanes { .. }) {
                    let &m = self
                        .x
                        .st
                        .masks
                        .get(mask)
                        .ok_or("a descriptor chosen per lane by an untracked mask")?;
                    self.boolean(m, self.cur)?
                } else {
                    match self.get(*mask)? {
                        Val::Bit(x) => x,
                        _ => return Err("SCC without a value"),
                    }
                };
                let set = self.lane_heap_index(a, sampler)?;
                let clear = self.lane_heap_index(b, sampler)?;
                Ok(self.s.m.select(self.cur, cond, set, clear))
            }
            Source::LanePhi { block, args } => {
                // Each predecessor computes its heap index at its end (what
                // it reads is there: the dwords are, on that edge); the join
                // picks the one of the edge the lane came by. An edge no
                // lane reading it takes gives index 0.
                let join =
                    self.block[*block].ok_or("a per-lane descriptor chosen by control flow")?;
                let mut incoming = Vec::new();
                for (&q, arg) in self.x.p.blocks[*block].preds.iter().zip(args) {
                    if self.block[q].is_none() {
                        continue;
                    }
                    let tail =
                        self.tail[q].ok_or("a per-lane descriptor joined from a later block")?;
                    let at = self.edges.get(&(q, *block)).copied().unwrap_or(tail);
                    let index = match arg {
                        Some(arg) => {
                            let here = std::mem::replace(&mut self.cur, at);
                            let index = self.lane_heap_index(arg, sampler);
                            self.cur = here;
                            index?
                        }
                        None => self.s.m.i32(0),
                    };
                    incoming.push((index, at));
                }
                let phi = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(phi, incoming);
                Ok(phi)
            }
            _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
        }
    }

    /// The heap index of the descriptor at dword `first` of what the global
    /// load at `load` reads, in each lane: its address (base plus offsets)
    /// over the descriptor size.
    fn fetched_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        const WHY: Why = "a per-lane descriptor load";
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = li.fields
        else {
            return Err(WHY);
        };
        let c = self.cur;
        // The low dword of the address: SGPR base plus VGPR offset, or the
        // VGPR pair's low half (heap addresses fit in 32 bits).
        let mut at = self.i32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
        if let Some(Operand::Scalar { code, .. }) = saddr
            && code != NULL
        {
            let base = self.i32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
            at = self.s.m.bin(c, Bin::Add, base, at);
        }
        let k = self
            .s
            .m
            .i32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
        at = self.s.m.bin(c, Bin::Add, at, k);
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        Ok(self.s.m.bin(c, Bin::LShr, at, shift))
    }

    /// The heap index of the descriptor at dword `first` of what the scalar
    /// load at `load` reads, computed in the current block.
    fn heap_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Smem {
            base,
            offset,
            soffset,
            ..
        } = &li.fields
        else {
            return Err("a descriptor load");
        };
        let Operand::Scalar { code, .. } = *base else {
            return Err("a descriptor load");
        };
        let c = self.cur;
        let base = li.read(Reg::S(code)).ok_or("a descriptor load")?;
        let mut addr = self.i32_of(base)?;
        let k = self
            .s
            .m
            .i32((*offset as u32).wrapping_add(4 * u32::from(first)));
        addr = self.s.m.bin(c, Bin::Add, addr, k);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(li, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        Ok(self.s.m.bin(c, Bin::LShr, addr, shift))
    }

    fn valu(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if self.x.res.waterfall.compares.contains(&(b, i)) {
            // The first lane's dwords of a waterfall loop are each lane's
            // own (see `resource::Waterfall`).
            self.lane(inst, Some(true));
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
            let free = self.active_guard.is_none()
                && self.guard_depth == 0
                && self.scalars.compares.contains(&(b, i))
                && super::made::operands(self.x.p, inst)
                    .into_iter()
                    .filter(|r| matches!(r, Reg::V(_)))
                    .all(|r| inst.read(r).is_some_and(|x| self.free.contains_key(&x)));
            self.free_on = free;
            let r = if v.dpp.is_some() {
                Err("a compare with DPP")
            } else {
                self.compare(inst, rest)
            };
            self.free_on = false;
            if free
                && r.is_ok()
                && let Some(Operand::Scalar { code, .. }) = v.dst
                && let Some(lo) = inst.write(Reg::S(code))
            {
                self.free_bits.insert(lo);
            }
            if let Err(why) = r {
                for &(_, w) in &inst.writes {
                    self.lane_fail.insert(w, why);
                }
            }
            return r;
        }
        let mut guard = self.guard(b, i)?;
        if let Some(d) = v.dpp {
            let (x, enable) = self.dpp(inst, d)?;
            guard = match (guard, enable) {
                (Some(g), Some(e)) => Some(self.s.m.bin(self.cur, Bin::And, g, e)),
                (g, e) => g.or(e),
            };
            self.src0 = Some(x);
        }
        self.free_on = if self.active_guard.is_none() && self.guard_depth == 0 {
            match inst.writes.as_slice() {
                &[(Reg::V(_), w)] if self.scalars.needed.contains(&w) => {
                    super::made::operands(self.x.p, inst)
                        .into_iter()
                        .filter(|r| matches!(r, Reg::V(_)))
                        .all(|r| inst.read(r).is_some_and(|x| self.free.contains_key(&x)))
                }
                _ => false,
            }
        } else {
            false
        };
        let r = self.valu_op(inst, b, i, guard);
        self.free_on = false;
        self.src0 = None;
        r
    }

    /// DPP: src0 as read from another lane, and which lanes write their
    /// result (none: all).
    fn dpp(&mut self, inst: &Inst, dpp: Dpp) -> Result<(V, Option<V>), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
            return Err("a DPP operand");
        };
        let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("a DPP operand")?)?;
        // Quad permutations and DPP8 stay in groups the pixel layout shares.
        let quad = matches!(dpp, Dpp::Row { ctrl: 0..=0xFF, .. });
        let mesh_quad = self.s.mesh.is_some() && quad;
        if !mesh_quad {
            self.cross_lane(quad)?;
        }
        let c = self.cur;
        let lane = self.lane_index();
        let k = |l: &mut Self, n: u32| l.s.m.i32(n);
        let (sixteen_mask, low) = (k(self, !15), k(self, 15));
        let row = self.s.m.bin(c, Bin::And, lane, sixteen_mask);
        let pos = self.s.m.bin(c, Bin::And, lane, low);
        // Source lane, and whether it lies in the row.
        let (src, inside, masks, zero) = match dpp {
            Dpp::Lanes { sel, .. } => {
                let (seven, not7, three) = (k(self, 7), k(self, !7), k(self, 3));
                let p = self.s.m.bin(c, Bin::And, lane, seven);
                let sh = self.s.m.bin(c, Bin::Mul, p, three);
                let sel = k(self, sel);
                let pick = self.s.m.bin(c, Bin::LShr, sel, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, seven);
                let base = self.s.m.bin(c, Bin::And, lane, not7);
                (self.s.m.bin(c, Bin::Or, base, pick), None, None, false)
            }
            Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                ..
            } => {
                let n = u32::from(ctrl & 15);
                let (src, inside) = match ctrl {
                    0..=0xFF => {
                        let (three, one, not3) = (k(self, 3), k(self, 1), k(self, !3));
                        let p = self.s.m.bin(c, Bin::And, lane, three);
                        let sh = self.s.m.bin(c, Bin::Shl, p, one);
                        let perm = k(self, u32::from(ctrl));
                        let pick = self.s.m.bin(c, Bin::LShr, perm, sh);
                        let pick = self.s.m.bin(c, Bin::And, pick, three);
                        let base = self.s.m.bin(c, Bin::And, lane, not3);
                        (self.s.m.bin(c, Bin::Or, base, pick), None)
                    }
                    0x101..=0x10F | 0x111..=0x11F => {
                        let nn = k(self, n);
                        let left = ctrl < 0x110;
                        let (op, p) = if left {
                            (Bin::Add, pred::IULT)
                        } else {
                            (Bin::Sub, pred::IUGE)
                        };
                        let s = self.s.m.bin(c, op, lane, nn);
                        // Left: pos + n < 16; right: pos >= n.
                        let bound = if left { k(self, 16 - n) } else { nn };
                        (s, Some(self.s.m.cmp(c, p, pos, bound)))
                    }
                    0x121..=0x12F => {
                        let nn = k(self, n);
                        let t = self.s.m.bin(c, Bin::Sub, pos, nn);
                        let t = self.s.m.bin(c, Bin::And, t, low);
                        (self.s.m.bin(c, Bin::Or, row, t), None)
                    }
                    0x140 | 0x141 => {
                        let m = k(self, if ctrl == 0x140 { 15 } else { 7 });
                        let t = self.s.m.bin(c, Bin::Xor, lane, m);
                        (t, None)
                    }
                    0x150..=0x15F => {
                        let nn = k(self, n);
                        (self.s.m.bin(c, Bin::Or, row, nn), None)
                    }
                    0x160..=0x16F => {
                        let nn = k(self, n);
                        (self.s.m.bin(c, Bin::Xor, lane, nn), None)
                    }
                    _ => return Err("a DPP lane pattern"),
                };
                let masks = (row_mask != 0xF || bank_mask != 0xF).then_some((row_mask, bank_mask));
                (src, inside, masks, bound_ctrl)
            }
        };
        let quad_map = match dpp {
            Dpp::Row { ctrl: ctrl @ 0..=0xFF, .. } if self.quad_layout_matches() => {
                Some([0, 1, 2, 3].map(|l| (u32::from(ctrl) >> (2 * l)) & 3))
            }
            _ => None,
        };
        let mut r = if let Some(map) = quad_map {
            self.quad_swizzle(x, map)
        } else {
            self.read_lane(x, src)
        };
        let mut enable = None;
        if let Some(inside) = inside {
            if zero {
                let z = k(self, 0);
                r = self.s.m.select(c, inside, r, z);
            } else {
                enable = Some(inside);
            }
        }
        if let Some((rows, banks)) = masks {
            // Row (16 lanes) and bank (4 lanes of a row) write masks.
            let (four, two, three) = (k(self, 4), k(self, 2), k(self, 3));
            let ri = self.s.m.bin(c, Bin::LShr, lane, four);
            let ri = self.s.m.bin(c, Bin::And, ri, three);
            let bi = self.s.m.bin(c, Bin::LShr, lane, two);
            let bi = self.s.m.bin(c, Bin::And, bi, three);
            let (rm, bm) = (k(self, u32::from(rows)), k(self, u32::from(banks)));
            let rb = self.s.m.bin(c, Bin::LShr, rm, ri);
            let bb = self.s.m.bin(c, Bin::LShr, bm, bi);
            let both = self.s.m.bin(c, Bin::And, rb, bb);
            let (one, z) = (k(self, 1), k(self, 0));
            let both = self.s.m.bin(c, Bin::And, both, one);
            let on = self.s.m.cmp(c, pred::NE, both, z);
            enable = Some(match enable {
                Some(e) => self.s.m.bin(c, Bin::And, e, on),
                None => on,
            });
        }
        Ok((r, enable))
    }

    fn valu_op(&mut self, inst: &Inst, b: usize, i: usize, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let c = self.cur;
        let f = |l: &mut Self, k| l.fsrc(inst, k);
        let s = |l: &mut Self, k| l.src(inst, k);
        let float = |l: &mut Self, r: V| l.write_f(inst, r, guard);
        let int = |l: &mut Self, r: V| l.write_i(inst, r, guard);
        if let Some(r) = self.valu16(inst, name, guard) {
            return r;
        }
        if let Some(op) = name.strip_prefix("v_pk_") {
            return self.packed16(inst, op, guard);
        }
        match name {
            "v_mad_u64_u32" => {
                // a * b + c, c and the result 64 bits wide; the carry out
                // of the sum is this lane's bit of the mask it names.
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let x = self.src64(inst, 2)?;
                let i64t = self.s.m.int(64);
                self.s.flags |= flags::INT64;
                let a = self.s.m.cast(c, Cast::ZExt, a, i64t);
                let b = self.s.m.cast(c, Cast::ZExt, b, i64t);
                let product = self.s.m.bin(c, Bin::Mul, a, b);
                let r = self.s.m.bin(c, Bin::Add, product, x);
                let carry = self.s.m.cmp(c, pred::IULT, r, x);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result");
                };
                let (lo, hi) = self.split64(r);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, carry);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                let n = s(self, 0)?;
                let x = self.src64(inst, 1)?;
                let i64t = self.s.m.int(64);
                let k63 = self.s.m.i32(63);
                let n = self.s.m.bin(c, Bin::And, n, k63);
                let n = self.s.m.cast(c, Cast::ZExt, n, i64t);
                let op = match name {
                    "v_lshlrev_b64" => Bin::Shl,
                    "v_lshrrev_b64" => Bin::LShr,
                    _ => Bin::AShr,
                };
                let r = self.s.m.bin(c, op, x, n);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result");
                };
                let (lo, hi) = self.split64(r);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
                Ok(())
            }
            "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                // Cube-map face coordinates (AMD's ISA): the major axis is z
                // when |z| >= |x| and |z| >= |y|, else y when |y| >= |x|,
                // else x.
                let (x, y, z) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (ax, ay, az) = (self.unary(6, x), self.unary(6, y), self.unary(6, z));
                let zx = self.s.m.cmp(c, pred::OGE, az, ax);
                let zy = self.s.m.cmp(c, pred::OGE, az, ay);
                let zmaj = self.s.m.bin(c, Bin::And, zx, zy);
                let ymaj = self.s.m.cmp(c, pred::OGE, ay, ax);
                let zero = self.s.m.f32(0);
                let neg = |l: &mut Self, v: V| l.s.m.cmp(c, pred::OLT, v, zero);
                let minus = |l: &mut Self, v: V| {
                    let z = l.s.m.f32(0x8000_0000);
                    l.s.m.bin(c, Bin::Sub, z, v)
                };
                let pick = |l: &mut Self, zv: V, yv: V, xv: V| {
                    let t = l.s.m.select(c, ymaj, yv, xv);
                    l.s.m.select(c, zmaj, zv, t)
                };
                let r = match name {
                    "v_cubeid_f32" => {
                        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
                        let (nz, ny, nx) = (neg(self, z), neg(self, y), neg(self, x));
                        let (f5, f4, f3, f2, f1, f0) = (
                            k(self, 5.0),
                            k(self, 4.0),
                            k(self, 3.0),
                            k(self, 2.0),
                            k(self, 1.0),
                            k(self, 0.0),
                        );
                        let zf = self.s.m.select(c, nz, f5, f4);
                        let yf = self.s.m.select(c, ny, f3, f2);
                        let xf = self.s.m.select(c, nx, f1, f0);
                        pick(self, zf, yf, xf)
                    }
                    "v_cubesc_f32" => {
                        let (nz, nx) = (neg(self, z), neg(self, x));
                        let (mx, mz) = (minus(self, x), minus(self, z));
                        let zf = self.s.m.select(c, nz, mx, x);
                        let xf = self.s.m.select(c, nx, z, mz);
                        pick(self, zf, x, xf)
                    }
                    "v_cubetc_f32" => {
                        let ny = neg(self, y);
                        let (my, mz) = (minus(self, y), minus(self, z));
                        let yf = self.s.m.select(c, ny, mz, z);
                        pick(self, my, yf, my)
                    }
                    _ => {
                        let t = pick(self, z, y, x);
                        let two = self.s.m.f32(2.0f32.to_bits());
                        self.s.m.bin(c, Bin::Mul, t, two)
                    }
                };
                float(self, r)
            }
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" => {
                // M0 indexes the source (movrels), the destination (movreld)
                // or both, from the encoded register up to the program's
                // VGPR count (the registers the instruction reads or writes).
                let m0 = self.i32_of(inst.read(Reg::S(crate::ir::M0)).ok_or("M0")?)?;
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("an M0-relative move");
                };
                let indexed_src = name != "v_movreld_b32";
                let value = if indexed_src {
                    let mut r = self.s.m.i32(0);
                    for k in 0..=255u8.saturating_sub(sreg) {
                        let Some(x) = inst.read(Reg::V(sreg + k)) else {
                            break;
                        };
                        let x = self.i32_of(x)?;
                        let kk = self.s.m.i32(u32::from(k));
                        let is = self.s.m.cmp(c, pred::EQ, m0, kk);
                        r = self.s.m.select(c, is, x, r);
                    }
                    r
                } else {
                    s(self, 0)?
                };
                if name == "v_movrels_b32" {
                    return int(self, value);
                }
                for k in 0..=255u8.saturating_sub(dreg) {
                    let Some(_) = inst.write(Reg::V(dreg + k)) else {
                        break;
                    };
                    let old = match inst.read(Reg::V(dreg + k)) {
                        Some(o) => self.i32_of(o)?,
                        None => self.s.m.i32(0),
                    };
                    let kk = self.s.m.i32(u32::from(k));
                    let is = self.s.m.cmp(c, pred::EQ, m0, kk);
                    let x = self.s.m.select(c, is, value, old);
                    self.write_placed(inst, Reg::V(dreg + k), x, guard);
                }
                Ok(())
            }
            "v_swap_b32" => {
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("v_swap_b32");
                };
                let a = self.i32_of(inst.read(Reg::V(dreg)).ok_or("v_swap_b32")?)?;
                let b = self.i32_of(inst.read(Reg::V(sreg)).ok_or("v_swap_b32")?)?;
                self.write_placed(inst, Reg::V(dreg), b, guard);
                if dreg != sreg {
                    self.write_placed(inst, Reg::V(sreg), a, guard);
                }
                Ok(())
            }
            "v_ffbh_u32" | "v_ffbh_i32" => {
                // Counted from the top bit, -1 when none (DXIL's too).
                let a = s(self, 0)?;
                let op = if name == "v_ffbh_u32" { 33 } else { 34 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                int(self, r)
            }
            "v_dot4c_i32_i8" => {
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let acc = self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
                let r = self.dot4_add_packed(acc, a, bb, true);
                int(self, r)
            }
            "v_dot4_i32_i8" | "v_dot4_u32_u8" => {
                if v.clamp || v.neg_hi != 0 {
                    return Err("a saturating or negated dot product");
                }
                let a_raw = s(self, 0)?;
                let a = self.vop3p_half_select(
                    a_raw,
                    v.opsel & 1 != 0,
                    v.opsel_hi & 1 != 0,
                );
                let bb_raw = s(self, 1)?;
                let bb = self.vop3p_half_select(
                    bb_raw,
                    v.opsel >> 1 & 1 != 0,
                    v.opsel_hi >> 1 & 1 != 0,
                );
                let acc = s(self, 2)?;
                let r = self.dot4_add_packed(acc, a, bb, name == "v_dot4_i32_i8");
                int(self, r)
            }
            "v_mov_b32" => {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    let a = f(self, 0)?;
                    return float(self, a);
                }
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32"
            | "v_max_f32" | "v_min_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let r = match name {
                    "v_add_f32" => self.s.m.bin(c, Bin::Add, a, bb),
                    "v_sub_f32" => self.s.m.bin(c, Bin::Sub, a, bb),
                    "v_subrev_f32" => self.s.m.bin(c, Bin::Sub, bb, a),
                    "v_mul_f32" => self.s.m.bin(c, Bin::Mul, a, bb),
                    "v_mul_legacy_f32" => self.legacy_mul(a, bb),
                    "v_max_f32" => self.max_min(true, a, bb),
                    _ => self.max_min(false, a, bb),
                };
                float(self, r)
            }
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
                // shortcut: DXIL has no fused f32 multiply-add; FMad lets the driver fuse.
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = self.fmad(a, bb, cc);
                float(self, r)
            }
            "v_div_scale_f32" => {
                // RDNA2 ISA: src0 = value to scale, src1 = denominator, src2 = numerator.
                let (a, den, num) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (ai, ni, di) = (self.as_int(a), self.as_int(num), self.as_int(den));
                let (k23, k255, kabs) = (
                    self.s.m.i32(23),
                    self.s.m.i32(0xFF),
                    self.s.m.i32(0x7FFF_FFFF),
                );
                let (zero, k23_exp, k232_exp, k96) = (
                    self.s.m.i32(0),
                    self.s.m.i32(23),
                    self.s.m.i32(232),
                    self.s.m.i32(96),
                );
                let exp_of = |l: &mut Self, x: V| {
                    let s = l.s.m.bin(c, Bin::LShr, x, k23);
                    l.s.m.bin(c, Bin::And, s, k255)
                };
                let (e1, e2) = (exp_of(self, ni), exp_of(self, di));
                let n_abs = self.s.m.bin(c, Bin::And, ni, kabs);
                let d_abs = self.s.m.bin(c, Bin::And, di, kabs);
                let z1 = self.s.m.cmp(c, pred::EQ, n_abs, zero);
                let z2 = self.s.m.cmp(c, pred::EQ, d_abs, zero);
                let any_zero = self.s.m.bin(c, Bin::Or, z1, z2);
                let special = {
                    let s1 = self.s.m.cmp(c, pred::EQ, e1, k255);
                    let s2 = self.s.m.cmp(c, pred::EQ, e2, k255);
                    let a12 = self.s.m.bin(c, Bin::Or, s1, s2);
                    self.s.m.bin(c, Bin::Or, a12, any_zero)
                };
                let is_den = self.s.m.cmp(c, pred::EQ, ai, di);
                let diff = self.s.m.bin(c, Bin::Sub, e2, e1);
                let den_tiny = self.s.m.cmp(c, pred::IULE, e2, k23_exp);
                let den_huge = self.s.m.cmp(c, pred::IUGE, e2, k232_exp);
                let num_tiny_exp = self.s.m.cmp(c, pred::IULE, e1, k23_exp);
                let num_huge = self.s.m.cmp(c, pred::IUGE, e1, k232_exp);
                let num_gap = self.s.m.cmp(c, pred::SGE, diff, k96);
                let not_den_huge = {
                    let t = self.s.m.bool(true);
                    self.s.m.bin(c, Bin::Xor, den_huge, t)
                };
                let num_gap = self.s.m.bin(c, Bin::And, num_gap, not_den_huge);
                let num_tiny = self.s.m.bin(c, Bin::Or, num_tiny_exp, num_gap);
                let up_raw = self.s.m.select(c, is_den, den_tiny, num_tiny);
                let dn_raw = self.s.m.select(c, is_den, den_huge, num_huge);
                let not_special = {
                    let t = self.s.m.bool(true);
                    self.s.m.bin(c, Bin::Xor, special, t)
                };
                let up = self.s.m.bin(c, Bin::And, up_raw, not_special);
                let dn = self.s.m.bin(c, Bin::And, dn_raw, not_special);
                let uncancelled = {
                    let x_tiny = self.s.m.bin(c, Bin::Xor, den_tiny, num_tiny);
                    let x_huge = self.s.m.bin(c, Bin::Xor, den_huge, num_huge);
                    self.s.m.bin(c, Bin::Or, x_tiny, x_huge)
                };
                let flag_raw = self.s.m.select(c, is_den, uncancelled, up_raw);
                let flag = self.s.m.bin(c, Bin::And, flag_raw, not_special);
                let k_up = self.s.m.f32(0x5F80_0000);
                let k_dn = self.s.m.f32(0x1F80_0000);
                let a_up = self.s.m.bin(c, Bin::Mul, a, k_up);
                let a_dn = self.s.m.bin(c, Bin::Mul, a, k_dn);
                let r = self.s.m.select(c, dn, a_dn, a);
                let r = self.s.m.select(c, up, a_up, r);
                let qnan = self.s.m.f32(0x7FC0_0000);
                let r = self.s.m.select(c, any_zero, qnan, r);
                float(self, r)?;
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, flag);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_div_fmas_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let m = inst
                    .read(Reg::S(crate::ir::VCC))
                    .and_then(|v| self.x.st.masks.get(&v).copied())
                    .ok_or("v_div_fmas_f32 without VCC")?;
                let vcc = self.boolean(m, c)?;
                let tmp = self.fmad(a, bb, cc);
                let ci = self.as_int(cc);
                let (k23, k255, k128) = (self.s.m.i32(23), self.s.m.i32(0xFF), self.s.m.i32(128));
                let sh = self.s.m.bin(c, Bin::LShr, ci, k23);
                let exp = self.s.m.bin(c, Bin::And, sh, k255);
                let exp_ge = self.s.m.cmp(c, pred::IUGE, exp, k128);
                let (k_up, k_dn) = (self.s.m.f32(0x5F80_0000), self.s.m.f32(0x1F80_0000));
                let scale = self.s.m.select(c, exp_ge, k_up, k_dn);
                let scaled = self.s.m.bin(c, Bin::Mul, tmp, scale);
                let r = self.s.m.select(c, vcc, scaled, tmp);
                float(self, r)
            }
            "v_div_fixup_f32" => {
                let (q, den, num) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (qi, di, ni) = (self.as_int(q), self.as_int(den), self.as_int(num));
                let (ksign, kabs, kinf) = (
                    self.s.m.i32(0x8000_0000),
                    self.s.m.i32(0x7FFF_FFFF),
                    self.s.m.i32(0x7F80_0000),
                );
                let (kqnan_bit, kneg_qnan, zero) = (
                    self.s.m.i32(0x0040_0000),
                    self.s.m.i32(0xFFC0_0000),
                    self.s.m.i32(0),
                );
                let sign = {
                    let x = self.s.m.bin(c, Bin::Xor, ni, di);
                    self.s.m.bin(c, Bin::And, x, ksign)
                };
                let q_abs = self.s.m.bin(c, Bin::And, qi, kabs);
                let d_abs = self.s.m.bin(c, Bin::And, di, kabs);
                let n_abs = self.s.m.bin(c, Bin::And, ni, kabs);
                let q_nan = self.s.m.cmp(c, pred::IUGT, q_abs, kinf);
                let d_nan = self.s.m.cmp(c, pred::IUGT, d_abs, kinf);
                let n_nan = self.s.m.cmp(c, pred::IUGT, n_abs, kinf);
                let d_inf = self.s.m.cmp(c, pred::EQ, d_abs, kinf);
                let n_inf = self.s.m.cmp(c, pred::EQ, n_abs, kinf);
                let d_zero = self.s.m.cmp(c, pred::EQ, d_abs, zero);
                let n_zero = self.s.m.cmp(c, pred::EQ, n_abs, zero);
                let both_inf = self.s.m.bin(c, Bin::And, n_inf, d_inf);
                let both_zero = self.s.m.bin(c, Bin::And, n_zero, d_zero);
                let invalid = self.s.m.bin(c, Bin::Or, both_inf, both_zero);
                let make_inf = {
                    let t = self.s.m.bin(c, Bin::Or, n_inf, d_zero);
                    self.s.m.bin(c, Bin::Or, t, q_nan)
                };
                let make_zero = self.s.m.bin(c, Bin::Or, d_inf, n_zero);
                let signed_q = self.s.m.bin(c, Bin::Or, sign, q_abs);
                let signed_inf = self.s.m.bin(c, Bin::Or, sign, kinf);
                let n_qnan = self.s.m.bin(c, Bin::Or, ni, kqnan_bit);
                let d_qnan = self.s.m.bin(c, Bin::Or, di, kqnan_bit);
                let r = self.s.m.select(c, make_zero, sign, signed_q);
                let r = self.s.m.select(c, make_inf, signed_inf, r);
                let r = self.s.m.select(c, invalid, kneg_qnan, r);
                let r = self.s.m.select(c, d_nan, d_qnan, r);
                let r = self.s.m.select(c, n_nan, n_qnan, r);
                let rf = self.as_float(r);
                float(self, rf)
            }
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let acc = inst.read(Reg::V(reg)).ok_or("an accumulator")?;
                let acc = match self.floats.get(&acc) {
                    Some(&x) => x,
                    None => {
                        let x = self.i32_of(acc)?;
                        self.as_float(x)
                    }
                };
                let r = match name {
                    "v_fmac_f32" => self.fmad(a, bb, acc),
                    "v_mac_f32" => {
                        let m = self.s.m.bin(c, Bin::Mul, a, bb);
                        self.s.m.bin(c, Bin::Add, m, acc)
                    }
                    _ => {
                        let m = self.legacy_mul(a, bb);
                        self.s.m.bin(c, Bin::Add, m, acc)
                    }
                };
                float(self, r)
            }
            "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mad_legacy_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let m = if name == "v_mad_legacy_f32" {
                    self.legacy_mul(a, bb)
                } else {
                    self.s.m.bin(c, Bin::Mul, a, bb)
                };
                let r = self.s.m.bin(c, Bin::Add, m, cc);
                float(self, r)
            }
            "v_max3_f32" | "v_min3_f32" | "v_med3_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = match name {
                    "v_max3_f32" => {
                        let t = self.max_min(true, a, bb);
                        self.max_min(true, t, cc)
                    }
                    "v_min3_f32" => {
                        let t = self.max_min(false, a, bb);
                        self.max_min(false, t, cc)
                    }
                    _ => self.med3(a, bb, cc),
                };
                float(self, r)
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                // shortcut: the hardware reciprocal is approximate (1 ULP); this divides.
                let a = f(self, 0)?;
                let one = self.s.m.f32(1.0f32.to_bits());
                let r = self.s.m.bin(c, Bin::SDiv, one, a);
                float(self, r)
            }
            "v_rsq_f32" | "v_sqrt_f32" | "v_log_f32" | "v_exp_f32" | "v_fract_f32"
            | "v_trunc_f32" | "v_floor_f32" | "v_ceil_f32" | "v_rndne_f32" | "v_sin_f32"
            | "v_cos_f32" => {
                let a = f(self, 0)?;
                let op = match name {
                    "v_rsq_f32" => 25,
                    "v_sqrt_f32" => 24,
                    "v_log_f32" => 23,
                    "v_exp_f32" => 21,
                    "v_fract_f32" => 22,
                    "v_trunc_f32" => 29,
                    "v_floor_f32" => 27,
                    "v_ceil_f32" => 28,
                    "v_rndne_f32" => 26,
                    "v_sin_f32" => 13,
                    _ => 12,
                };
                let r = match op {
                    12 | 13 => self.trig_turns(a, op == 12),
                    22 => self.fract(a, 1.0, f32::from_bits(0x3F7F_FFFF)),
                    _ => self.unary(op, a),
                };
                float(self, r)
            }
            "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
                let mut a = f(self, 0)?;
                if name == "v_cvt_rpi_i32_f32" {
                    let h = self.s.m.f32(0.5f32.to_bits());
                    a = self.s.m.bin(c, Bin::Add, a, h);
                }
                if name != "v_cvt_i32_f32" && name != "v_cvt_u32_f32" {
                    a = self.unary(27, a);
                }
                // D3D's conversions saturate and give 0 for NaN, as the
                // hardware does (checked on the RX 6700 XT and WARP).
                let op = if name == "v_cvt_u32_f32" {
                    Cast::FpToUi
                } else {
                    Cast::FpToSi
                };
                let r = self.s.m.cast(c, op, a, self.s.t.i32);
                int(self, r)
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                // Each lane reads src0 of a lane of its own 32-lane half,
                // picked by nibble (lane & 15) of {src2, src1}: within its
                // own row of 16 (`v_permlane16`) or the other row of its
                // half (`v_permlanex16`). The pick stays inside a half, so a
                // console wave of 64 run as two host waves of 32 needs no
                // exchange.
                // shortcut: a source lane with EXEC clear is read as the host
                // gives it (the console keeps vdst unless op_sel's fetch
                // inactive bit is set).
                self.cross_lane(false)?;
                let x = s(self, 0)?;
                let (s1, s2) = (s(self, 1)?, s(self, 2)?);
                let i32t = self.s.t.i32;
                let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
                let [k15, k8, k7, k2, k16, not31, not15] =
                    [15, 8, 7, 2, 16, !31, !15].map(|x| self.s.m.i32(x));
                let low = self.s.m.bin(c, Bin::And, lane, k15);
                // nibble `low` of the 64-bit selector: src1 holds lanes 0-7
                let hi_word = self.s.m.cmp(c, pred::IUGE, low, k8);
                let word = self.s.m.select(c, hi_word, s2, s1);
                let n = self.s.m.bin(c, Bin::And, low, k7);
                let sh = self.s.m.bin(c, Bin::Shl, n, k2);
                let pick = self.s.m.bin(c, Bin::LShr, word, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, k15);
                let row = if name == "v_permlanex16_b32" {
                    // the other row of this half
                    let half = self.s.m.bin(c, Bin::And, lane, not31);
                    let other = self.s.m.bin(c, Bin::And, lane, k16);
                    let other = self.s.m.bin(c, Bin::Xor, other, k16);
                    self.s.m.bin(c, Bin::Or, half, other)
                } else {
                    self.s.m.bin(c, Bin::And, lane, not15)
                };
                let from = self.s.m.bin(c, Bin::Or, row, pick);
                let r = self.read_lane(x, from);
                int(self, r)
            }
            "v_cvt_f32_f64" => {
                let (lo, hi) = self.f64_pair(inst, 0)?;
                let bits = if let Some(&f32_bits) = self.f64_exact_f32.get(&(lo, hi)) {
                    f32_bits
                } else {
                    self.f64_to_f32_bits(lo, hi)
                };
                let r = self.as_float(bits);
                float(self, r)
            }
            "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let mut a = s(self, 0)?;
                if let Some(n) = name.strip_prefix("v_cvt_f32_ubyte") {
                    let sh = self.s.m.i32(8 * u32::from(n.as_bytes()[0] - b'0'));
                    let ff = self.s.m.i32(0xff);
                    a = self.s.m.bin(c, Bin::LShr, a, sh);
                    a = self.s.m.bin(c, Bin::And, a, ff);
                }
                let op = if name == "v_cvt_f32_i32" {
                    Cast::SiToFp
                } else {
                    Cast::UiToFp
                };
                let r = self.s.m.cast(c, op, a, self.s.t.f32);
                float(self, r)
            }
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                // Each source is f32, or with op_sel_hi the low (op_sel: high)
                // f16 half; neg_hi is the absolute value here.
                let mut xs = Vec::new();
                for i in 0..3 {
                    let op = v.src.get(i).ok_or("a missing operand")?;
                    let mut x = if v.opsel_hi >> i & 1 != 0 {
                        let x = self.f16_operand(inst, op)?;
                        let h = if v.opsel >> i & 1 != 0 {
                            let k16 = self.s.m.i32(16);
                            self.s.m.bin(c, Bin::LShr, x, k16)
                        } else {
                            x
                        };
                        self.s
                            .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[h])
                    } else {
                        let x = self.operand(inst, op)?;
                        self.as_float(x)
                    };
                    if v.neg_hi >> i & 1 != 0 {
                        x = self.unary(6, x);
                    }
                    if v.neg >> i & 1 != 0 {
                        let z = self.s.m.f32(0x8000_0000);
                        x = self.s.m.bin(c, Bin::Sub, z, x);
                    }
                    xs.push(x);
                }
                let mut r = self.fmad(xs[0], xs[1], xs[2]);
                if name == "v_fma_mix_f32" {
                    return float(self, r);
                }
                if v.clamp {
                    r = self.unary(7, r);
                }
                // The f16 result goes to one half; the other half stays.
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a mixed-precision result");
                };
                let old = match inst.read(Reg::V(reg)) {
                    Some(o) => self.i32_of(o)?,
                    None => self.s.m.i32(0),
                };
                let h = self
                    .s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[r]);
                let (keep, h) = if name == "v_fma_mixhi_f16" {
                    let k16 = self.s.m.i32(16);
                    (0xFFFF, self.s.m.bin(c, Bin::Shl, h, k16))
                } else {
                    (0xFFFF_0000, h)
                };
                let keep = self.s.m.i32(keep);
                let old = self.s.m.bin(c, Bin::And, old, keep);
                let x = self.s.m.bin(c, Bin::Or, old, h);
                self.write(inst, Reg::V(reg), x, guard);
                Ok(())
            }
            "v_cvt_pkrtz_f16_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let lo = self.f16_toward_zero(a);
                let hi = self.f16_toward_zero(bb);
                let sh = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, hi, sh);
                let r = self.s.m.bin(c, Bin::Or, lo, hi);
                int(self, r)
            }
            "v_cvt_f16_f32" if v.opsel == 0 => {
                // Rounded to nearest even (the MODE default) into the low half.
                let a = f(self, 0)?;
                let r = self
                    .s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[a]);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 16-bit result outside a VGPR");
                };
                let r = self.low_half(inst, reg, r);
                int(self, r)
            }
            "v_pack_b32_f16" => {
                // Two f16 sources (op_sel: their high halves; abs and neg on
                // the sign bit) into the low and high half.
                let mut halves = Vec::new();
                for k in 0..2 {
                    let op = v.src.get(k).ok_or("a missing operand")?;
                    let mut x = self.f16_operand(inst, op)?;
                    if v.opsel >> k & 1 != 0 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    let mask = if v.abs >> k & 1 != 0 { 0x7FFF } else { 0xFFFF };
                    let mask = self.s.m.i32(mask);
                    x = self.s.m.bin(c, Bin::And, x, mask);
                    if v.neg >> k & 1 != 0 {
                        let sign = self.s.m.i32(0x8000);
                        x = self.s.m.bin(c, Bin::Xor, x, sign);
                    }
                    halves.push(x);
                }
                let k16 = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
                let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
                int(self, r)
            }
            "v_cvt_f32_f16" if v.opsel == 0 => {
                let a = s(self, 0)?;
                let r = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[a]);
                float(self, r)
            }
            "v_cndmask_b32" => {
                let mask = match v.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                    _ => None,
                };
                const UNTRACKED: Why = "a select on an untracked mask";
                let answer = match mask {
                    Some(m) if self.free_on && self.free_bits.contains(&m) => {
                        self.lane_bits.get(&m).copied()
                    }
                    _ => None,
                };
                if answer.is_none() {
                    self.free_on = false;
                }
                let cond = match mask.and_then(|m| self.x.st.masks.get(&m).copied()) {
                    _ if answer.is_some() => answer.expect("checked"),
                    Some(m) => self.boolean(m, c)?,
                    // A mask the code holds as a number (a constant bit
                    // pattern: every other lane, every other pair...):
                    // this lane's bit of it. Exact where host lanes are
                    // the console's.
                    None if self.mask_data == MaskData::Console => {
                        // Each host wave taken as a wave of its own has no
                        // console lane numbers to pick the bits by.
                        if self.local && !(self.local_any && self.exchange.is_some()) {
                            return Err("a constant lane mask in a half-wave");
                        }
                        let m = mask.ok_or(UNTRACKED)?;
                        let lo = self.i32_of(m).map_err(|_| UNTRACKED)?;
                        // wave64: the register after it holds lanes 32-63.
                        let high = match v.src.get(2) {
                            Some(&Operand::Scalar { code, .. }) if self.x.native.wave64 => {
                                Some(inst.read(Reg::S(code + 1)).ok_or(UNTRACKED)?)
                            }
                            _ => None,
                        };
                        let hi = match high {
                            Some(h) => Some(self.i32_of(h).map_err(|_| UNTRACKED)?),
                            None => None,
                        };
                        self.cross_lane(false)?;
                        self.lane_bit(c, lo, hi)
                    }
                    None => return Err(UNTRACKED),
                };
                if v.abs != 0 || v.neg != 0 {
                    let (a, bb) = (f(self, 0)?, f(self, 1)?);
                    let r = self.s.m.select(c, cond, bb, a);
                    return float(self, r);
                }
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let r = self.s.m.select(c, cond, bb, a);
                int(self, r)
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32"
            | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                // The carry (borrow) out is a lane mask: this lane's bit.
                let (mut a, mut bb) = (s(self, 0)?, s(self, 1)?);
                if name.contains("subrev") {
                    std::mem::swap(&mut a, &mut bb);
                }
                let cin = if name.ends_with("_ci_u32") {
                    let m = match v.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                        _ => None,
                    };
                    let m = m
                        .and_then(|m| self.x.st.masks.get(&m).copied())
                        .ok_or("a carry-in from an untracked mask")?;
                    Some(self.boolean(m, c)?)
                } else {
                    None
                };
                let (r, carry) = self.add_sub_carry(c, name.starts_with("v_add"), a, bb, cin);
                int(self, r)?;
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, carry);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_readlane_b32" => {
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                // A computed lane in a pixel or vertex program is a host lane
                // (from a mask or `v_mbcnt`); a constant one is the console's.
                if self.mask_data == MaskData::Host && !matches!(lane, V::Const(_)) {
                    self.s.flags |= flags::WAVE_OPS;
                } else {
                    self.cross_lane(false)?;
                }
                if let Some((slot, small, bank_slots)) = self
                    .exchange
                    .as_ref()
                    .map(|e| (e.slot, e.small, e.bank_slots))
                {
                    if self.local && self.local_any {
                        // this host wave's lane of that number (lanes 32..63 are 0..31 here)
                        let k31 = self.s.m.i32(31);
                        let here = self.s.m.bin(self.cur, Bin::And, lane, k31);
                        let r = self.read_lane(a, here);
                        return int(self, r);
                    }
                    if self.local {
                        return Err("a lane read in a half-wave");
                    }
                    if small {
                        // a group of 32 or fewer: the lane is in this host wave
                        let r = self.read_lane(a, lane);
                        return int(self, r);
                    }
                    // the lane that holds it may be in the other host wave: it gives it through LDS
                    if !self.all_lanes(self.cur_ir) {
                        need(self.cur_ir);
                        return Err("a lane read where not every lane runs");
                    }
                    let cl = self.console_lane();
                    let is = self.s.m.cmp(self.cur, pred::EQ, cl, lane);
                    let base_pair = self.exchange_pair(slot, bank_slots);
                    let zero = self.s.m.i32(0);
                    // Patched to `bank * bank_stride` in `Module::optimize_exchanges`.
                    let k = self.s.m.bin(self.cur, Bin::Add, base_pair, zero);
                    let V::Inst(bank_add) = k else {
                        unreachable!()
                    };
                    let at = self.begin_guarded(Some(is));
                    let lds = self.s.lds();
                    let ptr = self.s.m.element(self.cur, lds, k);
                    self.s.m.store(self.cur, ptr, a);
                    self.end_guarded(at, &[]);
                    let c2 = self.cur;
                    let sync_barrier = self.group_sync(c2);
                    let ptr = self.s.m.element(c2, lds, k);
                    let r = self.s.m.load(c2, ptr);
                    let release_barrier = self.group_sync(c2);
                    self.exchanges.push(super::bitcode::opt::ExchangeSite {
                        bank_add,
                        read_block: c2,
                        sync_barrier,
                        release_barrier,
                        slots: 0,
                    });
                    return int(self, r);
                }
                let lane = if self.half_waves {
                    // a console lane of this lane's half
                    let k31 = self.s.m.i32(31);
                    let l = self.s.m.bin(self.cur, Bin::And, lane, k31);
                    let b = self.half_base(self.cur);
                    self.s.m.bin(self.cur, Bin::Add, l, b)
                } else {
                    lane
                };
                let r = self.read_lane(a, lane);
                int(self, r)
            }
            "v_writelane_b32" => {
                // The lane given takes the scalar; the others keep their value.
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a lane write");
                };
                let old = match inst.read(Reg::V(reg)) {
                    Some(o) => self.i32_of(o)?,
                    None => self.s.m.i32(0),
                };
                self.cross_lane(false)?;
                if self.local && !self.local_any {
                    return Err("a lane write in a half-wave");
                }
                let me = self.console_lane();
                let is = self.s.m.cmp(c, pred::EQ, me, lane);
                let r = self.s.m.select(c, is, a, old);
                int(self, r)
            }
            "v_readfirstlane_b32"
                if inst
                    .writes
                    .first()
                    .is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1)) =>
            {
                // A waterfall loop's read of a descriptor dword: the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_readfirstlane_b32"
                if matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                    if inst.read(Reg::V(reg)).is_some_and(|x| self.own_bits.alike.contains(&x))) =>
            {
                // The bits a loop over a wave OR has still to visit (`own_bits`): every lane of
                // the host wave holds the same, so the first lane's is the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_readfirstlane_b32" => {
                if let Some(&Operand::Vector { reg, .. }) = v.src.first()
                    && let Some(src_val) = inst.read(Reg::V(reg))
                {
                    if self.scalars.reads.contains(&(b, i))
                        && let Some(&made) = self.free.get(&src_val)
                    {
                        return int(self, made);
                    }
                    if let Some(u) = self.guarded_uniform_for_rfl(b, i, src_val) {
                        return int(self, u);
                    }
                }
                let a = s(self, 0)?;
                // two host waves that exchange: the console's first lane may be in the other
                // one, unless every lane holds the same value
                let alike = match v.src.first() {
                    Some(&Operand::Vector { reg, .. }) => {
                        inst.read(Reg::V(reg)).is_some_and(|x| self.uniform.contains(&x))
                    }
                    _ => true,
                };
                if alike && !self.s.pixel && !self.local && !self.half_waves {
                    return int(self, a);
                }
                if self.group_any_lds.is_some() {
                    return Err(GROUP_ANY_FALLBACK);
                }
                let (mine, any) = self.first_lane(a, guard);
                let halves = self.exchange.as_ref().is_some_and(|e| !e.small) && !self.local;
                let r = if halves && !alike {
                    if !self.all_lanes(self.cur_ir) {
                        // shortcut: `VICTORY_FIRSTLANE_OWN=1` takes the host wave's own
                        // first lane, exact when the value is the same in every lane of
                        // the console wave (the ray-tracing builder's scans read a sum of
                        // scalars this way, inside a loop whose exit is per console wave).
                        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        if *OWN.get_or_init(|| std::env::var_os("VICTORY_FIRSTLANE_OWN").is_some_and(|v| v == "1")) {
                            return int(self, mine);
                        }
                        need(self.cur_ir);
                        return Err("a first-lane read where not every lane runs");
                    }
                    let c = self.cur;
                    let fast_unguarded =
                        guard.is_none() && super::shader_opt() & super::bitcode::opt::FIRST != 0;
                    self.exchange_first_lanes(c, fast_unguarded, &[mine], (!fast_unguarded).then_some(any))[0]
                } else {
                    mine
                };
                int(self, r)
            }
            _ => {
                let r = self.integer(inst, name)?;
                int(self, r)
            }
        }
    }

    /// A 64-bit source (a register pair; inline constants sign-extend).
    fn src64(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let c = self.cur;
        let i64t = self.s.m.int(64);
        self.s.flags |= flags::INT64;
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<V, Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok(l.join64(lo, hi))
        };
        match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1)),
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))
            }
            Operand::Const(k @ 128..=208) => {
                let x = crate::resource::inline(k).ok_or("a special operand")?;
                Ok(self.s.m.int_const(i64t, i64::from(x as i32)))
            }
            _ => {
                // Literals and the null register: zero-extended.
                let x = self.operand(inst, &op)?;
                Ok(self.s.m.cast(c, Cast::ZExt, x, i64t))
            }
        }
    }

    /// Reads an IEEE-754 binary64 operand as `(lo, hi)` 32-bit words, applying
    /// `abs` and `neg` input modifiers on operand `k`.
    fn f64_pair(&mut self, inst: &Inst, k: usize) -> Result<(V, V), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<(V, V), Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok((lo, hi))
        };
        let (lo, mut hi) = match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1))?,
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))?
            }
            Operand::Const(128) => (self.s.m.i32(0), self.s.m.i32(0)),
            Operand::Const(c @ 240..=248) => {
                const INLINE_F64: [f64; 9] = [
                    0.5,
                    -0.5,
                    1.0,
                    -1.0,
                    2.0,
                    -2.0,
                    4.0,
                    -4.0,
                    1.0 / std::f64::consts::TAU,
                ];
                let bits = INLINE_F64[(c - 240) as usize].to_bits();
                (self.s.m.i32(bits as u32), self.s.m.i32((bits >> 32) as u32))
            }
            // GFX10 places a 32-bit literal in the high 32 bits of a 64-bit float operand.
            Operand::Literal(x) => (self.s.m.i32(0), self.s.m.i32(x)),
            _ => return Err("a 64-bit float operand"),
        };
        let c = self.cur;
        if v.abs >> k & 1 != 0 {
            let mask = self.s.m.i32(0x7FFF_FFFF);
            hi = self.s.m.bin(c, Bin::And, hi, mask);
        }
        if v.neg >> k & 1 != 0 {
            let sign = self.s.m.i32(0x8000_0000);
            hi = self.s.m.bin(c, Bin::Xor, hi, sign);
        }
        Ok((lo, hi))
    }

    /// Converts IEEE-754 binary64 `(lo, hi)` to binary32 bits with round-to-nearest-even,
    /// without requiring host `DOUBLES` (`f64`) support.
    fn f64_to_f32_bits(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let k0 = self.s.m.i32(0);
        let k1 = self.s.m.i32(1);
        let sign_mask = self.s.m.i32(0x8000_0000);
        let sign = self.s.m.bin(c, Bin::And, hi, sign_mask);

        let k20 = self.s.m.i32(20);
        let k7ff = self.s.m.i32(0x7FF);
        let exp64 = self.s.m.bin(c, Bin::LShr, hi, k20);
        let exp64 = self.s.m.bin(c, Bin::And, exp64, k7ff);

        let frac_mask = self.s.m.i32(0x000F_FFFF);
        let frac_hi = self.s.m.bin(c, Bin::And, hi, frac_mask);
        let frac_any = self.s.m.bin(c, Bin::Or, frac_hi, lo);
        let frac_nz = self.s.m.cmp(c, pred::NE, frac_any, k0);

        let k3 = self.s.m.i32(3);
        let k29 = self.s.m.i32(29);
        let m23_hi = self.s.m.bin(c, Bin::Shl, frac_hi, k3);
        let m23_lo = self.s.m.bin(c, Bin::LShr, lo, k29);
        let m23 = self.s.m.bin(c, Bin::Or, m23_hi, m23_lo);

        let rem_mask = self.s.m.i32(0x1FFF_FFFF);
        let rem = self.s.m.bin(c, Bin::And, lo, rem_mask);
        let half_rem = self.s.m.i32(0x1000_0000);
        let gt_half = self.s.m.cmp(c, pred::IUGT, rem, half_rem);
        let eq_half = self.s.m.cmp(c, pred::EQ, rem, half_rem);
        let m23_odd_bit = self.s.m.bin(c, Bin::And, m23, k1);
        let m23_odd = self.s.m.cmp(c, pred::NE, m23_odd_bit, k0);
        let tie_up = self.s.m.bin(c, Bin::And, eq_half, m23_odd);
        let norm_round = self.s.m.bin(c, Bin::Or, gt_half, tie_up);
        let norm_inc = self.s.m.select(c, norm_round, k1, k0);

        // Normal range: exp64 in [897, 1150] -> exp32 in [1, 254].
        let k896 = self.s.m.i32(896);
        let k23 = self.s.m.i32(23);
        let exp32 = self.s.m.bin(c, Bin::Sub, exp64, k896);
        let exp32_sh = self.s.m.bin(c, Bin::Shl, exp32, k23);
        let norm_body = self.s.m.bin(c, Bin::Add, exp32_sh, m23);
        let norm_body = self.s.m.bin(c, Bin::Add, norm_body, norm_inc);
        let norm_res = self.s.m.bin(c, Bin::Or, sign, norm_body);

        // Subnormal range: exp64 in [874, 896] -> shift in [1, 23].
        let k897 = self.s.m.i32(897);
        let k32 = self.s.m.i32(32);
        let k31 = self.s.m.i32(31);
        let imp = self.s.m.i32(0x0080_0000);
        let sig24 = self.s.m.bin(c, Bin::Or, imp, m23);
        let raw_shift = self.s.m.bin(c, Bin::Sub, k897, exp64);
        // Clamp shift to [1, 23] so shifts never produce poison outside the subnormal branch.
        let lt1 = self.s.m.cmp(c, pred::IULT, raw_shift, k1);
        let shift = self.s.m.select(c, lt1, k1, raw_shift);
        let gt23 = self.s.m.cmp(c, pred::IUGT, shift, k23);
        let shift = self.s.m.select(c, gt23, k23, shift);
        let sub_m = self.s.m.bin(c, Bin::LShr, sig24, shift);
        let inv_shift = self.s.m.bin(c, Bin::Sub, k32, shift);
        let lost = self.s.m.bin(c, Bin::Shl, sig24, inv_shift);
        let round_bit = self.s.m.bin(c, Bin::LShr, lost, k31);
        let round_on = self.s.m.cmp(c, pred::NE, round_bit, k0);
        let low31 = self.s.m.i32(0x7FFF_FFFF);
        let lost_lo = self.s.m.bin(c, Bin::And, lost, low31);
        let sticky = self.s.m.bin(c, Bin::Or, lost_lo, rem);
        let sticky_on = self.s.m.cmp(c, pred::NE, sticky, k0);
        let sub_odd_bit = self.s.m.bin(c, Bin::And, sub_m, k1);
        let sub_odd = self.s.m.cmp(c, pred::NE, sub_odd_bit, k0);
        let sub_tie = self.s.m.bin(c, Bin::Or, sticky_on, sub_odd);
        let sub_round = self.s.m.bin(c, Bin::And, round_on, sub_tie);
        let sub_inc = self.s.m.select(c, sub_round, k1, k0);
        let sub_body = self.s.m.bin(c, Bin::Add, sub_m, sub_inc);
        let sub_res = self.s.m.bin(c, Bin::Or, sign, sub_body);

        // Underflow range: exp64 < 874. Only exp64 == 873 with non-zero fraction rounds up to min subnormal (1).
        let k873 = self.s.m.i32(873);
        let eq873 = self.s.m.cmp(c, pred::EQ, exp64, k873);
        let round_min = self.s.m.bin(c, Bin::And, eq873, frac_nz);
        let min_bit = self.s.m.select(c, round_min, k1, k0);
        let under_res = self.s.m.bin(c, Bin::Or, sign, min_bit);

        // Overflow / Inf / NaN: exp64 >= 1151.
        let is_exp_all = self.s.m.cmp(c, pred::EQ, exp64, k7ff);
        let is_nan = self.s.m.bin(c, Bin::And, is_exp_all, frac_nz);
        let inf_bits = self.s.m.i32(0x7F80_0000);
        let qnan_bits = self.s.m.i32(0x7FC0_0000);
        let nan_body = self.s.m.bin(c, Bin::Or, qnan_bits, m23);
        let over_body = self.s.m.select(c, is_nan, nan_body, inf_bits);
        let over_res = self.s.m.bin(c, Bin::Or, sign, over_body);

        // Select final result by exponent range.
        let k874 = self.s.m.i32(874);
        let k1151 = self.s.m.i32(1151);
        let is_under = self.s.m.cmp(c, pred::IULT, exp64, k874);
        let is_sub = self.s.m.cmp(c, pred::IULT, exp64, k897);
        let is_over = self.s.m.cmp(c, pred::IUGE, exp64, k1151);
        let r = self.s.m.select(c, is_over, over_res, norm_res);
        let r = self.s.m.select(c, is_sub, sub_res, r);
        self.s.m.select(c, is_under, under_res, r)
    }

    fn join64(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let ty = self.s.m.int(64);
        let lo = self.s.m.cast(c, Cast::ZExt, lo, ty);
        let hi = self.s.m.cast(c, Cast::ZExt, hi, ty);
        let shift = self.s.m.int_const(ty, 32);
        let hi = self.s.m.bin(c, Bin::Shl, hi, shift);
        self.s.m.bin(c, Bin::Or, lo, hi)
    }

    /// The bits of the float nearest the double whose dwords are `lo` and
    /// `hi`, on 32-bit integers: round to nearest even, infinities and NaN
    /// kept (a NaN stays quiet), a result below the smallest normal float
    /// signed zero (flushed, as the console's default float mode does).
    // The flush-to-zero form of v_cvt_f32_f64: kept beside the IEEE form in use until the console's
    // float mode for this instruction is checked.
    #[allow(dead_code)]
    fn f64_bits_to_f32_bits(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (k20, k29, k3, k23) = (k(self, 20), k(self, 29), k(self, 3), k(self, 23));
        let sign_mask = k(self, 0x8000_0000);
        let sign = self.s.m.bin(c, Bin::And, hi, sign_mask);
        let e = self.s.m.bin(c, Bin::LShr, hi, k20);
        let e_mask = k(self, 0x7ff);
        let e = self.s.m.bin(c, Bin::And, e, e_mask);
        // The top 23 bits of the 52-bit mantissa, and the 29 below them.
        let m_mask = k(self, 0x000f_ffff);
        let mh = self.s.m.bin(c, Bin::And, hi, m_mask);
        let mh = self.s.m.bin(c, Bin::Shl, mh, k3);
        let ml = self.s.m.bin(c, Bin::LShr, lo, k29);
        let m = self.s.m.bin(c, Bin::Or, mh, ml);
        let rest_mask = k(self, 0x1fff_ffff);
        let rest = self.s.m.bin(c, Bin::And, lo, rest_mask);
        // Round to nearest even: up past half, or at half when odd.
        let half = k(self, 0x1000_0000);
        let one = k(self, 1);
        let above = self.s.m.cmp(c, pred::IUGT, rest, half);
        let at = self.s.m.cmp(c, pred::EQ, rest, half);
        let odd = self.s.m.bin(c, Bin::And, m, one);
        let zero = k(self, 0);
        let odd = self.s.m.cmp(c, pred::NE, odd, zero);
        let tie = self.s.m.bin(c, Bin::And, at, odd);
        let up = self.s.m.bin(c, Bin::Or, above, tie);
        let up = self.s.m.select(c, up, one, zero);
        // Rebias the exponent (1023 → 127); a carry out of the mantissa
        // steps the exponent, up to infinity.
        let bias = k(self, 1023 - 127);
        let e32 = self.s.m.bin(c, Bin::Sub, e, bias);
        let ex = self.s.m.bin(c, Bin::Shl, e32, k23);
        let normal = self.s.m.bin(c, Bin::Add, ex, m);
        let normal = self.s.m.bin(c, Bin::Add, normal, up);
        let normal = self.s.m.bin(c, Bin::Or, normal, sign);
        // Exponents out of the float's range (signed, after rebiasing).
        let inf = k(self, 0x7f80_0000);
        let inf = self.s.m.bin(c, Bin::Or, inf, sign);
        let k255 = k(self, 255);
        let big = self.s.m.cmp(c, pred::SGE, e32, k255);
        let small = self.s.m.cmp(c, pred::SLE, e32, zero);
        let r = self.s.m.select(c, big, inf, normal);
        let r = self.s.m.select(c, small, sign, r);
        // Infinity and NaN (a NaN with any mantissa bit set stays a NaN).
        let all = k(self, 0x7ff);
        let special = self.s.m.cmp(c, pred::EQ, e, all);
        let any = self.s.m.bin(c, Bin::Or, mh, ml);
        let any = self.s.m.bin(c, Bin::Or, any, rest);
        let nan = self.s.m.cmp(c, pred::NE, any, zero);
        let quiet = k(self, 0x0040_0000);
        let quiet = self.s.m.select(c, nan, quiet, zero);
        let special_bits = self.s.m.bin(c, Bin::Or, inf, quiet);
        self.s.m.select(c, special, special_bits, r)
    }

    /// Operand `k` of a 64-bit instruction as its low and high dwords (i32),
    /// as [`Self::src64`] reads it: register pairs, inline constants
    /// sign-extended, literals and the null register zero-extended.
    fn src64_dwords(&mut self, inst: &Inst, k: usize) -> Result<(V, V), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<(V, V), Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok((lo, hi))
        };
        match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1)),
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))
            }
            Operand::Const(k @ 128..=208) => {
                let x = crate::resource::inline(k).ok_or("a special operand")?;
                let hi = if (x as i32) < 0 { u32::MAX } else { 0 };
                Ok((self.s.m.i32(x), self.s.m.i32(hi)))
            }
            _ => {
                let x = self.operand(inst, &op)?;
                Ok((x, self.s.m.i32(0)))
            }
        }
    }

    /// The low and high dwords of an i64.
    fn split64(&mut self, x: V) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let k32 = self.s.m.int_const(i64t, 32);
        let lo = self.s.m.cast(c, Cast::Trunc, x, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::LShr, x, k32);
        let hi = self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32);
        (lo, hi)
    }

    /// Source `k` of a 16-bit operation in the low 16 bits (the rest 0):
    /// op_sel (or an SDWA word select) picks the high half; inline float
    /// constants are f16 values here.
    fn half_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 => {}
                5 => high = true,
                6 => {}
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        let x = match self.src0 {
            Some(x) if k == 0 => x,
            _ => self.f16_operand(inst, &op)?,
        };
        let c = self.cur;
        let x = if high {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// An f16 source as an f32 (exact), with its abs/neg modifiers.
    fn half_fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let h = self.half_src(inst, k)?;
        let f32t = self.s.t.f32;
        let mut f = self
            .s
            .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
        if v.abs >> k & 1 != 0 {
            f = self.unary(6, f);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f32(0x8000_0000);
            f = self.s.m.bin(self.cur, Bin::Sub, z, f);
        }
        Ok(f)
    }

    /// Writes a 16-bit result (low bits of `x`) into the destination's low
    /// half, or its high half with op_sel bit 3 (or an SDWA WORD_1 select);
    /// the other half is kept (GFX10).
    fn write_half(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let mut high = v.opsel >> 3 & 1 != 0;
        // SDWA: the word written, the other one kept (preserve) or zero
        // (pad; a sign extension above the high word adds nothing).
        let mut keep = true;
        if let Some(sd) = v.sdwa {
            match (sd.dst_sel, sd.dst_unused) {
                (4, 2) => {}
                (5, 2) => high = true,
                (4 | 6, _) => keep = false,
                (5, _) => (high, keep) = (true, false),
                _ => return Err("an SDWA destination of a 16-bit operation"),
            }
        }
        let c = self.cur;
        let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
            Some(Ok(o)) if keep => o,
            _ => self.s.m.i32(0),
        };
        let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
        let x = self.s.m.bin(c, Bin::And, x, low);
        let r = if high {
            let o = self.s.m.bin(c, Bin::And, old, low);
            let x = self.s.m.bin(c, Bin::Shl, x, k16);
            self.s.m.bin(c, Bin::Or, o, x)
        } else {
            let keep = self.s.m.i32(0xFFFF_0000);
            let o = self.s.m.bin(c, Bin::And, old, keep);
            self.s.m.bin(c, Bin::Or, o, x)
        };
        self.write_placed(inst, Reg::V(reg), r, guard);
        Ok(())
    }

    /// 16-bit operations, computed in f32 or i32: f16 sums, differences and
    /// products are exact there and round once to f16 (f32 has the 2 x 11 +
    /// 2 bits that make double rounding harmless); `None` if `name` is none.
    fn valu16(&mut self, inst: &Inst, name: &str, guard: Option<V>) -> Option<Result<(), Why>> {
        const FLOAT2: &[&str] = &[
            "v_add_f16",
            "v_sub_f16",
            "v_subrev_f16",
            "v_mul_f16",
            "v_max_f16",
            "v_min_f16",
        ];
        const FLOAT3: &[&str] = &[
            "v_fma_f16",
            "v_mad_f16",
            "v_fmac_f16",
            "v_mac_f16",
            "v_max3_f16",
            "v_min3_f16",
            "v_med3_f16",
        ];
        const FLOAT1: &[&str] = &[
            "v_rcp_f16",
            "v_sqrt_f16",
            "v_rsq_f16",
            "v_log_f16",
            "v_exp_f16",
            "v_fract_f16",
            "v_trunc_f16",
            "v_floor_f16",
            "v_ceil_f16",
            "v_rndne_f16",
            "v_sin_f16",
            "v_cos_f16",
            "v_cvt_f16_u16",
            "v_cvt_f16_i16",
        ];
        const INT: &[&str] = &[
            "v_add_nc_u16",
            "v_sub_nc_u16",
            "v_subrev_nc_u16",
            "v_mul_lo_u16",
            "v_lshlrev_b16",
            "v_lshrrev_b16",
            "v_ashrrev_i16",
            "v_max_u16",
            "v_max_i16",
            "v_min_u16",
            "v_min_i16",
            "v_cvt_u16_f16",
            "v_cvt_i16_f16",
            "v_cvt_norm_i16_f16",
            "v_cvt_norm_u16_f16",
        ];
        let all = [FLOAT1, FLOAT2, FLOAT3, INT];
        if !all.iter().any(|l| l.contains(&name))
            && !matches!(name, "v_cvt_f16_f32" | "v_cvt_f32_f16")
        {
            return None;
        }
        Some(self.valu16_op(inst, name, guard, FLOAT1, FLOAT2, FLOAT3))
    }

    #[allow(clippy::too_many_arguments)]
    fn valu16_op(
        &mut self,
        inst: &Inst,
        name: &str,
        guard: Option<V>,
        float1: &[&str],
        float2: &[&str],
        float3: &[&str],
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let i32t = self.s.t.i32;
        let f32t = self.s.t.f32;
        if name == "v_cvt_f32_f16" {
            let f = self.half_fsrc(inst, 0)?;
            return self.write_f(inst, f, guard);
        }
        let float_result = |l: &mut Self, mut f: V| -> Result<(), Why> {
            match v.omod {
                0 => {}
                k => {
                    let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                    let k = l.s.m.f32(factor.to_bits());
                    f = l.s.m.bin(l.cur, Bin::Mul, f, k);
                }
            }
            if v.clamp {
                f = l.unary(7, f);
            }
            // The console rounds to nearest; the host's conversion may round toward zero
            // (NVIDIA's does), one step of the last place lower where the two differ.
            // shortcut: the host's conversion unless `VICTORY_F16_NEAREST=1`
            // ([`f16_nearest_on`]), which costs a dozen instructions per result.
            let h = if f16_nearest_on() {
                l.f16_nearest(f)
            } else {
                l.s.op(l.cur, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
            };
            l.write_half(inst, h, guard)
        };
        if name == "v_cvt_f16_f32" {
            let f = self.fsrc(inst, 0)?;
            return float_result(self, f);
        }
        if float2.contains(&name) {
            let (a, b) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
            let r = match name {
                "v_add_f16" => self.s.m.bin(c, Bin::Add, a, b),
                "v_sub_f16" => self.s.m.bin(c, Bin::Sub, a, b),
                "v_subrev_f16" => self.s.m.bin(c, Bin::Sub, b, a),
                "v_mul_f16" => self.s.m.bin(c, Bin::Mul, a, b),
                "v_max_f16" => self.max_min(true, a, b),
                _ => self.max_min(false, a, b),
            };
            return float_result(self, r);
        }
        if float3.contains(&name) {
            let (a, b) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
            let acc = if matches!(name, "v_fmac_f16" | "v_mac_f16") {
                // The accumulator is the destination's half that is written.
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
                let x = if v.opsel >> 3 & 1 != 0 {
                    let k16 = self.s.m.i32(16);
                    self.s.m.bin(c, Bin::LShr, x, k16)
                } else {
                    x
                };
                let m = self.s.m.i32(0xFFFF);
                let x = self.s.m.bin(c, Bin::And, x, m);
                self.s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x])
            } else {
                self.half_fsrc(inst, 2)?
            };
            let r = match name {
                // shortcut: fused f16 multiply-adds as FMad in f32 (the
                // product is exact; the sum rounds twice).
                "v_fma_f16" | "v_fmac_f16" | "v_mad_f16" | "v_mac_f16" => self.fmad(a, b, acc),
                "v_max3_f16" => {
                    let t = self.max_min(true, a, b);
                    self.max_min(true, t, acc)
                }
                "v_min3_f16" => {
                    let t = self.max_min(false, a, b);
                    self.max_min(false, t, acc)
                }
                _ => self.med3(a, b, acc),
            };
            return float_result(self, r);
        }
        if float1.contains(&name) {
            let r = match name {
                "v_cvt_f16_u16" | "v_cvt_f16_i16" => {
                    let mut x = self.half_src(inst, 0)?;
                    let op = if name == "v_cvt_f16_i16" {
                        let k16 = self.s.m.i32(16);
                        let t = self.s.m.bin(c, Bin::Shl, x, k16);
                        x = self.s.m.bin(c, Bin::AShr, t, k16);
                        Cast::SiToFp
                    } else {
                        Cast::UiToFp
                    };
                    self.s.m.cast(c, op, x, f32t)
                }
                "v_rcp_f16" => {
                    let a = self.half_fsrc(inst, 0)?;
                    let one = self.s.m.f32(1.0f32.to_bits());
                    self.s.m.bin(c, Bin::SDiv, one, a)
                }
                _ => {
                    let a = self.half_fsrc(inst, 0)?;
                    let op = match name {
                        "v_sqrt_f16" => 24,
                        "v_rsq_f16" => 25,
                        "v_log_f16" => 23,
                        "v_exp_f16" => 21,
                        "v_fract_f16" => 22,
                        "v_trunc_f16" => 29,
                        "v_floor_f16" => 27,
                        "v_ceil_f16" => 28,
                        "v_rndne_f16" => 26,
                        "v_sin_f16" => 13,
                        _ => 12,
                    };
                    match op {
                        12 | 13 => self.trig_turns(a, op == 12),
                        // Any f16 in (-2^-11, 0) has fract >= 1 - 2^-12; clamp to 0x3bff (1 - 2^-11).
                        22 => self.fract(a, 1.0 - 1.0 / 4096.0, 1.0 - 1.0 / 2048.0),
                        _ => self.unary(op, a),
                    }
                }
            };
            return float_result(self, r);
        }
        if matches!(name, "v_cvt_u16_f16" | "v_cvt_i16_f16") {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            // Toward zero, saturating at the 16-bit range (infinities
            // included); NaN gives 0. Clamped in f32 first, where every
            // f16 is exact, so the conversion never leaves i32's range
            // (upstream PR #384's arithmetic; the source's abs and neg
            // modifiers are applied by `half_fsrc`, as before).
            let a = self.half_fsrc(inst, 0)?;
            let (lo, hi) = if name == "v_cvt_u16_f16" {
                (0.0f32, 65535.0f32)
            } else {
                (-32768.0, 32767.0)
            };
            let (lo, hi) = (self.s.m.f32(lo.to_bits()), self.s.m.f32(hi.to_bits()));
            let t = self.binary(35, a, lo);
            let t = self.binary(36, t, hi);
            let r = self.s.m.cast(c, Cast::FpToSi, t, i32t);
            let nan = self.s.m.cmp(c, pred::UNO, a, a);
            let z = self.s.m.i32(0);
            let r = self.s.m.select(c, nan, z, r);
            return self.write_half(inst, r, guard);
        }
        if matches!(name, "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16") {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            let r = self.cvt_norm16(inst, name == "v_cvt_norm_i16_f16")?;
            return self.write_half(inst, r, guard);
        }
        // 16-bit integers: computed on the low halves, the low 16 bits kept.
        if v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 {
            return Err("modifiers on a 16-bit integer operation");
        }
        let r = {
            let (mut a, mut b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
            let k16 = self.s.m.i32(16);
            let sext = |l: &mut Self, x: V| {
                let t = l.s.m.bin(c, Bin::Shl, x, k16);
                l.s.m.bin(c, Bin::AShr, t, k16)
            };
            if name.ends_with("_i16") {
                a = sext(self, a);
                b = sext(self, b);
            }
            let k15 = self.s.m.i32(15);
            match name {
                "v_add_nc_u16" => self.s.m.bin(c, Bin::Add, a, b),
                "v_sub_nc_u16" => self.s.m.bin(c, Bin::Sub, a, b),
                "v_subrev_nc_u16" => self.s.m.bin(c, Bin::Sub, b, a),
                "v_mul_lo_u16" => self.s.m.bin(c, Bin::Mul, a, b),
                "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" => {
                    // src0 is the shift (4 bits), src1 the value.
                    let sh = self.s.m.bin(c, Bin::And, a, k15);
                    let x = if name == "v_ashrrev_i16" {
                        sext(self, b)
                    } else {
                        b
                    };
                    let op = match name {
                        "v_lshlrev_b16" => Bin::Shl,
                        "v_lshrrev_b16" => Bin::LShr,
                        _ => Bin::AShr,
                    };
                    self.s.m.bin(c, op, x, sh)
                }
                _ => {
                    let p = match name {
                        "v_max_u16" => pred::IUGT,
                        "v_min_u16" => pred::IULT,
                        "v_max_i16" => pred::SGT,
                        _ => pred::SLT,
                    };
                    let t = self.s.m.cmp(c, p, a, b);
                    self.s.m.select(c, t, a, b)
                }
            }
        };
        self.write_half(inst, r, guard)
    }

    /// `v_cvt_norm_i16_f16` / `v_cvt_norm_u16_f16`: the f16 source (with its
    /// abs/neg modifiers) clamped to [-1, 1] or [0, 1], times 32767 or 65535,
    /// rounded to nearest even once from the exact product; NaN gives 0.
    /// Worked on the f16's bits in integers, because in f32 the product
    /// (up to 26 significant bits) would round before the rounding to an
    /// integer.
    fn cvt_norm16(&mut self, inst: &Inst, signed: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let mut h = self.half_src(inst, 0)?;
        if v.abs & 1 != 0 {
            let m = k(self, 0x7FFF);
            h = self.s.m.bin(c, Bin::And, h, m);
        }
        if v.neg & 1 != 0 {
            let m = k(self, 0x8000);
            h = self.s.m.bin(c, Bin::Xor, h, m);
        }
        let scale = if signed { 0x7FFF } else { 0xFFFF };
        let (k0, k1, k10) = (k(self, 0), k(self, 1), k(self, 10));
        let mag_mask = k(self, 0x7FFF);
        let mag = self.s.m.bin(c, Bin::And, h, mag_mask);
        let k15 = k(self, 15);
        let neg = self.s.m.bin(c, Bin::LShr, h, k15);
        let neg = self.s.m.cmp(c, pred::NE, neg, k0);
        // |x| < 1: x = m * 2^-s with m < 2^11 and 11 <= s <= 24.
        let exp = self.s.m.bin(c, Bin::LShr, mag, k10);
        let man_mask = k(self, 0x3FF);
        let man = self.s.m.bin(c, Bin::And, mag, man_mask);
        let implicit = k(self, 0x400);
        let normal = self.s.m.bin(c, Bin::Or, man, implicit);
        let sub = self.s.m.cmp(c, pred::EQ, exp, k0);
        let m = self.s.m.select(c, sub, man, normal);
        let k25 = k(self, 25);
        let s_norm = self.s.m.bin(c, Bin::Sub, k25, exp);
        let k24 = k(self, 24);
        let sh = self.s.m.select(c, sub, k24, s_norm);
        let ks = k(self, scale);
        let p = self.s.m.bin(c, Bin::Mul, m, ks);
        let q = self.s.m.bin(c, Bin::LShr, p, sh);
        let one_s = self.s.m.bin(c, Bin::Shl, k1, sh);
        let low_mask = self.s.m.bin(c, Bin::Sub, one_s, k1);
        let rem = self.s.m.bin(c, Bin::And, p, low_mask);
        let half = self.s.m.bin(c, Bin::LShr, one_s, k1);
        let above = self.s.m.cmp(c, pred::IUGT, rem, half);
        let tie = self.s.m.cmp(c, pred::EQ, rem, half);
        let odd = self.s.m.bin(c, Bin::And, q, k1);
        let odd = self.s.m.cmp(c, pred::NE, odd, k0);
        let tie_up = self.s.m.bin(c, Bin::And, tie, odd);
        let up = self.s.m.bin(c, Bin::Or, above, tie_up);
        let r = self.s.m.select(c, up, k1, k0);
        let r = self.s.m.bin(c, Bin::Add, q, r);
        // |x| >= 1 (and infinity) saturates; NaN gives 0.
        let one_h = k(self, 0x3C00);
        let big = self.s.m.cmp(c, pred::IUGE, mag, one_h);
        let r = self.s.m.select(c, big, ks, r);
        let inf = k(self, 0x7C00);
        let nan = self.s.m.cmp(c, pred::IUGT, mag, inf);
        let r = self.s.m.select(c, nan, k0, r);
        let r = if signed {
            let n = self.s.m.bin(c, Bin::Sub, k0, r);
            self.s.m.select(c, neg, n, r)
        } else {
            self.s.m.select(c, neg, k0, r)
        };
        let m16 = k(self, 0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, r, m16))
    }

    /// Half `high` of source `k` of a packed (VOP3P) operation, in the low
    /// 16 bits: op_sel picks the half the low result reads, op_sel_hi the
    /// half the high result reads. Packed integer instructions see the f32
    /// bits of an inline float constant.
    fn packed_src(&mut self, inst: &Inst, k: usize, high: bool, float: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
        let x = if float {
            self.f16_operand(inst, &op)?
        } else {
            self.operand(inst, &op)?
        };
        let c = self.cur;
        let x = if sel {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// Packed 16-bit operations (`v_pk_*`): each half computed as the
    /// 16-bit operation does, f16 through f32 as in [`Self::valu16`].
    fn packed16(&mut self, inst: &Inst, op: &str, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let float = op.ends_with("_f16");
        let n = match op {
            "fma_f16" | "mad_u16" | "mad_i16" => 3,
            "add_f16" | "mul_f16" | "min_f16" | "max_f16" | "add_u16" | "sub_u16" | "add_i16"
            | "sub_i16" | "mul_lo_u16" | "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16"
            | "max_u16" | "min_u16" | "max_i16" | "min_i16" => 2,
            _ => return Err("a packed 16-bit operation"),
        };
        if v.omod != 0 || !float && (v.clamp || v.neg != 0 || v.neg_hi != 0) {
            return Err("modifiers on a packed integer operation");
        }
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let mut halves = Vec::new();
        for high in [false, true] {
            let mut xs = Vec::new();
            for k in 0..n {
                let h = self.packed_src(inst, k, high, float)?;
                if float {
                    let mut f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
                    let neg = if high { v.neg_hi } else { v.neg };
                    if neg >> k & 1 != 0 {
                        let z = self.s.m.f32(0x8000_0000);
                        f = self.s.m.bin(c, Bin::Sub, z, f);
                    }
                    xs.push(f);
                } else {
                    xs.push(h);
                }
            }
            let r = if float {
                let mut f = match op {
                    "add_f16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                    "mul_f16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                    "min_f16" => self.max_min(false, xs[0], xs[1]),
                    "max_f16" => self.max_min(true, xs[0], xs[1]),
                    // shortcut: FMad in f32, as v_fma_f16.
                    _ => self.fmad(xs[0], xs[1], xs[2]),
                };
                if v.clamp {
                    f = self.unary(7, f);
                }
                self.s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
            } else {
                let k16 = self.s.m.i32(16);
                let sext = |l: &mut Self, x: V| {
                    let t = l.s.m.bin(c, Bin::Shl, x, k16);
                    l.s.m.bin(c, Bin::AShr, t, k16)
                };
                if op.ends_with("_i16") {
                    for x in &mut xs {
                        *x = sext(self, *x);
                    }
                }
                let k15 = self.s.m.i32(15);
                match op {
                    "add_u16" | "add_i16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                    "sub_u16" | "sub_i16" => self.s.m.bin(c, Bin::Sub, xs[0], xs[1]),
                    "mul_lo_u16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                    "mad_u16" | "mad_i16" => {
                        let m = self.s.m.bin(c, Bin::Mul, xs[0], xs[1]);
                        self.s.m.bin(c, Bin::Add, m, xs[2])
                    }
                    "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" => {
                        let sh = self.s.m.bin(c, Bin::And, xs[0], k15);
                        let o = match op {
                            "lshlrev_b16" => Bin::Shl,
                            "lshrrev_b16" => Bin::LShr,
                            _ => Bin::AShr,
                        };
                        let x = if op == "ashrrev_i16" {
                            sext(self, xs[1])
                        } else {
                            xs[1]
                        };
                        self.s.m.bin(c, o, x, sh)
                    }
                    _ => {
                        let p = match op {
                            "max_u16" => pred::IUGT,
                            "min_u16" => pred::IULT,
                            "max_i16" => pred::SGT,
                            _ => pred::SLT,
                        };
                        let t = self.s.m.cmp(c, p, xs[0], xs[1]);
                        self.s.m.select(c, t, xs[0], xs[1])
                    }
                }
            };
            let m = self.s.m.i32(0xFFFF);
            halves.push(self.s.m.bin(c, Bin::And, r, m));
        }
        let k16 = self.s.m.i32(16);
        let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
        let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed result outside a VGPR");
        };
        self.write(inst, Reg::V(reg), r, guard);
        Ok(())
    }

    fn integer(&mut self, inst: &Inst, name: &'static str) -> Result<V, Why> {
        let c = self.cur;
        let s = |l: &mut Self, k| l.src(inst, k);
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let m31 = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            l.s.m.bin(c, Bin::And, x, k31)
        };
        Ok(match name {
            "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_add_nc_u32" | "v_sub_nc_u32"
            | "v_subrev_nc_u32" | "v_mul_lo_u32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let (op, a, b) = match name {
                    "v_and_b32" => (Bin::And, a, b),
                    "v_or_b32" => (Bin::Or, a, b),
                    "v_xor_b32" => (Bin::Xor, a, b),
                    "v_add_nc_u32" => (Bin::Add, a, b),
                    "v_sub_nc_u32" => (Bin::Sub, a, b),
                    "v_subrev_nc_u32" => (Bin::Sub, b, a),
                    _ => (Bin::Mul, a, b),
                };
                self.s.m.bin(c, op, a, b)
            }
            "v_xnor_b32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let x = self.s.m.bin(c, Bin::Xor, a, b);
                let ones = k(self, u32::MAX);
                self.s.m.bin(c, Bin::Xor, x, ones)
            }
            "v_not_b32" => {
                let a = s(self, 0)?;
                let ones = k(self, u32::MAX);
                self.s.m.bin(c, Bin::Xor, a, ones)
            }
            "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" => {
                let (sh, a) = (s(self, 0)?, s(self, 1)?);
                let sh = m31(self, sh);
                let op = match name {
                    "v_lshlrev_b32" => Bin::Shl,
                    "v_lshrrev_b32" => Bin::LShr,
                    _ => Bin::AShr,
                };
                self.s.m.bin(c, op, a, sh)
            }
            "v_lshl_add_u32" | "v_lshl_or_b32" | "v_add_lshl_u32" | "v_and_or_b32"
            | "v_or3_b32" | "v_xad_u32" | "v_add3_u32" | "v_xor3_b32" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                match name {
                    "v_lshl_add_u32" | "v_lshl_or_b32" => {
                        let b = m31(self, b);
                        let t = self.s.m.bin(c, Bin::Shl, a, b);
                        let op = if name == "v_lshl_add_u32" {
                            Bin::Add
                        } else {
                            Bin::Or
                        };
                        self.s.m.bin(c, op, t, d)
                    }
                    "v_add_lshl_u32" => {
                        let t = self.s.m.bin(c, Bin::Add, a, b);
                        let d = m31(self, d);
                        self.s.m.bin(c, Bin::Shl, t, d)
                    }
                    _ => {
                        let (o1, o2) = match name {
                            "v_and_or_b32" => (Bin::And, Bin::Or),
                            "v_or3_b32" => (Bin::Or, Bin::Or),
                            "v_xad_u32" => (Bin::Xor, Bin::Add),
                            "v_add3_u32" => (Bin::Add, Bin::Add),
                            _ => (Bin::Xor, Bin::Xor),
                        };
                        let t = self.s.m.bin(c, o1, a, b);
                        self.s.m.bin(c, o2, t, d)
                    }
                }
            }
            "v_mul_u32_u24" | "v_mul_i32_i24" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let (sh, op) = (
                    k(self, 8),
                    if name == "v_mul_i32_i24" {
                        Bin::AShr
                    } else {
                        Bin::LShr
                    },
                );
                let a = self.s.m.bin(c, Bin::Shl, a, sh);
                let a = self.s.m.bin(c, op, a, sh);
                let b = self.s.m.bin(c, Bin::Shl, b, sh);
                let b = self.s.m.bin(c, op, b, sh);
                self.s.m.bin(c, Bin::Mul, a, b)
            }
            "v_bfe_u32" | "v_bfe_i32" => {
                let (a, off, w) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let w = m31(self, w);
                self.bfe(a, off, w, name == "v_bfe_i32")
            }
            "v_bfi_b32" => {
                let (m, a, b) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let ones = k(self, u32::MAX);
                let nm = self.s.m.bin(c, Bin::Xor, m, ones);
                let x = self.s.m.bin(c, Bin::And, m, a);
                let y = self.s.m.bin(c, Bin::And, nm, b);
                self.s.m.bin(c, Bin::Or, x, y)
            }
            "v_max_i32" | "v_min_i32" | "v_max_u32" | "v_min_u32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let p = match name {
                    "v_max_i32" => pred::SGT,
                    "v_min_i32" => pred::SLT,
                    "v_max_u32" => pred::IUGT,
                    _ => pred::IULT,
                };
                let t = self.s.m.cmp(c, p, a, b);
                self.s.m.select(c, t, a, b)
            }
            "v_mul_hi_u32" | "v_mul_hi_i32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                self.mul_hi(a, b, name == "v_mul_hi_i32")
            }
            "v_alignbit_b32" | "v_alignbyte_b32" => {
                // The low dword of {a, b} >> shift.
                let (a, b, sh) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let sh = if name == "v_alignbyte_b32" {
                    let three = k(self, 3);
                    let t = self.s.m.bin(c, Bin::And, sh, three);
                    let k3 = k(self, 3);
                    self.s.m.bin(c, Bin::Shl, t, k3)
                } else {
                    m31(self, sh)
                };
                let k32 = k(self, 32);
                let lo = self.s.m.bin(c, Bin::LShr, b, sh);
                let left = self.s.m.bin(c, Bin::Sub, k32, sh);
                let left = m31(self, left);
                let hi = self.s.m.bin(c, Bin::Shl, a, left);
                let zero = k(self, 0);
                let none = self.s.m.cmp(c, pred::EQ, sh, zero);
                let hi = self.s.m.select(c, none, zero, hi);
                self.s.m.bin(c, Bin::Or, lo, hi)
            }
            "v_bfrev_b32" => {
                let a = s(self, 0)?;
                self.s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a])
            }
            "v_bcnt_u32_b32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let n = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[a]);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            "v_mad_u32_u24" | "v_mad_i32_i24" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let (sh, op) = (
                    k(self, 8),
                    if name == "v_mad_i32_i24" {
                        Bin::AShr
                    } else {
                        Bin::LShr
                    },
                );
                let a = self.s.m.bin(c, Bin::Shl, a, sh);
                let a = self.s.m.bin(c, op, a, sh);
                let b = self.s.m.bin(c, Bin::Shl, b, sh);
                let b = self.s.m.bin(c, op, b, sh);
                let m = self.s.m.bin(c, Bin::Mul, a, b);
                self.s.m.bin(c, Bin::Add, m, d)
            }
            "v_min3_i32" | "v_max3_i32" | "v_min3_u32" | "v_max3_u32" | "v_med3_i32"
            | "v_med3_u32" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let signed = name.ends_with("i32");
                let (lt, gt) = if signed {
                    (pred::SLT, pred::SGT)
                } else {
                    (pred::IULT, pred::IUGT)
                };
                let pick = |l: &mut Self, p, x, y| {
                    let t = l.s.m.cmp(c, p, x, y);
                    l.s.m.select(c, t, x, y)
                };
                match &name[2..6] {
                    "min3" => {
                        let t = pick(self, lt, a, b);
                        pick(self, lt, t, d)
                    }
                    "max3" => {
                        let t = pick(self, gt, a, b);
                        pick(self, gt, t, d)
                    }
                    _ => {
                        let lo = pick(self, lt, a, b);
                        let hi = pick(self, gt, a, b);
                        let t = pick(self, lt, hi, d);
                        pick(self, gt, lo, t)
                    }
                }
            }
            "v_perm_b32" => {
                // Byte i of the result is byte S of {src0, src1} (src1 the
                // low dword) for selector byte S below 8; 8-11 repeat the
                // sign of bytes 1 and 3 of src1, then of src0; 12 is 0x00,
                // higher 0xFF.
                let Fields::Valu(v) = &inst.fields else {
                    unreachable!()
                };
                let sel = match v.src.get(2) {
                    Some(&Operand::Literal(x)) => x,
                    Some(&Operand::Const(k)) => crate::resource::inline(k).ok_or(name)?,
                    _ => {
                        // A computed selector: each byte picked at run time.
                        let (a, b, sv) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                        let mut r = k(self, 0);
                        for i in 0..4u32 {
                            let (sh, ff) = (k(self, 8 * i), k(self, 0xFF));
                            let sel = self.s.m.bin(c, Bin::LShr, sv, sh);
                            let sel = self.s.m.bin(c, Bin::And, sel, ff);
                            // Select a dword and a byte within it.
                            // Later selects handle codes 8 and above.
                            let four = k(self, 4);
                            let zero = k(self, 0);
                            let high = self.s.m.bin(c, Bin::And, sel, four);
                            let high = self.s.m.cmp(c, pred::NE, high, zero);
                            let word = self.s.m.select(c, high, a, b);
                            let three = k(self, 3);
                            let index = self.s.m.bin(c, Bin::And, sel, three);
                            let bits = self.s.m.bin(c, Bin::Shl, index, three);
                            let x = self.s.m.bin(c, Bin::LShr, word, bits);
                            let mut byte = self.s.m.bin(c, Bin::And, x, ff);
                            // 8-11: the sign of bytes 1, 3 of src1, then of src0.
                            for (n, src, bit) in [(8, b, 15), (9, b, 31), (10, a, 15), (11, a, 31)]
                            {
                                let left = k(self, 31 - bit);
                                let t = self.s.m.bin(c, Bin::Shl, src, left);
                                let k31 = k(self, 31);
                                let t = self.s.m.bin(c, Bin::AShr, t, k31);
                                let t = self.s.m.bin(c, Bin::And, t, ff);
                                let kn = k(self, n);
                                let is = self.s.m.cmp(c, pred::EQ, sel, kn);
                                byte = self.s.m.select(c, is, t, byte);
                            }
                            let (k12, z) = (k(self, 12), k(self, 0));
                            let is12 = self.s.m.cmp(c, pred::EQ, sel, k12);
                            byte = self.s.m.select(c, is12, z, byte);
                            let above = self.s.m.cmp(c, pred::IUGT, sel, k12);
                            byte = self.s.m.select(c, above, ff, byte);
                            let at = k(self, 8 * i);
                            let byte = self.s.m.bin(c, Bin::Shl, byte, at);
                            r = self.s.m.bin(c, Bin::Or, r, byte);
                        }
                        return Ok(r);
                    }
                };
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let mut r = k(self, 0);
                for i in 0..4 {
                    let pick = sel >> (8 * i) & 0xFF;
                    let byte = match pick {
                        0..=7 => {
                            let (src, n) = if pick < 4 { (b, pick) } else { (a, pick - 4) };
                            let sh = k(self, 8 * n);
                            let t = self.s.m.bin(c, Bin::LShr, src, sh);
                            let ff = k(self, 0xFF);
                            self.s.m.bin(c, Bin::And, t, ff)
                        }
                        8..=11 => {
                            let src = if pick < 10 { b } else { a };
                            let bit = if pick % 2 == 0 { 15 } else { 31 };
                            let left = k(self, 31 - bit);
                            let t = self.s.m.bin(c, Bin::Shl, src, left);
                            let k31 = k(self, 31);
                            let t = self.s.m.bin(c, Bin::AShr, t, k31);
                            let ff = k(self, 0xFF);
                            self.s.m.bin(c, Bin::And, t, ff)
                        }
                        12 => continue,
                        _ => k(self, 0xFF),
                    };
                    let at = k(self, 8 * i);
                    let byte = self.s.m.bin(c, Bin::Shl, byte, at);
                    r = self.s.m.bin(c, Bin::Or, r, byte);
                }
                r
            }
            "v_bfm_b32" => {
                // ((1 << src0[4:0]) - 1) << src1[4:0]
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let one = k(self, 1);
                let (a, b) = (m31(self, a), m31(self, b));
                let m = self.s.m.bin(c, Bin::Shl, one, a);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                self.s.m.bin(c, Bin::Shl, m, b)
            }
            "v_cvt_pk_u8_f32" => {
                // src0 rounded to nearest even and saturated to a byte, into
                // byte src1[1:0] of src2.
                let f = self.fsrc(inst, 0)?;
                let (b, d) = (s(self, 1)?, s(self, 2)?);
                let f = self.unary(26, f);
                let (zero, max) = (self.s.m.f32(0), self.s.m.f32(255.0f32.to_bits()));
                let f = self.binary(35, f, zero);
                let f = self.binary(36, f, max);
                let x = self.s.m.cast(c, Cast::FpToUi, f, self.s.t.i32);
                let (three, k3) = (k(self, 3), k(self, 3));
                let sh = self.s.m.bin(c, Bin::And, b, three);
                let sh = self.s.m.bin(c, Bin::Shl, sh, k3);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let ff = k(self, 0xFF);
                let hole = self.s.m.bin(c, Bin::Shl, ff, sh);
                let ones = k(self, u32::MAX);
                let hole = self.s.m.bin(c, Bin::Xor, hole, ones);
                let d = self.s.m.bin(c, Bin::And, d, hole);
                self.s.m.bin(c, Bin::Or, d, x)
            }
            "v_ffbl_b32" => {
                // -1 for zero, as DXIL's first-bit-low.
                let a = s(self, 0)?;
                self.s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 32, &[a])
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                // Bits of the mask's low (high) half below this lane, plus src1:
                // with an all-ones mask, the lane index.
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                // Mesh lanes are the console's by construction; pixel and
                // vertex lanes are the host's, as their masks are.
                if self.mask_data == MaskData::Host {
                    // Host lanes: the mask must be one (a ballot) or all lanes.
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let host = match v.src.first() {
                        Some(&Operand::Const(193)) => true,
                        Some(&Operand::Scalar { code, .. }) => {
                            inst.read(Reg::S(code)).is_some_and(|m| {
                                self.x.st.masks.contains_key(&m) || self.x.st.highs.contains_key(&m)
                            })
                        }
                        _ => false,
                    };
                    if !host {
                        return Err("v_mbcnt of a mask that is no ballot (console lane layout)");
                    }
                    self.s.flags |= flags::WAVE_OPS;
                } else if self.s.mesh.is_none() {
                    self.cross_lane(false)?;
                }
                let mut lane = if self.local_var_wave {
                    self.lane_index()
                } else {
                    self.console_lane()
                };
                if self.half_waves {
                    // the lane in its half: masks are the half's
                    let k31 = k(self, 31);
                    lane = self.s.m.bin(c, Bin::And, lane, k31);
                }
                let below = if name == "v_mbcnt_lo_u32_b32" {
                    lane
                } else {
                    let (k32, z) = (k(self, 32), k(self, 0));
                    let t = self.s.m.bin(c, Bin::Sub, lane, k32);
                    let low = self.s.m.cmp(c, pred::IULT, lane, k32);
                    self.s.m.select(c, low, z, t)
                };
                // (1 << below) - 1, all ones from 32 on.
                let (one, k32, ones) = (k(self, 1), k(self, 32), k(self, u32::MAX));
                let sh = m31(self, below);
                let m = self.s.m.bin(c, Bin::Shl, one, sh);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                let full = self.s.m.cmp(c, pred::IUGE, below, k32);
                let m = self.s.m.select(c, full, ones, m);
                let x = self.s.m.bin(c, Bin::And, a, m);
                let n = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[x]);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            _ => return Err(name),
        })
    }

    fn compare(&mut self, inst: &Inst, rest: &str) -> Result<(), Why> {
        let (op, ty) = rest.rsplit_once('_').ok_or("a compare")?;
        let c = self.cur;
        let r = match ty {
            "f32" | "f16" if op == "class" => {
                // Bit k of src1 tests class k: signalling NaN, quiet NaN,
                // -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf.
                let f16 = ty == "f16";
                let x = if f16 {
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let mut h = self.half_src(inst, 0)?;
                    if v.abs & 1 != 0 {
                        let m = self.s.m.i32(0x7FFF);
                        h = self.s.m.bin(c, Bin::And, h, m);
                    }
                    if v.neg & 1 != 0 {
                        let s = self.s.m.i32(0x8000);
                        h = self.s.m.bin(c, Bin::Xor, h, s);
                    }
                    h
                } else {
                    let x = self.fsrc(inst, 0)?;
                    self.as_int(x)
                };
                let mask = self.src(inst, 1)?;
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
                    (10, 15, 0x1F, 0x03FF, 0x0200)
                } else {
                    (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
                };
                let (k_exp, k_sign, k_emax, mant, quiet) = (
                    k(self, exp_sh),
                    k(self, sign_sh),
                    k(self, exp_mask),
                    k(self, mant_mask),
                    k(self, quiet_bit),
                );
                let e = self.s.m.bin(c, Bin::LShr, x, k_exp);
                let e = self.s.m.bin(c, Bin::And, e, k_emax);
                let m = self.s.m.bin(c, Bin::And, x, mant);
                let neg = self.s.m.bin(c, Bin::LShr, x, k_sign);
                let zero = k(self, 0);
                let (e0, emax) = (
                    self.s.m.cmp(c, pred::EQ, e, zero),
                    self.s.m.cmp(c, pred::EQ, e, k_emax),
                );
                let m0 = self.s.m.cmp(c, pred::EQ, m, zero);
                let q = self.s.m.bin(c, Bin::And, x, quiet);
                let q = self.s.m.cmp(c, pred::NE, q, zero);
                // Positive classes 6-9; negative ones are 11 minus those.
                let (normal, inf, zero_c, denorm) =
                    (k(self, 8), k(self, 9), k(self, 6), k(self, 7));
                let t = self.s.m.select(c, m0, zero_c, denorm);
                let t = self.s.m.select(c, e0, t, normal);
                let t = self.s.m.select(c, emax, inf, t);
                let eleven = k(self, 11);
                let mirrored = self.s.m.bin(c, Bin::Sub, eleven, t);
                let is_neg = self.s.m.cmp(c, pred::NE, neg, zero);
                let t = self.s.m.select(c, is_neg, mirrored, t);
                let (one, snan) = (k(self, 1), k(self, 0));
                let nan_class = self.s.m.select(c, q, one, snan);
                let yes = self.s.m.bool(true);
                let nan = self.s.m.bin(c, Bin::Xor, m0, yes);
                let nan = self.s.m.bin(c, Bin::And, nan, emax);
                let t = self.s.m.select(c, nan, nan_class, t);
                let bit = self.s.m.bin(c, Bin::LShr, mask, t);
                let bit = self.s.m.bin(c, Bin::And, bit, one);
                self.s.m.cmp(c, pred::NE, bit, zero)
            }
            "f32" | "f16" => {
                let (a, b) = if ty == "f16" {
                    (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?)
                } else {
                    (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?)
                };
                if op == "lg" {
                    // Ordered and not equal, false for a NaN, as `olt | ogt`.
                    // `fcmp one` means the same, but the AMD D3D12 driver
                    // runs it as unordered (true for a NaN) where NVIDIA
                    // and WARP do not; olt and ogt agree on all three.
                    let lt = self.s.m.cmp(c, pred::OLT, a, b);
                    let gt = self.s.m.cmp(c, pred::OGT, a, b);
                    self.s.m.bin(c, Bin::Or, lt, gt)
                } else {
                    let p = match op {
                        "f" => pred::FALSE,
                        "lt" => pred::OLT,
                        "eq" => pred::OEQ,
                        "le" => pred::OLE,
                        "gt" => pred::OGT,
                        "ge" => pred::OGE,
                        "o" => pred::ORD,
                        "u" => pred::UNO,
                        "nge" => pred::ULT,
                        "nlg" => pred::UEQ,
                        "ngt" => pred::ULE,
                        "nle" => pred::UGT,
                        "neq" => pred::UNE,
                        "nlt" => pred::UGE,
                        "tru" => pred::TRUE,
                        _ => return Err(inst.name()),
                    };
                    self.s.m.cmp(c, p, a, b)
                }
            }
            "u64" | "i64" => {
                // On the two dwords, not as i64: AMD's D3D12 shader compiler
                // orders 64-bit integers as if their dwords were swapped
                // (RX 9070 and gfx1036 alike; equality is unaffected), where
                // WARP compares them right. The high dwords decide, signed
                // for i64; equal ones leave it to the low dwords, unsigned.
                let (alo, ahi) = self.src64_dwords(inst, 0)?;
                let (blo, bhi) = self.src64_dwords(inst, 1)?;
                let signed = ty == "i64";
                let cmp = |l: &mut Self, p, x, y| l.s.m.cmp(c, p, x, y);
                match op {
                    "eq" | "ne" | "lg" => {
                        let lo = cmp(self, pred::EQ, alo, blo);
                        let hi = cmp(self, pred::EQ, ahi, bhi);
                        let eq = self.s.m.bin(c, Bin::And, lo, hi);
                        if op == "eq" {
                            eq
                        } else {
                            let yes = self.s.m.bool(true);
                            self.s.m.bin(c, Bin::Xor, eq, yes)
                        }
                    }
                    "lt" | "le" | "gt" | "ge" => {
                        let (hi_p, lo_p) = match (op, signed) {
                            ("lt", true) => (pred::SLT, pred::IULT),
                            ("le", true) => (pred::SLT, pred::IULE),
                            ("gt", true) => (pred::SGT, pred::IUGT),
                            ("ge", true) => (pred::SGT, pred::IUGE),
                            ("lt", false) => (pred::IULT, pred::IULT),
                            ("le", false) => (pred::IULT, pred::IULE),
                            ("gt", false) => (pred::IUGT, pred::IUGT),
                            _ => (pred::IUGT, pred::IUGE),
                        };
                        let hi = cmp(self, hi_p, ahi, bhi);
                        let hi_eq = cmp(self, pred::EQ, ahi, bhi);
                        let lo = cmp(self, lo_p, alo, blo);
                        let lo = self.s.m.bin(c, Bin::And, hi_eq, lo);
                        self.s.m.bin(c, Bin::Or, hi, lo)
                    }
                    _ => return Err("a 64-bit compare"),
                }
            }
            "u32" | "i32" | "u16" | "i16" => {
                let (a, b) = if ty.ends_with("16") {
                    let (mut a, mut b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                    if ty == "i16" {
                        let k16 = self.s.m.i32(16);
                        for x in [&mut a, &mut b] {
                            let t = self.s.m.bin(c, Bin::Shl, *x, k16);
                            *x = self.s.m.bin(c, Bin::AShr, t, k16);
                        }
                    }
                    (a, b)
                } else {
                    (self.src(inst, 0)?, self.src(inst, 1)?)
                };
                let signed = ty == "i32" || ty == "i16";
                let p = match op {
                    "eq" => pred::EQ,
                    "ne" | "lg" => pred::NE,
                    "lt" if signed => pred::SLT,
                    "le" if signed => pred::SLE,
                    "gt" if signed => pred::SGT,
                    "ge" if signed => pred::SGE,
                    "lt" => pred::IULT,
                    "le" => pred::IULE,
                    "gt" => pred::IUGT,
                    "ge" => pred::IUGE,
                    "f" | "t" => {
                        self.lane(inst, Some(op == "t"));
                        return Ok(());
                    }
                    _ => return Err("an integer compare"),
                };
                if !ty.ends_with("16")
                    && self.active_guard.is_none()
                    && self.guard_depth == 0
                    && let Fields::Valu(v) = &inst.fields
                    && let Some(Operand::Scalar { code, .. }) = v.dst
                    && let Some(lo) = inst.write(Reg::S(code))
                    && self.guarded_uniform_cmp_plan.contains_key(&lo)
                {
                    let resolve_u = |idx: usize, fallback: V| -> Option<V> {
                        if let Some(&Operand::Vector { reg, .. }) = v.src.get(idx) {
                            let rv = inst.read(Reg::V(reg))?;
                            if self.uniform.contains(&rv) {
                                Some(fallback)
                            } else {
                                self.guarded_uniform_val.get(&rv).copied()
                            }
                        } else {
                            Some(fallback)
                        }
                    };
                    if let (Some(ua), Some(ub)) = (resolve_u(0, a), resolve_u(1, b)) {
                        let ur = self.s.m.cmp(c, p, ua, ub);
                        self.guarded_uniform_cmp_val.insert(lo, ur);
                    }
                }
                self.s.m.cmp(c, p, a, b)
            }
            _ => return Err(inst.name()),
        };
        self.lane_bits_for(inst, r);
        Ok(())
    }

    fn lane(&mut self, inst: &Inst, value: Option<bool>) {
        let b = self.s.m.bool(value == Some(true));
        self.lane_bits_for(inst, b);
    }

    fn lane_bits_for(&mut self, inst: &Inst, r: V) {
        let Fields::Valu(v) = &inst.fields else {
            return;
        };
        let code = if inst.name().starts_with("v_cmpx") {
            Some(EXEC)
        } else {
            match v.dst {
                Some(Operand::Scalar { code, .. }) => Some(code),
                _ => None,
            }
        };
        if let Some(lo) = code.and_then(|c| inst.write(Reg::S(c))) {
            self.lane_bits.insert(lo, r);
            if self.active_guard.is_none()
                && self.guard_depth == 0
                && self.uniform_lane_atoms.contains(&lo)
            {
                self.uniform_lane_val.insert(lo, r);
            }
        }
        for &(_, w) in &inst.writes {
            self.vals
                .entry(w)
                .or_insert(Val::Missing("a lane mask read as data"));
        }
    }

    fn interp(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let Some(&interp) = self.interps.get(&site) else {
            return Err("the first half of an interpolation");
        };
        let name = inst.name();
        let (dst, src) = match &inst.fields {
            Fields::Vintrp { dst, src, .. } => (*dst, Some(*src)),
            Fields::Valu(v) => {
                if v.abs != 0 || v.neg != 0 {
                    return Err("interpolation operand modifiers");
                }
                (v.dst.ok_or("an interpolation")?, v.src.get(1).copied())
            }
            _ => unreachable!(),
        };
        let Operand::Vector { reg, .. } = dst else {
            return Err("an interpolation");
        };
        // A float operand of the instruction.
        let float = |l: &mut Self, op: Option<Operand>| -> Result<V, Why> {
            let x = l.operand(inst, &op.ok_or("an interpolation operand")?)?;
            Ok(l.as_float(x))
        };
        // What the result adds to the evaluated channel (a second half's
        // first half, when the halves evaluate on their own).
        let mut add = None;
        let mut zero_eval = false;
        let (attribute, eval) = match *interp {
            Interp::Interpolated {
                attribute,
                barycentric,
                ..
            } => {
                let mode = interp_mode(barycentric).ok_or("pull-model interpolation")?;
                let eval = if self.per_vertex(attribute.row) {
                    // The element is read per vertex elsewhere, so it is
                    // constant: weigh its vertices with SV_Barycentrics.
                    let mut ij = [None; 2];
                    for (index, w) in ij.iter_mut().enumerate() {
                        let x = match self.barycentric(barycentric, index as u8) {
                            Val::I32(x) => x,
                            Val::Missing(w) => return Err(w),
                            Val::Bit(_) => unreachable!(),
                        };
                        *w = Some(self.as_float(x));
                    }
                    Eval::Weights {
                        p0: true,
                        i: ij[0],
                        j: ij[1],
                    }
                } else {
                    Eval::Mode(mode)
                };
                (attribute, eval)
            }
            // P0, the provoking vertex: a flat (nointerpolation) input.
            Interp::Vertex {
                attribute,
                vertex: 2,
            } => (attribute, Eval::Mode(1)),
            // P10 and P20: what the first and second halves weigh, P1 - P0
            // and P2 - P0, which is what the hardware holds for an
            // attribute the program also interpolates.
            Interp::Vertex { attribute, vertex } if self.interpolated(attribute.row) => {
                if !host_barycentrics() {
                    zero_eval = true;
                    (attribute, Eval::Mode(2))
                } else {
                    let one = Some(self.s.m.f32(1f32.to_bits()));
                    let (i, j) = if vertex == 0 {
                        (one, None)
                    } else {
                        (None, one)
                    };
                    (attribute, Eval::Weights { p0: false, i, j })
                }
            }
            Interp::Vertex { .. } => return Err("a non-provoking vertex value"),
            // A half of an interpolation with computed i or j: P0 + i P10,
            // or the old dst (f16: the third operand) + j P20.
            Interp::Weighted { attribute } if name.starts_with("v_interp_p1") => {
                if !host_barycentrics() {
                    (attribute, Eval::Mode(2))
                } else {
                    let i = Some(float(self, src)?);
                    (
                        attribute,
                        Eval::Weights {
                            p0: true,
                            i,
                            j: None,
                        },
                    )
                }
            }
            Interp::Weighted { attribute } => {
                let old = match &inst.fields {
                    Fields::Valu(v) => v.src.get(2).copied(),
                    _ => Some(dst),
                };
                add = Some(float(self, old)?);
                if !host_barycentrics() {
                    zero_eval = true;
                    (attribute, Eval::Mode(2))
                } else {
                    let j = Some(float(self, src)?);
                    (
                        attribute,
                        Eval::Weights {
                            p0: false,
                            i: None,
                            j,
                        },
                    )
                }
            }
        };
        let packing = match &self.x.native.io {
            StageIo::Ps { inputs, .. } => inputs
                .iter()
                .find(|i| i.row == attribute.row && i.fp16)
                .map(|i| {
                    let packs = if i.pack2 {
                        input_packs(&self.x.native.io, &self.s.inputs)
                    } else {
                        Vec::new()
                    };
                    (i.pack2, packs)
                }),
            _ => None,
        };
        let f16 = name.ends_with("_f16");
        // The evaluated channel plus `add`, as a float.
        let total = |l: &mut Self, row: u8, ch: u8| -> Result<V, Why> {
            let x = if zero_eval {
                l.s.m.f32(0f32.to_bits())
            } else {
                let x = l.eval_channel(row, ch, eval)?;
                l.as_float(x)
            };
            Ok(match add {
                Some(a) => l.s.m.bin(l.cur, Bin::Add, a, x),
                None => x,
            })
        };
        let x = match packing {
            None if f16 || attribute.high => return Err("a 16-bit read of a 32-bit input"),
            None => {
                let x = total(self, attribute.row, attribute.channel)?;
                self.as_int(x)
            }
            Some((pack2, packs)) => {
                // 16-bit values: one in the low half of each dword, or two
                // per dword (`packed_half`); the host's are 32-bit floats.
                let half = |l: &mut Self, h: u8| -> Result<Option<V>, Why> {
                    let src = if pack2 {
                        packed_half(&l.s.inputs, &packs, attribute.row, h)
                    } else {
                        h.is_multiple_of(2).then_some((attribute.row, h / 2))
                    };
                    match src {
                        Some((row, ch)) => total(l, row, ch).map(Some),
                        None => Ok(None),
                    }
                };
                let to_f16 = |l: &mut Self, f: V| {
                    let i32t = l.s.t.i32;
                    l.s.op(l.cur, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
                };
                let h = 2 * attribute.channel + u8::from(attribute.high);
                let c = self.cur;
                if name == "v_interp_p1ll_f16" {
                    // An f32 result from 16-bit vertex values.
                    match half(self, h)? {
                        Some(f) => self.as_int(f),
                        None => self.s.m.i32(0),
                    }
                } else if f16 {
                    // omod and clamp belong to the f16 instruction, applied in
                    // f32 so the half conversion rounds once; op_sel[3] picks
                    // the destination half (upstream #1696, #1338). A padding
                    // half no element holds reads as zero (upstream #1291).
                    let lo = match half(self, h)? {
                        Some(mut f) => {
                            if let Fields::Valu(v) = &inst.fields {
                                if v.omod != 0 {
                                    let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)];
                                    let k = self.s.m.f32(factor.to_bits());
                                    f = self.s.m.bin(c, Bin::Mul, f, k);
                                }
                                if v.clamp {
                                    f = self.unary(7, f);
                                }
                            }
                            to_f16(self, f)
                        }
                        None => self.s.m.i32(0),
                    };
                    if matches!(inst.fields, Fields::Valu(_)) {
                        // A pixel interpolates in every lane; guards only hide inactive ones.
                        return self.write_half(inst, lo, None);
                    }
                    self.low_half(inst, reg, lo)
                } else if matches!(eval, Eval::Mode(1)) {
                    // The whole dword of a flat input: both halves.
                    let h = 2 * attribute.channel;
                    let z = self.s.m.i32(0);
                    let lo = match half(self, h)? {
                        Some(f) => to_f16(self, f),
                        None => z,
                    };
                    let hi = match half(self, h + 1)? {
                        Some(f) => to_f16(self, f),
                        None => z,
                    };
                    let k16 = self.s.m.i32(16);
                    let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                    self.s.m.bin(c, Bin::Or, lo, hi)
                } else {
                    return Err("32-bit interpolation of a 16-bit input");
                }
            }
        };
        // A pixel interpolates in every lane; guards only hide inactive ones.
        self.write(inst, Reg::V(reg), x, None);
        Ok(())
    }

    /// Whether the program reads attribute row `row` per vertex (an
    /// interpolation with computed barycentrics, or P10 or P20): then its
    /// element is declared constant and read with `attributeAtVertex`.
    fn per_vertex(&self, row: u8) -> bool {
        if !host_barycentrics() {
            return false;
        }
        self.x.io.interps.iter().any(|(_, i)| match *i {
            Interp::Weighted { attribute } => attribute.row == row,
            Interp::Vertex { attribute, vertex } => {
                attribute.row == row && vertex != 2 && self.interpolated(row)
            }
            Interp::Interpolated { .. } => false,
        })
    }

    /// Whether the program interpolates attribute row `row` (so the
    /// hardware holds P1 - P0 and P2 - P0 for it).
    fn interpolated(&self, row: u8) -> bool {
        self.x.io.interps.iter().any(|(_, i)| match *i {
            Interp::Interpolated { attribute, .. } | Interp::Weighted { attribute } => {
                attribute.row == row
            }
            Interp::Vertex { .. } => false,
        })
    }

    /// Channel `ch` of input row `row` evaluated as `eval` says, as raw bits.
    fn eval_channel(&mut self, row: u8, ch: u8, eval: Eval) -> Result<V, Why> {
        let (id, col) = self
            .find_input(row, ch)
            .ok_or("an input the signature lacks")?;
        let mode = match eval {
            Eval::Mode(mode) => mode,
            Eval::Weights { .. } => 1,
        };
        let e = &mut self.s.inputs[id];
        if e.interp != mode && e.usage != 0 {
            return Err("one input interpolated two ways");
        }
        e.interp = mode;
        let Eval::Weights { p0, i, j } = eval else {
            return match self.load_any_input(id, col) {
                Val::I32(x) => Ok(x),
                _ => Err("an input"),
            };
        };
        let v0 = self.vertex_input(id, col, 0);
        let c = self.cur;
        let mut acc = p0.then_some(v0);
        for (k, w) in [(1, i), (2, j)] {
            let Some(w) = w else { continue };
            let vk = self.vertex_input(id, col, k);
            let d = self.s.m.bin(c, Bin::Sub, vk, v0);
            acc = Some(match acc {
                Some(a) => self.fmad(w, d, a),
                None => self.s.m.bin(c, Bin::Mul, w, d),
            });
        }
        let acc = acc.ok_or("an interpolation")?;
        Ok(self.as_int(acc))
    }

    /// Vertex `k` (0 the provoking vertex, as `barycentric` orders them)
    /// of a constant input element's channel, as a float.
    fn vertex_input(&mut self, id: usize, col: u8, k: u8) -> V {
        let e = &mut self.s.inputs[id];
        e.usage |= 1 << col;
        let int = e.comp != 9;
        let (ty, suffix) = if int {
            (self.s.t.i32, ".i32")
        } else {
            (self.s.t.f32, ".f32")
        };
        self.s.flags |= flags::BARYCENTRICS;
        let entry = self.s.entry;
        let args = [
            self.s.m.i32(id as u32),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.i8(k),
        ];
        let v = self.s.op(
            entry,
            &format!("attributeAtVertex{suffix}"),
            Attr::ReadNone,
            ty,
            137,
            &args,
        );
        if int {
            self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.f32)
        } else {
            v
        }
    }

    /// `x` (an f16 in the low bits) as the low half of VGPR `reg`: 16-bit
    /// results keep the register's high half (GFX10).
    fn low_half(&mut self, inst: &Inst, reg: u8, x: V) -> V {
        let c = self.cur;
        let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let (high, low) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF));
        let old = self.s.m.bin(c, Bin::And, old, high);
        let x = self.s.m.bin(c, Bin::And, x, low);
        self.s.m.bin(c, Bin::Or, old, x)
    }

    fn image(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            dmask,
            dim,
            unorm,
            a16,
            d16,
            tfe,
            lwe,
            cache,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *tfe || *lwe {
            return Err("an image access with tfe or lwe");
        }
        let name = inst.name();
        // A load or sample with no channel enabled returns the first.
        let dmask = if *dmask == 0 { &1 } else { dmask };
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let (kind, coords) = match dim {
            0 => (1, 1),
            1 => (2, 2),
            2 => (4, 3),
            // Sampled (face coordinates and face, see `cube_direction`) or
            // sized only.
            3 if name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name == "image_get_resinfo" =>
            {
                (5, 3)
            }
            4 => (6, 2),
            5 => (7, 3),
            _ => return Err("an image dimension (cube loads or MSAA)"),
        };
        // Address VGPRs in order.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        // Full 32-bit address VGPR at `reg_idx` (offset, bias, z-compare).
        let addr_u32 = |l: &mut Self, reg_idx: usize| -> Result<V, Why> {
            let r = *regs.get(reg_idx).ok_or("an image address")?;
            let v = inst.read(Reg::V(r)).ok_or("an image address")?;
            l.i32_of(v)
        };
        // With a16, two 16-bit components per VGPR starting at `base_reg`, low half first.
        let addr_packed = |l: &mut Self, base_reg: usize, k: usize| -> Result<V, Why> {
            let x = addr_u32(l, base_reg + if *a16 { k / 2 } else { k })?;
            if !*a16 {
                return Ok(x);
            }
            let c = l.cur;
            let (sh, mask) = (l.s.m.i32(16 * (k as u32 % 2)), l.s.m.i32(0xFFFF));
            let x = l.s.m.bin(c, Bin::LShr, x, sh);
            Ok(l.s.m.bin(c, Bin::And, x, mask))
        };
        let addr_val = |l: &mut Self, k: usize| -> Result<V, Why> { addr_packed(l, 0, k) };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked image")?;
        let store = name.starts_with("image_store");
        let uav = store || self.is_uav(src);
        let props = (kind | uav_bits(uav, cache.glc), 0x409);
        if let Some(op) = name.strip_prefix("image_atomic_") {
            // GLC returns the old value. DXIL implements subtraction by adding
            // the two's complement of the operand at the same width.
            let code = match op {
                "add" | "sub" => 0,
                "and" => 1,
                "or" => 2,
                "xor" => 3,
                "smin" => 4,
                "smax" => 5,
                "umin" => 6,
                "umax" => 7,
                "swap" => 8,
                "cmpswap" => u32::MAX,
                _ => return Err(name),
            };
            if *d16 || *a16 {
                return Err("a 16-bit image atomic");
            }
            // Compare-exchange consumes a replacement followed by a comparand.
            let compare = code == u32::MAX;
            let wide = match (compare, *dmask) {
                (false, 1) | (true, 3) => false,
                (false, 3) | (true, 15) => true,
                _ => return Err("an image atomic data mask"),
            };
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image atomic data");
            };
            let width = if wide { 2 } else { 1 };
            let vals = self.vgprs(inst, data, if compare { 2 * width } else { width })?;
            let (ty, component) = if wide {
                self.s.flags |= flags::INT64 | flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64;
                (self.s.m.int(64), 0x107) // one uint64_t in an R32G32_UINT view
            } else {
                (self.s.t.i32, 0x105)
            };
            let original = if wide {
                self.join64(vals[0], vals[1])
            } else {
                vals[0]
            };
            let value = if op == "sub" {
                let zero = self.s.m.int_const(ty, 0);
                self.s.m.bin(c, Bin::Sub, zero, original)
            } else {
                original
            };
            let h = self.handle(site, src, false, (kind | uav_bits(true, cache.glc), component))?;
            let mut args = vec![h];
            let (intrinsic, opcode) = if compare {
                let comparand = if wide {
                    self.join64(vals[2], vals[3])
                } else {
                    vals[1]
                };
                args.extend(cs);
                args.extend([comparand, value]);
                let intrinsic = if wide {
                    "atomicCompareExchange.i64"
                } else {
                    "atomicCompareExchange.i32"
                };
                (intrinsic, 79)
            } else {
                args.push(self.s.m.i32(code));
                args.extend(cs);
                args.push(value);
                (
                    if wide {
                        "atomicBinOp.i64"
                    } else {
                        "atomicBinOp.i32"
                    },
                    78,
                )
            };
            let at = self.begin_guarded(guard);
            let r = self
                .s
                .op(self.cur, intrinsic, Attr::NoUnwind, ty, opcode, &args);
            if cache.glc {
                let old = self.end_guarded(at, &[(r, original)])[0];
                if wide {
                    let (lo, hi) = self.split64(old);
                    self.write(inst, Reg::V(reg), lo, None);
                    self.write(inst, Reg::V(reg + 1), hi, None);
                } else {
                    self.write(inst, Reg::V(reg), old, None);
                }
            } else {
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if store {
            if name != "image_store" {
                return Err("an image store to a mip level");
            }
            // shortcut: stores are taken to write all four channels of a
            // float format (the console converts by the view's format).
            if *dmask != 0xF {
                return Err("an image store of some channels");
            }
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image store data");
            };
            let mut vals = Vec::new();
            for k in 0..4u8 {
                // d16: two f16 channels per VGPR, low half first.
                let r = if *d16 { k / 2 } else { k };
                let v = inst.read(Reg::V(reg + r)).ok_or("image store data")?;
                vals.push(if *d16 {
                    let mut x = self.i32_of(v)?;
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(self.cur, Bin::LShr, x, k16);
                    }
                    let f32t = self.s.t.f32;
                    self.s
                        .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x])
                } else {
                    self.float_of(v)?
                });
            }
            let vals: Vec<V> = vals.into_iter().map(|v| self.nan_guard(v, false)).collect();
            let h = self.handle(site, src, false, props)?;
            let at = self.begin_guarded(guard);
            let mut args = vec![h];
            args.extend(cs);
            args.extend(vals);
            args.push(self.s.m.i8(0xF));
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                "textureStore.f32",
                Attr::NoUnwind,
                void,
                67,
                &args,
            );
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let has_cl = name.ends_with("_cl");
        let (op, sample) = match name {
            "image_sample" | "image_sample_o" | "image_sample_cl" => (60, true),
            "image_sample_lz" | "image_sample_l" | "image_sample_lz_o" => (62, true),
            "image_sample_b" | "image_sample_b_cl" => (61, true),
            "image_sample_c_lz" => (65, true),
            "image_sample_d" | "image_sample_d_cl" => (63, true),
            "image_get_lod" if self.s.pixel => (81, true),
            // Implicit derivatives: pixel shaders only.
            "image_sample_c" if self.s.pixel => (64, true),
            "image_sample_c_cl" if self.s.pixel => (64, true),
            "image_gather4" | "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_l" | "image_gather4_l_o" => (73, true),
            "image_load" | "image_load_mip" => (66, false),
            "image_get_resinfo" => (72, false),
            _ => return Err(name),
        };
        if op == 72 {
            // Width, height, depth or layers, levels (per dmask) of the level
            // in the first address: DXIL's dimensions; a channel DXIL leaves
            // out reads 1 (UAVs: one level).
            let h = self.handle(site, src, false, props)?;
            let mip = if uav {
                self.s.m.undef(self.s.t.i32)
            } else {
                addr_val(self, 0)?
            };
            let i32t = self.s.t.i32;
            let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
            let d = self
                .s
                .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
            let one = self.s.m.i32(1);
            let present = match kind {
                1 => [true, false, false, true],
                2 | 5 | 6 => [true, true, false, true],
                _ => [true, true, true, true],
            };
            let Operand::Vector { reg, .. } = *data else {
                return Err("an image result");
            };
            for (k, ch) in (0..4u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                let x = if ch == 3 && uav || !present[ch as usize] {
                    one
                } else {
                    self.s.m.extract(c, d, ch)
                };
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        if uav && op != 66 {
            return Err("sampling a UAV");
        }
        let h = self.handle(site, src, false, props)?;
        let sh = if sample {
            let ss = self
                .descriptors
                .get(&(site, true))
                .copied()
                .ok_or("an untracked sampler")?;
            let cmp = matches!(op, 64 | 65);
            if cmp && (*a16 || dmask.count_ones() != 1) {
                return Err("a comparison sample of 16-bit coordinates or several channels");
            }
            Some(self.handle(site, ss, true, (14 | if cmp { 0x8000 } else { 0 }, 0))?)
        } else {
            None
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        let channels: Vec<u32> = if op == 73 {
            vec![0, 1, 2, 3]
        } else {
            (0..4).filter(|ch| dmask >> ch & 1 != 0).collect()
        };
        // In compute shaders (never pixel shaders, where implicit-LOD quad
        // derivatives require helper lanes), branch around guarded explicit-LOD
        // texture fetches if not already inside a coalesced same-guard block.
        let cs_guard = if !self.s.pixel
            && self.s.threads.is_some()
            && self.s.mesh.is_none()
            && op != 81
        {
            guard.filter(|&g| !self.s.m.int_value(g).is_some_and(|v| v != 0))
        } else {
            None
        };
        let olds: Vec<V> = if cs_guard.is_some() {
            let out_regs = if *d16 {
                channels.len().div_ceil(2)
            } else {
                channels.len()
            };
            (0..out_regs)
                .map(|k| {
                    inst.read(Reg::V(reg + k as u8))
                        .and_then(|o| self.i32_of(o).ok())
                        .unwrap_or_else(|| self.s.m.i32(0))
                })
                .collect()
        } else {
            Vec::new()
        };
        let guarded_read = self.begin_guarded(cs_guard);
        let c = self.cur;
        let fu = self.s.m.undef(self.s.t.f32);
        let iu = self.s.m.undef(self.s.t.i32);
        let fetch_res: Result<Vec<V>, Why> = (|| {
            // A gather at a named level, done as four texel reads (below).
            let mut gathered: Option<[V; 4]> = None;
            let r = if sample {
                let sh = sh.expect("sampler handle");
                // Comparison: the reference value is the first address after
                // the bias, and the sampler is a comparison sampler.
                let cmp = matches!(op, 64 | 65);
                // Texel offsets (`_o`) come first: x in bits 0-5, y in 8-13,
                // signed (programmable offsets: gathers only).
                let offset_word = name.ends_with("_o");
                let first = usize::from(offset_word)
                    + usize::from(name.starts_with("image_sample_b"))
                    + usize::from(cmp);
                // Coordinates the size divides (not the array slice); explicit
                // gradients (x then y) come before the coordinates.
                let spatial = coords - usize::from(kind == 6 || kind == 7);
                // A cube's gradients are the two of its face coordinates.
                let grads = if kind == 5 { 2 } else { spatial };
                let deriv_regs = if op == 63 {
                    if *a16 {
                        grads.div_ceil(2)
                    } else {
                        grads
                    }
                } else {
                    0
                };
                let coord_base = first + 2 * deriv_regs;
                let mut cs = vec![fu; 4];
                // With a16, sampling coordinates, gradients, LOD and clamp are f16.
                let to_float = |l: &mut Self, x: V| {
                    if *a16 {
                        let f = l.s.t.f32;
                        l.s.op(l.cur, "legacyF16ToF32", Attr::ReadNone, f, 131, &[x])
                    } else {
                        l.as_float(x)
                    }
                };
                if kind == 5 && (*unorm || op == 81) {
                    return Err("a cube sample with texel coordinates or a level query");
                }
                for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                    let x = addr_packed(self, coord_base, k)?;
                    *slot = to_float(self, x);
                }
                if kind == 5 {
                    let dir = self.cube_direction(cs[0], cs[1], cs[2]);
                    cs[..3].copy_from_slice(&dir);
                }
                if *unorm {
                    // Texel coordinates: divided by the size of level 0.
                    let i32t = self.s.t.i32;
                    let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                    let z = self.s.m.i32(0);
                    let d = self
                        .s
                        .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                    for (k, slot) in cs.iter_mut().enumerate().take(spatial) {
                        let n = self.s.m.extract(c, d, k as u32);
                        let n = self.s.m.cast(c, Cast::UiToFp, n, self.s.t.f32);
                        *slot = self.s.m.bin(c, Bin::SDiv, *slot, n);
                    }
                }
                if op == 81 {
                    // The clamped then the unclamped level of detail.
                    let f32t = self.s.t.f32;
                    let mut lods = Vec::new();
                    for ch in (0..2u32).filter(|ch| dmask >> ch & 1 != 0) {
                        let clamped = self.s.m.bool(ch == 0);
                        let lod = self.s.op(
                            c,
                            "calculateLOD.f32",
                            Attr::ReadOnly,
                            f32t,
                            81,
                            &[h, sh, cs[0], cs[1], cs[2], clamped],
                        );
                        lods.push(self.as_int(lod));
                    }
                    return Ok(lods);
                }
                let offsets = if kind == 5 {
                    0
                } else {
                    (coords - usize::from(kind == 6 || kind == 7)).min(3)
                };
                let zero = self.s.m.i32(0);
                let mut os = vec![iu; 3];
                for o in os.iter_mut().take(offsets) {
                    *o = zero;
                }
                if offset_word && offsets > 0 {
                    let w = addr_val(self, 0)?;
                    for (k, at) in [(0, 26), (1, 18)].into_iter().take(offsets.min(2)) {
                        // Bits at..at+5 sign-extended: shift up, then down.
                        let left = self.s.m.i32(at);
                        let t = self.s.m.bin(c, Bin::Shl, w, left);
                        let k26 = self.s.m.i32(26);
                        os[k] = self.s.m.bin(c, Bin::AShr, t, k26);
                    }
                }
                let mut args = vec![h, sh];
                args.extend(&cs);
                let clamp = if has_cl {
                    let x = addr_packed(self, coord_base, coords)?;
                    to_float(self, x)
                } else {
                    fu
                };
                match op {
                    // Outside a pixel shader there are no screen derivatives:
                    // the validator refuses `sample` there ("features
                    // incompatible with the shader stage": 730 compute programs,
                    // among them the G-buffer resolves and the sky), and what a
                    // driver does with it is its own affair.
                    // shortcut: such a sample reads level 0 (a bias: that
                    // level). The console takes derivatives from neighbouring
                    // lanes there; compute them from the lanes if a resolve
                    // shows the wrong mip.
                    60 if !self.s.pixel => {
                        args.extend(&os);
                        args.push(self.s.m.f32(0));
                        self.s.op(
                            c,
                            "sampleLevel.f32",
                            Attr::ReadOnly,
                            self.s.t.res_ret,
                            62,
                            &args,
                        )
                    }
                    60 => {
                        if offset_word {
                            // DXIL wants immediate offsets in -8..=7 here; the
                            // console's are 6-bit and may be computed. A
                            // constant word in range becomes immediates
                            // (upstream PR #634); anything else keeps the
                            // offsets computed above (upstream refuses those).
                            let w = addr_val(self, 0)?;
                            if let Some(w) = self.s.m.int_value(w) {
                                let w = w as u32;
                                let field = |k: usize| {
                                    let x = (w >> (8 * k) & 0x3F) as i32;
                                    if x >= 32 { x - 64 } else { x }
                                };
                                let n = offsets.min(2);
                                if (0..n).all(|k| (-8..=7).contains(&field(k))) {
                                    for (k, o) in os.iter_mut().enumerate().take(n) {
                                        *o = self.s.m.i32(field(k) as u32);
                                    }
                                }
                            }
                        }
                        args.extend(&os);
                        args.push(clamp);
                        self.s
                            .op(c, "sample.f32", Attr::ReadOnly, self.s.t.res_ret, 60, &args)
                    }
                    61 => {
                        // With a16 the bias is an f16 in the low half of its
                        // word (the word is whole, the value is not).
                        let bias = addr_u32(self, usize::from(offset_word))?;
                        let bias = if *a16 {
                            let low = self.s.m.i32(0xFFFF);
                            let bias = self.s.m.bin(c, Bin::And, bias, low);
                            to_float(self, bias)
                        } else {
                            self.as_float(bias)
                        };
                        args.extend(&os);
                        if self.s.pixel {
                            args.extend([bias, clamp]);
                            self.s.op(
                                c,
                                "sampleBias.f32",
                                Attr::ReadOnly,
                                self.s.t.res_ret,
                                61,
                                &args,
                            )
                        } else {
                            // As above: the bias is the level.
                            args.push(bias);
                            self.s.op(
                                c,
                                "sampleLevel.f32",
                                Attr::ReadOnly,
                                self.s.t.res_ret,
                                62,
                                &args,
                            )
                        }
                    }
                    63 if kind == 5 => {
                        // A cube with explicit gradients: the host wants them
                        // as changes of the direction, the console gives the
                        // changes of the face coordinates (the face is one
                        // unit wide). The level they select is taken from the
                        // longer of the two, in texels, and sampled directly.
                        // shortcut: no anisotropic filtering for these samples
                        // (the longer axis alone decides the level).
                        let mut len = [fu; 2];
                        for (axis, slot) in len.iter_mut().enumerate() {
                            let mut sum = self.s.m.f32(0);
                            for k in 0..2 {
                                let x = addr_packed(self, first + axis * deriv_regs, k)?;
                                let x = to_float(self, x);
                                let sq = self.s.m.bin(c, Bin::Mul, x, x);
                                sum = self.s.m.bin(c, Bin::Add, sum, sq);
                            }
                            *slot = self.unary(24, sum); // square root
                        }
                        let longer = self.binary(35, len[0], len[1]); // maximum
                        let i32t = self.s.t.i32;
                        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                        let z = self.s.m.i32(0);
                        let d = self
                            .s
                            .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                        let width = self.s.m.extract(c, d, 0);
                        let width = self.s.m.cast(c, Cast::UiToFp, width, self.s.t.f32);
                        let texels = self.s.m.bin(c, Bin::Mul, longer, width);
                        // log2 = natural logarithm / ln 2; a length of 0 gives
                        // minus infinity, which the sampler clamps to level 0.
                        let ln = self.unary(23, texels);
                        let per_ln2 = self.s.m.f32(std::f32::consts::LOG2_E.to_bits());
                        let lod = self.s.m.bin(c, Bin::Mul, ln, per_ln2);
                        args.extend(&os);
                        args.push(lod);
                        self.s.op(
                            c,
                            "sampleLevel.f32",
                            Attr::ReadOnly,
                            self.s.t.res_ret,
                            62,
                            &args,
                        )
                    }
                    63 => {
                        let mut g = vec![fu; 6];
                        for k in 0..spatial {
                            let x = addr_packed(self, first, k)?;
                            g[k] = to_float(self, x);
                            let y = addr_packed(self, first + deriv_regs, k)?;
                            g[3 + k] = to_float(self, y);
                        }
                        args.extend(&os);
                        args.extend(g);
                        args.push(clamp);
                        self.s.op(
                            c,
                            "sampleGrad.f32",
                            Attr::ReadOnly,
                            self.s.t.res_ret,
                            63,
                            &args,
                        )
                    }
                    64 | 65 => {
                        let reference = addr_u32(self, first - 1)?;
                        let reference = self.as_float(reference);
                        args.extend(&os);
                        args.push(reference);
                        let name = if op == 64 {
                            args.push(clamp);
                            "sampleCmp.f32"
                        } else {
                            "sampleCmpLevelZero.f32"
                        };
                        self.s
                            .op(c, name, Attr::ReadOnly, self.s.t.res_ret, op, &args)
                    }
                    62 => {
                        let lod = if name == "image_sample_l" {
                            let x = addr_packed(self, coord_base, coords)?;
                            to_float(self, x)
                        } else {
                            self.s.m.f32(0)
                        };
                        args.extend(&os);
                        args.push(lod);
                        self.s.op(
                            c,
                            "sampleLevel.f32",
                            Attr::ReadOnly,
                            self.s.t.res_ret,
                            62,
                            &args,
                        )
                    }
                    _ => {
                        if name == "image_gather4" {
                            return Err("a gather with implicit level");
                        }
                        if dmask.count_ones() != 1 {
                            return Err("a gather of several channels");
                        }
                        if matches!(name, "image_gather4_l" | "image_gather4_l_o")
                            && coords == 2
                            && spatial == 2
                        {
                            // The host's gather has no level: it read level 0
                            // where the title names one (the depth pyramid its
                            // occlusion tests read: most of the world was
                            // culled against the wrong depths). The four texels
                            // are read at the level instead, in the gather's
                            // order: (u0,v1) (u1,v1) (u1,v0) (u0,v0).
                            // With an offset too (`image_gather4_l_o`): the
                            // offset is in texels of that level.
                            // The title's meshlet culling takes a 4x4 block of
                            // the pyramid as one gather and three offset ones
                            // ((2,0), (0,2), (2,2)); the three read level 0,
                            // two texels beside the first one's place, so a
                            // meshlet three or four texels wide was tested
                            // against a quarter of what it covers.
                            // shortcut: the level is rounded to a whole one and
                            // coordinates past the edge are clamped, whatever
                            // the sampler says.
                            let lod = addr_packed(self, coord_base, coords)?;
                            let lod = to_float(self, lod);
                            let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
                            let zero = self.s.m.f32(0);
                            let lod = self.binary(35, lod, zero); // maximum
                            let lod = self.unary(26, lod); // round to nearest
                            let mip = self.s.m.cast(c, Cast::FpToUi, lod, i32t);
                            let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                            let d = self
                                .s
                                .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
                            let half = self.s.m.f32(0.5f32.to_bits());
                            let one = self.s.m.f32(1.0f32.to_bits());
                            let (mut lo, mut hi) = ([iu; 2], [iu; 2]);
                            for k in 0..2 {
                                let n = self.s.m.extract(c, d, k as u32);
                                let n = self.s.m.cast(c, Cast::UiToFp, n, f32t);
                                let last = self.s.m.bin(c, Bin::Sub, n, one);
                                let t = self.s.m.bin(c, Bin::Mul, cs[k], n);
                                let t = self.s.m.bin(c, Bin::Sub, t, half);
                                let first = self.unary(27, t); // round down
                                // The offset word's field (0 without one).
                                let by = self.s.m.cast(c, Cast::SiToFp, os[k], f32t);
                                let first = self.s.m.bin(c, Bin::Add, first, by);
                                let next = self.s.m.bin(c, Bin::Add, first, one);
                                for (slot, x) in [(&mut lo[k], first), (&mut hi[k], next)] {
                                    let x = self.binary(35, x, zero); // maximum
                                    let x = self.binary(36, x, last); // minimum
                                    *slot = self.s.m.cast(c, Cast::FpToSi, x, i32t);
                                }
                            }
                            let ch = dmask.trailing_zeros();
                            let mut g = [fu; 4];
                            let mut read = None;
                            let texels =
                                [(lo[0], hi[1]), (hi[0], hi[1]), (hi[0], lo[1]), (lo[0], lo[1])];
                            for (slot, (x, y)) in g.iter_mut().zip(texels) {
                                let r = self.s.op(
                                    c,
                                    "textureLoad.f32",
                                    Attr::ReadOnly,
                                    self.s.t.res_ret,
                                    66,
                                    &[h, mip, x, y, iu, iu, iu, iu],
                                );
                                *slot = self.s.m.extract(c, r, ch);
                                read = Some(r);
                            }
                            gathered = Some(g);
                            read.expect("four reads")
                        } else {
                            args.extend(&os[..2]);
                            args.push(self.s.m.i32(dmask.trailing_zeros()));
                            self.s.op(
                                c,
                                "textureGather.f32",
                                Attr::ReadOnly,
                                self.s.t.res_ret,
                                73,
                                &args,
                            )
                        }
                    }
                }
            } else {
                let mut cs = vec![iu; 3];
                for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                    *slot = addr_val(self, k)?;
                }
                let mip = if name == "image_load_mip" {
                    addr_val(self, coords)?
                } else if uav {
                    // Our declarations have four channels.
                    self.s.flags |= flags::TYPED_UAV_LOADS;
                    iu
                } else {
                    self.s.m.i32(0)
                };
                let mut args = vec![h, mip];
                args.extend(&cs);
                args.extend([iu, iu, iu]);
                self.s.op(
                    c,
                    "textureLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    66,
                    &args,
                )
            };
            let mut xs = Vec::new();
            for &ch in &channels {
                let x = match gathered {
                    Some(g) => g[ch as usize],
                    None => self.s.m.extract(c, r, ch),
                };
                xs.push(if *d16 {
                    // shortcut: d16 results are taken as floats (rounded to
                    // nearest even); integer formats would keep 16 bits.
                    let i32t = self.s.t.i32;
                    self.s
                        .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[x])
                } else {
                    self.as_int(x)
                });
            }
            if *d16 {
                // Two channels per VGPR, low half first (an odd last high half 0).
                let k16 = self.s.m.i32(16);
                xs = xs
                    .chunks(2)
                    .map(|p| match *p {
                        [lo, hi] => {
                            let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                            self.s.m.bin(c, Bin::Or, lo, hi)
                        }
                        _ => p[0],
                    })
                    .collect();
            }
            Ok(xs)
        })();
        match fetch_res {
            Ok(xs) if guarded_read.is_some() => {
                let pairs: Vec<(V, V)> = xs.into_iter().zip(olds).collect();
                let merged = self.end_guarded(guarded_read, &pairs);
                for (k, x) in merged.into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + k as u8), x, None);
                }
                Ok(())
            }
            Ok(xs) => {
                for (k, x) in xs.into_iter().enumerate() {
                    self.write(inst, Reg::V(reg + k as u8), x, guard);
                }
                Ok(())
            }
            Err(e) => {
                self.end_guarded(guarded_read, &[]);
                Err(e)
            }
        }
    }

    /// The direction a cube sample's face coordinates stand for: the
    /// console takes s and t in [1, 2] (`v_cubesc`/`v_cubetc` over
    /// `|v_cubema|`, plus 1.5) and the face id (`v_cubeid`), which the
    /// host's cube sampling turns back into the same texel.
    // shortcut: the view is taken as a cube, not a cube array (whose face
    // operand adds 8 × the slice).
    fn cube_direction(&mut self, s: V, t: V, face: V) -> [V; 3] {
        let c = self.cur;
        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
        let (two, three) = (k(self, 2.0), k(self, 3.0));
        let u = self.s.m.bin(c, Bin::Mul, s, two);
        let u = self.s.m.bin(c, Bin::Sub, u, three);
        let v = self.s.m.bin(c, Bin::Mul, t, two);
        let v = self.s.m.bin(c, Bin::Sub, v, three);
        let z = self.s.m.f32(0x8000_0000);
        let (nu, nv) = (
            self.s.m.bin(c, Bin::Sub, z, u),
            self.s.m.bin(c, Bin::Sub, z, v),
        );
        let (one, mone) = (k(self, 1.0), k(self, -1.0));
        let f = self.s.m.cast(c, Cast::FpToUi, face, self.s.t.i32);
        // Per face +x, -x, +y, -y, +z, -z.
        let table = [
            [one, mone, u, u, u, nu],
            [nv, nv, one, mone, nv, nv],
            [nu, u, v, nv, one, mone],
        ];
        table.map(|row| {
            let mut r = row[0];
            for (n, &x) in row.iter().enumerate().skip(1) {
                let kn = self.s.m.i32(n as u32);
                let is = self.s.m.cmp(c, pred::EQ, f, kn);
                r = self.s.m.select(c, is, x, r);
            }
            r
        })
    }

    fn buffer(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Buffer {
            data,
            addr,
            soffset,
            offset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            cache,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
            // The host has no console buffer cache to invalidate.
            return Ok(());
        }
        if *lds || *tfe {
            return Err("a buffer access to LDS or with tfe");
        }
        if format.is_some() && !name.starts_with("tbuffer_load_format_") {
            return Err(name);
        }
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let store = name.starts_with("buffer_store_");
        // DXIL atomic operations: add, and, or, xor, signed and unsigned
        // min and max, exchange; compare-exchange apart.
        let atomic = match name.strip_prefix("buffer_atomic_") {
            None => None,
            Some("add") => Some(0),
            Some("and") => Some(1),
            Some("or") => Some(2),
            Some("xor") => Some(3),
            Some("smin") => Some(4),
            Some("smax") => Some(5),
            Some("umin") => Some(6),
            Some("umax") => Some(7),
            Some("swap") => Some(8),
            Some("cmpswap") => Some(u32::MAX),
            Some(_) => return Err(name),
        };
        // Byte and 16-bit accesses: bits, and whether a load sign-extends.
        let narrow = match name {
            "buffer_load_ubyte" | "buffer_store_byte" => Some((8, false)),
            "buffer_load_sbyte" => Some((8, true)),
            "buffer_load_ushort" | "buffer_store_short" => Some((16, false)),
            "buffer_load_sshort" => Some((16, true)),
            _ => None,
        };
        // d16: two 16-bit channels per VGPR, low half first.
        let d16 = name.starts_with("buffer_") && name.contains("_format_d16_");
        let plain = name.replace("_format_d16_", "_format_");
        let (typed, count) = match plain
            .strip_prefix("buffer_load_")
            .or(plain.strip_prefix("buffer_store_"))
            .or(plain.strip_prefix("tbuffer_load_"))
        {
            _ if atomic.is_some() || narrow.is_some() => (false, 1),
            Some("dword") => (false, 1),
            Some("dwordx2") => (false, 2),
            Some("dwordx3") => (false, 3),
            Some("dwordx4") => (false, 4),
            Some("format_x") => (true, 1),
            Some("format_xy") => (true, 2),
            Some("format_xyz") => (true, 3),
            Some("format_xyzw") => (true, 4),
            _ => return Err(name),
        };
        let Operand::Vector { reg: areg, .. } = *addr else {
            return Err("a buffer address");
        };
        let vaddr = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + k)).ok_or("a buffer address")?;
            l.i32_of(v)
        };
        let index = if *idxen { Some(vaddr(self, 0)?) } else { None };
        let mut off = self.s.m.i32(u32::from(*offset));
        if *offen {
            let o = vaddr(self, u8::from(*idxen))?;
            off = self.s.m.bin(c, Bin::Add, off, o);
        }
        if !matches!(
            soffset,
            Operand::Scalar { code: NULL, .. } | Operand::Const(128)
        ) {
            let so = self.operand(inst, soffset)?;
            off = self.s.m.bin(c, Bin::Add, off, so);
        }
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked buffer")?;
        let used = self.used_kind(src);
        let (base, extra) = self.built_offset(src)?;
        if base != 0 {
            let b = self.s.m.i32(base);
            off = self.s.m.bin(c, Bin::Add, off, b);
        }
        if let Some(x) = extra {
            off = self.s.m.bin(c, Bin::Add, off, x);
        }
        // A buffer the program picks from the view heap by an index it
        // computes: no used-resource entry gives its stride, the host's
        // table by heap slot does; the access becomes a raw one at the
        // element's byte. (Also tells the host this shader reads such
        // buffers.)
        let mut index = index;
        if let Some(word) = self.slot_word(src, false)?
            && let Some(element) = index
            && !typed
            && used.is_none()
        {
            let bits = self.s.m.i32(super::shader::VIEW_STRIDE_BITS);
            let stride = self.s.m.bin(c, Bin::And, word, bits);
            let eff_stride = if super::stride_cbv() {
                let zero = self.s.m.i32(0);
                let cbv_tag = self.s.m.i32(super::STRIDE_CBV);
                let is_cbv = self.s.m.cmp(c, pred::EQ, word, cbv_tag);
                self.s.m.select(c, is_cbv, zero, stride)
            } else {
                stride
            };
            let at = self.s.m.bin(c, Bin::Mul, element, eff_stride);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        // A structured buffer by its used-resource entry's stride: raw
        // bytes too. The host makes its buffer views raw (a raw read
        // through a structured view gives zeros on NVIDIA), and one kind
        // of view can then serve every shader that reads the buffer.
        if let (Some(element), Some(u)) = (index, used)
            && !typed
            && u.kind != ResourceType::Cbv
            && u.stride >= 4
            && u.stride.is_multiple_of(4)
        {
            let k = self.s.m.i32(u.stride);
            let at = self.s.m.bin(c, Bin::Mul, element, k);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        if used.is_some_and(|u| u.kind == ResourceType::Cbv) && !typed {
            // A constant buffer read per lane (a dynamically indexed array).
            // shortcut: the console's CBV descriptor is taken to have a 16-byte
            // stride, as the vector loads of whole rows suggest.
            let h = self.handle(site, src, false, (13, 0x1_0000))?;
            let byte = match index {
                Some(i) => {
                    let sixteen = self.s.m.i32(16);
                    let rows = self.s.m.bin(c, Bin::Mul, i, sixteen);
                    self.s.m.bin(c, Bin::Add, rows, off)
                }
                None => off,
            };
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            for k in 0..count {
                let four = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, byte, four);
                let x = self.cbuffer_dword(h, a);
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        let uav = store || atomic.is_some() || self.is_uav(src);
        let u = uav_bits(uav, cache.glc);
        let iu = self.s.m.undef(self.s.t.i32);
        if let Some((bits, signed)) = narrow {
            // Below a dword: raw buffers are read and written in dwords on
            // 4 bytes, so the dword that holds the value is read and
            // shifted, or changed with two atomic operations that touch
            // only the value's own bits (other lanes may write the rest of
            // the dword at the same time). A 16-bit value at a dword's
            // last byte continues in the next dword.
            let byte = match index {
                None => off,
                Some(index) if used.is_some_and(|u| u.stride == 1) => {
                    self.s.m.bin(c, Bin::Add, index, off)
                }
                Some(_) => return Err("a byte or 16-bit buffer access by index"),
            };
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let k3 = self.s.m.i32(3);
            let within = self.s.m.bin(c, Bin::And, byte, k3);
            let aligned = self.s.m.bin(c, Bin::Sub, byte, within);
            let shift = self.s.m.bin(c, Bin::Shl, within, k3);
            let four = self.s.m.i32(4);
            let next = self.s.m.bin(c, Bin::Add, aligned, four);
            let ones = self.s.m.i32(if bits == 8 { 0xff } else { 0xffff });
            let zero = self.s.m.i32(0);
            let k8 = self.s.m.i32(8);
            let straddles = self.s.m.cmp(c, pred::EQ, within, k3);
            if !store {
                let mask = self.s.m.i8(1);
                let align = self.s.m.i32(4);
                let dword = |l: &mut Self, at: V| {
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, at, iu, mask, align],
                    );
                    let f = l.s.m.extract(c, r, 0);
                    l.as_int(f)
                };
                let low = dword(self, aligned);
                let mut x = self.s.m.bin(c, Bin::LShr, low, shift);
                if bits == 16 {
                    let high = dword(self, next);
                    let high = self.s.m.bin(c, Bin::Shl, high, k8);
                    let high = self.s.m.select(c, straddles, high, zero);
                    x = self.s.m.bin(c, Bin::Or, x, high);
                }
                x = self.s.m.bin(c, Bin::And, x, ones);
                if signed {
                    let up = self.s.m.i32(32 - bits);
                    x = self.s.m.bin(c, Bin::Shl, x, up);
                    x = self.s.m.bin(c, Bin::AShr, x, up);
                }
                let Some(Operand::Vector { reg, .. }) = *data else {
                    return Err("a buffer result");
                };
                self.write(inst, Reg::V(reg), x, guard);
                return Ok(());
            }
            let d = data.as_ref().ok_or("buffer store data")?;
            let v = self.vgprs(inst, d, 1)?[0];
            let v = self.s.m.bin(c, Bin::And, v, ones);
            let all = self.s.m.i32(u32::MAX);
            let clear = self.s.m.bin(c, Bin::Shl, ones, shift);
            let keep = self.s.m.bin(c, Bin::Xor, clear, all);
            let set = self.s.m.bin(c, Bin::Shl, v, shift);
            let keep_next = self.s.m.i32(0xffff_ff00);
            let set_next = self.s.m.bin(c, Bin::LShr, v, k8);
            let (and, or) = (self.s.m.i32(1), self.s.m.i32(2));
            let i32t = self.s.t.i32;
            let at = self.begin_guarded(guard);
            for (op, x) in [(and, keep), (or, set)] {
                let args = [h, op, aligned, iu, iu, x];
                self.s
                    .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
            }
            if bits == 16 {
                let second = self.begin_guarded(Some(straddles));
                for (op, x) in [(and, keep_next), (or, set_next)] {
                    let args = [h, op, next, iu, iu, x];
                    self.s
                        .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
                }
                self.end_guarded(second, &[]);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(op) = atomic {
            let d = data.as_ref().ok_or("buffer atomic data")?;
            let vals = self.vgprs(inst, d, if op == u32::MAX { 2 } else { 1 })?;
            let (h, coords) = match index {
                // A raw buffer (stride 1) read by index: the index is the byte.
                Some(index) if used.is_some_and(|u| u.stride == 1) => {
                    let byte = self.s.m.bin(c, Bin::Add, index, off);
                    (self.handle(site, src, false, (11 | u, 0))?, [byte, iu, iu])
                }
                Some(index) => {
                    let stride = used.map_or(0, |u| u.stride);
                    if stride < 4 || !stride.is_multiple_of(4) {
                        return Err("a structured buffer of unknown stride");
                    }
                    let h = self.handle(site, src, false, (12 | u, stride))?;
                    (h, [index, off, iu])
                }
                None => (self.handle(site, src, false, (11 | u, 0))?, [off, iu, iu]),
            };
            let Operand::Vector { reg, .. } = *d else {
                return Err("buffer atomic data");
            };
            let returns = cache.glc;
            let old = match inst.read(Reg::V(reg)) {
                Some(v) if returns => self.i32_of(v)?,
                _ => self.s.m.i32(0),
            };
            let at = self.begin_guarded(guard);
            let i32t = self.s.t.i32;
            let r = if op == u32::MAX {
                // cmpswap: data is (new, compare).
                let mut args = vec![h];
                args.extend(coords);
                args.extend([vals[1], vals[0]]);
                self.s.op(
                    self.cur,
                    "atomicCompareExchange.i32",
                    Attr::NoUnwind,
                    i32t,
                    79,
                    &args,
                )
            } else {
                let mut args = vec![h, self.s.m.i32(op)];
                args.extend(coords);
                args.push(vals[0]);
                self.s
                    .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args)
            };
            let r = self.end_guarded(at, &[(r, old)])[0];
            if returns {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        if store {
            let regs = if d16 { count.div_ceil(2) } else { count };
            let mut vals =
                self.vgprs(inst, data.as_ref().ok_or("buffer store data")?, regs as u8)?;
            if d16 {
                // d16 data is taken as f16, widened for the 32-bit float
                // store; through a view of an integer format it is a 16-bit
                // integer, zero- or sign-extended. Apply `nan_guard` to the
                // float path BEFORE selecting integer bits so negative SINT
                // bit patterns (e.g. `-1 = 0xFFFF_FFFF`) are not treated as
                // float NaNs and zeroed.
                let integer = if typed { self.integer_view(src)? } else { None };
                let mut wide = Vec::new();
                for k in 0..count {
                    let mut x = vals[(k / 2) as usize];
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    let f32t = self.s.t.f32;
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                    let f = if typed { self.nan_guard(f, false) } else { f };
                    let mut w = self.as_int(f);
                    if let Some((int, signed)) = integer {
                        let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
                        let zero_ext = self.s.m.bin(c, Bin::And, x, low);
                        let up = self.s.m.bin(c, Bin::Shl, x, k16);
                        let sign_ext = self.s.m.bin(c, Bin::AShr, up, k16);
                        let n = self.s.m.select(c, signed, sign_ext, zero_ext);
                        w = self.s.m.select(c, int, n, w);
                    }
                    wide.push(w);
                }
                vals = wide;
            }
            let mut args = Vec::new();
            let (op, name) = if typed {
                // shortcut: typed stores are taken to write all four channels
                // of a float format.
                if count != 4 || *offen || *offset != 0 {
                    return Err("a typed buffer store of some channels or at an offset");
                }
                args.push(self.handle(site, src, false, (10 | u, 0x409))?);
                args.extend([index.unwrap_or(self.s.m.i32(0)), iu]);
                for x in vals {
                    let f = self.as_float(x);
                    args.push(if d16 { f } else { self.nan_guard(f, false) });
                }
                (69, "bufferStore.f32")
            } else {
                match index {
                    // A raw buffer (stride 1) written by index: the index is the byte.
                    Some(index) if used.is_some_and(|u| u.stride == 1) => {
                        let byte = self.s.m.bin(c, Bin::Add, index, off);
                        args.push(self.handle(site, src, false, (11 | u, 0))?);
                        args.extend([byte, iu]);
                    }
                    Some(index) => {
                        let stride = used.map_or(0, |u| u.stride);
                        if stride < 4 || !stride.is_multiple_of(4) {
                            return Err("a structured buffer of unknown stride");
                        }
                        args.push(self.handle(site, src, false, (12 | u, stride))?);
                        args.extend([index, off]);
                    }
                    None => {
                        args.push(self.handle(site, src, false, (11 | u, 0))?);
                        args.extend([off, iu]);
                    }
                }
                args.extend(&vals);
                args.resize(3 + 4, iu);
                (140, "rawBufferStore.i32")
            };
            args.push(self.s.m.i8(if typed { 0xF } else { (1u8 << count) - 1 }));
            if !typed {
                args.push(self.s.m.i32(4));
            }
            let at = self.begin_guarded(guard);
            let void = self.s.t.void;
            self.s.op(self.cur, name, Attr::NoUnwind, void, op, &args);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(f) = *format {
            if index.is_some() {
                return Err("a typed-format load by index");
            }
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            let mut xs = self.format_load(h, off, f, count)?;
            if d16 {
                xs = self.d16_channels(f, xs)?;
            }
            for (k, x) in xs.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        let r = if typed {
            if *offen || matches!(off, V::Inst(_)) || *offset != 0 {
                return Err("a typed buffer load at an offset");
            }
            if uav {
                self.s.flags |= flags::TYPED_UAV_LOADS;
            }
            let h = self.handle(site, src, false, (10 | u, 0x409))?;
            let index = index.unwrap_or(self.s.m.i32(0));
            self.s.op(
                c,
                "bufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                68,
                &[h, index, iu],
            )
        } else {
            let mask = self.s.m.i8((1u8 << count) - 1);
            let align = self.s.m.i32(4);
            match index {
                // A raw buffer (stride 1) read by index: the index is the byte.
                Some(index) if used.is_some_and(|u| u.stride == 1) => {
                    let byte = self.s.m.bin(c, Bin::Add, index, off);
                    let h = self.handle(site, src, false, (11 | u, 0))?;
                    self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, byte, iu, mask, align],
                    )
                }
                Some(index) => {
                    let stride = used.map_or(0, |u| u.stride);
                    if stride < 4 || !stride.is_multiple_of(4) {
                        return Err("a structured buffer of unknown stride");
                    }
                    let h = self.handle(site, src, false, (12 | u, stride))?;
                    self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, index, off, mask, align],
                    )
                }
                None => {
                    let h = self.handle(site, src, false, (11 | u, 0))?;
                    self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, off, iu, mask, align],
                    )
                }
            }
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("a buffer result");
        };
        if d16 {
            // Two f16 channels per VGPR (an odd last high half 0); the low
            // 16 bits of an integer view's (see the stores above).
            let integer = if typed { self.integer_view(src)? } else { None };
            let k16 = self.s.m.i32(16);
            let i32t = self.s.t.i32;
            for k in 0..count.div_ceil(2) {
                let mut x = None;
                for ch in (2 * k..(2 * k + 2).min(count)).rev() {
                    let f = self.s.m.extract(c, r, ch);
                    let mut h = self
                        .s
                        .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f]);
                    if let Some((int, _)) = integer {
                        let bits = self.as_int(f);
                        let low = self.s.m.i32(0xFFFF);
                        let low = self.s.m.bin(c, Bin::And, bits, low);
                        h = self.s.m.select(c, int, low, h);
                    }
                    x = Some(match x {
                        Some(hi) => {
                            let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                            self.s.m.bin(c, Bin::Or, h, hi)
                        }
                        None => h,
                    });
                }
                self.write(inst, Reg::V(reg + k as u8), x.expect("a channel"), guard);
            }
            return Ok(());
        }
        for k in 0..count {
            let x = self.s.m.extract(c, r, k);
            let x = self.as_int(x);
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    fn export(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let e = *self
            .exports
            .get(&(b, i))
            .ok_or("an export I/O raising did not see")?;
        if e.compressed {
            return Err("a compressed export");
        }
        let guard = self.guard(b, i)?;
        let mesh = self.s.mesh.is_some();
        let c = self.cur;
        if let Some(g) = guard
            && !mesh
        {
            if !(e.done && self.s.pixel) {
                return Err("a conditional export");
            }
            let t = self.s.m.bool(true);
            let kill = self.s.m.bin(c, Bin::Xor, g, t);
            self.s
                .op(c, "discard", Attr::NoUnwind, self.s.t.void, 82, &[kill]);
        }
        if mesh && e.target == Target::Primitive {
            return self.emit_indices(e, guard);
        }
        let param_row = |usage: Usage, row: u8| match usage {
            // The 2020 compiler leaves a mesh program's first entry zeroed
            // (usage "position"): its row is the one no other entry names.
            Usage::Other(0) if mesh => self.unnamed_row(),
            _ => Some(row),
        };
        // (output element, channel) per exported channel; per-primitive
        // outputs are elements of `prims`.
        let mut stores = Vec::new();
        let primitive = matches!(e.target, Target::PrimitiveParam { .. });
        let outputs = if primitive {
            &self.s.prims
        } else {
            &self.s.outputs
        };
        let by_kind = |kind: u8| outputs.iter().position(|o| o.kind == kind);
        // 16-bit vertex outputs: the halves each dword carries, as (output
        // element, channel, high half) per channel.
        let halves = match e.target {
            Target::Param { usage, row } => {
                param_row(usage, row).and_then(|r| self.half_outputs.get(&r).map(|&h| (r, h)))
            }
            _ => None,
        };
        if let Some((row, (pack2, _))) = halves {
            let packs: Vec<(u8, Option<u8>)> = self
                .half_outputs
                .iter()
                .filter(|(_, h)| h.0)
                .map(|(&r, h)| (r, h.1))
                .collect();
            for ch in 0..4u8 {
                let Some(value) = e.values[usize::from(ch)] else {
                    continue;
                };
                for high in [false, true] {
                    let h = 2 * ch + u8::from(high);
                    let src = if pack2 {
                        packed_half(outputs, &packs, row, h)
                    } else {
                        (!high).then_some((row, ch))
                    };
                    let found = src.and_then(|(r, c)| {
                        outputs.iter().position(|o| {
                            o.row == Some(u32::from(r)) && c >= o.col && c < o.col + o.cols
                        })
                    });
                    if let Some(id) = found {
                        let col = src.expect("found").1 - outputs[id].col;
                        stores.push((id, col, value, Some(high)));
                    }
                }
            }
        }
        for ch in 0..4u8 {
            let Some(value) = e.values[usize::from(ch)] else {
                continue;
            };
            if halves.is_some() {
                break;
            }
            let found = match e.target {
                Target::Color(n) => outputs
                    .iter()
                    .position(|o| o.kind == 16 && o.row == Some(u32::from(n)))
                    .map(|id| (id, ch)),
                Target::Position(0) => by_kind(3).map(|id| (id, ch)),
                Target::Depth => match ch {
                    0 => by_kind(17)
                        .or(by_kind(18))
                        .or(by_kind(19))
                        .map(|id| (id, 0)),
                    1 => by_kind(20).map(|id| (id, 0)),
                    2 => by_kind(14).map(|id| (id, 0)),
                    _ => None,
                },
                Target::Param { usage, row } | Target::PrimitiveParam { usage, row } => {
                    let row = param_row(usage, row);
                    outputs
                        .iter()
                        .position(|o| {
                            row.is_some_and(|r| o.row == Some(u32::from(r)))
                                && ch >= o.col
                                && ch < o.col + o.cols
                        })
                        .map(|id| (id, ch - outputs[id].col))
                }
                Target::Null | Target::Unread => None,
                Target::Position(n @ 1..=2) => {
                    // shortcut: without the misc vector (point size, render
                    // target or viewport index) pos1 and pos2 carry the clip
                    // then cull distances, in semantic order.
                    if outputs.iter().any(|o| matches!(o.kind, 4 | 5)) {
                        return Err("render-target or viewport index exports");
                    }
                    let mut dists: Vec<usize> = (0..outputs.len())
                        .filter(|&i| matches!(outputs[i].kind, 6 | 7))
                        .collect();
                    dists.sort_by_key(|&i| (outputs[i].kind, outputs[i].index));
                    let flat: Vec<(usize, u8)> = dists
                        .iter()
                        .flat_map(|&i| (0..outputs[i].cols).map(move |c| (i, c)))
                        .collect();
                    // Channels past the distances the signature declares are
                    // ones the clipper does not enable (`PA_CL_VS_OUT_CNTL`).
                    let k = usize::from(n - 1) * 4 + usize::from(ch);
                    flat.get(k).copied()
                }
                Target::Position(_) => return Err("clip, cull or point-size exports"),
                Target::Primitive => return Err("a primitive export"),
            };
            if let Some((id, col)) = found {
                stores.push((id, col, value, None));
            }
        }
        fn elements<'l>(l: &'l mut Lower, primitive: bool) -> &'l mut Vec<SigElement> {
            if primitive {
                &mut l.s.prims
            } else {
                &mut l.s.outputs
            }
        }
        if stores
            .iter()
            .any(|s| s.3.is_none() && elements(self, primitive)[s.0].half)
        {
            return Err("a 16-bit output the stage data does not mark");
        }
        // A mesh lane writes its own vertex or primitive, where it exports.
        let at = if mesh {
            let flat = self.mesh_thread();
            let limit = if let Some(m) = self.s.mesh {
                if primitive {
                    m.max_primitives
                } else {
                    m.max_vertices
                }
            } else {
                0
            };
            let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
            let mesh_guard = if limit > 0 && threads > limit {
                let lim = self.s.m.i32(limit);
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, lim);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                guard
            };
            self.begin_guarded(mesh_guard)
        } else {
            None
        };
        let (name, opcode) = match (mesh, primitive) {
            (false, _) => ("storeOutput", 5),
            (true, false) => ("storeVertexOutput", 171),
            (true, true) => ("storePrimitiveOutput", 172),
        };
        for (id, col, value, half) in stores {
            let mut x = self.i32_of(value)?;
            if let Some(high) = half {
                // An f16 half, declared a 32-bit float on the host.
                let c = self.cur;
                if high {
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let f32t = self.s.t.f32;
                let f = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                x = self.as_int(f);
            }
            let pixel = self.s.pixel;
            let el = &mut elements(self, primitive)[id];
            el.usage |= 1 << col;
            let (kind, comp) = (el.kind, el.comp);
            let target = !mesh && pixel && kind == 16 && comp == 9;
            let (suffix, x) = match comp {
                9 if half.is_some() => (".f32", self.as_float(x)),
                9 => {
                    let f = match self.floats.get(&value) {
                        Some(&f) => f,
                        None => self.as_float(x),
                    };
                    (".f32", f)
                }
                _ => (".i32", x),
            };
            let x = if target { self.nan_guard(x, true) } else { x };
            let mut args = vec![
                self.s.m.i32(id as u32),
                self.s.m.i32(0),
                self.s.m.i8(col),
                x,
            ];
            if mesh {
                args.push(self.mesh_thread());
            }
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                &format!("{name}{suffix}"),
                Attr::NoUnwind,
                void,
                opcode,
                &args,
            );
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// Mesh: `exp prim` as the lane's primitive. Bit 31 culls it (all
    /// indices 0: no area).
    fn emit_indices(&mut self, e: &Export, guard: Option<V>) -> Result<(), Why> {
        let v = e.values[0].ok_or("a primitive export without its indices")?;
        let x = self.i32_of(v)?;
        let flat = self.mesh_thread();
        let guard = if let Some(mesh) = self.s.mesh {
            let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
            if threads > mesh.max_primitives {
                let p = self.s.m.i32(mesh.max_primitives);
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, p);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                guard
            }
        } else {
            guard
        };
        let at = self.begin_guarded(guard);
        let c = self.cur;
        let z = self.s.m.i32(0);
        let mut culled = self.s.m.cmp(c, pred::SLT, x, z);
        // A primitive that names a vertex past the declared count, or one
        // no lane writes (lane n writes vertex n alone), is culled too: the
        // host would read a vertex nothing set, at any position.
        let written = self.s.mesh.map(|m| {
            m.max_vertices
                .min(self.s.threads.map_or(u32::MAX, |t| t[0]))
        });
        let mut indices = [z; 3];
        for (k, slot) in indices.iter_mut().enumerate() {
            let (shift, mask) = (self.s.m.i32(10 * k as u32), self.s.m.i32(0x3FF));
            let i = self.s.m.bin(c, Bin::LShr, x, shift);
            let i = self.s.m.bin(c, Bin::And, i, mask);
            if let Some(n) = written {
                let n = self.s.m.i32(n);
                let past = self.s.m.cmp(c, pred::IUGE, i, n);
                culled = self.s.m.bin(c, Bin::Or, culled, past);
            }
            *slot = i;
        }
        let mut args = vec![flat];
        for i in indices {
            args.push(self.s.m.select(c, culled, z, i));
        }
        let void = self.s.t.void;
        self.s
            .op(c, "emitIndices", Attr::NoUnwind, void, 169, &args);
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// The per-vertex arbitrary row no mesh output entry names but one
    /// (the 2020 compiler's zeroed entry).
    fn unnamed_row(&self) -> Option<u8> {
        let StageIo::Ms(ms) = &self.x.native.io else {
            return None;
        };
        let named = |r: u32| {
            ms.outputs
                .iter()
                .any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r)
        };
        let free: std::collections::BTreeSet<u32> = self
            .s
            .outputs
            .iter()
            .filter(|o| o.kind == 0)
            .filter_map(|o| o.row)
            .filter(|&r| !named(r))
            .collect();
        match free.into_iter().collect::<Vec<_>>()[..] {
            [r] => u8::try_from(r).ok(),
            _ => None,
        }
    }

    fn exit(&mut self, b: usize) -> Result<(), Stop> {
        let offset = self.x.p.blocks[b]
            .insts
            .last()
            .map_or(self.x.p.blocks[b].offset, |i| i.machine.offset);
        let term = match self.x.st.exits[b] {
            LaneExit::Jump(t) if self.counters.contains_key(&t) && self.rpo[t] <= self.rpo[b] => {
                if let Some((header, next)) = self.deferred_backedge.remove(&b) {
                    debug_assert_eq!(header, t);
                    self.counters
                        .get_mut(&t)
                        .expect("header")
                        .1
                        .push((next, self.cur));
                    Term::Br(self.block[t].expect("reachable"))
                } else {
                    let ok = self.count_iteration(t, pred::IULT);
                    let abort = self.abort_block();
                    // How many back edges leave through `ret` at the cap (a
                    // post-loop barrier then waits on lanes that are gone).
                    super::note_loop_abort();
                    Term::CondBr(ok, self.block[t].expect("reachable"), abort)
                }
            }
            LaneExit::Jump(t) => {
                self.enter_loop(b, t, self.cur);
                Term::Br(self.block[t].expect("reachable"))
            }
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                // A negated condition branches the other way round.
                let (cond, taken, not_taken) = match self.x.st.bools.node(when) {
                    _ if self.x.st.wide.contains(&b) => {
                        let c = self.wave_wide(b, when).map_err(|w| unsupported(offset, w))?;
                        (c, taken, not_taken)
                    }
                    Some((atom, Bool::TRUE, Bool::FALSE)) => {
                        let a = self
                            .atom(atom, self.cur)
                            .map_err(|w| unsupported(offset, w))?;
                        (a, not_taken, taken)
                    }
                    _ => {
                        let c = self
                            .boolean(when, self.cur)
                            .map_err(|w| unsupported(offset, w))?;
                        (c, taken, not_taken)
                    }
                };
                // A back edge is taken only below the iteration limit.
                let back =
                    |l: &Self, to: usize| l.counters.contains_key(&to) && l.rpo[to] <= l.rpo[b];
                // (No `xor` of a compare: a loop exit testing one hung the
                // AMD driver.)
                let cond = if back(self, taken) {
                    let ok = self.count_iteration(taken, pred::IULT);
                    self.s.m.bin(self.cur, Bin::And, cond, ok)
                } else if back(self, not_taken) {
                    let stop = self.count_iteration(not_taken, pred::IUGE);
                    self.s.m.bin(self.cur, Bin::Or, cond, stop)
                } else if taken != not_taken {
                    // Single-predecessor `Branch -> Jump(header)` latches (the
                    // standard RDNA2 do-while latch idiom): check the iteration
                    // cap here so capped lanes take the normal loop exit edge
                    // instead of `abort_block` (`ret void`), which otherwise
                    // deadlocks any post-loop `dx.op.barrier`.
                    if let Some((latch, header)) = self.latch_back_header(b, taken) {
                        let (next, ok) = self.count_iteration_value(header, pred::IULT);
                        self.deferred_backedge.insert(latch, (header, next));
                        self.s.m.bin(self.cur, Bin::And, cond, ok)
                    } else if let Some((latch, header)) = self.latch_back_header(b, not_taken) {
                        let (next, stop) = self.count_iteration_value(header, pred::IUGE);
                        self.deferred_backedge.insert(latch, (header, next));
                        self.s.m.bin(self.cur, Bin::Or, cond, stop)
                    } else {
                        cond
                    }
                } else {
                    cond
                };
                // Critical edges get a block of their own, so loops have
                // dedicated exits and preheaders as DXC emits them.
                let (t, f) = (self.edge(b, taken), self.edge(b, not_taken));
                for (to, via) in [(taken, t), (not_taken, f)] {
                    if !back(self, to) {
                        // From an edge block, or from here.
                        let from = if Some(via) == self.block[to] {
                            self.cur
                        } else {
                            via
                        };
                        self.enter_loop(b, to, from);
                    }
                }
                Term::CondBr(cond, t, f)
            }
            LaneExit::End => {
                if self.s.pixel && !self.exported[b] && !self.has_done_export(b) {
                    // A lane leaving without its final export was killed.
                    let t = self.s.m.bool(true);
                    self.s
                        .op(self.cur, "discard", Attr::NoUnwind, self.s.t.void, 82, &[t]);
                }
                Term::Ret
            }
            LaneExit::Indirect => return Err(unsupported(offset, "an indirect jump")),
        };
        let _ = Exit::End;
        self.s.m.terminate(self.cur, term);
        Ok(())
    }

    /// Whether IR block `a` dominates IR block `b` in the reachable CFG.
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.idom.get(b).copied().unwrap_or(usize::MAX) == usize::MAX {
            return false;
        }
        while b != a {
            let next = self.idom[b];
            if next == b {
                return false;
            }
            b = next;
        }
        true
    }

    /// If `target` starts a single-predecessor `LaneExit::Jump` chain that
    /// closes a backedge to loop header `header` dominating `from`, returns
    /// `(latch_end_block, header)`.
    fn latch_back_header(&self, from: usize, target: usize) -> Option<(usize, usize)> {
        if self.counters.contains_key(&target) && self.rpo[target] <= self.rpo[from] {
            return None;
        }
        let mut prev = from;
        let mut cur = target;
        for _ in 0..8 {
            if cur == prev
                || self.block[cur].is_none()
                || self.rpo[prev] >= self.rpo[cur]
                || self.counters.contains_key(&cur)
            {
                return None;
            }
            let mut preds = self.x.p.blocks[cur]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some());
            if preds.next() != Some(prev) || preds.next().is_some() {
                return None;
            }
            let LaneExit::Jump(next) = self.x.st.exits[cur] else {
                return None;
            };
            if self.counters.contains_key(&next) && self.rpo[next] <= self.rpo[cur] {
                return self.dominates(next, from).then_some((cur, next));
            }
            prev = cur;
            cur = next;
        }
        None
    }

    /// A forward edge into loop header `to` (from DXIL block `via`) starts
    /// its count at 0.
    fn enter_loop(&mut self, _from: usize, to: usize, via: usize) {
        if let Some((_, incoming)) = self.counters.get_mut(&to) {
            let z = self.s.m.i32(0);
            incoming.push((z, via));
        }
    }

    /// Whether any loop header's body contains another loop header (nested loops).
    fn has_nested_loops(&self) -> bool {
        let p = self.x.p;
        let mut seen = vec![false; p.blocks.len()];
        let mut work = Vec::new();
        for &outer in self.counters.keys() {
            seen.fill(false);
            seen[outer] = true;
            work.clear();
            for &q in &p.blocks[outer].preds {
                if self.block[q].is_some() && self.rpo[outer] <= self.rpo[q] && !seen[q] {
                    seen[q] = true;
                    work.push(q);
                }
            }
            while let Some(node) = work.pop() {
                if self.counters.contains_key(&node) {
                    return true;
                }
                for &pred in &p.blocks[node].preds {
                    if self.block[pred].is_some()
                        && self.rpo[pred] >= self.rpo[outer]
                        && !seen[pred]
                    {
                        seen[pred] = true;
                        work.push(pred);
                    }
                }
            }
        }
        false
    }

    /// Increments the iteration counter for loop header `to` in `self.cur` and
    /// compares it with [`LOOP_LIMIT`] by `p`, returning `(next, cmp)` without
    /// yet recording the incoming edge on `to`'s counter phi.
    fn count_iteration_value(&mut self, to: usize, p: u8) -> (V, V) {
        let c = self.cur;
        let (phi, _) = self.counters[&to];
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(c, Bin::Add, phi, one);
        self.s.m.tag(phi, Tag::Counter);
        self.s.m.tag(next, Tag::Counter);
        // Per stage unless the switch names one: a loop that never meets its
        // exit (a count read from a buffer the host has not got yet, say)
        // runs to the limit in every lane. A million iterations a pixel
        // hung the GPU for seconds a draw until Windows reset it
        // (PS_Textured_Eight, 2026-11-24, run 12).
        // shortcut: a pixel loop past 128 iterations, a vertex or mesh loop
        // past 256 or a compute loop past 4,096 is cut short. (They were
        // 1,024, 4,096 and 65,536: the opening cutscene then lost the card
        // 14-25 frames in, in a minimap or shadow mesh draw; with every
        // loop cut at 64 it ran 90 frames. Raise them again once shaders
        // stop reading data that is not there yet.)
        let limit = match super::loop_limit() {
            LOOP_LIMIT if self.s.pixel => 1 << 7,
            LOOP_LIMIT if self.s.mesh.is_some() || self.s.threads.is_none() => 1 << 8,
            LOOP_LIMIT => 1 << 12,
            named => named,
        };
        let limit = self.s.m.i32(limit);
        let over = self.s.m.cmp(c, p, next, limit);
        self.s.m.tag(over, Tag::Counter);
        let over = if let Some(budget_ptr) = self.pixel_budget {
            let used = self.s.m.load(c, budget_ptr);
            let used_next = self.s.m.bin(c, Bin::Add, used, one);
            self.s.m.store(c, budget_ptr, used_next);
            let budget = self.s.m.i32(super::pixel_loop_budget());
            let budget_cmp = self.s.m.cmp(c, p, used_next, budget);
            let combine = if p == pred::IULT { Bin::And } else { Bin::Or };
            let both = self.s.m.bin(c, combine, over, budget_cmp);
            self.s.m.tag(used, Tag::Counter);
            self.s.m.tag(used_next, Tag::Counter);
            self.s.m.tag(budget_cmp, Tag::Counter);
            self.s.m.tag(both, Tag::Counter);
            both
        } else {
            over
        };
        (next, over)
    }

    /// A back edge to header `to` (a back edge keeps its block, no
    /// critical-edge block): the count goes up; the result compares it with
    /// [`LOOP_LIMIT`] by `p` (below: go on; at or above: stop).
    fn count_iteration(&mut self, to: usize, p: u8) -> V {
        let c = self.cur;
        let (next, over) = self.count_iteration_value(to, p);
        self.counters
            .get_mut(&to)
            .expect("header")
            .1
            .push((next, c));
        over
    }

    /// The block a lane stopped by [`LOOP_LIMIT`] leaves through.
    fn abort_block(&mut self) -> usize {
        if let Some(a) = self.abort {
            return a;
        }
        let a = self.s.m.new_block();
        if self.s.pixel {
            let t = self.s.m.bool(true);
            self.s
                .op(a, "discard", Attr::NoUnwind, self.s.t.void, 82, &[t]);
        }
        self.s.m.terminate(a, Term::Ret);
        self.abort = Some(a);
        a
    }

    /// The DXIL block a branch from IR block `from` to `to` goes to.
    fn edge(&mut self, from: usize, to: usize) -> usize {
        let target = self.block[to].expect("reachable");
        let preds = self.x.p.blocks[to]
            .preds
            .iter()
            .filter(|&&q| self.block[q].is_some())
            .count();
        // Back edges stay as they are: the exiting block is the latch.
        if preds < 2 || self.rpo[to] <= self.rpo[from] {
            return target;
        }
        let e = self.s.m.new_block();
        self.s.m.terminate(e, Term::Br(target));
        self.edges.insert((from, to), e);
        e
    }

    fn fill_phis(&mut self) -> Result<(), Stop> {
        let p = self.x.p;
        // Lane-mask joins first (what an edge brings may ask for more joins,
        // of masks and of numbers): each edge's mask as the structure
        // tracked it, a constant or a scalar-built one included.
        let st = self.x.st;
        while let Some((v, b, i)) = self.pending_masks.pop() {
            let phi = &p.blocks[b].phis[i];
            let offset = p.blocks[b].offset;
            let args = st
                .phi_masks
                .get(&phi.value)
                .ok_or_else(|| unsupported(offset, "a lane-mask join of an untracked mask"))?;
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let x = self.boolean(args[n], qb).map_err(|w| unsupported(offset, w))?;
                incoming.push((x, qb));
            }
            self.s.m.set_phi(v, incoming);
        }
        // A join that only another join reads is read wherever that one is. Left
        // unmarked, a value without a DXIL form coming into it became zero without a
        // word (the looked-up tint of the material resolve programs, whose size
        // computation had no value, was zero in every lane that way).
        // shortcut: only with `VICTORY_STRICT_JOINS` set (the offline pack
        // listing sets it to count them): 40 programs that translate today
        // stop by name with it (vehicle paint pixel shaders at "the first
        // half of an interpolation", foliage mesh shaders); until those are
        // lowered they keep drawing with that zero.
        static STRICT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let strict = *STRICT.get_or_init(|| std::env::var_os("VICTORY_STRICT_JOINS").is_some());
        let mut work: Vec<Value> = if strict {
            self.read_phis.iter().copied().collect()
        } else {
            Vec::new()
        };
        while let Some(v) = work.pop() {
            let Some(&(b, i)) = self.phi_at.get(&v) else {
                continue;
            };
            for &a in &p.blocks[b].phis[i].args {
                if self.phi_at.contains_key(&a) && self.read_phis.insert(a) {
                    work.push(a);
                }
            }
        }
        for (v, b, i) in std::mem::take(&mut self.data_phis) {
            let phi = &p.blocks[b].phis[i];
            let bit = phi.reg == Reg::Scc;
            // A join of numbers with dead registers (`dead`): the paths that bring those
            // never read the result, so they bring zero. Not for a join that is itself a
            // lane mask (a ballot gives that one as data).
            let st = self.x.st;
            let numbers = !bit
                && !st.masks.contains_key(&phi.value)
                && !st.highs.contains_key(&phi.value)
                && phi
                    .args
                    .iter()
                    .any(|a| matches!(self.vals.get(a), Some(Val::I32(_))));
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let arg = phi.args[n];
                if self.read_phis.contains(&phi.value) && !self.vals.contains_key(&arg) {
                    let _ = self.lazy_barycentric(arg);
                    // A root parameter nothing read before the join (user
                    // data is loaded on first use, in the entry block).
                    if !self.vals.contains_key(&arg)
                        && let Some(&(param, dword)) = self.params.get(&arg)
                    {
                        let val = self.user(param, dword);
                        self.vals.insert(arg, val);
                    }
                }
                let x = match (self.vals.get(&arg).copied(), bit) {
                    (Some(Val::I32(x)), false) | (Some(Val::Bit(x)), true) => x,
                    (Some(Val::Missing(_)) | None, false)
                        if numbers && self.dead(arg, &mut Vec::new()) =>
                    {
                        self.s.m.i32(0)
                    }
                    // A lane mask joined with numbers (a traversal that keeps its lanes' masks on
                    // a stack with its node numbers): the mask comes as the number it is, the
                    // ballot of its lanes where it is written.
                    (Some(Val::Missing(_)) | None, false)
                        if self.read_phis.contains(&phi.value)
                            && self.mask_data == MaskData::Console
                            && (st.masks.contains_key(&arg) || st.highs.contains_key(&arg)) =>
                    {
                        match self.mask_dword(arg) {
                            Ok(x) => x,
                            Err(why) => return Err(Stop::Retry(phi.value, why)),
                        }
                    }
                    // SCC of a mask operation ("some lane is left") joined with a scalar test:
                    // the compiler branches around code that sets SCC and tests SCC after it,
                    // the skip bringing "no lane" along. As data it is "some lane of the wave
                    // has the bit" - right only if the wave took that skip together, as the
                    // console does: a lane that skipped alone would bring "some lane" where the
                    // console has the skipped code's SCC. So the branch must be one the wave
                    // takes together; else its region is named for `emit`'s retry to widen it.
                    (Some(Val::Missing(_)) | None, true)
                        if self.read_phis.contains(&phi.value)
                            && self.mask_data == MaskData::Console
                            && st.scc_some.contains_key(&arg) =>
                    {
                        let per_lane = !st.wide.contains(&q)
                            && matches!(st.exits[q], LaneExit::Branch { when, .. }
                                if !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))));
                        if per_lane {
                            for &other in p.blocks[b].preds.iter().filter(|&&o| o != q) {
                                need(other);
                            }
                            return Err(Stop::Retry(phi.value, LANE_MASK));
                        }
                        match self.scc_some(arg) {
                            Ok(x) => x,
                            Err(why) => return Err(Stop::Retry(phi.value, why)),
                        }
                    }
                    (Some(Val::Bit(_)), false) if self.read_phis.contains(&phi.value) => {
                        return Err(Stop::Retry(phi.value, "an SCC joined with SGPR values"));
                    }
                    (Some(Val::Missing(why)), _) if self.read_phis.contains(&phi.value) => {
                        return Err(Stop::Retry(phi.value, why));
                    }
                    _ if self.read_phis.contains(&phi.value) => {
                        return Err(Stop::Retry(phi.value, "a join of mismatched values"));
                    }
                    _ if bit => self.s.m.bool(false),
                    _ => self.s.m.i32(0),
                };
                incoming.push((x, qb));
            }
            self.s.m.set_phi(v, incoming);
        }
        for (uv, b, i) in std::mem::take(&mut self.uniform_phis) {
            let phi = &p.blocks[b].phis[i];
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let arg = phi.args[n];
                let x = if let Some(&u) = self.guarded_uniform_val.get(&arg) {
                    u
                } else if self.uniform.contains(&arg) {
                    match self.vals.get(&arg).copied() {
                        Some(Val::I32(u)) => u,
                        _ => return Err(Stop::Retry(arg, "missing uniform phi incoming value")),
                    }
                } else {
                    return Err(Stop::Retry(
                        arg,
                        "missing guarded-uniform phi incoming value",
                    ));
                };
                incoming.push((x, qb));
            }
            self.s.m.set_phi(uv, incoming);
        }
        for (fv, b, i) in std::mem::take(&mut self.free_phis) {
            let phi = &p.blocks[b].phis[i];
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let arg = phi.args[n];
                let Some(&x) = self.free.get(&arg) else {
                    return Err(Stop::Retry(
                        arg,
                        "missing scalar-made phi incoming value",
                    ));
                };
                incoming.push((x, qb));
            }
            self.s.m.set_phi(fv, incoming);
        }
        for (phi, incoming) in std::mem::take(&mut self.counters).into_values() {
            self.s.m.set_phi(phi, incoming);
        }
        Ok(())
    }
}

/// The DXIL interpolation mode of a kind of barycentrics (none for the
/// pull model).
fn interp_mode(kind: Barycentric) -> Option<u8> {
    Some(match kind {
        Barycentric::PerspectiveCenter => 2,
        Barycentric::PerspectiveCentroid => 3,
        Barycentric::PerspectiveSample => 6,
        Barycentric::LinearCenter => 4,
        Barycentric::LinearCentroid => 5,
        Barycentric::LinearSample => 7,
        Barycentric::PerspectivePullModel => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{Lowered, Numeric, Parts, buffer_format, half_shift, lower};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    #[test]
    fn packed_pixel_inputs_find_their_second_row() {
        use super::super::container::SigElement;
        use super::half_input_partners;
        use crate::native::{PsInput, Usage};
        let entry = |row, row2, pack2| PsInput {
            usage: Usage::Generic,
            row,
            mask: 0xF,
            attr: row,
            flat: false,
            fp16: true,
            pack2,
            row2,
        };
        let element = |row| SigElement {
            name: "TEXCOORD".into(),
            index: row,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: true,
        };
        // Rows 0 and 3 pack and leave their second row out; 5 names its
        // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
        let io = StageIo::Ps {
            inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        };
        let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
        let p = half_input_partners(&io, &sig);
        assert_eq!(p.get(&0), Some(&1));
        assert_eq!(p.get(&3), Some(&4));
        assert_eq!(p.get(&5), None);
    }

    /// The packed pedestrian layouts of the title: an element
    /// behind another one in its register follows in the first parameter
    /// with a dword left, and is not a half of its register's row.
    #[test]
    fn packed_elements_behind_another_take_the_first_free_dword() {
        use super::super::container::SigElement;
        use super::packed_half;
        let element = |index, row, col, cols| SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col,
            cols,
            usage: 0,
            half: true,
        };
        // MS_VS_PedTransformPreSkinD_Packed 005fe88ec1bdc0c7 and its pixel
        // shader 93667197d3d05e1c: TEXCOORD6 is one value at register 4
        // column 3; parameter 3 (rows 6 and 7) carries it in dword 3.
        let sig = vec![
            element(1, 2, 0, 4),
            element(2, 3, 0, 4),
            element(4, 4, 0, 3),
            element(6, 4, 3, 1),
            element(3, 5, 0, 4),
            element(5, 6, 0, 4),
            element(7, 7, 0, 2),
            element(9, 9, 0, 3),
            element(11, 10, 0, 3),
            element(15, 12, 0, 4),
        ];
        let packs = [
            (2, Some(3)),
            (4, Some(5)),
            (6, Some(7)),
            (9, Some(10)),
            (12, None),
        ];
        let at = |a, h| packed_half(&sig, &packs, a, h);
        // Parameter 2: TEXCOORD4's three values, a zero half, TEXCOORD3.
        assert_eq!(at(4, 2), Some((4, 2)));
        assert_eq!(at(4, 3), None);
        assert_eq!(at(4, 4), Some((5, 0)));
        assert_eq!(at(4, 7), Some((5, 3)));
        // Parameter 3: TEXCOORD5, TEXCOORD7, then TEXCOORD6 alone.
        assert_eq!(at(6, 3), Some((6, 3)));
        assert_eq!(at(6, 5), Some((7, 1)));
        assert_eq!(at(6, 6), Some((4, 3)));
        assert_eq!(at(6, 7), None);
        // Parameters without such an element are as before.
        assert_eq!(at(9, 3), None);
        assert_eq!(at(9, 4), Some((10, 0)));
        assert_eq!(at(12, 3), Some((12, 3)));
        assert_eq!(at(12, 4), None);
        // The common layout (29805d23a495cdf8): TEXCOORD7 is two values at
        // register 1 columns 2-3; parameter 0 is TEXCOORD0, TEXCOORD1,
        // TEXCOORD7.
        let sig = vec![
            element(0, 1, 0, 2),
            element(7, 1, 2, 2),
            element(1, 2, 0, 4),
            element(2, 3, 0, 4),
            element(4, 4, 0, 3),
        ];
        let packs = [(3, Some(4)), (1, Some(2))];
        let at = |a, h| packed_half(&sig, &packs, a, h);
        assert_eq!(at(1, 1), Some((1, 1)));
        assert_eq!(at(1, 2), Some((2, 0)));
        assert_eq!(at(1, 5), Some((2, 3)));
        assert_eq!(at(1, 6), Some((1, 2)));
        assert_eq!(at(1, 7), Some((1, 3)));
        assert_eq!(at(3, 6), Some((4, 2)));
        assert_eq!(at(3, 7), None);
        // A row no element holds gives nothing, as before.
        assert_eq!(packed_half(&sig, &[(8, None)], 8, 0), None);
    }

    /// Whether a synthetic compute program translates with these input registers.
    fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .map(|_| ())
    }

    /// Lowers a compute program with the root parameters `layout` (in user
    /// SGPRs from s0 on) and the used resources `used`.
    fn lower_with(
        words: &[u32],
        layout: Vec<RootParam>,
        used: Vec<UsedResource>,
    ) -> Result<Lowered, crate::ShaderError> {
        lower_wave(words, layout, used, false)
    }

    /// [`lower_with`] in wave64 if `wave64`.
    fn lower_wave(
        words: &[u32],
        layout: Vec<RootParam>,
        used: Vec<UsedResource>,
        wave64: bool,
    ) -> Result<Lowered, crate::ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 256,
            layout,
            used,
            io: StageIo::Cs(ComputeIo {
                // The layout's user SGPRs (at least two), 512 bytes of LDS.
                rsrc2: 1 << 15 | sgprs.max(2) << 1,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, wave64, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
    }

    /// Root parameter `slot` in user SGPRs from `user_data` on.
    fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
        RootParam {
            root,
            table_offset_dwords: 0,
            sgprs: if root == RootType::Descriptor { 2 } else { 1 },
            base_register: 0,
            user_data,
            slot,
        }
    }

    #[test]
    fn buffer_cache_invalidations_lower_as_no_ops() {
        // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
        // host to invalidate its cached view of a buffer.
        assert!(lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl0_inv");
        assert!(lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl1_inv");
    }

    #[test]
    fn a_scalar_carry_chain_reaches_the_select() {
        // The high dword of a 64-bit add or subtract, then a select on the
        // carry (borrow) the high half leaves in SCC, and a branch on it
        // (only code with an effect needs its operands).
        let add = [
            0xBE80_03C1, // s_mov_b32 s0, -1
            0xBE81_0380, // s_mov_b32 s1, 0
            0x8000_8100, // s_add_u32 s0, s0, 1
            0x8201_8001, // s_addc_u32 s1, s1, 0
            0x8502_0001, // s_cselect_b32 s2, s1, s0
            0xBF07_8002, // s_cmp_lg_u32 s2, 0
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE83_0380, // s_mov_b32 s3, 0
            S_ENDPGM,
        ];
        let sub = [
            0xBE80_0380, // s_mov_b32 s0, 0
            0xBE81_0380, // s_mov_b32 s1, 0
            0x8080_8100, // s_sub_u32 s0, s0, 1
            0x8281_8001, // s_subb_u32 s1, s1, 0
            0x8502_0001, // s_cselect_b32 s2, s1, s0
            0xBF07_8002, // s_cmp_lg_u32 s2, 0
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE83_0380, // s_mov_b32 s3, 0
            S_ENDPGM,
        ];

        for words in [add, sub] {
            lowers(&words, 0).unwrap();
        }
    }

    fn perm_features(selector: u32) -> u64 {
        // Synthetic compute shader:
        // v0 is the thread ID and can supply a dynamic selector.
        // Store the result in LDS to keep the permutation live.
        let words = [
            0x7E02_02FFu32,
            0x817F_34AB,
            0x7E04_02FF,
            0xFE01_56CD,
            0xD744_0003,
            257 | (258 << 9) | (selector << 18),
            0x3408_0082,
            0xD834_0000,
            0x0000_0304,
            S_ENDPGM,
        ];

        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15,
                threads: [64, 1, 1],
            }),
            code,
        };

        let p = ir::build(&native.code, false, 256).unwrap();

        assert!(
            p.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| i.name() == "v_perm_b32")
        );

        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

        let io = io::raise(&p, &native).unwrap();

        let emitted = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap();

        let container = crate::Container::parse(&emitted.dxil).unwrap();

        let features = container.part(crate::FourCC::SFI0).unwrap();

        u64::from_le_bytes(features.data.try_into().unwrap())
    }

    #[test]
    fn perm_constant_selector_needs_no_int64() {
        assert_eq!(perm_features(128) & 0x8000, 0);
    }

    #[test]
    fn perm_dynamic_selector_needs_no_int64() {
        assert_eq!(
            perm_features(256) & 0x8000,
            0,
            "dynamic v_perm_b32 must not require INT64"
        );
    }

    #[test]
    fn a_descriptor_selected_by_scc_picks_its_heap_index() {
        // Two buffer descriptors loaded from the table at s0, one picked by
        // a root constant (s1) with s_cselect_b64 per half, and loaded
        // through by index and stored to LDS so the load is needed.
        let words = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
            0xF408_0302,
            0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
            0xBF06_8001, // s_cmp_eq_u32 s1, 0
            0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
            0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
            0xE030_2000,
            0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ];
        let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
        // Both are structured buffers of dwords in the table's range.
        let used = || {
            vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }]
        };
        lower_with(&words, layout(), used()).unwrap();
    }

    /// Tables of 2D textures at s0 and samplers at s1.
    fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
        let range = |kind, user_data, slot| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
            user_data,
            slot,
        };
        (
            vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
            vec![
                range(ResourceType::Srv, 0, 0),
                range(ResourceType::Sampler, 1, 1),
            ],
        )
    }

    #[test]
    fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
        use crate::resource::tests::{
            WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
        };
        for (words, wave64) in [
            (WATERFALL_FETCHED_WAVE32, false),
            (WATERFALL_FETCHED_WAVE64, true),
            (WATERFALL_PICKED_WAVE32, false),
        ] {
            let (layout, used) = texture_tables();
            let l = lower_wave(words, layout, used, wave64).unwrap();
            // The loop's reads of the first lane became each lane's own
            // dwords: no wave operation is left.
            assert_eq!(l.nonuniform_handles, 1);
            assert!(!l.wave_ops);
        }
    }

    /// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
    pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
        let (layout, mut used) = texture_tables();
        used.push(UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 16,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        });
        (layout, used)
    }

    #[test]
    fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
        use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
        for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
            let (layout, used) = texture_and_uav_tables();
            let l = lower_wave(words, layout, used, false).unwrap();
            // One image handle, from the join's per-lane heap index.
            assert_eq!(l.nonuniform_handles, 1);
            assert!(!l.wave_ops);
        }
    }

    #[test]
    fn scalar_bit_tests_lower() {
        // Each tests one bit of a constant into SCC and branches on it (only
        // code with an effect needs its operands).
        let tail = [
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE84_0380, // s_mov_b32 s4, 0
            S_ENDPGM,
        ];
        let bit_tests: [&[u32]; 4] = [
            &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
            &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
            &[
                0xBE80_0387, // s_mov_b32 s0, 7
                0xBE81_0380, // s_mov_b32 s1, 0
                0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
            ],
            &[
                0xBE80_0387, // s_mov_b32 s0, 7
                0xBE81_0380, // s_mov_b32 s1, 0
                0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
            ],
        ];
        for head in bit_tests {
            let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
            lowers(&words, 0).unwrap();
        }
    }

    #[test]
    #[ignore = "ours marks joins read through joins only with VICTORY_STRICT_JOINS (40 programs stop otherwise)"]
    fn a_missing_value_stays_missing_through_two_live_joins() {
        let mut words = [
            0xF490_0180,
            0,           // s_memtime s[6:7]
            0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
            0xBF85_0001, // skip the first overwrite
            0xBE86_0380, // s_mov_b32 s6, 0
            0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
            0xBF85_0001, // skip the second overwrite
            0xBE86_0381, // s_mov_b32 s6, 1
            0xBF07_8006, // s_cmp_lg_u32 s6, 0
            0xBF85_0001, // use the result to branch
            0xBE83_0380,
            S_ENDPGM,
        ];
        let group_ids_xy = 3 << 7;
        // Compare to a direct read so future timestamp support works in both cases.
        let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
            Ok(()) => None,
            Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
            Err(error) => panic!("{error}"),
        };
        let direct = [&words[..2], &words[8..]].concat();
        assert_eq!(refusal(&words), refusal(&direct));
        words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
        lowers(&words, group_ids_xy).expect("dead timestamp");
    }

    #[test]
    fn buffer_formats_by_number() {
        // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
        // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
        assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
        assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
        assert_eq!(
            buffer_format(50),
            Some((&[10, 10, 10, 2][..], Numeric::Unorm))
        );
        assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
        assert_eq!(
            buffer_format(77),
            Some((&[32, 32, 32, 32][..], Numeric::Float))
        );
        // Invalid, past the table.
        assert_eq!(buffer_format(0), None);
        assert_eq!(buffer_format(78), None);
    }

    #[test]
    fn packed_buffer_formats_by_number() {
        // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
        // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
        // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
        assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
        assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
        assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
        assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
        assert_eq!(
            buffer_format(44),
            Some((&[2, 10, 10, 10][..], Numeric::Unorm))
        );
        assert_eq!(
            buffer_format(45),
            Some((&[2, 10, 10, 10][..], Numeric::Snorm))
        );
        assert_eq!(
            buffer_format(46),
            Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
        );
        assert_eq!(
            buffer_format(47),
            Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
        );
        assert_eq!(
            buffer_format(48),
            Some((&[2, 10, 10, 10][..], Numeric::Uint))
        );
        assert_eq!(
            buffer_format(49),
            Some((&[2, 10, 10, 10][..], Numeric::Sint))
        );
    }

    /// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
    /// `legacyF16ToF32` widens it.
    fn half(h: u32) -> f32 {
        let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
        let v = match e {
            0 => m as f32 * 2f32.powi(-24),
            31 if m == 0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
        };
        if s == 1 { -v } else { v }
    }

    #[test]
    fn small_floats_widen_as_halves() {
        // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
        // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
        let f11 = |x: u32| half(x << half_shift(11));
        let f10 = |x: u32| half(x << half_shift(10));
        assert_eq!(f11(0), 0.0);
        assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
        assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
        assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
        assert_eq!(f11(0x3C0), 1.0);
        assert_eq!(f11(0x3E0), 1.5);
        assert_eq!(f11(0x7BF), 65024.0); // largest
        assert_eq!(f11(0x7C0), f32::INFINITY);
        assert!(f11(0x7C1).is_nan());
        assert_eq!(f10(0x001), 2f32.powi(-19));
        assert_eq!(f10(0x020), 2f32.powi(-14));
        assert_eq!(f10(0x1E0), 1.0);
        assert_eq!(f10(0x3DF), 64512.0);
        assert_eq!(f10(0x3E0), f32::INFINITY);
        assert!(f10(0x3FF).is_nan());
        // A 16-bit float is a half already, sign included.
        assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
    }

    fn validate_dxil(dxil: &[u8]) {
        #[cfg(windows)]
        {
            use super::super::validator::Validator;
            let mut v = Validator::load(Validator::default_path().as_deref())
                .expect("dxil.dll validator must load");
            let mut copy = dxil.to_vec();
            let ours = copy[4..20].to_vec();
            v.validate(&mut copy).expect("DXIL validation failed");
            assert_eq!(copy[4..20], ours[..], "container hash mismatch");
        }
        #[cfg(not(windows))]
        let _ = dxil;
    }

    #[test]
    fn heap_uav_inference_and_glc_coherence_set_handle_properties() {
        // #724: one heap descriptor loaded and stored gets UAV handles for both,
        // including across a separate reload of the same heap address and
        // scalar `s_buffer_load_dword` (with and without `glc`), while distinct
        // read-only heap addresses remain SRV and CBV.
        let words = [
            0xBE84_0300, // s_mov_b32 s4, s0 (resource heap base)
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0   (UAV @ 0)
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (SRV @ 1)
            0xF408_0402,
            0xFA00_0040, // s_load_dwordx4 s[16:19], s[4:5], 0x40 (CBV @ 2)
            0x7E00_0280, // v_mov_b32 v0, 0
            0xE030_1000,
            0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 offen
            0xE030_5004,
            0x8002_0200, // buffer_load_dword v2, v0, s[8:11], 0 offen offset:4 glc
            0xE030_1000,
            0x8003_0300, // buffer_load_dword v3, v0, s[12:15], 0 offen
            0xF420_0188,
            0xFA00_0000, // s_buffer_load_dword s6, s[16:19], 0x0
            // Reload UAV @ 0 into s[20:23] and read it with scalar `glc` and plain load.
            0xF408_0502,
            0xFA00_0000, // s_load_dwordx4 s[20:23], s[4:5], 0x0
            0xF421_01CA,
            0xFA00_0008, // s_buffer_load_dword s7, s[20:23], 0x8 glc
            0xF420_060A,
            0xFA00_000C, // s_buffer_load_dword s24, s[20:23], 0xC
            0x4A02_0501, // v_add_nc_u32 v1, v1, v2
            0x4A02_0701, // v_add_nc_u32 v1, v1, v3
            0x4A02_0206, // v_add_nc_u32 v1, s6, v1
            0x4A02_0207, // v_add_nc_u32 v1, s7, v1
            0x4A02_0218, // v_add_nc_u32 v1, s24, v1
            0xE070_1010,
            0x8002_0100, // buffer_store_dword v1, v0, s[8:11], 0 offen offset:16
            S_ENDPGM,
        ];
        let l = lower_with(&words, vec![root(RootType::ResourceHeap, 0, 0)], vec![]).unwrap();
        validate_dxil(&l.dxil);
        assert_eq!(
            l.heap_props,
            vec![
                (0x100B, 0),    // UAV @ 0 handle (descriptor_data + load + store)
                (0x000B, 0),    // read-only SRV @ 1 handle (descriptor_data + load)
                (0x500B, 0),    // buffer_load_dword glc on UAV @ 0
                // This tree: a heap-picked s_buffer_load reads a buffer view
                // raw when the slot's stride says it is one, else as a CBV.
                (0x000B, 0),    // s_buffer_load_dword on read-only @ 2, raw
                (13, 0x1_0000), // s_buffer_load_dword on read-only CBV @ 2
                (0x500B, 0),    // s_buffer_load_dword glc on reloaded UAV @ 0
                (0x100B, 0),    // s_buffer_load_dword on reloaded UAV @ 0
                (0x100B, 0),    // buffer_store_dword on UAV @ 0
            ]
        );
    }

    #[test]
    fn glc_only_heap_spin_wait_and_table_uavs_are_globally_coherent() {
        // #725: a heap descriptor read only by a `glc` load in a spin loop is
        // inferred as a UAV in `descriptor_data` (0x100B) and globally coherent
        // on the `glc` load itself (0x500B).
        let spin = [
            0xBE84_0300, // s_mov_b32 s4, s0 (resource heap base)
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0x7E00_0280, // v_mov_b32 v0, 0
            // loop:
            0xE030_5000,
            0x8002_0100, // buffer_load_dword v1, v0, s[8:11], 0 offen glc
            0x7D84_0280, // v_cmp_eq_u32 vcc_lo, 0, v1
            0xBF87_FFFC, // s_cbranch_vccnz -> loop
            0xBF8A_0000, // s_barrier
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ];
        let l = lower_with(&spin, vec![root(RootType::ResourceHeap, 0, 0)], vec![]).unwrap();
        validate_dxil(&l.dxil);
        assert_eq!(l.heap_props, vec![(0x100B, 0), (0x500B, 0)]);

        // Table resources: structured buffer UAV (`idxen glc`), typed buffer
        // UAV (`glc`), 2D image UAV (`image_load glc`, `image_store glc`,
        // `image_atomic_add glc`), and a read-only table SRV whose `glc` load
        // must stay an SRV (0xB).
        let table = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0    (structured UAV)
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20  (typed UAV)
            0xF40C_0402,
            0xFA00_0040, // s_load_dwordx8 s[16:23], s[4:5], 0x40  (image UAV)
            0xF40C_0602,
            0xFA00_0060, // s_load_dwordx8 s[24:31], s[4:5], 0x60  (uint image UAV)
            0xF408_0802,
            0xFA00_0080, // s_load_dwordx4 s[32:35], s[4:5], 0x80  (raw SRV)
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xE030_6000,
            0x8002_0200, // buffer_load_dword v2, v0, s[8:11], 0 idxen glc
            0xE00C_4000,
            0x8003_0400, // buffer_load_format_xyzw v[4:7], v0, s[12:15], 0 glc
            0xE01C_4000,
            0x8003_0400, // buffer_store_format_xyzw v[4:7], v0, s[12:15], 0 glc
            0xF000_2F08,
            0x0004_0800, // image_load v[8:11], v[0:1], s[16:23] dmask:0xf 2d glc
            0xF020_2F08,
            0x0004_0800, // image_store v[8:11], v[0:1], s[16:23] dmask:0xf 2d glc
            0xF044_2108,
            0x0006_0200, // image_atomic_add v2, v[0:1], s[24:31] dmask:0x1 2d glc
            0xE030_5000,
            0x8008_0300, // buffer_load_dword v3, v0, s[32:35], 0 offen glc
            0x4A04_0702, // v_add_nc_u32 v2, v2, v3
            0xD834_0000,
            0x0000_0200, // ds_write_b32 v0, v2
            S_ENDPGM,
        ];
        let used = vec![
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 16,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 24,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 32,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
        ];
        let lt = lower_with(&table, vec![root(RootType::Table, 0, 0)], used).unwrap();
        validate_dxil(&lt.dxil);
        assert_eq!(
            lt.heap_props,
            vec![
                (0x100C, 4),     // descriptor_data for structured UAV
                (0x100A, 0x409), // descriptor_data for typed UAV
                (0x1002, 0x409), // descriptor_data for 2D image UAV
                (0x1002, 0x409), // descriptor_data for 2D uint image UAV
                (0x000B, 0),     // descriptor_data + glc load for table SRV
                (0x500B, 0),     // structured UAV glc (read raw in this tree)
                (0x500A, 0x409), // typed UAV glc (shared by load and store)
                (0x5002, 0x409), // 2D image UAV glc (shared by load and store)
                (0x5002, 0x105), // 2D uint image atomic glc
            ]
        );
    }

    #[test]
    fn guarded_cs_image_fetches_branch_while_ps_implicit_sample_stays_unguarded() {
        // Compute shader: per-lane guard around explicit-LOD `image_sample_lz` and `image_load`
        // must branch so inactive lanes skip both fetches (0 fetches in entry block).
        let cs_code = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xBE86_0301, // s_mov_b32 s6, s1
            0xBE87_0380, // s_mov_b32 s7, 0
            0xF40C_0302,
            0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0   (2D SRV)
            0xF408_0203,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0    (sampler)
            0xF408_0502,
            0xFA00_0020, // s_load_dwordx4 s[20:23], s[4:5], 0x20  (raw UAV)
            0x7E04_0D00, // v_cvt_f32_u32 v2, v0
            0x7E06_0302, // v_mov_b32 v3, v2
            0x7E18_0280, // v_mov_b32 v12, 0
            0x7E20_0280, // v_mov_b32 v16, 0
            0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0 (lane < 16)
            0xBE98_3C6A, // s_and_saveexec_b32 s24, vcc_lo
            0xF09C_0F08,
            0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf 2d
            0xF000_0F08,
            0x0003_1002, // image_load v[16:19], v[2:3], s[12:19] dmask:0xf 2d
            0x0618_210C, // v_add_f32 v12, v12, v16
            0xBEFE_0318, // s_mov_b32 exec_lo, s24
            0x340A_0082, // v_lshlrev_b32 v5, 2, v0
            0xE070_1000,
            0x8005_0C05, // buffer_store_dword v12, v5, s[20:23], 0 offen
            S_ENDPGM,
        ];
        let cs_used = vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Sampler,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 1,
                slot: 1,
            },
        ];
        let cs = lower_with(
            &cs_code,
            vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
            cs_used,
        )
        .expect("cs lower");
        validate_dxil(&cs.dxil);
        assert_eq!(cs.stats.sample_levels, 1);
        assert_eq!(cs.stats.texture_loads, 1);
        assert_eq!(
            cs.stats.sample_level_in_entry, 0,
            "guarded CS sampleLevel must branch, not execute speculatively in entry"
        );
        assert_eq!(
            cs.stats.texture_load_in_entry, 0,
            "guarded CS textureLoad must branch, not execute speculatively in entry"
        );
        assert!(cs.stats.cond_brs >= 1);

        // Pixel shader: per-lane guarded implicit-LOD `image_sample` MUST NOT wrap in a
        // per-lane branch (helper lanes are required for 2x2 quad derivatives).
        let ps_code = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xBE86_0301, // s_mov_b32 s6, s1
            0xBE87_0380, // s_mov_b32 s7, 0
            0xF40C_0302,
            0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0  (2D SRV)
            0xF408_0203,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0x0   (sampler)
            0x7E18_0280, // v_mov_b32 v12, 0
            0x7E1A_0280, // v_mov_b32 v13, 0
            0x7E1C_0280, // v_mov_b32 v14, 0
            0x7E1E_0280, // v_mov_b32 v15, 0
            0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
            0xBE98_3C6A, // s_and_saveexec_b32 s24, vcc_lo
            0xF080_0F08,
            0x0043_0C00, // image_sample v[12:15], v[0:1], s[12:19], s[8:11] dmask:0xf 2d
            0xBEFE_0318, // s_mov_b32 exec_lo, s24
            0xF800_180F,
            0x0F0E_0D0C, // exp mrt0, v12, v13, v14, v15 done vm
            S_ENDPGM,
        ];
        let ps_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 20,
            layout: vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Sampler,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 1,
                    slot: 1,
                },
            ],
            io: StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 1 << 9, // SV_Position in v0..v3
                db_shader_control: 0,
                patches: Vec::new(),
            },
            code: ps_code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&ps_native.code, ps_native.wave64, ps_native.vgprs).expect("ps ir");
        let st = structure::structure(&p).expect("ps st");
        let res = resource::track(&p, &ps_native.layout, ps_native.stage, Some(&st)).expect("ps res");
        let io = io::raise(&p, &ps_native).expect("ps io");
        let sig_in = vec![super::super::container::SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }];
        let sig_out = vec![super::super::container::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        }];
        let ps = lower(&Parts {
            native: &ps_native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: sig_in,
            outputs: sig_out,
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("ps lower");
        validate_dxil(&ps.dxil);
        assert_eq!(ps.stats.samples, 1);
        assert_eq!(
            ps.stats.sample_in_entry, 1,
            "PS implicit-LOD sample must stay unguarded in entry for quad derivatives"
        );
        assert_eq!(ps.stats.cond_brs, 0);
    }

    #[test]
    fn bounded_legacy_mul_elides_zero_check_while_preserving_ieee_zero_times_nan_inf() {
        let uav = vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }];
        // Bounded factors: `v_cvt_f32_u32(v0) * 2.0` and `a * a` -> zero `fcmp oeq 0.0`.
        let bounded_code = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0x7E04_0D00, // v_cvt_f32_u32 v2, v0 (bounded <= 2^32)
            0x0E06_04F4, // v_mul_legacy_f32 v3, 2.0, v2
            0x0E08_0703, // v_mul_legacy_f32 v4, v3, v3 (a == b)
            0x340A_0082, // v_lshlrev_b32 v5, 2, v0
            0xE070_1000,
            0x8002_0405, // buffer_store_dword v4, v5, s[8:11], 0 offen
            S_ENDPGM,
        ];
        let b_out = lower_with(&bounded_code, vec![root(RootType::Table, 0, 0)], uav.clone())
            .expect("bounded lower");
        validate_dxil(&b_out.dxil);
        assert_eq!(
            b_out.stats.fcmp_oeq_zero, 0,
            "bounded and self legacy_mul must emit plain fmul with no zero check"
        );

        // Two unknown buffer-loaded floats: must keep `fcmp oeq 0.0` so `0.0 * NaN/Inf == +0.0`.
        let unknown_code = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0x340A_0082, // v_lshlrev_b32 v5, 2, v0
            0xE030_1000,
            0x8002_0205, // buffer_load_dword v2, v5, s[8:11], 0 offen
            0xE030_1004,
            0x8002_0405, // buffer_load_dword v4, v5, s[8:11], 4 offen
            0x0E06_0902, // v_mul_legacy_f32 v3, v2, v4
            0xE070_1000,
            0x8002_0305, // buffer_store_dword v3, v5, s[8:11], 0 offen
            S_ENDPGM,
        ];
        let u_out = lower_with(&unknown_code, vec![root(RootType::Table, 0, 0)], uav)
            .expect("unknown lower");
        validate_dxil(&u_out.dxil);
        assert_eq!(
            u_out.stats.fcmp_oeq_zero, 1,
            "unknown legacy_mul must retain zero check for 0 * NaN/Inf"
        );
    }

    #[test]
    fn memory_slot_faults_is_guarded_behind_missing_branch() {
        // `global_load_dword` over title memory (`resource::MEMORY`) must guard `URem`
        // and the `SLOT_FAULTS` `rawBufferStore.i32` inside a conditional `if (missing)` block.
        let code = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (raw UAV)
            0x3404_0082, // v_lshlrev_b32 v2, 2, v0
            0x7E06_0280, // v_mov_b32 v3, 0
            0xDC30_8000,
            0x057D_0002, // global_load_dword v5, v[2:3], null
            0xE070_1000,
            0x8002_0502, // buffer_store_dword v5, v2, s[8:11], 0 offen
            S_ENDPGM,
        ];
        let used = vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }];
        let out = lower_with(&code, vec![root(RootType::Table, 0, 0)], used)
            .expect("global_load lower");
        validate_dxil(&out.dxil);
        assert_eq!(
            out.stats.urem_uncond, 0,
            "SLOT_FAULTS URem must never execute unconditionally on the fast path"
        );
        assert_eq!(
            out.stats.urem_in_cond_block, 1,
            "SLOT_FAULTS URem + store must live inside the conditional missing-page branch"
        );
    }
}
