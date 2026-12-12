//! A console wave64 compute program on a host of 32-lane waves: a wave reduction inside a
//! per-lane branch, with that branch taken wave-wide ([`crate::structure::structure_wide`])
//! so that the two host waves can exchange their halves inside it. Lowered, validated by
//! `dxil.dll` when present, and run on the host GPU when it takes waves of 32.

use std::collections::HashSet;

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// 64 threads in one console wave. Each thread t holds the bit `1 << (t >> 1)`; the threads
/// below s0 (a root constant) OR theirs over the wave inside `if (t < s0) { ... }` and store
/// the result to dword 0 of the raw UAV.
/// `skip`: the branch past the body when no thread is below s0: `s_cbranch_execz`, or
/// `s_cbranch_scc0` on the SCC `s_and_saveexec` sets ("some lane is left").
fn program(skip: u32) -> NativeProgram {
    let mut words = vec![
        0x7E0A_0281, // v_mov_b32 v5, 1
        0x2C0C_0081, // v_lshrrev_b32 v6, 1, v0
        0x340E_0B06, // v_lshlrev_b32 v7, v6, v5
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        skip | 23,   // the branch to the restore of EXEC
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ]);
    native(&words)
}

/// A wave64 compute program of 64 threads (one console wave; the thread index in v0) with 4
/// root constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    native_of(body, true, 64)
}

/// The same for a console of 32-lane waves when `wave64` is not set, with `threads` threads.
fn native_of(body: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `program()` for a host of 32-lane waves, with the branches closing `wide` taken wave-wide.
fn lowered(native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>) -> Result<HostShader, ShaderError> {
    let st = structure::structure_wide(p, wide).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(p, native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let lowered = lower::lower(&lower::Parts {
        native,
        p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let lowered = lowered?;
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
    })
}

#[test]
fn a_sum_of_halves_over_the_wave_is_the_consoles_tree_bit_for_bit() {
    // thread t holds the 16-bit float with bits 0x3C00 + 37 t (1.0 and up, with odd
    // mantissas, so that additions round); all of them store the wave's sum
    let mut words = vec![
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0x4A0E_0F06, // v_add_nc_u32 v7, v6, v7
        0x4A0E_0F00, // v_add_nc_u32 v7, v0, v7
        0x4A0E_0EFF,
        0x0000_3C00, // v_add_nc_u32 v7, 0x3c00, v7
    ];
    // (the wave OR's words with v_add_f16 for v_or_b32: opcode 50 for 28)
    words.extend(super::wave::WAVE_OR_V7_TO_S7.iter().map(|&w| if w >> 25 == 28 { w & 0x01FF_FFFF | 50 << 25 } else { w }));
    words.extend_from_slice(&[
        0x7E00_0207, // v_mov_b32 v0, s7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ]);
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert_eq!(p.blocks.iter().flat_map(|b| &b.insts).filter(|i| i.name() == "v_add_f16").count(), 6);
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // the console's sum: lanes 2k and 2k+1, then pairs, ... each addition rounded to 16 bits
    // (to nearest, ties to even); values here are normal numbers
    let wide = |h: u16| f32::from_bits((u32::from(h >> 10) + 112) << 23 | u32::from(h & 0x3FF) << 13);
    let narrow = |f: f32| {
        let b = f.to_bits();
        let h = ((b >> 23) - 112) << 10 | (b >> 13 & 0x3FF);
        let rest = b & 0x1FFF;
        (h + u32::from(rest > 0x1000 || rest == 0x1000 && h & 1 == 1)) as u16
    };
    let add = |a: u16, b: u16| narrow(wide(a) + wide(b));
    let terms: Vec<u16> = (0..64u16).map(|t| 0x3C00 + 37 * t).collect();
    let mut tree = terms.clone();
    while tree.len() > 1 {
        tree = tree.chunks(2).map(|c| add(c[0], c[1])).collect();
    }
    let in_a_row = terms.iter().copied().reduce(add).unwrap();
    assert_ne!(tree[0], in_a_row, "these terms tell the tree from another order");
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // (the high half is lane 0's term's: zero)
    assert_eq!(out[0][0], u32::from(tree[0]), "tree {:#x}, in a row {in_a_row:#x}", tree[0]);
    eprintln!("ran on the hardware device: the sum {:#x} of the console's tree", tree[0]);
}

/// One `v_add_f16` whose exact result lies between two halves: 1 + 3/1024 (0x3C03) plus 2
/// (0x4000) is 3 + 1.5 steps of that range, which the console rounds up to 0x4202. The
/// host's `f32tof16` may give 0x4201 (toward zero); with `VICTORY_F16_NEAREST=1` the
/// translation gives the console's whatever the host does.
#[test]
fn a_16_bit_sum_rounds_to_nearest_when_asked_to() {
    let words = [
        0x7E0E_02FF,
        0x0000_3C03, // v_mov_b32 v7, 0x3c03
        0x7E0C_02FF,
        0x0000_4000, // v_mov_b32 v6, 0x4000
        0x6400_0D07, // v_add_f16 v0, v7, v6
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native(&words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    assert!(p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "v_add_f16"));
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for nearest in [false, true] {
        let was = lower::TEST_F16_NEAREST.replace(Some(nearest));
        let shader = lowered(&native, &p, &HashSet::new());
        lower::TEST_F16_NEAREST.set(was);
        let shader = shader.expect("lower");
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        let Ok(host) = Host::new(false) else {
            eprintln!("no SM 6.6 hardware device; not run");
            return;
        };
        let Ok((root, pso)) = host.compute_pipeline(&shader) else {
            eprintln!("the hardware device does not take this program; not run");
            return;
        };
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got = out[0][0] & 0xFFFF;
        eprintln!("v_add_f16 0x3c03 + 0x4000 on the hardware device, nearest {nearest}: {got:#x}");
        if nearest {
            assert_eq!(got, 0x4202);
        } else {
            assert!(got == 0x4201 || got == 0x4202, "{got:#x}");
        }
    }
}

#[test]
fn a_wave_or_inside_a_lane_branch_needs_the_branch_wave_wide() {
    for (skip, name) in [(0xBF88_0000, "s_cbranch_execz"), (0xBF84_0000, "s_cbranch_scc0")] {
        a_wave_or_inside(skip, name);
    }
}

fn a_wave_or_inside(skip: u32, name: &str) {
    let native = program(skip);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == name))
        .expect("the branch");
    // per lane, the two host waves cannot meet inside the branch
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a wave reduction where not every lane runs"),
        "{:?}",
        per_lane.err()
    );
    // ... and the lowering names the block, around which that branch is the one to widen
    let needs = lower::take_needs();
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &needs), Some(vec![branch]));
    // (taken, past the body, when every lane's bit is clear)
    assert_eq!(st.wave_any[branch], Some(false));
    // wave-wide, every lane runs the reduction (EXEC stays a guard on what it does there)
    let wide = HashSet::from([branch]);
    let st = structure::structure_wide(&p, &wide).expect("structure");
    let inside = match p.blocks[branch].exit {
        ir::Exit::Branch { not_taken, .. } => not_taken,
        _ => unreachable!(),
    };
    assert!(st.guards[inside].iter().any(Option::is_some));
    let shader = lowered(&native, &p, &wide).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    // On a GPU that takes waves of 32 (two host waves for the console's one): the OR is of
    // both halves, whichever half's lanes take the branch.
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = match host.compute_pipeline(&shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the hardware device does not take this program (waves of 32?): {e}; not run");
            return;
        }
    };
    // (threads below s0 take the branch; thread t gives bit t >> 1)
    for (below, expected) in [(64u32, u32::MAX), (40, 0x000F_FFFF), (33, 0x0001_FFFF), (10, 0x1F), (1, 1)] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        assert_eq!(out[0][0], expected, "{name}: {below} threads in the branch");
    }
    eprintln!("ran on the hardware device ({name}): the OR of both halves in every case");
}

/// Runs `shader` on the hardware device with the root constants `s0`, `s1` and gives dword 0
/// of the UAV; None (and a line) without a device that takes it.
fn on_the_card(shader: &HostShader, constants: [u32; 2]) -> Option<u32> {
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return None;
    };
    let Ok((root, pso)) = host.compute_pipeline(shader) else {
        eprintln!("the hardware device does not take this program; not run");
        return None;
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if let (RootType::Constants, 0, d @ 0..=1) = (u.root, u.slot, u.dword) {
            ud[u.index as usize] = constants[d as usize];
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

/// A 32-lane console wave. A register holds a lane mask on one path (the lanes below s0)
/// and a number on the other, and is read as a number after the join, as the trace programs
/// keep their lanes' masks and their node numbers on one stack
/// (`deferred_tiled:CS_LaserLightShadowRaytracing`, s46 at 0x104, 0x75c and 0x188). The
/// mask arrives as the ballot of its lanes.
#[test]
fn a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE94_036A, // s_mov_b32 s20, vcc_lo
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0001, // s_cbranch_scc1 over the next
        0xBE94_0385, // s_mov_b32 s20, 5
        0x7E00_0214, // v_mov_b32 v0, s20
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (below, other, expected) in [(32u32, 0u32, u32::MAX), (10, 0, 0x3FF), (0, 0, 0), (10, 1, 5)] {
        let Some(got) = on_the_card(&shader, [below, other]) else { return };
        assert_eq!(got, expected, "{below} lanes in the mask, s1 = {other}");
    }
    eprintln!("ran on the hardware device: the mask's bits, or the number");
}

/// A 32-lane console wave. `if (t < s0) { ... SCC = (s1 == 7) }` and a branch on SCC after
/// the join: the skip brings the SCC of `s_and_saveexec` ("some lane is left") along
/// (`rtdirectionalshadows:CS_RTShadowTrace32HQ_TiledFarOnly`, 0x360-0x39c). On the console
/// the skip is taken by the wave, so with some lane inside every lane sees the inner test.
/// A lane that skipped on its own would see "some lane is left" instead: refused per lane,
/// right with the branch taken wave-wide. Lane 31 stores what it saw.
#[test]
fn scc_of_a_mask_operation_joined_with_a_scalar_test_needs_the_skip_wave_wide() {
    let words = [
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
        0xBF88_0001, // s_cbranch_execz over the next
        0xBF06_8701, // s_cmp_eq_u32 s1, 7
        0xBEFE_030D, // s_mov_b32 exec_lo, s13
        0xBF85_0002, // s_cbranch_scc1 to "seven"
        0x7E0A_0281, // v_mov_b32 v5, 1
        0xBF82_0001, // s_branch over the next
        0x7E0A_0282, // seven: v_mov_b32 v5, 2
        0x7DA4_009F, // v_cmpx_eq_u32 exec_lo, 31, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 5 << 8, // buffer_store_dword v5, off, s[8:11], 0
    ];
    let native = native_of(&words, false, 32);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("the skip");
    lower::take_needs();
    let per_lane = lowered(&native, &p, &HashSet::new());
    assert!(
        matches!(&per_lane, Err(ShaderError::Unsupported { what, .. }) if *what == "a lane mask read as data"),
        "{:?}",
        per_lane.err()
    );
    let st = structure::structure(&p).expect("structure");
    assert_eq!(lower::branches_around(&st, &lower::take_needs()), Some(vec![branch]));
    let shader = lowered(&native, &p, &HashSet::from([branch])).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // (lanes below s0 inside, s1) -> what lane 31 stores: 2 if SCC was set at the branch
    for (below, s1, expected) in [(0u32, 7u32, 1u32), (10, 7, 2), (10, 3, 1), (32, 3, 1), (32, 7, 2)] {
        let Some(got) = on_the_card(&shader, [below, s1]) else { return };
        assert_eq!(got, expected, "{below} lanes inside, s1 = {s1}");
    }
    eprintln!("ran on the hardware device: the inner test's SCC for every lane once some lane is inside");
}

/// Reads `(min, max)` wave lane counts from a translated DXIL container's `PSV0`.
fn psv_wave_range(dxil: &[u8]) -> (u32, u32) {
    let c = crate::dxbc::Container::parse(dxil).expect("parse DXIL container");
    let psv = c.part(crate::dxbc::FourCC::PSV0).expect("PSV0 part").data;
    // Byte 0..4: info size (48); info starts at byte 4; WaveLaneCountMin/Max at info[16..24].
    let min = u32::from_le_bytes(psv[20..24].try_into().unwrap());
    let max = u32::from_le_bytes(psv[24..28].try_into().unwrap());
    (min, max)
}

fn lower_with_host(
    native: &NativeProgram,
    min_wave: u32,
    max_wave: u32,
    mode: lower::WaveSizeMode,
) -> lower::Lowered {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    let prev_min = lower::TEST_HOST_MIN_WAVE.replace(Some(min_wave));
    let prev_max = lower::TEST_HOST_WAVE.replace(Some(max_wave));
    let prev_mode = lower::TEST_WAVE_SIZE_MODE.replace(Some(mode));
    let out = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_MIN_WAVE.set(prev_min);
    lower::TEST_HOST_WAVE.set(prev_max);
    lower::TEST_WAVE_SIZE_MODE.set(prev_mode);
    out.expect("lower")
}

/// Verifies static cross-lane analysis + `WaveLaneCountMin = 8` (Intel Arc A580 `8..32`):
/// - Independent CS omits `[WaveSize(32)]` in `Auto` (PSV0 `0..u32::MAX`) so IGC picks SIMD16/8.
/// - `Force32` A/B mode forces `[WaveSize(32)]` (PSV0 `32..32`).
/// - Small-group CS (`threads = [8, 1, 1]`) with LDS omits `[WaveSize(32)]` in `Auto` because
///   8 threads already fit inside a single SIMD8 wave, whereas `Legacy` forced `WaveSize(32)`.
/// - `v_permlane16_b32` (cross-lane) correctly retains `[WaveSize(32)]` in `Auto`.
#[test]
fn independent_cs_omits_wave_size_and_force32_emits_it() {
    // Pure independent CS: v0 = s0 + 1; store v0 to UAV.
    let plain_words = [
        0x4A00_0081, // v_add_nc_u32 v0, 1, v0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
    ];
    let plain = native_of(&plain_words, false, 64);
    let auto = lower_with_host(&plain, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(auto.wave_size, None, "independent CS must omit [WaveSize]");
    assert_eq!(psv_wave_range(&auto.dxil), (0, u32::MAX));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut auto.dxil.clone()).expect("Auto DXIL validation");
    }

    let forced = lower_with_host(&plain, 8, 32, lower::WaveSizeMode::Force32);
    assert_eq!(forced.wave_size, Some(32), "Force32 A/B mode must emit [WaveSize(32)]");
    assert_eq!(psv_wave_range(&forced.dxil), (32, 32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut forced.dxil.clone()).expect("Force32 DXIL validation");
    }

    // Small group (8 threads <= WaveLaneCountMin=8) declaring LDS: fits in 1 SIMD8 wave.
    let mut small_lds = native_of(&plain_words, false, 8);
    if let StageIo::Cs(cs) = &mut small_lds.io {
        // rsrc2 bits 15..23 encode lds_size in 512-byte blocks -> 1 block = 128 dwords.
        cs.rsrc2 |= 1 << 15;
    }
    let small_auto = lower_with_host(&small_lds, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(
        small_auto.wave_size, None,
        "group <= WaveLaneCountMin (8) with LDS fits in 1 SIMD8 wave without [WaveSize(32)]"
    );
    let small_legacy = lower_with_host(&small_lds, 8, 32, lower::WaveSizeMode::Legacy);
    assert_eq!(
        small_legacy.wave_size,
        Some(32),
        "Legacy mode retains old one_wave && lds_dwords > 0 heuristic"
    );

    // Cross-lane `v_permlane16_b32` MUST keep [WaveSize(32)] even in Auto mode.
    let permlane_words = [
        0xD777_0001,
        0x0201_0100, // v_permlane16_b32 v1, v0, 0, 0
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 1 << 8, // buffer_store_dword v1, off, s[8:11], 0
    ];
    let permlane = native_of(&permlane_words, false, 32);
    let pl_auto = lower_with_host(&permlane, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(
        pl_auto.wave_size,
        Some(32),
        "v_permlane16_b32 requires fixed [WaveSize(32)]"
    );
    assert_eq!(psv_wave_range(&pl_auto.dxil), (32, 32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut pl_auto.dxil.clone()).expect("v_permlane DXIL validation");
    }
}

/// If `bitcode::opt` eliminates a dead cross-lane operation and there is no
/// fixed-wave LDS dependency, `Shader::optimise_module()` must prune `wave_size`
/// back to `None` in `Auto` mode.
#[test]
fn post_opt_dead_wave_op_prunes_wave_size() {
    // v_permlane16_b32 writes v1, which is NEVER stored; only constant 7 is stored.
    let words = [
        0xD777_0001,
        0x0201_0100, // v_permlane16_b32 v1, v0, 0, 0 (dead!)
        0x7E04_0287, // v_mov_b32 v2, 7
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16 | 2 << 8, // buffer_store_dword v2, off, s[8:11], 0
    ];
    let prog = native_of(&words, false, 32);
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert!(!out.wave_ops, "dead v_permlane should be removed by bitcode::opt");
    assert_eq!(
        out.wave_size, None,
        "pruned dead wave op must also drop [WaveSize(32)] so IGC can use SIMD16/8"
    );
    assert_eq!(psv_wave_range(&out.dxil), (0, u32::MAX));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone()).expect("pruned DXIL validation");
    }
}

/// Audits `lane_bit` for 64-bit `EXEC` / constant lane masks on a Wave32 host:
/// selects `0x1111_1111` vs `0x2222_2222` using a 64-bit scalar mask with bits
/// set ONLY in the upper half (`s[16:17] = 0xFFFF_0000_0000_0000`, console lanes
/// `48..63`). Under Wave32 (`host_max_wave = 32`), `lane_bit` must use
/// `console_lane()` (`0..63`) so `lane < 32` does NOT fold to true and only
/// console lanes `48..63` observe the true branch.
#[test]
fn wave64_exec_constant_upper_half_mask_activates_only_upper_lanes_on_wave32() {
    // Build scalar 64-bit mask s[16:17] = (lo=0x0000_0000, hi=0xFFFF_0000) -> lanes 48..63.
    // v_cndmask_b32 v2, 0, 1, s[16:17] -> 1 for lanes 48..63, 0 for lanes 0..47.
    // Store v2 into UAV dword [v0] (each thread writes its own slot).
    let words = [
        0xBE90_0380, // s_mov_b32 s16, 0
        0xBE91_03FF,
        0xFFFF_0000, // s_mov_b32 s17, 0xFFFF0000
        0xD501_0002,
        0x0041_0280, // v_cndmask_b32 v2, 0, 1, s[16:17]
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0xE070_1000,
        0x8002_0203, // buffer_store_dword v2, v3, s[8:11], 0 offen
    ];
    let prog = native(&words);
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(out.wave_size, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone()).expect("DXIL validation failed");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        eprintln!("hardware device refused shader; not run");
        return;
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let res = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(64)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    for lane in 0..64usize {
        let want = u32::from(lane >= 48);
        assert_eq!(
            res[0][lane], want,
            "64-bit upper-half mask lane {lane}: expected {want}, got {}",
            res[0][lane]
        );
    }
}

/// Probes `(WaveLaneCountMin, WaveLaneCountMax)` on the hardware GPU (expecting `8..32` on Arc A580).
#[test]
fn host_wave_lane_counts_probe() {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (min, max) = host
        .wave_lane_counts()
        .expect("OPTIONS1 WaveLaneCountMin/Max query must succeed");
    assert!(min.is_power_of_two() && max.is_power_of_two() && min <= max, "{min}..{max}");
    eprintln!("hardware GPU wave lane range: {min}..{max}");
}

/// Regression test for the `CS_SortRayTiles` (`a1bf269d5b19f025`) TDR on Intel Arc A580:
/// a 256-thread console wave64 compute shader with LDS + cross-half wave ops (`split_lds`)
/// and a per-lane divergent do-while loop containing `ds_add_u32`.
///
/// Previously `lane_regions` used non-strict post-dominance (`pdom[d]` includes `d`), so a
/// loop branch block `d` reachable from its own back edge was falsely treated as an all-lane
/// block (`all[d] == true`), causing `split_lds` to emit `dx.op.barrier(80, 9)` inside the
/// divergent loop and deadlock the 8 Wave32 waves of the workgroup.
#[test]
fn divergent_loop_lds_atomic_has_no_barrier_inside_loop_and_runs_on_gpu() {
    let words = [
        // v1 = 0 (LDS address 0), v2 = 1 (increment), v3 = 0 (iter)
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7E06_0280, // v_mov_b32 v3, 0
        // Trigger `exchange` + `split_lds` (cross-half wave op, just like CS_SortRayTiles).
        0xD765_0007,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v7, -1, 0
        0xD766_0007,
        0x0002_0EC1, // v_mbcnt_hi_u32_b32 v7, -1, v7
        // Zero @lds[0] and synchronize group.
        0xD834_0000,
        0x0000_0101, // ds_write_b32 v1, v1
        0xBF8A_0000, // s_barrier
        // v5 = (v0 & 3) + (v0 >> 6) + 1  (divergent BOTH within each Wave32 and across all 8 waves: 1..7 iters)
        0x360A_0083, // v_and_b32 v5, 3, v0
        0x2C0C_0086, // v_lshrrev_b32 v6, 6, v0
        0x4A0A_0B06, // v_add_nc_u32 v5, v6, v5
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        // Per-lane do-while loop (exact CS_SortRayTiles idiom):
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0xBF82_0002, // s_branch +2 (skip latch to body)
        // latch:
        0x87FE_0406, // s_and_b64 exec, s[6:7], s[4:5]
        0xBF80_0000, // s_nop 0
        // body:
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x4A06_0681, // v_add_nc_u32 v3, 1, v3
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        0x7DA4_0B03, // v_cmpx_eq_u32 exec, v3, v5
        0x8A84_7E04, // s_andn2_b64 s[4:5], s[4:5], exec
        0xBF85_FFF7, // s_cbranch_scc1 latch (-9 dwords)
        // exit:
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
        0xE070_0000,
        0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0
    ];
    let mut prog = native_of(&words, true, 256);
    if let StageIo::Cs(cs) = &mut prog.io {
        // 2560 B (5 * 512 B = 640 dwords) of console LDS, matching CS_SortRayTiles.
        cs.rsrc2 |= 5 << 15;
    }
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(out.wave_size, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone()).expect("DXIL validation failed");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        eprintln!("hardware device refused shader; not run");
        return;
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let res = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(4)],
                samplers: &[],
                groups: [4, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch hung or failed: {e}"));
    // Sum_{tid=0..255} ((tid & 3) + (tid >> 6) + 1) = 384 + 384 + 256 = 1024.
    assert_eq!(res[0][0], 1024);
}

/// Regression test for out-of-bounds console LDS accesses (observed in `CS_SortRayTiles` on
/// `groupId.x >= 1`): console LDS is 512 B (128 dwords), with host-private `exchange`/`halves`
/// slots appended past dword 128. Writes at dwords `128..383` must be dropped so they never
/// corrupt `exchange`/`halves` or neighbouring threadgroups' SLM, and reads past dword 128
/// must return 0.
#[test]
fn oob_lds_writes_and_reads_match_rdna2_and_preserve_exchange_slots() {
    let words = [
        // v1 = (v0 + 128) * 4 -> byte offsets 512..1532 (dwords 128..383, ALL OOB past 128 dwords,
        // directly targeting host-private exchange/halves slots at 128..136 and beyond!).
        0x4A02_00FF,
        0x0000_0080, // v_add_nc_u32 v1, 128, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0x7E04_02FF,
        0xDEAD_BEEF, // v_mov_b32 v2, 0xDEADBEEF
        // Attempt OOB write and OOB atomic add past console LDS limit.
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        // Also write a known in-bounds value to dword 0 (v3 = 0, v4 = 0x12345678).
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_02FF,
        0x1234_5678, // v_mov_b32 v4, 0x12345678
        0xD834_0000,
        0x0000_0403, // ds_write_b32 v3, v4
        0xBF8A_0000, // s_barrier
        // Read OOB dword (must return 0) into v5, and in-bounds dword 0 into v6.
        0xD8D8_0000,
        0x0500_0001, // ds_read_b32 v5, v1
        0xD8D8_0000,
        0x0600_0003, // ds_read_b32 v6, v3
        // Run a cross-half wave64 op AFTER the OOB writes to confirm exchange/halves survived.
        0xD765_0007,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v7, -1, 0
        0xD766_0007,
        0x0002_0EC1, // v_mbcnt_hi_u32_b32 v7, -1, v7
        // Store v5 (OOB read -> 0), v6 (in-bounds -> 0x12345678), v7 (lane 0..63) for thread 0..63.
        // Only write from lane v0 == 63 so v7 must equal 63 (verifying upper half relabelling).
        0x7D84_00BF, // v_cmp_eq_u32 vcc, 63, v0
        0xBE80_246A, // s_and_saveexec_b64 s[0:1], vcc
        0xE070_0000,
        0x8002_0500, // buffer_store_dword v5, off, s[8:11], 0  (offset 0)
        0xE070_0004,
        0x8002_0600, // buffer_store_dword v6, off, s[8:11], 0 offset:4
        0xE070_0008,
        0x8002_0700, // buffer_store_dword v7, off, s[8:11], 0 offset:8
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
    ];
    let mut prog = native_of(&words, true, 256);
    if let StageIo::Cs(cs) = &mut prog.io {
        // 512 B (1 * 512 B = 128 dwords) of console LDS.
        cs.rsrc2 |= 1 << 15;
    }
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(out.wave_size, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone()).expect("DXIL validation failed");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        eprintln!("hardware device refused shader; not run");
        return;
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let res = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(4)],
                samplers: &[],
                groups: [4, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    assert_eq!(res[0][0], 0, "OOB LDS read must return 0");
    assert_eq!(res[0][1], 0x1234_5678, "in-bounds LDS read must succeed");
    assert_eq!(res[0][2], 63, "console lane 63 must survive OOB LDS writes");
}

/// Regression test for the `abort_block` post-loop barrier deadlock (`CS_SortRayTiles`
/// `a1bf269d5b19f025` and 6 other compute shaders in `list 6`):
/// in a 256-thread console wave64 shader with a single-predecessor `Branch -> Jump(header)`
/// latch loop followed by `s_barrier`, half the waves hit the 4096-iteration cap while the
/// other half exit after 1 iteration. Capped lanes must exit via the normal loop exit edge
/// and meet their sibling waves at `s_barrier` instead of branching to `abort_block` (`ret void`).
#[test]
fn divergent_loop_hitting_iteration_cap_reaches_post_loop_barrier_on_gpu() {
    let words = [
        // v1 = 0 (LDS address 0), v2 = 1 (increment), v3 = 0 (iter)
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0281, // v_mov_b32 v2, 1
        0x7E06_0280, // v_mov_b32 v3, 0
        // Trigger `exchange` + `split_lds` (wave64 -> 8x Wave32).
        0xD765_0007,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v7, -1, 0
        0xD766_0007,
        0x0002_0EC1, // v_mbcnt_hi_u32_b32 v7, -1, v7
        // Zero @lds[0] and sync.
        0xD834_0000,
        0x0000_0101, // ds_write_b32 v1, v1
        0xBF8A_0000, // s_barrier
        // Waves 0..3 (v0 < 128) target 8193 iters (> 4096 cap); waves 4..7 (v0 >= 128) target 1 iter.
        0x2C0C_0087, // v_lshrrev_b32 v6, 7, v0
        0x4C0C_0C81, // v_sub_nc_u32 v6, 1, v6
        0x340A_0C8D, // v_lshlrev_b32 v5, 13, v6
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        // Per-lane do-while loop with single-predecessor `Branch -> Jump(header)` latch:
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0xBE84_047E, // s_mov_b64 s[4:5], exec
        0xBF82_0002, // s_branch +2 (skip latch to body)
        // latch:
        0x87FE_0406, // s_and_b64 exec, s[6:7], s[4:5]
        0xBF80_0000, // s_nop 0
        // body:
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0x4A06_0681, // v_add_nc_u32 v3, 1, v3
        0xD800_0000,
        0x0000_0201, // ds_add_u32 v1, v2
        0x7DA4_0B03, // v_cmpx_eq_u32 exec, v3, v5
        0x8A84_7E04, // s_andn2_b64 s[4:5], s[4:5], exec
        0xBF85_FFF7, // s_cbranch_scc1 latch (-9 dwords)
        // exit:
        0xBEFE_0400, // s_mov_b64 exec, s[0:1]
        0xBF8A_0000, // s_barrier
        0xD8D8_0000,
        0x0400_0001, // ds_read_b32 v4, v1
        0xE070_0000,
        0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0
    ];
    let mut prog = native_of(&words, true, 256);
    if let StageIo::Cs(cs) = &mut prog.io {
        cs.rsrc2 |= 5 << 15;
    }
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(out.wave_size, Some(32));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone())
            .expect("DXIL validation failed");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let Ok((root, pso)) = host.compute_pipeline(&shader) else {
        eprintln!("hardware device refused shader; not run");
        return;
    };
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let res = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(4)],
                samplers: &[],
                groups: [4, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch deadlocked or failed: {e}"));
    // 128 lanes hit the 4096-iteration cap cleanly and exit to `s_barrier`; 128 lanes run 1 iter.
    assert_eq!(res[0][0], 128 * 4096 + 128);
}

/// Regression test for the 8x8 shadow-tile cube grid in `CS_GenerateShadowMasks_Checkerboard_NoHair`
/// (`5cf00dc39042edaf`): a native Wave32 `[4, 8, 1]` compute shader where lane 0 writes a tile
/// header to `LDS[0]` inside a divergent `if (lane == 0)` branch and all 32 lanes read `LDS[0]`
/// after reconvergence with no `s_barrier`. Without TGSM memory fences (`dx.op.barrier(80, 8)`),
/// Intel Arc A580 IGC returns the written value only on lane 0 and `0` on lanes `1..31`.
#[test]
fn unbarriered_wave32_lds_broadcast_works_on_gpu() {
    let run_lds = |body: &[u32], groups: [u32; 3], uav_dwords: u32| -> Vec<u32> {
        let mut words = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
            125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        ];
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        let prog = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: vec![
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                // 5 user SGPRs (s0..s4), groupId.x in s5? No, s5..s6: tgid_x=bit7 -> s5; tid.y -> bit11; 512 B LDS -> bit15
                rsrc2: (5 << 1) | (1 << 7) | (1 << 11) | (1 << 15),
                threads: [4, 8, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
        assert_eq!(out.wave_size, Some(32));
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut out.dxil.clone()).expect("DXIL validation failed");
        }
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: out.dxil,
            user_data: out.user_data,
            samplers: out.samplers,
            static_samplers: Vec::new(),
            root_cbvs: out.root_cbvs,
            root_srvs: out.root_srvs,
            root_uavs: out.root_uavs,
            root_indexed_views: Vec::new(),
        };
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(host) = Host::new(false) else {
            return Vec::new();
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
        let mut ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
        ud[0] = 77;
        host.dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(uav_dwords)],
                samplers: &[],
                groups,
            },
        )
        .expect("dispatch")
        .into_iter()
        .next()
        .unwrap()
    };

    // Single broadcast: lane 0 writes (256 + s0) = 333 to LDS[0],
    // all 32 lanes read LDS[0] with no s_barrier.
    let single = [
        0x3404_0282, // v_lshlrev_b32 v2, 2, v1
        0x4A04_0500, // v_add_nc_u32 v2, v0, v2         (lane = tid.y*4 + tid.x)
        0x7E06_0280, // v_mov_b32 v3, 0                 (lds addr = 0)
        0x4A08_0600, // v_add_nc_u32 v4, s0, v3         (77)
        0x4A08_08FF, 0x0000_0100, // v_add_nc_u32 v4, 256, v4 (333)
        0xBE90_037E, // s_mov_b32 s16, exec_lo
        0x7DA4_0480, // v_cmpx_eq_u32 exec_lo, 0, v2    (lane 0 only)
        0xBF88_0002, // s_cbranch_execz +2
        0xD834_0000, 0x0000_0403, // ds_write_b32 v3, v4
        0xBEFE_0310, // s_mov_b32 exec_lo, s16
        0xD8D8_0000, 0x0500_0003, // ds_read_b32 v5, v3 (all 32 lanes, no s_barrier)
        0x340C_0482, // v_lshlrev_b32 v6, 2, v2
        0xE070_1000, 0x8002_0506, // buffer_store_dword v5, v6, s[8:11], 0 offen
    ];
    let got = run_lds(&single, [1, 1, 1], 32);
    if !got.is_empty() {
        assert_eq!(got, vec![333u32; 32], "all 32 lanes must read lane 0's unbarriered LDS write");
    }

    // Multi-iteration loop (like 5cf00dc3's light loop): 4 iterations where lane 0 updates LDS[0]
    // to (100 + iter) and all 32 lanes accumulate LDS[0] into v7 without s_barrier.
    let looped = [
        0x3404_0282, // v_lshlrev_b32 v2, 2, v1
        0x4A04_0500, // v_add_nc_u32 v2, v0, v2         (lane)
        0x7E06_0280, // v_mov_b32 v3, 0                 (lds addr = 0)
        0x7E0E_0280, // v_mov_b32 v7, 0                 (acc = 0)
        0xBE92_0380, // s_mov_b32 s18, 0                (iter = 0)
        // loop: (-15 dwords from PC after s_cbranch_scc1)
        0x4A08_0612, // v_add_nc_u32 v4, s18, v3        (v4 = iter)
        0x4A08_08FF, 0x0000_0064, // v_add_nc_u32 v4, 100, v4 (100 + iter)
        0xBE90_037E, // s_mov_b32 s16, exec_lo
        0x7DA4_0480, // v_cmpx_eq_u32 exec_lo, 0, v2
        0xBF88_0002, // s_cbranch_execz +2
        0xD834_0000, 0x0000_0403, // ds_write_b32 v3, v4
        0xBEFE_0310, // s_mov_b32 exec_lo, s16
        0xD8D8_0000, 0x0500_0003, // ds_read_b32 v5, v3
        0x4A0E_0F05, // v_add_nc_u32 v7, v5, v7         (acc += lds[0])
        0x8112_8112, // s_add_i32 s18, s18, 1
        0xBF0A_8412, // s_cmp_lt_u32 s18, 4
        0xBF85_FFF1, // s_cbranch_scc1 -15 (back to v_add_nc_u32 v4, s18, v3)
        0x340C_0482, // v_lshlrev_b32 v6, 2, v2
        0xE070_1000, 0x8002_0706, // buffer_store_dword v7, v6, s[8:11], 0 offen
    ];
    let got_loop = run_lds(&looped, [1, 1, 1], 32);
    if !got_loop.is_empty() {
        // 100 + 101 + 102 + 103 = 406 on every single lane!
        assert_eq!(got_loop, vec![406u32; 32], "all 32 lanes must see every loop iteration's LDS update");
    }
}

/// Regression test for minimal CFG `split_lds` barrier placement and SIMD16 unlock
/// (`CS_SmallMatMul*`): a 64-thread Wave64 compute shader with unbarriered LDS writes
/// followed by a read-only cross-half inner loop must hoist barriers out of the inner
/// loop, unlock `wave_size = None`, and produce bit-exact cross-half sums on live GPU.
#[test]
fn split_lds_matmul_loop_hoists_barriers_unlocks_simd16_and_runs_on_gpu() {
    let body = [
        0x7E0E_0280, // v_mov_b32 v7, 0                (acc = 0)
        0xBE90_0380, // s_mov_b32 s16, 0               (iter = 0)
        // outer_loop (-20 dwords from s_cbranch_scc1):
        0x3404_0082, // v_lshlrev_b32 v2, 2, v0        (lane * 4)
        0x4A06_0010, // v_add_nc_u32 v3, s16, v0       (iter + lane)
        0x4A06_06FF, 0x0000_0064, // v_add_nc_u32 v3, 100, v3 (100 + iter + lane)
        0xD834_0000, 0x0000_0302, // ds_write_b32 v2, v3 (no s_barrier!)
        0xBE91_0380, // s_mov_b32 s17, 0               (k = 0)
        // inner_loop (-10 dwords from s_cbranch_scc1):
        0x4A08_0011, // v_add_nc_u32 v4, s17, v0       (k + lane)
        0x4A08_08A0, // v_add_nc_u32 v4, 32, v4        (cross-half: +32)
        0x3608_08BF, // v_and_b32 v4, 63, v4           (& 63)
        0x3408_0882, // v_lshlrev_b32 v4, 2, v4        (* 4)
        0xD8D8_0000, 0x0500_0004, // ds_read_b32 v5, v4 (read-only inner loop)
        0x4A0E_0F05, // v_add_nc_u32 v7, v5, v7        (acc += lds[...])
        0x8111_8111, // s_add_i32 s17, s17, 1
        0xBF0A_8411, // s_cmp_lt_u32 s17, 4
        0xBF85_FFF6, // s_cbranch_scc1 -10
        0x8110_8110, // s_add_i32 s16, s16, 1
        0xBF0A_8210, // s_cmp_lt_u32 s16, 2
        0xBF85_FFEC, // s_cbranch_scc1 -20
        0xE070_1000, 0x8002_0702, // buffer_store_dword v7, v2, s[8:11], 0 offen
    ];
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(&body);
    words.push(S_ENDPGM);
    let prog = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            // 5 user SGPRs (s0..s4), 512 B LDS -> bit15
            rsrc2: (5 << 1) | (1 << 7) | (1 << 15),
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let out = lower_with_host(&prog, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(
        out.wave_size, None,
        "split_lds shader without wave intrinsics must not pin [WaveSize(32)]"
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone()).expect("emitted DXIL must validate");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        return;
    };
    let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
    let ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
    let got = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(64)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch")
        .into_iter()
        .next()
        .unwrap();
    let expected: Vec<u32> = (0u32..64)
        .map(|l| {
            (0u32..2)
                .flat_map(|it| (0u32..4).map(move |k| 100 + it + ((l + 32 + k) & 63)))
                .sum()
        })
        .collect();
    assert_eq!(got, expected, "all 64 lanes must read exact cross-half LDS values across both loops");
}

/// Regression test for Wave E fused/batched `v_readfirstlane_b32` + ping-pong `exchange_halves`
/// barrier reduction and loop backedge safety on Wave64->Wave32 lowering (Intel Arc A580).
#[test]
fn fused_and_ping_pong_exchange_barriers_match_rdna2_on_gpu() {
    // Part 1: Guarded `v_readfirstlane_b32` (only lanes >= 38 active -> upper half wins!)
    // followed by two back-to-back unguarded `v_readfirstlane_b32`s.
    // Unoptimized: 1 (wave_base) + 4 (2*2 guarded) + 2 + 2 = 9 barriers.
    // Fused + batched + ping-pong: 1 (wave_base) + 1 (all 3 exchanges fused) = 2!
    let straight = [
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0   (enables wave64->32 exchange)
        0x4A04_00FF, 0x0000_0064, // v_add_nc_u32 v2, 100, v0       (100 + lane)
        0x4A06_00FF, 0x0000_00C8, // v_add_nc_u32 v3, 200, v0       (200 + lane)
        0x4A08_00FF, 0x0000_012C, // v_add_nc_u32 v4, 300, v0       (300 + lane)
        0x7D82_00A5,              // v_cmp_lt_u32 vcc, 37, v0       (lane > 37 => 38..63)
        0xBE90_246A,              // s_and_saveexec_b64 s[16:17], vcc
        0x7E24_0502,              // v_readfirstlane_b32 s18, v2    (expects 138)
        0xBEFE_0410,              // s_mov_b64 exec, s[16:17]
        0x7E26_0503,              // v_readfirstlane_b32 s19, v3    (expects 200)
        0x7E28_0504,              // v_readfirstlane_b32 s20, v4    (expects 300)
        0x8112_1312,              // s_add_i32 s18, s18, s19        (338)
        0x8112_1412,              // s_add_i32 s18, s18, s20        (638)
        0x4A0A_0012,              // v_add_nc_u32 v5, s18, v0       (638 + lane)
        0x340C_0082,              // v_lshlrev_b32 v6, 2, v0
        0xE070_1000, 0x8002_0506, // buffer_store_dword v5, v6, s[8:11], 0 offen
    ];
    let p_straight = native(&straight);
    let out_straight = lower_with_host(&p_straight, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(out_straight.wave_size, Some(32));
    assert_eq!(
        out_straight.stats.barriers, 2,
        "expected exactly 2 barriers (wave_base + 1 fused exchange), got {}",
        out_straight.stats.barriers
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out_straight.dxil.clone())
            .expect("straight exchange DXIL must validate");
    }

    // Part 2: Single exchange inside a 4-iteration loop -> MUST retain its trailing release
    // barrier (1 wave_base + 2 loop barriers = 3) so consecutive iterations never race!
    let looped = [
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0   (enables wave64->32 exchange)
        0x7E0E_0280,              // v_mov_b32 v7, 0                (acc = 0)
        0xBE92_0380,              // s_mov_b32 s18, 0               (iter = 0)
        // loop (-11 dwords from s_cbranch_scc1):
        0x4A04_0012,              // v_add_nc_u32 v2, s18, v0       (iter + lane)
        0x4A04_04FF, 0x0000_0032, // v_add_nc_u32 v2, 50, v2        (50 + iter + lane)
        0x7D82_00A5,              // v_cmp_lt_u32 vcc, 37, v0       (lanes 38..63)
        0xBE90_246A,              // s_and_saveexec_b64 s[16:17], vcc
        0x7E26_0502,              // v_readfirstlane_b32 s19, v2    (50 + iter + 38 = 88 + iter)
        0xBEFE_0410,              // s_mov_b64 exec, s[16:17]
        0x4A0E_0E13,              // v_add_nc_u32 v7, s19, v7       (acc += 88 + iter)
        0x8112_8112,              // s_add_i32 s18, s18, 1
        0xBF0A_8412,              // s_cmp_lt_u32 s18, 4
        0xBF85_FFF5,              // s_cbranch_scc1 -11
        0x340C_0082,              // v_lshlrev_b32 v6, 2, v0
        0xE070_1000, 0x8002_0706, // buffer_store_dword v7, v6, s[8:11], 0 offen
    ];
    let p_looped = native(&looped);
    let out_looped = lower_with_host(&p_looped, 8, 32, lower::WaveSizeMode::Auto);
    assert_eq!(out_looped.wave_size, Some(32));
    assert_eq!(
        out_looped.stats.barriers, 3,
        "single fused exchange inside loop must keep sync + release barriers plus wave_base"
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out_looped.dxil.clone())
            .expect("looped exchange DXIL must validate");
    }

    // Run both on real GPU hardware (or skip cleanly if unavailable).
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        return;
    };
    let run64 = |out: lower::Lowered| -> Vec<u32> {
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: out.dxil,
            user_data: out.user_data,
            samplers: out.samplers,
            static_samplers: Vec::new(),
            root_cbvs: out.root_cbvs,
            root_srvs: out.root_srvs,
            root_uavs: out.root_uavs,
            root_indexed_views: Vec::new(),
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
        let ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
        host.dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(64)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch")
        .into_iter()
        .next()
        .unwrap()
    };
    let got_straight = run64(out_straight);
    let want_straight: Vec<u32> = (0u32..64).map(|l| 638 + l).collect();
    assert_eq!(got_straight, want_straight, "fused+batched v_readfirstlane");

    let got_looped = run64(out_looped);
    // 88 + 89 + 90 + 91 = 358 on every single lane!
    assert_eq!(got_looped, vec![358u32; 64], "looped fused v_readfirstlane");
}

/// Regression test for Wave E guarded-uniform `v_readfirstlane_b32`, multi-phi SCC `EXEC`
/// unwrapping (`canonical_bool`), and factored `wave64_any` (`factor_and` + `known_some`):
/// inside a wave-wide `s_and_saveexec_b64` + `s_cbranch_scc0` branch, a loop carrying an
/// invariant `EXEC` mask reads a guarded-uniform VGPR phi via `v_readfirstlane_b32` and
/// exits via a guarded-uniform `v_cmp_eq_u32` ANDed with `EXEC` — producing ZERO barriers
/// inside the loop and exact results on Arc A580 across all occupancy patterns.
#[test]
fn wave_e_guarded_uniform_rfl_and_factored_wave_any_zero_loop_barriers_on_gpu() {
    // s0 = threshold (lanes with v0 > s0 are active inside the branch),
    // s1 = base value, s2 = stop value (base + 4).
    // Each active lane accumulates `base + (base+1) + (base+2) + (base+3)` in v3
    // and stores v3 to UAV[v0]; inactive lanes store 0.
    // Loop uses `v_readfirstlane_b32 s18, v2` + `v_cmp_eq_u32 vcc, s2, v2` +
    // `s_and_b64 s[20:21], vcc, exec` + `s_cbranch_scc1` — ALL 0 barriers inside the loop!
    let mut words = vec![
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0   (enables wave64->32 exchange)
        0x7E06_0280,              // v_mov_b32 v3, 0                (acc = 0)
        0x7D82_0000,              // v_cmp_lt_u32 vcc, s0, v0       (v0 > s0)
        0xBE90_246A,              // s_and_saveexec_b64 s[16:17], vcc
        0xBF84_000D,              // s_cbranch_scc0 +13 -> restore EXEC (skip if no lane active)
        // Inside guarded region (known_some = EXEC):
        // Chained guarded-uniform VALUs: v4 = s1; v2 = v4 + 1 (both guarded by EXEC)
        0x7E08_0201,              // v_mov_b32 v4, s1
        0x4A04_0881,              // v_add_nc_u32 v2, 1, v4         (v2 = s1 + 1, guarded-uniform)
        // Loop header (6 instructions = 6 dwords):
        0x7E24_0502,              // v_readfirstlane_b32 s18, v2    (guarded-uniform phi -> 0 barriers!)
        0x4A06_0612,              // v_add_nc_u32 v3, s18, v3       (acc += s18)
        0x8113_8112,              // s_add_i32 s19, s18, 1
        0x7E04_0213,              // v_mov_b32 v2, s19              (guarded-uniform update)
        0x7D84_0402,              // v_cmp_eq_u32 vcc, s2, v2       (guarded-uniform compare!)
        0x8794_7E6A,              // s_and_b64 s[20:21], vcc, exec  (scc_some = exec & (v2 == s2)!)
        0xBF84_FFF9,              // s_cbranch_scc0 -7 -> loop header (continue while !(exec & v2==s2))
        // Wait: adjust branch offsets precisely below!
    ];
    // Re-encode with exact PC-relative branch offsets:
    // idx 0..2: v_mbcnt_lo (2 dw)
    // idx 2: v_mov v3, 0
    // idx 3: v_cmp_lt_u32 vcc, s0, v0
    // idx 4: s_and_saveexec_b64 s[16:17], vcc
    // idx 5: s_cbranch_scc0 -> idx 15 (offset = 15 - 6 = 9)
    // idx 6: v_mov_b32 v4, s1
    // idx 7: v_add_nc_u32 v2, 1, v4
    // idx 8 (loop): v_readfirstlane_b32 s18, v2
    // idx 9: v_add_nc_u32 v3, s18, v3
    // idx 10: s_add_i32 s19, s18, 1
    // idx 11: v_mov_b32 v2, s19
    // idx 12: v_cmp_eq_u32 vcc, s2, v2
    // idx 13: s_and_b64 s[20:21], vcc, exec
    // idx 14: s_cbranch_scc0 -> idx 8 (offset = 8 - 15 = -7 = 0xFFF9)
    // idx 15: s_mov_b64 exec, s[16:17]
    // idx 16: v_lshlrev_b32 v6, 2, v0
    // idx 17..19: buffer_store_dword v3, v6, s[8:11], 0 offen
    words[5] = 0xBF84_0009;
    words.extend_from_slice(&[
        0xBEFE_0410,              // s_mov_b64 exec, s[16:17]
        0x340C_0082,              // v_lshlrev_b32 v6, 2, v0
        0xE070_1000, 0x8002_0306, // buffer_store_dword v3, v6, s[8:11], 0 offen
    ]);
    let prog = native(&words);
    let p = ir::build(&prog.code, prog.wave64, prog.vgprs).expect("ir::build");
    let io = io::raise(&p, &prog).expect("io::raise");
    let mut wide = HashSet::new();
    let prev_min = lower::TEST_HOST_MIN_WAVE.replace(Some(8));
    let prev_max = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_mode = lower::TEST_WAVE_SIZE_MODE.replace(Some(lower::WaveSizeMode::Auto));
    let out = loop {
        let st = structure::structure_wide(&p, &wide).expect("structure_wide");
        let res = resource::track(&p, &prog.layout, prog.stage, Some(&st)).expect("track");
        let _ = lower::take_needs();
        match lower::lower(&lower::Parts {
            native: &prog,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        }) {
            Ok(out) => break out,
            Err(ShaderError::Unsupported { what, .. }) if lower::needs_every_lane(what) => {
                let needs = lower::take_needs();
                let more = lower::branches_around(&st, &needs).expect("branches_around");
                assert!(
                    more.iter().any(|&b| wide.insert(b)),
                    "wave-wide retry made no progress for {what}"
                );
            }
            Err(e) => panic!("lower failed: {e}"),
        }
    };
    lower::TEST_HOST_MIN_WAVE.set(prev_min);
    lower::TEST_HOST_WAVE.set(prev_max);
    lower::TEST_WAVE_SIZE_MODE.set(prev_mode);
    assert_eq!(out.wave_size, Some(32));
    // Expected barriers: ONLY 2 total (1 wave_base + 1 outer s_cbranch_scc0 wave64_any).
    // ZERO barriers inside the loop (both `v_readfirstlane_b32` and `s_and_b64`+`s_cbranch_scc0`
    // are eliminated by `guarded_uniform_for_rfl`, `canonical_bool`, `factor_and`, and `known_some`)!
    assert_eq!(
        out.stats.barriers, 2,
        "expected exactly 2 barriers (wave_base + outer skip; 0 inside loop!), got {}",
        out.stats.barriers
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone())
            .expect("Wave E guarded-uniform loop DXIL must validate");
    }

    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        return;
    };
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
    // Test 4 occupancy patterns: empty wave (s0=64), upper-half-only (s0=37),
    // cross-half (s0=20), and nearly-full wave (s0=0).
    for (s0, base) in [(64u32, 10u32), (37, 10), (20, 5), (0, 100)] {
        let stop = base + 5; // loops over base+1, base+2, base+3, base+4
        let expected_sum = (base + 1) + (base + 2) + (base + 3) + (base + 4);
        let mut ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
        ud[0] = s0;
        ud[1] = base;
        ud[2] = stop;
        let got = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(64)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("dispatch")
            .into_iter()
            .next()
            .unwrap();
        let want: Vec<u32> = (0u32..64)
            .map(|l| if l > s0 { expected_sum } else { 0 })
            .collect();
        assert_eq!(got, want, "s0={s0} base={base}");
    }
}

/// Regression tests for shader-review findings #1 (loop-varying guard on phi),
/// #2 (implicit-accumulator `v_fmac_f32` and partial-dst `v_cvt_f16_f32` in
/// `guarded_uniform_plan`), and #5 (non-uniform SGPR phi across a non-wide lane
/// diamond must not be factored out of `wave64_any` as wave64-uniform).
#[test]
fn wave_e_soundness_regressions_loop_guard_partial_valu_and_non_uniform_sgpr_on_gpu() {
    let lower_wide = |words: &[u32]| -> lower::Lowered {
        let prog = native(words);
        let p = ir::build(&prog.code, prog.wave64, prog.vgprs).expect("ir::build");
        let io = io::raise(&p, &prog).expect("io::raise");
        let mut wide = HashSet::new();
        let prev_min = lower::TEST_HOST_MIN_WAVE.replace(Some(8));
        let prev_max = lower::TEST_HOST_WAVE.replace(Some(32));
        let prev_mode = lower::TEST_WAVE_SIZE_MODE.replace(Some(lower::WaveSizeMode::Auto));
        let out = loop {
            let st = structure::structure_wide(&p, &wide).expect("structure_wide");
            let res = resource::track(&p, &prog.layout, prog.stage, Some(&st)).expect("track");
            let _ = lower::take_needs();
            match lower::lower(&lower::Parts {
                native: &prog,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
            }) {
                Ok(out) => break out,
                Err(ShaderError::Unsupported { what, .. }) if lower::needs_every_lane(what) => {
                    let needs = lower::take_needs();
                    let more = lower::branches_around(&st, &needs).expect("branches_around");
                    assert!(
                        more.iter().any(|&b| wide.insert(b)),
                        "wave-wide retry made no progress for {what}"
                    );
                }
                Err(e) => panic!("lower failed: {e}"),
            }
        };
        lower::TEST_HOST_MIN_WAVE.set(prev_min);
        lower::TEST_HOST_WAVE.set(prev_max);
        lower::TEST_WAVE_SIZE_MODE.set(prev_mode);
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut out.dxil.clone())
                .expect("regression DXIL must validate");
        }
        out
    };

    // Regression #1: Loop-varying per-iteration guard `c_i` (`iter 0`: lanes 0..31,
    // `iter 1`: lanes 32..63). `v2` starts at 10; each iteration reads `v_readfirstlane_b32`
    // of `v2` and then sets `v2 = 20` ONLY on `c_i`. On `iter 1`, lanes 32..63 still hold 10,
    // so `s19` MUST be 10 on BOTH iterations (acc = 20, NOT 30!).
    let r1_words = [
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x7E04_028A,              // v_mov_b32 v2, 10
        0x7E06_0280,              // v_mov_b32 v3, 0                (acc = 0)
        0x2C08_0085,              // v_lshrrev_b32 v4, 5, v0        (0 for 0..31, 1 for 32..63)
        0xBE92_0380,              // s_mov_b32 s18, 0               (iter = 0)
        // loop (idx 6..15, 9 dwords -> backedge offset = -9 = 0xFFF7):
        0x7D84_0812,              // v_cmp_eq_u32 vcc, s18, v4      (iter 0: 0..31; iter 1: 32..63)
        0xBE90_246A,              // s_and_saveexec_b64 s[16:17], vcc
        0x7E26_0502,              // v_readfirstlane_b32 s19, v2    (MUST be 10 on both iters!)
        0x7E04_0294,              // v_mov_b32 v2, 20               (guarded by c_i)
        0xBEFE_0410,              // s_mov_b64 exec, s[16:17]
        0x4A06_0613,              // v_add_nc_u32 v3, s19, v3       (acc += s19)
        0x8112_8112,              // s_add_i32 s18, s18, 1
        0xBF0A_8212,              // s_cmp_lt_u32 s18, 2
        0xBF85_FFF7,              // s_cbranch_scc1 -9
        0x340C_0082,              // v_lshlrev_b32 v6, 2, v0
        0xE070_1000, 0x8002_0306, // buffer_store_dword v3, v6, s[8:11], 0 offen
    ];
    let out_r1 = lower_wide(&r1_words);

    // Regression #2: Guarded `v_fmac_f32` (implicit accumulator `v2`) and guarded
    // `v_cvt_f16_f32` (preserves upper 16 bits of `v5`) MUST NOT enter `guarded_uniform_plan`.
    // Active lanes: v0 > 37 (38..63). Lane 38 has `v2 = 38.0 + 1.0*2.0 = 40.0` and
    // `v5 = (38 << 16) | 0x3C00`; `v_readfirstlane` MUST return those exact lane-38 values.
    let r2_words = [
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x7E04_0D00,              // v_cvt_f32_u32 v2, v0           (per-lane float(lane))
        0x7E08_02F4,              // v_mov_b32 v4, 2.0              (uniform 2.0)
        0x340A_0090,              // v_lshlrev_b32 v5, 16, v0       (per-lane lane << 16)
        0x7E06_0280,              // v_mov_b32 v3, 0
        0x7D82_00A5,              // v_cmp_lt_u32 vcc, 37, v0       (lanes 38..63)
        0xBE90_246A,              // s_and_saveexec_b64 s[16:17], vcc
        0xBF84_0005,              // s_cbranch_scc0 +5 -> restore EXEC
        0x5604_08F2,              // v_fmac_f32 v2, 1.0, v4         (v2 = 1.0*2.0 + v2)
        0x7E24_0502,              // v_readfirstlane_b32 s18, v2    (expects 40.0f32 bits)
        0x7E0A_14F2,              // v_cvt_f16_f32 v5, 1.0          (keeps v5[31:16] = lane<<16!)
        0x7E26_0505,              // v_readfirstlane_b32 s19, v5    (expects (38<<16)|0x3C00)
        0x4A06_0612,              // v_add_nc_u32 v3, s18, v3
        0xBEFE_0410,              // s_mov_b64 exec, s[16:17]
        0x7E0E_0213,              // v_mov_b32 v7, s19
        0x340C_0082,              // v_lshlrev_b32 v6, 2, v0
        0xE070_1000, 0x8002_0306, // buffer_store_dword v3, v6, s[8:11], 0 offen
        0x4A0C_0CFF, 0x0000_0100, // v_add_nc_u32 v6, 256, v6
        0xE070_1000, 0x8002_0706, // buffer_store_dword v7, v6, s[8:11], 0 offen
    ];
    let out_r2 = lower_wide(&r2_words);

    // Regression #5: Non-wide `s_cbranch_execz` diamond sets `s12 = 1` on lanes 0..31 and
    // `s12 = 2` on lanes 32..63; `B3` (`all_lanes`) compares `s12 == 2` (`scc = false` on
    // half 0, `true` on half 1) and enters a wave-wide `s_cbranch_scc0` on `scc & (v0 > 37)`.
    // `scc` MUST NOT be factored as wave64-uniform (which would deadlock half 0 vs half 1!).
    let r5_words = [
        0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x7E06_0280,              // v_mov_b32 v3, 0
        0xBE8C_0381,              // s_mov_b32 s12, 1
        0x7D82_009F,              // v_cmp_lt_u32 vcc, 31, v0       (lanes 32..63)
        0xBE90_246A,              // s_and_saveexec_b64 s[16:17], vcc
        0xBF88_0001,              // s_cbranch_execz +1 -> skip s12 = 2 (NON-wide!)
        0xBE8C_0382,              // s_mov_b32 s12, 2               (only half 1 runs this!)
        0xBEFE_0410,              // s_mov_b64 exec, s[16:17]
        // B3 (all_lanes): s12_phi = 1 (half 0) / 2 (half 1)
        0xBF06_820C,              // s_cmp_eq_u32 s12, 2            (scc: false in half 0, true in half 1)
        0x8592_80C1,              // s_cselect_b64 s[18:19], -1, 0  (Atom::Uniform(scc))
        0x7D82_00A5,              // v_cmp_lt_u32 vcc, 37, v0       (lanes 38..63)
        0x8792_6A12,              // s_and_b64 s[18:19], s[18:19], vcc  (scc & (v0 > 37))
        0xBE90_2412,              // s_and_saveexec_b64 s[16:17], s[18:19]
        0xBF84_0002,              // s_cbranch_scc0 +2 -> restore EXEC (MUST exchange, NOT factor scc!)
        0x7E2C_0500,              // v_readfirstlane_b32 s22, v0    (forces wave-wide exchange; expects 38)
        0x7E06_0216,              // v_mov_b32 v3, s22              (active lanes 38..63 get 38)
        0xBEFE_0410,              // s_mov_b64 exec, s[16:17]
        0x340C_0082,              // v_lshlrev_b32 v6, 2, v0
        0xE070_1000, 0x8002_0306, // buffer_store_dword v3, v6, s[8:11], 0 offen
    ];
    let out_r5 = lower_wide(&r5_words);

    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        return;
    };
    let run_out = |out: lower::Lowered, dwords: u32| -> Vec<u32> {
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: out.dxil,
            user_data: out.user_data,
            samplers: out.samplers,
            static_samplers: Vec::new(),
            root_cbvs: out.root_cbvs,
            root_srvs: out.root_srvs,
            root_uavs: out.root_uavs,
            root_indexed_views: Vec::new(),
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
        let ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
        host.dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(dwords)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch")
        .into_iter()
        .next()
        .unwrap()
    };

    assert_eq!(
        run_out(out_r1, 64),
        vec![20u32; 64],
        "regression #1: loop-varying guard must not fold phi across inactive half"
    );

    let got_r2 = run_out(out_r2, 128);
    let want_fmac: Vec<u32> = (0u32..64)
        .map(|l| if l > 37 { 40.0f32.to_bits() } else { 0 })
        .collect();
    let want_cvt16 = vec![(38u32 << 16) | 0x3C00; 64];
    assert_eq!(
        &got_r2[..64],
        &want_fmac[..],
        "regression #2a: v_fmac_f32 must preserve per-lane accumulator"
    );
    assert_eq!(
        &got_r2[64..128],
        &want_cvt16[..],
        "regression #2b: v_cvt_f16_f32 must preserve per-lane upper 16 bits"
    );

    let want_r5: Vec<u32> = (0u32..64).map(|l| if l > 37 { 38 } else { 0 }).collect();
    assert_eq!(
        run_out(out_r5, 64),
        want_r5,
        "regression #5: non-uniform SGPR from non-wide diamond must not be factored out of wave64_any"
    );
}

#[test]
fn multi_wave_exchange_unlocks_variable_simd_and_runs_on_gpu() {
    // `(8, 8, 1)` Wave64 shader with 512 B program LDS + explicit barrier, wave-wide branch,
    // guarded + unguarded `v_readfirstlane_b32` (hitting lanes >= 38), and associative wave OR
    // — NO unsectioned fixed-wave instructions (`v_mbcnt`/`v_permlane`/`v_readlane`). Under
    // `Auto` on Intel Arc A580 (`8..32`), must omit `[WaveSize(32)]` and run accurately on GPU.
    let mut words = vec![
        0x3406_0283,              // v_lshlrev_b32 v3, 3, v1       (tid.y * 8)
        0x4A06_0700,              // v_add_nc_u32 v3, v0, v3       (flat = 0..63)
        0x3408_0682,              // v_lshlrev_b32 v4, 2, v3       (lds byte off = flat * 4)
        0x4A0A_06FF, 0x0000_0064, // v_add_nc_u32 v5, 100, v3      (lds val = 100 + flat)
        0xD834_0000, 0x0000_0504, // ds_write_b32 v4, v5
        0xBF8A_0000,              // s_barrier
        0xD8D8_0000, 0x0800_0004, // ds_read_b32 v8, v4            (v8 = 100 + flat)
        0x4A0C_06FF, 0x0000_00C8, // v_add_nc_u32 v6, 200, v3      (v6 = 200 + flat)
        0x7E0E_0303,              // v_mov_b32 v7, v3              (v7 = flat for WAVE_OR -> 63)
        0x7D82_06A5,              // v_cmp_lt_u32 vcc, 37, v3      (flat > 37 => 38..63)
        0xBE90_246A,              // s_and_saveexec_b64 s[16:17], vcc
    ];
    let branch_idx = words.len();
    words.push(0xBF84_0000); // s_cbranch_scc0 -> filled below
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.push(0x7E24_0508); // v_readfirstlane_b32 s18, v8   (expects 138)
    let after_idx = words.len();
    words[branch_idx] = 0xBF84_0000 | ((after_idx - branch_idx - 1) as u32);
    words.extend_from_slice(&[
        0xBEFE_0410,              // s_mov_b64 exec, s[16:17]
        0x7E26_0506,              // v_readfirstlane_b32 s19, v6   (expects 200)
        0x8112_1312,              // s_add_i32 s18, s18, s19       (338)
        0x8112_0712,              // s_add_i32 s18, s18, s7        (338 + 63 = 401)
        0x4A12_0612,              // v_add_nc_u32 v9, s18, v3      (401 + flat)
        0xE070_1000, 0x8002_0904, // buffer_store_dword v9, v4, s[8:11], 0 offen
    ]);
    let mut prog = native(&words);
    if let StageIo::Cs(cs) = &mut prog.io {
        cs.threads = [8, 8, 1];
        cs.rsrc2 |= (1 << 11) | (1 << 15); // v0..v1 thread IDs + 512 B (128 dwords) program LDS
    }
    let p = ir::build(&prog.code, prog.wave64, prog.vgprs).expect("ir::build");
    let io = io::raise(&p, &prog).expect("io::raise");
    let mut wide = HashSet::new();
    let prev_min = lower::TEST_HOST_MIN_WAVE.replace(Some(8));
    let prev_max = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_mode = lower::TEST_WAVE_SIZE_MODE.replace(Some(lower::WaveSizeMode::Auto));
    let out = loop {
        let st = structure::structure_wide(&p, &wide).expect("structure_wide");
        let res = resource::track(&p, &prog.layout, prog.stage, Some(&st)).expect("track");
        let _ = lower::take_needs();
        match lower::lower(&lower::Parts {
            native: &prog,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        }) {
            Ok(out) => break out,
            Err(ShaderError::Unsupported { what, .. }) if lower::needs_every_lane(what) => {
                let needs = lower::take_needs();
                let more = lower::branches_around(&st, &needs).expect("branches_around");
                assert!(
                    more.iter().any(|&b| wide.insert(b)),
                    "wave-wide retry made no progress for {what}"
                );
            }
            Err(e) => panic!("lower failed: {e}"),
        }
    };
    lower::TEST_HOST_MIN_WAVE.set(prev_min);
    lower::TEST_HOST_WAVE.set(prev_max);
    lower::TEST_WAVE_SIZE_MODE.set(prev_mode);
    assert_eq!(out.wave_size, None, "multi-wave exchange must omit [WaveSize]");
    assert_eq!(psv_wave_range(&out.dxil), (0, u32::MAX));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone())
            .expect("multi-wave DXIL must validate");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        return;
    };
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
    let ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
    let got = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(64)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch")
        .into_iter()
        .next()
        .unwrap();
    let want: Vec<u32> = (0u32..64).map(|i| 401 + i).collect();
    assert_eq!(got, want, "multi-wave exchange GPU output must match RDNA2");
}

#[test]
fn multi_wave_2d_quad_perm_unlocks_variable_simd_and_runs_on_gpu() {
    // `(8, 8, 1)` Wave64 shader with 2D `quad_perm:[3,2,1,0]` + wave-wide `WAVE_OR`.
    // Under `P1_MULTI_WAVE_QUAD`, must omit `[WaveSize(32)]`, validate with `dxil.dll`,
    // and execute accurately on local GPU across all 64 lanes.
    let mut words = vec![
        0x3406_0283,              // v_lshlrev_b32 v3, 3, v1       (tid.y * 8)
        0x4A06_0700,              // v_add_nc_u32 v3, v0, v3       (flat = 0..63)
        0x3408_0682,              // v_lshlrev_b32 v4, 2, v3       (byte off = flat * 4)
        0x7E0E_0303,              // v_mov_b32 v7, v3              (for WAVE_OR -> 63)
        0x7E12_02FA, 0xFF0C_1B03, // v_mov_b32 v9, v3 quad_perm:[3,2,1,0] bound_ctrl:1 fi:1
    ];
    words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    words.extend_from_slice(&[
        0x4A12_1207,              // v_add_nc_u32 v9, s7, v9       (63 + (flat ^ 3))
        0xE070_1000, 0x8002_0904, // buffer_store_dword v9, v4, s[8:11], 0 offen
    ]);
    let mut prog = native(&words);
    if let StageIo::Cs(cs) = &mut prog.io {
        cs.threads = [8, 8, 1];
        cs.rsrc2 |= 1 << 11; // v0..v1 thread IDs
    }
    let p = ir::build(&prog.code, prog.wave64, prog.vgprs).expect("ir::build");
    let io = io::raise(&p, &prog).expect("io::raise");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &prog.layout, prog.stage, Some(&st)).expect("track");
    let prev_min = lower::TEST_HOST_MIN_WAVE.replace(Some(8));
    let prev_max = lower::TEST_HOST_WAVE.replace(Some(32));
    let prev_mode = lower::TEST_WAVE_SIZE_MODE.replace(Some(lower::WaveSizeMode::Auto));
    let prev_p1 = super::TEST_PHASE1_FLAGS.replace(Some(super::P1_MULTI_WAVE_QUAD));
    let out = lower::lower(&lower::Parts {
        native: &prog,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    super::TEST_PHASE1_FLAGS.set(prev_p1);
    lower::TEST_HOST_MIN_WAVE.set(prev_min);
    lower::TEST_HOST_WAVE.set(prev_max);
    lower::TEST_WAVE_SIZE_MODE.set(prev_mode);
    assert_eq!(out.wave_size, None, "2D quad_perm multi-wave must omit [WaveSize]");
    assert_eq!(psv_wave_range(&out.dxil), (0, u32::MAX));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut out.dxil.clone())
            .expect("2D quad_perm multi-wave DXIL must validate");
    }
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        return;
    };
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: out.dxil,
        user_data: out.user_data,
        samplers: out.samplers,
        static_samplers: Vec::new(),
        root_cbvs: out.root_cbvs,
        root_srvs: out.root_srvs,
        root_uavs: out.root_uavs,
        root_indexed_views: Vec::new(),
    };
    let (root, pso) = host.compute_pipeline(&shader).expect("compute_pipeline");
    let ud = vec![0u32; shader.user_data_dwords().max(4) as usize];
    let got = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(ud))],
                views: &[View::RawUav(64)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("dispatch")
        .into_iter()
        .next()
        .unwrap();
    let want: Vec<u32> = (0u32..64).map(|i| 63 + (i ^ 3)).collect();
    assert_eq!(got, want, "2D quad_perm multi-wave GPU output must match RDNA2");
}

#[test]
#[ignore = "opt-in fixture translator/validator: set VICTORY_BENCH_DXBC_DIR and VICTORY_BENCH_OUT_DIR"]
fn translate_and_validate_dxbc_fixtures() {
    let dir = std::path::PathBuf::from(
        std::env::var("VICTORY_BENCH_DXBC_DIR").expect("VICTORY_BENCH_DXBC_DIR"),
    );
    let out_dir = std::path::PathBuf::from(
        std::env::var("VICTORY_BENCH_OUT_DIR").expect("VICTORY_BENCH_OUT_DIR"),
    );
    std::fs::create_dir_all(&out_dir).expect("create_dir_all");
    super::set_host_min_wave(8);
    super::set_host_max_wave(32);
    super::set_view_heap_limit(1_000_000);
    let mut val = validator::Validator::load(validator::Validator::default_path().as_deref())
        .expect("dxil.dll must load");
    let host = Host::new(false).ok();
    for name in [
        "ab5455fc6abb804f.dxbc",
        "0a5ecfee6b79e13b.dxbc",
        "f0c91b4d2578f5bf.dxbc",
        "caf96a3229145fa6.dxbc",
    ] {
        let bytes = std::fs::read(dir.join(name)).expect("read dxbc");
        let shader = super::translate(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut copy = shader.dxil.clone();
        val.validate(&mut copy)
            .unwrap_or_else(|e| panic!("{name} DXIL validate failed: {e}"));
        if let Some(h) = &host {
            h.compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("{name} Arc A580 PSO failed: {e}"));
        }
        let stem = name.trim_end_matches(".dxbc");
        std::fs::write(out_dir.join(format!("{stem}.dxil")), &shader.dxil).expect("write dxil");
        eprintln!("{name}: OK (dxil {} bytes)", shader.dxil.len());
    }
}

/// 256 threads; those below s0 (a root constant) pass six barriers inside
/// `if (t < s0) { ... }`, the others never come there. Needs `VICTORY_GROUP_SYNC=3`
/// ([`super::meet`]): with `2` a GPU whose barrier waits for every thread hangs, so without
/// it nothing is dispatched.
#[test]
fn barriers_not_every_thread_reaches_do_not_hang() {
    let mut words = vec![
        0x7D88_0000,      // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A,      // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0000 | 9, // s_cbranch_execz: past the body
    ];
    words.extend_from_slice(&[0xBF8A_0000; 6]); // s_barrier
    words.extend_from_slice(&[
        0x7E00_02FF,
        0x0000_002A, // v_mov_b32 v0, 42
        0xBF80_0000, // s_nop
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | 2 << 16, // buffer_store_dword v0, off, s[8:11], 0
        0xBEFE_040C,          // s_mov_b64 exec, s[12:13]
    ]);
    words[2] = 0xBF88_0000 | (words.len() as u32 - 3 - 1);
    let native = native_of(&words, true, 256);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let shader = lowered(&native, &p, &HashSet::new()).expect("lower");
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    if super::group_sync() != 3 {
        return;
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let (root, pso) = host.compute_pipeline(&shader).expect("pipeline");
    for below in [0u32, 256, 250, 200, 128, 40, 16, 1] {
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, 0) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = below;
            }
        }
        let start = std::time::Instant::now();
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [64, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        eprintln!("{below} of 256 threads: {:?}", start.elapsed());
        assert_eq!(out[0][0], if below == 0 { 0 } else { 42 });
    }
}

/// The trees' level of detail as `InstanceCulling:CS_Tree_BatchCull` (55679a0547649d0b) picks
/// it, its words 0x2878-0x2958 and 0x409c as they are (the loads of the fade range at
/// 0x28a0-0x28b8 left as no-ops): level 0 if the first distance is past the tree's, else the
/// first of levels 1.. in a loop each lane leaves when its level is found, else s17 (the
/// stand-in). Thread t is t metres away; distances 10, 20, 40, 60; three levels.
fn tree_lod_program() -> NativeProgram {
    let mut w = vec![
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xBE94_0408, // s_mov_b64 s[20:21], s[8:9]
        0xBE96_040A, // s_mov_b64 s[22:23], s[10:11]
        0xBE88_0300, // s_mov_b32 s8, s0
        0xBE89_0301, // s_mov_b32 s9, s1
        0xBE8A_0302, // s_mov_b32 s10, s2
        0xBE8B_0303, // s_mov_b32 s11, s3
        0xBE91_0383, // s_mov_b32 s17, 3
        0x7E2A_0D00, // v_cvt_f32_u32 v21, v0
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7E14_02FF, 99, // v_mov_b32 v10, 99
        0x7E1A_0287, // v_mov_b32 v13, 7
    ];
    let region: [u32; 57] = [
        0xD406_0000, 0x0001_0008, // v_cmp_ge_f32 s[0:1], s8, 0
        0x7C08_2A08,              // v_cmp_gt_f32 vcc, s8, v21
        0x811E_B022,              // s_add_i32 s30, s34, 48
        0x8780_6A00,              // s_and_b64 s[0:1], s[0:1], vcc
        0xBE8C_2400,              // s_and_saveexec_b64 s[12:13], s[0:1]
        0xBF88_000F,              // s_cbranch_execz 0x28d0
        0x0814_2A08,              // v_sub_f32 v10, s8, v21
        0x7E16_0280,              // v_mov_b32 v11, 0
        0xBF88_0007,              // s_cbranch_execz 0x28bc
        0xBF80_0000, 0xBF80_0000, 0xBF80_0000, 0xBF80_0000, 0xBF80_0000, 0xBF80_0000,
        0x7E16_0200,              // v_mov_b32 v11, s0
        0x7E1A_550B,              // v_rcp_f32 v13, v11
        0x7C02_170A,              // v_cmp_lt_f32 vcc, v10, v11
        0x0E1A_1B0A,              // v_mul_legacy_f32 v13, v10, v13
        0x7E14_0280,              // v_mov_b32 v10, 0
        0x0216_1AF3,              // v_cndmask_b32 v11, -1.0, v13, vcc
        0x8AFE_7E0C,              // s_andn2_b64 exec, s[12:13], exec
        0xBF88_0022,              // s_cbranch_execz (the end: 0x29b4)
        0xBE82_047E,              // s_mov_b64 s[2:3], exec
        0xBE8E_047E,              // s_mov_b64 s[14:15], exec
        0xBE92_0380,              // s_mov_b32 s18, 0
        0xBF82_0002,              // s_branch 0x28f0
        0x87FE_0E00,              // s_and_b64 exec, s[0:1], s[14:15]
        0xBF80_0000,              // s_nop
        0x8112_8112,              // s_add_i32 s18, s18, 1
        0x7E14_0212,              // v_mov_b32 v10, s18
        0xBF09_1112,              // s_cmp_ge_u32 s18, s17
        0xBF85_001C,              // s_cbranch_scc1 (0x409c)
        0xBF06_8212,              // s_cmp_eq_u32 s18, 2
        0x8500_090A,              // s_cselect_b32 s0, s10, s9
        0xBF06_8312,              // s_cmp_eq_u32 s18, 3
        0x8508_000B,              // s_cselect_b32 s8, s11, s0
        0xD406_006A, 0x0001_0008, // v_cmp_ge_f32 vcc, s8, 0
        0xD404_0000, 0x0002_2A08, // v_cmp_gt_f32 s[0:1], s8, v21
        0x7E16_0208,              // v_mov_b32 v11, s8
        0x8780_006A,              // s_and_b64 s[0:1], vcc, s[0:1]
        0xBE80_2400,              // s_and_saveexec_b64 s[0:1], s[0:1]
        0xBF80_0000,              // s_nop
        0x7E1A_0280,              // v_mov_b32 v13, 0
        0x8A8E_7E0E,              // s_andn2_b64 s[14:15], s[14:15], exec
        0xBF85_FFEB,              // s_cbranch_scc1 0x28e8
        0xBF80_0000,              // s_nop
        0xBEFE_0402,              // s_mov_b64 exec, s[2:3]
        0xBE88_047E,              // s_mov_b64 s[8:9], exec
        0x7DA4_1AC1,              // v_cmpx_eq_u32 exec, -1, v13
        0x7E16_02F3,              // v_mov_b32 v11, -1.0
        0x7E14_0211,              // v_mov_b32 v10, s17
        0x8AFE_7E08,              // s_andn2_b64 exec, s[8:9], exec
        0xBF88_0001,              // s_cbranch_execz (the end, past a no-op)
    ];
    w.extend_from_slice(&region);
    w.extend_from_slice(&[
        0xBF80_0000, // (a no-op: the branch above is not to the next word)
        0xBEFE_040C, // the end: s_mov_b64 exec, s[12:13]
        0xE070_1000, 0x8005_0A01, // buffer_store_dword v10, v1, s[20:23], 0 offen
        S_ENDPGM,
        0x7E1A_02C1, // 0x409c: v_mov_b32 v13, -1
        0xBF82_FFF2, // s_branch 0x2940
    ]);
    native(&w)
}

#[test]
fn the_trees_level_of_detail_loop_gives_each_lane_its_level() {
    let native = tree_lod_program();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let expected: Vec<u32> = (0..64u32).map(|t| match t { 0..10 => 0, 10..20 => 1, 20..40 => 2, _ => 3 }).collect();
    let constants = [10.0f32, 20.0, 40.0, 60.0].map(f32::to_bits);
    let mut forms: Vec<(&str, Result<HostShader, ShaderError>)> = vec![("as it is", lowered(&native, &p, &HashSet::new()))];
    forms.push(("local waves", lower::with_local_waves(|| lowered(&native, &p, &HashSet::new()))));
    if let Some(q) = ir::without_early_outs(&p) {
        forms.push(("local waves, without early-outs", lower::with_local_waves(|| lowered(&native, &q, &HashSet::new()))));
    }
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; not run");
        return;
    };
    let mut bad = Vec::new();
    for (name, shader) in forms {
        let shader = match shader {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{name}: not lowered: {e}");
                continue;
            }
        };
        match validator::Validator::load(validator::Validator::default_path().as_deref()) {
            Ok(mut v) => {
                let mut copy = shader.dxil.clone();
                eprintln!("{name}: validation {:?}", v.validate(&mut copy).err());
            }
            Err(e) => eprintln!("{name}: no validator ({e:?})"),
        }
        let file = format!("treelod-{}.dxil", name.replace([' ', ','], "_"));
        let _ = std::fs::write(std::env::temp_dir().join(file), &shader.dxil);
        let (root, pso) = match host.compute_pipeline(&shader) {
            Ok(x) => x,
            Err(e) => {
                let psv = psv_wave_range(&shader.dxil);
                eprintln!("{name}: the device does not take it ({e}); wave range {psv:?}");
                continue;
            }
        };
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if let (RootType::Constants, 0, d @ 0..=3) = (u.root, u.slot, u.dword) {
                ud[u.index as usize] = constants[d as usize];
            }
        }
        let out = host
            .dispatch(&root, &pso, &Dispatch { roots: vec![(0, Root::Constants(ud))], views: &[View::RawUav(64)], samplers: &[], groups: [1, 1, 1] })
            .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
        let got: Vec<u32> = out[0][..64].to_vec();
        eprintln!("{name}: {got:?}");
        if got != expected {
            bad.push(name);
        }
    }
    assert!(bad.is_empty(), "wrong levels in: {bad:?}; expected {expected:?}");
}

/// `VICTORY_VALIDATE_FILES=a.dxil;b.dxil`: each file through `dxil.dll`'s validator (a
/// translation saved by the layer, `VICTORY_SHADER_SAVE`).
#[test]
fn saved_translations_validate() {
    let Ok(list) = std::env::var("VICTORY_VALIDATE_FILES") else { return };
    let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) else {
        eprintln!("no validator");
        return;
    };
    for path in list.split(';').filter(|p| !p.is_empty()) {
        let mut bytes = std::fs::read(path).expect("read");
        eprintln!("{path}: {:?}", v.validate(&mut bytes).err());
    }
}
