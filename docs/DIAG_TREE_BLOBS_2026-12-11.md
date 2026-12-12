# Diagnosis: trees render as blurry blobs (Meteor Lake iGPU), 2026-12-11

## Symptom

Mid- and far-distance trees render as smooth, colour-flat blobs (olive/green, halftone dot
pattern at their edges), starting about 10-15 m from the camera. Real tree geometry only
appears very close (standing under a tree). Other scenery (buildings, cars, poles, wires) is
fine. The game is otherwise playable at 7-11 fps.

## Machine and setup

| | |
|---|---|
| CPU / GPU | Intel Core Ultra 5 125H, integrated Intel Arc Graphics (Meteor Lake), driver 32.0.101.8132 |
| RAM | **15.4 GB total** (8 x 2 GB soldered LPDDR5x), shared between Windows, the title and the GPU |
| GPU budget | DXGI reports 8,302 MiB at start, **7,487 MiB** later in the run |
| Tree | `IntegratedArc-next`, upstream `MRSEEO/VIctory-Intel-Arc` `da943cf` + 44 local commits (`git log upstream/main..HEAD`) |
| Launch | `scripts\igpu\run_igpu.ps1` defaults: output 1280x720, render 960x540 + XeSS, textures `TEXTURE_MAX_DIM=128`, `TEXTURE_DROP_MIPS=5`, `VRAM_CEILING_MB=4608`, `IGPU_TEXTURE_MB=640`, `STREAM_BUDGET_MB=3000`, `STARVE_MB` 600/850, title settings profile `igpu` |
| Title | Xbox Series master, BLAKE3 `b99f876b...` |

## What the blobs are (established)

- Live skip groups in the iGPU menu: turning off `octa` (VS_Octa*/PS_Octa*, 26 programs) and
  `octaslod` (MS_VS_OctaSLOD*/PS_OctaSLOD*, 8 programs) makes **every** blob disappear, with
  nothing drawn in their place. So the blobs are the title's octahedral impostors
  (one texture = 8x8 grid of views of a tree).
- Close-up trees (real geometry, `PropFoliageDeferred*`) look correct.
- The impostors are drawn far closer than expected (a blob directly above the camera).

## Ruled out (with evidence)

1. **Shader translation of the impostors.** Native RDNA2 code vs our DXIL compared for
   `PS_OctaSLODReZ` (59b1ba49...), `PS_Octa` (7115e46a...), `PS_OctaVsplit` (659fe9ca...),
   `PS_OctaOrtho` (c7e1d6e5...), `PS_OctaOrthoVSplit` (4a399c41...), and a foliage GBuffer PS
   (5a503d41...). Texture reads map 1:1 (`image_sample_b` -> `sampleBias`, `image_sample` ->
   `sample`, `image_sample_lz` -> `sampleLevel 0`). The waterfall loops over per-pixel bindless
   indices collapse correctly (non-uniform handles, no leftover loops, so implicit derivatives
   are valid). The bias (1 + 3*(1 - view weight)) is preserved. The immediate sampler
   `0x1b6 / 0x00c00000 / 0x14500000 / 0` decodes to filter 0x14 (bilinear, point mip),
   clamp-to-border transparent black, LOD 0-12, and it is the one bound to these reads.
2. **Our texture size cap.** `@texmax` 512 and 1024 (live menu, set before loading the save):
   no visible change.
3. **Small mips / mip tail unpacking.** Diagnostic switch `VICTORY_IMPOSTOR_MIP0`
   (`pipeline/host.rs` `impostor_mip0`: that sampler's MaxLOD = 0): no visible change.
4. **The atlases being built at runtime.** `PS_imposterOctaCombine*`, `PS_imposterSlodMerge*`,
   `PS_imposterPregenCombine*` and `PS_imposterBlit` appear in **none** of 78 logs. The title
   uses pre-built atlases from disk.
5. **Menu skip groups.** No atlas or impostor program is in an active skip list.
6. **Title quality settings.** The title itself runs `tree_quality=0`, `imposter_quality=0`
   (our profile does not set them). Forcing 2/2 (confirmed applied in the log): no change.
   `lod_scale=4`: more distant non-tree objects appear (3,256 -> 3,419 draws, -1 fps), trees unchanged.
7. **The title's streaming pool cap** (`STREAM_BUDGET_MB=3000` vs the title's 3,977, which also
   scales per-category budgets): with it off (`STREAM_BUDGET_MB=0`) the trees are unchanged.
   Pool use stays ~2.0-2.3 GB anyway.
8. **Tree batch culling passes.** Skipping `CS_Tree_BatchCull` (55679a05...) and/or
   `CS_Tree_BatchCull_ImposterOnly` (89d08e56...): no change, no crash. This is inconclusive,
   because a skipped pass may leave last frame's output in place.
9. **Upstream differences.** Our tree contains all upstream commits. Upstream issues (33, incl.
   comments) report no tree/impostor problem. #5 (A750) says trees render well with
   `TEXTURE_DROP_MIPS=2` / `TEXTURE_MAX_DIM=1024`. We tested `TEXTURE_POOL=0`,
   `TEXTURE_DROP_MIPS=2`, `TEXTURE_MAX_DIM=1024`, `IGPU_TEXTURE_MB=2000` (test D): no change.
10. **Title texture-LOD scales** (`tex_lod_scale_lod=1`, `slod1..4=1`,
    `texture_streaming_quality=3`, with texmax 512): a slight change (some leaf clumps visible
    inside the blob), still blobs, -1 to -3 fps.

## Still open (2026-12-12, afternoon): stand-ins drawn a few metres away

The far trees are right now (`fix4.png`, the player's pictures at 09:51); trees 10-40 m away are
still stand-ins. Measured with `VICTORY_TREE_COUNT=1` (binds and drops by family, and the
indirect arguments read back from the card, before and after the layer's compaction):

- The title draws real foliage (`PropFoliage*`, mesh draws `k10 s12`) every frame, none dropped,
  but their arguments on the card are 0 groups unless a tree stands next to the player; the
  stand-ins (`k1 s20` from `CS_Tree_BatchCull`, and mesh draws) carry work. Compaction keeps
  them as they are.
- The mid-distance meshes (`MS_VS_PropFoliageDeferredLod`, `PS_PropFoliageDeferredLod*`)
  appear in no log at all.
- The level-of-detail loop of `CS_Tree_BatchCull` (0x2878-0x2958, 0x409c) run alone on the card
  (`wave64_tests.rs` `the_trees_level_of_detail_loop_gives_each_lane_its_level`) gives every
  lane its level, as it is and as local waves: the choice is translated right.
- Not the cause: the cull taken as one console wave (`WaveRule::Wide`: 35 loop aborts, 33 ms a
  call, still 0), `bvhskin` on from the start, the precompiled pipelines (see below).
- `tree_quality` / `imposter_quality` (0x5c8 / 0x5d0) are untested offsets in larp's map too;
  the earlier test of them may have written elsewhere.

Later the same afternoon (paused here):

- Argument records of real-foliage draws read back from the card after `CS_PackInstances`
  (`c1488f48`) are already 0 (rare 1-17 for a tree next to the player); `CS_BatchCullBatchCSMeshlets`
  (`4fb41636`) does not zero them. The chain: `CS_Tree_BatchCull` u12/u13 -> PackInstances u8 ->
  BatchCSMeshlets u8 (the draws' arguments).
- `VICTORY_TREE_LOD_DUMP`: the cull's per-batch records (t105 -> t20[s88], s34 = word 2,
  distances at s34 + 0x48): most batches all -1, the rest `[634.8,-1,-1,-1]` (732.4 as Series X).
  Batches with all -1 per 14 sampled: 8.1 at the 3000 MB stream budget, 7.5 with the categories
  kept (`VICTORY_STREAM_KEEP_CATEGORIES=1`), 5.8 with no budget. Yet with no budget the real
  draws still carried 0 work: the record's reading may be wrong.
- `VICTORY_TREE_COUNT`'s read backs of the chain crashed the Intel driver twice
  (`igd12um64xeh.dll+0x83ac0`): use it briefly.

Next: read the levels' distances the cull is given (`s8..s11`, the record at s34 + 0x48) and
what `CS_BatchCullMeshlets` keeps of the real trees.

### Precompiled pipelines found (2026-12-12)

Every precompiled pipeline (`0x1c8`, `0x218`) was refused: the layer finds their programs by
`program_id` in `known-shaders.bin`, which nothing wrote. `translate` writes it now
(`VICTORY_KNOWN_SHADERS_OUT=<file>`, with `VICTORY_TRANSLATE_ONLY=zz` to skip translating; the
title's containers keep no bitcode, so the stage is the native program's): 25,694 containers,
231 MB, in `%LOCALAPPDATA%\victory\cache\pipelines\`. Then 25,450 of 25,450 graphics and 2,689 of
2,689 compute pipelines resolve; draws dropped for a missing pipeline 99 -> 21 a frame; no
failure, same frame rate.

## RESOLUTION (2026-12-12, ~01:00)

Measured with `VICTORY_STANDIN_ATLAS=1` (logs `001816`, `002638`): the mid-distance stand-ins
(`PS_Octa*`) read their colour/normal/third atlases **by bindless index** from constant buffer
`b25` (dwords 0x38/0x3C/0x40). The atlases are large (1024-2048 px BC1, BC7 third map), so the
blobs were not by design. The detail was lost in three places:

1. **The title streamed only level 3** (1/8 size) because of its far-tier texture scales
   (`tex_lod_scale_lod=2`, `slod1..4=4/8/16/32`). Fix: the `igpu` profile sets them all to 1.
2. **The layer shrank them to 128-256 px** on top of that: `want_full` only saw table-bound
   textures, never index-read ones. Fix (`draw.rs` `standin_cbv_atlas`): on every stand-in draw,
   the `b25` indices are resolved (`descriptor::bindless_slot`) and their textures marked
   `want_full` (kept up to 1024 px). `pipeline.rs`: `standin` now matches every `_Octa` shader,
   not only `OctaSLOD`.
3. **Marking let the small copy go while the slot still named it** (trees drew neon, an empty
   texture). Fix (`standin_refresh_slot`): the slot is made again and published after its upload.
   The larger atlases then filled `IGPU_TEXTURE_MB=640` (~20,000 textures waiting, houses black).
   Fix: launcher default `-TextureMB 1200`.

Result (`005305`): queue 1,492 due (was 21,166), card 6,051 / 7,611 MiB, no starving, no
failures, 6-8 fps. Distant trees show trunk, branches and leaf clusters (`fix4.png`).
Still open: the stand-ins are swapped in at 10-15 m (not moved by `lod_scale`, `tree_quality`,
`imposter_quality`, Series X). Candidate: render scale (960x540) if the title picks the tree
level by screen size; or `CS_Tree_BatchCull`.

Defaults check (`010144`, plain `run_igpu.ps1`, no options): settings applied
(`tex_lod_scale_lod 1 (the title's 2)` ... `slod4 1 (the title's 32)`), queue 959 due, card
6,007 / 7,718 MiB, no starving, no failures, 64 atlases marked (42 remade at up to 1024 px).
That camera faced a wall (no trees in view); the visual proof is `fix4.png`, same settings.
To check in play: distant trees sharp, no neon after ~1 min, houses textured.
Nothing is committed yet (uncommitted: draw.rs, descriptor.rs, resource.rs, pipeline.rs,
pipeline/host.rs, settings.rs Series X UI pool, run_igpu.ps1, menu.ps1, skip lists).

Undo: `-TextureMB 640`, remove the `tex_lod_scale_*` line from the `igpu` profile in
`run_igpu.ps1`; the `draw.rs` marking has no switch (revert the commit when made).

## CORRECTION (later the same evening): the queue hypothesis below is wrong for normal play

A scan of all 77 remaining logs (Dec 10 22:27 to Dec 11 22:46) shows the queue **drains** in
normal sessions: about 500-1,500 due in the last quarter of each session, including the user's
own sessions **with** blobs (21:56, 22:02, 22:13, 22:19). The ~30,000 backlogs below come only
from short sessions measured while still loading, and from tests D and E, which used 1024 px
textures (far more data). The byte-count fix (test F, normal settings) left the trees
unchanged, as reported by the user. The fix stays as a correct accounting change, but it is not
the cause of the blobs.

User recollection: in one of the **first** loads of the boat scene the trees looked normal.
That points to a regression among our later changes. Render scale (960x540 + XeSS) has been the
default since the first iGPU commit (Dec 5), so it is unlikely. Under test: the title-settings
profile `igpu` (hook `a9c347a`; ~20 forced fields incl. `decoration_resolution_shift=2`,
`grass_lod=0.5`), the menu's default skip groups, and the stream budget (Dec 11).

## (Superseded) hypothesis: the texture upload queue never drains

Section 5.44 of `docs/RUN_MTL_IGPU_2026-12-01.md` already showed that leaves look like solid
blobs while their textures wait in the layer's upload queue: the title's smallest mips are
drawn until the texture arrives. In that run the trees became correct once the queue fell to
300-1,100 waiting.

Now the queue never drains. From `textures picked by index` lines (test E,
`arc_a580_20261211_223717.log`, ceiling 7,000 MiB):

```
01:38:11 slots=22247 due=22039 oldest=950f  waiting_mem=208
01:38:33 slots=37744 due=31703 oldest=1309f waiting_mem=12333
01:39:31 slots=31383 due=26428 oldest=1911f waiting_mem=11857
01:40:46 slots=37687 due=33208 oldest=2604f waiting_mem=11839
```

- About 30,000 due for the whole run. The oldest entry ages linearly, so it is never served.
  About 11,800 are waiting for title memory; about 20,000 are ready but not uploaded.
- Frame lines show only **~2-3.5 ms and 8-15 MB of textures per frame**, although the defaults
  allow 1,024 MB and 1 s (`TEXTURE_STAGE_MB/MS`).
- Card memory is near the DXGI budget:
  `DXGI Dedicated: 6685 / 7487 MiB`, and the layer flips into `starved=true`
  (`used_mib=6966 budget_mib=7487 copies_mib=2878 windows_mib=2191 textures_mib=1560`).
- Starved (or `critical_commit`) -> `residency::prefetch_limit` caps uploads at **16 MB/frame**.
- **Suspected bug (draw.rs, texture pass):** the per-frame byte budget counts a texture whose
  host copy is not made yet at the **title's full layout size**
  (`texture_layout(&desc).planes[0].layout.size`), not at the size the copy will be made at
  after `TEXTURE_DROP_MIPS`/`TEXTURE_MAX_DIM`. At 128 px a 2048 px BC7 texture counts ~5.6 MB
  but is made at ~20 KB, so under the 16 MB cap only a handful of textures go up per frame and
  the queue (exactly the never-made textures) cannot drain. The code comment there already
  notes "at the critical 16 MB a frame, counted at the textures' full size, 20-60 went up a
  frame and 30,000 waited for minutes (run log 5.33)".
- Why only this machine: half the RAM of the other Meteor Lake report (#12: 32 GB, 16 GB shared,
  `dxgi_budget_mib=15616`), and no dedicated VRAM as on B570/B580/A750. So this setup lives
  next to the starved threshold, where the 16 MB cap applies.

### Fix under test (uncommitted)

- `resource.rs`: `planned_copy_bytes(this)` gives the title layout size reduced by the
  `drop_mips_base` (or `drop_mips_base_full` for marked stand-ins) top levels, each a quarter.
- `draw.rs`: the queue's byte count falls back to `planned_copy_bytes` instead of the title's
  full size when no host copy exists yet.
- No change to memory use (copies were always made at the reduced size), only to how many fit
  under the per-frame cap. Test F (normal settings) is running. Expected: due count falling to
  hundreds within a minute or two, the oldest entry age bounded, impostors and leaves with detail.

## Open questions for review

1. Is the byte-budget miscount the real bottleneck, or does something else also limit
   per-frame uploads under `starved` (`texture_upload_time_exceeded`, `StreamOversize` skips,
   `take_pool_block_deferred`, `scans_past_cap`)? Metrics `StreamByteCap`, `StreamTimeCap`,
   `StreamOversize` and `StreamStageBlock` would tell.
2. ~11,800 entries are "waiting for their memory" permanently. Is the title never filling
   them (streaming starved by our copies), or does the layer miss the fill (recheck/`changed`
   logic in `descriptor/host.rs` `TextureQueue`)?
3. The copies of title memory (2.2-2.9 GB) are the largest consumer on a 7.5 GB budget. Can
   they be reduced, to keep the iGPU out of `starved` altogether?
4. Even with full-detail atlases, 32 px per impostor view at 10 m may still look soft: the
   impostor switch distance is unexplained (`tree_quality`/`imposter_quality`/`lod_scale` do
   not move it). Possibly the offsets in `apps/victory/src/settings.rs` (larp's map, marked
   untested) are wrong for those two fields.

## Diagnostic aids added during this investigation (uncommitted)

- `VICTORY_IMPOSTOR_MIP0` (`pipeline/host.rs`): impostor sampler limited to mip 0.
- Menu groups `octa`, `treecull`, `treeimp` (`scripts/igpu/menu.ps1`, `scripts/igpu/skip/skip_*.txt`).
- `run_igpu.ps1 -MoreSettings 'k=v,...'`: title settings appended to the profile.

## Logs

`%LOCALAPPDATA%\victory\logs\`: `arc_a580_20261211_223717.log` (test E, queue numbers above),
`arc_a580_20261211_220208.log` (lod_scale 4), `arc_a580_20261211_215655.log` (tree/imposter
quality 2). Native/DXIL disassembly of the impostor shaders:
`%LOCALAPPDATA%\victory-igpu\tools\cmp\` and `octa-ps.txt` / `octa-dxil.txt`.
