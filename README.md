<h1 align="center">IntegratedArc</h1>
<p align="center">
  <img src="https://img.shields.io/badge/platform-Windows%2010%20%2F%2011%20x64-0078D6" alt="Windows 10 / 11 x64">
  <img src="https://img.shields.io/badge/target-Intel%20Arc%20integrated%20(Meteor%20Lake)-0068B5" alt="Intel Arc integrated graphics">
  <img src="https://img.shields.io/badge/upscaler-Intel%20XeSS%202%20%2B%20XeLL-0068B5" alt="Intel XeSS 2 + XeLL">
  <img src="https://img.shields.io/badge/license-GPL--3.0-555" alt="GPL-3.0">
</p>

<p align="center">
  <b>An Xbox Series X|S (Scarlett) compatibility layer for Windows, tuned to run on Intel Arc <i>integrated</i> graphics (Meteor Lake, Core Ultra) with 16 GB of shared memory.</b>
</p>

IntegratedArc is a fork of the [VIctory Intel Arc port](https://github.com/MRSEEO/VIctory-Intel-Arc), itself a fork of
[VIctory](https://github.com/Marvisak/VIctory). Where that port targets an 8 GB Arc A580, IntegratedArc targets an iGPU
whose "video memory" is the PC's own RAM. **No game files or proprietary DLLs are included**: you supply your own
legally obtained title and the vendor runtimes, as upstream requires.

### What it adds

- **Shared-memory budgeting for iGPUs**: a texture allowance of its own past the card ceiling, deeper mip drops (down
  to 128 px), title-memory windows shared between descriptor slots, sooner release under pressure, and a per-kind
  account of the card's memory (diagnostics).
- **The title's own settings** (`VICTORY_OUTPUT`, `VICTORY_GAME_SETTINGS`): a detour on its settings apply sets the
  output size (1280x720 and the title's other sizes, with the UI pool sized for it) and 86 graphics fields.
- **GPU profiling and cuts**: per-command card time (`GPU_TIMING`) found the sun's shadow cascades at ~200 ms of
  ~500 ms a frame; they run every 4th frame by default (menu group `suncascades`). An experimental translation
  rule for them (`VICTORY_STRIPPED_GONE=1`, after larp's list) is off: on this host it made them slower.
- **Live tuning**: a skip file re-read while the game runs (passes off or every Nth frame, indirect-light level and
  floor, texture size) and a console menu for it (`scripts/igpu/menu.ps1`).
- **DirectStorage on mapped memory**, an indirect-light stand-in with a floor, and a launcher for the iGPU
  (`scripts/igpu/run_igpu.ps1`).

The run log (`docs/RUN_MTL_IGPU_2026-12-01.md`) records every measurement behind these choices.

### Credits

- [VIctory](https://github.com/Marvisak/VIctory) and the [VIctory Intel Arc port](https://github.com/MRSEEO/VIctory-Intel-Arc), the base of this project.
- [larp](https://github.com/gamingwithhomie/larp): the detours, the map of the title's settings block and UI pool, and
  the list of programs behind the shader translation fix.
- victory-rx580: the live skip file, skip groups and quality patches. Each port names its source where it lies.

All of it is GPL-3.0-or-later, as is IntegratedArc ([LICENSE](LICENSE)).

---

## The base: VIctory Intel Arc port
This repository runs **any legally obtained Xbox Series X|S (Scarlett) title** natively on Windows by translating console runtime APIs (`kernelx`, `xgameruntime`, DirectStorage, `d3d12_xs` -> host D3D12) and compiling RDNA2 console shaders to Shader Model 6.6 DXIL.

While the upstream forks primarily targeted high-VRAM AMD RDNA3/4 and NVIDIA RTX 40/50 cards on Windows 11, this fork focuses on **Intel Arc A580 8 GB (Xe-HPG, 8 MB L2, 1M descriptor heap cap, no hardware FP64 / barycentrics / 64-bit typed atomics) on Windows 10**, while keeping full compatibility with AMD and NVIDIA GPUs.

> [!IMPORTANT]
> **No game files or proprietary vendor DLLs are included in this repository.** You supply your own legally obtained Xbox Series X|S title dump and official runtime DLLs (Microsoft Agility SDK, DXC 1.8/1.9, and optionally Intel XeSS 2 SDK or AMD FidelityFX SDK). Rule #1 is strictly enforced by [`cargo xtask policy`](docs/asset-policy.md).

---

## Documentation Map

| Document | Contents |
| :--- | :--- |
| **[docs/ROADMAP.md](docs/ROADMAP.md)** | **What is completed vs. what still needs fixing**, prioritized engineering tasks, and high-impact PR ideas |
| **[docs/ARC_A580_PORT_LOG.md](docs/ARC_A580_PORT_LOG.md)** | Complete technical changelog (Phases 1–5 + Hotfixes 1–6) and verified live run telemetry on Intel Arc A580 8 GB |
| **[docs/ARC_A580_SHADER_PLAN.md](docs/ARC_A580_SHADER_PLAN.md)** | Breakdown of the 31 remaining `0x80070057` hardware-limited pipelines, `warm-bad.txt` IGC hangs, and RT/BVH plan |
| **[docs/GUIDE.md](docs/GUIDE.md)** | Step-by-step build, official DLL placement, shader pre-build, launch options, and troubleshooting guide |
| **[docs/architecture.md](docs/architecture.md)** | High-level crate architecture (`victory-gpu`, `victory-shader`, `victory-hle`, `victory-loader`, `victory-formats`) |
| **[docs/asset-policy.md](docs/asset-policy.md)** | Strict zero-asset repository policy and enforcement rules (`cargo xtask policy`) |
| **[docs/klbf/MEASUREMENT.md](docs/klbf/MEASUREMENT.md)** &amp; **[docs/klbf/results.md](docs/klbf/results.md)** | Shared frame-rate benchmarking methodology (`tools/fps-session.py`) and upstream KLBF Lab AMD test logs |

---

## Current Status on Intel Arc A580 8 GB (Windows 10 19045)

Tested on **Intel Arc A580 8 GB (`0x8086:0x56A2`, driver `32.0.101.9175`, ReBAR ON)**, Windows 10 x64 (`10.0.19045`), Agility SDK `1.620.2`, DXC `1.9.2609.5`, Intel XeSS 2 SDK (`--features xess`).

### What Passes Today

| Area | Status | Verified Result |
| :--- | :---: | :--- |
| **Windows 10 Agility SDK &amp; DXC 1.8/1.9** | ✅ Passes | Explicit `ID3D12SDKConfiguration1::CreateDeviceFactory` + title/host SM 6.6 root-signature serialization; rejects legacy Win10 DXC 1.7 |
| **1M Descriptor Heap &amp; 2048 Sampler Heap** | ✅ Passes | Clamped `1,000,000` CBV/SRV/UAV heap (`indexed_slots`), `STRIDE_CBV` + `VIEW_INTEGER\|VIEW_SIGNED` (`STRIDE_ABI_VERSION=3`), 2048 sampler heap |
| **Intro, Menus &amp; 2D UI Composition** | ✅ Passes | 30 fps, retail 72-byte `PresentX` plane composition, sharp 2D UI (`VICTORY_TEXTURE_MAX_DIM=1024`), optional `--no-intro` (`VICTORY_SKIP_INTRO=1`) |
| **Live 3D Rendering Stability** | ✅ Passes | **0 TDRs / 0 crashes / 0 device removals** (`CS_AliasRead` fixes Intel Xe-HPG `1024x1024 R32_UINT` blitter hang; `world_single_submit` anti-TDR) |
| **3D Geometry, Props &amp; Outfits** | ✅ Passes | Walls, ceilings, doors, exterior foliage, props, and character outfits stay intact (`VICTORY_VIEW_BYTES`, `VICTORY_HEAP_SYNC`, `VICTORY_VIEW_GUARD`); zero spiking/jumping triangles (`d16` integer buffers) |
| **Bindless Texture Streaming (8 GB VRAM)** | 🟡 Slow but stable | Safe stale-first reclamation + evicted-slot requeue keeps active scene textures alive (`32,302` textures / `2,115 MB` uploaded without permanent drop to null) |
| **Intel XeSS-SR (XMX) &amp; XeLL** | ✅ Passes | Live XMX hardware upscaling (`1280x720 -> 1920x1080`, `xmx_hw=true`, `result=0`) + XeLL low-latency markers (`--features xess`) |
| **Per-PSO Disk Cache &amp; Sharded Pre-build** | ✅ Passes | Atomic 256-shard `.pso` cache via Intel `Get Cached Blob` + 4-shard `--prebuild-fast` / `--prebuild` with 90 s IGC watchdog (`warm-bad.txt`) |
| **Automated Test Suite &amp; CI Checks** | ✅ Passes | **`240`** `victory-shader` + **`186`** `victory-gpu` live hardware/WARP tests passing; `0` clippy warnings; `cargo xtask policy` passing |

### Known Issues &amp; What Still Needs Fixing

Full details and concrete engineering tasks live in **[docs/ROADMAP.md](docs/ROADMAP.md)** and **[docs/ARC_A580_SHADER_PLAN.md](docs/ARC_A580_SHADER_PLAN.md)**:

| Issue | Current Impact | Tracking Link |
| :--- | :--- | :--- |
| **Low 3D Frame Rate (~2.6–2.8 fps / 359 ms/frame)** | Heavy CPU overhead per frame (`sync_heaps` ~69 ms, `copies` ~50 ms / 106 MB, `heap_buffers` ~46 ms, readback ~30 ms) plus ~140 ms GPU time (at ~6,060 draws/frame with DRED ON) | [Roadmap — Priority 1](docs/ROADMAP.md#priority-1--frame-rate--cpugpu-bottlenecks-currently-2628-fps--359-msframe-on-arc-a580) |
| **Slow Texture Streaming on 8 GB VRAM** | Textures converge steadily without disappearing, but initial streaming is slow and some clothing/surface patches stay low-mip for several seconds under the `6.6 / 7.0 GiB` budget | [Roadmap — Priority 2](docs/ROADMAP.md#priority-2--faster-bindless-texture-streaming--lighting-on-8-gb-vram) |
| **Dark Shadowed Interiors (No Hardware RT/BVH)** | RT/BVH shaders are disabled (`VICTORY_BVH_BUILDER=0`) and 3D placed UAV texture views (`dimension=3`) are not yet mirrored; indirect lighting relies on `VICTORY_AMBIENT=0.5` | [Roadmap — Priority 2](docs/ROADMAP.md#priority-2--faster-bindless-texture-streaming--lighting-on-8-gb-vram) |
| **31 Hardware-Limited `0x80070057` Pipelines** | On Xe-HPG: 25 pipelines need `AtomicInt64OnTypedResourceSupported` (24 alpha-prepass mesh/pixel pairs + 1 hair compute), 4 use Wave64-only LDS lane regions, 2 water computes require FP64 (`CS_AlphTransmissionPrefilterMip` `#2da4beb386509b77` is already **fixed**) | [Shader Recovery Plan — Group 2](docs/ARC_A580_SHADER_PLAN.md#group-2--driver-0x80070057-e_invalidarg-pipeline-refusals-31-remaining-on-arc-a580) |
| **5 `warm-bad.txt` + `CS_ShadowRenderTiled` IGC Hangs** | Quarantined because Intel IGC hits multi-minute compile times under `SIMD32` GRF spilling; needs DXIL/CFG size reduction | [Shader Recovery Plan — Group 1](docs/ARC_A580_SHADER_PLAN.md#group-1--intel-igc-multi-minute-hangs--compile-time-guards-warm-badtxt--cs_shadowrendertiled) |
| **3 Disabled `igdext64.dll` Extensions (`0xc0000005`)** | `VICTORY_CPU_VISIBLE_VRAM_MB`, `VICTORY_INTEL_THROTTLE`, and `VICTORY_INTEL_BREADCRUMBS` pass unit tests on Arc A580 but hit a driver `0xc0000005` during full title runs (`Get Cached Blob` works cleanly) | [Roadmap — Priority 3](docs/ROADMAP.md#priority-3--fix-intel-igdext64dll-driver-0xc0000005-for-disabled-extensions) |

---

## Quick Start

For full instructions (including Windows page-file setup, AMD/NVIDIA flags, and troubleshooting), see **[docs/GUIDE.md](docs/GUIDE.md)**.

1. **Build** (requires Rust 1.88+ and MSVC Build Tools):
   ```powershell
   cargo build --release -p victory --features xess
   ```
2. **Place official runtime DLLs** (never committed to Git):
   - **DirectX 12 Agility SDK 1.614+** (`D3D12Core.dll`) -> `D3D12\`
   - **DXC 1.8 or 1.9** (`dxil.dll` + `dxcompiler.dll`) -> repository root (Windows 10 SDK DXC 1.7 is rejected)
   - **Intel XeSS 2 SDK** (`libxess.dll`, `libxell.dll`, optional `libxess_fg.dll`) -> `xess\` *(optional; omit or set `VICTORY_XESS=0` to use AMD FidelityFX SDK or simple scaling)*
3. **Pre-build early pipelines once** (recommended after every update):
   ```cmd
   launch_arc_a580.cmd --prebuild-fast "C:\Path\To\Title\shaders.rpf"
   ```
4. **Launch your Xbox Series X|S title**:
   ```cmd
   launch_arc_a580.cmd "C:\Path\To\Title\<title>.exe"
   ```
   *(Add `--no-intro` to skip pre-world startup Bink videos, or set `VICTORY_GAME_EXE` / `VICTORY_GAME_DIR` in your environment.)*

---

## Call for Community Testing &amp; Pull Requests

This project has so far been hardware-verified mainly on **one Intel Arc A580 8 GB (Windows 10)** machine. **Community test reports and Pull Requests are very welcome!**

### What We Would Love Help Testing
- **Intel Arc Alchemist:** A380, A580, A750, A770 (8 GB &amp; 16 GB, Windows 10 &amp; Windows 11, newer Intel driver branches).
- **Intel Arc Battlemage:** B570, B580 (Xe2 — check hardware capability deltas, FP64/atomics/L2 behavior, and whether `CS_AliasRead` is needed on Xe2).
- **Intel Arc iGPUs** (Meteor Lake / Lunar Lake / Arrow Lake) and **AMD / NVIDIA** regression testing.
- **Any Xbox Series X|S titles** — report your GPU, driver version, Windows build, console profile, session length, FPS, log excerpt (`%LOCALAPPDATA%\victory\logs`), and visual/crash findings in an Issue.

### High-Impact PR Opportunities
1. Multi-threaded `heap_buffers` / `sync_heaps` mirroring and list-level view caching (`make_listed`) to cut CPU frame time from ~250 ms down to <50 ms.
2. Root-causing the `0xc0000005` inside `igdext64.dll` for `CPU_VISIBLE_VRAM`, `THROTTLE`, and `BREADCRUMBS` during full runs.
3. Placed 3D unordered texture view mirroring (`dimension=3`) for proper indirect lighting.
4. Emulating 64-bit typed UAV atomics (recovering 25 refused pipelines on Xe-HPG) and paired-FP32 emulation (recovering the 2 FP64 compute shaders).
5. DXIL size / `phi` reduction passes to un-quarantine `warm-bad.txt` and `CS_ShadowRenderTiled` on Intel IGC.

Before opening a PR, please run the full check suite (matching `.github/workflows/ci.yml`):
```powershell
cargo xtask policy
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
```

---

## Fork Lineage &amp; Credits

This repository is built directly on the open-source work of the Xbox Series X|S compatibility community — thank you to every author and contributor:

- **[@Marvisak](https://github.com/Marvisak)** — **[VIctory](https://github.com/Marvisak/VIctory)**: the original Rust Xbox Series X|S (Scarlett) GDK / D3D12.X compatibility layer and RDNA2 -> DXIL translator.
- **[@PastiiJay](https://github.com/PastiiJay)** — **[KLBF Lab](https://github.com/PastiiJay/klbf-lab)**: our direct base repository (AMD/general rendering stability fixes, `VICTORY_AMBIENT`, plane composition, resilient pipeline pre-build, shared FPS measurement method, and user guide).
- **[@fxceless](https://github.com/fxceless)** (`hyphennn`) — **[victory-fork](https://github.com/fxceless/victory-fork)**: major GPU and shader improvements ported into this build (`pareto-residency`, `shadow::exact` / `VICTORY_VIEW_BYTES`, `VICTORY_HEAP_SYNC`, `VICTORY_VIEW_GUARD`, `d16` integer typed buffers + `SLOT_TABLE_STRIDES`, `resource.rs` Wave32 `lanes.guards`, `rpcrt4` HLE, `CopyTextureRegion` guards, `movie_plane` &amp; `hot_textures`).
- **[@myokex](https://github.com/myokex)** — **[victory-amd](https://github.com/myokex/victory-amd)**: pipeline retention across runs, placed texture sweep, and large-dispatch splitting.
- **[@DexNom](https://github.com/DexNom)** (`STRIDE_CBV` / PR #66) and **[@AvatarManz](https://github.com/AvatarManz)** (2048 sampler heap / PR #121, single-wave group widening / PR #109).
- **[@Geckomacabre](https://github.com/Geckomacabre)** (`vx-layer`), **[@MiamiGame](https://github.com/MiamiGame)** ([XTP](https://github.com/MiamiGame/XTP)), **[@zocram4cc](https://github.com/zocram4cc)**, **[@BrokeAsh](https://github.com/BrokeAsh)**, **[@gmankab](https://github.com/gmankab)**, **[@HandshakeHackin](https://github.com/HandshakeHackin)**, **JappertjeV**, and upstream VIctory PRs (#334, #1271, #1366, #1393, #1599, #1696).

### License

Licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)), preserving all upstream copyright notices from VIctory, `fxceless/victory-fork`, and KLBF Lab. Product and vendor names (Xbox, DirectX, Intel Arc, XeSS, AMD, NVIDIA) belong to their respective owners; this project is independent and not affiliated with them.
