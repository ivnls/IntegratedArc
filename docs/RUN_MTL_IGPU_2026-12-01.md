# Run Log — Intel Arc iGPU (Meteor Lake) · 2026-12-01

**Goal:** verify that this fork of VIctory (Xbox Series X|S → D3D12 compatibility layer,
tuned for the Intel Arc A580 8 GB) runs the title dumped at `E:\x` on the machine below,
pre-build its pipeline cache across two strided shards, then launch the game and record
what actually happened.

**Related docs:** [Roadmap & Open Issues](ROADMAP.md) · [Arc A580 Port Log](ARC_A580_PORT_LOG.md) ·
[Setup Guide](GUIDE.md)

**TL;DR (§6):** the layer boots the title, holds the front-end at 30 fps with no errors and
no dropped draws, and reaches world entry. `TdrDelay = 60` clears the 2 s watchdog. Past
that there are two walls: `0x887A0006` device losses that coincide with this host dropping
into Modern Standby every few minutes, and a deterministic title-side `write` to `0x0` at
game image `+0x23CF683` while a prestream submission has not retired after 18 s. The
1280×720 / XeSS-off / forced-single-submit runs still die at the same instruction, and a
control run with the host's idle sleep disabled reproduces it with **no** standby event in
the window — so resolution, XeSS, the submit policy and power state are all ruled out. The
`buffer view that is not there (slot 1, dword 16)` line that precedes every crash was
instrumented (§5.9): it is a **ray-tracing acceleration-structure** view that the layer
cannot resolve (`buffer_range` has no RTAS case) while the BVH builder is off, read by RT
compute shaders that the name-based "no BVH" guard does not catch — a layer gap, not a title
null. It was fixed and guarded (§5.10), and the crash did **not** move — so it is not the
cause. The real cause (§5.11–§5.13): mesh pipelines **loaded from the pipeline library**
hang a mesh `ExecuteIndirect` in the prestream, and the `+0x23CF683` write is the title's own
~30 s GPU-hang watchdog. With `VICTORY_PIPELINE_LIBRARY=0` (pipelines made fresh, default
loop limit) the hang is gone, the world renders (~4,000–5,000 draws/frame at 0.5–1 fps, intro
audio playing), and a new title breakpoint at `+0x23D8F03` (wall 3) ends the run ~25 s later.
Wall 3 was DirectStorage reads the kernel refused (fixed in `dstorage.rs`, §5.15), and the black
3D view was the title's console FSR4 upscaler running un-intercepted with `VICTORY_XESS=0`
(§5.16): with XeSS on, the opening cutscene's 3D world is **on screen** (dark ground, missing
indirect light), until host memory runs out after 5–8 minutes (wall 4). The 128 MiB residency clamp
seen at startup was a log artifact (§4.3): the live budget is 8,302 MiB.

---

## 1. Host hardware & software

| Item | Value |
| :--- | :--- |
| Machine | LENOVO 83GM |
| CPU | Intel Core Ultra 5 125H — 14C / 18T (Meteor Lake-H) |
| GPU | **Intel Arc Graphics (integrated, Meteor Lake)** — `VEN_8086&DEV_7D55` |
| GPU driver | **32.0.101.8132** |
| GPU memory (adapter-reported) | **128 MB dedicated** (shared system memory via WDDM) |
| RAM | 15.4 GB (16 GB) |
| Page file | `C:\pagefile.sys` 32 GiB allocated |
| Commit limit | 47.4 GB |
| OS | Windows 11 Home Single Language, build **26300** x64 |
| Build | commit `724872b` (branch `main`), `victory 0.1.0` (release) |

**Bundled runtime:**

| Component | Version / state |
| :--- | :--- |
| D3D12 Agility SDK (`D3D12\D3D12Core.dll`) | 1.620.2.0 — **not used** (see §4.2) |
| DXC (`dxcompiler.dll` / `dxil.dll`) | 1.9.2609.5 — detected `(1, 9)` |
| XeSS (`libxess.dll`) | 2.0.2.68 |
| XeLL (`libxell.dll`) | 1.3.2.10 |
| XeSS frame generation (`libxess_fg.dll`) | **absent** (FG disabled) |
| Intel `igdext64.dll` | loaded from DriverStore, ext version 4.16.0 |

**Title dump (`E:\x`):**

| File | Size |
| :--- | ---: |
| `levels.rpf` | 72,627 MB |
| `audio.rpf` | 27,221 MB |
| `movies.rpf` | 8,423 MB |
| `navmeshes.rpf` | 6,397 MB |
| `packs.rpf` | 4,576 MB |
| `anim.rpf` | 4,203 MB |
| `data.rpf` | 459 MB |
| `shaders.rpf` | 393 MB (25,471 graphics + 2,693 compute pipelines) |
| `gameos.xvd` | 332 MB |
| `textures.rpf` | 184 MB |
| `game_scarlett_master.exe` | 115 MB |
| `common.rpf` | 6 MB |

**Launcher profile:** `launch_arc_a580.cmd` defaults — Series S console profile,
`VICTORY_VRAM_CEILING_MB=7168`, XeSS-SR quality + XeLL (FG off),
`VICTORY_TEXTURE_MAX_DIM=1024`, mip drop 2, stride-CBV/helper-own/group-sync ABI on,
DRED + markers on, `VICTORY_D3D12_BACKGROUND=0`.

---

## 2. Pipeline pre-build

Command (2 isolated shard processes, 2 jobs each, `--prebuild-fast`, Stage-1 blobs with
async Stage-2 in game):

```powershell
$env:VICTORY_NO_PAUSE='1'
$env:VICTORY_PREBUILD_SHARDS='2'
cmd /c launch_arc_a580.cmd --prebuild-fast "E:\x\shaders.rpf"
```

| Shard | Result | Detail |
| :--- | :--- | :--- |
| **1/2** | **OK** — 2,944.5 s | 8,634 made + 1,305 found in library + 5,410 already listed; **375** refused; library saved (`host-pipelines.bin`, 685 MB) |
| **0/2** | **FAILED** — 130 s | only **21 made**, then **device removed `0x887A0005`**; the other **10,293** pipelines were refused by the dead device |

The failure is a **TDR during heavy compute-pipeline creation**: the first 21 shard-0
pipelines took ~39 s (~1.9 s each) and Windows' default 2-second `TdrDelay` reset the
adapter. The process exited `0` and reported "all shards completed", but 21/10,867 is
not a usable shard.

### 2.1 Shard-0 recovery

`scripts/prebuild_shard.ps1` re-runs one strided shard with the **same** `VICTORY_*`
environment as the launcher (so the cache keys match), per-attempt logs, and retry on
`0x887A0005` / watchdog exit `3`. Shard 0 was re-run **alone** (the original run had both
shards competing for the same iGPU):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\prebuild_shard.ps1 `
    -Shard 0/2 -Shaders "E:\x\shaders.rpf" -Jobs 2 -MaxAttempts 4
```

| Attempt | Wall time | Made | From library | Refused | Device removed |
| :---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 193.7 s | 21 | 21 | 12,979 | **yes** (`0x887A0005`) |
| 2 | 79.6 s | 21 | 0 | 12,979 | **yes** (`0x887A0005`) |
| 3 | 651.9 s | **4,442** | **8,169** | **374** | **no — completed** |

**Outcome:** shard 0 completed. On attempt 3 the process loaded shard 1's 685 MB
`host-pipelines.bin` (**8,169 pipelines found in the library**), built the remaining
**4,442**, and refused only **374** — the same order as shard 1's 375. The shared library
grew to **858 MB** (`prebuilt-pipelines-s0.txt` now lists 12,674 keys).

The two failed attempts are the same failure as the original run: the adapter is reset by
Windows after ~21 heavy compute pipelines. Attempt 3 escaping that proves the reset is a
**timing/threshold** issue (2 s TDR), not a specific bad pipeline, and that running the
shard alone changes the odds enough to get through.

**Combined pre-build coverage:**

| Shard | Made | From library | Already listed | Refused |
| :--- | ---: | ---: | ---: | ---: |
| 1/2 (original run) | 8,634 | 1,305 | 5,410 | 375 |
| 0/2 (attempt 3) | 4,442 | 8,169 | 63 | 374 |
| **Library total** | — | — | — | `host-pipelines.bin` **858 MB** |

After the game ran and built the world's remaining pipelines, the library was written
again and reached **873,161,717 bytes (873 MB)**; the 21:35 launch then grew it to
**873,172,643 bytes** and run 4 saved a 40,556-byte `early-pipelines.txt`.

The pre-build then replaced that file: the next three runs read **858,397,013 B** (the
recovery's own last save), **858,564,113 B** and **863,585,224 B** — each one exactly the
size the previous run had just saved (§5.5). So the pre-built pipelines did reach
`host-pipelines.bin` and were read by the game, but the file did not stay put: the 720p run
in §5.6 read **873,172,643 B** again. The host's clock is corrected by hours at a time and
the machine keeps dropping into Modern Standby, so the file state across those transitions
is not trustworthy; treat the pre-build's library as proven-but-not-durable on this host.

---

## 3. Host capability probes (from the shard-0 log)

| Probe | Value | Meaning |
| :--- | :--- | :--- |
| `host wave lanes` | min 8 / max 32, compute 32 | Meteor Lake compute GPUs report Wave32; mode `Auto` |
| `host barycentrics support` | `false` | `SV_Barycentrics` stripped, fallback interpolation |
| `vram_mb` | **128** | **DXGI reports only 128 MB dedicated VRAM for the iGPU** |
| `is_8gb_class` | `true` | classifier matches the A580 profile |
| `residency_soft_mib` / `residency_hard_mib` | **128 / 128** | ceiling `min(7168, vram=128)` clamps the whole residency manager to 128 MiB |
| `cpu_visible_vram_quota_mib` | `0` | no CPU-visible VRAM quota |
| `gpu_upload_native` | `true` | `D3D12_HEAP_TYPE_GPU_UPLOAD` probed OK |
| `xmx_enabled` | **`false`** | **no XMX on the iGPU** → XeSS-SR falls back or is unavailable |
| `async_compute_supported` | `false` | no async-compute queue |
| `has_cached_blob` | **`false`** | Intel PSO blob cache unavailable → every pipeline is a cold compile |
| `command_throttle` | `true` | Intel queue-throttle policy available |
| `rebar_ready` | **`false`** | no Resizable BAR |
| `has_cpu_visible_vram` | `true` (but total/free = 0 MiB) | extension reports 0 usable |

---

## 4. Findings

### 4.1 The iGPU is not a verified target

The Arc A580 profile is calibrated for **8 GB dedicated VRAM, Xe-HPG, XMX, ReBAR**.
Meteor Lake's iGPU has **128 MB "dedicated" + shared RAM**, **no XMX**, **no ReBAR**, and
**no Intel PSO blob cache**. Of the profile's assumptions, only the `is_8gb_class` branch
matches — and it matches on a value (128 MB) that is not actually 8 GB.

### 4.2 Agility SDK falls back to the system D3D12

`ID3D12SDKConfiguration1::CreateDeviceFactory` fails with `0x887E0003`
("invalid SDK version configuration") for SDK 620, so the host uses the **system**
`d3d12.dll` (`agility_sdk=None`). On Windows 11 build 26300 the system runtime is new
enough that the run still proceeds, but this is a deviation from the documented stack.

### 4.3 `residency_hard_mib=128` is a startup log artifact, not the live budget

The device-creation line says `vram_mb=128 is_8gb_class=true residency_soft_mib=128
residency_hard_mib=128`, which reads as if the whole residency budget were 128 MiB. It is not.
That line calls `vram_ceilings(desc.DedicatedVideoMemory)`, i.e. it passes the 128 MiB
*dedicated* slice where the function expects a *DXGI local budget*; the 128 MiB is then also
applied as the `dxgi_budget - 256 MiB` clamp, so the printed ceilings come out as 128/128.

The value the runtime actually uses is sampled from
`IDXGIAdapter3::QueryVideoMemoryInfo(LOCAL)` in the once-per-second sweep. The measured line
from the first instrumented run (run 10, §5.9) is:

```
dxgi_budget_mib=8302 vram_used_mib=147 dedicated_mib=128
soft_ceiling_mib=6737 hard_ceiling_mib=7168 is_8gb_class=true
```

So the local budget really is ~8.1 GiB (shared system memory), and the ceilings land on the
launcher's `VICTORY_VRAM_CEILING_MB=7168` with the usual 94 % soft ceiling. Texture admission
(`resource::room`, `pool::room`, `shadow`) already takes the real budget as an argument, so it
was never starved by 128 MiB. The startup line is fixed in `host.rs` (pass `0` there, since no
budget exists yet at device creation); change 6 of §6 is therefore **withdrawn**.

### 4.4 The load-time wait budgets assume a watchdog larger than Windows' default

`pipeline/make.rs` deliberately lets a world-entry frame wait **4 s** for a graphics
pipeline and **12 s** for a compute pipeline (the ones that unpack a world's models),
with **120 s** of total wait per load. Those numbers are written for the console's
watchdog (the comment cites 30 s) or a tuned PC. A stock Windows install has
`TdrDelay = 2 s`, so the first heavy world frame is expected to remove the device — and
it does (§5.2, `0x887A0006`). Raising `TdrDelay`/`TdrDdiDelay` is therefore a
**prerequisite** for integrated-GPU testing, not an optimisation.

---

## 5. Game launch

### 5.1 First launch (no input)

```powershell
$env:VICTORY_NO_PAUSE='1'
cmd /c launch_arc_a580.cmd --no-intro "E:\x\game_scarlett_master.exe"
```

Log: `%LOCALAPPDATA%\victory\logs\arc_a580_20261201_234645.log` (2.6 MB, 3,991 lines).

**Startup — everything the run needs came up:**

| Stage | Observed |
| :--- | :--- |
| Loader | title image mapped, static TLS redirected, `victory-image-b99f876b74d4a77f.dll` |
| Virtual drives | `G:` → `E:\x`, `T:` → title temp; title storage 2048 MB |
| Console profile | `Xbox Series S` |
| Device | `Intel(R) Arc(TM) Graphics` `8086:7D55`, `vram_mb=128`, `agility_sdk=None` (system D3D12) |
| XeSS-SR | FFX upscaler intercepted → `backend="xess-sr"`, output **1920×1080**, `quality=Quality`, temp 19 MiB + 52 MiB, 249 descriptors |
| XeLL | `libxell 1.3.2` initialized, `fg_enabled=false` |
| Wrong-pipeline drops | **0** (`dropped 0 without a host pipeline`) — the 858 MB cache from §2 is doing its job |

**Runtime — 16.7 minutes, 27,413 frames:**

| Metric | Value |
| :--- | :--- |
| Frame rate | **30.2 fps average** (range 8.8 – 39.1), every frame ~33.3 ms (vsync-locked) |
| GPU busy (host's own clock) | **19 – 21%** early, up to **58%** at the end |
| Draws/frame | 1 – 54 (front-end UI scale) |
| `world_frames` | **0 for the entire run** → the title never entered the 3D world |
| Device removed / TDR | **none** |
| `ERROR` / `panic` | **0 / 0** |
| Shutdown | survived the probe's process kill; needed `taskkill /F /T` (`victory.exe` pid 2380, 3.95 GB) |

**Warnings (55 total, all benign or host-side):**

| Warning | Count | Note |
| :--- | ---: | :--- |
| `pipeline creation method that is not implemented` | 29 | slots `0x1c8` (up to **16,384** calls) and `0x218`; titles degrade gracefully, no drop |
| depth-bounds test enabled but host pipeline omits it | 4 | draws pass at every depth (visual-only risk) |
| `slow host submission` | 5 | 390 – 506 ms; single-submit anti-TDR engages briefly (`slow-submit-cooldown`) then disengages |
| memory pressure (frame 17,133) | 1 | `physical_free_mib=2888`; cleared 5 min later at 5,149 MiB free |

**Interpretation:** the layer is stable on this iGPU — no TDR, no crash, no missing-pipeline
drops — but the run only exercised the front-end. `VICTORY_KEYS` (keyboard → stand-in
gamepad, `Enter` = A) was therefore used for a second launch to reach gameplay; see §5.2.

### 5.2 Second launch (scripted gamepad input) — world entry

Same command, plus:

```powershell
$env:VICTORY_KEYS='100:Enter,125:Enter,150:Enter,175:Enter,200:Enter,225:Enter,250:Down,254:Enter,280:Enter,310:Enter,340:Enter,380:Enter,420:Enter,480:Enter,540:Enter,600:Enter'
```

Log: `arc_a580_20261202_000504.log` (2.96 MB, 5,581 lines). `Enter` = pad **A** through
the keyboard-to-gamepad fallback, so the title could be driven without a physical pad.

**The input worked — the title entered the world.** Timeline (local time):

| Time | State |
| :--- | :--- |
| 00:05:04 | process start, Series S profile, XeSS-SR 1920×1080 |
| 00:05:04 – 00:12:39 | front-end, 30 fps, 8–9 draws/frame |
| **00:12:39** | `world-entry single-list submission engaged (anti-TDR) reason="shader-warm-burst"` |
| 00:13:02 | **0.9 fps**, 1,055 ms/frame, 95.6 MB copies, **26 draws/frame** |
| 00:13:15 | **0.1 fps**, 12.3 s/frame, 417.5 MB copies, **526 draws/frame** |
| 00:13:29 | 0.1 fps, 13.9 s/frame, 150.9 MB copies, **3,648 draws/frame** |
| 00:13:54 | **0.0 fps**, 23.8 s/frame, 87.7 MB copies, **3,081 draws/frame** |
| **00:14:00** | **device removed `0x887A0006` (DEVICE_HUNG)** while waiting **5,273.9 ms** for a 7-list submission; a compute PSO had been compiling for **4,213.1 ms** |

So the world was **actually rendering** (3,648 draws/frame, 2,541 indirect mesh groups
asked per frame) — the first 3D frames were simply 1–24 seconds long, dominated by
streaming from the external HDD (87–417 MB of copies per frame, 50–124 MB of textures).

**Crash detail.** `0x887A0006`, not the `0x887A0005` seen during pre-build. The layer's
own log names the fatal moment: the submitting thread waited 5.3 s for the card while a
4.2 s compute-pipeline compile ran; Windows' **2 s `TdrDelay`** fired. The
`0x887A0006` handler is already in the code (`World-entry individual command list
submission guard`), and it engaged from 00:12:39 onward — but it only splits command
lists; it cannot make a >2 s GPU/compile wait legal.

**Why 2 s is enough to kill world entry (from the source):**

| Constant / knob | Value | Meaning |
| :--- | ---: | :--- |
| `LOADING_FRAME` | 4 s | a graphics pipeline may be waited for this long during loading |
| `LOADING_FRAME_COMPUTE` | **12 s** | a compute pass that unpacks the world is waited for **up to 12 s** |
| `VICTORY_PIPELINE_GATE_S` (default) | **120 s** | total wait allowed across the whole load |
| Windows `TdrDelay` (default) | **2 s** | the watchdog the layer's budgets are **not** written against |

The layer's design explicitly assumes a watchdog in the console/30 s class (the comment
says "the title's GPU watchdog bounds one frame's (30 s)"). On a stock Windows install the
2 s watchdog is the binding constraint, and **no in-game setting can fix that** — the
budgets must be raised on the host.

**New findings from this run:**

| Finding | Detail |
| :--- | :--- |
| Cache grew and persisted | `pipeline library: saved 863,585,224 bytes` mid-run (858 → 863.6 MB); newly built world pipelines are now in the library and queued for early prewarm next run |
| 10 library entries failed to load | `the library did not load it: 0x80070057` → recompiled at 1.2–3.8 s each; entries exist but deserialize as `E_INVALIDARG` |
| 8 host pipelines refused | 5 **mesh** + 3 compute, all `0x80070057`, right before the crash (00:13:37–39) |
| Descriptor heap cap hit | `host descriptor heap capped at 1000000; slots past it read a null slot count=1245184` |
| Memory pressure | `physical_free_mib=2575` at 00:12:41, exactly at world entry |

### 5.3 Third launch (prewarmed cache, no registry change)

Log: `arc_a580_20261202_001552.log` (4.0 MB, 7,720 lines). Denser input (`Enter` every
20 s from t+60 s), same launcher, no registry changes.

**Result: world entry reached again, and the first world frame still died — same opcode,
same mesh, same watchdog.**

| Time | State |
| :--- | :--- |
| 00:15:52 – 00:27:14 | front-end, 30 fps, 8–9 draws/frame (12 min — the denser `Enter` schedule skipped past the menu slower than run 2) |
| **00:27:19** | `world-entry single-list submission engaged (anti-TDR) reason="first-world-frame"` (8 lists) |
| 00:27:22 | `reason="shader-warm-burst"`, **47 pipelines being made** |
| **00:27:41** | **device removed `0x887A0006`** — submitting thread waited **3,394 ms**; a full-library serialise had been running **1,713.7 ms**; **275,919 objects released at once** |

The crash is the **same command as run 2**: `command 148 (op 5/ExecuteIndirect)` on mesh
`4adfa13bea1c556a`, inside a list that stopped at command 148 of 816. The cache prewarm
did help — compile times this run were 0.2–670 ms instead of 1.2–3.8 s — but the first
world frame still asks the GPU for 3.4 s of uninterrupted work, and the 2 s watchdog fires
before it finishes. Neither run ever completed a world frame with `world_frames > 0`.

**Root cause found for the cache-load failures (`0x80070057`).** The fatal diagnostic
prints the library's own state:

> `its file is mapped (863585224 bytes), the handle kept open; this run replaced the file
> under the mapping 7 times, last 76.8 s ago; … 120 of the 192512 pages looked at read as
> zeros now (the first is page 6169): the library's contents were lost there`

Saving the library by **renaming over the file while it is still mapped** leaves holes in
the mapping. Any pipeline record that overlaps those pages then fails to deserialize with
`E_INVALIDARG`, is recompiled, and is saved again — this run had **30** such failures (run
2: 10), plus **11** outright host refusals. It is not why the run crashed, but it burns
seconds of compile time exactly during world entry and it grows with each save. This is a
fork bug worth a fix (save to a new file, close the mapping, then rename).

---


### 5.4 Fourth launch (TdrDelay = 60, rebooted) — the 2 s timeout is cleared, the title then crashes

`TdrDelay = 60` / `TdrDdiDelay = 60` were written to `GraphicsDrivers` and the machine was
rebooted (boot 21:32:56, probe started 21:50:57; `TdrLevel` left unset). The two values are
read at boot, so this is the first run that actually had a 60 s watchdog.

Log: `arc_a580_20261201_215057.log` (3.73 MB, 7,235 lines). Wall clock 721 s; `victory.exe`
disappeared at t+663 s, taken down by the title's own crash handler. A second, independent
launch of the same build (`arc_a580_20261201_213443.log`, 8,278 lines) ran 21:34–21:48 and
died the same way; its Breakpad dump survives as well.

| Time | State |
| :--- | :--- |
| 21:50:57 – 22:00:26 | front-end, locked 30 fps, 1–11 draws/frame, 0 errors, 0 missing-pipeline drops |
| 22:00:26 | world entry again; batching at 2,031 groups; 126,629 texture slots placed so far |
| **22:01:03.2** | `world-entry single-list submission engaged reason="first-world-frame"` (8 lists) — ~40 pipelines first-bound in 200 ms |
| 22:01:03.4 | disengaged; `host mesh pipeline refused 0x80070057` ×2 (`4ef35022…`, `aa017fca…`) |
| 22:01:05.2 | `reason="shader-warm-burst"` re-engaged; 50,456 buffer views made ready (**1,389 MB of views, 3,081 ms**); XeSS-SR 1280×720 → 1920×1080 |
| 22:01:05.3 | `a shader takes the address of a buffer view that is not there: it reads 0 slot=1 dword=16` |
| 22:01:09 → 27 | one `execute` submission (186 ops, 122 markers) **still running after 18 s** → `pre-watchdog dump`; DRED answers `0x887A0022`, **no breadcrumbs** |
| **22:01:39** | title crashes: `0xC0000005`, **write to address 0x0**, RIP in the game image at `+0x23CF683` |

**Result: the 2 s timeout is gone; this run gets further than any before.**

* Zero `0x887A0006` and zero `ERROR` lines in the layer. The 18 s submission stayed alive
  for its whole length — change 1 (§6) does exactly what it was supposed to do.
* The title's own simulation got further than the layer's counters suggest: it reached the
  intro mission `fbk_stry000_FBK_STRY000_INTRO_min` ("Prestream Metadata"), player at
  `-1782.7, -1913.0, 5.03`, **3,803 streaming requests**, `TileHeap 1,789 / 3,977 MB`,
  `memory.load_percent 88`, after **10m04s / 4,767 frames** of game time (the earlier
  launch: **12m57s / 8,144 frames**).
* `world_frames` never left 0 because `note_frame_presented` only counts frames with
  ≥ 500 draws, and the title never presented one — it never left the prestream.

**The crash is deterministic and it is in title code.** Both Breakpad dumps (22:01:39 and
21:48:19, different PIDs, different amounts of game time behind them) stop at the **same**
instruction — game image `victory-image-b99f876b74d4a77f.dll` `+0x23CF683` — with the same
exception parameters (`write`, address `0x0`) and the same crash context:

```
GFX Queue: 65555136
Unsignaled CrossQueueBarrier: cf82834d
Camera Position: <-1782.299927, -1915.168213, 5.711162>
TileHeap: used (1789Mb) - total (3977Mb)
Streaming Requests: 3803
```

The module list from the dump shows `igd12um64xeh.dll`, `igd12umd64.dll`, `igc64.dll`,
`D3D12Core.dll` and `dxgi.dll` all loaded and **not** the faulting module; `victory.exe` is
not it either. The write to `0x0` happens in the title's own GPU-barrier bookkeeping,
~30 s after the submission that never finished (started 22:01:09, crashed 22:01:39).

This host has `async_compute_supported=false`, and the layer never logs a
`a queue is told to wait for a fence` call at all (the first eight would be printed), i.e.
the title orders graphics/compute with its **own** barrier objects and only retired
submissions signal them. With one prestream submission needing > 18 s on the iGPU, that
barrier is still unsignaled when the title stops waiting, and the housekeeping around it
dereferences a null. The remaining blocker is therefore no longer watchdog policy: it is
**30 s of GPU backlog at world entry plus a title-side null write that follows it**.

### 5.5 Launches with the 2-shard pre-build present — `0x887A0006` returns, and the host powers down under it

Three further launches are in `%LOCALAPPDATA%\victory\logs`, all with the default profile
(`VICTORY_XESS=1`, display 3840×2160, `VICTORY_WORLD_SINGLE_SUBMIT=auto`) and the host
still on the 21:32:56 boot with `TdrDelay = 60`:

| Log | Library it read | What happened |
| :--- | :--- | :--- |
| `arc_a580_20261201_234645.log` | 858,397,013 (the recovery's last save) | front-end for the whole 15-minute probe window; `reason="slow-submit-cooldown"` engaged at 16.5 min, then the probe tore it down — no world entry |
| `arc_a580_20261202_000504.log` | 858,564,113 (run 5's last save) | world entry ~9 min in; **`0x887A0006`** during `single-list submission (list 2 of 7)` |
| `arc_a580_20261202_001552.log` | 863,585,224 (run 6's last save) | world entry ~11.4 min in; **`0x887A0006`** during `single-list submission (list 2 of 8)` |

Each run reads the library file the one before it left, and the first link of that chain is
the recovery's own last save — so the pre-build's pipelines *were* on disk and *were* used.
The layer names the exact command in flight when the device went away:

```
a list stopped at command 106 of 622 (op 5)
  command 102 (op 5/ExecuteIndirect): indirect k=10 max=1 [mesh db875f50a166bd91]
  command 105 ... [mesh 4adfa13bea1c556a]
device removed: O GPU não responderá a mais comandos, muito provavelmente devido a um
comando inválido repassado pelo aplicativo de chamada. (0x887A0006)
```

`4adfa13bea1c556a` is the mesh that stops runs 2 and 3 too. But that string is the generic
`DEVICE_REMOVED` text this Intel driver returns for `0x887A0006`; it names the last command
in flight, it does **not** establish that the command was invalid. **The host's power state
is the other half of the story.**

#### The host drops to Modern Standby every few minutes

`Microsoft-Windows-Kernel-Power` 506/507 shows the machine entering Modern Standby on an
idle timeout every 2–6 minutes for the whole session (21:45, 22:04, 22:07, 22:08, 22:09,
22:13, 22:21, 22:26 …). The layer sees the transition: in the 720p run (§5.6) the sample
right after one of them — entry at **22:26:36**, sample at +497 s = **22:26:38** — is
**6.8 fps / 147.6 ms/frame**, against **30.0 fps / 33.4 ms/frame** ten seconds earlier, and
back to 26–30 fps at +558 s. That is a ~60 s GPU stall with the game untouched.

Runs 6 and 7 sit inside the same pattern: standby entries fall inside their windows and the
removals follow. Absolute times on this host are not reliable: `/Kernel-General` logged a
**−10,799,359 ms (≈ −3 h)** step at 21:28:44 (record 5404). The 506/507 records written
before that step keep the old clock (record ids 5339–5398) and still display 22:54–00:16, so
they look like events *after* this run when they are older. Order records by **record id**,
not by displayed time — the probe's in-run sample is the load-bearing evidence, not the
cross-log joins.

Practical consequence: every long run on this machine crosses a standby window, so
`0x887A0006` here cannot be read as "the layer sent an invalid command" without a run that
holds the host awake — which §5.7 is.

#### What the two pre-build lists do (and do not do)

`prebuilt-pipelines*.txt` is read **only by the pre-build** (`apps/victory/src/prebuild.rs`,
to skip keys a later run of the same shard already made). A game run never reads those
files — it consumes `cache/pipelines/host-pipelines.bin` and `cache/shaders/` only. The
shard-0 recovery left list files with different translation tags:

| File | Header |
| :--- | :--- |
| `prebuilt-pipelines-s0.txt` | `library 858397013 tag b9121ee5ec238f9a` |
| `prebuilt-pipelines-s1.txt`, `-s2`, `-s3` | `tag 7efd657e04e97aed` |

`scripts\prebuild_shard.ps1` mirrored the launcher by matching only plain `set "NAME=VALUE"`
lines, while `launch_arc_a580.cmd` writes its defaults as `if not defined NAME set "…"`, so
the recovery ran with `VICTORY_INTEL_CACHED_BLOB` and `VICTORY_WAVE_SIZE_MODE` unset and
hashing a different tag (both feed `prebuild_tag()`). The script now understands the
guarded form and captures all 52 names. The effect of the mismatch was confined to
resume bookkeeping: a later shard cannot skip the s0 keys and would rebuild them, but the
pipelines themselves are in the library and reach a run normally.

One loose end from the 720p launch: it loaded **873,172,643** bytes — byte-for-byte the size
the 21:34 launch saved — while runs 5–7 read the 858–863 MB chain above. So whichever file
was written after run 7 was not there when §5.6 started: the pre-build's library is proven
to reach a run (runs 5–7) but did not survive to §5.6, and only the pre-build's shader
translations in `cache/shaders` were still in play there.

### 5.6 The 720p / no-XeSS / forced-single-submit run — the same null write, earlier

All three changes at once, with the host held out of Modern Standby for the whole run:

| Knob | Value | Confirmed by the log |
| :--- | :--- | :--- |
| `VICTORY_DISPLAY_MODE` | `1280x720` | `display mode reported to the title width=1280 height=720` |
| `VICTORY_XESS` / `VICTORY_XELL` | `0` / `0` | `ffx upscaler interception state intercepted=false backend="console-dll" victory_xess="0"` |
| `VICTORY_WORLD_SINGLE_SUBMIT` | `1` | `single-list submission engaged (anti-TDR) reason="always"` at t+3 min, `lists=1` |
| power | `SetThreadExecutionState(SYSTEM_REQUIRED\|DISPLAY_REQUIRED)` | no standby entry after 22:26:36 |

Log: `arc_a580_20261201_221819.log` (7,317 lines). The front-end ran at 30 fps and 8–11
draws/frame for the whole 11.5 minutes; the only wobble is the 6.8 fps / 147.6 ms sample at
the 22:26:36 standby entry described in §5.5, recovered by the next sample. World entry
never produced a ≥ 500-draw frame (`world_frames=0`, max 11 draws/frame).

| Time (local) | State |
| :--- | :--- |
| 22:18:31 | 1280×720 reported; XeSS interception off; library 873 MB mapped |
| 22:18:41 | forced single-list submission on, `reason="always"` |
| 22:26:36 | the one standby entry of the run (6.8 fps / 147.6 ms next sample, §5.5) |
| 22:29:54 | prestream: **53,238** view slots / **53,151** views / 3,753 copies / **1,487 MB** / **3,426 ms** |
| 22:30:16 | `GPU submission still running after 18 s (pre-watchdog dump)` |
| **22:30:30** | title crash handler — `victory-20261201-223030-10540.crash.log`: 11m32s, frame 7,185, 3,616 streaming requests, `Unsignaled CrossQueueBarrier: cf82834d` |

The dump is the same crash as run 4, at the same instruction:

```
EXCEPTION code=0xC0000005  params=0x1, 0x0        (write to address 0x0)
at victory-image-b99f876b74d4a77f.dll +0x23CF683
```

No `0x887A0006`, no device removal, 9 mesh pipelines refused with `0x80070057` along the
way. Side by side with run 4 (§5.4):

| | run 4 | §5.6 |
| :--- | :--- | :--- |
| Render target | 3840×2160, XeSS 1280×720→1920×1080 | 1280×720, XeSS off |
| Submission policy | `auto`, engaged at the first world frame | `always`, from t+3 min |
| Prestream views | 50,456 / 1,389 MB / 3,081 ms | 53,238 / 1,487 MB / 3,426 ms |
| Submission still running | 18 s | 18 s |
| Crash | `write 0x0` @ `+0x23CF683`, barrier `cf82834d` | **identical** |
| Device removed | no | no |

**Result: resolution and XeSS are not the trigger, and neither is the submission policy.**
Halving the pixel count and removing the upscaler left the prestream cost in the same range
(1,487 MB of buffer views at 720p against 1,389 MB at 2160p) — that submission is bound by
the data it moves from the dump on `E:` (an external HDD), not by pixels. The common factor
in both crashes is a prestream submission that has not retired after 18 s while the title's
`CrossQueueBarrier` `cf82834d` is still unsignaled; the title then writes through a null
pointer at `+0x23CF683` in its own code. Same instruction, same barrier, same phase, two
unrelated render settings: this is the title-side failure to fix before calling the iGPU
"too slow".

### 5.7 Control run — Modern Standby off, the same null write still arrives

§5.6 was still exposed to the sleep transitions of §5.5 (one of them lands inside its window
and produces the 6.8 fps sample). For this run the host's idle sleep was disabled at the
source — `STANDBYIDLE` set to `0` on AC and DC, `HIBERNATEIDLE` to never on AC — and a
`SetThreadExecutionState` helper held the machine awake as well. `Kernel-Power` logged **no
506/507 event** between 22:39 and 22:52, so nothing in this run can be attributed to a power
transition.

Log: `arc_a580_20261201_223931.log` (7,390 lines, **0 ERROR**, 79 `WARN`). Same profile as
§5.6: 1280×720, XeSS/XeLL off, `single-list submission ... reason="always"` from t+18 s.

| Time (local) | State |
| :--- | :--- |
| 22:39:35 | XeSS interception off, 1280×720 reported |
| 22:39:40 | library **873,172,643 B** mapped |
| 22:39:49 | forced single-list submission on, `reason="always"`, `lists=1` |
| 22:50:19 | library checkpoint: `saved bytes=0 early=1,231 made=0 loaded=1,084` |
| 22:50:21 | prestream: **52,446** slots / **52,343** views / 3,771 copies / **1,494 MB** / **3,442 ms** |
| 22:50:23 | `a shader takes the address of a buffer view that is not there: it reads 0 slot=1 dword=16` |
| 22:50:25 | `made=41 loaded=1,146` (the world's last pipelines), 9 mesh refusals `0x80070057` |
| 22:50:43 | `GPU submission still running after 18 s (pre-watchdog dump)` |
| **22:50:57** | title crash handler — 10m49s, frame 5,909, `Prestream Metadata`, `Unsignaled CrossQueueBarrier: 3569acdc` |

Front-end again at 30 fps / 8–11 draws/frame for the whole window; `world_frames=0`. The dump
(`0315aefd-…dmp`, 52.5 MB) is the **same fault** as every other post-prestream run:

```
EXCEPTION code=0xC0000005  params=0x1, 0x0        (write to address 0x0)
at victory-image-b99f876b74d4a77f.dll +0x23CF683
```

**Wall 2 is not a power event.** With no sleep transition anywhere in the window, the same
`write` to `0x0` at the same instruction arrives on the same 18 s submission. The
`CrossQueueBarrier` id is *not* stable between runs (`3569acdc` here, `cf82834d` in §5.6) —
it is a per-run handle, so only the faulting instruction is a reliable key. `0x887A0006`
never appears and the device is never removed.

#### The `buffer view that is not there` line

Every run that reaches the prestream logs this exactly once, seconds before the 18 s
submission — including the runs that then fault at `+0x23CF683`:

| Log | Where it lands |
| :--- | :--- |
| `arc_a580_20261201_213443.log` (the 21:34 launch) | 21:47:45, before its `+0x23CF683` crash |
| `arc_a580_20261201_215057.log` (run 4, §5.4) | 22:01:05, before its `+0x23CF683` crash |
| `arc_a580_20261201_221819.log` (§5.6) | 22:29:55, before the §5.6 crash |
| `arc_a580_20261201_223931.log` (§5.7) | 22:50:23, before this crash |
| `arc_a580_20261202_001552.log` (run 7) | 7 s before its `0x887A0006` |
| `arc_a580_20261202_083902.log` (run 9, §5.8) | 08:53:05, 20 s before its `+0x23CF683` crash |

It comes from `victory_gpu::draw` (`crates/victory-gpu/src/draw.rs:786`): a translated shader
asks the host for the GPU address of a buffer view (`USER_VIEW_ADDRESS`) at **root table slot
1, dword 16**, and the descriptor resolved there is **not a buffer view**, so the layer hands
the shader address `0` (`descriptor::host::buffer_range` returns `None` for a texture or an
unrecorded handle). That is as far as the log can take it: a shader reading a null address is
also what a title's deliberate *null descriptor* looks like, so this is a **lead, not a
proof** of the root cause. What it does establish is that the failing stage is the same in all
six runs and that it is reachable with the pipeline library fully populated
(`made=0 loaded=1,084` at 22:50:19) — the crash is not a missing-pipeline problem.

### 5.8 Runs 8 and 9 — after the pre-build, the same wall

The library finished at 23:46 (§5.3). Runs 5–7 (23:46, 00:05, 00:15) already showed it reaching
the game; two later runs complete the set:

| Run | Window / log | What happened |
| :--- | :--- | :--- |
| 8 | 07:46:18–07:54:20, `arc_a580_20261202_074613.log` | front-end at 30 fps / 8–9 draws/frame, `world_frames=0`, no `not there`, no device removal; it was **ended before the first-world-frame submission** (the window closed at 07:54:19 and the host slept 7 s later) |
| 9 | 08:39:04–08:53:39, `arc_a580_20261202_083902.log` | at 08:53:04 the first-world-frame single-list submission engages (`lists=8`, `made=0 loaded=1,085`); at 08:53:05 the `not there` line (slot 1, dword 16); at 08:53:26 `GPU submission still running after 18 s`; dump `d6697457-…dmp` at 08:53:39 |

Run 9 is the **default launcher profile** (3840×2160, XeSS-SR on) — not the 720p profile of
§5.6/§5.7 — and its dump is the same fault:

```
EXCEPTION code=0xC0000005  params=0x1, 0x0        (write to address 0x0)
at victory-image-b99f876b74d4a77f.dll +0x23CF683
```

`Kernel-Power` logged no 506/507 event between 08:39 and 08:53 (the last transition was an
exit at 08:38:23), so this repeat is power-independent as well. Wall 2 now stands at both ends
of the configuration range (720p/XeSS off in §5.6/§5.7, 2160p/XeSS on in run 9), with the library
full, and `world_frames=0` in every run — the title never presents a world frame before it faults.
Run 7's `0x887A0006` (00:15) and run 6's (00:05) both sit in windows with `Kernel-Power` 506/507
transitions, so wall 1 remains the power-event wall; run 8's end is a host sleep, not a fault.

Two hypotheses survive §5.7 and §5.8, and they are distinguishable:

| # | Hypothesis | Test |
| :---: | :--- | :--- |
| H1 | the prestream submission cannot retire in time because its data sits on the external HDD | move the dump to an internal SSD and re-run this profile |
| H2 | the layer resolves (slot 1, dword 16) to a non-buffer descriptor when the title expects a buffer | log the table handle and the descriptor kind at that index, and whether the title ever binds a buffer there |

### 5.9 Run 10 — H2 instrumented: the missing "buffer" is a ray-tracing acceleration structure

Build with the H2 probe (`draw.rs::host_word` logs the first 8 misses with the raw descriptor
record; `residency::refresh` logs the live DXGI budget once). Same profile as §5.7
(1280×720, XeSS off, `VICTORY_WORLD_SINGLE_SUBMIT=1`, standby off).
Log `arc_a580_20261202_223216.log`, dump `9248d9c7-…dmp`, crash context
`victory-20261202-224438-16960.crash.log`.

| Time | Event |
| :--- | :--- |
| 22:32:25 | adapter line (still the old 128/128 artifact, see §4.3) |
| 22:32:34 | `dxgi_budget_mib=8302 … soft_ceiling_mib=6737 hard_ceiling_mib=7168` |
| 22:32–22:44 | front-end, 30 fps, 8–10 draws/frame |
| 22:44:04 | prestream views ready: 39,986 views / 1,264 MB / 1,949 ms; peak **4,416 draws/frame** at 0.4 fps |
| 22:44:04.567 | first bind of compute `3592426e3e9142d8` (the same shader bound right before the miss in run 9) |
| 22:44:04.574 | `title memory by address: a shader reads or writes through raw addresses` |
| 22:44:04.58–.66 | **8 H2 lines** (below) |
| 22:44:25 | `GPU submission still running after 18 s` |
| 22:44:38 | title crash: `0xC0000005`, `0x1, 0x0`, **`+0x23CF683`** — same instruction as the run 4, §5.6, §5.7 and run 9 dumps; frame 10,059, `Prestream Metadata`, barrier `cf82834d`; no `Kernel-Power` event 22:25–22:50, no device removal |

The probe output (pipelines `3592426e3e9142d8` and `f22a76fcb967ee59`, both compute):

```
slot=1 dword=16 in_heap=true tagged=true words=[vVIE, 7936, 1]
  view=Shader(0, Some([0, 11, 5768, 0, 1552320000, 9, 0, 0, 0, 0]))  range=None
slot=1 dword=32  … words=[vVIE, 7931, 1]  view=Shader(0, [0, 11, 0x1688, 0, 0x5C57B600, 9, …])
slot=1 dword=48  … words=[vVIE, 7941, 1]  view=Shader(0, [0, 11, 0x1688, 0, 0x5CA08E00, 9, …])
slot=1 dword=8   … (f22a76fc) same record as dword=16
```

Decoded as a `D3D12_SHADER_RESOURCE_VIEW_DESC`:

| Word | Value | Meaning |
| :---: | :--- | :--- |
| 0 | `0` | `DXGI_FORMAT_UNKNOWN` |
| 1 | `11` | **`D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`** |
| 2 | `5768` = `0x1688` | default 4-component mapping |
| 4–5 | `0x9_5C868600` (and `0x9_5C57B600`, `0x9_5CA08E00`) | `RaytracingAccelerationStructure.Location` — a GPU VA in title memory |
| resource | `0` | null — **mandatory** for an acceleration-structure SRV in D3D12 |

**H2 is answered.** The descriptor is neither a title null descriptor nor a stale/untagged
record: it is a live, correctly tagged generation-1 view of three different **ray-tracing
acceleration structures** (TLAS/BLAS) at real title addresses. The layer returns `0` because
`descriptor::host::buffer_range` only knows buffer SRVs/UAVs and placed buffers; an RTAS view
has a null resource and its address in the description, so it falls to `_ => None`. This is
a **layer resolution gap**, not a title bug.

Two facts limit what fixing the gap alone would do:

- the title's structure builder (`XboxBvhBuilder.dll` programs) is **off by default** — it
  runs only with `VICTORY_BVH_BUILDER=1` (`pipeline.rs::builder_runs`) — so the memory at
  those addresses is never built on the host even if the right address were passed;
- the guard that leaves out ray-tracing shaders when no BVH is built
  (`pipeline/make.rs::match_left_out`, active on Intel) matches by **shader name**
  (`CS_RaytracingResolve`, `CS_Raytrace`, `image_bvh`, …). `3592426e3e9142d8` and
  `f22a76fcb967ee59` are not caught: they are RT consumers that slipped past the name list,
  run, and walk an acceleration structure from address `0` through the
  title-memory-by-address path.

**What this does and does not prove.** The miss is now explained and it is a layer gap on the
ray-tracing path. The causal link to the CPU-side `write 0x0` is still circumstantial: the 18 s
submission dump lists list #0 (3 compute + 20 mesh pipelines) and does not name
`3592426e…`, so the stuck submission may be a later one queued behind it. The decisive test is
to stop those dispatches and see whether `+0x23CF683` moves (change 3 in §6).

### 5.10 Runs 11 and 12 — RT readers dropped: the crash does not move (H2 ruled out as cause)

The layer now (a) resolves an acceleration-structure view to its `Location`
(`descriptor::acceleration_structure`, used by `host_word`), and (b) while the BVH builder is
off, drops compute dispatches whose tables hold such a view
(`draw.rs::reads_unbuilt_structure`; `VICTORY_RT_UNBUILT_DROP=0` turns it off).

**Run 11** (`arc_a580_20261202_230256.log`) is **invalid as a test**: the guard sat only in
`dispatch`, and `3592426e…`/`f22a76fc…` arrive through `ExecuteIndirect`. Only `32ed072b…`
(direct) was dropped; the other two ran — now with the real address of a structure nothing
built. The 18 s warning came at 23:18:00, and at 23:18:14 the process froze (0 CPU, log
stopped, a **0-byte** minidump) — the title's crash handler hung instead of writing the dump.
It was killed by hand. What it shows: handing the real address without a built structure
changes the symptom (hang instead of crash); it is not a fix.

**Run 12** (`arc_a580_20261202_232341.log`), guard also in `execute_indirect`:

| Time | Event |
| :--- | :--- |
| 23:36:19 | prestream views ready: 59,501 views / 1,593 MB / 1,987 ms |
| 23:36:20.68–.84 | **7 distinct RT compute shaders dropped** (`3592426e`, `f22a76fc`, `36f04a4e`, `a1b20bc4`, `17829ac7`, `e8c96235`, `afeea48b` via indirect; `32ed072b` direct), ≥16 drops; **0** `not there` lines |
| 23:36:40 | `GPU submission still running after 18 s` — list #0 again opens with compute `3b471c12…`, `9146291b…`, `9f017d90…` |
| 23:36:53 | title crash: `0xC0000005`, `0x1, 0x0`, **`+0x23CF683`**; frame 5,315, `Prestream Metadata`, barrier **`cf82834d`**; no device removal |

**Result: H2 is a real layer gap but not the cause of wall 2.** With every RT reader kept off
the GPU, the same submission still fails to retire within 18 s and the title faults at the same
instruction with the same unsignaled barrier. What remains common to all seven crashing runs is
the stuck prestream submission itself, whose list #0 begins with the same three compute
pipelines (`3b471c122be79b3e`, `9146291b38ea9ce1`, `9f017d9011377efa`) every time. That list
is the next thing to take apart (per-op GPU timing / breadcrumbs of list #0).

The RT guard stays in: it is correct behaviour on any host with the builder off (the
alternative is shaders walking memory nothing built), and it removes noise from the next
investigation.

**Kernel watchdog evidence.** On 2026-12-02 23:03:27 WER uploaded queued reports: four
`LiveKernelEvent 0x141` (`VIDEO_ENGINE_TIMEOUT_DETECTED`) with dumps
`WATCHDOG-20261201-2149/2202/2231/2251.dmp`, and one `BlueScreen 0x19C`
(`WIN32K_POWER_WATCHDOG_TIMEOUT`, `120226-12375-01.dmp`). 22:51 is the §5.7 crash window: the
GPU engine did time out at kernel level in runs that the layer saw only as an 18 s submission
plus a title crash, without a device removal. This is consistent with the stuck-submission
reading of wall 2.

### 5.11 Runs 13 and 14 — wall 2 is the title's GPU-hang watchdog over a hung mesh `ExecuteIndirect`

**Where the GPU stops.** The 18 s dump carries live breadcrumbs (`live_bc`: the last marker
the GPU started and the last it finished). Across every run that reached the prestream:

| Log | GPU in (started / finished) |
| :--- | :--- |
| `20261201_213443` | #61 / #60 of 109 — `ExecuteIndirect` mesh `8a1dba33b00fc298` + pixel `428832e0a62f137f` |
| `20261201_215057` | #61 / #60 of 122 — same draw |
| `20261201_221819` (§5.6) | #53 / #52 of 124 — same draw |
| `20261201_223931` (§5.7) | #97 / #95 of 376 — `ExecuteIndirect` mesh `4adfa13bea1c556a` (the wall-1 shader) |
| `20261202_083902` (run 9) | #53 / #52 of 147 — `8a1dba33…` |
| `20261202_223216` (run 10) | #61 / #60 of 127 — `8a1dba33…` |
| `20261202_230256` (run 11) | #68 / #67 of 179 — `8a1dba33…` |
| `20261202_232341` (run 12) | #70 / #69 of 196 — `8a1dba33…` |

The three compute pipelines at the head of list #0 (`3b471c12…`, `9146291b…`, `9f017d90…`) are
the first markers and have **finished**; the GPU is inside a single-record (`max=1`) mesh
`ExecuteIndirect`.

**Run 13** (`arc_a580_20261202_234558.log`, `VICTORY_SKIP_PIPELINES=39f0e9aeb156a61c,
8a1dba33b00fc298,4adfa13bea1c556a`): with both shaders skipped the GPU simply stops further on,
at #104 / #102 of 123 (`ExecuteIndirect` mesh `8321022826281144`), and the title crashes at
`+0x23CF683` again. **It is not one shader**: the failure is a class of mesh `ExecuteIndirect`
draws in the prestream list.

**The crash is the title's watchdog.** Time from the start of the stuck submission to the
crash, in every run with both timestamps: 32.4, 30.7, 32.1, 32.7, 30.6, 30.9, 30.8 s. The
layer's own comment (`host.rs`, `wait_submission_or_dump`) cites a "title's ~29.4 s hang
watchdog"; the title's crash context reports the `Unsignaled CrossQueueBarrier`; and a `write`
to `0x0` is a deliberate crash. Wall 2 is therefore not a title bug triggered by the layer —
it is the title giving up on a GPU submission that never finishes.

**Run 14** (`arc_a580_20261202_235959.log`, base profile) adds progress samples every 2 s after
the 18 s dump (`host.rs::bc_progress`):

```
age  started finished/total  fence completed/target  GPU in
20 s   68      67/158         130523/130524           ExecuteIndirect mesh 8a1dba33… pixel 428832e0…
22 s   68      67/158         130523/130524           (same)
24 s   68      67/158         130523/130524           (same)
26 s   68      67/158         130523/130524           (same)
28 s   68      67/158         130523/130524           (same)
~30 s  title crash, +0x23CF683
```

**Hung, not slow**: no marker and no fence progress for 10 s inside one single-record mesh
draw. Together with the kernel's `0x141` engine timeouts about a minute after each crash (the
work was still on the engine after the process died), the remaining question is why those mesh
`ExecuteIndirect` draws never finish on this iGPU: arguments the layer rewrites (indirect
compaction/batching), or a loop in the translated mesh shader that does not terminate.

### 5.12 Runs 15 and 16 — the hang is a translated loop: with a lower loop limit the world renders

**Run 15** (`arc_a580_20261203_001348.log`, `VICTORY_INDIRECT_COMPACT=0`,
`VICTORY_INDIRECT_BATCH=0`): same hang in the same draw (#55 / #54 of 128, mesh `8a1dba33…`),
no progress from 20 s to 32 s, crash at `+0x23CF683`. **The layer's handling of indirect
arguments is ruled out.**

**Run 16** (`arc_a580_20261203_003051.log`, `VICTORY_SHADER_LOOP_LIMIT=16384` instead of the
default 2^20 per lane per loop entry; the setting is part of the cache key, so 1,116 pipelines
were made again during the run):

| Time | Event |
| :--- | :--- |
| 00:43:47 | prestream views ready: 61,399 views / 1,583 MB / 2,750 ms |
| 00:43:56 | 1.2 fps, **880 draws/frame** |
| 00:44:02 | 0.5 fps, **4,847 draws/frame**, 1,126 ms/frame on the GPU |
| 00:44:07 | 0.6 fps, **4,991 draws/frame** |
| 00:44:04 | first `local VRAM pressure` (6,229 MiB used of a 7,692 MiB budget) |
| — | **no** `GPU submission still running after 18 s` at all |
| 00:44:12 | title crash, **a different one**: `0x80000003` (breakpoint) at **`+0x23D8F03`**; barrier `f8dcd913`; frame 9,793, `Game Physical` 1,283 / 1,339 MB, title `Pool` 267.2 / 270.5 MB, host `memory.load_percent=91` |

The host heard the characters' voices during this run: the intro scene's audio played while
the world rendered at ~0.5 fps.

**Result.** Bounding translated loops removes wall 2: the mesh `ExecuteIndirect` that hung in
every earlier run now finishes, the prestream retires, and the title renders the world for the
first time on this host. So the hang is a loop in the translated mesh shader (`8a1dba33…`, and
the others of §5.11) that does not leave within 2^20 iterations per lane — with nested loops
or per-entry counting that is effectively never. The global limit is a diagnostic, not the fix:
it changes every shader, and a too-low limit can cut legitimate loops short. The fix is to find
which loop in `8a1dba33b00fc298` fails to exit on this host and why (an exit condition read
from memory the layer does not supply, a wave/lane intrinsic that differs on Xe-LPG, …).

> **Superseded by §5.13:** the loop limit was a confounder. It is part of the cache key, so
> run 16 also made every pipeline fresh instead of loading them from the library; with the
> default loop limit and the library off, the hang is gone as well.

**Wall 3** is the new breakpoint at `+0x23D8F03`, 0x9880 bytes from the wall-2 instruction and
25 s after the prestream finished, while frames took 1.7–1.9 s. It is a title-side
`__debugbreak`; whether it is another stall check (frame time, a second barrier) or a memory
assert (the title's pool is 98.8 % full) is not known yet.

### 5.13 Runs 17 and 18 — the hang comes from the pipeline library, not from loops

**Run 17** (`arc_a580_20261203_005226.log`, 7 min, `VICTORY_SHADER_SAVE`): the translator now
counts the loop back edges whose cap leaves through `ret` (`loop_aborts` on the
`shader translated` line; a lane that returns early never reaches a later group barrier). Of
1,382 translations: vertex 0/145, pixel 0/518, **mesh 0/232**, compute 24/487. The hanging
mesh shaders (`8a1dba33…`, `8321…`, `4adfa13b…`) and pixel `428832e0…` all have
`loop_aborts=0`, so a barrier deadlock from the loop cap is **ruled out**. Their console and
translated forms were saved for later analysis.

That left a confounder in §5.12: every hanging run had loaded ~1,100 pipelines from
`host-pipelines.bin` (`made=0–41, loaded=1,082–1,150`), and the one that passed had made them
fresh (`made=1,116, loaded=91`).

**Run 18** (`arc_a580_20261203_010026.log`): **default loop limit**, `VICTORY_PIPELINE_LIBRARY=0`.

| | Library on (runs 10–15) | Library off (run 18) |
| :--- | :--- | :--- |
| Pipelines | `made≈0–41, loaded≈1,100` | **`made=1,208, loaded=0`** |
| 18 s submission | every run, hung in a mesh `ExecuteIndirect` | **none** |
| World | never rendered | **rendered**: 4,076–4,179 draws/frame, 0.7–1.0 fps |
| End | `+0x23CF683` (title GPU-hang watchdog) | `+0x23D8F03` breakpoint (wall 3), barrier `f8dcd913`, frame 11,547 |

**Result: wall 2 is caused by pipelines loaded from the pipeline library.** Made fresh by the
driver, the same shaders run; loaded from `host-pipelines.bin`, a class of mesh pipelines
hangs the GPU. This is consistent with §5.3 (the library writer saved under a live mapping
and zeroed 120 pages) — a cached blob that the driver accepts but that does not execute
correctly — though which entries are bad is not identified yet. Change 5 of §6 (fix the
library writer) becomes the fix for wall 2; until then, `VICTORY_PIPELINE_LIBRARY=0` is the
workaround on this host, at the cost of making ~1,200 pipelines at each start (it reached the
prestream in 11 minutes, about as before).

**Wall 3** reproduces identically with the library off (`+0x23D8F03`, barrier `f8dcd913`, the
title's pool at 98.8 %, ~25 s into world rendering at ~1 fps). It is the next open item.

### 5.14 Captured world frames (2026-12-04)

Diagnostics build (`--features xess,diagnostics`, `target\diagbuild`), same profile as run 18
(`VICTORY_PIPELINE_LIBRARY=0`, 720p, XeSS off, single submit), with `VICTORY_CAPTURE`,
`VICTORY_CAPTURE_WORLD=1` and, in the last run, `VICTORY_DUMP_TARGETS=1`.

**Capture fix.** `capture::read_back` only ran on the single-layer present path (`copied`).
This title presents several layers, which `record_layers` composes into the back buffer, so no
frame was ever saved. The layered path now reads the composed back buffer back as well
(`host.rs`, diagnostics only): 1,356 PNGs in the first run with the fix.

| Run log | First world frame (≥500 draws) | Wall 3 after | What was captured |
| :--- | :--- | :--- | :--- |
| `arc_a580_20261204_115702` | 21529 | ~5 s | ops lists only (no PNG yet; layered path not read) |
| `arc_a580_20261204_091251` | 21516 | ~20 s | presented frames 21516–21524: loading art up to 21504, then black with film grain (0–2 of 255) and, on **21518**, the opening caption **"[VICE CITY, DOIS ANOS ATRÁS]"** — the scene opens on a fade from black |
| `arc_a580_20261204_092946` | 20702 | **68 s** | render targets of world frames +1, +2, +6, +30: **232 targets in frame 20732**, up to **8,471 draws/frame** |

Frame 20732 (world +30) targets show the first in-engine world on this host: a street at dusk
with power lines, a large tree, buildings and city lights in the distance, and the protagonist
in the foreground —
`frame-20732-200-…-f24.png` (normals), `-172-…-f87` / `-174-…-f28` (packed G-buffer),
`-265-…-f49` (material), and `-108-…-640x360-f10.png` (lit HDR scene colour, before tonemap
and the opening fade). The presented output is still black there because the cutscene fades in
from black; wall 3 ends the run before the fade completes.

So the layer renders the world correctly enough to produce a lit, recognisable G-buffer and
scene colour on Meteor Lake's iGPU. What keeps it off the screen is wall 3, not rendering.

### 5.15 Wall 3 found and fixed: DirectStorage reads the kernel refused

**What the title does at `+0x23D8F03`** (`dumpbin /DISASM` of the image): function
`0x1423D8E70` takes an object from a table (`[rcx+70h]` + index × `[rcx+88h]`), calls its
virtual method 1 with `(&out, 2, size, 0, 1, 1)` and executes `int 3` if `out` is null — an
assert on a failed load/allocation, reached from a virtual call at `+0x2593E8E`. (Wall 2's
`+0x23CF683` is the title's fatal-error routine: it decodes a 12-byte obfuscated reason and
writes `0x4D8BD421` to address 0.)

**What precedes it, in every wall-3 run:** 1–3 `dstorage: request failed: copying … hr=0x800706f8`
lines, 1.5–26 s before the assert. `0x800706F8` is `ERROR_INVALID_USER_BUFFER`; all are raw
(uncompressed) DirectStorage copies, which the layer reads with the kernel straight into title
memory.

**Fix** (`crates/victory-hle/src/modules/dstorage.rs`):

1. the raw read holds `victory_gpu::title_memory_reading` over the destination, so the runtime
   cannot remap those bytes during the kernel's write;
2. if the kernel still refuses the destination, the request is read into a buffer of ours and
   copied in user mode — only after `VirtualQuery` shows every page committed and writable —
   and the region is logged.

(A first test run, `arc_a580_20261204_115348.log`, still failed: the diagnostics target's
`victory-hle` was stale — cargo reported it "Fresh" — so it ran without the change. After
`cargo clean -p victory-hle` the strings were verified inside the exe.)

**Result** (`arc_a580_20261204_121049.log`, diagnostics build, library off, 720p):

| | Before | After |
| :--- | :--- | :--- |
| `dstorage: request failed` | 1–3 per run | **0** |
| Destinations refused by the kernel | (failed) | **13**, all copied through the buffer |
| Their memory | — | every one `MEM_COMMIT`, `PAGE_READWRITE`, **`MEM_MAPPED`** |
| Assert `+0x23D8F03` | 8–31 s into the world | **none, no dump** |
| Time in the world | ≤ 68 s | **~8.5 min** (15:22:52–15:31:18), 0.2–2.6 fps |

So the kernel refuses I/O into some mapped views the runtime backs title memory with (a race
with remapping was not the cause: holding the mapping alone did not help); a user-mode copy
into the same pages works. Wall 3 is gone.

**What the run shows** (106 presented world frames captured): the opening cutscene plays on —
its credits roll across minutes (`frame-20028`, `-20260`, `-20324`, `-20556`: "Character Art
Direction", "Environment Art Direction", "Technical Art Direction", "Visual Development"), and
`frame-19956` shows the HUD with the contact card "BF / GRETA" and the **3D-rendered minimap**.
The main 3D view stays black in every presented frame although the lit scene colour exists
(§5.14): a post-processing/composition problem, the next item.

**Wall 4**: the run ended at 15:31:18 with `a host command list did not close (0x8007000E,
not enough memory)` — host memory exhaustion on this 15.4 GB machine after 8.5 min in the
world; no title crash.

### 5.16 The 3D view on screen: the black world was the console FSR4 upscaler

With `VICTORY_XESS=0` (the 720p test profile of §5.6 onward) the layer does **not** intercept
the title's upscaler (`ffx upscaler interception state intercepted=false backend="console-dll"`):
the title loads `amd_fidelityfx_upscaler_xbox.dll` and runs the console FSR4, whose pipeline
deserialization fails 37 times (`DeserializeComputePipelineStateX FAILED hr=0x80004001 …
falling back to NewBE`). The 3D view goes through that upscaler and came out black; the UI,
a separate present layer, did not — hence credits and HUD over black (§5.15).

Run `arc_a580_20261204_123641.log`: same diagnostics build and profile (720p, single submit,
library off, capture on) but with XeSS left on (launcher default `VICTORY_XESS=1`), so the
upscaler is intercepted (`intercepted=true backend="xess-sr"`).

| | XeSS off (console FSR4) | XeSS on (intercepted → XeSS-SR) |
| :--- | :--- | :--- |
| Presented world frames with a lit centre (mean > 10/255) | 0 | **41 of 46** |
| Centre brightness of the brightest frames | 0.4 | **59–75** |
| PNG size of a world frame | ~550 KB | ~1.7–1.9 MB |
| DirectStorage | — | 11 refused destinations copied through the buffer, 0 failures |
| Peak | — | 6,188 draws/frame |
| End | — | `0x8007000E` (wall 4) ~5 min into the world (15:51:02–15:55:55), no title crash |

`frame-23557.png` / `frame-23591.png` (capture folder `capture6`) show the opening cutscene
on screen: overcast dusk sky, bare trees, power lines and poles, buildings and a lit shelter,
city lights in the distance and the protagonist from behind. Ground and foreground are very
dark — consistent with the indirect light that is missing while the ray-tracing passes are left
out (no BVH) — but the 3D world is drawn, upscaled and presented.

**Profile that shows the world on this host:** `VICTORY_PIPELINE_LIBRARY=0`, XeSS on (default),
the DirectStorage fix of §5.15, `VICTORY_DISPLAY_MODE=1280x720`, `VICTORY_WORLD_SINGLE_SUBMIT=1`.
Do **not** set `VICTORY_XESS=0` on this title: without interception its console FSR4 output is
black.

### 5.17 Missing textures: the bindless texture queue

The host saw many textures missing in the world. At the end of the §5.16 run the queue of
textures picked by index held **35,582 slots, 30,289 due** (the oldest written 351 frames —
about 5 minutes — earlier) and 2,120 waiting for their memory; staging averaged 44 MB and
19 ms a frame, with 10 VRAM-pressure transitions.

Limits found in `draw.rs` (texture pass): at most 4,096 due slots looked at per pass; no new
host texture while `resource::room` says the card is full (on this iGPU the "card" is the
6.7 GiB shared budget); 64 MB a frame under memory pressure, 16 MB when critical; and a fixed
**128 MB a frame for "8 GB class" cards** — which the iGPU is, since it reports 128 MiB
dedicated. That last cap paces PCIe copies on a discrete card; on an integrated GPU staging is
a copy within system RAM. Change: `residency::is_integrated()` (dedicated < 1 GiB) and the
128 MB cap now applies only to discrete 8 GB cards; pressure limits still apply.

Run `arc_a580_20261204_201517.log` (diagnostics build, XeSS on, library off, the change above
plus `VICTORY_TEXTURE_CATCHUP=1`), queue against world time:

| World time | §5.16 run: due / waiting for memory | This run: due / waiting for memory |
| :--- | :--- | :--- |
| ~30 s | 16,830 / 12,277 | 11,550 / 15,215 |
| ~100 s | 24,828 / 13,263 | 23,996 / 12,731 |
| ~135–170 s | 26,388 / 11,587 | 28,380 / 6,216 |
| ~200–270 s | 26,260–30,107 / 1,887–6,030 | 18,087–26,644 / 2,144–3,527 |
| ~300–400 s | (run over: out of memory at ~290 s) | **7,159–19,555** / 1,998–3,043 |
| Mean fps in the world | 1.20 | 1.88 |
| End | `0x8007000E` after ~5 min | probe time limit after ~7 min, **no** out-of-memory |

The backlog does drain this time (7,159 due at 365 s), but the two runs are not a clean A/B
(the cutscene reaches different shots at the same world time). Captured frames late in the run
(`frame-22941`, `frame-22965`) show a street at golden hour — trees, palms, street lights,
parked cars — and two characters drawn as low-detail models with flat materials: what is still
missing is mostly the characters' high-detail assets, not world textures.

The emulated console is the **Xbox Series S** profile (`VICTORY_CONSOLE=series-s`; the title's
crash context reports `Lockhart`).

### 5.18 Title memory in place (zero copy on the iGPU): works, does not pay

`inplace.rs` can open title memory as a host heap (`OpenExistingHeapFromAddress[1]`,
`OpenExistingHeapFromFileMapping`) and place buffers over it, so shaders use the title's bytes
with no host copy — the console's one memory. Off by default (`VICTORY_INPLACE`).

**Probe on this driver** (`VICTORY_INPLACE_PROBE=1`, `arc_a580_20261204_204826.log`): private
memory in place reads/writes OK both ways; a committed section in place OK (even with the view
read-only or unmapped); the page pool's **reserved** section is refused (`0x80070057`) — the pool
would have to be created `SEC_COMMIT`. Census: title buffers 3,268 in private memory committed
whole (211 MB), 108 one run of a section (135 MB), 21 scattered pages (382 MB); the largest
section, 3,977 MB, is the title's texture heap (textures cannot be in place: console tiling).

World-time averages, first 300 s, same profile otherwise (diagnostics build, capture on):

| | Baseline (`201517`) | `VICTORY_INPLACE=1` (`204826`) | `VICTORY_INPLACE=2` (`210840`) |
| :--- | :--- | :--- | :--- |
| In place | — | ~70 windows, ~320 MB | ~72 windows ~340 MB + **3,278 title buffers 67 MB** |
| fps | 1.95 | 1.84 | 1.55 |
| GPU ms/frame | 412 | 468 | 529 |
| Copy refreshes / frame | 11,011 (9.1 GB) | 11,333 (9.0 GB) | 13,064 (10.1 GB) |
| End | time limit | out of memory ~6 min | out of memory ~4.5 min |

No driver refusal and no error — but no gain: the 9–10 GB/frame of refresh traffic is not in
the memory that can be placed (it is in scattered view pages and the texture heap), and opening
memory in place pins pages, so host memory ran out sooner. Making the pool `SEC_COMMIT` would
reach only ~135 MB more of buffers: **not pursued**. `VICTORY_INPLACE` stays off.

### 5.19 Cutting the title down: victory-rx580's skip lists and quality patches

victory-rx580 (the RX 580 fork, same title) cuts work two ways; both carry over:

- **Skip lists** — shader hashes per effect group (`rx580/skip/skip_*.txt`). Our hashes match
  theirs (fog 109 of 129, water 74 of 175, DOF 26 of 46 … seen in our runs), so the lists work
  here through `VICTORY_SKIP_PIPELINES` with no code. Cut 1: `fog`, `fogvol`, `dof`,
  `farshadow`, `refl`, `cloudbake`, `ao` and their default set (`bvhskin`, `sprays`,
  `spfilter`, `spinject`, `sptrace`, `killfx`) — 363 hashes, plus our default
  `39f0e9aeb156a61c`. Left in: `probes`/`probegather` (the ambient light hangs on them), `hzb`,
  `water`, `shadow`.
- **Quality patches** — `VICTORY_PATCH` (`rva=bytes:expected`), byte patches applied to the
  prepared image in memory only if the expected bytes match: volumetrics, LOD scale, small-object
  cull, vehicle LOD, trees, water, reflections, terrain detail and sun shadows off (ideas and
  addresses from ToLIManl/VIctory-Hydra via victory-rx580). Ported to `apps/victory/src/run.rs`
  (`apply_byte_patches`; `load` rewrites the cached image when its bytes change, so a run
  without patches gets the original back). All **36** patches matched this dump byte for byte.

World-time averages, first 300 s (diagnostics build, capture on, XeSS, library off):

| | Baseline (`201517`) | Cut 1: skips (`212741`) | Cut 2: skips + patches (`215210`) |
| :--- | :--- | :--- | :--- |
| fps | 1.95 | 2.02 | **2.21** (2.1–2.8 at the end) |
| GPU ms/frame | 412 | 383 | 378 |
| Preparing ms/frame | 83 | 81 | 71 |
| Peak draws/frame | ~6,000 | 5,383 | **1,703** (~800 late) |
| Copy refreshes / frame | 11,011 (9.1 GB) | 10,985 (8.8 GB) | **8,712 (7.1 GB)** |
| End | time limit | time limit, ~9.3 min in the world | time limit, **~10 min in the world**, no out-of-memory |

Captured frames stay coherent (`frame-21192`: the protagonist with hair, clothing and skin
detail, a parasol, trees, a wall; `frame-20816`: the "Written By" credits over a sunset with
palms). The draw count falls by more than two thirds but GPU time only ~8 %: most of the
iGPU's frame is elsewhere (a per-pass frame breakdown is the next measure). Practical gain:
+13 % fps, fewer copies, longer runs without exhausting host memory.

**Housekeeping (2026-12-04):** the PNG captures of §5.14–§5.19 had filled C: (19.2 GB, 0.8 GB
left free); they were deleted, keeping the 19 frames cited here.

### 5.20 The dump on the internal NVMe; the pipeline library is a driver problem, not corruption

On 2026-12-05 the host copied the dump to `D:\x` (a partition of the internal SK hynix NVMe;
208.62 GB, 110 files, 22 `.rpf`; the image hash is the same `b99f876b…`, and `G:` now maps to
`D:\x`). This is H1 of §5.7, finally testable.

**Loading.** Same profile as §5.19 cut 2 (skips + patches, XeSS, 720p, single submit):

| | External HDD (`E:`) | Internal NVMe (`D:`) |
| :--- | :--- | :--- |
| Launch → world prestream | ~12–13 min | **2 min 26 s** (`arc_a580_20261205_120508.log`) |
| Pipelines made fresh | ~1,200 over minutes | 881 in **8 s** (the Intel driver's own shader cache, 232 MB in `LocalLow\Intel\ShaderCache`) |
| fps in the world | 2.1–2.8 | 1.5–3.1 (unchanged: GPU-bound) |
| Time in the world | ~10 min | ~5 min, then `0x8007000E` |

The long front-end of every earlier run was the title waiting on the external HDD, not
pipeline compilation. On the NVMe the world arrives fast — and so does host memory exhaustion.

**The pipeline library.** The old `host-pipelines.bin` was set aside
(`host-pipelines.bin.bak-20261205`) and a run with the library on built a fresh one
(`arc_a580_20261205_115652.log`: 121 MB, 1,395 pipelines; that run hit `0x8007000E` after
~2 min, 13 GB private, 625 MB free). The next run loaded **1,574 pipelines from that fresh
library** (`arc_a580_20261205_115949.log`) and hit **wall 2 again**: a world submission stopped
on the GPU (fence `37097/37098` from 18 s to 30 s) and the title's watchdog crashed it. So §5.13's
cause is not a corrupt file: on this Intel driver, pipelines loaded from an
`ID3D12PipelineLibrary` hang a world submission that the same pipelines made fresh do not.
With the driver's shader cache, making them fresh costs seconds, so `VICTORY_PIPELINE_LIBRARY=0`
stays — no pre-build is needed on this host.

**Memory.** `VICTORY_VRAM_CEILING_MB=4096` (instead of the launcher's 7,168, an A580 value that on
an iGPU comes out of the same 15.4 GB of RAM) and `VICTORY_TEXTURE_MAX_DIM=512` did not move
wall 4: the process reached 13.4–13.6 GB private (1.5–2.5 GB resident, the rest paged), the host
had 477–806 MB free, and a command list failed to close with `0x8007000E` ~5 minutes into the
world. Of that, host copies of title memory are ~3 GB; the title's own memory is most of the rest.

### 5.21 A smaller streaming heap (from VIctory-xmem): no saving, and the title crashes

`VIctory-xmem` (a Linux/RADV fork) shrinks the title's streaming heap (`TileHeap`: 6,236 MiB on
Series X, 3,977 MiB on Series S) by patching the size at load (`VICTORY_TILE_HEAP_MB`, Series X
only). In this image the Series S size is the instruction at `+0x24796D3`,
`mov r9d, 0F8900000h` (`41 B9 00 00 90 F8`), selected by the `cmovne` that follows. Through our
`VICTORY_PATCH`: `0x24796d3=41b900000080:41b9000090f8` (2,048 MiB).

Run `arc_a580_20261205_123613.log` (NVMe, library off, 4 GiB ceiling, 512 px textures, cuts +
quality patches + this patch): prestream 1 min 17 s after launch; the title's crash context
shows `TileHeap: used (2048Mb) - total (2048Mb)`; process memory stayed at **13.2–13.3 GB
private** (13.4–13.6 GB without the patch); after ~4.5 min in the world the title crashed writing
to `0xC8` at `+0x2A348A` (a null object). Without the patch the same stretch used 2,630 MiB of the
heap. The heap is filled as used, so a lower ceiling saves nothing below the working set and
starves the title above it. **Dropped.**

### 5.22 Fewer layer copies (phase 1, environment only) — and the host plays

Where the 13.6 GB private of `120508` went (the layer's memory map line): the title's heaps and
views of its pages ~8.6 GB; **layer**: write-combined buffers shared with the card 3.3 GB,
windows of title memory (4 MiB grid) 2.2–2.4 GB of which only 1.58 GB were ever filled, other
large private allocations 2.7 GB, process heap 2.0 GB; host textures 1.8 GB with card memory at
4.9 GB against a 4.1 GB ceiling.

Phase 1 switches: `VICTORY_WINDOW_KB=1024` (1 MiB window grid), `VICTORY_WINDOW_TAILS=1`,
`VICTORY_KEEP_FREED=0` (empty texture-pool blocks returned at once), `VICTORY_KEEP_SNAPSHOTS_MB=64`.

| Run | Config | Memory at ~120 s of world | End |
| :--- | :--- | :--- | :--- |
| `120508` | reference | 12,893 MB private, 430 MB free, windows 2,392 MB | out of memory at 306 s |
| `124756` | phase 1 (host skipped the cutscenes) | 12,268 MB, **1,351 MB free**, windows 1,642 MB | device removed (`0x887A0005`, no TDR event) at 139 s, right after the skip |
| `125323` | phase 1 **without** tails | windows **2,937 MB** at 61 s | out of memory at **86 s** |
| `125740` | phase 1 (with tails), host playing | **~12,050 MB, stable; ~2,000 MB free**; copies 2,578 MB, windows 1,874 MB | **no failure in 1,131 s (~19 min)** of world; ended by the probe's time limit |

Without tails the finer grid copies the same memory into several windows (as `shadow.rs`
warns): worse. With tails it saves ~0.6–0.8 GB of copies and keeps ~2 GB of RAM free; the
device removal of `124756` came from the cutscene skip, not from the switches (the same config
then ran ~19 min clean).

During `125740` the host played: the title had saved its story progress when the cutscenes were
skipped (`saves/…/SARC0015~…`, an autosave, and `Player~…`), so it opened in the second scene;
the host **controlled the player** and opened the **pause menu**. Gameplay median 1.6 fps
(1.0–2.3, 720–3,565 draws/frame). The picture is very dark — only the player's hair was clearly
visible — because the indirect light (ray-traced on the console) is replaced by a weak stand-in
(`VICTORY_AMBIENT=0.5`). The progress saves were moved to
`data/7952987A/saves-backup-20261205-progress` (settings kept) to return to the opening cutscene
for comparable runs.

Next run, `arc_a580_20261205_132044.log`: phase 1 plus `VICTORY_AMBIENT=1.5` (the stand-in at
three times the launcher's 0.5), no host input, from a fresh save. The title played the **whole
opening cutscene** on its own, reached the second scene and autosaved there (new `Player~…` and
`SARC0015~…` at 13:30:32); host memory ran out at **506 s** of world against 306 s for the
reference on the same opening (+65 %), staying 0.6–0.8 GB lower until ~240 s, when the scene's
streaming pushed the windows back up (2,603 MB at 301 s). The brighter stand-in makes lit
characters readable (`keep/capture12-frame-3779-ambient1.5.png`), but backgrounds in shadow stay
black: it scales the indirect light the title still computes, it does not replace what the
skipped ray-traced passes would add.

### 5.23 Phase 2 attempt: evicting textures sooner on an iGPU — no effect, reverted

Card memory ran above the hard ceiling (4.8–5.1 GB against 4,096 MiB, `critical=true`). Under
pressure `draw.rs` evicts only bindless textures untouched for 120 frames, 64 MB a pass — 2–4 s
at a console's frame rate, ~80 s at 1.5 fps. A change for integrated GPUs (16 frames, 256 MB,
512 slots a pass) was run on the same opening from a fresh save (`arc_a580_20261205_133832.log`
against `132044`): out of memory at 521 s vs 506 s, card memory peak 5,119 vs 4,831 MB, host
textures 1,850 vs 1,864 MB, ~40 MB evicted in all. On this iGPU the card memory is mostly the
**host copies of title memory** (write-combined shared buffers, ~3.3 GB) plus ~1.85 GB of host
textures, so evicting textures cannot bring it under the ceiling. **Reverted.**

Host RAM cannot be upgraded on this machine (soldered, per the host). The remaining levers are
RAM outside the title (other programs, Defender scanning `D:\x`), tighter texture and card
ceilings, and — the large, uncertain one — mirroring title memory with fewer host copies.

### 5.24 Host-driven runs and a live menu

From here the host runs the tests: `scripts/igpu/run_igpu.ps1` (release build, no scripted
keys, no capture) starts the title with everything that proved to help — NVMe dump, library
off, 720p + XeSS, quality patches, phase-1 memory switches — and textures at most 256 px with a
3,072 MiB card ceiling (first host run, `arc_a580_20261205_135555.log`: settings applied, the
world after ~1 min, closed by the host after ~2.6 min, no failure, ~1.1 fps).

**Live skip file** (ported from victory-rx580): `VICTORY_SKIP_FILE=<path>` is re-read twice a
second (`pipeline.rs`: `live_read`, `parse_live_skips`, `live_every`, cached per pipeline). Lines:
`#` comments, `%<n>` — each following hash runs one frame in n (`%0`: never), 16-digit hashes,
`@ambient=<level>` (`ambient.rs`: the stand-in's level, per pass) and `@texmax=<pixels>`
(`resource.rs`: textures made from then on). Unlike `VICTORY_SKIP_PIPELINES`, a hash there is
still made into a host pipeline, so a pass switched back on draws at once. Test:
`live_skips_read_groups_rates_and_comments`.

victory-rx580's .NET menu needs the .NET SDK to build (the host chose not to install it), so
`scripts/igpu/menu.ps1` is a console stand-in: 23 groups from `rx580/skip` (copied to
`scripts/igpu/skip`), each off / every 2nd / every 4th frame / on, the ambient level and the
texture size; it writes `%LOCALAPPDATA%\victory-igpu\skip.txt` (whole, then renamed) and keeps
its state in `menu.json`. Its defaults are exactly the 363 hashes of cut 1 (§5.19), so
`run_igpu.ps1` now keeps only the default hash in `VICTORY_SKIP_PIPELINES` and opens the menu
beside the game (`-NoMenu` writes the file without it).

**Still too dark** (host, run `140906`): the menu had the level at 0.5 (Enter wrapped 4 → 0.5;
now Enter/+ only raise and − lowers). The estimate is built from the frame itself, so a frame
dark everywhere stays dark at any level. Added a floor: `VICTORY_AMBIENT_FLOOR=<level>` / live
`@floor=` (`ambient.rs` `least`, the cbuffer's spare word): the estimate is at least the
constant mode's light at that level, shaded in creases. Menu row "Piso de luz", default 0.15;
changes are logged (`indirect light stand-in set by the live skip file`). Shader checked with
dxc (`cs_5_1`, `raise`).

**Black textures, not light** (diagnostics run `142937`, level 4 and floor 1 still dark): the
queue of textures picked by index ended at 52,825 slots, 46,685 due, the oldest written 1,739
frames before, with 1–3.5 MB of textures staged a frame and 185 MB of title-filled host textures
against 3.7 GB of title textures without one. Cause: the 3,072 MiB card ceiling of
`run_igpu.ps1`. On the iGPU everything the layer allocates counts as card memory (render targets
1.3 GB, copies of title memory, ...); 45 s into the world it stood at 3,278 MiB (`local VRAM
pressure ... critical=true`), and `admit_texture_pass` (`residency.rs`) admits no new texture
while `vram_critical()`. Also `@texmax=256` reached only 1024 px: `VICTORY_TEXTURE_DROP_MIPS`
defaults to 2 dropped mips. `run_igpu.ps1` now sets a 6,144 MiB ceiling (the raise only lets
textures in; everything else was allocated anyway) and `TEXTURE_DROP_MIPS=4` (4096 → 256 px).
The earlier 4,096 MiB runs (§5.21–5.22) hosted 227–229 MB of textures too: the "shadowed
backgrounds still black" of §5.23 is likely the same starvation.

First run with 6,144 MiB + drop 4 (`143724`): textures flowed (12,834 title-filled host textures
alive, 515 MB — ~40 KB each, so 256 px held; queue 22,251 due with the oldest 36 frames old
instead of 1,739), but the PC's free memory was ~550–850 MB from 12 s into the world (2 GB at the
same point of `142937`; host textures 1.4–1.7 GB against 1.1–1.25 GB) and a list failed to close
with `0x8007000E` at 60 s. Textures at 256 px are cheap, but the room above 3 GiB was already
nearly all the host had. Next: a middle ceiling (`-CeilingMB 4608`), where ~1 GB of card
memory still holds ~20,000 such textures.

4,608 MiB (`144148`, 6 min, closed by the host, no failure; hair visible again, scenery black):
the world began at 4,775 MiB used with 119 MiB of textures — past the ceiling before any
texture — and the queue stood at 42,000–52,000 due for the whole run (~830 title-filled
textures, 170 MB). `room()` already keeps a texture floor (min(1 GiB, soft/6)); what stopped
them was `admit_texture_pass` refusing everything while `vram_critical()`, and the critical
eviction. So on an iGPU the title-filled textures now get their own allowance,
`VICTORY_IGPU_TEXTURE_MB` (default 768; `residency::igpu_texture_allowance`): within it the
ceiling's critical state neither stops (`admit_texture_pass`, `room`) nor evicts them
(`draw.rs` eviction and re-queue). The host-RAM gates still apply; the A580 is unaffected.
`igdext_throttle_policy_get_cached_blob_and_marker_on_arc` fails on this host (the MTL driver
lacks `_INTC_D3D12_GetCachedBlob`; file untouched); the other 183 tests pass.

With the allowance (`145607`, 4,608 MiB, 768 MB allowance, 256 px): "many more textures" (host)
— 15,222 title-filled textures alive, 698 MB (~46 KB each), queue oldest 34 frames — but the
PC was down to ~500 MB free, and a list failed to close with `0x8007000E` ~70 s into the world.
The pagefile peaked at 4.7 GB this boot. The textures' extra half GB is what was missing, so
the size goes down instead of the count: `VICTORY_TEXTURE_DROP_MIPS` may now be 5 (was capped
at 4; test extended), and `run_igpu.ps1` defaults to 128 px (`TEXTURE_DROP_MIPS=5`: 4096 → 128,
about a quarter of the bytes), a 512 MB allowance (`-TextureMB`) and the 4,608 MiB ceiling; the
menu offers 128 px and defaults to it.

128 px + 512 MB allowance (`150322`): out of memory again, 73 s into the world. The diagnostics
line shows what runs out: **the card's budget** (DXGI's share of RAM for the iGPU), 7,438 of
7,550 MB in use — not only free RAM (727 MB). Card memory just before each failure:

| Card memory (MB) | `145607` (256 px, 768 MB) | `150322` (128 px, 512 MB) |
| :--- | ---: | ---: |
| Copies of title memory (all) | 3,130 | 3,459 |
| — of them windows (over title memory of) | 2,421 (1,624) | 2,748 (1,790) |
| Host textures (all) | 1,846 | 1,613 |
| — render targets and host-written | 1,094 (474) | 1,095 (483) |
| — textures the title fills | 745 (16,179) | 512 (14,679) |
| Texture staging + snapshots + list scratch | 101 | 129 |
| Not itemized (pipelines, descriptor heaps, XeSS, driver) | 2,176 | 2,237 |
| **In use / budget** | **7,253 / 7,530** | **7,438 / 7,550** |

128 px saved only ~230 MB: most title textures are small already (35 KB each against 46). Windows
overlap — 958–1,124 MB is title memory copied more than once — and copies of title memory are
the largest item and the one that grew between the two runs.

The process map of `150322` (`memory map` line, 18:05:19): the title's heaps 2,942 MB, views of
its pages 6,074 MB, its page pool 3,977 MB (mapped, 0 in memory), process heap 1,807 MB,
write-combined 3,122 MB, other private ≥ 1 MB 4,257 MB — of them 98 allocations of exactly
32 MB (3,010 MB) and 47 write-combined of 32 MB (1,461 MB): the Intel driver's chunks, none of
our allocations is that size. Write-combined + other private ≈ 7.4 GB = the card's memory in use.

**Four changes** (host's request):

1. **Windows shared by descriptor slots** (`shadow.rs` `share`, `oldest_holder`;
   `VICTORY_WINDOW_SHARE=0` turns it off). Slots ask through `find`, which named a window by the
   ask alone, because the pass that brings a slot up to date looks it up again and must find
   the same copy; so every distinct range of the same memory was its own window. A slot's ask
   now takes the oldest window there that holds it: the slot keeps that window's buffer (so it
   is not let go) and a window made later is never older, so the lookup is stable. Draws keep
   the longest holder. `HEAP_VIEWS_ELSEWHERE` (diagnostics) counts slots whose copy differs
   from the pass's: it must stay where it was. Test: `a_slot_ask_takes_the_oldest_window_that_holds_it`.
2. **960x540 render** with XeSS: `VICTORY_FFX_SCALE=0.5` (`run_igpu.ps1 -RenderScale`, default
   0.5) — the title's scale method at `+0x28EF680` checked in the dump (both `vmovss` loads and
   the `CC` padding as `patch_ffx_scale` expects). Expect `FidelityFX render scale ... 0.5` and
   XeSS `render=[960, 540]`.
3. **Card memory by kind** (`host::tally`, diagnostics): every object `name()` names is counted
   by its name without numbers while it lives (a private-data COM object released with it takes
   its bytes off), descriptor heaps by descriptors × increment, the texture pool's blocks named;
   new line `card memory by named kind: X MB named of Y MB in use, Z MB not named; ...`.
4. **Descriptor heap at 1M**: already so on this host — the layer tries 2^21 and the driver
   refuses it (`host view heaps hold 1000000 views`, `capped at 1000000`).

**Result, `arc_a580_20261205_162232.log`** ("the best run so far", host): 960x540 confirmed
(`FidelityFX render scale at title+0x28ef680 set to 0.5`, XeSS `render=[960, 540]
upscale=[1920, 1080]`); **11.2 min in the world, no failure, closed by the host**; 2.51 fps mean
after the first minute (0.9–9.8).

| | `150322` (before, at failure, 73 s) | `162232` (steady, 100–670 s) |
| :--- | ---: | ---: |
| Card memory in use / budget | 7,438 / 7,550 MB | 6,735–7,338 / 7,607–7,686 MB |
| Windows (title memory they lie over) | 2,748 (1,790) MB | 1,741–2,382 (1,407–1,525) MB |
| Memory in more than one window | 958 MB | 300–860 MB, mostly ~400 |
| All copies of title memory | 3,459 MB | 2,429–3,075 MB |
| Title-filled textures | 14,679 (512 MB) | 14,243–17,337 (503–516 MB) |
| PC memory free | 727 MB | 377–1,347 MB |

`card memory by named kind` at the end: 5,780 MB named of 6,855 MB in use (1,075 MB not named:
pipelines' code — 2,266 alive —, the 672 lists' command allocators, the driver's own). Named:
windows of title memory 1,854; committed textures (render targets and the like) 1,247; title
buffers 893 + 510 on the card; texture pool blocks 496 (holding 415 MB of pooled textures);
depth twins 87; texture staging 80; alias copies 61; the view heap 61; list scratch 48.

Slots showing another copy than the pass brought up to date (`HEAP_VIEWS_ELSEWHERE`, since the
start): 16 at ~65 s against 6 and 10 in the two runs before, then ~0.5 a second to 347 at the
end. Not zero before either, but about twice the rate with shared windows: those views may read
stale data. Kept on; `VICTORY_WINDOW_SHARE=0` if the host sees wrong or flickering geometry.

**Output at 1600x900** (host's request: cut the output side, keep 540p). The title fixes its
output at 1920x1080 whatever display mode it is told (31 logs: display 3840x2160 or 1280x720,
always `upscale=[1920, 1080]`), so there is no layer setting. The scale method at `+0x28EF680`
has no direct callers (virtual): it takes the output (r9d, [rsp+70h]) and writes output × scale.
Of the four places in `.text` with 1920 and 1080 close together: `+0x5B37A20` is a whole
function `mov rax, 0x0000043800000780; mov [rcx+0x204], rax; ret` — a (1920, 1080) pair set on an
object, the likeliest output default; `+0x1E77AC3` is a texture's size with 1080p as fallback;
`+0x5BFA6xx` fits an aspect ratio to a 1080p reference (UI). `run_igpu.ps1 -Output WxH` (default
1600x900) patches the first: `0x5b37a20=48b84006000084030000:48b88007000038040000`, and the render
scale becomes 540 / height (0.6 → 960x540). Untested: the run must show XeSS
`upscale=[1600, 900]`; if it stays 1920x1080, that pair is something else.

Run `arc_a580_20261205_171712.log` (`-Output 1280x720`): the pair was patched (`0x5b37a20:
... -> [48, b8, 00, 05, 00, 00, d0, 02, ...]`) but XeSS still said `upscale=[1920, 1080]` — **that
pair is not the output**. The script's scale, worked out for a 720-line output (0.75), then
applied to the real 1080 lines: `render=[1440, 810]`, more than the title's own 1280x720;
committed textures 1,331 MB against 1,247, and out of memory 60 s into the world. **Reverted**:
`-Output` and the patch are gone from `run_igpu.ps1`, `-RenderScale` is 0.5 of 1920x1080 again.
Finding where the title sets its output needs following the scale method's virtual callers
(no direct ones) — not done.

### 5.25 What larp brings (ported)

`larp/` (gamingwithhomie/larp, a VIctory fork, GPL-3.0-or-later) has a map of this very build:
its hook table names functions by offset and first bytes, and all seven checked match our
`D:\x` dump byte for byte (`frame_settings_mgr_apply` `+0x1D70C40`, its update and condition,
the upscaler picker, `reset_sizes`, `bvh_alloc`, `view_init`); its UI pool patch is keyed to
blake3 `b99f876b…`, our dump's. Its memory techniques (graphics heap fed whole to one card
buffer, tiled resources, pipelines freed to disk blobs) are a different architecture (80-odd
more GPU modules); its `wcdemand` (the title's write-combined heap committed on demand) saves
commit charge, not what fails here (untouched title pages are not in memory: 2,942 MB of
heaps, 509 MB resident). Ported:

- `victory-loader/src/detour.rs` (larp's detours: a jump over the function's first whole
  instructions, compared with the image first; relay and copy in a page within rel32 reach,
  `tls::near`).
- `apps/victory/src/hooks.rs`: a detour on `frame_settings_mgr_apply` writes our values into
  the title's settings block (0x6F8 bytes) before it is applied. `VICTORY_OUTPUT=WxH` — the
  output size at +0x654/+0x658 (the title's list: 3840x2160, 2560x1440, 1920x1080, 1664x936,
  1280x720) with the Series S UI pool at `+0x247AD45` sized for it (`mov eax, 0x05200000` →
  72 MiB at 1280x720; the title asserts at `+0x247AF2D` otherwise). `VICTORY_GAME_SETTINGS=
  key=value,...` — 86 fields of larp's map (qualities 0 low .. 3 ultra). Tests: UI pool sizes
  as larp's, parsing.
- `run_igpu.ps1`: `-Output 1280x720` (default; the window is 1280x720), render scale 540 /
  output height (0.75 → 960x540), `-GameSettings igpu` (default; `none`: the title's),
  `-Keys` (VICTORY_KEYS). The `igpu` set and what the title had (Series S boot preset):
  ped/ped-prop texture max 3→0, vehicle texture max 1→0, volumetrics 4→0, mirrors 2→0,
  particles 1→0, water reflection 512x256→256x128, decoration shift 1→2, grass LOD 0.8→0.5,
  motion blur on→off (hair budget, streaming quality, weapon textures, reflections were 0
  already; `vehicle_hd_count` stays the title's 0).
- Windows let go sooner while the card's memory is pressed (`shadow.rs` `let_go_idle`: 500 ms
  and one frame instead of 2–10 s and four).

Script bugs found on the way (fixed): a setting named `KEYS` made `$settings.Keys` its value
(nothing was set); the `-Output` removal had taken `-Ambient` with it (run `172756`, scale 0.4,
ran without the stand-in); `cmd /c launch_arc_a580.cmd` needs the process's directory.

Unattended runs need a press: started from here the title waits at the account picker
("SELETOR DE CONTA (Y) / PLAYER (A)"; it did with the hook off too); `-Keys
"20:Enter,30:Enter,40:Enter"` takes it to the world.

**Runs from here** (diagnostics build, standing at the save's spawn, a prison cell):

| Run | Settings | Result |
| :--- | :--- | :--- |
| `184026` | output 1280x720, 960x540 render (`render=[960, 540] upscale=[1280, 720]`), `igpu` | world 85 s after start; **6 min, no failure** (stopped by us); card peak 7,132 / 7,602 MB at ~70 s (the point where `172756` and `171712` failed), then 6,456–6,621; committed textures 1,087–1,128 MB (1,247 at 1080p output); PC free 0.7–2.0 GB; 1.54 fps, 502 ms of GPU a frame, ~1,920 draws |
| `185013` | `igpu-fast` (adds GI, lighting, sun shadows, soft/particle shadows, subsurface, alpha transmission, deep surface, POM, fur, water lighting/SSR/simulation/waves to their lowest, SSRO 1, decals 1) | 3.5 min, no failure; 1.48 fps, **521 ms of GPU** — no gain: the title's qualities are not what costs card time here (nor is the render size: `172756` at 768x432 ran 1.3 fps). The cell looked brighter than with `igpu` |

The frame is GPU-bound (~500 ms, the card ~78 % busy by our count). Hair shows orange blocks
around the head with either set (not the settings'). The title's own Series S values of all 86
fields are logged at the first apply (`the title's own settings (larp's map)`).

### 5.26 Where the ~500 ms of card time go

`run_igpu.ps1 -Env "GPU_TIMING=1;D3D12_DRED=1"` (new `-Env`: extra layer variables) times every
command on the card (diagnostics build; DRED is needed for the notes). Run `191732`, standing
at the spawn: commands 430–490 ms a frame — indirect 250–275 ms in ~1,680, dispatches
160–195 ms in ~2,690, draws/mesh/texture/copies ~12 ms. One command dominates:

| Program (names from larp's tables) | Card time a frame |
| :--- | ---: |
| `191ecaed66eea3b1` CS_ShadowRenderTiledCascades (one indirect dispatch) | **182–224 ms** |
| `f0c91b4d2578f5bf` (unnamed; leaving it out blows the picture out: exposure) | 42 ms |
| `0a5ecfee6b79e13b` CS_GenerateShadowMasks_HairOnly | 23–28 ms |
| `0709e8356abd9082`, `e4576c6eca0f8ce3` (77 dispatches each) | 10–20 ms each |
| `512416d975ace48b` (231 dispatches) | 6–17 ms |
| `c4183d3cbee28e8e` ProjDecalResolve_Vectorized, `0c028454b58543f0` CS_ShadowUnifiedClearRaster | ~8 ms each |

Why the cascades cost so much: larp lists the program in `STRIPPED_GONE` ("without skips,
scalars followed; 161 branches left out"). Our translator, like larp's ancestor, strips the
`s_cbranch_execz` skips of wave64 programs run as two 32-lane host waves (`ir.rs`
`without_skips`), so a wave with no lane left walks the region — scalar loads of records the
console never reads, and loops to the translation's limit of 4,096 iterations. larp keeps those
skips for the listed programs (`ir.rs` `gone_on`, `unfit`, `left`, `ways`; marks in
`structure.rs`). Not ported yet. Likewise CS_GenerateShadowMasks_HairOnly is larp's
`Rule::WaveWide` (a wave64 program whose wave is its unit of work: each 32-lane half computes
half-tile results) and `IDLE_LDS_READS`.

Live tests (skip file changed while the title ran; same spot; timing on, so slower than
without):

| Setting | fps | Card / frame | Picture |
| :--- | ---: | ---: | :--- |
| base | 1.08 | 658 ms | — |
| cascades (+ alpha variant + their clear) every 4th frame | 1.36 | 583 ms | same |
| every 2nd frame | 1.45 | 543 ms | same |
| cascades off | 1.68 | 447 ms | indoors the same; no sun shadows outdoors |
| every 4th + hair shadow masks off | 1.73 | 435 ms | same (hair blocks stay: not this pass) |
| … + `f0c91b4d2578f5bf` off | 1.70 | 450 ms | blown out — kept on |

The clear (`0c028454b58543f0`) is not in rx580's `shadow` group; it goes with the render, or a
skipped frame would show a cleared map. New menu groups: `suncascades` (the three) and
`hairshadow` (default off) — `scripts/igpu/skip/skip_suncascades.txt`, `skip_hairshadow.txt`.

**The translator fix** (larp's `STRIPPED_GONE`, a simpler rule): `victory-shader` now hashes
the container as the layer does (blake3, first 8 bytes) and, for the 51 programs of larp's list
(`emit/stripped_gone.rs`, copied as data), translates them with `ir::with_gone`: the stripped
forms (`without_early_outs`, `without_skips`) keep an `s_cbranch_execz` whose skipped code —
what is reachable from the fall-through without passing the target — holds a cycle
(`ir::keeps_round`). A kept branch is what the console does; a form that cannot then run as two
32-lane host waves (a meeting of the group behind it) is refused by the lowering and the next
form is tried, as before. larp instead strips those too and, in its lowering, leads a wave with
no lane out of the region's loops (`ways`, `gone_site`, group-memory ballots) — not ported.
`VICTORY_STRIPPED_GONE=0` turns it off (part of the shader cache key). `victory-shader` tests:
236 pass; the four `intersect_tests` on the card fail on this host (ray/box with an infinite
inverse), in code the rule does not reach.

Run `195000` (cascades every frame, timing on): CS_ShadowRenderTiledCascades translated, made and
bound as before, and **no longer among the commands timed above ~1 ms (180–224 ms before)**;
card time **291 ms a frame (commands 193 ms) against ~500**, 2.15 fps with timing on; the hair's
orange blocks are gone (they were sunlight from a garbage shadow map: the hair is now dark brown
and in the cell's shade, the yard lit). `suncascades` back to every frame by default. Left on
top: `f0c91b4d2578f5bf` 43 ms (exposure-like, needed), `0709e8356abd9082` / `e4576c6eca0f8ce3`
~11 ms each (77 dispatches), the cascades' clear 7 ms, ProjDecalResolve 7 ms; ~100 ms of card
time are the layer's own lists (copies, preludes), not the title's commands.

**Correction — the gain above was not real.** The host's next run (`203540`, release) showed
seven pipelines refused that ran before the rule: CS_CalcRasterClassificationListCounts and
CS_WriteRasterClassificationResults (the lists of work the cascades rasterize), CS_Tree_BatchCull
(both), ProjDecalReduceClassification (both) and `a1bf269d5b19f025`. The rule had left them at 64
lanes (a kept skip in front of a meeting of the group) and the host refuses wave64 programs. With
the classification gone, the cascades had nothing to draw: that was the "under 1 ms", the
"291 ms a frame", the hair without blocks and the cell in shade. A fallback (`emit::translate`:
a program the rule leaves at 64 lanes is translated without it; `LEFT_WIDE`, logged per program)
brought the refused list back to the seven of before the rule exactly; then, with the
classification running, CS_ShadowRenderTiledCascades took **315–347 ms a frame (180–224 without
the rule)** — run `204825`, timing on. The rule is therefore **off by default**
(`VICTORY_STRIPPED_GONE=1` to try it) and `suncascades` is back to every 4th frame. The real fix
remains larp's whole mechanism (stripping those branches too and leading a wave with no lane out
of the region's loops in the lowering), not ported.

### 5.27 The layer's own card time, and two more cuts

Clean numbers (diagnostics build, no timing, standing at the spawn, cascades every 4th frame):
the card waits for us **130–170 ms a frame** — "nothing of ours queued … while the submitting
thread was working (the card idle behind us)", the card ~75 % busy — and our passes over copies
in the card's memory run ~310 hash passes over ~870 pieces and 48 compare passes a frame. The
CPU side prepares ~80–90 ms a frame (copies of title memory ~120 MB).

Live cuts (run `211211`, `scripts`' new `phases.ps1` pattern: skip lines appended per phase,
60 s each, screenshot each):

| Phase | fps | Frame | Card / frame | Picture |
| :--- | ---: | ---: | ---: | :--- |
| base (start / end) | 1.75 / 1.84 | 575 / 546 ms | 435 / 405 ms | — |
| `f0c91b4d2578f5bf` every 2nd frame | 1.77 | 571 ms | 411 ms | — |
| `f0c91b4d2578f5bf` every 4th frame | 1.85 | 547 ms | 400 ms | a little brighter and hazier: exposure; not taken |
| `0709e8356abd9082` + `e4576c6eca0f8ce3` every 2nd frame | **1.98** | 514 ms | **376 ms** | unchanged: new menu group `pair77`, default every 2nd frame |

`VICTORY_WORLD_SINGLE_SUBMIT=auto` (the layer's default; the script forces 1), run `212400`:
1.86 fps, the card still idle 146 ms a frame behind us — no gain; it engaged its anti-TDR single
lists at world entry as meant, no failure. The script keeps 1. Still to try:
`VICTORY_CARD_REHASH_RUNS=1` (joins the hash passes), and what the submitting thread does in
those ~150 ms.

Hair: the orange blocks are back with the sun's shadows (their absence in §5.26 was the cascades
drawing nothing). CS_GenerateShadowMasks_HairOnly is off and they stay; a hair program run as two
32-lane halves of a wave64 tile (larp's `Rule::WaveWide`; CS_HairTileClassify is on larp's lists)
is the likely cause — to bisect live, then port that rule.

---

## 6. Verdict

**Compatibility: partial, with two distinct walls at world entry.** The layer installs,
boots the title, keeps the front-end at a locked 30 fps with zero crashes or
missing-pipeline drops, and carries it into **world entry**. `TdrDelay = 60` removed the
2-second timeout (run 4 kept an 18 s submission alive to completion), but two failures
remain, and they are not the same:

1. the first-world-frame `ExecuteIndirect` on mesh `4adfa13bea1c556a` can still end in
   `0x887A0006` (§5.5) — but every such sample so far coincides with a Modern Standby
   transition on this host, so it is a device loss under a power event, not a demonstrated
   invalid command;
2. runs that get past it die in the title's own barrier bookkeeping, a deterministic
   `write` to `0x0` at `+0x23CF683` while a prestream submission has not retired (§5.4).

The 720p / no-XeSS / forced-single-submit runs (§5.6 and the §5.7 control) did **not** move
wall 2: same instruction, same 18 s submission still running, and §5.7 reproduces it with the
host's sleep disabled and no `Kernel-Power` event in the window. So the wall is neither
resolution, nor XeSS, nor the submission policy, nor Modern Standby. Of the two candidates
of §5.7, H1 (external HDD) cannot be tested on this host, and H2 is resolved (§5.9): the
`(root table slot 1, dword 16)` descriptor is an acceleration-structure SRV that the layer
hands to RT compute shaders as address `0`, because the BVH builder is off and those shaders
escape the name-based RT guard.

### What was proven to work

| Area | Evidence |
| :--- | :--- |
| Loader / virtual drives / console profile | Series S profile, `G:` → `E:\x`, title storage 2048 MB |
| D3D12 device on the iGPU | `8086:7D55`, 128 MB dedicated + shared, system D3D12 (Agility fallback) |
| XeSS-SR + XeLL | 1280×720 → 1920×1080 Quality upscale, latency module loaded, FG off |
| Pipeline cache | 13,000+ pipelines pre-built (858 MB), **0** draws dropped for a missing pipeline in ~60 minutes of front-end |
| Front-end stability | 30.2 fps average over 27,413 frames (run 1), 0 errors, 0 panics |
| World entry | the world-entry submission engages in every run that finishes the front-end (2–4, 6–7, §5.6, §5.7); **3,648 draws/frame** submitted in runs 2–3; `TdrDelay = 60` removes the 2 s timeout, and the remaining `0x887A0006` samples all sit on Modern Standby transitions (§5.5) |
| Failure is configuration-independent | §5.6 at 1280×720 / XeSS off / forced single submit dies at the **same** `+0x23CF683` write as run 4 at 2160p with XeSS |
| Failure is power-state-independent | §5.7 repeats §5.6 with the host's idle sleep disabled and **no** `Kernel-Power` 506/507 in the window: same instruction (`0x1, 0x0`, `+0x23CF683`), same 18 s submission, no device removal |
| Long stretch of title simulation | runs 4 and the 21:35 launch: **10m04s / 4,767 frames** and **12m57s / 8,144 frames** of the intro mission before the title's own crash |
| Watchdog fix verified | `TdrDelay = 60` on a rebooted host: an **18 s** submission completed in run 4 |

### What blocks it

1. **Two failure modes at world entry.** Runs 2–3 and 6–7 stop at the same
   first-world-frame `ExecuteIndirect` on mesh `4adfa13bea1c556a` with `0x887A0006`; on this
   host every one of those samples lines up with the machine dropping into Modern Standby
   (§5.5), so the device is being lost under a power transition, not on a command the layer
   provably built wrong. Runs 4, §5.6, §5.7 and the 21:35 launch get past it and die in the
   title's prestream bookkeeping at game image `+0x23CF683`, a `write` to address `0x0`, with
   a `CrossQueueBarrier` still unsignaled — in §5.6 and §5.7 before the title ever submitted
   a world frame. Neither is a Windows policy. Every one of those five runs logs
   `a shader takes the address of a buffer view that is not there (slot 1, dword 16)`
   seconds before the failure (§5.7).
2. **The iGPU cannot retire one prestream submission in time.** 18 s and counting for one
   `execute`; 3,081 ms to make 50,456 buffer views ready (1,389 MB) at 2160p and **3,426 ms
   for 53,151 views (1,487 MB) at 720p** — the cost follows the data moved from the dump on
   `E:` (external HDD), not the pixel count. Nothing in this machine's budget (128 MB
   dedicated VRAM, no async compute, no ReBAR) absorbs that.
3. **`TdrDelay = 2 s` was the blocker before change 1** (runs 2–3, waits of 5,274 ms and
   3,394 ms). It is solved and should stay documented as a host prerequisite.
4. **Library save corrupts itself** (§5.3): saving under a live mapping zeroed 120 pages
   and forced 30 recompiles in one run; run 4 still had 2 refusals at world entry.
5. **Descriptor heap cap**: the title asked for **1,245,184** slots against a
   **1,000,000** cap; slots past the cap read a null slot (not fatal here, but a real
   ceiling).

### Minimum changes to take this further

| Priority | Change | Why |
| :---: | :--- | :--- |
| **1** | ~~`TdrDelay = 60` + reboot~~ — **done, verified in run 4** | The 18 s submission now survives; keep it for any iGPU / slow-storage host |
| **2** | ~~Separate "slow GPU" from "layer bug" with 1280×720, XeSS off, forced single submit~~ — **done, §5.6** | Result: the title still dies at `+0x23CF683`. Resolution, XeSS and the submit policy are all ruled out; what is left is the prestream submission itself |
| **3** | ~~Instrument the `(root table slot 1, dword 16)` view~~ — **done, §5.9**: it is a ray-tracing acceleration-structure SRV the layer could not resolve. Fixed and guarded (§5.10): RT readers are dropped while the builder is off, the address is resolved when it is on | **Not the cause of wall 2**: with all RT readers dropped (run 12) the crash is unchanged. **Next:** take apart the prestream list #0 (`3b471c12…`, `9146291b…`, `9f017d90…` + mesh) with per-op GPU timing to find what keeps it running past 18 s |
| **4** | ~~Put the dump on an **internal SSD** and re-run the §5.7 profile~~ — **out of scope (host decision, 2026-12-02)** | H1 of §5.7 pointed at the external HDD, but the dump cannot be moved on this machine. It stays an untested candidate, not a planned step |
| **5** | Fix save-under-mapping in the library writer; re-run the pre-build once. **Workaround until then: `VICTORY_PIPELINE_LIBRARY=0`** | **Now the fix for wall 2** (§5.13): pipelines loaded from the library hang mesh `ExecuteIndirect`; made fresh they run. Also stops the `0x80070057` reload failures (§5.3) |
| **6** | ~~Use the DXGI *budget* (not `DedicatedVideoMemory`) for `residency_hard_mib` on iGPUs~~ — **withdrawn, §4.3/§5.9** | The live budget is 8,302 MiB and the derived ceilings are 6,737/7,168 MiB; only the startup log line was wrong (now fixed). Texture residency was never clamped to 128 MiB |
| **7** | Raise `VICTORY_DESCRIPTOR_*` (or document the 1M cap) | 1.245M slots requested |

### Realistic expectation after the changes

Meteor Lake's iGPU is **not** the A580 target: 128 MB dedicated, **no XMX** (XeSS-SR runs
without matrix acceleration), **no ReBAR**, **no async compute**, **no Intel PSO blob
cache**, and no hardware feature that changes the prestream outcome. Clearing the watchdog was
necessary but not sufficient. §5.6 and the §5.7 control rule out the cheap explanations — 720p, XeSS off, one
waited list per submit, and no Modern Standby in the window all still end at game image
`+0x23CF683` with the same 18 s prestream submission still running. What is left: the
external-HDD dump (`E:`, not testable here), and the RT compute shaders that walk an
acceleration structure from address `0` (§5.9) seconds before every crash. Whether keeping
those dispatches from running is enough to keep the title's barrier signalled is the open
question. Expect **single-digit FPS at 1080p** even if it survives,
not playable performance. The fork is functionally compatible with the API surface this
title uses — the remaining blockers are a prestream submission that the iGPU cannot retire
in time and the title-side null dereference that follows it, not watchdog policy and not an
invalid translated command.

**Recommendation:** treat `TdrDelay = 60` as a documented requirement for integrated-GPU /
slow-storage hosts (verified) and keep the host out of Modern Standby while testing (it
costs ~60 s of GPU time per transition on this machine and produces `0x887A0006` samples
that look like a layer fault). The RT follow-up of change 3 is done and did not move
`+0x23CF683` (§5.10); the next step on this host is per-op GPU timing of the prestream list #0. The SSD move is not
available here. Keep the A580 as the supported
profile; this iGPU result is a compatibility data point, not a supported configuration.

### Applying change 1 (elevated, then reboot) — already applied here

```powershell
# elevated PowerShell
$k = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers'
New-ItemProperty -Path $k -Name TdrDelay    -PropertyType DWord -Value 60 -Force
New-ItemProperty -Path $k -Name TdrDdiDelay -PropertyType DWord -Value 60 -Force
Get-ItemProperty  -Path $k | Select-Object TdrLevel, TdrDelay, TdrDdiDelay
```

Leave `TdrLevel` unset (default 3). The two values are read at boot, so **reboot** before
the next run. To revert: `Remove-ItemProperty -Path $k -Name TdrDelay, TdrDdiDelay`
(restores the 2 s / 5 s defaults).

Run 4 used the launcher below (`VICTORY_KEYS` scripts `Enter` = pad **A**); watch
`world_frames`, `fps`, `draws/frame`, `0x887A0006` and now also the title's own
`victory-*.crash.log` under `%LOCALAPPDATA%\victory\data\7952987A\temp\`:

```powershell
$env:VICTORY_NO_PAUSE='1'
$env:VICTORY_KEYS='60:Enter,90:Enter,120:Enter,150:Enter,180:Enter,210:Enter,240:Enter,270:Enter,300:Enter,330:Enter,360:Enter,400:Enter,440:Enter,480:Enter,520:Enter,560:Enter,600:Enter'
cmd /c launch_arc_a580.cmd --no-intro "E:\x\game_scarlett_master.exe"
```

Note: launching `victory.exe` directly (or the game outside the `.cmd`) produces **no**
`arc_a580_*.log` — the log file is the launcher's `Tee`, not the layer's own sink. That is
why the 21:35–21:48 launch left a Breakpad dump but no layer log.

### 5.28 The cascades' real cost, and the hair

`integratedarc translate D:\x\shaders.rpf` with `VICTORY_TRANSLATE_ONLY=<hash>` and
`VICTORY_WAVE_WHY=1` `VICTORY_HOST_MAX_WAVE=32` names a program and says which form it gets, in a
second, without the title. The sun's cascades (`191ecaed66eea3b1`) have no loop: §5.26's
explanation (waves walking loops) was wrong. They got "without skips, scalars followed", which
leaves out all 161 skips, so every pixel walks every path. The `STRIPPED_GONE` rule is removed.

`emit::WAVE_RULES` (`VICTORY_WAVE_RULES=0`: off) takes the seven tiled shadow programs as they
are, each host wave on its own. Approximate: "some lane's sample is below 0" is asked per 32
pixels instead of 64. Same spot, no timing, scene settled, cascades every frame:

| | Old form (`201848`) | New form (`200918`) |
| :--- | ---: | ---: |
| fps, two windows | 1.36 / 0.99 | **2.06 / 2.21** |
| Card time a frame | 595 / 841 ms | **340 / 316 ms** |
| Cascades left out | 454 ms | 338 ms |
| Cascades every 4th frame | 1.79 fps, 388 ms | 2.23 fps, 310 ms |

They do draw: left out, the hair goes dark in both forms alike. The refused list is the same
seven. Black patches in the yard come and go in both forms (textures). Not compared: sun shadows
outdoors, in motion. `suncascades` is on every frame again.

Hair: the blocks vanish when `191ecaed66eea3b1` is left out, so they are the tiles it lights; the
hair masks (`0a5ecfee6b79e13b`) are not their only source. CS_VisHair (`b6df66af105d8b2d`) is among
the refused pipelines - untested as the cause. larp's wave-wide form of the masks
(`VICTORY_WAVE_RULES=all`) ended the title at loading three times out of three: Intel's compiler
takes 111 s over it, the dumps show one thread in `igc64.dll`, and the title's watchdog waits
~30 s. Compiling it beforehand with `translate --pipelines` did not help the run.

larp's newer hand-made replacement shaders are the title's programs written out instruction by
instruction: not taken (asset policy).

### 5.29 Textures taking turns: the allowance goes to 640 MB

At 512 MB the allowance was full all run and the eviction (oldest upload first, seen or not) took
turns through live textures: 12,634 made again in 7 min, standing still (`200918`). The spot needs
~540 MB:

| Allowance | Textures, settled | Made again a minute, settled | Card peak | Run |
| :--- | ---: | ---: | ---: | :--- |
| 1,024 MB (`212142`) | ~540 MB | ~14 | 7,334 of 7,549 MB | 6.5 min, no failure |
| 768 MB (`213041`) | - | - | 7,152 MB | card hung at ~75 s (`0x887A0006`) |
| **640 MB** (`214021`) | ~540 MB | ~14 | 7,163 MB | 6.5 min, no failure, 2.3-2.6 fps |

The room no longer loses textures; the yard still has dark patches (another cause). The hang
stopped in an indirect mesh draw of the G-buffer (`3c067b199b10fea2`, `3ec62ecabb36f1d2`), not in
the shadow programs, with card memory to spare; cause not known. If it comes back, try
`VICTORY_WINDOW_SHARE=0` (shared windows may leave stale geometry, §5.24). Not measured: the need
while moving.

### 5.30 The card waiting for the submitting thread

Forms: of the 45 dearest compute programs, 40 translate directly; none of the big ones has the
cascades' fault (§5.28).

A sampling profile of the submitting thread (60 s, 8,032 samples, 447 ms a frame): ~313 ms waiting
for the card; the rest is spread out: reading title memory through the kernel ~28 ms, the
once-a-second sweep's `resource::let_go_idle` ~20 ms (half of it `purge_stale_placed` asking
Windows about each placed texture), write-watch askings ~12 ms, `VirtualQuery` ~12 ms.

| Run | Setting | fps (60 s windows) | Card idle behind us | End |
| :--- | :--- | :--- | ---: | :--- |
| `214021` | before | 2.34 2.38 2.55 2.45 | 132-137 ms | no failure |
| `220021` | `WIDE_REFRESH` `WIDE_MERGE` `CARD_REHASH_RUNS` | 2.38 2.53 2.52 | 115-135 ms | no failure |
| `224028` | the same, purge every 5 s (now the default) | 2.26 2.36 2.49 | 110-121 ms | no failure |
| `222336` | the same + `LATE_WAIT=2`, `WORLD_SINGLE_SUBMIT=auto` | 2.3 at 99 s | - | card removed at 107 s |
| `223111` | the same + `LATE_WAIT=3` `RELAY=2` | 1.8 at 59 s | - | card removed at ~61 s |

The idle time fell ~15 ms; fps stayed within the spread of the runs. `LATE_WAIT` / `RELAY` need
`WORLD_SINGLE_SUBMIT` other than 1 (with 1 nothing is sent ahead: `220809`, `221536` tested
nothing) and the launcher's `LATE_WAIT=0` overridden. `222336` ended in a page fault inside freed
memory (DRED allocation type 40) with 8 submissions in the air; what was freed too soon is not
known. Off.

### 5.31 Upstream da943cf merged; the memory of the way into the open world

Upstream's release (card fed ahead, 8 recording threads, pool-gated textures) with this fork's
iGPU parts. Alone it let no texture in on this host (25 MB, 41,000 slots due: its pool gate) and
hung once; merged, standing at the save: **4.7 fps** (was 2.3-2.6), no failure in 18 and 12 min.

The hair's blocks: the title computes the sun in full resolution for tiles with hair
(`CS_ShadowRenderTiledCascades`) and in a checkerboard for all others (`...CascadesCB*`), which
`VICTORY_SKIP_TILED_SHADOWS` left out on Intel. With the per-host-wave rule they compile in 5-9 s
and the sun lights the whole scene.

Played (`013322`, `020224`): both ended in the cutscene before the open world with `0x8007000E`, the
card at 7,687 of 7,630 MiB. The growth is windows of title memory (2,245, 3,474 MiB). Now, under
900 MiB left (`residency::starved`), the sweep runs four times a second and drops idle windows at
once; it won back 490-940 MB three times in the second run, then all were in use.

| `WINDOW_KB`, at the save | All copies | Card | Peak, loading | fps |
| :--- | ---: | ---: | ---: | ---: |
| 1024 (`021925`) | 2,571 MiB | 5,537 MiB | 6,658 MiB | 5.1 |
| **256** (`022443`) | 2,193 MiB | 5,190 MiB | 6,088 MiB | 4.9 |
| 64 (`023001`) | 2,067 MiB | 5,086 MiB | 5,954 MiB | 4.3 |

### 5.32 Past the prologue

`142843` lost the card (`0x887A0006`, after 7.7 ms of waiting, 1.1 GB of memory left) a second after
a sweep that let windows go after one frame; since `a8fee77` they stay at least four. Not proven
to be the cause. With DRED on the same scenes ran at ~3.8 fps instead of ~4.6: off by default.

`151714` (`-TextureMB 384`, 26 min, closed by the host, no failure) went through the cutscene into
the open world and played on: 3.3-6.5 fps by the minute. The card peaked at 7,366 of 7,798 MiB
(windows and buffers 3,831 MiB), 10 times close to the budget, and fell to 5.6-5.9 GB for the
last five minutes. The title saved at 15:37.

### 5.33 The texture queue

The card is always past this host's low ceiling, so the "critical" 16 MB of textures a frame was
always on, counted at their full size. On an iGPU it now comes on only near the real budget
(`starved`). Same save: slots due after 60 s 34,036 -> 2,808, after 160 s 21,737 -> 5,285
(`155635`, `212716`); the first two minutes have slower moments (1.3-2.1 fps).

### 5.34 Water, distance settings, larp's texture walk

- The black water in the open world is the menu's `refl` group: with it on the water is whole
  (~20 ms a frame, nearly all `CS_Tiling_Generate_Opaque`). With 18 of its passes on and the rest
  off the card hung after 3 min (`215313`) and the PC froze later: off. `fog` on costs 1-1.7 s a frame.
- `-Detail medio|potato` (JustCity's values: `lod_scale`, `small_cull_threshold`,
  `vehicle_lod_bias`). In the cutscene at the save they changed neither the draws nor, beyond the
  spread, the fps (4.5; 5.0; 4.2; with 640x360 4.7). Not measured where draws are many (~4,500 at the
  end of `221912`, 3.3-3.9 fps).
- `victory-formats/src/texture.rs` is larp's (`371c2af`): tiled copies by macro tile and the
  layout of thick 3D textures.

### 5.35 Linux: the Windows executable under Proton on Mesa ANV (2026-12-07)

CachyOS, kernel 7.3.8 (`i915`), Mesa 26.3.1, proton-cachyos 11.0-20261015, `scripts/linux/run.py`.

- **Mesh shaders**: vkd3d-proton hides them on a GPU without barycentrics. `vkd3d-mesh-without-barycentrics.patch` (on `91320c71`) keeps them.
- **wineserver**: it looked for each of the title's ~24,000 views in a list, so one mapping change took 30-40 ms and write
  watch calls waited behind it (100-600 ms a frame). With `wineserver-view-tree.patch` (on `cd14106`): mostly 1-2 ms a
  frame, and the world comes after 45 s, not 75.
- **GPU hangs** (`ecode 12:1:85def5fb`): group barriers that not every thread reaches. Two kinds: the title's own
  (`if (id < count) { ... barrier ... }`: `compute_graph_ops`, `ReconstructBlendshapeNormals`), and the translation's
  exchange between the two halves of a console wave64, which waits for the whole group although each console wave
  branches on its own (`ShallowWaterSim:CS_AssembleComputeList`, `b0d5ffa0801b7450`).
- `GROUP_SYNC=1` and `b0d5ffa0801b7450` skipped: 8 minutes without a hang, 2.2-4.3 fps, the card about 60 % busy, but the
  picture is white. Likely cause, not proven: the average luminance (`e622b718b6d9b057`) is one of the programs the switch changes.
  `GROUP_SYNC=2` with the known programs skipped hangs in the world.
- Hair strands draw as strands (`CS_VisHair` runs natively).
- Next: halves that wait only for each other, and waits that leave out threads that never arrive.

### 5.36 `VICTORY_GROUP_SYNC=3`: waits in shared memory (2026-12-07)

- `emit/meet.rs`: barriers that not every thread of a group is sure to reach become counters in shared memory. The
  halves of a console wave64 wait for each other only; the title's barriers leave out waves that have ended.
- Meteor Lake runs two waves in step on a pair of EUs. A wave that branches past the code its neighbour runs cannot say
  that it has ended until both are out, so it says so before the branch. `VecMatMul` (`7de0f9db96ddd295`): 19 ms a call
  before that, 0.08 ms after.
- On Linux: right picture (faces, hair strands, beards), 9 minutes to the boat and on without a hang, 1.8-3.3 fps after
  loading. The water has black tiles. `BatchCullPreSkinnedMeshlets` still takes 5-26 ms a call in some frames (waits running out?).
- `cargo test -p victory-shader` through Proton: 270 pass, 2 fail with modes 2 and 3 alike (`stub_pipeline_is_created`,
  `a_lane_mask_joined_with_a_number_is_read_as_the_number_it_is`); not looked into.
- The GPU runs at about 480 MHz of 2200: the package's power limit (28 W) is used up, by the CPU for the most part. With
  the power-saver profile it runs at 1165 MHz, the CPU is slower and the fps about the same.
- Not tried on Windows.

### 5.37 Linux: the CPU takes the GPU's power (2026-12-08)

CPU and GPU share 28 W. Means over seconds 60-160 of one start (the cutscene), one run each:

| | GPU clock | fps |
|---|---|---|
| performance profile, all cores | 515 MHz | 3.27 |
| power-saver, all cores | 1312 MHz | 3.07 |
| performance, 8 E-cores | 1132 MHz | 4.30 |
| performance, 8 E-cores and the 2 low-power ones | 1018 MHz | 4.40 |
| performance, 1 P-core and 8 E-cores | 965 MHz | 4.01 |
| as the fourth, `BatchCull` with the GPU's own barriers | 1150 MHz | 4.59 |

- `run.py` keeps the title on the E-cores (`--all-cpus`: not). To try on Windows.
- A title thread polls with `Sleep(0)`; `VICTORY_REST_SPINS=1` lets it rest: 236 % of a core in use became 153 %, the fps alone did not change.
- `BatchCullPreSkinnedMeshlets` branches on values that are one for the group; `uneven_blocks` now sees that (settled
  shared memory, buffers, textures), and they keep the GPU's barriers.
- Open: two of the last five starts on E-cores lost the GPU as the world came in (one before and one after the `BatchCull`
  change). The GPU is only about 30 % busy now: the CPU side is the limit.

### 5.38 Linux: power limits, the relay, the hang at world entry (2026-12-08)

- No thread is busy: the title's main thread stands waiting for half of the time, `victory-submit` has no work for half
  of it. `victory-submit` on a P-core: 64 ms of preparing, not 84; the fps is the same.
- `VICTORY_RELAY=1` or `2`: the card 55 % busy, not 45; 4.5 fps, not 4.3 (one run each). More hangs at world entry: off.
- Package limit (PL1, `intel-rapl-mmio`) at 40 W, not 28: 4.3 fps; with the relay 4.6. Peaks of 91 and 97 C. The driver asks
  for 2129 MHz and gets 1167; the limit is then PL4 (peak power) in 76 % of the samples. Not worth the heat.
- The hang at world entry: 0 of 8 starts in a row at 28 W, then 4 in about 12 starts of mixed settings (relay, 40 W, all
  cores). Never in 15 starts with vkd3d's breadcrumbs, which put the card's work in order.

### 5.39 Windows test package: the title on the E-cores (2026-12-08)

- `VICTORY_CORES=slow` (`placement.rs`): the title's threads bound to every class of core but the fastest (E and LP-E
  here), the complement of `fast`. `run_igpu.ps1 -ECores` sets it and `VICTORY_FAST_CORES=0`, so the layer's own threads
  stay there too; `-FastCores 2` keeps them on the P-cores instead.
- `run_igpu.ps1`: `-ECores`, `-FastCores`, `-RestSpins` (default 1), `-GroupSync3` and `-Exe` (a build outside the repo).
- Behind it (5.37, Linux): all cores 3.27 fps at 515 MHz; the E-cores 4.30 at 1132 MHz; `REST_SPINS=1` took a polling
  thread from 236 % to 153 % of a core with the fps unchanged.
- Handed to the Windows host as `IntegratedArc-linux/win/integratedarc.exe` (sha256 c3e46b17…), the bundle on
  `upstream-merge` refreshed to this commit.

### 5.40 Windows: E-cores, the submitting thread, Lenovo's performance mode (2026-12-10)

The executable built on Linux had no XeSS: the title's FidelityFX scale was left as it was and it
divided by zero at world entry (`0xc0000094` at `+0x28f03e8`, five starts of 09/12). Rebuilt here.

Lenovo's performance mode (Fn+Q) raised the card's clock about threefold: XeSS's fixed work went from
5.2 to 1.7 ms. Same save, the cutscene, performance mode, one start each (`231308`-`232951`):

| Placement | XeSS | fps |
| :--- | ---: | ---: |
| title on the 8 E-cores | 1.73 ms | 7.64 |
| the same and the 2 low-power cores | 2.26 ms | 7.25 |
| **E-cores, the submitting thread on a P-core** (`FAST_CORES=1`, now the default) | 1.65 ms | **7.94** |
| title on the P-cores (`-PCores`) | 3.06 ms | 5.96 |

The low-power cores are now left out (`VICTORY_LP_CORES=1` puts them back).

### 5.41 The water: its own tile map, not the reflections (2026-12-11)

The black blocks on the water are tiles the water's light (`CS_TransmissionVolumetrics_Tiled`,
`5dc3b259`) is not drawn on: the list of the screen's water tiles is made by two passes of the
reflections' package (`sr_tracing` `CS_Tiling_Clear`, `CS_Tiling_Generate_Water`), which the `refl`
cut left out; the water showed only where a list of an earlier frame still held. Menu group
`watertiles` with those two alone, on by default: the water whole, fps unchanged (6.5-7.0 against
6.3-7.0 in the same scene, `013746`), no hang. Without the water's light the water is black whatever
else runs. Also measured: all reflections cost ~30 % (the dear pass is `CS_Tiling_Generate_Opaque`);
reflections every 2nd or 4th frame flicker; `water_reflection_ssr=off` and `water_lighting_quality=0`
change nothing that matters. `max_tex_upgrades_per_frame` (5, 20, 60) and the DirectStorage staging
size and priority did not change how fast a cutscene's textures arrive.

Hangs at world entry (2 s after the world shows: `002443`, `013251`) began with Lenovo's performance
mode, as Linux saw with a higher power limit (5.38). Untested way around: enter the world in the
balanced mode, then Fn+Q.

### 5.42 Textures up to 256 px by default (2026-12-11)

The trees were blurred at 128 px. 256 px with a 1024 MB allowance (`020416`): 7.3 fps, textures
peak 944 MB (641 at 128), card peak 7081 of 7600 MB, no failure. 512 px with 1792 MB (`021035`,
shortened): 6.3 fps, textures 922 MB, no failure. Default now 256 px, 1024 MB.

### 5.43 XeSS: what it is handed, and its signs live (2026-12-11)

A log line every 120 upscales (`xess-sr: what it was handed`) and a live line `@xess=jx,jy,mx,my`.
In the boat scenes (`021841`): FidelityFX flags `0x29` (HDR, inverted depth, auto exposure) mapped
to XeSS `0x102`; 960x540 to 1280x720; jitter over the whole -0.5..0.5 pixel; history reset 0-4
times in 120 frames (11 at the scene cuts). Flipping the jitter's x, y, both, or the motion vectors
changed nothing seen: the grain on the leaves is not a sign mismatch. The neon-green trees are large
smooth blobs, unlike the dithered trees beside them, in every phase.

### 5.44 The neon-green trees: leaves before their textures arrive (2026-12-11)

Not the far trees' stand-ins (`PS_Imposter*`, `VS_ImposterTransform`) nor the low-detail foliage
(`*PropFoliageDeferredLod*`): with either or both left out (`022911`) the neon stays, on the full
trees. The trees' ray-tracing resolves are already left out without a structure builder. Fourteen
pictures 30 s apart (`023847`) against the queue of textures waiting for title memory: neon at
+118 s (6,491 waiting), none from +150 s on (4,915 and falling), none in play after the cutscenes
(300-1,100 waiting): the leaves drawn with the title's smallest mips while their textures stream in
(alpha-clipped leaves at a few texels are solid blobs). Worse in the boat cutscenes, which change
place before the queue drains; at 256 px the queue is longer than at 128.

### 5.45 Where the frame goes in play; the indirect scratch pool (2026-12-11)

In play on the boat (`023847`): GPU ~110-120 ms a frame, ~70 % busy, ~50 ms idle behind the title's
submissions. The dearest pass by far is the water's light (`5dc3b259`, ~39 ms a frame with the whole
sea on screen); every 2nd frame (live rate 2) gives 9.3 fps against 5.6 but the sea is black on the
skipped frames (`025041`). Indirect compaction spent 20-80 ms a frame of the recording threads in
`CreateCommittedResource`: the scratch pool was drained about once a second (card memory critical on
the iGPU) and ~500 buffers made again every 4.5 s. Drains now at most every 30 s
(`VICTORY_INDIRECT_POOL_DRAIN_S`): 500 made in ~2 min, split's scratch 20-48 ms -> 0.05 ms; fps the same
(7.0, 7.0 with the old drains, 6.3-7.4; `031639`, `032326`, `033012`). batch_open still waits ~18 ms.

### 5.46 Textures back to 128 px by default (2026-12-11)

At the player's choice: 128 px and 640 MB again (5.42's 256 px stays one switch away: `-TextureMax 256 -TextureMB 1024`, or the menu's T).

Then the allowance to 1024 MB at 128 px (textures had peaked at ~640 MB, the old allowance; 1024 MB ran clean at 256 px, `020416`).

### 5.47 Long runs run out of card memory: the view heap holds the copies (2026-12-11)

A 55-minute play (`011445`) ended in `0x8007000E`: card memory 6.0 -> 7.5 GB while the DXGI budget
fell 8.3 -> 7.5 GB; copies of title memory 2.1 -> 3.7 GB (windows asked for without a length 0.9 -> 1.8 GB),
render targets 1.2 -> 1.6 GB, textures squeezed to 0.4 GB. A log line every 30 s now says what keeps
each window (`windows of title memory kept`): in the boat scenes (`105914`) ~1.4 GB of ~1.7 GB is held by
the heap buffer passes (`HEAP_BUFFER_RANGES`: one copy per buffer view a slot of the view heap holds,
for shaders that index the heap), 100-300 MB by lists in flight, almost nothing by descriptor slots'
own references or recent use. The title leaves views of memory it no longer uses in its heap; nothing
tells the layer which (no hook sees the title's allocator free them), and a slot's copy let go under a
view a shader still indexes is a page fault.

### 5.48 Missing textures at a load, and a finer window grid (2026-12-11)

At a load (`110937`, `VICTORY_STREAM_DIAG=1`) ~20-29k textures are due and the pass stops on its time (96 ms a
frame with catch-up) after ~110-160 uploads (~0.7 ms each): after the first 146 the COPY-queue path is turned down
(`cap_zero`: card memory reads critical on the iGPU). Letting it run within the iGPU texture allowance
(`111553`): 13,468 went that way, but the due queue drained slower (6,959 left at 60 s against 1,619) and fps
fell 7.4 -> 7.0; reverted. The longer wait is the title's: ~18k textures wait for their memory 80-100 s while
the DirectStorage queue stays empty (`queued=0`, workers mostly idle): the title asks per frame, and frames are
few. `VICTORY_WINDOW_KB=64` (`112122`): windows with a length 741 -> 555 MiB, without one 855 -> 1,008 MiB, all
copies 2,282 -> 2,265 MiB, card memory the same: no gain; 256 stays.

### 5.49 The heap-held copies are the title's live streamed chunks (2026-12-11)

The 30 s line now splits the heap-held windows by the streaming pager's events (`VICTORY_HOOK_STREAM_FINAL`):
in the boat scenes (`114533`) 2,115 windows / 1,222 MiB lie in streamed chunks the title still has placed, none
in pager memory it released, 172 / 97 MiB outside the pager. Nothing there is stale: the copies are a second
copy of the title's own streaming cache, which grows to its console size. `texture_quality=0,tex_lod_scale_global=2`
on top of `igpu` (`115206`): copies 2,361 MiB against 2,254, fps 6.1 against 7.5, and a hang (`0x887A0006`,
70 s into the world, the usual kind): no use. Without a copy the GPU would read the title's page pool itself
(`inplace.rs`), which needs its section made committed: not done.

The texture allowance back to 640 MB (5.46's 1 GB took ~400 MB of the room long runs run out of, 5.47).

### 5.50 Where the textures-by-index pass's time goes; levels on demand off (2026-12-11)

Driving through the city (`121746`, `VICTORY_STREAM_DIAG=1`): every pass stops on its time (about one time stop a
frame, none on bytes, room, admission or staging), 7-12k textures due all the way, 145 s of passes in 11 min.
Timers through the pass (a line every 5 s, `where the pass's time went`) and on host textures made (every 2,000):
making and staging, views, mapping checks and fingerprints are small; most of the rest is `host_resource`'s first
look, which makes the host texture. Pooled `CreatePlacedResource` textures take ~0.05 ms, none committed for an
XOR swizzle, but ~600 of every ~2,600 made are levels-on-demand textures (`CreateReservedResource` + tile heaps):
making took 0.237 ms a texture on average. `VICTORY_LEVELS_ON_DEMAND=0` (`124834` against the next run): making
0.149 ms, the pass's time in 5 min 30.0 -> 15.3 s, due textures at 30 s 7,082 -> 3,271, textures 552 -> 628 MB,
card memory 5.68 -> 5.58 GB, fps 8.4 -> 7.5 (within the scene's spread). Off by default in `run_igpu.ps1`.

### 5.51 The title's streaming pool budget (2026-12-11)

After the driving run with levels on demand off (`133150`): fps 5.6 -> 7.4, the pass 52 -> 13 ms a frame, but the
textures' allowance full (640 of 640 MB) and the iGPU starved at times: textures now wait for room, not time.

`VICTORY_STREAM_BUDGET_MB` (`apps/victory/src/streambudget.rs`, off unless set): LARP-no-rtx v1.3.8's lowered pool budget
(same build, its offsets), keeping the title's pager: the pool's and the ten category budgets lowered in ratio at
the title's graphics init, the title's own lent back while it holds its streaming pause. The title's own here is
3,977 MB (a Series S). 2,048 MB (`134419`): the pool full at 2,048, fps 8.4 -> 5.2, copies not smaller (2,765 MiB);
the pause's loan held, no failure. 3,000 MB (LARP's figure for cards under 10 GB) not measured yet; what it is for,
the ~50-minute growth (5.47), needs a long play.

### 5.52 Fewer pedestrians and vehicles (2026-12-11)

VODKA v0.5.0's population hooks (`apps/victory/src/population.rs`, same build's offsets): five density getters
detoured and scaled, `VICTORY_CROWD` / `VICTORY_TRAFFIC` at the start and `@crowd=` / `@traffic=` live (menu keys P
and V: 100, 60, 30, 0 %). The save opens on a cutscene away from the city (`212458`): all five placed, the scales
followed live, no failure; no crowd there to measure. Also looked at: `VICTORY_PATCH_WAITS` (monitorx/mwaitx rewritten
at their first fault) is already on; `insertq` is emulated each time, ~150-300 a second (~1-3 ms of a second):
not worth a patch.

### 5.53 Stream budget 3000 MB by default; the audio decoder off the title's threads (2026-12-11)

`STREAM_BUDGET_MB=3000` (`183805`): the pool at 2.2-2.3 GB in the boat scenes, under it, fps 9.2 (6.8 without, the scene's
spread), no failure: on by default in `run_igpu.ps1` (LARP's figure for cards under 10 GB); it bites only where the pool
would grow past 3 GB, the long runs.

Pipelines are not what the drive's hitches are (`133150`): nothing was being made (`making=0`; `pso_build` is a running
total). 15 mesh pipelines are refused by the driver (`E_INVALIDARG`), all alpha prepasses (breakable glass, peds, skin,
spatter, the windscreen wiper's mask): ~44 draws a frame left out; a diagnostics build with the debug layer is next.

The Opus decodes cost 220-355 ms of the title's threads a second (`184455`, ~45-70k packets in 10 s). libopus 1.5.2 (`crates/victory-opus`,
`third-party/opus-1.5.2`, from LARP-no-rtx; `VICTORY_OPUS=pure` for opus-pure): 25.1 against 27.4 us a 20 ms stereo packet
offline (`decode_speed`), ~45 us in play either way. `VICTORY_APU_AHEAD` (on): the commands run by a below-normal thread
on the low-power cores the title is kept off (16-17, `placement::idle_low_power`), a dequeue running one not run yet
(`190134`): ~2 ms a second left on the title's threads (~1.5 % of the packets), ~290 ms a second on cores 16-17, no
failure, fps 7.2 in the boat scenes.

The diagnostics build compiles again (`shadow.rs`'s diagnostics `windows` / `window_use` renamed `windows_let_go` /
`window_use_detail`; they clashed with the plain ones since the upstream merge). With `VICTORY_D3D12_DEBUG=1` (`190934`)
no debug layer loads: the Agility SDK's `CreateDeviceFactory` still fails (`0x887E0003`, 4.2) and the system runtime has
no layer (`0x887A002D`, Graphics Tools not installed); Developer Mode is off. So the 15 refused mesh pipelines' reason is
still unknown: Developer Mode (a preview runtime's condition) or the Graphics Tools feature would show it.

### 5.54 26 minutes in the city; the starved margin (2026-12-11)

Driven to a city centre and left standing (`191638`): 26 minutes, no failure; fps 7.6-8.7 standing; the stream pool at 2.4 GB
(peak 2.7 of 3.0), card memory steady at 7.0-7.3 GB per minute; the audio decodes 0.8-3.7 ms a second on the title's threads;
crowd and traffic left at 1. But from 22:32:47 to the end the iGPU stayed starved (886 MiB left of 7,648, the margin
900 on / 1,200 off): no texture admitted for ~18 minutes (`uploaded=0`, 65 refused a pass), ~24-32k textures due (the
oldest written 8,100 frames before), textures down to 317 MB of their 640. `VICTORY_STARVE_MB=<on>,<off>` now sets the
margin; `run_igpu.ps1` asks 600,850. The risk is the old one: a sudden growth past the budget at a scene change.

### 5.55 The olive blobs on trees are the octahedral stand-ins (2026-12-11)

The player's pictures in the city: smooth olive blobs with a halftone dot pattern beside and over the real foliage,
which shows up close. Menu group `octaslod` (`MS_VS_OctaSLOD*`, `PS_OctaSLOD*`, 8 programs) off (`201922`): the blobs go,
and nothing stands in their place at that distance. An octahedral stand-in is one texture holding a grid of views of
the tree; at 128 px each view keeps a few texels, hence the blob; the dots are the title's dithered crossfade to the
real tree.
