# Runs the title on the Meteor Lake iGPU with everything that proved to help
# (docs/RUN_MTL_IGPU_2026-12-01.md, sections 5.14-5.23). For the host to play:
# no scripted keys, release build, no frame capture.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\igpu\run_igpu.ps1
#   ... -TextureMax 512 -CeilingMB 4096      (the previous, less tight setting)
#   ... -Ambient 1.0                         (the indirect-light stand-in's level)
#   ... -ECores                              (the title on the E-cores; the Windows test)
#   ... -RestSpins 0                         (the title's Sleep(0) polls spin, as before)
#   ... -GroupSync3                          (risky: group barriers in shared memory)
#   ... -Exe D:\IntegratedArc-linux\win\integratedarc.exe  (a build outside the repo)
#   ... -FreshSave                           (move the progress saves aside first)
#   ... -NoMenu                              (do not open the console menu, menu.ps1)
#
# The passes left out, the indirect-light level and the largest texture size
# are set live by menu.ps1 (the file VICTORY_SKIP_FILE names); -Ambient and
# -TextureMax are the starting values the menu's own state overrides.
param(
    [string]$GameExe = 'D:\x\game_scarlett_master.exe',
    [int]$TextureMax = 128,
    [int]$CeilingMB = 4608,
    # Textures the title fills, on an iGPU, past the ceiling (residency::igpu_texture_allowance).
    # 1200: the far trees' stand-in atlases kept larger filled 640 and ~20,000 textures waited
    # (houses black, trees neon); at 1200 the queue drained, card 6.0 of 7.6 GB (DIAG_TREE_BLOBS).
    [int]$TextureMB = 1200,
    # The title's output (its own settings block, apps/victory/src/hooks.rs; one of
    # 3840x2160 2560x1440 1920x1080 1664x936 1280x720). The window is 1280x720.
    [string]$Output = '1280x720',
    # Render scale of the output (empty: 540 lines, 960x540 at 16:9).
    [string]$RenderScale = '',
    # The title's own graphics settings, key=value,... (hooks.rs FIELDS; 'none': the title's).
    [string]$GameSettings = 'igpu',
    # How far and how small objects are still drawn: normal, medio or potato (JustCity's values).
    [ValidateSet('normal', 'medio', 'potato')][string]$Detail = 'normal',
    # More of the title's settings, key=value,..., added after -GameSettings' ones
    # (e.g. 'tree_quality=2,imposter_quality=2': the title runs trees at 0).
    [string]$MoreSettings = '',
    # Scripted keys for unattended runs (VICTORY_KEYS: seconds:key,...).
    [string]$Keys = '',
    # Extra layer variables, NAME=value;NAME=value (without the VICTORY_ prefix).
    [string]$Env = '',
    [string]$Ambient = '1.5',
    # The title on the E-cores (VICTORY_CORES=slow): on this package the P-cores' work is
    # power the card does not get. The layer's own threads follow (VICTORY_FAST_CORES=0)
    # unless -FastCores says otherwise.
    [switch]$ECores,
    # The title on the P-cores, as before 5.40 (-ECores is now the default and kept for old commands).
    [switch]$PCores,
    # With -ECores: 1 the low-power cores too (16-17 here), 0 only the E-cores under the main cache.
    [int]$LpCores = 0,
    # VICTORY_FAST_CORES for the layer's own threads (2: the fast cores; 0: wherever).
    [string]$FastCores = '',
    # VICTORY_REST_SPINS=1: the title's Sleep(0) polls rest instead of spinning (CPU only).
    [int]$RestSpins = 1,
    # VICTORY_GROUP_SYNC=3: group barriers as shared-memory counters. Can hang the PC;
    # save the progress first.
    [switch]$GroupSync3,
    # The executable to run (default: target\release\integratedarc.exe in the repo).
    [string]$Exe = '',
    [switch]$FreshSave,
    [switch]$NoMenu,
    # The diagnostics build (target\diagbuild): slower, logs memory and the texture queue.
    [switch]$Diag
)
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
if (-not (Test-Path $GameExe)) { throw "game not found: $GameExe" }
if (Get-Process integratedarc, victory -ErrorAction SilentlyContinue) { throw 'the game is already running' }

if ($Output -notmatch '^(\d+)x(\d+)$') { throw "-Output WxH, not $Output" }
if (-not $RenderScale) { $RenderScale = (540 / [int]$Matches[2]).ToString('0.####', [Globalization.CultureInfo]::InvariantCulture) }
# 'igpu': less of what costs memory and card time on this host (run log 5.25).
if ($GameSettings -eq 'igpu') {
    $GameSettings = 'hair_gpu_memory_budget=0,vehicle_hd_count=0,texture_streaming_quality=0,' +
        'ped_max_texture_quality=0,ped_prop_max_texture_quality=0,vehicle_max_texture_quality=0,weapon_max_texture_quality=0,' +
        'volumetrics_quality=0,volumetrics_lighting_quality=0,reflection_quality=0,mirror_quality=0,particle_quality=0,' +
        'water_reflection_res_x=256,water_reflection_res_y=128,decoration_resolution_shift=2,grass_lod=0.5,motion_blur=off,' +
        # far tiers' textures at their full level (the title's 2/4/8/16/32 left the trees' stand-in atlases at 1/8 size)
        'tex_lod_scale_lod=1,tex_lod_scale_slod1=1,tex_lod_scale_slod2=1,tex_lod_scale_slod3=1,tex_lod_scale_slod4=1'
} elseif ($GameSettings -eq 'igpu-fast') {
    # 'igpu' and less of what costs card time (the title's Series S values in run log 5.25).
    $GameSettings = 'hair_gpu_memory_budget=0,vehicle_hd_count=0,texture_streaming_quality=0,' +
        'ped_max_texture_quality=0,ped_prop_max_texture_quality=0,vehicle_max_texture_quality=0,weapon_max_texture_quality=0,' +
        'volumetrics_quality=0,volumetrics_lighting_quality=0,reflection_quality=0,mirror_quality=0,particle_quality=0,' +
        'water_reflection_res_x=256,water_reflection_res_y=128,decoration_resolution_shift=2,grass_lod=0.5,motion_blur=off,' +
        'global_illumination_quality=0,lighting_quality=0,directional_shadow_quality=0,shadow_soft_shadows=0,shadow_particle_shadows=off,' +
        'subsurface_scatter_quality=0,alpha_transmission=0,deepsurface_quality=0,pom_quality=0,fur_display_quality=0,' +
        'water_lighting_quality=0,water_reflection_ssr=off,water_simulation_quality=0,water_surface_wave_sim_quality=0,' +
        'ssro_sample_count=1,decal_quality=1,lens_flares_screen_res_div_exponent=3'
} elseif ($GameSettings -eq 'none') { $GameSettings = '' }
$far = @{ medio = 'lod_scale=0.5,small_cull_threshold=2,vehicle_lod_bias=0.5'; potato = 'lod_scale=0.2,small_cull_threshold=3.5,vehicle_lod_bias=1.5' }[$Detail]
if ($far) { $GameSettings = (@($GameSettings, $far) | Where-Object { $_ }) -join ',' }
if ($MoreSettings) { $GameSettings = (@($GameSettings, $MoreSettings) | Where-Object { $_ }) -join ',' }
"output $Output, render scale $RenderScale; game settings: $(if ($GameSettings) { $GameSettings } else { 'the title''s' })"

if ($FreshSave) {
    $saves = Join-Path $env:LOCALAPPDATA 'victory\data\7952987A\saves\0009000000000001\00000000-0000-0000-0000-00007952987a'
    $bak = Join-Path $env:LOCALAPPDATA ("victory\data\7952987A\saves-backup-{0:yyyyMMdd-HHmmss}" -f (Get-Date))
    New-Item -ItemType Directory -Force $bak | Out-Null
    Get-ChildItem $saves -Directory | Where-Object { $_.Name -like 'SARC*' -or $_.Name -like 'Player~*' } |
        ForEach-Object { Move-Item $_.FullName (Join-Path $bak $_.Name); "save moved aside: $($_.Name) -> $bak" }
}

Get-ChildItem Env:VICTORY_* | ForEach-Object { Remove-Item "Env:$($_.Name)" }
$settings = [ordered]@{
    # release build; pipelines made fresh (the library hangs on this driver, 5.20)
    EXE = $(if ($Exe) { $Exe } elseif ($Diag) { Join-Path $root 'target\diagbuild\release\integratedarc.exe' } else { Join-Path $root 'target\release\integratedarc.exe' })
    PIPELINE_LIBRARY = '0'
    NO_PAUSE = '1'
    # Where the title's own threads run (placement.rs): fast (the P-cores) or slow (the E-cores).
    CORES = $(if ($PCores) { 'fast' } else { 'slow' })
    # The layer's own frame-critical threads: 2 the fast cores, 0 wherever the title is.
    # (1: the submitting thread on a P-core, the rest with the title: 7.9 against 7.6 fps, 5.40)
    FAST_CORES = $(if ($FastCores) { $FastCores } elseif ($PCores) { '' } else { '1' })
    # The title polls with Sleep(0); resting costs it nothing measurable and frees a core.
    REST_SPINS = "$RestSpins"
    LP_CORES = "$LpCores"
    # Group barriers not every thread reaches as shared-memory counters (empty: the host's).
    GROUP_SYNC = $(if ($GroupSync3) { '3' } else { '' })
    # 720p, one list per submission, XeSS on (without it the console FSR4 output is black, 5.16)
    DISPLAY_MODE = '1280x720'
    # (auto: several lists at once but in shader bursts, so the card is fed ahead, 5.31)
    WORLD_SINGLE_SUBMIT = 'auto'
    CARD_BUFFERS_MB = '512'
    CARD_WINDOWS_MB = '0'
    DSTORAGE_STAGING_MB = '64'
    # textures whole, not as reserved resources with levels mapped on demand: making those
    # took half of the by-index pass's time on this iGPU for ~50 MB saved (run log 5.50)
    LEVELS_ON_DEMAND = '0'
    # the title's streaming pool held to 3000 MB, not its console's 3977: the layer keeps a copy
    # of it, and its growth ran the card's memory out in long runs (5.47, 5.51; LARP's figure)
    STREAM_BUDGET_MB = '3000'
    # textures stop below 600 MiB left of the card's budget, again from 850 (not 900/1200): with the
    # stream budget the card stays at ~7.1-7.3 GB, and the old margin held textures off for 18 min (5.54)
    STARVE_MB = '600,850'
    # scratch chunks stay pooled near the memory budget: freed and made again every frame they cost
    # ~73 ms of batch_open; kept, 0.9 ms, 10.4 -> 10.8 fps, +120 MB at the peak (A/B, 2026-12-12)
    SCRATCH_KEEP = '1'
    # copies of title memory on several threads, fewer hash passes (5.30)
    WIDE_REFRESH = '1'
    WIDE_MERGE = '1'
    CARD_REHASH_RUNS = '1'
    # The title renders at 2/3 of its 1920x1080 output on Series S (1280x720);
    # half is 960x540, XeSS still upscaling to 1080p (run.rs `ffx_scale`).
    FFX_SCALE = "$RenderScale"
    OUTPUT = $(if ($Output -eq '1920x1080') { '' } else { $Output })
    GAME_SETTINGS = $GameSettings
    KEYS = $Keys
    # textures and card memory (on an iGPU the card's memory is system RAM)
    # On an iGPU everything the layer allocates counts as card memory: at a 3,072 MiB
    # ceiling it was past it 45 s into the world, and no texture was admitted after
    # (5.24: 46,700 slots due, 185 MB of textures). Textures at 256 px cost little.
    # Up to 5 top mips dropped, so 4096 px reaches 128 (2, the default, stops at 1024).
    TEXTURE_DROP_MIPS = '5'
    IGPU_TEXTURE_MB = "$TextureMB"
    TEXTURE_MAX_DIM = "$TextureMax"
    VRAM_CEILING_MB = "$CeilingMB"
    TEXTURE_CATCHUP = '1'
    # fewer host copies of title memory (5.22)
    WINDOW_KB = '256'
    # 1: a lost card names the command it stopped in; fps went from ~4.7 to ~3.9 (-Env "D3D12_DRED=1")
    D3D12_DRED = '0'
    WINDOW_TAILS = '1'
    KEEP_FREED = '0'
    KEEP_SNAPSHOTS_MB = '64'
    # indirect-light stand-in (ray tracing is off)
    AMBIENT = $Ambient
    # cuts (5.19): victory-rx580's quality patches; its skip groups are live
    # (menu.ps1 -> SKIP_FILE). Only the layer's own default hash stays fixed.
    SKIP_PIPELINES = '39f0e9aeb156a61c'
    SKIP_FILE = Join-Path $env:LOCALAPPDATA 'victory-igpu\skip.txt'
    PATCH = (Get-Content (Join-Path $PSScriptRoot 'patch_rx580.txt') -Raw).Trim()
}
foreach ($k in @($settings.get_Keys())) { if ("$($settings[$k])" -ne '') { Set-Item "Env:VICTORY_$k" $settings[$k] } }

# The menu writes the skip file at once (its saved state, or the defaults);
# the game picks up every later change within half a second.
$menu = Join-Path $PSScriptRoot 'menu.ps1'
& powershell -NoProfile -ExecutionPolicy Bypass -File $menu -WriteOnly
if (-not $NoMenu) {
    Start-Process powershell -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $menu
}
if (-not (Test-Path $env:VICTORY_EXE)) { throw "build first: cargo build --release -p victory --features xess" }

"textures <= $TextureMax px, card ceiling $CeilingMB MiB, ambient $Ambient"
"placement: VICTORY_CORES=$($settings.CORES)$(if ($settings.FAST_CORES) { ", VICTORY_FAST_CORES=$($settings.FAST_CORES)" }); REST_SPINS=$($settings.REST_SPINS); GROUP_SYNC=$(if ($GroupSync3) { 3 } else { '2 (default)' })"
$logs = Join-Path $env:LOCALAPPDATA 'victory\logs'
$before = @(Get-ChildItem $logs -Filter 'arc_a580_*.log' -ErrorAction SilentlyContinue | ForEach-Object FullName)
$started = Get-Date
Push-Location $root
[Environment]::CurrentDirectory = $root
foreach ($pair in ($Env -split ';' | Where-Object { $_ -match '=' })) { $n, $v = $pair -split '=', 2; Set-Item "Env:VICTORY_$($n.Trim())" $v.Trim(); "extra: VICTORY_$($n.Trim())=$($v.Trim())" }
try { & (Join-Path $root 'launch_arc_a580.cmd') $GameExe } finally { Pop-Location }
$log = Get-ChildItem $logs -Filter 'arc_a580_*.log' | Where-Object { $_.FullName -notin $before } |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
"ran {0:N0} min; log: {1}" -f ((Get-Date) - $started).TotalMinutes, $(if ($log) { $log.FullName } else { '(none)' })
