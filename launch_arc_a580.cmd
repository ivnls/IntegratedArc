@echo off
setlocal EnableExtensions DisableDelayedExpansion

:: ============================================================================
:: VIctory / KLBF Lab - Intel Arc A580 8 GB (Win10 + Agility SDK + XeSS 2)
:: ============================================================================
::   Usage:
::     launch_arc_a580.cmd "C:\Path\To\Title\title.exe"
::     launch_arc_a580.cmd --no-intro "C:\Path\To\Title\title.exe"
::     launch_arc_a580.cmd --prebuild "C:\Path\To\Title\shaders.rpf"
::     launch_arc_a580.cmd --prebuild-fast "C:\Path\To\Title\shaders.rpf"
::     launch_arc_a580.cmd --prebuild-all "C:\Path\To\Title\shaders.rpf"
::
::   Or set VICTORY_GAME_EXE (full path to an Xbox Series X|S executable) or
::   VICTORY_GAME_DIR (folder containing the executable and shader pack) before
::   running this script.
::
::   Optional modes:
::     --no-intro       Sets VICTORY_SKIP_INTRO=1 (skip pre-world Bink videos)
::     --prebuild       Pre-compiles early-pipelines with Stage-2 wait + exact
::                      cache discriminators; auto-skips IGC hangs via warm-bad.txt
::     --prebuild-fast  Fast Stage-1 early-only pre-compile for rapid iteration;
::                      Stage-2 upgrades run async in-game
::     --prebuild-all   Full shader pack pre-compile with Stage-2 wait
::
:: Any variable below can also be overridden from the caller's shell before
:: invoking this script (via `if not defined`), or edited directly here without
:: rebuilding victory.exe.
:: ============================================================================

for %%I in ("%~dp0.") do set "ROOT=%%~fI"
cd /d "%ROOT%"

:: --- Mode & Paths ---
set "PREBUILD_MODE=0"
set "PREBUILD_EARLY_ONLY=0"
set "PREBUILD_STAGE2=wait"
:parse_args
if /i "%~1"=="--no-intro" (
    set "VICTORY_SKIP_INTRO=1"
    shift
    goto :parse_args
)
if /i "%~1"=="--prebuild" (
    set "PREBUILD_MODE=1"
    set "PREBUILD_EARLY_ONLY=1"
    set "PREBUILD_STAGE2=wait"
    shift
    goto :parse_args
)
if /i "%~1"=="--prebuild-fast" (
    set "PREBUILD_MODE=1"
    set "PREBUILD_EARLY_ONLY=1"
    set "PREBUILD_STAGE2=stage1"
    shift
    goto :parse_args
)
if /i "%~1"=="--prebuild-all" (
    set "PREBUILD_MODE=1"
    set "PREBUILD_EARLY_ONLY=0"
    set "PREBUILD_STAGE2=wait"
    shift
    goto :parse_args
)

if not "%~1"=="" set "GAME_EXE=%~1"
if not defined GAME_EXE if defined VICTORY_GAME_EXE set "GAME_EXE=%VICTORY_GAME_EXE%"
if not defined GAME_EXE if defined VICTORY_GAME_DIR (
    for %%E in ("%VICTORY_GAME_DIR%\*.exe") do if not defined GAME_EXE set "GAME_EXE=%%~fE"
)

if not defined VICTORY_CONSOLE set "VICTORY_CONSOLE=series-s"

if not defined VICTORY_EXE (
    if exist "%ROOT%\target\release\integratedarc.exe" (
        set "VICTORY_EXE=%ROOT%\target\release\integratedarc.exe"
    ) else if exist "%ROOT%\integratedarc.exe" (
        set "VICTORY_EXE=%ROOT%\integratedarc.exe"
    ) else if exist "%ROOT%\target\release\victory.exe" (
        set "VICTORY_EXE=%ROOT%\target\release\victory.exe"
    ) else if exist "%ROOT%\target\diag\victory.exe" (
        set "VICTORY_EXE=%ROOT%\target\diag\victory.exe"
    ) else if exist "%ROOT%\victory.exe" (
        set "VICTORY_EXE=%ROOT%\victory.exe"
    )
)

:: --- Bundled DLL Directories (Agility SDK, DXC 1.8/1.9, Intel XeSS 2 SDK) ---
if not defined VICTORY_D3D12_SDK_PATH set "VICTORY_D3D12_SDK_PATH=%ROOT%\D3D12"
if not defined VICTORY_DXC_DIR        set "VICTORY_DXC_DIR=%ROOT%"
if not defined VICTORY_XESS_DIR       set "VICTORY_XESS_DIR=%ROOT%\xess"

:: --- Phase 4: igdext64.dll (Get Cached Blob + Throttle Policy + Anti-TDR) ---
:: Per-PSO atomic .pso cache instead of monolithic 1.35 GB host-pipelines.bin
if not defined VICTORY_INTEL_CACHED_BLOB     set "VICTORY_INTEL_CACHED_BLOB=auto"
:: Background Stage-2 upgrade without hitches (prebuild mode auto-uses wait)
if not defined VICTORY_INTEL_BLOB_STAGE2     set "VICTORY_INTEL_BLOB_STAGE2=async"
:: Disable D3D12 background shader recompiles on Intel Arc (prevents IGC contention / 30s stalls)
if not defined VICTORY_D3D12_BACKGROUND      set "VICTORY_D3D12_BACKGROUND=0"
:: MAX_PERFORMANCE (255) on Direct command queue
if not defined VICTORY_INTEL_THROTTLE        set "VICTORY_INTEL_THROTTLE=0"
:: Single command list submission during world-entry shader warm bursts
if not defined VICTORY_WORLD_SINGLE_SUBMIT   set "VICTORY_WORLD_SINGLE_SUBMIT=auto"
if not defined VICTORY_WORLD_WARM_COOLDOWN_MS set "VICTORY_WORLD_WARM_COOLDOWN_MS=5000"
if not defined VICTORY_WORLD_ENTRY_FRAMES    set "VICTORY_WORLD_ENTRY_FRAMES=30"

:: --- Phase 4: Crash / TDR Exact-Point Diagnostics (DRED + Intel Breadcrumbs) ---
:: Set both to 0 for pure FPS benchmarks once stability is confirmed;
:: set VICTORY_INTEL_BREADCRUMBS=verbose for maximum event-marker granularity.
if not defined VICTORY_D3D12_DRED            set "VICTORY_D3D12_DRED=1"
if not defined VICTORY_DRED_MARKERS          set "VICTORY_DRED_MARKERS=1"
if not defined VICTORY_INTEL_BREADCRUMBS     set "VICTORY_INTEL_BREADCRUMBS=0"

:: --- Phase 4 (--features xess): Intel XeSS-SR (XMX) + XeLL + optional 1:1 FG ---
:: XeSS-SR (XMX) replacing console FSR 4.1
if not defined VICTORY_XESS                  set "VICTORY_XESS=1"
:: Auto-patches VICTORY_FFX_SCALE=0.6667 (A/B test: balanced / performance)
if not defined VICTORY_XESS_QUALITY          set "VICTORY_XESS_QUALITY=quality"
:: Independent XeLL low-latency sleep & frame markers even with VICTORY_XESS_FG=0
if not defined VICTORY_XELL                  set "VICTORY_XELL=1"
:: First validate XeSS-SR + XeLL; then A/B test 1 (strictly 1:1, no MFG x2)
if not defined VICTORY_XESS_FG               set "VICTORY_XESS_FG=0"
:: Optional overrides (uncomment if needed):
:: set "VICTORY_XESS_MV_SCALE_SIGN=-1"
:: set "VICTORY_XESS_FPS_CAP=60"

:: --- Phases 1-3: Intel Arc A580 8 GB Base Profile ---
if not defined VICTORY_VIEW_LIMIT            set "VICTORY_VIEW_LIMIT=1000000"
if not defined VICTORY_WAVE_SIZE_MODE        set "VICTORY_WAVE_SIZE_MODE=auto"
:: Full s_barrier group sync (2 = default, matches _ref_cgbj; 1 strips group wait
:: in loop compute shaders causing list-6 LDS race / 0x887A0006 TDR) + helper_own fix
if not defined VICTORY_GROUP_SYNC            set "VICTORY_GROUP_SYNC=2"
if not defined VICTORY_HELPER_OWN            set "VICTORY_HELPER_OWN=1"
if not defined VICTORY_STRIDE_CBV            set "VICTORY_STRIDE_CBV=1"
:: Keep VICTORY_SHADER_LOOP_LIMIT unset (default) until helper_own() pass is verified.
:: 63 = default; A/B test 127 (wide vector loads)
if not defined VICTORY_SHADER_OPT            set "VICTORY_SHADER_OPT=63"
if not defined VICTORY_INDIRECT_COMPACT      set "VICTORY_INDIRECT_COMPACT=1"
if not defined VICTORY_INDIRECT_BATCH        set "VICTORY_INDIRECT_BATCH=1"
if not defined VICTORY_TEXTURE_DROP_MIPS     set "VICTORY_TEXTURE_DROP_MIPS=2"
if not defined VICTORY_TEXTURE_MAX_DIM       set "VICTORY_TEXTURE_MAX_DIM=1024"
if not defined VICTORY_DEPTH_DROP_STENCIL    set "VICTORY_DEPTH_DROP_STENCIL=auto"
if not defined VICTORY_ULC_OPT               set "VICTORY_ULC_OPT=1"
if not defined VICTORY_VRAM_CEILING_MB       set "VICTORY_VRAM_CEILING_MB=7168"
if not defined VICTORY_LATE_WAIT             set "VICTORY_LATE_WAIT=0"
if not defined VICTORY_WIDE_BACK             set "VICTORY_WIDE_BACK=1"
if not defined VICTORY_RELAY_COPY_QUEUE      set "VICTORY_RELAY_COPY_QUEUE=0"
if not defined VICTORY_PIPELINE_WAIT_MS      set "VICTORY_PIPELINE_WAIT_MS=10"
if not defined VICTORY_LOG if not defined RUST_LOG set "VICTORY_LOG=info"
if not defined VICTORY_CPU_VISIBLE_VRAM_MB   set "VICTORY_CPU_VISIBLE_VRAM_MB=0"
:: --- Indirect Lighting Stand-in (while RT/BVH is off) ---
:: Auto-estimate from visible scene radiance (0.5 avoids overbrightening shadows;
:: override with constant:0.35 for pitch-black indoor rooms, or 0/off when RT is on).
if not defined VICTORY_AMBIENT               set "VICTORY_AMBIENT=0.5"
if not defined VICTORY_AMBIENT_AIR           set "VICTORY_AMBIENT_AIR=1.0"

:: --- Pre-flight Verification ---
if not defined VICTORY_EXE (
    echo [ERROR] integratedarc.exe ^(or victory.exe^) not found in target\release or target\diag.
    echo Build it first with:
    echo   cargo build --release -p victory --features xess
    echo Or with diagnostics:
    echo   cargo build --profile diag -p victory --features "diagnostics,xess"
    if not defined VICTORY_NO_PAUSE pause
    exit /b 2
)

if not exist "%VICTORY_EXE%" (
    echo [ERROR] VICTORY_EXE does not exist: %VICTORY_EXE%
    if not defined VICTORY_NO_PAUSE pause
    exit /b 2
)

if not exist "%VICTORY_D3D12_SDK_PATH%\D3D12Core.dll" (
    echo [WARN] D3D12Core.dll not found in: %VICTORY_D3D12_SDK_PATH%
)
if not exist "%VICTORY_DXC_DIR%\dxil.dll" (
    echo [WARN] dxil.dll not found in: %VICTORY_DXC_DIR%
)
if not exist "%VICTORY_DXC_DIR%\dxcompiler.dll" (
    echo [WARN] dxcompiler.dll not found in: %VICTORY_DXC_DIR%
)
if "%VICTORY_XESS%"=="1" (
    if not exist "%VICTORY_XESS_DIR%\libxess.dll" (
        echo [WARN] libxess.dll not found in: %VICTORY_XESS_DIR%
    )
    if not exist "%VICTORY_XESS_DIR%\libxell.dll" (
        echo [WARN] libxell.dll not found in: %VICTORY_XESS_DIR%
    )
    if "%VICTORY_XESS_FG%"=="1" if not exist "%VICTORY_XESS_DIR%\libxess_fg.dll" (
        echo [WARN] libxess_fg.dll not found in: %VICTORY_XESS_DIR%
    )
)

:: --- Log Directory (outside repo so asset policy stays clean) ---
if not defined VICTORY_LOG_DIR set "VICTORY_LOG_DIR=%LOCALAPPDATA%\victory\logs"
if not exist "%VICTORY_LOG_DIR%" mkdir "%VICTORY_LOG_DIR%"
for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "Get-Date -Format 'yyyyMMdd_HHmmss'"`) do set "RUN_STAMP=%%T"
if not defined RUN_STAMP set "RUN_STAMP=latest"

if "%PREBUILD_MODE%"=="1" goto :do_prebuild

if not defined GAME_EXE (
    echo [ERROR] No Xbox Series X^|S executable specified.
    echo Usage:
    echo   launch_arc_a580.cmd "C:\Path\To\Title\title.exe"
    echo Or set VICTORY_GAME_EXE or VICTORY_GAME_DIR before running.
    if not defined VICTORY_NO_PAUSE pause
    exit /b 2
)

if not exist "%GAME_EXE%" (
    echo [ERROR] Title executable not found: %GAME_EXE%
    echo Pass the path as argument 1 or set VICTORY_GAME_EXE / VICTORY_GAME_DIR.
    if not defined VICTORY_NO_PAUSE pause
    exit /b 2
)

set "LOG_FILE=%VICTORY_LOG_DIR%\arc_a580_%RUN_STAMP%.log"

echo ============================================================================
echo [Arc A580] Binary:      %VICTORY_EXE%
echo [Arc A580] Game:        %GAME_EXE% (--console %VICTORY_CONSOLE%)
echo [Arc A580] Agility SDK: %VICTORY_D3D12_SDK_PATH%
echo [Arc A580] DXC:         %VICTORY_DXC_DIR%
echo [Arc A580] XeSS 2 SDK:  %VICTORY_XESS_DIR% (XeSS=%VICTORY_XESS%:%VICTORY_XESS_QUALITY%, XeLL=%VICTORY_XELL%, FG=%VICTORY_XESS_FG%)
echo [Arc A580] Intel Ext:   cached_blob=%VICTORY_INTEL_CACHED_BLOB%/%VICTORY_INTEL_BLOB_STAGE2%, bg_work=%VICTORY_D3D12_BACKGROUND%, throttle=%VICTORY_INTEL_THROTTLE%, single_submit=%VICTORY_WORLD_SINGLE_SUBMIT%
echo [Arc A580] ShaderCfg:   wave=%VICTORY_WAVE_SIZE_MODE%, group_sync=%VICTORY_GROUP_SYNC%, helper_own=%VICTORY_HELPER_OWN%, stride_cbv=%VICTORY_STRIDE_CBV%, opt=%VICTORY_SHADER_OPT%, max_tex_dim=%VICTORY_TEXTURE_MAX_DIM%
echo [Arc A580] Lighting:    ambient=%VICTORY_AMBIENT% (air=%VICTORY_AMBIENT_AIR%), skip_intro=%VICTORY_SKIP_INTRO%
echo [Arc A580] Crash Diag:  DRED=%VICTORY_D3D12_DRED% (markers=%VICTORY_DRED_MARKERS%), Breadcrumbs=%VICTORY_INTEL_BREADCRUMBS%
echo [Arc A580] Log file:    %LOG_FILE%
echo ============================================================================
echo.

powershell -NoProfile -Command "$ErrorActionPreference = 'Continue'; & $env:VICTORY_EXE run --console $env:VICTORY_CONSOLE $env:GAME_EXE --execute 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $env:LOG_FILE; exit $LASTEXITCODE"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo ============================================================================
echo [Arc A580] Process exited with code %EXIT_CODE%.
echo [Arc A580] Full log:    %LOG_FILE%
echo [Arc A580] Crash dumps: %LOCALAPPDATA%\victory\cache\pipelines
echo ============================================================================
if not defined VICTORY_NO_PAUSE pause
exit /b %EXIT_CODE%

:do_prebuild
if not defined GAME_EXE (
    if defined VICTORY_GAME_DIR (
        set "SHADERS_TARGET=%VICTORY_GAME_DIR%"
    ) else (
        echo [ERROR] Pass a shader pack or title directory/executable for --prebuild.
        echo Example: launch_arc_a580.cmd --prebuild-fast "C:\Path\To\Title\shaders.rpf"
        if not defined VICTORY_NO_PAUSE pause
        exit /b 2
    )
) else (
    if /i "%GAME_EXE:~-4%"==".rpf" (
        set "SHADERS_TARGET=%GAME_EXE%"
    ) else if exist "%GAME_EXE%\*" (
        set "SHADERS_TARGET=%GAME_EXE%"
    ) else (
        for %%F in ("%GAME_EXE%") do set "GAME_DIR=%%~dpF"
        set "SHADERS_TARGET=%GAME_DIR%shaders.rpf"
        if not exist "%SHADERS_TARGET%" set "SHADERS_TARGET=%GAME_DIR%"
    )
)
:: Default: 4 isolated shard processes (ideal for 32 GB RAM: ~3.5-4x faster, zero IGC lock contention)
if not defined VICTORY_PREBUILD_SHARDS set "VICTORY_PREBUILD_SHARDS=4"
if not defined VICTORY_PREBUILD_JOBS (
    if "%VICTORY_PREBUILD_SHARDS%"=="1" (
        set "VICTORY_PREBUILD_JOBS=4"
    ) else (
        set "VICTORY_PREBUILD_JOBS=2"
    )
)
if not defined VICTORY_PREBUILD_TIMEOUT_S set "VICTORY_PREBUILD_TIMEOUT_S=90"
set "VICTORY_INTEL_BLOB_STAGE2=%PREBUILD_STAGE2%"
set "LOG_BASE=%VICTORY_LOG_DIR%\arc_a580_prebuild_%RUN_STAMP%"
set "LOG_FILE=%LOG_BASE%.log"
set /a PREBUILD_ATTEMPT=1
set /a PREBUILD_MAX_ATTEMPTS=10

echo ============================================================================
echo [Arc A580 PREBUILD] Binary:    %VICTORY_EXE%
echo [Arc A580 PREBUILD] Target:    %SHADERS_TARGET% (shards=%VICTORY_PREBUILD_SHARDS%, jobs/shard=%VICTORY_PREBUILD_JOBS%, early_only=%PREBUILD_EARLY_ONLY%, timeout=%VICTORY_PREBUILD_TIMEOUT_S%s)
echo [Arc A580 PREBUILD] ShaderCfg: wave=%VICTORY_WAVE_SIZE_MODE%, group_sync=%VICTORY_GROUP_SYNC%, helper_own=%VICTORY_HELPER_OWN%, stride_cbv=%VICTORY_STRIDE_CBV%, opt=%VICTORY_SHADER_OPT%
echo [Arc A580 PREBUILD] Cache:     cached_blob=%VICTORY_INTEL_CACHED_BLOB%/%VICTORY_INTEL_BLOB_STAGE2%
echo [Arc A580 PREBUILD] Log:       %LOG_BASE%*.log
echo ============================================================================
echo.

if not "%VICTORY_PREBUILD_SHARDS%"=="1" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\scripts\prebuild_shards.ps1" ^
        -VictoryExe "%VICTORY_EXE%" ^
        -ShadersTarget "%SHADERS_TARGET%" ^
        -LogBase "%LOG_BASE%" ^
        -Shards %VICTORY_PREBUILD_SHARDS% ^
        -JobsPerShard %VICTORY_PREBUILD_JOBS% ^
        -EarlyOnly %PREBUILD_EARLY_ONLY% ^
        -MaxAttempts %PREBUILD_MAX_ATTEMPTS%
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :prebuild_done
)

:prebuild_retry
powershell -NoProfile -Command "$ErrorActionPreference = 'Continue'; $a = @('translate', '--cache', '--pipelines', '--jobs', $env:VICTORY_PREBUILD_JOBS); if ($env:PREBUILD_EARLY_ONLY -eq '1') { $a += '--early-only' }; $a += $env:SHADERS_TARGET; & $env:VICTORY_EXE @a 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $env:LOG_FILE -Append; exit $LASTEXITCODE"
set "EXIT_CODE=%ERRORLEVEL%"

if "%EXIT_CODE%"=="3" (
    if %PREBUILD_ATTEMPT% LSS %PREBUILD_MAX_ATTEMPTS% (
        set /a PREBUILD_ATTEMPT+=1
        goto :prebuild_resume_msg
    )
)
goto :prebuild_done

:prebuild_resume_msg
echo.
echo [Arc A580 PREBUILD] Watchdog caught an IGC hang and recorded it in warm-bad.txt; resuming attempt %PREBUILD_ATTEMPT%/%PREBUILD_MAX_ATTEMPTS%...
goto :prebuild_retry

:prebuild_done
echo.
echo [Arc A580 PREBUILD] Finished with code %EXIT_CODE%. Logs: %LOG_BASE%*.log
if not defined VICTORY_NO_PAUSE pause
exit /b %EXIT_CODE%
