#!/usr/bin/env python3
"""Runs the Windows build under Proton (umu-launcher, vkd3d-proton) on the iGPU.

The settings are the Windows ones: launch_arc_a580.cmd's defaults under
scripts/igpu/run_igpu.ps1's. NAME=value arguments (without VICTORY_) go over both.

    python3 scripts/linux/run.py [--keys 20:Enter,30:Enter] [--game EXE] [NAME=value ...]

Needs in ~/.local/share/integratedarc: umu-run (dl/umu/umu), proton/<one build>, win/ (the
executable, XeSS, DXC and Microsoft's d3dcompiler_47.dll) and skip.txt.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path.home() / ".local/share/integratedarc"


def win(path):
    """A host path as the title sees it (Wine's Z: is /)."""
    return "Z:" + str(path).replace("/", "\\")


def launcher_defaults():
    text = (ROOT / "launch_arc_a580.cmd").read_text(encoding="utf-8", errors="replace").split(":do_prebuild")[0]
    found = {}
    for line in text.splitlines():
        m = re.match(r'\s*(?:if not defined [\w ]*?)?\s*(?:if not defined \w+ )?set "((?:VICTORY|KLBF)_\w+)=([^"%]*)"', line)
        if m:
            found[m[1]] = m[2]
    for name in ("VICTORY_EXE", "VICTORY_GAME_DIR"):
        found.pop(name, None)
    return found


def igpu_settings():
    text = (ROOT / "scripts/igpu/run_igpu.ps1").read_text(encoding="utf-8-sig")
    block = re.search(r"\$GameSettings -eq 'igpu'\) \{(.*?)\n\}", text, re.S)[1]
    game = "".join(re.findall(r"'([^']*)'", block))
    return {
        "PIPELINE_LIBRARY": "0", "DISPLAY_MODE": "1280x720", "WORLD_SINGLE_SUBMIT": "auto",
        "CARD_BUFFERS_MB": "512", "CARD_WINDOWS_MB": "0", "DSTORAGE_STAGING_MB": "64",
        "WIDE_REFRESH": "1", "WIDE_MERGE": "1", "CARD_REHASH_RUNS": "1",
        "FFX_SCALE": "0.75", "OUTPUT": "1280x720", "GAME_SETTINGS": game,
        "TEXTURE_DROP_MIPS": "5", "IGPU_TEXTURE_MB": "640", "TEXTURE_MAX_DIM": "128", "VRAM_CEILING_MB": "4608",
        "TEXTURE_CATCHUP": "1", "WINDOW_KB": "256", "WINDOW_TAILS": "1", "KEEP_FREED": "0", "KEEP_SNAPSHOTS_MB": "64",
        "AMBIENT": "1.5", # (6b82bc7d22016cb5: making it never ends on Mesa 26.3.1; IGC_LOCK was for the Windows driver)
        "IGC_LOCK": "0",
        # Group barriers not every thread reaches wait in shared memory; the host's would stop the card.
        "GROUP_SYNC": "3",
        # The title polls with Sleep(0): a whole core of the power the GPU needs.
        "REST_SPINS": "1",
        # After the first two: alpha shadow cascades and light probes, 1-2 GB and over 30 s each to make.
        "SKIP_PIPELINES": "39f0e9aeb156a61c,6b82bc7d22016cb5,f133e35efed2a48a,2fe078146e7045ff,b80cd30e37e3fa05",
        "SKIP_FILE": win(BASE / "skip.txt"),
        "PATCH": (ROOT / "scripts/igpu/patch_rx580.txt").read_text().strip(),
        "DXC_DIR": win(BASE / "win"), "XESS_DIR": win(BASE / "win"),
    }


def slow_cpus():
    """The CPUs below the highest clock (E-cores), or none if all are alike."""
    top = {int(f.parts[5][3:]): int(f.read_text()) for f in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/cpuinfo_max_freq")}
    return {c for c, mhz in top.items() if mhz < max(top.values())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", default="/mnt/Compartilhado/x/game_scarlett_master.exe")
    p.add_argument("--keys", default="")
    p.add_argument("--memory", default="13G", help="the most RAM the run may hold, so that it ends and not the PC")
    p.add_argument("--command", default="", help="another command of the executable instead of run")
    p.add_argument("--all-cpus", action="store_true", help="not only the E-cores (the P-cores take the GPU's power)")
    p.add_argument("set", nargs="*")
    a = p.parse_args()
    if not Path(a.game).exists():
        sys.exit(f"game not found: {a.game}")
    if subprocess.run(["pgrep", "-f", r"integratedarc\.exe run"], capture_output=True).returncode == 0:
        sys.exit("the game is already running")

    env = {k: v for k, v in os.environ.items() if not k.startswith(("VICTORY_", "KLBF_"))}
    env.update(launcher_defaults())
    env.update({"VICTORY_" + k: v for k, v in igpu_settings().items()})
    if a.keys:
        env["VICTORY_KEYS"] = a.keys
    # What belongs to Proton goes by its own name.
    own = ("PROTON", "VKD3D", "DXVK", "WINE", "MESA", "ANV", "INTEL", "KLBF")
    for item in a.set:
        name, _, value = item.partition("=")
        env[name if name.startswith(own) and name != "INTEL_CACHED_BLOB" else "VICTORY_" + name] = value
    proton = sorted((BASE / "proton").iterdir())[-1]
    env.update({
        "WINEPREFIX": str(BASE / "prefix"), "PROTONPATH": str(proton), "GAMEID": "umu-default",
        "UMU_LOG": "1", "PRESSURE_VESSEL_FILESYSTEMS_RW": f"{Path(a.game).parent}:{BASE}",
    })
    env.setdefault("WINEDLLOVERRIDES", "d3dcompiler_47=n,b")
    # Under 1 GiB of memory of its own: the layer then knows an integrated GPU.
    env.setdefault("DXVK_CONFIG", "dxgi.maxDeviceMemory=512")
    env.setdefault("VKD3D_SHADER_CACHE_PATH", str(BASE / "vkd3d-cache"))
    (BASE / "vkd3d-cache").mkdir(exist_ok=True)

    logs = BASE / "logs"
    logs.mkdir(exist_ok=True)
    log = logs / time.strftime("linux_%Y%m%d_%H%M%S.log")
    args = a.command.split() or ["run", "--console", "series-s", win(a.game), "--execute"]
    command = ["systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={a.memory}",
               str(BASE / "dl/umu/umu/umu-run"), win(BASE / "win/integratedarc.exe"), *args]
    if not a.all_cpus and len(slow_cpus()) >= 8:
        os.sched_setaffinity(0, slow_cpus())
    print(f"log: {log}", flush=True)
    with open(log, "wb") as out:
        code = subprocess.run(command, env=env, cwd=BASE / "win", stdout=out, stderr=subprocess.STDOUT).returncode
    print(f"ended with {code}")


if __name__ == "__main__":
    main()
