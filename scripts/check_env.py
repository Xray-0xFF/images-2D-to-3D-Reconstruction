"""Environment check: run this first on every machine (Kali laptop, Colab).

    python scripts/check_env.py

It never fails hard; it reports what is available so you know which parts of the
pipeline can run where.
"""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path

OK, WARN, MISS = "[ OK ]", "[WARN]", "[MISS]"


def check_module(name: str, required: bool = True) -> object | None:
    try:
        mod = importlib.import_module(name)
        print(f"{OK} {name:<12} {getattr(mod, '__version__', '?')}")
        return mod
    except Exception as e:  # noqa: BLE001 - report any import problem
        print(f"{MISS if required else WARN} {name:<12} not importable ({type(e).__name__}: {e})")
        return None


def ram_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    return None


def main() -> int:
    print(f"Python    {sys.version.split()[0]}  ({platform.system()} {platform.machine()})")
    if sys.prefix == sys.base_prefix:
        print(f"{WARN} Not inside a virtual environment. On Kali use: python3 -m venv .venv")
    ram = ram_gb()
    if ram is not None:
        print(f"{OK if ram >= 7 else WARN} RAM       {ram:.1f} GB")
    free = shutil.disk_usage(Path.cwd()).free / 1024**3
    print(f"{OK if free >= 10 else WARN} Disk free {free:.1f} GB (Nerfstudio + datasets need ~10 GB+)")

    print("\n-- Day 1-2 (local, CPU) --")
    check_module("numpy")
    check_module("cv2")
    check_module("yaml")
    pyc = check_module("pycolmap")
    if pyc is not None:
        has_cuda = getattr(pyc, "has_cuda", False)
        print(f"{OK if has_cuda else WARN} pycolmap CUDA: {has_cuda} "
              f"({'dense MVS possible' if has_cuda else 'sparse SfM only; dense MVS needs CUDA'})")
    check_module("open3d")

    colmap = shutil.which("colmap")
    if colmap:
        out = subprocess.run([colmap, "help"], capture_output=True, text=True, timeout=30)
        first = (out.stdout or out.stderr).strip().splitlines()[:1]
        print(f"{OK} colmap CLI {colmap}  {first[0] if first else ''}")
    else:
        print(f"{WARN} colmap CLI not on PATH (optional: pycolmap covers sparse SfM; "
              "`sudo apt install colmap` gives the GUI)")

    print("\n-- Day 3+ (GPU, usually Colab) --")
    torch = check_module("torch", required=False)
    if torch is not None:
        cuda = torch.cuda.is_available()
        print(f"{OK if cuda else WARN} torch CUDA available: {cuda}"
              + (f" ({torch.cuda.get_device_name(0)})" if cuda else ""))
    print(f"{OK if shutil.which('nvidia-smi') else WARN} nvidia-smi "
          f"{'found' if shutil.which('nvidia-smi') else 'not found (expected on this laptop)'}")
    print(f"{OK if shutil.which('ns-train') else WARN} ns-train "
          f"{'found' if shutil.which('ns-train') else 'not found (install on Colab, Day 3)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
