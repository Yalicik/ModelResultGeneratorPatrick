"""Simulation device for the viewers (cmrl.play, cmrl.watch_training), chosen BEFORE torch / Warp start.

--device auto (default): the CPU while a training run (cmrl.train / cmrl.student) is running or the GPU has less than
MIN_FREE_MIB free, else the GPU. On this 8 GB laptop GPU a training run uses about 7 GB: a viewer on the GPU then
fails with "out of memory", or could take memory the training needs at its next validation and crash it.

--device cpu hides the GPU from the process (CUDA_VISIBLE_DEVICES="") so it cannot touch the training's memory, and
runs the same environment and policy code with Warp's CPU kernels: about 1 min of computation per episode instead of a
few seconds, and the same behaviour (small floating-point differences, as between two GPU runs).
"""
from __future__ import annotations

import os
import re
import subprocess

MIN_FREE_MIB = 3000
_TRAIN_RE = re.compile(r"-m\s+cmrl\.(train|student)\b")


def _arg(argv, name, default):
    for i, x in enumerate(argv):
        if x == name and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith(name + "="):
            return x.split("=", 1)[1]
    return default


def training_runs() -> list[str]:
    """Command lines of running training processes (cmrl.train / cmrl.student)."""
    try:
        out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, timeout=10).stdout
    except Exception:          # noqa: BLE001
        return []
    return [ln.strip() for ln in out.splitlines() if _TRAIN_RE.search(ln) and "python" in ln]


def gpu_free_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except Exception:          # noqa: BLE001 - no NVIDIA driver / GPU
        return None


def select_device(argv) -> str:
    """Resolve --device auto|cpu|cuda from argv; for the CPU, hide the GPU before torch / Warp initialise CUDA."""
    want = _arg(argv, "--device", "auto")
    if want not in ("auto", "cpu", "cuda"):
        raise SystemExit(f"--device must be auto, cpu or cuda (got {want})")
    dev = want
    if want == "auto":
        runs, free = training_runs(), gpu_free_mib()
        if runs:
            name = re.search(r"--name\s+(\S+)", runs[0])
            print(f"a training run is using the GPU ({name.group(1) if name else runs[0][:80]}): simulating on the "
                  "CPU instead (slower, about 1 min per episode; --device cuda forces the GPU).", flush=True)
            dev = "cpu"
        elif free is None:
            print("no usable GPU found: simulating on the CPU (about 1 min per episode).", flush=True)
            dev = "cpu"
        elif free < MIN_FREE_MIB:
            print(f"the GPU has only {free} MiB free: simulating on the CPU instead (slower, about 1 min per "
                  "episode; --device cuda forces the GPU).", flush=True)
            dev = "cpu"
        else:
            dev = "cuda"
    if dev == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return dev


def force_warp_on_cpu():
    """On the CPU the environments would pick MuJoCo's C++ backend, which runs one world only; the viewers simulate
    several, so use Warp's CPU kernels (the same code path as on the GPU)."""
    import reaf.simulation.torch as R
    if getattr(R.Simulator, "_cmrl_cpu_warp", False):
        return
    orig = R.Simulator

    def simulator(**kw):
        if str(kw.get("xpu_device", "cpu")).startswith("cpu"):
            kw["impl"] = "warp"
        return orig(**kw)

    simulator._cmrl_cpu_warp = True
    R.Simulator = simulator
