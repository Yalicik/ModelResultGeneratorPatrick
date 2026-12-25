"""Build a portable zip of the generalisation-phase models + the code to simulate them (Scene Lab, live viewer).

    scripts/py.sh deploy/make_package.py                       # every Scene Lab model, inference-only checkpoints
    scripts/py.sh deploy/make_package.py --full                # teachers with critics too (training can resume)
    scripts/py.sh deploy/make_package.py --models gen_gmap_gated_s1 gen_gmap_gated_s2

Output: dist/patrick_scene_lab_<date>.zip with one top folder, patrick_scene_lab/. On the other computer: unzip,
./setup.sh (creates .venv and installs the pinned packages), ./run_scene_lab.sh. See PACKAGE_README.md (written into
the zip as README.md).

What goes in:
  * the models of the Scene Lab form (cmrl.scene_lab.MODELS) that have runs/<name>/best.pt, and the teacher
    checkpoints they load (a camera student takes its observation normaliser and scene settings from its teacher);
  * camera students are stored as trained (actor + normaliser + config, 2.3 MB). Teachers are cut down to the same
    three parts ("slim": True, 11.8 -> 1.3 MB); the actions are checked here to be bit-identical to the full checkpoint;
  * the robot-side exports (exports/<name>/), the trace tools, the saved test results the form shows for test layouts,
    the 512 test layouts per family, example scenes, code, configs, robot model and the design document.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TOP = "patrick_scene_lab"

CODE = ["cmrl/*.py", "cmrl/scene_lab.html", "configs/**/*", "robot/mjcf/**/*", "deploy/*.py", "deploy/PACKAGE_README.md",
        "realtest/*.py", "tests/test_scene_lab.py", "scripts/py.sh", "docs/DESIGN.md", "docs/REALTEST.md",
        "docs/results/gen/**/*", "scenes/real/*.yaml"]
RUN_FILES = ["config.yaml", "best.json", "kind.json", "gentest_*_s2026_cam-nominal_best.json"]
EXAMPLE_SCENES = ["demo_two_gated", "hand_chair_cabinet", "ho_dense_seed176490698"]
PINNED = ["playground==1.0.1", "reaf==1.1.2", "reaf-sim==1.0.1", "mujoco==4.0.1", "mujoco-warp==4.0.1",
          "warp-lang==1.18.0", "torch==2.13.0", "numpy==2.5.5", "pyyaml==6.0.3", "imageio==2.38.2",
          "imageio-ffmpeg==0.8.1", "pillow==13.0.0", "matplotlib==3.11.2", "pytest"]


def slim(st: dict) -> dict:
    return {"actor": st["actor"], "norm": st["norm"], "cfg": st["cfg"], "slim": True}


def is_teacher(st: dict) -> bool:
    return "critic" in st


def check_same_actions(full: dict, small: dict, n: int = 256) -> float:
    """Max |action difference| between a full and an inference-only teacher checkpoint on random inputs."""
    from cmrl.camfwd import extra_obs_dim
    from cmrl.env import OBS_NAMES
    from cmrl.genenv import GEN_OBS_NAMES
    from cmrl.policy import REACH_IDX
    from cmrl.train import Agent
    cfg = full["cfg"]
    dim = len(GEN_OBS_NAMES) if cfg.get("gen") else len(OBS_NAMES) + extra_obs_dim(cfg.get("camfwd"))   # load_agent
    a, b = Agent(cfg, dim, "cpu"), Agent(cfg, dim, "cpu")
    a.load(full)
    b.load(small)
    a.actor.eval(), b.actor.eval()
    g = torch.Generator().manual_seed(0)
    obs = torch.randn(n, dim, generator=g)
    obs[:, REACH_IDX] = torch.rand(n, generator=g) * 0.6             # reach distance across far / gray / near
    goal = torch.randn(n, 3, generator=g)
    return float((a.act(obs, goal, explore=False) - b.act(obs, goal, explore=False)).abs().max())


def lock_file() -> str:
    if sys.platform != "linux":
        # Keep the reference Linux environment when packaging on macOS or Windows.
        reference = ROOT / "requirements-lock-linux.txt"
        return reference.read_text() if reference.exists() else ""
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""
    return "# Exact versions of the machine the package was built on (Linux x86_64, Python %d.%d)\n" % sys.version_info[:2] \
        + out


def main():
    from cmrl.scene_lab import FAMILIES, MODEL, RECOMMENDED, cached_layout_file, gen_cfg, run_dir
    from cmrl.sim2real import runtime_kind
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="Scene Lab model names to include (default: all with a best.pt)")
    ap.add_argument("--full", action="store_true", help="keep the teachers' critics (training can resume from them)")
    ap.add_argument("--out", default=str(ROOT / "dist"))
    a = ap.parse_args()

    names = [n for n, m in MODEL.items() if m["kind"] not in ("expert", "est_expert") and (run_dir(n) / "best.pt").exists()]
    if a.models:
        missing = set(a.models) - set(names)
        if missing:
            sys.exit(f"not a Scene Lab model with a best.pt: {', '.join(sorted(missing))}")
        names = [n for n in names if n in set(a.models)]

    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / TOP
        dst.mkdir()

        def put(rel: str, src: Path | None = None, text: str | None = None, data: bytes | None = None):
            p = dst / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if text is not None:
                p.write_text(text)
            elif data is not None:
                p.write_bytes(data)
            else:
                shutil.copy2(src, p)

        n_code = 0
        for pat in CODE:
            for f in sorted(ROOT.glob(pat)):
                rel = f.relative_to(ROOT).as_posix()
                if f.is_file() and "__pycache__" not in rel:
                    put(rel, f)
                    n_code += 1

        # models: (run folder, checkpoint name) pairs, the listed ones first, then the teachers they load
        todo, seen, index = [(run_dir(n), "best", n) for n in names], set(), []
        while todo:
            d, ck, label = todo.pop(0)
            if (d.name, ck) in seen:
                continue
            seen.add((d.name, ck))
            src = d / f"{ck}.pt"
            st = torch.load(src, map_location="cpu", weights_only=False)
            rel = f"runs/{d.name}/{ck}.pt"
            if is_teacher(st) and not a.full:
                small = slim(st)
                diff = check_same_actions(st, small)
                if diff != 0.0:
                    sys.exit(f"{d.name}/{ck}.pt: the inference-only checkpoint changes the actions (max diff {diff:g})")
                buf = io.BytesIO()
                torch.save(small, buf)
                put(rel, data=buf.getvalue())
                how = "slim teacher, same actions"
            else:
                put(rel, src)
                how = "full teacher" if is_teacher(st) else "as trained (actor + normaliser)"
            for pat in RUN_FILES:
                for f in sorted(d.glob(pat)):
                    put(f"runs/{d.name}/{f.name}", f)
            cfg = st["cfg"]
            if cfg.get("teacher"):
                todo.append((ROOT / "runs" / cfg["teacher"], cfg.get("teacher_ckpt", "best"), cfg["teacher"]))
            best = json.loads((d / "best.json").read_text()) if (d / "best.json").exists() else {}
            index.append({"name": label, "file": rel, "arch": cfg.get("arch"), "seed": cfg.get("seed"),
                          "teacher": cfg.get("teacher"), "stored": how, "val_success": best.get("success_rate"),
                          "sha256": hashlib.sha256((dst / rel).read_bytes()).hexdigest()})
            print(f"  {rel:<44} {(dst / rel).stat().st_size / 1e6:5.1f} MB  {how}")

        # saved evaluations of the rows without a checkpoint (shown for test layouts), exports, test layouts
        for d in sorted((ROOT / "runs" / "gen_eval").glob("*")):
            if d.is_dir():
                for f in sorted(d.glob("gentest_*_s2026_cam-nominal_best.json")):
                    put(f"runs/gen_eval/{d.name}/{f.name}", f)
        exports = [n for n in names if runtime_kind(n)]
        for e in exports:
            for f in sorted((ROOT / "exports" / e).glob("*")):
                if f.is_file():
                    put(f"exports/{e}/{f.name}", f)
        G, n_lay = gen_cfg(), 0
        for fam in FAMILIES:
            p = cached_layout_file(G, fam, 2026, 512, 512)
            if p.exists():
                put(p.relative_to(ROOT).as_posix(), p)
                n_lay += 1
        for k in EXAMPLE_SCENES:
            f = ROOT / "scenes" / "lab" / k / "scene.json"
            if f.exists():
                put(f"scenes/lab/{k}/scene.json", f)

        put("requirements.txt", text="# Simulation + Scene Lab (pinned to the versions the models were trained with)\n"
                                     + "\n".join(PINNED) + "\n# robot-side runtime only (exports/): numpy + torch\n")
        lock = lock_file()
        if lock:
            put("requirements-lock-linux.txt", text=lock)
        put("setup.sh", text=SETUP_SH)
        put("run_scene_lab.sh", text=RUN_SH)
        put("setup.bat", text=SETUP_BAT)
        put("run_scene_lab.bat", text=RUN_BAT)
        put("README.md", ROOT / "deploy" / "PACKAGE_README.md")
        put("docs/PROJECT_README.md", ROOT / "README.md")
        put("models.json", text=json.dumps({"built": time.strftime("%Y-%m-%d %H:%M"), "recommended": RECOMMENDED,
                                            "teachers": "full" if a.full else "slim (inference only)",
                                            "exports": exports, "test_layout_families": n_lay, "models": index},
                                           indent=1) + "\n")
        for f in ("setup.sh", "run_scene_lab.sh", "scripts/py.sh"):
            (dst / f).chmod(0o755)

        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        z = out / f"{TOP}_{time.strftime('%Y%m%d')}{'_full' if a.full else ''}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for f in sorted(dst.rglob("*")):
                if f.is_file():
                    info = zipfile.ZipInfo.from_file(f, f.relative_to(dst.parent).as_posix())
                    info.compress_type = zipfile.ZIP_DEFLATED
                    zf.writestr(info, f.read_bytes())
        print(f"{len(index)} checkpoints, {len(exports)} exports, {n_lay} test-layout files, {n_code} code/doc files -> "
              f"{z.relative_to(ROOT) if z.is_relative_to(ROOT) else z} ({z.stat().st_size / 1e6:.1f} MB)")


SETUP_SH = r"""#!/usr/bin/env bash
# One-time setup: creates .venv here and installs the pinned packages (a few GB, mostly torch).
#   ./setup.sh                  prefers python3.12, then python3.13
#   PYTHON=python3.12 ./setup.sh
#   ./setup.sh --lock           exact versions of the build machine (Linux x86_64 + NVIDIA only)
set -euo pipefail
cd "$(dirname "$0")"
# Prevent ROS or another Python installation from entering the new environment.
unset PYTHONPATH PYTHONHOME
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif command -v python3.12 >/dev/null 2>&1; then
  PY=python3.12
elif command -v python3.13 >/dev/null 2>&1; then
  PY=python3.13
else
  PY=python3
fi
if ! "$PY" -c 'import sys; sys.exit(not ((3, 12) <= sys.version_info[:2] < (3, 14)))'; then
  echo "The pinned dependencies require Python 3.12 or 3.13; install Python 3.12 or set PYTHON=... to its path." >&2
  exit 1
fi
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if [[ "${1:-}" == "--lock" ]]; then
  .venv/bin/python -m pip install -r requirements-lock-linux.txt
else
  .venv/bin/python -m pip install -r requirements.txt
fi
echo "Checking the install ..."
CMRL_PYTHON="$PWD/.venv/bin/python" scripts/py.sh -m pytest -q tests/test_scene_lab.py
CMRL_PYTHON="$PWD/.venv/bin/python" scripts/py.sh -c "from cmrl.scene_lab import pick_device; print('simulation device:', pick_device())"
echo "Done. Start the Scene Lab with ./run_scene_lab.sh"
"""

RUN_SH = r"""#!/usr/bin/env bash
# Start the Scene Lab web form (http://127.0.0.1:8766). Extra options go through, e.g. --port 9000, --device cpu.
cd "$(dirname "$0")"
exec scripts/py.sh -m cmrl.scene_lab "$@"
"""

SETUP_BAT = "\r\n".join([
    '@echo off',
    'setlocal',
    'rem One-time setup on Windows (untested): needs Python 3.12 or 3.13 from python.org.',
    'cd /d "%~dp0"',
    'set "PYTHONPATH="',
    'set "PYTHONHOME="',
    'py -3.12 -c "import sys" >nul 2>&1',
    'if errorlevel 1 (',
    '    py -3.13 -c "import sys" >nul 2>&1',
    '    if errorlevel 1 (',
    '        echo The pinned dependencies require Python 3.12 or 3.13.',
    '        exit /b 1',
    '    )',
    '    py -3.13 -m venv .venv || exit /b 1',
    ') else (',
    '    py -3.12 -m venv .venv || exit /b 1',
    ')',
    '.venv\\Scripts\\python -m pip install --upgrade pip || exit /b 1',
    '.venv\\Scripts\\python -m pip install -r requirements.txt || exit /b 1',
    '.venv\\Scripts\\python -m pytest -q tests\\test_scene_lab.py || exit /b 1',
    'echo Done. Start the Scene Lab with run_scene_lab.bat',
    '',
])

RUN_BAT = "\r\n".join([
    '@echo off',
    'setlocal',
    'cd /d "%~dp0"',
    'set "PYTHONHOME="',
    'set "PYTHONPATH=%~dp0"',
    'set "WARP_CACHE_PATH=%~dp0.cache\\warp"',
    'if not exist ".venv\\Scripts\\python.exe" (',
    '    echo Run setup.bat first.',
    '    exit /b 1',
    ')',
    '.venv\\Scripts\\python -m cmrl.scene_lab %*',
    'exit /b %errorlevel%',
    '',
])


if __name__ == "__main__":
    main()
