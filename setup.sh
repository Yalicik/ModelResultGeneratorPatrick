#!/usr/bin/env bash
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
