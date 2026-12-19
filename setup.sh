#!/usr/bin/env bash
# One-time setup: creates .venv here and installs the pinned packages (a few GB, mostly torch).
#   ./setup.sh                  uses python3 (3.10 or newer; built and tested with 3.12)
#   PYTHON=python3.12 ./setup.sh
#   ./setup.sh --lock           exact versions of the build machine (Linux x86_64 + NVIDIA only)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info[:2] >= (3, 10), sys.version' \
  || { echo "Need Python 3.10 or newer (3.12 recommended); set PYTHON=..." >&2; exit 1; }
"$PY" -c 'import sys; sys.exit(sys.version_info[:2] > (3, 13))' \
  || echo "Note: built and tested with Python 3.12; if pip finds no wheels, use PYTHON=python3.12 ./setup.sh" >&2
"$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if [[ "${1:-}" == "--lock" ]]; then
  .venv/bin/python -m pip install -r requirements-lock-linux.txt
else
  .venv/bin/python -m pip install -r requirements.txt
fi
echo "Checking the install ..."
scripts/py.sh -m pytest -q tests/test_scene_lab.py
scripts/py.sh -c "from cmrl.scene_lab import pick_device; print('simulation device:', pick_device())"
echo "Done. Start the Scene Lab with ./run_scene_lab.sh"
