#!/usr/bin/env bash
# Run Python with this project on the path (mujoco 4.0.1, mujoco_warp 4.0.1, playground 1.0.1, torch 2.13).
# Interpreter: $CMRL_PYTHON if set, else ./.venv (made by setup.sh in the portable package), else the MuJoCo
# Playground venv of the original machine, else python3.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PLAYGROUND_PY=/home/yusuf-ali-gundogdu/Documents/ChatGPT/GYM_RL_SIM/platforms/mujoco/.venv/bin/python
if [[ -n "${CMRL_PYTHON:-}" ]]; then PY="$CMRL_PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then PY="$ROOT/.venv/bin/python"
elif [[ -x "$PLAYGROUND_PY" ]]; then PY="$PLAYGROUND_PY"
else PY="$(command -v python3 || true)"
fi
[[ -n "$PY" && -x "$PY" ]] || { echo "No Python found: run ./setup.sh or set CMRL_PYTHON" >&2; exit 1; }
cd "$ROOT"
exec env -u PYTHONPATH -u PYTHONHOME -u ROS_DISTRO -u ROS_VERSION -u AMENT_PREFIX_PATH \
  PYTHONPATH="$ROOT${CMRL_EXTRA_PATH:+:$CMRL_EXTRA_PATH}" XDG_CACHE_HOME="$ROOT/.cache" MPLCONFIGDIR="$ROOT/.cache/matplotlib" \
  WARP_CACHE_PATH="$ROOT/.cache/warp" "$PY" "$@"
