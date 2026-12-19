#!/usr/bin/env bash
# Queue step (generalisation phase): evaluate RUN's final checkpoint on all test families when its best
# (validation-picked) checkpoint is not the final one. Waits for a free GPU first. Log: runs/gen_eval/eval_<RUN>_last.log
#   bash scripts/gen_eval_last_if_differs.sh RUN
set -uo pipefail
RUN=$1
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
read -r B L < <(python3 - "$RUN" <<'PY'
import json, sys
r = sys.argv[1]
b = json.load(open(f"runs/{r}/best.json"))["env_steps"]
v = [json.loads(l) for l in open(f"runs/{r}/log.jsonl") if '"val"' in l]
print(b, v[-1]["env_steps"])
PY
)
if [[ "$B" == "$L" ]]; then echo "$RUN: best = last ($B), no extra evaluation"; exit 0; fi
echo "$RUN: best at $B, last at $L -> evaluating --ckpt last"
bash scripts/gen_gpu_wait.sh
scripts/py.sh -m cmrl.gen_evaluate "$RUN" --families all --ckpt last > "runs/gen_eval/eval_${RUN}_last.log" 2>&1
