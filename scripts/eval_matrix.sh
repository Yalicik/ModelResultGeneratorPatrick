#!/usr/bin/env bash
# Evaluate every finished run of a matrix on the held-out test split (seed 2026, 512 episodes), at the training
# physics step, at 2 ms (sim-to-sim check) and under domain randomisation; then build the report.
#   scripts/eval_matrix.sh PREFIX
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="$1"
cd "$ROOT"
RUNS=$(ls -d runs/${PREFIX}_*_s* 2>/dev/null | grep -v '\.out$' | xargs -n1 basename)
for r in $RUNS; do
  [[ -f "runs/$r/best.pt" ]] || continue
  [[ -f "runs/$r/test_s2026_dtdefault_best.json" ]] || scripts/py.sh -m cmrl.evaluate "$r" --episodes 512 2>&1 | grep -E "^$r|Error"
  [[ -f "runs/$r/test_s2026_dt0.002_best.json" ]] || scripts/py.sh -m cmrl.evaluate "$r" --episodes 512 --physics-dt 0.002 2>&1 | grep -E "^$r|Error"
  [[ -f "runs/$r/test_s2026_dtdefault_best_dr.json" ]] || scripts/py.sh -m cmrl.evaluate "$r" --episodes 512 --dr 2>&1 | grep -E "^$r|Error"
done
for tag in s2026_dtdefault_best s2026_dt0.002_best s2026_dtdefault_best_dr; do
  scripts/py.sh -m cmrl.report --prefix "$PREFIX" --tag "$tag" 2>&1 | tail -n +1 > /dev/null
done
echo "report: docs/results/"
