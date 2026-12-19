#!/usr/bin/env bash
# Sim-to-real robustness sweeps (cmrl.evaluate --sweep all, 256 test episodes per point, ~25 min per run) for the
# seed-1 runs of the main comparisons, the deployable DR-trained policy and the expert; then the reports.
#   scripts/sweep_matrix.sh [RUN ...]     (default: the list below)
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUNS=("$@")
[[ ${#RUNS[@]} -gt 0 ]] || RUNS=(main_two_gated_s1 main_mono_s1 main_two_hard_s1 main_two_hardgray_s1 deploy_two_gated_dr_s1)
for r in "${RUNS[@]}"; do
  [[ -f "runs/$r/best.pt" ]] || { echo "skip $r (no best.pt)"; continue; }
  [[ -f "runs/$r/sweep_s2026_best.json" ]] || scripts/py.sh -m cmrl.evaluate "$r" --episodes 256 --sweep all 2>&1 | grep -E "^$r|Error"
done
# expert reference: test metrics with the smoothness fields, and its sweeps
scripts/py.sh -m cmrl.evaluate --expert --episodes 512 2>&1 | grep -E "^expert|Error"
[[ -f runs/expert/sweep_s2026_best.json ]] || scripts/py.sh -m cmrl.evaluate --expert --episodes 256 --sweep all 2>&1 | grep -E "^expert|Error"
scripts/py.sh -m cmrl.report --prefix main --tag s2026_dtdefault_best
echo "sweeps done: docs/results/robustness.png, robustness.md, smooth_s2026_dtdefault_best.md"
