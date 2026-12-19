#!/usr/bin/env bash
# Run the comparison matrix sequentially on one GPU: every arch x every seed, same budget and demos.
#   scripts/run_matrix.sh PREFIX "two_gated mono two_hard ..." "1 2 3" [extra --set args...]
# Runs that already finished (runs/<name>/last.pt) are skipped, so the script can be restarted.
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="$1"; ARCHS="$2"; SEEDS="$3"; shift 3
cd "$ROOT"
for seed in $SEEDS; do
  for arch in $ARCHS; do
    name="${PREFIX}_${arch}_s${seed}"
    if [[ -f "runs/$name/last.pt" ]]; then echo "skip $name"; continue; fi
    echo "[$(date +%T)] start $name"
    scripts/py.sh -m cmrl.train --name "$name" --arch "$arch" --seed "$seed" "$@" > "runs/$name.out" 2>&1
    echo "[$(date +%T)] end $name (exit $?)"
  done
done
