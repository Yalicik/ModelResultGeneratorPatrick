#!/usr/bin/env bash
# Camera-phase students (cmrl.student), one after another (one GPU job at a time).
#   scripts/run_cam_students.sh "vis_gated vis_mono mlp_gated" "1 2" [extra --set args]
set -uo pipefail
cd "$(dirname "$0")/.."
ARCHS=${1:-"vis_gated vis_mono mlp_gated"}
SEEDS=${2:-"1"}
shift 2 || true
for s in $SEEDS; do
  for a in $ARCHS; do
    name="cam_${a}_s${s}"
    echo "[$(date +%H:%M:%S)] start $name" >> runs/cam_queue.log
    scripts/py.sh -m cmrl.student --name "$name" --arch "$a" --seed "$s" --set "$@" > "runs/${name}.out" 2>&1
    echo "[$(date +%H:%M:%S)] end $name exit $?" >> runs/cam_queue.log
  done
done
