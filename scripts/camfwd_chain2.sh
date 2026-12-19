#!/usr/bin/env bash
# Camera-forward phase, students v2: same teacher and budget as scripts/camfwd_chain.sh, with the table
# region-of-interest gate in perception (configs/camfwd.yaml perception), then their test evaluations.
set -uo pipefail
cd "$(dirname "$0")/.."
TEACHER=fwd_route_two_gated_s1
OV='camfwd_overrides={perception: {table_gate: true, table_gate_margin: 0.15, table_link: 0.4}}'
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a runs/camfwd_chain2.log; }
for arch in vis_gated vis_mono; do
  log "student fwd2_${arch}_s1 start"
  scripts/py.sh -m cmrl.student --name fwd2_${arch}_s1 --arch $arch --seed 1 --set teacher=$TEACHER "$OV" \
    > runs/fwd2_${arch}_s1.out 2>&1
  log "student fwd2_${arch}_s1 exit $?"
done
for obst in 0 3; do
  for cond in "--cam nominal" "--cam dr --physics-dr"; do
    for pol in fwd2_vis_gated_s1 fwd2_vis_mono_s1; do
      log "eval $pol obst $obst $cond"
      scripts/py.sh -m cmrl.cam_evaluate $pol --episodes 512 --obstacles $obst $cond >> runs/camfwd_eval2.log 2>&1
      log "  exit $?"
    done
  done
done
