#!/usr/bin/env bash
# Camera phase: every test evaluation, sweep, table and video (one GPU job at a time).
#   scripts/cam_eval_all.sh "cam_vis_gated_s1 cam_vis_mono_s1 cam_mlp_gated_s1 ..."  [sweep policies]
set -uo pipefail
cd "$(dirname "$0")/.."
STUDENTS=${1:-$(ls -d runs/cam_*_s? | xargs -n1 basename | tr '\n' ' ')}
SWEEP=${2:-"modular $(ls -d runs/cam_*_s1 | xargs -n1 basename | tr '\n' ' ')"}
PY="scripts/py.sh -m cmrl.cam_evaluate"
log() { echo "[$(date +%H:%M:%S)] $*" >> runs/cam_eval/eval_all.log; }
mkdir -p runs/cam_eval
log "nominal"
$PY teacher modular $STUDENTS > runs/cam_eval/nominal.out 2>&1
log "camera DR"
$PY teacher modular $STUDENTS --cam dr > runs/cam_eval/camdr.out 2>&1
log "physics DR"
$PY teacher modular $STUDENTS --physics-dr > runs/cam_eval/physdr.out 2>&1
log "sweeps: $SWEEP"
$PY $SWEEP --sweep all --episodes 256 --no-mq > runs/cam_eval/sweeps.out 2>&1
log "report"
scripts/py.sh -m cmrl.cam_report > runs/cam_eval/report.out 2>&1
log "done"
