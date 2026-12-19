#!/usr/bin/env bash
# Camera-forward phase pipeline after the teacher (runs/fwd_route_two_gated_s1): convergence gate, the two camera students,
# then the test evaluations (cmrl.cam_evaluate, seed 2026, 512 episodes, 0 and 3 obstacles, nominal and DR).
#   scripts/camfwd_chain.sh [students|eval|all]
set -uo pipefail
cd "$(dirname "$0")/.."
TEACHER=fwd_route_two_gated_s1
what=${1:-all}
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a runs/camfwd_chain.log; }

if [[ $what == students || $what == all ]]; then
  ok=$(scripts/py.sh -c "import json; b=json.load(open('runs/$TEACHER/best.json')); print(int(b['success_rate']>=0.85 and b.get('obstacle_collision',0)<=0.05*b['n']))")
  if [[ $ok != 1 ]]; then log "teacher below the stop rule (val success < 0.85 or obstacle collisions > 5 %): no students"; exit 1; fi
  for arch in vis_gated vis_mono; do
    log "student fwd_${arch}_s1 start"
    scripts/py.sh -m cmrl.student --name fwd_${arch}_s1 --arch $arch --seed 1 --set teacher=$TEACHER \
      > runs/fwd_${arch}_s1.out 2>&1
    log "student fwd_${arch}_s1 exit $?"
  done
fi

if [[ $what == eval || $what == all ]]; then
  for obst in 0 3; do
    for cond in "--cam nominal" "--cam dr --physics-dr"; do
      for pol in expert_fwd $TEACHER fwd_vis_gated_s1 fwd_vis_mono_s1; do
        log "eval $pol obst $obst $cond"
        scripts/py.sh -m cmrl.cam_evaluate $pol --episodes 512 --obstacles $obst $cond >> runs/camfwd_eval.log 2>&1
        log "  exit $?"
      done
      log "eval cam_vis_gated_s1 (obstacles_only) obst $obst $cond"
      scripts/py.sh -m cmrl.cam_evaluate cam_vis_gated_s1 --episodes 512 --obstacles $obst --fwd-variant obstacles_only \
        $cond >> runs/camfwd_eval.log 2>&1
      log "  exit $?"
    done
  done
fi
