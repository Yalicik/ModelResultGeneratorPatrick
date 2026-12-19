#!/usr/bin/env bash
# Generalisation phase training chain (configs/gen.yaml): teacher, then the camera students one after another.
# Stops after the teacher unless its best validation success reaches the stop rule (0.90).
#   scripts/gen_chain.sh [teacher|students|all]
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
WHAT="${1:-all}"
LOG=runs/gen_chain.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

if [[ "$WHAT" == "teacher" || "$WHAT" == "all" ]]; then
  say "teacher gen_teacher_s1 start"
  scripts/py.sh -m cmrl.train --name gen_teacher_s1 --set gen=configs/gen.yaml total_env_steps=15000000 eval_every_iters=1000 \
    > runs/gen_teacher_s1.out 2>&1 || { say "teacher FAILED"; exit 1; }
  ok=$(scripts/py.sh -c "import json; print(int(json.load(open('runs/gen_teacher_s1/best.json'))['success_rate'] >= 0.90))")
  say "teacher done: $(scripts/py.sh -c "import json; d=json.load(open('runs/gen_teacher_s1/best.json')); print(d['success'], '/', d['n'], 'at', d['env_steps'])")"
  if [[ "$ok" != "1" ]]; then say "teacher below the 0.90 stop rule: stopping"; exit 2; fi
fi
if [[ "$WHAT" == "students" || "$WHAT" == "all" ]]; then
  for spec in "gen_gmap_gated_s1 gmap_gated 1" "gen_gnoroute_gated_s1 gnoroute_gated 1" "gen_gold_gated_s1 gold_gated 1" \
              "gen_gmap_mono_s1 gmap_mono 1" "gen_gmap_gated_s2 gmap_gated 2"; do
    set -- $spec
    say "student $1 ($2, seed $3) start"
    scripts/py.sh -m cmrl.student --gen --name "$1" --arch "$2" --seed "$3" --set teacher=gen_teacher_s1 total_env_steps=12000000 \
      > "runs/$1.out" 2>&1 || { say "student $1 FAILED"; exit 3; }
    say "student $1 done: $(grep 'done' runs/$1/train.log | tail -1)"
  done
fi
say "chain finished"
