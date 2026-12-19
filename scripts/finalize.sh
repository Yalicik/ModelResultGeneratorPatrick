#!/usr/bin/env bash
# Runs after all training: adopt the pilot runs as seed 1, evaluate every matrix on the test split, build the
# reports, train the deployable policy with domain randomisation, export it.  Log: runs/finalize.log
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
for a in two_gated mono; do
  if [[ -d runs/pilot5_${a}_s1 && ! -d runs/main_${a}_s1 ]]; then
    mv runs/pilot5_${a}_s1 runs/main_${a}_s1; mv runs/pilot5_${a}_s1.out runs/main_${a}_s1.out
    echo "adopted pilot5_${a}_s1 as main_${a}_s1"
  fi
done
scripts/eval_matrix.sh main
scripts/eval_matrix.sh ppo
for r in $(ls -d runs/main_*_s* | grep -v '\.out$' | xargs -n1 basename); do
  [[ -f runs/$r/bc.pt && ! -f runs/$r/test_s2026_dtdefault_bc.json ]] && scripts/py.sh -m cmrl.evaluate "$r" --episodes 512 --ckpt bc 2>&1 | grep -E "^$r"
done
scripts/py.sh -m cmrl.report --prefix main --tag s2026_dtdefault_best
scripts/py.sh -m cmrl.report --prefix main --tag s2026_dtdefault_bc --out docs/results/bc
# deployable policy: the method trained with domain randomisation
if [[ ! -f runs/deploy_two_gated_dr_s1/last.pt ]]; then
  scripts/py.sh -m cmrl.train --name deploy_two_gated_dr_s1 --arch two_gated --seed 1 \
    --set total_env_steps=60000000 "dr=$(python3 -c 'import yaml,json;print(json.dumps(yaml.safe_load(open("configs/dr.yaml"))["dr"]))')" \
    > runs/deploy_two_gated_dr_s1.out 2>&1
fi
scripts/py.sh -m cmrl.evaluate deploy_two_gated_dr_s1 --episodes 512 --dr
scripts/py.sh -m cmrl.evaluate deploy_two_gated_dr_s1 --episodes 512
scripts/py.sh deploy/export_policy.py runs/deploy_two_gated_dr_s1 --verify-episodes 16
scripts/sweep_matrix.sh
echo "finalize done $(date)"
