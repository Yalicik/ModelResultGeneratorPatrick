"""Does the bottle-friction randomisation reach the grasp? Privileged expert (true state, so perception is out of the
picture) on the generalisation train family, nominal camera, physics randomisation with a FIXED bottle friction:
friction_mode "object" (old: only the bottle geoms take the sample; MuJoCo uses the larger of the two friction values
for an equal-priority contact, so the finger pads' 1.0 wins for any sample below 1.0) vs "pair" (the finger geoms
take the same sample, cmrl/env.py object_friction_mode). Same layouts and seeds for every row.

    scripts/py.sh -m cmrl.grasp_dr_check [--episodes 128] [--frictions 0.3,0.5,1.0]
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from .gen import load_gen
from .gen_evaluate import ExpertPolicy, family_layouts, gen_rollout
from .genenv import GenEnv
from .scene import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--frictions", default="0.3,0.5,1.0")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    G = load_gen()
    lay = family_layouts(G, "train", a.seed, a.episodes, "cuda:0")
    res = {}
    for f in [float(x) for x in a.frictions.split(",")]:
        for mode in ("object", "pair"):
            t0 = time.time()
            dr = {"object_friction": [f, f], "object_friction_mode": mode}
            env = GenEnv(a.episodes, gen=G, family="train", seed=a.seed, auto_reset=False, device="cuda:0", dr=dr)
            m = gen_rollout(ExpertPolicy(), env, lay)
            r = {k: m[k] for k in ("success", "reached_near", "fell_or_tipped", "table_collision", "timeout", "n")}
            res[f"{f}_{mode}"] = r
            print(f"friction {f:.2f} mode {mode:6s} success {r['success']}/{r['n']} fell {r['fell_or_tipped']} "
                  f"timeout {r['timeout']} ({time.time() - t0:.0f} s)", flush=True)
            del env
            torch.cuda.empty_cache()
    out = ROOT / "docs" / "results" / "hw" / "grasp_friction_check.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
