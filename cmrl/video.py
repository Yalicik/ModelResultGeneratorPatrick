"""Roll out a trained run (or the expert) on GPU and render a few episodes to mp4 with zone / gate captions.

    scripts/py.sh -m cmrl.video RUN [--episodes 3] [--seed 2026] [--out docs/media]
    scripts/py.sh -m cmrl.video --expert
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .env import to_base
from .evaluate import load_agent, make_env
from .expert import Expert
from .policy import REACH_IDX
from .render import render_traj
from .scene import ROOT
from .train import fixed_layouts


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out", default=str(ROOT / "docs" / "media"))
    a = ap.parse_args()
    n = a.episodes
    env = make_env(n, a.seed, None, "cuda:0")
    obs, goal = env.reset(layout=fixed_layouts(env, a.seed))
    if a.expert:
        ex, name, gate = Expert(env), "expert", None
    else:
        run = Path(a.run) if Path(a.run).is_dir() else ROOT / "runs" / a.run
        agent, cfg = load_agent(run, a.ckpt, env.dev)
        name, gate = run.name, agent.actor.gate
    Q, G, caps = [], [], []
    done_t = [None] * n
    for t in range(env.max_steps):
        act = ex.act() if a.expert else agent.act(obs, to_base(goal, env.base_pose()), explore=False)
        d = obs[:, REACH_IDX]
        if gate is not None:
            mb, ma = (x.squeeze(-1) for x in gate(d))
        else:
            mb = ma = torch.full_like(d, float("nan"))
        out = env.step(act)
        Q.append(env.d.qpos[:n].cpu().numpy().copy())
        G.append(env.goal[:n].cpu().numpy().copy())
        row = []
        for i in range(n):
            zone = "near" if d[i] <= 0.006 else ("far" if d[i] >= 0.35 else "GRAY")
            st = "SUCCESS" if out.info["success"][i] else ("FAIL" if out.terminated[i] else "")
            row.append(f"{name} t={t * env.dt:4.1f}s zone={zone} d={float(d[i]):.3f} m_base={float(mb[i]):.2f} "
                       f"m_arm={float(ma[i]):.2f} held={int(out.info['held'][i])} {st}")
            if done_t[i] is None and (out.info["success"][i] or out.terminated[i]):
                done_t[i] = t + 15           # keep 1.5 s after the outcome
        caps.append(row)
        obs, goal = out.obs, out.goal
        if all(x is not None and t >= x for x in done_t):
            break
    Q, G = np.array(Q), np.array(G)
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        T = done_t[i] or len(Q)
        p = outd / f"{name}_ep{i}.mp4"
        render_traj(Q[:T, i], G[:T, i], str(p), captions=[c[i] for c in caps[:T]] if caps else None)
        print(p)


if __name__ == "__main__":
    main()
