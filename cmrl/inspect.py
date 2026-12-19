"""Test one trained model in simulation and see how it moves.

    scripts/py.sh -m cmrl.inspect RUN [--episodes 512] [--dr] [--ckpt best] [--video K]
    scripts/py.sh -m cmrl.inspect --expert ...

RUN is a run name in runs/ (e.g. main_two_gated_s1) or a path to a run folder. Rolls out the deterministic policy
on the held-out test layouts (seed 2026; with the default 512 episodes exactly the layouts and goal heights of
runs/<RUN>/test_*.json, episode i = test episode i; a smaller --episodes N draws N different layouts from the same
seed; --dr: under configs/dr.yaml domain randomisation) and prints:
  * outcome: success, collisions, bottle fell / tipped, timeouts, time to success
  * motion quality (cmrl.motion_quality): every raw measure, its 0-100 sub-score, the three category scores and the
    composite (expert = 100)
  * zone / gate timeline: share of time per zone, when the robot enters gray and near, grasps and succeeds, and a
    one-line timeline of the first episodes
  * --video K: K captioned mp4s (zone, d, m_base, m_arm, held, outcome) in docs/media/inspect/
  To watch a model live in the MuJoCo viewer, use cmrl.play.
Nothing in runs/ is written; the full test-split numbers are in runs/<RUN>/test_*.json and mq_*.json.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .motion_quality import CATS, D_FAR, D_NEAR, UNITS, evaluate_mq, load_ref, scores
from .scene import ROOT


def zone_of(d):
    return np.where(d >= D_FAR, "far", np.where(d <= D_NEAR, "near", "gray"))


def timeline(tr, i, fs, n_steps=None):
    """Compact per-episode timeline: zone segments, grasp and outcome times."""
    L = int(tr["alive"][:, i].sum())
    z = zone_of(tr["reach"][:L, i])
    segs, s0 = [], 0
    for t in range(1, L + 1):
        if t == L or z[t] != z[s0]:
            segs.append(f"{z[s0]} {s0 / fs:.1f}-{t / fs:.1f}s")
            s0 = t
    held = tr["held"][:L, i].astype(bool)
    out = "SUCCESS" if tr["success"][L - 1, i] else ("FAIL" if tr["terminated"][L - 1, i] else "TIMEOUT")
    g = f"grasp {np.argmax(held) / fs:.1f}s" if held.any() else "no grasp"
    return " | ".join(segs) + f" ; {g} ; {out} at {L / fs:.1f}s"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--episodes", type=int, default=512,
                    help="512 = the exact test split; a smaller N draws N other layouts from the same seed")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--video", type=int, default=0, metavar="K")
    ap.add_argument("--timelines", type=int, default=5, help="episodes to print a timeline for")
    ap.add_argument("--out", default=str(ROOT / "docs" / "media" / "inspect"))
    a = ap.parse_args()
    if not a.expert and not a.run:
        ap.error("give a RUN or --expert")
    target = "EXPERT" if a.expert else a.run
    name = "expert" if a.expert else Path(a.run).name
    want_q = a.video > 0
    t0 = time.time()
    r = evaluate_mq(target, a.episodes, a.seed, a.ckpt, a.dr, keep_qpos=want_q)
    tr, fs = r["_trajectory"], 1.0 / r["_dt"]
    n = r["n"]
    print(f"\n=== {name}  ({n} test layouts, seed {a.seed}, {'DR' if a.dr else 'nominal'}, ckpt {a.ckpt}, "
          f"{time.time() - t0:.0f} s)")
    tts = r["time_to_success_s"]
    print(f"outcome     success {r['success']}/{n} = {r['success_rate']:.3f}  collisions {r['collision']}  "
          f"fell/tipped {r['fell_or_tipped']}  timeouts {r['timeout']}  median time to success "
          f"{'–' if tts is None else f'{tts:.1f} s'}")
    # ---- motion quality
    ref = load_ref()
    sc = scores(r["mq"], ref)
    print(f"\nmotion quality  composite {sc['composite']:.0f}/100   "
          + "   ".join(f"{c} {sc['category'][c]:.0f}" for c in CATS)
          + "   (privileged expert = 100; weights 0.35 / 0.35 / 0.30)")
    print(f"  {'measure':<16} {'value':>10} {'unit':<7} {'expert':>9} {'poor':>9} {'score':>6}")
    for c, ks in CATS.items():
        print(f"  [{c}]")
        for k in ks:
            v = r["mq"].get(k, {}).get("mean", float("nan"))
            e, p = ref.get(k, (float("nan"), float("nan")))
            print(f"  {k:<16} {v:>10.4g} {UNITS[k]:<7} {e:>9.4g} {p:>9.4g} {sc['sub'][k]:>6.0f}")
    # ---- zones / gates
    zf = r["zone_frac"]
    print(f"\nzones       time share far {zf['far']:.2f}  gray {zf['gray']:.2f}  near {zf['near']:.2f}   "
          f"(command-based) arm active while far {r['arm_active_in_far_frac']:.3f}  base active while near "
          f"{r['base_active_in_near_frac']:.3f}  both active {r['both_active_frac']:.3f}")
    ent = {"gray": [], "near": [], "grasp": []}
    for i in range(n):
        L = int(tr["alive"][:, i].sum())
        d = tr["reach"][:L, i]
        if (d < D_FAR).any():
            ent["gray"].append(np.argmax(d < D_FAR) / fs)
        if (d <= D_NEAR).any():
            ent["near"].append(np.argmax(d <= D_NEAR) / fs)
        h = tr["held"][:L, i].astype(bool)
        if h.any():
            ent["grasp"].append(np.argmax(h) / fs)
    print("            median first entry: " + "  ".join(
        f"{k} {np.median(v):.1f} s ({len(v)}/{n})" if v else f"{k} – (0/{n})" for k, v in ent.items()))
    if r["_agent"] is not None:
        print(f"            gate: {r['_agent'].actor.gate.describe()}")
    print("\ntimelines (first episodes):")
    for i in range(min(a.timelines, n)):
        print(f"  ep{i}: {timeline(tr, i, fs)}")
    # ---- video
    if want_q:
        eps = set(range(min(a.video, n)))
        caps = captions(r, name, fs, eps)
    if a.video > 0:
        from .render import render_traj
        outd = Path(a.out)
        outd.mkdir(parents=True, exist_ok=True)
        for i in range(min(a.video, n)):
            T = min(int(tr["alive"][:, i].sum()) + 15, len(tr["qpos"]))
            p = outd / f"{name}{'_dr' if a.dr else ''}_ep{i}.mp4"
            render_traj(tr["qpos"][:T, i], tr["goal3"][:T, i], str(p), captions=[c[i] for c in caps[:T]])
            print(f"video: {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")


def captions(r, name, fs, eps):
    tr = r["_trajectory"]
    agent = r["_agent"]
    d = torch.tensor(tr["reach"])
    if agent is not None:
        with torch.no_grad():
            mb, ma = (x.squeeze(-1).cpu().numpy() for x in agent.actor.gate(d.to(agent.dev)))
    else:
        mb = ma = np.full(d.shape, np.nan)
    T, n = d.shape
    out = []
    for t in range(T):
        row = {}
        for i in eps:
            st = "SUCCESS" if tr["success"][t, i] else ("FAIL" if tr["terminated"][t, i] else "")
            row[i] = (f"{name} t={t / fs:4.1f}s zone={zone_of(tr['reach'][t, i])} d={tr['reach'][t, i]:.3f} "
                      f"m_base={mb[t, i]:.2f} m_arm={ma[t, i]:.2f} held={int(tr['held'][t, i])} {st}")
        out.append(row)
    return out


if __name__ == "__main__":
    main()
