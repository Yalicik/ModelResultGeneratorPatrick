"""Held-out evaluation of trained runs, the expert and BC, with paired statistics.

    scripts/py.sh -m cmrl.evaluate RUN [RUN ...] [--episodes 512] [--seed 2026] [--physics-dt 0.004] [--ckpt best]
    scripts/py.sh -m cmrl.evaluate --expert [--episodes 512]
    scripts/py.sh -m cmrl.evaluate --compare RUN [RUN ...]       # table + McNemar exact tests, from saved results
    scripts/py.sh -m cmrl.evaluate RUN [RUN ...] --sweep all [--episodes 256]   # sim-to-real robustness sweeps

Splits: training layouts are random (env seed = run seed), validation = seed 777 (checkpoint selection only),
test = seed 2026 by default (never used for training or selection). Every method sees the same test layouts and
goal heights, so per-episode outcomes are paired.
Results: runs/<RUN>/test_<tag>.json (tag = seed, physics dt, checkpoint). Besides success, every test file holds
the smoothness / payload / tracking / safety metrics of cmrl.metrics ("smooth": all episodes, "smooth_success":
successful episodes only) and the policy sensitivity ("sensitivity", agents only).

Robustness sweeps (--sweep FACTOR[,FACTOR] or all): one perturbation at a time, set to fixed values on both sides
of and beyond the training range (SWEEPS), everything else nominal. Results are merged into
runs/<RUN>/sweep_s<seed>_<ckpt>.json: {factor: {"nominal": value, "points": [{value, success_rate, ci95, ...,
smoothness medians}]}}. cmrl.report plots them and reports the range over which success stays within 10 points of
nominal.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from .env import PickHoldEnv
from .metrics import Recorder, full_metrics, policy_sensitivity
from .scene import ROOT, load_task
from .train import Agent, evaluate, fixed_layouts, wilson

# factor: (values, nominal, dr / env kwargs for one value). Training DR ranges: configs/dr.yaml.
SWEEPS = {
    "latency_ticks":   ([0, 1, 2, 3], 0, lambda v: {"dr": {"latency_p": 1.0, "latency_ticks": v}} if v else {}),
    "obj_pos_noise":   ([0.0, 0.005, 0.01, 0.02], 0.0, lambda v: {"dr": {"obj_pos_noise": v}}),
    "obj_pos_bias":    ([0.0, 0.005, 0.01, 0.02, 0.03], 0.0, lambda v: {"dr": {"obj_pos_bias": v}}),
    "object_mass":     ([0.5, 0.8, 1.0, 1.2, 1.5], 1.0, lambda v: {"dr": {"object_mass": [v, v]}}),
    "object_friction": ([0.4, 0.6, 0.8, 1.0, 1.2], 1.0, lambda v: {"dr": {"object_friction": [v, v]}}),
    "arm_gain":        ([0.6, 0.8, 1.0, 1.2, 1.4], 1.0, lambda v: {"dr": {"arm_gain": [v, v]}}),
    "damping":         ([0.5, 1.0, 1.5, 2.0], 1.0, lambda v: {"dr": {"damping": [v, v]}}),
    "substep_jitter":  ([0.0, 0.1, 0.2, 0.3], 0.0, lambda v: {"dr": {"substep_jitter": v}}),
    "encoder_quant":   ([0.0, 0.00511, 0.01, 0.02], 0.0, lambda v: {"dr": {"encoder_quant": v}}),
    "servo_deadband":  ([0.0, 0.005, 0.01, 0.02], 0.0, lambda v: {"dr": {"servo_deadband": v}}),
    "base_vel_noise":  ([0.0, 0.05, 0.1, 0.2], 0.0, lambda v: {"dr": {"base_vel_noise": v}}),
    "obs_noise":       ([0.0, 0.01, 0.02, 0.05], 0.0, lambda v: {"obs_noise": v}),
}
SWEEP_KEEP = ("caps_sm_base", "caps_sm_arm", "hf_frac_arm", "sparc_tcp", "sparc_base", "rev_arm", "rev_base_w",
              "sat_arm", "zone_switches", "hold_tilt_max", "track_arm_mean", "min_clearance")


def load_agent(run: Path, ckpt: str, device):
    st = torch.load(run / f"{ckpt}.pt", map_location=device, weights_only=False)
    cfg = st["cfg"]
    from .camfwd import extra_obs_dim
    from .env import OBS_NAMES
    if cfg.get("gen"):                                # generalisation phase (cmrl.genenv)
        from .genenv import GEN_OBS_NAMES
        obs_dim = len(GEN_OBS_NAMES)
    else:
        obs_dim = len(OBS_NAMES) + extra_obs_dim(cfg.get("camfwd"))
    agent = Agent(cfg, obs_dim, device)
    agent.load(st)
    agent.actor.eval()
    return agent, cfg


def make_env(n, seed, physics_dt, device, **kw):
    task = load_task()
    if physics_dt:
        task["control"]["physics_dt"] = physics_dt
    return PickHoldEnv(n, task=task, seed=seed, device=device, auto_reset=False, **kw)


def mcnemar_exact(a, b):
    """Two-sided exact McNemar test on paired binary outcomes. Returns (n01, n10, p)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return n01, n10, min(1.0, 2 * p)


def eval_target(r, args, dev, sensitivity=True, **env_kw):
    """Evaluate one run (or "EXPERT") on the fixed test layouts. Returns (metrics, output dir)."""
    env = make_env(args.episodes, args.seed, args.physics_dt, args.device, **env_kw)
    lay = fixed_layouts(env, args.seed)
    if r == "EXPERT":
        agent, out = None, ROOT / "runs" / "expert"
        out.mkdir(parents=True, exist_ok=True)
        dn, df = 0.006, 0.35
    else:
        out = Path(r) if Path(r).is_dir() else ROOT / "runs" / r
        agent, cfg = load_agent(out, args.ckpt, dev)
        dn, df = (float(v) for v in agent.actor.gate.params()[:2])
    rec = Recorder(env, keep_inputs=sensitivity and agent is not None)
    m = evaluate(agent, env, lay, policy="expert" if agent is None else "agent", recorder=rec)
    m.update(full_metrics(rec.finish(), env, dn, df, m["per_episode_success"]))
    if agent is not None:
        m["arch"] = cfg["arch"]
        m["seed"] = cfg["seed"]
        m["gate"] = agent.actor.gate.describe()
        if sensitivity:
            m["sensitivity"] = policy_sensitivity(agent, *rec.inputs())
    del rec, env
    torch.cuda.empty_cache()
    return m, out


def run_eval(args):
    dev = torch.device(args.device)
    tag = f"s{args.seed}_dt{args.physics_dt or 'default'}_{args.ckpt}"
    if args.obs_noise:
        tag += f"_noise{args.obs_noise}"
    if args.dr:
        tag += "_dr"
    targets = ["EXPERT"] if args.expert else args.runs
    dr = yaml.safe_load((ROOT / "configs" / "dr.yaml").read_text())["dr"] if args.dr else None
    for r in targets:
        m, out = eval_target(r, args, dev, obs_noise=args.obs_noise, dr=dr)
        m["tag"] = tag
        (out / f"test_{tag}.json").write_text(json.dumps(m))
        sm = m["smooth_success"]
        med = lambda k: sm.get(k, {}).get("median", float("nan"))
        print(f"{out.name}: {m['success']}/{m['n']} = {m['success_rate']:.3f} CI {np.round(m['ci95'], 3).tolist()} "
              f"coll {m['collision']} fell {m['fell_or_tipped']} timeout {m['timeout']} t {m['time_to_success_s']} "
              f"both {m['both_active_frac']:.3f} base@near {m['base_active_in_near_frac']:.3f} arm@far {m['arm_active_in_far_frac']:.3f} | "
              f"Sm base {med('caps_sm_base'):.4f} arm {med('caps_sm_arm'):.4f} SPARC tcp {med('sparc_tcp'):.2f} "
              f"rev arm {med('rev_arm'):.2f}/s zones {med('zone_switches'):.0f} tilt {med('hold_tilt_max'):.1f} deg"
              + (f" | Lip {m['sensitivity']['lip_eps0.01']['mean']:.2f}" if "sensitivity" in m else ""))


def run_sweep(args):
    dev = torch.device(args.device)
    factors = list(SWEEPS) if args.sweep == "all" else args.sweep.split(",")
    for f in factors:
        if f not in SWEEPS:
            raise SystemExit(f"unknown sweep factor {f}; choose from {', '.join(SWEEPS)} or all")
    targets = ["EXPERT"] if args.expert else args.runs
    for r in targets:
        for f in factors:
            values, nominal, kw = SWEEPS[f]
            pts = []
            for v in values:
                m, out = eval_target(r, args, dev, sensitivity=False, **kw(v))
                sm = m["smooth_success"]
                pts.append({"value": v, "n": m["n"], "success": m["success"], "success_rate": m["success_rate"],
                            "ci95": m["ci95"], "collision": m["collision"], "fell_or_tipped": m["fell_or_tipped"],
                            "timeout": m["timeout"], "time_to_success_s": m["time_to_success_s"],
                            **{k: sm[k]["median"] for k in SWEEP_KEEP if k in sm}})
                print(f"{out.name} {f}={v}: {m['success']}/{m['n']} = {m['success_rate']:.3f}", flush=True)
            path = out / f"sweep_s{args.seed}_{args.ckpt}.json"
            allres = json.loads(path.read_text()) if path.exists() else {}
            allres[f] = {"nominal": nominal, "episodes": args.episodes, "points": pts}
            path.write_text(json.dumps(allres, indent=1))


def compare(args):
    rows = []
    for r in args.runs:
        p = Path(r) if Path(r).is_dir() else ROOT / "runs" / r
        f = p / f"test_{args.tag}.json"
        if not f.exists():
            print(f"missing {f}")
            continue
        m = json.loads(f.read_text())
        rows.append((p.name, m))
    if not rows:
        return
    base_name, base = rows[0]
    print(f"| run | arch | success | 95% CI | collisions | fell | timeout | t_succ (s) | both-active | McNemar vs {base_name} |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, m in rows:
        n01, n10, p = mcnemar_exact(base["per_episode_success"], m["per_episode_success"])
        ci = m["ci95"]
        print(f"| {name} | {m.get('arch', '-')} | {m['success']}/{m['n']} ({m['success_rate']:.3f}) | {ci[0]:.3f}-{ci[1]:.3f} | "
              f"{m['collision']} | {m['fell_or_tipped']} | {m['timeout']} | {m['time_to_success_s'] or '-'} | "
              f"{m['both_active_frac']:.3f} | {n01}/{n10}, p={p:.3g} |")
    if not any("smooth_success" in m for _, m in rows):
        return
    print()
    print("Smoothness, payload, tracking and safety (median over successful episodes; Lipschitz: mean over visited states)")
    print()
    cols = [("caps_sm_base", "Sm base", 4), ("caps_sm_arm", "Sm arm", 4), ("hf_frac_arm", "HF arm", 3),
            ("sat_arm", "sat arm", 3), ("sparc_tcp", "SPARC tcp", 2), ("sparc_base", "SPARC base", 2),
            ("rev_arm", "rev arm /s", 2), ("rev_base_w", "rev w /s", 2), ("zone_switches", "zone sw", 0),
            ("hold_tilt_max", "tilt max (deg)", 1), ("track_arm_mean", "track arm (rad)", 3),
            ("min_clearance", "min clear (m)", 3)]
    print("| run | " + " | ".join(c[1] for c in cols) + " | Lipschitz |")
    print("|---|" + "---|" * (len(cols) + 1))
    for name, m in rows:
        sm = m.get("smooth_success", {})
        cells = [f"{sm[k]['median']:.{dp}f}" if k in sm else "-" for k, _, dp in cols]
        lip = m.get("sensitivity", {}).get("lip_eps0.01", {}).get("mean")
        lip_s = f"{lip:.2f}" if lip is not None else "-"
        print(f"| {name} | " + " | ".join(cells) + f" | {lip_s} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--physics-dt", type=float, default=None)
    ap.add_argument("--obs-noise", type=float, default=0.0)
    ap.add_argument("--dr", action="store_true", help="evaluate under configs/dr.yaml domain randomisation")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--sweep", default=None, help="robustness sweep: FACTOR[,FACTOR] or all (see SWEEPS)")
    ap.add_argument("--tag", default="s2026_dtdefault_best")
    args = ap.parse_args()
    if args.compare:
        compare(args)
    elif args.sweep:
        run_sweep(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()
