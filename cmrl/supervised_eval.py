"""Simulation evaluation of the explicit safety layer (cmrl/supervisor.py) on generalisation-phase policies.

    scripts/py.sh -m cmrl.supervised_eval POLICY [--families train,ho_dense,ho_narrow,ho_far] [--episodes 256]
                                         [--seed 2026] [--set key=value ...] [--out FILE]

Rows, all on the same test layouts (cmrl.gen_evaluate.family_layouts, seed 2026): the policy alone, the policy with
the existing depth stop (gen_evaluate.DepthStopPolicy) and the policy with the supervisor. Measures: gen_rollout's
navigation and outcome metrics plus, per episode, the supervisor's holds / speed reductions / stops / safe aborts and
the minimum true chassis clearance to obstacles and walls (footprint circle to rectangle, true geometry, while the
episode is running).

Parameters are chosen on --seed 777 layouts (tuning split) and then fixed; the test split is seed 2026.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .gen import load_gen, rect_dist
from .gen_evaluate import DepthStopPolicy, gen_rollout, make_policy_env
from .gensense import arm_points
from .perception import cam_to_base_tf
from .scene import ROOT
from .supervisor import Supervisor


class SupervisedPolicy:
    uses = "camera"

    def __init__(self, inner, cfg=None):
        self.inner, self.name, self.gate = inner, inner.name + "+sup", inner.gate
        self.cfg = dict(cfg or {})
        self.sup = None

    def _ctx(self, env, d_gate):
        n = env.n
        fr = env.cam["frame"]
        M, c = cam_to_base_tf(env.zed.R, env.zed.t, n)          # nominal mount: what the robot knows
        Zf = fr["depth"].reshape(n, -1)
        P = torch.nan_to_num(Zf)[..., None] * torch.einsum("kj,nij->nki", env.rays, M) + c[:, None, :]
        valid = torch.isfinite(Zf)
        q = torch.stack([env.d.qpos[:, i] for i in env.arm_q], -1)
        ap = arm_points(env.fk, q)
        tr = env.tracker
        ax = torch.einsum("j,nij->ni", env.rays.mean(0), M)[:, :2]          # optical axis (mean ray), base frame
        ax = ax / torch.linalg.norm(ax, dim=-1, keepdim=True).clamp(min=1e-6)
        ctx = {"d_hat": d_gate, "held": tr.held.clone(), "track_age": tr.age.clone(), "has": tr.has.clone(),
               "v_meas": env.cmd[:, 0].clone(), "w_meas": env.cmd[:, 1].clone(), "q": q, "odom": tr.odom.clone(),
               "bottle_b": tr.bottle_b(), "arm_pts": ap, "closure": env.closure.clone(), "cam_axis_b": ax,
               "limits": {"max_v": env.max_v, "v_back": env.v_back, "max_w": env.max_w, "accel_v": env.acc_v,
                          "accel_w": env.acc_w}}
        if hasattr(env, "ss") and hasattr(env.ss, "h_est"):
            ctx["table_h"] = torch.where(env.ss.has_h, env.ss.h_est, torch.full_like(env.ss.h_est, 0.75))
        return P, valid, ctx

    def act(self, env, obs, goal):
        a, d_gate = self.inner.act(env, obs, goal)
        if self.sup is None or self.sup.n != env.n:
            self.sup = Supervisor(env.n, self.cfg, env.dev)
        first = env.t == 0
        if first.any():
            self.sup.reset(first)
        P, valid, ctx = self._ctx(env, d_gate)
        self.sup.add_frame(P, valid, ctx["odom"], ctx["arm_pts"])
        a, _ = self.sup.filter(a, ctx)
        return a, d_gate


class ClearanceRecorder:
    """Minimum true chassis clearance (m) to obstacles and walls while each episode runs."""

    def __init__(self, env):
        self.min = torch.full((env.n,), 1e3, device=env.dev)

    def __call__(self, env, a, d_gate, alive):
        R = env.rects
        d = rect_dist(R, env.base_pose()[:, :2])
        d = torch.where(R[..., 7] > 0.5, d, torch.full_like(d, 1e3)).min(-1).values - env.footprint
        self.min = torch.where(alive, torch.minimum(self.min, d), self.min)


def summarize(m, rec, sup=None):
    keys = ("n", "success", "reached_near", "obstacle_collision", "wall_collision", "table_collision", "fell_or_tipped",
            "timeout", "heading_err_deg_mean", "wrong_way_frac", "progress_mean", "time_to_near_s_median")
    out = {k: m[k] for k in keys}
    cl = rec.min.clamp(max=5.0)
    out["min_clearance_m_median"] = float(cl.median())
    out["min_clearance_m_p10"] = float(torch.quantile(cl, 0.10))
    out["episodes_clearance_below_5cm"] = int((cl < 0.05).sum())
    out["per_episode"] = {k: m["per_episode"][k] for k in ("success", "reached_near", "obstacle", "table", "wall")}
    out["per_episode"]["min_clearance"] = [round(v, 3) for v in cl.tolist()]
    if sup is not None:
        out["sup_safe_aborts"] = int(sup.aborted.sum())
        out["sup_abort_stale_track"] = int((sup.abort_reason == 1).sum())
        out["sup_abort_retries"] = int((sup.abort_reason == 2).sum())
        out["sup_hold_ticks_mean"] = float(sup.holds.mean())
        out["sup_scaled_ticks_mean"] = float(sup.scaled.mean())
        out["sup_stop_ticks_mean"] = float(sup.stops.mean())
        out["sup_retries_max"] = int(sup.retries.max())
        out["sup_reacquire_ticks_mean"] = float(sup.reacq_ticks.mean())
        out["episodes_with_reacquire"] = int((sup.reacq_ticks > 0).sum())
        out["per_episode"]["aborted"] = sup.aborted.int().tolist()
    return out


def run(policy, families, episodes, seed, cfg, rows=("plain", "stop", "sup")):
    G = load_gen()
    res = {}
    for fam in families:
        res[fam] = {}
        for row in rows:
            t0 = time.time()
            pol, env, lay = make_policy_env(policy, fam, episodes, seed, G=G)
            if row == "stop":
                pol = DepthStopPolicy(pol)
            elif row == "sup":
                pol = SupervisedPolicy(pol, cfg)
            rec = ClearanceRecorder(env)
            m = gen_rollout(pol, env, lay, recorder=rec)
            res[fam][row] = summarize(m, rec, pol.sup if row == "sup" else None)
            r = res[fam][row]
            print(f"{fam:10s} {row:5s} success {r['success']:3d}/{r['n']} reached {r['reached_near']:3d} "
                  f"obst {r['obstacle_collision']:2d} wall {r['wall_collision']:2d} table {r['table_collision']:2d} "
                  f"clear<5cm {r['episodes_clearance_below_5cm']:3d} "
                  + (f"aborts {r['sup_safe_aborts']} holds {r['sup_hold_ticks_mean']:.1f} scaled "
                     f"{r['sup_scaled_ticks_mean']:.1f} stops {r['sup_stop_ticks_mean']:.1f} " if row == "sup" else "")
                  + f"({time.time() - t0:.0f} s)", flush=True)
            del env, pol
            torch.cuda.empty_cache()
    return res


def main():
    from .train import parse_set
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--families", default="train,ho_dense,ho_narrow,ho_far")
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--rows", default="plain,stop,sup")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = parse_set(args.set)
    res = run(args.policy, args.families.split(","), args.episodes, args.seed, cfg, tuple(args.rows.split(",")))
    out = Path(args.out) if args.out else ROOT / "docs" / "results" / "hw" / f"supervisor_{args.policy}_s{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"policy": args.policy, "seed": args.seed, "episodes": args.episodes, "cfg": cfg,
                               "results": res}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
