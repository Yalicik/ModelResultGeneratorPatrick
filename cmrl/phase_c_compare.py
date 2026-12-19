"""Phase C comparison in simulation: conventional controller vs learned student vs student + safety layer, on the
same test layouts, with stage measures (hardware plan; the paired real-robot runs come after Phase B).

    scripts/py.sh -m cmrl.phase_c_compare [--rows est_expert,gen_gmap_gated_s1,gen_gmap_gated_s1+sup,expert]
                                          [--families train,ho_dense,ho_narrow,ho_far] [--episodes 256]
                                          [--seed 2026] [--cam nominal|dr] [--out FILE]

Rows: est_expert = cmrl.est_expert (the hand-written expert on the student's own estimates); res:RUN = that
controller + learned bounded corrections (cmrl.residual); RUN = a camera student
(cmrl.gen_evaluate); RUN+sup = with cmrl.supervisor; expert = the privileged expert (true state; reference only).
Stage measures per episode (true state, while the episode runs): reached the near zone; dock error at the first
near-zone entry (base position / heading vs the expert's dock pose from the true table normal); base speed then;
any robot-table contact tick (the success metric's arm_strike needs 5); grasp retries (commanded closure >= 0.7 in
the near zone, re-opened <= 0.3, closed again); longest sustained hold (held + lifted + upright, s; success needs
2 s); minimum chassis clearance to obstacles / walls; safe aborts (supervisor rows).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .env import wrap
from .gen import load_gen
from .gen_evaluate import ExpertPolicy, gen_rollout, make_policy_env, family_layouts
from .genenv import GenEnv
from .scene import ROOT
from .supervised_eval import ClearanceRecorder, SupervisedPolicy


class StageRecorder:
    def __init__(self, env):
        n, dev = env.n, env.dev
        self.env = env
        self.near_seen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.dock_pos = torch.full((n,), float("nan"), device=dev)
        self.dock_yaw = torch.full((n,), float("nan"), device=dev)
        self.near_speed = torch.full((n,), float("nan"), device=dev)
        self.touch = torch.zeros(n, dtype=torch.bool, device=dev)
        self.closed = torch.zeros(n, dtype=torch.bool, device=dev)
        self.reopened = torch.zeros(n, dtype=torch.bool, device=dev)
        self.retries = torch.zeros(n, dtype=torch.long, device=dev)
        self.hold_max = torch.zeros(n, device=dev)

    def __call__(self, obs, _, a, out, alive):
        env = self.env
        info = out.info
        base = info["base_next"]
        rd = info["reach_dist"]
        newly = (rd <= 0.006) & ~self.near_seen & alive
        if newly.any():
            ep = torch.linalg.norm(base[:, :2] - env.dock_w, dim=-1)
            ey = wrap(base[:, 2] - env.psi_w).abs()
            self.dock_pos = torch.where(newly, ep, self.dock_pos)
            self.dock_yaw = torch.where(newly, ey, self.dock_yaw)
            self.near_speed = torch.where(newly, env.cmd[:, 0].abs(), self.near_speed)
            self.near_seen |= newly
        self.touch |= info.get("arm_touch", info["arm_strike"]) & alive
        near = rd <= 0.006
        cl = env.closure
        nc = (cl >= 0.7) & near & ~info["held"] & ~self.closed & alive
        self.retries += (nc & self.reopened).long()
        self.reopened &= ~nc
        self.closed |= nc
        reop = self.closed & (cl <= 0.3)
        self.reopened |= reop
        self.closed &= ~reop
        self.hold_max = torch.where(alive, torch.maximum(self.hold_max, env.hold_count.float() * env.dt), self.hold_max)

    def summary(self):
        q = lambda x: float(torch.nanmedian(x)) if (~torch.isnan(x)).any() else None
        p90 = lambda x: float(torch.quantile(x[~torch.isnan(x)], 0.9)) if (~torch.isnan(x)).any() else None
        return {"dock_pos_err_m_median": q(self.dock_pos), "dock_pos_err_m_p90": p90(self.dock_pos),
                "dock_yaw_err_deg_median": None if q(self.dock_yaw) is None else math.degrees(q(self.dock_yaw)),
                "dock_yaw_err_deg_p90": None if p90(self.dock_yaw) is None else math.degrees(p90(self.dock_yaw)),
                "near_entry_speed_median": q(self.near_speed),
                "any_table_contact": int(self.touch.sum()), "grasp_retries_total": int(self.retries.sum()),
                "episodes_with_retry": int((self.retries > 0).sum()),
                "hold_s_median": float(self.hold_max.median()),
                "per_episode": {"touch": self.touch.int().tolist(), "retries": self.retries.tolist(),
                                "hold_s": [round(v, 2) for v in self.hold_max.tolist()],
                                "dock_pos_err": [None if math.isnan(v) else round(v, 4) for v in self.dock_pos.tolist()]}}


def make_row(row, family, episodes, seed, cam, G, sup_cfg):
    if row.startswith("res:"):                 # conventional controller + learned corrections (cmrl.residual)
        from .residual import load_residual
        pol, _ = load_residual(ROOT / "runs" / row[4:], "best", torch.device("cuda:0"))
        lay = family_layouts(G, family, seed, episodes, "cuda:0")
        env = GenEnv(episodes, gen=G, family=family, seed=seed, auto_reset=False, device="cuda:0", cam_mode=cam,
                     perception=True)
        return pol, env, lay
    if row == "est_expert":
        from .est_expert import EstimateExpertPolicy
        lay = family_layouts(G, family, seed, episodes, "cuda:0")
        env = GenEnv(episodes, gen=G, family=family, seed=seed, auto_reset=False, device="cuda:0", cam_mode=cam,
                     perception=True)
        return EstimateExpertPolicy(), env, lay
    sup = row.endswith("+sup")
    name = row[:-4] if sup else row
    pol, env, lay = make_policy_env(name, family, episodes, seed, cam, G=G)
    if sup:
        pol = SupervisedPolicy(pol, sup_cfg)
    return pol, env, lay


def main():
    from .train import parse_set
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default="est_expert,gen_gmap_gated_s1,gen_gmap_gated_s1+sup,expert")
    ap.add_argument("--families", default="train,ho_dense,ho_narrow,ho_far")
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cam", default="nominal")
    ap.add_argument("--sup", nargs="*", default=[])
    ap.add_argument("--odom-scale-err", type=float, default=0.0, help="extra fixed odometry distance-scale error "
                    "(e.g. 0.05 = the robot believes it drove 5 %% further than it did): stale-estimate docking")
    ap.add_argument("--tag", default="", help="suffix of the output file name")
    ap.add_argument("--physics-dr", action="store_true", help="configs/dr.yaml physics randomisation plus the "
                    "friction-pair and inertia-with-mass flags (combine with --cam dr)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    G = load_gen()
    sup_cfg = parse_set(a.sup)
    res = {"seed": a.seed, "episodes": a.episodes, "cam": a.cam, "physics_dr": a.physics_dr,
           "odom_scale_err": a.odom_scale_err, "sup_cfg": sup_cfg, "results": {}}
    tag = a.cam + ("_physdr" if a.physics_dr else "") + (f"_odom{a.odom_scale_err:g}" if a.odom_scale_err else "") \
        + (f"_{a.tag}" if a.tag else "")
    out = Path(a.out) if a.out else ROOT / "docs" / "results" / "hw" / f"phase_c_compare_{tag}_s{a.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    for fam in a.families.split(","):
        res["results"][fam] = {}
        for row in a.rows.split(","):
            t0 = time.time()
            pol, env, lay = make_row(row, fam, a.episodes, a.seed, a.cam, G, sup_cfg)
            if a.odom_scale_err:      # read by the sensors at every reset (cmrl/sensors.py)
                env.sensors.extra_odom_scale = a.odom_scale_err
            if a.physics_dr:          # read by the environment at every reset (cmrl/env.py _randomize)
                import yaml
                env.dr = dict(yaml.safe_load((ROOT / "configs" / "dr.yaml").read_text())["dr"],
                              object_friction_mode="pair", object_inertia_with_mass=True)
            clr, stg = ClearanceRecorder(env), StageRecorder(env)
            m = gen_rollout(pol, env, lay, recorder=clr, mq_recorder=stg)
            keys = ("n", "success", "reached_near", "obstacle_collision", "wall_collision", "table_collision",
                    "fell_or_tipped", "timeout", "heading_err_deg_mean", "wrong_way_frac", "progress_mean",
                    "time_to_near_s_median")
            r = {k: m[k] for k in keys}
            cl = clr.min.clamp(max=5.0)
            r.update({"min_clearance_m_median": float(cl.median()), "episodes_clearance_below_5cm": int((cl < 0.05).sum())})
            r.update(stg.summary())
            r["per_episode"].update({k: m["per_episode"][k] for k in ("success", "reached_near", "obstacle", "table")})
            if row.endswith("+sup"):
                s = pol.sup
                r.update({"safe_aborts": int(s.aborted.sum()), "abort_stale": int((s.abort_reason == 1).sum()),
                          "abort_retries": int((s.abort_reason == 2).sum()),
                          "episodes_with_reacquire": int((s.reacq_ticks > 0).sum()),
                          "sup_scaled_ticks_mean": float(s.scaled.mean()), "sup_stop_ticks_mean": float(s.stops.mean())})
                r["per_episode"]["aborted"] = s.aborted.int().tolist()
                r["per_episode"]["sup_reacq_ticks"] = s.reacq_ticks.int().tolist()
                r["per_episode"]["sup_stop_ticks"] = s.stops.int().tolist()
                r["per_episode"]["sup_scaled_ticks"] = s.scaled.int().tolist()
                r["per_episode"]["sup_hold_ticks"] = s.holds.int().tolist()
            res["results"][fam][row] = r
            print(f"{fam:10s} {row:28s} succ {r['success']:3d}/{r['n']} near {r['reached_near']:3d} obst "
                  f"{r['obstacle_collision']:2d} table {r['table_collision']:2d} touch {r['any_table_contact']:2d} "
                  f"retry-eps {r['episodes_with_retry']:2d} dock {r['dock_pos_err_m_median']} "
                  + (f"aborts {r['safe_aborts']} " if 'safe_aborts' in r else "") + f"({time.time() - t0:.0f} s)",
                  flush=True)
            out.write_text(json.dumps(res, indent=1))
            del env, pol
            torch.cuda.empty_cache()
    print("wrote", out)


if __name__ == "__main__":
    main()
