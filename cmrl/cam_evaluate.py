"""Held-out evaluation of camera-phase policies (same protocol as cmrl.evaluate: test seed 2026, 512 episodes,
paired outcomes, Wilson CIs, exact McNemar), with visible start layouts (cmrl.camenv).

    scripts/py.sh -m cmrl.cam_evaluate POLICY [POLICY ...] [--episodes 512] [--seed 2026] [--cam nominal|dr]
                                       [--physics-dr] [--ckpt best] [--sweep FACTOR|all]
    scripts/py.sh -m cmrl.cam_evaluate --compare POLICY [POLICY ...] [--tag s2026_cam-nominal_best]

POLICY:
  teacher          the state study's policy (runs/main_two_gated_s1) on the PRIVILEGED state (upper reference)
  modular          the same network, unchanged, on the camera estimates (cmrl.camenv est_obs): modular zero-shot
  RUN              a camera student in runs/RUN (cmrl.student)
Results: runs/cam_eval/<POLICY>/camtest_<tag>.json (teacher, modular) or runs/<RUN>/camtest_<tag>.json, with the
outcome, zone discipline measured with the gate input the policy used (d_hat) and with the true distance, estimation
errors, and the motion-quality measures (cmrl.motion_quality, same definitions and references).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .camenv import CamPickHoldEnv
from .env import to_base
from .evaluate import load_agent, mcnemar_exact
from .motion_quality import MQRecorder, episode_mq, scores, summarize
from .policy import REACH_IDX
from .scene import ROOT, load_task
from .train import wilson

TEACHER_RUN = "main_two_gated_s1"
D_NEAR, D_FAR = 0.006, 0.35

# camera-phase robustness sweeps: factor -> (values, nominal, env kwargs for one value)
SWEEPS = {
    "sigma_disp":      ([0.1, 0.2, 0.4, 0.8], 0.2, lambda v: {"cam_overrides": {"sigma_disp": v}}),
    "depth_scale_err": ([0.0, 0.01, 0.02, 0.04], 0.0, lambda v: {"cam_overrides": {"depth_scale_err": v}}),
    "extr_rot_deg":    ([0.0, 0.5, 1.0, 2.0], 0.0, lambda v: {"cam_overrides": {"extr_rot_deg": v}}),
    "extr_pos":        ([0.0, 0.005, 0.01, 0.02], 0.0, lambda v: {"cam_overrides": {"extr_pos": v}}),
    "cam_latency":     ([0, 1], 0, lambda v: {"cam_overrides": {"cam_latency_p": float(v > 0)}}),
    "cmd_latency":     ([0, 1, 2], 0, lambda v: {"dr": {"latency_p": 1.0, "latency_ticks": v}} if v else {}),
    "mask_miss_p":     ([0.0, 0.05, 0.2, 0.5], 0.05, lambda v: {"cam_overrides": {"mask_miss_p": v}}),
    "bottle_hole_p":   ([0.0, 0.1, 0.4, 0.7], 0.1, lambda v: {"cam_overrides": {"bottle_hole_p": v}}),
    "odom_scale":      ([0.0, 0.02, 0.05, 0.1], 0.02, lambda v: {"odom_scale": v}),
}


# ---------------------------------------------------------------------------------------------- policies
class TeacherPolicy:
    name, uses = "teacher", "privileged"

    def __init__(self, agent):
        self.agent, self.gate = agent, agent.actor.gate

    def act(self, env, obs, goal):
        return self.agent.act(obs, to_base(goal, env.base_pose()), explore=False), obs[:, REACH_IDX]


class ModularPolicy:
    name, uses = "modular", "camera"

    def __init__(self, agent):
        self.agent, self.gate = agent, agent.actor.gate

    def act(self, env, obs, goal):
        c = env.cam
        return self.agent.act(c["est_obs"], c["est_goal"], explore=False), c["d_hat"]


class ExpertFwdPolicy:
    """The camera-first privileged expert (cmrl.expert_fwd) in the camera environment (reference row)."""
    name, uses, gate = "expert_fwd", "privileged", None

    def __init__(self):
        self.ex = None

    def act(self, env, obs, goal):
        from .expert_fwd import CamFwdExpert
        if self.ex is None or self.ex.env is not env:
            self.ex = CamFwdExpert(env)
        return self.ex.act(), obs[:, REACH_IDX]


class StudentPolicy:
    uses = "camera"

    def __init__(self, student, name="student"):
        self.student, self.name = student, name
        self.gate = student.actor.gate if student.actor.gated else None

    def act(self, env, obs, goal):
        c = env.cam
        return self.student.act(c), c["d_hat"]


def run_dir(name: str) -> Path:
    return Path(name) if Path(name).is_dir() else ROOT / "runs" / name


def is_td3_run(name: str) -> bool:
    """A privileged TD3 run (state study or camera-forward teacher), not a camera student."""
    import yaml
    p = run_dir(name) / "config.yaml"
    return name not in ("teacher", "modular", "expert_fwd") and p.exists() and "teacher_ckpt" not in yaml.safe_load(p.read_text())


def policy_camfwd(name: str):
    """The camera-forward settings a policy was trained with (None: phase 1 / camera v1)."""
    import yaml
    if name in ("teacher", "modular"):
        return None
    if name == "expert_fwd":
        from .camfwd import load_camfwd
        return load_camfwd()
    cfg = yaml.safe_load((run_dir(name) / "config.yaml").read_text())
    if "teacher_ckpt" in cfg:                    # camera student: the teacher's scene + the student's overrides
        from .camfwd import merge_overrides
        tcfg = yaml.safe_load((ROOT / "runs" / cfg["teacher"] / "config.yaml").read_text())
        return merge_overrides(tcfg.get("camfwd"), cfg.get("camfwd_overrides"))
    return cfg.get("camfwd")


def obstacles_only_camfwd():
    """Camera-forward scene (obstacles, start area, visible starts) for a policy trained without it: its own drive
    behaviour and stow pose (no bumper-first limit, arm straight back)."""
    from .camfwd import load_camfwd
    cf = load_camfwd()
    cf["drive"]["enabled"] = False
    cf["stow"]["enabled"] = False
    return cf


def make_policy(name: str, ckpt: str, dev):
    if name == "expert_fwd":
        return ExpertFwdPolicy()
    if name in ("teacher", "modular"):
        agent, _ = load_agent(ROOT / "runs" / TEACHER_RUN, "best", dev)
        return TeacherPolicy(agent) if name == "teacher" else ModularPolicy(agent)
    if is_td3_run(name):
        agent, _ = load_agent(run_dir(name), ckpt, dev)
        p = TeacherPolicy(agent)
        p.name = run_dir(name).name
        return p
    from .student import load_student
    run = Path(name) if Path(name).is_dir() else ROOT / "runs" / name
    s, _ = load_student(run, ckpt, dev)
    return StudentPolicy(s, run.name)


def out_dir(name: str) -> Path:
    if name in ("teacher", "modular", "expert_fwd"):
        return ROOT / "runs" / "cam_eval" / name
    return Path(name) if Path(name).is_dir() else ROOT / "runs" / name


# ---------------------------------------------------------------------------------------------- rollout
@torch.no_grad()
def cam_rollout(policy, env: CamPickHoldEnv, layouts, recorder=None, cam_recorder=None):
    """Deterministic episodes on fixed layouts (same goal heights for every policy). Returns metrics."""
    n = env.n
    env.g.manual_seed(12345)
    obs, goal = env.reset(layout=layouts)
    alive = torch.ones(n, dtype=torch.bool, device=env.dev)
    res = {k: torch.zeros(n, dtype=torch.bool, device=env.dev) for k in ("success", "chassis", "arm_strike", "fell", "tipped",
                                                                         "obstacle")}
    t_succ = torch.full((n,), float("nan"), device=env.dev)
    z = lambda: torch.zeros(n, device=env.dev)
    acc = {k: z() for k in ("steps", "far", "near", "far_t", "near_t", "both", "arm_far", "base_near", "arm_far_t",
                            "base_near_t", "wait", "appr", "appr_vis", "dist", "dist_cam", "dist_bump",
                            "appr_far", "appr_far_vis", "appr_gray", "appr_gray_vis")}
    # camera-forward safety measures: approach = from the start until the bottle first enters the near zone (true d);
    # bottle in view = >= perception.min_bottle_px true bottle pixels in the ZED render; camera-first = the base moved
    # along its -x axis (the ZED's direction) during the control step
    reached = torch.zeros(n, dtype=torch.bool, device=env.dev)
    min_px = env.cam_cfg["perception"]["min_bottle_px"]
    v_bump_max = z()
    err = {k: [] for k in ("track_xy_far", "track_xy_gray", "track_xy_near", "d_err_gray", "d_err_near", "table_xy",
                           "table_yaw", "meas_ok_far", "meas_ok_gray", "meas_ok_near", "meas_ok_held")}
    det = {"tp": 0, "pos": 0, "fp": 0, "neg": 0}
    for t in range(env.max_steps):
        a, d_gate = policy.act(env, obs, goal)
        d_true = obs[:, REACH_IDX]
        al = alive.float()
        bmov = a[:, :2].abs().max(-1).values > 0.02
        amov = a[:, 2:].abs().max(-1).values > 0.02
        far, near = d_gate >= D_FAR, d_gate <= D_NEAR
        far_t, near_t = d_true >= D_FAR, d_true <= D_NEAR
        acc["steps"] += al
        acc["far"] += far * al
        acc["near"] += near * al
        acc["far_t"] += far_t * al
        acc["near_t"] += near_t * al
        acc["both"] += (bmov & amov) * al
        acc["arm_far"] += (amov & far) * al
        acc["base_near"] += (bmov & near) * al
        acc["arm_far_t"] += (amov & far_t) * al
        acc["base_near_t"] += (bmov & near_t) * al
        acc["wait"] += (~env.tracker.has).float() * al
        e = env.est_errors()
        held_t = env.touches().all(-1)
        gray_t = ~far_t & ~near_t & alive & ~held_t
        nr = near_t & alive & ~held_t
        fr_ = far_t & alive & ~held_t
        for zn, sel in (("far", fr_), ("gray", gray_t), ("near", nr)):
            if sel.any():
                err[f"track_xy_{zn}"].append(e["bottle_xy"][sel])
                err[f"meas_ok_{zn}"].append(env.cam["bottle_meas"]["ok"][sel].float())
                if zn != "far":
                    err[f"d_err_{zn}"].append(e["d"][sel])
        hs = held_t & alive
        if hs.any():
            err["meas_ok_held"].append(env.cam["bottle_meas"]["ok"][hs].float())
        err["table_xy"].append(e["table_xy"][alive])
        err["table_yaw"].append(e["table_yaw_mod90"][alive])
        hh = env.cam["held_hat"]
        det["tp"] += int((hh & held_t & alive).sum())
        det["pos"] += int((held_t & alive).sum())
        det["fp"] += int((hh & ~held_t & alive).sum())
        det["neg"] += int((~held_t & alive).sum())
        reached |= near_t
        appr = alive & ~reached & ~held_t
        vis = env.cam["frame"]["bottle_true"].sum((1, 2)) >= min_px
        acc["appr"] += appr.float()
        acc["appr_vis"] += (appr & vis).float()
        acc["appr_far"] += (appr & far_t).float()
        acc["appr_far_vis"] += (appr & far_t & vis).float()
        acc["appr_gray"] += (appr & ~far_t).float()
        acc["appr_gray_vis"] += (appr & ~far_t & vis).float()
        if cam_recorder is not None:
            cam_recorder(env, a, d_gate, alive)
        b0 = env.base_pose()
        out = env.step(a)
        b1 = out.info["base_next"]
        dp = b1[:, :2] - b0[:, :2]
        ds = torch.linalg.norm(dp, dim=-1) * al
        fwd = dp[:, 0] * torch.cos(b0[:, 2]) + dp[:, 1] * torch.sin(b0[:, 2])
        acc["dist"] += ds
        acc["dist_cam"] += ds * (fwd < 0)
        acc["dist_bump"] += ds * (fwd > 0)
        v_bump_max = torch.maximum(v_bump_max, fwd.clamp(min=0) / env.dt * al)
        if recorder is not None:
            recorder(obs, None, a, out, alive.clone())
        newly = out.info["success"] & alive
        t_succ = torch.where(newly, (t + 1) * env.dt * torch.ones_like(t_succ), t_succ)
        res["success"] |= newly
        for k in ("chassis", "arm_strike", "fell", "tipped", "obstacle"):
            if k in out.info:
                res[k] |= out.info[k] & alive & ~out.info["success"]
        alive &= ~(out.terminated | out.truncated | out.info["success"])
        obs, goal = out.obs, out.goal
        if not alive.any():
            break
    k = int(res["success"].sum())
    tot = lambda a_: float(acc[a_].sum())
    frac = lambda a_, b_: float((acc[a_] / acc[b_].clamp(min=1)).mean())
    q = lambda v, p: float(torch.quantile(torch.cat(v), p)) if v else float("nan")
    m = {"n": n, "success": k, "success_rate": k / n, "ci95": wilson(k, n),
         "collision": int((res["chassis"] | res["arm_strike"]).sum()),
         "fell_or_tipped": int((res["fell"] | res["tipped"]).sum()),
         "timeout": n - k - int((res["chassis"] | res["arm_strike"] | res["fell"] | res["tipped"] | res["obstacle"]).sum()),
         "obstacle_collision": int(res["obstacle"].sum()),
         "safety": {"bottle_in_view_approach": tot("appr_vis") / max(tot("appr"), 1.0),
                    "bottle_in_view_approach_ep_mean": float((acc["appr_vis"] / acc["appr"].clamp(min=1))[acc["appr"] > 0].mean()),
                    "bottle_in_view_far": tot("appr_far_vis") / max(tot("appr_far"), 1.0),
                    "bottle_in_view_gray": tot("appr_gray_vis") / max(tot("appr_gray"), 1.0),
                    "camera_first_dist_frac": tot("dist_cam") / max(tot("dist"), 1e-9),
                    "bumper_first_dist_frac": tot("dist_bump") / max(tot("dist"), 1e-9),
                    "bumper_first_dist_m_mean": float(acc["dist_bump"].mean()),
                    "bumper_first_dist_m_max": float(acc["dist_bump"].max()),
                    "bumper_first_speed_max": float(v_bump_max.max()),
                    "bumper_first_speed_p99": float(torch.quantile(v_bump_max, 0.99)),
                    "path_m_mean": float(acc["dist"].mean())},
         "per_episode_obstacle": res["obstacle"].int().tolist(),
         "per_episode_table_collision": (res["chassis"] | res["arm_strike"]).int().tolist(),
         "time_to_success_s": float(torch.nanmedian(t_succ)) if k else None,
         "both_active_frac": frac("both", "steps"),
         "arm_active_in_far_frac": frac("arm_far", "far"), "base_active_in_near_frac": frac("base_near", "near"),
         "arm_active_in_far_true": frac("arm_far_t", "far_t"), "base_active_in_near_true": frac("base_near_t", "near_t"),
         "wait_steps_mean": float(acc["wait"].mean()),
         "est": {"track_xy_far_med_mm": 1e3 * q(err["track_xy_far"], 0.5), "track_xy_far_p90_mm": 1e3 * q(err["track_xy_far"], 0.9),
                 "track_xy_gray_med_mm": 1e3 * q(err["track_xy_gray"], 0.5), "track_xy_gray_p90_mm": 1e3 * q(err["track_xy_gray"], 0.9),
                 "track_xy_near_med_mm": 1e3 * q(err["track_xy_near"], 0.5), "track_xy_near_p90_mm": 1e3 * q(err["track_xy_near"], 0.9),
                 "d_err_gray_p90_mm": 1e3 * q(err["d_err_gray"], 0.9), "d_err_near_p90_mm": 1e3 * q(err["d_err_near"], 0.9),
                 "table_xy_med_cm": 100 * q(err["table_xy"], 0.5), "table_xy_p90_cm": 100 * q(err["table_xy"], 0.9),
                 "table_yaw_p90_deg": math.degrees(q(err["table_yaw"], 0.9)),
                 **{f"bottle_measured_{z}": (float(torch.cat(err[f"meas_ok_{z}"]).mean()) if err[f"meas_ok_{z}"] else None)
                    for z in ("far", "gray", "near", "held")},
                 "grasp_det_hit": det["tp"] / max(det["pos"], 1), "grasp_det_false": det["fp"] / max(det["neg"], 1)},
         "per_episode_success": res["success"].int().tolist()}
    return m


def make_cam_env(n, seed, cam="nominal", physics_dr=False, rgb=False, physics_dt=None, sweep_kw=None, device="cuda:0",
                 camfwd=None):
    import yaml
    task = load_task()
    if physics_dt:
        task["control"]["physics_dt"] = physics_dt
    kw = dict(sweep_kw or {})
    dr = yaml.safe_load((ROOT / "configs" / "dr.yaml").read_text())["dr"] if physics_dr else None
    if "dr" in kw:
        dr = {**(dr or {}), **kw.pop("dr")}
    odom = kw.pop("odom_scale", None)
    env = CamPickHoldEnv(n, task=task, cam_mode=cam, seed=seed, auto_reset=False, rgb=rgb, dr=dr, device=device,
                         cam_overrides=kw.pop("cam_overrides", None), camfwd=camfwd)
    if odom is not None:
        env.sensors.c = {**env.sensors.c, "odom_scale_err": odom}
    return env


def evaluate_one(name, episodes=512, seed=2026, cam="nominal", physics_dr=False, ckpt="best", mq=True,
                 sweep_kw=None, keep_qpos=False, obstacles=None, fwd_variant="own"):
    """obstacles: camera-forward scene with this many obstacles (None: the policy's own scene without a fixed count).
    fwd_variant "obstacles_only": run a policy trained without the camera-forward settings in that scene."""
    dev = torch.device("cuda:0")
    cf = obstacles_only_camfwd() if fwd_variant == "obstacles_only" else policy_camfwd(name)
    if cf is None and obstacles:
        raise SystemExit(f"{name} has no camera-forward scene; use --fwd-variant obstacles_only")
    env = make_cam_env(episodes, seed, cam, physics_dr, sweep_kw=sweep_kw, camfwd=cf)
    lay = env.visible_layouts(seed, episodes, obst_count=obstacles) if cf else env.visible_layouts(seed, episodes)
    pol = make_policy(name, ckpt, dev)
    rec = MQRecorder(env, keep_qpos=keep_qpos) if mq else None
    m = cam_rollout(pol, env, lay, recorder=rec)
    if mq:
        tr = rec.finish()
        per_ep = episode_mq(tr, 1.0 / env.dt)
        m["mq"] = summarize(per_ep)
        m["mq_scores"] = scores(m["mq"])
        m["_trajectory"] = tr
    m["tag"] = f"s{seed}_cam-{cam}{'_physdr' if physics_dr else ''}_{ckpt}" + fwd_tag(cf, obstacles, fwd_variant)
    del env
    torch.cuda.empty_cache()
    return m


def fwd_tag(cf, obstacles, fwd_variant="own"):
    if not cf:
        return ""
    return f"_fwd-o{'mix' if obstacles is None else obstacles}" + ("_obstonly" if fwd_variant == "obstacles_only" else "")


def save(name, m, tag=None):
    d = out_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"camtest_{tag or m['tag']}.json"
    p.write_text(json.dumps({k: v for k, v in m.items() if not k.startswith("_")}))
    return p


def compare(names, tag):
    rows, outs = [], {}
    for nm in names:
        p = out_dir(nm) / f"camtest_{tag}.json"
        if p.exists():
            outs[nm] = json.loads(p.read_text())
    ref = outs.get("teacher")
    print(f"| policy | success | 95 % CI | McNemar vs teacher n01/n10, p | collisions | fell/tipped | arm in far (d_hat / true) | base in near (d_hat / true) | both active | MQ composite |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for nm, m in outs.items():
        mc = ""
        if ref is not None and nm != "teacher":
            n01, n10, p = mcnemar_exact(ref["per_episode_success"], m["per_episode_success"])
            mc = f"{n01}/{n10}, p = {p:.2g}"
        sc = m.get("mq_scores", {}).get("composite")
        print(f"| {nm} | {m['success']}/{m['n']} = {m['success_rate']:.3f} | {m['ci95'][0]:.3f}-{m['ci95'][1]:.3f} | {mc} | "
              f"{m['collision']} | {m['fell_or_tipped']} | {m['arm_active_in_far_frac']:.3f} / {m['arm_active_in_far_true']:.3f} | "
              f"{m['base_active_in_near_frac']:.3f} / {m['base_active_in_near_true']:.3f} | {m['both_active_frac']:.2f} | "
              f"{'' if sc is None else f'{sc:.0f}'} |")
    return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="*")
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cam", default="nominal", choices=["nominal", "dr"])
    ap.add_argument("--physics-dr", action="store_true")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--sweep", default=None, help="factor[,factor] or all (256 episodes per point recommended)")
    ap.add_argument("--no-mq", action="store_true")
    ap.add_argument("--obstacles", type=int, default=None, help="camera-forward scene: fixed number of obstacles")
    ap.add_argument("--fwd-variant", default="own", choices=["own", "obstacles_only"],
                    help="obstacles_only: camera-forward scene for a policy trained without it (its own stow / drive)")
    a = ap.parse_args()
    if a.compare:
        compare(a.policies, a.tag or f"s{a.seed}_cam-{a.cam}{'_physdr' if a.physics_dr else ''}_{a.ckpt}")
        return
    if a.sweep:
        factors = list(SWEEPS) if a.sweep == "all" else a.sweep.split(",")
        for nm in a.policies:
            p = out_dir(nm) / f"camsweep_s{a.seed}_{a.ckpt}.json"
            allres = json.loads(p.read_text()) if p.exists() else {}
            for f in factors:
                vals, nom, kwf = SWEEPS[f]
                pts = []
                for v in vals:
                    m = evaluate_one(nm, a.episodes, a.seed, a.cam, a.physics_dr, a.ckpt, mq=False, sweep_kw=kwf(v))
                    pts.append({"value": v, "success_rate": m["success_rate"], "ci95": m["ci95"], "success": m["success"],
                                "n": m["n"], "collision": m["collision"], "fell_or_tipped": m["fell_or_tipped"],
                                "arm_active_in_far_true": m["arm_active_in_far_true"],
                                "base_active_in_near_true": m["base_active_in_near_true"], "est": m["est"]})
                    print(f"{nm} {f}={v}: {m['success']}/{m['n']}", flush=True)
                allres[f] = {"nominal": nom, "points": pts}
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(allres, indent=1))
        return
    for nm in a.policies:
        m = evaluate_one(nm, a.episodes, a.seed, a.cam, a.physics_dr, a.ckpt, mq=not a.no_mq, obstacles=a.obstacles,
                         fwd_variant=a.fwd_variant)
        p = save(nm, m)
        print(f"{nm}: {m['success']}/{m['n']} ({m['success_rate']:.3f}, CI {m['ci95'][0]:.3f}-{m['ci95'][1]:.3f}) "
              f"coll {m['collision']} obst {m['obstacle_collision']} fell {m['fell_or_tipped']} timeout {m['timeout']} | "
              f"safety {m['safety']} | arm-in-far d_hat/true "
              f"{m['arm_active_in_far_frac']:.3f}/{m['arm_active_in_far_true']:.3f} base-in-near "
              f"{m['base_active_in_near_frac']:.3f}/{m['base_active_in_near_true']:.3f} | est {m['est']} | "
              f"MQ {m.get('mq_scores', {}).get('composite')} -> {p}", flush=True)


if __name__ == "__main__":
    main()
