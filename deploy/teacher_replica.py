"""Measured scene -> simulated replica -> the teacher's movements for the real robot (no perception).

    scripts/py.sh deploy/teacher_replica.py SCENE.yaml [--export exports/gen_teacher_s1] [--out runs/real/<name>]
        [--worlds 32] [--sig-bottle 0.01] [--sig-start 0.015] [--sig-yaw 1.5] [--gain-err 0.03]
        [--elbow-limit 1.5708] [--no-video] [--force]

What it does:
  1. builds the scene of SCENE.yaml (deploy/teacher_scene.py) and checks it against the trained ranges;
  2. writes scene_plan.json (the measured scene in the start's odometry frame) for the robot-side runtime;
  3. runs, on world 0 = the scene as measured and worlds 1.. = the same scene with the measurement errors
     (--sig-*: bottle / start position std in m, start heading std in deg) and a base speed gain error per world
     (uniform +- --gain-err: the robot moves that much more or less than commanded):
       teacher_sim  the teacher in simulation with its training inputs (true state; reference, upper bound)
       closed       the robot runtime (cmrl_teacher_runtime.py: measured scene + odometry + encoders + finger loads)
                    through Patrick's command path (HardwareMap, 50 Hz interpolation, SafetyShield)
       open         playback of world 0's closed-loop commands (the command file) through the same path
  4. writes commands.csv (world 0, closed loop: one row per 10 Hz tick in HARDWARE units = what the robot is sent,
     plus the expected odometry pose, joints, zone and grasp state), report.json and replica.mp4.

Patrick's joint limits come from ../patrick_robot/config (robot.yaml + calibration.yaml). The trained stow elbow
(1.53 rad) is outside the default elbow limit (1.40 rad): the start is then clamped, as on the robot. After checking
the clearance on the robot (docs/HARDWARE_PROTOCOL.md 1d), pass --elbow-limit 1.5708 (and set it in calibration.yaml).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))
PATRICK = ROOT.parent / "patrick_robot"
sys.path.insert(0, str(PATRICK))

from patrick_adapter import ARM, FINGERS, HardwareMap  # noqa: E402
from teacher_scene import check_scene, load_scene, perturbed_layouts, scene_layout, scene_plan  # noqa: E402

KEYS = ("success", "obstacle", "chassis", "arm_strike", "fell", "tipped")
JOINTS = (*ARM, *FINGERS)


def patrick_cfg(elbow_limit):
    from patrick_robot.config import load_config
    cfg = load_config()
    if elbow_limit:
        cfg = copy.deepcopy(cfg)
        cfg["servos"]["elbow_pitch"]["limits_rad"] = [-elbow_limit, elbow_limit]
    return cfg


class Replica:
    def __init__(self, a):
        from cmrl.genenv import GenEnv
        self.a = a
        self.export = Path(a.export)
        self.spec = json.loads((self.export / "policy.json").read_text())
        self.G = self.spec["gen"]
        self.sc = load_scene(a.scene)
        self.n = a.worlds
        self.dev = torch.device("cuda:0")
        self.env = GenEnv(self.n, gen=self.G, perception=False, seed=a.seed, auto_reset=False, route_map="depth")
        env = self.env
        lay0 = scene_layout(self.sc, env.K, env.oh, "cuda:0")
        self.lay = perturbed_layouts(lay0, self.n, a.sig_bottle, a.sig_start, a.sig_yaw, a.seed)
        g = np.random.default_rng(a.seed + 1)
        self.gain = np.ones((self.n, 2))
        self.gain[1:] = g.uniform(1 - a.gain_err, 1 + a.gain_err, (self.n - 1, 2))
        self.lift = float(self.spec["goal_lift_default"])
        self.cfg = patrick_cfg(a.elbow_limit)
        self.hm = HardwareMap(self.cfg, self.spec)
        hm = self.hm
        lo_s = hm.arm_to_sim({k: hm.limits[k][0] for k in ARM})
        hi_s = hm.arm_to_sim({k: hm.limits[k][1] for k in ARM})
        self.q_stow_trained = env.q_stow.clone()
        for j in range(3):
            lo, hi = sorted((lo_s[j], hi_s[j]))
            env.q_stow[j] = float(min(max(float(env.q_stow[j]), lo), hi))
        self.start_clamped = bool((env.q_stow - self.q_stow_trained).abs().max() > 1e-6)
        self.period = 1.0 / float(self.spec["rate_hz"])
        self.sub = int(self.cfg["rates"]["control_hz"]) // int(self.spec["rate_hz"])
        self.dt_sub = 1.0 / float(self.cfg["rates"]["control_hz"])

    # ------------------------------------------------------------------ scene
    def check(self):
        env = self.env
        env.route_map = "truth"
        try:
            env.reset(layout=self.lay)
            issues = check_scene(env, self.sc)
            plan = scene_plan(env, self.sc, self.lift, 0)
        finally:
            env.route_map = "depth"
        return issues, plan

    def reset(self):
        env = self.env
        env.g.manual_seed(12345)
        obs, _ = env.reset(layout=self.lay)
        env.goal[:] = env.obj_start + torch.tensor([0.0, 0.0, self.lift], device=self.dev)
        env.sensors.scale_s[0] = 0.0
        env.sensors.scale_w[0] = 0.0
        env.sensors.read()                       # odometry reference = the start
        return obs

    # ------------------------------------------------------------------ Patrick's path
    def _path_setup(self):
        from patrick_robot.safety import SafetyShield
        from patrick_robot.trajectory import TargetInterpolator
        hm, env = self.hm, self.env
        self.shields = [SafetyShield(self.cfg, hm.limits, hm.speeds) for _ in range(self.n)]
        self.interps = [TargetInterpolator(self.period) for _ in range(self.n)]
        self.sent = []
        for i in range(self.n):
            s = hm.arm_to_hw(env.arm_goal[i, :3].tolist())
            s.update(hm.closure_to_hw(0.0))
            self.sent.append(s)
            self.interps[i].set(s, -self.period)

    def _through_path(self, i, t, tgt, v_c, w_c):
        """Hardware targets + Kobuki command of one policy tick -> the normalised simulator action that reproduces what
        Patrick's interpolation and shield send (deploy/verify_patrick_path.py), with world i's base gain error."""
        hm, env = self.hm, self.env
        it = self.interps[i]
        it.set(tgt, t * self.period)
        v_a = w_a = 0.0
        for s in range(self.sub):
            want = it.at(t * self.period + (s + 1) * self.dt_sub)
            out, _ = self.shields[i].arm_targets(want, self.sent[i], self.dt_sub)
            self.sent[i] = out
            v_a, w_a = self.shields[i].base_command(v_c, w_c, self.dt_sub)
        a = np.zeros(6)
        q_s = np.array(hm.arm_to_sim(self.sent[i]))
        a[2:5] = (q_s - env.arm_goal[i, :3].cpu().numpy()) / env.arm_dmax.cpu().numpy()
        fr = [hm.finger_frac_hw(nm, self.sent[i][nm]) for nm in FINGERS]
        a[5] = (float(np.mean(fr)) - float(env.closure[i])) / 0.25
        vsign = -1.0 if self.spec["kobuki_mount"]["flip"] else 1.0
        v_m = v_a * vsign * self.gain[i, 0]
        a[0] = v_m / env.max_v if v_m < 0 else v_m / env.v_back
        a[1] = w_a * self.gain[i, 1] / env.max_w
        return np.clip(a, -1, 1)

    # ------------------------------------------------------------------ modes
    @torch.no_grad()
    def run(self, mode, rows_in=None, record=False):
        env, hm, n = self.env, self.hm, self.n
        obs = self.reset()
        res = {k: torch.zeros(n, dtype=torch.bool, device=self.dev) for k in KEYS}
        reached = torch.zeros(n, dtype=torch.bool, device=self.dev)
        alive = torch.ones(n, dtype=torch.bool, device=self.dev)
        t_succ = np.full(n, np.nan)
        rows, vid, obs_err = [], [], {"base": 0.0, "obst": 0.0, "route": 0.0}
        self.diag = []
        odom = np.zeros((n, 3))
        rts = None
        if mode == "teacher_sim":
            from cmrl.env import to_base
            from cmrl.evaluate import load_agent
            agent, _ = load_agent(ROOT / self.spec["source"], self.spec["checkpoint"], self.dev)
        else:
            self._path_setup()
        if mode == "closed":
            sys.path.insert(0, str(self.export))
            from cmrl_teacher_runtime import TeacherRuntime
            rts = [TeacherRuntime(self.export, self.plan) for _ in range(n)]
        reads = {"r": None}

        flip = bool(self.spec["kobuki_mount"]["flip"])
        vsign, yaw_off = (-1.0, math.pi) if flip else (1.0, 0.0)

        def meas(i):
            r = reads["r"]
            m = {"q": r["q"][i].tolist(), "dq": r["dq"][i].tolist(), "finger_q": r["finger_q"][i].tolist(),
                 "finger_load": r["finger_load"][i].tolist(),
                 "odom_pose": [odom[i, 0], odom[i, 1], odom[i, 2] - yaw_off],     # as the Kobuki reports it
                 "base_v": float(r["v"][i]) * vsign, "base_w": float(r["w"][i])}
            q = hm.arm_to_hw(m["q"])                       # as Patrick reports it, and the adapter's way back
            q.update({nm: hm.finger_to_hw(nm, m["finger_q"][k]) for k, nm in enumerate(FINGERS)})
            st = SimpleNamespace(q=q, dq={nm: m["dq"][k] / hm.sign[nm] for k, nm in enumerate(ARM)},
                                 load={nm: m["finger_load"][k] * hm.sim_force / hm.full_torque
                                       for k, nm in enumerate(FINGERS)})
            bs = SimpleNamespace(x=m["odom_pose"][0], y=m["odom_pose"][1], yaw=m["odom_pose"][2], v=m["base_v"],
                                 w=m["base_w"])
            return hm.meas_blind(st, bs)

        def integrate(r):
            dd = r["d_odom"].cpu().numpy().astype(np.float64)
            c, s = np.cos(odom[:, 2]), np.sin(odom[:, 2])
            odom[:, 0] += c * dd[:, 0] - s * dd[:, 1]
            odom[:, 1] += s * dd[:, 0] + c * dd[:, 1]
            odom[:, 2] = (odom[:, 2] + dd[:, 2] + math.pi) % (2 * math.pi) - math.pi

        reads["r"] = env.sensors.read()
        integrate(reads["r"])
        if rts is not None:
            for i, rt in enumerate(rts):
                rt.reset({**meas(i), "q_goal": env.arm_goal[i, :3].tolist()}, goal_lift=self.lift)
        last = rows_in[-1] if rows_in else None
        T = env.max_steps
        for t in range(T):
            acts = np.zeros((n, 6))
            al = alive.cpu().numpy()
            info0 = {}
            if mode == "teacher_sim":
                acts = agent.act(obs, to_base(env.goal, env.base_pose()), explore=False).cpu().numpy()
                acts[:, :2] *= self.gain
                acts = np.clip(acts, -1, 1)
            for i in range(n if mode != "teacher_sim" else 0):
                if not al[i]:
                    continue
                if mode == "closed":
                    cm = rts[i].step(meas(i))
                    tgt, (v_c, w_c) = hm.command(cm)
                    if i == 0:
                        info0 = cm
                        L = rts[0].last
                        if record:
                            self.diag.append((t, L["obs"][0].numpy().copy(), obs[0].cpu().numpy().copy(),
                                              bool(env.touches()[0].any()), L["seen"].copy(),
                                              env.seen[0].cpu().numpy().copy()))
                        if not bool(env.touches()[0].any()):     # before the grasp (then: tracker vs true bottle)
                            o_rt, o_env = L["obs"][0].numpy(), obs[0].cpu().numpy()
                            diff = np.abs(o_rt - o_env)
                            obs_err["base"] = max(obs_err["base"], float(diff[:32].max()))   # up to touch
                            obs_err["obst"] = max(obs_err["obst"], float(diff[41:77].max()))
                            obs_err["route"] = max(obs_err["route"], float(diff[77:80].max()))
                else:                                       # open: the command file
                    r = rows_in[t] if t < len(rows_in) else None
                    if r is None:
                        tgt, (v_c, w_c) = {k: float(last[k]) for k in JOINTS}, (0.0, 0.0)
                    else:
                        tgt, (v_c, w_c) = {k: float(r[k]) for k in JOINTS}, (float(r["kobuki_v"]), float(r["kobuki_w"]))
                acts[i] = self._through_path(i, t, tgt, v_c, w_c)
                if record and i == 0:
                    b = env.base_pose()[0].cpu().numpy()
                    st = env.start_w[0].cpu().numpy()
                    c0, s0 = math.cos(st[2]), math.sin(st[2])
                    rel = [c0 * (b[0] - st[0]) + s0 * (b[1] - st[1]), -s0 * (b[0] - st[0]) + c0 * (b[1] - st[1]),
                           (b[2] - st[2] + math.pi) % (2 * math.pi) - math.pi]
                    qh = meas(0)
                    row = {"t": round(t * self.period, 2), **{k: round(float(tgt[k]), 5) for k in JOINTS},
                           "kobuki_v": round(float(v_c), 5), "kobuki_w": round(float(w_c), 5),
                           "exp_odom_x": round(rel[0], 4), "exp_odom_y": round(rel[1], 4),
                           "exp_odom_yaw_deg": round(math.degrees(rel[2]), 2),
                           "exp_floor_x": round(float(b[0]), 4), "exp_floor_y": round(float(b[1]), 4),
                           "exp_floor_camera_yaw_deg": round(math.degrees((b[2] + 2 * math.pi) % (2 * math.pi) - math.pi), 2),   # set below
                           **{f"exp_q_{k}": round(float(v), 4) for k, v in hm.arm_to_hw(qh["q"]).items()},
                           "zone": info0.get("zone", ""), "reach_cm": round(100 * float(info0.get("reach_distance", float("nan"))), 1),
                           "closure": round(float(info0.get("closure", float("nan"))), 3),
                           "holding_detected": int(bool(info0.get("holding", False))),
                           "bottle_in_hand_sim": int(bool(env.touches()[0].all()))}
                    row["exp_floor_camera_yaw_deg"] = round(math.degrees((b[2] + math.pi + math.pi) % (2 * math.pi) - math.pi), 2)
                    rows.append(row)
            if record:
                fr = env.cam["frame"]
                gb, ga = (rts[0].gates(info0.get("reach_distance", 1.0)) if rts else (np.nan, np.nan))
                vid.append({"qpos": env.d.qpos[0:1].cpu().numpy().copy(), "goal": env.goal[0:1].cpu().numpy().copy(),
                            "base": env.base_pose()[0:1].cpu().numpy().copy(),
                            "depth": fr["depth"][0:1].cpu().numpy().copy(), "mask": fr["mask"][0:1].cpu().numpy().copy(),
                            "map": None, "route": np.array([info0.get("route_b", [0.0, 0.0, 0.0])]),
                            "d_gate": np.array([info0.get("reach_distance", np.nan)]),
                            "d_true": env.reach_dist()[0:1].cpu().numpy(), "mb": np.array([gb]), "ma": np.array([ga]),
                            "held": env.touches()[0:1].all(-1).cpu().numpy(), "a": acts[0:1].copy(),
                            "alive": alive[0:1].cpu().numpy().copy()})
            out = env.step(torch.tensor(acts, dtype=torch.float32, device=self.dev))
            reads["r"] = env.sensors.read()
            integrate(reads["r"])
            obs = out.obs
            reached |= (env.reach_dist() <= 0.006) & alive
            for k in KEYS[1:]:
                res[k] |= out.info[k] & alive & ~out.info["success"]
            new_s = out.info["success"] & alive
            res["success"] |= new_s
            t_succ[new_s.cpu().numpy()] = (t + 1) * self.period
            alive &= ~(out.terminated | out.truncated | out.info["success"])
            if not alive.any():
                break
        cpu = lambda x: x.cpu().numpy().astype(bool)
        per = {"success": cpu(res["success"]), "reached_near": cpu(reached), "obstacle": cpu(res["obstacle"]),
               "table": cpu(res["chassis"] | res["arm_strike"]), "fell": cpu(res["fell"] | res["tipped"])}
        per["timeout"] = ~(per["success"] | per["obstacle"] | per["table"] | per["fell"])
        summ = {"mode": mode, "worlds": n, **{k: int(v.sum()) for k, v in per.items()},
                "measured_scene": {k: bool(v[0]) for k, v in per.items()},
                "time_to_success_s_measured": None if np.isnan(t_succ[0]) else float(t_succ[0]),
                "time_to_success_s_median": None if np.all(np.isnan(t_succ)) else float(np.nanmedian(t_succ))}
        if mode == "closed":
            summ["runtime_vs_training_obs_max_abs_diff_measured_scene"] = obs_err
        return summ, per, rows, vid


def outcome_text(per, i=0):
    return ("SUCCESS" if per["success"][i] else "FAIL: obstacle contact" if per["obstacle"][i] else
            "FAIL: table collision" if per["table"][i] else "FAIL: bottle fell" if per["fell"][i] else
            "TIMEOUT" + (" (reached near zone)" if per["reached_near"][i] else " (near zone not reached)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--export", default=str(ROOT / "exports" / "gen_teacher_s1"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--sig-bottle", type=float, default=0.01)
    ap.add_argument("--sig-start", type=float, default=0.015)
    ap.add_argument("--sig-yaw", type=float, default=1.5)
    ap.add_argument("--gain-err", type=float, default=0.03)
    ap.add_argument("--elbow-limit", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--force", action="store_true", help="run even if the scene check BLOCKs")
    ap.add_argument("--modes", default="teacher_sim,closed,open",
                    help="subset for error studies; the command file needs closed (open replays it)")
    a = ap.parse_args()
    name = Path(a.scene).stem
    out = Path(a.out) if a.out else ROOT / "runs" / "real" / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = Replica(a)
    issues, plan = rep.check()
    for lvl, msg in issues:
        print(f"[{lvl}] {msg}")
    if any(l == "BLOCK" for l, _ in issues) and not a.force:
        raise SystemExit("scene check: BLOCK (fix the scene or pass --force)")
    lim = rep.hm.limits
    plan["robot_limits_used"] = {k: list(v) for k, v in lim.items()}
    plan["start_pose_sim"] = rep.env.q_stow.tolist()
    plan["start_pose_hw"] = {**rep.hm.arm_to_hw(rep.env.q_stow.tolist()), **rep.hm.closure_to_hw(0.0)}
    plan["start_clamped"] = rep.start_clamped
    plan["export"] = str(Path(a.export).resolve().relative_to(ROOT)) if Path(a.export).resolve().is_relative_to(ROOT) else a.export
    rep.plan = plan
    (out / "scene_plan.json").write_text(json.dumps(plan, indent=1))
    if rep.start_clamped:
        print(f"[WARN] start pose clamped to Patrick's limits: elbow {float(rep.q_stow_trained[1]):.3f} -> "
              f"{float(rep.env.q_stow[1]):.3f} rad (the teacher was trained from the unclamped stow pose)")
    results, pers = {}, {}
    modes = a.modes.split(",")
    if "teacher_sim" in modes:
        results["teacher_sim"], pers["teacher_sim"], _, _ = rep.run("teacher_sim")
        print(json.dumps(results["teacher_sim"]), flush=True)
    results["closed"], pers["closed"], rows, vid = rep.run("closed", record=True)
    per_cl = pers["closed"]
    print(json.dumps(results["closed"]), flush=True)
    rows_op = []
    if "open" in modes:
        results["open"], pers["open"], rows_op, _ = rep.run("open", rows_in=rows, record=True)
        print(json.dumps(results["open"]), flush=True)
    # replay check: the measured scene's open loop must reproduce the closed loop (same commands, same plant)
    dev = max((abs(r1[k] - r2[k]) for r1, r2 in zip(rows, rows_op) for k in ("exp_floor_x", "exp_floor_y")), default=0.0)
    results["open_vs_closed_measured_scene_max_pos_dev_m"] = float(dev)
    with open(out / "commands.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    meta = {"scene": str(Path(a.scene).resolve()), "export": plan["export"], "rate_hz": rep.spec["rate_hz"],
            "rows": len(rows), "duration_s": round(len(rows) * rep.period, 1), "units": "hardware (patrick_robot)",
            "robot_limits_used": plan["robot_limits_used"], "start_pose_hw": plan["start_pose_hw"],
            "start_clamped": rep.start_clamped, "kobuki_mount_flip": rep.spec["kobuki_mount"]["flip"],
            "outcome_measured_scene": outcome_text(per_cl)}
    (out / "commands.meta.json").write_text(json.dumps(meta, indent=1))
    report = {"scene": a.scene, "worlds": a.worlds, "issues": issues, "errors_assumed": {"bottle_std_m": a.sig_bottle,
              "start_std_m": a.sig_start, "start_yaw_std_deg": a.sig_yaw, "base_gain_err": a.gain_err},
              "elbow_limit": lim["elbow_pitch"], "start_clamped": rep.start_clamped, "results": results,
              "seconds": round(time.time() - t0, 1)}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"\n{'mode':12s} {'success':>8s} {'reached':>8s} {'obst':>5s} {'table':>5s} {'fell':>5s}  measured scene")
    for m, per in pers.items():
        r = results[m]
        print(f"{m:12s} {r['success']:>5d}/{a.worlds:<2d} {r['reached_near']:>5d}/{a.worlds:<2d} {r['obstacle']:>5d} "
              f"{r['table']:>5d} {r['fell']:>5d}  {outcome_text(per)}")
    if rows_op:
        print(f"open vs closed on the measured scene: max position difference {dev * 100:.1f} cm")
    rep.env = None
    torch.cuda.empty_cache()
    if not a.no_video:
        from cmrl.gen_render import GenRenderer
        from cmrl.gen_video import render_episode
        rd = GenRenderer(rep.G, 544, 544)
        lay0 = tuple(t[:1] for t in rep.lay)
        p = render_episode(rd, lay0, 0, vid, out / "replica.mp4", "gen_teacher_s1, measured scene, no perception",
                           name, "-", outcome_text(per_cl), rep.period)
        print(p)
    print(out)


if __name__ == "__main__":
    main()
