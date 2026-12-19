"""Replica of the teacher test through PatrickMovementControllers (the controller the robot runs today).

    scripts/py.sh deploy/pmc/pmc_replica.py SCENE.yaml [--arm real|virtual] [--joint-map deploy/pmc/joint_map.yaml]
        [--fingers-absent] [--worlds 32] [--sig-bottle 0.007 --sig-start 0 --sig-yaw 0 --gain-err 0.03]
        [--seconds 120] [--out runs/real/<scene>_pmc_<arm>] [--no-video]

The same simulated scene as deploy/teacher_replica.py, but every tick goes through the code that runs on the robot:
    simulator -> PatrickMovementControllers obs (Joint1..Joint5L, gripper load, Kobuki odometry)
      -> deploy/pmc/teacher_policy.Policy.act (joint map, time scaling, virtual / real arm)
      -> the controller's safety layer (config.JOINT_LIMITS, JOINT_MAX_VEL per call, base speed / acceleration
         limits; frozen fingers with --fingers-absent) -> simulator.
Joint limits and speed caps come from ~/Desktop/PatrickMovementControllers/patrick_control/config.py if present.

Modes on all worlds (world 0 = the measured scene; the others with the --sig-* errors, as teacher_replica.py):
    pmc_closed  the policy above (what deploy.py runs)
    pmc_open    playback of world 0's commands (deploy/pmc/playback_policy.py)
Writes scene_plan.json, commands_pmc.csv (+ .meta.json), report.json, replica.mp4.

Arm 'virtual': the real arm holds its start pose, the teacher sees a simulated arm; the simulator's arm holds too, so
the run shows the base motion (no grasp). Arm 'real': the arm follows through the joint map (needs the verified map
for a meaningful result; with the placeholder map the replica shows what the placeholder would do).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))
sys.path.insert(0, str(ROOT / "deploy" / "pmc"))
PMC = Path.home() / "Desktop" / "PatrickMovementControllers"
if PMC.exists():
    sys.path.insert(0, str(PMC))

from teacher_policy import JOINTS, Policy, controller_limits, load_map  # noqa: E402
from teacher_replica import KEYS, Replica, outcome_text  # noqa: E402

BASE_MAX_V, BASE_MAX_W, ACC_V, ACC_W, SEND_HZ = 0.25, 1.0, 0.5, 2.0, 20
HOME_DEFAULT = [math.pi / 4, 0.0, math.pi / 2, 0.0, -0.9, 0.9]     # PatrickMovementControllers config.HOME (2026-12-14)
FIXED_MASS_SCALE = 200.0                                           # --bottle-fixed: 0.52 kg -> 104 kg (cannot tip)


def controller_home():
    try:
        from patrick_control import config
        return list(config.HOME)
    except ImportError:
        return list(HOME_DEFAULT)


def base_limits():
    try:
        from patrick_control import config
        return config.BASE_MAX_V, config.BASE_MAX_W, config.BASE_MAX_ACC_V, config.BASE_MAX_ACC_W, config.BASE_SEND_HZ
    except ImportError:
        return BASE_MAX_V, BASE_MAX_W, ACC_V, ACC_W, SEND_HZ


class Controller:
    """The safety layer of PatrickMovementControllers for one world (arm.command + Kobuki send loop)."""

    def __init__(self, goal0, limits, max_vel, absent, period):
        self.goal, self.limits, self.max_vel, self.absent = list(goal0), limits, max_vel, set(absent)
        self.period = period
        self.vmax, self.wmax, self.av, self.aw, self.hz = base_limits()
        self.out = [0.0, 0.0]

    def act(self, action):
        q = action.get("arm_q")
        if q is not None:
            safe = []
            for i, (v, (lo, hi)) in enumerate(zip(q, self.limits)):
                g = self.goal[i]
                if i in self.absent or v is None or not math.isfinite(v):
                    safe.append(g)
                    continue
                v = min(max(float(v), lo), hi)
                step = self.max_vel[i] * min(self.period, 0.1)
                safe.append(min(max(v, g - step), g + step))
            self.goal = safe
        bv = action.get("base_vel") or [0.0, 0.0]
        tv = min(max(float(bv[0]), -self.vmax), self.vmax)
        tw = min(max(float(bv[1]), -self.wmax), self.wmax)
        n = max(1, int(round(self.period * self.hz)))
        dt = 1.0 / self.hz
        for _ in range(n):
            self.out[0] += min(max(tv - self.out[0], -self.av * dt), self.av * dt)
            self.out[1] += min(max(tw - self.out[1], -self.aw * dt), self.aw * dt)
        return self.goal, tuple(self.out)


def per_world_table(rep, per_all) -> list[dict]:
    """Each world's error against the measured scene (true - measured) and its outcome per mode. Errors in the robot
    frame of the measured start: along = the camera direction, lateral = to its left; heading in deg; speed gain."""
    obj, base = rep.lay[0].cpu().numpy(), rep.lay[1].cpu().numpy()
    cam = float(base[0, 2]) + math.pi
    c, s = math.cos(cam), math.sin(cam)
    rf = lambda d: (c * float(d[0]) + s * float(d[1]), -s * float(d[0]) + c * float(d[1]))
    out = []
    for i in range(rep.n):
        b_al, b_lat = rf(obj[i, :2] - obj[0, :2])
        s_al, s_lat = rf(base[i, :2] - base[0, :2])
        out.append({"world": i, "bottle_along_m": round(b_al, 4), "bottle_lateral_m": round(b_lat, 4),
                    "start_along_m": round(s_al, 4), "start_lateral_m": round(s_lat, 4),
                    "start_yaw_deg": round(math.degrees((base[i, 2] - base[0, 2] + math.pi) % (2 * math.pi) - math.pi), 3),
                    "gain_v": round(float(rep.gain[i, 0]), 4), "gain_w": round(float(rep.gain[i, 1]), 4),
                    **{m: outcome_text(per, i) for m, per in per_all.items()}})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--export", default=str(ROOT / "exports" / "gen_teacher_s1"))
    ap.add_argument("--arm", default="virtual", choices=["virtual", "real"])
    ap.add_argument("--joint-map", default=str(ROOT / "deploy" / "pmc" / "joint_map.yaml"))
    ap.add_argument("--fingers-absent", action="store_true", help="AX-18 fingers not answering (frozen open)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--sig-bottle", type=float, default=0.007)
    ap.add_argument("--sig-start", type=float, default=0.0)
    ap.add_argument("--sig-yaw", type=float, default=0.0)
    ap.add_argument("--gain-err", type=float, default=0.03)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--start-home", action="store_true",
                    help="the arm starts at the controller's HOME (config.HOME, deploy.py --home-first); the policy's "
                         "goto_start phase then drives it to the teacher's start pose while the base waits")
    ap.add_argument("--bottle-fixed", action="store_true",
                    help="the bottle is fixed to the table / chair (cannot tip or be lifted): simulated as a bottle "
                         f"{FIXED_MASS_SCALE:.0f}x heavier; 'success' (lift) is then impossible, look at reach / touch")
    ap.add_argument("--speed-only", action="store_true",
                    help="study: ignore the controller's joint LIMITS of Joint2..4 (keep the speed caps), to see the "
                         "effect of the slow shoulder alone while the joint map is not measured")
    a = ap.parse_args()
    a.elbow_limit = None
    name = Path(a.scene).stem
    out = Path(a.out) if a.out else ROOT / "runs" / "real" / f"{name}_pmc_{a.arm}{'_speedonly' if a.speed_only else ''}"
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    rep = Replica(a)
    env = rep.env
    if a.bottle_fixed:       # heavy bottle through the domain-randomisation hook (mass and inertia scaled together)
        env.dr = {"object_mass": [FIXED_MASS_SCALE, FIXED_MASS_SCALE], "object_inertia_with_mass": True}
    issues, plan = rep.check()
    for lvl, msg in issues:
        print(f"[{lvl}] {msg}")
    if any(l == "BLOCK" for l, _ in issues) and not a.force:
        raise SystemExit("scene check: BLOCK")
    jm_dict = load_map(a.joint_map)
    limits, max_vel = controller_limits()
    if a.speed_only:
        limits = [limits[0]] + [(-10.0, 10.0)] * 3 + list(limits[4:])
    plan["export"] = str(Path(a.export).resolve().relative_to(ROOT))
    plan["controller"] = {"name": "PatrickMovementControllers", "speed_only_study": a.speed_only, "limits": [list(x) for x in limits],
                          "max_vel": list(max_vel), "joint_map": jm_dict, "arm": a.arm,
                          "fingers_absent": a.fingers_absent}
    plan_path = out / "scene_plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))
    probe = Policy(plan_path, joint_map=jm_dict, log=False, limits=(limits, max_vel), mode=a.arm, quiet=True)
    start_sim = probe.start_sim
    start_hw = probe._clamped_hw(probe._arm_hw(start_sim, 0.0))
    home_hw = probe._clamped_hw(controller_home()) if a.start_home else None
    if a.start_home and a.arm != "real":
        print("[WARN] --start-home: the virtual arm holds the arm where it is; the simulated arm starts at the stow pose")
    if a.start_home and a.arm == "real":
        # the robot starts with the arm at HOME; Policy.act's goto_start phase moves it to start_sim (base waits)
        env.q_stow[:] = torch.tensor(probe.jm.arm_to_sim(home_hw[1:4]), dtype=torch.float32, device=env.dev)
        goal0 = home_hw
        print(f"[INFO] arm starts at HOME {np.round(home_hw, 3).tolist()} (hardware) = "
              f"{np.round(probe.jm.arm_to_sim(home_hw[1:4]), 4).tolist()} (simulation)")
    else:
        env.q_stow[:] = torch.tensor(start_sim, dtype=torch.float32, device=env.dev)
        goal0 = start_hw
    clamped = bool(np.abs(start_sim - probe.stow).max() > 1e-6)
    if clamped:
        print(f"[WARN] start pose clamped by the controller's limits through the joint map: {probe.stow.round(3)} -> "
              f"{np.round(start_sim, 3)} (simulation coordinates)")
    if not jm_dict.get("verified"):
        print("[WARN] joint map not verified: placeholder offsets / signs")
    env.max_steps = int(round(a.seconds * float(rep.spec["rate_hz"])))
    absent = (4, 5) if a.fingers_absent else ()
    flip = bool(rep.spec["kobuki_mount"]["flip"])
    vsign, yaw_off = (-1.0, math.pi) if flip else (1.0, 0.0)
    jm = probe.jm
    per_all, results, rows0 = {}, {}, None
    vid = []

    for mode in ("pmc_closed", "pmc_open"):
        n = rep.n
        rep.reset()
        pols = [Policy(plan_path, joint_map=jm_dict, log=False, limits=(limits, max_vel), mode=a.arm, quiet=True)
                for _ in range(n)] if mode == "pmc_closed" else None
        ctrls = [Controller(goal0, limits, max_vel, absent, rep.period) for _ in range(n)]
        odom = np.zeros((n, 3))
        reads = {"r": env.sensors.read()}

        def integrate(r):
            dd = r["d_odom"].cpu().numpy().astype(np.float64)
            c, s = np.cos(odom[:, 2]), np.sin(odom[:, 2])
            odom[:, 0] += c * dd[:, 0] - s * dd[:, 1]
            odom[:, 1] += s * dd[:, 0] + c * dd[:, 1]
            odom[:, 2] = (odom[:, 2] + dd[:, 2] + math.pi) % (2 * math.pi) - math.pi

        integrate(reads["r"])

        def pmc_obs(i, t):
            r = reads["r"]
            q_hw = jm.arm_to_hw(r["q"][i].cpu().numpy()).tolist()
            frac = r["finger_frac"][i].cpu().numpy()
            f_hw = (jm.f_open + frac * (jm.f_closed - jm.f_open)).tolist()
            arm_q = [jm.j1] + q_hw + f_hw
            g = ctrls[i].goal
            arm_q = [g[k] if k in absent else v for k, v in enumerate(arm_q)]
            load = (r["finger_load"][i].cpu().numpy() * 1.0 / jm_dict.get("finger_full_torque_nm", 1.8)).tolist()
            return {"t": t * rep.period, "arm_q": arm_q, "arm_q_goal": list(g),
                    "arm_valid": [k not in absent for k in range(6)], "gripper_load": load,
                    "base_pose": [odom[i, 0], odom[i, 1], odom[i, 2] - yaw_off],
                    "base_vel": [float(r["v"][i]) * vsign, float(r["w"][i])], "battery_v": 16.0}

        res = {k: torch.zeros(n, dtype=torch.bool, device=rep.dev) for k in KEYS}
        reached = torch.zeros(n, dtype=torch.bool, device=rep.dev)
        touched = torch.zeros(n, dtype=torch.bool, device=rep.dev)
        min_reach = torch.full((n,), 1e3, device=rep.dev)
        alive = torch.ones(n, dtype=torch.bool, device=rep.dev)
        t_succ = np.full(n, np.nan)
        rows, paused = [], np.zeros(n)
        dmax = env.arm_dmax.cpu().numpy()
        for t in range(env.max_steps):
            acts = np.zeros((n, 6))
            al = alive.cpu().numpy()
            for i in range(n):
                if not al[i]:
                    continue
                if mode == "pmc_closed":
                    o = pmc_obs(i, t)
                    act = pols[i].act(o)
                    paused[i] += int(pols[i].paused_since is not None)
                else:
                    r = rows0[t] if t < len(rows0) else None
                    act = ({"arm_q": [float(r[f"arm_{k}"]) for k in JOINTS], "base_vel": [float(r["v"]), float(r["w"])]}
                           if r is not None else {"arm_q": None, "base_vel": [0.0, 0.0]})
                goal, (v_o, w_o) = ctrls[i].act(act)
                q_s = jm.arm_to_sim(goal[1:4])
                act6 = np.zeros(6)
                act6[2:5] = (q_s - env.arm_goal[i, :3].cpu().numpy()) / dmax
                fr = float(np.mean(jm.finger_frac(goal[4:6])))
                act6[5] = (fr - float(env.closure[i])) / 0.25
                v_m = v_o * vsign * rep.gain[i, 0]
                act6[0] = v_m / env.max_v if v_m < 0 else v_m / env.v_back
                act6[1] = w_o * rep.gain[i, 1] / env.max_w
                acts[i] = np.clip(act6, -1, 1)
                if i == 0:
                    b = env.base_pose()[0].cpu().numpy()
                    st = env.start_w[0].cpu().numpy()
                    c0, s0 = math.cos(st[2]), math.sin(st[2])
                    rel = [c0 * (b[0] - st[0]) + s0 * (b[1] - st[1]), -s0 * (b[0] - st[0]) + c0 * (b[1] - st[1]),
                           (b[2] - st[2] + math.pi) % (2 * math.pi) - math.pi]
                    aq = act.get("arm_q") or goal
                    row = {"t": round(t * rep.period, 2), **{f"arm_{k}": round(float(v), 5) for k, v in zip(JOINTS, aq)},
                           "v": round(float(act["base_vel"][0]), 5), "w": round(float(act["base_vel"][1]), 5),
                           **{f"sent_{k}": round(float(v), 5) for k, v in zip(JOINTS, goal)},
                           "exp_odom_x": round(rel[0], 4), "exp_odom_y": round(rel[1], 4),
                           "exp_odom_yaw_deg": round(math.degrees(rel[2]), 2),
                           "bottle_in_hand_sim": int(bool(env.touches()[0].all()))}
                    if mode == "pmc_closed":
                        row.update(paused=int(pols[0].paused_since is not None),
                                   zone=(pols[0].cmd or {}).get("zone", ""),
                                   reach_cm=round(100 * (pols[0].cmd or {}).get("reach_distance", float("nan")), 1),
                                   closure=round((pols[0].cmd or {}).get("closure", float("nan")), 3))
                        if not a.no_video:
                            fr_ = env.cam["frame"]
                            cm = pols[0].cmd or {}
                            gb, ga = pols[0].rt.gates(cm.get("reach_distance", 1.0)) if cm else (np.nan, np.nan)
                            vid.append({"qpos": env.d.qpos[0:1].cpu().numpy().copy(),
                                        "goal": env.goal[0:1].cpu().numpy().copy(),
                                        "base": env.base_pose()[0:1].cpu().numpy().copy(),
                                        "depth": fr_["depth"][0:1].cpu().numpy().copy(),
                                        "mask": fr_["mask"][0:1].cpu().numpy().copy(), "map": None,
                                        "route": np.array([cm.get("route_b", [0.0, 0.0, 0.0])]),
                                        "d_gate": np.array([cm.get("reach_distance", np.nan)]),
                                        "d_true": env.reach_dist()[0:1].cpu().numpy(), "mb": np.array([gb]),
                                        "ma": np.array([ga]), "held": env.touches()[0:1].all(-1).cpu().numpy(),
                                        "a": acts[0:1].copy(), "alive": alive[0:1].cpu().numpy().copy()})
                    rows.append(row)
            outp = env.step(torch.tensor(acts, dtype=torch.float32, device=rep.dev))
            reads["r"] = env.sensors.read()
            integrate(reads["r"])
            reached |= (env.reach_dist() <= 0.006) & alive
            touched |= env.touches().all(-1) & alive
            min_reach = torch.where(alive, torch.minimum(min_reach, env.reach_dist()), min_reach)
            for k in KEYS[1:]:
                res[k] |= outp.info[k] & alive & ~outp.info["success"]
            new_s = outp.info["success"] & alive
            res["success"] |= new_s
            t_succ[new_s.cpu().numpy()] = (t + 1) * rep.period
            alive &= ~(outp.terminated | outp.truncated | outp.info["success"])
            if not alive.any():
                break
        cpu = lambda x: x.cpu().numpy().astype(bool)
        per = {"success": cpu(res["success"]), "reached_near": cpu(reached), "obstacle": cpu(res["obstacle"]),
               "table": cpu(res["chassis"] | res["arm_strike"]), "fell": cpu(res["fell"] | res["tipped"])}
        per["timeout"] = ~(per["success"] | per["obstacle"] | per["table"] | per["fell"])
        results[mode] = {"worlds": n, **{k: int(v.sum()) for k, v in per.items()},
                         "measured_scene": outcome_text(per),
                         "time_to_success_s_measured": None if np.isnan(t_succ[0]) else float(t_succ[0]),
                         "both_fingers_touched": int(touched.sum()),
                         "both_fingers_touched_measured": bool(touched[0]),
                         "min_reach_cm_measured": round(100 * float(min_reach[0]), 1),
                         "paused_s_measured": float(paused[0] * rep.period) if mode == "pmc_closed" else None}
        per_all[mode] = per
        print(mode, json.dumps(results[mode]), flush=True)
        if mode == "pmc_closed":
            rows0 = rows
    with open(out / "commands_pmc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows0[0].keys()))
        w.writeheader()
        w.writerows(rows0)
    meta = {"scene": str(Path(a.scene).resolve()), "rate_hz": rep.spec["rate_hz"], "rows": len(rows0),
            "duration_s": round(len(rows0) * rep.period, 1), "arm": a.arm, "fingers_absent": a.fingers_absent,
            "joint_map": jm_dict, "controller_limits": [list(x) for x in limits], "start_arm_q": start_hw,
            "start_clamped": clamped, "start_home": a.start_home, "home_arm_q": home_hw,
            "bottle_fixed": a.bottle_fixed, "outcome_measured_scene": results["pmc_closed"]["measured_scene"]}
    (out / "commands_pmc.meta.json").write_text(json.dumps(meta, indent=1))
    report = {"scene": a.scene, "arm": a.arm, "fingers_absent": a.fingers_absent, "issues": issues,
              "start_home": a.start_home, "bottle_fixed": a.bottle_fixed,
              "errors_assumed": {"bottle_std_m": a.sig_bottle, "start_std_m": a.sig_start,
                                 "start_yaw_std_deg": a.sig_yaw, "base_gain_err": a.gain_err},
              "joint_map_verified": bool(jm_dict.get("verified")), "results": results,
              "per_world": per_world_table(rep, per_all), "seconds": round(time.time() - t_start, 1)}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    rep.env = env = None
    torch.cuda.empty_cache()
    if vid:
        from cmrl.gen_render import GenRenderer
        from cmrl.gen_video import render_episode
        rd = GenRenderer(rep.G, 544, 544)
        lay0 = tuple(t[:1] for t in rep.lay)
        p = render_episode(rd, lay0, 0, vid, out / "replica.mp4",
                           f"gen_teacher_s1 via PatrickMovementControllers, arm {a.arm}", name, "-",
                           results["pmc_closed"]["measured_scene"], rep.period)
        print(p)
    print(out)


if __name__ == "__main__":
    main()
