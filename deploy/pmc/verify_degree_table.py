"""Check a degree table end to end: play it with the robot-side player in the simulated scene.

    scripts/py.sh deploy/pmc/verify_degree_table.py SCENE.yaml runs/real/<scene>/commands_deg.csv
        --plan runs/real/<scene>/sim/scene_plan.json [--fingers-absent] [--start-home] [--tail 3.0]

One simulated world = the scene exactly as measured. Each 0.1 s:
    simulator -> PatrickMovementControllers obs -> deploy/pmc/degree_playback_policy.Policy.act (the file the robot runs;
    degrees -> radians) -> the controller's safety layer (limits, speed caps, base acceleration) -> simulator.
Compares with the closed-loop run the table was made from (commands_pmc.csv next to --plan): joint goals and base path
per tick, and the outcome (closest hand - bottle distance, fingers touching, bottle standing).
Writes <table stem>.verify.json next to the table.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))
sys.path.insert(0, str(ROOT / "deploy" / "pmc"))
PMC = Path.home() / "Desktop" / "PatrickMovementControllers"
if PMC.exists():
    sys.path.insert(0, str(PMC))

import degree_playback_policy as dpp  # noqa: E402
from pmc_replica import Controller, controller_home  # noqa: E402
from teacher_policy import JOINTS, Policy as TeacherPolicy, controller_limits, load_map  # noqa: E402
from teacher_replica import KEYS, Replica  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("table")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--export", default=str(ROOT / "exports" / "gen_teacher_s1"))
    ap.add_argument("--joint-map", default=str(ROOT / "deploy" / "pmc" / "joint_map.yaml"))
    ap.add_argument("--fingers-absent", action="store_true")
    ap.add_argument("--start-home", action="store_true")
    ap.add_argument("--tail", type=float, default=3.0, help="seconds simulated after the last row (arm holds)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gain-v", type=float, default=1.0, help="the simulated base moves this much more than commanded")
    ap.add_argument("--gain-w", type=float, default=1.0, help="the simulated base turns this much more than commanded")
    ap.add_argument("--no-track", action="store_true", help="player without base tracking (speeds replayed open loop)")
    ap.add_argument("--tag", default="", help="suffix of the result file")
    a = ap.parse_args()
    a.worlds, a.sig_bottle, a.sig_start, a.sig_yaw, a.gain_err, a.elbow_limit = 1, 0.0, 0.0, 0.0, 0.0, None
    rep = Replica(a)
    env = rep.env
    rep.check()
    jm_dict = load_map(a.joint_map)
    limits, max_vel = controller_limits()
    probe = TeacherPolicy(a.plan, joint_map=jm_dict, log=False, limits=(limits, max_vel), mode="real", quiet=True)
    jm = probe.jm
    dpp.TRACK = not a.no_track
    player = dpp.Policy(a.table)
    player.flush = lambda: None                                  # no robot log from the check
    first_hw = player.cmds[0][0]
    if a.start_home:
        goal0 = probe._clamped_hw(controller_home())
    else:
        goal0 = probe._clamped_hw(probe._arm_hw(probe.start_sim, 0.0))
    env.q_stow[:] = torch.tensor(jm.arm_to_sim(goal0[1:4]), dtype=torch.float32, device=env.dev)
    n_rows = len(player.cmds)
    steps = n_rows + int(round(a.tail / rep.period))
    env.max_steps = steps + 10
    absent = (4, 5) if a.fingers_absent else ()
    flip = bool(rep.spec["kobuki_mount"]["flip"])
    vsign, yaw_off = (-1.0, math.pi) if flip else (1.0, 0.0)
    rep.reset()
    ctrl = Controller(goal0, limits, max_vel, absent, rep.period)
    odom = np.zeros(3)
    r = env.sensors.read()

    def integrate(r):
        dd = r["d_odom"][0].cpu().numpy().astype(np.float64)
        c, s = math.cos(odom[2]), math.sin(odom[2])
        odom[0] += c * dd[0] - s * dd[1]
        odom[1] += s * dd[0] + c * dd[1]
        odom[2] = (odom[2] + dd[2] + math.pi) % (2 * math.pi) - math.pi

    integrate(r)
    ref = list(csv.DictReader(open(Path(a.plan).parent / "commands_pmc.csv")))
    dmax = env.arm_dmax.cpu().numpy()
    res = {k: False for k in KEYS}
    min_reach, touched, t_min = 1e3, False, None
    goal_err = np.zeros(6)
    fingers = []                       # per tick: time, commanded and simulated finger angles (hardware deg), touch
    path_err, yaw_err, play_t0 = 0.0, 0.0, None
    for t in range(steps):
        q_hw = jm.arm_to_hw(r["q"][0].cpu().numpy()).tolist()
        frac = r["finger_frac"][0].cpu().numpy()
        arm_q = [jm.j1] + q_hw + (jm.f_open + frac * (jm.f_closed - jm.f_open)).tolist()
        arm_q = [ctrl.goal[k] if k in absent else v for k, v in enumerate(arm_q)]
        obs = {"t": t * rep.period, "arm_q": arm_q, "arm_q_goal": list(ctrl.goal),
               "arm_valid": [k not in absent for k in range(6)], "gripper_load": [0.0, 0.0],
               "base_pose": [odom[0], odom[1], odom[2] - yaw_off],
               "base_vel": [float(r["v"][0]) * vsign, float(r["w"][0])], "battery_v": 16.0}
        k_before = player.k
        act = player.act(obs)
        goal, (v_o, w_o) = ctrl.act(act)
        if player.phase == "play" and player.k == k_before + 1 and k_before < len(ref):
            if play_t0 is None:
                play_t0 = t
            rr = ref[k_before]                                    # the closed-loop run at the same table row
            goal_err = np.maximum(goal_err, np.abs(np.array(goal) - np.array([float(rr[f"sent_{n}"]) for n in JOINTS])))
            b, st = env.base_pose()[0].cpu().numpy(), env.start_w[0].cpu().numpy()
            c0, s0 = math.cos(st[2]), math.sin(st[2])
            rel = [c0 * (b[0] - st[0]) + s0 * (b[1] - st[1]), -s0 * (b[0] - st[0]) + c0 * (b[1] - st[1]),
                   (b[2] - st[2] + math.pi) % (2 * math.pi) - math.pi]
            path_err = max(path_err, math.hypot(rel[0] - float(rr["exp_odom_x"]), rel[1] - float(rr["exp_odom_y"])))
            yaw_err = max(yaw_err, abs((math.degrees(rel[2]) - float(rr["exp_odom_yaw_deg"]) + 180) % 360 - 180))
        q_s = jm.arm_to_sim(goal[1:4])
        act6 = np.zeros(6)
        act6[2:5] = (q_s - env.arm_goal[0, :3].cpu().numpy()) / dmax
        act6[5] = (float(np.mean(jm.finger_frac(goal[4:6]))) - float(env.closure[0])) / 0.25
        v_m = v_o * vsign * a.gain_v
        act6[0] = v_m / env.max_v if v_m < 0 else v_m / env.v_back
        act6[1] = w_o * a.gain_w / env.max_w
        outp = env.step(torch.tensor(np.clip(act6, -1, 1)[None], dtype=torch.float32, device=rep.dev))
        r = env.sensors.read()
        integrate(r)
        f_sim = jm.f_open + r["finger_frac"][0].cpu().numpy() * (jm.f_closed - jm.f_open)
        fingers.append([round((t + 1) * rep.period, 1), *np.round(np.degrees(goal[4:6]), 2).tolist(),
                        *np.round(np.degrees(f_sim), 2).tolist(), int(bool(env.touches()[0].all())),
                        *np.round(r["finger_load"][0].cpu().numpy(), 3).tolist()])
        d = float(env.reach_dist()[0])
        if d < min_reach:
            min_reach, t_min = d, (t + 1) * rep.period
        touched |= bool(env.touches()[0].all())
        for k in KEYS:
            res[k] |= bool(outp.info[k][0])
        if bool((outp.terminated | outp.truncated)[0]):
            break
    b, st = env.base_pose()[0].cpu().numpy(), env.start_w[0].cpu().numpy()
    c0, s0 = math.cos(st[2]), math.sin(st[2])
    final = [c0 * (b[0] - st[0]) + s0 * (b[1] - st[1]), -s0 * (b[0] - st[0]) + c0 * (b[1] - st[1]),
             math.degrees((b[2] - st[2] + math.pi) % (2 * math.pi) - math.pi)]
    last = ref[min(n_rows, len(ref)) - 1]
    hand = env.reach_dist()
    out = {"base_tracking": not a.no_track, "base_gain_v": a.gain_v, "base_gain_w": a.gain_w,
           "final_hand_to_grasp_point_cm": round(100 * float(hand[0]), 1),
           "table": str(Path(a.table).resolve()), "rows_played": int(player.k if player.k <= n_rows else n_rows),
           "rows": n_rows, "ticks_before_play": play_t0, "simulated_s": round((t + 1) * rep.period, 1),
           "first_row_deg": [round(math.degrees(v), 2) for v in first_hw],
           "max_joint_goal_difference_deg": {n: round(math.degrees(v), 3) for n, v in zip(JOINTS, goal_err)},
           "max_base_path_difference_m": round(path_err, 4), "max_base_yaw_difference_deg": round(yaw_err, 2),
           "final_odometry": {"x_m": round(final[0], 4), "y_m": round(final[1], 4), "yaw_deg": round(final[2], 2)},
           "closed_loop_run_at_last_row": {"x_m": float(last["exp_odom_x"]), "y_m": float(last["exp_odom_y"]),
                                           "yaw_deg": float(last["exp_odom_yaw_deg"])},
           "closest_hand_to_grasp_point_cm": round(100 * min_reach, 1), "closest_at_s": t_min,
           "both_fingers_touched_bottle": touched, "events": res}
    held = [f for f in fingers if f[5]]
    out["fingers"] = {
        "columns": "t_s, commanded Joint5R, Joint5L, simulated Joint5R, Joint5L (deg), both pads on the bottle, load R, L (N m)",
        "first_touch": held[0] if held else None, "last_tick": fingers[-1],
        "simulated_angle_while_holding_deg": ([round(float(np.median([f[3] for f in held])), 2),
                                               round(float(np.median([f[4] for f in held])), 2)] if held else None)}
    with open(Path(a.table).with_suffix(f".verify{a.tag}.fingers.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "cmd_Joint5R_deg", "cmd_Joint5L_deg", "sim_Joint5R_deg", "sim_Joint5L_deg", "both_pads_touch",
                    "load_R_Nm", "load_L_Nm"])
        w.writerows(fingers)
    txt = json.dumps(out, indent=1, default=float)
    Path(a.table).with_suffix(f".verify{a.tag}.json").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
