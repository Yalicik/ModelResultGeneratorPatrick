"""One command per scene: measured scene + robot profile -> degree table for the robot + adaptation report.

    scripts/py.sh deploy/pmc/scene_to_robot.py scenes/real/<scene>.yaml
        [--profile configs/robot_profile_patrick.yaml] [--limits strictest|profile] [--name profile]
        [--worlds 32] [--sig-bottle 0.007 --sig-start 0 --sig-yaw 0 --gain-err 0.03] [--seconds 60] [--no-video]

Nothing is edited after the model has run: the robot profile (limits, speeds, finger closing time, grip angle, start
pose, base limits) is applied WHILE the model runs in simulation, and the table is the recorded run.

Three passes on the same simulated worlds (world 0 = the scene as measured, the others with set-up errors):
    trained   the model on the robot it was trained for (trained start pose, joint speeds and ranges): the reference
    profile   the model on the robot of the profile, closed loop (deploy/pmc/teacher_policy.Policy with the profile's
              joint map, then the controller's safety layer); world 0 of this pass IS the degree table
    table     the degree table played by the robot-side player (deploy/pmc/degree_playback_policy.py) in every world
--limits strictest (default): per value the stricter of the profile and the controller's config.py = the robot today.
--limits profile: the profile's own values = the robot once config.py agrees with the profile (the report says where
it does not, and how many table values today's controller would clamp).

Writes into runs/real/<scene>/<name>/:
    commands_deg.csv (+ .meta.json)      the input for the robot (degrees), no hand edits
    ADAPTATION_REPORT.md / adaptation_report.json   what the model asked, what the robot received, verdicts
    report.json                          outcomes of the three passes per world
    HOW_TO_RUN.md                        the commands for the robot
    commands_pmc.csv, scene_plan.json, replica.mp4, robot_profile_used.yaml, trace.json
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import json
import math
import shutil
import sys
import time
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

import adaptation_report as AR  # noqa: E402
import commands_to_degrees as C2D  # noqa: E402
import degree_playback_policy as dpp  # noqa: E402
from pmc_replica import Controller, per_world_table  # noqa: E402
from robot_profile import check_text, load_profile  # noqa: E402
from teacher_policy import JOINTS, JointMap, Policy  # noqa: E402
from teacher_replica import KEYS, Replica, outcome_text  # noqa: E402

FINGER_COLS = ("sent_Joint5R", "sent_Joint5L")


def trained_robot(jm_dict, limits):
    """Joint map, limits and speeds of the robot the model was trained for: same joints, no limits beyond the model's
    own ranges, commands not slowed (the simulator applies the trained step per tick), no waiting, full closure."""
    m = copy.deepcopy(jm_dict)
    m.pop("max_speed", None)
    m.pop("base_still_while_gripping", None)
    m["clamp_targets_to_limits"] = False
    m["time_scaling"] = {"enabled": False}
    for f in m["fingers"].values():
        f["grip"] = f["closed"]
    lim = [limits[0]] + [(-10.0, 10.0)] * 3 + list(limits[4:])
    return m, lim, [0.0] + [100.0] * 5


def label_phases(rows, closing_min):
    """A `phase` per row of the recorded run (nothing is moved or re-timed):
        start     the arm goes from HOME to the start pose, the base waits (before the model runs)
        approach  the model runs, hand open
        close     the model has asked the hand to close (closure above the profile's fingers.closing_threshold)
        lift      from the first row in which the arm moves after the model has detected the grasp
    From `close` on the player keeps the base stopped (degree_playback_policy.BASE_STILL)."""
    out, lifting, prev = [], False, None
    for r in rows:
        cl = float(r["closure"]) if r["closure"] not in ("", "nan") else float("nan")
        arm = [float(r.get(f"sent_{k}", 0.0)) for k in JOINTS[1:4]]
        if r["policy_phase"] == "goto_start":
            ph = "start"
        elif not (cl > closing_min):
            ph, lifting = "approach", False
        else:
            if int(r["holding"]) and prev is not None and max(abs(a - b) for a, b in zip(arm, prev)) > 1e-3:
                lifting = True
            ph = "lift" if lifting else "close"
        prev = arm
        out.append(dict(r, phase=ph))
    return out


def run_pass(rep, a, kind, make_policy, limits, max_vel, base_lim, q_start_sim, goal0, jm, seconds, ref_rows=None,
             video=False):
    """One pass over all worlds. kind: trained | profile (teacher policy per world) or table (degree player per
    world). Returns {results, per, rows (world 0), trace (world 0), check (table pass, world 0), vid}."""
    env = rep.env
    n = rep.n
    env.q_stow[:] = torch.tensor(q_start_sim, dtype=torch.float32, device=env.dev)
    env.max_steps = int(round(seconds * float(rep.spec["rate_hz"])))
    rep.reset()
    pols = [make_policy(i) for i in range(n)]
    ctrls = [Controller(goal0, limits, max_vel, (), rep.period) for _ in range(n)]
    for c in ctrls:
        c.vmax, c.wmax, c.av, c.aw, c.hz = (base_lim[k] for k in ("max_v", "max_w", "acc_v", "acc_w", "send_hz"))
    flip = bool(rep.spec["kobuki_mount"]["flip"])
    vsign, yaw_off = (-1.0, math.pi) if flip else (1.0, 0.0)
    odom = np.zeros((n, 3))
    reads = {"r": env.sensors.read()}

    def integrate(r):
        dd = r["d_odom"].cpu().numpy().astype(np.float64)
        c, s = np.cos(odom[:, 2]), np.sin(odom[:, 2])
        odom[:, 0] += c * dd[:, 0] - s * dd[:, 1]
        odom[:, 1] += s * dd[:, 0] + c * dd[:, 1]
        odom[:, 2] = (odom[:, 2] + dd[:, 2] + math.pi) % (2 * math.pi) - math.pi

    integrate(reads["r"])
    full_torque = float(jm.m.get("finger_full_torque_nm", 1.8))

    def pmc_obs(i, t):
        r = reads["r"]
        q_hw = jm.arm_to_hw(r["q"][i].cpu().numpy()).tolist()
        frac = r["finger_frac"][i].cpu().numpy()
        arm_q = [jm.j1] + q_hw + (jm.f_open + frac * (jm.f_closed - jm.f_open)).tolist()
        load = (r["finger_load"][i].cpu().numpy() * 1.0 / full_torque).tolist()
        return {"t": t * rep.period, "arm_q": arm_q, "arm_q_goal": list(ctrls[i].goal), "arm_valid": [True] * 6,
                "gripper_load": load, "base_pose": [odom[i, 0], odom[i, 1], odom[i, 2] - yaw_off],
                "base_vel": [float(r["v"][i]) * vsign, float(r["w"][i])], "battery_v": 16.0}

    def rel0():
        b, st = env.base_pose()[0].cpu().numpy(), env.start_w[0].cpu().numpy()
        c0, s0 = math.cos(st[2]), math.sin(st[2])
        return [c0 * (b[0] - st[0]) + s0 * (b[1] - st[1]), -s0 * (b[0] - st[0]) + c0 * (b[1] - st[1]),
                (b[2] - st[2] + math.pi) % (2 * math.pi) - math.pi]

    res = {k: torch.zeros(n, dtype=torch.bool, device=rep.dev) for k in KEYS}
    reached = torch.zeros(n, dtype=torch.bool, device=rep.dev)
    touched = torch.zeros(n, dtype=torch.bool, device=rep.dev)
    min_reach = torch.full((n,), 1e3, device=rep.dev)
    alive = torch.ones(n, dtype=torch.bool, device=rep.dev)
    t_succ = np.full(n, np.nan)
    rows, vid, paused = [], [], np.zeros(n)
    dmax = env.arm_dmax.cpu().numpy()
    chk = {"safety_layer_change_deg": 0.0, "goal_diff_deg": np.zeros(6), "path_diff_m": 0.0, "yaw_diff_deg": 0.0,
           "hold_fingers_deg": []}
    for t in range(env.max_steps):
        acts = np.zeros((n, 6))
        al = alive.cpu().numpy()
        for i in range(n):
            if not al[i]:
                continue
            o = pmc_obs(i, t)
            k_before = getattr(pols[i], "k", None)
            act = pols[i].act(o)
            if kind != "table":
                paused[i] += int(pols[i].paused_since is not None)
            if act.get("arm_q") is None:
                act = dict(act, arm_q=list(ctrls[i].goal))
            goal, (v_o, w_o) = ctrls[i].act(act)
            q_s = jm.arm_to_sim(goal[1:4])
            act6 = np.zeros(6)
            act6[2:5] = (q_s - env.arm_goal[i, :3].cpu().numpy()) / dmax
            act6[5] = (float(np.mean(jm.finger_frac(goal[4:6]))) - float(env.closure[i])) / 0.25
            v_m = v_o * vsign * rep.gain[i, 0]
            act6[0] = v_m / env.max_v if v_m < 0 else v_m / env.v_back
            act6[1] = w_o * rep.gain[i, 1] / env.max_w
            acts[i] = np.clip(act6, -1, 1)
            if i != 0:
                continue
            rel = rel0()
            if kind == "table":
                chk["safety_layer_change_deg"] = max(chk["safety_layer_change_deg"],
                                                     float(np.max(np.abs(np.degrees(np.array(goal) - np.array(act["arm_q"]))))))
                if pols[0].phase == "play" and pols[0].k == k_before + 1 and ref_rows and k_before < len(ref_rows):
                    rr = ref_rows[k_before]
                    chk["goal_diff_deg"] = np.maximum(chk["goal_diff_deg"], np.abs(np.degrees(
                        np.array(goal) - np.array([float(rr[f"sent_{k}"]) for k in JOINTS]))))
                    chk["path_diff_m"] = max(chk["path_diff_m"], math.hypot(rel[0] - float(rr["exp_odom_x"]),
                                                                           rel[1] - float(rr["exp_odom_y"])))
                    chk["yaw_diff_deg"] = max(chk["yaw_diff_deg"], abs((math.degrees(rel[2]) - float(rr["exp_odom_yaw_deg"]) + 180) % 360 - 180))
                continue
            cm = pols[0].cmd or {}
            rows.append({"t": round(t * rep.period, 2), **{f"arm_{k}": round(float(v), 5) for k, v in zip(JOINTS, act["arm_q"])},
                         "v": round(float(act["base_vel"][0]), 5), "w": round(float(act["base_vel"][1]), 5),
                         **{f"sent_{k}": round(float(v), 5) for k, v in zip(JOINTS, goal)},
                         "exp_odom_x": round(rel[0], 4), "exp_odom_y": round(rel[1], 4),
                         "exp_odom_yaw_deg": round(math.degrees(rel[2]), 2),
                         "bottle_in_hand_sim": int(bool(env.touches()[0].all())),
                         "policy_phase": pols[0].phase if pols[0].paused_since is None else "paused",
                         "paused": int(pols[0].paused_since is not None),
                         "pause_cause": "+".join(pols[0].pause_cause) if pols[0].paused_since is not None else "",
                         "zone": cm.get("zone", ""), "reach_cm": round(100 * cm.get("reach_distance", float("nan")), 1),
                         "closure": round(cm.get("closure", float("nan")), 3), "holding": int(bool(cm.get("holding", False)))})
            if video:
                fr_ = env.cam["frame"]
                gb, ga = pols[0].rt.gates(cm.get("reach_distance", 1.0)) if cm else (np.nan, np.nan)
                vid.append({"qpos": env.d.qpos[0:1].cpu().numpy().copy(), "goal": env.goal[0:1].cpu().numpy().copy(),
                            "base": env.base_pose()[0:1].cpu().numpy().copy(),
                            "depth": fr_["depth"][0:1].cpu().numpy().copy(), "mask": fr_["mask"][0:1].cpu().numpy().copy(),
                            "map": None, "route": np.array([cm.get("route_b", [0.0, 0.0, 0.0])]),
                            "d_gate": np.array([cm.get("reach_distance", np.nan)]),
                            "d_true": env.reach_dist()[0:1].cpu().numpy(), "mb": np.array([gb]), "ma": np.array([ga]),
                            "held": env.touches()[0:1].all(-1).cpu().numpy(), "a": acts[0:1].copy(),
                            "alive": alive[0:1].cpu().numpy().copy()})
        outp = env.step(torch.tensor(acts, dtype=torch.float32, device=rep.dev))
        reads["r"] = env.sensors.read()
        integrate(reads["r"])
        if al[0] and bool(env.touches()[0].all()):
            f = reads["r"]["finger_frac"][0].cpu().numpy()
            chk["hold_fingers_deg"].append(np.degrees(jm.f_open + f * (jm.f_closed - jm.f_open)).tolist())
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
    results = {"worlds": n, **{k: int(v.sum()) for k, v in per.items()}, "measured_scene": outcome_text(per),
               "time_to_success_s_measured": None if np.isnan(t_succ[0]) else float(t_succ[0]),
               "both_fingers_touched": int(touched.sum()), "both_fingers_touched_measured": bool(touched[0]),
               "min_reach_cm_measured": round(100 * float(min_reach[0]), 1),
               "paused_s_measured": float(paused[0] * rep.period) if kind != "table" else None}
    hf = chk.pop("hold_fingers_deg")
    chk = {"safety_layer_change_deg": round(chk["safety_layer_change_deg"], 3),
           "max_joint_goal_difference_deg": {k: round(float(v), 3) for k, v in zip(JOINTS, chk["goal_diff_deg"])},
           "max_base_path_difference_m": round(chk["path_diff_m"], 4), "max_base_yaw_difference_deg": round(chk["yaw_diff_deg"], 2),
           "final_odometry": dict(zip(("x_m", "y_m", "yaw_deg"), (round(rel0()[0], 4), round(rel0()[1], 4), round(math.degrees(rel0()[2]), 2)))),
           "simulated_finger_angle_while_holding_deg": [round(float(x), 2) for x in np.median(np.array(hf), 0)] if hf else None}
    print(kind, json.dumps(results), flush=True)
    return {"results": results, "per": per, "rows": rows, "trace": getattr(pols[0], "trace", None), "check": chk, "vid": vid}


def how_to_run(out, name, table, meta, rep_json, checks, limits_mode, ok, clamp_today, hold=None):
    rel = lambda p: "~/" + str(Path(p).resolve().relative_to(Path.home()))
    dur = int(math.ceil(meta["duration_s"] + 4))
    pol, tab = rel(ROOT / "deploy" / "pmc" / "degree_playback_policy.py"), rel(table)
    blocks = [k for k in checks if k["kind"] == "controller stricter"]
    L = [f"# {name}: degree table for Patrick", "",
         f"Made by `deploy/pmc/scene_to_robot.py` from `{meta['scene']}` and the robot profile "
         f"`{meta['profile']}`. The table is the model's own run on that robot in simulation; nothing was edited afterwards.", ""]
    if hold:
        L += [f"**DO NOT RUN (robot profile `do_not_run`): {hold}**", ""]
    if not ok:
        L += ["**DO NOT RUN: in simulation the measured scene did not end in a lifted bottle "
              f"({rep_json['passes']['profile']['measured_scene']}; table replay: {rep_json['passes']['table']['measured_scene']}).**", ""]
    if limits_mode == "profile" and blocks:
        L += ["**Before running: the controller's `config.py` is stricter than the profile:**", ""]
        L += [f"- {b['item']}: profile {b['profile']}, controller {b['controller']}" for b in blocks]
        L += ["", f"With today's `config.py` the player would clamp {clamp_today} table values. Change `config.py` "
              "first (or make the table with `--limits strictest`).", ""]
    ph = meta["phases_s"]
    L += ["| File | What it is |", "|---|---|",
          f"| `commands_deg.csv` | **the input for the robot**: {meta['rows']} rows, one per 0.1 s ({meta['duration_s']} s): "
          + ", ".join(f"{k} {v[0]:.1f}-{v[1]:.1f} s" for k, v in ph.items()) + " |",
          "| `ADAPTATION_REPORT.md` | what the model asked, what the robot received, verdict per joint and for the base |",
          "| `report.json` | simulation outcomes per world for the three passes |",
          "| `replica.mp4` | the simulated run the table was recorded from |",
          "| `robot_profile_used.yaml` | the robot profile this table was made with |", "",
          "Columns: `t_s`; `Joint1_deg` ... `Joint5L_deg` absolute angles in degrees (controller convention); `v_mps` "
          "Kobuki speed, **negative = toward the camera / bottle**; `w_degps` turn rate, + = left; `exp_x_m`, `exp_y_m`, "
          "`exp_yaw_deg` odometry of the simulated run (the player follows it); `zone`, `paused` (1 = the model was "
          "waiting for the robot); `phase` (start, approach, close, lift, hold; from `close` on the player keeps the base stopped).", "",
          "## Run (from `~/Desktop/PatrickMovementControllers`)", "", "Dry run, nothing moves:", "", "```bash",
          f"python3 deploy.py --policy {pol} --model {tab} --hz 10 --dry-run --duration {dur} --home-first", "```", "",
          "Arm only (the base does not move; the fingers close in the air):", "", "```bash",
          f"python3 deploy.py --policy {pol} --model {tab} --hz 10 --arm-only --duration {dur} --home-first", "```", "",
          "Arm and base:", "", "```bash",
          f"python3 deploy.py --policy {pol} --model {tab} --hz 10 --duration {dur} --home-first", "```", "",
          "Each run writes `degplay_<time>.csv` next to the table (commanded and measured angles in degrees, odometry).", "",
          "## Remake", "", "```bash", meta["command"], "```", ""]
    (out / "HOW_TO_RUN.md").write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--profile", default=None, help="robot profile (default configs/robot_profile_patrick.yaml)")
    ap.add_argument("--limits", default="strictest", choices=["strictest", "profile"])
    ap.add_argument("--name", default=None, help="output folder under runs/real/<scene>/ (default: profile, or profile_limits)")
    ap.add_argument("--export", default=None)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--sig-bottle", type=float, default=0.007)
    ap.add_argument("--sig-start", type=float, default=0.0)
    ap.add_argument("--sig-yaw", type=float, default=0.0)
    ap.add_argument("--gain-err", type=float, default=0.03)
    ap.add_argument("--seconds", type=float, default=60.0, help="simulated time limit per pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--force", action="store_true", help="run even if the scene check BLOCKs")
    a = ap.parse_args()
    a.elbow_limit = None
    t_start = time.time()
    prof = load_profile(a.profile)
    a.export = a.export or str(ROOT / prof.d["model"]["export"])
    scene = Path(a.scene).stem
    name = a.name or ("profile" if a.limits == "strictest" else "profile_limits")
    out = ROOT / "runs" / "real" / scene / name
    out.mkdir(parents=True, exist_ok=True)
    checks = prof.controller_check()
    print(f"robot profile {prof.path} against the controller's config.py:\n{check_text(checks)}")
    limits, max_vel, base_lim = prof.effective(a.limits)
    jm_dict = prof.joint_map()
    jm = JointMap(jm_dict)
    shutil.copyfile(prof.path, out / "robot_profile_used.yaml")

    rep = Replica(a)
    env = rep.env
    issues, plan = rep.check()
    for lvl, msg in issues:
        print(f"[{lvl}] {msg}")
    if any(l == "BLOCK" for l, _ in issues) and not a.force:
        raise SystemExit("scene check: BLOCK")
    plan["export"] = str(Path(a.export).resolve().relative_to(ROOT))
    plan["controller"] = {"name": "PatrickMovementControllers", "robot_profile": str(prof.path), "limits_mode": a.limits,
                          "limits": [list(x) for x in limits], "max_vel": list(max_vel), "joint_map": jm_dict, "arm": "real"}
    plan_path = out / "scene_plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))
    spec = rep.spec
    period = rep.period

    # ---- pass 1: the robot the model was trained for
    m_tr, lim_tr, vel_tr = trained_robot(jm_dict, limits)
    probe_tr = Policy(plan_path, joint_map=m_tr, log=False, limits=(lim_tr, vel_tr), mode="real", quiet=True)
    start_tr = probe_tr._arm_hw(probe_tr.start_sim, 0.0)
    base_tr = dict(base_lim, max_v=spec["command"]["max_v"], max_w=spec["command"]["max_w"],
                   acc_v=spec["command"]["accel_v"], acc_w=spec["command"]["accel_w"])
    P1 = run_pass(rep, a, "trained", lambda i: Policy(plan_path, joint_map=m_tr, log=False, limits=(lim_tr, vel_tr),
                                                     mode="real", quiet=True),
                  lim_tr, vel_tr, base_tr, probe_tr.start_sim, start_tr, JointMap(m_tr), a.seconds)

    # ---- pass 2: the robot of the profile (the arm starts at HOME)
    home_hw = jm_dict["home"]
    probe = Policy(plan_path, joint_map=jm_dict, log=False, limits=(limits, max_vel), mode="real", quiet=True)
    q_home_sim = jm.arm_to_sim(home_hw[1:4])
    goal_home = probe._clamped_hw(home_hw)
    P2 = run_pass(rep, a, "profile", lambda i: Policy(plan_path, joint_map=jm_dict, log=False, limits=(limits, max_vel),
                                                     mode="real", quiet=True, trace=(i == 0)),
                  limits, max_vel, base_lim, q_home_sim, goal_home, jm, a.seconds, video=not a.no_video)
    rows0 = label_phases(P2["rows"], jm_dict["closing_threshold"])
    with open(out / "commands_pmc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows0[0].keys()))
        w.writeheader()
        w.writerows(rows0)
    (out / "trace.json").write_text(json.dumps(P2["trace"]))

    # ---- the degree table: the recorded run of world 0, then the last pose held
    ok2 = P2["results"]["measured_scene"] == "SUCCESS"
    hold_s = float(prof.d["output"].get("hold_after_end_s", 2.0))
    last = rows0[-1]
    tail = [dict(last, t=str(round(float(last["t"]) + (k + 1) * period, 2)), v="0.0", w="0.0", paused="0",
                 phase="hold" if ok2 else last["phase"]) for k in range(int(round(hold_s / period)))]
    lim_d = C2D.limits_deg(limits)
    wmax_d = math.floor(math.degrees(base_lim["max_w"]) * 10 ** C2D.DEC) / 10 ** C2D.DEC
    table, moved, at_limit, speed_over = C2D.degree_rows(rows0 + tail, lim_d, max_vel, base_lim["max_v"], wmax_d, period)
    table_path = out / "commands_deg.csv"
    C2D.write_table(table, table_path)
    print(C2D.limit_table_text(table, lim_d, at_limit, moved, period))
    cfg = prof.controller_config()
    clamp_today = 0
    if cfg is not None:
        for r in table:
            clamp_today += sum(not (math.degrees(lo) - 0.02 <= float(r[f"{n}_deg"]) <= math.degrees(hi) + 0.02)
                               for n, (lo, hi) in zip(JOINTS, cfg["limits"]))
    phases = {}
    for r in table:
        p = phases.setdefault(r["phase"], [float(r["t_s"]), float(r["t_s"])])
        p[1] = float(r["t_s"])

    # ---- pass 3: the table through the robot-side player, every world
    dpp._controller = lambda: (limits, base_lim["max_v"], base_lim["max_w"])     # the same robot as pass 2
    dpp.TRACK = True
    dpp.print = lambda *x, **k: None                                             # 32 players: no console lines

    def player(i):
        with contextlib.redirect_stdout(io.StringIO()):
            p = dpp.Policy(str(table_path))
        p.flush = lambda: None                                                   # no robot log from the check
        return p
    P3 = run_pass(rep, a, "table", player, limits, max_vel, base_lim, q_home_sim, goal_home, jm,
                  len(table) * period + 3.0, ref_rows=rows0 + tail)
    ok3 = P3["results"]["measured_scene"] == "SUCCESS"

    passes = {"trained": P1["results"], "profile": P2["results"], "table": P3["results"]}
    arep = AR.build(P2["trace"], prof, jm, limits, max_vel, spec, a.limits, passes, rep.n)
    command = "scripts/py.sh deploy/pmc/scene_to_robot.py " + " ".join(sys.argv[1:])
    meta = {"scene": str(Path(a.scene)), "profile": str(prof.path.relative_to(ROOT)) if prof.path.is_relative_to(ROOT) else str(prof.path),
            "limits_mode": a.limits, "command": command, "rate_hz": spec["rate_hz"], "rows": len(table),
            "duration_s": round(len(table) * period, 1), "phases_s": phases,
            "do_not_run": prof.d.get("do_not_run"),
            "end_rule": f"the model's run of the measured scene ({P2['results']['measured_scene']}), then the last pose "
                        f"held {hold_s:g} s", "hand_edits": None,
            "joint_order": list(JOINTS), "limits_deg": {n: list(l) for n, l in zip(JOINTS, lim_d)},
            "max_speed_degps": {n: round(math.degrees(v), 2) for n, v in zip(JOINTS, max_vel)},
            "base_limits": {"v_mps": base_lim["max_v"], "w_degps": wmax_d},
            "values_moved_to_a_limit": moved, "rows_at_limit": at_limit,
            "largest_step_over_speed_cap_deg": {n: round(max(v, 0.0), 3) for n, v in speed_over.items()},
            "values_todays_controller_would_clamp": clamp_today,
            "first_row_deg": [float(table[0][f"{n}_deg"]) for n in JOINTS],
            "last_row_deg": [float(table[-1][f"{n}_deg"]) for n in JOINTS],
            "config_check": checks, "table_replay_world0": P3["check"],
            "simulated_finger_angle_while_holding_deg": P2["check"]["simulated_finger_angle_while_holding_deg"]}
    table_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1, default=float))
    c3 = P3["check"]
    info = [f"`commands_deg.csv`: {len(table)} rows, {meta['duration_s']} s; phases " + ", ".join(
                f"{k} {v[0]:.1f}-{v[1]:.1f} s" for k, v in phases.items()),
            "values moved to a limit when the table was written: " + str(sum(m["rows"] for m in moved.values()))
            + "; largest step above a joint's speed: " + f"{max(max(v, 0.0) for v in speed_over.values()):.3f} deg",
            f"replay through the player (measured scene): {P3['results']['measured_scene']}; the controller's safety layer "
            f"changed the played commands by at most {c3['safety_layer_change_deg']} deg; base path within "
            f"{100 * c3['max_base_path_difference_m']:.1f} cm and {c3['max_base_yaw_difference_deg']} deg of the recorded run",
            f"values today's config.py would clamp: {clamp_today}"]
    arep["table"] = {"rows": len(table), "duration_s": meta["duration_s"], "phases_s": phases, "replay": c3,
                     "values_todays_controller_would_clamp": clamp_today}
    arep.update(title=f"{scene} ({name})", config_check=checks, table_info=info)
    (out / "adaptation_report.json").write_text(json.dumps(arep, indent=1, default=float))
    (out / "ADAPTATION_REPORT.md").write_text(AR.markdown(arep, arep["title"], checks, info))
    report = {"scene": a.scene, "profile": str(prof.path), "limits_mode": a.limits, "issues": issues,
              "errors_assumed": {"bottle_std_m": a.sig_bottle, "start_std_m": a.sig_start, "start_yaw_std_deg": a.sig_yaw,
                                 "base_gain_err": a.gain_err},
              "results": passes, "per_world": per_world_table(rep, {"trained": P1["per"], "profile": P2["per"], "table": P3["per"]}),
              "seconds": round(time.time() - t_start, 1)}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    hold = prof.d.get("do_not_run")
    how_to_run(out, f"{scene} / {name}", table_path, meta, arep, checks, a.limits, ok2 and ok3, clamp_today, hold)
    if hold:
        print(f"\nDO NOT RUN this table on the robot (robot profile do_not_run): {hold}")
    vid = P2["vid"]
    rep.env = env = None
    torch.cuda.empty_cache()
    if vid:
        from cmrl.gen_render import GenRenderer
        from cmrl.gen_video import render_episode
        rd = GenRenderer(rep.G, 544, 544)
        lay0 = tuple(t[:1] for t in rep.lay)
        print(render_episode(rd, lay0, 0, vid, out / "replica.mp4", f"gen_teacher_s1 on the robot profile ({a.limits} limits)",
                             scene, "-", P2["results"]["measured_scene"], period))
    print(f"\noverall: {arep['overall']['verdict']}")
    for it in arep["joints"]:
        print(f"  {it['joint']:8s} {it['verdict']}" + ("" if not it["reasons"] else "  (" + "; ".join(it["reasons"]) + ")"))
    print(f"  {'base':8s} {arep['base']['verdict']}")
    print(out)


if __name__ == "__main__":
    main()
