"""Run the TD3 teacher's movements on Patrick without perception (docs/REAL_TEACHER_TEST.md).

Two modes, both on a scene measured by hand and prepared on the PC with deploy/teacher_replica.py:

    python3 deploy/hw/teacher_run.py playback runs/real/<scene>/commands.csv [--goto-start] [--yes] [--mock]
    python3 deploy/hw/teacher_run.py closed   runs/real/<scene>/scene_plan.json [--seconds 60] [--goto-start] [--mock]

playback  sends the replica's command file open loop: one row per 10 Hz tick (joint and finger targets, Kobuki v / w),
          interpolated to 50 Hz through patrick_robot's safety shield. Needs only numpy and patrick_robot.
closed    runs the teacher on the robot (deploy/cmrl_teacher_runtime.py): the measured scene from scene_plan.json,
          Kobuki odometry, joint encoders and finger loads every tick. Needs torch (CPU) and the export folder named
          in scene_plan.json (default exports/gen_teacher_s1).

Before moving: the joint limits in ../patrick_robot/config must be the ones the replica used (else regenerate it),
the arm must be at the replica's start pose (--goto-start moves it there slowly first), and you confirm that the
robot stands at the measured start and the area is clear. Patrick's safety shield still stops on bumper, cliff,
wheel drop, stale feedback and faults; keep the hardware e-stop in reach. Every run writes the patrick_robot run log
(logs/<UTC>_teacher_<mode>/samples.csv at 50 Hz) and policy_ticks.csv (10 Hz: commands, odometry from the start,
expected values of the replica) in the same folder.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / "patrick_robot"))
sys.path.insert(0, str(ROOT / "deploy"))

from patrick_adapter import ARM, FINGERS, HardwareMap, play_commands, run_blind  # noqa: E402

JOINTS = (*ARM, *FINGERS)


def rel_pose(p0, p1):
    c, s = math.cos(p0[2]), math.sin(p0[2])
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    return [c * dx + s * dy, -s * dx + c * dy, (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi]


def check_limits(cfg_limits: dict, used: dict) -> list[str]:
    bad = []
    for n, (lo, hi) in used.items():
        cur = cfg_limits.get(n)
        if cur is None or abs(cur[0] - lo) > 1e-4 or abs(cur[1] - hi) > 1e-4:
            bad.append(f"{n}: replica used [{lo:+.4f}, {hi:+.4f}], robot config has {cur}")
    return bad


def go_to_start(robot, start_hw: dict, goto: bool, tol: float = 0.05):
    st = robot.arm.state(fresh=True)
    err = {n: abs(st.q[n] - v) for n, v in start_hw.items() if n in ARM}
    worst = max(err.values())
    print("arm now:  ", {n: round(st.q[n], 3) for n in JOINTS})
    print("start pose:", {n: round(v, 3) for n, v in start_hw.items()})
    if worst <= tol:
        return
    if not goto:
        raise SystemExit(f"arm is {worst:.3f} rad from the start pose: pass --goto-start to move it there first")
    robot.move_to({n: start_hw[n] for n in ARM}, speed_scale=0.3, phase="goto_start")
    robot.move_to({n: start_hw[n] for n in FINGERS}, duration=1.0, tol=0.08, settle_timeout=1.0, phase="open_gripper")


def confirm(yes: bool, what: str):
    print(f"\n{what}")
    print("Robot at the measured start pose (position AND camera direction), area clear, e-stop in reach?")
    if yes:
        return
    if input("Type 'go' to start: ").strip().lower() != "go":
        raise SystemExit("not started")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["playback", "closed"])
    ap.add_argument("file", help="commands.csv (playback) or scene_plan.json (closed)")
    ap.add_argument("--export", default=None, help="closed: export folder (default: the one in scene_plan.json)")
    ap.add_argument("--seconds", type=float, default=60.0, help="closed: run length (the replica's episode is 60 s)")
    ap.add_argument("--goto-start", action="store_true", help="move the arm to the start pose first (slowly)")
    ap.add_argument("--yes", action="store_true", help="no confirmation prompt")
    ap.add_argument("--mock", action="store_true", help="patrick_robot mock hardware (PC test)")
    a = ap.parse_args()
    from patrick_robot.config import load_config
    from patrick_robot.robot import Robot, SafetyStop
    cfg = load_config()
    f = Path(a.file)
    if a.mode == "playback":
        meta = json.loads(f.with_suffix(".meta.json").read_text())
        rows = list(csv.DictReader(open(f)))
        export = ROOT / meta["export"]
        start_hw, used, clamped = meta["start_pose_hw"], meta["robot_limits_used"], meta["start_clamped"]
        exp_last = rows[-1]
        what = (f"PLAYBACK {f}: {len(rows)} ticks = {len(rows) / meta['rate_hz']:.1f} s; the replica's outcome on the "
                f"measured scene: {meta['outcome_measured_scene']}")
    else:
        plan = json.loads(f.read_text())
        export = Path(a.export) if a.export else ROOT / plan["export"]
        start_hw, used, clamped = plan["start_pose_hw"], plan["robot_limits_used"], plan["start_clamped"]
        exp_last = None
        what = f"CLOSED LOOP (teacher on odometry + encoders) on {f}, up to {a.seconds:.0f} s"
    spec = json.loads((export / "policy.json").read_text())
    hm = HardwareMap(cfg, spec)
    bad = check_limits(hm.limits, used)
    if bad:
        raise SystemExit("joint limits differ from the replica's; regenerate it with deploy/teacher_replica.py:\n  "
                         + "\n  ".join(bad))
    if clamped:
        print("[WARN] the start pose is clamped to the elbow limit (the teacher was trained from elbow 1.53 rad)")
    for fd in hm.audit():
        if fd.level != "ok":
            print(fd)
    tag = "teacher_playback" if a.mode == "playback" else "teacher_closed"
    ticks = []
    with Robot.connect(mock=a.mock, log_name=tag, cfg=cfg) as robot:
        go_to_start(robot, start_hw, a.goto_start)
        confirm(a.yes, what)
        odom0 = None

        def pose_now():
            b = robot.base.state()
            return [b.x, b.y, b.yaw]

        odom0 = pose_now()
        try:
            if a.mode == "playback":
                def on_step(t, r):
                    p = rel_pose(odom0, pose_now())
                    q = robot.arm_state.q
                    ticks.append({"t": round(t, 3), **{f"cmd_{n}": r[n] for n in JOINTS}, "kobuki_v": r["kobuki_v"],
                                  "kobuki_w": r["kobuki_w"], "odom_x": round(p[0], 4), "odom_y": round(p[1], 4),
                                  "odom_yaw_deg": round(math.degrees(p[2]), 2), "exp_odom_x": r["exp_odom_x"],
                                  "exp_odom_y": r["exp_odom_y"], "exp_odom_yaw_deg": r["exp_odom_yaw_deg"],
                                  **{f"q_{n}": round(q[n], 4) for n in JOINTS},
                                  **{f"exp_q_{n}": r[f"exp_q_{n}"] for n in ARM}, "zone_replica": r["zone"]})
                play_commands(robot, rows, float(meta["rate_hz"]), on_step=on_step)
            else:
                sys.path.insert(0, str(export))
                from cmrl_teacher_runtime import TeacherRuntime
                rt = TeacherRuntime(export, plan)

                def on_step(t, meas, cmd, tgt, base_cmd):
                    p = rel_pose(odom0, pose_now())
                    ticks.append({"t": round(t, 3), **{f"cmd_{n}": round(tgt[n], 4) for n in JOINTS},
                                  "kobuki_v": round(base_cmd[0], 4), "kobuki_w": round(base_cmd[1], 4),
                                  "odom_x": round(p[0], 4), "odom_y": round(p[1], 4),
                                  "odom_yaw_deg": round(math.degrees(p[2]), 2), "zone": cmd["zone"],
                                  "reach_cm": round(100 * cmd["reach_distance"], 1), "closure": round(cmd["closure"], 3),
                                  "holding_detected": int(cmd["holding"]),
                                  "finger_load_r": round(meas["finger_load"][0], 3),
                                  "finger_load_l": round(meas["finger_load"][1], 3),
                                  "bottle_b": [round(x, 3) for x in cmd["bottle_b"]],
                                  "route_b": [round(x, 3) for x in cmd["route_b"]]})
                    if len(ticks) % 10 == 0:
                        print(f"t {t:5.1f} s  zone {cmd['zone']:4s}  reach {100 * cmd['reach_distance']:5.1f} cm  "
                              f"v {base_cmd[0]:+.2f} w {base_cmd[1]:+.2f}  closure {cmd['closure']:.2f}  "
                              f"holding {cmd['holding']}")

                run_blind(robot, rt, hm, a.seconds, allow_clamped_start=clamped, on_step=on_step)
        except SafetyStop as e:
            print(f"SAFETY STOP: {e}")
        except KeyboardInterrupt:
            print("stopped by the operator")
        finally:
            try:
                robot.tick(robot.arm.target or {}, (0.0, 0.0), phase="teacher_stop")
            except SafetyStop:
                pass
            out = (robot.log.dir if robot.log else Path(".")) / "policy_ticks.csv"
            if ticks:
                with open(out, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(ticks[0].keys()))
                    w.writeheader()
                    w.writerows(ticks)
                print(f"policy ticks: {out}")
            p = rel_pose(odom0, pose_now())
            print(f"final odometry from the start: x {p[0]:+.3f} m  y {p[1]:+.3f} m  yaw {math.degrees(p[2]):+.1f} deg")
            if exp_last is not None:
                print(f"replica expected:              x {float(exp_last['exp_odom_x']):+.3f} m  "
                      f"y {float(exp_last['exp_odom_y']):+.3f} m  yaw {float(exp_last['exp_odom_yaw_deg']):+.1f} deg")


if __name__ == "__main__":
    main()
