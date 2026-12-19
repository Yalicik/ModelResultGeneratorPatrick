"""Patrick hardware <-> cmrl runtime adapter (camera-forward and generalisation exports).

The exported runtimes (cmrl_cam_runtime.py, cmrl_gen_runtime.py) read and write the SIMULATION's conventions. The
patrick_robot package (../patrick_robot) reads and writes the HARDWARE's. This module is the only place where the two
meet, so every conversion is explicit and testable without the robot:

  * arm joints (shoulder_yaw, elbow_pitch, wrist_roll): q_sim = sign * (q_hw - zero). robot.yaml documents that the
    hardware convention equals the simulation's once calibrated, so the default is sign +1, zero 0; a measured
    deviation goes into robot.yaml / calibration.yaml under `cmrl_adapter: {joint_sign: {...}, joint_zero: {...}}`.
  * fingers: the simulation drives both fingers with the same angle, open -0.5585 rad -> closed 0.0 (mirrored joint
    axes). The hardware fingers are opposite-signed and have their own endpoints (robot.yaml gripper.open_rad /
    closed_rad: right -0.90 -> -0.35, left +0.90 -> +0.35). Each finger is mapped through its closure FRACTION,
    frac = (q - open) / (closed - open), in both directions. Without this map the runtime would average the two raw
    hardware angles (about 0 for an open gripper) and read the open gripper as fully closed.
  * finger load: simulation finger_load = |actuator force| / 1.0 N m (MJCF forcerange); hardware Present Load is a
    signed fraction of the servo's full torque (AX-18A: about 1.8 N m at 12 V, CONFIRM on the robot). load_sim =
    |load_hw| * stall_torque / 1.0. Without it the grasp detector (load > 0.3) could never fire: the hardware torque
    limit is 30 % of full torque.
  * base: the runtime's base_v / base_w already is the Kobuki command (it applies the kobuki_mount flip). The
    simulation's wheels saturate at 8.014 rad/s * 0.035 m = 0.28 m/s and scale v and w together when a wheel would
    exceed it; the real Kobuki allows ~0.7 m/s per wheel. With `match_sim_wheel_limit` (default true) the same
    scaling is applied here, so a combined drive-and-turn command moves the robot as it moved in training.

Checks before running (`audit()`, `check_start_pose()`): every simulation limit the policy relies on against the
hardware limit, and the trained start (stow) pose against the hardware joint limits. `run()` refuses to start when
the stow pose is outside the hardware limits unless `allow_clamped_start=True` (then the robot starts at the clamped
pose, a state the policy did not see in training: verify that case first with deploy/verify_patrick_path.py).

    import sys; sys.path.insert(0, "../patrick_robot")
    from patrick_robot.config import load_config
    from patrick_robot.robot import Robot
    from cmrl_gen_runtime import GenPolicyRuntime            # or cmrl_cam_runtime.PolicyRuntime
    from patrick_adapter import HardwareMap, run
    cfg = load_config()
    rt = GenPolicyRuntime("exports/<policy>")
    hm = HardwareMap(cfg, rt.spec)
    for f in hm.audit(): print(f)
    with Robot.connect(cfg=cfg, log_name="cmrl") as robot:
        run(robot, rt, hm, camera, seconds=60)               # camera.grab() -> {"depth", "bottle_mask", "calib", "t"}
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

ARM = ("shoulder_yaw", "elbow_pitch", "wrist_roll")
FINGERS = ("finger_right", "finger_left")
SIM_FINGER_FORCE_NM = 1.0          # MJCF finger actuator forcerange (robot/mjcf/patrick_final.xml)
AX18A_FULL_TORQUE_NM = 1.8         # Dynamixel AX-18A stall torque at 12 V (datasheet 18.3 kgf cm); CONFIRM
SIM_MAX_WHEEL_MPS = 8.01429 * 0.035   # cmrl/env.py max_wheel * wheel radius


def _hw_limits(cfg: dict) -> dict[str, tuple[float, float]]:
    lim = {cfg["dc_joint"]["name"]: tuple(cfg["dc_joint"]["limits_rad"])}
    lim.update({n: tuple(s["limits_rad"]) for n, s in cfg["servos"].items()})
    return lim


def _hw_speeds(cfg: dict) -> dict[str, float]:
    sp = {cfg["dc_joint"]["name"]: cfg["dc_joint"]["max_speed_rad_s"]}
    sp.update({n: s["max_speed_rad_s"] for n, s in cfg["servos"].items()})
    return sp


@dataclass
class Finding:
    level: str          # "BLOCK" (do not run), "WARN" (runs, behaviour differs from training), "ok"
    item: str
    sim: str
    hw: str
    note: str = ""

    def __str__(self):
        return f"[{self.level:5s}] {self.item}: sim {self.sim} | hw {self.hw}" + (f" -- {self.note}" if self.note else "")


class HardwareMap:
    def __init__(self, robot_cfg: dict, spec: dict, overrides: dict | None = None):
        self.cfg, self.spec = robot_cfg, spec
        a = dict(robot_cfg.get("cmrl_adapter", {}) or {})
        a.update(overrides or {})
        self.opt = a
        self.sign = {n: float(a.get("joint_sign", {}).get(n, 1.0)) for n in ARM}
        self.zero = {n: float(a.get("joint_zero", {}).get(n, 0.0)) for n in ARM}
        self.full_torque = float(a.get("finger_full_torque_nm", AX18A_FULL_TORQUE_NM))
        self.sim_force = float(a.get("sim_finger_force_nm", SIM_FINGER_FORCE_NM))
        self.match_wheel = bool(a.get("match_sim_wheel_limit", True))
        self.max_wheel = float(a.get("sim_max_wheel_mps", SIM_MAX_WHEEL_MPS))
        self.wheel_sep = float(robot_cfg["kobuki"]["wheel_separation"])
        g = robot_cfg["gripper"]
        self.hw_open = {n: float(g["open_rad"][n]) for n in FINGERS}
        self.hw_closed = {n: float(g["closed_rad"][n]) for n in FINGERS}
        c = spec["command"]
        self.sim_open, self.sim_closed = float(c["finger_open"]), float(c["finger_closed"])
        self.limits = _hw_limits(robot_cfg)
        self.speeds = _hw_speeds(robot_cfg)

    # ------------------------------------------------------------------ joints
    def arm_to_sim(self, q_hw: dict) -> list[float]:
        return [self.sign[n] * (float(q_hw[n]) - self.zero[n]) for n in ARM]

    def arm_to_hw(self, q_sim) -> dict[str, float]:
        return {n: self.zero[n] + float(q_sim[i]) / self.sign[n] for i, n in enumerate(ARM)}

    def dq_to_sim(self, dq_hw: dict) -> list[float]:
        return [self.sign[n] * float(dq_hw.get(n, 0.0)) for n in ARM]

    # ------------------------------------------------------------------ fingers
    def finger_frac_hw(self, n: str, q_hw: float) -> float:
        return (float(q_hw) - self.hw_open[n]) / (self.hw_closed[n] - self.hw_open[n])

    def finger_to_sim(self, n: str, q_hw: float) -> float:
        return self.sim_open + self.finger_frac_hw(n, q_hw) * (self.sim_closed - self.sim_open)

    def finger_to_hw(self, n: str, q_sim: float) -> float:
        frac = (float(q_sim) - self.sim_open) / (self.sim_closed - self.sim_open)
        return self.hw_open[n] + frac * (self.hw_closed[n] - self.hw_open[n])

    def closure_to_hw(self, closure: float) -> dict[str, float]:
        c = min(max(float(closure), 0.0), 1.0)
        return {n: self.hw_open[n] + c * (self.hw_closed[n] - self.hw_open[n]) for n in FINGERS}

    def load_to_sim(self, load_hw: float) -> float:
        return abs(float(load_hw)) * self.full_torque / self.sim_force

    # ------------------------------------------------------------------ measurements / commands
    def meas(self, arm_state, base_state, frame: dict) -> dict:
        """patrick_robot ArmState + BaseState + one camera frame -> the runtime's meas dict (sim conventions).
        frame: {"depth" (H, W) m, "bottle_mask" (H, W) bool, "calib" {fx, fy, cx, cy}} of the rectified LEFT image."""
        q, dq, load = arm_state.q, arm_state.dq, arm_state.load
        return {"depth": frame["depth"], "bottle_mask": frame["bottle_mask"], "calib": frame["calib"],
                "q": self.arm_to_sim(q), "dq": self.dq_to_sim(dq),
                "finger_q": [self.finger_to_sim(n, q[n]) for n in FINGERS],
                "finger_load": [self.load_to_sim(load.get(n, 0.0)) for n in FINGERS],
                "odom_pose": [float(base_state.x), float(base_state.y), float(base_state.yaw)],
                "base_v": float(base_state.v), "base_w": float(base_state.w)}

    def meas_blind(self, arm_state, base_state) -> dict:
        """As meas() without a camera frame (the teacher runtime without perception, cmrl_teacher_runtime.py)."""
        q, dq, load = arm_state.q, arm_state.dq, arm_state.load
        return {"q": self.arm_to_sim(q), "dq": self.dq_to_sim(dq),
                "finger_q": [self.finger_to_sim(n, q[n]) for n in FINGERS],
                "finger_load": [self.load_to_sim(load.get(n, 0.0)) for n in FINGERS],
                "odom_pose": [float(base_state.x), float(base_state.y), float(base_state.yaw)],
                "base_v": float(base_state.v), "base_w": float(base_state.w)}

    def wheel_limited(self, v: float, w: float) -> tuple[float, float]:
        if not self.match_wheel:
            return v, w
        m = max(abs(v - w * self.wheel_sep / 2), abs(v + w * self.wheel_sep / 2)) / self.max_wheel
        return (v / m, w / m) if m > 1.0 else (v, w)

    def command(self, cmd: dict) -> tuple[dict[str, float], tuple[float, float]]:
        """Runtime command dict -> (hardware joint targets incl. fingers, Kobuki (v, w))."""
        tgt = self.arm_to_hw([cmd["shoulder_yaw"], cmd["elbow_pitch"], cmd["wrist_roll"]])
        tgt.update({n: self.finger_to_hw(n, cmd[n]) for n in FINGERS})
        return tgt, self.wheel_limited(float(cmd["base_v"]), float(cmd["base_w"]))

    # ------------------------------------------------------------------ checks
    def start_pose_hw(self) -> dict[str, float]:
        sp = self.spec["start_pose"]
        q = self.arm_to_hw([sp["shoulder_yaw"], sp["elbow_pitch"], sp["wrist_roll"]])
        q.update(self.closure_to_hw(0.0 if sp.get("gripper", "open") == "open" else 1.0))
        return q

    def check_start_pose(self, margin: float = 0.0) -> list[str]:
        out = []
        for n, q in self.start_pose_hw().items():
            lo, hi = self.limits[n]
            if not (lo + margin <= q <= hi - margin):
                out.append(f"{n}: start pose {q:+.3f} rad outside hardware limits [{lo:+.3f}, {hi:+.3f}]")
        return out

    def audit(self) -> list[Finding]:
        """Static comparison of the policy's simulation limits with Patrick's configured limits."""
        c, k, F = self.spec["command"], self.cfg["kobuki"], []
        rate = float(self.spec["rate_hz"])
        lo, hi = c["arm_lo"], c["arm_hi"]
        for i, n in enumerate(ARM):
            hlo, hhi = self.limits[n]
            slo, shi = sorted((self.zero[n] + lo[i] / self.sign[n], self.zero[n] + hi[i] / self.sign[n]))
            lvl = "ok" if hlo <= slo and shi <= hhi else "WARN"
            F.append(Finding(lvl, f"{n} range", f"[{lo[i]:+.3f}, {hi[i]:+.3f}]", f"[{hlo:+.3f}, {hhi:+.3f}]",
                             "" if lvl == "ok" else "hardware clamps targets the policy may command"))
            v_sim = c["arm_delta_max"][i] * rate
            lvl = "ok" if v_sim <= self.speeds[n] + 1e-6 else "WARN"
            F.append(Finding(lvl, f"{n} speed", f"{v_sim:.2f} rad/s", f"{self.speeds[n]:.2f} rad/s"))
        for p in self.check_start_pose():
            F.append(Finding("BLOCK", "start pose", "trained stow pose", "hardware limits", p))
        for n in FINGERS:
            F.append(Finding("ok", f"{n} map", f"open {self.sim_open:+.3f} closed {self.sim_closed:+.3f}",
                             f"open {self.hw_open[n]:+.3f} closed {self.hw_closed[n]:+.3f}", "affine via closure fraction"))
            fs = abs(self.hw_closed[n] - self.hw_open[n]) * c.get("closure_delta_max", 0.25) * rate
            lvl = "ok" if fs <= self.speeds[n] + 1e-6 else "WARN"
            F.append(Finding(lvl, f"{n} speed", f"{fs:.2f} rad/s at full closure rate", f"{self.speeds[n]:.2f} rad/s"))
        tl = self.cfg["servos"]["finger_right"].get("torque_limit", 1023) / 1023
        pc = self.spec.get("perception", {})
        gl = pc.get("grasp_load")
        if gl is not None:
            reach = tl * self.full_torque / self.sim_force
            lvl = "ok" if reach > gl * 1.2 else "WARN"
            F.append(Finding(lvl, "grasp load", f"detector threshold {gl:.2f} (x {self.sim_force:.1f} N m)",
                             f"torque limit {tl:.0%} of {self.full_torque:.2f} N m = {reach:.2f} sim units",
                             "full-torque value is a datasheet number: measure it"))
            sim_max = self.sim_force
            F.append(Finding("WARN" if reach < 0.8 * sim_max else "ok", "grip force",
                             f"up to {sim_max:.2f} N m per finger", f"up to {tl * self.full_torque:.2f} N m per finger",
                             "a weaker real grip changes slip and hold: see the grasp tests in docs/HARDWARE_PROTOCOL.md"))
        for nm, sv, hv in (("max linear speed", c["max_v"], k["max_linear_speed"]),
                           ("max angular speed", c["max_w"], k["max_angular_speed"]),
                           ("linear accel", c["accel_v"], k["max_linear_accel"]),
                           ("angular accel", c["accel_w"], k["max_angular_accel"])):
            F.append(Finding("ok" if sv <= hv + 1e-9 else "WARN", nm, f"{sv}", f"{hv}",
                             "" if sv <= hv + 1e-9 else "hardware limits a command the policy uses"))
        F.append(Finding("ok" if self.match_wheel else "WARN", "wheel saturation",
                         f"{self.max_wheel:.3f} m/s per wheel (v and w scaled together)",
                         "Kobuki ~0.7 m/s per wheel", "matched in software" if self.match_wheel else
                         "not matched: combined drive + turn commands move faster than in training"))
        F.append(Finding("ok" if abs(float(self.cfg["rates"]["policy_hz"]) - rate) < 1e-9 else "WARN", "policy rate",
                         f"{rate} Hz", f"{self.cfg['rates']['policy_hz']} Hz"))
        for n in ARM:
            unmeasured = not (self.cfg["servos"].get(n, {}).get("measured", False) if n != self.cfg["dc_joint"]["name"]
                              else self.cfg["dc_joint"]["encoder"].get("measured", False))
            if unmeasured:
                F.append(Finding("WARN", f"{n} calibration", "CAD zero", "measured: false",
                                 "zero / sign / scale not verified: run the joint checks in docs/HARDWARE_PROTOCOL.md"))
        return F


# ---------------------------------------------------------------------------------------------- run loop
@dataclass
class RunStats:
    policy_steps: int = 0
    stale_frames: int = 0
    supervisor_holds: int = 0
    infer_ms: list = field(default_factory=list)
    frame_age_ms: list = field(default_factory=list)


def run(robot, runtime, hm: HardwareMap, camera, seconds: float, supervisor=None, max_frame_age_s: float = 0.15,
        allow_clamped_start: bool = False, log=print) -> RunStats:
    """Policy at its rate (10 Hz), patrick_robot's tick (safety shield, 50 Hz interpolation) in between.
    camera.grab() -> {"depth", "bottle_mask", "calib", "t" (time.monotonic() of the exposure)} or None.
    supervisor (optional): deploy/cmrl_supervisor.RuntimeSupervisor(runtime); it is installed as the runtime's
    action filter (applied before the runtime integrates its targets). A frame older than max_frame_age_s stops the
    base and holds the arm for that tick (the runtime is not stepped)."""
    from patrick_robot.trajectory import TargetInterpolator   # patrick_robot must be importable
    probs = hm.check_start_pose()
    if probs and not allow_clamped_start:
        raise RuntimeError("start pose outside hardware limits (see HardwareMap.audit()):\n  " + "\n  ".join(probs))
    period = 1.0 / float(hm.spec["rate_hz"])
    interp = TargetInterpolator(period)
    st = RunStats()
    frame = camera.grab()
    if frame is None:
        raise RuntimeError("no camera frame")
    robot.tick({}, (0.0, 0.0), phase="cmrl_reset")
    meas0 = hm.meas(robot.arm_state, robot.base.state(), frame)
    meas0["q_goal"] = list(meas0["q"])
    runtime.reset(meas0)
    if supervisor is not None:
        runtime.action_filter = supervisor
    t0 = t_next = time.monotonic()
    base_cmd, hold = (0.0, 0.0), False
    hold_target = {n: robot.arm.target.get(n, robot.arm_state.q[n]) for n in (*ARM, *FINGERS)}
    log(f"cmrl run: {seconds} s at {1 / period:.0f} Hz")
    while time.monotonic() - t0 < seconds:
        now = time.monotonic()
        if now >= t_next:
            t_next += period
            frame = camera.grab() or frame
            age = now - float(frame.get("t", now))
            st.frame_age_ms.append(age * 1000)
            if age > max_frame_age_s:
                st.stale_frames += 1
                base_cmd, hold = (0.0, 0.0), True
            else:
                meas = hm.meas(robot.arm_state, robot.base.state(), frame)
                ti = time.perf_counter()
                cmd = runtime.step(meas)
                st.infer_ms.append((time.perf_counter() - ti) * 1000)
                hold = False
                if supervisor is not None and supervisor.last is not None:
                    st.supervisor_holds += int(bool(supervisor.last.get("hold")) or bool(supervisor.last.get("reacquire")))
                    if supervisor.last.get("aborted"):
                        log(f"supervisor safe abort: {supervisor.last.get('abort_reason')}")
                        robot.tick(hold_target, (0.0, 0.0), phase="cmrl_abort")
                        break
                tgt, base_cmd = hm.command(cmd)
                interp.set(tgt, now)
                hold_target = tgt
                st.policy_steps += 1
        arm_t = hold_target if hold else (interp.at(time.monotonic()) or hold_target)
        robot.tick(arm_t, base_cmd, phase="cmrl")
    robot.tick(hold_target, (0.0, 0.0), phase="cmrl_end")
    return st


def _brake(robot, hold_target: dict, phase: str, timeout: float = 1.5) -> None:
    """Base command to zero through the shield's deceleration limit (one tick is not enough), arm holding."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        robot.tick(hold_target, (0.0, 0.0), phase=phase)
        if abs(robot.base_cmd[0]) < 1e-3 and abs(robot.base_cmd[1]) < 1e-3:
            break


def run_blind(robot, runtime, hm: HardwareMap, seconds: float, allow_clamped_start: bool = False, on_step=None,
              log=print) -> RunStats:
    """Closed loop without a camera (cmrl_teacher_runtime.TeacherRuntime): the policy at 10 Hz from the robot's own
    sensors and the measured scene, patrick_robot's tick (safety shield, 50 Hz interpolation) in between.
    on_step(t, meas, cmd, targets_hw, base_cmd) is called every policy tick (logging). Stops early once the runtime
    reports `done` (not used by the teacher) or after `seconds`."""
    from patrick_robot.trajectory import TargetInterpolator
    probs = hm.check_start_pose()
    if probs and not allow_clamped_start:
        raise RuntimeError("start pose outside hardware limits (see HardwareMap.audit()):\n  " + "\n  ".join(probs))
    period = 1.0 / float(hm.spec["rate_hz"])
    interp = TargetInterpolator(period)
    st = RunStats()
    robot.tick({}, (0.0, 0.0), phase="cmrl_reset")
    meas0 = hm.meas_blind(robot.arm_state, robot.base.state())
    meas0["q_goal"] = list(meas0["q"])
    runtime.reset(meas0)
    t0 = t_next = time.monotonic()
    base_cmd = (0.0, 0.0)
    hold_target = {n: robot.arm.target.get(n, robot.arm_state.q[n]) for n in (*ARM, *FINGERS)}
    log(f"cmrl blind run: {seconds} s at {1 / period:.0f} Hz")
    while time.monotonic() - t0 < seconds:
        now = time.monotonic()
        if now >= t_next:
            t_next += period
            meas = hm.meas_blind(robot.arm_state, robot.base.state())
            ti = time.perf_counter()
            cmd = runtime.step(meas)
            st.infer_ms.append((time.perf_counter() - ti) * 1000)
            tgt, base_cmd = hm.command(cmd)
            interp.set(tgt, now)
            hold_target = tgt
            st.policy_steps += 1
            if on_step is not None:
                on_step(now - t0, meas, cmd, tgt, base_cmd)
        robot.tick(interp.at(time.monotonic()) or hold_target, base_cmd, phase="cmrl_blind")
    _brake(robot, hold_target, "cmrl_end")
    return st


def play_commands(robot, rows: list[dict], rate_hz: float, log=print, on_step=None) -> int:
    """Open-loop playback of a command file (deploy/teacher_replica.py commands.csv, HARDWARE units): every row is
    one policy tick (joint and finger targets, Kobuki v / w), interpolated to patrick_robot's 50 Hz tick through
    the safety shield exactly like the closed loop. After the last row the base stops and the arm holds."""
    from patrick_robot.trajectory import TargetInterpolator
    period = 1.0 / float(rate_hz)
    interp = TargetInterpolator(period)
    names = (*ARM, *FINGERS)
    robot.tick({}, (0.0, 0.0), phase="play_reset")
    t0 = time.monotonic()
    hold_target = {n: robot.arm.target.get(n, robot.arm_state.q[n]) for n in names}
    log(f"playback: {len(rows)} rows at {rate_hz:.0f} Hz ({len(rows) * period:.1f} s)")
    k, base_cmd = 0, (0.0, 0.0)
    while time.monotonic() - t0 < len(rows) * period:
        now = time.monotonic()
        if k < len(rows) and now - t0 >= k * period:
            r = rows[k]
            tgt = {n: float(r[n]) for n in names}
            base_cmd = (float(r["kobuki_v"]), float(r["kobuki_w"]))
            interp.set(tgt, now)
            hold_target = tgt
            if on_step is not None:
                on_step(now - t0, r)
            k += 1
        robot.tick(interp.at(time.monotonic()) or hold_target, base_cmd, phase="playback")
    _brake(robot, hold_target, "playback_end")
    return k


def main():
    """Print the adapter audit for an export against Patrick's config:
        scripts/py.sh deploy/patrick_adapter.py exports/<policy> [--elbow-limit 1.5708]"""
    import argparse
    import json
    import sys
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--elbow-limit", type=float, default=None, help="evaluate with this elbow soft limit (+-)")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "patrick_robot"))
    from patrick_robot.config import load_config
    cfg = load_config()
    if a.elbow_limit:
        cfg["servos"]["elbow_pitch"]["limits_rad"] = [-a.elbow_limit, a.elbow_limit]
    spec = json.loads((Path(a.export) / "policy.json").read_text())
    hm = HardwareMap(cfg, spec)
    F = hm.audit()
    for f in F:
        print(f)
    print("start pose (hardware convention):", {k: round(v, 4) for k, v in hm.start_pose_hw().items()})
    sys.exit(1 if any(f.level == "BLOCK" for f in F) else 0)


if __name__ == "__main__":
    main()
