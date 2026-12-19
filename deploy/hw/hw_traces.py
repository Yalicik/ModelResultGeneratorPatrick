"""Phase B recordings on Patrick for fitting the simulator (docs/HARDWARE_PROTOCOL.md). Every run writes a
patrick_robot run log (logs/<UTC>_<name>/samples.csv at 50 Hz: commanded and measured joints, base command and
odometry, loads, timing), which cmrl/sysid.py reads.

    scripts/py.sh deploy/hw/hw_traces.py base  --floor tile [--profiles all] [--no-prompt] [--mock]
    scripts/py.sh deploy/hw/hw_traces.py arm   [--joints shoulder_yaw,elbow_pitch,wrist_roll] [--loaded] [--mock]
    scripts/py.sh deploy/hw/hw_traces.py grasp --fill full [--hold 5] [--mock]

base   step, turn, arc and braking profiles at the policy's limits (camera-first = v < 0 in the CAD mount), plus a
       seeded policy-like sequence (10 Hz targets with the policy's slew) kept for held-out validation. The commands
       pass through patrick_robot's safety shield exactly as during a policy run. Needs ~1.5 m free space in the
       camera direction and ~1 m to the sides; the arm stays in the stow pose.
arm    per joint: small (0.05 rad) and large steps from the stow pose and back, and 10 Hz ramps at the policy's maximum joint speed
       (arm_delta_max per tick), interpolated to 50 Hz as during a policy run. `--loaded`: holding a bottle (label).
grasp  operator places the bottle between the open fingers, then: load-limited grip (patrick grip), 2 s hold, lift
       (elbow), 5 s hold, a shoulder-yaw swing while holding (inertial load), lower, open. Operator answers whether
       the bottle slipped; the answers go into events.jsonl.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent / "patrick_robot"))
sys.path.insert(0, str(ROOT / "deploy"))

STOW = {"shoulder_yaw": -1.9, "elbow_pitch": 1.40, "wrist_roll": 0.0}     # stow within today's hardware limits

BASE_PROFILES = {        # name: [(v m/s, w rad/s, seconds), ...]  (v < 0 = camera-first in the CAD mount)
    "cam_step_010": [(-0.10, 0.0, 2.0), (0.0, 0.0, 1.5)],
    "cam_step_025": [(-0.25, 0.0, 2.0), (0.0, 0.0, 1.5)],
    "bumper_step_005": [(0.05, 0.0, 2.0), (0.0, 0.0, 1.0)],
    "turn_050": [(0.0, 0.5, 2.0), (0.0, 0.0, 1.0)],
    "turn_100": [(0.0, 1.0, 2.0), (0.0, 0.0, 1.0)],
    "turn_100_neg": [(0.0, -1.0, 2.0), (0.0, 0.0, 1.0)],
    "arc": [(-0.20, 0.6, 2.5), (0.0, 0.0, 1.5)],
    "arc_saturating": [(-0.25, 1.0, 2.0), (0.0, 0.0, 1.5)],   # saturates a wheel in the simulation
}


def policy_like_sequence(seed: int, seconds: float = 12.0, rate: float = 10.0):
    """Piecewise policy-like commands (10 Hz targets, the policy's slew limits applied by the shield)."""
    rng = random.Random(seed)
    seq, t = [], 0.0
    while t < seconds:
        dur = rng.uniform(0.5, 2.0)
        v = rng.choice([-0.25, -0.18, -0.1, 0.0, 0.03])
        w = rng.choice([-0.8, -0.4, 0.0, 0.0, 0.4, 0.8])
        seq.append((v, w, dur))
        t += dur
    seq.append((0.0, 0.0, 1.5))
    return seq


def connect(a, name, use_arm=True, use_base=True):
    from patrick_robot.config import load_config
    from patrick_robot.robot import Robot
    cfg = load_config()
    return Robot.connect(mock=a.mock, use_arm=use_arm, use_base=use_base, log_name=name, cfg=cfg)


def prompt(a, msg):
    if not a.no_prompt and not a.mock:
        input(msg + " [Enter] ")


def run_base(a):
    names = list(BASE_PROFILES) if a.profiles == "all" else a.profiles.split(",")
    with connect(a, f"traces_base_{a.floor}") as r:
        r.move_to(STOW, speed_scale=0.5, phase="stow")
        for rep in range(a.repeats):
            for nm in names + ["policy_like_val"]:
                prof = BASE_PROFILES[nm] if nm in BASE_PROFILES else policy_like_sequence(1000 + rep)
                prompt(a, f"profile {nm} (rep {rep}): clear space in the driving direction?")
                r.event("profile", nm, rep=rep, floor=a.floor)
                for v, w, sec in prof:
                    t0 = time.monotonic()
                    while time.monotonic() - t0 < sec:
                        r.tick(r.arm.target if r.arm else None, (v, w), phase=f"{nm}#{rep}")


def run_arm(a):
    from patrick_adapter import HardwareMap  # noqa: F401  (import check: the adapter config must load)
    import json
    from patrick_robot.trajectory import TargetInterpolator
    spec = json.loads((ROOT / "exports" / a.policy / "policy.json").read_text())
    dmax = dict(zip(("shoulder_yaw", "elbow_pitch", "wrist_roll"), spec["command"]["arm_delta_max"]))
    rate = float(spec["rate_hz"])
    with connect(a, f"traces_arm{'_loaded' if a.loaded else ''}", use_base=False) as r:
        r.move_to(STOW, speed_scale=0.5, phase="stow")
        for j in a.joints.split(","):
            amp = a.amp if j != "elbow_pitch" else -abs(a.amp)          # elbow: away from its +1.40 limit
            for k in range(a.repeats):
                small = math.copysign(0.05, amp)          # below the rate limit: shows the delay and lag
                for tgt in (STOW[j] + small, STOW[j], STOW[j] + amp, STOW[j]):
                    r.event("profile", f"{j}_step", target=tgt)
                    t0 = time.monotonic()
                    while time.monotonic() - t0 < a.seconds:
                        r.tick({**r.arm.target, j: tgt}, phase=f"{j}_step#{k}")
                # policy-like ramp: target moves by dmax per 10 Hz tick to amp and back, interpolated to 50 Hz
                interp = TargetInterpolator(1.0 / rate)
                q = STOW[j]
                n_up = int(round(abs(amp) / dmax[j]))
                seq = [STOW[j] + math.copysign(dmax[j] * (i + 1), amp) for i in range(n_up)]
                seq += [seq[-1]] * 10 + list(reversed(seq[:-1])) + [STOW[j]] * 15
                r.event("profile", f"{j}_ramp", dmax=dmax[j])
                t_next = time.monotonic()
                interp.set({**r.arm.target}, t_next)
                for q in seq:
                    t_next += 1.0 / rate
                    interp.set({**r.arm.target, j: q}, time.monotonic())
                    while time.monotonic() < t_next:
                        r.tick(interp.at(time.monotonic()), phase=f"{j}_ramp#{k}")


def run_grasp(a):
    with connect(a, f"traces_grasp_{a.fill}", use_base=False) as r:
        r.move_to(STOW, speed_scale=0.5, phase="stow")
        r.gripper(0.0)
        prompt(a, f"place the {a.fill} bottle between the open fingers (upright, as at the table)")
        res = r.grip()
        r.event("grasp_result", "", **{k: (v if not isinstance(v, dict) else dict(v)) for k, v in res.items()})
        r.hold_for(2.0, phase="hold_low")
        up = {**r.arm.target, "elbow_pitch": STOW["elbow_pitch"] - 0.25}
        r.move_to(up, speed_scale=0.5, phase="lift")
        r.hold_for(a.hold, phase="hold_lifted")
        sw = {**r.arm.target, "shoulder_yaw": STOW["shoulder_yaw"] + 0.4}
        r.move_to(sw, speed_scale=1.0, phase="swing_out")
        r.move_to({**sw, "shoulder_yaw": STOW["shoulder_yaw"]}, speed_scale=1.0, phase="swing_back")
        r.hold_for(1.0, phase="hold_after_swing")
        if not a.mock and not a.no_prompt:
            ans = input("did the bottle slip or rotate in the fingers? (none / small / large / dropped) ").strip()
            r.event("operator_slip", ans, fill=a.fill)
        r.move_to({**r.arm.target, "elbow_pitch": STOW["elbow_pitch"]}, speed_scale=0.5, phase="lower")
        r.gripper(0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["base", "arm", "grasp"])
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-prompt", action="store_true")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--floor", default="unknown")
    ap.add_argument("--profiles", default="all")
    ap.add_argument("--joints", default="shoulder_yaw,elbow_pitch,wrist_roll")
    ap.add_argument("--amp", type=float, default=0.3)
    ap.add_argument("--seconds", type=float, default=1.5)
    ap.add_argument("--loaded", action="store_true")
    ap.add_argument("--policy", default="fwd2_vis_gated_s1", help="export whose arm_delta_max / rate the ramps use")
    ap.add_argument("--fill", default="full")
    ap.add_argument("--hold", type=float, default=5.0)
    a = ap.parse_args()
    {"base": run_base, "arm": run_arm, "grasp": run_grasp}[a.what](a)


if __name__ == "__main__":
    main()
