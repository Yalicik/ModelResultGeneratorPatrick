"""The TD3 teacher without perception as a PatrickMovementControllers policy (~/Desktop/PatrickMovementControllers).

    cd ~/Desktop/PatrickMovementControllers
    python3 deploy.py --policy <ChangingModesRL>/deploy/pmc/teacher_policy.py \
                      --model <ChangingModesRL>/runs/real/<scene>/scene_plan.json --hz 10 --dry-run

--model is the scene plan written by deploy/teacher_replica.py (the measured scene). Run at --hz 10 (training rate).
The joint map is deploy/pmc/joint_map.yaml (or the file in $CMRL_PMC_MAP); it is generated from the robot profile
configs/robot_profile_patrick.yaml (deploy/pmc/robot_profile.py), the one place where robot facts are changed.

Robot profile in the loop (joint map keys `max_speed`, fingers `grip`, time_scaling `max_lag_finger_rad`,
`base_still_while_gripping`; all optional, without them the policy behaves as before 2026-12-16):
  * the command of every joint moves toward the model's target at most at the profile's speed (fingers: open -> grip
    in fingers.closing_time_s), so the stream sent to the robot is already what the robot is allowed to do;
  * the model's hand closure 1.0 ends at the fingers' `grip` angle instead of fully closed;
  * the model WAITS (it is not stepped, the base stops) while an arm joint is behind its target or the finger command
    has not reached the model's finger target yet. Slow fingers and "lift only after the grasp" follow from that;
  * `fingers_before_arm`: while the hand is closing / closed, the fingers execute a model step first and the arm
    command holds until the finger command has arrived (the lift cannot start while the fingers still move);
  * the base gets no motion command while the model's closure is above `closing_threshold`, if the profile says so.
With `trace` on, every tick records what the model asked and what was sent (deploy/pmc/adaptation_report.py).

Per tick (deploy.py calls act(obs) at 10 Hz):
  1. obs (hardware joints Joint1..Joint5L, gripper load, Kobuki odometry) -> the teacher runtime's measurement in
     simulation conventions (joint map, finger closure fraction, load in simulated N m);
  2. the teacher runtime (deploy/cmrl_teacher_runtime.py) -> absolute arm targets, closure, Kobuki (v, w);
  3. back to hardware: arm_q (6, Joint1 held at 45 deg), base_vel [v, w] with the simulation's wheel saturation.
The controller's safety layer (joint limits, joint speed caps, base acceleration, watchdog) applies afterwards.

Arm modes (joint_map.yaml `arm`):
  real     the arm follows the teacher. First the arm is driven to the teacher's start (stow) pose, clamped to the
           joint limits; the base waits. Time scaling: while a joint lags its target by more than max_lag_rad
           (the real shoulder is 0.12 rad/s, the teacher's 0.8 rad/s), the teacher pauses and the base stops.
  virtual  the arm holds still; the teacher sees a simulated arm that follows its own targets at the trained speeds
           (base test: the base drives as in simulation). Forced while the joint map is not verified.
Fingers whose servo does not answer (arm_valid False) stay frozen; then no grasp is detected.

Each run writes runs/real/<scene>/pmc_<time>.csv next to the scene plan: every tick's mode / phase, paused flag,
the teacher's zone, reach distance, closure, grasp detection, the commands sent and the odometry.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
ARM_SIM = ("shoulder_yaw", "elbow_pitch", "wrist_roll")
HW_ARM = ("Joint2", "Joint3", "Joint4")
HW_FINGERS = ("Joint5R", "Joint5L")
JOINTS = ("Joint1",) + HW_ARM + HW_FINGERS
SIM_FINGER_FORCE_NM = 1.0
SIM_MAX_WHEEL_MPS = 8.01429 * 0.035

# PatrickMovementControllers config.py (2026-12-14), used only if patrick_control is not importable (replica, tests)
DEFAULT_LIMITS = [(math.pi / 4, math.pi / 4), (-1.48, 1.48), (1.53, 3.28), (0.16, 3.89), (-0.93, -0.30), (0.30, 0.93)]
DEFAULT_MAX_VEL = [0.0, 0.12, 0.6, 0.8, 1.5, 1.5]


def controller_limits():
    try:
        from patrick_control import config
        return [tuple(x) for x in config.JOINT_LIMITS], list(config.JOINT_MAX_VEL)
    except ImportError:
        return DEFAULT_LIMITS, DEFAULT_MAX_VEL


class JointMap:
    """Teacher (simulation) arm joints <-> the controller's Joint2..Joint4:  hw = offset + sign * sim.

    Each of Joint2, Joint3, Joint4 is either mapped to one simulation joint ({sim, sign, offset}) or held at a fixed
    hardware angle ({hold: rad}). A simulation joint that no hardware joint drives is fixed at `sim_fixed[name]`
    (default 0): the teacher's target for it is clamped to that value and its measurement reads that value."""

    def __init__(self, m: dict):
        self.m = m
        J = m["joints"]
        fixed = m.get("sim_fixed") or {}
        self.hw_sim = [ARM_SIM.index(J[n]["sim"]) if "sim" in J[n] else None for n in HW_ARM]   # hw k -> sim index
        self.sign = np.array([float(J[n].get("sign", 1.0)) for n in HW_ARM])
        self.offset = np.array([float(J[n].get("offset", 0.0)) for n in HW_ARM])
        self.hold = np.array([float(J[n].get("hold", 0.0)) for n in HW_ARM])
        mapped = [j for j in self.hw_sim if j is not None]
        assert len(set(mapped)) == len(mapped), "joint_map: a simulation joint is mapped twice"
        self.sim_hw = [self.hw_sim.index(j) if j in self.hw_sim else None for j in range(3)]    # sim j -> hw index
        self.sim_fixed = np.array([float(fixed.get(n, 0.0)) for n in ARM_SIM])
        F = m["fingers"]
        self.f_open = np.array([F[n]["open"] for n in HW_FINGERS], float)
        self.f_closed = np.array([F[n]["closed"] for n in HW_FINGERS], float)     # fingers together (= sim closed)
        self.f_grip = np.array([F[n].get("grip", F[n]["closed"]) for n in HW_FINGERS], float)   # command at closure 1
        self.j1 = float(m["joint1_hold"])

    def arm_to_sim(self, q_hw3):
        q_hw3 = np.asarray(q_hw3, float)
        return np.array([self.sim_fixed[j] if k is None else (q_hw3[k] - self.offset[k]) / self.sign[k]
                         for j, k in enumerate(self.sim_hw)])

    def arm_to_hw(self, q_sim3):
        q_sim3 = np.asarray(q_sim3, float)
        return np.array([self.hold[k] if j is None else self.offset[k] + self.sign[k] * q_sim3[j]
                         for k, j in enumerate(self.hw_sim)])

    def finger_frac(self, f_hw2):
        return (np.asarray(f_hw2, float) - self.f_open) / (self.f_closed - self.f_open)

    def closure_to_hw(self, c):
        """The model's hand closure command (0 open .. 1 closed) -> finger command; 1 ends at the `grip` angle."""
        c = min(max(float(c), 0.0), 1.0)
        return self.f_open + c * (self.f_grip - self.f_open)

    def closure_of(self, f_hw2):
        """Finger command -> the model's closure scale (0 open .. 1 = the grip angle)."""
        return (np.asarray(f_hw2, float) - self.f_open) / (self.f_grip - self.f_open)

    def limits_sim(self, limits):
        """Hardware limits of Joint2..4 in simulation coordinates (lo, hi) arrays; a simulation joint without a
        hardware joint has lo = hi = its fixed value."""
        lo, hi = self.sim_fixed.copy(), self.sim_fixed.copy()
        for j, k in enumerate(self.sim_hw):
            if k is not None:
                a, b = ((limits[k + 1][i] - self.offset[k]) / self.sign[k] for i in (0, 1))
                lo[j], hi[j] = min(a, b), max(a, b)
        return lo, hi


def load_map(path=None) -> dict:
    p = Path(path or os.environ.get("CMRL_PMC_MAP") or Path(__file__).with_name("joint_map.yaml"))
    return yaml.safe_load(p.read_text())


class Policy:
    def __init__(self, model_path, joint_map: dict | None = None, log: bool = True, limits=None, clock=None,
                 mode: str | None = None, quiet: bool = False, trace: bool = False):
        if model_path is None:
            raise SystemExit("teacher_policy: pass --model runs/real/<scene>/scene_plan.json")
        self.plan_path = Path(model_path)
        self.plan = json.loads(self.plan_path.read_text())
        export = ROOT / self.plan["export"]
        if str(export) not in sys.path:
            sys.path.insert(0, str(export))
        from cmrl_teacher_runtime import TeacherRuntime
        self.rt = TeacherRuntime(export, self.plan)
        self.spec = self.rt.spec
        m = joint_map if joint_map is not None else load_map()
        self.jm = JointMap(m)
        allow = os.environ.get("CMRL_PMC_ALLOW_UNVERIFIED") == "1"
        self.mode = m.get("arm", "real") if (m.get("verified") or allow) else "virtual"
        if mode is not None:                           # explicit choice (simulation replica)
            self.mode = mode
        elif not m.get("verified") and not quiet:
            print(f"[teacher_policy] joint map NOT verified -> arm mode '{self.mode}'"
                  + ("" if allow else " (set verified: true in joint_map.yaml after the joint checks)"))
        self.ts = m.get("time_scaling", {"enabled": False})
        self.lag_max = np.array([float(self.ts.get("max_lag_rad", {}).get(n, 0.05)) for n in HW_ARM])
        self.match_wheel = bool(m.get("match_sim_wheel_limit", True))
        self.clamp_targets = bool(m.get("clamp_targets_to_limits", False))
        self.wheel_sep = float(m.get("wheel_separation", 0.23))
        self.full_torque = float(m.get("finger_full_torque_nm", 1.8))
        self.limits, self.max_vel = limits or controller_limits()
        # robot profile: command speed per joint (rad/s; None = commands jump to the target, the controller's safety
        # layer alone limits them), finger waiting threshold, base rule
        ms = m.get("max_speed")
        self.speed = None if ms is None else np.array([min(float(ms[n]), float(v)) for n, v in zip(JOINTS, self.max_vel)])
        lf = self.ts.get("max_lag_finger_rad")
        self.lag_finger = None if lf is None else float(lf)
        self.base_still_grip = bool(m.get("base_still_while_gripping", False))
        self.closing_min = float(m.get("closing_threshold", 0.1))      # closure above this = the hand is closing
        self.fingers_first = bool(m.get("fingers_before_arm", False))
        self.keep_trace = bool(trace)
        self.lo_s, self.hi_s = self.jm.limits_sim(self.limits)
        c = self.spec["command"]
        self.q_open, self.q_closed = c["finger_open"], c["finger_closed"]
        self.dmax = np.array(c["arm_delta_max"])                     # trained joint speed per tick
        sp = self.spec["start_pose"]
        self.stow = np.array([sp["shoulder_yaw"], sp["elbow_pitch"], sp["wrist_roll"]])
        self.start_sim = np.clip(self.stow, self.lo_s, self.hi_s) if self.mode == "real" else self.stow.copy()
        self.period = 1.0 / float(self.spec["rate_hz"])
        self.clock = clock or time.time
        self.log_on = log
        self.reset()

    # ------------------------------------------------------------------ helpers
    def reset(self):
        self.phase = "goto_start" if self.mode == "real" else "run"
        self.started = False
        self.paused_since = None
        self.q_prev, self.t_prev = None, None
        self.q_virt = self.stow.copy()
        self.dq_virt = np.zeros(3)
        self.last_hw = None
        self.cmd_hw = None                 # last command sent (profile speed applied)
        self.pause_cause = []
        self.trace = []
        self.rows = []
        self.t0 = None
        self.cmd = None

    def _wheel(self, v, w):
        if not self.match_wheel:
            return v, w
        m = max(abs(v - w * self.wheel_sep / 2), abs(v + w * self.wheel_sep / 2)) / SIM_MAX_WHEEL_MPS
        return (v / m, w / m) if m > 1.0 else (v, w)

    def _meas(self, obs, dt):
        """obs (hardware) -> the runtime's measurement (simulation conventions)."""
        real = self.mode == "real" and obs.get("arm_q") is not None
        if real:
            q_hw = np.array(obs["arm_q"], float)
            q = self.jm.arm_to_sim(q_hw[1:4])
            dq = np.zeros(3) if self.q_prev is None else (q - self.q_prev) / max(dt, 1e-3)
            self.q_prev = q
            frac = self.jm.finger_frac(q_hw[4:6])
            fq = self.q_open + frac * (self.q_closed - self.q_open)
            load = np.abs(np.array(obs.get("gripper_load") or [0.0, 0.0], float)) * self.full_torque / SIM_FINGER_FORCE_NM
        else:
            q, dq = self.q_virt.copy(), self.dq_virt.copy()
            cl = self.rt.closure if self.started else 0.0
            fq = np.full(2, self.q_open + cl * (self.q_closed - self.q_open))
            load = np.zeros(2)
        pose = obs.get("base_pose") or [0.0, 0.0, 0.0]
        vel = obs.get("base_vel") or [0.0, 0.0]
        return {"q": q.tolist(), "dq": dq.tolist(), "finger_q": fq.tolist(), "finger_load": load.tolist(),
                "odom_pose": [float(pose[0]), float(pose[1]), float(pose[2])],
                "base_v": float(vel[0]), "base_w": float(vel[1])}

    def _arm_hw(self, q_sim3, closure):
        hw = [self.jm.j1] + self.jm.arm_to_hw(q_sim3).tolist() + self.jm.closure_to_hw(closure).tolist()
        return [float(x) for x in hw]

    def _clamped_hw(self, hw):
        return [min(max(v, lo), hi) for v, (lo, hi) in zip(hw, self.limits)]

    def _send(self, target_hw, obs):
        """The command for this tick: from the last command toward `target_hw` (clamped to the limits), each joint at
        most at the profile's speed. Without profile speeds: the target itself."""
        if self.speed is None:             # joint map without profile speeds: as before, the target as it is
            self.cmd_hw = [float(x) for x in target_hw]
            return list(self.cmd_hw)
        tgt = self._clamped_hw(target_hw)
        if self.cmd_hw is None:            # first tick: where the controller's goal (or the arm) is now
            g = obs.get("arm_q_goal") or obs.get("arm_q") or tgt
            self.cmd_hw = [float(x) for x in self._clamped_hw(g)]
        valid = obs.get("arm_valid") or [True] * 6
        out = []
        for i, (c, t) in enumerate(zip(self.cmd_hw, tgt)):
            step = self.speed[i] * self.period
            if not valid[i]:
                out.append(c)                                  # a servo that does not answer keeps its goal
            elif self.speed[i] <= 0.0:
                out.append(float(t))                           # pinned joint: its one value
            else:
                out.append(float(c + min(max(t - c, -step), step)))
        self.cmd_hw = out
        return list(out)

    def _fingers_busy(self, target_hw, obs):
        """Names of the fingers whose COMMAND still has to travel to `target_hw` (a finger stopped on the bottle never
        reaches its target, so the measured angle is not used). Further than max_lag_finger_rad always counts; with
        `fingers_before_arm`, during a closing / opening stroke any remaining travel counts."""
        if self.lag_finger is None or self.cmd_hw is None:
            return []
        valid = (obs.get("arm_valid") or [True] * 6)[4:6]
        tgt, cmd = np.array(target_hw[4:6], float), np.array(self.cmd_hw[4:6], float)
        lag = np.abs(tgt - cmd)
        stroke = self.fingers_first and max(float(np.mean(self.jm.closure_of(tgt))),
                                            float(np.mean(self.jm.closure_of(cmd)))) > self.closing_min
        thr = 1e-4 if stroke else self.lag_finger
        return [n for n, l, ok in zip(HW_FINGERS, lag, valid) if ok and l > thr]

    def _staged(self, target_hw, obs):
        """The target to send: with `fingers_before_arm`, the arm entries hold at the current command while the
        fingers are still on their way."""
        if self.fingers_first and self.cmd_hw is not None and self._fingers_busy(target_hw, obs):
            return list(target_hw[:1]) + list(self.cmd_hw[1:4]) + list(target_hw[4:6])
        return target_hw

    def _trace(self, phase, obs, asked_hw, target_hw, cmd_hw, base_asked, base_out, cause=()):
        if self.keep_trace:
            self.trace.append({"phase": phase, "cause": list(cause),
                               "asked": None if asked_hw is None else [float(x) for x in asked_hw],
                               "target": [float(x) for x in target_hw], "cmd": [float(x) for x in cmd_hw],
                               "meas": None if obs.get("arm_q") is None else [float(x) for x in obs["arm_q"]],
                               "base_asked": [float(x) for x in base_asked], "base_out": [float(x) for x in base_out]})

    # ------------------------------------------------------------------ the policy
    def act(self, obs):
        now = float(obs.get("t", self.clock()))
        if self.t0 is None:
            self.t0 = now
        if obs.get("arm_q") is None and self.mode == "real":      # deploy.py --base-only: no arm -> simulated arm
            print("[teacher_policy] no arm in obs (--base-only): virtual arm")
            self.mode, self.phase = "virtual", "run"
        dt = 0.1 if self.t_prev is None else now - self.t_prev
        self.t_prev = now
        meas = self._meas(obs, dt)
        info = {"paused": 0, "zone": "", "reach_cm": float("nan"), "closure": float("nan"), "holding": 0}
        if self.phase == "goto_start":
            tgt = self._arm_hw(self.start_sim, 0.0)
            q_hw = np.array(obs["arm_q"], float)
            ok = [i for i in (1, 2, 3) if (obs.get("arm_valid") or [True] * 6)[i]]
            err = max(abs(q_hw[i] - self._clamped_hw(tgt)[i]) for i in ok) if ok else 0.0
            act = {"arm_q": self._send(tgt, obs), "base_vel": [0.0, 0.0]}
            if err < 0.03:
                self.phase = "run"
            self._trace("goto_start", obs, None, self._clamped_hw(tgt), act["arm_q"], (0.0, 0.0), (0.0, 0.0))
            self._log(now, obs, act, info, "goto_start")
            return act
        if not self.started:
            m0 = dict(meas, q_goal=list(self.start_sim))
            self.rt.reset(m0)
            self.started = True
        # time scaling: wait for the arm (real mode)
        if self.mode == "real" and self.ts.get("enabled", False) and self.last_hw is not None:
            q_hw = np.array(obs["arm_q"], float)
            tgt = np.array(self._clamped_hw(self.last_hw))
            valid = np.array((obs.get("arm_valid") or [True] * 6)[1:4], bool)
            lag = np.abs(tgt[1:4] - q_hw[1:4]) * valid
            cause = [n for n, bad in zip(HW_ARM, lag > self.lag_max) if bad]
            busy = self._fingers_busy(tgt, obs)
            # fingers before arm: while the fingers travel the arm is held on purpose, so its lag is theirs
            cause = busy if (busy and self.fingers_first) else cause + busy
            if cause:
                if self.paused_since is None:
                    self.paused_since = now
                if now - self.paused_since < float(self.ts.get("max_pause_s", 20.0)):
                    self.rt.cmd[:] = 0.0                 # the base brakes; the teacher's command state follows
                    act = {"arm_q": self._send(self._staged(self.last_hw, obs), obs), "base_vel": [0.0, 0.0]}
                    info["paused"] = 1
                    self.pause_cause = cause
                    self._trace("paused", obs, self.last_asked, tgt, act["arm_q"], self.last_base_asked, (0.0, 0.0), cause)
                    self._log(now, obs, act, info, "paused")
                    return act
                print(f"[teacher_policy] pause longer than {self.ts.get('max_pause_s')} s ({cause}, arm lag "
                      f"{lag.round(3)}): continuing")
            self.paused_since = None
            self.pause_cause = []
        cmd = self.rt.step(meas)
        self.cmd = cmd
        tgt_sim = np.array([cmd["shoulder_yaw"], cmd["elbow_pitch"], cmd["wrist_roll"]])
        base_asked = (cmd["base_v"], cmd["base_w"])
        asked_hw = self._arm_hw(tgt_sim, cmd["closure"])          # what the model asked, before the profile
        self.last_asked, self.last_base_asked = asked_hw, base_asked
        base_out = self._wheel(cmd["base_v"], cmd["base_w"])
        if self.base_still_grip and cmd["closure"] > self.closing_min:   # profile: no base motion while the hand closes
            base_out = (0.0, 0.0)
            self.rt.cmd[:] = 0.0
        if self.clamp_targets and self.mode == "real":
            # a target beyond a joint limit is moved to the limit; the others stay as the teacher set them. The
            # teacher's own target state is clamped too, so it sees a joint at its limit (as at a range limit in
            # training) instead of a target that runs away from the arm.
            tgt_sim = np.clip(tgt_sim, self.lo_s, self.hi_s)
            self.rt.target = tgt_sim.copy()
            cmd.update(shoulder_yaw=float(tgt_sim[0]), elbow_pitch=float(tgt_sim[1]), wrist_roll=float(tgt_sim[2]))
        if self.mode == "virtual":                     # simulated arm at the trained joint speeds
            step = np.clip(tgt_sim - self.q_virt, -self.dmax, self.dmax)
            self.q_virt = self.q_virt + step
            self.dq_virt = step / 0.1
            act = {"base_vel": list(base_out)}
            if obs.get("arm_q") is not None:
                act["arm_q"] = list(obs["arm_q_goal"] or obs["arm_q"])     # hold
        else:
            hw = self._arm_hw(tgt_sim, cmd["closure"])
            self.last_hw = hw
            act = {"arm_q": self._send(self._staged(hw, obs), obs), "base_vel": list(base_out)}
            self._trace("run", obs, asked_hw, self._clamped_hw(hw), act["arm_q"], base_asked, base_out)
        info.update(zone=cmd["zone"], reach_cm=100 * cmd["reach_distance"], closure=cmd["closure"],
                    holding=int(cmd["holding"]))
        self._log(now, obs, act, info, "run")
        return act

    # ------------------------------------------------------------------ log
    def _log(self, now, obs, act, info, phase):
        if not self.log_on:
            return
        row = {"t": round(now - self.t0, 3), "mode": self.mode, "phase": phase, **info}
        aq = act.get("arm_q") or [float("nan")] * 6
        row.update({f"cmd_{n}": round(v, 4) for n, v in zip(JOINTS, aq)})
        row.update(cmd_v=round(act["base_vel"][0], 4), cmd_w=round(act["base_vel"][1], 4))
        q = obs.get("arm_q") or [float("nan")] * 6
        row.update({f"q_{n}": round(v, 4) for n, v in zip(JOINTS, q)})
        p = obs.get("base_pose") or [float("nan")] * 3
        row.update(odom_x=round(p[0], 4), odom_y=round(p[1], 4), odom_yaw_deg=round(math.degrees(p[2]), 2))
        gl = obs.get("gripper_load") or [float("nan")] * 2
        row.update(load_r=gl[0], load_l=gl[1])
        if self.mode == "virtual":
            row.update({f"virt_{n}": round(v, 4) for n, v in zip(ARM_SIM, self.q_virt)})
        self.rows.append(row)
        if len(self.rows) % 50 == 0:
            self.flush()

    def flush(self):
        if not self.rows:
            return None
        if not hasattr(self, "_log_path"):
            self._log_path = self.plan_path.parent / time.strftime("pmc_%Y%m%d_%H%M%S.csv")
        keys = list(dict.fromkeys(k for r in self.rows for k in r))
        with open(self._log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
        return self._log_path

    def __del__(self):
        try:
            p = self.flush()
            if p:
                print(f"[teacher_policy] log: {p}")
        except Exception:
            pass
