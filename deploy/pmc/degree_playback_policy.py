"""Play a degree table (deploy/pmc/commands_to_degrees.py) on PatrickMovementControllers, open loop.

    cd ~/Desktop/PatrickMovementControllers
    python3 deploy.py --policy <path>/degree_playback_policy.py --model <path>/commands_deg.csv --hz 10 --dry-run

This file needs only the Python standard library, so it can be copied to the robot together with the CSV.

The table has one row per 0.1 s: Joint1_deg .. Joint5L_deg (absolute joint angles in DEGREES), v_mps (m/s) and
w_degps (deg/s). Run it at --hz 10. Per tick the policy converts one row to the controller's units (radians, rad/s)
and returns {arm_q, base_vel}. Before the first row it drives the arm to the first row's pose while the base waits
(so start with the arm at HOME, or pass --home-first). After the last row the arm holds and the base stops.
A table with a `phase` column (grasp sequence of commands_to_degrees.py --close-seconds): from the phase `close` on
(close, settle, lift, hold) the base is kept stopped.

Base tracking (default on; CMRL_DEGPLAY_TRACK=0 turns it off): the table's v, w are the feed-forward, and the Kobuki
odometry (obs base_pose) is compared each tick with the table's expected odometry exp_x_m, exp_y_m, exp_yaw_deg:
    v = v_row * cos(e_yaw) + KX * e_along            w = w_row + KTH * e_yaw + KY * v_row * e_left
(errors in the robot's own frame; corrections limited to +-DV_MAX, +-DW_MAX). So the base follows the simulated PATH
even if the real Kobuki answers the speed commands differently from the simulated one. It cannot correct odometry
error itself (wheel slip), and it needs the base: with --arm-only nothing changes.

Checks at load: every joint value must lie inside the controller's JOINT_LIMITS and |v|, |w| inside the base limits
(values are clamped and counted if not); the controller's own safety layer applies afterwards as always.
Writes degplay_<time>.csv next to the table: commanded and measured joints in degrees, odometry and the expected
odometry of the simulated run.
"""
import csv
import math
import os
import time
from pathlib import Path

JOINTS = ("Joint1", "Joint2", "Joint3", "Joint4", "Joint5R", "Joint5L")
START_TOL_DEG = 2.0            # the arm counts as "at the first row" within this (Joint2..4)
START_TIMEOUT_S = 60.0
TRACK = os.environ.get("CMRL_DEGPLAY_TRACK", "1") != "0"
KX, KY, KTH = 1.0, 4.0, 1.5    # 1/s, 1/m (times v), 1/s
DV_MAX, DW_MAX = 0.05, math.radians(20.0)       # largest correction: m/s, rad/s
DEAD_M, DEAD_RAD = 0.003, math.radians(0.3)     # no correction below these errors
BASE_STILL = ("close", "settle", "lift", "hold")   # table phases in which the base stands still


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _clip(x, m):
    return min(max(x, -m), m)


def track(base_pose, exp, v_ref, w_ref):
    """Feed-forward (v_ref, w_ref) + correction toward the expected odometry pose exp = (x, y, yaw rad).
    Returns (v, w, e_along, e_left, e_yaw)."""
    x, y, yaw = base_pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = exp[0] - x, exp[1] - y
    e_x, e_y, e_th = c * dx + s * dy, -s * dx + c * dy, _wrap(exp[2] - yaw)
    dv = _clip(KX * e_x, DV_MAX) if abs(e_x) > DEAD_M else 0.0
    dw = 0.0
    if abs(e_th) > DEAD_RAD or abs(e_y) > DEAD_M:
        dw = _clip(KTH * e_th + KY * v_ref * e_y, DW_MAX)
    return v_ref * math.cos(e_th) + dv, w_ref + dw, e_x, e_y, e_th


def _controller():
    try:
        from patrick_control import config
        return [tuple(x) for x in config.JOINT_LIMITS], config.BASE_MAX_V, config.BASE_MAX_W
    except ImportError:
        return None, 0.25, 1.0


class Policy:
    def __init__(self, model_path):
        if model_path is None:
            raise SystemExit("degree_playback_policy: pass --model <commands_deg.csv>")
        self.path = Path(model_path)
        rows = list(csv.DictReader(open(self.path)))
        if not rows:
            raise SystemExit(f"{self.path}: empty table")
        missing = [f"{n}_deg" for n in JOINTS if f"{n}_deg" not in rows[0]] + \
                  [c for c in ("v_mps", "w_degps") if c not in rows[0]]
        if missing:
            raise SystemExit(f"{self.path}: missing columns {missing} (is this a degree table?)")
        limits, vmax, wmax = _controller()
        self.cmds, self.exp, self.phases, clamped = [], [], [], 0
        for r in rows:
            q = [math.radians(float(r[f"{n}_deg"])) for n in JOINTS]
            v, w = float(r["v_mps"]), math.radians(float(r["w_degps"]))
            if limits is not None:
                q2 = [min(max(x, lo), hi) for x, (lo, hi) in zip(q, limits)]
                clamped += sum(abs(a - b) > math.radians(0.02) for a, b in zip(q, q2))
                q = q2
            v2, w2 = min(max(v, -vmax), vmax), min(max(w, -wmax), wmax)
            clamped += int(abs(v2 - v) > 1e-6) + int(abs(w2 - w) > 1e-4)
            self.cmds.append((q, [v2, w2]))
            self.exp.append((r.get("exp_x_m", ""), r.get("exp_y_m", ""), r.get("exp_yaw_deg", "")))
            self.phases.append(r.get("phase", ""))
        self.vmax, self.wmax = vmax, wmax
        try:
            self.exp_pose = [(float(a), float(b), math.radians(float(c))) for a, b, c in self.exp]
        except ValueError:
            self.exp_pose = None
        self.track = TRACK and self.exp_pose is not None
        status = "ON (odometry follows the expected path)" if self.track else "OFF (speeds replayed open loop)"
        print(f"[degplay] {len(rows)} rows = {len(rows) / 10.0:.1f} s at 10 Hz from {self.path.name}; "
              f"{clamped} values outside the controller's limits (clamped); base tracking {status}")
        self.reset()

    def reset(self):
        self.k, self.phase, self.log, self.t0, self.t_start = 0, "goto_start", [], None, None
        self.last_phase = ""

    def act(self, obs):
        if self.t0 is None:
            self.t0 = obs["t"]
        q0 = self.cmds[0][0]
        if self.phase == "goto_start" and obs.get("arm_q") is not None:
            valid = obs.get("arm_valid") or [True] * 6
            err = max([abs(a - b) for a, b, ok in zip(obs["arm_q"][1:4], q0[1:4], valid[1:4]) if ok] or [0.0])
            if err > math.radians(START_TOL_DEG) and obs["t"] - self.t0 < START_TIMEOUT_S:
                act = {"arm_q": list(q0), "base_vel": [0.0, 0.0]}
                self._rec(obs, act, -1)
                return act
            if err > math.radians(START_TOL_DEG):
                print(f"[degplay] arm still {math.degrees(err):.1f} deg from the first row after "
                      f"{START_TIMEOUT_S:.0f} s: playing anyway")
        if self.phase == "goto_start":
            self.phase, self.t_start = "play", obs["t"]
            print(f"[degplay] playing ({obs['t'] - self.t0:.1f} s after the start)")
        if self.k >= len(self.cmds):
            if self.k == len(self.cmds):
                self.phase = "done"
                self.flush()
                self.k += 1
                print("[degplay] table finished: arm holds, base stopped (Ctrl+C to end)")
            return {"arm_q": list(obs["arm_q_goal"]) if obs.get("arm_q_goal") else None, "base_vel": [0.0, 0.0]}
        q, bv = self.cmds[self.k]
        bv, err = list(bv), None
        ph = self.phases[self.k]
        if ph != self.last_phase and ph:
            print(f"[degplay] {self.k / 10.0:5.1f} s  phase: {ph}")
            self.last_phase = ph
        if ph in BASE_STILL:                       # grasp: the base must not move, not even to correct its pose
            bv = [0.0, 0.0]
        elif self.track and obs.get("base_pose") is not None:
            v, w, e_x, e_y, e_th = track(obs["base_pose"], self.exp_pose[self.k], bv[0], bv[1])
            err = (e_x, e_y, e_th, v - bv[0], w - bv[1])
            bv = [_clip(v, self.vmax), _clip(w, self.wmax)]
        act = {"arm_q": list(q), "base_vel": bv}
        self._rec(obs, act, self.k, err)
        self.k += 1
        return act

    def _rec(self, obs, act, k, err=None):
        p = obs.get("base_pose") or [float("nan")] * 3
        q = obs.get("arm_q") or [float("nan")] * 6
        e = self.exp[k] if k >= 0 else ("", "", "")
        self.log.append({"t_s": round(obs["t"] - self.t0, 3), "phase": self.phase, "row": k, "table_phase": self.phases[k] if k >= 0 else "",
                         **{f"cmd_{n}_deg": round(math.degrees(v), 2) for n, v in zip(JOINTS, act["arm_q"])},
                         "cmd_v_mps": round(act["base_vel"][0], 4),
                         "cmd_w_degps": round(math.degrees(act["base_vel"][1]), 2),
                         **{f"meas_{n}_deg": round(math.degrees(v), 2) for n, v in zip(JOINTS, q)},
                         "odom_x_m": round(p[0], 4), "odom_y_m": round(p[1], 4),
                         "odom_yaw_deg": round(math.degrees(p[2]), 2),
                         "exp_x_m": e[0], "exp_y_m": e[1], "exp_yaw_deg": e[2],
                         "err_along_m": round(err[0], 4) if err else "", "err_left_m": round(err[1], 4) if err else "",
                         "err_yaw_deg": round(math.degrees(err[2]), 2) if err else "",
                         "corr_v_mps": round(err[3], 4) if err else "",
                         "corr_w_degps": round(math.degrees(err[4]), 2) if err else ""})

    def flush(self):
        if not self.log:
            return
        out = self.path.parent / time.strftime("degplay_%Y%m%d_%H%M%S.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.log[0].keys()))
            w.writeheader()
            w.writerows(self.log)
        p = self.log[-1]
        print(f"[degplay] log: {out}")
        print(f"[degplay] final odometry x {p['odom_x_m']:+.3f} m, y {p['odom_y_m']:+.3f} m, yaw "
              f"{p['odom_yaw_deg']:+.1f} deg | simulated run x {p['exp_x_m']} y {p['exp_y_m']} yaw {p['exp_yaw_deg']}")
        self.log = []

    def __del__(self):
        try:
            self.flush()
        except Exception:
            pass
