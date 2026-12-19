"""Robot-side runtime for an exported ChangingModesRL policy. Needs numpy, plus onnxruntime (actor.onnx) or torch
(actor.pt). No MuJoCo, no ROS imports: the caller passes measurements in, sends the returned commands out.

Per control tick (policy.json rate_hz, 10 Hz):

    rt = GatedPolicyRuntime("exports/<run>")
    rt.reset(meas)                        # once, robot stopped, arm at its start pose; fixes the goal
    cmd = rt.step(meas)                   # every tick
    # cmd["base_v"], cmd["base_w"]             -> Kobuki (m/s, rad/s), already acceleration-limited
    # cmd["shoulder_yaw"|"elbow_pitch"|"wrist_roll"|"finger_right"|"finger_left"] -> absolute motor angles (rad)
    # cmd["zone"] in {"far", "gray", "near"}, cmd["gate_base"], cmd["gate_arm"] for logging

meas (all SI, radians; world = any fixed frame, e.g. the ROS map frame):
    q:            [shoulder_yaw, elbow_pitch, wrist_roll]     joint encoders
    dq:           [3]                                          joint velocities
    finger_q:     [finger_right, finger_left]
    base_v, base_w                                             measured Kobuki speeds (odometry)
    base_pose:    [x, y, yaw]  world                           odometry / localisation
    table_pose:   [x, y, yaw]  world, table centre             (ROS scene; known per the task definition)
    object_pos:   [x, y, z]    world, bottle centre (z above the floor)
    object_up:    [ux, uy, uz] world, bottle axis
    touch:        [right, left] 0/1                            finger contact (e.g. AX-18A load threshold)
The observation layout and every transform are the training environment's (cmrl/env.py), so the network sees the
same numbers on the robot as in simulation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def _rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class GatedPolicyRuntime:
    def __init__(self, folder: str | Path):
        self.dir = Path(folder)
        self.spec = json.loads((self.dir / "policy.json").read_text())
        s = self.spec
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None
        if ort is not None and (self.dir / "actor.onnx").exists():
            sess = ort.InferenceSession(str(self.dir / "actor.onnx"), providers=["CPUExecutionProvider"])
            name = sess.get_inputs()[0].name
            self._fn = lambda x: sess.run(None, {name: x[None].astype(np.float32)})[0][0]
            self.backend = "onnxruntime"
        else:
            self.backend = "torchscript"
            import torch
            mod = torch.jit.load(str(self.dir / "actor.pt"), map_location="cpu").eval()
            self._fn = lambda x: mod(torch.from_numpy(x[None].astype(np.float32))).detach().numpy()[0]
        c = s["command"]
        self.max_v, self.max_w = c["max_v"], c["max_w"]
        self.acc = np.array([c["accel_v"], c["accel_w"]]) / s["rate_hz"]
        self.dmax = np.array(c["arm_delta_max"])
        self.lo, self.hi = np.array(c["arm_lo"]), np.array(c["arm_hi"])
        self.q_open, self.q_closed = c["finger_open"], c["finger_closed"]
        self.kin = s["kinematics"]
        self.gate = s["gate"]

    # ---------------------------------------------------------------- geometry (the env's frames)
    @staticmethod
    def _to_table(p, table):
        c, s_ = math.cos(table[2]), math.sin(table[2])
        dx, dy = p[0] - table[0], p[1] - table[1]
        return np.array([c * dx + s_ * dy, -s_ * dx + c * dy] + list(p[2:]))

    @staticmethod
    def _to_base(p, base):
        c, s_ = math.cos(base[2]), math.sin(base[2])
        dx, dy = p[0] - base[0], p[1] - base[1]
        return np.array([c * dx + s_ * dy, -s_ * dx + c * dy, p[2]])

    def tcp_base(self, q):
        """TCP in the base frame (z above the floor), FK from the MJCF chain exported in policy.json."""
        T = np.eye(4)
        T[2, 3] = self.kin["base_h"]
        for link, qi in zip(self.kin["chain"], list(q) + [None]):
            A = np.eye(4)
            A[:3, :3] = _quat_mat(link["quat"])
            A[:3, 3] = link["pos"]
            T = T @ A
            if qi is not None:
                R = np.eye(4)
                R[:3, :3] = _rot(link["axis"], qi)
                T = T @ R
        p = T @ np.r_[self.kin["tcp_site"], 1.0]
        return p[:3]

    def reach_distance(self, obj_b):
        k = self.kin
        rel = np.asarray(obj_b[:2]) - np.asarray(k["axis_xy"])
        r = float(np.linalg.norm(rel))
        phi = math.atan2(rel[1], rel[0])
        mid, half = 0.5 * (k["phi_lo"] + k["phi_hi"]), 0.5 * (k["phi_hi"] - k["phi_lo"])
        dphi = (phi - mid + math.pi) % (2 * math.pi) - math.pi
        if abs(dphi) <= half:
            return max(0.0, k["r_lo"] - r, r - k["r_hi"])
        edge = mid + math.copysign(half, dphi)
        e = np.array([math.cos(edge), math.sin(edge)])
        t = min(max(float(rel @ e), k["r_lo"]), k["r_hi"])
        return float(np.linalg.norm(rel - t * e))

    def gates(self, d):
        g = self.gate
        ss = lambda x: (lambda y: y * y * (3 - 2 * y))(min(max(x, 0.0), 1.0))
        if g["mode"] == "none":
            return 1.0, 1.0
        if g["mode"] == "hard":
            return (0.0, 1.0) if d <= g["d_near"] else (1.0, 0.0)
        if g["mode"] == "hardgray":
            return float(d > g["d_near"]), float(d < g["d_far"])
        b0 = g.get("base_floor", 0.0)
        mb = float(d > g["d_near"]) * (b0 + (1 - b0) * ss((d - g["d_near"]) / g["w_base"]))
        return mb, ss((g["d_far"] - d) / g["w_arm"])

    # ---------------------------------------------------------------- control
    def reset(self, meas, goal_lift: float | None = None):
        self.target = np.array(meas["q"], float)
        fq = float(np.mean(meas["finger_q"]))
        self.closure = min(max((fq - self.q_open) / (self.q_closed - self.q_open), 0.0), 1.0)
        self.cmd = np.zeros(2)
        self.prev = np.zeros(6)
        lift = self.spec["goal_lift_default"] if goal_lift is None else goal_lift
        self.goal_world = np.array(meas["object_pos"], float) + np.array([0.0, 0.0, lift])

    def observe(self, meas):
        table = meas["table_pose"]
        base_w = meas["base_pose"]
        bt = self._to_table(base_w[:2], table)
        base = np.array([bt[0], bt[1], base_w[2] - table[2]])
        obj = self._to_table(meas["object_pos"], table)
        goal = self._to_table(self.goal_world, table)
        c, s_ = math.cos(base[2]), math.sin(base[2])
        up_w = np.asarray(meas["object_up"], float)
        ct, st = math.cos(-table[2]), math.sin(-table[2])
        up = np.array([ct * up_w[0] - st * up_w[1], st * up_w[0] + ct * up_w[1], up_w[2]])
        up_b = np.array([c * up[0] + s_ * up[1], -s_ * up[0] + c * up[1], up[2]])
        q = np.asarray(meas["q"], float)
        obj_b = self._to_base(obj, base)
        tcp_b = self.tcp_base(q)
        tab = self._to_base(np.zeros(3), base)[:2]
        fq = np.asarray(meas["finger_q"], float)
        d = self.reach_distance(obj_b) * (0.0 if all(meas["touch"]) else 1.0)   # held = within reach
        o = np.concatenate([q, np.asarray(meas["dq"], float) * 0.2, (fq - self.q_open) / (self.q_closed - self.q_open),
                            [self.closure], self.target - q, [meas["base_v"] / self.max_v, meas["base_w"] / self.max_w],
                            self.cmd / [self.max_v, self.max_w], obj_b, up_b, tcp_b, obj_b - tcp_b, tab, [c, -s_],
                            np.asarray(meas["touch"], float), [d], self.prev])
        goal_b = self._to_base(goal, base)
        return np.concatenate([o, goal_b]).astype(np.float32), d

    def step(self, meas):
        x, d = self.observe(meas)
        a = np.clip(np.asarray(self._fn(x), float), -1, 1)
        self.prev = a.copy()
        tgt = a[:2] * [self.max_v, self.max_w]
        self.cmd = self.cmd + np.clip(tgt - self.cmd, -self.acc, self.acc)
        self.target = np.clip(self.target + a[2:5] * self.dmax, self.lo, self.hi)
        self.closure = min(max(self.closure + 0.25 * a[5], 0.0), 1.0)
        fg = self.q_open + self.closure * (self.q_closed - self.q_open)
        gb, ga = self.gates(d)
        g = self.gate
        zone = "near" if d <= g["d_near"] else ("far" if d >= g["d_far"] else "gray")
        return {"base_v": float(self.cmd[0]), "base_w": float(self.cmd[1]),
                "shoulder_yaw": float(self.target[0]), "elbow_pitch": float(self.target[1]),
                "wrist_roll": float(self.target[2]), "finger_right": fg, "finger_left": fg,
                "closure": self.closure, "zone": zone, "gate_base": gb, "gate_arm": ga, "reach_distance": d,
                "action": a.tolist()}
