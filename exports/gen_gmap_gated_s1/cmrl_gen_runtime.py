"""Robot-side runtime for an exported generalisation-phase policy (configs/gen.yaml): ZED 2 depth + a bottle mask +
Patrick's motor and base sensors in, Kobuki command and absolute motor angles out (the same command dictionary as
cmrl_cam_runtime.py). Needs numpy and torch (CPU). No MuJoCo, no ROS imports, no ZED SDK import.

    rt = GenPolicyRuntime("exports/<policy>")
    rt.reset(meas)                 # once: robot stopped, arm in its start (stow) pose, bottle in view
    cmd = rt.step(meas)            # every tick, 10 Hz (policy.json rate_hz), starting with the same frame
    # until the bottle has been detected once, step() returns a zero command (the robot waits)

meas: as cmrl_cam_runtime.py (depth, calib, bottle_mask, q, dq, finger_q, finger_load, odom_pose, optional base_v,
base_w, q_goal at reset). The table height is not given: it is estimated from the depth around the bottle.

What runs each tick (gensense.py, the same file the training environment used): bottle detection points and the
odometry-frame tracker, table-height estimate, the obstacle map from the depth (odometry frame of the start, arm
points removed), the local table normal at the bottle and the pre-dock point, the route (value iteration on the map,
replanned every map.replan_every ticks, pure-pursuit carrot), the egocentric map crop and the policy depth image.
The network (actor.pt) gets those and returns the six actions; the distance gates are inside.

Base orientation (policy.json "kobuki_mount"): as cmrl_cam_runtime.py. "flip": false = CAD (arm and ZED 2 at the
Kobuki rear, camera-first driving = base_v < 0); true negates base_v and adds 180 deg to the odometry heading.
"""
from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


class GenPolicyRuntime:
    def __init__(self, folder: str | Path):
        self.dir = Path(folder)
        if str(self.dir) not in sys.path:
            sys.path.insert(0, str(self.dir))
        self.P = importlib.import_module("perception")
        self.S = importlib.import_module("gensense")
        self.spec = s = json.loads((self.dir / "policy.json").read_text())
        self.actor = torch.jit.load(str(self.dir / "actor.pt"), map_location="cpu").eval()
        cam = s["camera"]
        self.W, self.H = cam["width"], cam["height"]
        self.R = torch.tensor(cam["R_base_cam"], dtype=torch.float32)
        self.t = torch.tensor(cam["t_base_cam"], dtype=torch.float32)
        self.geom, self.pc, self.G = s["geometry"], s["perception"], s["gen"]
        c = s["command"]
        self.max_v, self.max_w = c["max_v"], c["max_w"]
        self.v_back = c["v_back_max"]
        self.flip = bool(s.get("kobuki_mount", {}).get("flip", False))
        self.v_sign = -1.0 if self.flip else 1.0
        self.yaw_off = math.pi if self.flip else 0.0
        self.acc = np.array([c["accel_v"], c["accel_w"]]) / s["rate_hz"]
        self.dmax_arm = np.array(c["arm_delta_max"])
        self.lo, self.hi = np.array(c["arm_lo"]), np.array(c["arm_hi"])
        self.q_open, self.q_closed = c["finger_open"], c["finger_closed"]
        self.gate = s["gate"]
        self.fk = self.P.TorchFK(s["kinematics"]["fk"], "cpu")
        self.kin = self.S.KinLite(s["kinematics"]["lite"], "cpu")
        self.dt = 1.0 / s["rate_hz"]
        self.lift = s["goal_lift_default"]
        self.use_map = bool(s["inputs"]["map"])
        self.replan_every = int(self.G["map"]["replan_every"])

    def gates(self, d):
        g = self.gate
        if g["mode"] == "none":
            return 1.0, 1.0
        ss = lambda x: (lambda y: y * y * (3 - 2 * y))(min(max(x, 0.0), 1.0))
        b0 = g.get("base_floor", 0.0)
        mb = float(d > g["d_near"]) * (b0 + (1 - b0) * ss((d - g["d_near"]) / g["w_base"]))
        return mb, ss((g["d_far"] - d) / g["w_arm"])

    def resample(self, depth, mask, calib):
        """Native depth / mask / intrinsics -> the policy camera (W x H), nearest pixel at the low-res centres."""
        depth = np.asarray(depth, np.float32)
        Hn, Wn = depth.shape
        sx, sy = Wn / self.W, Hn / self.H
        u = np.clip(np.round((np.arange(self.W) + 0.5) * sx - 0.5).astype(int), 0, Wn - 1)
        v = np.clip(np.round((np.arange(self.H) + 0.5) * sy - 0.5).astype(int), 0, Hn - 1)
        d = depth[np.ix_(v, u)].copy()
        d[~np.isfinite(d) | (d <= 0)] = np.nan
        m = np.asarray(mask, bool)[np.ix_(v, u)]
        K = {"fx": calib["fx"] / sx, "fy": calib["fy"] / sy,
             "cx": (calib["cx"] + 0.5) / sx - 0.5, "cy": (calib["cy"] + 0.5) / sy - 0.5}
        return d, m, K

    @staticmethod
    def _rel_pose(p0, p1):
        c, s = math.cos(p0[2]), math.sin(p0[2])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dyaw = (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi
        return [c * dx + s * dy, -s * dx + c * dy, dyaw]

    def _odom(self, meas):
        x, y, yaw = meas["odom_pose"]
        return [x, y, yaw + self.yaw_off]

    def reset(self, meas, goal_lift: float | None = None, stagger: int = 0):
        """stagger: replanning phase (training: world index % replan_every; any value on the robot)."""
        self.sense_state = self.S.StudentSense(1, self.G, self.pc, self.kin, self.fk, self.geom, self.spec["nominal_table_h"],
                                               "cpu")
        self.sense_state.reset(torch.ones(1, dtype=torch.bool))
        self.target = np.array(meas.get("q_goal", meas["q"]), float)
        fq = float(np.mean(meas["finger_q"]))
        self.closure = min(max((fq - self.q_open) / (self.q_closed - self.q_open), 0.0), 1.0)
        if self.closure < 0.02:
            self.closure = 0.0
        self.cmd = np.zeros(2)
        self.prev = np.zeros(6)
        if goal_lift is not None:
            self.lift = goal_lift
        self.odom_prev = self._odom(meas)
        self._K_cache = None
        self.tick, self.stagger = 0, int(stagger)

    @torch.no_grad()
    def sense(self, meas):
        P = self.P
        pose = self._odom(meas)
        d_od = self._rel_pose(self.odom_prev, pose)
        self.odom_prev = pose
        v = self.v_sign * meas["base_v"] if "base_v" in meas else d_od[0] / self.dt
        w = meas.get("base_w", d_od[2] / self.dt)
        depth, mask, K = self.resample(meas["depth"], meas["bottle_mask"], meas["calib"])
        if self._K_cache != K:
            self.rays = P.camera_rays(K, self.H, self.W, "cpu")
            self._K_cache = K
        M, c = P.cam_to_base_tf(self.R, self.t, 1)
        ffrac = (torch.tensor([meas["finger_q"]], dtype=torch.float32) - self.q_open) / (self.q_closed - self.q_open)
        f32 = lambda a: torch.tensor([a], dtype=torch.float32)
        m = {"q": f32(meas["q"]), "dq": f32(meas["dq"]), "finger_frac": ffrac, "finger_load": f32(meas["finger_load"]),
             "d_odom": f32(d_od), "v": f32(v), "w": f32(w)}
        due = torch.tensor([self.tick == 0 or (self.tick + self.stagger) % self.replan_every == 0])
        cam = self.sense_state.step(torch.from_numpy(depth)[None], torch.from_numpy(mask)[None], self.rays, M, c,
                                    self.t[:2], K, m, f32(self.closure), f32(self.target), f32(self.cmd), f32(self.prev),
                                    f32(self.lift), self.max_v, self.max_w, self.dt, due)
        self.tick += 1
        tr = self.sense_state.tracker
        self.last = {"cam": cam, "d_hat": float(cam["d_hat"][0]), "held": bool(cam["held_hat"][0]),
                     "has_bottle": bool(tr.has[0]), "bottle_b": tr.bottle_b()[0].numpy(),
                     "route": cam["route"][0].numpy(), "table_h": float(self.sense_state.h_est[0]),
                     "normal_b": cam["est_obs"][0, 30:32].numpy()}
        return self.last

    @torch.no_grad()
    def step(self, meas):
        L = self.sense(meas)
        c = L["cam"]
        if not L["has_bottle"]:          # no detection yet: hold still (as in training)
            a = np.zeros(6)
        else:
            mp = c["map"] if self.use_map else torch.zeros(1, 3, 40, 40)
            a = self.actor(c["est_obs"], c["route"], c["est_goal"], c["aux"], c["img"], mp, c["d_hat"])
            a = np.clip(a[0].numpy().astype(float), -1, 1)
        if getattr(self, "action_filter", None) is not None:     # optional safety layer (deploy/cmrl_supervisor.py)
            a = np.asarray(self.action_filter(a, self, meas, L), float)
        self.prev = a.copy()
        tgt = np.array([a[0] * (self.max_v if a[0] < 0 else self.v_back), a[1] * self.max_w])
        self.cmd = self.cmd + np.clip(tgt - self.cmd, -self.acc, self.acc)
        self.target = np.clip(self.target + a[2:5] * self.dmax_arm, self.lo, self.hi)
        self.closure = min(max(self.closure + 0.25 * a[5], 0.0), 1.0)
        fg = self.q_open + self.closure * (self.q_closed - self.q_open)
        d = L["d_hat"]
        gb, ga = self.gates(d)
        g = self.gate
        zone = "near" if d <= g["d_near"] else ("far" if d >= g["d_far"] else "gray")
        return {"base_v": float(self.v_sign * self.cmd[0]), "base_w": float(self.cmd[1]),   # Kobuki command
                "base_v_model": float(self.cmd[0]), "camera_first": bool(self.cmd[0] < -1e-3),
                "shoulder_yaw": float(self.target[0]), "elbow_pitch": float(self.target[1]),
                "wrist_roll": float(self.target[2]), "finger_right": fg, "finger_left": fg,
                "closure": self.closure, "zone": zone, "gate_base": gb, "gate_arm": ga, "reach_distance": d,
                "action": a.tolist(), "holding": L["held"], "bottle_b": L["bottle_b"].tolist(),
                "route_b": L["route"].tolist(), "table_height_est": L["table_h"]}
