"""Robot-side runtime of the privileged TD3 teacher (generalisation phase) WITHOUT perception: the scene is measured
by hand (deploy/teacher_scene.py -> scene_plan.json), the robot's own sensors give the rest (Kobuki odometry and
gyro, joint encoders, finger angles and loads). Same command dictionary as cmrl_gen_runtime.py. Needs numpy and
torch (CPU); imports perception.py, gensense.py and genmap.py from the export folder.

    rt = TeacherRuntime("exports/gen_teacher_s1", "scene_plan.json")
    rt.reset(meas)                 # once: robot stopped at the measured start, arm in the start (stow) pose
    cmd = rt.step(meas)            # every tick, 10 Hz

meas (simulation conventions, deploy/patrick_adapter.HardwareMap.meas_blind): q, dq, finger_q, finger_load,
odom_pose [x, y, yaw] (any odometry frame: only increments are used), optional base_v / base_w, q_goal at reset.

The teacher's observation (cmrl.genenv GEN_OBS_NAMES, 80 values) is rebuilt from:
  * the robot pose: Kobuki odometry integrated from the measured start (the odometry frame of the start);
  * the bottle: its measured position until both fingers detect the grasp (perception.grasp_detect, load based),
    then attached to the hand through the forward kinematics (perception.Tracker, as the camera students);
  * the table: the measured edge point and outward normal at the bottle (as in training: fixed at the start);
  * obstacles / walls: the measured footprint rectangles; a slot is "seen" once enough of it falls in the ZED 2's
    field of view within the map range (training: rendered pixels; here a geometric check, no occlusion);
  * the route: the planner of training (cmrl.genmap) on the measured geometry, planned once, pure-pursuit carrot.
Differences from training that remain: touch comes from the load-based detector instead of contact sensors; the
route uses the full measured geometry instead of the map the ZED had built so far; odometry drift is not corrected.
"""
from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


class TeacherRuntime:
    def __init__(self, folder: str | Path, plan: str | Path | dict):
        self.dir = Path(folder)
        if str(self.dir) not in sys.path:
            sys.path.insert(0, str(self.dir))
        self.P = importlib.import_module("perception")
        self.S = importlib.import_module("gensense")
        self.GM = importlib.import_module("genmap")
        self.spec = s = json.loads((self.dir / "policy.json").read_text())
        self.plan = plan if isinstance(plan, dict) else json.loads(Path(plan).read_text())
        self.actor = torch.jit.load(str(self.dir / "actor.pt"), map_location="cpu").eval()
        c = s["command"]
        self.max_v, self.max_w, self.v_back = c["max_v"], c["max_w"], c["v_back_max"]
        self.flip = bool(s.get("kobuki_mount", {}).get("flip", False))
        self.v_sign = -1.0 if self.flip else 1.0
        self.yaw_off = math.pi if self.flip else 0.0
        self.acc = np.array([c["accel_v"], c["accel_w"]]) / s["rate_hz"]
        self.dmax_arm = np.array(c["arm_delta_max"])
        self.lo, self.hi = np.array(c["arm_lo"]), np.array(c["arm_hi"])
        self.q_open, self.q_closed = c["finger_open"], c["finger_closed"]
        self.gate, self.pc, self.G = s["gate"], s["perception"], s["gen"]
        self.fk = self.P.TorchFK(s["kinematics"]["fk"], "cpu")
        self.kin = self.S.KinLite(s["kinematics"]["lite"], "cpu")
        self.dt = 1.0 / s["rate_hz"]
        cam = s["camera"]
        self.R_bc = np.array(cam["R_base_cam"], float)          # OpenCV camera -> base: p_b = R p_c + t
        self.t_bc = np.array(cam["t_base_cam"], float)
        self.K = cam["intrinsics"]
        self.vis = s["visibility"]
        p = self.plan
        self.K_slots = int(p["n_obstacle_slots"])
        self.rects = np.array(p["rects_o"], float)               # (K + 4, 8) odometry frame
        self.top = float(p["table_top"])
        self.ring = self.kin.ring_for(torch.tensor([self.top]))
        self.lift = float(p["lift"])
        self.vis_pts = [self._rect_points(r) for r in self.rects]

    # ------------------------------------------------------------------ geometry helpers
    @staticmethod
    def _rel_pose(p0, p1):
        c, s = math.cos(p0[2]), math.sin(p0[2])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dyaw = (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi
        return [c * dx + s * dy, -s * dx + c * dy, dyaw]

    def _odom(self, meas):
        x, y, yaw = meas["odom_pose"]
        return [x, y, yaw + self.yaw_off]

    def _rect_points(self, r, step=0.1):
        """Sample points (m, 3) on the outline of a footprint rectangle at three heights (odometry frame)."""
        cx, cy, yaw, hx, hy, top = r[:6]
        if r[7] < 0.5:
            return np.zeros((0, 3))
        xs = np.linspace(-hx, hx, max(2, int(2 * hx / step) + 1))
        ys = np.linspace(-hy, hy, max(2, int(2 * hy / step) + 1))
        loc = np.concatenate([np.stack([xs, np.full_like(xs, -hy)], 1), np.stack([xs, np.full_like(xs, hy)], 1),
                              np.stack([np.full_like(ys, -hx), ys], 1), np.stack([np.full_like(ys, hx), ys], 1)])
        c, s = math.cos(yaw), math.sin(yaw)
        xy = np.stack([cx + c * loc[:, 0] - s * loc[:, 1], cy + s * loc[:, 0] + c * loc[:, 1]], 1)
        zs = [min(0.05, top), 0.5 * top, top]
        return np.concatenate([np.concatenate([xy, np.full((len(xy), 1), z)], 1) for z in zs])

    def _update_seen(self, pose_o):
        c, s = math.cos(pose_o[2]), math.sin(pose_o[2])
        Rt = self.R_bc.T
        K, W, H = self.K, self.K["width"], self.K["height"]
        for k, pts in enumerate(self.vis_pts):
            if self.seen[k] or len(pts) == 0:
                continue
            dx, dy = pts[:, 0] - pose_o[0], pts[:, 1] - pose_o[1]
            pb = np.stack([c * dx + s * dy, -s * dx + c * dy, pts[:, 2]], 1)
            pc = (pb - self.t_bc) @ Rt.T
            z = pc[:, 2]
            ok = (z > 0.05) & (z <= self.vis["max_range"])
            u = K["fx"] * pc[:, 0] / np.maximum(z, 1e-6) + K["cx"]
            v = K["fy"] * pc[:, 1] / np.maximum(z, 1e-6) + K["cy"]
            ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
            self.seen[k] = int(ok.sum()) >= self.vis["min_points"]

    def gates(self, d):
        g = self.gate
        if g["mode"] == "none":
            return 1.0, 1.0
        ss = lambda x: (lambda y: y * y * (3 - 2 * y))(min(max(x, 0.0), 1.0))
        b0 = g.get("base_floor", 0.0)
        mb = float(d > g["d_near"]) * (b0 + (1 - b0) * ss((d - g["d_near"]) / g["w_base"]))
        return mb, ss((g["d_far"] - d) / g["w_arm"])

    # ------------------------------------------------------------------ episode
    def reset(self, meas, goal_lift: float | None = None):
        P, p = self.P, self.plan
        if goal_lift is not None:
            self.lift = float(goal_lift)
        self.tr = P.Tracker(1, self.pc, "cpu")
        self.tr.reset(torch.ones(1, dtype=torch.bool))
        self.tr.p[0] = torch.tensor(p["bottle_o"], dtype=torch.float32)
        self.tr.has[0] = True
        self.tr.goal_o[0] = self.tr.p[0] + torch.tensor([0.0, 0.0, self.lift])
        self.obj0_o = np.array(p["bottle_o"], float)
        self.nrm_o = np.array(p["normal_o"], float)
        self.edge_o = self.obj0_o[:2] + float(p["edge_dist"]) * self.nrm_o
        self.target = np.array(meas.get("q_goal", meas["q"]), float)
        fq = float(np.mean(meas["finger_q"]))
        self.closure = min(max((fq - self.q_open) / (self.q_closed - self.q_open), 0.0), 1.0)
        if self.closure < 0.02:
            self.closure = 0.0
        self.cmd = np.zeros(2)
        self.prev = np.zeros(6)
        self.odom_prev = self._odom(meas)
        self.seen = np.zeros(len(self.rects), bool)
        G = self.G
        self.map = self.GM.GridMap(1, G["map"], G["expert"], G["obstacles"]["tall_z"], "cpu")
        self.map.reset(torch.ones(1, dtype=torch.bool))
        idx = torch.zeros(1, dtype=torch.long)
        f = lambda a: torch.tensor([a], dtype=torch.float32)
        self.map.set_truth(idx, f(p["truth_boxes_o"]), f(p["truth_discs_o"]))
        self.map.plan(idx, f(p["pre_dock_o"]))
        self.tick = 0

    @torch.no_grad()
    def observe(self, meas):
        P, S = self.P, self.S
        pose = self._odom(meas)
        d_od = self._rel_pose(self.odom_prev, pose)
        self.odom_prev = pose
        v = self.v_sign * meas["base_v"] if "base_v" in meas else d_od[0] / self.dt
        w = meas.get("base_w", d_od[2] / self.dt)
        f32 = lambda a: torch.tensor([a], dtype=torch.float32)
        q = f32(meas["q"])
        tcp_b, R_hand = self.fk(q)
        ffrac = (f32(meas["finger_q"]) - self.q_open) / (self.q_closed - self.q_open)
        touch = P.grasp_detect(f32(self.closure), ffrac, f32(meas["finger_load"]), self.pc)
        held = touch.all(-1)
        none = {"ok": torch.zeros(1, dtype=torch.bool), "pos": torch.zeros(1, 3), "range": torch.zeros(1),
                "pose": torch.zeros(1, 3), "sides": torch.zeros(1)}
        tr = self.tr
        tr.step(f32(d_od), none, none, held, tcp_b, R_hand, f32(self.lift), dt=self.dt)
        o = tr.odom[0].numpy().astype(float)
        obj_b, up_b, goal_b = tr.bottle_b(), tr.up_b(), tr.goal_b()
        c, s = math.cos(o[2]), math.sin(o[2])
        dx, dy = self.edge_o[0] - o[0], self.edge_o[1] - o[1]
        edge_b = torch.tensor([[c * dx + s * dy, -s * dx + c * dy]], dtype=torch.float32)
        nrm_b = torch.tensor([[c * self.nrm_o[0] + s * self.nrm_o[1], -s * self.nrm_o[0] + c * self.nrm_o[1]]],
                             dtype=torch.float32)
        d = self.kin.reach_distance(obj_b, self.ring) * (~held).float()
        base = torch.cat([q, f32(meas["dq"]) * 0.2, ffrac, f32([self.closure]), f32(self.target) - q,
                          f32([v / self.max_v, w / self.max_w]), f32(self.cmd / [self.max_v, self.max_w]),
                          obj_b, up_b, tcp_b, obj_b - tcp_b, edge_b, nrm_b, touch.float(), d[:, None],
                          f32(self.prev)], -1)
        # seen obstacles / walls: the 4 nearest, base frame (cmrl.genenv.GenEnv.extra_obs)
        self._update_seen(o)
        R = self.rects
        dist = np.array([self._rect_dist(r, o[:2]) for r in R])
        ok = self.seen & (R[:, 7] > 0.5)
        dist = np.where(ok, dist, 1e3)
        near = np.argsort(dist, kind="stable")[:4]
        feat = []
        for k in near:
            pr = float(ok[k])
            r = R[k]
            ddx, ddy = r[0] - o[0], r[1] - o[1]
            th = r[2] - o[2]
            feat.append(np.array([c * ddx + s * ddy, -s * ddx + c * ddy, r[3], r[4], math.cos(2 * th),
                                  math.sin(2 * th), r[5], r[6], pr]) * pr)
        feat = torch.tensor(np.concatenate(feat)[None], dtype=torch.float32)
        cr, cost = self.map.carrot(tr.odom[:, :2], self.G["expert"]["lookahead"])
        route = torch.cat([S.rot2(cr - tr.odom[:, :2], tr.odom[:, 2]), (cost / 5.0).clamp(max=2.0)[:, None]], -1)
        obs = torch.cat([base, feat, route], -1)
        self.last = {"obs": obs, "goal_b": goal_b, "d": float(d[0]), "held": bool(held[0]),
                     "touch": touch[0].tolist(), "pose_o": o.tolist(), "bottle_b": obj_b[0].tolist(),
                     "route_b": route[0].tolist(), "seen": self.seen.copy()}
        return self.last

    @staticmethod
    def _rect_dist(r, p):
        c, s = math.cos(r[2]), math.sin(r[2])
        dx, dy = p[0] - r[0], p[1] - r[1]
        lx, ly = abs(c * dx + s * dy) - r[3], abs(-s * dx + c * dy) - r[4]
        return math.hypot(max(lx, 0.0), max(ly, 0.0)) + min(max(lx, ly), 0.0)

    @torch.no_grad()
    def step(self, meas):
        L = self.observe(meas)
        a = self.actor(L["obs"], L["goal_b"])
        a = np.clip(a[0].numpy().astype(float), -1, 1)
        if getattr(self, "action_filter", None) is not None:     # optional safety layer
            a = np.asarray(self.action_filter(a, self, meas, L), float)
        self.prev = a.copy()
        tgt = np.array([a[0] * (self.max_v if a[0] < 0 else self.v_back), a[1] * self.max_w])
        self.cmd = self.cmd + np.clip(tgt - self.cmd, -self.acc, self.acc)
        self.target = np.clip(self.target + a[2:5] * self.dmax_arm, self.lo, self.hi)
        self.closure = min(max(self.closure + 0.25 * a[5], 0.0), 1.0)
        fg = self.q_open + self.closure * (self.q_closed - self.q_open)
        d = L["d"]
        gb, ga = self.gates(d)
        g = self.gate
        zone = "near" if d <= g["d_near"] else ("far" if d >= g["d_far"] else "gray")
        self.tick += 1
        return {"base_v": float(self.v_sign * self.cmd[0]), "base_w": float(self.cmd[1]),   # Kobuki command
                "base_v_model": float(self.cmd[0]), "camera_first": bool(self.cmd[0] < -1e-3),
                "shoulder_yaw": float(self.target[0]), "elbow_pitch": float(self.target[1]),
                "wrist_roll": float(self.target[2]), "finger_right": fg, "finger_left": fg,
                "closure": self.closure, "zone": zone, "gate_base": gb, "gate_arm": ga, "reach_distance": d,
                "action": a.tolist(), "holding": L["held"], "pose_o": L["pose_o"], "bottle_b": L["bottle_b"],
                "route_b": L["route_b"]}
