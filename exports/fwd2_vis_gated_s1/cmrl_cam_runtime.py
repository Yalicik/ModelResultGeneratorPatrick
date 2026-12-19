"""Robot-side runtime for an exported camera-phase policy: ZED 2 depth + a bottle mask + Patrick's motor and base
sensors in, Kobuki command and absolute motor angles out (the same command dictionary as cmrl_runtime.py).
Needs numpy and torch (CPU). No MuJoCo, no ROS imports, no ZED SDK import: the caller passes the measurements.

    rt = CameraPolicyRuntime("exports/<policy>")
    rt.reset(meas)                 # once: robot stopped, arm in its start (stow) pose, bottle in view
    cmd = rt.step(meas)            # every tick, 10 Hz (policy.json rate_hz), starting with the same frame
    # until the bottle has been detected once, step() returns a zero command (the robot waits)

meas (SI units, radians):
    depth        (H, W) float32, metres: ZED MEASURE.DEPTH of the LEFT rectified image
                 (pyzed: InitParameters(coordinate_units=sl.UNIT.METER, depth_mode=NEURAL), zed.retrieve_measure(m,
                 sl.MEASURE.DEPTH), m.get_data();  ROS 2 wrapper: ~/depth/depth_registered, 32FC1).
                 NaN, +-inf and <= 0 are treated as invalid. Any resolution (HD720 recommended).
    calib        {"fx", "fy", "cx", "cy"}: rectified left intrinsics at that resolution
                 (pyzed: get_camera_information().camera_configuration.calibration_parameters.left_cam;
                 ROS 2: ~/left/color/rect/camera_info K).
    bottle_mask  (H, W) bool: the bottle in the left rectified image, e.g. YOLO-seg class "bottle"
                 (or a box filled as a mask). An all-False mask = not detected this frame.
    q, dq        [shoulder_yaw, elbow_pitch, wrist_roll]: DC05 encoder, RX-64 / AX-18A Present Position (rad) and
                 Present Speed (rad/s)
    finger_q     [finger_right, finger_left] AX-18A Present Position (rad, the model's joint convention)
    finger_load  [right, left] |Present Load| / 1023 (bits 0-9 of register 40, fraction of max torque)
    odom_pose    [x, y, yaw] Kobuki odometry pose in its odom frame (wheel encoders + gyro)
    q_goal       (reset only, optional) the arm servos' current Goal Position (rad); default q
    base_v, base_w (optional) measured speeds; default: odometry difference / tick

Base orientation (policy.json "kobuki_mount", one setting, camera-forward exports): the policy works in the model
base frame of the CAD (x = Kobuki bumper front, arm and ZED 2 at the rear, so camera-first driving is base_v < 0).
"flip": false keeps that. If the real robot turns out to have the arm / ZED on the bumper side, set "flip": true:
the runtime then sends base_v with the opposite sign (base_w unchanged: a 180 deg turn about z keeps yaw rates) and
adds 180 deg to the odometry heading it reads, so the same network drives camera-first without retraining.
Drive limit (policy.json command "v_back_max", camera-forward exports): model-frame forward (bumper-first) speed
is limited to v_back_max: v = a0 * max_v for a0 < 0, a0 * v_back_max for a0 > 0, as in training.

The depth and mask are resampled to the policy camera (policy.json camera: 160 x 90, the simulated ZED 2) by
nearest-pixel sampling at the low-resolution pixel centres, which is what the simulator renders (one ray per pixel),
and the intrinsics are scaled accordingly. Perception, tracking and the observation are those of the training
environment (perception.py is cmrl/perception.py; the export verification checks that this runtime reproduces the
simulator's observations and actions in closed loop).
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch


def _load_perception(folder: Path):
    spec = importlib.util.spec_from_file_location("cmrl_cam_perception", folder / "perception.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CameraPolicyRuntime:
    def __init__(self, folder: str | Path):
        self.dir = Path(folder)
        self.spec = s = json.loads((self.dir / "policy.json").read_text())
        self.P = _load_perception(self.dir)
        self.actor = torch.jit.load(str(self.dir / "actor.pt"), map_location="cpu").eval()
        cam = s["camera"]
        self.W, self.H = cam["width"], cam["height"]
        self.R = torch.tensor(cam["R_base_cam"], dtype=torch.float32)
        self.t = torch.tensor(cam["t_base_cam"], dtype=torch.float32)
        self.pool, self.dmax = cam["policy_pool"], cam["policy_dmax"]
        self.geom, self.pc = s["geometry"], s["perception"]
        c = s["command"]
        self.max_v, self.max_w = c["max_v"], c["max_w"]
        self.v_back = c.get("v_back_max", c["max_v"])          # bumper-first (model +x) limit; v1 exports: none
        self.flip = bool(s.get("kobuki_mount", {}).get("flip", False))
        self.v_sign = -1.0 if self.flip else 1.0               # model-frame v -> Kobuki command v
        self.yaw_off = math.pi if self.flip else 0.0           # Kobuki odometry heading -> model-frame heading
        self.acc = np.array([c["accel_v"], c["accel_w"]]) / s["rate_hz"]
        self.dmax_arm = np.array(c["arm_delta_max"])
        self.lo, self.hi = np.array(c["arm_lo"]), np.array(c["arm_hi"])
        self.q_open, self.q_closed = c["finger_open"], c["finger_closed"]
        self.ring = s["kinematics"]
        self.gate = s["gate"]
        self.fk = self.P.TorchFK(s["kinematics"], "cpu")
        self.dt = 1.0 / s["rate_hz"]
        self.lift = s["goal_lift_default"]

    # ---------------------------------------------------------------- helpers
    def reach_distance(self, obj_b):
        k = self.ring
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
        """Pose p1 relative to p0 (dx, dy, dyaw) in p0's frame."""
        c, s = math.cos(p0[2]), math.sin(p0[2])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dyaw = (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi
        return [c * dx + s * dy, -s * dx + c * dy, dyaw]

    # ---------------------------------------------------------------- control
    def reset(self, meas, goal_lift: float | None = None):
        self.tracker = self.P.Tracker(1, self.pc, "cpu")
        self.tracker.reset(torch.ones(1, dtype=torch.bool))
        self.target = np.array(meas.get("q_goal", meas["q"]), float)
        fq = float(np.mean(meas["finger_q"]))
        self.closure = min(max((fq - self.q_open) / (self.q_closed - self.q_open), 0.0), 1.0)
        if self.closure < 0.02:            # open gripper read through the 0.29 deg encoder quantisation
            self.closure = 0.0
        self.cmd = np.zeros(2)
        self.prev = np.zeros(6)
        if goal_lift is not None:
            self.lift = goal_lift
        self.odom_prev = self._odom(meas)
        self._K_cache = None

    def _odom(self, meas):
        """Kobuki odometry pose -> pose of the model base frame (kobuki_mount flip: heading + 180 deg)."""
        x, y, yaw = meas["odom_pose"]
        return [x, y, yaw + self.yaw_off]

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
        dt_ = torch.from_numpy(depth)[None]
        mk = torch.from_numpy(mask)[None]
        M, c = P.cam_to_base_tf(self.R, self.t, 1)
        cam_xy = self.t[:2]
        prior = None
        if self.pc.get("table_gate", False):          # camera-forward exports: previous tick's table track as ROI
            tb_p, yaw_p = self.tracker.table_b()
            prior = (tb_p, yaw_p, self.tracker.has_t.clone())
        bot, tab = P.measure_scene(dt_, mk, self.rays, M, c, cam_xy, K, self.R, self.t, self.geom, self.pc,
                                   table_prior=prior)
        q = torch.tensor([meas["q"]], dtype=torch.float32)
        tcp_b, R_hand = self.fk(q)
        ffrac = (torch.tensor([meas["finger_q"]], dtype=torch.float32) - self.q_open) / (self.q_closed - self.q_open)
        load = torch.tensor([meas["finger_load"]], dtype=torch.float32)
        touch = P.grasp_detect(torch.tensor([self.closure], dtype=torch.float32), ffrac, load, self.pc)
        held = touch.all(-1)
        tr = self.tracker
        tr.step(torch.tensor([d_od], dtype=torch.float32), bot, tab, held, tcp_b, R_hand,
                torch.tensor([self.lift], dtype=torch.float32), dt=self.dt)
        obj_b, up_b, goal_b = tr.bottle_b()[0], tr.up_b()[0], tr.goal_b()[0]
        tb, yaw_rel = tr.table_b()
        d_hat = self.reach_distance(obj_b.numpy()) * (0.0 if bool(held[0]) else 1.0)
        qn = np.asarray(meas["q"], float)
        obs = np.concatenate([qn, np.asarray(meas["dq"], float) * 0.2, ffrac[0].numpy(), [self.closure], self.target - qn,
                              [v / self.max_v, w / self.max_w], self.cmd / [self.max_v, self.max_w],
                              obj_b.numpy(), up_b.numpy(), tcp_b[0].numpy(), (obj_b - tcp_b[0]).numpy(), tb[0].numpy(),
                              [math.cos(float(yaw_rel[0])), -math.sin(float(yaw_rel[0]))], touch[0].float().numpy(),
                              [d_hat], self.prev]).astype(np.float32)
        aux = np.array([min(float(tr.age[0]) / 5.0, 1.0), float(tr.has[0]), float(tr.has_t[0]), float(tr.meas_ok[0])],
                       np.float32)
        img = P.pool_policy_image(dt_, mk, self.pool, self.dmax)
        self.last = {"obs": obs, "goal_b": goal_b.numpy().astype(np.float32), "aux": aux, "img": img, "d_hat": d_hat,
                     "held": bool(held[0]), "has_bottle": bool(tr.has[0]), "bottle_b": obj_b.numpy(),
                     "bottle_diameter": float(bot["diameter"][0]), "bottle_height": float(bot["height"][0]),
                     "bottle_measured": bool(tr.meas_ok[0]), "table_b": tb[0].numpy()}
        return self.last

    @torch.no_grad()
    def step(self, meas):
        L = self.sense(meas)
        if not L["has_bottle"]:          # no detection yet: hold still (as in training)
            a = np.zeros(6)
        else:
            a = self.actor(torch.from_numpy(L["obs"])[None], torch.from_numpy(L["goal_b"])[None],
                           torch.from_numpy(L["aux"])[None], L["img"], torch.tensor([L["d_hat"]], dtype=torch.float32))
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
                "bottle_diameter": L["bottle_diameter"], "bottle_height": L["bottle_height"],
                "bottle_measured": L["bottle_measured"], "table_b": L["table_b"].tolist()}
