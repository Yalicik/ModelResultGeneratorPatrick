"""Batched pick-and-hold environment for Patrick on MuJoCo Playground's simulator (MuJoCo Warp, torch tensors).

One instance holds `n` worlds on one device. Every quantity is a torch tensor of leading size n.

Task. The robot starts away from a 0.50 m table (`configs/task.yaml`), the bottle stands near a table edge. The
robot must drive to the table, grasp the bottle and hold it lifted. Goal-conditioned (HER): the goal is a 3-D
object position above the bottle's start (lift height U[goal_lift]); the achieved goal is the object position.

Actions, 6 in [-1, 1] (layout ACTION_NAMES):
  base_v, base_w      Kobuki forward speed and yaw rate, scaled by max_v / max_w, slew limited (accel_v / accel_w).
  d_yaw, d_pitch, d_roll   arm target increments, scaled by arm_delta_max per control step. The integrated targets
                      are the absolute motor angles sent to the robot (`policy.json` arm_mode "delta").
  d_closure           gripper closure increment (x 0.25 per step), closure in [0, 1] (0 open, 1 closed).
An action of zero holds everything: the base stops, the arm and gripper keep their targets. The gated policies
(cmrl.policy) rely on that: a masked model outputs zero.

Servo targets move toward the commanded targets at most max_speed * dt per physics step (DC05 / Dynamixel speed),
as in TotalProject/totalproject/sim/robot.py.

Observation (obs_dim values, robot-frame, every one measurable on the robot or given by the ROS scene, which the
user fixed as known; layout OBS_NAMES). Goals enter the networks separately, in the base frame.

Reward (per transition, recomputable for any goal, see `reward_fn`):
  r = -1[|ag' - g| > tol] + shaping (gamma Phi(s') - Phi(s)),  Phi = -w_phi |TCP - object|
Potential-based shaping (Ng et al. 1999) keeps the optimal policy; it does not depend on the goal, so HER
relabelling stays valid. Failures end the episode as absorbing states (`terminated`): chassis-table contact,
repeated arm-table contact, bottle tipped (> 45 deg) or on the floor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from .kin import ArmTable, TorchKin
from .scene import load_task, scene_xml

ACTION_NAMES = ["base_v", "base_w", "d_shoulder_yaw", "d_elbow_pitch", "d_wrist_roll", "d_closure"]
BASE_DIMS, ARM_DIMS = [0, 1], [2, 3, 4, 5]
OBS_NAMES = (["q_shoulder_yaw", "q_elbow_pitch", "q_wrist_roll", "dq_shoulder_yaw", "dq_elbow_pitch", "dq_wrist_roll",
              "q_finger_right", "q_finger_left", "closure_cmd", "tgt_err_yaw", "tgt_err_pitch", "tgt_err_roll",
              "base_v", "base_w", "cmd_v", "cmd_w",
              "obj_x", "obj_y", "obj_z", "obj_up_x", "obj_up_y", "obj_up_z",
              "tcp_x", "tcp_y", "tcp_z", "obj_tcp_x", "obj_tcp_y", "obj_tcp_z",
              "table_x", "table_y", "table_cos", "table_sin", "touch_right", "touch_left", "reach_dist"]
             + [f"prev_{a}" for a in ACTION_NAMES])
ARM_JOINTS = ("shoulder_yaw", "elbow_pitch", "wrist_roll")
FINGERS = ("finger_right", "finger_left")


def quat_yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_zaxis(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def to_base(p_world: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """World point(s) (..., 3) -> base frame, base = (x, y, yaw) (..., 3). z is kept (floor frame)."""
    c, s = torch.cos(base[..., 2]), torch.sin(base[..., 2])
    dx, dy = p_world[..., 0] - base[..., 0], p_world[..., 1] - base[..., 1]
    return torch.stack([c * dx + s * dy, -s * dx + c * dy, p_world[..., 2]], -1)


@dataclass
class StepOut:
    obs: torch.Tensor          # next observation (after auto-reset for done worlds: the new episode's first obs)
    goal: torch.Tensor         # goal (world) for `obs`
    reward: torch.Tensor
    terminated: torch.Tensor   # failure, absorbing
    truncated: torch.Tensor    # time limit
    info: dict                 # final_obs / final_base / ag_next etc. for the transition just taken


class PickHoldEnv:
    def __init__(self, n: int, task: dict | None = None, device: str = "cuda:0", seed: int = 0,
                 impl: str | None = None, gamma: float = 0.98, shaping: float = 1.0, auto_reset: bool = True,
                 obs_noise: float = 0.0, visual: bool = False, start_dist: tuple[float, float] | None = None,
                 dr: dict | None = None, zed_fovy: float | None = None, camfwd: dict | str | None = None):
        from reaf.simulation.torch import Simulator
        from .camfwd import obstacles_on, resolve
        self.task = task or load_task()
        T = self.task
        # camera-forward phase (configs/camfwd.yaml): drive limit, side stow, obstacles. None = phase-1 / v1 behaviour.
        self.cf = resolve(camfwd)
        self.has_obst = obstacles_on(self.cf)
        if self.cf:                                # start-distance / room overrides of this phase
            import copy as _copy
            self.task = T = _copy.deepcopy(T)
            for k in ("max_distance", "room_half", "min_clearance"):
                if k in self.cf.get("start", {}):
                    T["start"][k] = self.cf["start"][k]
        self.n, self.dev = n, torch.device(device)
        impl = impl or ("warp" if self.dev.type == "cuda" else "cpp")
        spec = mujoco.MjSpec.from_string(scene_xml(T, visual=visual, zed_fovy=zed_fovy,
                                                  obstacles=self.cf["obstacles"] if self.has_obst else None,
                                                  gen=getattr(self, "gen", None)))   # generalisation phase (cmrl.genenv)
        self.sim = Simulator(mj_spec=spec, nworld=n, xpu_device=device, impl=impl, nconmax=48, njmax=400)
        if self.dev.type == "cuda":
            import warp as wp
            self.stream = torch.cuda.ExternalStream(wp.get_stream(device).cuda_stream, device=self.dev)
            torch.cuda.set_stream(self.stream)     # torch work and Warp kernels on one stream: no races
        m = self.sim.mj_model
        self.m = m
        self.g = torch.Generator(device=self.dev).manual_seed(seed)
        self.gamma, self.shaping, self.auto_reset, self.obs_noise = gamma, shaping, auto_reset, obs_noise
        # domain randomisation (None = nominal). Keys, all optional:
        #   object_mass [lo, hi] scale, object_friction [lo, hi] (absolute), arm_gain [lo, hi] kp/kv scale,
        #   damping [lo, hi] scale, latency_p: probability per episode of a 1-tick command delay,
        #   obj_pos_noise: per-step std (m) of the bottle position estimate, obj_pos_bias: per-episode +- bound (m)
        self.dr = dr or {}
        # Evaluation-only sim-to-real perturbations (robustness sweeps, cmrl.evaluate --sweep); absent = nominal:
        #   latency_ticks k: delayed episodes (latency_p) execute the action from k ticks ago (default 1)
        #   substep_jitter j: control period scaled by U[1-j, 1+j] each tick (all worlds; control-rate jitter)
        #   encoder_quant q: arm and finger angles in the observation quantised to q rad (AX-18A: 0.29 deg)
        #   servo_deadband b: arm servos do not correct position errors smaller than b rad
        #   base_vel_noise s: measured base v, w noise, std s * max_v / max_w (odometry, wheel slip)
        self.act_hist = torch.zeros(n, max(int(self.dr.get("latency_ticks", 1)), 1), 6, device=self.dev)
        self.last_exec = torch.zeros(n, 6, device=self.dev)
        import random as _random
        self._py_rng = _random.Random(seed)
        c = T["control"]
        self.n_sub = int(round(1.0 / c["rate_hz"] / m.opt.timestep))
        self.dt = self.n_sub * m.opt.timestep
        self.max_steps = int(round(T["episode"]["time_limit"] / self.dt))
        self.hold_steps = int(round(T["episode"]["hold_time"] / self.dt))
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.dev)
        # ---- indices
        jq = lambda nm: int(m.jnt_qposadr[m.joint(nm).id])
        jd = lambda nm: int(m.jnt_dofadr[m.joint(nm).id])
        self.bq, self.bd = jq("base_free"), jd("base_free")
        self.oq, self.od = jq("object_free"), jd("object_free")
        self.arm_q = [jq(j) for j in ARM_JOINTS]
        self.arm_d = [jd(j) for j in ARM_JOINTS]
        self.fin_q = [jq(j) for j in FINGERS]
        self.act_arm = [m.actuator(j).id for j in ARM_JOINTS + FINGERS]
        self.act_wheel = [m.actuator("wheel_left").id, m.actuator("wheel_right").id]
        self.tcp_site = m.site("tcp").id
        sa = lambda nm: int(m.sensor_adr[m.sensor(nm).id])
        self.s_touch = [sa("touch_right"), sa("touch_left")]
        self.s_robot_table, self.s_obj_floor, self.s_obj_table = sa("robot_table"), sa("object_floor"), sa("object_table")
        self.chassis_geoms = None   # chassis contact is detected geometrically below (footprint vs table)
        lo = np.array([m.actuator_ctrlrange[i][0] for i in self.act_arm])
        hi = np.array([m.actuator_ctrlrange[i][1] for i in self.act_arm])
        self.ctrl_lo, self.ctrl_hi = f(lo), f(hi)
        ref = {j["name"]: j for j in load_ref_joints()}
        fs = 3.0
        self.servo_speed = f([ref[j]["max_speed_rad_s"] for j in ARM_JOINTS] + [fs, fs])
        self.q_open, self.q_closed = math.radians(c["closure_open_deg"]), math.radians(c["closure_closed_deg"])
        self.base_h = float(m.body("base_link").pos[2])
        self.max_v, self.max_w, self.acc_v, self.acc_w = c["max_v"], c["max_w"], c["accel_v"], c["accel_w"]
        self.arm_dmax = f(c["arm_delta_max"])
        self.wheel_r, self.wheel_sep, self.max_wheel = 0.035, 0.230, 8.01429
        # ---- task geometry
        self.top = T["table"]["height"]
        self.half = f(T["table"]["size_xy"]) / 2
        self.oh = T["object"]["height"]
        self.obj_z0 = self.top + self.oh / 2 + 0.001
        self.footprint = T["base"]["footprint_radius"]
        self.tab = ArmTable.build(T)
        self.kin = TorchKin(self.tab, T, self.dev)
        stow_yaw = self.cf["stow"]["shoulder_yaw"] if self.cf and self.cf["stow"].get("enabled") else 0.0
        self.q_stow = f([stow_yaw, float(self.kin.pitch_for_z(f([self.top + 0.25]), f([1.2]))[0]), 0.0])
        drv = (self.cf or {}).get("drive", {})
        self.v_back = drv["v_back_max"] if drv.get("enabled") else self.max_v   # bumper-first (v > 0) speed limit
        self.bank = None                      # optional layout bank (camera-forward teacher: rendered visible starts)
        if self.has_obst:
            from .camfwd import ObstacleSet
            self.obs_set = ObstacleSet(self.cf, self.dev)
            K = self.obs_set.K
            self.obst_mocap = [int(m.body_mocapid[m.body(f"obst{i}").id]) for i in range(K)]
            self.s_obst = [sa(f"robot_obst{i}") for i in range(K)]
            self.obst_pose = torch.zeros(n, K, 3, device=self.dev)
            self.obst_on = torch.zeros(n, K, dtype=torch.bool, device=self.dev)
        from .camfwd import route_on
        self.nav = None
        if route_on(self.cf):                     # privileged route observation (teacher_obs.route)
            from .expert_fwd import NavField
            self.nav = NavField(self)
        self.goal_lift = tuple(T["success"]["goal_lift"])
        self.tol = T["success"]["hold_tolerance"]
        self.start_dist = start_dist          # optional curriculum: (min, max) start clearance from the table
        # ---- state
        z = lambda *s: torch.zeros(n, *s, device=self.dev)
        self.goal = z(3)
        self.arm_goal = z(5)       # commanded targets: 3 arm + 2 fingers (rad)
        self.closure = z()
        self.cmd = z(2)            # current (v, w) after slew limiting
        self.prev_action = z(6)
        self.t = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.hold_count = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.arm_strikes = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.success_ever = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.obj_start = z(3)
        self.ep_stats = {k: z() for k in ("min_reach", "base_path", "arm_travel", "first_near_t", "grasp_t")}

    # ------------------------------------------------------------------ state access
    @property
    def d(self):
        return self.sim.data

    def base_pose(self) -> torch.Tensor:
        q = self.d.qpos[:, self.bq:self.bq + 7]
        return torch.stack([q[:, 0], q[:, 1], quat_yaw(q[:, 3:7])], -1)

    def obj_pos(self) -> torch.Tensor:
        return self.d.qpos[:, self.oq:self.oq + 3]

    def obj_up(self) -> torch.Tensor:
        return quat_zaxis(self.d.qpos[:, self.oq + 3:self.oq + 7])

    def tcp_world(self) -> torch.Tensor:
        return self.d.site_xpos[:, self.tcp_site]

    def touches(self) -> torch.Tensor:
        sd = self.d.sensordata
        return torch.stack([sd[:, self.s_touch[0]], sd[:, self.s_touch[1]]], -1) > 0

    def footprint_clearance(self, xy: torch.Tensor) -> torch.Tensor:
        p = xy.abs() - self.half
        out = torch.linalg.norm(torch.clamp(p, min=0.0), dim=-1)
        inside = torch.maximum(p[..., 0], p[..., 1])
        return torch.where((p > 0).any(-1), out, inside) - self.footprint

    # ------------------------------------------------------------------ reset
    def _rand(self, k, *shape):
        return torch.rand(k, *shape, generator=self.g, device=self.dev)

    def sample_layout(self, k: int):
        """Training / evaluation layouts: from the bank if one is set (camera-forward teacher), else freshly sampled."""
        if self.bank is not None:
            i = torch.randint(0, len(self.bank[0]), (k,), generator=self.g, device=self.dev)
            return tuple(b[i] for b in self.bank)
        return self._sample_fresh(k)

    def _sample_fresh(self, k: int, count=None):
        """Camera-forward phase: v1 positions, camera toward the bottle (+ offset), obstacles placed (unchecked
        visibility: cmrl.camenv renders and rejects). Otherwise the phase-1 layout."""
        obj, base = self._sample_basic(k)
        if not self.cf:
            return obj, base
        off = (self._rand(k) * 2 - 1) * self.cf["start"]["max_heading_offset"]
        beta = torch.atan2(obj[:, 1] - base[:, 1], obj[:, 0] - base[:, 0])
        base = torch.stack([base[:, 0], base[:, 1], wrap(beta + math.pi + off)], -1)
        if not self.has_obst:
            return obj, base
        from .camfwd import place_obstacles
        pose, on = place_obstacles(self, self.obs_set, obj, base, self.g, count=count)
        return obj, base, pose, on

    def _sample_basic(self, k: int):
        """Object on the table near an edge; robot start pose away from the table, uniform heading."""
        T = self.task
        o = T["object"]
        side = torch.randint(0, 4, (k,), generator=self.g, device=self.dev)
        depth = o["edge_margin"] + self._rand(k) * (o["max_depth"] - o["edge_margin"])
        along = (self._rand(k) * 2 - 1) * (self.half[0] - o["edge_margin"])
        # side 0: +x edge, 1: -x, 2: +y, 3: -y
        nx = torch.tensor([1.0, -1.0, 0.0, 0.0], device=self.dev)[side]
        ny = torch.tensor([0.0, 0.0, 1.0, -1.0], device=self.dev)[side]
        hx = self.half[0]
        ox = nx * (hx - depth) + (ny != 0) * along
        oy = ny * (hx - depth) + (nx != 0) * along
        obj = torch.stack([ox, oy, torch.full_like(ox, self.obj_z0)], -1)
        # robot: rejection-sample positions in the room with footprint clearance >= min_clearance
        s = T["start"]
        lo_c, hi_d = (self.start_dist or (s["min_clearance"], s["max_distance"]))
        pos = torch.zeros(k, 2, device=self.dev)
        todo = torch.ones(k, dtype=torch.bool, device=self.dev)
        for _ in range(100):
            cand = (self._rand(k, 2) * 2 - 1) * s["room_half"]
            ok = todo & (self.footprint_clearance(cand) >= lo_c) & (torch.linalg.norm(cand, dim=-1) <= max(hi_d, 0.7))
            pos[ok] = cand[ok]
            todo &= ~ok
            if not todo.any():
                break
        if todo.any():   # fallback: on the circle at max distance
            a = self._rand(int(todo.sum())) * 2 * math.pi
            pos[todo] = torch.stack([torch.cos(a), torch.sin(a)], -1) * max(hi_d, 0.7)
        yaw = (self._rand(k) * 2 - 1) * math.pi
        return obj, torch.cat([pos, yaw[:, None]], -1)

    def reset(self, mask: torch.Tensor | None = None, layout=None):
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        idx = mask.nonzero().squeeze(-1)
        k = len(idx)
        if k == 0:
            return self.observe(), self.goal
        self.sim.reset(mask)
        lay = layout if layout is not None else self.sample_layout(k)
        obj, base = lay[0], lay[1]
        if self.has_obst:
            pose = lay[2] if len(lay) > 2 else torch.zeros(k, self.obs_set.K, 3, device=self.dev)
            on = lay[3] if len(lay) > 3 else torch.zeros(k, self.obs_set.K, dtype=torch.bool, device=self.dev)
            self.obst_pose[idx], self.obst_on[idx] = pose, on
        qpos = self.d.qpos[:].clone()
        qvel = self.d.qvel[:].clone()
        qpos[idx, self.bq:self.bq + 3] = torch.stack([base[:, 0], base[:, 1], torch.full_like(base[:, 0], self.base_h)], -1)
        qpos[idx, self.bq + 3:self.bq + 7] = torch.stack([torch.cos(base[:, 2] / 2), torch.zeros_like(base[:, 2]),
                                                          torch.zeros_like(base[:, 2]), torch.sin(base[:, 2] / 2)], -1)
        qpos[idx, self.oq:self.oq + 3] = obj
        qpos[idx, self.oq + 3:self.oq + 7] = torch.tensor([1.0, 0, 0, 0], device=self.dev)
        for j, qa in enumerate(self.arm_q):
            qpos[idx, qa] = self.q_stow[j]
        for qa in self.fin_q:
            qpos[idx, qa] = self.q_open
        qvel[idx] = 0.0
        self.d.qpos[:] = qpos
        self.d.qvel[:] = qvel
        ag = torch.cat([self.q_stow, torch.full((2,), self.q_open, device=self.dev)])
        self.arm_goal[idx] = ag
        ctrl = self.d.ctrl[:].clone()
        ctrl[idx[:, None], torch.tensor(self.act_arm, device=self.dev)] = ag
        ctrl[idx[:, None], torch.tensor(self.act_wheel, device=self.dev)] = 0.0
        self.d.ctrl[:] = ctrl
        lift = self.goal_lift[0] + self._rand(k) * (self.goal_lift[1] - self.goal_lift[0])
        self.goal[idx] = obj + torch.stack([torch.zeros_like(lift), torch.zeros_like(lift), lift], -1)
        self.obj_start[idx] = obj
        mp = self.d.mocap_pos[:].clone()
        mp[idx, 0] = self.goal[idx]
        if self.has_obst:
            mq = self.d.mocap_quat[:].clone()
            for i, mid in enumerate(self.obst_mocap):
                z = torch.where(self.obst_on[idx, i], torch.zeros_like(lift), torch.full_like(lift, self.obs_set.park_z))
                mp[idx, mid] = torch.stack([self.obst_pose[idx, i, 0], self.obst_pose[idx, i, 1], z], -1)
                y = self.obst_pose[idx, i, 2]
                mq[idx, mid] = torch.stack([torch.cos(y / 2), torch.zeros_like(y), torch.zeros_like(y), torch.sin(y / 2)], -1)
            self.d.mocap_quat[:] = mq
        if getattr(self, "gen", None) is not None:   # generalisation phase: table, obstacles, walls (cmrl.genenv)
            self._gen_reset(idx, lay, mp)
        self.d.mocap_pos[:] = mp
        for buf in (self.closure, self.t, self.hold_count, self.arm_strikes):
            buf[idx] = 0
        self.cmd[idx] = 0.0
        self.prev_action[idx] = 0.0
        self.act_hist[idx] = 0.0
        self.success_ever[idx] = False
        for kk, v in self.ep_stats.items():
            v[idx] = 1e3 if kk == "min_reach" else (-1.0 if kk.endswith("_t") else 0.0)
        self._randomize(mask, idx)
        self.sim.forward()
        if self.nav is not None and not getattr(self, "_skip_nav", False):   # layout search: no route needed
            self.nav.plan(mask)
        return self.observe(), self.goal.clone()

    # ------------------------------------------------------------------ domain randomisation
    def obj_pos_est(self) -> torch.Tensor:
        """Bottle position as the robot would estimate it (ROS / perception): truth + episode bias + noise."""
        p = self.obj_pos()
        if self.dr.get("obj_pos_noise", 0) > 0 or self.dr.get("obj_pos_bias", 0) > 0:
            p = p + self.obj_bias + self.dr.get("obj_pos_noise", 0.0) * torch.randn(p.shape, generator=self.g, device=self.dev)
        return p

    def _randomize(self, mask, idx):
        k = len(idx)
        if not hasattr(self, "delayed"):
            self.delayed = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            self.obj_bias = torch.zeros(self.n, 3, device=self.dev)
        if not self.dr:
            return
        self.delayed[idx] = self._rand(k) < self.dr.get("latency_p", 0.0)
        b = self.dr.get("obj_pos_bias", 0.0)
        self.obj_bias[idx] = (self._rand(k, 3) * 2 - 1) * b * torch.tensor([1.0, 1.0, 0.3], device=self.dev)
        import mujoco as _mj
        model, spec = self.sim.model, self.sim.mj_spec
        if not hasattr(self, "_dr_bound"):
            O = _mj.mjtObj
            self._dr_bound = {
                "mass": model.bind_pattern(spec, O.mjOBJ_BODY, "object"),
                "fric": model.bind_pattern(spec, O.mjOBJ_GEOM, ("object", "object_neck")),
                "act": model.bind_pattern(spec, O.mjOBJ_ACTUATOR, ("shoulder_yaw", "elbow_pitch", "wrist_roll", "finger_right", "finger_left")),
            }
            if self.dr.get("object_friction_mode", "object") == "pair":     # flag: fingers take the same sample
                self._dr_bound["finger_fric"] = model.bind_pattern(spec, O.mjOBJ_GEOM, tuple(f"finger_{sd}_link_col{i}" for sd in ("right", "left") for i in range(3)))
            B = self._dr_bound
            self._dr_nom = {"mass": B["mass"].body_mass.clone(), "fric": B["fric"].geom_friction.clone(),
                            "gain": B["act"].gainprm.clone(), "bias": B["act"].biasprm.clone(),
                            "damp": model.dof_damping[0, self.arm_d].clone()}
        B, N = self._dr_bound, self._dr_nom
        n = self.n
        u = lambda lo, hi, *shape: lo + (hi - lo) * self._rand(n, *shape)
        exp = lambda nom: nom.expand(n, *nom.shape[1:]).clone()
        if "object_mass" in self.dr:
            sc = u(*self.dr["object_mass"])
            B["mass"].set("body_mass", exp(N["mass"]) * sc.view(-1, *([1] * (N["mass"].dim() - 1))), env_mask=mask)
            if self.dr.get("object_inertia_with_mass", False):   # flag: same shape, scaled density -> inertia scales too
                N.setdefault("inertia", B["mass"].body_inertia.clone())
                B["mass"].set("body_inertia", exp(N["inertia"]) * sc.view(-1, *([1] * (N["inertia"].dim() - 1))),
                              env_mask=mask)
        if "object_com_z" in self.dr:                        # flag: [lo, hi] m shift of the centre of mass (fill level)
            N.setdefault("ipos", B["mass"].body_ipos.clone())
            ip = exp(N["ipos"])
            ip[..., 2] = ip[..., 2] + u(*self.dr["object_com_z"])
            B["mass"].set("body_ipos", ip, env_mask=mask)
        if "object_friction" in self.dr:
            f = exp(N["fric"])
            fs = u(*self.dr["object_friction"], 1)
            f[..., 0] = fs
            B["fric"].set("geom_friction", f, env_mask=mask)
            if "finger_fric" in B:
                # MuJoCo combines equal-priority geoms by taking the larger friction, so with the fingers at 1.0 a
                # bottle sample below 1.0 does not change the pad-bottle contact. "pair": fingers take the sample too.
                N.setdefault("finger_fric", B["finger_fric"].geom_friction.clone())
                ff = exp(N["finger_fric"])
                ff[..., 0] = fs
                B["finger_fric"].set("geom_friction", ff, env_mask=mask)
        if "arm_gain" in self.dr:
            sc = u(*self.dr["arm_gain"], N["gain"].shape[1])
            g, b = exp(N["gain"]), exp(N["bias"])
            g[..., 0] = g[..., 0] * sc
            b[..., 1] = b[..., 1] * sc
            b[..., 2] = b[..., 2] * sc
            B["act"].set("gainprm", g, env_mask=mask)
            B["act"].set("biasprm", b, env_mask=mask)
        if "damping" in self.dr:
            cols = torch.tensor(self.arm_d, device=self.dev)
            model.dof_damping[idx[:, None], cols] = N["damp"] * u(*self.dr["damping"], len(self.arm_d))[idx]
        self.sim.set_const()

    # ------------------------------------------------------------------ observation
    def reach_dist(self, base=None, obj=None) -> torch.Tensor:
        """Gate input d: distance from the bottle to the arm's reach ring, 0 while it is held by both fingers
        (an object in the hand is within reach by definition; lifting moves it off the grasp-height ring)."""
        base = self.base_pose() if base is None else base
        obj = self.obj_pos() if obj is None else obj
        return self.kin.reach_distance(to_base(obj, base)) * (~self.touches().all(-1)).float()

    def observe(self) -> torch.Tensor:
        d = self.d
        base = self.base_pose()
        c, s = torch.cos(base[:, 2]), torch.sin(base[:, 2])
        q = torch.stack([d.qpos[:, i] for i in self.arm_q], -1)
        dq = torch.stack([d.qvel[:, i] for i in self.arm_d], -1)
        fq = torch.stack([d.qpos[:, i] for i in self.fin_q], -1)
        bv = d.qvel[:, self.bd:self.bd + 6]
        v_fwd = c * bv[:, 0] + s * bv[:, 1]
        if self.dr.get("encoder_quant", 0) > 0:
            qs = self.dr["encoder_quant"]
            q, fq = torch.round(q / qs) * qs, torch.round(fq / qs) * qs
        if self.dr.get("base_vel_noise", 0) > 0:
            sn = self.dr["base_vel_noise"]
            v_fwd = v_fwd + sn * self.max_v * torch.randn(v_fwd.shape, generator=self.g, device=self.dev)
            bv = bv.clone()
            bv[:, 5] += sn * self.max_w * torch.randn(bv[:, 5].shape, generator=self.g, device=self.dev)
        obj_b = to_base(self.obj_pos_est(), base)
        up = self.obj_up()
        up_b = torch.stack([c * up[:, 0] + s * up[:, 1], -s * up[:, 0] + c * up[:, 1], up[:, 2]], -1)
        tcp_b = to_base(self.tcp_world(), base)
        tab = to_base(torch.zeros_like(obj_b), base)[:, :2]
        o = torch.cat([q, dq * 0.2, (fq - self.q_open) / (self.q_closed - self.q_open), self.closure[:, None],
                       self.arm_goal[:, :3] - q, v_fwd[:, None] / self.max_v, bv[:, 5:6] / self.max_w,
                       self.cmd[:, :1] / self.max_v, self.cmd[:, 1:2] / self.max_w,
                       obj_b, up_b, tcp_b, obj_b - tcp_b, tab, torch.stack([c, -s], -1),
                       self.touches().float(), self.reach_dist(base)[:, None], self.prev_action], -1)
        if self.has_obst:                          # privileged obstacle state (teacher): appended after OBS_NAMES
            from .camfwd import obstacle_features
            o = torch.cat([o, obstacle_features(self, base)], -1)
        if self.nav is not None:
            from .camfwd import route_features
            o = torch.cat([o, route_features(self, base)], -1)
        if self.obs_noise > 0:
            o = o + self.obs_noise * torch.randn(o.shape, generator=self.g, device=self.dev)
        return o

    @property
    def obs_dim(self) -> int:
        from .camfwd import extra_obs_dim
        return len(OBS_NAMES) + extra_obs_dim(self.cf)

    # ------------------------------------------------------------------ reward (recomputable for HER)
    def potential(self) -> torch.Tensor:
        return -torch.linalg.norm(self.tcp_world() - self.obj_pos(), dim=-1)

    @staticmethod
    def reward_fn(ag_next, goal, phi, phi_next, gamma, shaping, tol):
        sparse = -(torch.linalg.norm(ag_next - goal, dim=-1) > tol).float()
        return sparse + shaping * (gamma * phi_next - phi)

    # ------------------------------------------------------------------ step
    def step(self, action: torch.Tensor) -> StepOut:
        d = self.d
        a = torch.clamp(action, -1.0, 1.0)
        if self.dr.get("latency_p", 0) > 0 and "latency_ticks" in self.dr:   # k-tick delay (evaluation sweeps)
            k = int(self.dr["latency_ticks"])
            a_exec = torch.where(self.delayed[:, None], self.act_hist[:, k - 1], a) if k > 0 else a
            self.act_hist = torch.cat([a[:, None], self.act_hist[:, :-1]], 1)
        elif self.dr.get("latency_p", 0) > 0:      # 1-tick command delay in the selected episodes
            a_exec = torch.where(self.delayed[:, None], self.prev_action, a)
        else:
            a_exec = a
        self.last_exec = a_exec
        a_cmd = a
        a = a_exec
        phi = self.potential()
        base0 = self.base_pose()
        q0 = torch.stack([d.qpos[:, i] for i in self.arm_q], -1)
        # base command with slew limits
        v_t = torch.where(a[:, 0] > 0, a[:, 0] * self.v_back, a[:, 0] * self.max_v)   # bumper-first capped
        tgt = torch.stack([v_t, a[:, 1] * self.max_w], -1)
        lim = torch.tensor([self.acc_v * self.dt, self.acc_w * self.dt], device=self.dev)
        self.cmd = self.cmd + torch.clamp(tgt - self.cmd, -lim, lim)
        v, w = self.cmd[:, 0], self.cmd[:, 1]
        wl = (v - w * self.wheel_sep / 2) / self.wheel_r
        wr = (v + w * self.wheel_sep / 2) / self.wheel_r
        sc = torch.clamp(torch.maximum(wl.abs(), wr.abs()) / self.max_wheel, min=1.0)
        # arm and gripper targets
        self.arm_goal[:, :3] = torch.clamp(self.arm_goal[:, :3] + a[:, 2:5] * self.arm_dmax, self.ctrl_lo[:3], self.ctrl_hi[:3])
        self.closure = torch.clamp(self.closure + 0.25 * a[:, 5], 0.0, 1.0)
        fg = self.q_open + self.closure * (self.q_closed - self.q_open)
        self.arm_goal[:, 3] = fg
        self.arm_goal[:, 4] = fg
        ctrl = d.ctrl[:].clone()
        ctrl[:, self.act_wheel[0]] = wl / sc
        ctrl[:, self.act_wheel[1]] = wr / sc
        aidx = torch.tensor(self.act_arm, device=self.dev)
        step_lim = self.servo_speed * self.sim.mj_model.opt.timestep
        cur = ctrl[:, aidx]
        strikes = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        obst_hit = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        goal_eff = self.arm_goal
        if self.dr.get("servo_deadband", 0) > 0:    # servo ignores position errors inside its deadband
            goal_eff = self.arm_goal.clone()
            hold = (self.arm_goal[:, :3] - q0).abs() < self.dr["servo_deadband"]
            goal_eff[:, :3] = torch.where(hold, q0, self.arm_goal[:, :3])
        n_sub = self.n_sub
        if self.dr.get("substep_jitter", 0) > 0:    # control period jitter, same for all worlds this tick
            j = self.dr["substep_jitter"]
            n_sub = max(1, int(round(self.n_sub * self._py_rng.uniform(1 - j, 1 + j))))
        for _ in range(n_sub):
            cur = cur + torch.clamp(goal_eff - cur, -step_lim, step_lim)
            ctrl[:, aidx] = cur
            d.ctrl[:] = ctrl
            self.sim.step()
            strikes |= d.sensordata[:, self.s_robot_table] > 0
            if self.has_obst or getattr(self, "gen", None) is not None:
                for adr in self.s_obst:
                    obst_hit |= d.sensordata[:, adr] > 0
        self.sim.forward()          # derived quantities (site positions, contact sensors) at the current state
        self.t += 1
        # ---- outcome
        base = self.base_pose()
        obj = self.obj_pos()
        up = self.obj_up()
        tilt = torch.rad2deg(torch.acos(torch.clamp(up[:, 2], -1, 1)))
        touch = self.touches()
        held = touch.all(-1)
        lifted = (obj[:, 2] - self.oh / 2) > self.top + self.task["success"]["lift_height"]
        upright = tilt < self.task["success"]["upright_tolerance_deg"]
        self.arm_strikes += strikes.long()
        chassis = self.footprint_clearance(base[:, :2]) < self.task["base"]["min_clearance_failure"]
        fell = (d.sensordata[:, self.s_obj_floor] > 0) | (obj[:, 2] < self.top - 0.05)
        tipped = (tilt > 45.0) & ~held
        nonfinite = ~torch.isfinite(d.qpos[:]).all(-1)
        terminated = chassis | (self.arm_strikes >= 5) | fell | tipped | nonfinite | obst_hit
        good = held & lifted & upright & ~terminated
        self.hold_count = torch.where(good, self.hold_count + 1, torch.zeros_like(self.hold_count))
        self.success_ever |= self.hold_count >= self.hold_steps
        truncated = (self.t >= self.max_steps) & ~terminated
        phi_next = self.potential()
        ag_next = obj.clone()
        reward = self.reward_fn(ag_next, self.goal, phi, phi_next, self.gamma, self.shaping, self.tol)
        # ---- episode stats
        rd = self.reach_dist(base, obj)
        st = self.ep_stats
        st["min_reach"] = torch.minimum(st["min_reach"], rd)
        st["base_path"] += torch.linalg.norm(base[:, :2] - base0[:, :2], dim=-1)
        q1 = torch.stack([d.qpos[:, i] for i in self.arm_q], -1)
        st["arm_travel"] += (q1 - q0).abs().sum(-1)
        st["first_near_t"] = torch.where((st["first_near_t"] < 0) & (rd < 0.015), self.t.float() * self.dt, st["first_near_t"])
        st["grasp_t"] = torch.where((st["grasp_t"] < 0) & held & lifted, self.t.float() * self.dt, st["grasp_t"])
        self.prev_action = a_cmd.clone()
        info = {"ag_next": ag_next, "phi": phi, "phi_next": phi_next, "base_next": base.clone(), "goal": self.goal.clone(),
                "held": held, "lifted": lifted, "tilt": tilt, "chassis": chassis, "arm_strike": self.arm_strikes >= 5,
                "arm_touch": self.arm_strikes > 0,         # any robot-table contact tick (arm_strike needs 5)
                "fell": fell, "tipped": tipped, "nonfinite": nonfinite, "obstacle": obst_hit, "success": self.success_ever.clone(),
                "reach_dist": rd, "t": self.t.clone()}
        obs_next = self.observe()
        done = terminated | truncated
        info["final_obs"] = obs_next
        info["episode"] = {k: v.clone() for k, v in st.items()}
        if self.auto_reset and done.any():
            info["final_obs"] = obs_next.clone()
            obs_next, _ = self.reset(done)
        return StepOut(obs_next, self.goal.clone(), reward, terminated, truncated, info)


def load_ref_joints():
    import yaml
    from .scene import ROOT
    return yaml.safe_load((ROOT / "configs" / "robot_reference.yaml").read_text())["arm"]["joints"]
