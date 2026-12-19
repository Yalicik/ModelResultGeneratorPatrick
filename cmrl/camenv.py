"""Camera-phase environment: the pick-and-hold task of cmrl.env, observed only through the simulated ZED 2 and
Patrick's motor / base sensors.

CamPickHoldEnv extends PickHoldEnv (same physics, reward, success, failures) with:
  * visible start poses: every episode starts from a layout drawn from a bank of layouts in which the bottle is
    visible in the ZED 2 left view (rendered: >= start.min_px bottle pixels at 160 x 90 and beyond the 0.3 m minimum
    depth). The stowed arm hides the image centre, so the heading is "rear toward the bottle" plus an offset, and
    the layout is rejected unless the bottle is actually seen;
  * after every control step: ZED 2 capture (cmrl.zed), sensor readings (cmrl.sensors), perception and tracking
    (cmrl.perception) -> `self.cam`:
        est_obs  (n, 41)   the state policy's observation layout (cmrl.env OBS_NAMES) built from estimates only
        est_goal (n, 3)    goal in the base frame: tracked bottle + lift
        aux      (n, 4)    bottle track age / 5 s (clipped), has bottle track, has table track, bottle measured now
        img      (n, 2, 45, 80)  policy image: depth / 4 m (0 = invalid) and the detector mask
        d_hat    (n,)      gate input from the estimate (0 when the grasp detector says holding)
    The privileged observation (`out.obs`, `env.goal`) stays available for the teacher's labels and for diagnostics.
"""
from __future__ import annotations

import math

import torch

from .env import OBS_NAMES, PickHoldEnv, to_base
from .perception import TorchFK, Tracker, cam_to_base_tf, camera_rays, grasp_detect, kin_chain, measure_scene
from .sensors import RobotSensors
from .zed import ZedSim, load_camera_cfg, pool_policy_image, zed_fovy

AUX_NAMES = ["bottle_age", "has_bottle", "has_table", "bottle_measured"]


class CamPickHoldEnv(PickHoldEnv):
    def __init__(self, n: int, cam_mode: str = "nominal", cam_overrides: dict | None = None, rgb: bool = False,
                 cam_cfg: dict | None = None, **kw):
        self.cam_cfg = cam_cfg or load_camera_cfg()
        kw.setdefault("seed", 0)
        super().__init__(n, visual=True, zed_fovy=zed_fovy(self.cam_cfg), **kw)
        seed = kw["seed"]
        self.zed = ZedSim(self, self.cam_cfg, cam_mode, rgb=rgb, seed=seed, overrides=cam_overrides)
        self.sensors = RobotSensors(self, self.cam_cfg, seed=seed)
        self.kin_chain = kin_chain(self.sim.mj_model)
        self.fk = TorchFK(self.kin_chain, self.dev)
        self.pc = dict(self.cam_cfg["perception"])
        if self.cf and self.cf.get("perception"):      # camera-forward phase overrides (table flatness test)
            self.pc.update(self.cf["perception"])
        self.tracker = Tracker(n, self.pc, self.dev)
        self.Kd = {"fx": self.zed.K.f, "fy": self.zed.K.f, "cx": self.zed.K.cx, "cy": self.zed.K.cy}
        o = self.task["object"]
        self.r0, self.h0, self.neck_h = o["radius"], o["height"], o["neck"]["height"]
        self.cam_xy = self.zed.t[:2]
        self.pg = torch.Generator(device=self.dev).manual_seed(seed + 99)
        self.rays = camera_rays(self.Kd, self.zed.H, self.zed.W, self.dev)
        self.geom = {"r0": o["radius"], "h0": o["height"], "neck_h": o["neck"]["height"], "table_z": self.top,
                     "table_size": float(self.half[0] * 2)}
        self.bank = None
        self._in_step = False
        self.cam = {}
        self.use_true_touch = False

    # ------------------------------------------------------------------ visible start layouts
    def visible_layouts(self, seed: int, count: int, max_rounds: int = 40, obst_count=None):
        """`count` layouts (obj (count, 3), base (count, 3)[, obstacle poses, placed mask]) in which the bottle is
        visible at reset, deterministic for (seed, n). Uses this env's worlds to render candidates (resets their state).
        Camera-forward phase: obst_count None = config range, int = fixed number of obstacles."""
        if self.cf:
            return self._visible_fwd(seed, count, max_rounds, obst_count)
        st = self.cam_cfg["start"]
        g_state = self.g.get_state()
        self.g.manual_seed(seed)
        objs, bases = [], []
        got = 0
        while got < count:
            obj, base = PickHoldEnv._sample_basic(self, self.n)
            todo = torch.ones(self.n, dtype=torch.bool, device=self.dev)
            for it in range(max_rounds):
                if it % 10 == 9:
                    _, b2 = PickHoldEnv._sample_basic(self, self.n)
                    base = torch.where(todo[:, None], b2, base)
                beta = torch.atan2(obj[:, 1] - base[:, 1], obj[:, 0] - base[:, 0])
                off = (torch.rand(self.n, generator=self.g, device=self.dev) * 2 - 1) * st["max_heading_offset"]
                yaw = torch.remainder(beta + 2 * math.pi + off, 2 * math.pi) - math.pi
                base = torch.where(todo[:, None], torch.stack([base[:, 0], base[:, 1], yaw], -1), base)
                PickHoldEnv.reset(self, layout=(obj, base))
                Z, seg, _ = self.zed.render_raw()
                bottle = torch.isin(seg, self.zed.bottle_geoms)
                npx = bottle.sum((1, 2))
                zmin = torch.where(bottle, Z, torch.full_like(Z, 99.0)).amin((1, 2))
                todo &= ~((npx >= st["min_px"]) & (zmin > self.zed.zmin))
                if not todo.any():
                    break
            ok = (~todo).nonzero().squeeze(-1)
            objs.append(obj[ok])
            bases.append(base[ok])
            got += len(ok)
        self.g.set_state(g_state)
        return torch.cat(objs)[:count], torch.cat(bases)[:count]

    def _visible_fwd(self, seed, count, max_rounds, obst_count):
        """Camera-forward layouts: fresh layouts (camera toward the bottle + offset, obstacles placed), rendered with
        the obstacles in place; rejected and redrawn until the bottle is seen (configs/camfwd.yaml start)."""
        st = self.cf["start"]
        g_state = self.g.get_state()
        self.g.manual_seed(seed)
        self._skip_nav = True              # the route observation is not needed while searching layouts
        sel = lambda m, a, b: torch.where(m.view(-1, *([1] * (a.dim() - 1))), a, b)
        outs, got = None, 0
        while got < count:
            lay = list(PickHoldEnv._sample_fresh(self, self.n, count=obst_count))
            todo = torch.ones(self.n, dtype=torch.bool, device=self.dev)
            for it in range(max_rounds):
                if it > 0:
                    new = PickHoldEnv._sample_fresh(self, self.n, count=obst_count)
                    lay = [sel(todo, a, b) for a, b in zip(new, lay)]
                PickHoldEnv.reset(self, layout=tuple(lay))
                Z, seg, _ = self.zed.render_raw()
                bottle = torch.isin(seg, self.zed.bottle_geoms)
                npx = bottle.sum((1, 2))
                zmin = torch.where(bottle, Z, torch.full_like(Z, 99.0)).amin((1, 2))
                good = (npx >= st["min_px"]) & (zmin > self.zed.zmin)
                if obst_count is not None and len(lay) > 3:   # fixed count (evaluation): every requested obstacle placed
                    good &= lay[3].sum(1) >= obst_count
                todo &= ~good
                if not todo.any():
                    break
            ok = (~todo).nonzero().squeeze(-1)
            part = [a[ok] for a in lay]
            outs = part if outs is None else [torch.cat([o, p]) for o, p in zip(outs, part)]
            got += len(ok)
        self.g.set_state(g_state)
        self._skip_nav = False
        return tuple(o[:count] for o in outs)

    def build_bank(self, seed: int, size: int = 32768):
        self.bank = self.visible_layouts(seed, size)
        return self.bank

    def sample_layout(self, k: int):
        if self.bank is None:
            raise RuntimeError("CamPickHoldEnv: call build_bank(seed) or reset with explicit layouts")
        i = torch.randint(0, len(self.bank[0]), (k,), generator=self.g, device=self.dev)
        return tuple(b[i] for b in self.bank)

    # ------------------------------------------------------------------ reset / step
    def reset(self, mask=None, layout=None):
        obs, goal = super().reset(mask, layout)
        m = torch.ones(self.n, dtype=torch.bool, device=self.dev) if mask is None else mask
        self.zed.reset(m)
        self.sensors.reset(m)
        self.tracker.reset(m)
        if not self._in_step:
            self.sense(first=m)
        return obs, goal

    def step(self, action):
        # no bottle track yet (detector missed the first frames): the robot waits, as the robot runtime does
        action = torch.where(self.tracker.has[:, None], action, torch.zeros_like(action))
        self._in_step = True
        try:
            out = super().step(action)
        finally:
            self._in_step = False
        first = (out.terminated | out.truncated) if self.auto_reset else torch.zeros_like(out.terminated)
        self.sense(first=first)
        return out

    # ------------------------------------------------------------------ sensing
    def lift(self):
        return self.goal[:, 2] - self.obj_start[:, 2]

    @torch.no_grad()
    def sense(self, first):
        return self._sense_frame(self.zed.capture(first=first), first)

    @torch.no_grad()
    def _sense_frame(self, fr, first):
        """Perception of one captured frame (split from sense() so the generalisation env can reuse it unchanged)."""
        pc = self.pc
        meas = self.sensors.read()
        M, c = cam_to_base_tf(self.zed.R, self.zed.t, self.n, self.zed.ep["dR"], self.zed.ep["dt"])
        prior = None
        if pc.get("table_gate", False):              # camera-forward phase: previous tick's table track as ROI
            tb_p, yaw_p = self.tracker.table_b()
            prior = (tb_p, yaw_p, self.tracker.has_t & ~first)
        bot, tab = measure_scene(fr["depth"], fr["mask"], self.rays, M, c, self.cam_xy, self.Kd, self.zed.R,
                                 self.zed.t, self.geom, pc, gen=self.pg, table_prior=prior)
        tcp_b, R_hand = self.fk(meas["q"])
        touch_hat = grasp_detect(self.closure, meas["finger_frac"], meas["finger_load"], pc)
        if self.use_true_touch:
            touch_hat = self.touches()
        held_hat = touch_hat.all(-1)
        self.tracker.step(meas["d_odom"], bot, tab, held_hat, tcp_b, R_hand, self.lift(), dt=self.dt)
        tr = self.tracker
        obj_b, up_b, goal_b = tr.bottle_b(), tr.up_b(), tr.goal_b()
        tb, yaw_rel = tr.table_b()
        d_hat = self.kin.reach_distance(obj_b) * (~held_hat).float()
        q = meas["q"]
        est = torch.cat([q, meas["dq"] * 0.2, meas["finger_frac"], self.closure[:, None], self.arm_goal[:, :3] - q,
                         meas["v"][:, None] / self.max_v, meas["w"][:, None] / self.max_w,
                         self.cmd[:, :1] / self.max_v, self.cmd[:, 1:2] / self.max_w,
                         obj_b, up_b, tcp_b, obj_b - tcp_b, tb, torch.stack([torch.cos(yaw_rel), -torch.sin(yaw_rel)], -1),
                         touch_hat.float(), d_hat[:, None], self.prev_action], -1)
        aux = torch.stack([(tr.age / 5.0).clamp(max=1.0), tr.has.float(), tr.has_t.float(), tr.meas_ok.float()], -1)
        self.cam = {"est_obs": est, "est_goal": goal_b, "aux": aux, "d_hat": d_hat, "held_hat": held_hat,
                    "touch_hat": touch_hat, "img": pool_policy_image(fr["depth"], fr["mask"]), "frame": fr,
                    "bottle_meas": bot, "table_meas": tab, "tcp_b": tcp_b}
        return self.cam

    # ------------------------------------------------------------------ diagnostics
    def est_errors(self):
        """Estimate errors vs the simulator state (diagnostics only)."""
        base = self.base_pose()
        obj_true = to_base(self.obj_pos(), base)
        c = self.cam
        e = {"bottle_xy": torch.linalg.norm(c["est_obs"][:, OBS_NAMES.index("obj_x"):OBS_NAMES.index("obj_x") + 2]
                                            - obj_true[:, :2], dim=-1),
             "bottle_z": (c["est_obs"][:, OBS_NAMES.index("obj_z")] - obj_true[:, 2]).abs(),
             "d": (c["d_hat"] - self.reach_dist(base)).abs()}
        tab_true = to_base(torch.zeros_like(obj_true), base)[:, :2]
        i = OBS_NAMES.index("table_x")
        e["table_xy"] = torch.linalg.norm(c["est_obs"][:, i:i + 2] - tab_true, dim=-1)
        yaw_true = base[:, 2]
        yaw_est = torch.atan2(-c["est_obs"][:, i + 3], c["est_obs"][:, i + 2])
        e["table_yaw_mod90"] = (torch.remainder(yaw_est - yaw_true + math.pi / 4, math.pi / 2) - math.pi / 4).abs()
        bm = c["bottle_meas"]
        e["meas_ok"] = bm["ok"]
        e["meas_xy"] = torch.where(bm["ok"], torch.linalg.norm(bm["pos"][:, :2] - obj_true[:, :2], dim=-1),
                                   torch.full_like(bm["pos"][:, 0], float("nan")))
        e["diameter"] = bm["diameter"]
        e["height"] = bm["height"]
        e["touch_true"] = self.touches()
        return e
