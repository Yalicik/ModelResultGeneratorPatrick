"""Generalisation-phase environment (configs/gen.yaml): random tables, obstacles, rooms and starts, with the ZED 2
rendered every step to build the obstacle map that both the teacher's and the student's routes are planned on.

GenEnv extends CamPickHoldEnv (same physics, reward, success and failures as cmrl.env; camera, motor sensors and the
bottle tracker of the camera phase) with:
  * per-world scenes from cmrl.gen (table shape / size / height / pose, obstacles of 11 kinds with random sizes, walls)
    and visible-start layouts (rendered, >= min_px bottle pixels) that also pass a route-feasibility check on the
    true geometry;
  * per-world table height: success / fall tests, the reach ring (gate input) and the expert's arm targets follow it;
  * maps (cmrl.genmap): `tmap` is the teacher's map (ZED depth placed with the true base pose relative to the start);
    with perception=True a second map `smap` uses the student's wheel-odometry + gyro pose, as on the robot. The
    route (carrot + cost-to-go) of the teacher / expert is planned on tmap to the true pre-dock point, the student's
    on smap to the pre-dock point of its own estimates (bottle track, table height, table normal from smap).
    route_map="truth" plans the teacher's route on the true geometry instead (full-knowledge reference expert);
  * privileged observation (teacher): cmrl.env OBS_NAMES with the table features replaced by the local table edge at
    the bottle (edge point and outward normal, base frame), the 4 nearest *seen* obstacles / walls (seen = rendered in
    the ZED view within the map range at least once this episode), and the route (3).
The student's inputs (self.cam, perception=True): est_obs (same 41-value layout from estimates), est_goal, aux, the
route from smap, the egocentric map crop of smap and the policy depth image.
"""
from __future__ import annotations

import hashlib
import json
import math

import torch

from .camenv import CamPickHoldEnv
from .env import OBS_NAMES, PickHoldEnv, to_base, wrap
from .gen import (NB, NC, SceneSampler, dock_from, footprint_rects, gen_geom_arrays, gen_geom_names,
                  gen_mocap, obstacle_geoms, rect_dist, resolve_gen, table_geoms, table_normal, wall_geoms)
from .genmap import GridMap
from .gensense import KinLite, StudentSense, arm_points, rot2
from .perception import cam_to_base_tf
from .scene import ROOT

N_SLOTS_FEAT = 4
OBST_FEAT = ["x", "y", "hx", "hy", "c2", "s2", "h", "tall", "on"]
GEN_BASE_NAMES = [n.replace("table_x", "edge_x").replace("table_y", "edge_y").replace("table_cos", "nrm_x")
                  .replace("table_sin", "nrm_y") for n in OBS_NAMES]
GEN_OBST_NAMES = [f"obst{k}_{f}" for k in range(N_SLOTS_FEAT) for f in OBST_FEAT]
GEN_ROUTE_NAMES = ["route_x", "route_y", "route_cost"]
GEN_OBS_NAMES = GEN_BASE_NAMES + GEN_OBST_NAMES + GEN_ROUTE_NAMES
N_BASE = len(OBS_NAMES)
AUX_NAMES = ["bottle_age", "has_bottle", "has_table", "bottle_measured"]


def rel_pose(world, start):
    """Pose `world` (n, 3) expressed in the frame of `start` (n, 3) (odometry frame of the episode)."""
    c, s = torch.cos(start[:, 2]), torch.sin(start[:, 2])
    dx, dy = world[:, 0] - start[:, 0], world[:, 1] - start[:, 1]
    return torch.stack([c * dx + s * dy, -s * dx + c * dy, wrap(world[:, 2] - start[:, 2])], -1)


def from_rel(p, start):
    """Odometry-frame points (n, 2) -> world (n, 2)."""
    c, s = torch.cos(start[:, 2]), torch.sin(start[:, 2])
    return torch.stack([start[:, 0] + c * p[:, 0] - s * p[:, 1], start[:, 1] + s * p[:, 0] + c * p[:, 1]], -1)


class GenEnv(CamPickHoldEnv):
    def __init__(self, n: int, gen="configs/gen.yaml", family: str = "train", perception: bool = False,
                 route_map: str = "depth", **kw):
        G = resolve_gen(gen)
        self.gen, self.family, self.perception, self.route_map = G, family, perception, route_map
        kw.pop("camfwd", None)
        cf = {"drive": dict(G["drive"]), "stow": {"enabled": G["stow"]["enabled"], "shoulder_yaw": G["stow"]["shoulder_yaw"]},
              "start": {}, "perception": dict(G.get("perception", {}))}
        super().__init__(n, camfwd=cf, **kw)
        m, dev = self.sim.mj_model, self.dev
        K = self.K = G["obstacles"]["slots"]
        gid = lambda nm: m.geom(nm).id
        self.gen_geoms = torch.tensor([gid(nm) for nm in gen_geom_names(K)], device=dev)
        mid = lambda nm: int(m.body_mocapid[m.body(nm).id])
        self.mc_table, self.mc_walls = mid("table"), mid("walls")
        self.mc_obst = [mid(f"gobst{k}") for k in range(K)]
        assert int(m.body_mocapid[m.body("goal").id]) == 0
        sa = lambda nm: int(m.sensor_adr[m.sensor(nm).id])
        self.s_obst = [sa(f"robot_gobst{k}") for k in range(K)] + [sa("robot_walls")]
        lut = torch.full((m.ngeom + 1,), -1, dtype=torch.long, device=dev)
        for k in range(K):
            for j in range(NB):
                lut[gid(f"gobst{k}_b{j}")] = k
            for j in range(NC):
                lut[gid(f"gobst{k}_c{j}")] = k
        for i in range(4):
            lut[gid(f"wall{i}")] = K + i
        self.slot_lut = lut
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
        if "episode" in G:                  # phase episode length (configs/gen.yaml episode.time_limit)
            self.max_steps = int(round(G["episode"]["time_limit"] / self.dt))
        # per-world task geometry
        self.top = torch.full((n,), float(self.task["table"]["height"]), device=dev)
        self.kin.build_ring_table(self.task)
        self.ring = self.kin.ring_for(self.top)
        st = G["stow"]
        self.q_stow = f([st["shoulder_yaw"], float(self.kin.pitch_for_z(f([st["tcp_z"]]), f([1.2]))[0]), 0.0])
        self.sampler = SceneSampler(G, self.kin, dev, self.footprint, self.oh)
        z = lambda *s: torch.zeros(n, *s, device=dev)
        self.lay_table, self.lay_obst, self.lay_room = z(7), z(K, 9), z(5)
        self.lay_on = torch.zeros(n, K, dtype=torch.bool, device=dev)
        self.nrm_w, self.edge_d = z(2), z()
        self.dock_w, self.pre_w, self.h_w, self.psi_w = z(2), z(2), z(2), z()
        self.start_w = z(3)
        self.rects = z(K + 4, 8)
        self.seen = torch.zeros(n, K + 4, dtype=torch.bool, device=dev)
        Mc, E, tz = G["map"], G["expert"], G["obstacles"]["tall_z"]
        self.tmap = GridMap(n, Mc, E, tz, dev)
        self.route_t = z(3)                 # teacher route features (base frame carrot, cost / 5)
        self.carrot_t = z(2)                # teacher carrot, odometry frame
        self.stagger = torch.arange(n, device=dev) % int(Mc["replan_every"])
        self.ss, self.smap = None, None
        if perception is True:              # student side (cmrl.gensense: the same code as the robot runtime)
            self.kin_lite = KinLite(KinLite.export(self.kin), dev)
            geom = {"r0": self.r0, "h0": self.h0, "neck_h": self.neck_h}
            self.ss = StudentSense(n, G, self.pc, self.kin_lite, self.fk, geom, self.task["table"]["height"], dev)
            self.tracker = self.ss.tracker
            self.smap = self.ss.smap

    # ------------------------------------------------------------------ dimensions
    @property
    def obs_dim(self) -> int:
        return len(GEN_OBS_NAMES)

    # ------------------------------------------------------------------ geometry
    def footprint_clearance(self, xy):
        """Footprint circle to the table outline (negative = overlap), per world."""
        from .gen import table_sdf
        return table_sdf(self.lay_table, xy) - self.footprint

    def reach_dist(self, base=None, obj=None):
        base = self.base_pose() if base is None else base
        obj = self.obj_pos() if obj is None else obj
        return self.kin.reach_distance(to_base(obj, base), ring=self.ring) * (~self.touches().all(-1)).float()

    # ------------------------------------------------------------------ scene application
    def _gen_reset(self, idx, lay, mp):
        """Called from PickHoldEnv.reset: per-world geoms (batched model fields), mocap poses, derived geometry."""
        G = self.gen
        obj, base, table, obst, on, room = lay[:6]
        k, K, dev = len(idx), self.K, self.dev
        self.lay_table[idx], self.lay_obst[idx], self.lay_on[idx], self.lay_room[idx] = table, obst, on, room
        self.top[idx] = table[:, 4]
        self.ring = self.kin.ring_for(self.top)
        pos, size, aabb, rbound = gen_geom_arrays(G, table, obst, room)
        M = self.sim.model
        ii, gg = idx[:, None], self.gen_geoms[None]
        M.geom_pos[ii, gg] = pos
        M.geom_size[ii, gg] = size
        M.geom_aabb[ii, gg] = aabb
        M.geom_rbound[ii, gg] = rbound
        t_pos, t_quat, o_pos, o_quat, w_pos, w_quat = gen_mocap(G, table, obst, on)
        mq = self.d.mocap_quat[:].clone()
        mp[idx, self.mc_table], mq[idx, self.mc_table] = t_pos, t_quat
        for j, mc in enumerate(self.mc_obst):
            mp[idx, mc], mq[idx, mc] = o_pos[:, j], o_quat[:, j]
        mp[idx, self.mc_walls], mq[idx, self.mc_walls] = w_pos, w_quat
        self.d.mocap_quat[:] = mq
        # derived geometry: true local normal, dock, pre-dock; obstacle rectangles; maps
        nrm, delta = table_normal(table, obj[:, :2], G["object"]["normal_radius"])
        dock, psi, pre, h = dock_from(self.kin, obj[:, :2], nrm, table[:, 4] + self.oh / 2, G["expert"]["predock"])
        self.nrm_w[idx], self.edge_d[idx] = nrm, delta
        self.dock_w[idx], self.psi_w[idx], self.pre_w[idx], self.h_w[idx] = dock, psi, pre, h
        self.start_w[idx] = base
        self.rects[idx] = footprint_rects(obst, on, room, G)
        self.seen[idx] = False
        mask = torch.zeros(self.n, dtype=torch.bool, device=dev)
        mask[idx] = True
        self.tmap.reset(mask)
        if self.ss is not None:
            self.ss.reset(mask)
        if self.route_map == "truth":
            self._truth_map(idx, self.tmap)
        self.route_t[idx] = 0.0

    def _truth_prims(self, idx):
        """True geometry of worlds idx as oriented boxes / discs in their odometry frames (start pose)."""
        G = self.gen
        table, obst, room, start = self.lay_table[idx], self.lay_obst[idx], self.lay_room[idx], self.start_w[idx]
        k, K = len(idx), self.K
        T = G["table"]
        top_b, cyl_t, _ = table_geoms(table, T["thickness"], T["leg"])
        boxes, cyls, bact, cact = obstacle_geoms(obst[..., 0].round().long(), obst[..., 4:])
        walls = wall_geoms(room, G["room"]["wall_height"], G["room"]["wall_thickness"])

        def place(px, py, cx, cy, yaw):              # body-frame offsets -> world
            c, s = torch.cos(yaw), torch.sin(yaw)
            return cx + c * px - s * py, cy + s * px + c * py

        def odom(x, y, yaw):                          # world -> odometry frame of each world
            sh = x.shape
            st = start.view(k, *([1] * (len(sh) - 1)), 3)
            c, s = torch.cos(st[..., 2]), torch.sin(st[..., 2])
            dx, dy = x - st[..., 0], y - st[..., 1]
            return c * dx + s * dy, -s * dx + c * dy, yaw - st[..., 2]

        bl = []
        # table top box (rect / oval centre part)
        x, y = place(top_b[:, 0], top_b[:, 1], table[:, 1], table[:, 2], table[:, 3])
        ox, oy, oyaw = odom(x, y, table[:, 3])
        bl.append(torch.stack([ox, oy, oyaw, top_b[:, 3], top_b[:, 4], table[:, 4]], -1)[:, None])
        # obstacles
        on = self.lay_on[idx]
        x, y = place(boxes[..., 0], boxes[..., 1], obst[:, :, None, 1], obst[:, :, None, 2], obst[:, :, None, 3])
        ox, oy, oyaw = odom(x, y, obst[:, :, None, 3].expand_as(x))
        act = bact & on[:, :, None]
        bx = torch.stack([ox, oy, oyaw, torch.where(act, boxes[..., 3], 0.0), torch.where(act, boxes[..., 4], 0.0),
                          boxes[..., 2] + boxes[..., 5]], -1)
        bl.append(bx.view(k, -1, 6))
        # walls
        ox, oy, oyaw = odom(walls[..., 0], walls[..., 1], torch.zeros_like(walls[..., 0]))
        won = (room[:, 0] > 0.5)[:, None]
        bl.append(torch.stack([ox, oy, oyaw, torch.where(won, walls[..., 3], 0.0), torch.where(won, walls[..., 4], 0.0),
                               2 * walls[..., 5]], -1))
        dl = []
        x, y = place(cyl_t[..., 0], cyl_t[..., 1], table[:, None, 1], table[:, None, 2], table[:, None, 3])
        ox, oy, _ = odom(x, y, torch.zeros_like(x))
        tabc = cyl_t[..., 2] > 0
        dl.append(torch.stack([ox, oy, torch.where(tabc, cyl_t[..., 3], 0.0), table[:, None, 4].expand_as(ox)], -1))
        x, y = place(cyls[..., 0], cyls[..., 1], obst[:, :, None, 1], obst[:, :, None, 2], obst[:, :, None, 3])
        ox, oy, _ = odom(x, y, torch.zeros_like(x))
        act = cact & on[:, :, None]
        dl.append(torch.stack([ox, oy, torch.where(act, cyls[..., 3], 0.0), cyls[..., 2] + cyls[..., 4]], -1).view(k, -1, 4))
        return torch.cat(bl, 1), torch.cat(dl, 1)

    def _truth_map(self, idx, gmap):
        boxes, discs = self._truth_prims(idx)
        gmap.set_truth(idx, boxes, discs)

    # ------------------------------------------------------------------ layouts
    def visible_layouts(self, seed: int, count: int, family: str | None = None, max_rounds: int = 200):
        """`count` layouts of `family` (default: this env's) with the bottle visible at the start (rendered) and a
        route from the start to the pre-dock point on the true geometry with the expert's inflation. Deterministic for
        (seed, n). Uses this env's worlds (resets them)."""
        fam = family or self.family
        st = self.gen["start"]
        g_state = self.g.get_state()
        self.g.manual_seed(seed)
        outs, got, rounds = None, 0, 0
        saved_rm = self.route_map
        self.route_map = "truth"
        self._layout_search = True
        try:
            while got < count:
                rounds += 1
                if rounds > max_rounds:
                    raise RuntimeError(f"visible_layouts: {got}/{count} after {max_rounds} rounds ({fam})")
                lay = self.sampler.sample(fam, self.g, self.n)
                PickHoldEnv.reset(self, layout=lay)
                Z, seg, _ = self.zed.render_raw()
                bottle = torch.isin(seg, self.zed.bottle_geoms)
                npx = bottle.sum((1, 2))
                zmin = torch.where(bottle, Z, torch.full_like(Z, 99.0)).amin((1, 2))
                good = (npx >= st["min_px"]) & (zmin > self.zed.zmin)
                good &= self.feasible()
                ok = good.nonzero().squeeze(-1)[: count - got]
                part = [a[ok] for a in lay]
                outs = part if outs is None else [torch.cat([o, p]) for o, p in zip(outs, part)]
                got += len(ok)
        finally:
            self.route_map = saved_rm
            self._layout_search = False
            self.g.set_state(g_state)
        return tuple(o[:count] for o in outs)

    @torch.no_grad()
    def feasible(self):
        """Route from the start (odometry origin) to the pre-dock point with blocked cells impassable, on the truth map
        of the current layouts (set by _gen_reset with route_map truth)."""
        all_ = torch.arange(self.n, device=self.dev)
        goal = rel_pose(torch.cat([self.pre_w, torch.zeros_like(self.pre_w[:, :1])], -1), self.start_w)[:, :2]
        self.tmap.plan(all_, goal, impassable=True, free_at=torch.zeros_like(goal))
        return self.tmap.value_at(torch.zeros(self.n, 2, device=self.dev)) < 100.0

    def layouts_cached(self, seed: int, count: int, family: str | None = None):
        fam = family or self.family
        # settings that do not change layouts are left out of the key (perception, episode length, planner-only map
        # options); layouts depend on the scene sampler and the feasibility check (truth map + expert inflation)
        G = {k: v for k, v in self.gen.items() if k not in ("perception", "episode")}
        G["map"] = {k: v for k, v in G["map"].items() if k not in ("shadow_fill", "replan_every", "crop", "crop_res")}
        key = hashlib.sha1(json.dumps([G, fam, seed, count, self.n], sort_keys=True).encode()).hexdigest()[:16]
        p = ROOT / ".cache" / "gen_layouts" / f"{fam}_{seed}_{count}_{key}.pt"
        if p.exists():
            return tuple(t.to(self.dev) for t in torch.load(p, map_location=self.dev))
        lay = self.visible_layouts(seed, count, fam)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tuple(t.cpu() for t in lay), p)
        return lay

    def build_bank(self, seed: int, size: int = 32768):
        self.bank = self.layouts_cached(seed, size)
        return self.bank

    def sample_layout(self, k: int):
        if self.bank is None:
            raise RuntimeError("GenEnv: build_bank(seed) or reset with explicit layouts")
        i = torch.randint(0, len(self.bank[0]), (k,), generator=self.g, device=self.dev)
        return tuple(b[i] for b in self.bank)

    # ------------------------------------------------------------------ reset / step
    def reset(self, mask=None, layout=None):
        obs, goal = super().reset(mask, layout)
        if not self._in_step and not getattr(self, "_layout_search", False):
            obs[:, N_BASE:] = self.extra_obs()
        return obs, goal

    def step(self, action):
        if self.perception:            # as the robot runtime: wait for the first bottle detection
            action = torch.where(self.tracker.has[:, None], action, torch.zeros_like(action))
        self._in_step = True
        try:
            out = PickHoldEnv.step(self, action)
        finally:
            self._in_step = False
        done = out.terminated | out.truncated
        first = done if self.auto_reset else torch.zeros_like(done)
        self.sense(first=first)
        ex = self.extra_obs()
        out.obs[:, N_BASE:] = ex
        if self.auto_reset and done.any():
            fo = out.info["final_obs"]
            fo[~done, N_BASE:] = ex[~done]
        return out

    # ------------------------------------------------------------------ sensing, maps, routes
    @torch.no_grad()
    def sense(self, first):
        if getattr(self, "_layout_search", False):
            return {}
        n, dev, G = self.n, self.dev, self.gen
        Mc = G["map"]
        fr = self.zed.capture(first=first)
        M, c = cam_to_base_tf(self.zed.R, self.zed.t, n, self.zed.ep["dR"], self.zed.ep["dt"])
        # seen obstacles / walls (privileged teacher features): rendered within the map range
        seg, Zt = fr["seg"], fr["depth_true"]
        slot = self.slot_lut[seg.clamp(min=0)].masked_fill(seg < 0, -1)
        vis = (slot >= 0) & (Zt > 0) & (Zt <= Mc["max_range"])
        cnt = torch.zeros(n, self.K + 5, device=dev)
        cnt.scatter_add_(1, torch.where(vis, slot + 1, torch.zeros_like(slot)).view(n, -1), vis.float().view(n, -1))
        self.seen |= cnt[:, 1:] >= 2
        # points of this frame (base frame)
        Zf = fr["depth"].reshape(n, -1)
        P = torch.nan_to_num(Zf)[..., None] * torch.einsum("kj,nij->nki", self.rays, M) + c[:, None, :]
        valid = torch.isfinite(Zf) & (Zf <= Mc["max_range"])
        q_true = torch.stack([self.d.qpos[:, i] for i in self.arm_q], -1)
        pose_t = rel_pose(self.base_pose(), self.start_w)
        if self.route_map != "truth":
            self.tmap.integrate(P, valid, pose_t, arm_points(self.fk, q_true))
        tick = self.t
        due_s = first | ((tick + self.stagger) % int(Mc["replan_every"]) == 0)     # student schedule (= runtime)
        due = first.clone() if self.route_map == "truth" else due_s           # truth map is fixed: plan once
        idx = due.nonzero().squeeze(-1)
        if len(idx):
            goal_t = rel_pose(torch.cat([self.pre_w, torch.zeros_like(self.pre_w[:, :1])], -1), self.start_w)[:, :2]
            self.tmap.plan(idx, goal_t[idx])
        E = G["expert"]
        cr, cost = self.tmap.carrot(pose_t[:, :2], E["lookahead"])
        self.carrot_t = cr
        self.route_t = torch.cat([rot2(cr - pose_t[:, :2], pose_t[:, 2]), (cost / 5.0).clamp(max=2.0)[:, None]], -1)
        if self.perception == "legacy":     # previous phase's camera pipeline (square-table tracker), zero-shot rows
            out = CamPickHoldEnv._sense_frame(self, fr, first)
        else:
            out = {"frame": fr}
            if self.perception:
                out.update(self._student_sense(fr, P, valid, M, c, first, due_s.nonzero().squeeze(-1)))
        self.cam = out
        return out

    def _student_sense(self, fr, P, valid, M, c, first, due_idx):
        meas = self.sensors.read()
        due = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        due[due_idx] = True
        return self.ss.step(fr["depth"], fr["mask"], self.rays, M, c, self.cam_xy, self.Kd, meas, self.closure,
                            self.arm_goal[:, :3], self.cmd, self.prev_action, self.lift(), self.max_v, self.max_w,
                            self.dt, due)

    # ------------------------------------------------------------------ privileged observation
    def observe(self):
        o = PickHoldEnv.observe(self)            # cmrl.env layout; table columns replaced below
        base = self.base_pose()
        i = OBS_NAMES.index("table_x")
        obj = self.obj_start[:, :2]
        edge_w = obj + self.edge_d[:, None] * self.nrm_w
        o[:, i:i + 2] = to_base(torch.cat([edge_w, torch.zeros_like(edge_w[:, :1])], -1), base)[:, :2]
        o[:, i + 2:i + 4] = rot2(self.nrm_w, base[:, 2])
        return torch.cat([o, self.extra_obs(base)], -1)

    def extra_obs(self, base=None):
        """Seen obstacle / wall features (4 x 9) and the teacher route (3)."""
        base = self.base_pose() if base is None else base
        R = self.rects
        dist = rect_dist(R, base[:, :2])
        ok = self.seen & (R[..., 7] > 0.5)
        dist = torch.where(ok, dist, torch.full_like(dist, 1e3))
        near = torch.argsort(dist, -1)[:, :N_SLOTS_FEAT]
        g = lambda t: torch.gather(t, 1, near)
        present = g(ok.float())
        c, s = torch.cos(base[:, 2])[:, None], torch.sin(base[:, 2])[:, None]
        dx, dy = g(R[..., 0]) - base[:, 0, None], g(R[..., 1]) - base[:, 1, None]
        th = g(R[..., 2]) - base[:, 2, None]
        feat = torch.stack([c * dx + s * dy, -s * dx + c * dy, g(R[..., 3]), g(R[..., 4]), torch.cos(2 * th),
                            torch.sin(2 * th), g(R[..., 5]), g(R[..., 6]), present], -1) * present[..., None]
        return torch.cat([feat.reshape(self.n, -1), self.route_t], -1)

    # ------------------------------------------------------------------ expert helpers
    def carrot_world(self):
        """Teacher route carrot in the world frame."""
        return from_rel(self.carrot_t, self.start_w)

    # ------------------------------------------------------------------ diagnostics
    def est_errors(self):
        base = self.base_pose()
        c = self.cam
        obj_true = to_base(self.obj_pos(), base)
        i = OBS_NAMES.index("obj_x")
        ss = self.ss
        e = {"bottle_xy": torch.linalg.norm(c["est_obs"][:, i:i + 2] - obj_true[:, :2], dim=-1),
             "d": (c["d_hat"] - self.reach_dist(base)).abs(),
             "table_h": (ss.h_est - self.top).abs().masked_fill(~ss.has_h, float("nan"))}
        nrm_true_o = rot2(self.nrm_w, self.start_w[:, 2])
        cosang = (ss.nrm_s * nrm_true_o).sum(-1).clamp(-1, 1)
        e["normal_deg"] = torch.rad2deg(torch.acos(cosang))
        e["pre_dock"] = torch.linalg.norm(ss.pre_s - rel_pose(torch.cat([self.pre_w, torch.zeros_like(self.pre_w[:, :1])], -1),
                                                               self.start_w)[:, :2], dim=-1)
        return e
