"""CPU MuJoCo rendering of generalisation-phase scenes (EGL offscreen): top-down overviews of layouts and replays
of recorded trajectories (qpos per step) with the same per-world geometry as the GPU simulation (cmrl.gen)."""
from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux"):     # EGL offscreen (headless); macOS / Windows use their default GL
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from .gen import gen_geom_arrays, gen_geom_names, gen_mocap
from .scene import load_task, scene_xml


class LayoutApplier:
    """Puts layout rows (cmrl.gen tuples) into a CPU MuJoCo model built with scene_xml(..., gen=G): per-episode geom
    sizes / positions of the table, obstacle slots and walls, their mocap poses, the robot start and the bottle.
    Used by the offscreen renderer below and by the live viewer (cmrl.play --gen)."""

    def __init__(self, G: dict, m: mujoco.MjModel):
        self.G, self.m = G, m
        self.gids = np.array([m.geom(nm).id for nm in gen_geom_names(G["obstacles"]["slots"])])
        mid = lambda nm: int(m.body_mocapid[m.body(nm).id])
        self.mc_table, self.mc_walls = mid("table"), mid("walls")
        self.mc_obst = [mid(f"gobst{k}") for k in range(G["obstacles"]["slots"])]
        self.bq = m.jnt_qposadr[m.joint("base_free").id]
        self.oq = m.jnt_qposadr[m.joint("object_free").id]

    def apply(self, d: mujoco.MjData, lay, i: int, forward: bool = True):
        obj, base, table, obst, on, room = (t[i:i + 1].detach().float().cpu() for t in lay[:6])
        pos, size, aabb, rb = gen_geom_arrays(self.G, table, obst, room)
        m = self.m
        m.geom_pos[self.gids] = pos[0].numpy()
        m.geom_size[self.gids] = size[0].numpy()
        m.geom_aabb[self.gids] = aabb[0].reshape(-1, 6).numpy()
        m.geom_rbound[self.gids] = rb[0].numpy()
        t_pos, t_quat, o_pos, o_quat, w_pos, w_quat = gen_mocap(self.G, table, obst, on.bool())
        d.mocap_pos[self.mc_table], d.mocap_quat[self.mc_table] = t_pos[0].numpy(), t_quat[0].numpy()
        for j, mc in enumerate(self.mc_obst):
            d.mocap_pos[mc], d.mocap_quat[mc] = o_pos[0, j].numpy(), o_quat[0, j].numpy()
        d.mocap_pos[self.mc_walls], d.mocap_quat[self.mc_walls] = w_pos[0].numpy(), w_quat[0].numpy()
        b, o = base[0].numpy(), obj[0].numpy()
        d.qpos[self.bq:self.bq + 7] = [b[0], b[1], m.body("base_link").pos[2], np.cos(b[2] / 2), 0, 0, np.sin(b[2] / 2)]
        d.qpos[self.oq:self.oq + 7] = [o[0], o[1], o[2], 1, 0, 0, 0]
        if forward:
            mujoco.mj_forward(m, d)


def gen_model(G: dict, task=None, offscreen=(640, 480)) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(scene_xml(task or load_task(), visual=True, offscreen=offscreen, gen=G))


class GenRenderer:
    def __init__(self, G: dict, width: int = 480, height: int = 480, task=None):
        self.G = G
        self.m = gen_model(G, task, (max(width, 640), max(height, 480)))
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, height, width)
        self.app = LayoutApplier(G, self.m)

    def set_layout(self, lay, i: int):
        """Geometry of layout row i (lay = (obj, base, table, obst, on, room) tensors)."""
        self.app.apply(self.d, lay, i)

    def set_qpos(self, qpos, goal=None):
        self.d.qpos[:] = qpos
        if goal is not None:
            self.d.mocap_pos[0] = goal
        mujoco.mj_forward(self.m, self.d)

    def top(self, centre, distance: float = 6.5, elevation: float = -89.0, azimuth: float = 90.0):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [centre[0], centre[1], 0.3]
        cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth
        self.r.update_scene(self.d, cam)
        return self.r.render().copy()

    def follow(self, centre, yaw: float, distance: float = 3.2, elevation: float = -35.0):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [centre[0], centre[1], 0.4]
        cam.distance, cam.elevation, cam.azimuth = distance, elevation, float(np.degrees(yaw)) + 180.0
        self.r.update_scene(self.d, cam)
        return self.r.render().copy()

    def zed(self):
        self.r.update_scene(self.d, "zed2_left")
        return self.r.render().copy()


def overview_grid(G, lay, idx, path, cols: int = 4, size: int = 360, labels=None):
    """PNG grid of top-down views of layout rows idx (start pose and bottle visible; the camera looks along -x)."""
    import imageio
    rd = GenRenderer(G, size, size)
    tiles = []
    for t, i in enumerate(idx):
        rd.set_layout(lay, i)
        tb, b = lay[2][i].cpu().numpy(), lay[1][i].cpu().numpy()
        c = 0.5 * (tb[1:3] + b[:2])
        dist = 2.2 + 1.2 * float(np.linalg.norm(tb[1:3] - b[:2]))
        img = rd.top(c, distance=dist)
        if labels is not None:
            from .render import _caption
            img = _caption(img, labels[t])
        tiles.append(img)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[r * cols:(r + 1) * cols], 1) for r in range(len(tiles) // cols)]
    imageio.imwrite(path, np.concatenate(rows, 0))
    return path
