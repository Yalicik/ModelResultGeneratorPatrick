"""The scene geometry and scene check of the replica, on the CPU and for one scene (no simulator, no GPU).

LiteScene computes what deploy/teacher_scene.check_scene reads from the simulated environment (cmrl.genenv): the
layout, the local table normal at the bottle, the dock and pre-dock point (cmrl.gen dock_from), the obstacle
footprints and the route feasibility on the true geometry (GenEnv.feasible, the same planner and inflation). The
replica (deploy/pmc/pmc_replica.py) runs the same functions on the GPU; there the table normal differs by up to
~0.25 deg (float rounding), so the dock shown here can differ from the replica's by ~3 mm.
"""
from __future__ import annotations

import math
import sys

import torch

from .scene_io import ROOT, normalise

sys.path.insert(0, str(ROOT / "deploy"))

from cmrl.gen import (dock_from, footprint_rects, load_gen, obstacle_geoms, table_geoms,  # noqa: E402
                      table_normal, table_sdf)
from cmrl.genenv import GenEnv, rel_pose  # noqa: E402
from cmrl.genmap import GridMap  # noqa: E402
from cmrl.kin import ArmTable, TorchKin  # noqa: E402
from cmrl.scene import load_task  # noqa: E402
from teacher_scene import TRAINED, check_scene, scene_layout  # noqa: E402


class LiteScene:
    # GenEnv methods that only read the attributes set below
    _truth_prims = GenEnv._truth_prims
    _truth_map = GenEnv._truth_map
    feasible = GenEnv.feasible

    def __init__(self):
        self.gen = G = load_gen()
        self.task = T = load_task()
        self.dev = torch.device("cpu")
        self.n = 1
        self.K = int(G["obstacles"]["slots"])
        self.footprint = float(T["base"]["footprint_radius"])
        self.oh = float(T["object"]["height"])
        self.kin = TorchKin(ArmTable.build(T), T, "cpu")
        self.kin.build_ring_table(T)
        self.tmap = GridMap(1, G["map"], G["expert"], G["obstacles"]["tall_z"], "cpu")
        self.sc = None

    @torch.no_grad()
    def set(self, sc: dict) -> "LiteScene":
        """Derived geometry of a scene (the floor frame of the scene file)."""
        G = self.gen
        self.sc = sc = normalise(sc)
        obj, base, table, obst, on, room = scene_layout(sc, self.K, self.oh, "cpu")
        self.obj_start, self.start_w, self.lay_table, self.lay_obst, self.lay_on, self.lay_room = obj, base, table, obst, on, room
        self.nrm_w, self.edge_d = table_normal(table, obj[:, :2], G["object"]["normal_radius"])
        self.dock_w, self.psi_w, self.pre_w, self.h_w = dock_from(self.kin, obj[:, :2], self.nrm_w,
                                                                 table[:, 4] + self.oh / 2, G["expert"]["predock"])
        self.rects = footprint_rects(obst, on, room, G)
        self.tmap.reset(torch.ones(1, dtype=torch.bool))
        self._truth_map(torch.arange(1), self.tmap)
        return self

    def check(self, sc: dict | None = None) -> list[tuple[str, str]]:
        """deploy/teacher_scene.check_scene on this scene: [(level, message)], level WARN or BLOCK."""
        try:
            if sc is not None:
                self.set(sc)
            return check_scene(self, self.sc)
        except (ValueError, KeyError, TypeError, IndexError) as e:
            return [("BLOCK", f"scene cannot be built: {e}")]

    # ------------------------------------------------------------------ geometry for drawing / sheets
    def dock(self):
        """Dock pose in the floor frame: (x, y, camera_yaw_rad); the base +x (bumper) heading is psi."""
        d = self.dock_w[0]
        return float(d[0]), float(d[1]), _wrap(float(self.psi_w[0]) + math.pi)

    def pre_dock(self):
        p = self.pre_w[0]
        return float(p[0]), float(p[1])

    def normal(self):
        n = self.nrm_w[0]
        return float(n[0]), float(n[1])

    def bottle_depth(self) -> float:
        """Distance from the bottle centre to the table edge (positive = inside the top)."""
        return -float(table_sdf(self.lay_table[0], self.obj_start[0, :2]))

    def start_table_dist(self) -> float:
        return float(table_sdf(self.lay_table[0], self.start_w[0, :2]))

    def camera_off_deg(self) -> float:
        b, o = self.start_w[0], self.obj_start[0]
        beta = math.atan2(float(o[1] - b[1]), float(o[0] - b[0]))
        return math.degrees(abs(_wrap(float(b[2]) + math.pi - beta)))

    def table_sdf_grid(self, xs, ys):
        X, Y = torch.meshgrid(torch.as_tensor(xs, dtype=torch.float32), torch.as_tensor(ys, dtype=torch.float32),
                              indexing="xy")
        return table_sdf(self.lay_table[0], torch.stack([X, Y], -1)).numpy()

    def table_parts(self):
        """Table top outline and legs in the floor frame: dict(shape, poly (top outline points), legs [(x, y, r)])."""
        t = self.lay_table[0]
        shp, cx, cy, yaw, h, a, b = (float(v) for v in t)
        G = self.gen["table"]
        _, _, legs = table_geoms(t[None], G["thickness"], G["leg"])
        c, s = math.cos(yaw), math.sin(yaw)
        tw = lambda px, py: (cx + c * px - s * py, cy + s * px + c * py)
        if int(round(shp)) == 0:
            loc = [(a, b), (-a, b), (-a, -b), (a, -b)]
        elif int(round(shp)) == 1:
            loc = [(a * math.cos(q), a * math.sin(q)) for q in [2 * math.pi * i / 72 for i in range(72)]]
        else:
            seg = max(a - b, 0.0)
            loc = ([(seg + b * math.cos(q), b * math.sin(q)) for q in [-math.pi / 2 + math.pi * i / 36 for i in range(37)]]
                   + [(-seg + b * math.cos(q), b * math.sin(q)) for q in [math.pi / 2 + math.pi * i / 36 for i in range(37)]])
        poly = [tw(px, py) for px, py in loc]
        L = legs[0]
        leg_pts = [(*tw(float(L[i, 0]), float(L[i, 1])), float(L[i, 3])) for i in range(4)]
        return {"shape": int(round(shp)), "poly": poly, "legs": leg_pts, "height": h}

    def obstacle_parts(self):
        """Per active obstacle: dict(index, kind, top, boxes [(corners)], discs [(x, y, r)]) in the floor frame."""
        from cmrl.gen import KINDS
        out = []
        for k in range(self.K):
            if not bool(self.lay_on[0, k]):
                continue
            o = self.lay_obst[0, k]
            kind = int(round(float(o[0])))
            boxes, cyls, bact, cact = obstacle_geoms(torch.tensor([kind]), o[None, 4:])
            ox, oy, yaw = float(o[1]), float(o[2]), float(o[3])
            c, s = math.cos(yaw), math.sin(yaw)
            tw = lambda px, py: (ox + c * px - s * py, oy + s * px + c * py)
            bl, dl, top = [], [], 0.0
            for j in range(boxes.shape[1]):
                if not bool(bact[0, j]):
                    continue
                px, py, pz, hx, hy, hz = (float(v) for v in boxes[0, j])
                bl.append([tw(px + sx * hx, py + sy * hy) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
                top = max(top, pz + hz)
            for j in range(cyls.shape[1]):
                if not bool(cact[0, j]):
                    continue
                px, py, pz, r, hh = (float(v) for v in cyls[0, j])
                dl.append((*tw(px, py), r))
                top = max(top, pz + hh)
            out.append({"index": k, "kind": KINDS[kind], "top": top, "boxes": bl, "discs": dl,
                        "tall": top > float(self.gen["obstacles"]["tall_z"])})
        return out

    def obstacle_hit(self, x: float, y: float) -> int | None:
        """Index of the obstacle whose footprint rectangle contains (x, y)."""
        R = self.rects[0]
        for k in range(self.K):
            r = R[k]
            if float(r[7]) < 0.5:
                continue
            c, s = math.cos(float(r[2])), math.sin(float(r[2]))
            dx, dy = x - float(r[0]), y - float(r[1])
            if abs(c * dx + s * dy) <= float(r[3]) + 0.02 and abs(-s * dx + c * dy) <= float(r[4]) + 0.02:
                return k
        return None

    def odom_of_floor(self, xy):
        """Floor points (n, 2) -> the start's odometry frame (model base: +x = bumper side, CAD mount)."""
        p = torch.as_tensor(xy, dtype=torch.float32).view(-1, 2)
        st = self.start_w.expand(len(p), 3)
        return rel_pose(torch.cat([p, torch.zeros(len(p), 1)], -1), st)[:, :2].numpy()


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


__all__ = ["LiteScene", "TRAINED"]
