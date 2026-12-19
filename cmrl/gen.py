"""Generalisation phase (configs/gen.yaml): procedural scenes for the pick-and-hold task, batched in torch.

A scene ("layout") is a tuple of tensors, one row per world, so layouts can be banked, cached and replayed:
    obj   (k, 3)      bottle position (world)
    base  (k, 3)      robot start (x, y, yaw)
    table (k, 7)      [shape, cx, cy, yaw, height, a, b]   shape 0 rect (a, b half sides), 1 round (a = b = radius),
                                                             2 oval / stadium (a half length, b radius)
    obst  (k, K, 9)   [kind, x, y, yaw, p0..p4] per obstacle slot (kind: index in KINDS, p: size fields of the kind)
    on    (k, K)      slot used
    room  (k, 5)      [walls, cx, cy, Lx, Ly]   walls 1 = four walls around the axis-aligned room, 0 = open floor

Geometry in the simulator. The table, every obstacle slot and the walls are mocap bodies (welded to the world: they
collide only with the robot and the bottle) whose geoms are resized per world through MuJoCo Warp's batched model
fields (geom_size / geom_pos / geom_aabb / geom_rbound; the renderer and the collision pipeline read them per
world). Each obstacle slot holds NB boxes and NC cylinders; a kind uses some of them and parks the others under
the floor. The table body holds a box top, two cylinder tops (round, stadium) and four legs.

Everything here is geometry the generator and the privileged teacher / expert know; the camera students only see
the rendered depth.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import yaml

from .gensense import dock_from, grasp_ring_w  # noqa: F401  (shared with the student side / robot runtime)
from .genmap import local_normal_from_indicator, local_normal_offsets
from .scene import ROOT

KINDS = ["box", "cabinet", "bin", "pole", "chair", "stool", "side_table", "bench", "sofa_l", "tripod", "partition"]
FIELDS = {"box": ("w", "d", "h"), "cabinet": ("w", "d", "h"), "bin": ("r", "h"), "pole": ("r", "h", "base_r"),
          "chair": ("w", "seat", "back"), "stool": ("r", "h"), "side_table": ("w", "d", "h"), "bench": ("l", "d", "h"),
          "sofa_l": ("l1", "l2", "d", "seat", "back"), "tripod": ("r", "h"), "partition": ("w", "h")}
NB, NC = 6, 2                 # boxes / cylinders per obstacle slot
N_P = 5                       # size fields per obstacle
PARK = -3.0                   # parked geoms: this far below their body (bodies of unused slots are under the floor too)
TINY = 0.005
SHAPES = {"rect": 0, "round": 1, "oval": 2}


# ---------------------------------------------------------------------------------------------- config
def load_gen(path=None) -> dict:
    return yaml.safe_load(Path(path or ROOT / "configs" / "gen.yaml").read_text())


def resolve_gen(g):
    if not g:
        return None
    if isinstance(g, (str, Path)):
        return load_gen(ROOT / g if not Path(g).is_absolute() else g)
    return g


def family_cfg(G: dict, family: str | None) -> dict:
    return dict(G["families"].get(family or "train", {})) if family else {}


# ---------------------------------------------------------------------------------------------- obstacle geometry
def obstacle_geoms(kind: torch.Tensor, p: torch.Tensor):
    """kind (...,) long, p (..., N_P) -> boxes (..., NB, 6) [px, py, pz, hx, hy, hz], cyls (..., NC, 5) [px, py, pz, r, hh],
    active masks (..., NB), (..., NC). Slot frame: origin on the floor at the obstacle position, all geoms axis-aligned."""
    sh = kind.shape
    dev = p.device
    boxes = torch.zeros(*sh, NB, 6, device=dev)
    cyls = torch.zeros(*sh, NC, 5, device=dev)
    boxes[..., 2], boxes[..., 3:6] = PARK, TINY
    cyls[..., 2], cyls[..., 3:5] = PARK, TINY
    bact = torch.zeros(*sh, NB, dtype=torch.bool, device=dev)
    cact = torch.zeros(*sh, NC, dtype=torch.bool, device=dev)
    z = torch.zeros(sh, device=dev)
    for ki, name in enumerate(KINDS):
        sel = kind == ki
        if not sel.any():
            continue
        B, C = _kind_geoms(name, p, z)
        for j, b in enumerate(B):
            boxes[..., j, :] = torch.where(sel[..., None], torch.stack(b, -1), boxes[..., j, :])
            bact[..., j] |= sel
        for j, c in enumerate(C):
            cyls[..., j, :] = torch.where(sel[..., None], torch.stack(c, -1), cyls[..., j, :])
            cact[..., j] |= sel
    return boxes, cyls, bact, cact


def _kind_geoms(name, p, z):
    f = [p[..., i] for i in range(N_P)]
    B, C = [], []
    c_ = lambda v: z + v
    if name in ("box", "cabinet"):
        w, d, h = f[:3]
        B.append([z, z, h / 2, w / 2, d / 2, h / 2])
    elif name == "bin":
        r, h = f[:2]
        C.append([z, z, h / 2, r, h / 2])
    elif name == "pole":                                   # floor lamp: pole on a 6 cm base disc
        r, h, br = f[:3]
        C.append([z, z, h / 2, r, h / 2])
        C.append([z, z, c_(0.03), br, c_(0.03)])
    elif name == "chair":
        w, seat, back = f[:3]
        st, lg = 0.02, 0.018
        B.append([z, z, seat - st, w / 2, w / 2, c_(st)])
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            B.append([sx * (w / 2 - lg), sy * (w / 2 - lg), (seat - 2 * st) / 2, c_(lg), c_(lg), (seat - 2 * st) / 2])
        B.append([-(w / 2 - 0.015), z, seat + (back - seat) / 2, c_(0.015), w / 2, (back - seat) / 2])
    elif name == "stool":
        r, h = f[:2]
        C.append([z, z, h - 0.02, r, c_(0.02)])
        a = 0.5 * r
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            B.append([sx * a, sy * a, (h - 0.04) / 2, c_(0.015), c_(0.015), (h - 0.04) / 2])
    elif name == "side_table":
        w, d, h = f[:3]
        B.append([z, z, h - 0.015, w / 2, d / 2, c_(0.015)])
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            B.append([sx * (w / 2 - 0.03), sy * (d / 2 - 0.03), (h - 0.03) / 2, c_(0.02), c_(0.02), (h - 0.03) / 2])
    elif name == "bench":
        l, d, h = f[:3]
        B.append([z, z, h - 0.025, l / 2, d / 2, c_(0.025)])
        for sx in (1, -1):
            B.append([sx * (l / 2 - 0.06), z, (h - 0.05) / 2, c_(0.02), d / 2 - 0.02, (h - 0.05) / 2])
    elif name == "sofa_l":                                 # L-shaped sofa: solid seat blocks + backrests on the outside
        l1, l2, d, seat, back = f[:5]
        hb = (back - seat) / 2
        B.append([z, z, seat / 2, l1 / 2, d / 2, seat / 2])
        B.append([l1 / 2 - d / 2, l2 / 2, seat / 2, d / 2, (l2 - d) / 2, seat / 2])
        B.append([z, -d / 2 + 0.08, seat + hb, l1 / 2, c_(0.08), hb])
        B.append([l1 / 2 - 0.08, l2 / 2, seat + hb, c_(0.08), (l2 - d) / 2, hb])
    elif name == "tripod":                                 # plant stand: pot on three thin legs
        r, h = f[:2]
        C.append([z, z, h - 0.12, r, c_(0.12)])
        for i in range(3):
            th = 2 * math.pi * i / 3
            B.append([0.8 * r * math.cos(th), 0.8 * r * math.sin(th), (h - 0.24) / 2, c_(0.012), c_(0.012), (h - 0.24) / 2])
    elif name == "partition":                              # room divider panel on two feet
        w, h = f[:2]
        B.append([z, z, (h + 0.04) / 2, w / 2, c_(0.015), (h - 0.04) / 2])
        for sx in (1, -1):
            B.append([sx * (w / 2 - 0.05), z, c_(0.02), c_(0.04), c_(0.2), c_(0.02)])
    else:
        raise ValueError(name)
    assert len(B) <= NB and len(C) <= NC, name
    return B, C


def obstacle_extent(boxes, cyls, bact, cact):
    """Bounding radius around the slot origin, axis-aligned bounding rectangle in the slot frame (cx, cy, hx, hy) and
    top height, from the active geoms."""
    big = 1e3
    bx0 = torch.where(bact, boxes[..., 0] - boxes[..., 3], torch.full_like(boxes[..., 0], big))
    bx1 = torch.where(bact, boxes[..., 0] + boxes[..., 3], torch.full_like(boxes[..., 0], -big))
    by0 = torch.where(bact, boxes[..., 1] - boxes[..., 4], torch.full_like(boxes[..., 0], big))
    by1 = torch.where(bact, boxes[..., 1] + boxes[..., 4], torch.full_like(boxes[..., 0], -big))
    cx0 = torch.where(cact, cyls[..., 0] - cyls[..., 3], torch.full_like(cyls[..., 0], big))
    cx1 = torch.where(cact, cyls[..., 0] + cyls[..., 3], torch.full_like(cyls[..., 0], -big))
    cy0 = torch.where(cact, cyls[..., 1] - cyls[..., 3], torch.full_like(cyls[..., 0], big))
    cy1 = torch.where(cact, cyls[..., 1] + cyls[..., 3], torch.full_like(cyls[..., 0], -big))
    x0 = torch.minimum(bx0.min(-1).values, cx0.min(-1).values)
    x1 = torch.maximum(bx1.max(-1).values, cx1.max(-1).values)
    y0 = torch.minimum(by0.min(-1).values, cy0.min(-1).values)
    y1 = torch.maximum(by1.max(-1).values, cy1.max(-1).values)
    rb_b = torch.where(bact, torch.hypot(boxes[..., 0], boxes[..., 1]) + torch.hypot(boxes[..., 3], boxes[..., 4]),
                       torch.zeros_like(boxes[..., 0])).max(-1).values
    rb_c = torch.where(cact, torch.hypot(cyls[..., 0], cyls[..., 1]) + cyls[..., 3], torch.zeros_like(cyls[..., 0])).max(-1).values
    top = torch.maximum(torch.where(bact, boxes[..., 2] + boxes[..., 5], torch.zeros_like(boxes[..., 0])).max(-1).values,
                        torch.where(cact, cyls[..., 2] + cyls[..., 4], torch.zeros_like(cyls[..., 0])).max(-1).values)
    rect = torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2], -1)
    return torch.maximum(rb_b, rb_c), rect, top


# ---------------------------------------------------------------------------------------------- table geometry
def table_geoms(table: torch.Tensor, th: float, leg: float):
    """Table body geoms (body frame: origin on the floor at the table centre, x along the table yaw):
    top box (..., 6), cylinder tops (..., 2, 5), legs (..., 4, 6); parked parts as in obstacle_geoms."""
    shp, h, a, b = table[..., 0].round().long(), table[..., 4], table[..., 5], table[..., 6]
    z = torch.zeros_like(h)
    zt = h - th / 2
    park_b = torch.stack([z, z, z + PARK, z + TINY, z + TINY, z + TINY], -1)
    park_c = torch.stack([z, z, z + PARK, z + TINY, z + TINY], -1)
    rect, rnd, ovl = shp == 0, shp == 1, shp == 2
    top_rect = torch.stack([z, z, zt, a, b, z + th / 2], -1)
    top_ovl = torch.stack([z, z, zt, (a - b).clamp(min=TINY), b, z + th / 2], -1)
    top = torch.where(rect[..., None], top_rect, torch.where(ovl[..., None], top_ovl, park_b))
    c0 = torch.where(rnd[..., None], torch.stack([z, z, zt, a, z + th / 2], -1),
                     torch.where(ovl[..., None], torch.stack([a - b, z, zt, b, z + th / 2], -1), park_c))
    c1 = torch.where(ovl[..., None], torch.stack([-(a - b), z, zt, b, z + th / 2], -1), park_c)
    lh = (h - th) / 2
    legs = []
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        lx = torch.where(rect, a - leg, torch.where(rnd, 0.42 * a, (a - b).clamp(min=0.0) + 0.3 * b))
        ly = torch.where(rect, b - leg, torch.where(rnd, 0.42 * a, 0.55 * b))
        legs.append(torch.stack([sx * lx, sy * ly, lh, z + leg, z + leg, lh], -1))
    return top, torch.stack([c0, c1], -2), torch.stack(legs, -2)


def table_frame(table, p):
    """World points (..., 2) -> table frame (x along the table yaw); table broadcast over the leading dims of p."""
    c, s = torch.cos(table[..., 3]), torch.sin(table[..., 3])
    dx, dy = p[..., 0] - table[..., 1], p[..., 1] - table[..., 2]
    return torch.stack([c * dx + s * dy, -s * dx + c * dy], -1)


def table_sdf(table, p):
    """Signed distance (m) from world points p (..., 2) to the table-top outline (negative inside)."""
    q = table_frame(table, p)
    shp, a, b = table[..., 0].round().long(), table[..., 5], table[..., 6]
    d = q.abs() - torch.stack([a, b], -1)
    d_rect = torch.linalg.norm(d.clamp(min=0.0), dim=-1) + d.max(-1).values.clamp(max=0.0)
    d_rnd = torch.linalg.norm(q, dim=-1) - a
    seg = (a - b).clamp(min=0.0)
    d_ovl = torch.hypot(q[..., 0].abs().sub(seg).clamp(min=0.0), q[..., 1]) - b
    return torch.where(shp == 0, d_rect, torch.where(shp == 1, d_rnd, d_ovl))


def table_radius(table):
    """Bounding circle radius of the table top around its centre."""
    shp, a, b = table[..., 0].round().long(), table[..., 5], table[..., 6]
    return torch.where(shp == 0, torch.hypot(a, b), a)


def _normal_offsets(R, device, step=0.025):
    return local_normal_offsets(R, device, step)


def table_normal(table, obj_xy, R: float):
    """Local outward table normal at the bottle (world frame) and the distance along it to the table boundary. The
    normal is the definition the camera students estimate from their map (cmrl.genmap): minus the mean offset of the
    table area in a disc of radius R around the bottle (signed: table +1, elsewhere -1). Straight edges give the exact
    edge normal; corners a direction between the two edges; round tables the radial direction."""
    offs = _normal_offsets(R, obj_xy.device)
    pts = obj_xy[..., None, :] + offs
    f = torch.where(table_sdf(table[..., None, :], pts) < 0, 1.0, -1.0)
    n = local_normal_from_indicator(f, offs)
    s = torch.arange(0.0, 0.6, 0.004, device=obj_xy.device)
    ray = obj_xy[..., None, :] + s[:, None] * n[..., None, :]
    out = table_sdf(table[..., None, :], ray) > 0
    first = torch.argmax(out.float(), -1)
    delta = torch.where(out.any(-1), s[first], torch.full_like(first, 0.6, dtype=torch.float32))
    return n, delta


# ---------------------------------------------------------------------------------------------- walls
def wall_geoms(room, H: float, t: float):
    """Four wall boxes (..., 4, 6) [px, py, pz, hx, hy, hz] in the world frame (walls body at the origin, yaw 0)."""
    on, cx, cy, Lx, Ly = room.unbind(-1)
    z = torch.zeros_like(cx)
    hz = z + H / 2
    W = [torch.stack([cx - Lx / 2 - t / 2, cy, hz, z + t / 2, Ly / 2 + t, hz], -1),
         torch.stack([cx + Lx / 2 + t / 2, cy, hz, z + t / 2, Ly / 2 + t, hz], -1),
         torch.stack([cx, cy - Ly / 2 - t / 2, hz, Lx / 2 + t, z + t / 2, hz], -1),
         torch.stack([cx, cy + Ly / 2 + t / 2, hz, Lx / 2 + t, z + t / 2, hz], -1)]
    W = torch.stack(W, -2)
    park = torch.stack([z, z, z - 5.0, z + TINY, z + TINY, z + TINY], -1)[..., None, :].expand_as(W)
    return torch.where((on > 0.5)[..., None, None], W, park)


def wall_dist(room, p):
    """Distance from points p (..., 2) to the nearest wall face (inside the room positive); +inf without walls."""
    on, cx, cy, Lx, Ly = room.unbind(-1)
    d = torch.minimum(torch.minimum(p[..., 0] - (cx - Lx / 2), (cx + Lx / 2) - p[..., 0]),
                      torch.minimum(p[..., 1] - (cy - Ly / 2), (cy + Ly / 2) - p[..., 1]))
    return torch.where(on > 0.5, d, torch.full_like(d, float("inf")))


# ---------------------------------------------------------------------------------------------- sampling
class SceneSampler:
    """Draws layouts for a family (configs/gen.yaml families) with the geometric checks that need no rendering:
    bottle on the top near the boundary, reachable dock and pre-dock, start in the room at the configured distance,
    obstacles placed with clearances. Visibility of the bottle and route feasibility are checked by cmrl.genenv."""

    def __init__(self, G: dict, kin, device, footprint: float = 0.234, obj_h: float = 0.205):
        self.G, self.kin, self.dev = G, kin, torch.device(device)
        self.K = G["obstacles"]["slots"]
        self.footprint, self.oh = footprint, obj_h

    def _u(self, gen, lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, generator=gen, device=self.dev)

    def _cat(self, gen, probs: dict, names: list, k):
        w = torch.tensor([float(probs.get(n, 0.0)) for n in names], device=self.dev)
        return torch.multinomial(w / w.sum(), k, replacement=True, generator=gen)

    # ---- table
    def tables(self, F, gen, k):
        T = self.G["table"]
        u = lambda lo, hi: self._u(gen, lo, hi, k)
        shape = F.get("table_shape")
        if shape is None:
            sid = self._cat(gen, T["shapes"], ["rect", "round"], k).float()
        else:
            sid = torch.full((k,), float(SHAPES["oval" if shape == "oval" else "rect"]), device=self.dev)
        h = torch.full((k,), float(F["table_height"]), device=self.dev) if "table_height" in F else u(*T["height"])
        ra, rb = u(*T["rect"]["side"]) / 2, u(*T["rect"]["side"]) / 2
        rr = u(*T["round"]["diameter"]) / 2
        a = torch.where(sid == 0, ra, rr)
        b = torch.where(sid == 0, rb, rr)
        if shape == "desk":
            a = torch.full((k,), T["desk"]["size"][0] / 2, device=self.dev)
            b = torch.full((k,), T["desk"]["size"][1] / 2, device=self.dev)
        elif shape == "oval":
            a, b = u(*T["oval"]["length"]) / 2, u(*T["oval"]["width"]) / 2
        yaw = u(-math.pi, math.pi)
        cx, cy = u(-1.0, 1.0), u(-1.0, 1.0)
        return torch.stack([sid, cx, cy, yaw, h, a, b], -1)

    # ---- room
    def rooms(self, F, gen, k, table):
        Rm = self.G["room"]
        u = lambda lo, hi: self._u(gen, lo, hi, k)
        rt = table_radius(table)
        narrow = F.get("room") == "narrow"
        on = torch.ones(k, device=self.dev) if narrow else (torch.rand(k, generator=gen, device=self.dev) < Rm["walls_p"]).float()
        Lx, Ly = u(*Rm["size"]), u(*Rm["size"])
        margin = torch.full((k,), float(Rm["narrow_margin"] if narrow else Rm["table_margin"]), device=self.dev)
        if narrow:
            wdt = u(*Rm["narrow_width"])
            along_x = torch.rand(k, generator=gen, device=self.dev) < 0.5
            Lx, Ly = torch.where(along_x, Lx, wdt), torch.where(along_x, wdt, Ly)
        need = 2 * (rt + margin)
        Lx, Ly = torch.maximum(Lx, need), torch.maximum(Ly, need)
        ox = (torch.rand(k, generator=gen, device=self.dev) * 2 - 1) * (Lx / 2 - rt - margin).clamp(min=0.0)
        oy = (torch.rand(k, generator=gen, device=self.dev) * 2 - 1) * (Ly / 2 - rt - margin).clamp(min=0.0)
        return torch.stack([on, table[:, 1] + ox, table[:, 2] + oy, Lx, Ly], -1)

    def area(self, room, table):
        """Sampling box (k, 4) [x0, x1, y0, y1]: the room, or open_half around the table without walls."""
        oh = self.G["room"]["open_half"]
        walls = room[:, 0] > 0.5
        x0 = torch.where(walls, room[:, 1] - room[:, 3] / 2, table[:, 1] - oh)
        x1 = torch.where(walls, room[:, 1] + room[:, 3] / 2, table[:, 1] + oh)
        y0 = torch.where(walls, room[:, 2] - room[:, 4] / 2, table[:, 2] - oh)
        y1 = torch.where(walls, room[:, 2] + room[:, 4] / 2, table[:, 2] + oh)
        return torch.stack([x0, x1, y0, y1], -1)

    def _in_area(self, gen, box, k, m):
        r = torch.rand(k, m, 2, generator=gen, device=self.dev)
        return torch.stack([box[:, None, 0] + r[..., 0] * (box[:, None, 1] - box[:, None, 0]),
                            box[:, None, 2] + r[..., 1] * (box[:, None, 3] - box[:, None, 2])], -1)

    # ---- bottle and dock
    def bottles(self, gen, table, room, m=96, F=None):
        """Bottle xy inside the top with boundary depth in [edge_margin, max_depth] (family override bottle_depth) and a
        dock whose footprint clears the table and the walls. Returns obj (k, 3), nrm (k, 2), dock / pre / psi, ok (k,)."""
        O, E = self.G["object"], self.G["expert"]
        dlo, dhi = (F or {}).get("bottle_depth", (O["edge_margin"], O["max_depth"]))
        k = table.shape[0]
        rt = table_radius(table)
        ang = self._u(gen, -math.pi, math.pi, k, m)
        rad = rt[:, None] * torch.sqrt(torch.rand(k, m, generator=gen, device=self.dev))
        cand = table[:, None, 1:3] + torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], -1)
        sd = table_sdf(table[:, None], cand)
        ok = (sd <= -dlo) & (sd >= -dhi)
        # dock checks for every candidate would be costly: take the first 8 geometric candidates per world
        order = torch.argsort((~ok).float() + torch.rand(k, m, generator=gen, device=self.dev) * 0.5, -1)[:, :8]
        cand8 = cand.gather(1, order[..., None].expand(-1, -1, 2))
        ok8 = ok.gather(1, order)
        tb8 = table[:, None].expand(-1, 8, -1).reshape(-1, 7)
        xy = cand8.reshape(-1, 2)
        nrm, _ = table_normal(tb8, xy, O["normal_radius"])
        zg = tb8[:, 4] + self.oh / 2
        dock, psi, pre, _ = dock_from(self.kin, xy, nrm, zg, E["predock"])
        rm8 = room[:, None].expand(-1, 8, -1).reshape(-1, 5)
        fp = self.footprint
        good = (table_sdf(tb8, dock) - fp >= 0.05) & (table_sdf(tb8, pre) - fp >= 0.25)
        good &= (wall_dist(rm8, dock) - fp >= 0.10) & (wall_dist(rm8, pre) >= self.G["start"]["wall_clear"])
        good = good.view(k, 8) & ok8
        j = torch.argmax(good.float(), -1)
        ar = torch.arange(k, device=self.dev)
        pick = lambda t: t.view(k, 8, *t.shape[1:])[ar, j]
        xy_s = cand8[ar, j]
        obj = torch.cat([xy_s, (table[:, 4] + self.oh / 2 + 0.001)[:, None]], -1)
        return obj, pick(nrm), pick(dock), pick(pre), pick(psi), good.any(-1)

    # ---- start
    def starts(self, F, gen, table, room, obj, nrm, m=96):
        S = self.G["start"]
        k = table.shape[0]
        box = self.area(room, table)
        cand = self._in_area(gen, box, k, m)
        sd = table_sdf(table[:, None], cand)
        ok = (sd >= S["dist"][0]) & (sd <= S["dist"][1])
        ok &= wall_dist(room[:, None], cand) >= S["wall_clear"]
        ok &= torch.linalg.norm(cand - obj[:, None, :2], dim=-1) <= 3.2      # beyond: the bottle is < 8 px (invisible)
        if F.get("start_side") == "far":
            v = cand - table[:, None, 1:3]
            cosang = (v * nrm[:, None]).sum(-1) / torch.linalg.norm(v, dim=-1).clamp(min=1e-6)
            ok &= cosang <= math.cos(math.radians(S["far_side_deg"]))
        j = torch.argmax(ok.float(), -1)
        ar = torch.arange(k, device=self.dev)
        p = cand[ar, j]
        off = self._u(gen, -S["max_heading_offset"], S["max_heading_offset"], k)
        beta = torch.atan2(obj[:, 1] - p[:, 1], obj[:, 0] - p[:, 0])
        yaw = torch.remainder(beta + math.pi + off + math.pi, 2 * math.pi) - math.pi    # camera (base -x) toward the bottle
        return torch.cat([p, yaw[:, None]], -1), ok.any(-1)

    # ---- obstacles
    def obstacle_params(self, F, gen, k):
        O = self.G["obstacles"]
        K = self.K
        kinds = KINDS[8:] if F.get("obstacle_kinds") == "heldout" else KINDS[:8]
        probs = O["heldout_kinds"] if F.get("obstacle_kinds") == "heldout" else O["kinds"]
        kind = self._cat(gen, probs, KINDS, k * K).view(k, K)
        p = torch.zeros(k, K, N_P, device=self.dev)
        for ki, name in enumerate(KINDS):
            if name not in kinds:
                continue
            sz = O["sizes"][name]
            for fi, fld in enumerate(FIELDS[name]):
                lo, hi = sz[fld]
                p[..., fi] = torch.where(kind == ki, self._u(gen, lo, hi, k, K), p[..., fi])
        yaw = self._u(gen, -math.pi, math.pi, k, K)
        return kind, p, yaw

    def place(self, F, gen, table, room, base, dock, pre):
        O = self.G["obstacles"]
        P = O["placement"]
        k, K, dev = table.shape[0], self.K, self.dev
        lo, hi = F.get("obstacle_count", O["count"])
        cnt = lo + torch.floor(torch.rand(k, generator=gen, device=dev) * (hi - lo + 1)).long().clamp(max=hi - lo)
        kind, p, yaw = self.obstacle_params(F, gen, k)
        boxes, cyls, bact, cact = obstacle_geoms(kind, p)
        rb, _, _ = obstacle_extent(boxes, cyls, bact, cact)
        pair_gap = float(F.get("pair_gap", P["pair_gap"]))
        T = P["tries"]
        s = base[:, :2]
        seg = pre - s
        n_hat = torch.stack([-seg[:, 1], seg[:, 0]], -1) / torch.linalg.norm(seg, dim=-1, keepdim=True).clamp(min=1e-6)
        box = self.area(room, table)
        pos = torch.zeros(k, K, 2, device=dev)
        on = torch.zeros(k, K, dtype=torch.bool, device=dev)
        ar = torch.arange(k, device=dev)
        for j in range(min(int(hi), K)):
            want = j < cnt
            r = rb[:, j]
            a = P["along"][0] + torch.rand(k, T, generator=gen, device=dev) * (P["along"][1] - P["along"][0])
            lat = (torch.randn(k, T, generator=gen, device=dev) * P["lateral_std"]).clamp(-P["lateral_max"], P["lateral_max"])
            c_route = s[:, None] + a[..., None] * seg[:, None] + lat[..., None] * n_hat[:, None]
            c_any = self._in_area(gen, box, k, T)
            use_route = torch.rand(k, generator=gen, device=dev) < P["route_p"]
            c = torch.where(use_route[:, None, None], c_route, c_any)
            rr = r[:, None]
            ok = torch.linalg.norm(c - s[:, None], dim=-1) - rr >= P["start_clear"]
            ok &= torch.linalg.norm(c - dock[:, None], dim=-1) - rr >= P["dock_clear"]
            ok &= torch.linalg.norm(c - pre[:, None], dim=-1) - rr >= P["dock_clear"]
            ok &= table_sdf(table[:, None], c) - rr >= P["table_gap"]
            ok &= wall_dist(room[:, None], c) - rr >= P["wall_gap"]
            for jj in range(j):
                gap = torch.linalg.norm(c - pos[:, jj, None], dim=-1) - rr - rb[:, jj, None]
                ok &= ~on[:, jj, None] | (gap >= pair_gap)
            has = ok.any(-1) & want
            first = torch.argmax(ok.float(), -1)
            pos[:, j] = torch.where(has[:, None], c[ar, first], pos[:, j])
            on[:, j] = has
        obst = torch.cat([kind[..., None].float(), pos, yaw[..., None], p], -1)
        return obst, on, cnt

    def sample(self, family: str | None, gen, k: int, max_rounds: int = 400):
        """k layouts of a family (geometric checks only). Returns (obj, base, table, obst, on, room) and the requested
        obstacle count per layout (fixed-count families require every obstacle placed)."""
        F = family_cfg(self.G, family) if family else {}
        out, got = None, 0
        for _ in range(max_rounds):
            m = max(k - got, 64) * 2
            table = self.tables(F, gen, m)
            room = self.rooms(F, gen, m, table)
            obj, nrm, dock, pre, psi, ok_b = self.bottles(gen, table, room, F=F)
            base, ok_s = self.starts(F, gen, table, room, obj, nrm)
            obst, on, cnt = self.place(F, gen, table, room, base, dock, pre)
            ok = ok_b & ok_s
            if "obstacle_count" in F and F["obstacle_count"][0] == F["obstacle_count"][1]:
                ok &= on.sum(1) >= F["obstacle_count"][0]
            idx = ok.nonzero().squeeze(-1)[: k - got]
            part = [t[idx] for t in (obj, base, table, obst, on, room)]
            out = part if out is None else [torch.cat([a, b]) for a, b in zip(out, part)]
            got += len(idx)
            if got >= k:
                break
        if got < k:
            raise RuntimeError(f"SceneSampler: only {got}/{k} layouts for family {family}")
        return tuple(out)


# ---------------------------------------------------------------------------------------------- privileged features
def to_frame(xy, base):
    c, s = torch.cos(base[..., 2]), torch.sin(base[..., 2])
    dx, dy = xy[..., 0] - base[..., 0], xy[..., 1] - base[..., 1]
    return torch.stack([c * dx + s * dy, -s * dx + c * dy], -1)


def footprint_rects(obst, on, room, G):
    """Oriented footprint rectangles (k, K + 4, 8) [cx, cy, yaw, hx, hy, top, tall, on] of the obstacles (bounding
    rectangle of the active geoms) and the four walls, world frame."""
    kind = obst[..., 0].round().long()
    boxes, cyls, bact, cact = obstacle_geoms(kind, obst[..., 4:])
    _, rect, top = obstacle_extent(boxes, cyls, bact, cact)
    yaw = obst[..., 3]
    c, s = torch.cos(yaw), torch.sin(yaw)
    cx = obst[..., 1] + c * rect[..., 0] - s * rect[..., 1]
    cy = obst[..., 2] + s * rect[..., 0] + c * rect[..., 1]
    tall_z = G["obstacles"]["tall_z"]
    R_o = torch.stack([cx, cy, yaw, rect[..., 2], rect[..., 3], top, (top > tall_z).float(), on.float()], -1)
    W = wall_geoms(room, G["room"]["wall_height"], G["room"]["wall_thickness"])
    won = (room[:, 0] > 0.5).float()[:, None].expand(-1, 4)
    R_w = torch.stack([W[..., 0], W[..., 1], torch.zeros_like(W[..., 0]), W[..., 3], W[..., 4], 2 * W[..., 5],
                       torch.ones_like(won), won], -1)
    return torch.cat([R_o, R_w], 1)


def rect_dist(rects, p):
    """Distance from p (k, 2) to each oriented rectangle (k, M, 8)."""
    c, s = torch.cos(rects[..., 2]), torch.sin(rects[..., 2])
    dx, dy = p[:, None, 0] - rects[..., 0], p[:, None, 1] - rects[..., 1]
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    q = torch.stack([lx.abs() - rects[..., 3], ly.abs() - rects[..., 4]], -1)
    return torch.linalg.norm(q.clamp(min=0.0), dim=-1) + q.max(-1).values.clamp(max=0.0)


# ---------------------------------------------------------------------------------------------- simulator arrays
def gen_geom_names(K: int) -> list[str]:
    """Geom names in the order of gen_geom_arrays (cmrl.scene.gen_bodies)."""
    names = ["table_top", "table_cyl0", "table_cyl1"] + [f"table_leg{i}" for i in range(4)]
    for k in range(K):
        names += [f"gobst{k}_b{j}" for j in range(NB)] + [f"gobst{k}_c{j}" for j in range(NC)]
    return names + [f"wall{i}" for i in range(4)]


def gen_geom_arrays(G: dict, table, obst, room):
    """Per-world geom_pos (k, Ng, 3), geom_size (k, Ng, 3), geom_aabb (k, Ng, 2, 3), geom_rbound (k, Ng) of the
    generalisation geoms (order of gen_geom_names) for layouts (table, obst, room)."""
    K = obst.shape[1]
    T = G["table"]
    top_b, cyl_t, legs = table_geoms(table, T["thickness"], T["leg"])
    boxes, cyls, _, _ = obstacle_geoms(obst[..., 0].round().long(), obst[..., 4:])
    walls = wall_geoms(room, G["room"]["wall_height"], G["room"]["wall_thickness"])
    cs = lambda c: torch.stack([c[..., 3], c[..., 4], torch.zeros_like(c[..., 3])], -1)   # cylinder size (r, hh, 0)
    pos = [top_b[:, None, :3], cyl_t[..., :3], legs[..., :3]]
    size = [top_b[:, None, 3:6], cs(cyl_t), legs[..., 3:6]]
    is_cyl = [False, True, True] + [False] * 4
    for j in range(K):
        pos += [boxes[:, j, :, :3], cyls[:, j, :, :3]]
        size += [boxes[:, j, :, 3:6], cs(cyls[:, j])]
        is_cyl += [False] * NB + [True] * NC
    pos.append(walls[..., :3])
    size.append(walls[..., 3:6])
    is_cyl += [False] * 4
    pos, size = torch.cat(pos, 1), torch.cat(size, 1)
    cyl = torch.tensor(is_cyl, device=pos.device)
    half = torch.where(cyl[None, :, None], torch.stack([size[..., 0], size[..., 0], size[..., 1]], -1), size)
    aabb = torch.stack([torch.zeros_like(half), half], -2)
    return pos, size, aabb, torch.linalg.norm(half, dim=-1)


def gen_mocap(G: dict, table, obst, on):
    """Mocap (pos, quat) of the table (k, 3/4), obstacle slots (k, K, 3/4) and walls body (k, 3/4)."""
    k, K = obst.shape[0], obst.shape[1]
    dev = table.device
    quat = lambda y: torch.stack([torch.cos(y / 2), torch.zeros_like(y), torch.zeros_like(y), torch.sin(y / 2)], -1)
    zk = torch.zeros(k, device=dev)
    t_pos = torch.stack([table[:, 1], table[:, 2], zk], -1)
    park = G["obstacles"]["park_z"]
    slot = torch.arange(K, device=dev, dtype=torch.float32)[None].expand(k, -1)
    o_pos = torch.stack([torch.where(on, obst[..., 1], 3.0 + slot), torch.where(on, obst[..., 2], torch.zeros_like(slot)),
                         torch.where(on, torch.zeros_like(slot), torch.full_like(slot, park))], -1)
    w_pos = torch.zeros(k, 3, device=dev)
    w_quat = torch.tensor([1.0, 0, 0, 0], device=dev).expand(k, 4)
    return t_pos, quat(table[:, 3]), o_pos, quat(obst[..., 3]), w_pos, w_quat
