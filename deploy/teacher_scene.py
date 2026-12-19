"""Measured real scene -> the generalisation phase's layout (cmrl.gen) and the scene plan the robot-side teacher
runtime reads (deploy/cmrl_teacher_runtime.py). PC side: needs torch and the simulator (GenEnv) for the derived
geometry (table normal, dock, pre-dock point, obstacle rectangles, route feasibility).

Scene file (YAML, metres and degrees, any fixed floor frame; see configs/real_scene_example.yaml):

    robot_start: {x, y, camera_yaw_deg}     Kobuki centre (midpoint between the drive wheels); camera_yaw_deg = the
                                            direction the ZED 2 looks (the model's base frame +x points the other way)
    table: {shape: rect|round|oval, size: [L, W] | [D], top_height, center: {x, y, yaw_deg}}
                                            rect: L along yaw_deg; round: diameter; oval (stadium): [length, width]
    bottle: {x, y}                          bottle centre on the floor plan (it stands upright on the table)
    room: none | {x_min, x_max, y_min, y_max}   four walls, axis-aligned in this frame
    obstacles: [{kind, x, y, yaw_deg, <size fields of the kind>}, ...]   at most 7; kinds and fields: cmrl.gen FIELDS

The simulated table is a 3 cm top on four 2.5 cm legs near the corners (rect) or under the top (round / oval);
the real legs are not modelled (the teacher never sees them; the dock keeps the base 5 cm off the top outline).
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import yaml

from cmrl.gen import FIELDS, KINDS, N_P, SHAPES, obstacle_extent, obstacle_geoms, table_sdf, wall_dist

TRAINED = {"top_height": (0.42, 0.55), "rect_side": (0.5, 1.2), "round_d": (0.6, 1.0), "oval_l": (1.2, 1.5),
           "oval_w": (0.6, 0.8), "bottle_depth": (0.05, 0.20), "start_dist": (0.6, 3.5), "start_bottle_max": 3.2,
           "heading_off_deg": math.degrees(0.6), "wall_clear": 0.55, "obst_start_clear": 0.55,
           "obst_dock_clear": 0.55, "obst_table_gap": 0.65, "obst_pair_gap": 0.75}


def load_scene(path) -> dict:
    sc = yaml.safe_load(Path(path).read_text())
    for k in ("robot_start", "table", "bottle"):
        if k not in sc:
            raise ValueError(f"scene file: '{k}' missing")
    return sc


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def base_pose(sc) -> list[float]:
    """Model base pose (x, y, yaw): base +x = Kobuki bumper side (CAD), the camera looks along base -x."""
    r = sc["robot_start"]
    return [float(r["x"]), float(r["y"]), _wrap(math.radians(float(r["camera_yaw_deg"])) + math.pi)]


def table_row(sc) -> list[float]:
    t = sc["table"]
    shape = t["shape"]
    if shape not in SHAPES:
        raise ValueError(f"table.shape {shape!r}: use rect, round or oval")
    size = [float(s) for s in (t["size"] if isinstance(t["size"], (list, tuple)) else [t["size"]])]
    c = t["center"]
    yaw = math.radians(float(c.get("yaw_deg", 0.0)))
    if shape == "rect":
        a, b = size[0] / 2, size[1] / 2
    elif shape == "round":
        a = b = size[0] / 2
    else:
        a, b = size[0] / 2, size[1] / 2
    return [float(SHAPES[shape]), float(c["x"]), float(c["y"]), yaw, float(t["top_height"]), a, b]


def obstacle_rows(sc, K: int) -> tuple[list[list[float]], list[bool]]:
    obs = sc.get("obstacles") or []
    if len(obs) > K:
        raise ValueError(f"{len(obs)} obstacles: the model has {K} obstacle slots")
    rows, on = [], []
    for o in obs:
        kind = o["kind"]
        if kind not in KINDS:
            raise ValueError(f"obstacle kind {kind!r}: one of {KINDS}")
        p = [float(o[f]) for f in FIELDS[kind]]
        if kind == "pole" and len(p) < 3:
            p.append(0.15)
        p += [0.0] * (N_P - len(p))
        rows.append([float(KINDS.index(kind)), float(o["x"]), float(o["y"]), math.radians(float(o.get("yaw_deg", 0.0)))] + p)
        on.append(True)
    while len(rows) < K:
        rows.append([0.0, 0.0, 0.0, 0.0] + [0.2, 0.2, 0.2, 0.0, 0.0])
        on.append(False)
    return rows, on


def room_row(sc) -> list[float]:
    r = sc.get("room")
    if not r or r == "none":
        return [0.0, 0.0, 0.0, 8.0, 8.0]
    x0, x1, y0, y1 = (float(r[k]) for k in ("x_min", "x_max", "y_min", "y_max"))
    return [1.0, 0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0]


def scene_layout(sc, K: int, obj_h: float, device) -> tuple:
    """One layout (obj, base, table, obst, on, room) with a leading world dimension of 1."""
    f = lambda a: torch.tensor([a], dtype=torch.float32, device=device)
    tab = table_row(sc)
    b = sc["bottle"]
    obj = [float(b["x"]), float(b["y"]), tab[4] + obj_h / 2 + 0.001]
    rows, on = obstacle_rows(sc, K)
    return (f(obj), f(base_pose(sc)), f(tab), f(rows), torch.tensor([on], device=device), f(room_row(sc)))


def perturbed_layouts(lay, n: int, sig_bottle: float, sig_start: float, sig_yaw_deg: float, seed: int):
    """World 0 = the measured scene; worlds 1..n-1: the true scene differs from the measurement by Gaussian errors
    (bottle x / y, start x / y, start heading). Table, obstacles and room as measured."""
    g = torch.Generator(device=lay[0].device).manual_seed(seed)
    rep = tuple(t.repeat(n, *([1] * (t.dim() - 1))) for t in lay)
    obj, base = rep[0].clone(), rep[1].clone()
    rn = lambda *s: torch.randn(*s, generator=g, device=obj.device)
    obj[1:, :2] += sig_bottle * rn(n - 1, 2)
    base[1:, :2] += sig_start * rn(n - 1, 2)
    base[1:, 2] += math.radians(sig_yaw_deg) * rn(n - 1)
    return (obj, base) + rep[2:]


@torch.no_grad()
def check_scene(env, sc) -> list[tuple[str, str]]:
    """Scene against the training distribution (configs/gen.yaml) after env.reset(layout) with world 0 = this scene.
    Returns (level, message): 'BLOCK' = the replica cannot run it, 'WARN' = outside the trained ranges."""
    T, out = TRAINED, []
    w = lambda m: out.append(("WARN", m))
    t = sc["table"]
    h = float(t["top_height"])
    if not T["top_height"][0] <= h <= T["top_height"][1]:
        w(f"table top {h:.3f} m outside the trained {T['top_height']} m (0.40 m tables: 68% in simulation)")
    tab = env.lay_table[0]
    sz = t["size"] if isinstance(t["size"], (list, tuple)) else [t["size"]]
    if t["shape"] == "rect" and not all(T["rect_side"][0] <= s <= T["rect_side"][1] for s in sz):
        w(f"rect table sides {sz} outside the trained {T['rect_side']} m")
    if t["shape"] == "round" and not T["round_d"][0] <= sz[0] <= T["round_d"][1]:
        w(f"round table diameter {sz[0]} outside the trained {T['round_d']} m")
    if t["shape"] == "oval" and not (T["oval_l"][0] <= sz[0] <= T["oval_l"][1] and T["oval_w"][0] <= sz[1] <= T["oval_w"][1]):
        w(f"oval table {sz} outside the trained length {T['oval_l']} / width {T['oval_w']} m (held-out family)")
    obj = env.obj_start[0, :2]
    depth = -float(table_sdf(tab, obj))
    if depth < 0:
        out.append(("BLOCK", f"bottle is {-depth:.3f} m outside the table top"))
    elif not T["bottle_depth"][0] <= depth <= T["bottle_depth"][1]:
        w(f"bottle {depth:.3f} m in from the table edge, trained {T['bottle_depth']} m")
    base = env.start_w[0]
    sd = float(table_sdf(tab, base[:2]))
    if not T["start_dist"][0] <= sd <= T["start_dist"][1]:
        w(f"start {sd:.2f} m from the table edge, trained {T['start_dist']} m")
    db = float(torch.linalg.norm(base[:2] - obj))
    if db > T["start_bottle_max"]:
        w(f"start {db:.2f} m from the bottle, trained <= {T['start_bottle_max']} m (the bottle is too small in the image)")
    beta = math.atan2(float(obj[1] - base[1]), float(obj[0] - base[0]))
    cam = float(base[2]) + math.pi
    off = math.degrees(abs(_wrap(cam - beta)))
    if off > T["heading_off_deg"]:
        w(f"camera points {off:.0f} deg away from the bottle, trained <= {T['heading_off_deg']:.0f} deg")
    fp = float(env.footprint)
    if float(table_sdf(tab, env.dock_w[0])) - fp < 0.05:
        out.append(("BLOCK", "the dock (base pose for the grasp) overlaps the table: bottle too deep or on a corner"))
    if float(table_sdf(tab, env.pre_w[0])) - fp < 0.25:
        w("pre-dock point closer than 25 cm to the table (corner bottle?)")
    room = env.lay_room[0]
    if float(room[0]) > 0.5:
        if float(wall_dist(room, base[:2])) < T["wall_clear"]:
            w(f"start closer than {T['wall_clear']} m to a wall")
        if float(wall_dist(room, env.dock_w[0])) - fp < 0.10:
            out.append(("BLOCK", "the dock is against a wall"))
    on = env.lay_on[0]
    R = env.rects[0]
    for k in range(env.K):
        if not bool(on[k]):
            continue
        r = R[k]
        dist = lambda p: float(_rect_dist(r, p))
        nm = f"obstacle {k + 1} ({KINDS[int(env.lay_obst[0, k, 0])]})"
        if dist(base[:2]) - fp < 0.05:
            out.append(("BLOCK", f"{nm} overlaps the robot at the start"))
        elif dist(base[:2]) < T["obst_start_clear"]:
            w(f"{nm} {dist(base[:2]):.2f} m from the start, trained >= {T['obst_start_clear']} m")
        for nmp, p in (("dock", env.dock_w[0]), ("pre-dock point", env.pre_w[0])):
            if dist(p) < T["obst_dock_clear"]:
                w(f"{nm} {dist(p):.2f} m from the {nmp}, trained >= {T['obst_dock_clear']} m")
    # gaps as the training sampler measured them (cmrl.gen SceneSampler.place): bounding circle around the obstacle
    obst = env.lay_obst[0]
    boxes, cyls, bact, cact = obstacle_geoms(obst[:, 0].round().long(), obst[:, 4:])
    rb = obstacle_extent(boxes, cyls, bact, cact)[0]
    act = [k for k in range(env.K) if bool(on[k])]
    for k in act:
        gap = float(table_sdf(tab, obst[k, 1:3])) - float(rb[k])
        if gap < T["obst_table_gap"]:
            w(f"obstacle {k + 1} ({KINDS[int(obst[k, 0])]}) {max(gap, 0.0):.2f} m from the table, trained >= "
              f"{T['obst_table_gap']} m")
    for i, k in enumerate(act):
        for j in act[i + 1:]:
            gap = float(torch.linalg.norm(obst[k, 1:3] - obst[j, 1:3])) - float(rb[k]) - float(rb[j])
            if gap < T["obst_pair_gap"]:
                w(f"obstacles {k + 1} and {j + 1} {max(gap, 0.0):.2f} m apart, trained >= {T['obst_pair_gap']} m")
    if not bool(env.feasible()[0]):
        out.append(("BLOCK", "no collision-free route from the start to the pre-dock point (expert inflation)"))
    return out


def _rect_dist(r, p):
    c, s = math.cos(float(r[2])), math.sin(float(r[2]))
    dx, dy = float(p[0] - r[0]), float(p[1] - r[1])
    lx, ly = abs(c * dx + s * dy) - float(r[3]), abs(-s * dx + c * dy) - float(r[4])
    return math.hypot(max(lx, 0.0), max(ly, 0.0)) + min(max(lx, ly), 0.0)


@torch.no_grad()
def scene_plan(env, sc, lift: float, i: int = 0) -> dict:
    """Everything the robot-side runtime needs about the measured scene, in the ODOMETRY frame of the start (origin =
    Kobuki centre at the start, +x = model base +x), plus the floor-frame originals for the record."""
    from cmrl.genenv import rel_pose
    st = env.start_w[i:i + 1]
    to_o = lambda xy: rel_pose(torch.cat([xy, torch.zeros_like(xy[:, :1])], -1), st)[:, :2]
    c0, s0 = math.cos(float(st[0, 2])), math.sin(float(st[0, 2]))
    rotv = lambda v: [c0 * float(v[0]) + s0 * float(v[1]), -s0 * float(v[0]) + c0 * float(v[1])]
    obj_o = to_o(env.obj_start[i:i + 1, :2])[0].tolist() + [float(env.obj_start[i, 2])]
    R = env.rects[i].clone()
    R[:, :2] = to_o(R[:, :2])
    R[:, 2] = R[:, 2] - st[0, 2]
    idx = torch.tensor([i], device=env.dev)
    boxes, discs = env._truth_prims(idx)
    # the bottle as the ZED depth map of training had it: a tall obstacle on the table (its top is above tall_z),
    # which raises the route cost-to-go around the dock; the true-geometry primitives leave it out
    top_b = float(env.top[i]) + float(env.h0) + float(env.neck_h)
    bott = torch.tensor([[[obj_o[0], obj_o[1], float(env.r0), top_b]]], device=discs.device)
    discs = torch.cat([discs, bott], 1)
    return {
        "schema": 1, "scene": sc,
        "note": "odometry frame of the start: origin = Kobuki centre at the start, +x = model base +x (bumper side in "
                "the CAD mount), yaw counter-clockwise; the runtime integrates Kobuki odometry from here",
        "start_floor": env.start_w[i].tolist(), "bottle_floor": env.obj_start[i].tolist(),
        "table_floor": env.lay_table[i].tolist(), "table_top": float(env.top[i]),
        "bottle_o": obj_o, "lift": float(lift),
        "normal_o": rotv(env.nrm_w[i]), "edge_dist": float(env.edge_d[i]),
        "dock_o": to_o(env.dock_w[i:i + 1])[0].tolist(), "pre_dock_o": to_o(env.pre_w[i:i + 1])[0].tolist(),
        "rects_o": R.tolist(), "n_obstacle_slots": int(env.K),
        "truth_boxes_o": boxes[0].tolist(), "truth_discs_o": discs[0].tolist(),
    }
