"""Camera-forward phase (configs/camfwd.yaml): obstacles on the floor, their placement, the privileged obstacle
observation of the teacher, and the dock geometry shared by the layout sampler and the expert.

Obstacles are a fixed catalogue of mocap bodies (cmrl.scene.obstacle_bodies). Per episode `count` of them are
placed near the segment from the robot start to the pre-dock point (the robot has to pass or go around them); the
others stay parked under the floor. Placement keeps the task feasible and the start / dock free:
  * bounding circle >= start_clear from the start position (the robot can turn in place),
  * >= dock_clear from the dock and the pre-dock point, >= table_gap from the table edge,
  * >= pair_gap between obstacles (a passage), inside the room.
An obstacle that finds no valid position in `tries` draws is left out (the episode then has fewer obstacles; the
achieved count is stored with the layout).

Privileged obstacle observation (teacher only, appended to cmrl.env OBS_NAMES): the N_OBS_SLOTS nearest placed
obstacles, each [x_b, y_b, hx, hy, cos 2theta, sin 2theta, height, tall, present] in the base frame (boxes as
oriented rectangles, poles as squares of their radius, chairs as their seat rectangle with the backrest height).
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import yaml

from .scene import ROOT

N_OBS_SLOTS = 4
OBS_FEAT = ["x", "y", "hx", "hy", "c2", "s2", "h", "tall", "on"]
OBST_OBS_NAMES = [f"obst{k}_{f}" for k in range(N_OBS_SLOTS) for f in OBS_FEAT]
# optional privileged route (teacher_obs.route): the expert's navigation-function carrot in the base frame and the
# remaining cost-to-go (cmrl.expert_fwd.NavField), i.e. the map and planner output a teacher "knows"
ROUTE_OBS_NAMES = ["route_x", "route_y", "route_cost"]


def route_on(cf) -> bool:
    return bool(cf and cf.get("teacher_obs", {}).get("route", False))


def extra_obs_names(cf) -> list[str]:
    cf = resolve(cf)
    return (OBST_OBS_NAMES if obstacles_on(cf) else []) + (ROUTE_OBS_NAMES if route_on(cf) else [])


def load_camfwd(path=None) -> dict:
    return yaml.safe_load(Path(path or ROOT / "configs" / "camfwd.yaml").read_text())


def resolve(cf):
    """cfg value -> dict or None: None / False, a path, or an already loaded dict."""
    if not cf:
        return None
    if isinstance(cf, (str, Path)):
        return load_camfwd(ROOT / cf if not Path(cf).is_absolute() else cf)
    return cf


def merge_overrides(cf, ov):
    """Copy of cf with override sections merged one level deep ({section: {key: value}})."""
    if not cf or not ov:
        return cf
    out = dict(cf)
    for k, v in ov.items():
        out[k] = {**out.get(k, {}), **v} if isinstance(v, dict) else v
    return out


def obstacles_on(cf) -> bool:
    return bool(cf and cf.get("obstacles", {}).get("enabled", False))


class ObstacleSet:
    """Catalogue geometry as tensors (K slots)."""

    def __init__(self, cf: dict, device):
        cat = cf["obstacles"]["catalogue"]
        self.K = len(cat)
        f = lambda v: torch.tensor(v, dtype=torch.float32, device=device)
        hx, hy, h, rb, tall, rnd = [], [], [], [], [], []
        for o in cat:
            s = o["size"]
            if o["type"] == "box":
                hx.append(s[0]); hy.append(s[1]); h.append(2 * s[2]); rnd.append(0.0)
            elif o["type"] == "pole":
                hx.append(s[0]); hy.append(s[0]); h.append(2 * s[1]); rnd.append(1.0)
            else:   # chair
                hx.append(s[0]); hy.append(s[1]); h.append(s[3]); rnd.append(0.0)
            rb.append(math.hypot(hx[-1], hy[-1]) if not rnd[-1] else hx[-1])
            tall.append(1.0 if o.get("tall") else 0.0)
        self.hx, self.hy, self.h, self.rb, self.tall, self.round = f(hx), f(hy), f(h), f(rb), f(tall), f(rnd)
        self.p = cf["obstacles"]["placement"]
        self.count = cf["obstacles"]["count"]
        self.park_z = cf["obstacles"]["park_z"]


# ---------------------------------------------------------------------------------------------- dock geometry
def grasp_ring(env):
    """(r_g, phi_g): TCP radius and bearing around the yaw axis at the grasp pitch (bottle centre height), as in
    cmrl.expert.Expert."""
    kin = env.kin
    z_grasp = env.top + env.oh / 2
    p = float(kin.pitch_for_z(torch.tensor([z_grasp], device=env.dev), torch.tensor([1.0], device=env.dev))[0])
    i = int(torch.argmin((kin.pitch - p).abs()))
    return float(kin.r[i]), float(kin.phi0[i])


def dock_pose(env, obj_xy, predock: float):
    """Dock position, heading psi (base +x points away from the table, camera toward it), pre-dock point and the
    outward unit normal h, for bottles near a table edge (table at the origin)."""
    r_g, phi_g = grasp_ring(env)
    hx, hy = (float(v) for v in env.half)           # table half extents from the scene (configs/task.yaml)
    dep = torch.stack([hx - obj_xy[:, 0], hx + obj_xy[:, 0], hy - obj_xy[:, 1], hy + obj_xy[:, 1]], -1)
    k = dep.argmin(-1)
    nrm = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=env.dev)[k]
    psi = torch.atan2(-nrm[:, 1], -nrm[:, 0]) - phi_g
    c, s = torch.cos(psi), torch.sin(psi)
    tb = env.kin.axis + r_g * torch.tensor([math.cos(phi_g), math.sin(phi_g)], device=env.dev)
    dock = obj_xy - torch.stack([c * tb[0] - s * tb[1], s * tb[0] + c * tb[1]], -1)
    h = torch.stack([c, s], -1)
    return dock, psi, dock + predock * h, h


# ---------------------------------------------------------------------------------------------- placement
def square_dist(xy, half):
    """Distance from points (..., 2) to the table rectangle |x| <= half[0], |y| <= half[1] (0 inside); half may be a
    scalar (square) or a (2,) tensor."""
    p = xy.abs() - half
    return torch.linalg.norm(torch.clamp(p, min=0.0), dim=-1)


def place_obstacles(env, obs_set: ObstacleSet, obj, base, gen, count=None):
    """Positions (k, K, 3: x, y, yaw) and placed mask (k, K) for layouts (obj (k, 3), base (k, 3)).
    count: None = drawn from the config range per world; an int = fixed (evaluation)."""
    k, K, dev = obj.shape[0], obs_set.K, env.dev
    P = obs_set.p
    rnd = lambda *s: torch.rand(*s, generator=gen, device=dev)
    lo, hi = (count, count) if count is not None else obs_set.count
    cnt = lo + torch.floor(rnd(k) * (hi - lo + 1)).long().clamp(max=hi - lo)
    order = torch.argsort(rnd(k, K), -1)                  # random slot order per world
    pose = torch.zeros(k, K, 3, device=dev)
    on = torch.zeros(k, K, dtype=torch.bool, device=dev)
    expert_pre = env.cf.get("expert", {}).get("predock", 0.45)
    dock, _, pre, _ = dock_pose(env, obj[:, :2], expert_pre)
    s = base[:, :2]
    seg = pre - s
    L = torch.linalg.norm(seg, dim=-1, keepdim=True).clamp(min=1e-6)
    u_hat = seg / L
    n_hat = torch.stack([-u_hat[:, 1], u_hat[:, 0]], -1)
    half = env.half                                   # (2,) table half extents
    room = env.task["start"]["room_half"]
    T = P["tries"]
    for j in range(min(int(hi), K)):
        slot = order[:, j]                                 # (k,)
        want = j < cnt
        rb = obs_set.rb[slot]                              # (k,)
        a = P["along"][0] + rnd(k, T) * (P["along"][1] - P["along"][0])
        lat = (torch.randn(k, T, generator=gen, device=dev) * P["lateral_std"]).clamp(-P["lateral_max"], P["lateral_max"])
        c = s[:, None] + a[..., None] * seg[:, None] + lat[..., None] * n_hat[:, None]          # (k, T, 2)
        r = rb[:, None]
        ok = torch.linalg.norm(c - s[:, None], dim=-1) - r >= P["start_clear"]
        ok &= torch.linalg.norm(c - dock[:, None], dim=-1) - r >= P["dock_clear"]
        ok &= torch.linalg.norm(c - pre[:, None], dim=-1) - r >= P["dock_clear"]
        ok &= square_dist(c, half) - r >= P["table_gap"]
        ok &= (c.abs() <= room - r[..., None]).all(-1)
        for jj in range(j):                                # earlier placed obstacles
            sl = order[:, jj]
            pj = pose[torch.arange(k, device=dev), sl, :2]
            onj = on[torch.arange(k, device=dev), sl]
            gap = torch.linalg.norm(c - pj[:, None], dim=-1) - r - obs_set.rb[sl][:, None]
            ok &= ~onj[:, None] | (gap >= P["pair_gap"])
        has = ok.any(-1) & want
        first = torch.argmax(ok.float(), -1)
        cc = c[torch.arange(k, device=dev), first]
        yaw = (rnd(k) * 2 - 1) * math.pi
        idx = torch.arange(k, device=dev)
        pose[idx, slot] = torch.where(has[:, None], torch.cat([cc, yaw[:, None]], -1), pose[idx, slot])
        on[idx, slot] = has
    return pose, on


# ---------------------------------------------------------------------------------------------- observation
def obstacle_features(env, base):
    """(n, N_OBS_SLOTS * 9) privileged features of the nearest placed obstacles (base frame)."""
    S = env.obs_set
    n, dev = env.n, env.dev
    c, s_ = torch.cos(base[:, 2]), torch.sin(base[:, 2])
    dx = env.obst_pose[..., 0] - base[:, None, 0]
    dy = env.obst_pose[..., 1] - base[:, None, 1]
    xb, yb = c[:, None] * dx + s_[:, None] * dy, -s_[:, None] * dx + c[:, None] * dy
    th = env.obst_pose[..., 2] - base[:, None, 2]
    dist = torch.hypot(xb, yb) - S.rb[None]
    dist = torch.where(env.obst_on, dist, torch.full_like(dist, 1e3))
    m = min(N_OBS_SLOTS, S.K)
    near = torch.argsort(dist, -1)[:, :m]
    g = lambda t: torch.gather(t, 1, near)
    ex = lambda v: v[None].expand(n, -1)
    on = g(env.obst_on.float())
    rnd = g(ex(S.round))
    feat = torch.stack([g(xb), g(yb), g(ex(S.hx)), g(ex(S.hy)),
                        torch.where(rnd > 0, torch.ones_like(on), torch.cos(2 * g(th))),
                        torch.where(rnd > 0, torch.zeros_like(on), torch.sin(2 * g(th))),
                        g(ex(S.h)), g(ex(S.tall)), on], -1) * on[..., None]
    if m < N_OBS_SLOTS:
        feat = torch.cat([feat, torch.zeros(n, N_OBS_SLOTS - m, len(OBS_FEAT), device=dev)], 1)
    return feat.reshape(n, -1)


# ---------------------------------------------------------------------------------------------- rendered layouts
def rendered_layouts(cf: dict, seed: int, count: int, obst_count=None, n_render: int = 1024, device="cuda:0",
                     cache: bool = True):
    """Visible-start layouts (cmrl.camenv CamPickHoldEnv._visible_fwd) for a camfwd config, cached on disk under
    .cache/camfwd_layouts/ (key: config, seed, count, obstacle count, render batch). Used by the teacher, whose own
    environment does not render. Returns a tuple of tensors on `device`."""
    import hashlib
    import json
    lay_cf = {k: v for k, v in cf.items() if k != "teacher_obs"}      # what the teacher observes does not change layouts
    key = hashlib.sha1(json.dumps([lay_cf, seed, count, obst_count, n_render], sort_keys=True).encode()).hexdigest()[:16]
    p = ROOT / ".cache" / "camfwd_layouts" / f"{key}.pt"
    if cache and p.exists():
        return tuple(t.to(device) for t in torch.load(p, map_location=device))
    from .camenv import CamPickHoldEnv
    env = CamPickHoldEnv(min(n_render, count), seed=0, auto_reset=False, camfwd=cf, device=device)
    lay = env.visible_layouts(seed, count, obst_count=obst_count)
    del env
    torch.cuda.empty_cache()
    if cache:
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(tuple(t.cpu() for t in lay), p)
    return lay


def extra_obs_dim(cf) -> int:
    return len(extra_obs_names(cf))


def route_features(env, base):
    """(n, 3): carrot of the navigation function (the pre-dock point once within `lookahead` of it) in the base
    frame, and the cost-to-go at the robot's cell / 5 (clipped to 2)."""
    nav = env.nav
    p = base[:, :2]
    _, _, pre, _ = dock_pose(env, env.obj_start[:, :2], nav.predock)
    wp = nav.carrot(p)
    wp = torch.where((torch.linalg.norm(p - pre, dim=-1) < nav.E["lookahead"])[:, None], pre, wp)
    c, s_ = torch.cos(base[:, 2]), torch.sin(base[:, 2])
    dx, dy = wp[:, 0] - p[:, 0], wp[:, 1] - p[:, 1]
    G, h = nav.G, nav.h
    ij = ((p + nav.E["extent"]) / h).long().clamp(0, G - 1)
    cost = nav.D.reshape(env.n, -1)[torch.arange(env.n, device=env.dev), ij[:, 0] * G + ij[:, 1]]
    return torch.stack([c * dx + s_ * dy, -s_ * dx + c * dy, (cost / 5.0).clamp(max=2.0)], -1)
