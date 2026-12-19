"""Camera + motor-sensor state estimation for Patrick, batched in torch (GPU in simulation, CPU on the robot).
The same file runs on the robot (deploy/export_cam_policy.py copies it into the export folder), so the policy sees
identical numbers in simulation and on Patrick.

Pipeline per control tick (10 Hz):
  1. Back-projection. Depth map (ZED MEASURE.DEPTH, registered to the left rectified image, metres, NaN invalid) and
     the rectified intrinsics (fx, fy, cx, cy) -> 3-D points in the camera frame, as MEASURE.XYZ; the camera
     extrinsics (CAD / MJCF, base frame) bring them into the robot base frame (x forward, z up, floor level).
     Only random subsets of the candidate pixels are back-projected (table: 384, bottle: 256).
  2. Bottle (detector mask & valid depth). Outliers far from the median are dropped (mask bleeding onto the
     background). The top of the bottle is the 97th height percentile; the body points (below the neck, above the
     table) are fitted with a vertical circle of the bottle radius (robust Gauss-Newton, Cauchy weights): the axis
     position. Centre height = table height + bottle height / 2. Measured dimensions are reported too: height = top -
     table, diameter = lateral extent of the body points (the object's size from the camera, as the SDK's 3-D box).
  3. Table. Points within +-band of the nominal table height, bottle excluded (plane segmentation). Orientation =
     the rotation whose bounding rectangle of the points has the smallest area (square table: modulo 90 deg).
     Centre: the known side length is placed against the observed edges; an edge counts as observed when the robot is
     on its side of the table (the near edges are always in view: the camera sees the table top from 0.2 m above).
  4. Grasp detector from the finger servos (AX-18A Present Position + Present Load): closure commanded, finger
     stopped short of closed (closing on nothing reaches >= 93 %) and load above a threshold -> holding.
  5. Tracker in the odometry frame (Kobuki wheel odometry + gyro). The bottle and the table are static until the
     grasp, so a track is propagated by odometry and corrected by gated measurements (scalar Kalman update; noise
     grows with Z^2). While the grasp detector says "holding", the bottle is attached to the hand (forward
     kinematics of the measured joint angles). This bridges the far phase, where the camera (looking backward)
     sees the bottle in only 19 % of the teacher's steps (docs/DESIGN.md, camera phase).
"""
from __future__ import annotations

import math

import torch

PI = math.pi


# ---------------------------------------------------------------------------------------------- geometry helpers
def to_base(p, base):
    """Odom-frame points (..., 3) -> base frame, base = (x, y, yaw) (..., 3); z kept (floor frame)."""
    c, s = torch.cos(base[..., 2]), torch.sin(base[..., 2])
    dx, dy = p[..., 0] - base[..., 0], p[..., 1] - base[..., 1]
    return torch.stack([c * dx + s * dy, -s * dx + c * dy, p[..., 2]], -1)


def from_base(p, base):
    c, s = torch.cos(base[..., 2]), torch.sin(base[..., 2])
    return torch.stack([base[..., 0] + c * p[..., 0] - s * p[..., 1], base[..., 1] + s * p[..., 0] + c * p[..., 1],
                        p[..., 2]], -1)


def wrap(a):
    return torch.remainder(a + PI, 2 * PI) - PI


def wrap90(a):
    """Angle difference modulo 90 deg (square table symmetry), in [-45, 45) deg."""
    q = PI / 2
    return torch.remainder(a + q / 2, q) - q / 2


def nanq(x, q):
    """nanquantile along the last dim; rows that are all NaN give NaN."""
    return torch.nanquantile(x, torch.as_tensor(q, dtype=x.dtype, device=x.device), dim=-1)


def _priority(m, device):
    """Fixed pseudo-random priority per pixel index (integer hash): the same subset on GPU and CPU."""
    i = torch.arange(m, device=device, dtype=torch.int64)
    h = (i * 2654435761 + 97531) % 4294967296
    h = (h ^ (h >> 13)) * 1274126177 % 4294967296
    return h.double() / 4294967296.0


def sample_idx(mask, k, gen=None):
    """Subset of at most k masked entries per row, chosen by a fixed pseudo-random pixel priority (deterministic, so
    simulation and the robot runtime pick the same pixels): indices (N, k), ok (N, k). `gen` is unused."""
    r = _priority(mask.shape[1], mask.device)
    score = torch.where(mask, r + 1.0, torch.zeros_like(r))
    k = min(k, mask.shape[1])
    s, idx = torch.topk(score, k, dim=1)
    return idx, s > 0.5


# ---------------------------------------------------------------------------------------------- back-projection
def camera_rays(K, H, W, device):
    """Unit-depth rays (H*W, 3) in the OpenCV camera frame: ((u - cx) / fx, (v - cy) / fy, 1)."""
    v, u = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                          torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], torch.ones_like(u)], -1).reshape(-1, 3)


def cam_to_base_tf(R, t, n, dR=None, dt=None):
    """Per-world (M (n, 3, 3), c (n, 3)) with p_base = M p_cam + c, p_cam = depth * ray (MEASURE.XYZ).
    (R, t): OpenCV camera -> base frame. (dR, dt): optional extrinsic calibration error of the simulated camera,
    unknown to the estimator: the true camera is the nominal one composed with (dR, dt), so a point rendered at
    p_nom in the nominal camera frame is measured at dR^T (p_nom - dt) in the true camera frame."""
    if dR is None:
        return R.expand(n, 3, 3), t.expand(n, 3)
    M = R @ dR.transpose(1, 2)
    return M, t - torch.einsum("nij,nj->ni", M, dt)


def point_heights(Zf, rays, M, c):
    """Base-frame height of every pixel's point (N, H*W) (cheap: one row of the transform)."""
    return Zf * torch.einsum("kc,nc->nk", rays, M[:, 2, :]) + c[:, 2:3]


def points_at(Zf, idx, rays, M, c):
    """Base-frame points (N, k, 3) of the pixels idx (N, k)."""
    Zk = Zf.gather(1, idx)
    r = rays[idx]                                          # (N, k, 3)
    return torch.nan_to_num(Zk)[..., None] * torch.einsum("nkj,nij->nki", r, M) + c[:, None, :]


# ---------------------------------------------------------------------------------------------- bottle
def bottle_measure(Q, w, cam_xy, table_z, r0, h0, neck_h, min_px=4, f_px=None):
    """Bottle from (a random subset of) the points under the detector mask with valid depth: Q (N, k, 3) base
    frame, w (N, k) bool, table_z (N,) (NaN unknown).
    Returns dict pos (N, 3), diameter (N,), height (N,) (top of the visible bottle above the table), n (N,),
    ok (N,) bool, range (N,) camera distance."""
    nan = torch.full_like(Q[..., 0], float("nan"))
    x, y, z = (torch.where(w, Q[..., i], nan) for i in range(3))
    mx, my = torch.nanmedian(x, 1).values, torch.nanmedian(y, 1).values
    ztop = nanq(z, 0.97)
    w = w & (torch.hypot(x - mx[:, None], y - my[:, None]) < 0.12) & ((z - ztop[:, None]).abs() < 0.35)
    tz = torch.where(torch.isfinite(table_z), table_z, torch.full_like(table_z, -1e3))
    # body points: below the top rim, above the table. At 160 x 90 the 27 mm neck is mostly sub-pixel; any neck
    # points left are ~19 mm off the body circle and get negligible Cauchy weight in the fit.
    body = w & (z < (ztop - 0.01)[:, None]) & (z > (tz + 0.01)[:, None])
    nb = body.sum(1)
    use = torch.where((nb >= min_px)[:, None], body, w)
    n = use.sum(1)
    wf = use.float()
    cnt = wf.sum(1).clamp(min=1)
    q = Q[..., :2]
    mean = (q * wf[..., None]).sum(1) / cnt[:, None]
    u = mean - cam_xy
    u = u / torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=1e-6)
    c = mean + u * (PI / 4) * r0          # mean of a front half-circle sampled uniformly across the image
    for _ in range(6):                    # Gauss-Newton on sum rho(|q - c| - r0), Cauchy weights (5 mm)
        dv = q - c[:, None]
        dist = torch.linalg.norm(dv, dim=-1).clamp(min=1e-6)
        e = dist - r0
        J = -dv / dist[..., None]
        wr = wf / (1 + (e / 0.005) ** 2)
        A = torch.einsum("nk,nki,nkj->nij", wr, J, J) + 1e-6 * torch.eye(2, device=Q.device)
        b = torch.einsum("nk,nki,nk->ni", wr, J, e)
        c = c - torch.linalg.solve(A, b)
    zc = torch.where(torch.isfinite(table_z), table_z + h0 / 2, ztop - h0 / 2)
    pos = torch.cat([c, zc[:, None]], -1)
    perp = torch.stack([-u[:, 1], u[:, 0]], -1)
    lat = torch.where(use, ((q - c[:, None]) * perp[:, None]).sum(-1), torch.full_like(nan, float("nan")))
    rng = torch.linalg.norm(mean - cam_xy, dim=-1)
    # lateral extent of the body points; + one pixel footprint (outermost pixel centres lie half a pixel inside the
    # silhouette on each side)
    diam = (nanq(lat, 0.97) - nanq(lat, 0.03)) / 0.94 + (rng / f_px if f_px else 0.0)
    height = ztop - table_z
    ok = (n >= min_px) & torch.isfinite(pos).all(-1) & (torch.linalg.norm(c - mean, dim=-1) < 0.1)
    pos = torch.where(ok[:, None], pos, torch.zeros_like(pos))
    return {"pos": pos, "diameter": diam, "height": height, "n": n, "ok": ok, "range": rng}


# ---------------------------------------------------------------------------------------------- table
def table_measure(Q, w, cam_xy, size, depth, K, R, t, min_px=30, n_probe=8, probe_out=0.04):
    """Square table of known side `size` from the table-top points.
    Orientation: smallest-area bounding rectangle of the points (modulo 90 deg). Centre: an edge of that rectangle
    is "observed" when free-space probes 4 cm beyond it, on the table plane, project into the image and the depth
    there is larger than the probe's (the camera sees past the edge: floor or background). The known side length is
    placed against the observed edges; with no observed edge on an axis, the edge on the robot's side is assumed.
    Q (N, k, 3), w (N, k): a random subset of the table-top candidate points (base frame; plane segmentation:
    valid depth, within +-band of the nominal table height, bottle excluded, within range). depth (N, H, W) and the
    nominal camera model (K, R, t) are used for the probes.
    Returns dict pose (N, 3) = (x, y, yaw) base frame (yaw modulo 90 deg), z (N,), n (N,), ok (N,),
    sides (N,) number of observed edges (0-4)."""
    n = w.sum(1)
    nan = torch.full_like(Q[..., 0], float("nan"))
    x, y, z = (torch.where(w, Q[..., i], nan) for i in range(3))
    tz = torch.nanmedian(z, 1).values

    def extents(th):                     # th (N, T) -> lo/hi in x, y (N, T)
        c, s = torch.cos(th)[..., None], torch.sin(th)[..., None]
        xr = c * x[:, None] + s * y[:, None]
        yr = -s * x[:, None] + c * y[:, None]
        qx, qy = nanq(xr, [0.01, 0.99]), nanq(yr, [0.01, 0.99])
        return qx[0], qx[1], qy[0], qy[1]

    N = Q.shape[0]
    dev = Q.device
    th = torch.deg2rad(torch.arange(0, 90, 3.0, device=dev)).expand(N, -1)
    xl, xh, yl, yh = extents(th)
    area = torch.nan_to_num((xh - xl) * (yh - yl), nan=1e9)
    th0 = th.gather(1, area.argmin(1, keepdim=True))
    th = th0 + torch.deg2rad(torch.arange(-2, 3, 1.0, device=dev))
    xl, xh, yl, yh = extents(th)
    area = torch.nan_to_num((xh - xl) * (yh - yl), nan=1e9)
    j = area.argmin(1, keepdim=True)
    th = th.gather(1, j)[:, 0]
    xl, xh, yl, yh = (torch.nan_to_num(v.gather(1, j)[:, 0]) for v in (xl, xh, yl, yh))
    c, s = torch.cos(th), torch.sin(th)
    # ---- free-space probes beyond each edge: sides x = lo, x = hi, y = lo, y = hi (rotated frame)
    f = torch.linspace(0.1, 0.9, n_probe, device=dev)
    alx = xl[:, None] + f * (xh - xl)[:, None]
    aly = yl[:, None] + f * (yh - yl)[:, None]
    o = torch.full_like(alx, probe_out)
    pr_x = torch.stack([(xl[:, None] - o).expand_as(aly), (xh[:, None] + o).expand_as(aly), alx, alx], 1)
    pr_y = torch.stack([aly, aly, (yl[:, None] - o).expand_as(alx), (yh[:, None] + o).expand_as(alx)], 1)
    pb = torch.stack([c[:, None, None] * pr_x - s[:, None, None] * pr_y, s[:, None, None] * pr_x + c[:, None, None] * pr_y,
                      tz[:, None, None].expand_as(pr_x)], -1)                    # (N, 4, M, 3) base frame
    pc = (pb - t) @ R                                                             # camera frame (OpenCV)
    Zp = pc[..., 2]
    u = torch.round(K["fx"] * pc[..., 0] / Zp.clamp(min=1e-3) + K["cx"])
    v = torch.round(K["fy"] * pc[..., 1] / Zp.clamp(min=1e-3) + K["cy"])
    H, W = depth.shape[1:]
    inimg = (Zp > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & torch.isfinite(Zp)
    ui = u.clamp(0, W - 1).nan_to_num(0).long()
    vi = v.clamp(0, H - 1).nan_to_num(0).long()
    D = depth.reshape(N, -1).gather(1, (vi * W + ui).reshape(N, -1)).reshape(ui.shape)
    seen = inimg & torch.isfinite(D)
    free = seen & (D > Zp + 0.03)
    nseen = seen.sum(-1)
    obs_side = (nseen >= 2) & (free.sum(-1) >= 0.6 * nseen)                      # (N, 4)
    cx = c * cam_xy[..., 0] + s * cam_xy[..., 1]
    cy = -s * cam_xy[..., 0] + c * cam_xy[..., 1]

    def centre(lo, hi, cc, lo_obs, hi_obs):
        full = ((hi - lo) > size - 0.05) | (lo_obs & hi_obs)
        guess = torch.where(cc < lo, lo + size / 2, torch.where(cc > hi, hi - size / 2,
                                                                 0.5 * ((hi - size / 2) + (lo + size / 2))))
        return torch.where(full, 0.5 * (lo + hi), torch.where(lo_obs, lo + size / 2,
                                                               torch.where(hi_obs, hi - size / 2, guess)))
    ux = centre(xl, xh, cx, obs_side[:, 0], obs_side[:, 1])
    uy = centre(yl, yh, cy, obs_side[:, 2], obs_side[:, 3])
    pose = torch.stack([c * ux - s * uy, s * ux + c * uy, th], -1)
    ok = (n >= min_px) & torch.isfinite(pose).all(-1)
    pose = torch.where(ok[:, None], pose, torch.zeros_like(pose))
    return {"pose": pose, "z": tz, "n": n, "ok": ok, "sides": obs_side.sum(-1)}


def table_cluster(xy, ok, seed_xy, has_seed, link: float, iters: int = 24):
    """Mask (N, k) of the points connected (single linkage, distance <= link) to the valid point nearest seed_xy.
    Worlds without a seed keep every valid point."""
    N, k = ok.shape
    d = torch.cdist(xy, xy)
    adj = (d <= link) & ok[:, :, None] & ok[:, None, :]
    ds = torch.linalg.norm(xy - seed_xy[:, None], dim=-1).masked_fill(~ok, float("inf"))
    s0 = ds.argmin(1)
    reach = torch.zeros_like(ok)
    reach[torch.arange(N, device=ok.device), s0] = True
    reach &= ok
    for _ in range(iters):
        new = (adj & reach[:, None, :]).any(-1) | reach
        if torch.equal(new, reach):
            break
        reach = new
    return torch.where(has_seed[:, None], reach, ok)


def measure_scene(depth, mask, rays, M, c, cam_xy, K, R, t, geom: dict, pc: dict, gen=None, table_prior=None):
    """One frame -> bottle and table measurements (base frame). depth (N, H, W) metres NaN invalid, mask (N, H, W)
    bool (detector), rays = camera_rays(K, H, W), (M, c) = cam_to_base_tf(...), (R, t) the nominal extrinsics.
    geom: bottle radius r0, height h0, neck_h, table_z (nominal height), table_size. pc: configs/camera.yaml
    perception."""
    N = depth.shape[0]
    Zf = depth.reshape(N, -1)
    valid = torch.isfinite(Zf)
    excl = torch.nn.functional.max_pool2d(mask.float()[:, None], 5, 1, 2)[:, 0].reshape(N, -1) > 0
    zb = point_heights(Zf, rays, M, c)
    tc = valid & ~excl & ((zb - geom["table_z"]).abs() < pc["table_band"])
    if pc.get("table_gate", False):
        # camera-forward phase: obstacles (>= 0.65 m from the table edge) have vertical faces at table height that a
        # height band alone accepts. Region of interest: the table holds the bottle, so every table point lies within
        # the table diagonal (+ margin) of the bottle seen in this frame; once the table is tracked, points must also
        # lie inside the tracked table square + margin (previous tick's estimate).
        P = torch.nan_to_num(Zf)[..., None] * torch.einsum("kj,nij->nki", rays, M) + c[:, None, :]      # (N, HW, 3)
        bm = mask.reshape(N, -1) & valid
        nb = bm.sum(1)
        nanp = torch.full_like(P[..., 0], float("nan"))
        bxy = torch.stack([torch.nanmedian(torch.where(bm, P[..., k], nanp), 1).values for k in (0, 1)], -1)
        side = float(geom["table_size"])
        r_gate = side * math.sqrt(2.0) + pc.get("table_gate_margin", 0.15)
        seed_ok = nb >= 3
        near_b = (torch.linalg.norm(P[..., :2] - bxy[:, None], dim=-1) <= r_gate) & seed_ok[:, None]
        if table_prior is not None:
            tb, yaw_rel, has_t = table_prior
            th = -yaw_rel                                               # table orientation in the base frame
            ct, st = torch.cos(th)[:, None], torch.sin(th)[:, None]
            dx, dy = P[..., 0] - tb[:, None, 0], P[..., 1] - tb[:, None, 1]
            lx, ly = (ct * dx + st * dy).abs(), (-st * dx + ct * dy).abs()
            lim = side / 2 + pc.get("table_gate_margin", 0.15)
            in_sq = (lx <= lim) & (ly <= lim)
            # tracked table: its square (and the bottle region when the bottle is seen); otherwise the bottle region
            # only. Neither: no table measurement this frame (the tracker keeps its estimate).
            tc &= torch.where(has_t[:, None], in_sq & (near_b | ~seed_ok[:, None]), near_b)
        else:
            tc &= near_b
    it, okt = sample_idx(tc, 384, gen)
    Qt = points_at(Zf, it, rays, M, c)
    okt = okt & (torch.linalg.norm(Qt[..., :2] - cam_xy, dim=-1) < pc["table_max_range"])
    if pc.get("table_gate", False):
        # keep the connected patch (single linkage table_link) that contains the candidate point nearest the bottle:
        # the bottle stands on the table, and obstacles are >= 0.65 m from the table edge
        okt = okt & table_cluster(Qt[..., :2], okt, bxy, nb >= 3, pc.get("table_link", 0.4))
    tab = table_measure(Qt, okt, cam_xy, geom["table_size"], depth, K, R, t)
    ib, okb = sample_idx(mask.reshape(N, -1) & valid, 256, gen)
    Qb = points_at(Zf, ib, rays, M, c)
    tz = torch.where(tab["ok"], tab["z"], torch.full_like(tab["z"], float("nan")))
    bot = bottle_measure(Qb, okb, cam_xy, tz, geom["r0"], geom["h0"], geom["neck_h"], min_px=pc["min_bottle_px"],
                         f_px=K["fx"])
    return bot, tab


def pool_policy_image(depth, mask, factor: int = 2, dmax: float = 4.0):
    """Policy image (n, 2, H/f, W/f): channel 0 depth (metres / dmax, invalid = 0, min-pooled so thin structures
    and the nearest surface survive), channel 1 bottle mask (max-pooled)."""
    F = torch.nn.functional
    d = torch.nan_to_num(depth, nan=1e3, posinf=1e3, neginf=1e3)
    d = -F.max_pool2d(-d[:, None], factor)
    d = torch.where(d > 100, torch.zeros_like(d), (d / dmax).clamp(0, 1))
    m = F.max_pool2d(mask.float()[:, None], factor)
    return torch.cat([d, m], 1)


# ---------------------------------------------------------------------------------------------- arm FK
def kin_chain(mjm) -> dict:
    """Arm chain from the MJCF (same as deploy/export_policy.kin_chain): body pos / quat / joint axis per link."""
    chain = []
    for b, j in (("shoulder_link", "shoulder_yaw"), ("forearm_link", "elbow_pitch"), ("hand_link", "wrist_roll")):
        bid = mjm.body(b).id
        chain.append({"body": b, "pos": mjm.body_pos[bid].tolist(), "quat": mjm.body_quat[bid].tolist(),
                      "axis": mjm.jnt_axis[mjm.joint(j).id].tolist()})
    sid = mjm.site("tcp").id
    return {"chain": chain, "tcp_site": mjm.site_pos[sid].tolist(), "base_h": float(mjm.body("base_link").pos[2])}


def _quat_mat(q):
    w, x, y, z = q
    return torch.tensor([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]], dtype=torch.float32)


def _axis_rot(axis, ang):
    """(N,) angles about a fixed unit axis -> (N, 3, 3)."""
    a = axis / torch.linalg.norm(axis)
    K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float32, device=ang.device)
    s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    return torch.eye(3, device=ang.device) + s * K + (1 - c) * (K @ K)


class TorchFK:
    """TCP position and hand orientation in the base frame from the three arm joint angles (measured)."""

    def __init__(self, kin: dict, device):
        self.dev = device
        self.links = [(torch.tensor(l["pos"], device=device), _quat_mat(l["quat"]).to(device),
                       torch.tensor(l["axis"], dtype=torch.float32, device=device)) for l in kin["chain"]]
        self.tcp = torch.tensor(kin["tcp_site"], device=device)
        self.base_h = kin["base_h"]

    def __call__(self, q):
        N = q.shape[0]
        R = torch.eye(3, device=q.device).repeat(N, 1, 1)
        p = torch.zeros(N, 3, device=q.device)
        p[:, 2] = self.base_h
        for i, (pos, Rq, ax) in enumerate(self.links):
            p = p + R @ pos
            R = R @ Rq @ _axis_rot(ax, q[:, i])
        return p + R @ self.tcp, R


# ---------------------------------------------------------------------------------------------- grasp detector
def grasp_detect(closure_cmd, finger_frac, finger_load, cfg):
    """Per finger: closure commanded, finger stopped short of closed, load above threshold. (N, 2) bool."""
    return ((closure_cmd[:, None] > cfg["grasp_closure_cmd"]) & (finger_frac < cfg["grasp_finger_frac"])
            & (finger_load > cfg["grasp_load"]))


# ---------------------------------------------------------------------------------------------- tracker
class Tracker:
    """Bottle and table tracks in the odometry frame (see the module docstring)."""

    def __init__(self, n, cfg: dict, device, r_meas=(0.001, 0.002)):
        self.n, self.dev, self.cfg = n, torch.device(device), cfg
        self.r_meas = r_meas                     # measurement std = a + b Z^2 (m)
        z = lambda *s: torch.zeros(n, *s, device=self.dev)
        b = lambda: torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.odom, self.p, self.P, self.age = z(3), z(3), z(), z()
        self.has, self.held = b(), b()
        self.T, self.has_t, self.age_t = z(3), b(), z()
        self.off_h, self.up_h, self.up_o = z(3), z(3), z(3)
        self.goal_o = z(3)
        self.meas_ok = b()

    def reset(self, mask):
        for v in (self.odom, self.p, self.P, self.age, self.T, self.age_t, self.off_h, self.up_h, self.goal_o):
            v[mask] = 0.0
        for v in (self.has, self.held, self.has_t, self.meas_ok):
            v[mask] = False
        self.up_o[mask] = torch.tensor([0.0, 0.0, 1.0], device=self.dev)

    def step(self, d_odom, bottle, table, held_hat, tcp_b, R_hand, lift, dt=0.1):
        """d_odom (N, 3): (dx, dy, dyaw) of this tick, the robot's displacement in the previous robot frame (the
        relative pose between two odometry readings). bottle / table: dicts from bottle_measure / table_measure
        (base frame). held_hat (N,) bool. tcp_b (N, 3), R_hand (N, 3, 3) from FK. lift (N,): goal height above the
        bottle (task parameter)."""
        cfg = self.cfg
        o = self.odom
        c, s = torch.cos(o[:, 2]), torch.sin(o[:, 2])
        self.odom = torch.stack([o[:, 0] + c * d_odom[:, 0] - s * d_odom[:, 1],
                                 o[:, 1] + s * d_odom[:, 0] + c * d_odom[:, 1], wrap(o[:, 2] + d_odom[:, 2])], -1)
        o = self.odom
        rng = torch.linalg.norm(self.p[:, :2] - o[:, :2], dim=-1)
        ds = torch.linalg.norm(d_odom[:, :2], dim=-1)
        self.P = self.P + (0.03 * ds) ** 2 + (0.02 * d_odom[:, 2].abs() * rng) ** 2   # odometry scale / gyro errors
        self.age = self.age + dt
        self.age_t = self.age_t + dt
        # ---- held: attached to the hand
        start = held_hat & ~self.held
        stop = ~held_hat & self.held
        Rt = R_hand.transpose(1, 2)
        p_b = to_base(self.p, o)
        off = torch.einsum("nij,nj->ni", Rt, p_b - tcp_b)
        up_b0 = to_base(self.up_o + o.new_tensor([0, 0, 0]), torch.cat([torch.zeros_like(o[:, :2]), o[:, 2:]], -1))
        self.off_h = torch.where(start[:, None], off, self.off_h)
        self.up_h = torch.where(start[:, None], torch.einsum("nij,nj->ni", Rt, up_b0), self.up_h)
        att_b = tcp_b + torch.einsum("nij,nj->ni", R_hand, self.off_h)
        up_att_b = torch.einsum("nij,nj->ni", R_hand, self.up_h)
        rot0 = torch.cat([torch.zeros_like(o[:, :2]), o[:, 2:]], -1)
        self.p = torch.where(held_hat[:, None], from_base(att_b, o), self.p)
        self.up_o = torch.where(held_hat[:, None], from_base(up_att_b, rot0), self.up_o)
        self.P = torch.where(held_hat, torch.full_like(self.P, 1e-6), torch.where(stop, torch.full_like(self.P, 4e-4), self.P))
        self.up_o = torch.where(stop[:, None], torch.tensor([0.0, 0.0, 1.0], device=self.dev).expand_as(self.up_o), self.up_o)
        self.age = torch.where(held_hat, torch.zeros_like(self.age), self.age)
        self.held = held_hat.clone()
        # ---- bottle measurement (not while held)
        ok = bottle["ok"] & ~held_hat
        z_o = from_base(bottle["pos"], o)
        a, b_ = self.r_meas
        Rm = (a + b_ * bottle["range"] ** 2) ** 2
        innov = z_o - self.p
        dist = torch.linalg.norm(innov[:, :2], dim=-1)
        gate = torch.clamp(4 * torch.sqrt(self.P + Rm), min=cfg["bottle_gate"])
        accept = ok & self.has & (dist < gate)
        reinit = ok & (~self.has | ((self.age > cfg["reset_age"]) & ~accept))
        K = (self.P / (self.P + Rm))[:, None]
        self.p = torch.where(accept[:, None], self.p + K * innov, torch.where(reinit[:, None], z_o, self.p))
        self.P = torch.where(accept, (1 - K[:, 0]) * self.P, torch.where(reinit, Rm, self.P))
        self.age = torch.where(accept | reinit, torch.zeros_like(self.age), self.age)
        self.has = self.has | reinit
        self.meas_ok = accept | reinit
        # goal: lift above the bottle estimate, frozen while held
        g = self.p + torch.stack([torch.zeros_like(lift), torch.zeros_like(lift), lift], -1)
        self.goal_o = torch.where(self.held[:, None], self.goal_o, g)
        # ---- table
        okt = table["ok"]
        tp = table["pose"]
        zt = from_base(torch.cat([tp[:, :2], torch.zeros_like(tp[:, :1])], -1), o)[:, :2]
        tht = tp[:, 2] + o[:, 2]
        dth = wrap90(tht - self.T[:, 2])
        dpos = zt - self.T[:, :2]
        acc_t = okt & self.has_t & (torch.linalg.norm(dpos, dim=-1) < 0.2) & (dth.abs() < math.radians(25))
        re_t = okt & (~self.has_t | ((self.age_t > cfg["reset_age"]) & ~acc_t))
        g_t = cfg["table_gain"] * (0.5 + 0.5 * (table["sides"] >= 3).float())[:, None]  # trust well-observed tables more
        newT = torch.cat([self.T[:, :2] + g_t * dpos, self.T[:, 2:] + g_t * dth[:, None]], -1)
        self.T = torch.where(acc_t[:, None], newT, torch.where(re_t[:, None], torch.cat([zt, tht[:, None]], -1), self.T))
        self.age_t = torch.where(acc_t | re_t, torch.zeros_like(self.age_t), self.age_t)
        self.has_t = self.has_t | re_t

    # outputs in the current base frame
    def bottle_b(self):
        return to_base(self.p, self.odom)

    def up_b(self):
        rot = torch.cat([torch.zeros_like(self.odom[:, :2]), self.odom[:, 2:]], -1)
        return to_base(self.up_o, rot)

    def goal_b(self):
        return to_base(self.goal_o, self.odom)

    def table_b(self):
        """Table centre (x, y) in the base frame and the base yaw relative to the table frame."""
        tb = to_base(torch.cat([self.T[:, :2], torch.zeros_like(self.T[:, :1])], -1), self.odom)[:, :2]
        return tb, wrap(self.odom[:, 2] - self.T[:, 2])
