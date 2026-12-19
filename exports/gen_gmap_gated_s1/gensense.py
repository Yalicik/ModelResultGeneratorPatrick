"""Student-side sensing of the generalisation phase: everything the camera student (and the robot runtime) computes
from the ZED depth, the bottle mask and Patrick's own sensors. Shared by cmrl.genenv (simulation, batched on the GPU)
and the exported robot runtime (CPU, n = 1), so both produce the same numbers. Plain torch; in an export folder it is
imported next to perception.py and genmap.py.

Per tick (StudentSense.step):
  1. bottle: points under the detector mask; table-top height from the depth points 6-35 cm around the bottle and
     8-26 cm below its top (no nominal table height); bottle measurement and the odometry-frame tracker
     (cmrl.perception);
  2. map: the frame's points enter the student's map (cmrl.genmap) at the odometry pose, arm points removed;
  3. table normal and edge distance at the tracked bottle from the map; the pre-dock point from the bottle track, the
     table height estimate and the normal (same dock geometry as the expert);
  4. route: replanned every `replan_every` ticks (and at the first tick), carrot + cost-to-go;
  5. the student's inputs: est_obs (41 values, cmrl.env layout with the table features = edge point and normal),
     est_goal, aux, route, egocentric map crop, policy image, gate input d_hat (reach ring of the estimated table
     height).
"""
from __future__ import annotations

import math

import torch

try:
    from . import perception as P
    from .genmap import GridMap, local_normal_offsets
except ImportError:                       # export folder: perception.py / genmap.py side by side
    import perception as P
    from genmap import GridMap, local_normal_offsets


# ---------------------------------------------------------------------------------------------- kinematics (lite)
class KinLite:
    """The parts of cmrl.kin.TorchKin the student side needs (reach ring per table height, pitch for a TCP height,
    grasp ring for the dock), built from exported arrays; same formulas."""

    def __init__(self, d: dict, device="cpu"):
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        self.dev = device
        self.axis, self.pitch, self.r, self.phi0, self.z = f(d["axis"]), f(d["pitch"]), f(d["r"]), f(d["phi0"]), f(d["z"])
        self.ring_tab = f(d["ring_tab"])
        self.ring_h = tuple(d["ring_h"])

    @staticmethod
    def export(kin) -> dict:
        """Arrays of a cmrl.kin.TorchKin (with build_ring_table done)."""
        g = lambda t: t.detach().cpu().tolist()
        return {"axis": g(kin.axis), "pitch": g(kin.pitch), "r": g(kin.r), "phi0": g(kin.phi0), "z": g(kin.z),
                "ring_tab": g(kin.ring_tab), "ring_h": list(kin.ring_h)}

    def ring_for(self, top):
        h0, st, m = self.ring_h
        i = torch.round((top - h0) / st).long().clamp(0, int(m) - 1)
        return tuple(self.ring_tab[i, j] for j in range(4))

    def pitch_for_z(self, z, near):
        cost = (self.z - z.unsqueeze(-1)).abs() + 0.02 * (self.pitch - near.unsqueeze(-1)).abs()
        return self.pitch[cost.argmin(-1)]

    def reach_distance(self, obj_b, ring):
        r_lo, r_hi, phi_lo, phi_hi = ring
        rel = obj_b[..., :2] - self.axis
        r = torch.linalg.norm(rel, dim=-1)
        phi = torch.atan2(rel[..., 1], rel[..., 0])
        mid = 0.5 * (phi_lo + phi_hi)
        half = 0.5 * (phi_hi - phi_lo)
        dphi = torch.remainder(phi - mid + torch.pi, 2 * torch.pi) - torch.pi
        inside_ang = dphi.abs() <= half
        radial = torch.clamp(torch.maximum(r_lo - r, r - r_hi), min=0.0)
        edge = mid + torch.sign(dphi) * half
        e = torch.stack([torch.cos(edge), torch.sin(edge)], -1)
        t = torch.minimum(torch.maximum((rel * e).sum(-1), r_lo), r_hi)
        seg = torch.linalg.norm(rel - t.unsqueeze(-1) * e, dim=-1)
        return torch.where(inside_ang, radial, seg)


def grasp_ring_w(kin, z_grasp):
    """Per-world TCP radius / bearing around the yaw axis at the grasp pitch for bottle-centre heights z_grasp (k,)."""
    p = kin.pitch_for_z(z_grasp, torch.ones_like(z_grasp))
    i = torch.argmin((kin.pitch[None] - p[:, None]).abs(), -1)
    return kin.r[i], kin.phi0[i]


def dock_from(kin, obj_xy, nrm, z_grasp, predock: float):
    """Dock position, heading psi (TCP bearing points into the table along -nrm), pre-dock point, unit h = base +x
    direction, for bottles at obj_xy with outward table normal nrm (same frame), per world."""
    r_g, phi_g = grasp_ring_w(kin, z_grasp)
    psi = torch.atan2(-nrm[:, 1], -nrm[:, 0]) - phi_g
    c, s = torch.cos(psi), torch.sin(psi)
    tb = kin.axis[None] + r_g[:, None] * torch.stack([torch.cos(phi_g), torch.sin(phi_g)], -1)
    dock = obj_xy - torch.stack([c * tb[:, 0] - s * tb[:, 1], s * tb[:, 0] + c * tb[:, 1]], -1)
    h = torch.stack([c, s], -1)
    return dock, psi, dock + predock * h, h


def rot2(v, yaw):
    """Rotate vectors v (n, 2) by -yaw (odometry -> base frame directions)."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], -1)


def arm_points(fk, q):
    """Arm link origins and the TCP (base frame) plus midpoints between them (n, 7, 3), from joint angles q (n, 3)."""
    N = q.shape[0]
    R = torch.eye(3, device=q.device).repeat(N, 1, 1)
    p = torch.zeros(N, 3, device=q.device)
    p[:, 2] = fk.base_h
    pts = []
    for i, (pos, Rq, ax) in enumerate(fk.links):
        p = p + R @ pos
        R = R @ Rq @ P._axis_rot(ax, q[:, i])
        pts.append(p)
    pts.append(p + R @ fk.tcp)
    mids = [(a + b) / 2 for a, b in zip(pts[:-1], pts[1:])]
    return torch.stack(pts + mids, 1)


def table_height_near_bottle(Pts, valid, Qb, okb):
    """Table-top height near the bottle: median height of depth points 6-35 cm (horizontal) from the bottle's median
    position and 8-26 cm below the bottle's top (97th height percentile of its points)."""
    nan = torch.full_like(Qb[..., 0], float("nan"))
    bx = torch.nanmedian(torch.where(okb, Qb[..., 0], nan), 1).values
    by = torch.nanmedian(torch.where(okb, Qb[..., 1], nan), 1).values
    zt = torch.nanquantile(torch.where(okb, Qb[..., 2], nan), 0.97, dim=1)
    dxy = torch.hypot(Pts[..., 0] - bx[:, None], Pts[..., 1] - by[:, None])
    sel = valid & (dxy > 0.06) & (dxy < 0.35) & (Pts[..., 2] < zt[:, None] - 0.08) & (Pts[..., 2] > zt[:, None] - 0.26)
    zsel = torch.where(sel, Pts[..., 2], torch.full_like(Pts[..., 2], float("nan")))
    h = torch.nanmedian(zsel, 1).values
    ok = (sel.sum(1) >= 8) & (okb.sum(1) >= 4) & torch.isfinite(h)
    return torch.nan_to_num(h), ok


class StudentSense:
    """Batched student sensing state (n worlds or 1 robot)."""

    def __init__(self, n, G: dict, pc: dict, kin, fk, geom: dict, nominal_h: float, device):
        self.n, self.dev, self.G, self.pc, self.kin, self.fk, self.geom = n, torch.device(device), G, pc, kin, fk, geom
        self.nominal_h = float(nominal_h)
        Mc, E = G["map"], G["expert"]
        self.Mc, self.E = Mc, E
        self.tracker = P.Tracker(n, pc, self.dev)
        self.smap = GridMap(n, Mc, E, G["obstacles"]["tall_z"], self.dev)
        self.offs_n = local_normal_offsets(G["object"]["normal_radius"], self.dev)
        z = lambda *s: torch.zeros(n, *s, device=self.dev)
        self.h_est, self.has_h = z(), torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.nrm_s, self.edge_s, self.ntab_s, self.pre_s, self.route_s = z(2), z(), z(), z(2), z(3)
        # bottle acquisition (configs/gen.yaml perception.bottle_accum_frames, 0 = off): until the tracker has the
        # bottle, a frame with fewer than min_bottle_px valid bottle points is measured from its points pooled with
        # those of the previous k frames (odometry frame; the robot waits for the first detection, so they coincide).
        # A small far bottle is mostly depth-edge pixels, which the ZED (and the camera DR) often drops.
        self.acc_k = int(pc.get("bottle_accum_frames", 0) or 0)
        if self.acc_k > 0:
            self.acc_q = torch.zeros(n, self.acc_k, self.ACC_PTS, 3, device=self.dev)
            self.acc_w = torch.zeros(n, self.acc_k, self.ACC_PTS, dtype=torch.bool, device=self.dev)
            self.acc_i = 0

    ACC_PTS = 32                  # bottle points kept per frame for the acquisition pool (a far bottle has < 32)

    def reset(self, mask):
        self.tracker.reset(mask)
        self.smap.reset(mask)
        if self.acc_k > 0:
            self.acc_w[mask] = False
        self.h_est[mask], self.has_h[mask] = 0.0, False
        for t in (self.nrm_s, self.edge_s, self.ntab_s, self.pre_s, self.route_s):
            t[mask] = 0.0

    @torch.no_grad()
    def _acquisition_pool(self, Qb, okb, d_odom):
        """Bottle points of this frame (base frame, valid first: P.sample_idx) -> the points to measure from: this
        frame's, plus the stored points of the last acc_k frames for worlds without a bottle track whose frame alone
        has fewer than min_bottle_px. Stores this frame's points (odometry frame)."""
        o = self.tracker.odom                       # pose of the previous tick; this frame's pose as in Tracker.step
        co, so = torch.cos(o[:, 2]), torch.sin(o[:, 2])
        pose = torch.stack([o[:, 0] + co * d_odom[:, 0] - so * d_odom[:, 1],
                            o[:, 1] + so * d_odom[:, 0] + co * d_odom[:, 1], o[:, 2] + d_odom[:, 2]], -1)
        pool = ~self.tracker.has & (okb.sum(1) < self.pc["min_bottle_px"])
        n, S = Qb.shape[0], self.ACC_PTS
        old_b = P.to_base(self.acc_q.reshape(n, -1, 3), pose[:, None, :])
        old_w = self.acc_w.reshape(n, -1) & pool[:, None]
        self.acc_q[:, self.acc_i] = P.from_base(Qb[:, :S], pose[:, None, :])
        self.acc_w[:, self.acc_i] = okb[:, :S]
        self.acc_i = (self.acc_i + 1) % self.acc_k
        return torch.cat([Qb, old_b], 1), torch.cat([okb, old_w], 1)

    @torch.no_grad()
    def step(self, depth, mask, rays, M, c, cam_xy, Kd, meas, closure, arm_goal, cmd, prev_action, lift, max_v, max_w,
             dt, due):
        """depth (n, H, W) metres NaN invalid, mask (n, H, W) bool, (M, c) camera -> base, meas: sensor dict (q, dq,
        finger_frac, finger_load, d_odom, v, w), robot command state (closure (n,), arm_goal (n, 3), cmd (n, 2),
        prev_action (n, 6)), lift (n,) goal height above the bottle, due (n,) bool: replan these worlds now."""
        n, pc, E, Mc, g = self.n, self.pc, self.E, self.Mc, self.geom
        Zf = depth.reshape(n, -1)
        Pts = torch.nan_to_num(Zf)[..., None] * torch.einsum("kj,nij->nki", rays, M) + c[:, None, :]
        valid = torch.isfinite(Zf) & (Zf <= Mc["max_range"])
        ib, okb = P.sample_idx(mask.reshape(n, -1) & torch.isfinite(Zf), 256)
        Qb = P.points_at(Zf, ib, rays, M, c)
        if self.acc_k > 0:
            Qb, okb = self._acquisition_pool(Qb, okb, meas["d_odom"])
        h_meas, h_ok = table_height_near_bottle(Pts, valid, Qb, okb)
        tz = torch.where(self.has_h, self.h_est, torch.where(h_ok, h_meas, torch.full_like(h_meas, float("nan"))))
        bot = P.bottle_measure(Qb, okb, cam_xy, tz, g["r0"], g["h0"], g["neck_h"], min_px=pc["min_bottle_px"], f_px=Kd["fx"])
        upd = h_ok & bot["ok"]
        self.h_est = torch.where(upd & self.has_h, 0.8 * self.h_est + 0.2 * h_meas, torch.where(upd, h_meas, self.h_est))
        self.has_h = self.has_h | upd
        q = meas["q"]
        tcp_b, R_hand = self.fk(q)
        touch_hat = P.grasp_detect(closure, meas["finger_frac"], meas["finger_load"], pc)
        held_hat = touch_hat.all(-1)
        no_tab = {"ok": torch.zeros(n, dtype=torch.bool, device=self.dev), "pose": torch.zeros(n, 3, device=self.dev),
                  "sides": torch.zeros(n, device=self.dev)}
        tr = self.tracker
        tr.step(meas["d_odom"], bot, no_tab, held_hat, tcp_b, R_hand, lift, dt=dt)
        odo = tr.odom
        self.smap.integrate(Pts, valid, odo, arm_points(self.fk, q))
        h_use = torch.where(self.has_h, self.h_est, torch.full_like(self.h_est, self.nominal_h))
        nrm_o, ntab, edge = self.smap.table_normal(tr.p[:, :2], h_use, self.offs_n, Mc["table_band"])
        refresh = ~held_hat
        self.nrm_s = torch.where(refresh[:, None], nrm_o, self.nrm_s)
        self.edge_s = torch.where(refresh, edge, self.edge_s)
        self.ntab_s = torch.where(refresh, ntab.float(), self.ntab_s)
        _, _, pre, _ = dock_from(self.kin, tr.p[:, :2], self.nrm_s, h_use + g["h0"] / 2, E["predock"])
        self.pre_s = torch.where(refresh[:, None], pre, self.pre_s)
        idx = due.nonzero().squeeze(-1)
        if len(idx):
            self.smap.plan(idx, self.pre_s[idx])
        cr, cost = self.smap.carrot(odo[:, :2], E["lookahead"])
        self.route_s = torch.cat([rot2(cr - odo[:, :2], odo[:, 2]), (cost / 5.0).clamp(max=2.0)[:, None]], -1)
        obj_b, up_b, goal_b = tr.bottle_b(), tr.up_b(), tr.goal_b()
        d_hat = self.kin.reach_distance(obj_b, self.kin.ring_for(h_use)) * (~held_hat).float()
        nrm_b = rot2(self.nrm_s, odo[:, 2])
        edge_b = obj_b[:, :2] + self.edge_s[:, None] * nrm_b
        est = torch.cat([q, meas["dq"] * 0.2, meas["finger_frac"], closure[:, None], arm_goal - q,
                         meas["v"][:, None] / max_v, meas["w"][:, None] / max_w, cmd[:, :1] / max_v, cmd[:, 1:2] / max_w,
                         obj_b, up_b, tcp_b, obj_b - tcp_b, edge_b, nrm_b, touch_hat.float(), d_hat[:, None],
                         prev_action], -1)
        has_tab = self.ntab_s >= 20
        aux = torch.stack([(tr.age / 5.0).clamp(max=1.0), tr.has.float(), has_tab.float(), tr.meas_ok.float()], -1)
        crop = self.smap.crop(odo, int(Mc["crop"]), float(Mc["crop_res"]))
        return {"est_obs": est, "est_goal": goal_b, "aux": aux, "d_hat": d_hat, "held_hat": held_hat,
                "touch_hat": touch_hat, "img": P.pool_policy_image(depth, mask), "route": self.route_s.clone(),
                "map": crop, "bottle_meas": bot, "tcp_b": tcp_b, "h_meas": h_meas, "h_ok": h_ok}
