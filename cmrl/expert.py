"""Reactive privileged expert for pick-and-hold, batched over the worlds (demonstrations + baseline 0).

Reactive = every action is a function of the current state only (robot state, bottle pose, table pose): the route
is replanned every tick and the grasp sequence is decided from observable quantities (arm targets, closure command,
finger angles, finger contacts). A memoryless student network can therefore imitate it; the first version kept a
route and phase timers fixed at reset, and BC on it reached 0/256 (docs/DESIGN.md).

It follows the same three zones as the gated policies (gate input d = reach distance, cmrl.kin), hard version:
  far   (d >= d_far)          base only: go to the pre-dock point (around the table), turn, reverse toward the dock.
  gray  (d_near < d < d_far)  base and arm: reverse / fix the radial error while the arm pre-shapes (yaw toward the
                              bottle, hand high).
  near  (d <= d_near)         arm only: pre-grasp, descend, close, lift, hold; reopen and retry if the fingers close
                              on nothing.
Dock: heading so that the bottle lies at the arm's grasp bearing with shoulder yaw 0, position so that the bottle is
on the reach ring at the grasp height (bottle centre, as TotalProject's Track A expert). The 3-DOF arm reaches a
thin ring (radius 0.452-0.455 m at grasp heights), so the radial error is fixed by the base before the near zone.
Actions are in the environment's normalised action space (cmrl.env).
"""
from __future__ import annotations

import math

import torch

from .env import PickHoldEnv, to_base, wrap

MODES = ["goto", "turn", "reverse", "arm_hold", "preshape", "pregrasp", "descend", "close", "lift", "retry"]


def seg_hits_box(p0, p1, H):
    """Batched slab test: does segment p0->p1 (..., 2) cross the open square |x|, |y| < H?"""
    d = p1 - p0
    small = d.abs() < 1e-9
    safe = torch.where(small, torch.ones_like(d), d)
    a, b = (-H - p0) / safe, (H - p0) / safe
    lo = torch.where(small, torch.where(p0.abs() < H, torch.full_like(d, -1e9), torch.full_like(d, 1e9)), torch.minimum(a, b))
    hi = torch.where(small, torch.where(p0.abs() < H, torch.full_like(d, 1e9), torch.full_like(d, -1e9)), torch.maximum(a, b))
    t0 = torch.clamp(lo.max(-1).values, min=0.0)
    t1 = torch.clamp(hi.min(-1).values, max=1.0)
    return t0 < t1


def next_waypoint(s, goal, H, corner_out=0.05):
    """First waypoint of the shortest collision-free path s -> goal around the square |x|,|y| < H (batched)."""
    dev = s.device
    C = H + corner_out
    cs = torch.tensor([[C, C], [-C, C], [-C, -C], [C, -C]], device=dev)
    paths = [[]] + [[i] for i in range(4)] + [[i, (i + k) % 4] for i in range(4) for k in (1, 3)]
    N = s.shape[0]
    best_len = torch.full((N,), float("inf"), device=dev)
    best_wp = goal.clone()
    for p in paths:
        pts = [s] + [cs[i].expand(N, 2) for i in p] + [goal]
        ok = torch.ones(N, dtype=torch.bool, device=dev)
        L = torch.zeros(N, device=dev)
        for a, b in zip(pts[:-1], pts[1:]):
            ok &= ~seg_hits_box(a, b, H)
            L = L + torch.linalg.norm(b - a, dim=-1)
        better = ok & (L < best_len)
        best_len = torch.where(better, L, best_len)
        best_wp = torch.where(better[:, None], pts[1], best_wp)
    # inside the inflated square (start close to the table): leave it along the nearest side normal
    inside = (s.abs() < H).all(-1)
    ix = s.abs().argmax(-1)
    out = s.clone()
    sign = torch.where(s.gather(1, ix[:, None]).squeeze(1) >= 0, 1.0, -1.0)
    out.scatter_(1, ix[:, None], (sign * (H + 0.08))[:, None])
    return torch.where(inside[:, None], out, best_wp)


class Expert:
    def __init__(self, env: PickHoldEnv, d_near: float = 0.006, d_far: float = 0.35, route_margin: float = 0.08,
                 predock: float = 0.45, noise: float = 0.0, seed: int = 0):
        self.env, self.d_near, self.d_far = env, d_near, d_far
        self.noise = noise
        self.g = torch.Generator(device=env.dev).manual_seed(seed + 7)
        dev = env.dev
        kin = env.kin
        self.z_grasp = env.top + env.oh / 2                  # TCP height at the pinch: bottle centre (TotalProject)
        self.z_pre = max(env.top + 0.22, env.top + env.oh + 0.06)
        self.z_lift = self.z_grasp + 0.07
        self.p_grasp = float(kin.pitch_for_z(torch.tensor([self.z_grasp], device=dev), torch.tensor([1.0], device=dev))[0])
        i = int(torch.argmin((kin.pitch - self.p_grasp).abs()))
        self.r_g, self.phi_g = float(kin.r[i]), float(kin.phi0[i])
        self.r_ring = 0.5 * (kin.r_lo + kin.r_hi)
        self.H = float(env.half[0]) + env.footprint + route_margin
        self.predock = predock
        self.mode = torch.zeros(env.n, dtype=torch.long, device=dev)

    def plan(self, mask=None):
        """Kept for API compatibility: the expert is reactive and needs no plan."""

    def dock(self, obj_xy):
        """Dock (x, y, heading) and pre-dock point for each bottle position (table at the origin)."""
        env = self.env
        half = float(env.half[0])
        dep = torch.stack([half - obj_xy[:, 0], half + obj_xy[:, 0], half - obj_xy[:, 1], half + obj_xy[:, 1]], -1)
        k = dep.argmin(-1)
        nrm = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=env.dev)[k]
        psi = torch.atan2(-nrm[:, 1], -nrm[:, 0]) - self.phi_g
        c, s = torch.cos(psi), torch.sin(psi)
        tb = env.kin.axis + self.r_g * torch.tensor([math.cos(self.phi_g), math.sin(self.phi_g)], device=env.dev)
        dock = obj_xy - torch.stack([c * tb[0] - s * tb[1], s * tb[0] + c * tb[1]], -1)
        h = torch.stack([c, s], -1)
        return dock, psi, dock + self.predock * h, h

    def act(self) -> torch.Tensor:
        env = self.env
        n, dev = env.n, env.dev
        base = env.base_pose()
        x, y, yaw = base.unbind(-1)
        p = base[:, :2]
        obj = env.obj_pos()
        obj_b = to_base(obj, base)
        d = env.reach_dist(base, obj)                           # same gate input as the policies (0 when held)
        dock, psi, pre, h = self.dock(env.obj_start[:, :2])
        # ---------------- base: goto pre-dock (around the table) | turn | reverse with radial-error speed
        rel = p - dock
        u = (rel * h).sum(-1)                                   # along the outward dock axis
        v_lat = rel[:, 0] * -h[:, 1] + rel[:, 1] * h[:, 0]
        e_yaw = wrap(psi - yaw)
        # corridor = the pre-dock disc and the strip from it to the dock; turning in place inside it always ends
        # aligned inside it, and the reverse leg corrects up to 8 cm of lateral error before the dock
        in_corr = (v_lat.abs() < 0.08) & (u > -0.05) & (u < self.predock + 0.08)
        at_pre = torch.linalg.norm(p - pre, dim=-1) < 0.08
        reverse = in_corr & (e_yaw.abs() < 0.3)
        turn = ~reverse & (at_pre | in_corr)
        goto = ~reverse & ~turn
        wp = next_waypoint(p, pre, self.H)
        dx, dy = wp[:, 0] - x, wp[:, 1] - y
        alpha = wrap(torch.atan2(dy, dx) - yaw)
        dist = torch.hypot(dx, dy)
        v_g = torch.where(alpha.abs() > 0.5, torch.zeros_like(dist), torch.clamp(1.2 * dist + 0.03, max=env.max_v) * torch.cos(alpha))
        w_g = 2.5 * alpha
        w_t = 2.5 * e_yaw
        r_obj = torch.linalg.norm(obj_b[:, :2] - env.kin.axis, dim=-1)
        r_err = r_obj - self.r_ring                              # > 0: bottle beyond the ring -> back up (v < 0)
        v_r = torch.clamp(-1.0 * r_err, -0.12, 0.12)
        v_r = torch.where(r_err.abs() > 0.002, v_r + torch.sign(v_r) * 0.008, torch.zeros_like(v_r))
        # lateral correction: aim the heading at psi + k v_lat when backing up (sign flips when driving forward)
        back = torch.where(v_r <= 0, 1.0, -1.0)
        w_r = 2.5 * (e_yaw + torch.clamp(3.0 * v_lat * back, -0.25, 0.25) * (u > 0.02))
        v = torch.where(goto, v_g, torch.where(turn, torch.zeros_like(v_g), v_r))
        w = torch.where(goto, w_g, torch.where(turn, w_t, w_r))
        v = torch.clamp(v, -env.max_v, env.max_v)
        w = torch.clamp(w, -env.max_w, env.max_w)
        # ---------------- arm (IK on the actual base pose)
        q = torch.stack([env.d.qpos[:, i] for i in env.arm_q], -1)
        fq = torch.stack([env.d.qpos[:, i] for i in env.fin_q], -1)
        fclosed = ((fq - env.q_open) / (env.q_closed - env.q_open)).min(-1).values > 0.93   # fingers shut on nothing
        touch2 = env.touches().all(-1)
        c = env.closure
        yaw_ik, p_ik, _ = env.kin.ik(torch.cat([obj_b[:, :2], torch.full_like(obj_b[:, :1], self.z_grasp)], -1),
                                     z_pref=torch.full_like(obj_b[:, 0], self.z_grasp))
        yaw_ik = torch.clamp(yaw_ik, float(env.ctrl_lo[0]), float(env.ctrl_hi[0]))
        p_pre = env.kin.pitch_for_z(torch.full_like(p_ik, self.z_pre), p_ik)
        p_lift = env.kin.pitch_for_z(torch.full_like(p_ik, self.z_lift), p_ik)
        goal = env.arm_goal[:, :3]
        near = d <= self.d_near
        gray = ~near & (d < self.d_far)
        zero = torch.zeros_like(yaw_ik)
        t_pre = torch.stack([yaw_ik, p_pre, zero], -1)
        t_grasp = torch.stack([yaw_ik, p_ik, zero], -1)
        yaw_ok = (q[:, 0] - yaw_ik).abs() < math.radians(1.5)
        at_grasp = (q - t_grasp).abs().max(-1).values < math.radians(1.5)
        closing = c > 0.5                                        # deliberate close: crosses 0.5 in 2 ticks; noise cannot
        retry = closing & fclosed & ~touch2                      # closed on nothing (missed or dropped)
        holding = closing & touch2
        # arm targets and closure target per arm mode (near zone)
        m_pregrasp = near & ~closing & ~yaw_ok
        m_descend = near & ~closing & yaw_ok & ~at_grasp
        m_close = near & ((~closing & at_grasp) | (closing & ~touch2 & ~fclosed))
        m_lift = near & holding
        m_retry = near & retry
        tq = goal.clone()
        tq = torch.where((gray | m_pregrasp | m_retry)[:, None], t_pre, tq)
        tq = torch.where(m_descend[:, None], t_grasp, tq)
        tq = torch.where(m_lift[:, None], torch.stack([goal[:, 0], p_lift, goal[:, 2]], -1), tq)
        c_t = torch.where(m_close | m_lift, torch.ones_like(c), torch.where(m_retry | m_pregrasp | m_descend | gray, torch.zeros_like(c), c))
        # ---------------- zone discipline (hard gates) and normalisation
        base_on = ~near
        arm_on = near | gray
        v = torch.where(base_on, v, torch.zeros_like(v))
        w = torch.where(base_on, w, torch.zeros_like(w))
        a = torch.zeros(n, 6, device=dev)
        a[:, 0] = v / env.max_v
        a[:, 1] = w / env.max_w
        da = torch.clamp((tq - goal) / env.arm_dmax, -1, 1)
        a[:, 2:5] = torch.where(arm_on[:, None], da, torch.zeros_like(da))
        a[:, 5] = torch.clamp((c_t - c) / 0.25, -1, 1) * arm_on
        if self.noise > 0:
            nz = self.noise * torch.randn(a.shape, generator=self.g, device=dev)
            nz[:, :2] *= base_on[:, None]
            nz[:, 2:] *= arm_on[:, None]
            a = a + nz
        mode = torch.full((n,), 3, dtype=torch.long, device=dev)
        for k, msk in ((0, goto & ~near), (1, turn & ~near), (2, reverse & ~near), (4, gray & ~reverse & ~turn & ~goto),
                       (5, m_pregrasp), (6, m_descend), (7, m_close), (8, m_lift), (9, m_retry)):
            mode = torch.where(msk, torch.full_like(mode, k), mode)
        self.mode = mode
        return torch.clamp(a, -1, 1)


def run_expert(n=256, seed=0, noise=0.0, device="cuda:0", verbose=True, **kw):
    env = PickHoldEnv(n, seed=seed, device=device, auto_reset=False)
    ex = Expert(env, noise=noise, seed=seed, **kw)
    env.reset()
    alive = torch.ones(n, dtype=torch.bool, device=env.dev)
    outcome = {k: torch.zeros(n, dtype=torch.bool, device=env.dev) for k in ("success", "chassis", "arm_strike", "fell", "tipped", "timeout")}
    mode_seen = torch.zeros(n, len(MODES), dtype=torch.bool, device=env.dev)
    t_succ = torch.full((n,), float("nan"), device=env.dev)
    for t in range(env.max_steps):
        out = env.step(ex.act())
        mode_seen[torch.arange(n, device=env.dev), ex.mode] = True
        done = (out.terminated | out.truncated | out.info["success"]) & alive
        for k in ("chassis", "arm_strike", "fell", "tipped"):
            outcome[k] |= done & out.info[k] & ~out.info["success"]
        outcome["success"] |= done & out.info["success"]
        t_succ = torch.where(done & out.info["success"], torch.full_like(t_succ, (t + 1) * env.dt), t_succ)
        outcome["timeout"] |= done & out.truncated & ~out.info["success"]
        alive &= ~done
        if not alive.any():
            break
    res = {k: int(v.sum()) for k, v in outcome.items()}
    res["n"] = n
    res["time_to_success_median_s"] = float(torch.nanmedian(t_succ))
    res["modes_seen"] = {m: int(mode_seen[:, i].sum()) for i, m in enumerate(MODES)}
    if verbose:
        print(res)
    return res, env, ex


if __name__ == "__main__":
    import sys
    run_expert(int(sys.argv[1]) if len(sys.argv) > 1 else 256, noise=float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
