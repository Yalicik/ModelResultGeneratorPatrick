"""Camera-first privileged expert for the camera-forward phase (configs/camfwd.yaml): demonstrations and reference.

Differences from cmrl.expert.Expert (phase 1, kept unchanged):
  * the base drives camera-first (Kobuki v < 0, the ZED looks where the robot goes); it turns in place when the
    route continues behind the camera, and drives bumper-first only for the slow radial corrections at the dock,
    which the environment caps at drive.v_back_max;
  * the route to the pre-dock point avoids the obstacles: a navigation function (cost-to-go on a 5 cm grid,
    8-connected, cells within r_low (low boxes, table) or r_tall (tall obstacles: the arm stowed at the side reaches
    0.45 m) + margin of an obstacle cost 50x) is computed once per episode from the privileged obstacle poses, and
    the base steers at a carrot `lookahead` metres down the cost-to-go;
  * the final leg pre-dock -> dock is the phase-1 corridor controller, which already moves camera-first.
The arm part (zones, pre-shape, descend, close, lift, retry) is the phase-1 expert's, copied unchanged.
Reactive: actions depend on the current state and the per-episode navigation function only.
"""
from __future__ import annotations

import math

import torch

from .camfwd import dock_pose
from .env import PickHoldEnv, to_base, wrap
from .expert import MODES

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class NavField:
    """Per-episode navigation function to the pre-dock point (cost-to-go on a grid, 8-connected; cells within r_low
    (low boxes, table) or r_tall (tall obstacles) + margin of an obstacle cost 50x), and the carrot `lookahead` metres
    down it. Used by the expert and, with teacher_obs.route, as a privileged teacher observation."""

    def __init__(self, env):
        E = env.cf["expert"]
        self.env, self.E = env, E
        dev = env.dev
        self.predock = E["predock"]
        self.h = E["grid"]
        self.G = int(round(2 * E["extent"] / self.h))
        c = (torch.arange(self.G, device=dev) + 0.5) * self.h - E["extent"]
        self.cx, self.cy = torch.meshgrid(c, c, indexing="ij")          # cell centres, [i, j] = (x_i, y_j)
        self.D = torch.zeros(env.n, self.G, self.G, device=dev)

    # ------------------------------------------------------------------ navigation function
    def cost_grid(self, idx):
        env, E = self.env, self.E
        k = len(idx)
        cx, cy = self.cx[None], self.cy[None]
        half = env.half                                                                 # (2,) from the scene
        pt = torch.stack([cx, cy], -1)
        dsq = torch.linalg.norm(torch.clamp(pt.abs() - half, min=0.0), dim=-1)          # to the table rectangle
        occ = (dsq <= E["r_low"] + E["margin"]).expand(k, -1, -1).clone()
        if env.has_obst:
            S = env.obs_set
            for i in range(S.K):
                on = env.obst_on[idx, i]
                if not on.any():
                    continue
                p = env.obst_pose[idx, i]
                c, s = torch.cos(p[:, 2])[:, None, None], torch.sin(p[:, 2])[:, None, None]
                dx, dy = cx - p[:, 0, None, None], cy - p[:, 1, None, None]
                lx, ly = c * dx + s * dy, -s * dx + c * dy
                if float(S.round[i]) > 0:
                    dist = torch.hypot(lx, ly) - S.hx[i]
                else:
                    q = torch.stack([lx.abs() - S.hx[i], ly.abs() - S.hy[i]], -1)
                    dist = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.max(-1).values, max=0.0)
                r = (E["r_tall"] if float(S.tall[i]) > 0 else E["r_low"]) + E["margin"]
                occ |= on[:, None, None] & (dist <= r)
        return torch.where(occ, torch.full(occ.shape, 50.0, device=env.dev), torch.ones(occ.shape, device=env.dev))

    @torch.no_grad()
    def plan(self, mask=None):
        """Cost-to-go to the pre-dock point for the masked worlds (all if None)."""
        env = self.env
        mask = torch.ones(env.n, dtype=torch.bool, device=env.dev) if mask is None else mask
        idx = mask.nonzero().squeeze(-1)
        if len(idx) == 0:
            return
        _, _, pre, _ = dock_pose(env, env.obj_start[idx, :2], self.predock)
        C = self.cost_grid(idx)
        k, G, h = len(idx), self.G, self.h
        gi = ((pre + self.E["extent"]) / h).long().clamp(0, G - 1)
        D = torch.full((k, G, G), float("inf"), device=env.dev)
        ar = torch.arange(k, device=env.dev)
        D[ar, gi[:, 0], gi[:, 1]] = 0.0
        C[ar, gi[:, 0], gi[:, 1]] = 1.0
        big = float("inf")
        for it in range(4 * G):
            Dp = torch.nn.functional.pad(D, (1, 1, 1, 1), value=big)
            Cp = torch.nn.functional.pad(C, (1, 1, 1, 1), value=50.0)
            best = D
            for di, dj in NB:
                w = h * (math.sqrt(2.0) if di and dj else 1.0)
                nb = Dp[:, 1 + di:1 + di + G, 1 + dj:1 + dj + G]
                cn = Cp[:, 1 + di:1 + di + G, 1 + dj:1 + dj + G]
                best = torch.minimum(best, nb + w * 0.5 * (C + cn))
            if it % 16 == 15 and torch.equal(best, D):
                break
            D = best
        self.D[idx] = D

    def carrot(self, p):
        """Point `lookahead` down the cost-to-go from each robot position (greedy 8-neighbour descent)."""
        env, G, h = self.env, self.G, self.h
        n = env.n
        ij = ((p + self.E["extent"]) / h).long().clamp(0, G - 1)
        flat = self.D.reshape(n, -1)
        nb = torch.tensor(NB, device=env.dev)
        ar = torch.arange(n, device=env.dev)
        for _ in range(max(1, int(round(self.E["lookahead"] / h)))):
            cand = (ij[:, None, :] + nb[None]).clamp(0, G - 1)                           # (n, 8, 2)
            val = flat.gather(1, cand[..., 0] * G + cand[..., 1])
            cur = flat[ar, ij[:, 0] * G + ij[:, 1]]
            j = val.argmin(-1)
            better = val[ar, j] < cur
            ij = torch.where(better[:, None], cand[ar, j], ij)
        return (ij.float() + 0.5) * h - self.E["extent"]



class CamFwdExpert:
    def __init__(self, env: PickHoldEnv, d_near: float = 0.006, d_far: float = 0.35, noise: float = 0.0, seed: int = 0,
                 **_):
        assert env.cf is not None, "CamFwdExpert needs an environment built with camfwd"
        self.env, self.d_near, self.d_far, self.noise = env, d_near, d_far, noise
        self.g = torch.Generator(device=env.dev).manual_seed(seed + 7)
        E = env.cf["expert"]
        self.E = E
        dev = env.dev
        kin = env.kin
        self.z_grasp = env.top + env.oh / 2
        self.z_pre = max(env.top + 0.22, env.top + env.oh + 0.06)
        self.z_lift = self.z_grasp + 0.07
        self.r_ring = 0.5 * (kin.r_lo + kin.r_hi)
        self.predock = E["predock"]
        self.nav = NavField(env)
        self.mode = torch.zeros(env.n, dtype=torch.long, device=dev)

    def plan(self, mask=None):
        """Navigation function for the masked worlds (also done automatically at each episode's first step)."""
        self.nav.plan(mask)

    # ------------------------------------------------------------------ act
    def act(self) -> torch.Tensor:
        env = self.env
        n, dev = env.n, env.dev
        first = env.t == 0
        if first.any():
            self.nav.plan(first)
        base = env.base_pose()
        x, y, yaw = base.unbind(-1)
        p = base[:, :2]
        obj = env.obj_pos()
        obj_b = to_base(obj, base)
        d = env.reach_dist(base, obj)
        dock, psi, pre, h = dock_pose(env, env.obj_start[:, :2], self.predock)
        # ---------------- base: route camera-first to the pre-dock | turn | corridor to the dock (camera-first)
        rel = p - dock
        u = (rel * h).sum(-1)
        v_lat = rel[:, 0] * -h[:, 1] + rel[:, 1] * h[:, 0]
        e_yaw = wrap(psi - yaw)
        in_corr = (v_lat.abs() < 0.08) & (u > -0.05) & (u < self.predock + 0.08)
        at_pre = torch.linalg.norm(p - pre, dim=-1) < 0.08
        corridor = in_corr & (e_yaw.abs() < 0.3)
        turn = ~corridor & (at_pre | in_corr)
        goto = ~corridor & ~turn
        wp = self.nav.carrot(p)
        near_goal = torch.linalg.norm(p - pre, dim=-1) < self.E["lookahead"]
        wp = torch.where(near_goal[:, None], pre, wp)
        dx, dy = wp[:, 0] - x, wp[:, 1] - y
        cam_yaw = yaw + math.pi                                  # the ZED looks along base -x
        alpha = wrap(torch.atan2(dy, dx) - cam_yaw)
        dist = torch.linalg.norm(p - pre, dim=-1)
        v_cam = torch.where(alpha.abs() > 0.5, torch.zeros_like(dist),
                            torch.clamp(1.2 * dist + 0.03, max=env.max_v) * torch.cos(alpha))
        v_g = -v_cam                                             # camera-first = Kobuki reverse
        w_g = 2.5 * alpha
        w_t = 2.5 * e_yaw
        r_obj = torch.linalg.norm(obj_b[:, :2] - env.kin.axis, dim=-1)
        r_err = r_obj - self.r_ring                              # > 0: bottle beyond the ring -> move toward it (v < 0)
        v_r = torch.clamp(-1.0 * r_err, -0.12, env.v_back)
        v_r = torch.where(r_err.abs() > 0.002, v_r + torch.sign(v_r) * 0.008, torch.zeros_like(v_r))
        v_r = torch.clamp(v_r, -0.12, env.v_back)
        back = torch.where(v_r <= 0, 1.0, -1.0)
        w_r = 2.5 * (e_yaw + torch.clamp(3.0 * v_lat * back, -0.25, 0.25) * (u > 0.02))
        v = torch.where(goto, v_g, torch.where(turn, torch.zeros_like(v_g), v_r))
        w = torch.where(goto, w_g, torch.where(turn, w_t, w_r))
        v = torch.clamp(v, -env.max_v, env.v_back)
        w = torch.clamp(w, -env.max_w, env.max_w)
        # ---------------- arm (phase-1 expert, unchanged)
        kin = env.kin
        q = torch.stack([env.d.qpos[:, i] for i in env.arm_q], -1)
        fq = torch.stack([env.d.qpos[:, i] for i in env.fin_q], -1)
        fclosed = ((fq - env.q_open) / (env.q_closed - env.q_open)).min(-1).values > 0.93
        touch2 = env.touches().all(-1)
        c = env.closure
        yaw_ik, p_ik, _ = kin.ik(torch.cat([obj_b[:, :2], torch.full_like(obj_b[:, :1], self.z_grasp)], -1),
                                 z_pref=torch.full_like(obj_b[:, 0], self.z_grasp))
        yaw_ik = torch.clamp(yaw_ik, float(env.ctrl_lo[0]), float(env.ctrl_hi[0]))
        p_pre = kin.pitch_for_z(torch.full_like(p_ik, self.z_pre), p_ik)
        p_lift = kin.pitch_for_z(torch.full_like(p_ik, self.z_lift), p_ik)
        goal = env.arm_goal[:, :3]
        near = d <= self.d_near
        gray = ~near & (d < self.d_far)
        zero = torch.zeros_like(yaw_ik)
        t_pre = torch.stack([yaw_ik, p_pre, zero], -1)
        t_grasp = torch.stack([yaw_ik, p_ik, zero], -1)
        yaw_ok = (q[:, 0] - yaw_ik).abs() < math.radians(1.5)
        at_grasp = (q - t_grasp).abs().max(-1).values < math.radians(1.5)
        closing = c > 0.5
        retry = closing & fclosed & ~touch2
        holding = closing & touch2
        m_pregrasp = near & ~closing & ~yaw_ok
        m_descend = near & ~closing & yaw_ok & ~at_grasp
        m_close = near & ((~closing & at_grasp) | (closing & ~touch2 & ~fclosed))
        m_lift = near & holding
        m_retry = near & retry
        tq = goal.clone()
        tq = torch.where((gray | m_pregrasp | m_retry)[:, None], t_pre, tq)
        tq = torch.where(m_descend[:, None], t_grasp, tq)
        tq = torch.where(m_lift[:, None], torch.stack([goal[:, 0], p_lift, goal[:, 2]], -1), tq)
        c_t = torch.where(m_close | m_lift, torch.ones_like(c),
                          torch.where(m_retry | m_pregrasp | m_descend | gray, torch.zeros_like(c), c))
        # ---------------- zone discipline (hard gates) and normalisation (asymmetric v scaling, cmrl.env)
        base_on = ~near
        arm_on = near | gray
        v = torch.where(base_on, v, torch.zeros_like(v))
        w = torch.where(base_on, w, torch.zeros_like(w))
        a = torch.zeros(n, 6, device=dev)
        a[:, 0] = torch.where(v > 0, v / env.v_back, v / env.max_v)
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
        for k, msk in ((0, goto & ~near), (1, turn & ~near), (2, corridor & ~near), (4, gray & ~corridor & ~turn & ~goto),
                       (5, m_pregrasp), (6, m_descend), (7, m_close), (8, m_lift), (9, m_retry)):
            mode = torch.where(msk, torch.full_like(mode, k), mode)
        self.mode = mode
        return torch.clamp(a, -1, 1)


def make_expert(env, **kw):
    """The expert that fits the environment: generalisation phase (cmrl.genenv), camera-first for camfwd environments,
    else the phase-1 expert."""
    if getattr(env, "gen", None) is not None:
        from .expert_gen import GenExpert
        return GenExpert(env, **kw)
    if getattr(env, "cf", None):
        return CamFwdExpert(env, **kw)
    from .expert import Expert
    return Expert(env, **kw)


__all__ = ["CamFwdExpert", "make_expert", "MODES"]
