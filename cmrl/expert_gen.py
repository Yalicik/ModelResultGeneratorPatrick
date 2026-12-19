"""Camera-first expert for the generalisation phase (cmrl.genenv): demonstrations and reference.

As cmrl.expert_fwd.CamFwdExpert (camera-first driving, turn in place when the route continues behind the camera,
the phase-1 corridor controller for the pre-dock -> dock leg and the phase-1 arm sequence), with:
  * the route carrot from the environment's teacher planner (cmrl.genmap on the teacher map: the obstacles seen
    so far by the ZED, or the true geometry with route_map="truth");
  * the dock from the local table normal at the bottle (any table shape, cmrl.gen.table_normal);
  * per-world table height: grasp, pre-grasp and lift heights and the reach ring.
"""
from __future__ import annotations

import math

import torch

from .env import to_base, wrap


class GenExpert:
    def __init__(self, env, d_near: float = 0.006, d_far: float = 0.35, noise: float = 0.0, seed: int = 0, **_):
        assert getattr(env, "gen", None) is not None, "GenExpert needs a cmrl.genenv.GenEnv"
        self.env, self.d_near, self.d_far, self.noise = env, d_near, d_far, noise
        self.g = torch.Generator(device=env.dev).manual_seed(seed + 7)
        self.E = env.gen["expert"]
        self.predock = self.E["predock"]
        self.mode = torch.zeros(env.n, dtype=torch.long, device=env.dev)

    def plan(self, mask=None):
        """Routes are planned by the environment (every sense step); kept for the trainer's interface."""

    def act(self) -> torch.Tensor:
        env = self.env
        n, dev = env.n, env.dev
        base = env.base_pose()
        x, y, yaw = base.unbind(-1)
        p = base[:, :2]
        obj = env.obj_pos()
        obj_b = to_base(obj, base)
        d = env.reach_dist(base, obj)
        dock, psi, pre, h = env.dock_w, env.psi_w, env.pre_w, env.h_w
        top = env.top
        z_grasp = top + env.oh / 2
        z_pre = torch.maximum(top + 0.22, top + env.oh + 0.06)
        z_lift = z_grasp + 0.07
        r_lo, r_hi = env.ring[0], env.ring[1]
        r_ring = 0.5 * (r_lo + r_hi)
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
        wp = env.carrot_world()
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
        r_err = r_obj - r_ring
        v_r = torch.clamp(-1.0 * r_err, -0.12, env.v_back)
        v_r = torch.where(r_err.abs() > 0.002, v_r + torch.sign(v_r) * 0.008, torch.zeros_like(v_r))
        v_r = torch.clamp(v_r, -0.12, env.v_back)
        back = torch.where(v_r <= 0, 1.0, -1.0)
        w_r = 2.5 * (e_yaw + torch.clamp(3.0 * v_lat * back, -0.25, 0.25) * (u > 0.02))
        v = torch.where(goto, v_g, torch.where(turn, torch.zeros_like(v_g), v_r))
        w = torch.where(goto, w_g, torch.where(turn, w_t, w_r))
        v = torch.clamp(v, -env.max_v, env.v_back)
        w = torch.clamp(w, -env.max_w, env.max_w)
        # ---------------- arm (phase-1 expert sequence, per-world heights)
        kin = env.kin
        q = torch.stack([env.d.qpos[:, i] for i in env.arm_q], -1)
        fq = torch.stack([env.d.qpos[:, i] for i in env.fin_q], -1)
        fclosed = ((fq - env.q_open) / (env.q_closed - env.q_open)).min(-1).values > 0.93
        touch2 = env.touches().all(-1)
        c = env.closure
        yaw_ik, p_ik, _ = kin.ik(torch.cat([obj_b[:, :2], z_grasp[:, None]], -1), z_pref=z_grasp)
        yaw_ik = torch.clamp(yaw_ik, float(env.ctrl_lo[0]), float(env.ctrl_hi[0]))
        p_pre = kin.pitch_for_z(z_pre, p_ik)
        p_lift = kin.pitch_for_z(z_lift, p_ik)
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
