"""Distance-gated two-model policy (the method) and the baselines, all with one interface.

Gate input d = reach distance (cmrl.kin.TorchKin.reach_distance, observation "reach_dist"): distance from the
bottle to the arm's reachable ring, computable on the robot. Zones:
    far   d >= d_far             only the base model acts (arm targets held)
    gray  d_near < d < d_far     both models act
    near  d <= d_near            only the arm model acts (base stopped)
Gates are smoothstep ramps that are exactly 0 / 1 outside their bands, so the zones are strict:
    m_base(d) = 1[d > d_near] (b0 + (1 - b0) S((d - d_near) / w_base))   0 for d <= d_near, >= b0 in the gray zone
                The floor b0 (base_floor) avoids a Zeno approach: with b0 = 0 the base speed would vanish
                quadratically at the boundary and the near zone would never be reached.
    m_arm(d)  = S((d_far - d) / w_arm)          0 for d >= d_far,  1 for d <= d_far - w_arm
    S(x) = 3x^2 - 2x^3 on [0, 1], clamped.
Action (6, cmrl.env ACTION_NAMES): a = [m_base * B(x) ; m_arm * A(x)], B: base model (v, w), A: arm model
(3 joint increments + closure increment). A zero output holds the actuator, so a closed gate stops that part.

Variants (`arch`):
    two_gated     B + A with smooth gates and a gray zone (the method)
    two_hard      B + A, hard switch at d_near, no gray zone (navigate, then manipulate)
    two_hardgray  B + A, step gates at d_near and d_far (gray zone without smooth ramps)
    two_learned   B + A, smooth gates with learnable d_near, d_far, widths (trained through the actor loss)
    two           B + A, no gates (factored policy, both always on)
    mono          one network for all 6 actions, no gates (standard whole-body RL)
    mono_gated    one network, smooth gates (isolates "two models" from "gating")
Exploration noise is added to the model outputs before the gates, so gated policies keep their zones while
exploring.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .env import ARM_DIMS, BASE_DIMS, OBS_NAMES

REACH_IDX = OBS_NAMES.index("reach_dist")
ARCHS = ("two_gated", "two_hard", "two_hardgray", "two_learned", "two", "mono", "mono_gated")


def mlp(sizes, out_act=None, ln=True):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            if ln:
                layers.append(nn.LayerNorm(sizes[i + 1]))
            layers.append(nn.ReLU())
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


def smoothstep(x):
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class Gate(nn.Module):
    def __init__(self, mode: str, d_near=0.006, d_far=0.35, w_base=0.03, w_arm=0.10, base_floor=0.25):
        super().__init__()
        self.mode = mode
        self.b0 = base_floor
        if mode == "learned":
            inv = lambda v: math.log(math.expm1(v))   # softplus^-1
            self.p_near = nn.Parameter(torch.tensor(inv(d_near)))
            self.p_gray = nn.Parameter(torch.tensor(inv(d_far - d_near)))
            self.p_wb = nn.Parameter(torch.tensor(inv(w_base)))
            self.p_wa = nn.Parameter(torch.tensor(inv(w_arm)))
        else:
            self.register_buffer("c", torch.tensor([d_near, d_far, w_base, w_arm]))

    def params(self):
        if self.mode == "learned":
            sp = nn.functional.softplus
            dn = sp(self.p_near)
            return dn, dn + sp(self.p_gray), sp(self.p_wb) + 1e-3, sp(self.p_wa) + 1e-3
        return self.c.unbind(0)

    def forward(self, d):
        """d (N,) -> m_base (N,1), m_arm (N,1)."""
        dn, df, wb, wa = self.params()
        d = d.unsqueeze(-1)
        if self.mode == "none":
            one = torch.ones_like(d)
            return one, one
        if self.mode == "hard":          # sequential: base until near, then arm only
            near = (d <= dn).float()
            return 1 - near, near
        if self.mode == "hardgray":
            return (d > dn).float(), (d < df).float()
        mb = (d > dn).float() * (self.b0 + (1 - self.b0) * smoothstep((d - dn) / wb))
        return mb, smoothstep((df - d) / wa)

    def describe(self) -> dict:
        dn, df, wb, wa = (float(v) for v in self.params())
        return {"mode": self.mode, "d_near": dn, "d_far": df, "w_base": wb, "w_arm": wa, "base_floor": self.b0}


class Actor(nn.Module):
    def __init__(self, in_dim: int, arch: str, hidden=(256, 256, 256), mono_hidden=None, gate_kw=None):
        super().__init__()
        assert arch in ARCHS, arch
        self.arch = arch
        gate_mode = {"two_gated": "smooth", "two_hard": "hard", "two_hardgray": "hardgray", "two_learned": "learned",
                     "two": "none", "mono": "none", "mono_gated": "smooth"}[arch]
        self.gate = Gate(gate_mode, **(gate_kw or {}))
        self.two = arch.startswith("two")
        if self.two:
            self.base_net = mlp([in_dim, *hidden, len(BASE_DIMS)], nn.Tanh())
            self.arm_net = mlp([in_dim, *hidden, len(ARM_DIMS)], nn.Tanh())
        else:
            self.net = mlp([in_dim, *(mono_hidden or hidden), 6], nn.Tanh())

    def raw(self, x):
        """Ungated model outputs (N, 6) in [-1, 1]."""
        if self.two:
            return torch.cat([self.base_net(x), self.arm_net(x)], -1)
        return self.net(x)

    def apply_gate(self, u, d):
        mb, ma = self.gate(d)
        return torch.cat([u[:, :2] * mb, u[:, 2:] * ma], -1)

    def forward(self, x, d):
        return self.apply_gate(self.raw(x), d)

    def explore(self, x, d, sigma: float, eps: float, gen=None):
        u = self.raw(x)
        u = u + sigma * torch.randn(u.shape, device=u.device, generator=gen)
        if eps > 0:
            r = torch.rand(u.shape[0], 1, device=u.device, generator=gen) < eps
            u = torch.where(r, torch.rand(u.shape, device=u.device, generator=gen) * 2 - 1, u)
        return self.apply_gate(torch.clamp(u, -1, 1), d)


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden=(512, 512, 512)):
        super().__init__()
        self.q1 = mlp([in_dim + 6, *hidden, 1])
        self.q2 = mlp([in_dim + 6, *hidden, 1])

    def forward(self, x, a):
        xa = torch.cat([x, a], -1)
        return self.q1(xa), self.q2(xa)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def matched_mono_hidden(in_dim: int, hidden=(256, 256, 256)) -> tuple[int, ...]:
    """Width of a 3-layer mono actor with (about) the parameter count of the two-model actor."""
    target = count_params(Actor(in_dim, "two_gated", hidden))
    best = None
    for w in range(64, 1024, 4):
        c = count_params(Actor(in_dim, "mono", mono_hidden=(w,) * len(hidden)))
        if best is None or abs(c - target) < abs(best[1] - target):
            best = (w, c)
    return (best[0],) * len(hidden)
