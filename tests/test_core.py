"""Core unit tests (no physics stepping): scripts/py.sh -m pytest -q tests/test_core.py"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))

from cmrl.buffer import Buffer
from cmrl.env import PickHoldEnv
from cmrl.kin import ArmTable, TorchKin
from cmrl.policy import Actor, Gate
from cmrl.scene import load_task


def test_gate_zones_are_strict():
    g = Gate("smooth", d_near=0.015, d_far=0.35, w_base=0.03, w_arm=0.10, base_floor=0.25)
    d = torch.tensor([0.0, 0.015, 0.02, 0.1, 0.3, 0.35, 1.0])
    mb, ma = (x.squeeze(-1) for x in g(d))
    assert mb[0] == 0 and mb[1] == 0                 # near: base exactly off
    assert ma[-1] == 0 and ma[-2] == 0               # far: arm exactly off
    assert ma[0] == 1 and mb[-1] == 1
    assert (mb[2:5] >= 0.25).all() and (ma[2:5] > 0).all()   # gray: both act, base at least the floor
    h = Gate("hard", d_near=0.015, d_far=0.35)
    mb, ma = (x.squeeze(-1) for x in h(d))
    assert torch.all(mb + ma == 1)                   # hard switch: never both


def test_gated_actor_masks_exploration():
    a = Actor(47, "two_gated")
    x = torch.randn(64, 47)
    d = torch.full((64,), 2.0)                       # far
    act = a.explore(x, d, sigma=0.5, eps=0.5)
    assert torch.all(act[:, 2:] == 0)
    d = torch.zeros(64)                              # near
    act = a.explore(x, d, sigma=0.5, eps=0.5)
    assert torch.all(act[:, :2] == 0)


def test_learned_gate_has_gradients():
    a = Actor(47, "two_learned")
    x = torch.randn(32, 47)
    d = torch.linspace(0.0, 0.5, 32)
    a(x, d).sum().backward()
    assert a.gate.p_near.grad is not None and a.gate.p_gray.grad is not None


def test_nstep_her_returns():
    gamma, T = 0.9, 10
    buf = Buffer(T, 1, 4, "cpu")
    z = lambda *s: torch.zeros(1, *s)
    for t in range(6):
        ag = torch.tensor([[float(t + 1), 0.0, 0.0]])
        tr = {"obs": z(4), "obs_next": z(4), "act": z(6), "base": z(3), "base_next": z(3), "ag_next": ag,
              "goal": torch.tensor([[100.0, 0, 0]]), "phi": z(), "phi_next": z(),
              "term": torch.tensor([False]), "trunc": torch.tensor([t == 5])}
        buf.add(tr, tr["trunc"])
    # no HER: original goal never reached -> 3-step return = -(1 + g + g^2)
    b = buf.sample(256, her_p=0.0, n_step=3, gamma=gamma, shaping=0.0, tol=0.5, reward_fn=PickHoldEnv.reward_fn)
    full = (b["disc"] - gamma ** 3).abs() < 1e-6
    assert torch.allclose(b["ret"][full], torch.full_like(b["ret"][full], -(1 + gamma + gamma ** 2)))
    # samples near the episode end are cut at the truncation (fewer steps, larger discount)
    assert (b["disc"] > gamma ** 3 + 1e-6).any()
    # HER: relabelled goals are achieved goals of the same episode -> some returns contain a 0 reward
    b = buf.sample(512, her_p=1.0, n_step=1, gamma=gamma, shaping=0.0, tol=0.5, reward_fn=PickHoldEnv.reward_fn)
    assert (b["ret"] == 0).any() and (b["ret"] == -1).any()


def test_runtime_matches_torch_reach_and_gates():
    from cmrl_runtime import GatedPolicyRuntime
    task = load_task()
    kin = TorchKin(ArmTable.build(task), task, "cpu")
    rt = GatedPolicyRuntime.__new__(GatedPolicyRuntime)
    rt.kin = {"axis_xy": kin.axis.tolist(), "r_lo": kin.r_lo, "r_hi": kin.r_hi, "phi_lo": kin.phi_lo, "phi_hi": kin.phi_hi}
    rt.gate = {"mode": "smooth", "d_near": 0.006, "d_far": 0.35, "w_base": 0.03, "w_arm": 0.10, "base_floor": 0.25}
    g = Gate("smooth")
    pts = torch.rand(200, 3) * 3 - 1.5
    dt = kin.reach_distance(pts)
    for p, d in zip(pts, dt):
        assert abs(rt.reach_distance(p.numpy()) - float(d)) < 1e-5
        mb, ma = g(d[None])
        gb, ga = rt.gates(float(d))
        assert abs(gb - float(mb)) < 1e-5 and abs(ga - float(ma)) < 1e-5
