"""The teacher as a PatrickMovementControllers policy (deploy/pmc): joint map, start pose, time scaling, virtual arm."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "pmc"))
sys.path.insert(0, str(ROOT / "tests"))

from teacher_policy import DEFAULT_LIMITS, DEFAULT_MAX_VEL, JointMap, Policy, load_map  # noqa: E402

EXPORT = ROOT / "exports" / "gen_teacher_s1"
pytestmark = pytest.mark.skipif(not (EXPORT / "actor.pt").exists(), reason="export gen_teacher_s1 first")


def plan_file(tmp_path):
    from test_teacher_real import synthetic_plan
    p = dict(synthetic_plan(), export="exports/gen_teacher_s1")
    f = tmp_path / "scene_plan.json"
    f.write_text(json.dumps(p))
    return f


def jmap(sign=(1, -1, 1), offset=(0.3, 3.0, 1.0), verified=True, arm="real"):
    m = copy.deepcopy(load_map(ROOT / "deploy" / "pmc" / "joint_map_joint2_yaw.yaml"))   # earlier layout: Joint2..4 = shoulder, elbow, wrist
    for n, s, o in zip(("Joint2", "Joint3", "Joint4"), sign, offset):
        m["joints"][n].update(sign=s, offset=o)
    m.update(verified=verified, arm=arm)
    return m


def obs(q, t, goal=None, load=(0.0, 0.0), pose=(0.0, 0.0, 0.0), vel=(0.0, 0.0), valid=None):
    return {"t": t, "arm_q": list(q), "arm_q_goal": list(goal or q), "arm_valid": valid or [True] * 6,
            "gripper_load": list(load), "base_pose": list(pose), "base_vel": list(vel), "battery_v": 16.0}


def test_joint_map_round_trip_and_fingers():
    jm = JointMap(jmap())
    q = np.array([-1.2, 1.1, 0.4])
    assert jm.arm_to_sim(jm.arm_to_hw(q)) == pytest.approx(q)
    assert jm.arm_to_hw(q)[1] == pytest.approx(3.0 - 1.1)
    assert jm.closure_to_hw(0.0) == pytest.approx([-0.93, 0.93]) and jm.closure_to_hw(1.0) == pytest.approx([-0.30, 0.30])
    assert jm.finger_frac([-0.615, 0.615]) == pytest.approx([0.5, 0.5])


def test_unverified_map_forces_virtual_arm(tmp_path, monkeypatch):
    monkeypatch.delenv("CMRL_PMC_ALLOW_UNVERIFIED", raising=False)
    p = Policy(plan_file(tmp_path), joint_map=jmap(verified=False), log=False, limits=(DEFAULT_LIMITS, DEFAULT_MAX_VEL))
    assert p.mode == "virtual"
    hold = [0.785, 0.0, 1.571, 0.16, -0.9, 0.9]
    a = p.act(obs(hold, 0.0))
    assert a["arm_q"] == hold                                # the arm holds
    assert len(a["base_vel"]) == 2 and abs(a["base_vel"][0]) <= 0.25


def test_real_arm_goes_to_start_then_pauses_while_the_shoulder_lags(tmp_path):
    m = jmap()
    p = Policy(plan_file(tmp_path), joint_map=m, log=False, limits=(DEFAULT_LIMITS, DEFAULT_MAX_VEL))
    jm = p.jm
    start_hw = p._clamped_hw(p._arm_hw(p.start_sim, 0.0))
    # stow shoulder -1.9 rad -> hw 0.3 - 1.9 = -1.6, outside +-1.48: the start is clamped
    assert start_hw[1] == pytest.approx(-1.48)
    assert p.start_sim[0] == pytest.approx(jm.arm_to_sim([-1.48, 0, 0])[0])
    far = [0.785, 0.0] + start_hw[2:4] + [-0.93, 0.93]
    a = p.act(obs(far, 0.0))
    assert p.phase == "goto_start" and a["base_vel"] == [0.0, 0.0] and a["arm_q"][1] == pytest.approx(-1.48, abs=1e-6)
    a = p.act(obs(start_hw, 0.1))                            # arrived
    assert p.phase == "run"
    t, q, paused, ran = 0.2, list(start_hw), 0, 0
    for _ in range(60):                                      # the shoulder moves at most 0.012 rad per tick
        a = p.act(obs(q, t))
        t += 0.1
        if p.paused_since is not None:
            paused += 1
            assert a["base_vel"] == [0.0, 0.0]
        else:
            ran += 1
        tgt = a["arm_q"]
        q = [tgt[0], q[1] + float(np.clip(tgt[1] - q[1], -0.012, 0.012))] + list(tgt[2:4]) + list(tgt[4:6])
    assert ran > 0
    assert all(np.isfinite(a["arm_q"])) and len(a["arm_q"]) == 6 and a["arm_q"][0] == pytest.approx(0.7854)


def test_frozen_fingers_and_wheel_limit(tmp_path):
    p = Policy(plan_file(tmp_path), joint_map=jmap(), log=False, limits=(DEFAULT_LIMITS, DEFAULT_MAX_VEL))
    v, w = p._wheel(-0.25, 1.0)
    assert max(abs(v - w * 0.115), abs(v + w * 0.115)) == pytest.approx(0.2805, abs=1e-3)
    start_hw = p._clamped_hw(p._arm_hw(p.start_sim, 0.0))
    valid = [True, True, True, True, False, False]
    p.act(obs(start_hw, 0.0, valid=valid))
    a = p.act(obs(start_hw, 0.1, valid=valid))
    m = p._meas(obs(start_hw, 0.2, valid=valid), 0.1)
    assert m["finger_q"] == pytest.approx([p.q_open] * 2) and m["finger_load"] == [0.0, 0.0]
    assert len(a["arm_q"]) == 6


def test_base_only_obs_falls_back_to_the_virtual_arm(tmp_path):
    p = Policy(plan_file(tmp_path), joint_map=jmap(), log=False, limits=(DEFAULT_LIMITS, DEFAULT_MAX_VEL))
    o = {"t": 0.0, "arm_q": None, "arm_q_goal": None, "arm_valid": None, "gripper_load": None,
         "base_pose": [0.0, 0.0, 0.0], "base_vel": [0.0, 0.0], "battery_v": 16.0}
    a = p.act(o)
    assert p.mode == "virtual" and "arm_q" not in a and len(a["base_vel"]) == 2
