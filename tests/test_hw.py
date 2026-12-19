"""Hardware-path tests: Patrick adapter, safety supervisor, randomisation flags, system identification.

    scripts/py.sh -m pytest -q tests/test_hw.py
The adapter and supervisor tests run on the CPU without the robot; the randomisation test needs CUDA (skipped
otherwise).
"""
import copy
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
sys.path.insert(0, str(ROOT.parent / "patrick_robot"))

from patrick_adapter import FINGERS, HardwareMap, run  # noqa: E402

from cmrl.supervisor import Supervisor  # noqa: E402

SPEC = json.loads((ROOT / "exports" / "fwd2_vis_gated_s1" / "policy.json").read_text())


def patrick_cfg(elbow=None):
    from patrick_robot.config import load_config
    cfg = load_config(calibration=None)
    if elbow is not None:
        cfg = copy.deepcopy(cfg)
        cfg["servos"]["elbow_pitch"]["limits_rad"] = [-elbow, elbow]
    return cfg


# ---------------------------------------------------------------------------------------------- adapter
def test_fingers_map_through_closure_fraction_both_ways():
    hm = HardwareMap(patrick_cfg(), SPEC)
    for n in FINGERS:
        assert hm.finger_to_sim(n, hm.hw_open[n]) == pytest.approx(hm.sim_open)
        assert hm.finger_to_sim(n, hm.hw_closed[n]) == pytest.approx(hm.sim_closed)
        for q in np.linspace(hm.sim_open, hm.sim_closed, 7):
            assert hm.finger_to_sim(n, hm.finger_to_hw(n, q)) == pytest.approx(q)
    # the opposite-signed hardware fingers land on the same simulated angle
    half = {n: hm.closure_to_hw(0.5)[n] for n in FINGERS}
    assert half["finger_right"] < 0 < half["finger_left"]
    assert hm.finger_to_sim("finger_right", half["finger_right"]) == pytest.approx(
        hm.finger_to_sim("finger_left", half["finger_left"]))


def test_raw_hardware_angles_would_read_open_gripper_as_closed():
    """The bug the adapter prevents: the runtime averages finger_q; raw hardware angles of an open gripper average
    to ~0 rad, which is the simulation's CLOSED angle."""
    hm = HardwareMap(patrick_cfg(), SPEC)
    raw = [hm.hw_open[n] for n in FINGERS]
    frac_raw = (np.mean(raw) - hm.sim_open) / (hm.sim_closed - hm.sim_open)
    assert frac_raw > 0.95
    mapped = [hm.finger_to_sim(n, hm.hw_open[n]) for n in FINGERS]
    assert (np.mean(mapped) - hm.sim_open) / (hm.sim_closed - hm.sim_open) == pytest.approx(0.0)


def test_closure_targets_match_patrick_robot():
    from patrick_robot.robot import Robot
    cfg = patrick_cfg()
    hm = HardwareMap(cfg, SPEC)
    r = Robot.__new__(Robot)
    r.cfg = cfg
    for c in (0.0, 0.3, 1.0):
        assert hm.closure_to_hw(c) == pytest.approx(Robot.closure_targets(r, c))


def test_start_pose_blocked_by_elbow_limit_until_raised():
    hm = HardwareMap(patrick_cfg(), SPEC)
    probs = hm.check_start_pose()
    assert len(probs) == 1 and probs[0].startswith("elbow_pitch")
    assert any(f.level == "BLOCK" for f in hm.audit())
    assert HardwareMap(patrick_cfg(elbow=1.5708), SPEC).check_start_pose() == []


def test_wheel_limit_matches_simulation_and_load_units():
    hm = HardwareMap(patrick_cfg(), SPEC)
    v, w = hm.wheel_limited(-0.25, 1.0)
    wl, wr = v - w * hm.wheel_sep / 2, v + w * hm.wheel_sep / 2
    assert max(abs(wl), abs(wr)) == pytest.approx(hm.max_wheel)
    assert v / w == pytest.approx(-0.25)                 # same arc, slower
    assert hm.wheel_limited(-0.1, 0.0) == (-0.1, 0.0)
    assert hm.load_to_sim(-0.3) == pytest.approx(0.3 * 1.8)
    hm2 = HardwareMap(patrick_cfg(), SPEC, {"match_sim_wheel_limit": False})
    assert hm2.wheel_limited(-0.25, 1.0) == (-0.25, 1.0)


def test_meas_and_command_conventions():
    hm = HardwareMap(patrick_cfg(), SPEC, {"joint_sign": {"elbow_pitch": -1.0}, "joint_zero": {"wrist_roll": 0.1}})
    q_hw = {"shoulder_yaw": 0.5, "elbow_pitch": 0.4, "wrist_roll": 0.3, "finger_right": -0.9, "finger_left": 0.9}
    m = hm.meas(SimpleNamespace(q=q_hw, dq={"elbow_pitch": 0.2}, load={"finger_right": -0.1, "finger_left": 0.1}),
                SimpleNamespace(x=1.0, y=2.0, yaw=0.3, v=-0.1, w=0.2),
                {"depth": np.zeros((2, 2)), "bottle_mask": np.zeros((2, 2), bool), "calib": {}})
    assert m["q"] == pytest.approx([0.5, -0.4, 0.2])
    assert m["dq"][1] == pytest.approx(-0.2)
    assert m["finger_q"] == pytest.approx([hm.sim_open, hm.sim_open])
    tgt, (v, w) = hm.command({"shoulder_yaw": 0.5, "elbow_pitch": -0.4, "wrist_roll": 0.2, "finger_right": 0.0,
                              "finger_left": 0.0, "base_v": -0.1, "base_w": 0.0})
    assert tgt["elbow_pitch"] == pytest.approx(0.4) and tgt["wrist_roll"] == pytest.approx(0.3)
    assert tgt["finger_right"] == pytest.approx(hm.hw_closed["finger_right"])
    assert tgt["finger_left"] == pytest.approx(hm.hw_closed["finger_left"])


def test_run_loop_on_mock_robot():
    """patrick_robot mocks (bridge line protocol, Kobuki packets) + a stub runtime: commands reach the hardware in
    hardware conventions, the shield clamps the elbow, a stale camera frame stops the base."""
    from patrick_robot.robot import Robot
    cfg = patrick_cfg()
    cfg["logging"] = {"dir": "logs"}
    hm = HardwareMap(cfg, SPEC)

    class StubRuntime:
        spec = SPEC

        def reset(self, meas):
            self.n = 0

        def step(self, meas):
            self.n += 1
            return {"shoulder_yaw": -1.0, "elbow_pitch": 1.53, "wrist_roll": 0.0, "finger_right": -0.2,
                    "finger_left": -0.2, "base_v": -0.05, "base_w": 0.0}

    class Cam:
        def __init__(self):
            self.k = 0

        def grab(self):
            self.k += 1
            t = time.monotonic() - (1.0 if self.k > 6 else 0.0)       # frames go stale after ~0.5 s
            return {"depth": np.full((90, 160), np.nan, np.float32), "bottle_mask": np.zeros((90, 160), bool),
                    "calib": {"fx": 100, "fy": 100, "cx": 80, "cy": 45}, "t": t}

    with pytest.raises(RuntimeError):
        with Robot.connect(mock=True, log_name=None, cfg=cfg) as r:
            run(r, StubRuntime(), hm, Cam(), seconds=0.2, log=lambda s: None)
    with Robot.connect(mock=True, log_name=None, cfg=cfg) as r:
        st = run(r, StubRuntime(), hm, Cam(), seconds=1.2, allow_clamped_start=True, log=lambda s: None)
        tgt = dict(r.arm.target)
    assert st.policy_steps >= 4 and st.stale_frames >= 3
    assert tgt["elbow_pitch"] <= 1.40 + 1e-9                         # clamped by the shield
    frac = (-0.2 - hm.sim_open) / (hm.sim_closed - hm.sim_open)
    assert tgt["finger_right"] == pytest.approx(hm.hw_open["finger_right"] + frac * (hm.hw_closed["finger_right"] - hm.hw_open["finger_right"]), abs=0.03)
    assert tgt["finger_left"] > 0 > tgt["finger_right"]


# ---------------------------------------------------------------------------------------------- supervisor
LIM = {"max_v": 0.25, "v_back": 0.05, "max_w": 1.0, "accel_v": 0.5, "accel_w": 2.0}


def ctx(n=1, d=1.0, age=0.0, held=False, v=0.0, w=0.0, arm=None, closure=0.0, odom=None, bottle=(-0.5, 0.0, 0.7)):
    arm = arm if arm is not None else torch.tensor([[[0.0, 0.0, 0.6]]]).expand(n, 1, 3)
    return {"d_hat": torch.full((n,), d), "held": torch.full((n,), held), "track_age": torch.full((n,), age),
            "has": torch.ones(n, dtype=torch.bool), "v_meas": torch.full((n,), v), "w_meas": torch.full((n,), w),
            "q": torch.zeros(n, 3), "odom": torch.zeros(n, 3) if odom is None else torch.tensor([odom]).float(),
            "bottle_b": torch.tensor([bottle]).float().expand(n, 3), "arm_pts": arm, "closure": torch.full((n,), closure),
            "cam_axis_b": torch.tensor([[-1.0, 0.0]]).expand(n, 2), "limits": LIM}


def wall(x, ys=(-0.3, 0.3), zs=(0.05, 0.4)):
    yy, zz = torch.meshgrid(torch.linspace(*ys, 13), torch.linspace(*zs, 8), indexing="ij")
    P = torch.stack([torch.full_like(yy, x), yy, zz], -1).reshape(1, -1, 3)
    return P, torch.ones(P.shape[:2], dtype=torch.bool)


def test_supervisor_passes_free_motion_and_far_zone_stale_track():
    s = Supervisor(1, {"fresh_gate": True})
    c = ctx(age=20.0)
    s.add_frame(torch.zeros(1, 1, 3), torch.zeros(1, 1, dtype=torch.bool), c["odom"], c["arm_pts"])
    a = torch.tensor([[-1.0, 0.3, 0.0, 0.0, 0.0, 0.0]])
    out, info = s.filter(a, c)
    assert torch.equal(out, a) and not info["aborted"].any()


def test_supervisor_slows_and_stops_before_obstacle_ahead():
    s = Supervisor(1)
    c = ctx()
    s.add_frame(*wall(-0.45), c["odom"], c["arm_pts"])
    out, info = s.filter(torch.tensor([[-1.0, 0.0, 0, 0, 0, 0]]), c)
    assert 0 < float(info["scale"][0]) < 1                          # 0.24 m of travel would hit; slowed
    s2 = Supervisor(1)
    s2.add_frame(*wall(-0.27), c["odom"], c["arm_pts"])
    out, info = s2.filter(torch.tensor([[-1.0, 0.0, 0, 0, 0, 0]]), c)
    assert out[0, 0] == 0                                           # 4 cm left: stop
    out, info = s2.filter(torch.tensor([[1.0, 0.0, 0, 0, 0, 0]]), c)
    assert out[0, 0] == 1.0                                         # backing away is allowed


def test_supervisor_checks_the_arm_sweep_when_turning():
    """A tall obstacle beside the stowed arm: driving straight is fine, turning would swing the arm into it."""
    arm = torch.tensor([[[0.0, 0.35, 0.6]]])
    c = ctx(arm=arm)
    P = torch.tensor([[[-0.25, 0.25, 0.6]]])
    s = Supervisor(1)
    s.add_frame(P, torch.ones(1, 1, dtype=torch.bool), c["odom"], torch.tensor([[[5.0, 5.0, 5.0]]]))
    out, _ = s.filter(torch.tensor([[0.0, 1.0, 0, 0, 0, 0]]), c)
    assert out[0, 1] < 1.0
    out, _ = s.filter(torch.tensor([[0.0, -1.0, 0, 0, 0, 0]]), c)   # turning the other way is free
    assert out[0, 1] == -1.0


def test_supervisor_stale_track_rules_by_zone():
    """Staleness = odometry travel / rotation since the last confirming detection (age 0), not time."""
    s = Supervisor(1, {"monitor": False, "max_travel": 0.5, "fresh_gate": True})
    a = torch.tensor([[-0.5, 0.0, 0.2, 0.2, 0.2, 0.5]])
    out, _ = s.filter(a, ctx(d=0.2, age=0.0, odom=[0.0, 0.0, 0.0]))       # confirmed here
    assert torch.equal(out, a)
    out, _ = s.filter(a, ctx(d=0.2, age=5.0, odom=[-0.3, 0.0, 0.0]))      # 5 s old but only 0.3 m driven: fine
    assert torch.equal(out, a)
    # 0.6 m since the detection, bottle estimate 45 deg to the left of the camera axis (-x): re-acquire by turning
    out, info = s.filter(a, ctx(d=0.2, age=6.0, odom=[-0.6, 0.0, 0.0], bottle=(-0.5, -0.5, 0.7)))
    assert info["reacquire"].all() and out[0, 0] == 0 and torch.all(out[0, 2:] == 0) and out[0, 1] != 0
    out, info = s.filter(a, ctx(d=0.2, age=0.0, odom=[-0.6, 0.0, 0.0]))   # detection confirms: policy again
    assert torch.equal(out, a) and not info["reacquire"].any()
    far = Supervisor(1, {"monitor": False, "fresh_gate": True})
    far.filter(a, ctx(d=1.0, age=0.0, odom=[0.0, 0.0, 0.0]))
    out, _ = far.filter(a, ctx(d=1.0, age=30.0, odom=[-3.0, 0.0, 0.0]))   # far zone: runs on the estimate
    assert torch.equal(out, a)
    t = Supervisor(1, {"monitor": False, "reacq_timeout": 0.25, "fresh_gate": True})
    t.filter(a, ctx(d=0.2, age=0.0, odom=[0.0, 0.0, 0.0]))
    for k in range(4):
        out, info = t.filter(a, ctx(d=0.2, age=1.0, odom=[-0.6, 0.0, 0.0]))
    assert info["aborted"].all() and torch.all(out == 0)


def test_supervisor_grasp_guard_and_retry_abort():
    s = Supervisor(1, {"monitor": False, "max_retries": 2})
    close = torch.tensor([[0, 0, 0, 0, 0, 1.0]])
    out, _ = s.filter(close, ctx(d=0.0, v=0.1))                     # base still moving: no closing
    assert out[0, 5] == 0
    out, _ = s.filter(close, ctx(d=0.0))
    assert out[0, 5] == 1.0
    for k in range(3):                                              # closed, re-opened, closed again ...
        out, info = s.filter(close, ctx(d=0.0, closure=0.9))
        assert not info["aborted"].any()
        s.filter(close, ctx(d=0.0, closure=0.1))
    out, info = s.filter(close, ctx(d=0.0, closure=0.9))            # 3rd re-close = 3rd retry > 2
    assert info["aborted"].all() and out[0, 5] == 0
    s2 = Supervisor(1, {"monitor": False})
    for k in range(20):                                             # noisy small close / open actions: no retries
        s2.filter(torch.tensor([[0, 0, 0, 0, 0, (-1) ** k * 0.1]]), ctx(d=0.0, closure=0.5 + 0.02 * (-1) ** k))
    assert int(s2.retries[0]) == 0


# ---------------------------------------------------------------------------------------------- randomisation flags
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (mujoco_warp)")
def test_dr_flags_change_inertia_com_and_finger_friction():
    from cmrl.env import PickHoldEnv
    dr = {"object_mass": [0.5, 0.5], "object_friction": [0.4, 0.4], "object_inertia_with_mass": True,
          "object_com_z": [-0.02, -0.02], "object_friction_mode": "pair"}
    env = PickHoldEnv(4, seed=0, dr=dr)
    env.reset()
    B, N = env._dr_bound, env._dr_nom
    assert torch.allclose(B["mass"].body_mass, N["mass"] * 0.5)
    assert torch.allclose(B["mass"].body_inertia, N["inertia"] * 0.5)
    assert torch.allclose(B["mass"].body_ipos[..., 2], N["ipos"][..., 2] - 0.02)
    assert torch.allclose(B["finger_fric"].geom_friction[..., 0], torch.full_like(B["finger_fric"].geom_friction[..., 0], 0.4))
    assert torch.allclose(B["fric"].geom_friction[..., 0], torch.full_like(B["fric"].geom_friction[..., 0], 0.4))
    env2 = PickHoldEnv(4, seed=0, dr={"object_mass": [0.5, 0.5], "object_friction": [0.4, 0.4]})
    env2.reset()
    assert "finger_fric" not in env2._dr_bound and "inertia" not in env2._dr_nom      # default path unchanged


def test_runtime_supervisor_on_exported_runtime():
    """The robot-side wiring runs inside the exported camera-forward runtime (CPU, synthetic frame)."""
    sys.path.insert(0, str(ROOT / "exports" / "fwd2_vis_gated_s1"))
    from cmrl_cam_runtime import CameraPolicyRuntime
    from cmrl_supervisor import RuntimeSupervisor
    rt = CameraPolicyRuntime(ROOT / "exports" / "fwd2_vis_gated_s1")
    H, W = 90, 160
    depth = np.full((H, W), np.nan, np.float32)
    depth[40:, :] = 1.0
    mask = np.zeros((H, W), bool)
    mask[50:60, 75:85] = True
    sp = SPEC["start_pose"]
    meas = {"depth": depth, "bottle_mask": mask, "calib": {"fx": 100.0, "fy": 100.0, "cx": 80.0, "cy": 45.0},
            "q": [sp["shoulder_yaw"], sp["elbow_pitch"], sp["wrist_roll"]], "dq": [0, 0, 0],
            "finger_q": [SPEC["command"]["finger_open"]] * 2, "finger_load": [0.0, 0.0],
            "odom_pose": [0.0, 0.0, 0.0], "base_v": 0.0, "base_w": 0.0}
    rt.reset({**meas, "q_goal": meas["q"]})
    sup = RuntimeSupervisor(rt)
    rt.action_filter = sup
    for _ in range(3):
        cmd = rt.step(meas)
    assert sup.last is not None and set(sup.last) >= {"hold", "reacquire", "scale", "aborted"}
    assert np.isfinite(cmd["base_v"]) and np.isfinite(cmd["elbow_pitch"])


# ---------------------------------------------------------------------------------------------- goal relabelling
def test_her_stable_relabels_only_with_stable_grasp_goals():
    from cmrl.buffer import Buffer
    from cmrl.env import PickHoldEnv
    T, obs_dim = 12, 4
    buf = Buffer(T, 1, obs_dim, "cpu")
    goal = torch.tensor([[9.0, 9.0, 9.0]])
    for t in range(8):
        tr = {"obs": torch.zeros(1, obs_dim), "obs_next": torch.zeros(1, obs_dim), "act": torch.zeros(1, 6),
              "base": torch.zeros(1, 3), "base_next": torch.zeros(1, 3), "ag_next": torch.tensor([[float(t), 0.0, 0.0]]),
              "goal": goal, "phi": torch.zeros(1), "phi_next": torch.zeros(1),
              "ag_ok": torch.tensor([1.0 if t == 5 else 0.0]), "term": torch.zeros(1, dtype=torch.bool),
              "trunc": torch.tensor([t == 7])}
        buf.add(tr, torch.tensor([t == 7]))
    g = torch.Generator().manual_seed(0)
    kw = dict(her_p=1.0, n_step=1, gamma=0.98, shaping=0.0, tol=0.02, gen=g, reward_fn=PickHoldEnv.reward_fn)
    b = buf.sample(512, **kw, her_stable=True)
    gx = b["goal_b"][:, 0]                          # base at the origin: base frame = world
    assert set(torch.round(gx).tolist()) <= {5.0, 9.0}
    b2 = buf.sample(512, **kw)                      # default: any later achieved position
    assert len(set(torch.round(b2["goal_b"][:, 0]).tolist())) > 2
