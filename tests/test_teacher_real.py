"""Teacher test without perception: scene file parsing, the robot-side runtime (no simulator), playback on the
patrick_robot mocks. The closed-loop equivalence with training is checked in simulation by deploy/teacher_replica.py
(mode closed vs teacher_sim)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy"))
sys.path.insert(0, str(ROOT.parent / "patrick_robot"))

from teacher_scene import base_pose, obstacle_rows, room_row, table_row  # noqa: E402

EXPORT = ROOT / "exports" / "gen_teacher_s1"
SCENE = yaml.safe_load((ROOT / "configs" / "real_scene_example.yaml").read_text())


def test_scene_rows():
    b = base_pose(SCENE)
    assert b[:2] == [0.10, -1.30]
    assert math.degrees(b[2]) == pytest.approx(95.0 - 180.0)           # camera looks along base -x
    t = table_row(SCENE)
    assert t == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.50, 0.40, 0.30])
    sc = dict(SCENE, obstacles=[{"kind": "chair", "x": 1.0, "y": 2.0, "yaw_deg": 90, "w": 0.45, "seat": 0.45,
                                 "back": 0.9}, {"kind": "bin", "x": -1.0, "y": 0.5, "r": 0.2, "h": 0.6}])
    rows, on = obstacle_rows(sc, 7)
    assert on == [True, True] + [False] * 5
    assert rows[0][:7] == pytest.approx([4.0, 1.0, 2.0, math.pi / 2, 0.45, 0.45, 0.9])
    assert rows[1][:6] == pytest.approx([2.0, -1.0, 0.5, 0.0, 0.2, 0.6])
    assert room_row(SCENE)[0] == 0.0
    assert room_row(dict(SCENE, room={"x_min": -2, "x_max": 3, "y_min": -3, "y_max": 1}))[1:] == [0.5, -1.0, 5.0, 4.0]
    with pytest.raises(ValueError):
        obstacle_rows(dict(SCENE, obstacles=[{"kind": "sofa", "x": 0, "y": 0}]), 7)


def synthetic_plan():
    """Table 0.8 x 0.6 ahead of the camera (base -x), bottle 8 cm in from the near edge, no obstacles."""
    K = 7
    rects = np.zeros((K + 4, 8))
    rects[0] = [-3.0, 0.0, 0.0, 0.3, 0.3, 0.8, 1.0, 1.0]            # a box 3 m ahead (in view)
    rects[1] = [3.0, 0.0, 0.0, 0.3, 0.3, 0.8, 1.0, 1.0]             # a box 3 m behind (never in view)
    return {"bottle_o": [-1.2, 0.0, 0.5 + 0.1225 + 0.001], "lift": 0.065, "normal_o": [1.0, 0.0], "edge_dist": 0.08,
            "pre_dock_o": [-0.4, 0.1], "dock_o": [-0.8, 0.05], "table_top": 0.5, "n_obstacle_slots": K,
            "rects_o": rects.tolist(), "truth_boxes_o": [[-1.42, 0.0, 0.0, 0.3, 0.4, 0.5]],
            "truth_discs_o": [[-1.2, 0.0, 0.0325, 0.745]]}


@pytest.mark.skipif(not (EXPORT / "actor.pt").exists(), reason="export gen_teacher_s1 first")
def test_teacher_runtime_observation_and_grasp_attach():
    import json
    sys.path.insert(0, str(EXPORT))
    from cmrl_teacher_runtime import TeacherRuntime
    rt = TeacherRuntime(EXPORT, synthetic_plan())
    spec = json.loads((EXPORT / "policy.json").read_text())
    sp = spec["start_pose"]
    q0 = [sp["shoulder_yaw"], sp["elbow_pitch"], sp["wrist_roll"]]
    m = {"q": q0, "dq": [0.0] * 3, "finger_q": [rt.q_open] * 2, "finger_load": [0.0, 0.0],
         "odom_pose": [5.0, -2.0, 1.0], "base_v": 0.0, "base_w": 0.0}
    rt.reset(m)
    cmd = rt.step(m)
    L = rt.last
    assert L["obs"].shape == (1, len(spec["obs"])) == (1, 80)
    assert L["bottle_b"] == pytest.approx([-1.2, 0.0, 0.6235], abs=1e-4)     # odometry offset does not matter
    assert L["seen"][0] and not L["seen"][1]
    assert L["route_b"][0] < 0                                               # carrot ahead of the camera
    assert cmd["zone"] == "far" and cmd["reach_distance"] > 0.35
    assert set(cmd) >= {"base_v", "base_w", "shoulder_yaw", "elbow_pitch", "wrist_roll", "finger_right", "finger_left"}
    # drive 0.3 m camera-first: the bottle comes 0.3 m closer in the base frame
    m2 = dict(m, odom_pose=[5.0 - 0.3 * math.cos(1.0), -2.0 - 0.3 * math.sin(1.0), 1.0])
    rt.step(m2)
    assert rt.last["bottle_b"][0] == pytest.approx(-0.9, abs=1e-4)
    # both fingers loaded while closing short of closed -> held: the bottle follows the hand
    rt.closure = 0.9
    held = dict(m2, finger_q=[rt.q_open + 0.6 * (rt.q_closed - rt.q_open)] * 2, finger_load=[0.5, 0.5])
    rt.step(held)
    assert rt.last["held"] and rt.last["d"] == 0.0
    b0 = np.array(rt.last["bottle_b"])
    lifted = dict(held, q=[q0[0], q0[1] - 0.2, q0[2]])
    rt.step(lifted)
    import torch
    fk = lambda q: [x[0].numpy() for x in rt.fk(torch.tensor([q], dtype=torch.float32))]
    tcp0, R0 = fk(held["q"])
    tcp1, R1 = fk(lifted["q"])
    want = tcp1 + R1 @ (R0.T @ (b0 - tcp0))                   # rigidly attached to the hand
    assert np.array(rt.last["bottle_b"]) == pytest.approx(want, abs=1e-4)


def test_play_commands_on_mock_robot():
    from patrick_adapter import play_commands
    from patrick_robot.config import load_config
    from patrick_robot.robot import Robot
    cfg = load_config(calibration=None)
    with Robot.connect(mock=True, log_name=None, cfg=cfg) as rob:
        rob.tick({}, (0.0, 0.0))
        q = rob.arm_state.q
        start = {"shoulder_yaw": q["shoulder_yaw"], "elbow_pitch": q["elbow_pitch"], "wrist_roll": q["wrist_roll"],
                 "finger_right": -0.9, "finger_left": 0.9}
        rows = []           # within the shield's joint speeds: 0.5 rad/s shoulder, 1 rad/s fingers
        for k in range(1, 6):
            r = dict(start, shoulder_yaw=start["shoulder_yaw"] + 0.05 * k, finger_right=-0.9 + 0.1 * k,
                     finger_left=0.9 - 0.1 * k)
            rows.append({**r, "kobuki_v": -0.05, "kobuki_w": 0.1})
        rob.move_to({"finger_right": -0.9, "finger_left": 0.9}, duration=0.5, settle_timeout=0.3)
        n = play_commands(rob, rows, 10.0, log=lambda s: None)
        tgt = dict(rob.arm.target)
        base = rob.base_cmd
    assert n == 5
    assert tgt["shoulder_yaw"] == pytest.approx(start["shoulder_yaw"] + 0.25, abs=1e-6)
    assert tgt["finger_right"] == pytest.approx(-0.4, abs=1e-6) and tgt["finger_left"] == pytest.approx(0.4, abs=1e-6)
    assert base == (0.0, 0.0)
