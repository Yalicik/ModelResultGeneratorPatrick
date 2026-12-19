"""Motion-quality measures on a hand-built single-episode trajectory with known answers."""
import numpy as np

from cmrl.motion_quality import episode_mq, sub_score


def _traj(T=60):
    fs = 10.0
    tr = {k: np.zeros((T, 1) + s, np.float32) for k, s in
          [("a_exec", (6,)), ("cmd", (2,)), ("v_act", (2,)), ("dq", (3,)), ("tcp", (3,)), ("obj", (3,)),
           ("goal3", (3,)), ("tilt", ()), ("reach", ()), ("closure", ())]}
    tr["alive"] = np.ones((T, 1), bool)
    tr["held"] = np.zeros((T, 1), bool)
    tr["held_lifted"] = np.zeros((T, 1), bool)
    # zones: far 0-19, gray 20-34, near 35-
    tr["reach"][:20, 0] = 0.6
    tr["reach"][20:35, 0] = 0.1
    tr["reach"][35:, 0] = 0.0
    # base drives at 0.2 m/s until step 37, stops for steps 25-27 inside gray (one restart at 28)
    tr["v_act"][:37, 0, 0] = 0.2
    tr["v_act"][25:28, 0, 0] = 0.0
    tr["cmd"][:, 0] = tr["v_act"][:, 0]
    # arm moves from step 22 (gray) on
    tr["dq"][22:, 0, 0] = 0.3
    # gripper: closes at 38 (miss), opens at 40, closes again at 42, grasp at 44
    tr["closure"][38:40, 0] = 1.0
    tr["closure"][42:, 0] = 1.0
    tr["held"][44:, 0] = True
    tr["held_lifted"][46:, 0] = True
    tr["obj"][:, 0] = [1.0, 0.0, 0.53]
    tr["tcp"][:, 0] = [1.0, 0.012, 0.53]          # 12 mm off at the grasp
    tr["tcp"][50:, 0, 1] = 0.015                   # bottle slips 3 mm in the hand
    tr["goal3"][:, 0] = [1.0, 0.0, 0.53]
    tr["tilt"][:, 0] = 10.0
    return tr, fs


def test_episode_measures():
    tr, fs = _traj()
    m = episode_mq(tr, fs)[0]
    assert abs(m["grasp_err_mm"] - 12.0) < 1e-3
    assert m["extra_closes"] == 1                  # one re-grasp before the grasp
    assert abs(m["slip_mm"] - 3.0) < 1e-3
    assert abs(m["near_to_grasp_s"] - 0.9) < 1e-6  # near at 35, grasp at 44
    assert m["gray_restarts"] == 1
    # gray steps 20-34 (15); both moving: arm from 22, base except 25-27 -> 22-24 and 28-34 = 10 steps
    assert abs(m["gray_both"] - 10 / 15) < 1e-6
    assert m["arm_move_far"] == 0.0
    # near before the grasp: steps 35-43 (9); base moving at 35, 36 -> 2/9
    assert abs(m["base_move_near"] - 2 / 9) < 1e-6


def test_sub_score():
    ref = {"slip_mm": (1.0, 11.0), "gray_both": (0.5, 0.0)}
    assert sub_score("slip_mm", 1.0, ref) == 100.0
    assert sub_score("slip_mm", 6.0, ref) == 50.0
    assert sub_score("slip_mm", 20.0, ref) == 0.0
    assert sub_score("slip_mm", 0.5, ref) == 100.0     # better than the expert is clipped to 100
    assert sub_score("gray_both", 0.25, ref) == 50.0
