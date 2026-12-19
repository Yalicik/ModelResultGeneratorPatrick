"""Camera-phase estimator on synthetic data (CPU, no simulator): back-projection, bottle and table fits, tracker,
grasp detector, policy image.  scripts/py.sh -m pytest -q tests/test_cam.py"""
import math

import numpy as np
import torch

from cmrl.perception import (Tracker, bottle_measure, cam_to_base_tf, camera_rays, from_base, grasp_detect,
                             points_at, pool_policy_image, sample_idx, table_measure, to_base, wrap90)

K = {"fx": 66.0, "fy": 66.0, "cx": 79.5, "cy": 44.5}
H, W = 90, 160
# camera looking backward (-x base), 22.5 deg down, 0.7 m high (as the ZED 2 on Patrick)
pitch = math.radians(22.5)
z_cam = np.array([-math.cos(pitch), 0.0, -math.sin(pitch)])      # optical axis (OpenCV z) in base frame
x_cam = np.array([0.0, 1.0, 0.0])                                 # image right = +y (looking backward)
y_cam = np.cross(z_cam, x_cam)
R = torch.tensor(np.stack([x_cam, y_cam, z_cam], 1), dtype=torch.float32)
t = torch.tensor([0.03, 0.0, 0.70])
PC = {"min_bottle_px": 4, "table_band": 0.04, "table_max_range": 3.5, "bottle_gate": 0.05, "reset_age": 3.0,
      "table_gain": 0.3, "grasp_closure_cmd": 0.5, "grasp_finger_frac": 0.75, "grasp_load": 0.3}


def render_scene(bottle_xy, table_xy, table_yaw, top=0.5, size=0.6, r=0.0325, h=0.205):
    """Ray-cast depth (planar Z) of floor + square table top + vertical cylinder bottle; returns depth, mask."""
    rays = camera_rays(K, H, W, "cpu")                            # (HW, 3) camera frame, z = 1
    d = rays @ R.T                                                # base-frame directions per unit depth
    o = t
    Z = torch.full((H * W,), float("inf"))
    mask = torch.zeros(H * W, dtype=torch.bool)
    # floor z = 0
    s = (0 - o[2]) / d[:, 2]
    Z = torch.where(s > 0, torch.minimum(Z, s), Z)
    # table top plane, inside the square
    s = (top - o[2]) / d[:, 2]
    p = o + s[:, None] * d
    c, sn = math.cos(table_yaw), math.sin(table_yaw)
    lx = c * (p[:, 0] - table_xy[0]) + sn * (p[:, 1] - table_xy[1])
    ly = -sn * (p[:, 0] - table_xy[0]) + c * (p[:, 1] - table_xy[1])
    inside = (lx.abs() < size / 2) & (ly.abs() < size / 2) & (s > 0)
    Z = torch.where(inside & (s < Z), s, Z)
    # bottle: vertical cylinder, bottom on the table
    dx, dy = d[:, 0], d[:, 1]
    ox, oy = o[0] - bottle_xy[0], o[1] - bottle_xy[1]
    a = dx * dx + dy * dy
    b = 2 * (ox * dx + oy * dy)
    cc = ox * ox + oy * oy - r * r
    disc = b * b - 4 * a * cc
    s = (-b - torch.sqrt(disc.clamp(min=0))) / (2 * a)
    zz = o[2] + s * d[:, 2]
    hit = (disc > 0) & (s > 0) & (zz > top) & (zz < top + h) & (s < Z)
    Z = torch.where(hit, s, Z)
    mask |= hit
    Z = torch.where(torch.isfinite(Z), Z, torch.full_like(Z, float("nan")))
    return Z.reshape(1, H, W), mask.reshape(1, H, W)


def measure(depth, mask, geom_top=0.5):
    from cmrl.perception import measure_scene
    rays = camera_rays(K, H, W, "cpu")
    M, c = cam_to_base_tf(R, t, 1)
    geom = {"r0": 0.0325, "h0": 0.205, "neck_h": 0.04, "table_z": geom_top, "table_size": 0.6}
    return measure_scene(depth, mask, rays, M, c, t[:2], K, R, t, geom, PC)


def test_backprojection_roundtrip():
    rays = camera_rays(K, H, W, "cpu")
    M, c = cam_to_base_tf(R, t, 1)
    Zf = torch.full((1, H * W), 1.3)
    idx = torch.tensor([[0, 5000, H * W - 1]])
    p = points_at(Zf, idx, rays, M, c)[0]
    for j, pix in enumerate(idx[0].tolist()):
        pc = R.T @ (p[j] - t)                                     # back to the camera frame
        u, v = K["fx"] * pc[0] / pc[2] + K["cx"], K["fy"] * pc[1] / pc[2] + K["cy"]
        assert abs(float(pc[2]) - 1.3) < 1e-5
        assert abs(float(u) - pix % W) < 1e-3 and abs(float(v) - pix // W) < 1e-3


def test_bottle_and_table_from_synthetic_depth():
    bottle = (-0.75, 0.10)
    table = (-1.0, 0.25)
    depth, mask = render_scene(bottle, table, math.radians(10))
    bot, tab = measure(depth, mask)
    assert bool(bot["ok"][0]) and bool(tab["ok"][0])
    err = float(torch.linalg.norm(bot["pos"][0, :2] - torch.tensor(bottle)))
    assert err < 0.004, err                                       # 160 x 90 noise-free: a few mm
    assert abs(float(bot["pos"][0, 2]) - (0.5 + 0.205 / 2)) < 0.005
    assert abs(float(bot["diameter"][0]) - 0.065) < 0.02
    assert float(torch.linalg.norm(tab["pose"][0, :2] - torch.tensor(table))) < 0.06
    assert abs(float(wrap90(tab["pose"][0, 2] - math.radians(10)))) < math.radians(4)


def test_bottle_noise_robust():
    torch.manual_seed(0)
    depth, mask = render_scene((-0.7, -0.05), (-0.95, -0.1), 0.0)
    noisy = depth * (1 + 0.003 * torch.randn_like(depth))
    noisy[torch.rand_like(noisy) < 0.1] = float("nan")
    bot, _ = measure(noisy, mask)
    assert float(torch.linalg.norm(bot["pos"][0, :2] - torch.tensor([-0.7, -0.05]))) < 0.006


def test_sample_idx_deterministic_and_masked():
    m = torch.zeros(2, 1000, dtype=torch.bool)
    m[0, 100:200] = True
    m[1, ::3] = True
    i1, ok1 = sample_idx(m, 50)
    i2, ok2 = sample_idx(m, 50)
    assert torch.equal(i1, i2) and bool(ok1.all())
    assert bool(m.gather(1, i1).all())
    i3, ok3 = sample_idx(m[:1, :150], 80)                         # only 50 masked
    assert int(ok3.sum()) == 50


def test_tracker_odometry_and_attachment():
    tr = Tracker(1, PC, "cpu")
    tr.reset(torch.ones(1, dtype=torch.bool))
    none_t = {"ok": torch.zeros(1, dtype=torch.bool), "pose": torch.zeros(1, 3), "sides": torch.zeros(1)}
    meas = lambda p: {"ok": torch.ones(1, dtype=torch.bool), "pos": torch.tensor([p]), "range": torch.tensor([0.8])}
    nomeas = {"ok": torch.zeros(1, dtype=torch.bool), "pos": torch.zeros(1, 3), "range": torch.tensor([1.0])}
    I = torch.eye(3)[None]
    tcp = torch.tensor([[-0.5, 0.0, 0.6]])
    no = torch.zeros(1, dtype=torch.bool)
    lift = torch.tensor([0.06])
    tr.step(torch.zeros(1, 3), meas([-1.0, 0.2, 0.6]), none_t, no, tcp, I, lift)
    assert torch.allclose(tr.bottle_b(), torch.tensor([[-1.0, 0.2, 0.6]]))
    # robot turns 90 deg in place and drives 0.3 m: the static bottle moves in the base frame accordingly
    tr.step(torch.tensor([[0.0, 0.0, math.pi / 2]]), nomeas, none_t, no, tcp, I, lift)
    tr.step(torch.tensor([[0.3, 0.0, 0.0]]), nomeas, none_t, no, tcp, I, lift)
    expect = to_base(torch.tensor([[-1.0, 0.2, 0.6]]), torch.tensor([[0.0, 0.3, math.pi / 2]]))
    assert torch.allclose(tr.bottle_b(), expect, atol=1e-5)
    assert torch.allclose(tr.goal_b(), expect + torch.tensor([[0, 0, 0.06]]), atol=1e-5)
    # grasp: the bottle follows the hand
    held = torch.ones(1, dtype=torch.bool)
    b0 = tr.bottle_b().clone()
    tr.step(torch.zeros(1, 3), nomeas, none_t, held, b0 - torch.tensor([[0.01, 0, 0]]), I, lift)
    tr.step(torch.zeros(1, 3), nomeas, none_t, held, b0 - torch.tensor([[0.01, 0, -0.05]]), I, lift)
    assert torch.allclose(tr.bottle_b(), b0 + torch.tensor([[0, 0, 0.05]]), atol=1e-5)
    assert torch.allclose(tr.goal_b(), expect + torch.tensor([[0, 0, 0.06]]), atol=1e-5)   # goal frozen while held


def test_tracker_gates_outliers():
    tr = Tracker(1, PC, "cpu")
    tr.reset(torch.ones(1, dtype=torch.bool))
    none_t = {"ok": torch.zeros(1, dtype=torch.bool), "pose": torch.zeros(1, 3), "sides": torch.zeros(1)}
    m = lambda p: {"ok": torch.ones(1, dtype=torch.bool), "pos": torch.tensor([p]), "range": torch.tensor([0.8])}
    args = (torch.zeros(1, dtype=torch.bool), torch.zeros(1, 3), torch.eye(3)[None], torch.tensor([0.06]))
    tr.step(torch.zeros(1, 3), m([-1.0, 0.0, 0.6]), none_t, *args)
    tr.step(torch.zeros(1, 3), m([-1.3, 0.0, 0.6]), none_t, *args)     # 30 cm jump: rejected
    assert abs(float(tr.bottle_b()[0, 0]) + 1.0) < 1e-6
    tr.step(torch.zeros(1, 3), m([-1.002, 0.0, 0.6]), none_t, *args)   # consistent: fused
    assert -1.002 < float(tr.bottle_b()[0, 0]) < -1.0


def test_grasp_detector():
    cmd = torch.tensor([0.0, 1.0, 1.0, 1.0])
    frac = torch.tensor([[0.2, 0.2], [0.2, 0.2], [0.97, 0.97], [0.2, 0.2]])
    load = torch.tensor([[0.9, 0.9], [0.9, 0.9], [0.9, 0.9], [0.05, 0.9]])
    g = grasp_detect(cmd, frac, load, PC)
    assert g.all(-1).tolist() == [False, True, False, False]


def test_policy_image():
    d = torch.full((1, 90, 160), 2.0)
    d[0, 10, 10] = float("nan")
    d[0, 20, 20] = 0.5
    m = torch.zeros(1, 90, 160, dtype=torch.bool)
    m[0, 41, 81] = True
    img = pool_policy_image(d, m)
    assert img.shape == (1, 2, 45, 80)
    assert abs(float(img[0, 0, 10, 10]) - 0.125) < 1e-6            # min over the 2x2 block = 0.5 m
    assert float(img[0, 0, 5, 5]) == 0.5                           # NaN ignored by the min
    assert float(img[0, 1, 20, 40]) == 1.0
