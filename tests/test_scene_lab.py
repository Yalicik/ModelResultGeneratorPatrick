"""Scene Lab (cmrl/scene_lab.py), sim-to-real traces (cmrl/sim2real.py, deploy/robot_trace.py) and inference-only
checkpoints. CPU only, no simulator world: runs in the portable package's setup check.

    scripts/py.sh -m pytest -q tests/test_scene_lab.py
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest
import torch

from cmrl.scene import ROOT

sys.path.insert(0, str(ROOT / "deploy"))


def template():
    return {"name": "t", "robot_start": {"x": 0.0, "y": 0.0, "camera_yaw_deg": 0.0},
            "table": {"shape": "rect", "size": [0.6, 0.8], "top_height": 0.5, "center": {"x": 1.5, "y": 0.0, "yaw_deg": 0.0}},
            "bottle": {"x": 1.28, "y": 0.0}, "room": "none", "obstacles": []}


def test_layout_scene_round_trip():
    """Generator layouts -> scene dict -> layout tensors: the same scene (the path every Scene Lab scene takes)."""
    from cmrl.gen import SceneSampler, load_gen
    from cmrl.kin import ArmTable, TorchKin
    from cmrl.scene import load_task
    from cmrl.scene_lab import layout_to_scene, scene_doc
    from teacher_scene import scene_layout
    G, T = load_gen(), load_task()
    kin = TorchKin(ArmTable.build(T), T, "cpu")
    S = SceneSampler(G, kin, "cpu", T["base"]["footprint_radius"], T["object"]["height"])
    for fam in ("train", "ho_dense", "ho_oval", "ho_shapes", "ho_narrow"):
        g = torch.Generator().manual_seed(3)
        lay = S.sample(fam, g, 4)
        for i in range(4):
            sc = scene_doc(layout_to_scene(lay, i, f"{fam}_{i}"))
            back = scene_layout(sc, G["obstacles"]["slots"], T["object"]["height"], "cpu")
            obj, base, table, obst, on, room = (t[i] for t in lay)
            n = int(on.sum())
            assert len(sc["obstacles"]) == n
            assert torch.allclose(back[0][0, :2], obj[:2], atol=2e-6)
            assert abs(float(back[0][0, 2]) - float(obj[2])) < 2e-6           # bottle height from the table top
            dyaw = (float(back[1][0, 2]) - float(base[2]) + math.pi) % (2 * math.pi) - math.pi
            assert torch.allclose(back[1][0, :2], base[:2], atol=2e-6) and abs(dyaw) < 1e-5
            assert torch.allclose(back[2][0, [0, 1, 2, 4, 5, 6]], table[[0, 1, 2, 4, 5, 6]], atol=2e-6)
            assert float(back[5][0, 0]) == float(room[0])                    # walls on / off
            if float(room[0]) > 0.5:
                assert torch.allclose(back[5][0], room, atol=5e-6)
            act = obst[on]
            assert torch.allclose(back[3][0, :n, [0, 1, 2, 4, 5, 6, 7, 8]], act[:, [0, 1, 2, 4, 5, 6, 7, 8]], atol=2e-6)


@pytest.fixture(scope="module")
def checker():
    from cmrl.scene_lab import Checker
    c = Checker()
    yield c
    c.close()                                                    # frees the GL context on its own thread


def test_check_valid_and_invalid(checker):
    ok = checker.check(template())
    assert ok["errors"] == [] and ok["rejects"] == [], ok
    assert ok["geom"]["dock"] and ok["geom"]["pre_dock"]
    if ok["info"].get("bottle_px") is not None:                    # offscreen OpenGL available
        assert ok["info"]["bottle_px"] >= ok["info"]["min_px"]
    sc = template()
    sc["bottle"] = {"x": 0.5, "y": 0.0}                            # off the table
    assert any("outside the table" in e for e in checker.check(sc)["errors"])
    sc = template()
    sc["obstacles"] = [{"kind": "box", "x": 0.1, "y": 0.0, "yaw_deg": 0.0, "w": 0.4, "d": 0.4, "h": 0.5}]
    assert any("overlaps the robot" in e for e in checker.check(sc)["errors"])
    sc = template()                # a row of partitions from wall to wall between the start and the pre-dock point
    sc["robot_start"]["x"] = -1.0  # (the pre-dock point is about 1.05 m in front of the bottle, at x = 0.23)
    sc["room"] = {"x_min": -1.8, "x_max": 3.0, "y_min": -2.0, "y_max": 2.6}
    sc["obstacles"] = [{"kind": "partition", "x": -0.4, "y": y, "yaw_deg": 90.0, "w": 1.6, "h": 1.5} for y in (-1.2, 0.3, 1.8)]
    r = checker.check(sc)
    assert any("route" in m for m in r["rejects"]), r
    sc = template()
    sc["robot_start"]["camera_yaw_deg"] = 180.0                     # camera looks away from the bottle
    r = checker.check(sc)
    if r["info"].get("bottle_px") is not None:
        assert any("not visible" in m for m in r["rejects"]), r
    sc = template()
    sc["obstacles"] = [{"kind": "sofa_l", "x": 0.9, "y": 1.4, "yaw_deg": 0.0, "l1": 1.4, "l2": 1.0, "d": 0.7,
                        "seat": 0.42, "back": 0.8}]
    assert any("held-out" in w for w in checker.check(sc)["warnings"])


def test_models_and_tags():
    from cmrl.scene_lab import MODEL, RECOMMENDED, list_models, result_tag, slug
    names = {m["name"] for m in list_models()}
    assert RECOMMENDED in names and "expert" in names and RECOMMENDED in MODEL
    assert result_tag("old:fwd2_vis_gated_s1", "best", "dr", 3) == "old_fwd2_vis_gated_s1_camdr_seed3"
    assert slug("a b/../c") == "a_b_c"


def test_trace_rows_and_frames(tmp_path):
    import robot_trace as R
    meas = {"q": [0.1, 0.2, 0.3], "dq": [0, 0, 0], "finger_q": [0.4, 0.4], "finger_load": [0.0, 0.1],
            "odom_pose": [0.5, -0.2, 0.3], "base_v": -0.1, "base_w": 0.2}
    cmd = {"base_v": -0.1, "base_w": 0.2, "shoulder_yaw": 1.0, "elbow_pitch": 1.1, "wrist_roll": 0.0, "finger_right": 0.4,
           "finger_left": 0.4, "base_v_model": -0.1, "closure": 0.0, "zone": "far", "gate_base": 1.0, "gate_arm": 0.0,
           "reach_distance": 0.8, "holding": False, "camera_first": True, "bottle_b": [-1.0, 0.1, 0.7],
           "route_b": [-0.4, 0.0, 0.3], "action": [-1, 0.2, 0, 0, 0, 0]}
    rng = np.random.default_rng(0)
    D = [rng.random((90, 160), dtype=np.float32) for _ in range(3)]
    D[1][5, 7] = np.nan
    M = [rng.random((90, 160)) > 0.9 for _ in range(3)]
    log = R.TraceLogger(tmp_path / "x.csv", meta={"model": "m", "runtime": "gen"})
    for k in range(3):
        log.log({**meas, "depth": D[k], "bottle_mask": M[k], "calib": {"fx": 66.0, "fy": 66.0, "cx": 79.5, "cy": 44.5}},
                cmd, t=0.1 * k)
    log.close()
    meta, rows, fr = R.load(tmp_path / "x.csv")
    assert meta["model"] == "m" and len(rows) == 3 and rows[1]["frame"] == 1
    m = R.meas_of(rows[1], fr)
    assert m["odom_pose"] == meas["odom_pose"] and m["finger_load"] == meas["finger_load"]
    assert np.array_equal(m["depth"], D[1], equal_nan=True) and np.array_equal(m["bottle_mask"], M[1])
    assert m["calib"]["cx"] == 79.5
    assert R.cmd_of(rows[2])["base_v"] == -0.1 and rows[0]["zone"] == "far" and rows[0]["route_cost"] == 0.3


def test_slim_teacher_checkpoint_same_actions():
    """deploy/make_package.py: inference-only teacher checkpoints (no critics) load and act identically."""
    p = ROOT / "runs" / "gen_teacher_s1" / "best.pt"
    if not p.exists():
        pytest.skip("no runs/gen_teacher_s1")
    from cmrl.genenv import GEN_OBS_NAMES
    from cmrl.policy import REACH_IDX
    from cmrl.train import Agent
    st = torch.load(p, map_location="cpu", weights_only=False)
    small = {k: st[k] for k in ("actor", "norm", "cfg")} | {"slim": True}
    a, b = Agent(st["cfg"], len(GEN_OBS_NAMES), "cpu"), Agent(st["cfg"], len(GEN_OBS_NAMES), "cpu")
    a.load(st)
    b.load(small)
    a.actor.eval(), b.actor.eval()
    g = torch.Generator().manual_seed(0)
    obs = torch.randn(128, len(GEN_OBS_NAMES), generator=g)
    obs[:, REACH_IDX] = torch.rand(128, generator=g) * 0.6
    goal = torch.randn(128, 3, generator=g)
    assert torch.equal(a.act(obs, goal, explore=False), b.act(obs, goal, explore=False))


def test_scene_files_are_json(tmp_path):
    from cmrl.scene_lab import load_scene_file, scene_doc
    f = tmp_path / "s" / "scene.json"
    f.parent.mkdir()
    sc = template()
    sc["obstacles"] = [{"kind": "chair", "x": 0.8, "y": 0.6, "yaw_deg": 30.0, "w": 0.43, "seat": 0.44, "back": 0.85}]
    f.write_text(json.dumps(scene_doc(sc)))
    back = load_scene_file(f)[0]
    assert scene_doc(back) == scene_doc(sc)
    ex = sorted((ROOT / "scenes" / "real").glob("*.yaml"))
    if ex:                                                          # the realtest YAML scenes load too
        assert scene_doc(load_scene_file(ex[0])[0])["table"]["shape"] in ("rect", "round", "oval")
