"""realtest: scene files, robot frame, CPU scene check vs the replica, editor operations, run analysis, comparison."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from realtest import scene_io as S  # noqa: E402
from realtest.analysis import (expected_track, fit_follow, path_deviation, robot_track,  # noqa: E402
                               departure)
from realtest.draw import odom_to_floor  # noqa: E402
from realtest.editor import EditorModel  # noqa: E402


@pytest.fixture(scope="module")
def lite():
    from realtest.lite import LiteScene
    return LiteScene()


def floor_scene():
    """The template scene moved into an arbitrary floor frame (robot at (0.4, -1.1), camera at 37 deg)."""
    sc = S.new_scene()
    sc["obstacles"].append({"kind": "box", "x": 0.7, "y": 0.9, "yaw_deg": 20.0, "w": 0.4, "d": 0.3, "h": 0.6})
    a, x0, y0 = math.radians(37.0), 0.4, -1.1
    tf = lambda u, v: (x0 + math.cos(a) * u - math.sin(a) * v, y0 + math.sin(a) * u + math.cos(a) * v)
    out = S.normalise(sc)
    out["robot_start"] = {"x": x0, "y": y0, "camera_yaw_deg": 37.0}
    c = sc["table"]["center"]
    out["table"]["center"] = dict(zip(("x", "y"), tf(c["x"], c["y"])), yaw_deg=37.0)
    out["bottle"] = dict(zip(("x", "y"), tf(sc["bottle"]["x"], sc["bottle"]["y"])))
    o = out["obstacles"][0]
    o["x"], o["y"] = tf(0.7, 0.9)
    o["yaw_deg"] = 57.0
    return sc, out


# ---------------------------------------------------------------------------------------------- scene files
def test_save_load_roundtrip(tmp_path):
    sc, fl = floor_scene()
    p = S.save(fl, tmp_path / "s.yaml")
    assert S.load(p) == S.normalise(S.clean(fl))
    sys.path.insert(0, str(ROOT / "deploy"))
    from teacher_scene import load_scene
    assert load_scene(p)["bottle"] == S.clean(fl)["bottle"]          # readable by the replica


def test_robot_frame_inverts_floor_frame():
    sc, fl = floor_scene()
    r = S.to_robot_frame(fl)
    assert S.is_robot_frame(r)
    assert r["bottle"]["x"] == pytest.approx(sc["bottle"]["x"], abs=1e-9)
    assert r["bottle"]["y"] == pytest.approx(sc["bottle"]["y"], abs=1e-9)
    assert r["table"]["center"]["yaw_deg"] == pytest.approx(0.0, abs=1e-9)
    assert r["obstacles"][0]["yaw_deg"] == pytest.approx(20.0, abs=1e-9)
    assert S.to_robot_frame(r) == r
    u, v = S.floor_to_robot(fl, *S.robot_to_floor(fl, 0.3, -0.2))
    assert (u, v) == pytest.approx((0.3, -0.2))
    fl["room"] = {"x_min": -3, "x_max": 3, "y_min": -3, "y_max": 3}
    with pytest.raises(ValueError):
        S.to_robot_frame(fl)                                     # 37 deg: walls not axis-aligned in the robot frame


def test_sheet_points_in_robot_frame(lite):
    from realtest.sheet import sheet_points
    sc, fl = floor_scene()
    _, pts, checks = sheet_points(fl, lite)
    P = {p[0]: (p[2], p[3]) for p in pts}
    assert P["B"] == pytest.approx((1.28, 0.0), abs=1e-6)
    assert P["T1"] == pytest.approx((1.20, 0.40), abs=1e-6)        # near left corner of the 0.6 x 0.8 table
    assert P["T2"] == pytest.approx((1.20, -0.40), abs=1e-6)
    assert dict(((a, b), d) for a, b, d in checks)[("O", "B")] == pytest.approx(1.28, abs=1e-6)


# ---------------------------------------------------------------------------------------------- scene check
def test_lite_matches_replica_plan(lite):
    """CPU geometry vs the GPU replica's scene plan of the example scene (GPU table normal: ~0.25 deg rounding)."""
    plan_f = ROOT / "runs" / "real" / "pmc_real_speedonly" / "scene_plan.json"
    if not plan_f.exists():
        pytest.skip("no replica plan of the example scene")
    plan = json.loads(plan_f.read_text())
    sc = S.load(ROOT / "configs" / "real_scene_example.yaml")
    assert lite.check(sc) == []
    d = lite.odom_of_floor(lite.dock_w.numpy())[0]
    p = lite.odom_of_floor(lite.pre_w.numpy())[0]
    assert np.linalg.norm(d - plan["dock_o"]) < 0.006
    assert np.linalg.norm(p - plan["pre_dock_o"]) < 0.008
    b = lite.odom_of_floor(lite.obj_start[:, :2].numpy())[0]
    assert np.linalg.norm(b - plan["bottle_o"][:2]) < 1e-5


def test_check_levels(lite):
    sc = S.new_scene()
    assert lite.check(sc) == []
    off = S.new_scene()
    off["bottle"]["x"] = 1.1                                        # in front of the table
    assert any(l == "BLOCK" and "outside the table" in m for l, m in lite.check(off))
    far = S.new_scene()
    S.translate(far, "table", 3.0, 0.0)
    assert any(l == "WARN" and "from the table edge" in m for l, m in lite.check(far))
    near = S.new_scene()
    near["obstacles"].append({"kind": "chair", "x": 1.5, "y": 0.75, "yaw_deg": 0.0, "w": 0.43, "seat": 0.44, "back": 0.85})
    assert any("from the table, trained >= 0.65" in m for _, m in lite.check(near))


# ---------------------------------------------------------------------------------------------- editor model
def test_editor_drag_snap_and_follow(lite):
    m = EditorModel()
    lite.set(m.sc)
    b = m.sc["bottle"]
    assert m.hit(b["x"], b["y"], lite) == "bottle"
    m.drag_start("bottle", b["x"], b["y"])
    m.drag_to(b["x"] + 0.0337, b["y"] - 0.0151)
    m.drag_end()
    assert (m.sc["bottle"]["x"], m.sc["bottle"]["y"]) == pytest.approx((1.31, -0.02))
    assert m.hit(1.6, 0.2, lite) == "table"
    m.drag_start("table", 1.6, 0.2)
    m.drag_to(1.7, 0.25)
    m.drag_end()
    assert (m.sc["table"]["center"]["x"], m.sc["table"]["center"]["y"]) == pytest.approx((1.6, 0.05))
    assert (m.sc["bottle"]["x"], m.sc["bottle"]["y"]) == pytest.approx((1.41, 0.03))   # carried along
    m.sel = "table"
    m.rotate(90.0)
    c = m.sc["table"]["center"]
    assert (m.sc["bottle"]["x"] - c["x"], m.sc["bottle"]["y"] - c["y"]) == pytest.approx((0.02, -0.19), abs=1e-9)
    m.undo()
    assert m.sc["table"]["center"]["yaw_deg"] == 0.0


def test_editor_heading_handle_and_click():
    from realtest.draw import heading_handle
    m = EditorModel()
    hx, hy = heading_handle(m.sc)
    assert m.hit(hx, hy, None) == "robot_handle"
    m.drag_start("robot_handle", hx, hy)
    m.drag_to(0.3, 0.3047)
    m.drag_end()
    assert m.sc["robot_start"]["camera_yaw_deg"] == 45.0
    n = len(m.undo_stack)
    m.dirty = False
    m.drag_start("bottle", 1.28, 0.0)                               # a click: no change, no undo entry
    m.drag_end()
    assert len(m.undo_stack) == n and not m.dirty


def test_editor_fields():
    m = EditorModel()
    m.sel = "table"
    with pytest.raises(ValueError):
        m.set_fields({"size": "0.5"})                               # rect needs two sides
    before = json.dumps(m.sc, sort_keys=True)
    with pytest.raises(ValueError):
        m.set_fields({"x": "abc"})
    assert json.dumps(m.sc, sort_keys=True) == before
    m.set_fields({"x": "1.6"})
    assert m.sc["bottle"]["x"] == pytest.approx(1.38)               # bottle follows the table
    m.set_fields({"shape": "round"})
    assert m.sc["table"]["shape"] == "round" and len(m.sc["table"]["size"]) == 1
    m.add_obstacle("box")
    m.set_fields({"kind": "bin"})
    o = m.sc["obstacles"][0]
    assert o["kind"] == "bin" and set(S.FIELDS["bin"]) <= set(o) and "w" not in o
    for _ in range(6):
        m.add_obstacle("pole")
    with pytest.raises(ValueError):
        m.add_obstacle("pole")


# ---------------------------------------------------------------------------------------------- analysis
def commands_rows(n=60, lateral=0.0):
    """Simulated rows: 1 s start pose, then camera-first straight at 0.2 m/s (Kobuki v < 0), zones far/gray/near."""
    rows = []
    for i in range(n):
        x = -0.02 * max(i - 1, 0)
        zone = "" if i == 0 else ("far" if i < 30 else "gray" if i < 45 else "near")
        rows.append({"t": f"{0.1 * i:.1f}", **{f"arm_Joint{j}": "0" for j in ("1", "2", "3", "4", "5R", "5L")},
                     "v": "-0.2" if i > 0 else "0", "w": "0",
                     **{f"sent_Joint{j}": "0" for j in ("1", "2", "3", "4", "5R", "5L")},
                     "exp_odom_x": f"{x:.4f}", "exp_odom_y": f"{lateral:.4f}", "exp_odom_yaw_deg": "0",
                     "bottle_in_hand_sim": "0", "paused": "0", "zone": zone, "reach_cm": "10", "closure": "0"})
    return rows


def robot_rows(cmd, dy=0.0, gain=1.0, delay=0):
    rows = [{"t": "0.0", "mode": "virtual", "phase": "goto_start", "paused": 0, "zone": "", "cmd_v": 0, "cmd_w": 0,
             "odom_x": 0, "odom_y": 0, "odom_yaw_deg": 0}]
    for k, r in enumerate(cmd[1:]):
        x = gain * float(cmd[max(k + 1 - delay, 0)]["exp_odom_x"])
        rows.append({"t": f"{0.1 * (k + 1):.1f}", "mode": "virtual", "phase": "run", "paused": 0, "zone": r["zone"],
                     "cmd_v": r["v"], "cmd_w": r["w"], "odom_x": x, "odom_y": -dy if k > 10 else 0.0, "odom_yaw_deg": 0})
    return rows


def test_tracks_and_deviation():
    sc = S.new_scene()
    cmd = commands_rows()
    et = expected_track(cmd, sc)
    assert et.xy[-1] == pytest.approx((0.02 * 58, 0.0))           # camera-first = +x in the robot-frame scene
    rt = robot_track(robot_rows(cmd, dy=0.05), sc)
    assert departure(et, sc) == pytest.approx(0.0, abs=1e-6)
    dev = path_deviation(rt.xy[rt.moving], et.xy)
    assert dev["max_m"] == pytest.approx(0.05, abs=1e-6)          # odometry -y = +y (left) in the camera frame
    assert rt.xy[-1, 1] == pytest.approx(0.05)


def test_flip_frames():
    sc = S.new_scene()
    p = odom_to_floor(sc, [[0.5, 0.1]], flip=True)                # Kobuki forward = camera side with the flip
    assert p[0] == pytest.approx((0.5, 0.1))
    p = odom_to_floor(sc, [[0.5, 0.1]], flip=False)               # CAD mount: Kobuki forward = bumper = away
    assert p[0] == pytest.approx((-0.5, -0.1))


def test_fit_follow_recovers_gain_and_delay():
    rng = np.random.default_rng(0)
    cmd = np.repeat(rng.uniform(-0.25, 0.25, 30), 4)
    meas = np.r_[np.zeros(2), 0.8 * cmd[:-2]]
    f = fit_follow(cmd, meas)
    assert f["delay_ticks"] == 2 and f["gain"] == pytest.approx(0.8, abs=1e-6)


def test_compare_on_synthetic_bundle(tmp_path):
    from realtest.compare import compare_one, write_runs_table
    from realtest.generate import JMAP, PMC, sha
    b = tmp_path / "demo"
    sim = b / "sim_virtual"
    sim.mkdir(parents=True)
    S.save(S.new_scene(), b / "scene.yaml")
    (b / "bundle.json").write_text(json.dumps({
        "scene_hash": S.scene_hash(S.new_scene()), "arm": "virtual", "flip": False, "sim_dir": "sim_virtual",
        "joint_map": {"sha": sha(JMAP)}, "controller": {"config_sha": sha(PMC / "patrick_control" / "config.py")}}))
    cmd = commands_rows()
    for name, rows in (("commands_pmc.csv", cmd), ("pmc_20261215_120000.csv", robot_rows(cmd, dy=0.03))):
        with open(sim / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    (sim / "pmc_20261215_120000.notes.yaml").write_text(
        "outcome: did_not_reach\nfinal_pose_tape: {x: 1.12, y: 0.04, camera_yaw_deg: 1.0}\n")
    r = compare_one(b, sim / "pmc_20261215_120000.csv")
    assert r["warnings"] == []
    assert r["zones"]["same_order"] is True
    assert r["near_pose"]["error"]["dist_cm"] == pytest.approx(3.0, abs=0.05)
    assert r["path"]["deviation_max_cm"] == pytest.approx(3.0, abs=0.05)
    assert r["final_pose"]["odometry_error"]["dist_cm"] == pytest.approx(
        100 * math.hypot(1.16 - 1.12, 0.03 - 0.04), abs=0.05)
    assert r["outcome"] == "did_not_reach"
    assert (b / "compare" / "pmc_20261215_120000.png").exists()
    rows = list(csv.DictReader(open(write_runs_table(b))))
    assert rows[0]["near_err_cm"] == "3.0"
