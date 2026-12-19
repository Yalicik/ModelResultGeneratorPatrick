"""Robot profile (configs/robot_profile_patrick.yaml): loading, the generated joint map, the check against the
controller's config.py, limits and speeds in the policy loop, waiting for the fingers, the adaptation verdicts."""
from __future__ import annotations

import ast
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "pmc"))
sys.path.insert(0, str(ROOT / "tests"))

import adaptation_report as AR  # noqa: E402
import commands_to_degrees as C2D  # noqa: E402
from robot_profile import JOINT_MAP_FILE, ProfileError, RobotProfile, load_profile  # noqa: E402
from teacher_policy import JOINTS, JointMap, Policy  # noqa: E402

EXPORT = ROOT / "exports" / "gen_teacher_s1"
needs_export = pytest.mark.skipif(not (EXPORT / "actor.pt").exists(), reason="export gen_teacher_s1 first")
rad, deg = math.radians, math.degrees

# the controller's config.py as it was on 2026-12-16 (Joint3 lower limit 1.53 rad = 87.66 deg)
CFG = {"path": "test", "names": list(JOINTS),
       "limits": [(math.pi / 4, math.pi / 4), (-1.48, 1.48), (1.53, 3.28), (0.16, 3.89), (-0.93, -0.30), (0.30, 0.93)],
       "max_vel": [0.0, 0.12, 0.6, 0.8, 1.5, 1.5], "home": [math.pi / 4, 0.0, math.pi / 2, 0.0, -0.9, 0.9],
       "base": {"max_v": 0.25, "max_w": 1.0, "acc_v": 0.5, "acc_w": 2.0, "wheel_separation": 0.23, "send_hz": 20}}


# robot facts the expected numbers below were written for (the shipped profile may change, the tests need not)
PIN = {"joints__Joint3__limit_deg": [14.0, 186.0], "joints__Joint3__home_deg": 89.68, "joints__Joint4__home_deg": 8.09,
       "joints__Joint4__limit_deg": [9.17, 222.88], "fingers__closing_time_s": 2.5, "fingers__move_before_arm": True,
       "joints__Joint5R__grip_deg": -20.0, "joints__Joint5L__grip_deg": 20.0, "base__still_while_gripping": True}


def prof(**edit):
    """The shipped profile with the PIN facts, then `joints__<name>__<key>` / `fingers__<key>` / ... replaced."""
    d = copy.deepcopy(load_profile().d)
    for path, v in {**PIN, **edit}.items():
        node = d
        keys = path.split("__")
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = v
    return RobotProfile(d, ROOT / "configs" / "robot_profile_patrick.yaml")


# ------------------------------------------------------------------ loading
def test_profile_numbers_follow_from_the_home_readings():
    p = prof()
    assert p.offset_deg("Joint3") == pytest.approx(89.68 + 11.660) and p.offset_deg("Joint4") == pytest.approx(8.09 + 39.654)
    m = p.joint_map()
    assert m["joints"]["Joint3"] == {"sim": "shoulder_yaw", "sign": 1, "offset": pytest.approx(1.7687, abs=1e-4)}
    assert m["joints"]["Joint4"]["offset"] == pytest.approx(0.8333, abs=1e-4)
    assert m["joints"]["Joint2"] == {"hold": 0.0} and m["sim_fixed"] == {"wrist_roll": 0.0}
    assert p.finger_speed_degps() == pytest.approx((53.29 - 20.0) / 2.5)           # open -> grip in closing_time_s
    assert m["max_speed"]["Joint5R"] == pytest.approx(rad(13.316), abs=1e-4)
    assert m["fingers"]["Joint5R"]["grip"] == pytest.approx(rad(-20.0), abs=1e-6)
    assert p.limits_deg()[2] == (14.0, 186.0) and p.limits_deg()[4] == (-53.29, -17.19)


def test_changing_one_fact_changes_the_derived_values():
    p = prof(fingers__closing_time_s=3.0, joints__Joint3__home_deg=95.0)
    assert p.finger_speed_degps() == pytest.approx(33.29 / 3.0)
    assert p.joint_map()["joints"]["Joint3"]["offset"] == pytest.approx(rad(95.0 + 11.660), abs=1e-6)


def test_joint_map_file_is_the_profile():
    """deploy/pmc/joint_map.yaml is generated: `python3 deploy/pmc/robot_profile.py --write-joint-map` after an edit."""
    assert yaml.safe_load(JOINT_MAP_FILE.read_text()) == load_profile().joint_map()
    jm = JointMap(load_profile().joint_map())
    q = np.array([-0.2035, -0.6921, 0.0])                          # the simulated arm at HOME
    assert np.degrees(jm.arm_to_hw(q)) == pytest.approx([0.0, 89.68, 8.09], abs=0.01)
    assert jm.arm_to_sim(jm.arm_to_hw(q)) == pytest.approx(q)


def test_old_layout_map_still_loads():
    from teacher_policy import load_map
    m = load_map(ROOT / "deploy" / "pmc" / "joint_map_joint2_yaw.yaml")
    jm = JointMap(m)
    assert jm.hw_sim == [0, 1, 2] and jm.closure_to_hw(1.0) == pytest.approx([-0.30, 0.30])   # no grip key: fully closed


@pytest.mark.parametrize("edit", [{"joints__Joint5R__grip_deg": -10.0}, {"joints__Joint3__role": "finger"},
                                  {"joints__Joint3__limit_deg": [100.0, 50.0]}, {"fingers__closing_time_s": 0.0},
                                  {"joints__Joint4__model_joint": "shoulder_yaw"}, {"start_pose": "stow"}])
def test_bad_profiles_are_refused(edit):
    with pytest.raises(ProfileError):
        prof(**edit)


# ------------------------------------------------------------------ check against config.py
def test_config_check_reports_every_disagreement():
    issues = {i["item"]: i for i in prof().controller_check(CFG)}
    assert issues["Joint3 lower limit"]["kind"] == "controller stricter" and "87.66" in issues["Joint3 lower limit"]["controller"]
    assert issues["Joint3 upper limit"]["kind"] == "profile stricter"
    assert issues["Joint5R max speed"]["kind"] == "profile stricter"
    assert issues["Joint4 HOME"]["kind"] == "note"
    assert "Joint2 lower limit" not in issues and "Joint4 upper limit" not in issues       # agree within rounding
    fast = {i["item"]: i for i in prof(joints__Joint2__max_speed_degps=30.0, base__max_v_mps=0.4).controller_check(CFG)}
    assert fast["Joint2 max speed"]["kind"] == "controller stricter" and fast["base max speed"]["kind"] == "controller stricter"
    agree = prof(joints__Joint3__limit_deg=[87.66, 187.93], joints__Joint5R__grip_deg=-17.19, joints__Joint5L__grip_deg=17.19,
                 fingers__closing_time_s=0.42, joints__Joint4__home_deg=0.0)
    assert [i for i in agree.controller_check(CFG) if i["kind"] != "note"] == []


def test_config_py_is_read_by_path(tmp_path, monkeypatch):
    f = tmp_path / "config.py"
    f.write_text("import math\nJOINT_NAMES = ['Joint1', 'Joint2', 'Joint3', 'Joint4', 'Joint5R', 'Joint5L']\n"
                 "HOME = [math.pi / 4, 0.0, math.pi / 2, 0.0, -0.9, 0.9]\n"
                 "JOINT_LIMITS = [(math.pi / 4, math.pi / 4), (-1.48, 1.48), (0.2443, 3.2463), (0.16, 3.89), (-0.93, -0.30), (0.30, 0.93)]\n"
                 "JOINT_MAX_VEL = [0.0, 0.12, 0.6, 0.8, 1.5, 1.5]\nWHEEL_BASE = 0.23\nBASE_MAX_V = 0.25\nBASE_MAX_W = 1.0\n"
                 "BASE_MAX_ACC_V = 0.5\nBASE_MAX_ACC_W = 2.0\nBASE_SEND_HZ = 20\n")
    monkeypatch.setenv("CMRL_PMC_CONFIG", str(f))
    p = prof()
    assert p.controller_config()["limits"][2] == (0.2443, 3.2463)
    assert not [i for i in p.controller_check() if i["item"].startswith("Joint3") and "limit" in i["item"]]
    monkeypatch.setenv("CMRL_PMC_CONFIG", str(tmp_path / "missing.py"))
    assert p.controller_check()[0]["controller"] == "not found"


def test_effective_limits_never_promise_what_the_controller_clamps():
    p = prof()
    lim, vel, base = p.effective("strictest", CFG)
    assert lim[2] == pytest.approx((1.53, rad(186.0))) and lim[1] == (-1.48, 1.48)         # Joint3 lower: the controller's
    assert vel == pytest.approx([0.0, 0.12, 0.6, rad(45.8), rad(13.316), rad(13.316)], abs=1e-4)
    limp, velp, _ = p.effective("profile", CFG)
    assert limp[2] == pytest.approx((rad(14.0), rad(186.0)))                               # the profile's own value
    assert limp[1] == (-1.48, 1.48) and velp[1] == 0.12                                    # rounding never exceeds config.py
    assert base["max_v"] == 0.25 and base["max_w"] == pytest.approx(1.0, abs=1e-3)
    with pytest.raises(ProfileError):
        prof(joints__Joint3__limit_deg=[0.0, 50.0]).effective("strictest", CFG)             # no overlap with 87.66 .. 187.93


# ------------------------------------------------------------------ the profile in the policy loop
class FakeRuntime:
    """Stands in for the teacher: closes the hand at once (closure 1.0) and moves the elbow 0.08 rad per step."""

    def __init__(self, rt, base=(0.0, 0.0)):
        self.spec, self.cmd, self.steps, self.base = rt.spec, np.zeros(2), 0, base

    def reset(self, meas):
        self.target = np.array(meas["q_goal"], float)

    def step(self, meas):
        self.steps += 1
        self.target = self.target + np.array([0.0, -0.08, 0.0])
        return {"shoulder_yaw": float(self.target[0]), "elbow_pitch": float(self.target[1]), "wrist_roll": 0.0,
                "closure": 1.0, "base_v": self.base[0], "base_w": self.base[1], "zone": "near", "reach_distance": 0.0,
                "holding": False}


def make_policy(tmp_path, profile=None, mode="profile", base=(0.0, 0.0)):
    from test_teacher_real import synthetic_plan
    f = tmp_path / "scene_plan.json"
    f.write_text(json.dumps(dict(synthetic_plan(), export="exports/gen_teacher_s1")))
    profile = profile or prof()
    limits, vel, _ = profile.effective(mode, CFG)
    p = Policy(f, joint_map=profile.joint_map(), log=False, limits=(limits, vel), mode="real", quiet=True, trace=True)
    p.rt = FakeRuntime(p.rt, base)
    return p, limits, vel


def drive(p, ticks, q0):
    """The arm follows every command exactly (the controller's own speed caps are not in the way)."""
    q, out = list(q0), []
    for k in range(ticks):
        a = p.act({"t": 0.1 * k, "arm_q": list(q), "arm_q_goal": list(q), "arm_valid": [True] * 6,
                   "gripper_load": [0.0, 0.0], "base_pose": [0.0, 0.0, 0.0], "base_vel": [0.0, 0.0], "battery_v": 16.0})
        q = list(a["arm_q"])
        out.append((p.phase, p.paused_since is not None, list(p.pause_cause), list(a["arm_q"]), list(a["base_vel"]), p.rt.steps))
    return out


@needs_export
def test_commands_stay_inside_limits_and_speeds_and_start_from_home(tmp_path):
    p, limits, vel = make_policy(tmp_path)
    home = prof().joint_map()["home"]
    log = drive(p, 120, home)
    cmds = np.array([c[3] for c in log])
    for i, (lo, hi) in enumerate(limits):
        assert cmds[:, i].min() >= lo - 1e-9 and cmds[:, i].max() <= hi + 1e-9
    steps = np.abs(np.diff(np.vstack([p._clamped_hw(home), cmds]), axis=0))
    assert (steps <= np.array(vel) * 0.1 + 1e-9).all()
    # the base waits while the arm goes from HOME to the start pose; the trained start (Joint3 -7.5 deg) is clamped
    start = [c for c in log if c[0] == "goto_start"]
    assert start and all(c[4] == [0.0, 0.0] for c in start)
    assert deg(p._arm_hw(p.start_sim, 0.0)[2]) == pytest.approx(14.0, abs=0.01)


@needs_export
def test_fingers_take_the_profile_time_and_the_model_waits_for_them(tmp_path):
    p, limits, vel = make_policy(tmp_path)
    start = p._clamped_hw(p._arm_hw(p.start_sim, 0.0))
    log = drive(p, 60, start)
    first = next(k for k, c in enumerate(log) if c[5] == 1)                 # the model's first step: asks closure 1.0
    grip = prof().joint_map()["fingers"]["Joint5R"]["grip"]
    closed = next(k for k, c in enumerate(log) if abs(c[3][4] - grip) < 1e-6)
    assert (closed - first) * 0.1 == pytest.approx(2.5, abs=0.11)           # open -> grip in fingers.closing_time_s
    waiting = log[first + 1:closed - 1]
    assert all(c[1] and set(c[2]) <= {"Joint5R", "Joint5L"} and c[5] == 1 for c in waiting)   # paused, model not stepped
    elbow = [c[3][3] for c in log]
    assert max(abs(e - elbow[first - 1]) for e in elbow[first:closed]) < 1e-9   # the arm holds until the fingers arrive
    assert log[-1][5] > 2 and elbow[-1] < elbow[first] - 0.1                # afterwards the model goes on
    assert all(c[3][4] <= grip + 1e-9 for c in log)                         # right finger: never beyond the grip angle
    waited = sum(e["phase"] == "paused" for e in p.trace) * 0.1
    assert waited >= 2.0
    # fingers before arm: in no tick do a finger command and an arm command move together
    cmds = np.array([c[3] for c in log])
    d = np.abs(np.diff(cmds, axis=0))
    assert not ((d[:, 4] > 1e-6) & (d[:, 1:4].max(1) > 1e-6)).any()


@needs_export
def test_without_fingers_before_arm_the_arm_moves_while_the_fingers_close(tmp_path):
    p, *_ = make_policy(tmp_path, profile=prof(fingers__move_before_arm=False))
    log = drive(p, 60, p._clamped_hw(p._arm_hw(p.start_sim, 0.0)))
    d = np.abs(np.diff(np.array([c[3] for c in log]), axis=0))
    assert ((d[:, 4] > 1e-6) & (d[:, 1:4].max(1) > 1e-6)).any()


@needs_export
def test_base_gets_no_motion_while_the_hand_is_closing(tmp_path):
    p, *_ = make_policy(tmp_path, base=(-0.1, 0.3))
    log = drive(p, 40, p._clamped_hw(p._arm_hw(p.start_sim, 0.0)))
    assert all(c[4] == [0.0, 0.0] for c in log)
    moved = [e for e in p.trace if e["phase"] == "run"]
    assert moved and all(e["base_asked"] == [-0.1, 0.3] and e["base_out"] == [0.0, 0.0] for e in moved)
    free = prof(base__still_while_gripping=False)
    p2, *_ = make_policy(tmp_path, profile=free, base=(-0.1, 0.3))
    log2 = drive(p2, 40, p2._clamped_hw(p2._arm_hw(p2.start_sim, 0.0)))
    assert any(abs(c[4][0]) > 0.05 for c in log2)


# ------------------------------------------------------------------ adaptation report
def test_verdict_thresholds():
    th = prof().d["report"]
    assert AR._verdict(th, 10.0)[0] == AR.FITS
    assert AR._verdict(th, 10.0, wait_s=2.1)[0] == AR.ADAPTED
    assert AR._verdict(th, 10.0, wait_s=6.0)[0] == AR.NOFIT
    assert AR._verdict(th, 10.0, start_gap=1.08)[0] == AR.ADAPTED
    assert AR._verdict(th, 10.0, start_gap=21.5)[0] == AR.NOFIT
    assert AR._verdict(th, 10.0, push_s=0.4)[0] == AR.ADAPTED and AR._verdict(th, 10.0, push_s=3.0)[0] == AR.NOFIT
    assert AR._verdict(th, 10.0, changed_s=0.2)[0] == AR.FITS and AR._verdict(th, 10.0, changed_s=7.0)[0] == AR.NOFIT


@needs_export
def test_report_from_a_trace(tmp_path):
    p, limits, vel = make_policy(tmp_path)
    drive(p, 80, prof().joint_map()["home"])
    spec = json.loads((EXPORT / "policy.json").read_text())
    passes = {k: {"worlds": 4, "success": s, "both_fingers_touched": s, "fell": 0, "timeout": 4 - s,
                  "measured_scene": "SUCCESS", "time_to_success_s_measured": 10.0}
              for k, s in (("trained", 4), ("profile", 4), ("table", 3))}
    rep = AR.build(p.trace, prof(), p.jm, limits, vel, spec, "profile", passes, 4)
    j = {it["joint"]: it for it in rep["joints"]}
    assert j["Joint3"]["trained_start_deg"] == pytest.approx(-7.52, abs=0.01) and j["Joint3"]["robot_start_deg"] == 14.0
    assert j["Joint3"]["verdict"] == AR.NOFIT and j["Joint3"]["start_gap_deg"] == pytest.approx(21.52, abs=0.01)
    assert j["Joint5R"]["waited_s"] >= 2.0 and j["Joint5R"]["verdict"] in (AR.ADAPTED, AR.NOFIT)
    assert j["Joint2"]["verdict"] == "not a model joint"
    assert rep["overall"]["verdict"] == AR.NOFIT and any("Joint3" in x for x in rep["retraining"])
    assert not any("Joint5" in x for x in rep["retraining"])              # waited, but within bounds: adapted only
    md = AR.markdown(rep, "test", prof().controller_check(CFG), ["x"])
    assert "model does not fit the robot" in md and "Joint3 lower limit" in md


# ------------------------------------------------------------------ the table and the robot-side player
def test_degree_rows_keep_limits_and_phases():
    lim = [(math.pi / 4, math.pi / 4), (-1.48, 1.48), (rad(14.0), rad(186.0)), (0.16, 3.89), (-0.93, -0.30), (0.30, 0.93)]
    row = lambda t, j3, ph: {"t": t, "sent_Joint1": 0.7854, "sent_Joint2": 0.0, "sent_Joint3": j3, "sent_Joint4": 1.0,
                             "sent_Joint5R": -0.93, "sent_Joint5L": 0.93, "v": -0.1, "w": 0.2, "exp_odom_x": 0.0,
                             "exp_odom_y": 0.0, "exp_odom_yaw_deg": 0.0, "zone": "far", "paused": 0, "phase": ph}
    table, moved, at_limit, over = C2D.degree_rows([row(0.0, 0.2, "start"), row(0.1, 0.25, "approach")], C2D.limits_deg(lim),
                                                   [0.0, 0.12, 0.6, 0.8, 1.5, 1.5], 0.25, 57.29, 0.1)
    assert [r["phase"] for r in table] == ["start", "approach"]
    assert float(table[0]["Joint3_deg"]) == 14.0 and moved["Joint3"]["rows"] == 1          # 11.46 deg: moved to the limit
    assert table[1]["Joint3_deg"] == "14.32" and table[1]["w_degps"] == "11.46"


def test_robot_side_player_is_python38_and_standard_library_only():
    src = (ROOT / "deploy" / "pmc" / "degree_playback_policy.py").read_text()
    tree = ast.parse(src, feature_version=(3, 8))
    mods = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | \
           {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert mods <= {"csv", "math", "os", "time", "pathlib", "patrick_control"}


def test_phase_labels_follow_the_models_state():
    s2r = pytest.importorskip("scene_to_robot")
    r = lambda ph, cl, hold, j4=1.0: {"policy_phase": ph, "closure": cl, "holding": hold, "sent_Joint2": 0.0,
                                      "sent_Joint3": 1.8, "sent_Joint4": j4}
    rows = [r("goto_start", float("nan"), 0), r("run", 0.0, 0), r("run", 0.02, 0),      # 0.02: dither, not closing
            r("run", 0.25, 0), r("paused", 0.25, 0), r("run", 1.0, 1), r("paused", 1.0, 1),  # grasp detected, arm still
            r("paused", 1.0, 1, 1.08), r("run", 1.0, 1, 1.08)]                               # the arm moves: lift
    assert [x["phase"] for x in s2r.label_phases(rows, 0.1)] == ["start", "approach", "approach", "close", "close", "close",
                                                                 "close", "lift", "lift"]
    import degree_playback_policy as dpp
    assert {"close", "lift", "hold"} <= set(dpp.BASE_STILL) and "approach" not in dpp.BASE_STILL
