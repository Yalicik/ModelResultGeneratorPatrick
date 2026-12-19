"""Simulated teacher run (commands_pmc.csv, radians) -> a degree table for the real robot.

    python3 deploy/pmc/commands_to_degrees.py runs/real/<scene>/sim/commands_pmc.csv [--out commands_deg.csv]
        [--stop-after-hold 5.0]

Input: commands_pmc.csv of deploy/pmc/pmc_replica.py (world 0 = the scene as measured, the teacher in closed loop
through PatrickMovementControllers' safety layer). Its `sent_Joint*` columns are the joint goals the controller
streams to the arm each 0.1 s, in radians: already inside config.JOINT_LIMITS and within config.JOINT_MAX_VEL per tick.

Output (one row per 0.1 s):
    t_s                                   time from the start
    Joint1_deg .. Joint5L_deg             ABSOLUTE joint angles in degrees (controller convention, order of config.py)
    v_mps, w_degps                        Kobuki command: m/s (+ = toward the bumper, - = toward the camera / arm side)
                                          and deg/s (+ = left, counter-clockwise seen from above)
    exp_x_m, exp_y_m, exp_yaw_deg         expected Kobuki odometry (base_pose of the controller) at that time
    zone, paused                          the teacher's zone (far / gray / near) and whether it waited for the arm
Limits: every joint value is clamped to the controller's limit (in degrees, rounded toward the inside), v and w to
BASE_MAX_V / BASE_MAX_W. The script reports every value it had to move, and the time each joint spends at a limit.
Also writes <out>.meta.json (limits in degrees, counts, source file).

--close-seconds S: MANUAL OVERRIDE, not the model's run. It re-times the grasp after the simulation (see
grasp_sequence()). The normal path since 2026-12-16 is deploy/pmc/scene_to_robot.py: the robot profile
(configs/robot_profile_patrick.yaml) is applied while the model runs, so slow fingers and "lift after the grasp" are
in the recorded run and nothing is re-timed. A table made with --close-seconds says so in its meta file.

--stop-after-hold S: the simulated run goes on until its time-out. The table ends S seconds after the approach is
over: the hand is at the grasp point (teacher's near zone, reach <= 1 cm) and the base has stopped; for those S
seconds the last pose is held (the teacher's moves while it waits for a grasp are not replayed). If the run never
gets there: S seconds after the last tick with a base command or with a joint more than --settle-deg away from its
final angle. --stop-after-hold -1 keeps every row.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

JOINTS = ("Joint1", "Joint2", "Joint3", "Joint4", "Joint5R", "Joint5L")
PMC = Path.home() / "Desktop" / "PatrickMovementControllers"
# PatrickMovementControllers config.py (2026-12-14), used only if the folder is not there
DEFAULT_LIMITS = [(math.pi / 4, math.pi / 4), (-1.48, 1.48), (1.53, 3.28), (0.16, 3.89), (-0.93, -0.30), (0.30, 0.93)]
DEFAULT_MAX_VEL = [0.0, 0.12, 0.6, 0.8, 1.5, 1.5]
DEFAULT_BASE = (0.25, 1.0)
DEC = 2                                   # decimals of the degree columns


def controller_config():
    if PMC.exists():
        sys.path.insert(0, str(PMC))
        try:
            from patrick_control import config
            return ([tuple(x) for x in config.JOINT_LIMITS], list(config.JOINT_MAX_VEL),
                    (config.BASE_MAX_V, config.BASE_MAX_W), str(PMC / "patrick_control" / "config.py"))
        except ImportError:
            pass
    return DEFAULT_LIMITS, DEFAULT_MAX_VEL, DEFAULT_BASE, "built-in defaults (2026-12-14)"


def limits_deg(limits):
    """Limits in degrees, rounded toward the inside so a rounded table value can never lie outside a limit."""
    k = 10 ** DEC
    out = []
    for lo, hi in limits:
        lo_d, hi_d = math.ceil(math.degrees(lo) * k - 1e-9) / k, math.floor(math.degrees(hi) * k + 1e-9) / k
        if lo_d > hi_d:                   # a pinned joint (Joint1): one value
            lo_d = hi_d = round(math.degrees(lo), DEC)
        out.append((lo_d, hi_d))
    return out


def grasp_sequence(rows, period, a):
    """Re-time the grasp of a run with working fingers (--close-seconds > 0). The model closes the fingers in about
    0.5 s and starts lifting while they close. Here the approach is kept as the model did it, and then, with the arm
    and the base standing still at the pose where the model began to close:
        align   base may still correct its pose (player's tracking), fingers open
        close   fingers go linearly from open to the model's closed target in --close-seconds
        settle  nothing moves
        lift    Joint2..4 go smoothly (S-curve) to the model's final pose (the lifted bottle) in --lift-seconds
        hold    final pose
    Rows get a `phase`; from `close` on the player keeps the base stopped. Returns (rows, summary)."""
    fj = ("sent_Joint5R", "sent_Joint5L")
    f_open = [float(rows[0][n]) for n in fj]
    f_closed = [float(rows[-1][n]) for n in fj]
    frac = lambda r: sum((float(r[n]) - o) / (c - o) for n, o, c in zip(fj, f_open, f_closed)) / 2
    if abs(f_closed[0] - f_open[0]) < 0.1:
        raise SystemExit("--close-seconds: the fingers do not close in this run (simulate without --fingers-absent)")
    k_close = max(k for k in range(1, len(rows)) if frac(rows[k - 1]) < 0.1 <= frac(rows[k]))   # last sustained start
    k0 = k_close - 1                                                 # last approach row: the grasp pose
    grasp, final = rows[k0], rows[-1]
    arm = ("sent_Joint2", "sent_Joint3", "sent_Joint4")
    out = [dict(r, phase="approach") for r in rows[:k0 + 1]]
    for r in out:                                                    # fingers stay open during the approach
        r.update({n: f"{o:.5f}" for n, o in zip(fj, f_open)})
    t = float(grasp["t"])

    def add(phase, seconds, fn):
        nonlocal t
        n = int(round(seconds / period))
        for i in range(1, n + 1):
            t = round(t + period, 2)
            r = dict(grasp, t=str(t), v="0.0", w="0.0", phase=phase, zone="near", paused="0")
            r.update({n_: f"{o:.5f}" for n_, o in zip(fj, f_open)})
            r.update(fn(i / n))
            out.append(r)
    closed = {n: f"{c:.5f}" for n, c in zip(fj, f_closed)}
    add("align", a.align_seconds, lambda u: {})
    add("close", a.close_seconds, lambda u: {n: f"{o + u * (c - o):.5f}" for n, o, c in zip(fj, f_open, f_closed)})
    add("settle", a.settle_seconds, lambda u: closed)
    sc = lambda u: (1 - math.cos(math.pi * u)) / 2
    add("lift", a.lift_seconds, lambda u: {**closed, **{n: f"{float(grasp[n]) + sc(u) * (float(final[n]) - float(grasp[n])):.5f}"
                                                        for n in arm}})
    add("hold", a.hold_seconds, lambda u: {**closed, **{n: final[n] for n in arm}})
    info = {"grasp_pose_row_t_s": float(grasp["t"]), "model_close_start_t_s": float(rows[k_close]["t"]),
            "phases_s": {"align": a.align_seconds, "close": a.close_seconds, "settle": a.settle_seconds,
                         "lift": a.lift_seconds, "hold": a.hold_seconds},
            "finger_open_deg": [round(math.degrees(x), 2) for x in f_open],
            "finger_closed_deg": [round(math.degrees(x), 2) for x in f_closed],
            "grasp_pose_deg": {n[5:]: round(math.degrees(float(grasp[n])), 2) for n in arm},
            "lifted_pose_deg": {n[5:]: round(math.degrees(float(final[n])), 2) for n in arm}}
    return out, info


def degree_rows(src_rows, lim_d, max_vel, vmax, wmax_d, period):
    """Rows of a simulated run (radians: sent_Joint*, v, w, exp_odom_*) -> rows of the degree table.
    lim_d: limits in degrees per joint (limits_deg), max_vel: rad/s per joint, vmax m/s, wmax_d deg/s.
    A row's `phase` is copied if the source rows have one. Returns (table, moved, at_limit, speed_over):
    values that had to be moved to a limit, rows at a limit, largest step above the speed cap (deg)."""
    moved = {n: {"rows": 0, "max_deg": 0.0} for n in (*JOINTS, "v", "w")}
    at_limit = {n: {"lower": 0, "upper": 0} for n in JOINTS}
    speed_over = {n: 0.0 for n in JOINTS}
    table, prev = [], None
    with_phase = "phase" in src_rows[0]
    for r in src_rows:
        o = {"t_s": f"{float(r['t']):.1f}"}
        vals = []
        for i, n in enumerate(JOINTS):
            raw = math.degrees(float(r[f"sent_{n}"]))
            lo, hi = lim_d[i]
            val = round(min(max(raw, lo), hi), DEC)
            if abs(val - raw) > 1.5 * 10 ** -DEC:                 # more than rounding: the value was outside a limit
                moved[n]["rows"] += 1
                moved[n]["max_deg"] = max(moved[n]["max_deg"], abs(val - raw))
            if lo < hi:
                at_limit[n]["lower"] += int(val <= lo + 1e-9)
                at_limit[n]["upper"] += int(val >= hi - 1e-9)
            vals.append(val)
            o[f"{n}_deg"] = f"{val:.{DEC}f}"
        if prev is not None:
            for i, n in enumerate(JOINTS):
                cap = math.degrees(max_vel[i]) * period
                speed_over[n] = max(speed_over[n], abs(vals[i] - prev[i]) - cap)
        prev = vals
        v, w = float(r["v"]), math.degrees(float(r["w"]))
        v_c, w_c = min(max(v, -vmax), vmax), min(max(w, -wmax_d), wmax_d)
        for n, x, y in (("v", v, v_c), ("w", w, w_c)):
            if abs(x - y) > 1e-9:
                moved[n]["rows"] += 1
                moved[n]["max_deg"] = max(moved[n]["max_deg"], abs(x - y))
        o.update(v_mps=f"{v_c:.4f}", w_degps=f"{w_c:.2f}", exp_x_m=r["exp_odom_x"], exp_y_m=r["exp_odom_y"],
                 exp_yaw_deg=r["exp_odom_yaw_deg"], zone=r.get("zone", ""), paused=r.get("paused", ""))
        if with_phase:
            o["phase"] = r["phase"]
        table.append(o)
    return table, moved, at_limit, speed_over


def write_table(table, out):
    with open(out, "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w_.writeheader()
        w_.writerows(table)


def limit_table_text(table, lim_d, at_limit, moved, period):
    """The per-joint summary printed after a table is written; asserts that every value is inside its limit."""
    lines = [f"{'joint':8s} {'limit [deg]':>20s} {'table min':>10s} {'table max':>10s} {'at lower':>9s} {'at upper':>9s} "
             f"{'moved to limit':>15s}"]
    for i, n in enumerate(JOINTS):
        col = [float(t[f"{n}_deg"]) for t in table]
        lo, hi = lim_d[i]
        assert lo - 1e-9 <= min(col) and max(col) <= hi + 1e-9, f"{n} outside its limit"
        lines.append(f"{n:8s} {f'{lo:.2f} .. {hi:.2f}':>20s} {min(col):10.2f} {max(col):10.2f} "
                     f"{at_limit[n]['lower'] * period:8.1f}s {at_limit[n]['upper'] * period:8.1f}s "
                     f"{moved[n]['rows']:9d} rows")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("commands")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stop-after-hold", type=float, default=5.0)
    ap.add_argument("--settle-deg", type=float, default=1.0)
    ap.add_argument("--close-seconds", type=float, default=0.0,
                    help="> 0: grasp sequence (see grasp_sequence): stand still, close the fingers in this time, then lift")
    ap.add_argument("--align-seconds", type=float, default=1.0)
    ap.add_argument("--settle-seconds", type=float, default=0.5)
    ap.add_argument("--lift-seconds", type=float, default=2.0)
    ap.add_argument("--hold-seconds", type=float, default=2.0)
    a = ap.parse_args()
    src = Path(a.commands)
    out = Path(a.out) if a.out else src.parent.parent / "commands_deg.csv"
    rows = list(csv.DictReader(open(src)))
    limits, max_vel, (vmax, wmax), cfg_src = controller_config()
    lim_d = limits_deg(limits)
    wmax_d = math.floor(math.degrees(wmax) * 10 ** DEC) / 10 ** DEC
    period = float(rows[1]["t"]) - float(rows[0]["t"])
    n_source, grasp_info = len(rows), None
    if a.close_seconds > 0:
        print("WARNING: --close-seconds is a MANUAL OVERRIDE: the grasp is re-timed after the run. Use "
              "deploy/pmc/scene_to_robot.py for a table that is the model's own run on the robot profile.")
        rows, grasp_info = grasp_sequence(rows, period, a)
        a.stop_after_hold = -1.0                      # the sequence is the whole table

    # cut the standing tail: last tick with a base command or a joint still away from its final angle
    final = [math.degrees(float(rows[-1][f"sent_{n}"])) for n in JOINTS]
    last = 0
    for k in range(len(rows)):
        away = max(abs(math.degrees(float(rows[k][f"sent_{n}"])) - f) for n, f in zip(JOINTS, final))
        if away > a.settle_deg or abs(float(rows[k]["v"])) > 1e-4 or abs(float(rows[k]["w"])) > 1e-4:
            last = k
    # if the hand reached the grasp point (near zone): the run is over once the base has stopped there; what follows
    # is the teacher waiting for a grasp (small arm corrections), which is not part of the approach
    def _reached(r):
        try:
            return r.get("zone") == "near" and float(r.get("reach_cm", "nan")) <= 1.0
        except ValueError:
            return False
    near = next((k for k, r in enumerate(rows) if _reached(r)), None)
    cut_rule = "settled"
    if near is not None:
        base_last = max([k for k, r in enumerate(rows) if abs(float(r["v"])) > 1e-4 or abs(float(r["w"])) > 1e-4] or [0])
        last, cut_rule = max(near, base_last), "hand at the grasp point (near zone) and base stopped"
    n_keep = len(rows) if a.stop_after_hold < 0 else min(len(rows), last + 1 + int(round(a.stop_after_hold / period)))
    settled_s = round((last + 1) * period, 1)

    src_rows = rows[:n_keep]
    if near is not None and a.stop_after_hold >= 0:
        # after the reach the robot HOLDS the pose of that tick (base stopped) instead of replaying what the teacher
        # does while it waits for a grasp
        hold_row = dict(rows[last], v="0.0", w="0.0")
        src_rows = rows[:last + 1] + [dict(hold_row, t=str(round(float(rows[last]["t"]) + (k + 1) * period, 2)))
                                      for k in range(int(round(a.stop_after_hold / period)))]
        cut_rule += "; then the pose is held"
    table, moved, at_limit, speed_over = degree_rows(src_rows, lim_d, max_vel, vmax, wmax_d, period)
    write_table(table, out)

    src_meta = src.with_suffix(".meta.json")
    meta = {"source": str(src.resolve()), "controller_config": cfg_src, "rate_hz": round(1 / period, 3),
            "rows": len(table), "duration_s": round(len(table) * period, 1),
            "rows_in_source": n_source,
            "manual_override": ("--close-seconds: the grasp was re-timed AFTER the simulated run (not the model's own "
                                "timing)") if grasp_info else None,
            "grasp_sequence": grasp_info, "robot_settled_at_s": settled_s, "end_rule": cut_rule, "hold_after_settling_s": a.stop_after_hold,
            "settle_deg": a.settle_deg,
            "joint_order": list(JOINTS),
            "limits_deg": {n: list(l) for n, l in zip(JOINTS, lim_d)},
            "max_speed_degps": {n: round(math.degrees(v), 2) for n, v in zip(JOINTS, max_vel)},
            "base_limits": {"v_mps": vmax, "w_degps": wmax_d},
            "values_moved_to_a_limit": moved, "rows_at_limit": at_limit,
            "largest_step_over_speed_cap_deg": {n: round(max(v, 0.0), 3) for n, v in speed_over.items()},
            "first_row_deg": [float(table[0][f"{n}_deg"]) for n in JOINTS],
            "last_row_deg": [float(table[-1][f"{n}_deg"]) for n in JOINTS],
            "replica": json.loads(src_meta.read_text()) if src_meta.exists() else None}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))

    print(f"{out}: {len(table)} rows, {meta['duration_s']} s (source {n_source} rows; end: {"grasp sequence" if grasp_info else cut_rule} at {settled_s} s; "
          f"limits from {cfg_src})")
    print(limit_table_text(table, lim_d, at_limit, moved, period))
    vs, ws = [float(t["v_mps"]) for t in table], [float(t["w_degps"]) for t in table]
    print(f"v {min(vs):+.3f} .. {max(vs):+.3f} m/s (limit +-{vmax}), moved {moved['v']['rows']} rows | "
          f"w {min(ws):+.1f} .. {max(ws):+.1f} deg/s (limit +-{wmax_d}), moved {moved['w']['rows']} rows")


if __name__ == "__main__":
    main()
