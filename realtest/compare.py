"""Compare a robot run with the simulated run of the same bundle.

    scripts/py.sh -m realtest compare runs/real/NAME [--log runs/real/NAME/sim_virtual/pmc_....csv] [--all]
        [--notes FILE.yaml]

Logs: pmc_<time>.csv (deploy/pmc/teacher_policy.py, closed loop) and playback_<time>.csv (playback_policy.py) in the
bundle's sim_<arm>/ folder; default the newest one, --all every one. Notes: <log>.notes.yaml next to the log
(notes_template.yaml of the bundle): the outcome and the tape-measured final pose.

What is compared (the behaviour first, then the numbers):
    departure     the direction in which the base leaves a 25 cm circle around the start (robot frame)
    zones         the order of far / gray / near (closed loop; playback plays the simulated zones)
    near pose     base position and camera heading when the near zone starts (the dock)
    path          largest / mean distance of the odometry path to the simulated path (time-free: pauses do not count)
    final pose    last odometry pose vs the simulated one; with a tape-measured final pose also the odometry error
    base follow   Kobuki speed from odometry vs the commanded v, w: gain and delay (rough), next to the same fit
                  on the simulated run
    arm           commanded vs measured Joint2..4 (real-arm mode): largest and RMS lag
Writes compare/<log>.md, .json, .png in the bundle and the table of all runs, runs.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

from . import scene_io as S
from .analysis import (base_follow, departure, expected_track, first, path_deviation, path_length, pose_at, read_csv,
                       robot_track, wrap_deg, zone_sequence)


def find_logs(b: Path) -> list[Path]:
    logs = list(b.glob("sim_*/pmc_*.csv")) + list(b.glob("sim_*/playback_*.csv"))
    return sorted(logs, key=lambda p: p.stat().st_mtime)


def load_notes(log: Path, notes=None) -> dict:
    p = Path(notes) if notes else log.with_suffix(".notes.yaml")
    if not p.exists():
        return {}
    d = yaml.safe_load(p.read_text()) or {}
    d["_file"] = str(p)
    return d


def _rf(sc, pose):
    if pose is None:
        return None
    u, v = S.floor_to_robot(sc, pose["x"], pose["y"])
    return {"along_m": round(u, 4), "left_m": round(v, 4),
            "camera_yaw_deg": round(float(wrap_deg(pose["camera_yaw_deg"] - sc["robot_start"]["camera_yaw_deg"])), 2),
            "t": round(pose["t"], 2)}


def _pose_err(a, b):
    if a is None or b is None:
        return None
    return {"dist_cm": round(100 * math.hypot(a["along_m"] - b["along_m"], a["left_m"] - b["left_m"]), 1),
            "along_cm": round(100 * (a["along_m"] - b["along_m"]), 1), "left_cm": round(100 * (a["left_m"] - b["left_m"]), 1),
            "yaw_deg": round(float(wrap_deg(a["camera_yaw_deg"] - b["camera_yaw_deg"])), 1)}


def compare_one(b: Path, log: Path, notes=None) -> dict:
    meta = json.loads((b / "bundle.json").read_text())
    sc = S.load(b / "scene.yaml")
    flip = bool(meta.get("flip", False))
    cmd_rows = read_csv(b / meta["sim_dir"] / "commands_pmc.csv")
    rows = read_csv(log)
    if not rows:
        raise SystemExit(f"{log}: empty")
    rt = robot_track(rows, sc, flip, commands=cmd_rows)
    et = expected_track(cmd_rows, sc, flip, align="closed" if rt.kind == "closed" else "playback")
    warn = []
    if rt.kind == "closed" and rt.mode and rt.mode != meta["arm"]:
        warn.append(f"the robot ran in arm mode '{rt.mode}', the bundle was simulated with '{meta['arm']}'")
    from .generate import JMAP, PMC, sha
    if sha(JMAP) != meta["joint_map"]["sha"]:
        warn.append("deploy/pmc/joint_map.yaml changed since the bundle was generated (on this PC)")
    if sha(PMC / "patrick_control" / "config.py") != meta["controller"]["config_sha"]:
        warn.append("PatrickMovementControllers config.py changed since the bundle was generated (on this PC)")
    mv = rt.moving
    if not mv.any():
        warn.append("the log never left the start-pose phase (arm did not reach the start pose?)")
    # ---------------------------------------------------------------- behaviour
    dep_r, dep_e = departure(rt, sc), departure(et, sc)
    i_near_r = first([z == "near" for z in rt.zone])
    i_near_e = first([z == "near" for z in et.zone])
    near_r, near_e = _rf(sc, pose_at(rt, i_near_r)), _rf(sc, pose_at(et, i_near_e))
    last_r = len(rt) - 1
    # the simulated row at the robot's last policy step (playback: command row; closed loop: teacher step), so a run
    # cut short by --duration is compared with the same moment of the simulated run
    kk = rt.k[rt.k >= 0]
    i_end_e = len(et) - 1
    if len(kk):
        hit = np.flatnonzero(et.k == kk.max())
        if len(hit):
            i_end_e = int(hit[0])
        elif rt.kind == "playback":
            i_end_e = int(min(kk.max(), len(et) - 1))
    end_r, end_e = _rf(sc, pose_at(rt, last_r)), _rf(sc, pose_at(et, i_end_e))
    dev = path_deviation(rt.xy[mv], et.xy[: i_end_e + 1])
    res = {"log": str(log.relative_to(b)), "kind": rt.kind, "arm_mode_log": rt.mode or meta["arm"],
           "bundle_arm": meta["arm"], "scene_hash": meta["scene_hash"], "warnings": warn,
           "departure_deg": {"robot": dep_r, "sim": dep_e,
                             "diff": None if dep_r is None or dep_e is None else round(float(wrap_deg(dep_r - dep_e)), 1)},
           "zones": {"robot": zone_sequence(rt.zone), "sim": zone_sequence(et.zone)},
           "near_pose": {"robot": near_r, "sim": near_e, "error": _pose_err(near_r, near_e)},
           "final_pose": {"robot_odometry": end_r, "sim": end_e, "error": _pose_err(end_r, end_e)},
           "path": {"deviation_max_cm": round(100 * dev["max_m"], 1), "deviation_mean_cm": round(100 * dev["mean_m"], 1),
                    "sim_to_robot_max_cm": round(100 * dev["max_back_m"], 1),
                    "length_robot_m": round(path_length(rt.xy[mv]), 3), "length_sim_m": round(path_length(et.xy[: i_end_e + 1]), 3)},
           "timing": {"robot_s": round(float(rt.t[mv][-1] - rt.t[mv][0]), 1) if mv.any() else 0.0,
                      "robot_paused_s": round(0.1 * float(rt.paused.sum()), 1),
                      "robot_start_pose_s": round(float(rt.t[mv][0]), 1) if mv.any() else None,
                      "sim_s": round(float(et.t[i_end_e]), 1), "sim_paused_s": round(0.1 * float(et.paused[: i_end_e + 1].sum()), 1),
                      "near_robot_s": near_r["t"] if near_r else None, "near_sim_s": near_e["t"] if near_e else None},
           "base_follow": {"robot": base_follow(rt, flip=flip), "sim": base_follow(et, flip=flip)}}
    res["zones"]["same_order"] = res["zones"]["robot"] == res["zones"]["sim"] if rt.kind == "closed" else None
    # ---------------------------------------------------------------- arm
    if res["arm_mode_log"] == "real" or rt.kind == "playback" and meta["arm"] == "real":
        lag = rt.arm_cmd[mv] - rt.arm_q[mv]
        ok = np.isfinite(lag)
        res["arm"] = {j: {"max_lag_rad": round(float(np.nanmax(np.abs(lag[:, i]))), 3) if ok[:, i].any() else None,
                          "rms_lag_rad": round(float(np.sqrt(np.nanmean(lag[:, i] ** 2))), 3) if ok[:, i].any() else None,
                          "share_over_0.05": round(float(np.nanmean(np.abs(lag[:, i]) > 0.05)), 3) if ok[:, i].any() else None}
                      for i, j in enumerate(("Joint2", "Joint3", "Joint4"))}
    else:
        res["arm"] = "held (virtual-arm mode)"
    ld = rt.extra.get("load")
    if ld is not None and np.isfinite(ld).any():
        res["finger_load_max"] = [round(float(np.nanmax(np.abs(ld[:, i]))), 3) for i in range(2)]
    # ---------------------------------------------------------------- notes
    nt = load_notes(log, notes)
    res["notes"] = {k: v for k, v in nt.items() if k != "_file"}
    res["outcome"] = nt.get("outcome", "not_recorded")
    tape = nt.get("final_pose_tape")
    if isinstance(tape, dict) and all(k in tape for k in ("x", "y")):
        tp = {"along_m": float(tape["x"]), "left_m": float(tape["y"]),
              "camera_yaw_deg": float(tape.get("camera_yaw_deg", end_r["camera_yaw_deg"] if end_r else 0.0))}
        res["final_pose"]["tape"] = tp
        res["final_pose"]["odometry_error"] = _pose_err(end_r, tp)
        res["final_pose"]["tape_vs_sim"] = _pose_err(tp, end_e)
    out = b / "compare"
    out.mkdir(exist_ok=True)
    stem = log.stem
    (out / f"{stem}.json").write_text(json.dumps(res, indent=1, default=float))
    (out / f"{stem}.md").write_text(report_md(b, res))
    plot(b, sc, rt, et, res, out / f"{stem}.png", i_end_e)
    return res


def _f(v, fmt="{:+.1f}", none="–"):
    return none if v is None else fmt.format(v)


def report_md(b, r) -> str:
    d, n, f, p, t = r["departure_deg"], r["near_pose"], r["final_pose"], r["path"], r["timing"]
    L = [f"# {b.name}: robot run `{r['log']}` vs simulation", "",
         f"{r['kind']} run, arm mode {r['arm_mode_log']}; outcome (operator): **{r['outcome']}**.", ""]
    L += [f"- WARNING: {w}" for w in r["warnings"]]
    L += ["", "## Behaviour", "", "| measure | robot | simulation | difference |", "|---|---:|---:|---:|",
          f"| departure direction (0 = along the camera, + left) | {_f(d['robot'])}° | {_f(d['sim'])}° | {_f(d['diff'])}° |"]
    if r["zones"]["same_order"] is not None:
        L.append(f"| zones | {' → '.join(r['zones']['robot']) or '–'} | {' → '.join(r['zones']['sim'])} | "
                 f"{'same order' if r['zones']['same_order'] else 'DIFFERENT'} |")
    for nm, key in (("near-zone pose (dock)", "near_pose"), ("final pose (odometry)", "final_pose")):
        a, s, e = r[key].get("robot") or r[key].get("robot_odometry"), r[key]["sim"], r[key]["error"]
        fmt = lambda q: "–" if q is None else f"{q['along_m']:+.3f}, {q['left_m']:+.3f} m, {q['camera_yaw_deg']:+.1f}°"
        L.append(f"| {nm}: along, left, camera | {fmt(a)} | {fmt(s)} | "
                 + ("–" if e is None else f"{e['dist_cm']:.1f} cm, {e['yaw_deg']:+.1f}°") + " |")
    L += [f"| path: largest / mean distance to the simulated path | | | {p['deviation_max_cm']:.1f} / "
          f"{p['deviation_mean_cm']:.1f} cm |",
          f"| path length | {p['length_robot_m']:.2f} m | {p['length_sim_m']:.2f} m | |",
          f"| time (after the start pose) / paused | {t['robot_s']:.1f} / {t['robot_paused_s']:.1f} s | "
          f"{t['sim_s']:.1f} / {t['sim_paused_s']:.1f} s | |",
          f"| near zone reached at | {_f(t['near_robot_s'], '{:.1f}')} s | {_f(t['near_sim_s'], '{:.1f}')} s | |"]
    if "odometry_error" in f:
        e, e2 = f["odometry_error"], f["tape_vs_sim"]
        L += ["", f"Tape-measured final pose: odometry error {e['dist_cm']:.1f} cm ({e['along_cm']:+.1f} along, "
              f"{e['left_cm']:+.1f} left), {e['yaw_deg']:+.1f}°; tape vs simulation {e2['dist_cm']:.1f} cm, {e2['yaw_deg']:+.1f}°."]
    L += ["", "## Base command following (rough fit from odometry)", "", "| axis | robot gain | robot delay | simulation gain | "
          "simulation delay |", "|---|---:|---:|---:|---:|"]
    for ax in ("v", "w"):
        a, s = (r["base_follow"]["robot"] or {}).get(ax), (r["base_follow"]["sim"] or {}).get(ax)
        g = lambda q: "–" if not q else f"{q['gain']:.2f}"
        dl = lambda q: "–" if not q else f"{q['delay_ticks']} ticks"
        L.append(f"| {ax} | {g(a)} | {dl(a)} | {g(s)} | {dl(s)} |")
    L += ["", "Gain = measured / commanded speed; delay in 0.1 s ticks. Both include the controller's acceleration limit, "
          "so compare the robot with the simulation, not with 1.0.", ""]
    if isinstance(r["arm"], dict):
        L += ["## Arm (commanded − measured)", "", "| joint | largest lag | RMS lag | share of time > 0.05 rad |",
              "|---|---:|---:|---:|"]
        L += [f"| {j} | {_f(v['max_lag_rad'], '{:.3f}')} | {_f(v['rms_lag_rad'], '{:.3f}')} | {_f(v['share_over_0.05'], '{:.0%}')} |"
              for j, v in r["arm"].items()]
    else:
        L += [f"Arm: {r['arm']}."]
    if r.get("notes"):
        L += ["", "## Notes", "", "```yaml", yaml.safe_dump(r["notes"], sort_keys=False).strip(), "```"]
    return "\n".join(L) + "\n"


def plot(b, sc, rt, et, res, path, i_end_e):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .draw import C, draw_path, draw_robot, draw_scene, scene_extent
    from .lite import LiteScene
    lite = LiteScene().set(sc)
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_axes([0.04, 0.07, 0.46, 0.86])
    xl, yl = scene_extent(sc, lite, margin=0.4, path=np.vstack([rt.xy, et.xy]))
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.4, alpha=0.5)
    draw_scene(ax, sc, lite, ranges=False, labels=False)
    draw_path(ax, et.xy[: i_end_e + 1], et.zone[: i_end_e + 1], lw=3.0, alpha=0.45, label="simulation")
    draw_path(ax, rt.xy[rt.moving], color=C["real"], lw=1.6, label="robot odometry")
    for pose, col in ((res["near_pose"]["robot"], C["real"]), (res["near_pose"]["sim"], C["near"])):
        if pose:
            x, y = S.robot_to_floor(sc, pose["along_m"], pose["left_m"])
            draw_robot(ax, x, y, math.radians(pose["camera_yaw_deg"] + sc["robot_start"]["camera_yaw_deg"]),
                       color=col, alpha=0.5, footprint=False)
    tp = res["final_pose"].get("tape")
    if tp:
        x, y = S.robot_to_floor(sc, tp["along_m"], tp["left_m"])
        draw_robot(ax, x, y, math.radians(tp["camera_yaw_deg"] + sc["robot_start"]["camera_yaw_deg"]),
                   color="#c2185b", alpha=0.8, footprint=False, label="tape (end)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"{b.name}: {res['log']} ({res['kind']}, outcome {res['outcome']})", fontsize=10)
    # commands by alignment index
    a1 = fig.add_axes([0.56, 0.71, 0.41, 0.22])
    a2 = fig.add_axes([0.56, 0.41, 0.41, 0.22], sharex=a1)
    a3 = fig.add_axes([0.56, 0.08, 0.41, 0.24])
    se, sr = et.k >= 0, rt.k >= 0
    for axx, key, nm in ((a1, "v", "v [m/s]"), (a2, "w", "w [rad/s]")):
        axx.plot(et.k[se], getattr(et, key)[se], color=C["far"], lw=2.2, alpha=0.6, label="simulation")
        axx.plot(rt.k[sr], getattr(rt, key)[sr], color=C["real"], lw=1.0, label="robot (commanded)")
        axx.set_ylabel(nm)
        axx.grid(True, lw=0.4, alpha=0.5)
    a1.legend(fontsize=8, loc="best")
    a1.set_xlim(-3, 1.05 * max(int(rt.k.max()) if sr.any() else 0, 20) + 3)
    a2.set_xlabel("teacher step" if res["kind"] == "closed" else "command row")
    if isinstance(res["arm"], dict):
        for i, j in enumerate(("Joint2", "Joint3", "Joint4")):
            a3.plot(rt.t, rt.arm_cmd[:, i] - rt.arm_q[:, i], lw=1.0, label=j)
        a3.set_ylabel("arm lag [rad]")
        a3.legend(fontsize=8)
    else:
        from .analysis import point_to_polyline
        d = [100 * point_to_polyline(p, et.xy[: i_end_e + 1]) for p in rt.xy]
        a3.plot(rt.t, d, color=C["real"], lw=1.0)
        a3.set_ylabel("distance to the\nsimulated path [cm]")
    a3.set_xlabel("robot time [s]")
    a3.grid(True, lw=0.4, alpha=0.5)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def write_runs_table(b: Path) -> Path:
    rows = []
    for j in sorted((b / "compare").glob("*.json")):
        r = json.loads(j.read_text())
        ne, fe = r["near_pose"]["error"] or {}, r["final_pose"]["error"] or {}
        oe = r["final_pose"].get("odometry_error") or {}
        rows.append({"log": r["log"], "kind": r["kind"], "arm": r["arm_mode_log"], "outcome": r["outcome"],
                     "departure_diff_deg": r["departure_deg"]["diff"], "zones_same": r["zones"]["same_order"],
                     "near_err_cm": ne.get("dist_cm"), "near_err_deg": ne.get("yaw_deg"),
                     "path_max_cm": r["path"]["deviation_max_cm"], "final_err_cm": fe.get("dist_cm"),
                     "odometry_err_cm": oe.get("dist_cm"), "robot_s": r["timing"]["robot_s"],
                     "paused_s": r["timing"]["robot_paused_s"]})
    p = b / "runs.csv"
    if rows:
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m realtest compare", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", help="runs/real/NAME")
    ap.add_argument("--log", default=None)
    ap.add_argument("--all", action="store_true", help="every log of the bundle")
    ap.add_argument("--notes", default=None)
    a = ap.parse_args(argv)
    b = Path(a.bundle)
    if not (b / "bundle.json").exists():
        raise SystemExit(f"{b}: not a realtest bundle (python -m realtest generate first)")
    logs = [Path(a.log)] if a.log else find_logs(b)
    if not logs:
        raise SystemExit(f"no robot logs in {b}/sim_*/ (pmc_*.csv, playback_*.csv)")
    if not a.all and not a.log:
        logs = logs[-1:]
    for log in logs:
        r = compare_one(b, log.resolve() if log.is_absolute() else (Path.cwd() / log).resolve(), a.notes)
        print((b / "compare" / f"{log.stem}.md").read_text())
        print(b / "compare" / f"{log.stem}.png")
    print(write_runs_table(b))
    from .suite import write_index
    print(write_index())
