"""Set-up sheet: where to put everything on the real floor, as tape distances in the robot's frame.

    scripts/py.sh -m realtest sheet SCENE.yaml [--out DIR]       (also written by `realtest generate`)

Frame: origin = the Kobuki centre at the start, +x = the direction the ZED 2 looks ("along the line"), +y = 90 deg
to its left ("to the left"). Writes setup_sheet.md and setup_sheet.png (one printable page: top view + point table).
The cross-check distances let you verify a placed point with a second, independent tape measurement.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from . import scene_io as S
from .scene_io import KOBUKI_R

SENS_NOTE = ("Simulation (docs/REAL_TEACHER_TEST.md): 0.5 cm of bottle error or 0.5 deg of robot heading error was "
             "harmless; 1.5 deg of heading (~3 cm sideways at the bottle) or 1.5 cm of start error cost a quarter of "
             "the grasps, and a missed grasp often knocks the bottle over.")


def sheet_points(sc: dict, lite) -> tuple[dict, list, list]:
    """Robot-frame scene, the points to place [(id, what, x, y)] and the cross-check distances [(a, b, metres)]."""
    try:
        R = S.to_robot_frame(sc)
    except ValueError:                                   # walls not axis-aligned in the robot frame
        R = S.to_robot_frame(dict(S.normalise(sc), room="none"))
    lite.set(R)
    pts = [("O", "Kobuki centre at the start (tape cross)", 0.0, 0.0),
           ("B", "bottle centre", R["bottle"]["x"], R["bottle"]["y"])]
    tp = lite.table_parts()
    t = R["table"]
    if tp["shape"] == 0:
        corners = sorted(tp["poly"], key=lambda p: (round(p[0], 3), -p[1]))
        near, far = sorted(corners[:2], key=lambda p: -p[1]), sorted(corners[2:], key=lambda p: -p[1])
        for nm, p in (("T1", near[0]), ("T2", near[1]), ("T3", far[0]), ("T4", far[1])):
            side = ("near" if nm in ("T1", "T2") else "far") + (" left" if nm in ("T1", "T3") else " right")
            pts.append((nm, f"table corner, {side}", p[0], p[1]))
    else:
        c = t["center"]
        pts.append(("TC", f"table centre ({t['shape']}, " + (f"diameter {t['size'][0]:.2f} m)" if tp["shape"] == 1 else
                    f"{t['size'][0]:.2f} x {t['size'][1]:.2f} m, long axis at {c['yaw_deg']:+.1f} deg)"),
                    c["x"], c["y"]))
        d = math.hypot(c["x"], c["y"])
        if d > 1e-6:                                     # table edge point on the line from the origin to the centre
            ux, uy = c["x"] / d, c["y"] / d
            lo, hi = 0.0, d
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if float(lite.table_sdf_grid([ux * mid], [uy * mid])[0, 0]) > 0:
                    lo = mid
                else:
                    hi = mid
            pts.append(("TE", "table edge, nearest on the line origin -> table centre", ux * hi, uy * hi))
    for op in lite.obstacle_parts():
        k = op["index"]
        o = R["obstacles"][k]
        pts.append((f"K{k + 1}", f"obstacle {k + 1} centre ({o['kind']}" +
                    ("" if o["kind"] in S.ROUND_KINDS else f", turned {o.get('yaw_deg', 0.0):+.1f} deg") +
                    ", " + ", ".join(f"{f} {o[f]:.2f}" for f in S.FIELDS[o["kind"]]) + ")", o["x"], o["y"]))
        r = lite.rects[0, k]
        if o["kind"] not in S.ROUND_KINDS:
            c, s = math.cos(float(r[2])), math.sin(float(r[2]))
            cs = [(float(r[0]) + c * sx * float(r[3]) - s * sy * float(r[4]),
                   float(r[1]) + s * sx * float(r[3]) + c * sy * float(r[4])) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
            cs = sorted(cs, key=lambda p: math.hypot(*p))[:2]
            for j, p in enumerate(cs):
                pts.append((f"K{k + 1}{'ab'[j]}", f"obstacle {k + 1}, footprint corner nearest the robot", p[0], p[1]))
    P = {p[0]: (p[2], p[3]) for p in pts}
    dist = lambda a, b: math.hypot(P[a][0] - P[b][0], P[a][1] - P[b][1])
    checks = [("O", "B", dist("O", "B"))]
    tabs = [k for k in P if k.startswith("T")]
    for k in sorted(tabs, key=lambda k: dist(k, "B"))[:2]:
        checks.append((k, "B", dist(k, "B")))
    for k in tabs:
        checks.append(("O", k, dist("O", k)))
    return R, pts, checks


def write_sheet(sc: dict, out_dir, lite=None, name: str | None = None, tolerance: str | None = None) -> tuple[Path, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .draw import draw_scene, scene_extent
    if lite is None:
        from .lite import LiteScene
        lite = LiteScene()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = name or "scene"
    R, pts, checks = sheet_points(sc, lite)
    h = S.scene_hash(sc)
    # ---------------------------------------------------------------- markdown
    L = [f"# Set-up sheet: {name}", "",
         f"Scene `{h}`. Frame: origin **O** = Kobuki centre at the start (midpoint between the drive wheels), "
         "**+x** = the direction the ZED 2 looks (\"along the line\"), **+y** = 90° to its left. Metres.", "",
         "## Procedure", "",
         "1. Without the robot: tape a cross at **O** and a straight line (tape, string or laser) from **O** along +x, "
         "past the farthest point below.",
         "2. Place each point: walk its *along* distance on the line, then measure *to the left* (negative = right) at "
         "90° with a set square. Put the bottle last.",
         "3. Check the bottle with the cross-check distances (a second tape measurement from another point). "
         "Correct it until all agree within 0.5 cm.",
         f"4. Put the robot on **O**: the Kobuki rim ({KOBUKI_R:.3f} m radius) touches marks at "
         f"(±{KOBUKI_R:.3f}, 0) and (0, ±{KOBUKI_R:.3f}). Turn it until the camera looks exactly along the line "
         "(0.5° = 0.9 cm sideways at 1 m: sight along the arm mount / camera centre to the far end of the line).",
         "5. Remove the line if it could be caught by the wheels; keep the marks.", "",
         "## Points", "", "| id | what | along x | left y | along x from the rim* | straight from O |",
         "|---|---|---:|---:|---:|---:|"]
    for pid, what, x, y in pts:
        rim = f"{x - KOBUKI_R:+.3f}" if pid != "O" and x > KOBUKI_R and abs(y) < 0.3 else ""
        L.append(f"| **{pid}** | {what} | {x:+.3f} | {y:+.3f} | {rim} | {math.hypot(x, y):.3f} |")
    L += ["", "\\* for points close to the line: the along distance measured from the Kobuki's rim on the camera side "
          "(the rim is 0.176 m in front of the centre).", "",
          "## Cross-check distances (straight tape, point to point)", "", "| from | to | metres |", "|---|---|---:|"]
    L += [f"| {a} | {b} | {d:.3f} |" for a, b, d in checks]
    L += ["", "## Accuracy", "", tolerance or SENS_NOTE, ""]
    if R["room"] != "none":
        r = R["room"]
        L += ["## Walls", "", f"x from {r['x_min']:+.2f} to {r['x_max']:+.2f}, y from {r['y_min']:+.2f} to "
              f"{r['y_max']:+.2f} (robot frame).", ""]
    md = out / "setup_sheet.md"
    md.write_text("\n".join(L))
    # ---------------------------------------------------------------- one-page figure
    fig = plt.figure(figsize=(11.7, 8.3))
    ax = fig.add_axes([0.08, 0.08, 0.52, 0.84])
    lite.set(R)
    xl, yl = scene_extent(R, lite, margin=0.4)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.4, alpha=0.5)
    draw_scene(ax, R, lite, ranges=False, dock=False, heading_cone=False, labels=False)
    xmax = max(max(p[2] for p in pts) + 0.3, 1.0)
    ax.plot([0, xmax], [0, 0], color="#d62728", lw=1.2, ls="-.", zorder=9)
    ax.annotate("+x (camera)", (xmax, 0), xytext=(4, 4), textcoords="offset points", color="#d62728", fontsize=8)
    for pid, _, x, y in pts:
        ax.plot([x], [y], "o", ms=4, color="#d62728", zorder=10)
        ax.annotate(pid, (x, y), xytext=(5, 5), textcoords="offset points", fontsize=9, weight="bold", zorder=11)
    ax.set_xlabel("along the line x [m]")
    ax.set_ylabel("to the left y [m]")
    ax.set_title(f"{name}  (scene {h})", fontsize=11)
    tx = fig.add_axes([0.62, 0.05, 0.36, 0.9])
    tx.axis("off")
    lines = ["Robot frame: O = Kobuki centre, +x = camera", "direction, +y = left. Metres.", "",
             f"{'id':5s}{'along x':>9s}{'left y':>9s}{'from O':>9s}"]
    lines += [f"{pid:5s}{x:+9.3f}{y:+9.3f}{math.hypot(x, y):9.3f}" for pid, _, x, y in pts]
    lines += ["", "Cross-checks (straight tape):"] + [f"  {a:>3s} - {b:<4s}{d:7.3f} m" for a, b, d in checks]
    lines += ["", "Bottle within 0.5 cm, heading within 0.5 deg.", "Full list and procedure: setup_sheet.md"]
    tx.text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=9)
    png = out / "setup_sheet.png"
    fig.savefig(png, dpi=110)
    plt.close(fig)
    return md, png


def tolerance_text(report: dict) -> str | None:
    """One paragraph from a replica report's per-world table (deploy/pmc/pmc_replica.py)."""
    pw = report.get("per_world")
    err = report.get("errors_assumed", {})
    if not pw or len(pw) < 2:
        return None
    mode = "pmc_closed"
    no_grasp = report.get("arm") == "virtual" or report.get("fingers_absent")
    # without a usable arm or fingers no grasp can succeed: judge the base by reaching the near zone instead
    good = (lambda o: "reached near" in o) if no_grasp else (lambda o: o == "SUCCESS")
    what = "reached the near zone" if no_grasp else "succeeded"
    ok = [w for w in pw[1:] if good(w.get(mode, ""))]
    bad = [w for w in pw[1:] if not good(w.get(mode, ""))]
    e = lambda w: 100 * math.hypot(w["bottle_along_m"], w["bottle_lateral_m"])
    txt = ("Virtual arm / fingers absent: no grasp is possible, so this is the base's result. " if no_grasp else "")
    txt += (f"This scene in simulation, closed loop, {len(pw) - 1} worlds with set-up errors (bottle σ "
            f"{100 * err.get('bottle_std_m', 0):.1f} cm, start σ {100 * err.get('start_std_m', 0):.1f} cm, heading σ "
            f"{err.get('start_yaw_std_deg', 0):.1f}°, speed ±{100 * err.get('base_gain_err', 0):.0f} %): "
            f"{len(ok)} {what}.")
    if bad and err.get("bottle_std_m", 0) > 0:
        txt += (f" Bottle error of the others: {', '.join(f'{e(w):.1f}' for w in sorted(bad, key=e))} cm; "
                f"largest bottle error that still {what.split()[0]}: {max((e(w) for w in ok), default=0):.1f} cm.")
    return txt + " " + SENS_NOTE


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m realtest sheet", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene")
    ap.add_argument("--out", default=None, help="folder (default: runs/real/<scene>/)")
    a = ap.parse_args(argv)
    sc = S.load(a.scene)
    out = Path(a.out) if a.out else S.RUNS / Path(a.scene).stem
    rep = out / "bundle.json"
    tol = None
    if rep.exists():
        meta = json.loads(rep.read_text())
        r = out / meta["sim_dir"] / "report.json"
        if r.exists():
            tol = tolerance_text(json.loads(r.read_text()))
    md, png = write_sheet(sc, out, name=Path(a.scene).stem, tolerance=tol)
    print(md)
    print(png)
