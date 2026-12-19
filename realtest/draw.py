"""Top-view drawing of a scene with matplotlib (editor, set-up sheet, expected run, robot-run comparison)."""
from __future__ import annotations

import math

import numpy as np
from matplotlib.patches import Circle, FancyArrow, Polygon, Rectangle, Wedge

from .scene_io import BOTTLE_R, FOOTPRINT_R, KOBUKI_R

C = {"table": "#dcc7a1", "table_e": "#8c6d46", "low": "#c4c4c4", "tall": "#808080", "obst_e": "#404040",
     "bottle": "#1f6fb4", "robot": "#2a9d3a", "dock": "#8e5bb5", "range": "#2a9d3a", "wall": "#444444",
     "far": "#1f77b4", "gray": "#ff8c1a", "near": "#d62728", "real": "#111111", "sel": "#e8b100"}
ZONE_COLORS = {"far": C["far"], "gray": C["gray"], "near": C["near"]}


def draw_robot(ax, x, y, cam_yaw, color=C["robot"], alpha=1.0, footprint=True, label=None, z=5, handle=False):
    """Kobuki body, the conservative footprint circle, and the camera direction (arrow)."""
    ax.add_patch(Circle((x, y), KOBUKI_R, fc=color, ec=color, alpha=0.18 * alpha, zorder=z))
    ax.add_patch(Circle((x, y), KOBUKI_R, fill=False, ec=color, lw=1.6, alpha=alpha, zorder=z))
    if footprint:
        ax.add_patch(Circle((x, y), FOOTPRINT_R, fill=False, ec=color, lw=0.8, ls="--", alpha=0.6 * alpha, zorder=z))
    L = 0.32
    ax.add_patch(FancyArrow(x, y, L * math.cos(cam_yaw), L * math.sin(cam_yaw), width=0.018, head_width=0.07,
                            head_length=0.07, length_includes_head=True, color=color, alpha=alpha, zorder=z + 1))
    if handle:
        hx, hy = x + 0.42 * math.cos(cam_yaw), y + 0.42 * math.sin(cam_yaw)
        ax.add_patch(Circle((hx, hy), 0.035, fc="white", ec=color, lw=1.6, zorder=z + 2))
    if label:
        ax.text(x, y - FOOTPRINT_R - 0.05, label, ha="center", va="top", fontsize=8, color=color, alpha=alpha, zorder=z)


def heading_handle(sc):
    r = sc["robot_start"]
    a = math.radians(r["camera_yaw_deg"])
    return r["x"] + 0.42 * math.cos(a), r["y"] + 0.42 * math.sin(a)


def draw_scene(ax, sc, lite, selected=None, ranges=True, dock=True, heading_cone=True, handle=False, labels=True):
    """Everything in the scene's floor frame. lite: realtest.lite.LiteScene already set() to sc."""
    # walls
    if sc["room"] != "none":
        R = sc["room"]
        ax.add_patch(Rectangle((R["x_min"], R["y_min"]), R["x_max"] - R["x_min"], R["y_max"] - R["y_min"], fill=False,
                               ec=C["wall"], lw=4, zorder=1))
    # trained start-distance band (0.6 .. 3.5 m from the table edge)
    if ranges:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        xs, ys = np.linspace(x0, x1, 160), np.linspace(y0, y1, 160)
        try:
            Z = lite.table_sdf_grid(xs, ys)
            from .lite import TRAINED
            cs = ax.contour(xs, ys, Z, levels=list(TRAINED["start_dist"]), colors=C["range"], linestyles="--",
                            linewidths=0.8, alpha=0.45, zorder=0)
            if labels:
                ax.clabel(cs, fmt={TRAINED["start_dist"][0]: "start >= 0.6 m", TRAINED["start_dist"][1]: "start <= 3.5 m"},
                          fontsize=7, inline=True)
        except Exception:
            pass
    # table
    tp = lite.table_parts()
    sel = selected == "table"
    ax.add_patch(Polygon(tp["poly"], closed=True, fc=C["table"], ec=C["sel"] if sel else C["table_e"],
                         lw=2.5 if sel else 1.2, zorder=2))
    for lx, ly, lr in tp["legs"]:
        ax.add_patch(Rectangle((lx - lr, ly - lr), 2 * lr, 2 * lr, fc=C["table_e"], ec="none", alpha=0.5, zorder=2))
    if labels:
        c = sc["table"]["center"]
        ax.text(c["x"], c["y"], f"table\ntop {sc['table']['top_height']:.2f} m", ha="center", va="center", fontsize=7,
                color=C["table_e"], zorder=3)
    # obstacles
    for op in lite.obstacle_parts():
        sel = selected == ("obst", op["index"])
        fc = C["tall"] if op["tall"] else C["low"]
        ec = C["sel"] if sel else C["obst_e"]
        for corners in op["boxes"]:
            ax.add_patch(Polygon(corners, closed=True, fc=fc, ec=ec, lw=2.0 if sel else 0.6, alpha=0.85, zorder=3))
        for dx, dy, r in op["discs"]:
            ax.add_patch(Circle((dx, dy), r, fc=fc, ec=ec, lw=2.0 if sel else 0.6, alpha=0.85, zorder=3))
        if labels:
            o = sc["obstacles"][_scene_index(sc, lite, op["index"])]
            ax.text(o["x"], o["y"], f"{op['index'] + 1}", ha="center", va="center", fontsize=8, weight="bold",
                    color="white" if op["tall"] else "black", zorder=4)
    # dock and pre-dock
    if dock:
        dx, dy, dyaw = lite.dock()
        px, py = lite.pre_dock()
        ax.plot([px, dx], [py, dy], ls=":", color=C["dock"], lw=1.2, zorder=4)
        ax.plot([px], [py], marker="x", color=C["dock"], ms=7, zorder=4)
        draw_robot(ax, dx, dy, dyaw, color=C["dock"], alpha=0.55, footprint=False, label="dock" if labels else None, z=4)
    # robot start
    r = sc["robot_start"]
    a = math.radians(r["camera_yaw_deg"])
    if heading_cone:
        from .lite import TRAINED
        h = TRAINED["heading_off_deg"]
        ax.add_patch(Wedge((r["x"], r["y"]), 0.9, math.degrees(a) - h, math.degrees(a) + h, fc=C["robot"], ec="none",
                           alpha=0.07, zorder=1))
    draw_robot(ax, r["x"], r["y"], a, color=C["sel"] if selected == "robot" else C["robot"],
               label="start" if labels else None, handle=handle)
    # bottle
    b = sc["bottle"]
    sel = selected == "bottle"
    ax.add_patch(Circle((b["x"], b["y"]), BOTTLE_R, fc=C["bottle"], ec=C["sel"] if sel else "white",
                        lw=2.0 if sel else 0.8, zorder=6))
    ax.plot([b["x"]], [b["y"]], marker="+", color="white", ms=6, zorder=7)


def _scene_index(sc, lite, k):
    """Slot k of the layout is obstacle k of the scene file (teacher_scene.obstacle_rows keeps the order)."""
    return k


def draw_path(ax, xy, zones=None, color=None, lw=2.0, label=None, z=8, alpha=1.0):
    """Path (n, 2); with zones (n,) strings, each segment is coloured by its zone."""
    xy = np.asarray(xy, float)
    if len(xy) < 2:
        return
    if zones is None:
        ax.plot(xy[:, 0], xy[:, 1], color=color or C["real"], lw=lw, label=label, zorder=z, alpha=alpha)
        return
    zones = list(zones)
    start = 0
    for i in range(1, len(xy) + 1):
        if i == len(xy) or zones[i] != zones[start]:
            seg = xy[max(start - 1, 0):i]
            ax.plot(seg[:, 0], seg[:, 1], color=ZONE_COLORS.get(zones[start], "#999999"), lw=lw, zorder=z,
                    alpha=alpha, solid_capstyle="round")
            start = i
    if label:
        ax.plot([], [], color=C["far"], lw=lw, label=f"{label}: far")
        ax.plot([], [], color=C["gray"], lw=lw, label=f"{label}: gray")
        ax.plot([], [], color=C["near"], lw=lw, label=f"{label}: near")


def scene_extent(sc, lite, margin=0.5, path=None):
    pts = [(sc["robot_start"]["x"], sc["robot_start"]["y"]), (sc["bottle"]["x"], sc["bottle"]["y"])]
    pts += lite.table_parts()["poly"]
    for op in lite.obstacle_parts():
        for b in op["boxes"]:
            pts += b
        pts += [(x, y) for x, y, _ in op["discs"]]
    if sc["room"] != "none":
        R = sc["room"]
        pts += [(R["x_min"], R["y_min"]), (R["x_max"], R["y_max"])]
    if path is not None and len(path):
        pts += [tuple(p) for p in np.asarray(path)]
    P = np.array(pts, float)
    lo, hi = P.min(0) - margin, P.max(0) + margin
    c, half = (lo + hi) / 2, max(hi - lo) / 2
    return (c[0] - half, c[0] + half), (c[1] - half, c[1] + half)


def odom_to_floor(sc, odom_xy, flip=False):
    """Odometry points of the start (model base frame: +x = bumper side; with flip the Kobuki's own frame is the
    camera side, so rotate by 180 deg first) -> the scene's floor frame."""
    p = np.asarray(odom_xy, float).reshape(-1, 2)
    if flip:
        p = -p
    r = sc["robot_start"]
    yaw = math.radians(r["camera_yaw_deg"]) + math.pi          # model base +x heading at the start
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([r["x"] + c * p[:, 0] - s * p[:, 1], r["y"] + s * p[:, 0] + c * p[:, 1]], -1)


def odom_yaw_to_floor_cam(sc, odom_yaw_deg):
    """Odometry heading (deg, rotation since the start; the same in any body frame) -> camera heading in the floor
    frame (deg)."""
    a = np.asarray(odom_yaw_deg, float)
    return (a + sc["robot_start"]["camera_yaw_deg"] + 180.0) % 360.0 - 180.0
