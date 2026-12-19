"""Runs as tracks in the scene's floor frame: the simulated run (commands_pmc.csv of deploy/pmc/pmc_replica.py) and
the robot's logs (pmc_*.csv of deploy/pmc/teacher_policy.py = closed loop, playback_*.csv of playback_policy.py).

Odometry in all three files is relative to the start. Simulated: the model base frame (+x = Kobuki bumper side in the
CAD mount). Robot: the Kobuki's own odometry (+x = Kobuki forward). Without kobuki_mount.flip both are the bumper side;
with flip the Kobuki's forward is the camera side and its odometry is turned by 180 deg (draw.odom_to_floor).

Alignment index k: closed loop = the teacher's step (simulated rows with a zone and not paused; robot rows in phase
'run'); playback = the command row.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .draw import odom_to_floor, odom_yaw_to_floor_cam


def read_csv(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fnum(v, default=float("nan")):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


@dataclass
class Track:
    kind: str                     # expected | closed | playback
    t: np.ndarray                 # s since the first row
    xy: np.ndarray                # (n, 2) floor frame
    cam: np.ndarray               # (n,) camera heading in the floor frame, deg
    zone: list                    # (n,) far / gray / near / ''
    k: np.ndarray                 # (n,) alignment index, -1 = not a policy step (start pose, paused)
    moving: np.ndarray            # (n,) bool: rows after the start-pose phase
    v: np.ndarray                 # commanded Kobuki v, w (policy output)
    w: np.ndarray
    arm_cmd: np.ndarray           # (n, 3) Joint2..4 targets (hardware)
    arm_q: np.ndarray             # (n, 3) Joint2..4 measured (robot) / sent after the safety layer (simulated)
    paused: np.ndarray
    mode: str = ""                # virtual | real (closed loop only)
    extra: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.t)


ARM = ("Joint2", "Joint3", "Joint4")


def expected_track(rows, sc, flip=False, align="closed") -> Track:
    n = len(rows)
    od = np.array([[fnum(r["exp_odom_x"]), fnum(r["exp_odom_y"])] for r in rows]).reshape(n, 2)
    zone = [r.get("zone", "") or "" for r in rows]
    paused = np.array([int(fnum(r.get("paused", 0), 0)) for r in rows])
    step = np.array([z != "" and p == 0 for z, p in zip(zone, paused)])
    if align == "closed":
        k = np.where(step, np.cumsum(step) - 1, -1)
    else:
        k = np.arange(n)
    return Track("expected", np.array([fnum(r["t"]) for r in rows]), odom_to_floor(sc, od, flip),
                 odom_yaw_to_floor_cam(sc, [fnum(r["exp_odom_yaw_deg"]) for r in rows]), zone, k,
                 np.array([z != "" for z in zone]) | (np.arange(n) > 0),
                 np.array([fnum(r["v"]) for r in rows]), np.array([fnum(r["w"]) for r in rows]),
                 np.array([[fnum(r[f"arm_{j}"]) for j in ARM] for r in rows]).reshape(n, 3),
                 np.array([[fnum(r[f"sent_{j}"]) for j in ARM] for r in rows]).reshape(n, 3), paused,
                 extra={"in_hand": np.array([int(fnum(r.get("bottle_in_hand_sim", 0), 0)) for r in rows])})


def robot_track(rows, sc, flip=False, commands=None) -> Track:
    """A robot log; commands = the simulated rows (playback: zones come from the played command row)."""
    n = len(rows)
    playback = "row" in rows[0]
    od = np.array([[fnum(r["odom_x"]), fnum(r["odom_y"])] for r in rows]).reshape(n, 2)
    t = np.array([fnum(r["t"]) for r in rows])
    if playback:
        k = np.array([int(fnum(r["row"], -1)) if r.get("phase") == "play" else -1 for r in rows])
        zone = [(commands[i].get("zone", "") if commands is not None and 0 <= i < len(commands) else "") for i in k]
        paused = np.zeros(n, int)
        moving = np.array([r.get("phase") == "play" for r in rows])
        mode = ""
    else:
        run = np.array([r.get("phase") == "run" for r in rows])
        k = np.where(run, np.cumsum(run) - 1, -1)
        zone = [r.get("zone", "") or "" for r in rows]
        paused = np.array([r.get("phase") == "paused" for r in rows]).astype(int)
        moving = np.array([r.get("phase") != "goto_start" for r in rows])
        mode = rows[0].get("mode", "")
    return Track("playback" if playback else "closed", t - (t[0] if n else 0.0), odom_to_floor(sc, od, flip),
                 odom_yaw_to_floor_cam(sc, [fnum(r["odom_yaw_deg"]) for r in rows]), zone, k, moving,
                 np.array([fnum(r["cmd_v"]) for r in rows]), np.array([fnum(r["cmd_w"]) for r in rows]),
                 np.array([[fnum(r.get(f"cmd_{j}")) for j in ARM] for r in rows]).reshape(n, 3),
                 np.array([[fnum(r.get(f"q_{j}")) for j in ARM] for r in rows]).reshape(n, 3), paused, mode,
                 extra={"load": np.array([[fnum(r.get("load_r")), fnum(r.get("load_l"))] for r in rows]).reshape(n, 2)})


# ---------------------------------------------------------------------------------------------- measures
def wrap_deg(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def first(mask) -> int | None:
    idx = np.flatnonzero(np.asarray(mask))
    return int(idx[0]) if len(idx) else None


def zone_sequence(zones) -> list[str]:
    out = []
    for z in zones:
        if z and (not out or out[-1] != z):
            out.append(z)
    return out


def path_length(xy) -> float:
    xy = np.asarray(xy, float)
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0


def point_to_polyline(p, poly) -> float:
    poly = np.asarray(poly, float)
    if len(poly) == 1:
        return float(np.linalg.norm(p - poly[0]))
    a, b = poly[:-1], poly[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))


def path_deviation(real_xy, exp_xy) -> dict:
    """Distances of the robot path to the simulated path (and back): time-free, so pauses do not matter."""
    r, e = np.asarray(real_xy, float), np.asarray(exp_xy, float)
    if len(r) == 0 or len(e) == 0:
        return {"max_m": float("nan"), "mean_m": float("nan"), "max_back_m": float("nan")}
    d = np.array([point_to_polyline(p, e) for p in r])
    back = np.array([point_to_polyline(p, r) for p in e])
    return {"max_m": float(d.max()), "mean_m": float(d.mean()), "max_back_m": float(back.max())}


def departure(tr: Track, sc, radius=0.25) -> float | None:
    """Direction (deg, robot frame of the start: 0 = straight along the camera, + = left) in which the base leaves a
    circle of `radius` around the start: 'does it head the right way'."""
    from .scene_io import floor_to_robot
    p0 = tr.xy[0]
    d = np.linalg.norm(tr.xy - p0, axis=1)
    i = first(d >= radius)
    if i is None:
        return None
    u, v = floor_to_robot(sc, *tr.xy[i])
    u0, v0 = floor_to_robot(sc, *p0)
    return float(math.degrees(math.atan2(v - v0, u - u0)))


def pose_at(tr: Track, i) -> dict | None:
    if i is None:
        return None
    return {"index": int(i), "t": float(tr.t[i]), "x": float(tr.xy[i, 0]), "y": float(tr.xy[i, 1]),
            "camera_yaw_deg": float(tr.cam[i])}


def fit_follow(cmd, meas, max_delay=6, thresh=0.02) -> dict | None:
    """meas[k] ~ g * cmd[k - d] by least squares over the delays 0..max_delay (ticks); rough: the controller's
    acceleration limit and odometry noise are inside the fit."""
    cmd, meas = np.asarray(cmd, float), np.asarray(meas, float)
    best = None
    for d in range(max_delay + 1):
        c = cmd[: len(cmd) - d] if d else cmd
        m = meas[d:]
        ok = np.isfinite(c) & np.isfinite(m) & (np.abs(c) > thresh)
        if ok.sum() < 10:
            continue
        g = float((c[ok] * m[ok]).sum() / (c[ok] ** 2).sum())
        res = float(np.sqrt(np.mean((m[ok] - g * c[ok]) ** 2)))
        if best is None or res < best["rms"]:
            best = {"gain": g, "delay_ticks": d, "rms": res, "samples": int(ok.sum())}
    return best


def base_follow(tr: Track, period=0.1, flip=False) -> dict:
    """Kobuki speed measured from odometry differences vs the policy's commands (Kobuki frame: + = Kobuki forward =
    the bumper side, or the camera side with kobuki_mount.flip)."""
    sel = np.flatnonzero(tr.moving)
    if len(sel) < 12:
        return {}
    xy, cam = tr.xy[sel], np.radians(tr.cam[sel])
    t = tr.t[sel]
    dt = np.diff(t)
    dt = np.where(dt > 1e-3, dt, period)
    head = cam[:-1]                                      # camera heading; base +x (bumper) = camera + 180 deg
    d = np.diff(xy, axis=0)
    v_cam = (d[:, 0] * np.cos(head) + d[:, 1] * np.sin(head)) / dt
    w = np.radians(wrap_deg(np.degrees(np.diff(cam)))) / dt
    return {"v": fit_follow(tr.v[sel][:-1], v_cam if flip else -v_cam), "w": fit_follow(tr.w[sel][:-1], w)}
