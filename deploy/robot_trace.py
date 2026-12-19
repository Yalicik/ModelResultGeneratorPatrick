"""Sim-to-real traces for the generalisation-phase exports: one file format for a simulated run (Scene Lab) and a real
run on Patrick, plus the checks that connect them. Logging, replay and comparison need only numpy (matplotlib optional
for plots); the bench check also imports the export's runtime (numpy + torch on the CPU). No MuJoCo, ROS or training
code. A copy sits in every package next to the exports.

A trace is one row per control tick (10 Hz): the inputs the robot runtime takes and the command it returns.

    <name>.csv          one row per tick: non-image inputs, the command, the runtime's own estimates (columns below);
                        a first line "# {json}" holds the metadata (model, runtime kind, start state, camera intrinsics)
    <name>.json         the same ticks as {"meta", "ticks": [{"t", "meas", "cmd"}]}; meas dicts (without the images)
                        go straight into rt.step after adding the frame
    <name>_frames.npz   the camera inputs of every tick, at the policy resolution (160 x 90): depth (T, H, W) float32
                        metres (NaN = invalid), bottle_mask (T, H, W) packed bits, calib (T, 4) fx fy cx cy.
                        Camera runtimes only (cmrl_gen_runtime.py); the teacher runtime takes no images.

Runtimes (meta "runtime"):
    gen       exports/<student>/cmrl_gen_runtime.py  GenPolicyRuntime(folder): ZED depth + bottle mask + encoders,
              finger loads, Kobuki odometry in; returns Kobuki (v, w) and absolute motor angles
    teacher   exports/gen_teacher_s1/cmrl_teacher_runtime.py  TeacherRuntime(folder, scene_plan): no camera; the scene
              is measured by hand (meta "scene_plan"); encoders, finger loads and Kobuki odometry in

Columns (SI units, radians; odom = the Kobuki odometry pose as the robot reports it, any fixed origin):

    t                                            s since rt.reset
    q_shoulder_yaw q_elbow_pitch q_wrist_roll     joint encoders (simulation convention, deploy/patrick_adapter.py)
    dq_shoulder_yaw dq_elbow_pitch dq_wrist_roll
    finger_q_right finger_q_left                 finger angles
    finger_load_right finger_load_left           Dynamixel Present Load, 0..1
    odom_x odom_y odom_yaw                       Kobuki odometry
    base_v base_w                                measured Kobuki speeds
    frame                                        row index into <name>_frames.npz (-1: no image this tick)
    cmd_base_v cmd_base_w                        -> Kobuki (m/s, rad/s, already acceleration-limited)
    cmd_shoulder_yaw cmd_elbow_pitch cmd_wrist_roll cmd_finger_right cmd_finger_left   -> absolute motor angles
    base_v_model closure zone gate_base gate_arm reach_distance holding camera_first table_height_est
    bottle_b_x bottle_b_y bottle_b_z route_x route_y route_cost      the runtime's own estimates (base frame)
    act_*                                        the network's six actions (state the bench check restores)

1. Log real runs in the same format (in your robot loop, next to the runtime):

    from robot_trace import TraceLogger
    log = TraceLogger("runs_real/try1.csv", meta={"model": "gen_gmap_gated_s1", "runtime": "gen"})
    rt.reset(meas)
    while running:
        cmd = rt.step(meas); send(cmd); log.log(meas, cmd, rt)     # rt: stores the frame the runtime actually used
    log.close()                                                    # writes try1.csv and try1_frames.npz

2. Bench check, on the robot computer before driving: feed a simulated trace's inputs to the installed runtime and
   confirm it returns the simulated commands (same export, same numbers):

    python robot_trace.py bench scenes/lab/<scene>/<model>_robot.json --export exports/gen_gmap_gated_s1

3. Dry run on the stand: stream the simulated commands at 10 Hz as JSON lines (wheels off the ground):

    python robot_trace.py replay scenes/lab/<scene>/<model>_robot.csv [--rate 10]

4. After a real run of the same scene, compare it with the simulation (odometry path, zones, grasp, commands):

    python robot_trace.py compare scenes/lab/<scene>/<model>_robot.csv runs_real/try1.csv [--plot cmp.png]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

MEAS_COLS = {          # meas key -> column names (images go to the npz)
    "q": ["q_shoulder_yaw", "q_elbow_pitch", "q_wrist_roll"],
    "dq": ["dq_shoulder_yaw", "dq_elbow_pitch", "dq_wrist_roll"],
    "finger_q": ["finger_q_right", "finger_q_left"],
    "finger_load": ["finger_load_right", "finger_load_left"],
    "odom_pose": ["odom_x", "odom_y", "odom_yaw"],
    "base_v": ["base_v"], "base_w": ["base_w"],
}
SCALAR_MEAS = {"base_v", "base_w"}
CMD_KEYS = ["base_v", "base_w", "shoulder_yaw", "elbow_pitch", "wrist_roll", "finger_right", "finger_left"]
INFO_KEYS = ["base_v_model", "closure", "zone", "gate_base", "gate_arm", "reach_distance", "holding", "camera_first",
             "table_height_est"]
VEC_INFO = {"bottle_b": ["bottle_b_x", "bottle_b_y", "bottle_b_z"], "route_b": ["route_x", "route_y", "route_cost"]}
ACT_COLS = ["act_base_v", "act_base_w", "act_d_shoulder_yaw", "act_d_elbow_pitch", "act_d_wrist_roll", "act_d_closure"]
COLUMNS = (["t"] + [c for cs in MEAS_COLS.values() for c in cs] + ["frame"] + [f"cmd_{k}" for k in CMD_KEYS]
           + INFO_KEYS + [c for cs in VEC_INFO.values() for c in cs] + ACT_COLS)
IMAGE_KEYS = ("depth", "bottle_mask", "calib")


def _num(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    return float(v)


def row(t: float, meas: dict, cmd: dict, frame: int = -1) -> dict:
    r = {"t": round(float(t), 3), "frame": int(frame)}
    for k, cols in MEAS_COLS.items():
        if k not in meas:
            r.update({c: None for c in cols})
            continue
        v = [meas[k]] if k in SCALAR_MEAS else list(meas[k])
        r.update({c: float(x) for c, x in zip(cols, v)})
    r.update({f"cmd_{k}": float(cmd[k]) for k in CMD_KEYS})
    for k in INFO_KEYS:
        v = cmd.get(k)
        r[k] = v if isinstance(v, str) else _num(v)
    for k, cols in VEC_INFO.items():
        v = cmd.get(k)
        r.update({c: (None if v is None else float(x)) for c, x in zip(cols, v if v is not None else [None] * 3)})
    act = cmd.get("action")
    r.update({c: (None if act is None else float(x)) for c, x in zip(ACT_COLS, act if act is not None else [None] * 6)})
    return r


def meas_of(r: dict, frames: dict | None = None) -> dict:
    """Trace row (+ frames) -> the meas dict the runtime takes."""
    m = {}
    for k, cols in MEAS_COLS.items():
        if r.get(cols[0]) is None:
            continue
        v = [float(r[c]) for c in cols]
        m[k] = v[0] if k in SCALAR_MEAS else v
    i = int(r.get("frame", -1) if r.get("frame") is not None else -1)
    if frames is not None and i >= 0:
        m["depth"] = frames["depth"][i]
        m["bottle_mask"] = frames["bottle_mask"][i]
        fx, fy, cx, cy = (float(x) for x in frames["calib"][i])
        m["calib"] = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
    return m


def cmd_of(r: dict) -> dict:
    return {k: float(r[f"cmd_{k}"]) for k in CMD_KEYS}


# ---------------------------------------------------------------------------------------------- frames
def save_frames(path: str | Path, depth: list, mask: list, calib: list):
    """depth / mask: per tick (H, W) arrays at the policy resolution; calib: per tick [fx, fy, cx, cy]."""
    if not depth:
        return None
    D = np.stack([np.asarray(d, np.float32) for d in depth])
    M = np.stack([np.asarray(m, bool) for m in mask])
    np.savez_compressed(path, depth=D, bottle_mask=np.packbits(M, axis=-1), mask_width=np.int32(M.shape[-1]),
                        calib=np.asarray(calib, np.float64))
    return Path(path)


def load_frames(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    z = np.load(p)
    W = int(z["mask_width"])
    return {"depth": z["depth"], "bottle_mask": np.unpackbits(z["bottle_mask"], axis=-1, count=W).astype(bool),
            "calib": z["calib"]}


def frames_path(trace: str | Path) -> Path:
    p = Path(trace)
    stem = p.stem[:-len("_robot")] if p.stem.endswith("_robot") else p.stem
    return p.with_name(f"{stem}_frames.npz")


class TraceLogger:
    """Write a trace while the robot runs: log(meas, cmd, rt) once per tick, right after cmd = rt.step(meas).

    With rt (a GenPolicyRuntime) the logged image is the one the runtime used, resampled to the policy resolution
    (rt.resample), so the bench check can feed it back exactly; without rt, meas["depth"] / ["bottle_mask"] /
    ["calib"] are stored as given. Frames are kept in memory (about 60 kB per tick) and written by close()."""

    def __init__(self, path: str | Path, meta: dict | None = None, frames: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open("w", newline="")
        self.meta = dict(meta or {})
        self.f.write("# " + json.dumps(self.meta) + "\n")
        self.w = csv.DictWriter(self.f, COLUMNS)
        self.w.writeheader()
        self.t0 = None
        self.keep_frames = frames
        self.D, self.M, self.C = [], [], []

    def log(self, meas: dict, cmd: dict, rt=None, t: float | None = None):
        now = time.monotonic()
        self.t0 = now if self.t0 is None else self.t0
        fi = -1
        if self.keep_frames and "depth" in meas:
            if rt is not None and hasattr(rt, "resample"):
                d, m, K = rt.resample(meas["depth"], meas["bottle_mask"], meas["calib"])
            else:
                d, m, K = meas["depth"], meas["bottle_mask"], meas["calib"]
            fi = len(self.D)
            self.D.append(np.asarray(d, np.float32))
            self.M.append(np.asarray(m, bool))
            self.C.append([K["fx"], K["fy"], K["cx"], K["cy"]])
        self.w.writerow(row(now - self.t0 if t is None else t, meas, cmd, fi))
        self.f.flush()

    def close(self):
        self.f.close()
        if self.D:
            save_frames(frames_path(self.path), self.D, self.M, self.C)


def load(path: str | Path) -> tuple[dict, list[dict], dict | None]:
    """(meta, rows, frames) from a trace .json (Scene Lab) or .csv (Scene Lab or TraceLogger); frames from the
    <name>_frames.npz next to it (None if absent)."""
    p = Path(path)
    if p.suffix == ".json":
        d = json.loads(p.read_text())
        rows = [row(tk["t"], tk["meas"], tk["cmd"], tk.get("frame", -1)) for tk in d["ticks"]]
        return d.get("meta", {}), rows, load_frames(frames_path(p))
    meta, lines = {}, p.read_text().splitlines()
    if lines and lines[0].startswith("# "):
        meta = json.loads(lines[0][2:])
        lines = lines[1:]
    rows = []
    for r in csv.DictReader(lines):
        rows.append({k: (v if k == "zone" else (None if v in ("", "None") else float(v))) for k, v in r.items()})
    return meta, rows, load_frames(frames_path(p))


# ---------------------------------------------------------------------------------------------- checks
def make_runtime(meta: dict, export: str | Path):
    """The runtime named by the trace (meta "runtime"), from the export folder."""
    export = Path(export).resolve()
    sys.path.insert(0, str(export))
    if meta.get("runtime", "gen") == "teacher":
        from cmrl_teacher_runtime import TeacherRuntime
        plan = meta.get("scene_plan")
        if plan is None:
            raise SystemExit("teacher trace without scene_plan in its metadata")
        return TeacherRuntime(export, plan)
    from cmrl_gen_runtime import GenPolicyRuntime
    return GenPolicyRuntime(export)


def _reset(rt, meta, rows, frames):
    init = meta.get("runtime_init") or {}
    m0 = meas_of(rows[0], frames)
    if "q_goal" in init:
        m0["q_goal"] = init["q_goal"]
    kw = {"goal_lift": init.get("goal_lift", meta.get("goal_lift"))}
    if meta.get("runtime", "gen") != "teacher":
        kw["stagger"] = int(init.get("stagger", 0))
    if "kobuki_flip" in init and bool(init["kobuki_flip"]) != bool(getattr(rt, "flip", False)):
        print(f"note: the trace was made with kobuki_mount flip = {init['kobuki_flip']}, the export has "
              f"{getattr(rt, 'flip', False)}; using the trace's", file=sys.stderr)
        rt.flip = bool(init["kobuki_flip"])
        rt.v_sign, rt.yaw_off = (-1.0, math.pi) if rt.flip else (1.0, 0.0)
    rt.reset(m0, **kw)
    return rt


def bench(trace: str, export: str, tol: float = 1e-4) -> bool:
    """Feed the trace's inputs (with its camera frames) to the installed runtime and check it returns the trace's
    commands.

    Per tick (the pass criterion): before each tick the runtime's integrator state (arm targets, base command,
    closure, previous action) is set from the previous row of the trace, so a difference in one tick cannot carry
    into the next through the arm integrator. Its perception state (bottle tracker, map, route) is not restored: it
    evolves from the recorded inputs alone, as on the robot. Free replay (information only) runs the runtime on the
    recorded inputs without restoring anything."""
    meta, rows, frames = load(trace)
    kind = meta.get("runtime", "gen")
    if kind == "gen" and frames is None:
        raise SystemExit(f"{frames_path(trace).name} not found: the camera runtime needs the recorded frames")
    has_state = all(rows[0].get(c) is not None for c in ACT_COLS) and rows[0].get("closure") is not None \
        and rows[0].get("base_v_model") is not None
    err = {k: 0.0 for k in CMD_KEYS}
    zone_bad, worst_t = 0, None
    rt = _reset(make_runtime(meta, export), meta, rows, frames)
    for k, r in enumerate(rows):
        if k > 0 and has_state:
            p = rows[k - 1]
            rt.target = np.array([p["cmd_shoulder_yaw"], p["cmd_elbow_pitch"], p["cmd_wrist_roll"]], float)
            rt.cmd = np.array([p["base_v_model"], p["cmd_base_w"]], float)
            rt.closure = float(p["closure"])
            rt.prev = np.array([p[c] for c in ACT_COLS], float)
        c = rt.step(meas_of(r, frames))
        for key in CMD_KEYS:
            e = abs(c[key] - r[f"cmd_{key}"])
            if e > err[key]:
                err[key] = e
                if e > tol and worst_t is None:
                    worst_t = r["t"]
        zone_bad += c["zone"] != r["zone"]
    rt, drift = _reset(make_runtime(meta, export), meta, rows, frames), 0.0
    for r in rows:
        c = rt.step(meas_of(r, frames))
        drift = max(drift, max(abs(c[key] - r[f"cmd_{key}"]) for key in CMD_KEYS))
    worst = max(err.values())
    print(f"{kind} runtime, {len(rows)} ticks from {Path(trace).name}, model {meta.get('model', '?')} "
          f"(trace source: {meta.get('source', '?')})")
    print(("per-tick" if has_state else "free-replay") + " max |command difference|: "
          + "  ".join(f"{k} {v:.2g}" for k, v in err.items()))
    print(f"zone mismatches: {zone_bad}/{len(rows)};  free open-loop replay drift (information only): {drift:.2g}")
    if worst_t is not None:
        print(f"first tick above the tolerance: t = {worst_t:.1f} s")
    if meta.get("source") not in (None, "robot_runtime"):
        print("note: this trace comes from the simulator-side policy, not from the robot runtime; the runtime "
              "reproduces it only approximately (map / planner float differences, export verify.json), so a "
              "mismatch here says little. Use a trace whose source is robot_runtime.")
    ok = worst <= tol and zone_bad == 0
    print("BENCH OK: the installed runtime reproduces the simulation" if ok else
          f"BENCH MISMATCH (tolerance {tol}): check that --export is the model the trace was made with")
    return ok


def replay(trace: str, rate: float | None = None, out=sys.stdout):
    """Stream the simulated commands at the control rate (dry run on the stand), one JSON line per tick."""
    meta, rows, _ = load(trace)
    rate = rate or meta.get("rate_hz", 10)
    t_next = time.monotonic()
    for r in rows:
        out.write(json.dumps({"t": r["t"], **cmd_of(r), "zone": r["zone"]}) + "\n")
        out.flush()
        t_next += 1.0 / rate
        time.sleep(max(0.0, t_next - time.monotonic()))


def _odom_rel(rows):
    """Odometry path relative to the first row (the start), so traces with different odometry origins compare."""
    o = np.array([[r["odom_x"], r["odom_y"], r["odom_yaw"]] for r in rows], float)
    c, s = math.cos(o[0, 2]), math.sin(o[0, 2])
    d = o[:, :2] - o[0, :2]
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], -1), \
        (o[:, 2] - o[0, 2] + math.pi) % (2 * math.pi) - math.pi


def summary(rows: list[dict]) -> dict:
    t = np.array([r["t"] for r in rows])
    first = lambda m: next((float(t[i]) for i, x in enumerate(m) if x), None)
    zone = [r["zone"] for r in rows]
    held = [bool(r.get("holding")) for r in rows]
    xy, yaw = _odom_rel(rows)
    v = np.array([r["cmd_base_v"] for r in rows])
    moving = np.abs(v) > 1e-3
    cf = [bool(r.get("camera_first")) for r in rows]
    return {"duration_s": float(t[-1]) if len(t) else 0.0,
            "first_gray_s": first([z == "gray" for z in zone]), "first_near_s": first([z == "near" for z in zone]),
            "first_holding_s": first(held), "path_m": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
            "camera_first_share": float(np.mean([c for c, m in zip(cf, moving) if m])) if moving.any() else None,
            "end_odom": [round(float(xy[-1, 0]), 3), round(float(xy[-1, 1]), 3), round(math.degrees(float(yaw[-1])), 1)]}


def compare(sim: str, real: str, plot: str | None = None) -> dict:
    """Side-by-side summary of a simulated and a real run of the same scene, plus time-aligned differences. Paths are
    compared in the odometry frame of the start (both traces start at their own odometry origin)."""
    _, a, _ = load(sim)
    _, b, _ = load(real)
    sa, sb = summary(a), summary(b)
    print(f"{'':<20}{'simulation':>24}{'real':>24}")
    f = lambda v: "–" if v is None else (" ".join(f"{x:+.2f}" for x in v) if isinstance(v, list) else f"{v:.2f}")
    for k in sa:
        print(f"{k:<20}{f(sa[k]):>24}{f(sb[k]):>24}")
    ta, tb = np.array([r["t"] for r in a]), np.array([r["t"] for r in b])
    T = np.arange(0.0, min(ta[-1], tb[-1]), 0.1)
    xa, _ = _odom_rel(a)
    xb, _ = _odom_rel(b)
    col = lambda rows, tt, c: np.interp(T, tt, np.array([r[c] for r in rows], float))
    diff = {"odom_xy_m": np.hypot(np.interp(T, ta, xa[:, 0]) - np.interp(T, tb, xb[:, 0]),
                                  np.interp(T, ta, xa[:, 1]) - np.interp(T, tb, xb[:, 1]))}
    for k in ("cmd_base_v", "cmd_base_w", "cmd_shoulder_yaw", "cmd_elbow_pitch", "cmd_wrist_roll"):
        diff[k] = np.abs(col(a, ta, k) - col(b, tb, k))
    # path shape without time (pauses do not count): distance of each real point to the simulated path
    dpath = np.array([np.min(np.hypot(*(xa - p).T)) for p in xb])
    print("\ntime-aligned differences over the common duration (median / max):")
    for k, v in diff.items():
        print(f"  {k:<18} {np.median(v):.3f} / {v.max():.3f}")
    print(f"  {'path (no time)':<18} {np.median(dpath):.3f} / {dpath.max():.3f}   (real odometry points to the "
          "simulated path, m)")
    if plot:
        _plot(a, ta, xa, b, tb, xb, plot)
    return {"sim": sa, "real": sb, "diff": {k: [float(np.median(v)), float(v.max())] for k, v in diff.items()},
            "path_dev_m": [float(np.median(dpath)), float(dpath.max())]}


def _plot(a, ta, xa, b, tb, xb, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    ax[0, 0].plot(xa[:, 0], xa[:, 1], label="simulation")
    ax[0, 0].plot(xb[:, 0], xb[:, 1], label="real")
    ax[0, 0].set_aspect("equal"), ax[0, 0].set_title("odometry path from the start (m)"), ax[0, 0].legend()
    for axis, (c, title) in zip(ax.flat[1:], [("cmd_base_v", "base v cmd (m/s)"), ("cmd_base_w", "base w cmd (rad/s)"),
                                              ("cmd_shoulder_yaw", "shoulder yaw (rad)"),
                                              ("cmd_elbow_pitch", "elbow pitch (rad)"),
                                              ("reach_distance", "reach distance estimate d (m)")]):
        axis.plot(ta, [r[c] for r in a], label="simulation")
        axis.plot(tb, [r[c] for r in b], label="real")
        axis.set_title(title), axis.set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"plot: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="check the installed runtime against a simulated trace")
    b.add_argument("trace")
    b.add_argument("--export", required=True, help="exported policy folder (exports/<model>)")
    b.add_argument("--tol", type=float, default=1e-4)
    r = sub.add_parser("replay", help="stream the simulated commands at the control rate (JSON lines)")
    r.add_argument("trace")
    r.add_argument("--rate", type=float)
    c = sub.add_parser("compare", help="compare a simulated and a real trace of the same scene")
    c.add_argument("sim")
    c.add_argument("real")
    c.add_argument("--plot")
    a = ap.parse_args()
    if a.cmd == "bench":
        sys.exit(0 if bench(a.trace, a.export, a.tol) else 1)
    elif a.cmd == "replay":
        replay(a.trace, a.rate)
    else:
        compare(a.sim, a.real, a.plot)


if __name__ == "__main__":
    main()
