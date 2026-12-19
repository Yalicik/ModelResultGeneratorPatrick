"""Simulator side of the sim-to-real traces of the Scene Lab (format and robot-side tools: deploy/robot_trace.py).

For every Scene Lab run, scenes/lab/<scene>/ gets
    <tag>_robot.csv       one row per 10 Hz tick: the non-image inputs the robot runtime takes and the command it
                          returns (same columns as a TraceLogger log of a real run)
    <tag>_robot.json      the same ticks as {"meta", "ticks": [{"t", "frame", "meas", "cmd"}]}
    <tag>_frames.npz      camera models: the ZED depth + bottle mask + intrinsics of every tick (160 x 90, exactly
                          what the runtime received)
    scene_plan.json       teacher runs: the measured-scene plan the teacher runtime reads
    setup.md              how to build the scene in the real room (+ setup_sheet.md / .png: tape distances in the
                          robot's frame, from realtest.sheet) and what each simulated model did

Who computes the commands (meta "source"):
    robot_runtime   the export's own runtime (exports/<model>/cmrl_gen_runtime.py or cmrl_teacher_runtime.py) was fed
                    the simulator's measurements and its commands drove the simulation: exactly the robot's loop
    policy          models without an export: the simulator-side policy (training actor, expert, controller); the
                    trace holds the same inputs and the command the simulator applied
Measurements are the simulated sensors as the training environment produced them (encoder quantisation, finger
loads, wheel odometry with its noise, the ZED depth with the nominal or randomised camera model).
"""
from __future__ import annotations

import csv
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from .scene import ROOT, load_task

sys.path.insert(0, str(ROOT / "deploy"))
import robot_trace  # noqa: E402

GOAL_LIFT = float(np.mean(load_task()["success"]["goal_lift"]))      # = policy.json goal_lift_default (0.065 m)


# ---------------------------------------------------------------------------------------------- runtimes
def runtime_kind(model: str) -> str | None:
    """'gen' (camera student export), 'teacher' (teacher export without perception) or None (no export)."""
    d = ROOT / "exports" / model
    if (d / "policy.json").exists():
        if (d / "cmrl_gen_runtime.py").exists():
            return "gen"
        if (d / "cmrl_teacher_runtime.py").exists():
            return "teacher"
    return None


def export_spec(model: str) -> dict:
    return json.loads((ROOT / "exports" / model / "policy.json").read_text())


def load_runtime(model: str, plan: dict | None = None):
    """The export's own runtime class, imported from exports/<model>/ (its own copies of perception.py, genmap.py,
    gensense.py; identical in every generalisation export)."""
    d = ROOT / "exports" / model
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    if runtime_kind(model) == "teacher":
        return importlib.import_module("cmrl_teacher_runtime").TeacherRuntime(d, plan)
    return importlib.import_module("cmrl_gen_runtime").GenPolicyRuntime(d)


class SimSensors:
    """What the robot measures, from a GenEnv world 0: wraps env.sensors.read so every tick's reading (with its noise)
    is captured once, and integrates the odometry increments into the Kobuki odometry pose (as the robot's driver)."""

    def __init__(self, env, flip: bool = False):
        self.env, self.r = env, None
        self.vsign, self.yaw_off = (-1.0, math.pi) if flip else (1.0, 0.0)
        self.odom = np.zeros(3)
        orig = env.sensors.read

        def rd():
            self.r = orig()
            return self.r
        self._orig = orig
        env.sensors.read = rd

    def restore(self):
        self.env.sensors.read = self._orig

    def integrate(self):
        dd = self.r["d_odom"][0].cpu().numpy().astype(np.float64)
        c, s = math.cos(self.odom[2]), math.sin(self.odom[2])
        self.odom[0] += c * dd[0] - s * dd[1]
        self.odom[1] += s * dd[0] + c * dd[1]
        self.odom[2] = (self.odom[2] + dd[2] + math.pi) % (2 * math.pi) - math.pi

    def blind(self) -> dict:
        """Non-image inputs (the teacher runtime's whole input; the camera runtime adds the frame)."""
        r = self.r
        return {"q": r["q"][0].tolist(), "dq": r["dq"][0].tolist(), "finger_q": r["finger_q"][0].tolist(),
                "finger_load": r["finger_load"][0].tolist(),
                "odom_pose": [float(self.odom[0]), float(self.odom[1]), float(self.odom[2] - self.yaw_off)],
                "base_v": float(r["v"][0]) * self.vsign, "base_w": float(r["w"][0])}

    def frame(self) -> dict:
        env = self.env
        fr = env.cam["frame"]
        K = env.zed.K
        return {"depth": fr["depth"][0].cpu().numpy().astype(np.float32), "bottle_mask": fr["mask"][0].cpu().numpy(),
                "calib": {"fx": K.f, "fy": K.f, "cx": K.cx, "cy": K.cy}}


def env_command(env, d: float, gate_b, gate_a, zone: str, extra: dict | None = None) -> dict:
    """The command the environment applied this tick (models without an export), in the runtime's output format."""
    c, g = env.cmd[0].tolist(), env.arm_goal[0].tolist()
    out = {"base_v": c[0], "base_w": c[1], "base_v_model": c[0], "camera_first": c[0] < -1e-3,
           "shoulder_yaw": g[0], "elbow_pitch": g[1], "wrist_roll": g[2], "finger_right": g[3], "finger_left": g[4],
           "closure": float(env.closure[0]), "zone": zone, "gate_base": gate_b, "gate_arm": gate_a,
           "reach_distance": d, "action": env.prev_action[0].tolist()}
    out.update(extra or {})
    return out


def clean_cmd(cmd: dict) -> dict:
    """JSON-able copy of a runtime command dict."""
    out = {}
    for k, v in cmd.items():
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        elif isinstance(v, np.ndarray):
            v = v.tolist()
        elif isinstance(v, (np.bool_,)):
            v = bool(v)
        out[k] = v
    return out


# ---------------------------------------------------------------------------------------------- trace files
def write_trace(res: dict, out: Path, tag: str, scene: dict) -> dict:
    """Write <tag>_robot.csv / .json (+ <tag>_frames.npz); return their names for the result record."""
    ticks = res["_ticks"]
    frames = res.get("_frames") or {}
    meta = {"model": res["model"], "source": res["driver"], "runtime": res.get("runtime"), "export": res["export"],
            "scene": scene.get("name"), "rate_hz": round(1.0 / res["dt"]), "goal_lift": GOAL_LIFT,
            "runtime_init": res["runtime_init"], "camera": res["cam"], "seed": res["seed"],
            "outcome": res["outcome"], "end_t": res["end_t"],
            "frames": f"{tag}_frames.npz" if frames.get("depth") else None,
            "frame_note": "odom_pose = the Kobuki odometry as the robot reports it (origin and heading of the start); "
                          "the runtime uses increments only",
            "units": "SI, radians", "columns": robot_trace.COLUMNS}
    if res.get("scene_plan") is not None:
        meta["scene_plan"] = res["scene_plan"]
    with (out / f"{tag}_robot.csv").open("w", newline="") as f:
        f.write("# " + json.dumps({k: v for k, v in meta.items() if k not in ("columns", "scene_plan")}) + "\n")
        w = csv.DictWriter(f, robot_trace.COLUMNS)
        w.writeheader()
        for tk in ticks:
            w.writerow(robot_trace.row(tk["t"], tk["meas"], tk["cmd"], tk["frame"]))
    (out / f"{tag}_robot.json").write_text(json.dumps({"meta": meta, "ticks": ticks}))
    files = {"csv": f"{tag}_robot.csv", "json": f"{tag}_robot.json"}
    fp = out / f"{tag}_frames.npz"
    if frames.get("depth"):
        robot_trace.save_frames(fp, frames["depth"], frames["mask"], frames["calib"])
        files["frames"] = fp.name
    elif fp.exists():
        fp.unlink()
    return files


# ---------------------------------------------------------------------------------------------- setup sheet
def _fmt_obstacle(o: dict) -> str:
    from cmrl.gen import FIELDS
    return ", ".join(f"{f} {float(o[f]):.2f}" for f in FIELDS[o["kind"]])


OBST_HELP = {"box": "w x d footprint, h high", "cabinet": "w x d footprint, h high (tall)",
             "bin": "cylinder radius r, height h", "pole": "floor lamp: pole radius r, height h, base disc radius base_r",
             "chair": "square seat w x w at height seat, backrest to height back on the obstacle's -x side",
             "stool": "round seat radius r at height h, four legs", "side_table": "w x d top at height h, four legs",
             "bench": "l x d seat at height h, two panel legs", "sofa_l": "L-shaped sofa: arms l1 and l2, depth d",
             "tripod": "plant stand: pot radius r at height h on three legs",
             "partition": "panel w wide, h high, 3 cm thick, on two feet"}


def setup_md(scene_dir: Path, sc: dict) -> Path:
    """setup.md (+ setup_sheet.md / .png): how to build scenes/lab/<name>/scene.json in the real room, and every
    simulated run in the folder."""
    from realtest import scene_io as S
    name = sc.get("name", scene_dir.name)
    sheet_ok = True
    try:
        from realtest.sheet import write_sheet
        write_sheet(S.normalise(sc), scene_dir, name=name)
    except Exception as e:                                   # noqa: BLE001 - the sheet is a convenience
        sheet_ok = False
        sheet_err = f"{type(e).__name__}: {e}"
    n = S.normalise(sc)
    r, t, b = n["robot_start"], n["table"], n["bottle"]
    c = t["center"]
    to_t = lambda x, y: (math.cos(math.radians(-c["yaw_deg"])) * (x - c["x"]) - math.sin(math.radians(-c["yaw_deg"])) * (y - c["y"]),
                         math.sin(math.radians(-c["yaw_deg"])) * (x - c["x"]) + math.cos(math.radians(-c["yaw_deg"])) * (y - c["y"]))
    size = (f"{t['size'][0]:.2f} x {t['size'][1]:.2f} m" if t["shape"] in ("rect", "oval") else
            f"diameter {t['size'][0]:.2f} m")
    L = [f"# Real-world setup: {name}", "",
         "Build this simulated scene in the room, put the robot at its start, then run the exported policy and log the "
         "run with `robot_trace.TraceLogger` (see the end of this file).", ""]
    src = sc.get("source") or {}
    if src.get("kind") == "generated":
        L += [f"Drawn by the project's scene generator (family `{src.get('family')}`, seed {src.get('seed')})"
              + (", then edited by hand." if src.get("edited") else "."), ""]
    elif src.get("kind") == "test_layout":
        L += [f"Test layout {src.get('index')} of family `{src.get('family')}` (seed 2026, the evaluation layouts)"
              + (", then edited by hand." if src.get("edited") else "."), ""]
    L += ["## Two ways to place it", "",
          "* **Robot frame (recommended, `setup_sheet.md` / `setup_sheet.png`)**: tape distances from the robot's start "
          "(origin = Kobuki centre, +x = where the ZED 2 looks, +y = left). In simulation the error that matters is the "
          "bottle relative to the robot." if sheet_ok else
          f"* The robot-frame sheet could not be drawn ({sheet_err}).",
          "* **Floor frame (below)**: the coordinates of the scene file, any fixed origin on the floor; positions are "
          "also given relative to the table centre (x along the table's long axis).", "",
          "## Table", "",
          f"* {t['shape']} top, {size}, top surface **{t['top_height']:.3f} m** above the floor.",
          f"* Centre at x = {c['x']:+.3f}, y = {c['y']:+.3f} m (floor frame), long axis at {c['yaw_deg']:+.1f}°.",
          "* The simulated table is a 3 cm top on four thin legs; real legs that stand further out than the top can be "
          "hit by the base (the models never saw them).", "",
          "## Bottle", "",
          f"* 0.5 L bottle, upright, centre at x = {b['x']:+.3f}, y = {b['y']:+.3f} m (floor); "
          "relative to the table centre: ({:+.3f}, {:+.3f}) m.".format(*to_t(b["x"], b["y"])), "",
          "## Robot start", "",
          f"* Kobuki centre at x = {r['x']:+.3f}, y = {r['y']:+.3f} m (floor); the ZED 2 looks toward "
          f"**{r['camera_yaw_deg']:+.1f}°** (counter-clockwise from +x). Relative to the table centre: "
          "({:+.3f}, {:+.3f}) m.".format(*to_t(r["x"], r["y"])),
          "* Arm in the side stow pose of `policy.json` `start_pose` (shoulder yaw −1.9 rad, elbow pitch 1.53 rad), "
          "gripper open, robot stopped, the bottle in the camera's view.", ""]
    obs = n["obstacles"]
    L += ["## Obstacles", ""]
    if not obs:
        L += ["None.", ""]
    else:
        L += ["Sizes in metres; position = the obstacle's centre on the floor (footprint centre for boxes, axis for "
              "round kinds); yaw = its local +x axis. Anything with roughly the same footprint and height works; "
              "objects taller than 0.53 m count as tall (above the stowed arm).", "",
              "| # | kind | size | x, y (floor) | relative to the table centre | yaw | what it is |",
              "|---|---|---|---|---|---|---|"]
        for k, o in enumerate(obs):
            tx, ty = to_t(o["x"], o["y"])
            L.append(f"| K{k + 1} | {o['kind']} | {_fmt_obstacle(o)} | {o['x']:+.3f}, {o['y']:+.3f} | "
                     f"{tx:+.3f}, {ty:+.3f} | {float(o.get('yaw_deg', 0.0)):+.1f}° | {OBST_HELP.get(o['kind'], '')} |")
        L.append("")
    L += ["## Walls", ""]
    if n["room"] == "none":
        L += ["None (open floor). Keep 1 m around the scene clear.", ""]
    else:
        R = n["room"]
        L += [f"Four walls (1.2 m high in simulation) around x {R['x_min']:+.2f} .. {R['x_max']:+.2f}, "
              f"y {R['y_min']:+.2f} .. {R['y_max']:+.2f} m (floor frame; room {R['x_max'] - R['x_min']:.2f} x "
              f"{R['y_max'] - R['y_min']:.2f} m). Use the room's walls or panels.", ""]
    L += ["## Simulated runs of this scene", "",
          "| model | driven by | camera | seed | outcome | end (s) | reached near (s) | trace |",
          "|---|---|---|---|---|---|---|---|"]
    for f in sorted(scene_dir.glob("*.json")):
        if f.name in ("scene.json", "scene_plan.json") or f.name.endswith("_robot.json"):
            continue
        try:
            res = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if "outcome" not in res:
            continue
        drv = (f"robot runtime `{res.get('export')}`" if res.get("driver") == "robot_runtime"
               else {"policy": "simulator-side policy"}.get(res.get("driver"), str(res.get("driver"))))
        tr = (res.get("trace") or {}).get("csv", "–")
        tn = "–" if res.get("near_t") is None else f"{res['near_t']:.1f}"
        L.append(f"| {res['model']} | {drv} | {res.get('cam', 'nominal')} | {res.get('seed', 0)} | {res['outcome']} | "
                 f"{res['end_t']:.1f} | {tn} | `{tr}` |")
    L += ["", "## On the robot", "",
          "1. **Bench check** (robot computer, before driving): the installed runtime must reproduce a trace whose "
          "source is the robot runtime:",
          "   `python robot_trace.py bench <this folder>/<model>_..._robot.json --export exports/<model>`",
          "   (the `_frames.npz` next to the trace holds the camera inputs; teacher traces carry their scene plan).",
          "2. **Dry run** with the wheels off the ground: `python robot_trace.py replay <trace>.csv` streams the "
          "simulated commands at 10 Hz.",
          "3. **Real run**: log every tick with `TraceLogger(path, meta).log(meas, cmd, rt)`, then compare:",
          "   `python robot_trace.py compare <trace>.csv real_run.csv --plot compare.png`", "",
          "The camera runtime waits (zero command) until it has detected the bottle once: start with the bottle in "
          "view. The teacher runtime takes no camera: it reads the measured scene from `scene_plan.json`, so the real "
          "scene must match this file to the centimetre.", ""]
    p = scene_dir / "setup.md"
    p.write_text("\n".join(L))
    return p
