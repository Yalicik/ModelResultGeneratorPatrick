"""Scene Lab (generalisation phase): build a scene in a web form (table, bottle, robot start, obstacles, walls), or draw
one with the project's scene generator, run trained models on it in the simulation and watch the result.

    scripts/py.sh -m cmrl.scene_lab                        # web form at http://127.0.0.1:8766
    scripts/py.sh -m cmrl.scene_lab --port 9000 --device cpu
    scripts/py.sh -m cmrl.scene_lab run scenes/lab/my_scene/scene.json gen_gmap_gated_s1 expert [--video]   # no web

Pipeline (one request = one scene, one or more models):

    form (cmrl/scene_lab.html) --POST /api/check--> Checker (CPU: realtest.lite scene check + a ZED render)
                               --POST /api/run----> Lab.simulate (one GenEnv world, GPU or Warp's CPU kernels)
        --> Lab.render (CPU MuJoCo: top view + ZED depth + the policy's map, cmrl.gen_video)
        --> scenes/lab/<name>/{scene.json, <tag>.json, <tag>.mp4, <tag>_robot.csv/.json, <tag>_frames.npz, setup.md}

A scene is the measured-scene format of deploy/teacher_scene.py / realtest (metres, degrees, one floor frame) as JSON:

    {"name": "my_scene",
     "robot_start": {"x": 0.0, "y": 0.0, "camera_yaw_deg": 0.0},        Kobuki centre; the direction the ZED 2 looks
     "table": {"shape": "rect", "size": [0.6, 0.8], "top_height": 0.5, "center": {"x": 1.5, "y": 0.0, "yaw_deg": 0}},
     "bottle": {"x": 1.28, "y": 0.0},
     "room": "none" | {"x_min": .., "x_max": .., "y_min": .., "y_max": ..},
     "obstacles": [{"kind": "chair", "x": 0.8, "y": 0.5, "yaw_deg": 30, "w": 0.43, "seat": 0.44, "back": 0.85}, ...],
     "source": {"kind": "generated", "family": "ho_dense", "seed": 123}}      optional provenance

The same file opens in the live viewer:  scripts/py.sh -m cmrl.play gen_gmap_gated_s1 --gen --scene <scene.json>.
The scene enters the simulator through deploy/teacher_scene.scene_layout -> GenEnv.reset(layout=...), the path every
generalisation-phase layout takes (training banks, test layouts, cmrl.play_random). Simulation: GenEnv with the
evaluation protocol of cmrl.gen_evaluate (60 s limit, success = bottle held and lifted for 2 s); the lift goal is
the deployment default (policy.json goal_lift_default). Exported models (exports/<model>/) are driven by their own
robot runtime fed the simulated sensors and camera frames. GPU work runs on one worker thread, so requests queue.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np

from .scene import ROOT

SCENES = ROOT / "scenes" / "lab"
HTML = Path(__file__).with_name("scene_lab.html")
RECOMMENDED = "gen_gmap_gated_s1"
DEFAULT_MODELS = ["gen_gmap_gated_s1", "expert"]
FAMILIES = ["train", "ho_desk", "ho_oval", "ho_h040", "ho_h057", "ho_shapes", "ho_dense", "ho_narrow", "ho_far"]
FAMILY_LABEL = {"train": "training distribution", "ho_desk": "held out: narrow desk 1.6 x 0.45 m",
                "ho_oval": "held out: oval table", "ho_h040": "held out: table 0.40 m high",
                "ho_h057": "held out: table 0.57 m high", "ho_shapes": "held out: unseen obstacle kinds",
                "ho_dense": "held out: 7 obstacles, 0.65 m gaps", "ho_narrow": "held out: narrow room",
                "ho_far": "held out: start on the far side"}
D_NEAR, D_FAR = 0.006, 0.35

# name, group, label, kind (how it is loaded and simulated). Groups in the order of the form.
MODELS = [
    ("gen_gmap_gated_s1", "Recommended", "main camera student, seed 1: depth + own map + route, two models + gates "
     "(exported, bottle-acquisition pool on)", "student"),
    ("expert", "Privileged references", "expert, route on the obstacles the ZED has seen (privileged state)", "expert"),
    ("expert_full", "Privileged references", "expert, route on the full true map (privileged state)", "expert"),
    ("gen_teacher_s1", "Privileged references", "teacher: privileged state + route, TD3 (exported: runtime on the "
     "measured scene, no camera)", "teacher"),
    ("gen_gmap_gated_s2", "Other camera students", "main student, seed 2", "student"),
    ("gen_gmap_gated_s1c", "Other camera students", "seed 1 + continued DAgger (+6 M steps)", "student"),
    ("gen_gmap_gated_s1p", "Other camera students", "seed 1 + failure-weighted layouts (rejected variant)", "student"),
    ("gen_gmap_mono_s1", "Other camera students", "one network: map + route, no gates", "student"),
    ("gen_gnoroute_gated_s1", "Other camera students", "ablation: map crop, no route", "student"),
    ("gen_gold_gated_s1", "Other camera students", "previous single-frame design, retrained on these scenes", "student"),
    ("est_expert", "Conventional controllers", "hand-written controller on the student's own estimates", "est_expert"),
    ("gen_res_s1", "Conventional controllers", "controller + learned bounded corrections (residual DAgger)", "residual"),
    ("old:fwd2_vis_gated_s1", "Camera-forward phase (zero-shot here)", "camera-forward student, two models + gates: "
     "trained without these scenes, reached the bottle in 12 % of the generalisation tests", "old"),
    ("old:fwd2_vis_mono_s1", "Camera-forward phase (zero-shot here)", "camera-forward student, one network "
     "(zero-shot)", "old"),
]
MODEL = {m[0]: {"name": m[0], "group": m[1], "label": m[2], "kind": m[3]} for m in MODELS}
CAMERA_KINDS = {"student", "est_expert", "residual", "old"}


def run_dir(name: str) -> Path:
    return ROOT / "runs" / (name[4:] if name.startswith("old:") else name)


def list_models() -> list[dict]:
    from .sim2real import runtime_kind
    out = []
    for name, info in MODEL.items():
        if info["kind"] not in ("expert", "est_expert") and not (run_dir(name) / "best.pt").exists():
            continue
        out.append({**info, "recommended": name == RECOMMENDED, "default": name in DEFAULT_MODELS,
                    "camera": info["kind"] in CAMERA_KINDS,
                    "has_last": (run_dir(name) / "last.pt").exists() and info["kind"] not in ("expert", "est_expert"),
                    "export": f"exports/{name}" if runtime_kind(name) else None, "runtime": runtime_kind(name)})
    return out


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip()).strip("_")[:60]
    return s or time.strftime("scene_%Y%m%d_%H%M%S")


def result_tag(model: str, ckpt: str, cam: str, seed: int) -> str:
    """File stem of one run's outputs in scenes/lab/<name>/."""
    m = model.replace(":", "_").replace("+", "_")
    return f"{m}{'_' + ckpt if ckpt != 'best' else ''}{'_camdr' if cam == 'dr' else ''}_seed{seed}"


# ---------------------------------------------------------------------------------------------- scenes
def gen_cfg() -> dict:
    from .gen import load_gen
    return load_gen()


def scene_doc(sc: dict) -> dict:
    """Validated copy of a scene in the canonical key order (realtest.scene_io.normalise + name / source)."""
    from realtest import scene_io as S
    out = S.normalise({k: sc[k] for k in ("robot_start", "table", "bottle", "room", "obstacles") if k in sc})
    f = lambda v: float(v)
    out["robot_start"] = {k: f(out["robot_start"][k]) for k in ("x", "y", "camera_yaw_deg")}
    t = out["table"]
    out["table"] = {"shape": t["shape"], "size": [f(v) for v in t["size"]], "top_height": f(t["top_height"]),
                    "center": {k: f(t["center"].get(k, 0.0)) for k in ("x", "y", "yaw_deg")}}
    out["bottle"] = {"x": f(out["bottle"]["x"]), "y": f(out["bottle"]["y"])}
    if out["room"] != "none":
        out["room"] = {k: f(out["room"][k]) for k in ("x_min", "x_max", "y_min", "y_max")}
    from .gen import FIELDS
    out["obstacles"] = [{"kind": o["kind"], "x": f(o["x"]), "y": f(o["y"]), "yaw_deg": f(o.get("yaw_deg", 0.0)),
                         **{k: f(o[k]) for k in FIELDS[o["kind"]] if k in o}} for o in out["obstacles"]]
    return {"name": slug(sc.get("name", "")), **out, **({"source": sc["source"]} if sc.get("source") else {})}


def load_scene_file(path) -> list[dict]:
    """A scene file (JSON or the realtest YAML) holds one scene, or {"scenes": [...]}."""
    p = Path(path)
    if p.suffix in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(p.read_text())
    else:
        data = json.loads(p.read_text())
    scenes = data["scenes"] if isinstance(data, dict) and "scenes" in data else (data if isinstance(data, list) else [data])
    for k, s in enumerate(scenes):
        s.setdefault("name", p.parent.name if p.name == "scene.json" else p.stem + (f"_{k}" if len(scenes) > 1 else ""))
    return scenes


def layout_to_scene(lay, i: int = 0, name: str = "", source: dict | None = None) -> dict:
    """Row i of a cmrl.gen layout tuple -> scene dict (inverse of deploy/teacher_scene.scene_layout)."""
    from .gen import FIELDS, KINDS, SHAPES
    obj, base, table, obst, on, room = (t[i].detach().cpu().double().numpy() if t.is_floating_point()
                                        else t[i].detach().cpu().numpy() for t in lay[:6])
    r6 = lambda v: round(float(v), 6)
    wrapd = lambda a: (a + 180.0) % 360.0 - 180.0
    shape = {v: k for k, v in SHAPES.items()}[int(round(table[0]))]
    a, b = float(table[5]), float(table[6])
    size = [2 * a, 2 * b] if shape in ("rect", "oval") else [2 * a]
    sc = {"name": name,
          "robot_start": {"x": r6(base[0]), "y": r6(base[1]), "camera_yaw_deg": r6(wrapd(math.degrees(base[2]) - 180.0))},
          "table": {"shape": shape, "size": [r6(s) for s in size], "top_height": r6(table[4]),
                    "center": {"x": r6(table[1]), "y": r6(table[2]), "yaw_deg": r6(wrapd(math.degrees(table[3])))}},
          "bottle": {"x": r6(obj[0]), "y": r6(obj[1])},
          "room": "none" if room[0] < 0.5 else {"x_min": r6(room[1] - room[3] / 2), "x_max": r6(room[1] + room[3] / 2),
                                                "y_min": r6(room[2] - room[4] / 2), "y_max": r6(room[2] + room[4] / 2)},
          "obstacles": []}
    for k in range(obst.shape[0]):
        if not bool(on[k]):
            continue
        kind = KINDS[int(round(obst[k, 0]))]
        o = {"kind": kind, "x": r6(obst[k, 1]), "y": r6(obst[k, 2]), "yaw_deg": r6(wrapd(math.degrees(obst[k, 3])))}
        o.update({f: r6(obst[k, 4 + j]) for j, f in enumerate(FIELDS[kind])})
        sc["obstacles"].append(o)
    if source:
        sc["source"] = source
    return sc


def scene_layout_tensors(sc: dict, env):
    """Scene -> the layout tuple GenEnv.reset takes (deploy/teacher_scene.scene_layout), floats in the simulator's
    dtype."""
    sys.path.insert(0, str(ROOT / "deploy"))
    from teacher_scene import scene_layout
    lay = scene_layout(scene_doc(sc), env.K, env.oh, env.dev)
    dt = env.d.qpos.dtype
    return tuple(t.to(dt) if t.is_floating_point() else t for t in lay)


def cached_layout_file(G: dict, fam: str, seed: int, count: int, n: int) -> Path:
    """Path of GenEnv.layouts_cached's file for these arguments (same key), without building an environment."""
    Gk = {k: v for k, v in G.items() if k not in ("perception", "episode")}
    Gk["map"] = {k: v for k, v in Gk["map"].items() if k not in ("shadow_fill", "replan_every", "crop", "crop_res")}
    key = hashlib.sha1(json.dumps([Gk, fam, seed, count, n], sort_keys=True).encode()).hexdigest()[:16]
    return ROOT / ".cache" / "gen_layouts" / f"{fam}_{seed}_{count}_{key}.pt"


def eval_outcomes(family: str, index: int) -> list[dict]:
    """What each model did on test layout `index` of `family` in the saved 512-episode evaluations (seed 2026)."""
    out = []
    for name, info in MODEL.items():
        d = ROOT / "runs" / ("gen_eval/" + name if name.startswith("expert") else name.replace("old:", "gen_eval/old_"))
        p = d / f"gentest_{family}_s2026_cam-nominal_best.json"
        if not p.exists():
            continue
        try:
            pe = json.loads(p.read_text())["per_episode"]
        except (json.JSONDecodeError, KeyError):
            continue
        i = int(index)
        if i >= len(pe["success"]):
            continue
        oc = ("success" if pe["success"][i] else "wall contact" if pe.get("wall", [0] * (i + 1))[i] else
              "obstacle contact" if pe["obstacle"][i] else "table collision" if pe["table"][i] else
              "bottle fell" if pe.get("fell", [0] * (i + 1))[i] else
              "timeout" + (" (reached the bottle)" if pe["reached_near"][i] else ""))
        out.append({"model": name, "outcome": oc})
    return out


# ---------------------------------------------------------------------------------------------- live check (CPU)
class Checker:
    """Scene check on the CPU, on its own thread (own EGL context): realtest.lite.LiteScene runs
    deploy/teacher_scene.check_scene (the generator's clearances and trained ranges, the dock, route feasibility on
    the true geometry with the expert's inflation, as GenEnv.feasible), plus the bottle-visibility test of
    GenEnv.visible_layouts (>= start.min_px bottle pixels in the 160 x 90 ZED view) with a CPU segmentation render."""

    def __init__(self):
        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene-check")
        self.lite = self.rd = None

    def _init(self):
        if self.lite is not None:
            return
        if sys.platform.startswith("linux"):
            os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco
        from realtest.lite import LiteScene
        from .gen_render import LayoutApplier
        from .scene import load_task, scene_xml
        from .zed import load_camera_cfg, zed_fovy
        self.lite = LiteScene()
        G, T = self.lite.gen, self.lite.task
        self.m = mujoco.MjModel.from_xml_string(scene_xml(T, visual=True, offscreen=(640, 480), zed_fovy=zed_fovy(),
                                                          gen=G))
        self.d = mujoco.MjData(self.m)
        cc = load_camera_cfg()["zed2"]
        W, H = cc["render_res"]
        self.zmin = float(cc["min_depth"])
        try:
            self.rd = mujoco.Renderer(self.m, H, W)
            self.rd.enable_segmentation_rendering()
        except Exception as e:                                  # noqa: BLE001 - no OpenGL: skip the visibility test
            print(f"scene check: no offscreen OpenGL ({e}); the bottle-visibility test is skipped", flush=True)
            self.rd = None
        self.app = LayoutApplier(G, self.m)
        self.bottle_ids = [self.m.geom("object").id, self.m.geom("object_neck").id]
        self.cam_id = self.m.camera("zed2_left").id
        # the arm in its stow pose and the gripper open, as GenEnv.reset puts them (cmrl.env, cmrl.genenv q_stow)
        import torch
        from .env import ARM_JOINTS, FINGERS
        st = G["stow"]
        pitch = float(self.lite.kin.pitch_for_z(torch.tensor([float(st["tcp_z"])]), torch.tensor([1.2]))[0])
        q_open = math.radians(T["control"]["closure_open_deg"])
        self.q_start = [(self.m.jnt_qposadr[self.m.joint(j).id], v) for j, v in
                        zip(ARM_JOINTS + FINGERS, [float(st["shoulder_yaw"]), pitch, 0.0, q_open, q_open])]

    def check(self, sc: dict, timeout: float = 30) -> dict:
        return self.pool.submit(self._check, sc).result(timeout=timeout)

    def close(self):
        """Free the renderer on the thread that made it (an EGL context cannot be released from another thread)."""
        try:
            self.pool.submit(lambda: setattr(self, "rd", None)).result(timeout=10)
        except Exception:                                       # noqa: BLE001 - shutting down anyway
            pass
        self.pool.shutdown(wait=False)

    def _check(self, sc: dict) -> dict:
        self._init()
        errors, rejects, warnings, info = [], [], [], {}
        try:
            doc = scene_doc(sc)
        except (KeyError, TypeError, ValueError) as e:
            return {"errors": [f"scene cannot be built: {e}"], "rejects": [], "warnings": [], "info": {}, "geom": {}}
        G, lite = self.lite.gen, self.lite
        K = int(G["obstacles"]["slots"])
        if len(doc["obstacles"]) > K:
            return {"errors": [f"{len(doc['obstacles'])} obstacles: the simulator has {K} obstacle slots"],
                    "rejects": [], "warnings": [], "info": {}, "geom": {}}
        vals = [doc["robot_start"]["x"], doc["robot_start"]["y"], doc["bottle"]["x"], doc["bottle"]["y"],
                doc["table"]["top_height"], *doc["table"]["size"]] + [v for o in doc["obstacles"] for k, v in o.items()
                                                                      if k != "kind"]
        if not all(math.isfinite(v) for v in vals):
            return {"errors": ["all values must be finite numbers"], "rejects": [], "warnings": [], "info": {}, "geom": {}}
        if min(doc["table"]["size"]) <= 0.05 or doc["table"]["top_height"] <= 0.1:
            return {"errors": ["table too small or too low"], "rejects": [], "warnings": [], "info": {}, "geom": {}}
        from .gen import FIELDS, KINDS, table_sdf, wall_dist
        for k, o in enumerate(doc["obstacles"]):
            miss = [f for f in FIELDS[o["kind"]] if f not in o or not o[f] > 0]
            if miss:
                return {"errors": [f"obstacle {k + 1} ({o['kind']}): size {', '.join(miss)} missing or not positive"],
                        "rejects": [], "warnings": [], "info": {}, "geom": {}}
        for lvl, msg in lite.check(doc):
            if msg.startswith("scene cannot be built"):
                return {"errors": [msg], "rejects": [], "warnings": [], "info": {}, "geom": {}}
            (rejects if "route" in msg else errors if lvl == "BLOCK" else warnings).append(msg)
        import torch
        fp = float(lite.footprint)
        st = lite.start_w[0, :2]
        sd = float(table_sdf(lite.lay_table[0], st))
        if sd < fp:
            errors.append(f"the robot overlaps the table (footprint {fp:.3f} m, centre {sd:.2f} m from the top's edge)")
        room = lite.lay_room[0]
        if float(room[0]) > 0.5:
            if float(wall_dist(room, st)) < fp:
                errors.append("the robot start is outside the walls or overlaps a wall")
            for k in range(len(doc["obstacles"])):
                if float(wall_dist(room, lite.lay_obst[0, k, 1:3])) < 0:
                    errors.append(f"obstacle {k + 1} is outside the walls")
            if float(wall_dist(room, lite.obj_start[0, :2])) < 0:
                errors.append("the table / bottle is outside the walls")
        held = [k + 1 for k, o in enumerate(doc["obstacles"]) if o["kind"] in KINDS[8:]]
        if held:
            warnings.append(f"obstacle{'s' if len(held) > 1 else ''} {', '.join(map(str, held))}: kind never used in "
                            "training (held-out kinds sofa_l, tripod, partition)")
        # bottle visibility from the start (GenEnv.visible_layouts: >= min_px bottle pixels, nearer than zmin = invalid)
        px, dist = self._bottle_pixels(doc)
        info["bottle_px"], info["min_px"] = px, int(G["start"]["min_px"])
        info["camera_bottle_m"] = round(dist, 3)
        if px is not None and (px < G["start"]["min_px"] or dist <= self.zmin):
            rejects.append(f"bottle not visible from the start ({px} px in the ZED view, the generator needs "
                           f">= {G['start']['min_px']}): camera models wait for a detection and never move")
        info.update({"bottle_depth_m": round(lite.bottle_depth(), 3), "start_table_m": round(lite.start_table_dist(), 3),
                     "camera_off_deg": round(lite.camera_off_deg(), 1)})
        return {"errors": errors, "rejects": rejects, "warnings": warnings, "info": info, "geom": self._geom(doc)}

    def _bottle_pixels(self, doc):
        lite = self.lite
        if self.rd is None:
            return None, 0.0
        import mujoco
        lay = (lite.obj_start, lite.start_w, lite.lay_table, lite.lay_obst, lite.lay_on, lite.lay_room)
        for a, v in self.q_start:
            self.d.qpos[a] = v
        self.app.apply(self.d, lay, 0)
        self.rd.update_scene(self.d, self.cam_id)
        seg = self.rd.render()
        hit = np.isin(seg[..., 0], self.bottle_ids) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        cam = self.d.cam_xpos[self.cam_id]
        R = self.d.cam_xmat[self.cam_id].reshape(3, 3)
        z = float(-(R[:, 2] @ (self.d.xpos[self.m.body("object").id] - cam)))    # planar depth of the bottle centre
        return int(hit.sum()), z

    def _geom(self, doc) -> dict:
        """Derived geometry for drawing: obstacle parts in each obstacle's own frame, dock, pre-dock, normal."""
        lite = self.lite
        out = {"obstacles": [], "dock": lite.dock(), "pre_dock": lite.pre_dock(), "normal": lite.normal(),
               "footprint": float(lite.footprint), "tall_z": float(lite.gen["obstacles"]["tall_z"])}
        for p in lite.obstacle_parts():
            o = lite.lay_obst[0, p["index"]]
            ox, oy, yaw = float(o[1]), float(o[2]), float(o[3])
            c, s = math.cos(-yaw), math.sin(-yaw)
            loc = lambda x, y: [round(c * (x - ox) - s * (y - oy), 4), round(s * (x - ox) + c * (y - oy), 4)]
            out["obstacles"].append({"kind": p["kind"], "top": round(p["top"], 3), "tall": p["tall"],
                                     "boxes": [[loc(*q) for q in b] for b in p["boxes"]],
                                     "discs": [[*loc(x, y), round(r, 4)] for x, y, r in p["discs"]]})
        tp = lite.table_parts()
        out["legs"] = [[round(x, 4), round(y, 4), round(r, 4)] for x, y, r in tp["legs"]]
        return out


# ---------------------------------------------------------------------------------------------- simulation
def pick_device(device: str = "auto") -> str:
    """auto: the GPU unless a training run is using it or it has < 3 GB free (cmrl.devsel), else the CPU (MuJoCo
    Warp's CPU kernels: impl="warp" on device "cpu"; about 5x slower). Call before torch / Warp start."""
    from .devsel import select_device
    d = select_device(["--device", {"auto": "auto", "cpu": "cpu"}.get(device, "cuda")])
    return "cuda:0" if d == "cuda" else "cpu"


class Lab:
    """Holds the environments and loaded models between requests. Use from one thread only (CUDA stream state)."""

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        if device == "cpu":
            from .devsel import force_warp_on_cpu
            force_warp_on_cpu()
        self.G = gen_cfg()
        self.envs: dict = {}
        self.pols: dict = {}
        self.tests: dict = {}
        self.rd = None

    # ---- environments
    def env(self, key: tuple):
        """key = (perception, route_map, cam, acc, legacy_model)."""
        if key not in self.envs:
            from .gen_evaluate import ACC_FRAMES
            from .genenv import GenEnv
            perception, route_map, cam, acc, legacy = key
            G = copy.deepcopy(self.G)
            if acc:
                G.setdefault("perception", {})["bottle_accum_frames"] = ACC_FRAMES
            env = GenEnv(1, gen=G, family="train", seed=0, auto_reset=False, device=self.device, cam_mode=cam,
                         perception=perception, route_map=route_map)
            if legacy:
                st = self.policy_net(legacy, "best")
                env.pc.update((st.camfwd or {}).get("perception", {}))
            self.envs[key] = env
        return self.envs[key]

    def policy_net(self, name: str, ckpt: str):
        key = (name, ckpt)
        if key not in self.pols:
            import torch
            dev = torch.device(self.device)
            kind, rd = MODEL[name]["kind"], run_dir(name)
            if not (rd / f"{ckpt}.pt").exists():
                raise ValueError(f"{rd.relative_to(ROOT)}/{ckpt}.pt does not exist")
            if kind == "student":
                from .student import load_gen_student
                self.pols[key] = load_gen_student(rd, ckpt, dev)[0]
            elif kind == "old":
                from .student import load_student
                self.pols[key] = load_student(rd, ckpt, dev)[0]
            elif kind == "teacher":
                from .evaluate import load_agent
                self.pols[key] = load_agent(rd, ckpt, dev)[0]
            elif kind == "residual":
                from .residual import load_residual
                self.pols[key] = load_residual(rd, ckpt, dev)[0]
        return self.pols[key]

    def make(self, model: str, ckpt: str, cam: str, runtime: str | None):
        """(env, policy or None) for one run. Policies with per-episode state are built fresh."""
        from .gen_evaluate import ExpertPolicy, StudentPolicy, TeacherPolicy
        kind = MODEL[model]["kind"]
        if runtime == "gen":
            acc = bool(json.loads((ROOT / "exports" / model / "policy.json").read_text())["gen"]
                       .get("perception", {}).get("bottle_accum_frames", 0))
            return self.env((True, "depth", cam, acc, None)), None
        if runtime == "teacher" or kind in ("teacher", "expert"):
            env = self.env((False, "truth" if model == "expert_full" else "depth", cam, False, None))
            if runtime == "teacher":
                return env, None
            if kind == "expert":
                return env, ExpertPolicy(model)
            return env, TeacherPolicy(self.policy_net(model, ckpt), model)
        if kind == "old":
            return self.env(("legacy", "depth", cam, False, model)), StudentPolicy(self.policy_net(model, "best"), model)
        env = self.env((True, "depth", cam, False, None))
        if kind == "est_expert":
            from .est_expert import EstimateExpertPolicy
            return env, EstimateExpertPolicy()
        if kind == "residual":
            return env, self.policy_net(model, ckpt)
        return env, StudentPolicy(self.policy_net(model, ckpt), model)

    # ---- scenes from the generator
    def generate(self, family: str, seed: int | None = None) -> dict:
        """A scene drawn by the project's generator: SceneSampler (cmrl.gen) for the family, kept only if the bottle
        is visible from the start (rendered) and a route exists (GenEnv.visible_layouts, as training and tests)."""
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family}")
        seed = int(seed) if seed not in (None, "") else int(time.time() * 1000) % 2**31
        env = self.env((False, "depth", "nominal", False, None))
        lay = env.visible_layouts(seed, 1, family)
        return layout_to_scene(lay, 0, f"{family}_seed{seed}", {"kind": "generated", "family": family, "seed": seed})

    def test_layout(self, family: str, index: int) -> dict:
        """Test layout `index` (0-511) of a family: the evaluation layouts of cmrl.gen_evaluate (seed 2026)."""
        import torch
        if family not in FAMILIES:
            raise ValueError(f"unknown family {family}")
        if family not in self.tests:
            p = cached_layout_file(self.G, family, 2026, 512, 512)
            if p.exists():
                self.tests[family] = tuple(t.to(self.device) for t in torch.load(p, map_location=self.device))
            else:
                from .gen_evaluate import family_layouts
                self.tests[family] = family_layouts(self.G, family, 2026, 512, self.device)
        i = int(index) % 512
        sc = layout_to_scene(self.tests[family], i, f"{family}_test{i:03d}",
                             {"kind": "test_layout", "family": family, "index": i})
        sc["evaluation"] = eval_outcomes(family, i)
        return sc

    # ---- one episode
    def simulate(self, scene: dict, model: str, ckpt: str = "best", cam: str = "nominal", seed: int = 0,
                 driver: str = "auto", record: bool = True) -> dict:
        """Run one episode. Returns a JSON-able result ("steps" per tick for the form), the robot-side trace
        ("_ticks", "_frames") and "_rows" for the video.

        driver "auto": a model with an export in exports/<model>/ is driven by that robot runtime (cmrl_gen_runtime.py
        fed the simulated sensors and ZED frames; cmrl_teacher_runtime.py fed the sensors and the measured-scene plan);
        others by the simulator-side policy. "policy" forces the simulator-side policy."""
        import torch
        from .gen import rect_dist, wall_dist
        from .sim2real import GOAL_LIFT, SimSensors, clean_cmd, env_command, load_runtime, runtime_kind
        if model not in MODEL:
            raise ValueError(f"unknown model {model}")
        kind = MODEL[model]["kind"]
        rk = runtime_kind(model) if driver == "auto" and ckpt == "best" else None
        env, pol = self.make(model, ckpt, cam, rk)
        doc = scene_doc(scene)
        lay = scene_layout_tensors(doc, env)
        camera = kind in CAMERA_KINDS or rk == "gen"
        dev, dt = env.dev, env.dt
        sens = SimSensors(env)
        gl = env.goal_lift
        env.goal_lift = (GOAL_LIFT, GOAL_LIFT)              # deployment default lift goal (bottle + 6.5 cm)
        plan, rt = None, None
        try:
            with torch.no_grad():
                env.g.manual_seed(int(seed))
                torch.manual_seed(int(seed))
                obs, goal = env.reset(layout=lay)
                if not env.perception:
                    env.sensors.read()
                sens.integrate()
                init = {"q_goal": env.arm_goal[0, :3].tolist(), "goal_lift": float(env.lift()[0]),
                        "stagger": int(env.stagger[0]), "kobuki_flip": False}
                if rk == "gen":
                    rt = load_runtime(model)
                    rt.reset({**sens.blind(), **sens.frame(), "q_goal": init["q_goal"]}, goal_lift=init["goal_lift"],
                             stagger=init["stagger"])
                elif rk == "teacher":
                    sys.path.insert(0, str(ROOT / "deploy"))
                    from teacher_scene import scene_plan
                    plan = scene_plan(env, doc, init["goal_lift"], 0)
                    rt = load_runtime(model, plan)
                    rt.reset({**sens.blind(), "q_goal": init["q_goal"]}, goal_lift=init["goal_lift"])
                gate = None if pol is None else getattr(pol, "gate", None)
                steps, ticks, rows = [], [], []
                frames = {"depth": [], "mask": [], "calib": []}
                outcome = reason = None
                end = near_t = grasp_t = None
                path = path_cam = 0.0
                min_clear = float("inf")
                fp = float(env.footprint)
                T = env.max_steps
                for t in range(T):
                    meas = sens.blind()
                    fr = sens.frame() if camera else None
                    base0 = env.base_pose()[0].clone()
                    d_true = float(env.reach_dist()[0])
                    held0 = bool(env.touches().all(-1)[0])
                    if rt is not None:
                        cmd = clean_cmd(rt.step({**meas, **(fr or {})}))
                        act = torch.tensor([cmd["action"]], dtype=torch.float32, device=dev)
                        d_gate, mb, ma = float(cmd["reach_distance"]), cmd["gate_base"], cmd["gate_arm"]
                        route = np.asarray(cmd.get("route_b", env.route_t[0].tolist()), float)
                        mp = rt.last["cam"].get("map") if rk == "gen" else None
                        mp = None if mp is None else mp[0].float().cpu().numpy()
                    else:
                        act, dg = pol.act(env, obs, goal)
                        d_gate = float(dg.reshape(-1)[0])
                        if gate is not None:
                            mb, ma = (float(x.reshape(-1)[0]) for x in gate(dg.reshape(-1)))
                        else:
                            mb = ma = None
                        c = env.cam
                        route = (c["route"][0] if "route" in c else env.route_t[0]).float().cpu().numpy()
                        mp = c["map"][0].float().cpu().numpy() if "map" in c else None
                    zone = "near" if d_gate <= D_NEAR else ("far" if d_gate >= D_FAR else "gray")
                    fi = -1
                    if fr is not None:
                        fi = len(frames["depth"])
                        frames["depth"].append(fr["depth"])
                        frames["mask"].append(fr["bottle_mask"])
                        K = fr["calib"]
                        frames["calib"].append([K["fx"], K["fy"], K["cx"], K["cy"]])
                    if record:
                        f = env.cam["frame"]
                        rows.append({"qpos": env.d.qpos[:].float().cpu().numpy().copy(),
                                     "goal": env.goal.float().cpu().numpy().copy(), "base": base0[None].cpu().numpy(),
                                     "depth": f["depth"].float().cpu().numpy().copy(),
                                     "mask": f["mask"].cpu().numpy().copy(),
                                     "map": None if mp is None else mp[None], "route": route[None, :3],
                                     "d_gate": np.array([d_gate]), "d_true": np.array([d_true]),
                                     "mb": np.array([np.nan if mb is None else mb]),
                                     "ma": np.array([np.nan if ma is None else ma]), "held": np.array([held0]),
                                     "a": act.float().cpu().numpy().copy(), "alive": np.array([True])})
                    out = env.step(act)
                    if not env.perception:
                        env.sensors.read()
                    sens.integrate()
                    if rt is None:
                        cmd = clean_cmd(env_command(env, d_gate, mb, ma, zone,
                                                    {"holding": held0, "route_b": route[:3].tolist()}))
                    ticks.append({"t": round(t * dt, 3), "frame": fi, "meas": meas, "cmd": cmd})
                    inf = out.info
                    b1 = inf["base_next"][0]
                    ds = float(torch.linalg.norm(b1[:2] - base0[:2]))
                    fwd = float((b1[0] - base0[0]) * torch.cos(base0[2]) + (b1[1] - base0[1]) * torch.sin(base0[2]))
                    path += ds
                    path_cam += ds if fwd < 0 else 0.0
                    R = env.rects[0:1]
                    dr = rect_dist(R, b1[None, :2])[0]
                    dr = torch.where(R[0, :, 7] > 0.5, dr, torch.full_like(dr, 1e3))
                    min_clear = min(min_clear, float(dr.min()) - fp)
                    held = bool(inf["held"][0])
                    if grasp_t is None and held:
                        grasp_t = round((t + 1) * dt, 2)
                    d1 = float(env.reach_dist(inf["base_next"], inf["ag_next"])[0])
                    if near_t is None and d1 <= D_NEAR:
                        near_t = round((t + 1) * dt, 2)
                    c_, s_ = math.cos(float(base0[2])), math.sin(float(base0[2]))
                    bx, by = float(base0[0]), float(base0[1])
                    steps.append({"t": round((t + 1) * dt, 2), "base": [round(bx, 4), round(by, 4), round(float(base0[2]), 4)],
                                  "zone": zone, "d": round(d_gate, 4), "d_true": round(d_true, 4),
                                  "gate_base": None if mb is None else round(float(mb), 3),
                                  "gate_arm": None if ma is None else round(float(ma), 3),
                                  "held": held0, "v": round(float(cmd["base_v"]), 3), "w": round(float(cmd["base_w"]), 3),
                                  "cf": float(act[0, 0]) < -0.02,
                                  "carrot": [round(bx + c_ * float(route[0]) - s_ * float(route[1]), 3),
                                             round(by + s_ * float(route[0]) + c_ * float(route[1]), 3)]})
                    obs, goal = out.obs, out.goal
                    if bool(inf["success"][0]):
                        outcome, end = "SUCCESS", t + 1
                        break
                    if bool(out.terminated[0]):
                        outcome, end = "FAILED", t + 1
                        if bool(inf["obstacle"][0]):
                            reason = ("wall contact" if float(wall_dist(env.lay_room[0], b1[:2])) < fp + 0.25
                                      else "obstacle contact")
                        else:
                            reason = next((txt for k, txt in (("chassis", "base hit the table"),
                                                              ("arm_strike", "arm hit the table"),
                                                              ("fell", "bottle fell off the table"),
                                                              ("tipped", "bottle tipped over"),
                                                              ("nonfinite", "simulation became unstable"))
                                           if k in inf and bool(inf[k][0])), "episode ended")
                        break
                if outcome is None:
                    outcome, end = "TIMEOUT", len(steps)
                    reason = (f"time limit ({T * dt:.0f} s) " + ("after reaching the bottle" if near_t is not None
                                                                 else "without reaching the bottle"))
                if record:                                     # final state, then hold it in the video
                    last = dict(rows[-1])
                    last.update({"qpos": env.d.qpos[:].float().cpu().numpy().copy(), "base": env.base_pose().cpu().numpy(),
                                 "held": np.array([bool(env.touches().all(-1)[0])])})
                    rows.append(last)
                    rows += [{**last, "alive": np.array([False])} for _ in range(15)]
                final_base = env.base_pose()[0].tolist()
                final_obj = env.obj_pos()[0].tolist()
        finally:
            env.goal_lift = gl
            sens.restore()
        segs, s0 = [], 0
        for k in range(1, len(steps) + 1):
            if k == len(steps) or steps[k]["zone"] != steps[s0]["zone"]:
                segs.append({"zone": steps[s0]["zone"], "t0": round(s0 * dt, 2), "t1": round(k * dt, 2)})
                s0 = k
        source = "robot_runtime" if rt is not None else "policy"
        return {"model": model, "label": MODEL[model]["label"], "group": MODEL[model]["group"], "kind": kind,
                "ckpt": ckpt if kind not in ("expert", "est_expert") else "-", "cam": cam, "seed": int(seed),
                "outcome": outcome, "reason": reason or "", "end_t": round(end * dt, 2), "near_t": near_t,
                "grasp_t": grasp_t, "path_m": round(path, 2),
                "camera_first_share": round(path_cam / path, 3) if path > 1e-6 else None,
                "min_clearance_m": None if not min_clear < 100 else round(min_clear, 3),   # no obstacle / wall: None
                "segments": segs, "driver": source, "runtime": rk if rt is not None else None,
                "export": f"exports/{model}" if rt is not None else None, "device": self.device,
                "final": {"base": [round(v, 4) for v in final_base], "obj": [round(v, 4) for v in final_obj]},
                "zone_thresholds": [D_NEAR, D_FAR], "dt": dt, "runtime_init": init, "scene_plan": plan,
                "steps": steps, "_ticks": ticks, "_frames": frames if camera else None, "_rows": rows, "_lay": lay}

    def render(self, res: dict, path: Path, scene_name: str):
        """Captioned video (cmrl.gen_video.render_episode): top view with the driven path, ZED depth + mask, the
        policy's own map."""
        from .gen_video import render_episode
        if self.rd is None:
            from .gen_render import GenRenderer
            self.rd = GenRenderer(self.G, 544, 544)
        oc = res["outcome"] + (f": {res['reason']}" if res["reason"] else "")
        render_episode(self.rd, res["_lay"], 0, res["_rows"], path, res["model"], scene_name, None, oc, res["dt"],
                       subtitle=f"scene {scene_name}" + (" (camera DR)" if res["cam"] == "dr" else ""))
        return path


def public(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def result_files(d: Path):
    """Run result records in a scene folder."""
    return [f for f in sorted(d.glob("*.json")) if f.name not in ("scene.json", "scene_plan.json")
            and not f.name.endswith("_robot.json")]


def run_files(scene: str, tag: str) -> dict:
    d = SCENES / scene
    v = int(time.time())
    out = {k: f"/files/{scene}/{n}?v={v}" for k, n in (("csv", f"{tag}_robot.csv"), ("json", f"{tag}_robot.json"),
                                                       ("frames", f"{tag}_frames.npz"), ("video", f"{tag}.mp4"))
           if (d / n).exists()}
    for k, n in (("setup", "setup.md"), ("sheet", "setup_sheet.png"), ("plan", "scene_plan.json")):
        if (d / n).exists():
            out[k] = f"/files/{scene}/{n}?v={v}"
    return out


def save_run(res: dict, out: Path, tag: str, doc: dict, chk: dict) -> dict:
    """Write the run's files (trace, record) and refresh setup.md; returns the public record."""
    from .sim2real import setup_md, write_trace
    res["warnings"] = chk.get("warnings", []) + chk.get("rejects", [])
    if res.get("scene_plan") is not None:
        (out / "scene_plan.json").write_text(json.dumps(res["scene_plan"], indent=1))
    res["trace"] = write_trace(res, out, tag, doc)
    pub = public(res)
    (out / f"{tag}.json").write_text(json.dumps(pub))
    setup_md(out, doc)
    return pub


# ---------------------------------------------------------------------------------------------- jobs
class Worker:
    """One thread does all simulation / rendering work; HTTP threads submit jobs and poll their state."""

    def __init__(self, device: str):
        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene-lab")
        self.lab = None
        self.device = device
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.busy = False

    def _lab(self):
        if self.lab is None:
            self.lab = Lab(self.device)
        return self.lab

    def call(self, fn, *a, timeout=600):
        return self.pool.submit(lambda: fn(self._lab(), *a)).result(timeout=timeout)

    def submit_run(self, req: dict, chk: dict) -> str:
        jid = uuid.uuid4().hex[:10]
        with self.lock:
            self.jobs[jid] = {"id": jid, "state": "queued", "progress": "waiting for the simulator", "results": [],
                              "error": None, "created": time.time()}
        self.pool.submit(self._run, jid, req, chk)
        return jid

    def _set(self, jid, **kw):
        with self.lock:
            self.jobs[jid].update(kw)

    def _run(self, jid: str, req: dict, chk: dict):
        try:
            lab = self._lab()
            doc = scene_doc(req["scene"])
            name = doc["name"]
            out = SCENES / name
            out.mkdir(parents=True, exist_ok=True)
            (out / "scene.json").write_text(json.dumps(doc, indent=1) + "\n")
            models = req.get("models") or [RECOMMENDED]
            ckpt, cam, seed = req.get("ckpt", "best"), req.get("cam", "nominal"), int(req.get("seed", 0))
            video = bool(req.get("video", True))
            for i, m in enumerate(models):
                ck = ckpt if MODEL[m]["kind"] not in ("expert", "est_expert") and \
                    (ckpt == "best" or (run_dir(m) / f"{ckpt}.pt").exists()) else "best"
                tag = result_tag(m, ck, cam, seed)
                first = not lab.envs
                self._set(jid, state="running", progress=f"simulating {m} ({i + 1}/{len(models)})"
                          + ("; the first run builds the simulator" if first else ""))
                t0 = time.time()
                res = lab.simulate(doc, m, ck, cam, seed, req.get("driver", "auto"), record=video)
                res["sim_s"] = round(time.time() - t0, 1)
                res["scene"] = name
                if video:
                    self._set(jid, progress=f"rendering the video of {m} ({i + 1}/{len(models)})")
                    lab.render(res, out / f"{tag}.mp4", name)
                    res["video"] = f"/files/{name}/{tag}.mp4?v={int(time.time())}"
                elif (out / f"{tag}.mp4").exists():
                    (out / f"{tag}.mp4").unlink()
                pub = save_run(res, out, tag, doc, chk)
                pub["files"] = run_files(name, tag)
                with self.lock:
                    self.jobs[jid]["results"].append(pub)
            self._set(jid, state="done", progress="done")
        except Exception as e:                        # noqa: BLE001 - reported to the form
            traceback.print_exc()
            self._set(jid, state="error", error=f"{type(e).__name__}: {e}", progress="failed")

    def job(self, jid: str) -> dict | None:
        with self.lock:
            j = self.jobs.get(jid)
            return None if j is None else json.loads(json.dumps(j))


# ---------------------------------------------------------------------------------------------- HTTP
def saved_scenes() -> list[dict]:
    out = []
    if SCENES.is_dir():
        for d in sorted(SCENES.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            f = d / "scene.json"
            if d.is_dir() and f.exists():
                try:
                    sc = json.loads(f.read_text())
                except json.JSONDecodeError:
                    continue
                runs = []
                for r in result_files(d):
                    try:
                        j = json.loads(r.read_text())
                        runs.append({"file": r.stem, "model": j["model"], "outcome": j["outcome"], "end_t": j["end_t"]})
                    except (json.JSONDecodeError, KeyError):
                        continue
                out.append({"name": d.name, "obstacles": len(sc.get("obstacles", [])), "runs": runs,
                            "mtime": d.stat().st_mtime})
    return out


def info_payload(device: str) -> dict:
    from realtest.scene_io import BOTTLE_R, FIELDS, ROUND_KINDS, TRAINED_KINDS
    G = gen_cfg()
    from .scene import load_task
    T = load_task()
    sizes = G["obstacles"]["sizes"]
    defaults = {k: {f: round(0.5 * (sizes[k][f][0] + sizes[k][f][1]), 3) for f in FIELDS[k]} for k in FIELDS}
    return {"models": list_models(), "recommended": RECOMMENDED, "families": [{"name": f, "label": FAMILY_LABEL[f]}
                                                                              for f in FAMILIES],
            "kinds": [{"kind": k, "fields": list(FIELDS[k]), "defaults": defaults[k], "ranges": sizes[k],
                       "trained": k in TRAINED_KINDS, "round": k in ROUND_KINDS} for k in FIELDS],
            "slots": int(G["obstacles"]["slots"]), "footprint": float(T["base"]["footprint_radius"]),
            "bottle_radius": BOTTLE_R, "table": {"height": G["table"]["height"], "rect_side": G["table"]["rect"]["side"],
                                                 "round_d": G["table"]["round"]["diameter"],
                                                 "oval": G["table"]["oval"], "desk": G["table"]["desk"]},
            "start_dist": G["start"]["dist"], "rate_hz": T["control"]["rate_hz"],
            "time_limit": G["episode"]["time_limit"], "device": device,
            "display": bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or sys.platform != "linux"),
            "scenes_dir": str(SCENES.relative_to(ROOT))}


def make_handler(worker: Worker, checker: Checker, viewer_procs: list, device: str):
    class H(BaseHTTPRequestHandler):
        server_version = "SceneLab/2"

        def log_message(self, fmt, *args):            # quiet: only errors
            if args and str(args[1]).startswith(("4", "5")):
                sys.stderr.write("scene-lab: " + fmt % args + "\n")

        def _json(self, obj, status=200):
            b = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):
            u = urlparse(self.path)
            p = unquote(u.path)
            if p in ("/", "/index.html"):
                b = HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)
            elif p == "/api/info":
                self._json(info_payload(device))
            elif p == "/api/scenes":
                self._json(saved_scenes())
            elif p.startswith("/api/scenes/"):
                d = SCENES / slug(p.rsplit("/", 1)[1])
                if not (d / "scene.json").exists():
                    return self._json({"error": "no such scene"}, 404)
                res = []
                for r in result_files(d):
                    try:
                        j = json.loads(r.read_text())
                    except json.JSONDecodeError:
                        continue
                    j["files"] = run_files(d.name, r.stem)
                    if "video" in j["files"]:
                        j["video"] = j["files"]["video"]
                    res.append(j)
                self._json({"scene": json.loads((d / "scene.json").read_text()), "results": res})
            elif p.startswith("/api/jobs/"):
                j = worker.job(p.rsplit("/", 1)[1])
                self._json(j if j else {"error": "no such job"}, 200 if j else 404)
            elif p.startswith("/files/"):
                self._file(p[len("/files/"):])
            else:
                self._json({"error": "not found"}, 404)

        def _file(self, rel: str):
            f = (SCENES / rel).resolve()
            if not f.is_relative_to(SCENES.resolve()) or not f.is_file():
                return self._json({"error": "not found"}, 404)
            size = f.stat().st_size
            ctype = {".mp4": "video/mp4", ".json": "application/json", ".csv": "text/csv; charset=utf-8",
                     ".md": "text/markdown; charset=utf-8", ".png": "image/png"}.get(f.suffix, "application/octet-stream")
            rng = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            a, b = 0, size - 1
            if rng and (rng.group(1) or rng.group(2)):
                if rng.group(1):
                    a = int(rng.group(1))
                    b = int(rng.group(2)) if rng.group(2) else size - 1
                else:
                    a = max(0, size - int(rng.group(2)))
                b = min(b, size - 1)
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(b - a + 1))
            self.end_headers()
            with f.open("rb") as fh:
                fh.seek(a)
                left = b - a + 1
                while left > 0:
                    chunk = fh.read(min(1 << 16, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    left -= len(chunk)

        def do_POST(self):
            p = urlparse(self.path).path
            try:
                body = self._body()
            except json.JSONDecodeError:
                return self._json({"error": "body is not JSON"}, 400)
            try:
                if p == "/api/check":
                    self._json(checker.check(body))
                elif p == "/api/generate":
                    self._json(worker.call(lambda lab: lab.generate(body.get("family", "train"), body.get("seed"))))
                elif p == "/api/test_layout":
                    self._json(worker.call(lambda lab: lab.test_layout(body.get("family", "train"),
                                                                       int(body.get("index", 0)))))
                elif p == "/api/run":
                    sc = body.get("scene", {})
                    chk = checker.check(sc)
                    if chk["errors"]:
                        return self._json({"error": "; ".join(chk["errors"])}, 400)
                    if chk["rejects"] and not body.get("allow_rejected"):
                        return self._json({"error": "the generator would reject this scene: " + "; ".join(chk["rejects"])
                                           + " (tick 'run anyway' to simulate it)"}, 400)
                    known = {m["name"] for m in list_models()}
                    bad = [m for m in body.get("models", []) if m not in known]
                    if bad:
                        return self._json({"error": f"unknown model(s): {', '.join(bad)}"}, 400)
                    if body.get("cam", "nominal") not in ("nominal", "dr"):
                        return self._json({"error": "cam must be nominal or dr"}, 400)
                    self._json({"job": worker.submit_run(body, chk)})
                elif p == "/api/viewer":
                    self._json(self._viewer(body))
                else:
                    self._json({"error": "not found"}, 404)
            except Exception as e:                    # noqa: BLE001
                traceback.print_exc()
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def _viewer(self, body: dict) -> dict:
            if sys.platform == "linux" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
                return {"error": "no display: start the Scene Lab from a desktop terminal to open the 3-D viewer"}
            sc = body.get("scene", {})
            chk = checker.check(sc)
            if chk["errors"]:
                return {"error": "; ".join(chk["errors"])}
            model = body.get("model") or RECOMMENDED
            if model not in {m["name"] for m in list_models()}:
                return {"error": f"unknown model {model}"}
            if MODEL[model]["kind"] in ("est_expert", "residual"):
                return {"error": f"{model}: the live viewer runs students, the teacher and the experts; use Run simulation"}
            doc = scene_doc(sc)
            d = SCENES / doc["name"]
            d.mkdir(parents=True, exist_ok=True)
            f = d / "scene.json"
            f.write_text(json.dumps(doc, indent=1) + "\n")
            from .sim2real import export_spec, runtime_kind
            name = model
            if runtime_kind(model) == "gen" and export_spec(model)["gen"].get("perception", {}).get("bottle_accum_frames"):
                name += "+acc"                         # as exported: bottle-acquisition pool on
            cmd = [sys.executable, "-m", "cmrl.play", name, "--gen", "--scene", str(f), "--episodes", "1", "--zed",
                   "--device", "cpu" if device == "cpu" else "auto"]
            if body.get("cam") == "dr":
                cmd += ["--cam", "dr"]
            log = (d / "viewer.log").open("w")
            viewer_procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
            return {"ok": True, "message": f"opening the MuJoCo viewer for {model} (it simulates first, a few seconds "
                                           "on the GPU, about half a minute on the CPU)",
                    "command": " ".join(["scripts/py.sh"] + cmd[1:])}

    return H


def serve(a, device: str):
    SCENES.mkdir(parents=True, exist_ok=True)
    worker, checker = Worker(device), Checker()
    procs: list = []
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(worker, checker, procs, device))
    url = f"http://{'127.0.0.1' if a.host in ('', '0.0.0.0') else a.host}:{a.port}"
    print(f"simulating on {device}", flush=True)
    print(f"Scene Lab running at {url}   (Ctrl+C to stop; scenes and results go to {SCENES.relative_to(ROOT)}/)",
          flush=True)
    checker.pool.submit(checker._init)
    if a.warm:
        worker.pool.submit(lambda: (worker._lab().env((True, "depth", "nominal", True, None)),
                                    worker._lab().env((False, "depth", "nominal", False, None))))
    if a.open:
        import webbrowser
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping", flush=True)
    finally:
        httpd.server_close()
        checker.close()
        worker.pool.shutdown(wait=False, cancel_futures=True)


def run_cli(a, device: str):
    scenes = load_scene_file(a.scene)
    lab, checker = Lab(device), Checker()
    try:
        _run_scenes(a, scenes, lab, checker)
    finally:
        lab.rd = None
        checker.close()


def _run_scenes(a, scenes, lab, checker):
    for sc in scenes:
        doc = scene_doc(sc)
        name = doc["name"]
        chk = checker.check(doc)
        for w in chk["warnings"]:
            print(f"{name}: warning: {w}")
        for w in chk["rejects"]:
            print(f"{name}: the generator would reject this scene: {w}")
        if chk["errors"] or (chk["rejects"] and not a.allow_rejected):
            print(f"{name}: not run: " + "; ".join(chk["errors"] + ([] if a.allow_rejected else chk["rejects"])))
            continue
        out = SCENES / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "scene.json").write_text(json.dumps(doc, indent=1) + "\n")
        for m in a.models:
            ck = a.ckpt if MODEL[m]["kind"] not in ("expert", "est_expert") else "best"
            t0 = time.time()
            res = lab.simulate(doc, m, ck, a.cam, a.seed, a.driver, record=a.video)
            res["sim_s"] = round(time.time() - t0, 1)
            res["scene"] = name
            line = f"{name}  {m}: {res['outcome']} at {res['end_t']:.1f} s"
            line += f" ({res['reason']})" if res["reason"] else ""
            line += f"; reached the bottle {res['near_t']:.1f} s" if res["near_t"] else "; did not reach the bottle"
            line += f"; driven by {'exports/' + m + ' runtime' if res['driver'] == 'robot_runtime' else 'the simulator-side policy'}"
            print(line + f"  [{res['sim_s']:.0f} s]\n    " + " | ".join(f"{s['zone']} {s['t0']:.1f}-{s['t1']:.1f}s"
                                                                       for s in res["segments"]), flush=True)
            tag = result_tag(m, ck, a.cam, a.seed)
            if a.video:
                lab.render(res, out / f"{tag}.mp4", name)
                res["video"] = f"/files/{name}/{tag}.mp4"
                print(f"    video: {(out / f'{tag}.mp4').relative_to(ROOT)}")
            save_run(res, out, tag, doc, chk)
            print(f"    robot trace: {(out / res['trace']['csv']).relative_to(ROOT)}", flush=True)
        print(f"  setup: {(out / 'setup.md').relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="auto: the GPU unless a training run uses it / no NVIDIA GPU (then the CPU)")
    ap.add_argument("--no-open", dest="open", action="store_false", help="do not open the browser")
    ap.add_argument("--no-warm", dest="warm", action="store_false", help="do not build the simulator at start")
    r = sub.add_parser("run", help="run a scene file without the web form")
    r.add_argument("scene", help="scene file (JSON or realtest YAML): one scene, or {\"scenes\": [...]}")
    r.add_argument("models", nargs="*", default=[RECOMMENDED])
    r.add_argument("--ckpt", default="best")
    r.add_argument("--cam", default="nominal", choices=["nominal", "dr"])
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--video", action="store_true")
    r.add_argument("--allow-rejected", action="store_true", help="run scenes the generator would reject")
    r.add_argument("--driver", default="auto", choices=["auto", "policy"],
                   help="auto: exported models are driven by their robot runtime (exports/<model>/)")
    r.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args()
    device = pick_device(a.device)
    if a.cmd == "run":
        bad = [m for m in a.models if m not in MODEL]
        if bad:
            ap.error(f"unknown model(s) {bad}; known: {', '.join(MODEL)}")
        run_cli(a, device)
    else:
        serve(a, device)


if __name__ == "__main__":
    main()
