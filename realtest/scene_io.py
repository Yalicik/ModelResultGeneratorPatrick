"""Scene files: load, save, a new template scene, frame changes, obstacle defaults (no torch, no simulator).

A scene file is the measurement sheet of deploy/teacher_scene.py (metres, degrees, one floor frame):
    robot_start: {x, y, camera_yaw_deg}       Kobuki centre, direction the ZED 2 looks
    table: {shape, size, top_height, center: {x, y, yaw_deg}}
    bottle: {x, y}
    room: none | {x_min, x_max, y_min, y_max}
    obstacles: [{kind, x, y, yaw_deg, <size fields>}, ...]

The robot frame (used by the set-up sheet and recommended for placing): origin = Kobuki centre at the start, +x = the
direction the ZED 2 looks, +y = 90 deg to its left seen from above.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "scenes" / "real"
RUNS = ROOT / "runs" / "real"

KOBUKI_R = 0.176              # Kobuki rim radius (tape measurements from the rim: add this to get the centre)
BOTTLE_R = 0.0325             # configs/task.yaml object radius
FOOTPRINT_R = 0.234           # configs/task.yaml base.footprint_radius (chassis, stack, camera, stowed arm)

# size fields per obstacle kind (cmrl.gen FIELDS), with defaults = middle of the training ranges (configs/gen.yaml)
FIELDS = {"box": ("w", "d", "h"), "cabinet": ("w", "d", "h"), "bin": ("r", "h"), "pole": ("r", "h", "base_r"),
          "chair": ("w", "seat", "back"), "stool": ("r", "h"), "side_table": ("w", "d", "h"), "bench": ("l", "d", "h"),
          "sofa_l": ("l1", "l2", "d", "seat", "back"), "tripod": ("r", "h"), "partition": ("w", "h")}
TRAINED_KINDS = ("box", "cabinet", "bin", "pole", "chair", "stool", "side_table", "bench")
ROUND_KINDS = ("bin", "pole", "stool", "tripod")          # no orientation


def obstacle_defaults(kind: str) -> dict:
    from cmrl.gen import load_gen
    sizes = load_gen()["obstacles"]["sizes"][kind]
    return {f: round(0.5 * (sizes[f][0] + sizes[f][1]), 3) for f in FIELDS[kind]}


def new_scene() -> dict:
    """Template in the robot frame: rect table straight ahead, near edge 1.2 m from the Kobuki centre, bottle 8 cm in
    from the edge. A starting point to edit, not a measured scene."""
    return {"robot_start": {"x": 0.0, "y": 0.0, "camera_yaw_deg": 0.0},
            "table": {"shape": "rect", "size": [0.60, 0.80], "top_height": 0.50,
                      "center": {"x": 1.50, "y": 0.0, "yaw_deg": 0.0}},
            "bottle": {"x": 1.28, "y": 0.0},
            "room": "none",
            "obstacles": []}


def normalise(sc: dict) -> dict:
    sc = copy.deepcopy(sc)
    for k in ("robot_start", "table", "bottle"):
        if k not in sc:
            raise ValueError(f"scene: '{k}' missing")
    t = sc["table"]
    if not isinstance(t["size"], (list, tuple)):
        t["size"] = [t["size"]]
    t["size"] = [float(s) for s in t["size"]]
    t["center"].setdefault("yaw_deg", 0.0)
    if not sc.get("room") or sc["room"] == "none":
        sc["room"] = "none"
    sc["obstacles"] = list(sc.get("obstacles") or [])
    for o in sc["obstacles"]:
        if o.get("kind") not in FIELDS:
            raise ValueError(f"obstacle kind {o.get('kind')!r}: one of {list(FIELDS)}")
        o.setdefault("yaw_deg", 0.0)
    return sc


def load(path) -> dict:
    return normalise(yaml.safe_load(Path(path).read_text()))


def _r(v, n=4):
    return round(float(v), n)


def clean(sc: dict) -> dict:
    """Rounded copy in the file's key order (1/10 mm, 1/100 deg)."""
    sc = normalise(sc)
    r = sc["robot_start"]
    t = sc["table"]
    out = {"robot_start": {"x": _r(r["x"]), "y": _r(r["y"]), "camera_yaw_deg": _r(r["camera_yaw_deg"], 2)},
           "table": {"shape": t["shape"], "size": [_r(s) for s in t["size"]], "top_height": _r(t["top_height"]),
                     "center": {"x": _r(t["center"]["x"]), "y": _r(t["center"]["y"]),
                                "yaw_deg": _r(t["center"]["yaw_deg"], 2)}},
           "bottle": {"x": _r(sc["bottle"]["x"]), "y": _r(sc["bottle"]["y"])},
           "room": sc["room"] if sc["room"] == "none" else {k: _r(sc["room"][k]) for k in ("x_min", "x_max", "y_min", "y_max")},
           "obstacles": []}
    for o in sc["obstacles"]:
        d = {"kind": o["kind"], "x": _r(o["x"]), "y": _r(o["y"])}
        if o["kind"] not in ROUND_KINDS:
            d["yaw_deg"] = _r(o.get("yaw_deg", 0.0), 2)
        d.update({f: _r(o[f]) for f in FIELDS[o["kind"]] if f in o})
        out["obstacles"].append(d)
    return out


HEADER = """# Hand-placed test scene (realtest editor, docs/REALTEST.md). Units: metres and degrees.
# Frame: {frame}
# Robot origin = Kobuki centre (midpoint between the drive wheels); camera_yaw_deg = the direction the ZED 2 looks.
"""


def is_robot_frame(sc: dict) -> bool:
    r = sc["robot_start"]
    return abs(r["x"]) < 1e-9 and abs(r["y"]) < 1e-9 and abs(r["camera_yaw_deg"]) < 1e-9


def dumps(sc: dict, note: str = "") -> str:
    c = clean(sc)
    frame = ("robot frame (origin Kobuki centre, +x camera direction, +y left)" if is_robot_frame(c)
             else "floor frame (fixed origin and +x on the floor, +y 90 deg left, angles counter-clockwise)")
    head = HEADER.format(frame=frame) + "".join(f"# {ln}\n" for ln in note.splitlines() if note)
    body = {k: c[k] for k in ("robot_start", "table", "bottle", "room")}
    txt = yaml.safe_dump(body, sort_keys=False, default_flow_style=None)
    if c["obstacles"]:
        txt += "obstacles:\n" + "".join(f"  - {json.dumps(o, separators=(', ', ': '))}\n".replace('"', "")
                                        for o in c["obstacles"])
    else:
        txt += "obstacles: []\n"
    return head + "\n" + txt


def save(sc: dict, path, note: str = "") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    txt = dumps(sc, note)
    if normalise(yaml.safe_load(txt)) != normalise(clean(sc)):          # the file must read back to the same scene
        raise RuntimeError("scene_io.save: round trip mismatch")
    p.write_text(txt)
    return p


def scene_hash(sc: dict) -> str:
    return hashlib.sha1(json.dumps(clean(sc), sort_keys=True).encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------------------------- frames
def _wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def robot_tf(sc: dict):
    """(x0, y0, cam_yaw_rad) of the robot start in the floor frame."""
    r = sc["robot_start"]
    return float(r["x"]), float(r["y"]), math.radians(float(r["camera_yaw_deg"]))


def floor_to_robot(sc: dict, x, y):
    x0, y0, a = robot_tf(sc)
    c, s = math.cos(a), math.sin(a)
    dx, dy = float(x) - x0, float(y) - y0
    return c * dx + s * dy, -s * dx + c * dy


def robot_to_floor(sc: dict, u, v):
    x0, y0, a = robot_tf(sc)
    c, s = math.cos(a), math.sin(a)
    return x0 + c * float(u) - s * float(v), y0 + s * float(u) + c * float(v)


def to_robot_frame(sc: dict) -> dict:
    """The same scene expressed in the robot frame. Walls stay axis-aligned only for rotations by multiples of 90 deg."""
    sc = normalise(sc)
    a_deg = float(sc["robot_start"]["camera_yaw_deg"])
    out = copy.deepcopy(sc)
    out["robot_start"] = {"x": 0.0, "y": 0.0, "camera_yaw_deg": 0.0}
    c = sc["table"]["center"]
    u, v = floor_to_robot(sc, c["x"], c["y"])
    out["table"]["center"] = {"x": u, "y": v, "yaw_deg": _wrap_deg(float(c.get("yaw_deg", 0.0)) - a_deg)}
    u, v = floor_to_robot(sc, sc["bottle"]["x"], sc["bottle"]["y"])
    out["bottle"] = {"x": u, "y": v}
    for o, o2 in zip(sc["obstacles"], out["obstacles"]):
        o2["x"], o2["y"] = floor_to_robot(sc, o["x"], o["y"])
        o2["yaw_deg"] = _wrap_deg(float(o.get("yaw_deg", 0.0)) - a_deg)
    if sc["room"] != "none":
        q = a_deg / 90.0
        if abs(q - round(q)) > 1e-6:
            raise ValueError("walls: the robot frame is rotated by a non-multiple of 90 deg from the room; "
                             "keep the floor frame or remove the walls")
        R = sc["room"]
        pts = [floor_to_robot(sc, x, y) for x in (R["x_min"], R["x_max"]) for y in (R["y_min"], R["y_max"])]
        out["room"] = {"x_min": min(p[0] for p in pts), "x_max": max(p[0] for p in pts),
                       "y_min": min(p[1] for p in pts), "y_max": max(p[1] for p in pts)}
    return out


def translate(sc: dict, key, dx: float, dy: float, bottle_follows: bool = True):
    """Move one object in place. key: 'robot' | 'table' | 'bottle' | ('obst', i) | 'room'."""
    if key == "robot":
        sc["robot_start"]["x"] += dx
        sc["robot_start"]["y"] += dy
    elif key == "table":
        sc["table"]["center"]["x"] += dx
        sc["table"]["center"]["y"] += dy
        if bottle_follows:
            sc["bottle"]["x"] += dx
            sc["bottle"]["y"] += dy
    elif key == "bottle":
        sc["bottle"]["x"] += dx
        sc["bottle"]["y"] += dy
    elif isinstance(key, tuple) and key[0] == "obst":
        o = sc["obstacles"][key[1]]
        o["x"] += dx
        o["y"] += dy
    elif key == "room" and sc["room"] != "none":
        for k, d in (("x_min", dx), ("x_max", dx), ("y_min", dy), ("y_max", dy)):
            sc["room"][k] += d


def rotate(sc: dict, key, ddeg: float, bottle_follows: bool = True):
    """Rotate one object about its own centre (the table carries the bottle along)."""
    if key == "robot":
        sc["robot_start"]["camera_yaw_deg"] = _wrap_deg(sc["robot_start"]["camera_yaw_deg"] + ddeg)
    elif key == "table":
        c = sc["table"]["center"]
        c["yaw_deg"] = _wrap_deg(float(c.get("yaw_deg", 0.0)) + ddeg)
        if bottle_follows:
            a = math.radians(ddeg)
            bx, by = sc["bottle"]["x"] - c["x"], sc["bottle"]["y"] - c["y"]
            sc["bottle"]["x"] = c["x"] + math.cos(a) * bx - math.sin(a) * by
            sc["bottle"]["y"] = c["y"] + math.sin(a) * bx + math.cos(a) * by
    elif isinstance(key, tuple) and key[0] == "obst":
        o = sc["obstacles"][key[1]]
        o["yaw_deg"] = _wrap_deg(float(o.get("yaw_deg", 0.0)) + ddeg)


def position(sc: dict, key):
    if key == "robot":
        return sc["robot_start"]["x"], sc["robot_start"]["y"]
    if key == "table":
        return sc["table"]["center"]["x"], sc["table"]["center"]["y"]
    if key == "bottle":
        return sc["bottle"]["x"], sc["bottle"]["y"]
    if isinstance(key, tuple) and key[0] == "obst":
        o = sc["obstacles"][key[1]]
        return o["x"], o["y"]
    if key == "room" and sc["room"] != "none":
        R = sc["room"]
        return 0.5 * (R["x_min"] + R["x_max"]), 0.5 * (R["y_min"] + R["y_max"])
    return None


def label(sc: dict, key) -> str:
    if isinstance(key, tuple):
        return f"obstacle {key[1] + 1}: {sc['obstacles'][key[1]]['kind']}"
    return {"robot": "robot start", "table": "table", "bottle": "bottle", "room": "room walls"}[key]
