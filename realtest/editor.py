"""Top-view scene editor: place the robot start, the table, the bottle and obstacles by hand; live scene check.

    scripts/py.sh -m realtest edit [scenes/real/NAME.yaml]

Mouse (left canvas)
    drag an object          move it (snapped to 1 cm; the table carries the bottle along unless unticked)
    drag the white handle   in front of the robot: turn the robot start (snapped to 1 deg)
    wheel on the selection  rotate it 1 deg (with Shift 5 deg); wheel elsewhere: zoom
    toolbar                 pan / zoom / home (leave the pan or zoom mode to drag objects again)
Keys (click the canvas first)
    arrows                  nudge 1 cm (Shift: 10 cm)          [ ]  rotate 1 deg (with Shift: 5 deg)
    Delete                  remove the selected obstacle       Ctrl+Z / Ctrl+Y  undo / redo     Ctrl+S  save
Right panel: exact values of the selection (Enter applies), add / remove obstacles, walls, robot frame, the scene
check (trained ranges and route), and "Generate results" (python -m realtest generate, then the expected path is
drawn on the canvas).
"""
from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from . import scene_io as S
from .scene_io import BOTTLE_R, FIELDS, KOBUKI_R, RUNS, SCENES


class EditorModel:
    """Scene + selection + edit operations, without any GUI (tests/test_realtest.py drives it directly)."""

    def __init__(self, sc: dict | None = None, path=None):
        self.sc = S.normalise(sc or S.new_scene())
        self.path = Path(path) if path else None
        self.sel = "robot"
        self.undo_stack, self.redo_stack = [], []
        self.dirty = False
        self.snap = 0.01
        self.snap_deg = 1.0
        self.bottle_follows = True
        self._drag = None

    # ------------------------------------------------------------------ structure
    def keys(self):
        k = ["robot", "table", "bottle"] + [("obst", i) for i in range(len(self.sc["obstacles"]))]
        return k + (["room"] if self.sc["room"] != "none" else [])

    def push(self):
        self.undo_stack.append(copy.deepcopy(self.sc))
        del self.undo_stack[:-200]
        self.redo_stack.clear()
        self.dirty = True

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(copy.deepcopy(self.sc))
            self.sc = self.undo_stack.pop()
            self._fix_sel()
            self.dirty = True

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(copy.deepcopy(self.sc))
            self.sc = self.redo_stack.pop()
            self._fix_sel()
            self.dirty = True

    def _fix_sel(self):
        if self.sel not in self.keys():
            self.sel = "robot"

    # ------------------------------------------------------------------ picking
    def hit(self, x: float, y: float, lite) -> str | tuple | None:
        """Object under the floor point (x, y): the robot's heading handle first, then the bottle, the robot,
        obstacles, the table, the walls."""
        from .draw import heading_handle
        hx, hy = heading_handle(self.sc)
        if math.hypot(x - hx, y - hy) <= 0.06:
            return "robot_handle"
        b = self.sc["bottle"]
        if math.hypot(x - b["x"], y - b["y"]) <= BOTTLE_R + 0.025:
            return "bottle"
        r = self.sc["robot_start"]
        if math.hypot(x - r["x"], y - r["y"]) <= KOBUKI_R:
            return "robot"
        k = lite.obstacle_hit(x, y) if lite is not None else None
        if k is not None:
            return ("obst", k)
        if lite is not None and float(lite.table_sdf_grid([x], [y])[0, 0]) <= 0.0:
            return "table"
        if self.sc["room"] != "none":
            R = self.sc["room"]
            d = min(abs(x - R["x_min"]), abs(x - R["x_max"]), abs(y - R["y_min"]), abs(y - R["y_max"]))
            if d <= 0.08:
                return "room"
        return None

    # ------------------------------------------------------------------ dragging
    def drag_start(self, key, x, y):
        dirty0 = self.dirty
        self.push()
        if key == "robot_handle":
            self.sel = "robot"
        elif key is not None:
            self.sel = key
        self._drag = {"key": key, "mouse": (x, y), "dirty0": dirty0,
                      "pos": S.position(self.sc, "robot" if key == "robot_handle" else key)}

    def drag_to(self, x, y):
        d = self._drag
        if d is None or d["key"] is None:
            return
        if d["key"] == "robot_handle":
            r = self.sc["robot_start"]
            a = math.degrees(math.atan2(y - r["y"], x - r["x"]))
            r["camera_yaw_deg"] = round(a / self.snap_deg) * self.snap_deg
            return
        mx, my = d["mouse"]
        px, py = d["pos"]
        snap = (lambda v: round(v / self.snap) * self.snap) if self.snap else (lambda v: v)
        nx, ny = snap(px + x - mx), snap(py + y - my)
        cx, cy = S.position(self.sc, d["key"])
        S.translate(self.sc, d["key"], nx - cx, ny - cy, self.bottle_follows)

    def drag_end(self):
        d, self._drag = self._drag, None
        if d is not None and self.undo_stack and self.undo_stack[-1] == self.sc:
            self.undo_stack.pop()                       # nothing changed (a click)
            self.dirty = d["dirty0"]

    @property
    def dragging(self):
        return self._drag is not None

    # ------------------------------------------------------------------ edits
    def nudge(self, dx, dy):
        if self.sel is None:
            return
        self.push()
        S.translate(self.sc, self.sel, dx, dy, self.bottle_follows)

    def rotate(self, ddeg):
        if self.sel in ("robot", "table") or (isinstance(self.sel, tuple) and
                                              self.sc["obstacles"][self.sel[1]]["kind"] not in S.ROUND_KINDS):
            self.push()
            S.rotate(self.sc, self.sel, ddeg, self.bottle_follows)

    def add_obstacle(self, kind: str, x: float | None = None, y: float | None = None):
        if len(self.sc["obstacles"]) >= 7:
            raise ValueError("at most 7 obstacles (the model's obstacle slots)")
        if x is None:                                   # beside the straight line to the bottle, half way
            r, b = self.sc["robot_start"], self.sc["bottle"]
            mx, my = 0.5 * (r["x"] + b["x"]), 0.5 * (r["y"] + b["y"])
            a = math.atan2(b["y"] - r["y"], b["x"] - r["x"])
            x, y = round(mx - 0.9 * math.sin(a), 2), round(my + 0.9 * math.cos(a), 2)
        self.push()
        o = {"kind": kind, "x": float(x), "y": float(y), "yaw_deg": 0.0, **S.obstacle_defaults(kind)}
        self.sc["obstacles"].append(o)
        self.sel = ("obst", len(self.sc["obstacles"]) - 1)

    def delete_selected(self):
        if isinstance(self.sel, tuple):
            self.push()
            del self.sc["obstacles"][self.sel[1]]
            self.sel = "robot"
        elif self.sel == "room":
            self.push()
            self.sc["room"] = "none"
            self.sel = "robot"

    def set_walls(self, on: bool, lite=None):
        if on == (self.sc["room"] != "none"):
            return
        self.push()
        if not on:
            self.sc["room"] = "none"
            if self.sel == "room":
                self.sel = "robot"
            return
        from .draw import scene_extent
        if lite is not None:
            lite.set(self.sc)
            (x0, x1), (y0, y1) = scene_extent(self.sc, lite, margin=0.8)
        else:
            x0, x1, y0, y1 = -1.5, 3.5, -2.5, 2.5
        self.sc["room"] = {"x_min": math.floor(x0 * 10) / 10, "x_max": math.ceil(x1 * 10) / 10,
                           "y_min": math.floor(y0 * 10) / 10, "y_max": math.ceil(y1 * 10) / 10}
        self.sel = "room"

    def to_robot_frame(self):
        new = S.to_robot_frame(self.sc)
        self.push()
        self.sc = new

    # ------------------------------------------------------------------ fields of the selection
    def fields(self, key=None):
        """[(name, value string, choices or None)] of an object, in display order."""
        key = self.sel if key is None else key
        f = lambda v: f"{float(v):.4f}".rstrip("0").rstrip(".") if v is not None else ""
        sc = self.sc
        if key == "robot":
            r = sc["robot_start"]
            return [("x", f(r["x"]), None), ("y", f(r["y"]), None), ("camera_yaw_deg", f(r["camera_yaw_deg"]), None)]
        if key == "table":
            t = sc["table"]
            return [("shape", t["shape"], ("rect", "round", "oval")),
                    ("size", ", ".join(f(s) for s in t["size"]), None), ("top_height", f(t["top_height"]), None),
                    ("x", f(t["center"]["x"]), None), ("y", f(t["center"]["y"]), None),
                    ("yaw_deg", f(t["center"].get("yaw_deg", 0.0)), None)]
        if key == "bottle":
            return [("x", f(sc["bottle"]["x"]), None), ("y", f(sc["bottle"]["y"]), None)]
        if isinstance(key, tuple):
            o = sc["obstacles"][key[1]]
            out = [("kind", o["kind"], tuple(FIELDS)), ("x", f(o["x"]), None), ("y", f(o["y"]), None)]
            if o["kind"] not in S.ROUND_KINDS:
                out.append(("yaw_deg", f(o.get("yaw_deg", 0.0)), None))
            return out + [(n, f(o.get(n)), None) for n in FIELDS[o["kind"]]]
        if key == "room" and sc["room"] != "none":
            return [(n, f(sc["room"][n]), None) for n in ("x_min", "x_max", "y_min", "y_max")]
        return []

    def set_fields(self, values: dict, key=None):
        """Apply {name: string} to an object. Raises ValueError on a bad number (nothing changed then)."""
        key = self.sel if key is None else key
        new = copy.deepcopy(self.sc)
        num = lambda s: float(str(s).replace(",", ".")) if str(s).strip() else 0.0
        if key == "robot":
            for n in ("x", "y", "camera_yaw_deg"):
                if n in values:
                    new["robot_start"][n] = num(values[n])
        elif key == "table":
            t = new["table"]
            if "shape" in values and values["shape"] != t["shape"]:
                t["shape"] = values["shape"]
                d = max(t["size"])
                t["size"] = {"rect": [t["size"][0], t["size"][-1]], "round": [min(max(d, 0.6), 1.0)],
                             "oval": [1.3, 0.7]}[t["shape"]]
                values = {k: v for k, v in values.items() if k != "size"}
            if "size" in values:
                parts = [num(p) for p in str(values["size"]).replace(";", ",").split(",") if p.strip()]
                need = 1 if t["shape"] == "round" else 2
                if len(parts) != need:
                    raise ValueError(f"table size: {need} value(s) for a {t['shape']} table")
                t["size"] = parts
            if "top_height" in values:
                t["top_height"] = num(values["top_height"])
            nx = num(values["x"]) if "x" in values else t["center"]["x"]
            ny = num(values["y"]) if "y" in values else t["center"]["y"]
            dyaw = (num(values["yaw_deg"]) - t["center"].get("yaw_deg", 0.0)) if "yaw_deg" in values else 0.0
            S.translate(new, "table", nx - t["center"]["x"], ny - t["center"]["y"], self.bottle_follows)
            if abs(dyaw) > 1e-9:
                S.rotate(new, "table", dyaw, self.bottle_follows)
        elif key == "bottle":
            for n in ("x", "y"):
                if n in values:
                    new["bottle"][n] = num(values[n])
        elif isinstance(key, tuple):
            o = new["obstacles"][key[1]]
            if "kind" in values and values["kind"] != o["kind"]:
                kind = values["kind"]
                o.clear()
                o.update({"kind": kind, "x": self.sc["obstacles"][key[1]]["x"], "y": self.sc["obstacles"][key[1]]["y"],
                          "yaw_deg": self.sc["obstacles"][key[1]].get("yaw_deg", 0.0), **S.obstacle_defaults(kind)})
                values = {k: v for k, v in values.items() if k in ("x", "y", "yaw_deg")}
            for n, v in values.items():
                if n != "kind":
                    o[n] = num(v)
        elif key == "room":
            for n, v in values.items():
                new["room"][n] = num(v)
            R = new["room"]
            if R["x_max"] <= R["x_min"] or R["y_max"] <= R["y_min"]:
                raise ValueError("room: max must be larger than min")
        S.normalise(new)
        if new != self.sc:
            self.push()
            self.sc = new

    # ------------------------------------------------------------------ files
    def save(self, path=None) -> Path:
        p = Path(path) if path else self.path
        if p is None:
            raise ValueError("no file name")
        S.save(self.sc, p)
        self.path, self.dirty = p, False
        return p


# ====================================================================================================== Tk window
def fit_view(ax, xl, yl):
    """Widen the x or y range so that 1 m is as long on both axes in the current axes box (no aspect warnings)."""
    bb = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    ratio = (bb.width * fw) / max(bb.height * fh, 1e-6)
    (x0, x1), (y0, y1) = xl, yl
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if w / h < ratio:
        w = h * ratio
    else:
        h = w / ratio
    return (cx - w / 2, cx + w / 2), (cy - h / 2, cy + h / 2)


def bundle_dir(path) -> Path | None:
    return (RUNS / Path(path).stem) if path else None


def expected_overlay(path, sc):
    """(floor path (n, 2), zones, outdated, arm) of the scene's bundle, or None."""
    import csv
    import json
    b = bundle_dir(path)
    if b is None or not (b / "bundle.json").exists():
        return None
    meta = json.loads((b / "bundle.json").read_text())
    f = b / meta["sim_dir"] / "commands_pmc.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    from .draw import odom_to_floor
    snap = S.load(b / "scene.yaml")
    xy = odom_to_floor(snap, [[float(r["exp_odom_x"]), float(r["exp_odom_y"])] for r in rows], meta.get("flip", False))
    zones = [r.get("zone") or "far" for r in rows]
    return xy, zones, S.scene_hash(sc) != meta["scene_hash"], meta["arm"]


class EditorApp:
    def __init__(self, model: EditorModel):
        import tkinter as tk
        from tkinter import ttk

        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        from .lite import LiteScene
        self.tk, self.ttk = tk, ttk
        self.m = model
        self.lite = LiteScene()
        self.issues = []
        self.view = None
        self.gen_proc = None
        self.show_expected = True
        root = self.root = tk.Tk()
        root.geometry("1450x930")
        left = ttk.Frame(root)
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(root, width=430)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self.fig = Figure(figsize=(9, 9), dpi=100)
        self.ax = self.fig.add_axes([0.07, 0.06, 0.9, 0.9])
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.toolbar = NavigationToolbar2Tk(self.canvas, left, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="bottom", fill="x")
        self.status = ttk.Label(left, text="", anchor="w")
        self.status.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        for ev, fn in (("button_press_event", self.on_press), ("motion_notify_event", self.on_motion),
                       ("button_release_event", self.on_release), ("scroll_event", self.on_scroll),
                       ("key_press_event", self.on_key)):
            self.canvas.mpl_connect(ev, fn)
        self._build_panel(right)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind_all("<Control-s>", lambda e: self.save())
        self.redraw(check=True, reset_view=True)
        self.refresh_panel()

    # ------------------------------------------------------------------ panel
    def _build_panel(self, p):
        tk, ttk = self.tk, self.ttk
        pad = {"padx": 6, "pady": 3}
        f = ttk.Frame(p)
        f.pack(fill="x", **pad)
        for txt, fn in (("New", self.new), ("Open…", self.open), ("Save", self.save), ("Save as…", self.save_as)):
            ttk.Button(f, text=txt, command=fn, width=9).pack(side="left", padx=2)
        self.file_lbl = ttk.Label(p, text="", foreground="#555")
        self.file_lbl.pack(fill="x", **pad)

        ttk.Label(p, text="Objects", font=("TkDefaultFont", 10, "bold")).pack(anchor="w", **pad)
        self.objlist = tk.Listbox(p, height=8, exportselection=False)
        self.objlist.pack(fill="x", **pad)
        self.objlist.bind("<<ListboxSelect>>", self.on_list)

        self.fields_frame = ttk.LabelFrame(p, text="Selected")
        self.fields_frame.pack(fill="x", **pad)
        self.entries = {}

        f = ttk.Frame(p)
        f.pack(fill="x", **pad)
        self.kind_var = tk.StringVar(value="box")
        ttk.Combobox(f, textvariable=self.kind_var, values=list(FIELDS), width=11, state="readonly").pack(side="left")
        ttk.Button(f, text="Add obstacle", command=self.add_obstacle).pack(side="left", padx=3)
        ttk.Button(f, text="Remove selected", command=self.delete).pack(side="left", padx=3)

        f = ttk.Frame(p)
        f.pack(fill="x", **pad)
        self.walls_var = tk.BooleanVar(value=self.m.sc["room"] != "none")
        ttk.Checkbutton(f, text="Walls", variable=self.walls_var, command=self.toggle_walls).pack(side="left")
        self.snap_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Snap 1 cm / 1°", variable=self.snap_var, command=self.toggle_snap).pack(side="left", padx=6)
        self.follow_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Bottle moves with table", variable=self.follow_var,
                        command=lambda: setattr(self.m, "bottle_follows", self.follow_var.get())).pack(side="left")
        f = ttk.Frame(p)
        f.pack(fill="x", **pad)
        ttk.Button(f, text="Express in robot frame", command=self.robot_frame).pack(side="left")
        self.exp_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Show expected path", variable=self.exp_var,
                        command=lambda: self.redraw(check=False)).pack(side="left", padx=6)

        ttk.Label(p, text="Scene check", font=("TkDefaultFont", 10, "bold")).pack(anchor="w", **pad)
        self.check_txt = tk.Text(p, height=13, wrap="word", font=("TkDefaultFont", 9))
        self.check_txt.pack(fill="x", **pad)
        for tag, col in (("BLOCK", "#c00000"), ("WARN", "#b36b00"), ("OK", "#1b7a2b"), ("INFO", "#333333")):
            self.check_txt.tag_configure(tag, foreground=col)

        ttk.Label(p, text="Results", font=("TkDefaultFont", 10, "bold")).pack(anchor="w", **pad)
        f = ttk.Frame(p)
        f.pack(fill="x", **pad)
        self.arm_var = tk.StringVar(value="auto")
        ttk.Label(f, text="arm").pack(side="left")
        ttk.Combobox(f, textvariable=self.arm_var, values=["auto", "virtual", "real"], width=8,
                     state="readonly").pack(side="left", padx=3)
        self.gen_btn = ttk.Button(f, text="Generate results", command=self.generate)
        self.gen_btn.pack(side="left", padx=3)
        f = ttk.Frame(p)
        f.pack(fill="x", **pad)
        ttk.Button(f, text="Open video", command=lambda: self.open_file("video")).pack(side="left", padx=2)
        ttk.Button(f, text="Open set-up sheet", command=lambda: self.open_file("sheet")).pack(side="left", padx=2)
        ttk.Button(f, text="Open folder", command=lambda: self.open_file("folder")).pack(side="left", padx=2)
        self.gen_lbl = ttk.Label(p, text="", foreground="#555", wraplength=410, justify="left")
        self.gen_lbl.pack(fill="x", **pad)

    def refresh_panel(self):
        ttk, tk = self.ttk, self.tk
        m = self.m
        name = str(m.path.relative_to(S.ROOT)) if m.path and m.path.is_relative_to(S.ROOT) else (str(m.path) if m.path else "(not saved)")
        self.file_lbl.config(text=name + ("   * unsaved changes" if m.dirty else ""))
        self.root.title(f"realtest scene editor — {name}{' *' if m.dirty else ''}")
        keys = m.keys()
        self.objlist.delete(0, "end")
        for k in keys:
            self.objlist.insert("end", S.label(m.sc, k))
        if m.sel in keys:
            i = keys.index(m.sel)
            self.objlist.selection_clear(0, "end")
            self.objlist.selection_set(i)
            self.objlist.see(i)
        for w in self.fields_frame.winfo_children():
            w.destroy()
        self.entries = {}
        self.fields_frame.config(text=f"Selected: {S.label(m.sc, m.sel)}" if m.sel in keys else "Selected")
        units = {"camera_yaw_deg": "deg", "yaw_deg": "deg"}
        for row, (n, v, choices) in enumerate(m.fields()):
            ttk.Label(self.fields_frame, text=n).grid(row=row, column=0, sticky="w", padx=4, pady=1)
            var = tk.StringVar(value=v)
            if choices:
                w = ttk.Combobox(self.fields_frame, textvariable=var, values=list(choices), state="readonly", width=16)
                w.bind("<<ComboboxSelected>>", lambda e: self.apply_fields())
            else:
                w = ttk.Entry(self.fields_frame, textvariable=var, width=18)
                w.bind("<Return>", lambda e: self.apply_fields())
                w.bind("<KP_Enter>", lambda e: self.apply_fields())
            w.grid(row=row, column=1, sticky="w", padx=4, pady=1)
            ttk.Label(self.fields_frame, text=units.get(n, "" if choices or n == "kind" else "m")).grid(row=row, column=2, sticky="w")
            self.entries[n] = var
        if self.entries:
            ttk.Button(self.fields_frame, text="Apply", command=self.apply_fields).grid(row=len(self.entries), column=1,
                                                                                        sticky="w", padx=4, pady=3)
        self.walls_var.set(m.sc["room"] != "none")

    def show_check(self):
        t = self.check_txt
        t.config(state="normal")
        t.delete("1.0", "end")
        L = self.lite
        if not self.issues:
            t.insert("end", "OK: inside the trained ranges, route feasible\n", "OK")
        for lvl, msg in self.issues:
            t.insert("end", f"{lvl}: {msg}\n", lvl)
        try:
            r, b = self.m.sc["robot_start"], self.m.sc["bottle"]
            dx, dy, _ = L.dock()
            t.insert("end", "\n", "INFO")
            t.insert("end", f"bottle {100 * L.bottle_depth():.1f} cm in from the table edge (trained 5–20)\n", "INFO")
            t.insert("end", f"start {L.start_table_dist():.2f} m from the table edge (trained 0.6–3.5)\n", "INFO")
            t.insert("end", f"camera {L.camera_off_deg():.0f}° off the bottle direction (trained ≤ 34)\n", "INFO")
            t.insert("end", f"Kobuki centre → bottle {math.hypot(b['x'] - r['x'], b['y'] - r['y']):.3f} m; "
                            f"start → dock {math.hypot(dx - r['x'], dy - r['y']):.2f} m\n", "INFO")
            t.insert("end", "Set-up accuracy that mattered in simulation: bottle relative to the robot ±0.5 cm, "
                            "robot heading ±0.5°.\n", "INFO")
        except Exception:
            pass
        t.config(state="disabled")

    # ------------------------------------------------------------------ drawing
    def redraw(self, check=True, reset_view=False):
        from .draw import draw_path, draw_scene, scene_extent
        ax, m = self.ax, self.m
        if not reset_view and self.view is not None:
            self.view = (ax.get_xlim(), ax.get_ylim())
        try:
            self.lite.set(m.sc)
            if check:
                self.issues = self.lite.check()
            ok = True
        except Exception as e:                           # e.g. a size of 0 while typing
            self.issues = [("BLOCK", f"scene cannot be built: {e}")]
            ok = False
        ax.clear()
        exp = None
        if self.exp_var.get() if hasattr(self, "exp_var") else True:
            try:
                exp = expected_overlay(m.path, m.sc)
            except Exception:
                exp = None
        if reset_view or self.view is None:
            if ok:
                xl, yl = scene_extent(m.sc, self.lite, margin=0.6, path=exp[0] if exp else None)
            else:
                xl, yl = (-1, 3), (-2, 2)
            self.view = (xl, yl)
        self.view = fit_view(ax, *self.view)
        ax.set_xlim(*self.view[0])
        ax.set_ylim(*self.view[1])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.4, alpha=0.5)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        if ok:
            sel = m.sel
            draw_scene(ax, m.sc, self.lite, selected=sel, handle=True)
            if exp is not None:
                xy, zones, outdated, arm = exp
                draw_path(ax, xy, zones, lw=2.0, alpha=0.35 if outdated else 0.9)
                ax.set_title(f"expected path ({arm} arm)" + ("  — OUTDATED: scene changed since generation" if outdated
                                                              else ""), fontsize=9, color="#b36b00" if outdated else "#333")
        ax.set_xlim(*self.view[0])
        ax.set_ylim(*self.view[1])
        self.canvas.draw_idle()
        if check:
            self.show_check()

    # ------------------------------------------------------------------ canvas events
    def _busy_toolbar(self):
        return bool(getattr(self.toolbar, "mode", ""))

    def on_press(self, ev):
        if ev.inaxes != self.ax or ev.button != 1 or self._busy_toolbar() or ev.xdata is None:
            return
        self.canvas.get_tk_widget().focus_set()
        key = self.m.hit(ev.xdata, ev.ydata, self.lite)
        if key is None:
            return
        self.m.drag_start(key, ev.xdata, ev.ydata)
        self.redraw(check=False)
        self.refresh_panel()

    def on_motion(self, ev):
        if ev.xdata is not None and ev.inaxes == self.ax:
            u, v = S.floor_to_robot(self.m.sc, ev.xdata, ev.ydata)
            self.status.config(text=f"  floor x {ev.xdata:+.3f}  y {ev.ydata:+.3f} m      robot frame: "
                                    f"{u:+.3f} m along the camera line, {v:+.3f} m to the left")
        if self.m.dragging and ev.xdata is not None:
            self.m.drag_to(ev.xdata, ev.ydata)
            self.redraw(check=False)

    def on_release(self, ev):
        if self.m.dragging:
            self.m.drag_end()
            self.redraw(check=True)
            self.refresh_panel()

    def on_scroll(self, ev):
        if ev.inaxes != self.ax or ev.xdata is None:
            return
        shift = "shift" in (ev.key or "")
        if self.m.sel is not None and self.m.hit(ev.xdata, ev.ydata, self.lite) in (self.m.sel, "robot_handle"):
            self.m.rotate((5.0 if shift else 1.0) * (1 if ev.button == "up" else -1))
            self.redraw(check=True)
            self.refresh_panel()
            return
        f = 1 / 1.2 if ev.button == "up" else 1.2
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        cx, cy = ev.xdata, ev.ydata
        self.view = ((cx + (x0 - cx) * f, cx + (x1 - cx) * f), (cy + (y0 - cy) * f, cy + (y1 - cy) * f))
        self.ax.set_xlim(*self.view[0])
        self.ax.set_ylim(*self.view[1])
        self.redraw(check=False)

    def on_key(self, ev):
        k = ev.key or ""
        step = 0.10 if "shift" in k else 0.01
        moves = {"left": (-step, 0), "right": (step, 0), "up": (0, step), "down": (0, -step)}
        base = k.replace("shift+", "")
        if base in moves:
            self.m.nudge(*moves[base])
        elif k in ("[", "]", "{", "}"):
            self.m.rotate({"[": 1.0, "]": -1.0, "{": 5.0, "}": -5.0}[k])
        elif k in ("delete", "backspace"):
            self.m.delete_selected()
        elif k == "ctrl+z":
            self.m.undo()
        elif k in ("ctrl+y", "ctrl+Z", "ctrl+shift+z"):
            self.m.redo()
        else:
            return
        self.redraw(check=True)
        self.refresh_panel()

    # ------------------------------------------------------------------ panel actions
    def on_list(self, _e):
        sel = self.objlist.curselection()
        if sel:
            self.m.sel = self.m.keys()[sel[0]]
            self.redraw(check=False)
            self.refresh_panel()

    def apply_fields(self):
        from tkinter import messagebox
        try:
            self.m.set_fields({n: v.get() for n, v in self.entries.items()})
        except (ValueError, KeyError) as e:
            messagebox.showerror("Invalid value", str(e))
            return
        self.redraw(check=True)
        self.refresh_panel()

    def add_obstacle(self):
        from tkinter import messagebox
        try:
            self.m.add_obstacle(self.kind_var.get())
        except ValueError as e:
            messagebox.showerror("Obstacle", str(e))
            return
        self.redraw(check=True)
        self.refresh_panel()

    def delete(self):
        self.m.delete_selected()
        self.redraw(check=True)
        self.refresh_panel()

    def toggle_walls(self):
        self.m.set_walls(self.walls_var.get(), self.lite)
        self.redraw(check=True, reset_view=True)
        self.refresh_panel()

    def toggle_snap(self):
        on = self.snap_var.get()
        self.m.snap, self.m.snap_deg = (0.01, 1.0) if on else (0.0, 1e-6)

    def robot_frame(self):
        from tkinter import messagebox
        try:
            self.m.to_robot_frame()
        except ValueError as e:
            messagebox.showerror("Robot frame", str(e))
            return
        self.redraw(check=True, reset_view=True)
        self.refresh_panel()

    def _ask_discard(self):
        from tkinter import messagebox
        if not self.m.dirty:
            return True
        r = messagebox.askyesnocancel("Unsaved changes", "Save the current scene first?")
        if r is None:
            return False
        return self.save() if r else True

    def new(self):
        if self._ask_discard():
            self.m.__init__()
            self.redraw(check=True, reset_view=True)
            self.refresh_panel()

    def open(self):
        from tkinter import filedialog, messagebox
        if not self._ask_discard():
            return
        p = filedialog.askopenfilename(initialdir=SCENES, filetypes=[("scene", "*.yaml")])
        if p:
            try:
                self.m.__init__(S.load(p), p)
            except Exception as e:
                messagebox.showerror("Open", str(e))
                return
            self.redraw(check=True, reset_view=True)
            self.refresh_panel()

    def save(self):
        if self.m.path is None:
            return self.save_as()
        self.m.save()
        self.refresh_panel()
        return True

    def save_as(self):
        from tkinter import filedialog
        SCENES.mkdir(parents=True, exist_ok=True)
        p = filedialog.asksaveasfilename(initialdir=SCENES, defaultextension=".yaml", filetypes=[("scene", "*.yaml")])
        if not p:
            return False
        self.m.save(p)
        self.refresh_panel()
        return True

    def generate(self):
        from tkinter import messagebox
        if self.gen_proc is not None and self.gen_proc.poll() is None:
            messagebox.showinfo("Generate", "a generation is already running")
            return
        if any(l == "BLOCK" for l, _ in self.issues):
            messagebox.showerror("Generate", "the scene check BLOCKs: fix the scene first")
            return
        if self.m.dirty or self.m.path is None:
            if not self.save():
                return
        RUNS.mkdir(parents=True, exist_ok=True)
        self.gen_log = RUNS / f"{self.m.path.stem}.generate.log"
        cmd = [sys.executable, "-m", "realtest", "generate", str(self.m.path), "--arm", self.arm_var.get()]
        self.gen_proc = subprocess.Popen(cmd, cwd=S.ROOT, stdout=open(self.gen_log, "w"), stderr=subprocess.STDOUT,
                                         env=dict(os.environ))
        self.gen_t0 = time.time()
        self.gen_btn.config(state="disabled")
        self.root.after(1000, self.poll_generate)

    def poll_generate(self):
        p = self.gen_proc
        last = ""
        try:
            lines = [ln for ln in self.gen_log.read_text().splitlines() if ln.strip()]
            last = lines[-1][:200] if lines else ""
        except OSError:
            pass
        el = time.time() - self.gen_t0
        if p.poll() is None:
            self.gen_lbl.config(text=f"generating ({el:.0f} s; a scene takes about 3–7 min) …\n{last}")
            self.root.after(2000, self.poll_generate)
            return
        self.gen_btn.config(state="normal")
        ok = p.returncode == 0
        self.gen_lbl.config(text=(f"done in {el:.0f} s: {RUNS / self.m.path.stem}\n" if ok else
                                  f"FAILED (exit {p.returncode}), log: {self.gen_log}\n") + last)
        self.redraw(check=False)

    def open_file(self, what):
        from tkinter import messagebox
        b = bundle_dir(self.m.path)
        if b is None or not b.exists():
            messagebox.showinfo("Open", "no results yet: Generate results first")
            return
        import json
        meta = json.loads((b / "bundle.json").read_text()) if (b / "bundle.json").exists() else {}
        target = {"video": b / meta.get("sim_dir", "") / "replica.mp4", "sheet": b / "setup_sheet.png",
                  "folder": b}[what]
        if not target.exists():
            messagebox.showinfo("Open", f"{target} does not exist")
            return
        subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def on_close(self):
        if self._ask_discard():
            self.root.destroy()

    def run(self):
        self.root.mainloop()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m realtest edit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", nargs="?", help="scene file to open (default: a new template scene)")
    a = ap.parse_args(argv)
    if a.scene and Path(a.scene).exists():
        model = EditorModel(S.load(a.scene), a.scene)
    else:
        model = EditorModel(path=a.scene)
        if a.scene:
            model.dirty = True
    EditorApp(model).run()
