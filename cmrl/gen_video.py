"""Captioned videos of generalisation-phase policies (configs/gen.yaml) on test layouts.

    scripts/py.sh -m cmrl.gen_video POLICY [--family train] [--episodes 0,1,2 | --pick obstacle --count 2]
                                    [--cam nominal] [--ckpt best] [--out docs/media/gen] [--device auto|cpu|cuda]

POLICY as in cmrl.gen_evaluate (expert, expert_full, a teacher or student run, old:RUN, RUN+stop). --episodes are
indices into the family's 512 test layouts (seed 2026); --pick chooses them from the policy's saved evaluation file
(first episodes with that outcome: success, obstacle, table, timeout, reached, notreached). Only the chosen layouts
are simulated (GPU), so an outcome can differ from the 512-world evaluation (GPU simulation is not bit-reproducible).

Frame (960 x 544):
  left   top-down view of the scene (table, obstacles, walls) with the driven path (blue = camera-first, orange =
         bumper-first, grey = turning in place) and the route carrot the policy follows (green ball)
  right  ZED 2 depth as measured (noisy, invalid = black) with the bottle detector mask (red); the policy's
         egocentric obstacle map (students: their own map from depth + odometry; privileged: none) with the robot,
         the camera direction (up) and the carrot; captions: zone of the gate input, distances, gates, base command,
         outcome.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":             # simulation device before torch / Warp start (cmrl.devsel, as cmrl.play)
    from .devsel import select_device
    _DEVICE = select_device(sys.argv)
    _MESA = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    if _DEVICE == "cpu" and os.path.exists(_MESA):   # keep the NVIDIA GPU untouched: render with Mesa EGL
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", _MESA)   # (integrated GPU or software)
else:
    _DEVICE = None
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from .gen import load_gen
from .gen_evaluate import D_FAR, D_NEAR, gen_rollout, make_policy_env, out_path
from .gen_render import GenRenderer
from .scene import ROOT


class GenRecorder:
    """Per-step record of every world (the env holds only the chosen layouts)."""

    def __init__(self, gate):
        self.gate, self.rows = gate, []

    @torch.no_grad()
    def __call__(self, env, a, d_gate, alive):
        c = env.cam
        if self.gate is not None:
            mb, ma = (x.squeeze(-1) for x in self.gate(d_gate))
        else:
            mb = ma = torch.full_like(d_gate, float("nan"))
        route = c["route"] if "route" in c else env.route_t
        cpu = lambda t: t.detach().float().cpu().numpy().copy()
        self.rows.append({
            "qpos": cpu(env.d.qpos[:]), "goal": cpu(env.goal), "base": cpu(env.base_pose()),
            "depth": cpu(c["frame"]["depth"]), "mask": c["frame"]["mask"].cpu().numpy().copy(),
            "map": cpu(c["map"]) if "map" in c else None, "route": cpu(route),
            "d_gate": cpu(d_gate), "d_true": cpu(env.reach_dist()), "mb": cpu(mb), "ma": cpu(ma),
            "held": env.touches().all(-1).cpu().numpy().copy(), "a": cpu(a), "alive": alive.cpu().numpy().copy()})


def add_sphere(scn, pos, rgba, size):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0], float),
                        np.asarray(pos, float), np.eye(3).flatten(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def depth_panel(depth, mask, scale=2.5):
    from PIL import Image
    d = np.nan_to_num(depth, nan=0.0)
    g = np.where(d > 0, 255 * (1 - np.clip(d / 4.0, 0, 1)) * 0.85 + 30, 0).astype(np.uint8)
    img = np.stack([g, g, g], -1)
    img[mask] = (0.3 * img[mask] + np.array([180, 0, 0])).astype(np.uint8)
    im = Image.fromarray(img).resize((int(img.shape[1] * scale), int(img.shape[0] * scale)), Image.NEAREST)
    return np.asarray(im)


def map_panel(crop, route, res_c=0.10, footprint=0.234, px=5):
    """Egocentric crop (3, C, C): rows = base x (camera direction -x up), columns = base y."""
    from PIL import Image, ImageDraw
    C = crop.shape[-1]
    occ, tall, known = crop[0] > 0.5, crop[1] > 0.5, crop[2] > 0.5
    img = np.full((C, C, 3), 110, np.uint8)
    img[known] = (225, 225, 220)
    img[occ] = (40, 40, 40)
    img[tall] = (150, 30, 30)
    im = Image.fromarray(img).resize((C * px, C * px), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    half = (C - 1) / 2
    pix = lambda x, y: ((y / res_c + half + 0.5) * px, (x / res_c + half + 0.5) * px)
    cx, cy = pix(0.0, 0.0)
    r = footprint / res_c * px
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(40, 110, 220), width=2)
    hx, hy = pix(-0.45, 0.0)                         # camera direction (-x)
    dr.line([cx, cy, hx, hy], fill=(40, 110, 220), width=2)
    gx, gy = pix(float(route[0]), float(route[1]))
    dr.ellipse([gx - 5, gy - 5, gx + 5, gy + 5], fill=(30, 170, 60))
    return np.asarray(im)


def text_panel(lines, w, h):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), (0, 0, 0))
    dr = ImageDraw.Draw(im)
    for j, s in enumerate(lines):
        dr.text((6, 3 + 14 * j), s, fill=(255, 255, 255))
    return np.asarray(im)


def render_episode(rd: GenRenderer, lay, i, rows, path, name, family, test_idx, outcome, dt, fps=10, subtitle=None):
    """subtitle: second caption line instead of "<family>  test layout <test_idx>" (cmrl.scene_lab)."""
    import imageio
    rd.set_layout(lay, i)
    table = lay[2][i].cpu().numpy()
    T = len(rows)
    end = next((k for k in range(T) if not rows[k]["alive"][i]), T)
    # frame the whole driven path and the table (top-down, square image)
    tr = float(max(table[5], table[6]))
    pts = np.array([rows[k]["base"][i][:2] for k in range(max(end, 1))]
                   + [table[1:3] - tr, table[1:3] + tr])
    lo, hi = pts.min(0) - 0.7, pts.max(0) + 0.7
    centre, ext = 0.5 * (lo + hi), float((hi - lo).max())
    fovy = np.radians(rd.m.vis.global_.fovy)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [centre[0], centre[1], 0.0]
    cam.distance, cam.elevation, cam.azimuth = 0.5 * ext / np.tan(0.5 * fovy) + 1.0, -89.0, 90.0
    frames, path_pts = [], []
    legend = text_panel(["top view: driven path blue = camera-first, orange = bumper-first,",
                         "grey = turning / stopped; green ball = route carrot",
                         "ZED depth: near light, far dark, black invalid; red = bottle mask",
                         "map: the policy's own map (robot circle, camera up, carrot green)"],
                        416, 544 - 225 - 200)
    for k in range(min(T, end + 15)):
        r = rows[min(k, end - 1 if end > 0 else 0)]
        rd.set_qpos(r["qpos"][i], r["goal"][i])
        b = r["base"][i]
        if k < end and k % 2 == 0:
            v = float(r["a"][i][0])
            col = (0.16, 0.47, 0.84, 1) if v < -0.02 else ((0.92, 0.41, 0.2, 1) if v > 0.02 else (0.55, 0.55, 0.55, 1))
            path_pts.append(((b[0], b[1], 0.03), col))
        rd.r.update_scene(rd.d, cam)
        scn = rd.r.scene
        for p, col in path_pts:
            add_sphere(scn, p, col, 0.025)
        cr = r["route"][i]
        c_, s_ = np.cos(b[2]), np.sin(b[2])
        add_sphere(scn, (b[0] + c_ * cr[0] - s_ * cr[1], b[1] + s_ * cr[0] + c_ * cr[1], 0.06), (0.1, 0.75, 0.25, 1), 0.05)
        top = rd.r.render().copy()
        zp = depth_panel(r["depth"][i], r["mask"][i])                       # 225 x 400
        zp = np.pad(zp, ((0, 0), (8, 8), (0, 0)))                     # 225 x 416
        mp = map_panel(r["map"][i], cr) if r["map"] is not None else np.full((200, 200, 3), 60, np.uint8)
        dg, dtr = float(r["d_gate"][i]), float(r["d_true"][i])
        zone = "NEAR (arm only)" if dg <= D_NEAR else ("FAR (base only)" if dg >= D_FAR else "GRAY (base + arm)")
        v = float(r["a"][i][0])
        gates = "" if not np.isfinite(r["mb"][i]) else f"gates base {r['mb'][i]:.2f} arm {r['ma'][i]:.2f}"
        lines = [f"{name}", subtitle or f"{family}  test layout {test_idx}", f"t = {k * dt:4.1f} s", f"zone {zone}",
                 f"d {dg * 100:5.1f} cm (true {dtr * 100:5.1f})", gates,
                 f"base v {v:+.2f} " + ("camera-first" if v < -0.02 else ("bumper-first" if v > 0.02 else "")),
                 f"turn w {float(r['a'][i][1]):+.2f}", f"bottle held: {'yes' if r['held'][i] else 'no'}",
                 "map: black low, red tall,", "light seen free, grey unknown", "",
                 (f"OUTCOME: {outcome}" if k >= end else "")]
        tp = text_panel(lines, 216, 200)
        right = np.concatenate([zp, np.concatenate([mp, tp], 1), legend], 0)
        frames.append(np.concatenate([top, right], 1))
    imageio.mimsave(str(path), frames, fps=fps)
    return path


def pick_episodes(name, family, kind, count, cam="nominal", ckpt="best"):
    p = out_path(name, family, 2026, cam, ckpt)
    if not p.exists():
        raise SystemExit(f"--pick needs the evaluation file {p}")
    pe = json.loads(p.read_text())["per_episode"]
    n = len(pe["success"])
    timeout = [int(not (pe["success"][i] or pe["obstacle"][i] or pe["table"][i] or pe.get("fell", [0] * n)[i]))
               for i in range(n)]
    sel = {"success": pe["success"], "obstacle": pe["obstacle"], "table": pe["table"], "timeout": timeout,
           "reached": pe["reached_near"], "notreached": [1 - x for x in pe["reached_near"]]}[kind]
    idx = [i for i in range(n) if sel[i]][:count]
    if not idx:
        raise SystemExit(f"no episode with outcome {kind} in {p.name}")
    return idx


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--family", default="train")
    ap.add_argument("--episodes", default="0")
    ap.add_argument("--pick", default=None, choices=["success", "obstacle", "table", "timeout", "reached", "notreached"])
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--cam", default="nominal")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out", default=str(ROOT / "docs" / "media" / "gen"))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="simulation device (cmrl.devsel); cpu = Warp CPU kernels + Mesa EGL, the GPU is not touched")
    a = ap.parse_args()
    dev = "cpu" if _DEVICE == "cpu" else "cuda:0"
    if dev == "cpu":
        from .devsel import force_warp_on_cpu
        force_warp_on_cpu()
    idx = pick_episodes(a.policy, a.family, a.pick, a.count, a.cam, a.ckpt) if a.pick else \
        [int(x) for x in a.episodes.split(",")]
    G = load_gen()
    pol, env, lay = make_policy_env(a.policy, a.family, cam=a.cam, ckpt=a.ckpt, G=G, pick=idx, device=dev)
    rec = GenRecorder(pol.gate)
    m = gen_rollout(pol, env, lay, recorder=rec)
    pe, dt = m["per_episode"], env.dt
    env = None
    rd = GenRenderer(G, 544, 544)
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    for i, ti in enumerate(idx):
        oc = ("SUCCESS" if pe["success"][i] else
              "FAIL: wall contact" if pe["wall"][i] else "FAIL: obstacle contact" if pe["obstacle"][i] else
              "FAIL: table collision" if pe["table"][i] else "FAIL: bottle fell" if pe["fell"][i] else
              "TIMEOUT" + (" (reached near zone)" if pe["reached_near"][i] else " (near zone not reached)"))
        nm = a.policy.replace(":", "_").replace("+", "_")
        p = outd / f"{nm}_{a.family}_ep{ti}.mp4"
        render_episode(rd, lay, i, rec.rows, p, a.policy, a.family, ti, oc, dt)
        print(p, oc, flush=True)


if __name__ == "__main__":
    main()
