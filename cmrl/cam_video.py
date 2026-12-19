"""Captioned videos of camera-phase policies, with the simulated ZED 2 view.

    scripts/py.sh -m cmrl.cam_video POLICY [--episodes 3] [--seed 2026] [--n 512] [--cam nominal] [--out docs/media/camera]

POLICY: teacher | modular | RUN (cmrl.cam_evaluate). The rollout uses the test environment (n = 512 worlds by
default, so episode i is test layout i with the outcome of the test file); the first `--episodes` worlds are
rendered. Frame (960 x 480):
  left   tracking view of the robot (640 x 480)
  right  ZED 2 left colour view (rendered for display only; the policies do not use colour) and the measured depth
         (noisy, NaN = black) with the detector mask (red), the tracked bottle estimate (green cross) and the true
         bottle (white ring)
  bottom captions: zone (from the gate input the policy uses), d_hat and true d, gate values, grasp detector, estimate
         errors, outcome.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from .cam_evaluate import cam_rollout, make_cam_env, make_policy
from .env import to_base
from .scene import ROOT, load_task, scene_xml
from .zed import zed_fovy

D_NEAR, D_FAR = 0.006, 0.35


class CamRecorder:
    """Per-step record of the first k worlds: state, camera frame, estimates, gates (for videos / the viewer)."""

    def __init__(self, k, gate):
        self.k, self.gate, self.rows = k, gate, []

    @torch.no_grad()
    def __call__(self, env, a, d_gate, alive):
        k = self.k
        c = env.cam
        base = env.base_pose()[:k]
        if self.gate is not None:
            mb, ma = (x.squeeze(-1) for x in self.gate(d_gate[:k]))
        else:
            mb = ma = torch.full_like(d_gate[:k], float("nan"))
        i0 = 16   # obj_x in OBS_NAMES
        self.rows.append({
            "qpos": env.d.qpos[:k].cpu().numpy().copy(), "goal": env.goal[:k].cpu().numpy().copy(),
            "depth": c["frame"]["depth"][:k].cpu().numpy(), "mask": c["frame"]["mask"][:k].cpu().numpy(),
            "d_hat": c["d_hat"][:k].cpu().numpy(), "d_true": env.reach_dist()[:k].cpu().numpy(),
            "mb": mb.cpu().numpy(), "ma": ma.cpu().numpy(), "held_hat": c["held_hat"][:k].cpu().numpy(),
            "held": env.touches()[:k].all(-1).cpu().numpy(),
            "est_b": c["est_obs"][:k, i0:i0 + 3].cpu().numpy(),
            "true_b": to_base(env.obj_pos()[:k], base).cpu().numpy(),
            "diam": c["bottle_meas"]["diameter"][:k].cpu().numpy(), "height": c["bottle_meas"]["height"][:k].cpu().numpy(),
            "measured": c["bottle_meas"]["ok"][:k].cpu().numpy(),
            "a": a[:k].cpu().numpy(), "alive": alive[:k].cpu().numpy().copy(),
            "mocap": env.d.mocap_pos[:k].cpu().numpy().copy(), "mocap_q": env.d.mocap_quat[:k].cpu().numpy().copy()})


def _project(p_b, R, t, K):
    pc = (p_b - t) @ R
    if pc[2] <= 0.05:
        return None
    return K["fx"] * pc[0] / pc[2] + K["cx"], K["fy"] * pc[1] / pc[2] + K["cy"]


def depth_panel(depth, mask, est_b, true_b, R, t, K, scale=2):
    """Depth (0-4 m, grey, invalid black), mask in red, estimate (green cross), truth (white ring)."""
    from PIL import Image, ImageDraw
    d = np.nan_to_num(depth, nan=0.0)
    g = np.where(d > 0, 255 * (1 - np.clip(d / 4.0, 0, 1)) * 0.85 + 30, 0).astype(np.uint8)
    img = np.stack([g, g, g], -1)
    img[mask] = (0.3 * img[mask] + np.array([180, 0, 0])).astype(np.uint8)
    im = Image.fromarray(img).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for p, col, kind in ((true_b, (255, 255, 255), "ring"), (est_b, (0, 255, 0), "cross")):
        uv = _project(p, R, t, K)
        if uv is None:
            continue
        u, v = (uv[0] + 0.5) * scale - 0.5, (uv[1] + 0.5) * scale - 0.5
        if kind == "ring":
            dr.ellipse([u - 6, v - 6, u + 6, v + 6], outline=col, width=1)
        else:
            dr.line([u - 6, v, u + 6, v], fill=col, width=2)
            dr.line([u, v - 6, u, v + 6], fill=col, width=2)
    return np.asarray(im)


def viewer_model(cf=None, offscreen=(640, 480)):
    """CPU MuJoCo model of the scene a policy ran in (camera-forward: with the obstacle slots)."""
    from .camfwd import obstacles_on
    return mujoco.MjModel.from_xml_string(scene_xml(load_task(), visual=True, offscreen=offscreen, zed_fovy=zed_fovy(),
                                                    obstacles=cf["obstacles"] if obstacles_on(cf) else None))


def render_episode(rows, i, path, name, outcome, env_info, fps=10, cf=None):
    import imageio
    from PIL import Image, ImageDraw
    m = viewer_model(cf)
    d = mujoco.MjData(m)
    r_main = mujoco.Renderer(m, 480, 640)
    r_zed = mujoco.Renderer(m, 180, 320)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 2.6, -28.0, 135.0
    R, t, K = env_info["R"], env_info["t"], env_info["K"]
    frames = []
    T = len(rows)
    end = next((k for k in range(T) if not rows[k]["alive"][i]), T)
    size_txt = "-"
    for k in range(min(T, end + 15)):
        r = rows[min(k, T - 1)]
        if r["measured"][i] and not r["held_hat"][i] and np.isfinite(r["diam"][i]) and np.isfinite(r["height"][i]):
            size_txt = f"dia {100 * float(r['diam'][i]):.1f} cm, top {100 * float(r['height'][i]):.1f} cm above table"
        q = r["qpos"][i]
        d.qpos[:] = q
        if "mocap" in r:
            d.mocap_pos[:] = r["mocap"][i]
            d.mocap_quat[:] = r["mocap_q"][i]
        d.mocap_pos[0] = r["goal"][i]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [0.5 * q[0], 0.5 * q[1], 0.45]
        r_main.update_scene(d, cam)
        main = r_main.render().copy()
        r_zed.update_scene(d, "zed2_left")
        zrgb = r_zed.render().copy()
        zd = depth_panel(r["depth"][i], r["mask"][i], r["est_b"][i], r["true_b"][i], R, t, K)
        txt = Image.new("RGB", (320, 120), (0, 0, 0))
        dr = ImageDraw.Draw(txt)
        dh, dt_ = float(r["d_hat"][i]), float(r["d_true"][i])
        zone = "NEAR (arm only)" if dh <= D_NEAR else ("FAR (base only)" if dh >= D_FAR else "GRAY (base + arm)")
        err = 1e3 * float(np.linalg.norm(r["est_b"][i][:2] - r["true_b"][i][:2]))
        lines = [f"{name}  t = {k * 0.1:4.1f} s", f"zone {zone}",
                 f"d_hat {dh * 100:5.1f} cm  (true {dt_ * 100:5.1f} cm)",
                 f"gates base {r['mb'][i]:.2f}  arm {r['ma'][i]:.2f}   base v cmd {r['a'][i][0]:+.2f} "
                 + ("(camera-first)" if r["a"][i][0] < -0.02 else ("(bumper-first)" if r["a"][i][0] > 0.02 else "")),
                 f"grasp detector {'HOLDING' if r['held_hat'][i] else '-'}   (contact {'yes' if r['held'][i] else 'no'})",
                 f"bottle est err {err:4.1f} mm  " + ("attached to hand (FK)" if r["held_hat"][i] else
                                                     ("measured" if r["measured"][i] else "tracked (odometry)")),
                 f"size (last measured, standing): {size_txt}", (f"OUTCOME: {outcome}" if k >= end else "")]
        for j, s in enumerate(lines):
            dr.text((6, 2 + 14 * j), s, fill=(255, 255, 255))
        right = np.concatenate([zrgb, zd, np.asarray(txt)], 0)
        frames.append(np.concatenate([main, right], 1))
    imageio.mimsave(str(path), frames, fps=fps)
    return path


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--first", type=int, default=0, help="first test layout to render")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n", type=int, default=512, help="worlds simulated (512 = the test split)")
    ap.add_argument("--cam", default="nominal")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out", default=str(ROOT / "docs" / "media" / "camera"))
    ap.add_argument("--obstacles", type=int, default=None, help="camera-forward scene: number of obstacles")
    ap.add_argument("--fwd-variant", default="own", choices=["own", "obstacles_only"])
    a = ap.parse_args()
    from .cam_evaluate import obstacles_only_camfwd, policy_camfwd
    cf = obstacles_only_camfwd() if a.fwd_variant == "obstacles_only" else policy_camfwd(a.policy)
    env = make_cam_env(a.n, a.seed, a.cam, camfwd=cf)
    lay = env.visible_layouts(a.seed, a.n, obst_count=a.obstacles) if cf else env.visible_layouts(a.seed, a.n)
    pol = make_policy(a.policy, a.ckpt, env.dev)
    k = a.first + a.episodes
    rec = CamRecorder(k, pol.gate)
    m = cam_rollout(pol, env, lay, cam_recorder=rec)
    succ = m["per_episode_success"]
    info = {"R": env.zed.R.cpu().numpy(), "t": env.zed.t.cpu().numpy(),
            "K": {"fx": env.zed.K.f, "fy": env.zed.K.f, "cx": env.zed.K.cx, "cy": env.zed.K.cy}}
    name = pol.name if a.policy not in ("teacher", "modular") else a.policy
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    suffix = "" if not cf else f"_o{'mix' if a.obstacles is None else a.obstacles}"
    for i in range(a.first, k):
        p = outd / f"{name}{suffix}_ep{i}.mp4"
        oc = "SUCCESS" if succ[i] else ("FAIL: obstacle collision" if m["per_episode_obstacle"][i] else
                                         ("FAIL: table collision" if m["per_episode_table_collision"][i] else "FAIL"))
        render_episode(rec.rows, i, p, name, oc, info, cf=cf)
        print(p, oc, flush=True)


if __name__ == "__main__":
    main()
