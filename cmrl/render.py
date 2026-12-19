"""Replay recorded qpos trajectories with CPU MuJoCo offscreen rendering (EGL) into an mp4 / gif.

Rollouts run batched on the GPU; `record` keeps qpos (+ goal) of a few worlds per control step. Frames come from
a tracking camera that follows the robot, plus an optional ZED 2 left view (the robot's own camera).
"""
from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux"):     # EGL offscreen (headless); macOS / Windows use their default GL
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from .scene import load_task, scene_xml


def render_traj(qpos_seq: np.ndarray, goal_seq: np.ndarray | None, path: str, task=None, fps: int = 10,
                width: int = 640, height: int = 480, zed: bool = True, captions: list[str] | None = None):
    import imageio
    task = task or load_task()
    m = mujoco.MjModel.from_xml_string(scene_xml(task, visual=True, offscreen=(width, height)))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height, width)
    rz = mujoco.Renderer(m, height // 2, width // 2) if zed else None
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 2.6, -28.0
    frames = []
    for k, q in enumerate(qpos_seq):
        d.qpos[:] = q
        if goal_seq is not None:
            d.mocap_pos[0] = goal_seq[k]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [0.5 * q[0], 0.5 * q[1], 0.45]
        cam.azimuth = 135.0
        r.update_scene(d, cam)
        img = r.render().copy()
        if rz is not None:
            rz.update_scene(d, "zed2_left")
            z = rz.render()
            img[:z.shape[0], -z.shape[1]:] = z
            img[z.shape[0]:z.shape[0] + 2, -z.shape[1]:] = 255
        if captions:
            img = _caption(img, captions[k])
        frames.append(img)
    imageio.mimsave(path, frames, fps=fps)
    return path


def _caption(img, text):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return img
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, img.shape[0] - 22, img.shape[1], img.shape[0]], fill=(0, 0, 0))
    dr.text((6, img.shape[0] - 18), text, fill=(255, 255, 255))
    return np.asarray(im)
