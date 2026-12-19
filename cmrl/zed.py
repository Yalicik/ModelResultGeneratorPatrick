"""Simulated ZED 2 on MuJoCo Warp's batched ray tracer: the left rectified view with a depth map registered to it
(what the ZED SDK returns with retrieve_image(VIEW.LEFT) and retrieve_measure(MEASURE.DEPTH)) and a bottle mask
(what a detector such as YOLO-seg "bottle" returns on the left image).

Camera model. The MJCF cameras `zed2_left` / `zed2_right` (CAD pose, 120 mm baseline, 22.5 deg down, looking over the
arm at the rear). The vertical field of view is set from the ZED 2's rectified HD720 focal length, f = 528 px
(Stereolabs, typical; per unit from calibration): fovy = 2 atan(360 / 528) = 68.57 deg (the MJCF default is 70).
The simulated image is HD720 / 8 = 160 x 90 px (f = 66 px). Intrinsics use the OpenCV convention of the SDK's
calibration_parameters (pixel centres at integer coordinates, x right, y down, z forward):
    fx = fy = (H / 2) / tan(fovy / 2),  cx = W / 2 - 0.5,  cy = H / 2 - 0.5.
The depth is planar Z (distance along the optical axis), as MEASURE.DEPTH.

Measurement model (configs/camera.yaml, per episode for the "dr" ranges):
  * stereo depth noise sigma_Z = Z^2 sigma_disp / (f_native B), f_native = 528 px, B = 0.12 m
    (0.2 px: 1.1 mm at 0.6 m, 0.9 % at 3 m; datasheet "< 1 % up to 3 m"; SDK docs: resolution ~ Z^2);
  * a per-episode depth scale error (stereo calibration), random invalid pixels (holes), invalid pixels on depth
    discontinuities (flying pixels removed by the confidence threshold), extra holes on the clear bottle,
    and the SDK's valid range [0.3, 20] m; invalid = NaN;
  * detector mask: missed in a frame with mask_miss_p, boundary eroded or dilated by one pixel with mask_morph_p;
  * camera latency: with cam_latency_p per episode the frame used at a control tick is one tick old;
  * extrinsic calibration error: a per-episode camera pose error (rotation, translation) that the estimator does not
    know; applied to the back-projected points (cmrl.perception), equivalent to rendering from the perturbed pose up
    to a sub-pixel image shift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .perception import pool_policy_image  # noqa: F401  (re-export)
from .scene import ROOT

CAM = "zed2_left"


def load_camera_cfg(path=None) -> dict:
    return yaml.safe_load(open(path or ROOT / "configs" / "camera.yaml"))


def zed_fovy(cfg: dict | None = None) -> float:
    z = (cfg or load_camera_cfg())["zed2"]
    return math.degrees(2 * math.atan(z["native_res"][1] / 2 / z["f_native_px"]))


@dataclass
class Intrinsics:
    W: int
    H: int
    f: float
    cx: float
    cy: float

    def as_dict(self):
        return {"width": self.W, "height": self.H, "fx": self.f, "fy": self.f, "cx": self.cx, "cy": self.cy}


def intrinsics(W: int, H: int, fovy_deg: float) -> Intrinsics:
    f = (H / 2) / math.tan(math.radians(fovy_deg) / 2)
    return Intrinsics(W, H, f, W / 2 - 0.5, H / 2 - 0.5)


def camera_extrinsics(mjm: mujoco.MjModel, cam: str = CAM) -> tuple[np.ndarray, np.ndarray]:
    """(R, t): OpenCV camera frame (x right, y down, z forward) -> robot base frame of cmrl.env (x forward, z up,
    origin on the floor under base_link). From the MJCF with the base at the origin."""
    d = mujoco.MjData(mjm)
    bq = mjm.jnt_qposadr[mjm.joint("base_free").id]
    d.qpos[bq:bq + 7] = [0, 0, float(mjm.body("base_link").pos[2]), 1, 0, 0, 0]
    mujoco.mj_kinematics(mjm, d)
    mujoco.mj_camlight(mjm, d)                    # camera poses are computed here, not in mj_kinematics
    c = mjm.camera(cam).id
    R_mj = d.cam_xmat[c].reshape(3, 3)            # columns: MuJoCo camera axes (x right, y up, z backward)
    R = R_mj @ np.diag([1.0, -1.0, -1.0])         # OpenCV camera axes
    return R, d.cam_xpos[c].copy()


def _u(g, n, lo, hi, dev):
    return lo + (hi - lo) * torch.rand(n, generator=g, device=dev)


class ZedSim:
    """Batched ZED 2 left camera for a cmrl.env.PickHoldEnv built with visual=True and zed_fovy=zed_fovy().

    capture() renders all worlds and returns the processed measurement:
        depth (n, H, W) float32 metres, NaN = invalid;  mask (n, H, W) bool (detector);  plus ground truth for
        evaluation (depth_true, seg).  rgb=True also renders colour (videos only; the policies do not use colour).
    """

    def __init__(self, env, cfg: dict | None = None, mode: str = "nominal", rgb: bool = False, seed: int = 0,
                 overrides: dict | None = None):
        import mujoco_warp as mjw
        import warp as wp
        self.mjw, self.wp = mjw, wp
        self.env = env
        self.cfg = cfg or load_camera_cfg()
        z = self.cfg["zed2"]
        self.W, self.H = z["render_res"]
        self.n, self.dev = env.n, env.dev
        mjm = env.sim.mj_model
        fovy = float(mjm.cam_fovy[mjm.camera(CAM).id])
        self.K = intrinsics(self.W, self.H, fovy)
        self.f_native, self.B = z["f_native_px"], z["baseline"]
        self.zmin, self.zmax = z["min_depth"], z["max_depth"]
        R, t = camera_extrinsics(mjm)
        self.R = torch.as_tensor(R, dtype=torch.float32, device=self.dev)
        self.t = torch.as_tensor(t, dtype=torch.float32, device=self.dev)
        self.rgb_on = rgb
        self.rc = mjw.create_render_context(mjm, nworld=self.n, cam_res=(self.W, self.H), render_rgb=rgb,
                                            render_depth=True, render_seg=True, cam_active=[CAM],
                                            enabled_geom_groups=[0, 1, 2], use_textures=False, use_shadows=False)
        self._dep = wp.zeros((self.n, self.H, self.W), dtype=float)
        self._seg = wp.zeros((self.n, self.H, self.W), dtype=wp.vec2i)
        self._rgb = wp.zeros((self.n, self.H, self.W), dtype=wp.vec3) if rgb else None
        self.bottle_geoms = torch.tensor([mjm.geom("object").id, mjm.geom("object_neck").id], device=self.dev)
        robot_root = mjm.body("base_link").id
        self.robot_geoms = torch.tensor([g for g in range(mjm.ngeom)
                                         if mjm.body_rootid[mjm.geom_bodyid[g]] == mjm.body_rootid[robot_root]],
                                        device=self.dev)
        self.g = torch.Generator(device=self.dev).manual_seed(seed + 4242)
        self.set_mode(mode, overrides)
        self.prev = None
        self.ep = {}
        self.reset(torch.ones(self.n, dtype=torch.bool, device=self.dev))

    # ------------------------------------------------------------------ configuration
    def set_mode(self, mode: str, overrides: dict | None = None):
        """mode "nominal" | "dr"; overrides: fixed values for single factors (robustness sweeps)."""
        self.mode = mode
        self.p = dict(self.cfg["noise"][mode])
        for k, v in (overrides or {}).items():
            self.p[k] = v
        self.latency_ticks = int(self.p.pop("cam_latency_ticks", 1)) if "cam_latency_ticks" in self.p else 1

    def _draw(self, key, k):
        v = self.p[key]
        if isinstance(v, (list, tuple)):
            return _u(self.g, k, float(v[0]), float(v[1]), self.dev)
        return torch.full((k,), float(v), device=self.dev)

    def reset(self, mask: torch.Tensor):
        """New per-episode camera parameters for the masked worlds; clears their frame delay buffer."""
        idx = mask.nonzero().squeeze(-1)
        k = len(idx)
        if not self.ep:
            z = lambda *s: torch.zeros(self.n, *s, device=self.dev)
            self.ep = {kk: z() for kk in ("sigma_disp", "depth_scale_err", "hole_p", "edge_invalid_p",
                                          "bottle_hole_p", "mask_miss_p", "mask_morph_p")}
            self.ep["delayed"] = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            self.ep["dR"] = torch.eye(3, device=self.dev).repeat(self.n, 1, 1)
            self.ep["dt"] = z(3)
            self.fresh = torch.ones(self.n, dtype=torch.bool, device=self.dev)
            self.since = torch.zeros(self.n, dtype=torch.long, device=self.dev)   # earlier frames of this episode
        if k == 0:
            return
        for key in ("sigma_disp", "depth_scale_err", "hole_p", "edge_invalid_p", "bottle_hole_p", "mask_miss_p",
                    "mask_morph_p"):
            self.ep[key][idx] = self._draw(key, k)
        self.ep["delayed"][idx] = torch.rand(k, generator=self.g, device=self.dev) < float(self.p["cam_latency_p"])
        a = math.radians(float(self.p["extr_rot_deg"]))
        ang = (torch.rand(k, 3, generator=self.g, device=self.dev) * 2 - 1) * a
        self.ep["dR"][idx] = _rotvec(ang)
        self.ep["dt"][idx] = (torch.rand(k, 3, generator=self.g, device=self.dev) * 2 - 1) * float(self.p["extr_pos"])
        self.fresh[idx] = True
        self.since[idx] = 0

    # ------------------------------------------------------------------ rendering
    def render_raw(self):
        mjw, wp = self.mjw, self.wp
        m, d = self.env.sim.warp_model, self.env.sim.warp_data
        mjw.refit_bvh(m, d, self.rc)
        mjw.render(m, d, self.rc)
        mjw.get_depth(self.rc, 0, 1.0e3, self._dep)          # scale: stored value / 1e3, clamped to [0, 1]
        mjw.get_segmentation(self.rc, 0, self._seg)
        depth = wp.to_torch(self._dep) * 1.0e3
        seg = wp.to_torch(self._seg)[..., 0].clone()
        rgb = None
        if self.rgb_on:
            mjw.get_rgb(self.rc, 0, self._rgb)
            rgb = (wp.to_torch(self._rgb).clamp(0, 1) * 255).to(torch.uint8)
        return depth.clone(), seg, rgb

    def capture(self, first: torch.Tensor | None = None) -> dict:
        """Render and apply the measurement model. `first` (n,) bool: worlds at their first frame of an episode
        (no missed detection there: the robot runtime waits for a detection before it starts)."""
        Z, seg, rgb = self.render_raw()
        n, H, W = Z.shape
        g, ep = self.g, self.ep
        miss = Z <= 0
        bottle = torch.isin(seg, self.bottle_geoms)
        # stereo noise and scale error
        Zs = Z * (1 + ep["depth_scale_err"][:, None, None])
        sig = Zs * Zs * ep["sigma_disp"][:, None, None] / (self.f_native * self.B)
        Zn = Zs + sig * torch.randn(Z.shape, generator=g, device=self.dev)
        # flying pixels: relative depth jump to the right or lower neighbour (both pixels of the pair)
        Zc = Z.clamp(min=1e-3)
        er = float(self.p["edge_rel"])
        jx = (Z[:, :, 1:] - Z[:, :, :-1]).abs() > er * torch.minimum(Zc[:, :, 1:], Zc[:, :, :-1])
        jy = (Z[:, 1:] - Z[:, :-1]).abs() > er * torch.minimum(Zc[:, 1:], Zc[:, :-1])
        jump = torch.zeros_like(miss)
        jump[:, :, 1:] |= jx
        jump[:, :, :-1] |= jx
        jump[:, 1:] |= jy
        jump[:, :-1] |= jy
        # one uniform draw per pixel for the invalidation causes (holes, flying pixels, clear bottle); their
        # probabilities add (all small or the pixel is dropped anyway)
        p_inv = ep["hole_p"][:, None, None] + jump * ep["edge_invalid_p"][:, None, None] \
            + bottle * ep["bottle_hole_p"][:, None, None]
        inval = miss | (torch.rand(Z.shape, generator=g, device=self.dev) < p_inv)
        inval |= (Zn < self.zmin) | (Zn > self.zmax)
        depth = torch.where(inval, torch.full_like(Zn, float("nan")), Zn)
        # detector mask
        m = bottle.float()[:, None]
        u = torch.rand(n, generator=g, device=self.dev)
        morph = u < ep["mask_morph_p"]
        ero = morph & (u < ep["mask_morph_p"] / 2)
        dil = morph & ~ero
        m_dil = F.max_pool2d(m, 3, 1, 1)
        m_ero = -F.max_pool2d(-m, 3, 1, 1)
        m = torch.where(dil[:, None, None, None], m_dil, torch.where(ero[:, None, None, None], m_ero, m))[:, 0] > 0.5
        missed = torch.rand(n, generator=g, device=self.dev) < ep["mask_miss_p"]
        if first is not None:
            missed &= ~first
        m &= ~missed[:, None, None]
        cur = {"depth": depth, "mask": m, "depth_true": Z, "seg": seg, "bottle_true": bottle}
        if rgb is not None:
            cur["rgb"] = rgb
        # camera latency for the delayed episodes: the frame of `latency_ticks` control ticks ago (configs/camera.yaml
        # cam_latency_ticks, default 1), never a frame of the previous episode (the first frame of an episode is
        # current; while fewer earlier frames exist the oldest of this episode is used)
        k_lat = max(int(getattr(self, "latency_ticks", 1)), 1)
        hist = getattr(self, "hist", None)
        if hist is None or self.prev is None:
            hist = self.hist = []
        avail = torch.minimum(self.since, torch.full_like(self.since, min(k_lat, len(hist))))
        if self.prev is not None and ep["delayed"].any():
            use_prev = ep["delayed"] & ~self.fresh
            if first is not None:
                use_prev &= ~first
            out = dict(cur)                 # ground truth (seg, depth_true) stays current: diagnostics only
            for j in range(1, min(k_lat, len(hist)) + 1):
                sel = use_prev & (avail == j)
                for key in ("depth", "mask", "rgb"):
                    if key in cur:
                        out[key] = torch.where(sel.view(-1, *([1] * (cur[key].dim() - 1))), hist[-j][key], out[key])
        else:
            out = cur
        self.prev = cur
        hist.append(cur)
        del hist[:-k_lat]
        self.since = torch.clamp(self.since + 1, max=k_lat)
        self.fresh[:] = False
        return out


def _rotvec(v: torch.Tensor) -> torch.Tensor:
    """Rotation matrices from rotation vectors (k, 3) (Rodrigues)."""
    th = torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-12)
    k = v / th
    K = torch.zeros(v.shape[0], 3, 3, device=v.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, device=v.device) + s * K + (1 - c) * K @ K
