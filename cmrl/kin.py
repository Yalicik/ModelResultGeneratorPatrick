"""Arm kinematics of the final Patrick, tabulated from the MJCF with MuJoCo FK (no hand-written geometry).

The TCP lies on the wrist-roll axis, so only shoulder_yaw (vertical axis) and elbow_pitch move it. For each pitch
on a fine grid, FK at yaw = 0 gives the TCP height z(p) above the floor, its horizontal distance r(p) from the yaw
axis and its bearing phi0(p) around that axis in the base frame. Yaw q then rotates the bearing: phi = phi0 + q.

Everything here is in the robot base frame (base_link: x forward, z up, origin above the floor by `base_h`) and
is what the real robot can compute from its own joint encoders: the gate distance below uses only the object
position in the base frame and this table.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from .scene import load_task, scene_xml


@dataclass
class ArmTable:
    yaw_axis_xy: np.ndarray    # (2,) yaw axis in the base frame
    pitch: np.ndarray          # (n,) grid
    r: np.ndarray              # (n,) TCP distance from the yaw axis
    phi0: np.ndarray           # (n,) TCP bearing around the yaw axis at yaw 0
    z: np.ndarray              # (n,) TCP height above the floor (base on the floor)
    yaw_lo: float
    yaw_hi: float
    pitch_lo: float
    pitch_hi: float
    base_h: float

    @classmethod
    def build(cls, task: dict | None = None, step_deg: float = 0.25) -> "ArmTable":
        task = task or load_task()
        m = mujoco.MjModel.from_xml_string(scene_xml(task, visual=False))
        d = mujoco.MjData(m)
        bq = m.jnt_qposadr[m.joint("base_free").id]
        base_h = float(m.body("base_link").pos[2])
        d.qpos[bq:bq + 7] = [0, 0, base_h, 1, 0, 0, 0]
        qa = {n: m.jnt_qposadr[m.joint(n).id] for n in ("shoulder_yaw", "elbow_pitch", "wrist_roll")}
        tcp = m.site("tcp").id
        lo, hi = m.jnt_range[m.joint("elbow_pitch").id]
        ylo, yhi = m.jnt_range[m.joint("shoulder_yaw").id]
        mujoco.mj_kinematics(m, d)
        axis_xy = d.xpos[m.body("shoulder_link").id][:2].copy()
        ps = np.arange(lo, hi + 1e-9, np.deg2rad(step_deg))
        out = []
        for p in ps:
            d.qpos[qa["shoulder_yaw"]] = 0.0
            d.qpos[qa["elbow_pitch"]] = p
            mujoco.mj_kinematics(m, d)
            out.append(d.site_xpos[tcp].copy())
        t = np.array(out)
        rel = t[:, :2] - axis_xy
        return cls(axis_xy, ps, np.linalg.norm(rel, axis=1), np.arctan2(rel[:, 1], rel[:, 0]), t[:, 2],
                   float(ylo), float(yhi), float(lo), float(hi), base_h)

    def band(self, z_lo: float, z_hi: float) -> tuple[float, float]:
        """Radial interval of TCP positions whose height is in [z_lo, z_hi] (floor frame)."""
        sel = (self.z >= z_lo) & (self.z <= z_hi)
        if not sel.any():
            return float("nan"), float("nan")
        return float(self.r[sel].min()), float(self.r[sel].max())


class TorchKin:
    """Batched helpers on the GPU: reach distance (gate input), and 2-DOF IK for the expert."""

    def __init__(self, tab: ArmTable, task: dict, device):
        self.tab, self.dev = tab, device
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        self.axis = f(tab.yaw_axis_xy)
        self.pitch, self.r, self.phi0, self.z = f(tab.pitch), f(tab.r), f(tab.phi0), f(tab.z)
        top, oh = task["table"]["height"], task["object"]["height"]
        hb = oh - task["object"]["neck"]["height"]
        # graspable band on the bottle body: TCP height between 25 % and 75 % of the body (floor frame,
        # object standing on the table). The reach annulus is the set of TCP radii with heights in this band.
        self.z_band = (top + 0.25 * hb, top + 0.75 * hb)
        rlo, rhi = tab.band(*self.z_band)
        self.r_lo, self.r_hi = float(rlo), float(rhi)
        sel = (tab.z >= self.z_band[0]) & (tab.z <= self.z_band[1])
        self.phi_lo = float(tab.phi0[sel].min() + tab.yaw_lo)   # bearing limits of the reachable sector
        self.phi_hi = float(tab.phi0[sel].max() + tab.yaw_hi)

    def reach_distance(self, obj_b: torch.Tensor, ring=None) -> torch.Tensor:
        """Distance (m) from the object (base frame xy) to the arm's reachable annular sector; 0 inside.

        This is the gate input d: far zone d > d_far, gray zone d_near <= d <= d_far, near zone d < d_near.
        ring: None = the ring of this environment's fixed table height; or per-world (r_lo, r_hi, phi_lo, phi_hi)
        tensors from ring_for() (generalisation phase: random table heights).
        """
        r_lo, r_hi, phi_lo, phi_hi = (self.r_lo, self.r_hi, self.phi_lo, self.phi_hi) if ring is None else ring
        rel = obj_b[..., :2] - self.axis
        r = torch.linalg.norm(rel, dim=-1)
        phi = torch.atan2(rel[..., 1], rel[..., 0])
        mid = 0.5 * (phi_lo + phi_hi)
        half = 0.5 * (phi_hi - phi_lo)
        dphi = torch.remainder(phi - mid + torch.pi, 2 * torch.pi) - torch.pi
        inside_ang = dphi.abs() <= half
        radial = torch.clamp(torch.maximum(r_lo - r, r - r_hi), min=0.0)
        # outside the angular sector: distance to the nearer radial edge segment [r_lo, r_hi] at phi = mid +- half
        edge = mid + torch.sign(dphi) * half
        e = torch.stack([torch.cos(edge), torch.sin(edge)], -1)
        t = torch.minimum(torch.maximum((rel * e).sum(-1), torch.as_tensor(r_lo, device=rel.device)),
                          torch.as_tensor(r_hi, device=rel.device))
        seg = torch.linalg.norm(rel - t.unsqueeze(-1) * e, dim=-1)
        return torch.where(inside_ang, radial, seg)

    # ---- generalisation phase: the ring as a function of the table height (bottle standing on the table)
    def build_ring_table(self, task: dict, h_lo: float = 0.30, h_hi: float = 0.75, step: float = 0.001,
                         r_min: float = 0.25):
        """Per table-height bin: (r_lo, r_hi, phi_lo, phi_hi) of TCP positions whose height lies in the bottle's grasp
        band (25-75 % of the body above the table), outward branch only (r >= r_min: at low tables the TCP also passes
        the band near the yaw axis, which is not a grasp). Heights with no solution get r_lo = r_hi = 10 (never in reach)."""
        tab = self.tab
        oh, hb = task["object"]["height"], task["object"]["height"] - task["object"]["neck"]["height"]
        hs = np.arange(h_lo, h_hi + 1e-9, step)
        rows = []
        for h in hs:
            sel = (tab.z >= h + 0.25 * hb) & (tab.z <= h + 0.75 * hb) & (tab.r >= r_min)
            if sel.any():
                rows.append((tab.r[sel].min(), tab.r[sel].max(), tab.phi0[sel].min() + tab.yaw_lo,
                             tab.phi0[sel].max() + tab.yaw_hi))
            else:
                rows.append((10.0, 10.0, 0.0, 0.0))
        self.ring_h = (h_lo, step, len(hs))
        self.ring_tab = torch.as_tensor(np.array(rows), dtype=torch.float32, device=self.dev)
        return self.ring_tab

    def ring_for(self, top: torch.Tensor):
        """Per-world ring (r_lo, r_hi, phi_lo, phi_hi) for table heights top (n,)."""
        h0, st, m = self.ring_h
        i = torch.round((top - h0) / st).long().clamp(0, m - 1)
        return tuple(self.ring_tab[i, j] for j in range(4))

    def ik(self, target_b: torch.Tensor, z_pref: torch.Tensor | None = None):
        """Yaw/pitch putting the TCP over target (base frame, z above the floor). Returns (yaw, pitch, radial_err).

        Pitch: among grid pitches with |z - z_target| < 1.5 cm the one with the smallest radial error,
        else the one with the closest height. Yaw: bearing of the target minus phi0(pitch), wrapped.
        """
        rel = target_b[..., :2] - self.axis
        r_t = torch.linalg.norm(rel, dim=-1, keepdim=True)
        z_t = (target_b[..., 2] if z_pref is None else z_pref).unsqueeze(-1)
        dz = (self.z - z_t).abs()
        cost = torch.where(dz < 0.015, (self.r - r_t).abs(), 10.0 + dz)
        i = cost.argmin(-1)
        p = self.pitch[i]
        yaw = torch.atan2(rel[..., 1], rel[..., 0]) - self.phi0[i]
        yaw = torch.remainder(yaw + torch.pi, 2 * torch.pi) - torch.pi
        return yaw, p, self.r[i] - r_t.squeeze(-1)

    def pitch_for_z(self, z: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
        """Pitch whose TCP height is closest to z, preferring solutions near `near`."""
        cost = (self.z - z.unsqueeze(-1)).abs() + 0.02 * (self.pitch - near.unsqueeze(-1)).abs()
        return self.pitch[cost.argmin(-1)]


if __name__ == "__main__":
    task = load_task()
    tab = ArmTable.build(task)
    tk = TorchKin(tab, task, "cpu")
    print("yaw axis (base frame)", tab.yaw_axis_xy.round(4), "base_h", tab.base_h)
    print("pitch range deg", np.degrees([tab.pitch_lo, tab.pitch_hi]).round(1), "yaw range deg", np.degrees([tab.yaw_lo, tab.yaw_hi]).round(1))
    for p in np.deg2rad([-90, -60, -30, 0, 30, 60, 90]):
        i = np.argmin(abs(tab.pitch - p))
        print(f"pitch {np.degrees(tab.pitch[i]):6.1f}: r {tab.r[i]:.3f} z {tab.z[i]:.3f} phi0 {np.degrees(tab.phi0[i]):7.1f}")
    print("grasp z band", np.round(tk.z_band, 3), "reach annulus r", round(tk.r_lo, 3), round(tk.r_hi, 3),
          "sector deg", np.degrees([tk.phi_lo, tk.phi_hi]).round(1))
    for xy in [(-0.5, 0.0), (-0.7, 0.0), (0.5, 0.0), (-0.3, 0.4), (-1.5, 0.3)]:
        print(xy, "reach distance", float(tk.reach_distance(torch.tensor([xy], dtype=torch.float32))[0]))
