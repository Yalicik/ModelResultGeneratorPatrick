"""Robot-side wiring of the explicit safety layer (cmrl/supervisor.py, same file as in simulation) to an exported
runtime (cmrl_cam_runtime.py or cmrl_gen_runtime.py).

    from cmrl_supervisor import RuntimeSupervisor
    rt.action_filter = RuntimeSupervisor(rt)        # or patrick_adapter.run(..., supervisor=RuntimeSupervisor(rt))

The runtime calls it every tick with the network's action, before it integrates the arm / gripper targets and the
base command, so the runtime's own state (targets, closure, base command, previous action) follows what the
supervisor let through. Inputs come from the runtime's own sensing of that tick (depth frame resampled to the
policy camera, tracker, measured joints, odometry); nothing privileged. `last` holds the latest decision
(hold / re-acquire / speed scale / abort) for the run log.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]


def _supervisor_module():
    try:
        from cmrl import supervisor          # inside the repository
    except ImportError:                      # export folder copied to the robot: supervisor.py next to the runtime
        import supervisor
    return supervisor


class RuntimeSupervisor:
    def __init__(self, rt, cfg: dict | None = None):
        if str(_ROOT) not in sys.path:
            sys.path.insert(0, str(_ROOT))
        S = _supervisor_module()
        c = rt.spec["command"]
        g = rt.spec.get("gen", {}).get("map", {})
        base = {"dt": 1.0 / float(rt.spec["rate_hz"]), "d_far": rt.gate["d_far"], "d_near": rt.gate["d_near"]}
        if g:
            base.update({"z_floor": g.get("z_floor", 0.04), "z_max": g.get("z_max", 1.9)})
        base.update(cfg or {})
        self.sup = S.Supervisor(1, base, "cpu")
        self.lim = {"max_v": c["max_v"], "v_back": c["v_back_max"], "max_w": c["max_w"], "accel_v": c["accel_v"],
                    "accel_w": c["accel_w"]}
        self.last = None
        self.started = False

    def _arm_points(self, rt, q):
        fk, P = rt.fk, rt.P
        N = q.shape[0]
        R = torch.eye(3).repeat(N, 1, 1)
        p = torch.zeros(N, 3)
        p[:, 2] = fk.base_h
        pts = []
        for i, (pos, Rq, ax) in enumerate(fk.links):
            p = p + R @ pos
            R = R @ Rq @ P._axis_rot(ax, q[:, i])
            pts.append(p)
        pts.append(p + R @ fk.tcp)
        mids = [(a + b) / 2 for a, b in zip(pts[:-1], pts[1:])]
        return torch.stack(pts + mids, 1)

    @torch.no_grad()
    def __call__(self, a, rt, meas, L):
        if not self.started:
            self.sup.reset(torch.ones(1, dtype=torch.bool))
            self.started = True
        tr = rt.sense_state.tracker if hasattr(rt, "sense_state") else rt.tracker
        depth, _, K = rt.resample(meas["depth"], meas["bottle_mask"], meas["calib"])
        M, c = rt.P.cam_to_base_tf(rt.R, rt.t, 1)
        Z = torch.from_numpy(depth).reshape(1, -1)
        Pb = torch.nan_to_num(Z)[..., None] * torch.einsum("kj,nij->nki", rt.rays, M) + c[:, None, :]
        q = torch.tensor([meas["q"]], dtype=torch.float32)
        ap = self._arm_points(rt, q)
        ax = torch.einsum("j,nij->ni", rt.rays.mean(0), M)[:, :2]
        ax = ax / torch.linalg.norm(ax, dim=-1, keepdim=True).clamp(min=1e-6)
        ctx = {"d_hat": torch.tensor([float(L["d_hat"])]), "held": torch.tensor([bool(L.get("held", False))]),
               "track_age": tr.age.clone(), "has": tr.has.clone(),
               "v_meas": torch.tensor([rt.v_sign * float(meas.get("base_v", 0.0))]),
               "w_meas": torch.tensor([float(meas.get("base_w", 0.0))]), "q": q, "odom": tr.odom.clone(),
               "bottle_b": tr.bottle_b(), "arm_pts": ap, "closure": torch.tensor([float(rt.closure)]),
               "cam_axis_b": ax, "limits": self.lim}
        if hasattr(rt, "sense_state") and hasattr(rt.sense_state, "h_est"):
            ctx["table_h"] = torch.where(rt.sense_state.has_h, rt.sense_state.h_est, torch.full((1,), 0.75))
        self.sup.add_frame(Pb, torch.isfinite(Z), ctx["odom"], ap)
        af, info = self.sup.filter(torch.as_tensor(np.asarray(a), dtype=torch.float32)[None], ctx)
        self.last = {k: (v[0].item() if torch.is_tensor(v) else v) for k, v in info.items()}
        self.last["abort_reason"] = ["", "stale track, re-acquire failed", "grasp retries"][int(self.sup.abort_reason[0])]
        return af[0].numpy().astype(float)
