"""Explicit safety layer between a learned policy and the motors (hardware plan, Phase A).

Batched over n worlds (torch); on the robot n = 1 on the CPU (deploy/cmrl_supervisor.py wires it to a runtime).
The same file runs in simulation (cmrl.supervised_eval) and on the robot. It changes only the policy's normalised
action a (n, 6) = [base_v, base_w, d_shoulder, d_elbow, d_wrist, d_closure]; the policy itself is unchanged.

Rules, in order:
1. Fresh target. The tracker keeps its last bottle estimate forever (cmrl/perception.py Tracker) and moves it with
   the odometry, so the estimate's error grows with the distance driven and the rotation since the last confirming
   detection, not with time. The far zone runs on it freely (camera-first driving lets the bottle leave the view while
   steering around obstacles). Closer than d_far and before the grasp, the track is stale when the base has driven
   more than `max_travel` m or turned more than `max_rot` rad since the last confirming detection. Then an explicit
   re-acquire behaviour replaces the policy: the base turns in place to point the camera at the estimate (gain
   `reacq_gain`, at most `reacq_w` rad/s; the arm and gripper hold) until a detection confirms the track. If no
   detection confirms it within `reacq_timeout` s, the episode ends in a safe abort (the robot holds; on the robot:
   stop and report). The near zone (base off) only waits.
2. Grasp guard (near zone). Closing (d_closure > 0) needs a settled base (measured |v| <= settle_v, |w| <= settle_w)
   and a non-stale track; otherwise the closure delta is 0. Retries are counted on the commanded closure with
   hysteresis: closed (>= 0.7) in the near zone, re-opened (<= 0.3), closed again = one retry; more than
   `max_retries` is a safe abort.
3. Swept-volume monitor (base motion, all zones). The robot body -- the chassis column (radius `footprint`, from the
   floor to `body_top`), the arm link points at their measured angles (radius `arm_radius`) and a held bottle
   (radius `bottle_radius`) -- is swept along the commanded arc (v, w) for t_react + braking time
   (max(|v|) / accel_v, max(|w|) / accel_w) + `horizon_extra`, sampled at `n_check` poses. Obstacle points: the last
   `buffer_frames` depth frames, carried along with the odometry, between z_floor and z_max, without the arm's own
   points. Rotation is checked too (the stowed arm sweeps an arc when the base turns). The largest scale in `scales`
   whose sweep keeps every body point >= margin from every obstacle point is applied to (v, w) (scale 0 = stop is
   always allowed). Margin: `margin` in the far zone; `dock_margin` in the gray / near zones (docking at the table
   needs proximity; table-top points are above the chassis and are ignored for it there). If the robot is already
   closer than the margin, motions that do not reduce the clearance are still allowed, so it can back or turn away.
"""
from __future__ import annotations

import math

import torch

DEFAULTS = dict(
    d_far=0.35, d_near=0.006, max_travel=0.5, max_rot=0.8, reacq_gain=1.5, reacq_w=0.6, reacq_timeout=6.0,
    dt=0.1, settle_v=0.02, settle_w=0.10, max_retries=2,
    footprint=0.234, body_top=0.53, arm_radius=0.06, bottle_radius=0.05,
    z_floor=0.04, z_max=1.9, max_range=2.0, points_per_frame=768, buffer_frames=5,
    t_react=0.15, horizon_extra=0.3, n_check=6, margin=0.05, dock_margin=0.0,
    scales=(1.0, 0.6, 0.3), monitor=True, grasp_guard=True,
    fresh_gate=False,   # rule 1 off by default: in simulation it cost 15 / 256 successes and did not pay off even with
                        # 5 % odometry drift (docs/DESIGN.md); re-evaluate with Patrick's measured drift
)


def unicycle(v, w, tau):
    """Pose (x, y, th) after time tau along the arc (v, w); v, w (n,), tau float."""
    th = w * tau
    small = w.abs() < 1e-4
    ws = torch.where(small, torch.ones_like(w), w)
    x = torch.where(small, v * tau, v / ws * torch.sin(th))
    y = torch.where(small, 0.5 * v * w * tau * tau, v / ws * (1 - torch.cos(th)))
    return x, y, th


class Supervisor:
    def __init__(self, n: int, cfg: dict | None = None, device="cpu"):
        self.c = dict(DEFAULTS)
        self.c.update(cfg or {})
        self.n, self.dev = n, torch.device(device)
        c = self.c
        F, M = int(c["buffer_frames"]), int(c["points_per_frame"])
        self.buf = torch.zeros(n, F, M, 3, device=self.dev)        # odometry-frame obstacle points
        self.buf_ok = torch.zeros(n, F, M, dtype=torch.bool, device=self.dev)
        self.slot = 0
        z = lambda dt=torch.float32: torch.zeros(n, dtype=dt, device=self.dev)
        self.aborted, self.closed_state, self.reopened = z(torch.bool), z(torch.bool), z(torch.bool)
        self.closes, self.holds, self.scaled, self.stops, self.clear_min = z(torch.long), z(), z(), z(), z()
        self.retries, self.reacq_t, self.reacq_ticks = z(torch.long), z(), z()
        self.travel, self.rot = z(), z()
        self.prev_odom = torch.zeros(n, 3, device=self.dev)
        self.clear_min += 1e3
        self.abort_reason = z(torch.long)          # 0 none, 1 stale track (re-acquire failed), 2 retries

    def reset(self, mask):
        idx = mask.nonzero().squeeze(-1)
        self.buf_ok[idx] = False
        for t in (self.aborted, self.closed_state, self.reopened):
            t[idx] = False
        for t in (self.closes, self.holds, self.scaled, self.stops, self.abort_reason, self.retries, self.reacq_t,
                  self.reacq_ticks, self.travel, self.rot):
            t[idx] = 0
        self.prev_odom[idx] = float("nan")
        self.clear_min[idx] = 1e3

    # ------------------------------------------------------------------ obstacle points
    @torch.no_grad()
    def add_frame(self, P_b, valid, odom, arm_pts):
        """P_b (n, m, 3) depth points in the base frame (floor z), valid (n, m), odom (n, 3) odometry pose of this
        frame, arm_pts (n, L, 3) arm link points (base frame)."""
        c = self.c
        ok = valid & (P_b[..., 2] >= c["z_floor"]) & (P_b[..., 2] <= c["z_max"])
        r = torch.hypot(P_b[..., 0], P_b[..., 1])
        ok &= (r <= c["max_range"]) & (r > 0.5 * c["footprint"])
        r2 = (c["arm_radius"] + 0.04) ** 2
        for l in range(arm_pts.shape[1]):
            ok &= ((P_b - arm_pts[:, l, None, :]) ** 2).sum(-1) > r2
        M = self.buf.shape[2]
        key = torch.where(ok, r, torch.full_like(r, 1e9))      # keep the nearest points
        k = min(M, key.shape[1])
        kv, ki = torch.topk(key, k, dim=1, largest=False)
        sel = torch.gather(P_b, 1, ki[..., None].expand(-1, -1, 3))
        cs, sn = torch.cos(odom[:, 2:3]), torch.sin(odom[:, 2:3])
        po = torch.stack([odom[:, 0:1] + cs * sel[..., 0] - sn * sel[..., 1],
                          odom[:, 1:2] + sn * sel[..., 0] + cs * sel[..., 1], sel[..., 2]], -1)
        s = self.slot
        self.buf[:, s] = 0
        self.buf_ok[:, s] = False
        self.buf[:, s, :k] = po
        self.buf_ok[:, s, :k] = kv < 1e8
        self.slot = (s + 1) % self.buf.shape[1]

    def _points_now(self, odom):
        """Buffered points in the current base frame (n, F*M, 3), valid (n, F*M)."""
        P = self.buf.view(self.n, -1, 3)
        ok = self.buf_ok.view(self.n, -1)
        dx, dy = P[..., 0] - odom[:, 0:1], P[..., 1] - odom[:, 1:2]
        cs, sn = torch.cos(odom[:, 2:3]), torch.sin(odom[:, 2:3])
        return torch.stack([cs * dx + sn * dy, -sn * dx + cs * dy, P[..., 2]], -1), ok

    # ------------------------------------------------------------------ swept clearance
    def _clearance(self, Pb, ok, body, body_r, v, w, horizon, low_only_chassis):
        """Minimum clearance (n,) over the sampled arc poses tau in (0, horizon] and at tau = 0 (returned second).
        body (n, L, 3) body points (base frame) with radii body_r (n, L); the chassis is the column (index 0)."""
        c = self.c
        n = self.n
        big = torch.full_like(Pb[..., 0], 1e3)
        col_ok = ok & (Pb[..., 2] <= c["body_top"])
        if low_only_chassis is not None:            # docking: table-top points are above the chassis
            col_ok &= ~low_only_chassis
        out = []
        for k in range(int(c["n_check"]) + 1):
            tau = horizon * k / int(c["n_check"])
            x, y, th = unicycle(v, w, tau) if k else (torch.zeros_like(v),) * 3
            # obstacle points in the robot frame at that pose (instead of moving the body)
            dx, dy = Pb[..., 0] - x[:, None], Pb[..., 1] - y[:, None]
            cs, sn = torch.cos(th)[:, None], torch.sin(th)[:, None]
            qx, qy = cs * dx + sn * dy, -sn * dx + cs * dy
            d_col = torch.where(col_ok, torch.hypot(qx, qy) - c["footprint"], big).min(-1).values
            q3 = torch.stack([qx, qy, Pb[..., 2]], -1)                           # (n, P, 3)
            d_b = ((q3[:, None] - body[:, 1:, None, :]) ** 2).sum(-1).sqrt() - body_r[:, 1:, None]
            d_b = torch.where(ok[:, None], d_b, torch.full_like(d_b, 1e3)).min(-1).values.min(-1).values
            out.append(torch.minimum(d_col, d_b))
        allc = torch.stack(out, -1)
        return allc[:, 1:].min(-1).values, allc[:, 0]

    # ------------------------------------------------------------------ filter
    @torch.no_grad()
    def filter(self, a, ctx):
        """a (n, 6) normalised action. ctx: d_hat, held, track_age (s, 0 at a confirming detection), has (n,),
        v_meas, w_meas (n,) model frame, closure (n,) commanded, q (n, 3) arm, odom (n, 3), bottle_b (n, 3),
        cam_axis_b (n, 2) unit camera axis in the base frame, table_h (n,) optional, arm_pts (n, L, 3), limits
        {max_v, v_back, max_w, accel_v, accel_w}, alive (n,) optional. Returns the filtered action and info."""
        c, n = self.c, self.n
        a = a.clone()
        lim = ctx["limits"]
        far = ctx["d_hat"] >= c["d_far"]
        near = ctx["d_hat"] <= c["d_near"]
        held = ctx["held"]
        # odometry travel / rotation since the last confirming detection (tracker age resets to 0 on one)
        od = ctx["odom"]
        po = torch.where(torch.isnan(self.prev_odom), od, self.prev_odom)
        self.travel += torch.linalg.norm(od[:, :2] - po[:, :2], dim=-1)
        self.rot += torch.remainder(od[:, 2] - po[:, 2] + math.pi, 2 * math.pi).sub(math.pi).abs()
        self.prev_odom = od.clone()
        confirmed = ctx["has"] & (ctx["track_age"] <= 1e-6)
        self.travel = torch.where(confirmed, torch.zeros_like(self.travel), self.travel)
        self.rot = torch.where(confirmed, torch.zeros_like(self.rot), self.rot)
        stale = ~ctx["has"] | (self.travel > c["max_travel"]) | (self.rot > c["max_rot"])
        hold = torch.zeros(n, dtype=torch.bool, device=self.dev)
        reacq = torch.zeros(n, dtype=torch.bool, device=self.dev)
        if c["fresh_gate"]:
            need = ~far & ~held & stale & ~self.aborted
            reacq = need & ~near
            hold |= need & near
            # time spent stale inside d_far since the last confirming detection (not reset by zone changes, so an
            # estimate hovering at the far / gray boundary cannot re-acquire forever)
            self.reacq_t = torch.where(~stale, torch.zeros_like(self.reacq_t),
                                       self.reacq_t + c["dt"] * (~far & ~held).float())
            self.reacq_ticks += reacq.float()
            fail = need & (self.reacq_t > c["reacq_timeout"])
            self.abort_reason = torch.where(fail & ~self.aborted, torch.ones_like(self.abort_reason), self.abort_reason)
            self.aborted |= fail
        if c["grasp_guard"]:
            settled = (ctx["v_meas"].abs() <= c["settle_v"]) & (ctx["w_meas"].abs() <= c["settle_w"])
            want_close = (a[:, 5] > 0) & near & ~held
            a[:, 5] = torch.where(want_close & ~(settled & ~stale), torch.zeros_like(a[:, 5]), a[:, 5])
            cl = ctx["closure"]
            newly_closed = (cl >= 0.7) & near & ~held & ~self.closed_state
            self.retries += (newly_closed & self.reopened).long()
            self.closes += newly_closed.long()
            self.reopened = torch.where(newly_closed, torch.zeros_like(self.reopened), self.reopened)
            self.closed_state |= newly_closed
            reop = self.closed_state & (cl <= 0.3)
            self.reopened |= reop
            self.closed_state &= ~reop
            retry_abort = (self.retries > c["max_retries"]) & ~held
            self.abort_reason = torch.where(retry_abort & ~self.aborted, torch.full_like(self.abort_reason, 2), self.abort_reason)
            self.aborted |= retry_abort
        reacq &= ~self.aborted
        hold |= self.aborted
        a = torch.where(hold[:, None], torch.zeros_like(a), a)
        if reacq.any():                 # turn in place so the camera axis points at the estimate
            ax, b = ctx["cam_axis_b"], ctx["bottle_b"][:, :2]
            ang = torch.atan2(ax[:, 0] * b[:, 1] - ax[:, 1] * b[:, 0], ax[:, 0] * b[:, 0] + ax[:, 1] * b[:, 1])
            w = (c["reacq_gain"] * ang).clamp(-c["reacq_w"], c["reacq_w"]) / ctx["limits"]["max_w"]
            r6 = torch.zeros_like(a)
            r6[:, 1] = w
            a = torch.where(reacq[:, None], r6, a)
        self.holds += (hold | reacq).float()
        scale = torch.ones(n, device=self.dev)
        if c["monitor"]:
            v = torch.where(a[:, 0] < 0, a[:, 0] * lim["max_v"], a[:, 0] * lim["v_back"])
            w = a[:, 1] * lim["max_w"]
            moving = (v.abs() > 1e-4) | (w.abs() > 1e-4)
            if moving.any():
                Pb, ok = self._points_now(ctx["odom"])
                body = torch.cat([torch.zeros(n, 1, 3, device=self.dev), ctx["arm_pts"]], 1)
                br = torch.full(body.shape[:2], c["arm_radius"], device=self.dev)
                if held.any():
                    bot = ctx["bottle_b"][:, None, :]
                    body = torch.cat([body, bot], 1)
                    br = torch.cat([br, torch.where(held, c["bottle_radius"], -1e3)[:, None]], 1)
                tbl = None
                if "table_h" in ctx:
                    tbl = (~far)[:, None] & (Pb[..., 2] >= ctx["table_h"][:, None] - 0.06)
                vm = torch.maximum(ctx["v_meas"].abs(), v.abs())
                wm = torch.maximum(ctx["w_meas"].abs(), w.abs())
                horizon = c["t_react"] + torch.maximum(vm / lim["accel_v"], wm / lim["accel_w"]) + c["horizon_extra"]
                horizon = float(horizon.max())
                margin = torch.where(far, torch.full_like(v, c["margin"]), torch.full_like(v, c["dock_margin"]))
                chosen = torch.zeros(n, device=self.dev)
                decided = ~moving
                for s in c["scales"]:
                    cl, cl0 = self._clearance(Pb, ok, body, br, v * s, w * s, horizon, tbl)
                    allowed = (cl >= torch.minimum(margin, cl0 - 0.005)) & ~decided
                    chosen = torch.where(allowed, torch.full_like(chosen, s), chosen)
                    decided |= allowed
                    if s == c["scales"][0]:
                        self.clear_min = torch.minimum(self.clear_min, torch.where(ctx.get("alive", torch.ones_like(held)),
                                                                                    cl0, self.clear_min))
                scale = torch.where(moving, chosen, scale)
                a[:, :2] = a[:, :2] * scale[:, None]
                self.scaled += (moving & (scale < 1) & (scale > 0)).float()
                self.stops += (moving & (scale == 0)).float()
        return a, {"hold": hold, "reacquire": reacq, "scale": scale, "aborted": self.aborted.clone()}
