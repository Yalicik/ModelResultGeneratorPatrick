"""Patrick's motor and base sensors as the camera policies see them (configs/camera.yaml "sensors").

  shoulder yaw (DC05 + encoder): angle quantised to the encoder resolution (ASSUMED 0.1 deg, to be confirmed),
      speed from encoder differences with noise;
  elbow pitch (RX-64), wrist roll and fingers (AX-18A): Present Position 0.29 deg / unit, Present Speed
      0.111 rpm / unit (ROBOTIS e-Manual);
  finger Present Load: |servo torque| / max torque, "an inferred value based on the internal output value, not a
      measured value using a torque sensor" (e-Manual), modelled from the simulated actuator force, quantised to
      0.1 % and with noise;
  Kobuki odometry: forward displacement and yaw change per tick from wheel encoders (11.7 ticks / mm) and the
      factory-calibrated z gyro, with a per-episode scale error (slip, wheel radius) and per-tick noise; lateral slip
      is invisible to odometry. Measured v, w = displacement / tick.
"""
from __future__ import annotations

import torch

from .env import quat_yaw


class RobotSensors:
    def __init__(self, env, cfg: dict, seed: int = 0):
        self.env, self.c = env, cfg["sensors"]
        self.dev, self.n = env.dev, env.n
        m = env.sim.mj_model
        self.fin_act = [m.actuator("finger_right").id, m.actuator("finger_left").id]
        fr = m.actuator_forcerange[self.fin_act]
        self.fin_max = torch.tensor(abs(fr).max(1), dtype=torch.float32, device=self.dev)
        self.g = torch.Generator(device=self.dev).manual_seed(seed + 777)
        z = lambda *s: torch.zeros(self.n, *s, device=self.dev)
        self.scale_s, self.scale_w = z(), z()
        self.prev = z(3)
        self.extra_odom_scale = 0.0        # robustness sweeps: fixed extra scale error
        self.reset(torch.ones(self.n, dtype=torch.bool, device=self.dev))

    def _true_base(self):
        q = self.env.d.qpos[:, self.env.bq:self.env.bq + 7]
        return torch.stack([q[:, 0], q[:, 1], quat_yaw(q[:, 3:7])], -1)

    def reset(self, mask):
        idx = mask.nonzero().squeeze(-1)
        k = len(idx)
        if k == 0:
            return
        u = lambda b: (torch.rand(k, generator=self.g, device=self.dev) * 2 - 1) * b
        self.scale_s[idx] = u(self.c["odom_scale_err"]) + self.extra_odom_scale
        self.scale_w[idx] = u(self.c["gyro_scale_err"])
        self.prev[idx] = self._true_base()[idx]

    def read(self) -> dict:
        env, c = self.env, self.c
        d = env.d
        q = torch.stack([d.qpos[:, i] for i in env.arm_q], -1)
        dq = torch.stack([d.qvel[:, i] for i in env.arm_d], -1)
        fq = torch.stack([d.qpos[:, i] for i in env.fin_q], -1)
        qs = torch.tensor([c["shoulder_enc_rad"], c["dxl_pos_rad"], c["dxl_pos_rad"]], device=self.dev)
        q_m = torch.round(q / qs) * qs
        fq_m = torch.round(fq / c["dxl_pos_rad"]) * c["dxl_pos_rad"]
        sp = c["dxl_speed_rad_s"]
        dq_m = torch.cat([dq[:, :1] + c["shoulder_vel_noise"] * torch.randn(self.n, 1, generator=self.g, device=self.dev),
                          torch.round(dq[:, 1:] / sp) * sp], -1)
        frac = (fq_m - env.q_open) / (env.q_closed - env.q_open)
        f = d.actuator_force[:, self.fin_act].abs() / self.fin_max
        load = torch.round(f.clamp(0, 1) * 1023) / 1023 + c["finger_load_noise"] * torch.randn(f.shape, generator=self.g, device=self.dev)
        # odometry increment in the previous robot frame
        base = self._true_base()
        p0 = self.prev
        dx, dy = base[:, 0] - p0[:, 0], base[:, 1] - p0[:, 1]
        cs, sn = torch.cos(p0[:, 2]), torch.sin(p0[:, 2])
        dyaw = torch.remainder(base[:, 2] - p0[:, 2] + torch.pi, 2 * torch.pi) - torch.pi
        mid = 0.5 * dyaw
        ds = (cs * dx + sn * dy) * torch.cos(mid) + (-sn * dx + cs * dy) * torch.sin(mid)   # along the mean heading
        ds_m = ds * (1 + self.scale_s) + c["odom_step_noise"] * torch.randn(self.n, generator=self.g, device=self.dev) * (ds.abs() > 1e-5)
        dyaw_m = dyaw * (1 + self.scale_w) + c["gyro_step_noise"] * torch.randn(self.n, generator=self.g, device=self.dev) * (dyaw.abs() > 1e-5)
        self.prev = base
        # odometry increment expressed as (dx, dy) in the previous frame along the mean heading
        d_odom = torch.stack([ds_m * torch.cos(mid), ds_m * torch.sin(mid), dyaw_m], -1)
        return {"q": q_m, "dq": dq_m, "finger_q": fq_m, "finger_frac": frac, "finger_load": load,
                "d_odom": d_odom, "v": ds_m / env.dt, "w": dyaw_m / env.dt}
