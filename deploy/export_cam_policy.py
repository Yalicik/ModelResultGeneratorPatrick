"""Export a camera-phase policy to a robot folder and verify the runtime in closed loop in simulation.

    scripts/py.sh deploy/export_cam_policy.py POLICY [--ckpt best] [--out exports/cam_<POLICY>] [--verify-episodes 16]

POLICY: a camera student run (runs/<RUN>, cmrl.student) or "modular" (the state study's main_two_gated_s1 network on
the camera estimates). Writes:
    actor.pt              TorchScript: (obs (1, 41), goal_b (1, 3), aux (1, 4), img (1, 2, 45, 80), d (1,)) -> action
                          (1, 6); input normalisation and the distance gates are inside
    policy.json           camera model (policy resolution, extrinsics), bottle / table geometry, perception and
                          tracker parameters, arm kinematics and reach ring, gates, command limits
    perception.py         copy of cmrl/perception.py (the estimator used in training)
    cmrl_cam_runtime.py   copy of deploy/cmrl_cam_runtime.py
    verify.json           closed-loop verification
Verification: test layouts (seed 2026); every tick the runtime receives the simulator's camera frame (depth + mask
at the policy resolution with the measurement model applied) and the sensor readings the training environment used
(quantised encoders, Present Load, odometry pose); it must reproduce the environment's observation and action, and
the closed loop driven by the runtime must succeed as often as the in-simulator policy.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

from cmrl.cam_evaluate import TEACHER_RUN, make_cam_env, make_policy, policy_camfwd  # noqa: E402
from cmrl.camenv import AUX_NAMES  # noqa: E402
from cmrl.env import ACTION_NAMES, OBS_NAMES  # noqa: E402
from cmrl.policy import REACH_IDX  # noqa: E402
from cmrl.scene import load_task  # noqa: E402
from cmrl.train import make_x  # noqa: E402
from cmrl.zed import load_camera_cfg  # noqa: E402


class ExportedStudent(nn.Module):
    def __init__(self, student):
        super().__init__()
        self.norm, self.actor = student.norm, student.actor
        self.visual = student.actor.visual
        self.n_extra = student.n_extra                     # camera-forward teacher: obstacle columns, dropped
        self.register_buffer("keep", student.keep.clone().cpu())

    def forward(self, obs, goal_b, aux, img, d):
        if self.n_extra:
            obs = torch.cat([obs, torch.zeros(obs.shape[0], self.n_extra)], -1)
            xs = self.norm(make_x(obs, goal_b))[:, self.keep]
        else:
            xs = self.norm(make_x(obs, goal_b))
        x = torch.cat([xs, aux], -1)
        u = self.actor.raw(x, img) if self.visual else self.actor.raw(x)
        return self.actor.apply_gate(u, d)


class ExportedModular(nn.Module):
    def __init__(self, agent):
        super().__init__()
        self.norm, self.actor = agent.norm, agent.actor

    def forward(self, obs, goal_b, aux, img, d):
        return self.actor(self.norm(make_x(obs, goal_b)), d)


def export(policy: str, ckpt: str, out: Path):
    dev = torch.device("cpu")
    pol = make_policy(policy, ckpt, dev)
    if policy == "modular":
        model, gate, src = ExportedModular(pol.agent).eval(), pol.agent.actor.gate.describe(), f"runs/{TEACHER_RUN}"
    else:
        model, src = ExportedStudent(pol.student).eval(), f"runs/{policy}"
        gate = pol.student.actor.gate.describe()
    out.mkdir(parents=True, exist_ok=True)
    ex = (torch.zeros(1, len(OBS_NAMES)), torch.zeros(1, 3), torch.zeros(1, len(AUX_NAMES)), torch.zeros(1, 2, 45, 80),
          torch.zeros(1))
    torch.jit.trace(model, ex).save(str(out / "actor.pt"))
    cf = policy_camfwd(policy)
    env = make_cam_env(1, 0, camfwd=cf)
    cc, task = load_camera_cfg(), load_task()
    kin = env.kin
    c = task["control"]
    spec = {
        "source": src, "checkpoint": ckpt, "policy": policy, "rate_hz": c["rate_hz"], "angle_unit": "rad",
        "obs": OBS_NAMES, "aux": AUX_NAMES, "action": ACTION_NAMES, "arm_mode": "delta_integrated_to_absolute",
        "camera": {"model": "ZED 2 left rectified, depth registered (MEASURE.DEPTH)", "width": env.zed.W,
                   "height": env.zed.H, "sim_intrinsics": env.zed.K.as_dict(),
                   "R_base_cam": env.zed.R.cpu().tolist(), "t_base_cam": env.zed.t.cpu().tolist(),
                   "frame_note": "OpenCV camera frame (x right, y down, z forward) -> base frame (x forward, z up, "
                                 "origin on the floor under base_link); from the MJCF / CAD, calibrate on the robot",
                   "policy_pool": 2, "policy_dmax": 4.0, "zed2": cc["zed2"]},
        "geometry": env.geom, "perception": env.pc,
        "command": {"max_v": c["max_v"], "max_w": c["max_w"], "accel_v": c["accel_v"], "accel_w": c["accel_w"],
                    "arm_delta_max": c["arm_delta_max"], "closure_delta_max": 0.25,
                    "arm_lo": env.ctrl_lo[:3].tolist(), "arm_hi": env.ctrl_hi[:3].tolist(),
                    "finger_open": env.q_open, "finger_closed": env.q_closed},
        "gate": gate,
        "kinematics": {**env.kin_chain, "axis_xy": kin.axis.tolist(), "r_lo": kin.r_lo, "r_hi": kin.r_hi,
                       "phi_lo": kin.phi_lo, "phi_hi": kin.phi_hi},
        "goal_lift_default": float(np.mean(task["success"]["goal_lift"])),
        "sensors_assumed": cc["sensors"],
    }
    if cf:   # camera-forward phase
        spec["command"]["v_back_max"] = env.v_back
        spec["kobuki_mount"] = {
            "flip": False,
            "note": "false: CAD orientation, base_link +x = Kobuki bumper front, arm and ZED 2 at the Kobuki rear, "
                    "camera-first driving = Kobuki base_v < 0. true: arm / ZED on the bumper side; the runtime "
                    "negates base_v and adds 180 deg to the odometry heading (no retraining)."}
        spec["start_pose"] = {"note": "arm stow pose the policy was trained to start from (far zone: arm still)",
                              "shoulder_yaw": float(env.q_stow[0]), "elbow_pitch": float(env.q_stow[1]),
                              "wrist_roll": float(env.q_stow[2]), "gripper": "open"}
        spec["camfwd"] = cf
    (out / "policy.json").write_text(json.dumps(spec, indent=1))
    shutil.copy(ROOT / "cmrl" / "perception.py", out / "perception.py")
    shutil.copy(ROOT / "deploy" / "cmrl_cam_runtime.py", out / "cmrl_cam_runtime.py")
    # robot side of the hardware plan: Patrick adapter and the explicit safety layer (deploy/patrick_adapter.py)
    shutil.copy(ROOT / "cmrl" / "supervisor.py", out / "supervisor.py")
    for f in ("cmrl_supervisor.py", "patrick_adapter.py"):
        shutil.copy(ROOT / "deploy" / f, out / f)
    del env
    return pol


@torch.no_grad()
def verify(out: Path, policy: str, ckpt: str, episodes: int, seed: int = 2026, obstacles=None):
    from cmrl_cam_runtime import CameraPolicyRuntime
    dev = torch.device("cuda:0")
    pol = make_policy(policy, ckpt, dev)
    res = {}
    cf = policy_camfwd(policy)
    for mode in ("sim", "runtime"):
        env = make_cam_env(episodes, seed, camfwd=cf)
        lay = env.visible_layouts(seed, episodes, obst_count=obstacles) if cf else env.visible_layouts(seed, episodes)
        reads = {}
        orig = env.sensors.read

        def rd():
            r = orig()
            reads["r"] = r
            return r
        env.sensors.read = rd
        env.g.manual_seed(12345)
        obs, goal = env.reset(layout=lay)
        rts = [CameraPolicyRuntime(out) for _ in range(episodes)]
        vsign = rts[0].v_sign            # simulated measurements in the Kobuki convention of the export
        yaw_off = rts[0].yaw_off
        odom = np.zeros((episodes, 3))

        def meas(i):
            r, fr = reads["r"], env.cam["frame"]
            return {"depth": fr["depth"][i].cpu().numpy(), "bottle_mask": fr["mask"][i].cpu().numpy(),
                    "calib": {"fx": env.zed.K.f, "fy": env.zed.K.f, "cx": env.zed.K.cx, "cy": env.zed.K.cy},
                    "q": r["q"][i].tolist(), "dq": r["dq"][i].tolist(), "finger_q": r["finger_q"][i].tolist(),
                    "finger_load": r["finger_load"][i].tolist(),
                    # Kobuki odometry: the model base pose minus the mount offset (flip: heading - 180 deg)
                    "odom_pose": [odom[i, 0], odom[i, 1], odom[i, 2] - yaw_off],
                    "base_v": float(r["v"][i]) * vsign, "base_w": float(r["w"][i])}   # Kobuki convention

        def integrate():
            dd = reads["r"]["d_odom"].cpu().numpy().astype(np.float64)
            c, s = np.cos(odom[:, 2]), np.sin(odom[:, 2])
            odom[:, 0] += c * dd[:, 0] - s * dd[:, 1]
            odom[:, 1] += s * dd[:, 0] + c * dd[:, 1]
            odom[:, 2] = (odom[:, 2] + dd[:, 2] + math.pi) % (2 * math.pi) - math.pi

        integrate()
        lift = env.lift().cpu().numpy()
        for i, rt in enumerate(rts):
            rt.reset({**meas(i), "q_goal": env.arm_goal[i, :3].tolist()}, goal_lift=float(lift[i]))
        alive = torch.ones(episodes, dtype=torch.bool, device=dev)
        succ = torch.zeros_like(alive)
        e_obs, e_act, e_d, e_cmd, worst = [], [], [], [], {}
        for t in range(env.max_steps):
            a_sim, _ = pol.act(env, obs, goal)
            a_sim = torch.where(env.tracker.has[:, None], a_sim, torch.zeros_like(a_sim))   # wait rule (env.step)
            cmds = []
            vrt = np.zeros(episodes)
            al_before = alive.clone()
            for i, rt in enumerate(rts):
                cm = rt.step(meas(i))
                cmds.append(np.array(cm["action"]))
                vrt[i] = cm["base_v"] * vsign             # back to the model frame (mount sign)
                if alive[i] and mode == "runtime":
                    L = rt.last
                    eo = np.abs(L["obs"] - env.cam["est_obs"][i].cpu().numpy())
                    e_obs.append(eo.max())
                    worst[OBS_NAMES[int(eo.argmax())]] = max(worst.get(OBS_NAMES[int(eo.argmax())], 0.0), float(eo.max()))
                    e_act.append(np.abs(cmds[-1] - a_sim[i].cpu().numpy()).max())
                    e_d.append(abs(L["d_hat"] - float(env.cam["d_hat"][i])))
            a_rt = torch.tensor(np.stack(cmds), dtype=torch.float32, device=dev)
            out_ = env.step(a_rt if mode == "runtime" else a_sim)
            if mode == "runtime":   # the runtime's Kobuki command equals the environment's slew-limited command
                ec = np.abs(vrt - env.cmd[:, 0].cpu().numpy())[al_before.cpu().numpy() & env.tracker.has.cpu().numpy()]
                e_cmd.extend(ec.tolist())
            integrate()
            succ |= out_.info["success"] & alive
            alive &= ~(out_.terminated | out_.truncated | out_.info["success"])
            obs, goal = out_.obs, out_.goal
            if not alive.any():
                break
        res[mode] = {"success": int(succ.sum()), "n": episodes}
        if mode == "runtime":
            res[mode].update({"obs_err_by_name": worst, "obs_err_max": float(np.max(e_obs)), "obs_err_p99": float(np.quantile(e_obs, 0.99)),
                     "act_err_max": float(np.max(e_act)), "act_err_p99": float(np.quantile(e_act, 0.99)),
                     "d_err_max": float(np.max(e_d)), "base_v_cmd_err_max": float(np.max(e_cmd))})
        print(mode, res[mode], flush=True)
        del env
        torch.cuda.empty_cache()
    (out / "verify.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify-episodes", type=int, default=16)
    ap.add_argument("--verify-obstacles", type=int, default=3, help="camera-forward exports: obstacles per episode")
    ap.add_argument("--verify-only", action="store_true", help="verify an existing export folder (--out), no export")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "exports" / ("cam_modular" if a.policy == "modular" else a.policy)
    if not a.verify_only:
        export(a.policy, a.ckpt, out)
        print("exported to", out)
    if a.verify_episodes > 0:
        verify(out, a.policy, a.ckpt, a.verify_episodes, obstacles=a.verify_obstacles if policy_camfwd(a.policy) else None)


if __name__ == "__main__":
    main()
