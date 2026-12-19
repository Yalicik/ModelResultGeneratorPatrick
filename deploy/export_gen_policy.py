"""Export a generalisation-phase camera student and verify the runtime in closed loop in simulation.

    scripts/py.sh deploy/export_gen_policy.py RUN [--ckpt best] [--out exports/<RUN>] [--verify-episodes 16]
                                              [--family train] [--acc]

--acc: bottle-acquisition pool on (perception.bottle_accum_frames = cmrl.gen_evaluate.ACC_FRAMES in policy.json and in
the verification environment; the "RUN+acc" evaluation rows).

Writes:
    actor.pt             TorchScript: (est (1, 41), route (1, 3), goal_b (1, 3), aux (1, 4), img (1, 2, 45, 80),
                         map (1, 3, 40, 40), d (1,)) -> action (1, 6); normalisation and the distance gates inside
    policy.json          camera model, bottle geometry, perception / tracker parameters, map and planner settings
                         (configs/gen.yaml), arm kinematics (FK chain, reach ring per table height), gates, command
                         limits, kobuki_mount, start pose
    perception.py, genmap.py, gensense.py   copies of the training code (the student-side pipeline)
    cmrl_gen_runtime.py  copy of deploy/cmrl_gen_runtime.py
    verify.json          closed-loop verification
Verification: test layouts (seed 2026) of a family; every tick the runtime receives the simulator's camera frame and
the sensor readings the training environment used; it must reproduce the environment's student inputs (estimated
state, route) and actions, and the closed loop driven by the runtime must succeed as often as the in-simulator policy.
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

from cmrl.env import ACTION_NAMES  # noqa: E402
from cmrl.gen_evaluate import ACC_FRAMES, StudentPolicy, family_layouts  # noqa: E402
from cmrl.genenv import AUX_NAMES, GEN_BASE_NAMES, GenEnv  # noqa: E402
from cmrl.gensense import KinLite  # noqa: E402
from cmrl.scene import load_task  # noqa: E402
from cmrl.student import load_gen_student  # noqa: E402
from cmrl.train import make_x  # noqa: E402
from cmrl.zed import load_camera_cfg  # noqa: E402


class ExportedGenStudent(nn.Module):
    def __init__(self, st):
        super().__init__()
        self.norm, self.actor = st.norm, st.actor
        self.n_base, self.n_obs = st.n_base, st.n_obs
        self.use_map = bool(st.actor.use_map)
        self.register_buffer("keep", st.keep.clone().cpu())

    def forward(self, est, route, goal_b, aux, img, mp, d):
        n = est.shape[0]
        full = torch.cat([est, torch.zeros(n, self.n_obs - self.n_base - 3), route], -1)
        xs = self.norm(make_x(full, goal_b))[:, self.keep]
        x = torch.cat([xs, aux], -1)
        u = self.actor.raw(x, img, mp if self.use_map else None)
        return self.actor.apply_gate(u, d)


def gen_cfg(st, acc: bool):
    """The student's phase config (as trained); acc: bottle-acquisition pool on."""
    if not acc:
        return st.gen
    import copy
    G = copy.deepcopy(st.gen)
    G.setdefault("perception", {})["bottle_accum_frames"] = ACC_FRAMES
    return G


def export(run: str, ckpt: str, out: Path, acc: bool = False):
    st, cfg = load_gen_student(ROOT / "runs" / run, ckpt, torch.device("cpu"))
    model = ExportedGenStudent(st).eval()
    out.mkdir(parents=True, exist_ok=True)
    ex = (torch.zeros(1, len(GEN_BASE_NAMES)), torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1, len(AUX_NAMES)),
          torch.zeros(1, 2, 45, 80), torch.zeros(1, 3, 40, 40), torch.zeros(1))
    torch.jit.trace(model, ex).save(str(out / "actor.pt"))
    G = gen_cfg(st, acc)
    env = GenEnv(1, gen=G, perception=True, seed=0, auto_reset=False)
    cc, task = load_camera_cfg(), load_task()
    c = task["control"]
    spec = {
        "source": f"runs/{run}", "checkpoint": ckpt, "policy": run, "arch": cfg["arch"], "rate_hz": c["rate_hz"],
        "angle_unit": "rad", "obs": GEN_BASE_NAMES, "aux": AUX_NAMES, "action": ACTION_NAMES,
        "inputs": {"map": bool(st.actor.use_map), "route": bool(st.actor.use_route)},
        "arm_mode": "delta_integrated_to_absolute",
        "camera": {"model": "ZED 2 left rectified, depth registered (MEASURE.DEPTH)", "width": env.zed.W,
                   "height": env.zed.H, "sim_intrinsics": env.zed.K.as_dict(),
                   "R_base_cam": env.zed.R.cpu().tolist(), "t_base_cam": env.zed.t.cpu().tolist(),
                   "frame_note": "OpenCV camera frame (x right, y down, z forward) -> base frame (x forward, z up, "
                                 "origin on the floor under base_link); from the MJCF / CAD, calibrate on the robot",
                   "policy_pool": 2, "policy_dmax": 4.0, "zed2": cc["zed2"]},
        "geometry": {"r0": env.r0, "h0": env.h0, "neck_h": env.neck_h}, "perception": env.pc, "gen": G,
        "nominal_table_h": float(task["table"]["height"]),
        "command": {"max_v": c["max_v"], "max_w": c["max_w"], "accel_v": c["accel_v"], "accel_w": c["accel_w"],
                    "arm_delta_max": c["arm_delta_max"], "closure_delta_max": 0.25, "v_back_max": env.v_back,
                    "arm_lo": env.ctrl_lo[:3].tolist(), "arm_hi": env.ctrl_hi[:3].tolist(),
                    "finger_open": env.q_open, "finger_closed": env.q_closed},
        "gate": st.actor.gate.describe(),
        "kinematics": {"fk": env.kin_chain, "lite": KinLite.export(env.kin)},
        "goal_lift_default": float(np.mean(task["success"]["goal_lift"])),
        "kobuki_mount": {
            "flip": False,
            "note": "false: CAD orientation, base_link +x = Kobuki bumper front, arm and ZED 2 at the Kobuki rear, "
                    "camera-first driving = Kobuki base_v < 0. true: arm / ZED on the bumper side; the runtime "
                    "negates base_v and adds 180 deg to the odometry heading (no retraining)."},
        "start_pose": {"note": "arm stow pose the policy was trained to start from (far zone: arm still)",
                       "shoulder_yaw": float(env.q_stow[0]), "elbow_pitch": float(env.q_stow[1]),
                       "wrist_roll": float(env.q_stow[2]), "gripper": "open"},
        "sensors_assumed": cc["sensors"],
    }
    (out / "policy.json").write_text(json.dumps(spec, indent=1))
    for f in ("perception.py", "genmap.py", "gensense.py"):
        shutil.copy(ROOT / "cmrl" / f, out / f)
    shutil.copy(ROOT / "deploy" / "cmrl_gen_runtime.py", out / "cmrl_gen_runtime.py")
    # robot side of the hardware plan: Patrick adapter and the explicit safety layer (deploy/patrick_adapter.py)
    shutil.copy(ROOT / "cmrl" / "supervisor.py", out / "supervisor.py")
    for f in ("cmrl_supervisor.py", "patrick_adapter.py"):
        shutil.copy(ROOT / "deploy" / f, out / f)
    del env
    return st


@torch.no_grad()
def verify(out: Path, run: str, ckpt: str, episodes: int, family: str = "train", seed: int = 2026, flip: bool = False,
           acc: bool = False):
    sys.path.insert(0, str(out))
    from cmrl_gen_runtime import GenPolicyRuntime
    dev = torch.device("cuda:0")
    st, _ = load_gen_student(ROOT / "runs" / run, ckpt, dev)
    pol = StudentPolicy(st, run)
    G = gen_cfg(st, acc)
    lay = tuple(t[:episodes] for t in family_layouts(G, family, seed, 512, "cuda:0"))
    res = {}
    for mode in ("sim", "runtime"):
        env = GenEnv(episodes, gen=G, family=family, perception=True, seed=seed, auto_reset=False)
        reads = {}
        orig = env.sensors.read

        def rd():
            r = orig()
            reads["r"] = r
            return r
        env.sensors.read = rd
        env.g.manual_seed(12345)
        obs, goal = env.reset(layout=lay)
        rts = [GenPolicyRuntime(out) for _ in range(episodes)]
        if flip:
            for rt in rts:
                rt.flip, rt.v_sign, rt.yaw_off = True, -1.0, math.pi
        vsign, yaw_off = rts[0].v_sign, rts[0].yaw_off
        odom = np.zeros((episodes, 3))

        def meas(i):
            r, fr = reads["r"], env.cam["frame"]
            return {"depth": fr["depth"][i].cpu().numpy(), "bottle_mask": fr["mask"][i].cpu().numpy(),
                    "calib": {"fx": env.zed.K.f, "fy": env.zed.K.f, "cx": env.zed.K.cx, "cy": env.zed.K.cy},
                    "q": r["q"][i].tolist(), "dq": r["dq"][i].tolist(), "finger_q": r["finger_q"][i].tolist(),
                    "finger_load": r["finger_load"][i].tolist(),
                    "odom_pose": [odom[i, 0], odom[i, 1], odom[i, 2] - yaw_off],
                    "base_v": float(r["v"][i]) * vsign, "base_w": float(r["w"][i])}

        def integrate():
            dd = reads["r"]["d_odom"].cpu().numpy().astype(np.float64)
            c, s = np.cos(odom[:, 2]), np.sin(odom[:, 2])
            odom[:, 0] += c * dd[:, 0] - s * dd[:, 1]
            odom[:, 1] += s * dd[:, 0] + c * dd[:, 1]
            odom[:, 2] = (odom[:, 2] + dd[:, 2] + math.pi) % (2 * math.pi) - math.pi

        integrate()
        lift = env.lift().cpu().numpy()
        stg = env.stagger.cpu().numpy()
        for i, rt in enumerate(rts):
            rt.reset({**meas(i), "q_goal": env.arm_goal[i, :3].tolist()}, goal_lift=float(lift[i]), stagger=int(stg[i]))
        alive = torch.ones(episodes, dtype=torch.bool, device=dev)
        succ = torch.zeros_like(alive)
        e_obs, e_route, e_act, e_cmd, worst, worst_at = [], [], [], [], {}, {}
        for t in range(env.max_steps):
            a_sim, _ = pol.act(env, obs, goal)
            cmds, vrt = [], np.zeros(episodes)
            al_before = alive.clone()
            for i, rt in enumerate(rts):
                cm = rt.step(meas(i))
                cmds.append(np.array(cm["action"]))
                vrt[i] = cm["base_v"] * vsign
                if alive[i] and mode == "runtime":
                    c_rt = rt.last["cam"]
                    eo = np.abs(c_rt["est_obs"][0].numpy() - env.cam["est_obs"][i].cpu().numpy())
                    e_obs.append(eo.max())
                    nm = GEN_BASE_NAMES[int(eo.argmax())]
                    worst[nm] = max(worst.get(nm, 0.0), float(eo.max()))
                    if eo.max() >= worst_at.get("err", -1.0):
                        worst_at = {"err": float(eo.max()), "input": nm, "episode": i, "t_s": round(t * env.dt, 1)}
                    e_route.append(float(np.abs(c_rt["route"][0].numpy() - env.cam["route"][i].cpu().numpy()).max()))
                    if env.tracker.has[i]:
                        e_act.append(np.abs(cmds[-1] - a_sim[i].cpu().numpy()).max())
            a_rt = torch.tensor(np.stack(cmds), dtype=torch.float32, device=dev)
            out_ = env.step(a_rt if mode == "runtime" else a_sim)
            if mode == "runtime":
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
            q = lambda v, p: float(np.quantile(v, p)) if len(v) else float("nan")
            res[mode].update({"obs_err_by_name": worst, "obs_err_max": float(np.max(e_obs)), "obs_err_p99": q(e_obs, 0.99),
                              "route_err_max": float(np.max(e_route)), "route_err_p99": q(e_route, 0.99),
                              "act_err_max": float(np.max(e_act)), "act_err_p99": q(e_act, 0.99),
                              "ticks_compared": len(e_obs),
                              "share_ticks_err_gt_0.1": {"obs": float(np.mean(np.array(e_obs) > 0.1)),
                                                         "route": float(np.mean(np.array(e_route) > 0.1)),
                                                         "act": float(np.mean(np.array(e_act) > 0.1))},
                              "worst_obs_tick": worst_at,
                              "base_v_cmd_err_max": float(np.max(e_cmd)) if e_cmd else float("nan")})
        print(mode, res[mode], flush=True)
        del env
        torch.cuda.empty_cache()
    (out / ("verify_flip.json" if flip else "verify.json")).write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify-episodes", type=int, default=16)
    ap.add_argument("--family", default="train")
    ap.add_argument("--flip", action="store_true", help="verify with kobuki_mount flip (Kobuki convention flipped)")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--acc", action="store_true", help="bottle-acquisition pool on (RUN+acc rows of cmrl.gen_evaluate)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "exports" / a.run
    if not a.verify_only:
        export(a.run, a.ckpt, out, acc=a.acc)
        print("exported to", out)
    if a.verify_episodes > 0:
        verify(out, a.run, a.ckpt, a.verify_episodes, a.family, flip=a.flip, acc=a.acc)


if __name__ == "__main__":
    main()
