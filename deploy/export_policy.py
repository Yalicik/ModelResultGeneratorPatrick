"""Export a trained run to a robot policy folder and verify it against the simulator.

    scripts/py.sh deploy/export_policy.py runs/<RUN> [--ckpt best] [--out exports/<RUN>] [--verify-episodes 4]

Writes exports/<RUN>/:
    actor.onnx, actor.pt   input: 44 floats (cmrl.env OBS_NAMES + goal_x, goal_y, goal_z in the base frame),
                           output: 6 normalised actions. Input normalisation and the distance gates are inside.
    policy.json            observation / action names, command scaling and limits, gate parameters, the arm
                           kinematic chain (FK for the TCP observation) and the reach-ring parameters.
    cmrl_runtime.py        copy of deploy/cmrl_runtime.py (numpy runtime: measurements in, absolute motor angles out)
Verification: closed-loop simulator episodes where, at every tick, the runtime is fed the simulator's measurements;
its observation, action and integrated motor targets must match the training environment's.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

from cmrl.env import ACTION_NAMES, OBS_NAMES, PickHoldEnv, to_base  # noqa: E402
from cmrl.evaluate import load_agent  # noqa: E402
from cmrl.policy import REACH_IDX  # noqa: E402
from cmrl.scene import load_task, scene_xml  # noqa: E402
from cmrl.train import make_x  # noqa: E402


class Exported(nn.Module):
    def __init__(self, agent):
        super().__init__()
        self.norm, self.actor = agent.norm, agent.actor

    def forward(self, x):
        obs, goal_b = x[:, :len(OBS_NAMES)], x[:, len(OBS_NAMES):]
        return self.actor(self.norm(make_x(obs, goal_b)), obs[:, REACH_IDX])


def kin_chain(task):
    m = mujoco.MjModel.from_xml_string(scene_xml(task, visual=False))
    chain = []
    for b, j in (("shoulder_link", "shoulder_yaw"), ("forearm_link", "elbow_pitch"), ("hand_link", "wrist_roll")):
        bid = m.body(b).id
        chain.append({"body": b, "pos": m.body_pos[bid].tolist(), "quat": m.body_quat[bid].tolist(),
                      "axis": m.jnt_axis[m.joint(j).id].tolist()})
    sid = m.site("tcp").id
    return chain, m.site_pos[sid].tolist(), float(m.body("base_link").pos[2])


def export(run: Path, ckpt: str, out: Path):
    dev = torch.device("cpu")
    agent, cfg = load_agent(run, ckpt, dev)
    task = load_task()
    env_ref = PickHoldEnv(1, device="cuda:0") if torch.cuda.is_available() else None
    kin = env_ref.kin if env_ref else None
    out.mkdir(parents=True, exist_ok=True)
    model = Exported(agent).eval()
    x = torch.zeros(1, len(OBS_NAMES) + 3)
    torch.jit.trace(model, x).save(str(out / "actor.pt"))
    try:
        torch.onnx.export(model, x, str(out / "actor.onnx"), input_names=["obs"], output_names=["action"],
                          dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}}, opset_version=17, dynamo=False)
    except Exception as e:     # TorchScript alone is enough for the runtime
        print("onnx export failed:", e)
    chain, tcp_site, base_h = kin_chain(task)
    c = task["control"]
    g = agent.actor.gate.describe()
    spec = {
        "source_run": str(run.relative_to(ROOT)), "checkpoint": ckpt, "arch": cfg["arch"],
        "obs": OBS_NAMES + ["goal_x", "goal_y", "goal_z"], "action": ACTION_NAMES,
        "rate_hz": c["rate_hz"], "angle_unit": "rad", "arm_mode": "delta_integrated_to_absolute",
        "command": {"max_v": c["max_v"], "max_w": c["max_w"], "accel_v": c["accel_v"], "accel_w": c["accel_w"],
                    "arm_delta_max": c["arm_delta_max"], "closure_delta_max": 0.25,
                    "arm_lo": env_ref.ctrl_lo[:3].tolist(), "arm_hi": env_ref.ctrl_hi[:3].tolist(),
                    "finger_open": env_ref.q_open, "finger_closed": env_ref.q_closed},
        "gate": g,
        "kinematics": {"chain": chain, "tcp_site": tcp_site, "base_h": base_h, "axis_xy": kin.axis.tolist(),
                       "r_lo": kin.r_lo, "r_hi": kin.r_hi, "phi_lo": kin.phi_lo, "phi_hi": kin.phi_hi},
        "goal_lift_default": float(np.mean(task["success"]["goal_lift"])),
        "table": task["table"], "notes": "obs from robot encoders + ROS scene (bottle / table pose); see README",
    }
    (out / "policy.json").write_text(json.dumps(spec, indent=1))
    shutil.copy(ROOT / "deploy" / "cmrl_runtime.py", out / "cmrl_runtime.py")
    del env_ref
    return agent


@torch.no_grad()
def verify(out: Path, agent, episodes: int, seed: int = 31):
    """Closed loop in simulation; the runtime recomputes obs/action/targets from raw measurements each tick."""
    from cmrl_runtime import GatedPolicyRuntime
    rt = GatedPolicyRuntime(out)
    env = PickHoldEnv(episodes, seed=seed, device="cuda:0", auto_reset=False)
    from cmrl.train import fixed_layouts
    lay = fixed_layouts(env, seed)
    obs, goal = env.reset(layout=lay)
    goals0 = env.goal.clone()
    agent_gpu = agent
    for mod in (agent.actor, agent.norm):
        mod.to(env.dev)

    def meas(i):
        d = env.d
        base = env.base_pose()[i].cpu().numpy()
        bv = d.qvel[i, env.bd:env.bd + 6].cpu().numpy()
        return {"q": [float(d.qpos[i, k]) for k in env.arm_q], "dq": [float(d.qvel[i, k]) for k in env.arm_d],
                "finger_q": [float(d.qpos[i, k]) for k in env.fin_q],
                "base_v": float(math.cos(base[2]) * bv[0] + math.sin(base[2]) * bv[1]), "base_w": float(bv[5]),
                "base_pose": base.tolist(), "table_pose": [0.0, 0.0, 0.0], "object_pos": env.obj_pos()[i].tolist(),
                "object_up": env.obj_up()[i].tolist(), "touch": env.touches()[i].float().tolist()}

    rts = []
    for i in range(episodes):
        r = GatedPolicyRuntime(out)
        r.reset(meas(i))
        r.goal_world = env.goal[i].cpu().numpy().astype(float)
        r.target = env.arm_goal[i, :3].cpu().numpy().astype(float)
        rts.append(r)
    # (1) per-step equivalence: runtime state synced to the simulator's, then obs and action compared
    max_obs, max_act = 0.0, 0.0
    for t in range(env.max_steps):
        goal_b = to_base(goal, env.base_pose())
        a = agent_gpu.act(obs, goal_b, explore=False)
        for i in range(episodes):
            r = rts[i]
            r.target = env.arm_goal[i, :3].cpu().numpy().astype(float)
            r.closure = float(env.closure[i])
            r.cmd = env.cmd[i].cpu().numpy().astype(float)
            r.prev = env.prev_action[i].cpu().numpy().astype(float)
            x, _ = r.observe(meas(i))
            ref = torch.cat([obs[i], goal_b[i]]).cpu().numpy()
            max_obs = max(max_obs, float(np.abs(x - ref).max()))
            cmd = r.step(meas(i))
            max_act = max(max_act, float(np.abs(np.array(cmd["action"]) - a[i].cpu().numpy()).max()))
        out_s = env.step(a)
        obs, goal = out_s.obs, out_s.goal
    succ_agent = int(out_s.info["success"].sum())
    # (2) closed loop: the runtime's commands drive the simulator (same layouts and goals)
    obs, goal = env.reset(layout=lay)
    env.goal[:] = goals0
    for i in range(episodes):
        rts[i].reset(meas(i))
        rts[i].goal_world = goals0[i].cpu().numpy().astype(float)
        rts[i].target = env.arm_goal[i, :3].cpu().numpy().astype(float)
    max_tgt = 0.0
    for t in range(env.max_steps):
        acts = torch.tensor(np.array([rts[i].step(meas(i))["action"] for i in range(episodes)]), dtype=torch.float32, device=env.dev)
        out_s = env.step(acts)
        for i in range(episodes):
            max_tgt = max(max_tgt, float(np.abs(rts[i].target - env.arm_goal[i, :3].cpu().numpy()).max()))
    succ = int(out_s.info["success"].sum())
    rep = {"episodes": episodes, "success_training_actor": succ_agent, "success_runtime_closed_loop": succ,
           "max_obs_err": max_obs, "max_action_err": max_act, "max_motor_target_err_rad": max_tgt}
    (out / "verify.json").write_text(json.dumps(rep, indent=1))
    print("verify:", rep)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify-episodes", type=int, default=4)
    a = ap.parse_args()
    run = Path(a.run).resolve()
    out = Path(a.out) if a.out else ROOT / "exports" / run.name
    agent = export(run, a.ckpt, out)
    print("exported to", out)
    if a.verify_episodes:
        verify(out, agent, a.verify_episodes)


if __name__ == "__main__":
    main()
