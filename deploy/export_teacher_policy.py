"""Export a generalisation-phase TD3 teacher (privileged observation) for the robot runtime without perception
(deploy/cmrl_teacher_runtime.py; the scene comes from hand measurements, deploy/teacher_replica.py).

    scripts/py.sh deploy/export_teacher_policy.py [RUN=gen_teacher_s1] [--ckpt best] [--out exports/<RUN>]

Writes:
    actor.pt        TorchScript: (obs (1, 80) cmrl.genenv GEN_OBS_NAMES, goal_b (1, 3)) -> action (1, 6);
                    normalisation and the distance gates inside
    policy.json     observation / action names, command limits, gates, arm kinematics (FK chain, reach ring per
                    table height), ZED 2 pose and intrinsics (obstacle visibility), grasp detector, map / planner
                    settings (configs/gen.yaml as trained), kobuki_mount, start pose
    perception.py, gensense.py, genmap.py   copies of the training code (tracker, grasp detector, FK, planner)
    cmrl_teacher_runtime.py, patrick_adapter.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cmrl.env import ACTION_NAMES  # noqa: E402
from cmrl.evaluate import load_agent  # noqa: E402
from cmrl.genenv import GEN_OBS_NAMES, GenEnv  # noqa: E402
from cmrl.gensense import KinLite  # noqa: E402
from cmrl.policy import REACH_IDX  # noqa: E402
from cmrl.scene import load_task  # noqa: E402
from cmrl.train import make_x  # noqa: E402
from cmrl.zed import load_camera_cfg  # noqa: E402


class ExportedTeacher(nn.Module):
    def __init__(self, agent):
        super().__init__()
        self.norm, self.actor = agent.norm, agent.actor

    def forward(self, obs, goal_b):
        return self.actor(self.norm(make_x(obs, goal_b)), obs[:, REACH_IDX])


def export(run: str = "gen_teacher_s1", ckpt: str = "best", out: Path | None = None) -> Path:
    out = out or ROOT / "exports" / run
    agent, cfg = load_agent(ROOT / "runs" / run, ckpt, torch.device("cpu"))
    if not cfg.get("gen"):
        raise SystemExit(f"{run} is not a generalisation-phase teacher")
    model = ExportedTeacher(agent).eval()
    out.mkdir(parents=True, exist_ok=True)
    ex = (torch.zeros(1, len(GEN_OBS_NAMES)), torch.zeros(1, 3))
    with torch.no_grad():
        traced = torch.jit.trace(model, ex)
        x = torch.randn(4, len(GEN_OBS_NAMES)), torch.randn(4, 3)
        assert torch.allclose(traced(*x), model(*x), atol=1e-6)
    traced.save(str(out / "actor.pt"))
    G = cfg["gen"]
    env = GenEnv(1, gen=G, perception=False, seed=0, auto_reset=False)
    cc, task = load_camera_cfg(), load_task()
    c = task["control"]
    spec = {
        "source": f"runs/{run}", "checkpoint": ckpt, "policy": run, "kind": "gen_teacher_blind",
        "arch": cfg["arch"], "rate_hz": c["rate_hz"], "angle_unit": "rad", "obs": GEN_OBS_NAMES,
        "action": ACTION_NAMES, "arm_mode": "delta_integrated_to_absolute",
        "camera": {"R_base_cam": env.zed.R.cpu().tolist(), "t_base_cam": env.zed.t.cpu().tolist(),
                   "intrinsics": env.zed.K.as_dict(),
                   "note": "used only for the obstacle 'seen' check (field of view); OpenCV camera -> base"},
        "visibility": {"max_range": float(G["map"]["max_range"]), "min_points": 2},
        "geometry": {"r0": env.r0, "h0": env.h0, "neck_h": env.neck_h, "obj_h": float(env.oh),
                     "footprint": float(env.footprint)},
        "perception": env.pc, "gen": G, "nominal_table_h": float(task["table"]["height"]),
        "command": {"max_v": c["max_v"], "max_w": c["max_w"], "accel_v": c["accel_v"], "accel_w": c["accel_w"],
                    "arm_delta_max": c["arm_delta_max"], "closure_delta_max": 0.25, "v_back_max": env.v_back,
                    "arm_lo": env.ctrl_lo[:3].tolist(), "arm_hi": env.ctrl_hi[:3].tolist(),
                    "finger_open": env.q_open, "finger_closed": env.q_closed},
        "gate": agent.actor.gate.describe(),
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
    for f in ("cmrl_teacher_runtime.py", "patrick_adapter.py"):
        shutil.copy(ROOT / "deploy" / f, out / f)
    del env
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", default="gen_teacher_s1")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = export(a.run, a.ckpt, Path(a.out) if a.out else None)
    print(out)


if __name__ == "__main__":
    main()
