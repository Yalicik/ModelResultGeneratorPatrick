"""Conventional controller on the deployed estimates (hardware plan, Phase C baseline).

cmrl.expert_gen.GenExpert (route following camera-first, turn, corridor docking, the phase-1 arm sequence) reads the
TRUE state: base pose, bottle position, table height, dock / pre-dock from the true local table normal, the route
planned with the true pose, finger contacts. EstimateExpert runs the same controller on what the camera student has
at run time (cmrl.gensense.StudentSense, the code the robot runs): odometry pose (start frame), the tracked bottle,
the estimated table height and local normal (dock / pre-dock via the same cmrl.gen.dock_from), the student's own
map route carrot, the student's reach-distance estimate d_hat, and the finger-load grasp detector. Measured joint
angles are read from the simulator (the robot measures them too). So it differs from the student only in the
controller: hand-written rules vs the distilled network.

    policy = EstimateExpertPolicy()          # for cmrl.gen_evaluate.gen_rollout on a GenEnv(perception=True)
"""
from __future__ import annotations

import torch

from .env import to_base
from .gen import dock_from


class _EstView:
    """The environment as the controller sees it: estimates in the odometry (start) frame instead of the truth."""

    def __init__(self, env):
        object.__setattr__(self, "_env", env)

    def __getattr__(self, k):
        return getattr(self._env, k)

    def refresh(self):
        env = self._env
        ss, tr, cam = env.ss, env.tracker, env.cam
        h = torch.where(ss.has_h, ss.h_est, torch.full_like(ss.h_est, float(env.top.mean())))
        self.__dict__.update(top=h, ring=env.kin.ring_for(h))
        dock, psi, pre, hn = dock_from(env.kin, tr.p[:, :2], ss.nrm_s, h + env.oh / 2, env.gen["expert"]["predock"])
        self.__dict__.update(dock_w=dock, psi_w=psi, pre_w=pre, h_w=hn)
        self.__dict__["_base"] = tr.odom.clone()
        self.__dict__["_obj"] = tr.p.clone()
        self.__dict__["_d"] = cam["d_hat"].clone()
        self.__dict__["_touch"] = cam["touch_hat"].clone() if "touch_hat" in cam else tr.held[:, None].expand(-1, 2)
        o = tr.odom
        c, s = torch.cos(o[:, 2]), torch.sin(o[:, 2])
        r = ss.route_s[:, :2]
        self.__dict__["_carrot"] = torch.stack([o[:, 0] + c * r[:, 0] - s * r[:, 1], o[:, 1] + s * r[:, 0] + c * r[:, 1]], -1)

    def base_pose(self):
        return self._base

    def obj_pos(self):
        return self._obj

    def reach_dist(self, base=None, obj=None):
        return self._d

    def carrot_world(self):
        return self._carrot

    def touches(self):
        return self._touch


class EstimateExpertPolicy:
    uses = "camera"

    def __init__(self, name="est_expert"):
        self.name, self.gate, self.ex, self.view = name, None, None, None

    def act(self, env, obs, goal):
        from .expert_gen import GenExpert
        if self.ex is None or self.view._env is not env:
            self.view = _EstView(env)
            self.ex = GenExpert(self.view)
        self.view.refresh()
        a = self.ex.act()
        a = torch.where(env.tracker.has[:, None], a, torch.zeros_like(a))     # wait rule (no detection yet)
        return a, env.cam["d_hat"]
