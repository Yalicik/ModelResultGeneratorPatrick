"""Closed-loop check of an exported policy through Patrick's real command path, with MuJoCo as the robot.

The export scripts' own verification (export_cam_policy.py / export_gen_policy.py) feeds the runtime's normalised
action straight back into the simulator. This check instead routes every tick through the code that will run on the
robot:

    simulator sensors --(sim -> hardware conventions)--> HardwareMap.meas() --> runtime.step()
        --> HardwareMap.command() (finger map, wheel limit) --> patrick_robot TargetInterpolator at 50 Hz
        --> patrick_robot SafetyShield (joint limits, per-tick rate cap, base speed / accel limits)
        --> the targets and base command actually sent --(hardware -> sim)--> simulator

and starts every episode from the stow pose clamped to the hardware joint limits (what Patrick does when the
trained stow pose is outside them). Modes, all on the same layouts:
    direct            runtime -> simulator (the export's own check; reference)
    patrick           the path above with config/robot.yaml as it is (elbow limit +-1.40 rad)
    patrick_elbow157  the same with the elbow limit raised to +-1.5708 rad (the simulation's range)

Not modelled: intra-tick differences between the hardware interpolation and the simulated servo ramp (the simulator
receives the target sent at the end of each 100 ms tick), sensor timing, real servo / wheel dynamics and contact
physics (Phase B measures those, docs/HARDWARE_PROTOCOL.md).

    scripts/py.sh deploy/verify_patrick_path.py EXPORT_DIR [--episodes 64] [--obstacles 3] [--family train]
                                                [--modes direct,patrick,patrick_elbow157] [--out FILE]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))
PATRICK = ROOT.parent / "patrick_robot"
sys.path.insert(0, str(PATRICK))

from patrick_adapter import ARM, FINGERS, HardwareMap  # noqa: E402


def load_patrick_cfg(mode: str) -> dict:
    from patrick_robot.config import load_config
    cfg = load_config()
    if mode == "patrick_elbow157":
        cfg = copy.deepcopy(cfg)
        cfg["servos"]["elbow_pitch"]["limits_rad"] = [-1.5708, 1.5708]
    return cfg


class Plant:
    """Simulator + per-world runtimes for one export (camera-forward or generalisation)."""

    def __init__(self, export: Path, episodes: int, seed: int, obstacles: int, family: str):
        self.export, self.n, self.seed = export, episodes, seed
        self.spec = json.loads((export / "policy.json").read_text())
        self.kind = "gen" if "gen" in self.spec else "cam"
        self.obstacles, self.family = obstacles, family
        sys.path.insert(0, str(export))
        run = Path(self.spec["source"]).name
        dev = torch.device("cuda:0")
        if self.kind == "gen":
            from cmrl.gen_evaluate import family_layouts
            from cmrl.student import load_gen_student
            st, _ = load_gen_student(ROOT / "runs" / run, self.spec.get("checkpoint", "best"), dev)
            self.G = st.gen
            del st
            self.layouts = tuple(t[:episodes] for t in family_layouts(self.G, family, seed, 512, "cuda:0"))
        else:
            from cmrl.cam_evaluate import policy_camfwd
            self.cf = policy_camfwd(run)

    def env(self):
        if self.kind == "gen":
            from cmrl.genenv import GenEnv
            return GenEnv(self.n, gen=self.G, family=self.family, perception=True, seed=self.seed, auto_reset=False)
        from cmrl.cam_evaluate import make_cam_env
        env = make_cam_env(self.n, self.seed, camfwd=self.cf)
        self.layouts = env.visible_layouts(self.seed, self.n, obst_count=self.obstacles) if self.cf \
            else env.visible_layouts(self.seed, self.n)
        return env

    def runtime(self):
        if self.kind == "gen":
            from cmrl_gen_runtime import GenPolicyRuntime
            return GenPolicyRuntime(self.export)
        from cmrl_cam_runtime import CameraPolicyRuntime
        return CameraPolicyRuntime(self.export)


@torch.no_grad()
def run_mode(plant: Plant, mode: str) -> dict:
    from patrick_robot.safety import SafetyShield
    from patrick_robot.trajectory import TargetInterpolator
    n, dev = plant.n, torch.device("cuda:0")
    env = plant.env()
    hw = mode != "direct"
    if hw:
        cfg = load_patrick_cfg(mode)
        hm = HardwareMap(cfg, plant.spec)
        shields = [SafetyShield(cfg, hm.limits, hm.speeds) for _ in range(n)]
        interps = [TargetInterpolator(1.0 / float(plant.spec["rate_hz"])) for _ in range(n)]
        period = 1.0 / float(plant.spec["rate_hz"])
        sub = int(cfg["rates"]["control_hz"]) // int(plant.spec["rate_hz"])
        dt_sub = 1.0 / float(cfg["rates"]["control_hz"])
        # start pose: the stow pose clamped to the hardware limits (in simulation coordinates)
        lo_s = hm.arm_to_sim({k: hm.limits[k][0] for k in ARM})
        hi_s = hm.arm_to_sim({k: hm.limits[k][1] for k in ARM})
        for j in range(3):
            a_, b_ = sorted((lo_s[j], hi_s[j]))
            env.q_stow[j] = float(min(max(float(env.q_stow[j]), a_), b_))
        sent = [None] * n
    reads = {}
    orig = env.sensors.read

    def rd():
        r = orig()
        reads["r"] = r
        return r
    env.sensors.read = rd
    env.g.manual_seed(12345)
    obs, goal = env.reset(layout=plant.layouts)
    rts = [plant.runtime() for _ in range(n)]
    vsign, yaw_off = rts[0].v_sign, rts[0].yaw_off
    odom = np.zeros((n, 3))
    rt_err = {"q": 0.0, "finger_q": 0.0, "finger_load": 0.0}

    def meas_sim(i):
        r, fr = reads["r"], env.cam["frame"]
        return {"depth": fr["depth"][i].cpu().numpy(), "bottle_mask": fr["mask"][i].cpu().numpy(),
                "calib": {"fx": env.zed.K.f, "fy": env.zed.K.f, "cx": env.zed.K.cx, "cy": env.zed.K.cy},
                "q": r["q"][i].tolist(), "dq": r["dq"][i].tolist(), "finger_q": r["finger_q"][i].tolist(),
                "finger_load": r["finger_load"][i].tolist(),
                "odom_pose": [odom[i, 0], odom[i, 1], odom[i, 2] - yaw_off],
                "base_v": float(r["v"][i]) * vsign, "base_w": float(r["w"][i])}

    def meas(i):
        m = meas_sim(i)
        if not hw:
            return m
        # what Patrick's sensors report for this simulated state (hardware conventions) ...
        q = hm.arm_to_hw(m["q"])
        q.update({nm: hm.finger_to_hw(nm, m["finger_q"][k]) for k, nm in enumerate(FINGERS)})
        arm_state = SimpleNamespace(q=q, dq={nm: m["dq"][k] / hm.sign[nm] for k, nm in enumerate(ARM)},
                                    load={nm: m["finger_load"][k] * hm.sim_force / hm.full_torque
                                          for k, nm in enumerate(FINGERS)})
        base_state = SimpleNamespace(x=m["odom_pose"][0], y=m["odom_pose"][1], yaw=m["odom_pose"][2],
                                     v=m["base_v"], w=m["base_w"])
        # ... and the adapter's conversion back
        h = hm.meas(arm_state, base_state, {"depth": m["depth"], "bottle_mask": m["bottle_mask"], "calib": m["calib"]})
        for k in rt_err:
            rt_err[k] = max(rt_err[k], float(np.max(np.abs(np.asarray(h[k]) - np.asarray(m[k])))))
        return h

    def integrate():
        dd = reads["r"]["d_odom"].cpu().numpy().astype(np.float64)
        c, s = np.cos(odom[:, 2]), np.sin(odom[:, 2])
        odom[:, 0] += c * dd[:, 0] - s * dd[:, 1]
        odom[:, 1] += s * dd[:, 0] + c * dd[:, 1]
        odom[:, 2] = (odom[:, 2] + dd[:, 2] + math.pi) % (2 * math.pi) - math.pi

    integrate()
    lift = env.lift().cpu().numpy()
    stg = env.stagger.cpu().numpy() if hasattr(env, "stagger") else np.zeros(n, int)
    for i, rt in enumerate(rts):
        m0 = {**meas(i), "q_goal": env.arm_goal[i, :3].tolist()}
        if plant.kind == "gen":
            rt.reset(m0, goal_lift=float(lift[i]), stagger=int(stg[i]))
        else:
            rt.reset(m0, goal_lift=float(lift[i]))
        if hw:
            sent[i] = hm.arm_to_hw(env.arm_goal[i, :3].tolist())
            sent[i].update(hm.closure_to_hw(0.0))
            interps[i].set(sent[i], -period)          # the first segment starts at the stow pose
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    keys = ("success", "obstacle", "chassis", "arm_strike", "fell", "tipped")
    res = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in keys}
    reached = torch.zeros(n, dtype=torch.bool, device=dev)
    clamp_ticks = {nm: 0 for nm in (*ARM, *FINGERS)}
    clamp_eps = {nm: set() for nm in (*ARM, *FINGERS)}
    rate_ticks = {nm: 0 for nm in (*ARM, *FINGERS)}
    base_diff = {"v": 0.0, "w": 0.0}
    wheel_scaled, act_clip, finger_asym, alive_ticks = 0, 0, 0.0, 0
    arm_dmax = env.arm_dmax.cpu().numpy()
    t0 = time.time()
    for t in range(env.max_steps):
        acts = np.zeros((n, 6))
        al = alive.cpu().numpy()
        for i, rt in enumerate(rts):
            cm = rt.step(meas(i))
            if not hw:
                acts[i] = cm["action"]
                continue
            tgt, (v_c, w_c) = hm.command(cm)
            if al[i]:
                alive_ticks += 1
                wheel_scaled += int(abs(v_c - cm["base_v"]) > 1e-6 or abs(w_c - cm["base_w"]) > 1e-6)
            it = interps[i]
            it.set(tgt, t * period)
            clamped_here, rated_here = set(), set()
            for s in range(sub):
                want = it.at(t * period + (s + 1) * dt_sub)
                out, events = shields[i].arm_targets(want, sent[i], dt_sub)
                for e in events:
                    clamped_here.add(e.split(":")[0])
                for nm in want:
                    lo, hi = hm.limits[nm]
                    if abs(out[nm] - min(max(want[nm], lo), hi)) > 1e-9:
                        rated_here.add(nm)
                sent[i] = out
                v_a, w_a = shields[i].base_command(v_c, w_c, dt_sub)
            if al[i]:
                for nm in clamped_here:
                    clamp_ticks[nm] += 1
                    clamp_eps[nm].add(i)
                for nm in rated_here:
                    rate_ticks[nm] += 1
                base_diff["v"] = max(base_diff["v"], abs(v_a - v_c))
                base_diff["w"] = max(base_diff["w"], abs(w_a - w_c))
            # the sent targets -> the simulator's normalised action that reproduces them
            q_s = np.array(hm.arm_to_sim(sent[i]))
            a = np.zeros(6)
            a[2:5] = (q_s - env.arm_goal[i, :3].cpu().numpy()) / arm_dmax
            fr = [hm.finger_frac_hw(nm, sent[i][nm]) for nm in FINGERS]
            finger_asym = max(finger_asym, abs(fr[0] - fr[1]))
            a[5] = (float(np.mean(fr)) - float(env.closure[i])) / 0.25
            v_m = v_a * vsign
            a[0] = v_m / env.max_v if v_m < 0 else v_m / env.v_back
            a[1] = w_a / env.max_w
            if al[i] and np.any(np.abs(a) > 1 + 1e-4):
                act_clip += 1
            acts[i] = np.clip(a, -1, 1)
        out_ = env.step(torch.tensor(acts, dtype=torch.float32, device=dev))
        integrate()
        reached |= (env.reach_dist() <= 0.006) & alive
        for k in keys[1:]:
            res[k] |= out_.info[k] & alive & ~out_.info["success"]
        res["success"] |= out_.info["success"] & alive
        alive &= ~(out_.terminated | out_.truncated | out_.info["success"])
        obs, goal = out_.obs, out_.goal
        if not alive.any():
            break
    r = {"mode": mode, "episodes": n, "success": int(res["success"].sum()), "reached_near": int(reached.sum()),
         "obstacle": int(res["obstacle"].sum()), "table": int((res["chassis"] | res["arm_strike"]).sum()),
         "fell_or_tipped": int((res["fell"] | res["tipped"]).sum()),
         "per_episode_success": res["success"].int().tolist(), "seconds": round(time.time() - t0, 1)}
    if hw:
        r.update({"start_elbow_sim": float(env.q_stow[1]), "clamp_ticks": clamp_ticks,
                  "clamp_episodes": {k: len(v) for k, v in clamp_eps.items()}, "rate_limited_ticks": rate_ticks,
                  "alive_ticks": alive_ticks, "wheel_limit_ticks": wheel_scaled, "action_outside_sim_range_ticks": act_clip,
                  "base_cmd_change_by_shield_max": base_diff, "finger_frac_asymmetry_max": finger_asym,
                  "sensor_roundtrip_err_max": rt_err})
    print(json.dumps({k: v for k, v in r.items() if k != "per_episode_success"}), flush=True)
    del env
    torch.cuda.empty_cache()
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--obstacles", type=int, default=3)
    ap.add_argument("--family", default="train")
    ap.add_argument("--modes", default="direct,patrick,patrick_elbow157")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    export = Path(args.export).resolve()
    plant = Plant(export, args.episodes, args.seed, args.obstacles, args.family)
    res = {"export": str(export), "kind": plant.kind, "seed": args.seed, "modes": {}}
    for m in args.modes.split(","):
        res["modes"][m] = run_mode(plant, m)
    base = res["modes"].get("direct")
    if base:
        from scipy.stats import binomtest
        for m, r in res["modes"].items():
            if m == "direct":
                continue
            b = sum(1 for x, y in zip(base["per_episode_success"], r["per_episode_success"]) if x and not y)
            c = sum(1 for x, y in zip(base["per_episode_success"], r["per_episode_success"]) if y and not x)
            r["vs_direct"] = {"lost": b, "gained": c, "mcnemar_p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0}
    out = Path(args.out) if args.out else export / "verify_patrick.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
