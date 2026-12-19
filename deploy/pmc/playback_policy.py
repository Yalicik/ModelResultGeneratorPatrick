"""Open-loop playback of a replica's command file on PatrickMovementControllers.

    cd ~/Desktop/PatrickMovementControllers
    python3 deploy.py --policy <ChangingModesRL>/deploy/pmc/playback_policy.py \
                      --model <ChangingModesRL>/runs/real/<scene>_pmc_<arm>/commands_pmc.csv --hz 10 --dry-run

commands_pmc.csv comes from deploy/pmc/pmc_replica.py (world 0 = the measured scene, closed loop through this
controller's safety layer). First the arm is driven to the file's first arm targets while the base waits; then one
row per tick (arm_q for Joint1..Joint5L, base_vel); after the last row the arm holds and the base stops.
Writes playback_<time>.csv next to the command file: commands, measured joints and odometry, and the replica's
expected odometry for comparison.
"""
import csv
import json
import math
import time
from pathlib import Path

JOINTS = ("Joint1", "Joint2", "Joint3", "Joint4", "Joint5R", "Joint5L")


class Policy:
    def __init__(self, model_path):
        self.path = Path(model_path)
        self.rows = list(csv.DictReader(open(self.path)))
        meta = self.path.with_suffix(".meta.json")
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}
        print(f"[playback] {len(self.rows)} ticks; replica outcome: {self.meta.get('outcome_measured_scene', '?')}")
        self.reset()

    def reset(self):
        self.k, self.phase, self.log, self.t0 = 0, "goto_start", [], None

    def act(self, obs):
        if self.t0 is None:
            self.t0 = obs["t"]
        q0 = [float(self.rows[0][f"arm_{n}"]) for n in JOINTS]
        if self.phase == "goto_start" and obs.get("arm_q") is not None:
            valid = obs.get("arm_valid") or [True] * 6
            err = max(abs(a - b) for a, b, ok in zip(obs["arm_q"][1:4], q0[1:4], valid[1:4]) if ok)
            self._rec(obs, {"arm_q": q0, "base_vel": [0.0, 0.0]}, None)
            if err > 0.03:
                return {"arm_q": q0, "base_vel": [0.0, 0.0]}
        self.phase = "play"
        if self.k >= len(self.rows):
            if self.k == len(self.rows):
                self.flush()
                self.k += 1
            return {"arm_q": list(obs["arm_q_goal"]) if obs.get("arm_q_goal") else None, "base_vel": None}
        r = self.rows[self.k]
        self.k += 1
        act = {"arm_q": [float(r[f"arm_{n}"]) for n in JOINTS], "base_vel": [float(r["v"]), float(r["w"])]}
        self._rec(obs, act, r)
        return act

    def _rec(self, obs, act, r):
        p = obs.get("base_pose") or [float("nan")] * 3
        q = obs.get("arm_q") or [float("nan")] * 6
        row = {"t": round(obs["t"] - self.t0, 3), "phase": self.phase, "row": self.k - 1 if r else -1,
               **{f"cmd_{n}": v for n, v in zip(JOINTS, act["arm_q"])}, "cmd_v": act["base_vel"][0],
               "cmd_w": act["base_vel"][1], **{f"q_{n}": round(v, 4) for n, v in zip(JOINTS, q)},
               "odom_x": round(p[0], 4), "odom_y": round(p[1], 4), "odom_yaw_deg": round(math.degrees(p[2]), 2),
               "exp_odom_x": r["exp_odom_x"] if r else "", "exp_odom_y": r["exp_odom_y"] if r else "",
               "exp_odom_yaw_deg": r["exp_odom_yaw_deg"] if r else ""}
        self.log.append(row)

    def flush(self):
        if not self.log:
            return
        out = self.path.parent / time.strftime("playback_%Y%m%d_%H%M%S.csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.log[0].keys()))
            w.writeheader()
            w.writerows(self.log)
        last = self.rows[-1]
        p = self.log[-1]
        print(f"[playback] log: {out}")
        print(f"[playback] final odometry x {p['odom_x']:+.3f} y {p['odom_y']:+.3f} yaw {p['odom_yaw_deg']:+.1f} deg | "
              f"replica x {float(last['exp_odom_x']):+.3f} y {float(last['exp_odom_y']):+.3f} "
              f"yaw {float(last['exp_odom_yaw_deg']):+.1f} deg")

    def __del__(self):
        try:
            if self.k <= len(self.rows):
                self.flush()
        except Exception:
            pass
