"""Play a joint-command CSV on the simulated robot alone (no table, no bottle) and record what it does.

    scripts/py.sh deploy/pmc/robot_only_playback.py runs/real/joint_commands/chair_bottle_front_90cm.csv
        [--out DIR] [--speed 1.0] [--viewer] [--start home|first]

Input: a commands CSV of deploy/pmc/pmc_replica.py (or runs/real/joint_commands/*.csv): one row per 0.1 s with the
controller's goals `sent_Joint1..Joint5L` (after PatrickMovementControllers' limits and speed caps) and the base
command `v`, `w`. Each tick:
    arm    sent_Joint2..4 -> deploy/pmc/joint_map.yaml (sim = (hw - offset) / sign) -> position actuators
    finger sent_Joint5R/L -> closure fraction -> the trained finger angles
    base   v, w -> the controller's acceleration limits (config.py, 20 Hz) -> wheel speeds -> velocity actuators
The robot model is robot/mjcf/patrick_final.xml on a flat floor, plain MuJoCo on the CPU (the same model as training).
The arm starts at the controller's HOME (deploy.py --home-first) unless --start first.

Writes to --out (default: next to the CSV, <name>_robot_only/): robot_only.mp4 (left: following view, right: top view
with the simulated path in red and the replica's expected odometry in green), tracking.png (commanded vs simulated
joints, base path) and tracking.csv (per tick). --viewer opens the interactive MuJoCo viewer instead of a video.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "robot" / "mjcf" / "patrick_final.xml"
JMAP = ROOT / "deploy" / "pmc" / "joint_map.yaml"
POLICY = ROOT / "exports" / "gen_teacher_s1" / "policy.json"
PMC = Path.home() / "Desktop" / "PatrickMovementControllers"
JOINTS = ("Joint1", "Joint2", "Joint3", "Joint4", "Joint5R", "Joint5L")
ARM_SIM = ("shoulder_yaw", "elbow_pitch", "wrist_roll")
HOME = [math.pi / 4, 0.0, math.pi / 2, 0.0, -0.9, 0.9]
BASE = dict(acc_v=0.5, acc_w=2.0, hz=20)
WHEEL_R, WHEEL_SEP = 0.035, 0.230
PERIOD, DT = 0.1, 0.002


def controller_consts():
    """HOME, joint limits and base acceleration limits from PatrickMovementControllers' config.py if present."""
    home, limits, base = list(HOME), None, dict(BASE)
    if PMC.exists():
        sys.path.insert(0, str(PMC))
        try:
            from patrick_control import config
            home, limits = list(config.HOME), [tuple(x) for x in config.JOINT_LIMITS]
            base = dict(acc_v=config.BASE_MAX_ACC_V, acc_w=config.BASE_MAX_ACC_W, hz=config.BASE_SEND_HZ)
        except ImportError:
            pass
    if limits is not None:
        home = [min(max(v, lo), hi) for v, (lo, hi) in zip(home, limits)]
    return home, base


def build_model():
    spec = mujoco.MjSpec.from_file(str(MODEL))
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.62, 0.62, 0.60], rgb2=[0.50, 0.50, 0.48], width=512, height=512)
    mat = spec.add_material(name="floor_mat", texrepeat=[10, 10])     # 10 cm squares on the 2 x 2 m tile
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor_mat",
                friction=[1.0, 0.005, 0.0001], condim=3)
    D = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    wb.add_light(type=D, pos=[0, 0, 3.0], dir=[0.3, 0.2, -1], diffuse=[0.45, 0.45, 0.45], castshadow=True)
    wb.add_light(type=D, pos=[0, 0, 3.0], dir=[-0.5, -0.4, -0.6], diffuse=[0.2, 0.2, 0.2], castshadow=False)
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.25, 0.25, 0.25], [0.2, 0.2, 0.2]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    return spec.compile()


class Robot:
    def __init__(self, m, jm, finger_open, finger_closed, base):
        self.m, self.d = m, mujoco.MjData(m)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from teacher_policy import JointMap          # one definition of the map (mapped / held joints)
        self.jm = JointMap(jm)
        F = jm["fingers"]
        self.f_open = np.array([F[n]["open"] for n in ("Joint5R", "Joint5L")], float)
        self.f_closed = np.array([F[n]["closed"] for n in ("Joint5R", "Joint5L")], float)
        self.q_open, self.q_closed = finger_open, finger_closed
        self.base = base
        self.act = {n: m.actuator(n).id for n in (*ARM_SIM, "finger_right", "finger_left", "wheel_left", "wheel_right")}
        self.qadr = {n: m.jnt_qposadr[m.joint(n).id] for n in (*ARM_SIM, "finger_right", "finger_left")}
        self.base_body = m.body("base_link").id
        self.out = [0.0, 0.0]

    def hw_to_sim(self, hw6):
        arm = self.jm.arm_to_sim(hw6[1:4])
        frac = float(np.mean((np.asarray(hw6[4:6], float) - self.f_open) / (self.f_closed - self.f_open)))
        fq = self.q_open + min(max(frac, 0.0), 1.0) * (self.q_closed - self.q_open)
        return arm, fq

    def reset(self, hw6):
        mujoco.mj_resetData(self.m, self.d)
        arm, fq = self.hw_to_sim(hw6)
        for n, v in zip(ARM_SIM, arm):
            self.d.qpos[self.qadr[n]] = v
        for n in ("finger_right", "finger_left"):
            self.d.qpos[self.qadr[n]] = fq
        self.set_goal(hw6)
        mujoco.mj_forward(self.m, self.d)
        for _ in range(250):                    # settle on the floor
            mujoco.mj_step(self.m, self.d)
        self.out = [0.0, 0.0]

    def set_goal(self, hw6):
        arm, fq = self.hw_to_sim(hw6)
        for n, v in zip(ARM_SIM, arm):
            self.d.ctrl[self.act[n]] = v
        self.d.ctrl[self.act["finger_right"]] = fq
        self.d.ctrl[self.act["finger_left"]] = fq

    def step(self, hw6, v, w, on_substep=None):
        """One 0.1 s control tick: arm goal, then the base send loop (20 Hz acceleration limits) over 50 physics steps."""
        self.set_goal(hw6)
        n_send = max(1, int(round(PERIOD * self.base["hz"])))
        per = int(round(PERIOD / DT)) // n_send
        dt = 1.0 / self.base["hz"]
        for _ in range(n_send):
            self.out[0] += min(max(v - self.out[0], -self.base["acc_v"] * dt), self.base["acc_v"] * dt)
            self.out[1] += min(max(w - self.out[1], -self.base["acc_w"] * dt), self.base["acc_w"] * dt)
            vo, wo = self.out
            self.d.ctrl[self.act["wheel_left"]] = (vo - wo * WHEEL_SEP / 2) / WHEEL_R
            self.d.ctrl[self.act["wheel_right"]] = (vo + wo * WHEEL_SEP / 2) / WHEEL_R
            for _ in range(per):
                mujoco.mj_step(self.m, self.d)
                if on_substep is not None:
                    on_substep()

    def base_pose(self):
        x, y = self.d.xpos[self.base_body][:2]
        R = self.d.xmat[self.base_body].reshape(3, 3)
        return float(x), float(y), math.atan2(R[1, 0], R[0, 0])

    def arm_q(self):
        return np.array([self.d.qpos[self.qadr[n]] for n in ARM_SIM])

    def arm_hw(self):
        return self.jm.arm_to_hw(self.arm_q())


def add_path(scn, pts, rgba, size=0.008):
    for p in pts:
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]), np.array([p[0], p[1], 0.004]),
                            np.eye(3).flatten(), np.array(rgba, np.float32))
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        scn.ngeom += 1


def overlay(img, lines):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return img
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    y = 8
    for ln in lines:
        dr.rectangle([6, y - 2, 12 + 9 * len(ln), y + 17], fill=(255, 255, 255))
        dr.text((10, y), ln, fill=(20, 20, 20), font=font)
        y += 21
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--start", default="home", choices=["home", "first"],
                    help="home: the arm starts at the controller's HOME (deploy.py --home-first); first: at row 0's goal")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--speed", type=float, default=1.0, help="video playback speed (2 = twice as fast)")
    ap.add_argument("--viewer", action="store_true", help="interactive MuJoCo viewer (needs a display), no video")
    a = ap.parse_args()

    src = Path(a.csv).resolve()
    rows = list(csv.DictReader(open(src)))
    meta_p = src.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    jm = yaml.safe_load(JMAP.read_text())
    cmd = json.loads(POLICY.read_text())["command"]
    home, base = controller_consts()
    m = build_model()
    rob = Robot(m, jm, cmd["finger_open"], cmd["finger_closed"], base)
    sent = lambda r: [float(r[f"sent_{j}"]) for j in JOINTS]
    start = list(meta.get("home_arm_q") or home) if a.start == "home" else sent(rows[0])
    rob.reset(start)
    x0, y0, yaw0 = rob.base_pose()
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    rel = lambda x, y: (c0 * (x - x0) + s0 * (y - y0), -s0 * (x - x0) + c0 * (y - y0))
    exp_world = [(x0 + c0 * float(r["exp_odom_x"]) - s0 * float(r["exp_odom_y"]),
                  y0 + s0 * float(r["exp_odom_x"]) + c0 * float(r["exp_odom_y"])) for r in rows]

    if a.viewer:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(m, rob.d) as v:
            v.cam.type, v.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, rob.base_body
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.0, 135.0, -25.0
            for r in rows:
                t0 = time.time()
                rob.step(sent(r), float(r["v"]), float(r["w"]))
                v.sync()
                if not v.is_running():
                    break
                time.sleep(max(0.0, PERIOD / a.speed - (time.time() - t0)))
        return

    out = Path(a.out) if a.out else src.parent / f"{src.stem}_robot_only"
    out.mkdir(parents=True, exist_ok=True)
    W, H = 640, 544
    rd = mujoco.Renderer(m, H, W)
    opt = mujoco.MjvOption()
    follow = mujoco.MjvCamera()                  # behind-right of the arm side, follows the base
    follow.type = mujoco.mjtCamera.mjCAMERA_FREE
    follow.distance, follow.azimuth, follow.elevation = 2.0, 35.0, -18.0
    top = mujoco.MjvCamera()                     # from above, camera direction (base -x) up in the image
    top.type = mujoco.mjtCamera.mjCAMERA_FREE
    top.lookat[:] = [x0 - 0.15, y0, 0.3]
    top.distance, top.azimuth, top.elevation = 1.9, 180.0, -89.0

    frames, trail, log = [], [], []
    every = max(1, int(round(1.0 / (a.fps / a.speed) / DT)))
    k = {"n": 0, "row": rows[0]}

    def grab():
        k["n"] += 1
        if k["n"] % every:
            return
        r = k["row"]
        x, y, yaw = rob.base_pose()
        trail.append((x, y))
        hw = rob.arm_hw()
        follow.lookat[:] = [x, y, 0.42]
        rd.update_scene(rob.d, follow, opt)
        left = overlay(rd.render().copy(), [
            f"t {float(r['t']):5.1f} s   zone {r.get('zone') or '-':4s}  {'PAUSED (arm catching up)' if r.get('paused') == '1' else ''}",
            f"J2 cmd {float(r['sent_Joint2']):+.2f} sim {hw[0]:+.2f}",
            f"J3 cmd {float(r['sent_Joint3']):+.2f} sim {hw[1]:+.2f}",
            f"J4 cmd {float(r['sent_Joint4']):+.2f} sim {hw[2]:+.2f}",
            f"base cmd v {float(r['v']):+.3f} m/s  w {float(r['w']):+.3f} rad/s"])
        rd.update_scene(rob.d, top, opt)
        add_path(rd.scene, exp_world[::5], [0.1, 0.7, 0.2, 0.8], 0.006)
        add_path(rd.scene, trail[::4], [0.85, 0.1, 0.1, 0.9], 0.009)
        bx, by = rel(x, y)
        right = overlay(rd.render().copy(), [
            "top view  red: simulated base  green: expected odometry",
            f"base {bx:+.3f} {by:+.3f} m  yaw {math.degrees(yaw - yaw0):+.1f} deg",
            f"expected {float(r['exp_odom_x']):+.3f} {float(r['exp_odom_y']):+.3f} m  yaw {float(r['exp_odom_yaw_deg']):+.1f} deg"])
        frames.append(np.concatenate([left, right], 1))

    t_start = time.time()
    for r in rows:
        k["row"] = r
        rob.step(sent(r), float(r["v"]), float(r["w"]), on_substep=grab)
        x, y, yaw = rob.base_pose()
        bx, by = rel(x, y)
        hw = rob.arm_hw()
        log.append({"t": float(r["t"]) + PERIOD,
                    **{f"cmd_{j}": float(r[f"sent_{j}"]) for j in ("Joint2", "Joint3", "Joint4")},
                    **{f"sim_{j}": round(float(v), 5) for j, v in zip(("Joint2", "Joint3", "Joint4"), hw)},
                    "cmd_v": float(r["v"]), "cmd_w": float(r["w"]),
                    "sim_x": round(bx, 4), "sim_y": round(by, 4), "sim_yaw_deg": round(math.degrees(yaw - yaw0), 2),
                    "exp_x": float(r["exp_odom_x"]), "exp_y": float(r["exp_odom_y"]),
                    "exp_yaw_deg": float(r["exp_odom_yaw_deg"])})
    sim_s = time.time() - t_start

    with open(out / "tracking.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    import imageio
    imageio.mimsave(str(out / "robot_only.mp4"), frames, fps=a.fps, quality=7, macro_block_size=8)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([r["t"] for r in log])
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    for i, j in enumerate(("Joint2", "Joint3", "Joint4")):
        axx = ax.flat[i]
        axx.plot(t, [r[f"cmd_{j}"] for r in log], color="#1f77b4", label="commanded (sent_)")
        axx.plot(t, [r[f"sim_{j}"] for r in log], color="#d62728", ls="--", label="simulated")
        axx.set_title(f"{j} [rad]")
        lo_, hi_ = axx.get_ylim()
        if hi_ - lo_ < 0.2:
            mid = (hi_ + lo_) / 2
            axx.set_ylim(mid - 0.1, mid + 0.1)
        axx.ticklabel_format(useOffset=False, axis="y")
        axx.set_xlabel("t [s]")
        axx.grid(alpha=0.3)
        axx.legend(loc="best", fontsize=8)
    axx = ax.flat[3]
    axx.plot([r["exp_y"] for r in log], [-r["exp_x"] for r in log], color="#2ca02c", label="expected odometry")
    axx.plot([r["sim_y"] for r in log], [-r["sim_x"] for r in log], color="#d62728", ls="--", label="simulated base")
    axx.set_title("base path, camera direction up [m]")
    axx.set_xlabel("to the right of the camera [m]")
    axx.set_ylabel("along the camera [m]")
    axx.axis("equal")
    axx.grid(alpha=0.3)
    axx.legend(fontsize=8)
    fig.suptitle(f"{src.name}: robot only, plain MuJoCo")
    fig.tight_layout()
    fig.savefig(out / "tracking.png", dpi=110)

    lag = {j: float(np.max(np.abs(np.array([r[f'cmd_{j}'] - r[f'sim_{j}'] for r in log])))) for j in ("Joint2", "Joint3", "Joint4")}
    last = log[-1]
    print(f"simulated {len(rows)} ticks in {sim_s:.1f} s, {len(frames)} frames")
    print("largest |commanded - simulated| per joint [rad]:", {j: round(v, 3) for j, v in lag.items()})
    print(f"final base: sim x {last['sim_x']:+.3f} y {last['sim_y']:+.3f} yaw {last['sim_yaw_deg']:+.1f} deg | "
          f"expected x {last['exp_x']:+.3f} y {last['exp_y']:+.3f} yaw {last['exp_yaw_deg']:+.1f} deg")
    print(out)


if __name__ == "__main__":
    main()
