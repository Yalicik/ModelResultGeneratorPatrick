"""Watch a trained model (or the expert) in a live MuJoCo viewer window.

    scripts/py.sh -m cmrl.play RUN [--episodes 5] [--seed 2026] [--ckpt best] [--dr] [--speed 1.0] [--zed]
    scripts/py.sh -m cmrl.play --expert

Camera phase: RUN may also be "modular" (the state policy on camera estimates) or a camera student
(runs/cam_*, cmrl.student); these run in the camera environment (visible start layouts, simulated ZED 2,
cmrl.camenv). --zed shows the simulated ZED 2 measurement in the viewer (depth with the detector mask in red, the
bottle estimate as a green cross, the true bottle as a white ring); with a state-study RUN, --zed runs that
(privileged) policy in the camera environment so the camera view can be shown.

Generalisation phase (configs/gen.yaml): --gen plays test layouts of a scene family with random tables, obstacles,
walls and starts; RUN is a gen student or teacher run (e.g. gen_gmap_gated_s1, gen_teacher_s1), "expert" /
"expert_full", "old:RUN" or "RUN+stop" (as cmrl.gen_evaluate):

    scripts/py.sh -m cmrl.play gen_gmap_gated_s1 --gen [--family train|ho_desk|ho_oval|ho_h040|ho_h057|ho_shapes|
                                                          ho_dense|ho_narrow|ho_far] [--episodes 5] [--first 0] [--zed]

The viewer then also draws the driven path (blue camera-first, orange bumper-first, grey turning) and the route
carrot the policy follows (green ball); --zed shows the measured ZED depth with the bottle mask and, for students,
their egocentric obstacle map (black low, red tall, light seen free, grey unknown, robot blue, carrot green).

RUN is a folder in runs/ (e.g. main_two_gated_s1, main_mono_s1) or a path. The episodes are simulated on the GPU
with exactly the evaluation environment (same layouts as `cmrl.evaluate --episodes N --seed S`), then played back in
real time in the viewer, one after the other. The overlay shows the zone, gate values, gripper state and outcome.

Keys in the viewer:  Space = pause / resume,  N or Right = next episode,  B or Left = previous,  R = restart episode,
+ / - = faster / slower,  F = camera follow on / off (turn off to move the camera freely).  Mouse: left-drag rotate, right-drag move, scroll zoom (MuJoCo defaults).

--device auto (default) simulates on the CPU while a training run uses the GPU (or the GPU is short of memory), else on
the GPU; --device cpu / cuda force one (cmrl.devsel). The CPU takes about 1 min per episode before the window opens.
"""
from __future__ import annotations

import sys

if __name__ == "__main__":              # choose the simulation device before torch / Warp start (cmrl.devsel)
    from .devsel import select_device
    _DEVICE = select_device(sys.argv)
else:
    _DEVICE = None

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch
import yaml

from .env import to_base
from .evaluate import load_agent, make_env
from .expert import Expert
from .policy import REACH_IDX
from .scene import ROOT, load_task, scene_xml
from .train import fixed_layouts

FRAMES_PER_STEP = 4          # interpolated frames per 0.1 s control step (40 fps playback)


def is_camera_policy(name: str) -> bool:
    if name == "modular":
        return True
    cfgp = (Path(name) if Path(name).is_dir() else ROOT / "runs" / name) / "config.yaml"
    return cfgp.exists() and "teacher_ckpt" in yaml.safe_load(cfgp.read_text())


@torch.no_grad()
def rollout_cam(a):
    """Camera environment rollout (cmrl.camenv); returns the rollout() tuple plus ZED panels per step."""
    from .cam_evaluate import TeacherPolicy, cam_rollout, is_td3_run, make_cam_env, make_policy, policy_camfwd
    from .cam_video import CamRecorder, depth_panel
    cf = policy_camfwd(a.run)
    env = make_cam_env(a.episodes, a.seed, "nominal", a.dr, camfwd=cf, device=a.dev)
    lay = env.visible_layouts(a.seed, a.episodes, obst_count=a.obstacles) if cf else env.visible_layouts(a.seed, a.episodes)
    a.cf = cf
    if a.run == "expert_fwd" or is_camera_policy(a.run) or (cf and is_td3_run(a.run)):
        pol = make_policy(a.run, a.ckpt, env.dev)
        name = a.run
    else:
        run = Path(a.run) if Path(a.run).is_dir() else ROOT / "runs" / a.run
        agent, _ = load_agent(run, a.ckpt, env.dev)
        pol, name = TeacherPolicy(agent), run.name + " (privileged)"
    rec = CamRecorder(a.episodes, pol.gate)
    m = cam_rollout(pol, env, lay, cam_recorder=rec)
    rows, n = rec.rows, a.episodes
    R, t = env.zed.R.cpu().numpy(), env.zed.t.cpu().numpy()
    K = {"fx": env.zed.K.f, "fy": env.zed.K.f, "cx": env.zed.K.cx, "cy": env.zed.K.cy}
    Q = np.array([r["qpos"] for r in rows])
    G = np.array([r["goal"] for r in rows])
    INFO, ZED = [], []
    end = [None] * n
    for k, r in enumerate(rows):
        row = []
        for i in range(n):
            di = float(r["d_hat"][i])
            zone = "NEAR (arm only)" if di <= 0.006 else ("FAR (base only)" if di >= 0.35 else "GRAY (base + arm)")
            if end[i] is None and not r["alive"][i]:
                end[i] = k
            row.append(dict(t=k * env.dt, zone=zone, d=di, mb=float(r["mb"][i]), ma=float(r["ma"][i]),
                            held=int(r["held_hat"][i]), v=float(r["a"][i, 0]), w=float(r["a"][i, 1]),
                            d_true=float(r["d_true"][i])))
        INFO.append(row)
        ZED.append([depth_panel(r["depth"][i], r["mask"][i], r["est_b"][i], r["true_b"][i], R, t, K) for i in range(n)]
                   if a.zed else None)
    T = len(rows) - 1
    end = [e if e is not None else T for e in end]
    outcome = ["SUCCESS" if s_ else ("FAILED: obstacle collision" if m["per_episode_obstacle"][i] else
                                     ("FAILED: table collision" if m["per_episode_table_collision"][i] else "FAILED / TIMEOUT"))
               for i, s_ in enumerate(m["per_episode_success"])]
    a.mocap = [(rows[0]["mocap"][i], rows[0]["mocap_q"][i]) for i in range(n)]
    return name, Q, G, INFO, end, outcome, env.dt, ZED


@torch.no_grad()
def rollout(a):
    """Simulate a.episodes episodes in parallel; return qpos [T, n, nq], goals [T, n, 3], per-step info, outcome."""
    dr = yaml.safe_load((ROOT / "configs" / "dr.yaml").read_text())["dr"] if a.dr else None
    env = make_env(a.episodes, a.seed, None, a.dev, dr=dr)
    obs, goal = env.reset(layout=fixed_layouts(env, a.seed))
    if a.expert:
        ex, name, gate = Expert(env), "expert", None
    else:
        run = Path(a.run) if Path(a.run).is_dir() else ROOT / "runs" / a.run
        agent, cfg = load_agent(run, a.ckpt, env.dev)
        name, gate = run.name, agent.actor.gate
    n = a.episodes
    Q, G, INFO = [env.d.qpos[:n].cpu().numpy().copy()], [env.goal[:n].cpu().numpy().copy()], []
    end = [None] * n
    outcome = [""] * n
    for t in range(env.max_steps):
        act = ex.act() if a.expert else agent.act(obs, to_base(goal, env.base_pose()), explore=False)
        d = obs[:, REACH_IDX]
        if gate is not None:
            mb, ma = (x.squeeze(-1) for x in gate(d))
        else:
            mb = ma = torch.full_like(d, float("nan"))
        out = env.step(act)
        Q.append(env.d.qpos[:n].cpu().numpy().copy())
        G.append(env.goal[:n].cpu().numpy().copy())
        rows = []
        for i in range(n):
            di = float(d[i])
            zone = "NEAR (arm only)" if di <= 0.006 else ("FAR (base only)" if di >= 0.35 else "GRAY (base + arm)")
            if end[i] is None:
                if out.info["success"][i]:
                    end[i], outcome[i] = t + 1, "SUCCESS"
                elif out.terminated[i]:
                    end[i], outcome[i] = t + 1, "FAILED"
            rows.append(dict(t=(t + 1) * env.dt, zone=zone, d=di, mb=float(mb[i]), ma=float(ma[i]),
                             held=int(out.info["held"][i]), v=float(act[i, 0]), w=float(act[i, 1])))
        INFO.append(rows)
        obs, goal = out.obs, out.goal
        if all(e is not None for e in end):
            break
    T = len(INFO)
    end = [e if e is not None else T for e in end]
    outcome = [o or "TIMEOUT" for o in outcome]
    return name, np.array(Q), np.array(G), INFO, end, outcome, env.dt


@torch.no_grad()
def prepare_gen(a):
    """Build the evaluation policy and layouts for live viewing or replay."""
    from .gen import load_gen
    from .gen_evaluate import make_policy_env
    G = load_gen()
    idx = list(range(a.first, a.first + a.episodes))
    rseed = getattr(a, "layout_seed", None)
    scene = getattr(a, "scene", None)
    if scene:                                       # a Scene Lab scene file, a.episodes times (other sensor noise)
        import sys as _sys
        from .scene import ROOT, load_task
        from .scene_lab import load_scene_file, scene_doc
        _sys.path.insert(0, str(ROOT / "deploy"))
        from teacher_scene import scene_layout
        sc = scene_doc(load_scene_file(scene)[0])
        one = scene_layout(sc, G["obstacles"]["slots"], load_task()["object"]["height"], a.dev)
        lay = tuple(t.repeat(a.episodes, *([1] * (t.dim() - 1))) for t in one)
        pol, env, lay = make_policy_env(a.run, a.family, ckpt=a.ckpt, G=G, layouts=lay, device=a.dev,
                                        cam=getattr(a, "cam", "nominal"))
    elif rseed is None:                             # fixed test layouts of the family
        pol, env, lay = make_policy_env(a.run, a.family, ckpt=a.ckpt, G=G, pick=idx, device=a.dev,
                                        cam=getattr(a, "cam", "nominal"))
    else:                                           # fresh random layouts, drawn as in training (cmrl.play_random)
        from .gen_evaluate import free
        from .genenv import GenEnv
        print(f"drawing {a.episodes} new random '{a.family}' layouts (seed {rseed}) ...", flush=True)
        sampler = GenEnv(a.n_render, gen=G, family=a.family, seed=0, auto_reset=False, device=a.dev)
        lay = sampler.visible_layouts(rseed, a.episodes, a.family)
        free(sampler)
        sampler = None
        pol, env, lay = make_policy_env(a.run, a.family, ckpt=a.ckpt, G=G, layouts=lay, device=a.dev,
                                        cam=getattr(a, "cam", "nominal"))

    a.gen_lay, a.gen_G = lay, G
    name = (f"{a.run}  [scene {Path(scene).parent.name if Path(scene).name == 'scene.json' else Path(scene).stem}]"
            if scene else f"{a.run}  [{a.family}, test layouts {idx[0]}-{idx[-1]}]" if rseed is None else
            f"{a.run}  [{a.family}, random layouts, seed {rseed}]")
    return name, pol, env, lay


def gen_panel(depth, mask, crop, route):
    """Compose the ZED inset for live viewing and recorded playback."""
    from .gen_video import depth_panel, map_panel
    image = depth_panel(depth, mask, scale=2)
    if crop is not None:
        panel = map_panel(crop, route, px=4)
        padding = image.shape[1] - panel.shape[1]
        image = np.vstack((image, np.pad(panel, ((0, 0), (0, padding), (0, 0)))))
    return np.ascontiguousarray(image)


def gen_outcomes(m):
    pe = m["per_episode"]
    return [("SUCCESS" if pe["success"][i] else "FAILED: wall contact" if pe["wall"][i] else
                "FAILED: obstacle contact" if pe["obstacle"][i] else "FAILED: table collision" if pe["table"][i] else
                "FAILED: bottle fell" if pe["fell"][i] else
                "TIMEOUT" + (" (reached near zone)" if pe["reached_near"][i] else "")) for i in range(m["n"])]


@torch.no_grad()
def rollout_gen(a):
    from .gen_evaluate import gen_rollout
    from .gen_video import GenRecorder
    name, pol, env, lay = prepare_gen(a)

    class Progress(GenRecorder):                    # a progress line every 10 s of simulated time
        def __call__(self, env_, act, d_gate, alive):
            super().__call__(env_, act, d_gate, alive)
            k = len(self.rows)
            if k % 100 == 0:
                print(f"  {k * env_.dt:.0f} s simulated, {int(alive.sum())}/{alive.numel()} episodes still running ...",
                      flush=True)

    rec = Progress(pol.gate)
    m = gen_rollout(pol, env, lay, recorder=rec)
    rows, n, dt = rec.rows, a.episodes, env.dt
    env = None
    Q = np.array([r["qpos"] for r in rows])
    GO = np.array([r["goal"] for r in rows])
    INFO, ZED = [], []
    end = [None] * n
    for k, r in enumerate(rows):
        row = []
        for i in range(n):
            di = float(r["d_gate"][i])
            zone = "NEAR (arm only)" if di <= 0.006 else ("FAR (base only)" if di >= 0.35 else "GRAY (base + arm)")
            if end[i] is None and not r["alive"][i]:
                end[i] = k
            b, cr = r["base"][i], r["route"][i]
            c_, s_ = np.cos(b[2]), np.sin(b[2])
            row.append(dict(t=k * dt, zone=zone, d=di, mb=float(r["mb"][i]), ma=float(r["ma"][i]),
                            held=int(r["held"][i]), v=float(r["a"][i, 0]), w=float(r["a"][i, 1]),
                            d_true=float(r["d_true"][i]), base=b[:2].copy(),
                            carrot=np.array([b[0] + c_ * cr[0] - s_ * cr[1], b[1] + s_ * cr[0] + c_ * cr[1]])))
        INFO.append(row)
        if a.zed:
            ZED.append([gen_panel(r["depth"][i], r["mask"][i],
                                  r["map"][i] if r["map"] is not None else None, r["route"][i])
                        for i in range(n)])
    T = len(rows) - 1
    end = [e if e is not None else T for e in end]
    outcome = gen_outcomes(m)
    return name, Q, GO, INFO, end, outcome, dt, (ZED if a.zed else None)


def interp_qpos(m, q0, q1, s):
    """Linear interpolation of qpos with normalised-lerp for free-joint / ball-joint quaternions."""
    q = (1 - s) * q0 + s * q1
    for j in range(m.njnt):
        adr = m.jnt_qposadr[j]
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            sl = slice(adr + 3, adr + 7)
        elif m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
            sl = slice(adr, adr + 4)
        else:
            continue
        a, b = q0[sl], q1[sl]
        if np.dot(a, b) < 0:
            b = -b
        qq = (1 - s) * a + s * b
        q[sl] = qq / np.linalg.norm(qq)
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026, help="layout seed (2026 = test split)")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--dr", action="store_true", help="evaluate under configs/dr.yaml domain randomisation")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--zed", action="store_true", help="show the simulated ZED 2 depth / mask view (camera env)")
    ap.add_argument("--obstacles", type=int, default=None,
                    help="camera-forward runs: number of obstacles (default: the training mix of 0-4)")
    ap.add_argument("--gen", action="store_true", help="generalisation phase (configs/gen.yaml): random scenes")
    ap.add_argument("--family", default="train", help="--gen: scene family (train or a held-out family)")
    ap.add_argument("--first", type=int, default=0, help="--gen: first test layout index (0-511)")
    ap.add_argument("--scene", default=None, help="--gen: a Scene Lab scene file (scenes/lab/<name>/scene.json or a "
                                                  "realtest YAML) instead of test layouts; --episodes repeats it")
    ap.add_argument("--cam", default="nominal", choices=["nominal", "dr"], help="--gen: camera model (default nominal)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="simulation device: auto = CPU while a training run uses the GPU (cmrl.devsel)")
    a = ap.parse_args()
    a.cf, a.mocap = None, None
    if not a.expert and not a.run:
        ap.error("give a RUN (e.g. main_two_gated_s1) or --expert")
    if a.gen and (a.expert or not a.run):
        ap.error("--gen: give RUN (a gen run, expert or expert_full)")
    if a.scene and not a.gen:
        ap.error("--scene needs --gen")
    a.dev = "cpu" if _DEVICE == "cpu" else "cuda:0"
    if a.dev == "cpu":
        from .devsel import force_warp_on_cpu
        force_warp_on_cpu()

    print(f"simulating {a.episodes} episodes on the {'CPU (about 1 min per episode)' if a.dev == 'cpu' else 'GPU'} "
          "...", flush=True)
    from .cam_evaluate import policy_camfwd
    camera = not a.gen and not a.expert and (a.zed or is_camera_policy(a.run) or policy_camfwd(a.run) is not None)
    try:
        if a.gen:
            name, Q, G, INFO, end, outcome, dt, ZED = rollout_gen(a)
        elif camera:
            name, Q, G, INFO, end, outcome, dt, ZED = rollout_cam(a)
        else:
            name, Q, G, INFO, end, outcome, dt = rollout(a)
            ZED = None
    except RuntimeError as e:
        if "out of memory" not in str(e):
            raise
        raise SystemExit("\nThe GPU ran out of memory (is a training run using it? check with nvidia-smi).\n"
                         "Run the viewer on the CPU instead:  add  --device cpu") from None
    show(a, camera, name, Q, G, INFO, end, outcome, dt, ZED)


def show(a, camera, name, Q, G, INFO, end, outcome, dt, ZED):
    """Print the outcomes and play the simulated episodes back in the MuJoCo viewer."""
    for i in range(a.episodes):
        print(f"  episode {i}: {outcome[i]} after {end[i] * dt:.1f} s")
    print(f"{sum(o == 'SUCCESS' for o in outcome)}/{a.episodes} succeeded. Opening the viewer "
          "(Space pause, N/B next/previous, R restart, +/- speed, F camera follow).", flush=True)

    gen_app = None
    if a.gen:
        from .gen_render import LayoutApplier, gen_model
        m = gen_model(a.gen_G)
        gen_app = LayoutApplier(a.gen_G, m)
    elif camera:
        from .cam_video import viewer_model
        m = viewer_model(a.cf)
    else:
        m = mujoco.MjModel.from_xml_string(scene_xml(load_task(), visual=True))
    data = mujoco.MjData(m)
    base_adr = m.jnt_qposadr[m.joint("base_free").id]
    st = dict(ep=0, k=0.0, paused=False, speed=a.speed, follow=True)

    def key(code):
        if code == 32:
            st["paused"] = not st["paused"]
        elif code in (78, 262):                       # N, Right
            st["ep"], st["k"] = (st["ep"] + 1) % a.episodes, 0.0
        elif code in (66, 263):                       # B, Left
            st["ep"], st["k"] = (st["ep"] - 1) % a.episodes, 0.0
        elif code == 82:                              # R
            st["k"] = 0.0
        elif code == 70:                              # F: camera follows the robot on / off
            st["follow"] = not st["follow"]
        elif code in (61, 334):                       # + (=), keypad +
            st["speed"] = min(8.0, st["speed"] * 2)
        elif code in (45, 333):                       # -, keypad -
            st["speed"] = max(0.125, st["speed"] / 2)

    with mujoco.viewer.launch_passive(m, data, key_callback=key) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.8, -28.0, 135.0
        v.cam.lookat[:] = [0.0, 0.0, 0.45]
        if gen_app is not None:                              # larger scenes: start further out, from above
            v.cam.distance, v.cam.elevation = 5.0, -55.0
        last = time.time()
        hold = 0.0
        shown_ep = None
        while v.is_running():
            now = time.time()
            wall, last = now - last, now
            i = st["ep"]
            if gen_app is not None and shown_ep != i:       # per-episode scene geometry (generalisation phase)
                with v.lock():
                    gen_app.apply(data, a.gen_lay, i, forward=False)
                shown_ep = i
            T = end[i]                                 # control steps of this episode
            if not st["paused"]:
                if st["k"] >= T:                       # finished: hold the last frame 2 s, then next episode
                    hold += wall
                    if hold > 2.0:
                        hold, st["ep"], st["k"] = 0.0, (i + 1) % a.episodes, 0.0
                        continue
                else:
                    st["k"] = min(float(T), st["k"] + wall * st["speed"] / dt)
            k = st["k"]
            k0 = min(int(k), T)
            k1 = min(k0 + 1, T)
            data.qpos[:] = interp_qpos(m, Q[k0, i], Q[k1, i], k - k0)
            if a.mocap is not None:                    # obstacles (camera-forward scene), fixed per episode
                data.mocap_pos[:], data.mocap_quat[:] = a.mocap[i]
            data.mocap_pos[0] = G[k0, i]
            mujoco.mj_forward(m, data)
            r = INFO[max(0, min(k0, T) - 1)][i]
            gates = "" if np.isnan(r["mb"]) else f"base gate {r['mb']:.2f}   arm gate {r['ma']:.2f}\n"
            status = outcome[i] if k0 >= T else ("PAUSED" if st["paused"] else "running")
            dtrue = f" (true {r['d_true'] * 100:.1f} cm)" if "d_true" in r else ""
            left = (f"{name}\nepisode {i + 1}/{a.episodes}   t = {r['t']:.1f} s   speed x{st['speed']:g}\n"
                    f"zone: {r['zone']}   d = {r['d'] * 100:.1f} cm{dtrue}\n{gates}"
                    f"base cmd v {r['v']:+.2f}  w {r['w']:+.2f}"
                    + ("  (camera-first)" if r['v'] < -0.02 else ("  (bumper-first)" if r['v'] > 0.02 else "")) + f"\nbottle held: {'yes' if r['held'] else 'no'}\n{status}")
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, None))
            if ZED is not None and ZED[0] is not None and hasattr(v, "set_images"):
                img = ZED[max(0, min(k0, len(ZED) - 1))][i]
                vp = v.viewport
                if vp is not None and vp.width > img.shape[1] + 20:
                    rect = mujoco.MjrRect(vp.width - img.shape[1] - 10, 10, img.shape[1], img.shape[0])
                    v.set_images((rect, np.ascontiguousarray(img)))
            if gen_app is not None:                          # driven path and route carrot
                scn = v.user_scn
                scn.ngeom = 0
                for kk in range(0, min(k0, T), 2):
                    rr = INFO[kk][i]
                    col = (0.16, 0.47, 0.84, 1) if rr["v"] < -0.02 else \
                        ((0.92, 0.41, 0.2, 1) if rr["v"] > 0.02 else (0.55, 0.55, 0.55, 1))
                    if scn.ngeom < scn.maxgeom:
                        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.025, 0, 0]),
                                            np.array([*rr["base"], 0.03]), np.eye(3).flatten(), np.array(col, np.float32))
                        scn.ngeom += 1
                if k0 < T and scn.ngeom < scn.maxgeom:
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.05, 0, 0]),
                                        np.array([*r["carrot"], 0.06]), np.eye(3).flatten(),
                                        np.array((0.1, 0.75, 0.25, 1), np.float32))
                    scn.ngeom += 1
            # follow the robot loosely so it stays in view
            if st["follow"]:
                if gen_app is not None:                      # between the robot and the table
                    v.cam.lookat[:2] = 0.5 * (data.qpos[base_adr:base_adr + 2] + a.gen_lay[2][i, 1:3].cpu().numpy())
                else:
                    v.cam.lookat[:2] = 0.5 * data.qpos[base_adr:base_adr + 2]
            v.sync()
            time.sleep(max(0.0, 1.0 / (FRAMES_PER_STEP / dt * 1.0) - (time.time() - now)))


if __name__ == "__main__":
    main()
