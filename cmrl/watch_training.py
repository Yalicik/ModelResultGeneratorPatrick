"""Watch a model while it trains: a live MuJoCo viewer that follows a run's newest checkpoint.

    scripts/py.sh -m cmrl.watch_training RUN [--episodes 3] [--follow newest|last|best] [--zed] [--speed 1.0]
                                             [--family train|ho_dense|...] [--first 0] [--seed 2026] [--poll 10]
    scripts/py.sh -m cmrl.watch_training RUN --no-viewer         (terminal only: outcomes per checkpoint)

How it works. Training (cmrl.train for teachers, cmrl.student for camera students) simulates thousands of robots in
parallel on the GPU; drawing those would slow it down, so this viewer runs as a SEPARATE process next to it. Training
writes runs/RUN/last.pt every 1000 iterations and runs/RUN/best.pt whenever its validation score improves. The viewer
copies the newest of these files, simulates a few test episodes with it (exactly the evaluation environment and test
layouts, as cmrl.play), and plays them back in real time. When training writes a newer
checkpoint, the viewer loads it at the end of the current pass (or at once with U) and re-simulates, so you see the
behaviour change as training goes on. The overlay shows which checkpoint is playing, when it was saved, and the
latest training and validation lines from runs/RUN/train.log.

Works for every run kind cmrl.play shows: generalisation-phase teachers and students (auto-detected; --family,
--first and --zed as cmrl.play --gen), camera-phase students (--zed, --obstacles) and state-study runs (--dr). It
also works on a finished run (it then shows its final checkpoint).

Device (cmrl.devsel): with --device auto (default) the episodes are simulated on the CPU while a training run is
running. A training run takes about 7 GB of this 8 GB GPU, so a viewer on the GPU would fail with "out of memory" or
could take memory the training needs. On the CPU loading a checkpoint takes about 1 min per episode (3 episodes:
about 3 min, checkpoints come every ~25 min); with a free GPU (--device cuda) it takes 20-40 s. Playback pauses
meanwhile (the window stays open and shows a message).

Keys:  Space pause / resume,  N or Right next episode,  B or Left previous,  R restart episode,  + / - speed,
       F camera follow on / off,  U load the newer checkpoint now,  L new test layouts with the same checkpoint.
       Mouse: left-drag rotate, right-drag move, scroll zoom.
"""
from __future__ import annotations

import sys

if __name__ == "__main__":              # choose the simulation device before torch / Warp start (cmrl.devsel)
    from .devsel import select_device
    _DEVICE = select_device(sys.argv)
else:
    _DEVICE = None

import argparse
import gc
import json
import shutil
import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from .play import FRAMES_PER_STEP, interp_qpos, is_camera_policy, rollout, rollout_cam, rollout_gen
from .scene import ROOT, load_task, scene_xml

FOLLOW = {"last": ("last",), "best": ("best",), "newest": ("last", "best", "bc")}
N_LAYOUTS = 512                                   # test layouts per generalisation family


def run_dir(run: str) -> Path:
    p = Path(run)
    return p if p.is_dir() else ROOT / "runs" / run


def is_gen_run(rd: Path) -> bool:
    """Generalisation-phase run: a gen student (kind.json) or a teacher trained with the gen config."""
    k = rd / "kind.json"
    if k.exists() and json.loads(k.read_text()).get("kind") == "gen_student":
        return True
    c = rd / "config.yaml"
    return c.exists() and bool((yaml.safe_load(c.read_text()) or {}).get("gen"))


def ckpt_id(p: Path):
    s = p.stat()
    return (p.name, s.st_mtime_ns, s.st_size)


def newest_ckpt(rd: Path, follow: str):
    """Newest existing checkpoint file among those followed, or None."""
    c = [rd / f"{n}.pt" for n in FOLLOW[follow]]
    c = [p for p in c if p.exists()]
    return max(c, key=lambda p: p.stat().st_mtime_ns) if c else None


def train_status(rd: Path):
    """(latest progress line, latest validation line, finished?) from runs/RUN/train.log."""
    log = rd / "train.log"
    if not log.exists():
        return "", "", False
    with open(log, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 65536))
        lines = f.read().decode("utf-8", "replace").splitlines()
    prog = ev = ""
    done = False
    for ln in lines:
        if " EVAL " in ln:
            ev = ln.strip()
        elif " it " in ln:
            prog = ln.strip()
        if "] done" in ln:
            done = True
    return prog, ev, done


def snapshot(p: Path, tmp: Path, k: int) -> Path:
    """Copy checkpoint p once it has stopped changing (torch.save is not atomic) and return the copy."""
    for _ in range(30):
        s1 = p.stat()
        time.sleep(1.0)
        s2 = p.stat()
        if (s1.st_mtime_ns, s1.st_size) == (s2.st_mtime_ns, s2.st_size) and time.time() - s2.st_mtime > 2.0:
            break
    dst = tmp / f"ckpt_{k}.pt"
    shutil.copy2(p, dst)
    return dst


def simulate(a, kind: str, snap: Path):
    """Simulate a.episodes test episodes with the checkpoint copy `snap`; returns a playback batch."""
    # the loaders open run_dir / f"{ckpt}.pt"; an absolute ckpt path makes that the snapshot (pathlib join)
    a.ckpt = str(snap.with_suffix(""))
    b = {}
    if kind == "gen":
        name, Q, G, INFO, end, outcome, dt, ZED = rollout_gen(a)
        b.update(lay=a.gen_lay, gen_cfg=a.gen_G)
    elif kind == "camera":
        name, Q, G, INFO, end, outcome, dt, ZED = rollout_cam(a)
        b.update(mocap=a.mocap, cf=a.cf)
    else:
        name, Q, G, INFO, end, outcome, dt = rollout(a)
        ZED = None
    gc.collect()
    torch.cuda.empty_cache()
    b.update(name=name, Q=Q, G=G, INFO=INFO, end=end, outcome=outcome, dt=dt, ZED=ZED, n=len(outcome))
    return b


def layout_label(a, kind):
    if kind == "gen":
        return f"{a.family} test layouts {a.first}-{a.first + a.episodes - 1}"
    return f"seed {a.seed}, {a.episodes} layouts"


def next_layouts(a, kind):
    if kind == "gen":
        a.first = a.first + a.episodes if a.first + 2 * a.episodes <= N_LAYOUTS else 0
    else:
        a.seed += 1


class Player:
    """Real-time playback of one batch of simulated episodes in a (passive) MuJoCo viewer."""

    def __init__(self, m, data, gen_app, speed):
        self.m, self.data, self.gen_app = m, data, gen_app
        self.base_adr = m.jnt_qposadr[m.joint("base_free").id]
        self.st = dict(ep=0, k=0.0, paused=False, speed=speed, follow=True)
        self.b = None
        self.req = None                 # "update" (U) or "layouts" (L), handled by the main loop
        self.passes = 0                 # completed passes over all episodes of the current batch

    def set_batch(self, b):
        self.b = b
        self.st["ep"], self.st["k"] = 0, 0.0
        self.hold, self.shown_ep, self.passes = 0.0, None, 0

    def key(self, code):
        st, n = self.st, self.b["n"]
        if code == 32:
            st["paused"] = not st["paused"]
        elif code in (78, 262):                       # N, Right
            st["ep"], st["k"] = (st["ep"] + 1) % n, 0.0
        elif code in (66, 263):                       # B, Left
            st["ep"], st["k"] = (st["ep"] - 1) % n, 0.0
        elif code == 82:                              # R
            st["k"] = 0.0
        elif code == 70:                              # F
            st["follow"] = not st["follow"]
        elif code in (61, 334):                       # + (=), keypad +
            st["speed"] = min(8.0, st["speed"] * 2)
        elif code in (45, 333):                       # -, keypad -
            st["speed"] = max(0.125, st["speed"] / 2)
        elif code == 85:                              # U: newer checkpoint now
            self.req = "update"
        elif code == 76:                              # L: new layouts
            self.req = "layouts"

    def advance(self, wall):
        """Move the playback clock by `wall` seconds of real time."""
        st, b = self.st, self.b
        if st["paused"]:
            return
        i, T = st["ep"], b["end"][st["ep"]]
        if st["k"] >= T:                              # finished: hold the last frame 2 s, then next episode
            self.hold += wall
            if self.hold > 2.0:
                self.hold, st["ep"], st["k"] = 0.0, (i + 1) % b["n"], 0.0
                if i + 1 == b["n"]:
                    self.passes += 1
        else:
            st["k"] = min(float(T), st["k"] + wall * st["speed"] / b["dt"])

    def draw(self, v, header):
        st, b, m, data = self.st, self.b, self.m, self.data
        i = st["ep"]
        if self.gen_app is not None and self.shown_ep != i:     # per-episode scene geometry (generalisation)
            with v.lock():
                self.gen_app.apply(data, b["lay"], i, forward=False)
            self.shown_ep = i
        T = b["end"][i]
        k = st["k"]
        k0 = min(int(k), T)
        k1 = min(k0 + 1, T)
        Q, INFO = b["Q"], b["INFO"]
        data.qpos[:] = interp_qpos(m, Q[k0, i], Q[k1, i], k - k0)
        if b.get("mocap") is not None:                          # camera-forward obstacles, fixed per episode
            data.mocap_pos[:], data.mocap_quat[:] = b["mocap"][i]
        data.mocap_pos[0] = b["G"][k0, i]
        mujoco.mj_forward(m, data)
        r = INFO[max(0, min(k0, T) - 1)][i]
        gates = "" if np.isnan(r["mb"]) else f"base gate {r['mb']:.2f}   arm gate {r['ma']:.2f}\n"
        status = b["outcome"][i] if k0 >= T else ("PAUSED" if st["paused"] else "running")
        dtrue = f" (true {r['d_true'] * 100:.1f} cm)" if "d_true" in r else ""
        drive = "  (camera-first)" if r["v"] < -0.02 else ("  (bumper-first)" if r["v"] > 0.02 else "")
        left = (f"episode {i + 1}/{b['n']}   t = {r['t']:.1f} s   speed x{st['speed']:g}\n"
                f"zone: {r['zone']}   d = {r['d'] * 100:.1f} cm{dtrue}\n{gates}"
                f"base cmd v {r['v']:+.2f}  w {r['w']:+.2f}{drive}\n"
                f"bottle held: {'yes' if r['held'] else 'no'}\n{status}")
        v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, None),
                     (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, header, None)])
        ZED = b["ZED"]
        if ZED is not None and len(ZED) and ZED[0] is not None and hasattr(v, "set_images"):
            img = ZED[max(0, min(k0, len(ZED) - 1))][i]
            vp = v.viewport
            if vp is not None and vp.width > img.shape[1] + 20:
                rect = mujoco.MjrRect(vp.width - img.shape[1] - 10, 10, img.shape[1], img.shape[0])
                v.set_images((rect, np.ascontiguousarray(img)))
        if self.gen_app is not None:                            # driven path and route carrot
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
        if st["follow"]:                                        # keep the robot (and the table) in view
            ba = self.base_adr
            if self.gen_app is not None:
                v.cam.lookat[:2] = 0.5 * (data.qpos[ba:ba + 2] + b["lay"][2][i, 1:3].cpu().numpy())
            else:
                v.cam.lookat[:2] = 0.5 * data.qpos[ba:ba + 2]


class Watcher:
    """Checkpoint following: which file is playing, whether a newer one exists, loading it."""

    def __init__(self, a):
        self.a = a
        self.rd = run_dir(a.run)
        self.kind = None                # set once the run has its first checkpoint (its files are written by then)
        self.tmp = Path(tempfile.mkdtemp(prefix="cmrl_watch_"))
        self.count = 0                  # checkpoints loaded so far
        self.cur = None                 # (id, saved mtime) of the checkpoint playing
        self.snap = None
        self.history = []

    def wait_first(self):
        """Wait (the run may not have started yet) for the run's first checkpoint, then detect the run kind."""
        shown = False
        while not self.rd.is_dir() or (p := newest_ckpt(self.rd, self.a.follow)) is None:
            if not shown:
                print(f"waiting for {self.rd} and its first checkpoint (Ctrl-C to stop) ...", flush=True)
                shown = True
            time.sleep(self.a.poll)
        if self.kind is None:
            a = self.a
            if a.gen or is_gen_run(self.rd):
                self.kind = "gen"
            else:
                from .cam_evaluate import policy_camfwd
                camera = a.zed or is_camera_policy(a.run) or policy_camfwd(a.run) is not None
                self.kind = "camera" if camera else "state"
        return p

    def newer(self):
        """Path of a checkpoint newer than the one playing, else None."""
        p = newest_ckpt(self.rd, self.a.follow)
        if p is None or self.cur is None:
            return p
        try:
            return p if ckpt_id(p) != self.cur[0] else None
        except FileNotFoundError:       # replaced while we looked
            return None

    def load(self, p: Path):
        """Snapshot checkpoint p and simulate it; returns the batch (raises on a broken file)."""
        self.count += 1
        cid = ckpt_id(p)
        snap = snapshot(p, self.tmp, self.count)
        b = self.simulate(snap)
        if self.snap is not None and self.snap != snap:
            self.snap.unlink(missing_ok=True)
        self.snap, self.cur = snap, (cid, cid[1] / 1e9)
        prog, ev, _ = train_status(self.rd)
        ok = sum(o == "SUCCESS" for o in b["outcome"])
        rec = dict(ckpt=p.name, saved=time.strftime("%H:%M:%S", time.localtime(self.cur[1])), success=ok,
                   n=b["n"], validation=ev)
        self.history.append(rec)
        print(f"[{time.strftime('%H:%M:%S')}] checkpoint #{self.count}: {p.name} saved {rec['saved']}  ->  "
              f"{ok}/{b['n']} succeeded on {layout_label(self.a, self.kind)}", flush=True)
        for i, o in enumerate(b["outcome"]):
            print(f"      episode {i + 1}: {o} after {b['end'][i] * b['dt']:.1f} s", flush=True)
        if ev:
            print(f"      latest validation in train.log: {ev}", flush=True)
        return b

    def simulate(self, snap):
        return simulate(self.a, self.kind, snap)

    def header(self, pending: bool, note: str):
        prog, ev, done = train_status(self.rd)
        cid, saved = self.cur
        age = (time.time() - saved) / 60
        lines = [f"WATCHING {self.a.run} ({self.kind})   checkpoint #{self.count}: {cid[0]}, saved "
                 f"{time.strftime('%H:%M:%S', time.localtime(saved))} ({age:.0f} min ago)   "
                 f"{layout_label(self.a, self.kind)}"]
        if prog:
            lines.append("training:   " + prog[:150])
        if ev:
            lines.append("validation: " + ev[:150])
        if done:
            lines.append("training has finished (this is its final checkpoint)" if not pending else
                         "training has finished; its final checkpoint loads after this pass (U = now)")
        elif pending:
            lines.append("a newer checkpoint is saved: it loads after this pass (U = now)")
        else:
            lines.append("waiting for training to save a newer checkpoint ...")
        if note:
            lines.append(note)
        return "\n".join(lines)

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


def build_model(w: Watcher, b):
    if w.kind == "gen":
        from .gen_render import LayoutApplier, gen_model
        m = gen_model(b["gen_cfg"])
        return m, LayoutApplier(b["gen_cfg"], m)
    if w.kind == "camera":
        from .cam_video import viewer_model
        return viewer_model(b["cf"]), None
    return mujoco.MjModel.from_xml_string(scene_xml(load_task(), visual=True)), None


def run_terminal(w: Watcher, b, cycles: int):
    """--no-viewer: print outcomes for each new checkpoint until training finishes (or `cycles` checkpoints)."""
    while cycles <= 0 or w.count < cycles:
        _, _, done = train_status(w.rd)
        p = w.newer()
        if p is None:
            if done:
                print("training has finished and its final checkpoint was shown.", flush=True)
                return
            time.sleep(w.a.poll)
            continue
        try:
            b = w.load(p)
        except Exception as e:          # noqa: BLE001 - a checkpoint caught mid-write: retry at the next poll
            print(f"could not load {p.name} ({type(e).__name__}: {e}); retrying", flush=True)
            w.count -= 1
            time.sleep(w.a.poll)


def step_viewer(w: Watcher, pl: Player, v, st: dict):
    """One iteration of the viewer loop (separated from the window so it can be tested headless).
    Returns True when a new batch was loaded."""
    now = time.time()
    wall, st["last"] = now - st["last"], now
    if now - st["poll_t"] >= w.a.poll:
        st["pending"], st["poll_t"] = w.newer() is not None, now
    if now > st["note_until"]:
        st["note"] = ""
    reload = None
    if pl.req == "layouts":
        reload = "layouts"
    elif st["pending"] and (pl.passes > 0 or pl.req == "update"):
        reload = "update"
    elif pl.req == "update":
        st["note"], st["note_until"] = "no newer checkpoint yet", now + 4.0
    pl.req = None
    if reload is not None:
        msg = ("simulating new test layouts with the same checkpoint ..." if reload == "layouts"
               else "loading the newer checkpoint and simulating its episodes ("
               + ("about 1 min per episode on the CPU" if w.a.dev == "cpu" else "20-40 s") + ") ...")
        v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, msg, None))
        v.sync()
        loaded = False
        old_first, old_seed = w.a.first, w.a.seed
        try:
            if reload == "layouts":
                next_layouts(w.a, w.kind)
                nb = w.simulate(w.snap)
                print(f"[{time.strftime('%H:%M:%S')}] new layouts ({layout_label(w.a, w.kind)}): "
                      f"{sum(o == 'SUCCESS' for o in nb['outcome'])}/{nb['n']} succeeded", flush=True)
            else:
                p = w.newer()
                if p is None:
                    raise FileNotFoundError("the newer checkpoint disappeared")
                nb = w.load(p)
        except Exception as e:          # noqa: BLE001 - keep playing the old batch; retry at the next poll
            if reload == "layouts":
                w.a.first, w.a.seed = old_first, old_seed
            else:
                w.count -= 1
            print(f"could not load ({type(e).__name__}: {e}); keeping the current episodes", flush=True)
            st["note"], st["note_until"] = f"could not load: {type(e).__name__}; retrying", time.time() + 8.0
            st["pending"], st["poll_t"] = False, time.time()
        else:
            pl.set_batch(nb)
            st["pending"], st["poll_t"] = False, time.time()
            loaded = True
        st["last"] = time.time()
        return loaded
    pl.advance(wall)
    pl.draw(v, w.header(st["pending"], st["note"]))
    v.sync()
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run folder in runs/ (e.g. gen_teacher_s1, gen_gmap_gated_s1) or a path")
    ap.add_argument("--episodes", type=int, default=3, help="test episodes simulated per checkpoint")
    ap.add_argument("--follow", default="newest", choices=list(FOLLOW),
                    help="newest = whichever of last.pt / best.pt / bc.pt was written last (default)")
    ap.add_argument("--poll", type=float, default=10.0, help="seconds between checks for a newer checkpoint")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--zed", action="store_true", help="show the ZED depth (and the student's obstacle map)")
    ap.add_argument("--gen", action="store_true", help="force the generalisation scene (auto-detected otherwise)")
    ap.add_argument("--family", default="train", help="generalisation scene family (train or a held-out family)")
    ap.add_argument("--first", type=int, default=0, help="generalisation: first test layout index (0-511)")
    ap.add_argument("--seed", type=int, default=2026, help="state / camera runs: layout seed (2026 = test split)")
    ap.add_argument("--dr", action="store_true", help="state runs: domain randomisation (configs/dr.yaml)")
    ap.add_argument("--obstacles", type=int, default=None, help="camera-forward runs: number of obstacles")
    ap.add_argument("--no-viewer", action="store_true", help="no window: print outcomes per checkpoint")
    ap.add_argument("--cycles", type=int, default=0, help="--no-viewer: stop after this many checkpoints (0 = "
                                                         "until training finishes)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="simulation device: auto = CPU while a training run uses the GPU (cmrl.devsel)")
    a = ap.parse_args()
    a.expert, a.cf, a.mocap = False, None, None
    a.first = max(0, min(a.first, N_LAYOUTS - a.episodes))
    a.dev = "cpu" if _DEVICE == "cpu" else "cuda:0"
    if a.dev == "cpu":
        from .devsel import force_warp_on_cpu
        force_warp_on_cpu()

    w = Watcher(a)
    try:
        p = w.wait_first()
        print(f"watching {w.rd} ({w.kind} run); simulating {a.episodes} episodes per checkpoint on the "
              f"{'CPU (about 1 min per episode)' if a.dev == 'cpu' else 'GPU'} ...", flush=True)
        while True:
            try:
                b = w.load(p)
                break
            except Exception as e:      # noqa: BLE001 - caught mid-write: wait and retry
                w.count -= 1
                print(f"could not load {p.name} ({type(e).__name__}: {e}); retrying in {a.poll:g} s", flush=True)
                time.sleep(a.poll)
                p = w.wait_first()
        if a.no_viewer:
            run_terminal(w, b, a.cycles)
            return

        import mujoco.viewer
        m, gen_app = build_model(w, b)
        data = mujoco.MjData(m)
        pl = Player(m, data, gen_app, a.speed)
        pl.set_batch(b)
        print("opening the viewer (Space pause, N/B episode, U newer checkpoint now, L new layouts, F follow).",
              flush=True)
        with mujoco.viewer.launch_passive(m, data, key_callback=pl.key) as v:
            v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.8, -28.0, 135.0
            v.cam.lookat[:] = [0.0, 0.0, 0.45]
            if gen_app is not None:                     # larger scenes: start further out, from above
                v.cam.distance, v.cam.elevation = 5.0, -55.0
            st = dict(last=time.time(), poll_t=time.time(), pending=False, note="", note_until=0.0)
            frame = 1.0 / (FRAMES_PER_STEP / b["dt"])
            while v.is_running():
                t0 = time.time()
                step_viewer(w, pl, v, st)
                time.sleep(max(0.0, frame - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        w.close()
        if w.history:
            print("checkpoints shown:", flush=True)
            for r in w.history:
                print(f"  {r['ckpt']} saved {r['saved']}: {r['success']}/{r['n']} succeeded", flush=True)


if __name__ == "__main__":
    main()
