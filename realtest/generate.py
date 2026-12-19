"""Simulated results for hand-placed scenes: one bundle folder per scene, ready to take to the robot.

    scripts/py.sh -m realtest generate scenes/real/NAME.yaml [more.yaml ...] [--arm auto|virtual|real]
        [--fingers auto|present|absent] [--worlds 32] [--sig-bottle 0.007] [--sig-start 0] [--sig-yaw 0]
        [--gain-err 0.03] [--seconds 120] [--no-video] [--force]

Per scene, runs/real/NAME/:
    scene.yaml           the scene as generated (later edits of scenes/real/NAME.yaml do not change the bundle)
    bundle.json          provenance (scene, joint map, controller config, policy export) and the summary
    sim_<arm>/           deploy/pmc/pmc_replica.py: scene_plan.json (--model of the closed-loop policy),
                         commands_pmc.csv (expected run, --model of playback), report.json, replica.mp4.
                         The robot's logs land here too (pmc_*.csv, playback_*.csv).
    expected.json/.png   what the robot should do: zones, dock pose, path, timing (closed loop, measured scene)
    tolerance.png        outcome of the simulated worlds against their set-up error (how exact to place things)
    setup_sheet.md/.png  tape distances in the robot frame
    RUN_ON_ROBOT.md      the commands for deploy.py, and what to record after each run
    notes_template.yaml  copy next to a robot log as <log>.notes.yaml

--arm auto: 'real' once deploy/pmc/joint_map.yaml says verified: true, else 'virtual' (the real arm holds, the teacher
sees a simulated arm, only the base moves). --fingers auto: absent while the controller does not require the AX-18
servos 4 and 5 (PatrickMovementControllers config.REQUIRED_SERVO_IDS).

A bundle with robot logs is never overwritten: if the scene or the setup (joint map, controller config, policy,
arm mode) changed, the old bundle is renamed NAME@<date> and a new one is made.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import scene_io as S
from .scene_io import ROOT, RUNS

PMC = Path.home() / "Desktop" / "PatrickMovementControllers"
REPLICA = ROOT / "deploy" / "pmc" / "pmc_replica.py"
JMAP = ROOT / "deploy" / "pmc" / "joint_map.yaml"
EXPORT = ROOT / "exports" / "gen_teacher_s1"
NOISE = ("Module ", "Warp ", "Kernel cache", "CUDA Toolkit", "Devices:", '"cpu"', '"cuda:0"', ".cache/warp",
         "UserWarning", "f32 = ", "warnings.warn", "took ")


def sha(path) -> str | None:
    p = Path(path)
    return hashlib.sha1(p.read_bytes()).hexdigest()[:12] if p.exists() else None


def controller_info() -> dict:
    info = {"path": str(PMC), "config_sha": sha(PMC / "patrick_control" / "config.py")}
    if PMC.exists() and str(PMC) not in sys.path:
        sys.path.insert(0, str(PMC))
    try:
        from patrick_control import config
        info.update(required_servo_ids=list(config.REQUIRED_SERVO_IDS), limits=[list(x) for x in config.JOINT_LIMITS],
                    max_vel=list(config.JOINT_MAX_VEL))
    except ImportError:
        info["missing"] = True
    return info


def decide(a, ctrl: dict) -> tuple[str, str, bool, str]:
    import yaml
    jm = yaml.safe_load(JMAP.read_text())
    if a.arm == "auto":
        arm = "real" if jm.get("verified") else "virtual"
        why = ("joint map verified" if arm == "real" else
               "joint map not verified (deploy/pmc/joint_map.yaml): the real arm holds, only the base moves")
    else:
        arm, why = a.arm, "chosen with --arm"
        if arm == "real" and not jm.get("verified"):
            why += " (WARNING: joint map NOT verified: placeholder offsets / signs)"
    if a.fingers == "auto":
        req = set(ctrl.get("required_servo_ids") or [])
        absent = not {4, 5} <= req
        fwhy = ("servos 4, 5 not in the controller's REQUIRED_SERVO_IDS (gripper cable fault): fingers frozen open"
                if absent else "servos 4, 5 required by the controller")
    else:
        absent, fwhy = a.fingers == "absent", "chosen with --fingers"
    return arm, why, absent, fwhy


def provenance(sc, arm, absent, a, ctrl) -> dict:
    import yaml
    jm = yaml.safe_load(JMAP.read_text())
    spec = json.loads((EXPORT / "policy.json").read_text())
    return {"scene_hash": S.scene_hash(sc), "arm": arm, "fingers_absent": absent,
            "joint_map": {"sha": sha(JMAP), "verified": bool(jm.get("verified"))},
            "controller": {k: ctrl.get(k) for k in ("path", "config_sha", "required_servo_ids", "limits", "max_vel")},
            "export": {"path": str(EXPORT.relative_to(ROOT)), "source": spec.get("source"),
                       "checkpoint": spec.get("checkpoint"), "actor_sha": sha(EXPORT / "actor.pt")},
            "flip": bool(spec["kobuki_mount"]["flip"]),
            "replica": {"worlds": a.worlds, "sig_bottle": a.sig_bottle, "sig_start": a.sig_start, "sig_yaw": a.sig_yaw,
                        "gain_err": a.gain_err, "seconds": a.seconds, "replica_sha": sha(REPLICA),
                        **({"start_home": True} if a.start_home else {}),        # only when set: older bundles
                        **({"bottle_fixed": True} if a.bottle_fixed else {})}}   # keep comparing equal


def same_setup(old: dict, new: dict) -> bool:
    keys = ("scene_hash", "arm", "fingers_absent", "joint_map", "controller", "export", "flip", "replica")
    return all(old.get(k) == new.get(k) for k in keys)


def robot_logs(b: Path) -> list[Path]:
    return sorted(b.glob("sim_*/pmc_*.csv")) + sorted(b.glob("sim_*/playback_*.csv"))


def run_replica(scene_file: Path, out: Path, arm: str, absent: bool, a) -> int:
    cmd = [sys.executable, "-u", str(REPLICA), str(scene_file), "--arm", arm, "--out", str(out), "--worlds", str(a.worlds),
           "--sig-bottle", str(a.sig_bottle), "--sig-start", str(a.sig_start), "--sig-yaw", str(a.sig_yaw),
           "--gain-err", str(a.gain_err), "--seconds", str(a.seconds)]
    if absent:
        cmd.append("--fingers-absent")
    if a.start_home:
        cmd.append("--start-home")
    if a.bottle_fixed:
        cmd.append("--bottle-fixed")
    if a.no_video:
        cmd.append("--no-video")
    out.mkdir(parents=True, exist_ok=True)
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    with open(out / "replica.log", "w") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            log.write(line)
            if line.strip() and not any(s in line for s in NOISE):
                print("  | " + line.rstrip()[:220], flush=True)
        return p.wait()


# ---------------------------------------------------------------------------------------------- summary
OUTCOME_COLORS = {"success": "#2a9d3a", "reached near, no grasp": "#ff8c1a", "near zone not reached": "#9a9a9a",
                  "bottle fell / tipped": "#d62728", "collision": "#7b3fa0"}


def outcome_class(o: str) -> str:
    """deploy/teacher_replica.outcome_text -> a class of OUTCOME_COLORS."""
    if o == "SUCCESS":
        return "success"
    if "fell" in o:
        return "bottle fell / tipped"
    if o.startswith("FAIL"):
        return "collision"
    return "reached near, no grasp" if "reached near" in o else "near zone not reached"


def summarize(b: Path, sc: dict, meta: dict) -> dict:
    """expected.json, expected.png, tolerance.png from the replica's files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .analysis import base_follow, departure, expected_track, first, path_length, pose_at, read_csv, zone_sequence
    from .draw import draw_path, draw_robot, draw_scene, scene_extent
    from .lite import LiteScene
    sim = b / meta["sim_dir"]
    rows = read_csv(sim / "commands_pmc.csv")
    rep = json.loads((sim / "report.json").read_text())
    tr = expected_track(rows, sc, meta["flip"])
    i_gray = first([z == "gray" for z in tr.zone])
    i_near = first([z == "near" for z in tr.zone])
    i_hand = first(tr.extra["in_hand"] > 0)
    cam0 = sc["robot_start"]["camera_yaw_deg"]
    rf = lambda p: None if p is None else dict(zip(("along_m", "left_m"), S.floor_to_robot(sc, p["x"], p["y"])),
                                               camera_yaw_deg=round((p["camera_yaw_deg"] - cam0 + 180) % 360 - 180, 2),
                                               t=p["t"])
    R = rep["results"]
    summ = {"outcome_measured_scene": R["pmc_closed"]["measured_scene"],
            "closed": {k: R["pmc_closed"][k] for k in ("worlds", "success", "reached_near", "obstacle", "table", "fell", "timeout")},
            "playback": {k: R["pmc_open"][k] for k in ("worlds", "success", "reached_near", "obstacle", "table", "fell", "timeout")},
            "duration_s": round(float(tr.t[-1]), 1), "paused_s": round(0.1 * float(tr.paused.sum()), 1),
            "t_gray_s": None if i_gray is None else float(tr.t[i_gray]),
            "t_near_s": None if i_near is None else float(tr.t[i_near]),
            "t_in_hand_s": None if i_hand is None else float(tr.t[i_hand]),
            "time_to_success_s": R["pmc_closed"]["time_to_success_s_measured"],
            "zones": zone_sequence(tr.zone), "path_length_m": round(path_length(tr.xy), 3),
            "departure_deg": departure(tr, sc), "pose_near_robot_frame": rf(pose_at(tr, i_near)),
            "pose_end_robot_frame": rf(pose_at(tr, len(tr) - 1)), "base_follow_sim": base_follow(tr, flip=meta["flip"]),
            "issues": rep.get("issues", []),
            "goto_start_s": round(0.1 * sum(1 for r in rows if not (r.get("zone") or "")), 1),
            "both_fingers_touched": {m: R[k].get("both_fingers_touched") for m, k in (("closed", "pmc_closed"),
                                                                                    ("playback", "pmc_open"))},
            "both_fingers_touched_measured": R["pmc_closed"].get("both_fingers_touched_measured"),
            "min_reach_cm_measured": R["pmc_closed"].get("min_reach_cm_measured")}
    end = summ["time_to_success_s"] or (summ["t_near_s"] + 15.0 if summ["t_near_s"] is not None else summ["duration_s"])
    summ["robot_duration_s"] = int(math.ceil(min(end + 10.0, summ["duration_s"] + 5.0)))
    (b / "expected.json").write_text(json.dumps(summ, indent=1))
    # ---------------------------------------------------------------- expected.png
    lite = LiteScene().set(sc)
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    xl, yl = scene_extent(sc, lite, margin=0.5, path=tr.xy)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.4, alpha=0.5)
    draw_scene(ax, sc, lite, ranges=False)
    draw_path(ax, tr.xy, tr.zone, label="expected")
    for i, nm in ((i_gray, "gray"), (i_near, "near")):
        if i is not None:
            ax.annotate(f"{nm} at {tr.t[i]:.1f} s", tr.xy[i], xytext=(8, -12), textcoords="offset points", fontsize=8)
    if i_near is not None:
        draw_robot(ax, *tr.xy[i_near], math.radians(tr.cam[i_near]), color="#d62728", alpha=0.6, footprint=False)
    ax.legend(loc="upper left", fontsize=8)
    no_grasp = meta["arm"] == "virtual" or meta["fingers_absent"]
    key, what = ("reached_near", "reached the near zone") if no_grasp else ("success", "succeeded")
    ax.set_title(f"{b.name}: expected run ({meta['arm']} arm{', fingers absent' if meta['fingers_absent'] else ''})\n"
                 f"{summ['outcome_measured_scene']}; with set-up errors {what}: closed {summ['closed'][key]}/"
                 f"{summ['closed']['worlds']}, playback {summ['playback'][key]}/{summ['playback']['worlds']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(b / "expected.png", dpi=110)
    plt.close(fig)
    # ---------------------------------------------------------------- tolerance.png
    pw = rep.get("per_world") or []
    if len(pw) > 1:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
        for ax, mode, nm in ((axs[0], "pmc_closed", "closed loop"), (axs[1], "pmc_open", "playback")):
            n_c = {}
            for w in pw[1:]:
                c = outcome_class(w.get(mode, ""))
                n_c[c] = n_c.get(c, 0) + 1
                ax.plot(100 * w["bottle_lateral_m"], 100 * w["bottle_along_m"], "o", ms=7, alpha=0.85,
                        color=OUTCOME_COLORS[c])
            ax.axhline(0, color="#999", lw=0.6)
            ax.axvline(0, color="#999", lw=0.6)
            ax.set_title(nm + ": " + ", ".join(f"{v} {k}" for k, v in n_c.items()), fontsize=9)
            ax.set_xlabel("bottle error to the left [cm]")
            ax.grid(True, lw=0.4, alpha=0.5)
        axs[0].set_ylabel("bottle error along the camera line [cm]")
        for o, c in OUTCOME_COLORS.items():
            axs[1].plot([], [], "o", color=c, label=o)
        axs[1].legend(fontsize=8, loc="best")
        e = rep.get("errors_assumed", {})
        fig.suptitle(f"{b.name}: simulated worlds with set-up errors (true − measured). Also varied: start σ "
                     f"{100 * e.get('start_std_m', 0):.1f} cm, heading σ {e.get('start_yaw_std_deg', 0):.1f}°, "
                     f"speed ±{100 * e.get('base_gain_err', 0):.0f} %", fontsize=9)
        fig.tight_layout()
        fig.savefig(b / "tolerance.png", dpi=110)
        plt.close(fig)
    return summ


def write_robot_doc(b: Path, meta: dict, summ: dict):
    name = b.name
    sim = meta["sim_dir"]
    rel = f"../ChangingModesRL/runs/real/{name}/{sim}"
    virt = meta["arm"] == "virtual"
    home = bool(meta["replica"].get("start_home"))
    only = (" --base-only" if virt else "") + (" --home-first" if home and not virt else "")
    dur = summ["robot_duration_s"]
    py = Path(sys.executable)
    L = [f"# Run `{name}` on Patrick", "",
         f"Generated {meta['created']} for scene `{meta['scene_hash']}`.", "",
         f"- **Arm mode: {meta['arm']}** — {meta['arm_reason']}.",
         f"- **Fingers: {'absent' if meta['fingers_absent'] else 'present'}** — {meta['fingers_reason']}.",
         f"- Simulated outcome on the scene as placed: **{summ['outcome_measured_scene']}**; with set-up errors "
         + (f"the near zone was reached in closed loop {summ['closed']['reached_near']}/{summ['closed']['worlds']}, "
            f"playback {summ['playback']['reached_near']}/{summ['playback']['worlds']} worlds (no grasp possible)."
            if virt or meta["fingers_absent"] else
            f"closed loop {summ['closed']['success']}/{summ['closed']['worlds']}, playback "
            f"{summ['playback']['success']}/{summ['playback']['worlds']} succeeded."),
         *([f"- **Start: arm at HOME** (`--home-first`). The policy first moves the arm from HOME to the teacher's start "
            f"pose while the base waits ({summ.get('goto_start_s', '?')} s in simulation), then drives."]
           if home and not virt else []),
         *(["- **Bottle fixed** to the seat: it cannot tip or be lifted. Simulated as a 104 kg bottle; judge the "
            "reach (both fingers touching), not a lift."] if meta["replica"].get("bottle_fixed") else []),
         f"- Expected: zones {' → '.join(summ['zones'])}, near zone at "
         f"{summ['t_near_s'] if summ['t_near_s'] is not None else '–'} s, path {summ['path_length_m']:.2f} m. "
         "See `expected.png` and `sim_*/replica.mp4`.", ""]
    if virt or meta["fingers_absent"]:
        L += [("In virtual-arm mode" if virt else "With the fingers absent") + " no grasp is possible: compare the base "
              "path, the departure direction and the pose at the near zone (the dock), not the outcome.", ""]
    L += ["## 1. Set up the scene", "", "Follow `setup_sheet.md` (print `setup_sheet.png`). Bottle within 0.5 cm, "
          "robot heading within 0.5°.", "",
          "## 2. Copy to the robot computer", "",
          "`ChangingModesRL/` must sit next to `PatrickMovementControllers/`. It needs at least `deploy/`, "
          f"`exports/gen_teacher_s1/` and `runs/real/{name}/`; the policy needs numpy, torch (CPU) and pyyaml.", "",
          "## 3. Run (from `PatrickMovementControllers/`)", "", "Dry run first (nothing moves):", "", "```bash",
          f"python3 deploy.py --policy ../ChangingModesRL/deploy/pmc/teacher_policy.py --model {rel}/scene_plan.json "
          f"--hz 10 --dry-run --duration 15{only}", "```", "",
          "Closed loop (the teacher on odometry" + ("" if virt else ", joint encoders and finger loads") + "); "
          "first with the base lifted or blocked, then on the floor:", "", "```bash",
          f"python3 deploy.py --policy ../ChangingModesRL/deploy/pmc/teacher_policy.py --model {rel}/scene_plan.json "
          f"--hz 10 --duration {dur}{only}", "```", "", "Open-loop playback of the expected run instead:", "", "```bash",
          f"python3 deploy.py --policy ../ChangingModesRL/deploy/pmc/playback_policy.py --model {rel}/commands_pmc.csv "
          f"--hz 10 --duration {dur}{only}", "```", "",
          f"The duration ({dur} s) is the simulated run plus a margin. Ctrl+C stops the base; the arm holds.", "",
          "Every run writes a log next to its `--model` file, the dry run too: delete the dry run's log (or pass the "
          "real one with `compare --log`).", "",
          "On this PC the same dry run works with the simulation's Python:", "", "```bash",
          f"cd {PMC} && {py} deploy.py --policy {ROOT}/deploy/pmc/teacher_policy.py --model {b}/{sim}/scene_plan.json "
          f"--hz 10 --dry-run --duration 15{only}", "```", "",
          "## 4. After each run", "",
          f"1. The log is in `runs/real/{name}/{sim}/` (`pmc_<time>.csv` closed loop, `playback_<time>.csv` playback).",
          "2. Copy `notes_template.yaml` next to it as `<log name>.notes.yaml` and fill it in: outcome, and with tape "
          "the robot's final position and camera heading in the set-up sheet's frame.",
          f"3. Bring the folder back to the PC and run `scripts/py.sh -m realtest compare runs/real/{name}`.", ""]
    (b / "RUN_ON_ROBOT.md").write_text("\n".join(L))
    (b / "notes_template.yaml").write_text(
        "# Copy next to the robot log as <log name>.notes.yaml (e.g. pmc_20261215_143000.notes.yaml) and fill in.\n"
        "# Frame of the set-up sheet: origin = Kobuki centre at the start, +x = camera direction, +y = left.\n"
        "outcome: not_recorded     # grasped_lifted | touched_missed | knocked_over | did_not_reach | aborted\n"
        "final_pose_tape: null     # {x: , y: , camera_yaw_deg: }  Kobuki centre and camera heading at the end\n"
        "near_pose_tape: null      # same, when the arm started reaching (optional)\n"
        "fingers_closed_cm: null   # {along: , left: }  where the fingers closed relative to the bottle (optional)\n"
        "floor: ''                 # tile / carpet / ...\n"
        "remarks: ''\n")


# ---------------------------------------------------------------------------------------------- one scene
def generate_one(path: Path, a, ctrl, lite) -> bool:
    name = path.stem
    sc = S.load(path)
    print(f"\n=== {name} ({path})", flush=True)
    issues = lite.check(sc)
    for lvl, msg in issues:
        print(f"  [{lvl}] {msg}")
    if any(l == "BLOCK" for l, _ in issues):
        print("  scene check BLOCKs: not generated (fix the scene)")
        return False
    b = RUNS / name
    if a.summary_only:                                   # redraw from the existing simulated results
        if not (b / "bundle.json").exists():
            print(f"  no bundle {b}: generate it first")
            return False
        meta = json.loads((b / "bundle.json").read_text())
        if meta["scene_hash"] != S.scene_hash(sc):
            print(f"  the scene changed since {b} was generated: run without --summary-only")
            return False
        return _finish(b, sc, meta, lite, time.time())
    arm, why, absent, fwhy = decide(a, ctrl)
    print(f"  arm {arm}: {why}\n  fingers {'absent' if absent else 'present'}: {fwhy}")
    meta = provenance(sc, arm, absent, a, ctrl)
    if b.exists():
        if not (b / "bundle.json").exists():
            print(f"  {b} exists and is not a realtest bundle (an older study?): rename the scene file")
            return False
        old = json.loads((b / "bundle.json").read_text())
        if same_setup(old, meta) and not a.force and (b / "expected.json").exists():
            print(f"  up to date: {b} (--force to regenerate)")
            return True
        if not same_setup(old, meta) and robot_logs(b):
            dst = b.with_name(f"{name}@{old.get('created', 'old').replace(':', '').replace('-', '')[:13]}")
            shutil.move(str(b), str(dst))
            print(f"  setup changed and the old bundle has robot logs: moved to {dst}")
    b.mkdir(parents=True, exist_ok=True)
    meta.update(created=dt.datetime.now().isoformat(timespec="seconds"), scene_file=str(path.resolve()),
                arm_reason=why, fingers_reason=fwhy, sim_dir=f"sim_{arm}")
    S.save(sc, b / "scene.yaml", note=f"snapshot of {path.name} for bundle {name} ({meta['created']})")
    t0 = time.time()
    rc = run_replica(b / "scene.yaml", b / meta["sim_dir"], arm, absent, a)
    if rc != 0:
        print(f"  replica FAILED (exit {rc}); log: {b / meta['sim_dir'] / 'replica.log'}")
        return False
    return _finish(b, sc, meta, lite, t0)


def _finish(b: Path, sc: dict, meta: dict, lite, t0) -> bool:
    """Everything after the replica: expected run, tolerance, set-up sheet, robot instructions, bundle.json."""
    summ = summarize(b, sc, meta)
    from .sheet import tolerance_text, write_sheet
    rep = json.loads((b / meta["sim_dir"] / "report.json").read_text())
    write_sheet(sc, b, lite=lite, name=b.name, tolerance=tolerance_text(rep))
    meta["summary"] = summ
    meta.setdefault("generate_seconds", round(time.time() - t0, 1))
    (b / "bundle.json").write_text(json.dumps(meta, indent=1))
    write_robot_doc(b, meta, summ)
    print(f"  {summ['outcome_measured_scene']}; closed {summ['closed']['success']}/{summ['closed']['worlds']}, "
          f"playback {summ['playback']['success']}/{summ['playback']['worlds']}; zones {' -> '.join(summ['zones'])}; "
          f"near at {summ['t_near_s']} s")
    print(f"  bundle: {b}  ({meta['generate_seconds']:.0f} s)")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m realtest generate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="+", help="scene files (or folders of scene files)")
    # replica settings below are recorded in bundle.json; --summary-only ignores them
    ap.add_argument("--arm", default="auto", choices=["auto", "virtual", "real"])
    ap.add_argument("--fingers", default="auto", choices=["auto", "present", "absent"])
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--sig-bottle", type=float, default=0.007, help="bottle set-up error std, m (robot-frame placing)")
    ap.add_argument("--sig-start", type=float, default=0.0)
    ap.add_argument("--sig-yaw", type=float, default=0.0)
    ap.add_argument("--gain-err", type=float, default=0.03)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--start-home", action="store_true",
                    help="the arm starts at the controller's HOME (deploy.py --home-first), not at the teacher's start")
    ap.add_argument("--bottle-fixed", action="store_true", help="the bottle is fixed in place (cannot tip / lift)")
    ap.add_argument("--force", action="store_true", help="regenerate even if the bundle is up to date")
    ap.add_argument("--summary-only", action="store_true",
                    help="redraw expected / tolerance / set-up sheet / instructions from the existing simulated results")
    a = ap.parse_args(argv)
    files = []
    for s in a.scenes:
        p = Path(s)
        files += sorted(p.glob("*.yaml")) if p.is_dir() else [p]
    from .lite import LiteScene
    lite = LiteScene()
    ctrl = controller_info()
    ok = [generate_one(p, a, ctrl, lite) for p in files]
    from .suite import write_index
    print("\n" + str(write_index()))
    if not all(ok):
        raise SystemExit(f"{ok.count(False)} of {len(ok)} scene(s) not generated")


if __name__ == "__main__":
    main()
