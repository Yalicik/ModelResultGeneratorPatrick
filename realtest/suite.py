"""Index of the hand-placed test scenes, their simulated results and the robot runs: runs/real/SUITE.md.

    scripts/py.sh -m realtest suite
"""
from __future__ import annotations

import json
from pathlib import Path

from . import scene_io as S
from .scene_io import RUNS, SCENES


def _bundles() -> dict:
    return {p.parent.name: json.loads(p.read_text()) for p in sorted(RUNS.glob("*/bundle.json"))}


def write_index() -> Path:
    B = _bundles()
    names = sorted({p.stem for p in SCENES.glob("*.yaml")} | set(B))
    L = ["# Real-robot test scenes", "", "Made with `scripts/py.sh -m realtest ...` (docs/REALTEST.md). Simulated: "
         "the teacher through PatrickMovementControllers on the scene as placed, and the share of successes over worlds "
         "with set-up errors (\"near\": without a usable arm or fingers no grasp is possible, so the count is the worlds "
         "whose base reached the near zone). Robot: compared runs (runs/real/NAME/runs.csv).", "",
         "| scene | bundle | arm | simulated (as placed) | closed | playback | near zone | robot runs | last run: "
         "outcome, near-pose error, path max |", "|---|---|---|---|---:|---:|---:|---:|---|"]
    for n in names:
        f = SCENES / f"{n}.yaml"
        m = B.get(n)
        if m is None:
            L.append(f"| {n} | not generated | | | | | | | |")
            continue
        state = "up to date"
        if f.exists():
            try:
                if S.scene_hash(S.load(f)) != m["scene_hash"]:
                    state = "**scene edited since**"
            except Exception:
                state = "scene file unreadable"
        else:
            state = "scene file removed"
        s = m.get("summary", {})
        b = RUNS / n
        cmp = sorted((b / "compare").glob("*.json"), key=lambda p: p.stat().st_mtime)
        logs = list(b.glob("sim_*/pmc_*.csv")) + list(b.glob("sim_*/playback_*.csv"))
        last = ""
        if cmp:
            r = json.loads(cmp[-1].read_text())
            ne = r["near_pose"]["error"]
            last = (f"{r['outcome']}, " + (f"{ne['dist_cm']:.1f} cm / {ne['yaw_deg']:+.1f}°" if ne else "–")
                    + f", {r['path']['deviation_max_cm']:.0f} cm")
        cl, pb = s.get("closed", {}), s.get("playback", {})
        no_grasp = m["arm"] == "virtual" or m.get("fingers_absent")
        key, pre = ("reached_near", "near ") if no_grasp else ("success", "")
        L.append(f"| {n} | {state} | {m['arm']}{', no fingers' if m.get('fingers_absent') else ''} | "
                 f"{s.get('outcome_measured_scene', '–')} | "
                 f"{pre}{cl.get(key, '–')}/{cl.get('worlds', '–')} | {pre}{pb.get(key, '–')}/{pb.get('worlds', '–')} | "
                 f"{s.get('t_near_s', '–')} s | {len(logs)} ({len(cmp)} compared) | {last} |")
    RUNS.mkdir(parents=True, exist_ok=True)
    p = RUNS / "SUITE.md"
    p.write_text("\n".join(L) + "\n")
    return p


def main(argv=None):
    p = write_index()
    print(p.read_text())
    print(p)
