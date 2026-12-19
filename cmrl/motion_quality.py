"""Motion-quality metric: smooth movement, grasp accuracy and base + arm coordination ("dual movement").

    scripts/py.sh -m cmrl.motion_quality RUN [RUN ...] [--expert] [--dr] [--episodes 512] [--seed 2026] [--ckpt best]
    scripts/py.sh -m cmrl.motion_quality --table            # docs/results/motion_quality.md / .json from saved files

Evaluation re-runs the deterministic test rollouts (cmrl.train.evaluate, same layouts and goal heights as the
test files) with a recorder and writes runs/<RUN>/mq_<tag>.json (tag as cmrl.evaluate: s2026_dtdefault_best[_dr]).
The test_*.json files are not touched. Success, collisions and falls are stored too, as a consistency check
against test_*.json and as separate columns: the score below never contains success.

Per episode (alive steps, 10 Hz control, fs = 10), from the executed trajectory. "Moving" uses measured velocities:
base moving = |v| > 0.01 m/s or |w| > 0.05 rad/s; arm moving = max_j |dq_j| > 0.05 rad/s. Zones use the nominal
gate boundaries for every method (near d <= 6 mm, far d >= 0.35 m, d from the observation; d = 0 while held), so
the measures are comparable across architectures, including ungated ones.

SMOOTHNESS (lower is better)
  act_jerk_base   mean over steps of |Δ² a_exec[v, w]|² (executed normalised base command, 2nd difference)
  act_jerk_arm    same for the 3 arm-joint increments (gripper excluded)
  joint_jerk_arm  RMS arm joint jerk from measured joint velocities, |Δ² dq| fs², rad/s³ (3 joints pooled)
  base_jerk       RMS base forward jerk from measured base speed, |Δ² v| fs², m/s³
  base_rev        direction reversals per second of the executed base forward command (dead zone 0.01 m/s)
  arm_flips       sign flips per second of the 3 arm commands, summed (dead zone 0.02 normalised)
GRASP ACCURACY (lower is better)
  grasp_err_mm    |TCP - bottle centre| at the first step with both fingers in contact (the expert's grasp point is
                  the bottle centre, TotalProject Track A), mm; episodes that grasp
  extra_closes    gripper closures (closure command crossing 0.5 upwards) beyond the first, before the first
                  two-finger grasp, i.e. re-grasps; in episodes that never grasp: all closures count as misses
  slip_mm         max change of |bottle centre - TCP| during the hold (both fingers in contact, lifted) relative to its
                  first hold step, mm. Rigid-motion invariant: grows only if the bottle moves in the hand
  hold_tilt       max bottle tilt during the hold, deg (partly by design: elbow-pitch lift tilts the bottle)
  lift_err_mm     mean |bottle z - goal z| during the hold, mm (goal = start + U[5, 8] cm lift)
  near_to_grasp_s time from first entering the near zone to the first two-finger grasp, s
COORDINATION / DUAL MOVEMENT
  gray_both       share of gray-zone steps in which base and arm both move (higher is better)
  gray_restarts   base restarts (stopped -> moving) inside gray-zone visits (lower is better)
  handover_acc    peak |base forward acceleration| from 1 s before to 1 s after the first near entry, m/s²: how
                  hard the base brakes at the hand-over (lower is better)
  arm_onset_acc   peak arm joint acceleration in the gray zone, rad/s² (lower is better)
  arm_move_far    share of far-zone steps with the arm moving (lower is better; intended: 0)
  base_move_near  share of near-zone steps before the grasp with the base moving (lower is better; intended: 0;
                  the slew-limited base needs up to 0.5 s to stop after the gate closes)
  gray_overlap_s  seconds with both moving in the gray zone (reported, not scored)

SCORE. Per run, each measure is averaged over the episodes where it is defined (all episodes, successful or not;
grasp measures over episodes that grasp, extra_closes over all). Each run mean x becomes a sub-score in [0, 100]
against two fixed references, the privileged expert's value on the same test split (= 100) and a stated "poor"
value (= 0):  score = 100 clip((poor - x) / (poor - ref), 0, 1)  (lower-is-better; mirrored for gray_both). The
references are in REF below (expert values measured once and frozen, poor values chosen from physical meaning,
see docs/DESIGN.md). A policy at or better than the expert scores 100 on that measure. Category score = mean of its
sub-scores; composite = 0.35 smoothness + 0.35 grasp + 0.30 coordination. Table: mean +- std over seeds.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from .metrics import Recorder
from .scene import ROOT

FS_DEFAULT = 10.0
D_NEAR, D_FAR = 0.006, 0.35
BASE_V_THR, BASE_W_THR, ARM_THR = 0.01, 0.05, 0.05

CATS = {
    "smoothness": ["act_jerk_base", "act_jerk_arm", "joint_jerk_arm", "base_jerk", "base_rev", "arm_flips"],
    "grasp": ["grasp_err_mm", "extra_closes", "slip_mm", "hold_tilt", "lift_err_mm", "near_to_grasp_s"],
    "coordination": ["gray_both", "gray_restarts", "handover_acc", "arm_onset_acc", "arm_move_far", "base_move_near"],
}
WEIGHTS = {"smoothness": 0.35, "grasp": 0.35, "coordination": 0.30}
HIGHER_BETTER = {"gray_both"}
UNITS = {"act_jerk_base": "", "act_jerk_arm": "", "joint_jerk_arm": "rad/s³", "base_jerk": "m/s³", "base_rev": "1/s",
         "arm_flips": "1/s", "grasp_err_mm": "mm", "extra_closes": "", "slip_mm": "mm", "hold_tilt": "°",
         "lift_err_mm": "mm", "near_to_grasp_s": "s", "gray_both": "", "gray_restarts": "", "handover_acc": "m/s²",
         "arm_onset_acc": "rad/s²", "arm_move_far": "", "base_move_near": "", "gray_overlap_s": "s"}

# Scoring references: (expert value = 100, poor value = 0). Filled in from the expert's nominal test evaluation
# (runs/expert/mq_s2026_dtdefault_best.json) and the physical poor values documented in docs/DESIGN.md.
REF: dict[str, tuple[float, float]] = {}


class MQRecorder(Recorder):
    """cmrl.metrics.Recorder plus bottle position, gripper closure command, two-finger contact and goal
    (and, with keep_qpos, the full qpos for replay / video)."""

    def __init__(self, env, keep_qpos: bool = False):
        super().__init__(env)
        self.keep_qpos = keep_qpos

    @torch.no_grad()
    def __call__(self, obs, goal_b, a, out, alive):
        super().__call__(obs, goal_b, a, out, alive)
        env = self.env
        self._put("obj", env.obj_pos())
        self._put("closure", env.closure)
        self._put("held", out.info["held"])
        self._put("goal3", env.goal)
        self._put("success", out.info["success"])
        self._put("terminated", out.terminated)
        if self.keep_qpos:
            self._put("qpos", env.d.qpos[:])


def _rising(x: np.ndarray) -> np.ndarray:
    """Indices t where x goes False -> True between t-1 and t."""
    return np.nonzero(x[1:] & ~x[:-1])[0] + 1


def _sign_flips(x: np.ndarray, thr: float) -> int:
    s = np.sign(x[np.abs(x) >= thr])
    return int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0


def episode_mq(tr: dict[str, np.ndarray], fs: float = FS_DEFAULT) -> list[dict | None]:
    T, n = tr["alive"].shape
    res = []
    for i in range(n):
        L = int(tr["alive"][:, i].sum())
        if L < 10:
            res.append(None)
            continue
        g = lambda k: tr[k][:L, i]
        m: dict[str, float] = {}
        ae, cmd, v_act, dq = g("a_exec"), g("cmd"), g("v_act"), g("dq")
        dur = L / fs
        # ---- smoothness
        m["act_jerk_base"] = float(np.mean(np.sum(np.diff(ae[:, :2], 2, axis=0) ** 2, -1)))
        m["act_jerk_arm"] = float(np.mean(np.sum(np.diff(ae[:, 2:5], 2, axis=0) ** 2, -1)))
        m["joint_jerk_arm"] = float(np.sqrt(np.mean((np.diff(dq, 2, axis=0) * fs * fs) ** 2)))
        m["base_jerk"] = float(np.sqrt(np.mean((np.diff(v_act[:, 0], 2) * fs * fs) ** 2)))
        m["base_rev"] = _sign_flips(cmd[:, 0], BASE_V_THR) / dur
        m["arm_flips"] = sum(_sign_flips(ae[:, 2 + j], 0.02) for j in range(3)) / dur
        # ---- zones and motion
        d = g("reach")
        far, near = d >= D_FAR, d <= D_NEAR
        gray = ~far & ~near
        bmov = (np.abs(v_act[:, 0]) > BASE_V_THR) | (np.abs(v_act[:, 1]) > BASE_W_THR)
        amov = np.abs(dq).max(-1) > ARM_THR
        held = g("held").astype(bool)
        t_grasp = int(np.argmax(held)) if held.any() else None
        t_near = int(np.argmax(near)) if near.any() else None
        # ---- grasp accuracy
        closing = g("closure") > 0.5
        closes = _rising(np.concatenate([[False], closing]))      # closure crossings (index into closing + 1)
        if t_grasp is not None:
            m["grasp_err_mm"] = 1000 * float(np.linalg.norm(g("tcp")[t_grasp] - g("obj")[t_grasp]))
            m["extra_closes"] = max(int(np.sum(closes - 1 <= t_grasp)) - 1, 0)
            if t_near is not None:
                m["near_to_grasp_s"] = max(t_grasp - t_near, 0) / fs
        else:
            m["extra_closes"] = int(len(closes))
        hold = held & g("held_lifted").astype(bool)
        if hold.sum() >= 3:
            off = np.linalg.norm(g("obj") - g("tcp"), axis=-1)[hold]
            m["slip_mm"] = 1000 * float(np.max(np.abs(off - off[0])))
            m["hold_tilt"] = float(g("tilt")[hold].max())
            m["lift_err_mm"] = 1000 * float(np.mean(np.abs(g("obj")[hold, 2] - g("goal3")[hold, 2])))
        # ---- coordination
        if gray.sum() >= 3:
            both = gray & bmov & amov
            m["gray_both"] = float(both.sum() / gray.sum())
            m["gray_overlap_s"] = float(both.sum() / fs)
            # restarts: stopped -> moving transitions of the base between two consecutive gray steps
            gg = gray[1:] & gray[:-1]
            m["gray_restarts"] = int(np.sum(gg & bmov[1:] & ~bmov[:-1]))
            acc_a = np.abs(np.diff(dq, axis=0)) * fs
            ga = gray[1:]
            m["arm_onset_acc"] = float(acc_a[ga].max()) if ga.any() else 0.0
        if t_near is not None:
            acc_b = np.abs(np.diff(v_act[:, 0])) * fs
            lo, hi = max(t_near - int(fs), 0), min(t_near + int(fs), len(acc_b))
            if hi > lo:
                m["handover_acc"] = float(acc_b[lo:hi].max())
        if far.sum() >= 3:
            m["arm_move_far"] = float(np.mean(amov[far]))
        pre = near.copy()
        if t_grasp is not None:
            pre[t_grasp:] = False
        if pre.sum() >= 3:
            m["base_move_near"] = float(np.mean(bmov[pre]))
        res.append(m)
    return res


def summarize(per_ep: list) -> dict:
    eps = [m for m in per_ep if m is not None]
    keys = sorted({k for m in eps for k in m})
    out = {}
    for k in keys:
        v = np.array([m[k] for m in eps if k in m and np.isfinite(m[k])], float)
        if len(v):
            out[k] = {"mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                      "n": int(len(v))}
    return out


# ---------------------------------------------------------------------------------------------- scoring
def load_ref() -> dict[str, tuple[float, float]]:
    p = ROOT / "configs" / "motion_quality.yaml"
    if not p.exists():
        return {}
    y = yaml.safe_load(p.read_text())
    return {k: (float(v["expert"]), float(v["poor"])) for k, v in y["references"].items()}


def sub_score(key: str, x: float, ref: dict) -> float:
    e, p = ref[key]
    if not np.isfinite(x):
        return float("nan")
    if key in HIGHER_BETTER:
        s = (x - p) / (e - p) if e != p else 1.0
    else:
        s = (p - x) / (p - e) if p != e else 1.0
    return float(100 * np.clip(s, 0.0, 1.0))


def scores(summary: dict, ref: dict | None = None) -> dict:
    ref = ref or load_ref()
    sub = {k: sub_score(k, summary[k]["mean"], ref) if k in summary else float("nan")
           for ks in CATS.values() for k in ks}
    cat = {c: float(np.nanmean([sub[k] for k in ks])) for c, ks in CATS.items()}
    comp = float(sum(WEIGHTS[c] * cat[c] for c in CATS))
    return {"sub": sub, "category": cat, "composite": comp}


# ---------------------------------------------------------------------------------------------- evaluation
def evaluate_mq(run: str, episodes: int = 512, seed: int = 2026, ckpt: str = "best", dr: bool = False,
                device: str = "cuda:0", physics_dt=None, keep_qpos: bool = False) -> dict:
    from .evaluate import load_agent, make_env
    from .train import evaluate, fixed_layouts
    dev = torch.device(device)
    drc = yaml.safe_load((ROOT / "configs" / "dr.yaml").read_text())["dr"] if dr else None
    env = make_env(episodes, seed, physics_dt, device, dr=drc)
    lay = fixed_layouts(env, seed)
    agent = None
    if run != "EXPERT":
        rd = Path(run) if Path(run).is_dir() else ROOT / "runs" / run
        agent, cfg = load_agent(rd, ckpt, dev)
    rec = MQRecorder(env, keep_qpos=keep_qpos)
    m = evaluate(agent, env, lay, policy="expert" if agent is None else "agent", recorder=rec)
    tr = rec.finish()
    per_ep = episode_mq(tr, 1.0 / env.dt)
    zone_cmd = {k: m[k] for k in ("zone_frac",)}
    keep = ("n", "success", "success_rate", "ci95", "collision", "fell_or_tipped", "timeout", "time_to_success_s",
            "both_active_frac", "base_active_in_near_frac", "arm_active_in_far_frac", "per_episode_success")
    res = {k: m[k] for k in keep}
    res["mq"] = summarize(per_ep)
    res["mq_success"] = summarize([p for p, s in zip(per_ep, m["per_episode_success"]) if s])
    res["tag"] = f"s{seed}_dt{physics_dt or 'default'}_{ckpt}" + ("_dr" if dr else "")
    res.update(zone_cmd)
    res["_trajectory"] = tr          # removed before saving; used by cmrl.inspect
    res["_per_episode"] = per_ep
    res["_agent"] = agent
    res["_dt"] = env.dt
    del env
    torch.cuda.empty_cache()
    return res


def save_mq(run: str, res: dict) -> Path:
    out = ROOT / "runs" / ("expert" if run == "EXPERT" else run)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"mq_{res['tag']}.json"
    p.write_text(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}))
    return p


# ---------------------------------------------------------------------------------------------- table
ORDER = ["two_gated", "two_learned", "two_hardgray", "two_hard", "two", "mono_gated", "mono"]
LABEL = {"two_gated": "two models, smooth gates (method)", "two_learned": "two models, learned gates",
         "two_hardgray": "two models, step gates + gray zone", "two_hard": "two models, hard switch",
         "two": "two models, no gates", "mono_gated": "one network, smooth gates", "mono": "one network (whole-body)",
         "ppo_two_gated": "PPO, two models + smooth gates", "ppo_mono": "PPO, one network",
         "deploy": "method trained with DR (deploy, 1 seed)", "expert": "privileged expert (reference)"}


def collect(tag: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for d in sorted((ROOT / "runs").iterdir()):
        f = d / f"mq_{tag}.json"
        if not f.exists():
            continue
        m = re.match(r"(main|ppo)_(.+)_s(\d+)$", d.name)
        if m:
            key = m.group(2) if m.group(1) == "main" else f"ppo_{m.group(2)}"
        elif d.name == "expert":
            key = "expert"
        elif d.name.startswith("deploy_"):
            key = "deploy"
        else:
            continue
        groups[key].append(json.loads(f.read_text()))
    return groups


def _ms(v, fmt="{:.0f}"):
    v = np.array([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return "–"
    return fmt.format(v.mean()) if len(v) == 1 else (fmt + " ± " + fmt).format(v.mean(), v.std())


def table(tags=("s2026_dtdefault_best", "s2026_dtdefault_best_dr"), out: Path = ROOT / "docs" / "results"):
    ref = load_ref()
    keys = [k for ks in CATS.values() for k in ks]
    md, js = [], {"weights": WEIGHTS, "references": {k: {"expert": e, "poor": p} for k, (e, p) in ref.items()},
                  "categories": CATS, "tags": {}}
    order = ORDER + ["ppo_two_gated", "ppo_mono", "deploy", "expert"]
    for tag in tags:
        g = collect(tag)
        js["tags"][tag] = {}
        md += [f"### `{tag}`", "",
               "| method | seeds | success | composite | smoothness | grasp accuracy | coordination |",
               "|---|---|---|---|---|---|---|"]
        raw = ["", "Raw measures (mean over episodes, then mean over seeds):", "",
               "| method | " + " | ".join(f"{k}{' (' + UNITS[k] + ')' if UNITS[k] else ''}" for k in keys) + " |",
               "|---|" + "---|" * len(keys)]
        for a in [x for x in order if x in g]:
            rows = g[a]
            sc = [scores(r["mq"], ref) for r in rows]
            sr = [r["success_rate"] for r in rows]
            md.append(f"| {LABEL[a]} | {len(rows)} | {_ms(sr, '{:.3f}')} | {_ms([s['composite'] for s in sc])} | "
                      + " | ".join(_ms([s["category"][c] for s in sc]) for c in CATS) + " |")
            rv = lambda k: [r["mq"].get(k, {}).get("mean", float("nan")) for r in rows]
            raw.append(f"| {LABEL[a]} | " + " | ".join(_ms(rv(k), "{:.3g}") for k in keys) + " |")
            js["tags"][tag][a] = {"runs": len(rows), "success": sr, "composite": [s["composite"] for s in sc],
                                  "category": {c: [s["category"][c] for s in sc] for c in CATS},
                                  "sub": {k: [s["sub"][k] for s in sc] for k in keys},
                                  "raw_mean": {k: rv(k) for k in keys + ["gray_overlap_s"]}}
        md += raw + [""]
    head = ["Motion-quality score (cmrl/motion_quality.py, references configs/motion_quality.yaml). Test split, "
            "512 layouts, best checkpoint. Score per measure 0–100: privileged expert = 100, stated poor value = 0, "
            "clipped. Category = mean of its measures; composite = 0.35 smoothness + 0.35 grasp accuracy + 0.30 "
            "coordination. Mean ± std over seeds. Success is shown separately and is not part of the score.", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "motion_quality.md").write_text("\n".join(head + md) + "\n")
    (out / "motion_quality.json").write_text(json.dumps(js, indent=1))
    return "\n".join(head + md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    targets = (["EXPERT"] if a.expert else []) + a.runs
    for r in targets:
        res = evaluate_mq(r, a.episodes, a.seed, "best" if r == "EXPERT" else a.ckpt, a.dr, a.device)
        p = save_mq(r, res)
        print(f"{r}: {res['success']}/{res['n']} -> {p.relative_to(ROOT)}", flush=True)
    if a.table:
        print(table())


if __name__ == "__main__":
    main()
