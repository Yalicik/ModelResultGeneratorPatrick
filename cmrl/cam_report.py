"""Camera-phase result tables and figures from the saved evaluation files.

    scripts/py.sh -m cmrl.cam_report [--out docs/results/camera]

Reads runs/cam_eval/{teacher,modular}/camtest_*.json, runs/cam_*_s*/camtest_*.json, camsweep_*.json and the students'
log.jsonl; writes tables.md (outcome, zone discipline, motion quality, McNemar), estimation.md, robustness.md /
robustness.png, learning_curves.png.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evaluate import mcnemar_exact
from .scene import ROOT
from .train import wilson

LABEL = {"teacher": "teacher (privileged state, reference)", "modular": "modular, zero-shot (state network on camera estimates)",
         "mlp_gated": "modular, distilled (two models + gates, MLP, DAgger)",
         "vis_gated": "visual, two models + gates (method)", "vis_mono": "visual, one network (baseline)"}
ORDER = ["teacher", "modular", "mlp_gated", "vis_gated", "vis_mono"]
TAGS = {"nominal": "s2026_cam-nominal_best", "cam DR": "s2026_cam-dr_best", "physics DR": "s2026_cam-nominal_physdr_best"}


def load_all(tag):
    """{group: [(name, result)]}, group = teacher / modular / arch (students pooled over seeds)."""
    out = defaultdict(list)
    for nm in ("teacher", "modular"):
        p = ROOT / "runs" / "cam_eval" / nm / f"camtest_{tag}.json"
        if p.exists():
            out[nm].append((nm, json.loads(p.read_text())))
    for d in sorted((ROOT / "runs").glob("cam_*_s*")):
        m = re.match(r"cam_(.+)_s(\d+)$", d.name)
        p = d / f"camtest_{tag}.json"
        if m and p.exists():
            out[m.group(1)].append((d.name, json.loads(p.read_text())))
    return out


def ms(v, f="{:.3f}"):
    v = [x for x in v if x is not None]
    if not v:
        return ""
    return f.format(np.mean(v)) + (" ± " + f.format(np.std(v)) if len(v) > 1 else "")


def outcome_table(tag, title):
    res = load_all(tag)
    ref = {}
    for nm, r in res.get("teacher", []):
        ref["teacher"] = np.array(r["per_episode_success"], bool)
    for nm, r in res.get("modular", []):
        ref["modular"] = np.array(r["per_episode_success"], bool)
    L = [f"### {title}", "",
         "Success rate mean ± std over seeds (one value for teacher / modular); pooled Wilson 95 % CI; exact McNemar on "
         "the pooled paired episodes (n01 = only the reference succeeds, n10 = only this policy). Zone discipline: share of "
         "far-zone steps with the arm active and of near-zone steps with the base active (|command| > 0.02), measured "
         "with the gate input the policy used (d_hat) and with the true distance. MQ = motion-quality composite "
         "(cmrl.motion_quality, expert = 100).", "",
         "| policy | runs | success | pooled CI | vs teacher n01/n10, p | vs modular n01/n10, p | collisions | fell / tipped | "
         "arm in far (d_hat / true) | base in near (d_hat / true) | both active | MQ composite | time to success (s) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in ORDER:
        rows = res.get(g, [])
        if not rows:
            continue
        k = sum(r["success"] for _, r in rows)
        n = sum(r["n"] for _, r in rows)
        ci = wilson(k, n)
        mc = []
        for refname in ("teacher", "modular"):
            if refname in ref and g != refname:
                a = np.concatenate([ref[refname]] * len(rows))
                b = np.concatenate([np.array(r["per_episode_success"], bool) for _, r in rows])
                n01, n10, p = mcnemar_exact(a, b)
                mc.append(f"{n01}/{n10}, p = {p:.2g}")
            else:
                mc.append("–")
        f = lambda key: ms([r[key] for _, r in rows])
        mq = ms([r.get("mq_scores", {}).get("composite") for _, r in rows], "{:.0f}")
        L.append(f"| {LABEL.get(g, g)} | {', '.join(nm for nm, _ in rows)} | {ms([r['success_rate'] for _, r in rows])} "
                 f"({k}/{n}) | {ci[0]:.3f}-{ci[1]:.3f} | {mc[0]} | {mc[1]} | {ms([r['collision'] for _, r in rows], '{:.1f}')} | "
                 f"{ms([r['fell_or_tipped'] for _, r in rows], '{:.1f}')} | {f('arm_active_in_far_frac')} / {f('arm_active_in_far_true')} | "
                 f"{f('base_active_in_near_frac')} / {f('base_active_in_near_true')} | {ms([r['both_active_frac'] for _, r in rows], '{:.2f}')} | "
                 f"{mq} | {ms([r['time_to_success_s'] for _, r in rows], '{:.1f}')} |")
    return L


def estimation_table(tag):
    res = load_all(tag)
    L = ["### Estimation quality on the test rollouts (nominal camera)", "",
         "Bottle track error (xy) by true zone before the grasp, gate-input error |d_hat - d| (p90), table error, share of "
         "steps with a bottle measurement (detector + enough valid depth), grasp detector hit rate (two-finger contact "
         "steps detected) and false-alarm rate. First run of each group.", "",
         "| policy | track far med / p90 (mm) | gray | near | d err p90 gray / near (mm) | table med / p90 (cm), yaw p90 (°) | "
         "measured far / gray / near / held | grasp det. hit / false |", "|---|---|---|---|---|---|---|---|"]
    for g in ORDER:
        if not res.get(g):
            continue
        e = res[g][0][1]["est"]
        f = lambda k, fmt="{:.1f}": "" if e.get(k) is None else fmt.format(e[k])
        L.append(f"| {LABEL.get(g, g)} | {f('track_xy_far_med_mm')} / {f('track_xy_far_p90_mm')} | {f('track_xy_gray_med_mm')} / "
                 f"{f('track_xy_gray_p90_mm')} | {f('track_xy_near_med_mm')} / {f('track_xy_near_p90_mm')} | "
                 f"{f('d_err_gray_p90_mm')} / {f('d_err_near_p90_mm')} | {f('table_xy_med_cm')} / {f('table_xy_p90_cm')}, "
                 f"{f('table_yaw_p90_deg')} | {f('bottle_measured_far', '{:.2f}')} / {f('bottle_measured_gray', '{:.2f}')} / "
                 f"{f('bottle_measured_near', '{:.2f}')} / {f('bottle_measured_held', '{:.2f}')} | "
                 f"{f('grasp_det_hit', '{:.3f}')} / {f('grasp_det_false', '{:.4f}')} |")
    return L


def mq_table(tag):
    res = load_all(tag)
    cats = ("smoothness", "grasp", "coordination")
    L = ["### Motion quality (nominal camera; cmrl.motion_quality, expert = 100 per measure)", "",
         "| policy | composite | smoothness | grasp | coordination | grasp error (mm) | arm moving in far | base moving in near |",
         "|---|---|---|---|---|---|---|---|"]
    for g in ORDER:
        rows = res.get(g, [])
        if not rows or "mq_scores" not in rows[0][1]:
            continue
        sc = lambda k: ms([r["mq_scores"]["composite"] if k == "composite" else r["mq_scores"]["category"][k]
                           for _, r in rows], "{:.0f}")
        raw = lambda k, fmt: ms([r["mq"].get(k, {}).get("mean") if isinstance(r["mq"].get(k), dict) else r["mq"].get(k)
                                  for _, r in rows], fmt)
        L.append(f"| {LABEL.get(g, g)} | {sc('composite')} | {sc('smoothness')} | {sc('grasp')} | {sc('coordination')} | "
                 f"{raw('grasp_err_mm', '{:.1f}')} | {raw('arm_move_far', '{:.3f}')} | {raw('base_move_near', '{:.3f}')} |")
    return L


def sweeps(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = {}
    for nm in ("modular",):
        p = ROOT / "runs" / "cam_eval" / nm / "camsweep_s2026_best.json"
        if p.exists():
            data[nm] = json.loads(p.read_text())
    for d in sorted((ROOT / "runs").glob("cam_*_s1")):
        p = d / "camsweep_s2026_best.json"
        if p.exists():
            data[d.name] = json.loads(p.read_text())
    if not data:
        return []
    factors = sorted({f for v in data.values() for f in v})
    L = ["### Robustness sweeps (one factor at a time, 256 test episodes per point, seed 1 of each student)", "",
         "| factor | " + " | ".join(data) + " |", "|---|" + "---|" * len(data)]
    fig, axs = plt.subplots(1, len(factors), figsize=(3.2 * len(factors), 3), squeeze=False)
    for j, f in enumerate(factors):
        cells = []
        for nm, v in data.items():
            if f not in v:
                cells.append("")
                continue
            pts = v[f]["points"]
            cells.append(", ".join(f"{p['value']}: {p['success_rate']:.2f}" for p in pts))
            axs[0, j].plot([p["value"] for p in pts], [p["success_rate"] for p in pts], "o-", label=nm)
        axs[0, j].set_title(f, fontsize=9)
        axs[0, j].set_ylim(0, 1.02)
        L.append(f"| {f} | " + " | ".join(cells) + " |")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=110)
    plt.close(fig)
    return L


def curves(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for d in sorted((ROOT / "runs").glob("cam_*_s*")):
        p = d / "log.jsonl"
        if not p.exists():
            continue
        xs, ys = [], []
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if "val" in r:
                xs.append(r["env_steps"] / 1e6)
                ys.append(r["val"]["success_rate"])
        if xs:
            ax.plot(xs, ys, "o-", ms=3, label=d.name)
    for nm, ls in (("teacher", "--"), ("modular", ":")):
        p = ROOT / "runs" / "cam_eval" / nm / "camtest_s777_cam-nominal_best.json"
        if p.exists():
            ax.axhline(json.loads(p.read_text())["success_rate"], ls=ls, color="k", lw=1, label=f"{nm} (validation)")
    ax.set_xlabel("environment steps (M)")
    ax.set_ylabel("validation success (256 episodes, seed 777)")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "camera"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Camera phase results (generated by cmrl.cam_report)", ""]
    for title, tag in TAGS.items():
        L += outcome_table(tag, f"Test split, {title} (512 episodes per run)") + [""]
    L += mq_table(TAGS["nominal"]) + [""]
    L += estimation_table(TAGS["nominal"]) + [""]
    (out / "tables.md").write_text("\n".join(L) + "\n")
    S = sweeps(out)
    if S:
        (out / "robustness.md").write_text("\n".join(S) + "\n")
    curves(out)
    print("\n".join(L))
    if S:
        print("\n".join(S))


if __name__ == "__main__":
    main()
