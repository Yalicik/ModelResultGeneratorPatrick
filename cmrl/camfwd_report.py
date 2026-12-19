"""Results tables of the camera-forward phase from the cmrl.cam_evaluate test files (seed 2026, 512 episodes).

    scripts/py.sh -m cmrl.camfwd_report [--out docs/results/camfwd]

Conditions: 0 / 3 obstacles x nominal / DR (camera DR + physics DR). Policies (rows): the camera-first expert
(privileged reference), the new teacher (privileged), the new camera student (method, vis_gated), the new visual
single-network baseline (vis_mono), and the camera-v1 student cam_vis_gated_s1 run in the same scene with its own stow
pose and driving (no bumper-first limit). McNemar tests are paired on identical layouts: the new policies share the
layouts of a condition; the v1 student's layouts differ (its straight-back arm changes which starts show the bottle),
so it is compared through Wilson intervals only. "First student" rows: the same students trained before the
table detector was given its region-of-interest gate (obstacle faces at table height corrupted the table estimate).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .cam_evaluate import out_dir
from .evaluate import mcnemar_exact
from .scene import ROOT

TEACHER = "fwd_route_two_gated_s1"
STUDENT = "fwd2_vis_gated_s1"
ROWS = [("expert_fwd", "camera-first expert (privileged)", ""),
        (TEACHER, "new teacher, two models + gates (privileged)", ""),
        (STUDENT, "**new camera student, two models + gates (method)**", ""),
        ("fwd2_vis_mono_s1", "new camera student, one network (baseline)", ""),
        ("fwd_vis_gated_s1", "first student, two models + gates, flawed table detector", ""),
        ("fwd_vis_mono_s1", "first student, one network, flawed table detector", ""),
        ("cam_vis_gated_s1", "camera v1 student (old, own stow / driving)", "_obstonly")]
CONDS = [("nominal", 0, "s2026_cam-nominal_best_fwd-o0"), ("nominal", 3, "s2026_cam-nominal_best_fwd-o3"),
         ("DR", 0, "s2026_cam-dr_physdr_best_fwd-o0"), ("DR", 3, "s2026_cam-dr_physdr_best_fwd-o3")]


def load(name, tag):
    p = out_dir(name) / f"camtest_{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def pct(x):
    return "-" if x is None else f"{100 * x:.0f} %"


def build():
    lines, data = [], {}
    for cond, obst, tag in CONDS:
        lines += [f"### {cond}, {obst} obstacles", "",
                  "| policy | success | 95 % CI | McNemar vs student n01/n10, p | table coll. | obstacle coll. | fell / tipped "
                  "| timeout | arm active in far | base active in near | bottle in view (approach / far / gray) "
                  "| camera-first distance | max bumper-first speed (m/s) | motion quality |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        ref = load(STUDENT, tag)
        for name, label, suf in ROWS:
            m = load(name, tag + suf)
            if m is None:
                lines.append(f"| {label} | not run | | | | | | | | | | | | |")
                continue
            data[f"{cond}_o{obst}_{name}"] = {k: v for k, v in m.items() if not k.startswith("per_episode")}
            mc = ""
            if ref is not None and name != STUDENT and not suf:
                n01, n10, p = mcnemar_exact(ref["per_episode_success"], m["per_episode_success"])
                mc = f"{n01}/{n10}, p = {p:.2g}"
            elif suf:
                mc = "unpaired"
            s = m.get("safety", {})
            mq = m.get("mq_scores", {}).get("composite")
            lines.append(
                f"| {label} | {m['success']}/{m['n']} = {m['success_rate']:.3f} | {m['ci95'][0]:.3f}-{m['ci95'][1]:.3f} | "
                f"{mc} | {m['collision']} | {m.get('obstacle_collision', 0)} | {m['fell_or_tipped']} | {m['timeout']} | "
                f"{m['arm_active_in_far_true']:.3f} | {m['base_active_in_near_true']:.3f} | "
                f"{pct(s.get('bottle_in_view_approach'))} / {pct(s.get('bottle_in_view_far'))} / "
                f"{pct(s.get('bottle_in_view_gray'))} | {pct(s.get('camera_first_dist_frac'))} | "
                f"{s.get('bumper_first_speed_max', float('nan')):.3f} | {'-' if mq is None else f'{mq:.0f}'} |")
        lines.append("")
    return "\n".join(lines), data


def teacher_curves(out: Path):
    """Validation success and collisions (256 layouts, seed 777, 0-4 obstacles) of the two camera-forward teachers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [("fwd_two_gated_s1", "teacher v1: obstacle slots only", "#2a78d6"),
            (TEACHER, "teacher v2: + privileged route", "#eb6834")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), facecolor="#fcfcfb")
    for run, label, col in runs:
        p = ROOT / "runs" / run / "log.jsonl"
        if not p.exists():
            continue
        pts = [json.loads(l) for l in p.read_text().splitlines() if '"val"' in l]
        x = [d["env_steps"] / 1e6 for d in pts]
        succ = [d["val"]["success_rate"] for d in pts]
        coll = [(d["val"]["collision"] + d["val"].get("obstacle_collision", 0)) / d["val"]["n"] for d in pts]
        for ax, y in zip(axs, (succ, coll)):
            ax.plot(x, y, color=col, lw=2, marker="o", ms=3)
            ax.annotate(label, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8,
                        color="#3d3d3a", va="center")
    for ax, t in zip(axs, ("validation success", "validation collisions (table + obstacle), share of episodes")):
        ax.set_facecolor("#fcfcfb")
        ax.set_title(t, fontsize=10, color="#3d3d3a", loc="left")
        ax.set_xlabel("environment steps (M); 0 = after BC pre-training", fontsize=9, color="#6b6a65")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, 21)
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#c3c2b7")
        ax.tick_params(colors="#6b6a65", labelsize=8)
    axs[0].axhline(0.85, color="#9b9a94", lw=1, ls="--")
    axs[0].text(0.3, 0.86, "stop rule 0.85", fontsize=8, color="#6b6a65")
    fig.tight_layout()
    fig.savefig(out / "teacher_curves.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "camfwd"))
    a = ap.parse_args()
    md, data = build()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text("# Camera-forward phase: test results (seed 2026, 512 episodes)\n\n"
                                    "Generated by `scripts/py.sh -m cmrl.camfwd_report`.\n\n" + md)
    (out / "results.json").write_text(json.dumps(data, indent=1))
    teacher_curves(out)
    print(md)


if __name__ == "__main__":
    main()
