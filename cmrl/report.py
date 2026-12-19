"""Aggregate runs into learning curves and a results table.

    scripts/py.sh -m cmrl.report --prefix main [--tag s2026_dtdefault_best] [--ref two_gated] [--out docs/results]
                                 [--min-success 0.9] [--extra deploy_two_gated_dr_s1 expert]

Runs are named <prefix>_<arch>_s<seed>. Curves: validation success vs environment steps, mean +- std over seeds.
Table: test success per method (mean +- std over seeds, pooled Wilson CI), collisions, falls, timeouts, time to
success, zone-violation and gray-zone metrics, and a pooled exact McNemar test against the reference method
(episodes paired by layout and seed).
Scorecard (smooth_<tag>.md): success only has to clear a bar (--min-success); methods are then compared on
smoothness, payload handling, tracking, safety margin and policy sensitivity (cmrl.metrics), mean over seeds of the
per-run medians over successful episodes.
Robustness (robustness.png, robustness.md): success vs each sim-to-real perturbation (cmrl.evaluate --sweep), mean
over the seeds that have a sweep, plus the extra runs (--extra, e.g. the DR-trained deployable policy and the
expert); the table gives the range around nominal over which success stays within 10 points of nominal.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .evaluate import mcnemar_exact
from .scene import ROOT
from .train import wilson

ORDER = ["two_gated", "two_learned", "two_hardgray", "two_hard", "two", "mono_gated", "mono", "bc", "expert"]
LABEL = {"two_gated": "two models, smooth gates (method)", "two_learned": "two models, learned gates",
         "two_hardgray": "two models, step gates + gray zone", "two_hard": "two models, hard switch (no gray zone)",
         "two": "two models, no gates", "mono_gated": "one network, smooth gates", "mono": "one network (whole-body)"}


def collect(prefix):
    runs = defaultdict(dict)
    for d in sorted((ROOT / "runs").glob(f"{prefix}_*_s*")):
        m = re.match(rf"{re.escape(prefix)}_(.+)_s(\d+)$", d.name)
        if m and d.is_dir():
            runs[m.group(1)][int(m.group(2))] = d
    return runs


def curves(runs, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for arch in [a for a in ORDER if a in runs]:
        series = []
        for seed, d in runs[arch].items():
            pts = [(r["env_steps"], r["val"]["success_rate"]) for r in map(json.loads, (d / "log.jsonl").read_text().splitlines())
                   if "val" in r]
            if pts:
                series.append(np.array(pts))
        if not series:
            continue
        grid = np.unique(np.concatenate([s[:, 0] for s in series]))
        ys = np.array([np.interp(grid, s[:, 0], s[:, 1], right=np.nan) for s in series])
        mu, sd = np.nanmean(ys, 0), np.nanstd(ys, 0)
        ax.plot(grid / 1e6, mu, label=f"{LABEL.get(arch, arch)} (n={len(series)})")
        ax.fill_between(grid / 1e6, mu - sd, mu + sd, alpha=0.15)
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("validation success (256 layouts)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "learning_curves.png", dpi=150)
    return out / "learning_curves.png"


def table(runs, tag, ref, out: Path):
    res = {}
    for arch, seeds in runs.items():
        rows = []
        for seed, d in sorted(seeds.items()):
            f = d / f"test_{tag}.json"
            if f.exists():
                rows.append(json.loads(f.read_text()))
        if rows:
            res[arch] = rows
    lines = [f"Test split `{tag}`. Success: mean ± std over seeds; CI: pooled Wilson 95 %. McNemar: pooled exact test "
             f"vs `{ref}` (n01 = only {ref} fails, n10 = only {ref} succeeds).", "",
             "| method | seeds | success | pooled CI | collisions | fell/tipped | timeouts | t_success (s) | both active | base in near | arm in far | McNemar |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    refv = np.concatenate([r["per_episode_success"] for r in res[ref]]) if ref in res else None
    for arch in [a for a in ORDER if a in res]:
        rows = res[arch]
        sr = np.array([r["success_rate"] for r in rows])
        k, n = sum(r["success"] for r in rows), sum(r["n"] for r in rows)
        ci = wilson(k, n)
        mean = lambda key: np.mean([r[key] for r in rows if r.get(key) is not None]) if any(r.get(key) is not None for r in rows) else float("nan")
        mc = "–"
        if refv is not None and arch != ref:
            v = np.concatenate([r["per_episode_success"] for r in rows])
            if len(v) == len(refv):
                n01, n10, p = mcnemar_exact(refv, v)
                mc = f"{n01}/{n10}, p={p:.2g}"
        lines.append(f"| {LABEL.get(arch, arch)} | {len(rows)} | {sr.mean():.3f} ± {sr.std():.3f} | {ci[0]:.3f}–{ci[1]:.3f} | "
                     f"{mean('collision'):.1f} | {mean('fell_or_tipped'):.1f} | {mean('timeout'):.1f} | {mean('time_to_success_s'):.1f} | "
                     f"{mean('both_active_frac'):.3f} | {mean('base_active_in_near_frac'):.3f} | {mean('arm_active_in_far_frac'):.3f} | {mc} |")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"table_{tag}.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


SMOOTH_COLS = [("caps_sm_base", "Sm base ↓", 4), ("caps_sm_arm", "Sm arm ↓", 4), ("hf_frac_arm", "HF arm ↓", 3),
               ("sat_base", "sat base ↓", 3), ("sat_arm", "sat arm ↓", 3), ("slew_frac", "slew-limited ↓", 3),
               ("sparc_tcp", "SPARC tcp ↑", 2), ("sparc_base", "SPARC base ↑", 2), ("ldlj_tcp", "LDLJ tcp ↑", 1),
               ("rev_arm", "arm rev/s ↓", 2), ("rev_base_w", "yaw rev/s ↓", 2), ("acc_arm_p99", "arm acc p99 ↓", 2),
               ("zone_switches", "zone switches ↓", 1), ("hold_tilt_max", "hold tilt max ° ↓", 1),
               ("hold_angvel_rms", "bottle ω rms ↓", 3), ("grip_force_cv", "grip CV ↓", 3),
               ("track_arm_mean", "arm track err ↓", 3), ("min_clearance", "min clearance m ↑", 3),
               ("v_near_table", "v near table ↓", 3)]


def smooth_table(runs, tag, out: Path, min_success: float):
    res = {}
    for arch, seeds in runs.items():
        rows = [json.loads((d / f"test_{tag}.json").read_text()) for _, d in sorted(seeds.items())
                if (d / f"test_{tag}.json").exists()]
        rows = [r for r in rows if "smooth_success" in r]
        if rows:
            res[arch] = rows
    if not res:
        return ""
    lines = [f"Test split `{tag}`. Success bar: {min_success:.2f}. Smoothness etc.: per run the median over successful "
             "episodes, then mean over seeds (cmrl.metrics). Lipschitz: mean local Lipschitz constant of the policy "
             "at eps = 0.01 (normalised inputs). ↓ lower is better, ↑ higher is better.", "",
             "| method | seeds | success | passes bar | " + " | ".join(c[1] for c in SMOOTH_COLS) + " | Lipschitz ↓ |",
             "|---|---|---|---|" + "---|" * (len(SMOOTH_COLS) + 1)]
    for arch in [a for a in ORDER if a in res] + [a for a in res if a not in ORDER]:
        rows = res[arch]
        sr = float(np.mean([r["success_rate"] for r in rows]))
        cells = []
        for k, _, dp in SMOOTH_COLS:
            v = [r["smooth_success"][k]["median"] for r in rows if k in r["smooth_success"]]
            cells.append(f"{np.mean(v):.{dp}f}" if v else "–")
        lip = [r["sensitivity"]["lip_eps0.01"]["mean"] for r in rows if "sensitivity" in r]
        lip_s = f"{np.mean(lip):.2f}" if lip else "–"
        lines.append(f"| {LABEL.get(arch, arch)} | {len(rows)} | {sr:.3f} | {'yes' if sr >= min_success else 'no'} | "
                     + " | ".join(cells) + f" | {lip_s} |")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"smooth_{tag}.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


# fixed colour per method (colour follows the method, never its rank); markers as secondary encoding
SERIES = {"two_gated": ("#2a78d6", "o"), "two_learned": ("#eb6834", "s"), "two_hardgray": ("#1baf7a", "^"),
          "two_hard": ("#eda100", "v"), "two": ("#e87ba4", "D"), "mono_gated": ("#008300", "P"),
          "mono": ("#6250d6", "X"), "deploy_two_gated_dr_s1": ("#e34948", "*")}
EXTRA_LABEL = {"deploy_two_gated_dr_s1": "method trained with DR (deployable)", "expert": "privileged expert"}
SWEEP_UNITS = {"latency_ticks": "command delay (ticks of 100 ms)", "obj_pos_noise": "bottle position noise (m)",
               "obj_pos_bias": "bottle position bias bound (m)", "object_mass": "bottle mass scale",
               "object_friction": "bottle friction", "arm_gain": "servo gain scale", "damping": "joint damping scale",
               "substep_jitter": "control period jitter (±fraction)", "encoder_quant": "encoder resolution (rad)",
               "servo_deadband": "servo deadband (rad)", "base_vel_noise": "odometry noise (fraction of max)",
               "obs_noise": "observation noise (std)"}


def tolerated(pts, nominal, drop=0.10):
    """Values around nominal over which success stays >= nominal success - drop (contiguous from nominal)."""
    pts = sorted(pts, key=lambda p: p["value"])
    vals = [p["value"] for p in pts]
    if nominal not in vals:
        return None
    i0 = vals.index(nominal)
    bar = pts[i0]["success_rate"] - drop
    lo = i0
    while lo > 0 and pts[lo - 1]["success_rate"] >= bar:
        lo -= 1
    hi = i0
    while hi < len(pts) - 1 and pts[hi + 1]["success_rate"] >= bar:
        hi += 1
    return vals[lo], vals[hi], vals[0], vals[-1]


def sweep_data(runs, extra, tag):
    """{method: {factor: (nominal, [(value, mean success over seeds)])}}"""
    sources = {arch: list(seeds.values()) for arch, seeds in runs.items()}
    for e in extra:
        d = ROOT / "runs" / e
        if d.is_dir():
            sources[e] = [d]
    data = {}
    for meth, dirs in sources.items():
        per = defaultdict(list)
        for d in dirs:
            f = d / f"sweep_{tag}.json"
            if f.exists():
                for fac, r in json.loads(f.read_text()).items():
                    per[fac].append(r)
        if not per:
            continue
        data[meth] = {}
        for fac, rs in per.items():
            byv = defaultdict(list)
            for r in rs:
                for p in r["points"]:
                    byv[p["value"]].append(p["success_rate"])
            data[meth][fac] = (rs[0]["nominal"], len(rs), [{"value": v, "success_rate": float(np.mean(s))} for v, s in sorted(byv.items())])
    return data


def robustness(runs, extra, tag, out: Path):
    data = sweep_data(runs, extra, tag)
    if not data:
        return ""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    factors = [f for f in SWEEP_UNITS if any(f in v for v in data.values())]
    methods = [m for m in ORDER + list(extra) if m in data]
    ncol = 4
    nrow = math.ceil(len(factors) / ncol)
    H = 2.7 * nrow + 0.5
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, H), sharey=True, squeeze=False)
    ink, muted, grid = "#2b2b2a", "#6b6a63", "#e4e3de"
    for ax, fac in zip(axes.flat, factors):
        for m in methods:
            if fac not in data[m]:
                continue
            nominal, _, pts = data[m][fac]
            x = [p["value"] for p in pts]
            y = [p["success_rate"] for p in pts]
            if m == "expert":
                ax.plot(x, y, color=muted, lw=1.5, ls="--", marker="o", ms=5, mfc="white", label=EXTRA_LABEL[m], zorder=2)
            else:
                c, mk = SERIES.get(m, ("#6b6a63", "o"))
                ax.plot(x, y, color=c, lw=2, marker=mk, ms=7, mec="#fcfcfb", mew=1.5,
                        label=LABEL.get(m, EXTRA_LABEL.get(m, m)), zorder=3)
            ax.axvline(nominal, color=grid, lw=1, zorder=1)
            ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.set_title(SWEEP_UNITS[fac], fontsize=9, color=ink)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", color=grid, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8)
    for ax in axes.flat[len(factors):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("test success", fontsize=9, color=ink)
    h, l = axes.flat[0].get_legend_handles_labels()
    nleg = min(4, len(l))
    top = (0.25 + 0.2 * math.ceil(len(l) / nleg)) / H
    fig.legend(h, l, loc="upper center", ncol=nleg, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - top))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "robustness.png", dpi=150, facecolor="#fcfcfb")
    plt.close(fig)
    lines = [f"Sweeps `{tag}`: one perturbation at a time, everything else nominal (cmrl.evaluate --sweep). Cell: "
             "range of the perturbation over which success stays within 10 points of nominal (tested range in "
             "brackets), then success at the strongest perturbation tested. Mean over seeds with a sweep.", "",
             "| method | " + " | ".join(factors) + " |", "|---|" + "---|" * len(factors)]
    for m in methods:
        cells = []
        for fac in factors:
            if fac not in data[m]:
                cells.append("–")
                continue
            nominal, ns, pts = data[m][fac]
            t = tolerated(pts, nominal)
            worst = pts[-1] if abs(pts[-1]["value"] - nominal) >= abs(pts[0]["value"] - nominal) else pts[0]
            rng = f"{t[0]:g}–{t[1]:g} [{t[2]:g}–{t[3]:g}]" if t else "?"
            cells.append(f"{rng}; {worst['success_rate']:.2f} at {worst['value']:g}")
        lines.append(f"| {LABEL.get(m, EXTRA_LABEL.get(m, m))} | " + " | ".join(cells) + " |")
    (out / "robustness.md").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="main")
    ap.add_argument("--tag", default="s2026_dtdefault_best")
    ap.add_argument("--ref", default="two_gated")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results"))
    ap.add_argument("--min-success", type=float, default=0.9, help="success bar of the scorecard")
    ap.add_argument("--extra", nargs="*", default=["deploy_two_gated_dr_s1", "expert"], help="extra runs in the robustness plot")
    ap.add_argument("--sweep-tag", default="s2026_best")
    a = ap.parse_args()
    runs = collect(a.prefix)
    out = Path(a.out)
    print(curves(runs, out))
    print(table(runs, a.tag, a.ref, out))
    print(smooth_table(runs, a.tag, out, a.min_success))
    print(robustness(runs, a.extra, a.sweep_tag, out))


if __name__ == "__main__":
    main()
