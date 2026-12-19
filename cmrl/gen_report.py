"""Results of the generalisation phase from the saved evaluation files (cmrl.gen_evaluate): per-family tables with
Wilson 95 % CIs, exact McNemar tests on the paired per-episode outcomes (every policy runs on the same 512 test
layouts per family, seed 2026), the obstacle-contact diagnosis, motion quality, the camera-DR rows and the
learning curves.

    scripts/py.sh -m cmrl.gen_report [--ref gen_gmap_gated_s1] [--extra RUN:label ...] [--out docs/results/gen]

Writes results.md, results.json and learning_curves.png to --out. Rows whose files do not exist are listed as
"not evaluated". Navigation first (the user's priority): reached the near zone, contacts, heading / route measures;
success (grasp + 2 s hold) second.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scipy.stats import binomtest

from .evaluate import mcnemar_exact
from .gen_evaluate import ALL_FAMILIES, HIT_MOTIONS, HIT_PARTS, HIT_ZONES, split_name
from .scene import ROOT
from .train import wilson

HELDOUT = [f for f in ALL_FAMILIES if f != "train"]
FAMILY_TEXT = {
    "train": "training distribution (rect / round tables 0.42-0.55 m, 0-5 obstacles of 8 kinds, walls in 70 %)",
    "ho_desk": "held-out narrow desk 1.6 x 0.45 m", "ho_oval": "held-out oval (stadium) table",
    "ho_h040": "held-out table height 0.40 m", "ho_h057": "held-out table height 0.57 m (bottle 5-10 cm from the edge)",
    "ho_shapes": "held-out obstacle kinds (L-sofa, tripod, partition), 2-4 obstacles",
    "ho_dense": "held-out 7 obstacles, 0.65 m gaps", "ho_narrow": "held-out narrow room (3.0-3.4 m wide)",
    "ho_far": "held-out start on the far side of the table (route around the table)"}
ROWS = [
    ("expert_full", "expert, full map (privileged)"),
    ("expert", "expert, seen obstacles only (privileged)"),
    ("gen_teacher_s1", "teacher (privileged state + route on the seen-obstacle map)"),
    ("gen_gmap_gated_s1", "**main student, seed 1** (depth + map + route, two models + gates)"),
    ("gen_gmap_gated_s1c", "main s1 + 6M continued DAgger (control)"),
    ("gen_gmap_gated_s1c@last", "main s1 + 6M continued DAgger (control), final checkpoint instead of best"),
    ("gen_gmap_gated_s1p", "main s1 + 6M continued DAgger, failure-weighted layouts + error-prioritised samples"),
    ("gen_gmap_gated_s1p@last", "as above, final checkpoint instead of best"),
    ("gen_gmap_gated_s2", "main student, seed 2"),
    ("gen_gmap_gated_s2@last", "main student, seed 2, final checkpoint (evaluated when it is not the best)"),
    ("gen_gmap_gated_s1+stop", "main student s1 + depth safety stop (separate row)"),
    ("gen_gmap_gated_s1+acc", "main student s1 + bottle-acquisition pool (perception switch, no retraining)"),
    ("gen_gnoroute_gated_s1", "ablation: map crop, no route"),
    ("gen_gnoroute_gated_s1@last", "ablation: map crop, no route, final checkpoint"),
    ("gen_gold_gated_s1", "previous single-frame design, retrained on the new scenes"),
    ("gen_gold_gated_s1@last", "previous single-frame design, retrained, final checkpoint"),
    ("gen_gmap_mono_s1", "one network (map + route, no gates)"),
    ("gen_gmap_mono_s1@last", "one network, final checkpoint"),
    ("old:fwd2_vis_gated_s1", "previous export fwd2_vis_gated_s1, zero-shot"),
]


def result_path(name, family, cam="nominal", ckpt="best", seed=2026):
    """Result file of a report row; 'RUN@last' = the run's final checkpoint instead of its best."""
    if "@" in name:
        name, ckpt = name.split("@", 1)
    base, acc, stop = split_name(name)
    d = ROOT / "runs" / ("gen_eval/" + base.replace(":", "_") if base.startswith(("expert", "old:")) else base)
    return d / (f"gentest_{family}_s{seed}_cam-{cam}_{ckpt}" + ("_acc" if acc else "") + ("_stop" if stop else "")
                + ".json")


def load(name, family, cam="nominal"):
    p = result_path(name, family, cam)
    return json.loads(p.read_text()) if p.exists() else None


def ci(k, n):
    lo, hi = wilson(k, n)
    return f"{lo:.3f}-{hi:.3f}"


def f1(x, fmt="{:.2f}"):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def mc(a, b, key):
    """McNemar of row b against reference a on per-episode `key` (n01 = b better, n10 = a better)."""
    if a is None or b is None or key not in a["per_episode"] or key not in b["per_episode"]:
        return None
    pa, pb = a["per_episode"][key], b["per_episode"][key]
    if len(pa) != len(pb):
        return None
    n01, n10, p = mcnemar_exact(pa, pb)
    return {"ref_only": n10, "row_only": n01, "p": p}


def mc_txt(r):
    return "-" if r is None else f"{r['row_only']}/{r['ref_only']}, p={r['p']:.2g}"


def contacts(m):
    return m["obstacle_collision"]


def pool(ms):
    """Sum of counts over families (same n each)."""
    ms = [m for m in ms if m is not None]
    if not ms:
        return None
    n = sum(m["n"] for m in ms)
    keys = ["success", "reached_near", "obstacle_collision", "wall_collision", "table_collision", "fell_or_tipped",
            "timeout"]
    out = {k: sum(m[k] for m in ms) for k in keys}
    out["n"] = n
    out["families"] = len(ms)
    return out


def family_table(rows, data, fam, ref):
    L = [f"#### {fam}: {FAMILY_TEXT.get(fam, '')}", "",
         "| policy | reached near zone | 95 % CI | vs main s1: row only / main only, p | obstacle contacts (walls) | "
         "table coll. | fell | timeout | heading err. (deg) | wrong-way steps | route eff. (median) | progress | "
         "camera-first | success | 95 % CI | vs main s1 (success) | MQ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    r0 = data.get(ref, {}).get(fam)
    for name, label in rows:
        m = data.get(name, {}).get(fam)
        if m is None:
            L.append(f"| {label} | not evaluated |" + " |" * 15)
            continue
        n = m["n"]
        is_ref = name == ref
        L.append(f"| {label} | {m['reached_near']}/{n} = {m['reached_near'] / n:.3f} | {ci(m['reached_near'], n)} | "
                 f"{'(reference)' if is_ref else mc_txt(mc(r0, m, 'reached_near'))} | "
                 f"{m['obstacle_collision']} ({m['wall_collision']}) | {m['table_collision']} | {m['fell_or_tipped']} | "
                 f"{m['timeout']} | {m['heading_err_deg_mean']:.1f} | {m['wrong_way_frac']:.3f} | "
                 f"{f1(m['route_efficiency_median'])} | {m['progress_mean']:.3f} | {100 * m['camera_first_dist_frac']:.1f} % | "
                 f"{m['success']}/{n} = {m['success'] / n:.3f} | {ci(m['success'], n)} | "
                 f"{'(reference)' if is_ref else mc_txt(mc(r0, m, 'success'))} | "
                 f"{f1(m.get('mq_scores', {}).get('composite'), '{:.0f}')} |")
    return L


def overview(rows, data, key, title, rate=True):
    fams = ALL_FAMILIES
    L = [f"**{title}**", "", "| policy | " + " | ".join(fams) + " | held-out pooled |",
         "|---|" + "---|" * (len(fams) + 1)]
    for name, label in rows:
        d = data.get(name, {})
        if not d:
            continue
        cells = []
        for f in fams:
            m = d.get(f)
            if m is None:
                cells.append("-")
            else:
                cells.append(f"{m[key] / m['n']:.3f}" if rate else f"{m[key]}")
        p = pool([d.get(f) for f in HELDOUT])
        if p is None:
            cells.append("-")
        else:
            tag = "" if p["families"] == len(HELDOUT) else f" ({p['families']}/8 fam.)"
            cells.append((f"{p[key] / p['n']:.3f} [{ci(p[key], p['n'])}]" if rate else f"{p[key]}/{p['n']}") + tag)
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    return L


def summary_table(rows, data, ref):
    """One line per row over all evaluated families (paired layouts): navigation first, success last."""
    L = ["| policy | families | reached near zone | held-out pooled [95 % CI] | obstacle / wall contacts | "
         "table coll. | heading err. (deg) | wrong-way | long detours | success | reached vs main (row / main only, p) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, label in rows:
        d = data.get(name, {})
        if not d:
            continue
        ms = list(d.values())
        n = sum(m["n"] for m in ms)
        r = sum(m["reached_near"] for m in ms)
        h = pool([d.get(f) for f in HELDOUT])
        det = (sum(int(np.sum((~np.array(m["per_episode"]["reached_near"], bool))
                              & (np.array(m["per_episode"]["path_m"], float) >= 3.0))) for m in ms)
               if all("path_m" in m["per_episode"] for m in ms) else "-")
        if name != ref and data.get(ref):
            a = b = 0
            for f, m in d.items():
                x = mc(data[ref].get(f), m, "reached_near")
                if x is not None:
                    a, b = a + x["row_only"], b + x["ref_only"]
            pv = binomtest(a, a + b, 0.5).pvalue if a + b else None
            vs = "-" if pv is None else f"{a} / {b}, p" + (f"={pv:.2g}" if pv > 0 else " < 1e-300")
        else:
            vs = "(main)" if name == ref else "-"
        if h is None:
            hcell = "-"
        else:
            lo, hi = wilson(h["reached_near"], h["n"])
            hcell = f"{h['reached_near'] / h['n']:.1%} [{100 * lo:.1f}-{100 * hi:.1f}]"
        L.append(f"| {label} | {len(d)} | {r / n:.1%} ({r}/{n}) | {hcell} | "
                 f"{sum(m['obstacle_collision'] for m in ms)} | {sum(m['table_collision'] for m in ms)} | "
                 f"{np.mean([m['heading_err_deg_mean'] for m in ms]):.1f} | "
                 f"{np.mean([m['wrong_way_frac'] for m in ms]):.1%} | {det} | "
                 f"{sum(m['success'] for m in ms) / n:.1%} | {vs} |")
    return L


def hit_table(rows, data):
    L = ["| policy | contacts | far / gray / near zone | seen by the ZED before | base / arm | camera-first / "
         "bumper-first / turn-stop | tall obstacle | wall |", "|---|---|---|---|---|---|---|---|"]
    for name, label in rows:
        d = data.get(name, {})
        hs = [m.get("obstacle_hits") for m in d.values() if m is not None and m.get("obstacle_hits")]
        if not hs:
            continue
        s = lambda k, sub=None: sum((h[k][sub] if sub else h[k]) for h in hs)
        nfam = len(hs)
        L.append(f"| {label} ({nfam} fam.) | {s('n')} | " + " / ".join(str(s('zone', z)) for z in HIT_ZONES) +
                 f" | {s('seen_before')} | " + " / ".join(str(s('part', p)) for p in HIT_PARTS) + " | " +
                 " / ".join(str(s('motion', mo)) for mo in HIT_MOTIONS) + f" | {s('tall')} | {s('wall')} |")
    return L


def mq_table(rows, data):
    L = ["| policy | composite | smoothness | grasp | coordination | arm moving in far | base moving in near | "
         "grasp error (mm) |", "|---|---|---|---|---|---|---|---|"]
    for name, label in rows:
        d = data.get(name, {})
        ms = [m for m in d.values() if m is not None and "mq_scores" in m]
        if not ms:
            continue
        mean = lambda f: float(np.nanmean([f(m) for m in ms]))
        g = lambda k: (lambda m: m["mq"][k]["mean"] if k in m["mq"] else np.nan)
        L.append(f"| {label} ({len(ms)} fam.) | {mean(lambda m: m['mq_scores']['composite']):.0f} | "
                 + " | ".join(f"{mean(lambda m, c=c: m['mq_scores']['category'][c]):.0f}"
                              for c in ("smoothness", "grasp", "coordination"))
                 + f" | {mean(g('arm_move_far')):.3f} | {mean(g('base_move_near')):.3f} | {mean(g('grasp_err_mm')):.1f} |")
    return L


def dr_table(name, label, data_nom):
    L = ["| family | camera | reached near zone | 95 % CI | obstacle contacts (walls) | table coll. | success | 95 % CI | "
         "nominal vs DR (reached): nominal only / DR only, p |", "|---|---|---|---|---|---|---|---|---|"]
    any_ = False
    for f in ALL_FAMILIES:
        mdr = load(name, f, "dr")
        if mdr is None:
            continue
        any_ = True
        mn = data_nom.get(name, {}).get(f)
        for cam, m in (("nominal", mn), ("DR", mdr)):
            if m is None:
                continue
            n = m["n"]
            r = mc(mn, mdr, "reached_near") if cam == "DR" else None
            L.append(f"| {f} | {cam} | {m['reached_near']}/{n} = {m['reached_near'] / n:.3f} | {ci(m['reached_near'], n)} | "
                     f"{m['obstacle_collision']} ({m['wall_collision']}) | {m['table_collision']} | "
                     f"{m['success']}/{n} = {m['success'] / n:.3f} | {ci(m['success'], n)} | "
                     + ("-" if r is None else f"{r['ref_only']}/{r['row_only']}, p={r['p']:.2g}") + " |")
    return L if any_ else []


# ---------------------------------------------------------------------------------------------- learning curves
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def curves(out: Path, students, teacher="gen_teacher_s1"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid, surf = "#3d3d3a", "#6b6a65", "#e6e5e0", "#fcfcfb"
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8), facecolor=surf)

    def style(ax, title, xlabel):
        ax.set_facecolor(surf)
        ax.set_title(title, fontsize=9.5, color=ink, loc="left")
        ax.set_xlabel(xlabel, fontsize=8.5, color=muted)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=grid, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#c3c2b7")
        ax.tick_params(colors=muted, labelsize=8)

    p = ROOT / "runs" / teacher / "log.jsonl"
    if p.exists():
        pts = [json.loads(l) for l in p.read_text().splitlines() if '"val"' in l]
        x = [d["env_steps"] / 1e6 for d in pts]
        ax = axs[0]
        for y, lab, col in (([d["val"]["success_rate"] for d in pts], "success", PAL[0]),
                            ([(d["val"]["collision"] + d["val"].get("obstacle_collision", 0)) / d["val"]["n"] for d in pts],
                             "table + obstacle collisions", PAL[1])):
            ax.plot(x, y, color=col, lw=2, marker="o", ms=3, label=lab)
        ax.axhline(0.90, color="#9b9a94", lw=1, ls="--")
        ax.text(0.2, 0.915, "stop rule 0.90", fontsize=7.5, color=muted)
        ax.legend(fontsize=7.5, frameon=False, loc="center right")
        style(ax, f"teacher {teacher}: validation (256 layouts, seed 777)",
              "environment steps (M); first point = after BC pre-training")
    keys = [("reached_near", "students: validation reached near zone"),
            ("coll", "students: validation contacts (obstacle + table), share"),
            ("success", "students: validation success")]
    for j, (key, title) in enumerate(keys):
        ax = axs[j + 1]
        for i, (run, lab) in enumerate(students):
            p = ROOT / "runs" / run / "log.jsonl"
            if not p.exists():
                continue
            pts = [json.loads(l) for l in p.read_text().splitlines() if '"val"' in l]
            if not pts:
                continue
            off, init = 0.0, None             # a fine-tune (config "init") continues its init run: plot after it
            cfg = ROOT / "runs" / run / "config.yaml"
            if cfg.exists():
                import yaml
                init = (yaml.safe_load(cfg.read_text()) or {}).get("init")
                ip = ROOT / "runs" / str(init) / "log.jsonl"
                if init and ip.exists():
                    ipts = [json.loads(l) for l in ip.read_text().splitlines() if '"val"' in l]
                    off = ipts[-1]["env_steps"] / 1e6 if ipts else 0.0
            if init:
                lab = f"{lab} (continues {str(init).replace('gen_', '')})"
            x = [off + d["env_steps"] / 1e6 for d in pts]
            if key == "coll":
                y = [(d["val"]["obstacle_collision"] + d["val"]["table_collision"]) / d["val"]["n"] for d in pts]
            else:
                y = [d["val"][key] / d["val"]["n"] for d in pts]
            ax.plot(x, y, color=PAL[i % len(PAL)], lw=2, marker="o", ms=3, label=lab)
        style(ax, title, "environment steps (M)")
        if key == "coll":
            ax.set_ylim(0, 0.5)
        if j == 0 and ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- main
def build(ref="gen_gmap_gated_s1", extra=(), out=ROOT / "docs" / "results" / "gen"):
    rows = list(ROWS) + [tuple(e.split(":", 1)) if ":" in e and not e.startswith("old:") else (e, e) for e in extra]
    data = {name: {f: load(name, f) for f in ALL_FAMILIES} for name, _ in rows}
    data = {k: {f: m for f, m in v.items() if m is not None} for k, v in data.items()}
    out.mkdir(parents=True, exist_ok=True)
    L = ["# Generalisation phase: results", "",
         "Test split: seed 2026, 512 visible-start layouts per family, identical layouts for every policy (paired). "
         "Nominal camera unless stated. Generated by `scripts/py.sh -m cmrl.gen_report` from "
         "`runs/<RUN>/gentest_<family>_s2026_cam-<cam>_<best|last>[_acc][_stop].json` (expert rows: `runs/gen_eval/`; "
         "`RUN@last` = the run's final checkpoint, otherwise the checkpoint with the best validation score).", "",
         "Navigation measures (primary): *reached near zone* = the bottle entered the arm's reach band (true distance "
         "<= 6 mm) at least once; *obstacle contacts* = any robot-obstacle or robot-wall contact (absorbing failure; "
         "walls in brackets); *table coll.* = chassis-table overlap or 5 arm strikes; *heading err.* = mean angle "
         "between the base's motion and the direction to the full-knowledge planner's carrot (far zone, moving, before "
         "the near zone); *wrong-way* = share of those steps with error > 45 deg; *route eff.* = (shortest route on "
         "the true geometry + 0.45 m pre-dock leg) / path driven until the near zone (episodes that reached it; can "
         "exceed 1 because the near zone starts before the dock); *progress* = share of the start's cost-to-go "
         "removed; *camera-first* = share of the path driven along the ZED direction. Secondary: success (grasp + "
         "2 s hold), MQ = motion-quality composite (cmrl.motion_quality, references of the earlier phases; 100 = "
         "phase-1 expert). McNemar: exact two-sided test on the paired per-episode outcomes against the main "
         "student seed 1; 'row only / main only' = episodes where only this row / only the main student reached "
         "the near zone (or succeeded).", ""]
    L += ["## Summary (all evaluated families pooled, nominal camera)", "",
          "Long detours = not reached with >= 3 m driven; heading error / wrong-way = mean over the families; "
          "McNemar pooled over the families (exact binomial on the discordant episodes).", ""]
    L += summary_table(rows, data, ref)
    L += ["", "## Overview", ""]
    L += overview(rows, data, "reached_near", "Reached the near zone (rate; pooled held-out with Wilson 95 % CI)")
    L += [""] + overview(rows, data, "obstacle_collision", "Obstacle / wall contacts (count of 512; pooled: of 4096)",
                         rate=False)
    L += [""] + overview(rows, data, "table_collision", "Table collisions (count of 512)", rate=False)
    L += [""] + overview(rows, data, "success", "Success, grasp + 2 s hold (rate)")
    L += ["", "## Obstacle-contact diagnosis (pooled over the evaluated families)", "",
          "At the first contact of each episode: zone by the true distance; whether the obstacle had been rendered in "
          "the ZED view within the 4 m map range before (then its visible faces are in the depth maps); base = the "
          "base's footprint circle (0.234 m) within 2 cm of the obstacle's footprint rectangle, else arm (the stowed "
          "arm reaches 0.447 m); the commanded base motion at that step.", ""]
    L += hit_table(rows, data)
    L += ["", "## Motion quality (mean over the evaluated families; secondary)", ""]
    L += mq_table(rows, data)
    first = True
    for name, label in rows:
        dr = dr_table(name, label, data)
        if not dr:
            continue
        if first:
            L += ["", "## Camera domain randomisation", "",
                  "`--cam dr`: the camera noise / calibration / latency randomisation of configs/camera.yaml (physics "
                  "nominal), on the families evaluated so; McNemar between the same row's nominal and DR outcomes."]
            first = False
        L += ["", f"**{label.replace('**', '')}** (`{name}`)", ""] + dr
    L += ["", "## Per family", ""]
    for f in ALL_FAMILIES:
        L += family_table(rows, data, f, ref) + [""]
    L += ["## Learning curves", "", "![learning curves](learning_curves.png)", ""]
    (out / "results.md").write_text("\n".join(L))
    js = {"ref": ref, "rows": {name: {"label": label, "families": {
        f: {k: v for k, v in m.items() if k not in ("per_episode",)} for f, m in data.get(name, {}).items()},
        "pooled_heldout": pool([data.get(name, {}).get(f) for f in HELDOUT])} for name, label in rows},
        "mcnemar_vs_ref": {name: {f: {"reached_near": mc(data.get(ref, {}).get(f), m, "reached_near"),
                                      "success": mc(data.get(ref, {}).get(f), m, "success")}
                                  for f, m in data.get(name, {}).items()} for name, _ in rows if name != ref}}
    (out / "results.json").write_text(json.dumps(js, indent=1))
    students = [(r, r.replace("gen_", "")) for r, _ in rows if (ROOT / "runs" / r / "kind.json").exists()]
    curves(out, students)
    return out / "results.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="gen_gmap_gated_s1")
    ap.add_argument("--extra", nargs="*", default=[], help="further rows RUN[:label]")
    ap.add_argument("--out", default=str(ROOT / "docs" / "results" / "gen"))
    a = ap.parse_args()
    print(build(a.ref, a.extra, Path(a.out)))


if __name__ == "__main__":
    main()
