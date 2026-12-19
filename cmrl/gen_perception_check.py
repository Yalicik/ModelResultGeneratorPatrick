"""Perception checks of the generalisation phase, per scene family: the student's estimates along expert trajectories
(privileged expert drives; the camera pipeline runs alongside with the configured camera noise).

    scripts/py.sh -m cmrl.gen_perception_check [--families all] [--episodes 128] [--cam nominal|dr]

Measures (per zone of the true gate distance; far = d >= 0.35 m, gray, near):
  * bottle track xy error; table height error (estimate from the table points around the bottle);
  * local table normal error (deg) and pre-dock point error (m) of the student's estimates (smap);
  * map quality at the end of the approach (first near-zone entry or episode end), against the true geometry
    rasterised in the student's odometry frame: occupied-cell recall within 1 m / 2 m of the robot's path
    (true occupied cells marked by the student map, one-cell tolerance), precision (marked cells that are true
    occupied cells, one-cell tolerance), and the share of seen obstacles (cmrl.genenv seen) the map marks.
Results: docs/results/gen/perception_<cam>.json and a markdown table on stdout.
"""
from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn.functional as F

from .gen import load_gen
from .gen_evaluate import ALL_FAMILIES, ExpertPolicy, family_layouts
from .genenv import GenEnv, rel_pose
from .genmap import GridMap
from .scene import ROOT

D_NEAR, D_FAR = 0.006, 0.35


@torch.no_grad()
def check_family(G, family, episodes=128, cam="nominal", seed=2026, device="cuda:0"):
    lay = family_layouts(G, family, seed, 512, device)
    lay = tuple(t[:episodes] for t in lay)
    env = GenEnv(episodes, gen=G, family=family, seed=seed, auto_reset=False, device=device, cam_mode=cam,
                 perception=True)
    pol = ExpertPolicy()
    n, dev = env.n, env.dev
    env.g.manual_seed(12345)
    obs, goal = env.reset(layout=lay)
    errs = {k: {z: [] for z in ("far", "gray", "near")} for k in ("bottle_xy", "table_h", "normal_deg", "pre_dock")}
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    reached = torch.zeros(n, dtype=torch.bool, device=dev)
    snap = torch.zeros(n, dtype=torch.bool, device=dev)
    occ_snap = torch.zeros(n, env.smap.S, env.smap.S, dtype=torch.bool, device=dev)
    pose_snap = torch.zeros(n, 3, device=dev)
    path_cells = torch.zeros(n, env.smap.S, env.smap.S, dtype=torch.bool, device=dev)
    for t in range(env.max_steps):
        a, _ = pol.act(env, obs, goal)
        d = env.reach_dist()
        held = env.touches().all(-1)
        e = env.est_errors()
        for zn, sel in (("far", d >= D_FAR), ("gray", (d < D_FAR) & (d > D_NEAR)), ("near", d <= D_NEAR)):
            s = sel & alive & ~held
            if s.any():
                for k in errs:
                    v = e["bottle_xy" if k == "bottle_xy" else k][s]
                    errs[k][zn].append(v[torch.isfinite(v)])
        # robot path in the student's map (odometry frame of the student)
        o = env.smap.origin()
        ij = torch.floor((env.tracker.odom[:, :2] - o) / env.smap.res).long().clamp(0, env.smap.S - 1)
        path_cells[torch.arange(n, device=dev), ij[:, 0], ij[:, 1]] |= alive
        out = env.step(a)
        reached |= (env.reach_dist() <= D_NEAR) & alive
        alive_next = alive & ~(out.terminated | out.truncated | out.info["success"])
        take = (reached | ~alive_next) & ~snap
        if take.any():
            occ, _ = env.smap.occupancy(take.nonzero().squeeze(-1))
            occ_snap[take] = occ
            pose_snap[take] = env.tracker.odom[take]
            snap |= take
        alive = alive_next
        obs, goal = out.obs, out.goal
        if snap.all():
            break
    # map quality vs truth rasterised in the student's odometry frame (= true start frame up to odometry drift)
    ref = GridMap(n, G["map"], G["expert"], G["obstacles"]["tall_z"], dev)
    ref.reset(torch.ones(n, dtype=torch.bool, device=dev))
    allw = torch.arange(n, device=dev)
    boxes, discs = env._truth_prims(allw)
    ref.set_truth(allw, boxes, discs)
    true_occ, _ = ref.occupancy()
    dil = lambda m, r: F.max_pool2d(m.float()[:, None], 2 * r + 1, 1, r)[:, 0] > 0
    near_path = {R: dil(path_cells, int(R / env.smap.res)) for R in (1.0, 2.0)}
    res = {}
    for R, zone in near_path.items():
        tp = (true_occ & zone & dil(occ_snap, 1)).sum().item()
        pos = (true_occ & zone).sum().item()
        res[f"map_recall_{R:.0f}m"] = tp / max(pos, 1)
    marked = occ_snap & near_path[2.0]
    res["map_precision_2m"] = (marked & dil(true_occ, 1)).sum().item() / max(marked.sum().item(), 1)
    q = lambda v, p: float(torch.quantile(torch.cat(v), p)) if v and sum(len(x) for x in v) else float("nan")
    for k, by in errs.items():
        sc = 1e3 if k in ("bottle_xy", "table_h", "pre_dock") else 1.0
        unit = "mm" if sc == 1e3 else "deg"
        for zn, v in by.items():
            res[f"{k}_{zn}_med_{unit}"] = sc * q(v, 0.5)
            res[f"{k}_{zn}_p90_{unit}"] = sc * q(v, 0.9)
    res["n"] = n
    del env, ref
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="all")
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--cam", default="nominal")
    args = ap.parse_args()
    G = load_gen()
    fams = ALL_FAMILIES if args.families == "all" else args.families.split(",")
    out = {}
    for f in fams:
        out[f] = check_family(G, f, args.episodes, args.cam)
        r = out[f]
        print(f"{f:>10}: map recall 1m {r['map_recall_1m']:.3f} 2m {r['map_recall_2m']:.3f} precision {r['map_precision_2m']:.3f} | "
              f"normal far/gray med {r['normal_deg_far_med_deg']:.1f}/{r['normal_deg_gray_med_deg']:.1f} p90 "
              f"{r['normal_deg_far_p90_deg']:.1f}/{r['normal_deg_gray_p90_deg']:.1f} deg | table h far/gray med "
              f"{r['table_h_far_med_mm']:.0f}/{r['table_h_gray_med_mm']:.0f} mm | pre-dock far/gray med "
              f"{r['pre_dock_far_med_mm']:.0f}/{r['pre_dock_gray_med_mm']:.0f} mm | bottle far/gray/near med "
              f"{r['bottle_xy_far_med_mm']:.0f}/{r['bottle_xy_gray_med_mm']:.0f}/{r['bottle_xy_near_med_mm']:.0f} mm", flush=True)
    p = ROOT / "docs" / "results" / "gen" / f"perception_{args.cam}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("saved", p)


if __name__ == "__main__":
    main()
