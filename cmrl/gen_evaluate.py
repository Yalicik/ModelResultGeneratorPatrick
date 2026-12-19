"""Evaluation of generalisation-phase policies on the training distribution and the held-out scene families
(configs/gen.yaml families), test seed 2026, 512 episodes per family, paired layouts (same for every policy), Wilson
CIs, exact McNemar.

    scripts/py.sh -m cmrl.gen_evaluate POLICY [POLICY ...] [--families all|train,ho_desk,...] [--episodes 512]
                                       [--seed 2026] [--cam nominal|dr] [--ckpt best]
    scripts/py.sh -m cmrl.gen_report            # tables, CIs, McNemar, curves: docs/results/gen/results.md / .json

POLICY: expert (route on the teacher map: obstacles seen by the ZED), expert_full (route on the true geometry),
a teacher run (TD3, privileged observation) or a student run (camera) in runs/; "old:RUN" = the previous phase's
camera student zero-shot with its own (square-table) perception; "RUN+stop" = a camera student with the depth safety
stop (DepthStopPolicy below; a separate row, never mixed into the student's own results); "RUN+acc" = a camera
student with the bottle-acquisition pool switched on (configs/gen.yaml perception.bottle_accum_frames = ACC_FRAMES:
until the first bottle detection, the bottle points of the last frames are pooled), also a separate row;
"RUN+acc+stop" combines both.

Navigation measures (primary, the user's priority): reached the near zone (bottle inside the arm's reach ring);
obstacle / wall and table collisions; heading error while in the far zone: angle between the direction the base
moved in a control step and the direction to the full-knowledge planner's carrot (true geometry, expert inflation),
over steps that moved >= 5 mm before the near zone was first reached; "wrong-way" steps: error > 45 deg; route
efficiency: (shortest route length on the true geometry + pre-dock leg) / path driven until the near zone (episodes
that got there); progress: share of the start's cost-to-go (true geometry) removed by the end of the episode or the
first near-zone entry; camera-first distance share. Secondary: success (grasp + 2 s hold), zone discipline (arm
active in the far zone, base active in the near zone; true distance), motion quality (cmrl.motion_quality, same
definitions and score references as the earlier phases; the score never contains success).

Obstacle / wall contacts are diagnosed at the step they happen (`obstacle_hits`): zone (true distance), whether the
obstacle had been seen by the ZED before (rendered in the view within the map range at least once: then its visible
faces are in the depth maps), which part touched (base footprint circle within 2 cm of the obstacle's footprint
rectangle = "base", else "arm"), the commanded motion (camera-first, bumper-first, turning / stopped), tall or low
obstacle, wall or obstacle.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .env import to_base, wrap
from .gen import load_gen
from .genenv import GenEnv, rel_pose
from .gen import rect_dist
from .genmap import GridMap
from .policy import REACH_IDX
from .scene import ROOT
from .train import wilson

D_NEAR, D_FAR = 0.006, 0.35
ACC_FRAMES = 10       # "RUN+acc" rows: perception.bottle_accum_frames (1 s of frames at 10 Hz)
ALL_FAMILIES = ["train", "ho_desk", "ho_oval", "ho_h040", "ho_h057", "ho_shapes", "ho_dense", "ho_narrow", "ho_far"]


# ---------------------------------------------------------------------------------------------- policies
class ExpertPolicy:
    uses = "privileged"

    def __init__(self, name="expert", noise=0.0):
        self.name, self.ex, self.noise, self.gate = name, None, noise, None

    def act(self, env, obs, goal):
        from .expert_gen import GenExpert
        if self.ex is None or self.ex.env is not env:
            self.ex = GenExpert(env, noise=self.noise)
        return self.ex.act(), obs[:, REACH_IDX]


class TeacherPolicy:
    uses = "privileged"

    def __init__(self, agent, name):
        self.agent, self.name, self.gate = agent, name, agent.actor.gate

    def act(self, env, obs, goal):
        return self.agent.act(obs, to_base(goal, env.base_pose()), explore=False), obs[:, REACH_IDX]


class StudentPolicy:
    uses = "camera"

    def __init__(self, student, name="student"):
        self.student, self.name = student, name
        self.gate = student.actor.gate if student.actor.gated else None

    def act(self, env, obs, goal):
        c = env.cam
        return self.student.act(c), c["d_hat"]


class DepthStopPolicy:
    """Depth safety stop on top of a camera policy (the robot-side option of the camera-forward phase): while the
    policy's own gate input says far zone (d_hat >= 0.35 m; docking at the table needs proximity, so the stop is off in
    the gray / near zones), camera-first translation (a0 < 0) is set to zero when >= min_pts points of the current
    ZED depth frame lie in the driving corridor ahead of the camera: base frame -x from the footprint circle to
    `dist` beyond it, |y| <= footprint + 2 cm, heights z_floor..z_max of the map, arm points removed as in the map.
    Turning and bumper-first motion stay allowed. Parameters fixed before any evaluation: dist 0.25 m, min_pts 3."""

    uses = "camera"

    def __init__(self, inner, dist=0.25, min_pts=3):
        self.inner, self.name, self.gate = inner, inner.name + "+stop", inner.gate
        self.dist, self.min_pts = dist, min_pts
        self.stops = None

    def corridor_blocked(self, env):
        from .gensense import arm_points
        from .perception import cam_to_base_tf
        Mc, n = env.gen["map"], env.n
        fr = env.cam["frame"]
        M, c = cam_to_base_tf(env.zed.R, env.zed.t, n, env.zed.ep["dR"], env.zed.ep["dt"])
        Zf = fr["depth"].reshape(n, -1)
        P = torch.nan_to_num(Zf)[..., None] * torch.einsum("kj,nij->nki", env.rays, M) + c[:, None, :]
        fp = env.footprint
        ok = torch.isfinite(Zf) & (P[..., 0] < 0) & (P[..., 0] > -(fp + self.dist)) & (P[..., 1].abs() <= fp + 0.02)
        ok &= (P[..., 2] >= Mc["z_floor"]) & (P[..., 2] <= Mc["z_max"])
        q = torch.stack([env.d.qpos[:, i] for i in env.arm_q], -1)
        ap = arm_points(env.fk, q)
        r2 = float(Mc.get("arm_radius", 0.12)) ** 2
        for l in range(ap.shape[1]):
            ok &= ((P - ap[:, l, None, :]) ** 2).sum(-1) > r2
        return ok.sum(-1) >= self.min_pts

    def act(self, env, obs, goal):
        a, d_gate = self.inner.act(env, obs, goal)
        stop = self.corridor_blocked(env) & (d_gate >= D_FAR) & (a[:, 0] < 0)
        if self.stops is None or self.stops.shape[0] != env.n:
            self.stops = torch.zeros(env.n, device=env.dev)
        self.stops += stop.float()
        a = a.clone()
        a[:, 0] = torch.where(stop, torch.zeros_like(a[:, 0]), a[:, 0])
        return a, d_gate


# ---------------------------------------------------------------------------------------------- rollout
@torch.no_grad()
def gen_rollout(policy, env: GenEnv, layouts, recorder=None, max_steps=None, mq_recorder=None):
    """Deterministic episodes on fixed layouts (same goal heights for every policy). Returns metrics with per-episode
    lists for paired tests. recorder(env, a, d_gate, alive) is called before each step (videos); mq_recorder(obs,
    None, a, out, alive) after it (cmrl.motion_quality.MQRecorder)."""
    n, dev = env.n, env.dev
    env.g.manual_seed(12345)
    obs, goal = env.reset(layout=layouts)
    # full-knowledge reference planner (true geometry) for the navigation measures
    G = env.gen
    ref = GridMap(n, G["map"], G["expert"], G["obstacles"]["tall_z"], dev)
    allw = torch.arange(n, device=dev)
    ref.reset(torch.ones(n, dtype=torch.bool, device=dev))
    boxes, discs = env._truth_prims(allw)
    ref.set_truth(allw, boxes, discs)
    pre_o = rel_pose(torch.cat([env.pre_w, torch.zeros_like(env.pre_w[:, :1])], -1), env.start_w)[:, :2]
    ref.plan(allw, pre_o)
    D0 = ref.value_at(torch.zeros(n, 2, device=dev))
    L_star = D0 + G["expert"]["predock"]
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    res = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in ("success", "chassis", "arm_strike", "fell", "tipped",
                                                                         "obstacle")}
    wall_hit = torch.zeros(n, dtype=torch.bool, device=dev)
    t_succ = torch.full((n,), float("nan"), device=dev)
    t_near = torch.full((n,), float("nan"), device=dev)
    z = lambda: torch.zeros(n, device=dev)
    acc = {k: z() for k in ("steps", "far_t", "near_t", "arm_far_t", "base_near_t", "far_g", "near_g", "arm_far_g",
                            "base_near_g", "dist", "dist_cam", "path_near", "head_err", "head_n", "wrong")}
    reached = torch.zeros(n, dtype=torch.bool, device=dev)
    reached_gray = torch.zeros(n, dtype=torch.bool, device=dev)
    cost_end = D0.clone()
    # obstacle-contact diagnosis (per episode, at the contact step; -1 = no contact)
    hit = {k: torch.full((n,), -1, dtype=torch.long, device=dev) for k in ("zone", "seen", "part", "motion", "tall",
                                                                               "wall", "kind")}
    K = env.K
    T = max_steps or env.max_steps
    for t in range(T):
        a, d_gate = policy.act(env, obs, goal)
        d_true = env.reach_dist()
        al = alive.float()
        bmov = a[:, :2].abs().max(-1).values > 0.02
        amov = a[:, 2:].abs().max(-1).values > 0.02
        far_t, near_t = d_true >= D_FAR, d_true <= D_NEAR
        far_g, near_g = d_gate >= D_FAR, d_gate <= D_NEAR
        acc["steps"] += al
        for nm, sel in (("far_t", far_t), ("near_t", near_t), ("far_g", far_g), ("near_g", near_g)):
            acc[nm] += sel * al
        acc["arm_far_t"] += (amov & far_t) * al
        acc["base_near_t"] += (bmov & near_t) * al
        acc["arm_far_g"] += (amov & far_g) * al
        acc["base_near_g"] += (bmov & near_g) * al
        held_t = env.touches().all(-1)
        reached |= near_t & alive
        reached_gray |= (d_true < D_FAR) & alive
        approach = alive & ~reached
        b0 = env.base_pose()
        p0 = rel_pose(b0, env.start_w)
        car, _ = ref.carrot(p0[:, :2], G["expert"]["lookahead"])
        if recorder is not None:
            recorder(env, a, d_gate, alive)
        out = env.step(a)
        if mq_recorder is not None:
            mq_recorder(obs, None, a, out, alive.clone())
        b1 = out.info["base_next"]
        new_hit = out.info["obstacle"] & alive & ~out.info["success"]
        if new_hit.any():
            _diagnose_hits(env, new_hit, hit, a, d_true, b1, K)
        dp = b1[:, :2] - b0[:, :2]
        ds = torch.linalg.norm(dp, dim=-1)
        fwd = dp[:, 0] * torch.cos(b0[:, 2]) + dp[:, 1] * torch.sin(b0[:, 2])
        acc["dist"] += ds * al
        acc["dist_cam"] += ds * (fwd < 0) * al
        acc["path_near"] += ds * approach.float()
        # heading vs the full-knowledge route (far zone, approach, moving)
        des = car - p0[:, :2]
        des_w = torch.stack([torch.cos(env.start_w[:, 2]) * des[:, 0] - torch.sin(env.start_w[:, 2]) * des[:, 1],
                             torch.sin(env.start_w[:, 2]) * des[:, 0] + torch.cos(env.start_w[:, 2]) * des[:, 1]], -1)
        err = wrap(torch.atan2(dp[:, 1], dp[:, 0]) - torch.atan2(des_w[:, 1], des_w[:, 0])).abs()
        sel = approach & far_t & (ds > 0.005) & (torch.linalg.norm(des, dim=-1) > 0.05)
        acc["head_err"] += torch.where(sel, err, torch.zeros_like(err))
        acc["head_n"] += sel.float()
        acc["wrong"] += (sel & (err > math.radians(45))).float()
        # progress on the full-knowledge cost-to-go (until the near zone is first reached)
        p1 = rel_pose(b1, env.start_w)
        c1 = ref.value_at(p1[:, :2])
        cost_end = torch.where(approach, c1, cost_end)
        newly_near = (env.reach_dist(b1, out.info["ag_next"]) <= D_NEAR) & approach
        t_near = torch.where(newly_near & torch.isnan(t_near), (t + 1) * env.dt * torch.ones_like(t_near), t_near)
        newly = out.info["success"] & alive
        t_succ = torch.where(newly, (t + 1) * env.dt * torch.ones_like(t_succ), t_succ)
        res["success"] |= newly
        for k in ("chassis", "arm_strike", "fell", "tipped", "obstacle"):
            res[k] |= out.info[k] & alive & ~out.info["success"]
        from .gen import wall_dist
        wall_hit |= out.info["obstacle"] & alive & (wall_dist(env.lay_room, b1[:, :2]) < env.footprint + 0.25)
        reached |= newly_near
        alive &= ~(out.terminated | out.truncated | out.info["success"])
        obs, goal = out.obs, out.goal
        if not alive.any():
            break
    k = int(res["success"].sum())
    tot = lambda a_: float(acc[a_].sum())
    frac = lambda a_, b_: float((acc[a_] / acc[b_].clamp(min=1)).mean())
    coll_table = res["chassis"] | res["arm_strike"]
    fail_any = coll_table | res["fell"] | res["tipped"] | res["obstacle"]
    eff = (L_star / acc["path_near"].clamp(min=1e-3)).clamp(max=1.5)
    prog = (1 - cost_end / D0.clamp(min=1e-3)).clamp(0, 1)
    prog = torch.where(reached, torch.ones_like(prog), prog)
    nr = int(reached.sum())
    m = {"n": n, "success": k, "success_rate": k / n, "ci95": wilson(k, n),
         "reached_near": nr, "reached_near_rate": nr / n, "reached_near_ci95": wilson(nr, n),
         "reached_gray": int(reached_gray.sum()),
         "obstacle_collision": int(res["obstacle"].sum()), "wall_collision": int(wall_hit.sum()),
         "table_collision": int(coll_table.sum()), "chassis": int(res["chassis"].sum()), "arm_strike": int(res["arm_strike"].sum()),
         "fell_or_tipped": int((res["fell"] | res["tipped"]).sum()),
         "timeout": n - k - int(fail_any.sum()),
         "heading_err_deg_mean": math.degrees(tot("head_err") / max(tot("head_n"), 1.0)),
         "wrong_way_frac": tot("wrong") / max(tot("head_n"), 1.0),
         "route_efficiency_mean": float(eff[reached].mean()) if nr else None,
         "route_efficiency_median": float(eff[reached].median()) if nr else None,
         "progress_mean": float(prog.mean()),
         "camera_first_dist_frac": tot("dist_cam") / max(tot("dist"), 1e-9),
         "path_m_mean": float(acc["dist"].mean()),
         "shortest_route_m_mean": float(L_star.mean()),
         "time_to_near_s_median": float(torch.nanmedian(t_near)) if nr else None,
         "time_to_success_s_median": float(torch.nanmedian(t_succ)) if k else None,
         "arm_active_in_far_true": frac("arm_far_t", "far_t"), "base_active_in_near_true": frac("base_near_t", "near_t"),
         "arm_active_in_far_gate": frac("arm_far_g", "far_g"), "base_active_in_near_gate": frac("base_near_g", "near_g"),
         "obstacle_hits": _hit_summary(hit),
         "per_episode": {"success": res["success"].int().tolist(), "reached_near": reached.int().tolist(),
                         "obstacle": res["obstacle"].int().tolist(), "table": coll_table.int().tolist(),
                         "wall": wall_hit.int().tolist(), "fell": (res["fell"] | res["tipped"]).int().tolist(),
                         "progress": [round(v, 4) for v in prog.tolist()],
                         "route_eff": [round(v, 4) if r else None for v, r in zip(eff.tolist(), reached.tolist())],
                         "head_err_deg": [round(math.degrees(e / c), 2) if c > 0 else None
                                          for e, c in zip(acc["head_err"].tolist(), acc["head_n"].tolist())],
                         "path_m": [round(v, 3) for v in acc["dist"].tolist()],
                         "t_near": [None if math.isnan(v) else round(v, 2) for v in t_near.tolist()],
                         **{f"hit_{k}": v.tolist() for k, v in hit.items()}}}
    return m


HIT_ZONES, HIT_PARTS, HIT_MOTIONS = ["far", "gray", "near"], ["base", "arm"], ["camera-first", "bumper-first", "turn/stop"]


@torch.no_grad()
def _diagnose_hits(env, new_hit, hit, a, d_true, b1, K):
    """Fill the contact diagnosis for worlds that touched an obstacle / wall this step (first contact only)."""
    first = new_hit & (hit["zone"] < 0)
    if not first.any():
        return
    R = env.rects                                           # (n, K + 4, 8) obstacles then walls, world frame
    dist = rect_dist(R, b1[:, :2])
    dist = torch.where(R[..., 7] > 0.5, dist, torch.full_like(dist, 1e3))
    sd = torch.stack([env.d.sensordata[:, adr] for adr in env.s_obst], -1) > 0        # (n, K + 1): slots, walls
    slot_c = torch.argmax(sd[:, :K].float(), -1)
    wall_c = sd[:, K]
    nearest = torch.argmin(dist, -1)
    nearest_wall = K + torch.argmin(dist[:, K:], -1)
    slot = torch.where(sd[:, :K].any(-1), slot_c, torch.where(wall_c, nearest_wall, nearest))
    ar = torch.arange(env.n, device=env.dev)
    put = lambda k, v: hit[k].copy_(torch.where(first, v.long(), hit[k]))
    put("zone", torch.where(d_true >= D_FAR, 0, torch.where(d_true <= D_NEAR, 2, 1)))
    put("seen", env.seen[ar, slot])
    put("part", (dist[ar, slot] - env.footprint > 0.02).long())
    put("motion", torch.where(a[:, 0] < -0.02, 0, torch.where(a[:, 0] > 0.02, 1, 2)))
    put("tall", R[ar, slot, 6] > 0.5)
    put("wall", slot >= K)
    kind = env.lay_obst[ar, slot.clamp(max=K - 1), 0].round().long()
    put("kind", torch.where(slot >= K, torch.full_like(kind, 99), kind))


def _hit_summary(hit):
    z = hit["zone"].cpu().numpy()
    sel = z >= 0
    cnt = lambda key, names: {nm: int(((hit[key].cpu().numpy() == i) & sel).sum()) for i, nm in enumerate(names)}
    return {"n": int(sel.sum()), "zone": cnt("zone", HIT_ZONES), "part": cnt("part", HIT_PARTS),
            "motion": cnt("motion", HIT_MOTIONS),
            "seen_before": int(((hit["seen"].cpu().numpy() == 1) & sel).sum()),
            "tall": int(((hit["tall"].cpu().numpy() == 1) & sel).sum()),
            "wall": int(((hit["wall"].cpu().numpy() == 1) & sel).sum())}


# ---------------------------------------------------------------------------------------------- driver
def family_layouts(G, family, seed, episodes, device="cuda:0", n_render=512):
    """Cached visible-start test layouts of a family (rendered with a privileged env of n_render worlds)."""
    env = GenEnv(n_render, gen=G, family=family, seed=0, auto_reset=False, device=device)
    lay = env.layouts_cached(seed, episodes, family)
    free(env)
    return lay


def free(*objs):
    """Release environments (they reference themselves through the camera / sensor objects: collect cycles)."""
    import gc
    for o in objs:
        del o
    gc.collect()
    torch.cuda.empty_cache()


def split_name(name):
    """'RUN[+acc][+stop]' -> (RUN, acc, stop)."""
    stop = name.endswith("+stop")
    name = name[:-len("+stop")] if stop else name
    acc = name.endswith("+acc")
    return (name[:-len("+acc")] if acc else name), acc, stop


def make_policy_env(name, family, episodes=512, seed=2026, cam="nominal", ckpt="best", device="cuda:0", G=None,
                    pick=None, layouts=None):
    """(policy, env, layouts) for a POLICY name as on the command line (test layouts of `family`). pick: indices of
    the 512 test layouts to run instead (videos, viewer; env with len(pick) worlds). layouts: explicit layouts to run
    instead (e.g. fresh random ones, cmrl.play_random)."""
    G = G or load_gen()
    if layouts is not None:
        lay = layouts
        episodes = len(lay[0])
    elif pick is not None:
        lay = tuple(t[torch.as_tensor(pick, device=t.device)] for t in family_layouts(G, family, seed, 512, device))
        episodes = len(pick)
    else:
        lay = family_layouts(G, family, seed, episodes, device)
    name, acc, stop = split_name(name)
    if acc:
        import copy
        G = copy.deepcopy(G)
        G.setdefault("perception", {})["bottle_accum_frames"] = ACC_FRAMES
    if name.startswith("old:"):            # previous phase's camera student, zero-shot, with its own perception
        from .student import load_student
        st, _ = load_student(ROOT / "runs" / name[4:], ckpt, torch.device(device))
        env = GenEnv(episodes, gen=G, family=family, seed=seed, auto_reset=False, device=device, cam_mode=cam,
                     perception="legacy")
        env.pc.update((st.camfwd or {}).get("perception", {}))
        pol = StudentPolicy(st, name)
    elif name in ("expert", "expert_full"):
        env = GenEnv(episodes, gen=G, family=family, seed=seed, auto_reset=False, device=device, cam_mode=cam,
                     route_map="truth" if name == "expert_full" else "depth")
        pol = ExpertPolicy(name)
    else:
        rd = ROOT / "runs" / name
        cfg = json.loads((rd / "kind.json").read_text()) if (rd / "kind.json").exists() else {"kind": "teacher"}
        if cfg["kind"] != "gen_student":
            from .evaluate import load_agent
            agent, _ = load_agent(rd, ckpt, torch.device(device))
            env = GenEnv(episodes, gen=G, family=family, seed=seed, auto_reset=False, device=device, cam_mode=cam)
            pol = TeacherPolicy(agent, name)
        else:
            from .student import load_gen_student
            st, _ = load_gen_student(rd, ckpt, torch.device(device))
            env = GenEnv(episodes, gen=G, family=family, seed=seed, auto_reset=False, device=device, cam_mode=cam,
                         perception=True)
            pol = StudentPolicy(st, name)
    if stop:
        if pol.uses != "camera":
            raise SystemExit("+stop needs a camera policy (it reads the ZED depth frame)")
        pol = DepthStopPolicy(pol)
    return pol, env, lay


def run_policy(name, family, episodes=512, seed=2026, cam="nominal", ckpt="best", device="cuda:0", G=None, mq=True):
    pol, env, lay = make_policy_env(name, family, episodes, seed, cam, ckpt, device, G)
    stop = isinstance(pol, DepthStopPolicy)
    rec = None
    if mq:
        from .motion_quality import MQRecorder
        rec = MQRecorder(env)
    t0 = time.time()
    m = gen_rollout(pol, env, lay, mq_recorder=rec)
    m["wall_s"] = time.time() - t0
    if mq:
        from .motion_quality import episode_mq, scores, summarize
        per_ep = episode_mq(rec.finish(), 1.0 / env.dt)
        m["mq"] = summarize(per_ep)
        m["mq_scores"] = scores(m["mq"])
    if stop:
        st_ = pol.stops.cpu()
        m["safety_stop"] = {"dist": pol.dist, "min_pts": pol.min_pts, "episodes_with_stop": int((st_ > 0).sum()),
                            "stop_steps_mean": float(st_.mean())}
    m.update({"policy": name, "family": family, "seed": seed, "cam": cam, "ckpt": ckpt, "episodes": episodes})
    env = rec = None
    free()
    return m


def out_path(name, family, seed, cam, ckpt, episodes=512):
    base, acc, stop = split_name(name)
    d = ROOT / "runs" / ("gen_eval/" + base.replace(":", "_") if base.startswith(("expert", "old:")) else base)
    d.mkdir(parents=True, exist_ok=True)
    return d / (f"gentest_{family}_s{seed}_cam-{cam}_{ckpt}" + ("_acc" if acc else "") + ("_stop" if stop else "")
                + (f"_n{episodes}" if episodes != 512 else "") + ".json")


def mcnemar_exact(b, c):
    from .evaluate import mcnemar_exact as mc
    return mc(b, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policies", nargs="+")
    ap.add_argument("--families", default="all")
    ap.add_argument("--episodes", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cam", default="nominal")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-mq", action="store_true", help="skip the motion-quality recorder")
    ap.add_argument("--inproc", action="store_true", help="run in this process (default: one subprocess per policy "
                                                           "and family, so GPU memory is released between runs)")
    args = ap.parse_args()
    fams = ALL_FAMILIES if args.families == "all" else args.families.split(",")
    for name in args.policies:
        for f in fams:
            p = out_path(name, f, args.seed, args.cam, args.ckpt, args.episodes)
            if p.exists() and not args.force:
                print(f"{name} {f}: exists ({p.name})")
                continue
            if not args.inproc:
                import subprocess
                import sys
                cmd = [sys.executable, "-m", "cmrl.gen_evaluate", name, "--families", f, "--episodes", str(args.episodes),
                       "--seed", str(args.seed), "--cam", args.cam, "--ckpt", args.ckpt, "--inproc"] + \
                      (["--force"] if args.force else []) + (["--no-mq"] if args.no_mq else [])
                r = subprocess.run(cmd, capture_output=True, text=True)
                print("\n".join(l for l in r.stdout.splitlines() if "success" in l or "exists" in l or "contacts" in l),
                      flush=True)
                if r.returncode != 0:
                    print(f"{name} {f}: FAILED (exit {r.returncode})\n" + r.stderr[-3000:], flush=True)
                continue
            m = run_policy(name, f, args.episodes, args.seed, args.cam, args.ckpt, mq=not args.no_mq)
            p.write_text(json.dumps(m, indent=1))
            if m.get("obstacle_hits", {}).get("n"):
                print(f"{name:>14} {f:>10}: contacts {json.dumps(m['obstacle_hits'])}", flush=True)
            print(f"{name:>14} {f:>10}: success {m['success']}/{m['n']} reached {m['reached_near']} obst {m['obstacle_collision']} "
                  f"(walls {m['wall_collision']}) table {m['table_collision']} fell {m['fell_or_tipped']} timeout {m['timeout']} "
                  f"head {m['heading_err_deg_mean']:.1f} deg wrong {m['wrong_way_frac']:.3f} eff {m['route_efficiency_median']} "
                  f"prog {m['progress_mean']:.3f} camfirst {m['camera_first_dist_frac']:.3f} "
                  f"MQ {m.get('mq_scores', {}).get('composite', float('nan')):.0f} ({m['wall_s']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
