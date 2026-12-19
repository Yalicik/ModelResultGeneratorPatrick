"""TD3 + HER + demonstrations + Q-filtered BC (Nair et al. 2018), as in EEFinalPRojectWork/learning/bottle_rl, scaled to
thousands of GPU-parallel MuJoCo Warp worlds (FastTD3-style: many envs, large batches, few updates per env step).

Usage (from the project root):
    scripts/py.sh -m cmrl.train --name NAME --arch two_gated [--seed S] [--set key=value ...]

Differences from EEFinal's rl.py: n-step returns (HER-consistent, recomputed per relabelled goal), potential-based
shaping in the reward (goal independent), LayerNorm MLPs, batched GPU buffer. Kept: twin critics, target policy
smoothing, delayed actor, "future" HER k=4, demo buffer in every batch, actor loss -lambda_q Q/mean|Q| + lambda_bc
BC on Q-filtered demo samples, BC pre-training, failures as absorbing states worth -1/(1-gamma).

Only the actor architecture (`arch`, cmrl.policy) changes between the compared methods; everything else, including
the demonstrations (seeded), is shared.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from .buffer import Buffer
from .env import PickHoldEnv, OBS_NAMES, to_base
from .expert import Expert
from .expert_fwd import make_expert
from .policy import Actor, Critic, REACH_IDX, count_params, matched_mono_hidden
from .scene import ROOT

OBJ = slice(OBS_NAMES.index("obj_x"), OBS_NAMES.index("obj_z") + 1)

DEFAULTS = dict(
    arch="two_gated", seed=1, device="cuda:0",
    n_envs=1024, buffer_steps=1000, total_env_steps=150_000_000, updates_per_iter=2,
    batch=8192, demo_batch=1024, gamma=0.99, n_step=5, tau=0.005, lr_actor=1e-4, lr_critic=3e-4,
    policy_delay=2, target_noise=0.2, target_clip=0.5, explore_noise=0.1, random_eps=0.0,
    actor_freeze_iters=3000,   # after warm-up: critic-only updates on BC-policy rollouts before the actor moves
    update_normalizer=False,   # True: running stats keep moving with the rollouts (breaks a BC-pretrained actor)
    lambda_anchor=1.0, anchor_decay_iters=0, anchor_floor=1.0,   # ||pi(s) - pi_BC(s)||^2 on agent states (frozen BC actor)
    her_p=0.8, shaping=1.0, lambda_q=0.1, lambda_bc=1.0, q_filter=True, action_l2=0.01,
    her_stable=False,      # relabel HER goals only with achieved goals of stable grasps (held, lifted, upright)
    actor_hidden=[256, 256, 256], critic_hidden=[512, 512, 512], match_params=True,
    gate=dict(d_near=0.006, d_far=0.35, w_base=0.03, w_arm=0.10, base_floor=0.25), gate_lr=1e-3,
    demo_episodes=2048, demo_noise=[0.0, 0.1, 0.2], demo_seed=1000, bc_pretrain_updates=20000, critic_warmup_updates=2000,
    warmup_iters=50, eval_every_iters=500, eval_episodes=256, val_seed=777, obs_noise=0.0,
    start_curriculum=None,   # e.g. [[0.3, 0.8], [0.3, 1.4], [0.3, 2.0]]: start clearance/max distance stages
    curriculum_iters=[],
    save_every_iters=1000,
    dr=None,                   # domain randomisation for the training worlds (cmrl.env PickHoldEnv dr); validation stays nominal
    camfwd=None,               # camera-forward phase: path to configs/camfwd.yaml (loaded into the run config) or None
    bank_size=65536,           # camfwd: rendered visible-start layouts for training (cmrl.camfwd.rendered_layouts)
    gen=None,                  # generalisation phase: path to configs/gen.yaml (loaded into the run config) or None
    gen_family="train",        # its scene family for training and validation
    demo_envs=512,
)


# ---------------------------------------------------------------------------------------------- utilities
class Normalizer(nn.Module):
    def __init__(self, dim, clip=5.0, eps=1e-2):
        super().__init__()
        self.register_buffer("s", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("ss", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("cnt", torch.zeros((), dtype=torch.float64))
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.clip, self.eps = clip, eps

    @torch.no_grad()
    def update(self, x):
        x = x.double().reshape(-1, self.s.shape[0])
        self.s += x.sum(0)
        self.ss += (x * x).sum(0)
        self.cnt += len(x)
        m = self.s / self.cnt
        self.mean.copy_(m.float())
        self.std.copy_(torch.sqrt(torch.clamp(self.ss / self.cnt - m * m, min=self.eps ** 2)).float())

    def forward(self, x):
        return torch.clamp((x - self.mean) / self.std, -self.clip, self.clip)


def make_x(obs, goal_b):
    """Network input: observation, goal in the base frame, goal minus object (base frame)."""
    return torch.cat([obs, goal_b, goal_b - obs[:, OBJ]], -1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


# ---------------------------------------------------------------------------------------------- agent
class Agent:
    def __init__(self, cfg, obs_dim, device):
        self.cfg, self.dev = cfg, device
        in_dim = obs_dim + 6
        self.in_dim = in_dim
        mono_hidden = matched_mono_hidden(in_dim, tuple(cfg["actor_hidden"])) if cfg["match_params"] else None
        self.norm = Normalizer(in_dim).to(device)
        self.actor = Actor(in_dim, cfg["arch"], tuple(cfg["actor_hidden"]), mono_hidden, cfg["gate"]).to(device)
        self.critic = Critic(in_dim, tuple(cfg["critic_hidden"])).to(device)
        self.actor_t, self.critic_t = copy.deepcopy(self.actor), copy.deepcopy(self.critic)
        for p in list(self.actor_t.parameters()) + list(self.critic_t.parameters()):
            p.requires_grad_(False)
        gate_params = [p for n, p in self.actor.named_parameters() if n.startswith("gate.")]
        other = [p for n, p in self.actor.named_parameters() if not n.startswith("gate.")]
        groups = [{"params": other, "lr": cfg["lr_actor"]}]
        if gate_params:
            groups.append({"params": gate_params, "lr": cfg["gate_lr"]})
        self.opt_a = torch.optim.Adam(groups)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=cfg["lr_critic"])
        self.n_updates = 0
        self.actor_bc = None           # frozen copy after BC pre-training (anchor)
        self.anchor_w = cfg["lambda_anchor"]
        self.q_lo = -1.0 / (1.0 - cfg["gamma"]) - 3.0
        self.q_hi = 3.0

    def act(self, obs, goal_b, explore: bool, gen=None):
        with torch.no_grad():
            x = self.norm(make_x(obs, goal_b))
            d = obs[:, REACH_IDX]
            if explore:
                return self.actor.explore(x, d, self.cfg["explore_noise"], self.cfg["random_eps"], gen)
            return self.actor(x, d)

    def _xs(self, b):
        x = self.norm(make_x(b["obs"], b["goal_b"]))
        xn = self.norm(make_x(b["obs_next"], b["goal_b_next"]))
        return x, xn

    def critic_loss(self, b):
        cfg = self.cfg
        x, xn = self._xs(b)
        with torch.no_grad():
            u = self.actor_t.raw(xn)
            u = torch.clamp(u + torch.clamp(cfg["target_noise"] * torch.randn_like(u), -cfg["target_clip"], cfg["target_clip"]), -1, 1)
            an = self.actor_t.apply_gate(u, b["obs_next"][:, REACH_IDX])
            q1t, q2t = self.critic_t(xn, an)
            qn = torch.min(q1t, q2t).squeeze(-1)
            absorb = -1.0 / (1.0 - cfg["gamma"])
            y = b["ret"] + b["disc"] * torch.where(b["term"], torch.full_like(qn, absorb), qn)
            y = torch.clamp(y, self.q_lo, self.q_hi)
        q1, q2 = self.critic(x, b["act"])
        loss = ((q1.squeeze(-1) - y) ** 2).mean() + ((q2.squeeze(-1) - y) ** 2).mean()
        return loss, float(q1.mean())

    def actor_loss(self, b, n_demo: int, bc_only=False):
        cfg = self.cfg
        x = self.norm(make_x(b["obs"], b["goal_b"]))
        d = b["obs"][:, REACH_IDX]
        u = self.actor.raw(x)
        a = self.actor.apply_gate(u, d)
        info = {}
        loss = cfg["action_l2"] * (u ** 2).mean()
        if not bc_only:
            q = self.critic(x, a)[0].squeeze(-1)
            loss = loss - cfg["lambda_q"] * q.mean() / q.abs().mean().detach().clamp(min=1e-3)
            if self.actor_bc is not None and self.anchor_w > 0:
                na = len(x) - n_demo
                with torch.no_grad():
                    a_bc = self.actor_bc(x[:na], d[:na])
                anc = ((a[:na] - a_bc) ** 2).sum(-1).mean()
                loss = loss + self.anchor_w * anc
                info["anchor"] = float(anc)
        if n_demo > 0:
            xd, ad, a_pi = x[-n_demo:], b["act"][-n_demo:], a[-n_demo:]
            err = ((a_pi - ad) ** 2).sum(-1)
            if cfg["q_filter"] and not bc_only:
                with torch.no_grad():
                    qd = torch.min(*self.critic(xd, ad)).squeeze(-1)
                    qp = torch.min(*self.critic(xd, a_pi)).squeeze(-1)
                    m = (qd > qp).float()
                info["qf_pass"] = float(m.mean())
            else:
                m = torch.ones_like(err)
            bc = (err * m).sum() / m.sum().clamp(min=1.0)
            loss = loss + cfg["lambda_bc"] * bc
            info["bc"] = float(bc)
        return loss, info

    def update(self, batch, n_demo, actor_only=False, critic_only=False, bc_only=False):
        info = {}
        if not actor_only:
            lc, qm = self.critic_loss(batch)
            self.opt_c.zero_grad(set_to_none=True)
            lc.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
            self.opt_c.step()
            info.update(critic_loss=float(lc), q_mean=qm)
        self.n_updates += 1
        if not critic_only and (actor_only or self.n_updates % self.cfg["policy_delay"] == 0):
            la, ai = self.actor_loss(batch, n_demo, bc_only=bc_only)
            self.opt_a.zero_grad(set_to_none=True)
            la.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.opt_a.step()
            info.update(actor_loss=float(la), **ai)
            if not actor_only:
                self.soft_update()
        elif critic_only and self.n_updates % self.cfg["policy_delay"] == 0:
            self.soft_update()          # actor unchanged: this moves the critic target only
        return info

    @torch.no_grad()
    def soft_update(self):
        tau = self.cfg["tau"]
        for t, s in ((self.actor_t, self.actor), (self.critic_t, self.critic)):
            for pt, ps in zip(t.parameters(), s.parameters()):
                pt.lerp_(ps, tau)
            for bt, bs in zip(t.buffers(), s.buffers()):
                bt.copy_(bs)

    def state(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "norm": self.norm.state_dict(),
                "actor_t": self.actor_t.state_dict(), "critic_t": self.critic_t.state_dict(), "cfg": self.cfg}

    def load(self, st):
        """Full checkpoint, or an inference-only one (deploy/make_package.py: actor + norm + cfg, "slim": True; the
        critics then keep their initial weights and training cannot resume from it)."""
        self.actor.load_state_dict(st["actor"])
        if "critic" in st:
            self.critic.load_state_dict(st["critic"])
        self.norm.load_state_dict(st["norm"])
        self.actor_t.load_state_dict(st.get("actor_t", st["actor"]))
        if "critic" in st or "critic_t" in st:
            self.critic_t.load_state_dict(st.get("critic_t", st["critic"]))


def merge(b1, b2):
    return {k: (torch.cat([b1[k], b2[k]], 0) if isinstance(b1[k], torch.Tensor) else None) for k in b1}


# ---------------------------------------------------------------------------------------------- data collection
def transition(env, obs, goal, act, out, base):
    info = out.info
    return {"obs": obs, "obs_next": info["final_obs"], "act": act, "base": base, "base_next": info["base_next"],
            "ag_next": info["ag_next"], "goal": goal, "phi": info["phi"], "phi_next": info["phi_next"],
            "ag_ok": (info["held"] & info["lifted"] & (info["tilt"] < env.task["success"]["upright_tolerance_deg"])).float(),
            "term": out.terminated, "trunc": out.truncated}


def collect_demos(cfg, env: PickHoldEnv, n_episodes: int, log=print) -> Buffer:
    """Expert episodes (successes only), DART noise levels cycled per chunk. Same seed for every method."""
    T, n = env.max_steps, env.n
    buf = Buffer(T, n_episodes, env.obs_dim, env.dev)
    got, chunk, tried, n_ok = 0, 0, 0, 0
    while got < n_episodes:
        noise = cfg["demo_noise"][chunk % len(cfg["demo_noise"])]
        ex = make_expert(env, d_near=cfg["gate"]["d_near"], d_far=cfg["gate"]["d_far"], noise=noise, seed=cfg["demo_seed"] + chunk)
        env.g.manual_seed(cfg["demo_seed"] + chunk)
        obs, goal = env.reset()
        ex.plan(torch.ones(n, dtype=torch.bool, device=env.dev))
        steps = []
        alive = torch.ones(n, dtype=torch.bool, device=env.dev)
        for t in range(T):
            base = env.base_pose()
            a = ex.act()
            out = env.step(a)
            steps.append((transition(env, obs, goal, a, out, base), alive.clone()))
            alive &= ~(out.terminated | out.truncated)
            obs, goal = out.obs, out.goal
        ok = out.info["success"] & ~(torch.stack([s[0]["term"] for s in steps]).any(0))
        n_ok += int(ok.sum())
        cols_src = ok.nonzero().squeeze(-1)[: n_episodes - got]
        k = len(cols_src)
        cols_dst = torch.arange(got, got + k, device=env.dev)
        for t, (tr, al) in enumerate(steps):
            sub = {kk: v[cols_src] for kk, v in tr.items()}
            done = (torch.full((k,), t == T - 1, device=env.dev)) | sub["term"]
            buf.add(sub, done, cols=cols_dst)
        got += k
        tried += n
        chunk += 1
        log(f"demos: chunk {chunk} noise {noise}: {int(ok.sum())}/{n} successful, kept {k}, total {got}/{n_episodes}")
    buf.success_rate = n_ok / tried
    return buf


# ---------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(agent, env: PickHoldEnv, layouts, policy="agent", expert_kw=None, recorder=None):
    """Deterministic rollouts on fixed layouts. Returns metrics incl. zone usage.
    recorder(obs, goal_b, action, out, alive): optional per-step callback (cmrl.metrics.Recorder), called after
    env.step with the observation the action was computed from and the alive mask before this step."""
    n = env.n
    env.g.manual_seed(12345)              # same goal heights every evaluation
    obs, goal = env.reset(layout=layouts)
    ex = None
    if policy == "expert":
        ex = make_expert(env, **(expert_kw or {}))
        ex.plan(torch.ones(n, dtype=torch.bool, device=env.dev))
    alive = torch.ones(n, dtype=torch.bool, device=env.dev)
    res = {k: torch.zeros(n, dtype=torch.bool, device=env.dev) for k in ("success", "chassis", "arm_strike", "fell", "tipped",
                                                                         "obstacle")}
    t_succ = torch.full((n,), float("nan"), device=env.dev)
    z = lambda: torch.zeros(n, device=env.dev)
    zone_steps = {"far": z(), "gray": z(), "near": z()}
    both_active, base_in_near, arm_in_far = z(), z(), z()
    jerk, prev = z(), None
    dn, df = agent.actor.gate.params()[:2] if agent is not None else (0.006, 0.35)
    dn, df = float(dn), float(df)
    for t in range(env.max_steps):
        gb = None
        if ex is not None:
            a = ex.act()
        else:
            gb = to_base(goal, env.base_pose())
            a = agent.act(obs, gb, explore=False)
        d = obs[:, REACH_IDX]
        far, near = d >= df, d <= dn
        gray = ~far & ~near
        al = alive.float()
        zone_steps["far"] += far * al
        zone_steps["near"] += near * al
        zone_steps["gray"] += gray * al
        bmov = a[:, :2].abs().max(-1).values > 0.02
        amov = a[:, 2:].abs().max(-1).values > 0.02
        both_active += (bmov & amov) * al
        base_in_near += (bmov & near) * al
        arm_in_far += (amov & far) * al
        if prev is not None:
            jerk += ((a - prev) ** 2).sum(-1) * al
        prev = a
        out = env.step(a)
        if recorder is not None:
            recorder(obs, gb, a, out, alive.clone())
        newly = out.info["success"] & alive
        t_succ = torch.where(newly, (t + 1) * env.dt * torch.ones_like(t_succ), t_succ)
        res["success"] |= newly
        for k in ("chassis", "arm_strike", "fell", "tipped", "obstacle"):
            if k in out.info:
                res[k] |= out.info[k] & alive & ~out.info["success"]
        alive &= ~(out.terminated | out.truncated | out.info["success"])
        obs, goal = out.obs, out.goal
        if not alive.any():
            break
    steps = sum(v for v in zone_steps.values()).clamp(min=1)
    k = int(res["success"].sum())
    m = {"n": n, "success": k, "success_rate": k / n, "ci95": wilson(k, n),
         "collision": int((res["chassis"] | res["arm_strike"]).sum()), "fell_or_tipped": int((res["fell"] | res["tipped"]).sum()),
         "timeout": n - k - int((res["chassis"] | res["arm_strike"] | res["fell"] | res["tipped"] | res["obstacle"]).sum()),
         "obstacle_collision": int(res["obstacle"].sum()),
         "time_to_success_s": float(torch.nanmedian(t_succ)) if k else None,
         "zone_frac": {kk: float((v / steps).mean()) for kk, v in zone_steps.items()},
         "both_active_frac": float((both_active / steps).mean()),
         "base_active_in_near_frac": float((base_in_near / zone_steps["near"].clamp(min=1)).mean()),
         "arm_active_in_far_frac": float((arm_in_far / zone_steps["far"].clamp(min=1)).mean()),
         "action_jerk": float((jerk / steps).mean()),
         "per_episode_success": res["success"].int().tolist()}
    return m


def fixed_layouts(env: PickHoldEnv, seed: int):
    g = env.g.get_state()
    env.g.manual_seed(seed)
    lay = env.sample_layout(env.n)
    env.g.set_state(g)
    return lay


# ---------------------------------------------------------------------------------------------- main loop
def train(cfg, run_dir: Path, log=print):
    dev = torch.device(cfg["device"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    if cfg.get("gen"):
        return train_gen(cfg, run_dir, log)
    cf = cfg["camfwd"]
    if cf:   # camera-forward phase: visible starts (rendered once, cached), validation with 0-4 obstacles
        from .camfwd import rendered_layouts
        t0 = time.time()
        bank = rendered_layouts(cf, cfg["seed"] * 1000 + 17, cfg["bank_size"], device=cfg["device"])
        val_layouts = rendered_layouts(cf, cfg["val_seed"], cfg["eval_episodes"], device=cfg["device"])
        log(f"camfwd: {cfg['bank_size']} visible-start training layouts + validation layouts in {time.time() - t0:.0f} s")
    env = PickHoldEnv(cfg["n_envs"], seed=cfg["seed"], device=cfg["device"], gamma=cfg["gamma"], shaping=cfg["shaping"],
                      obs_noise=cfg["obs_noise"], dr=cfg["dr"], camfwd=cf)
    eval_env = PickHoldEnv(cfg["eval_episodes"], seed=cfg["val_seed"], device=cfg["device"], gamma=cfg["gamma"],
                           shaping=cfg["shaping"], auto_reset=False, camfwd=cf)
    if cf:
        env.bank = bank
    else:
        val_layouts = fixed_layouts(eval_env, cfg["val_seed"])
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 99)
    agent = Agent(cfg, env.obs_dim, dev)
    log(f"actor params {count_params(agent.actor)} ({cfg['arch']}), critic params {count_params(agent.critic)}")
    # ---- demonstrations (identical for every arch: fixed demo_seed)
    t0 = time.time()
    demo_env = PickHoldEnv(512, seed=cfg["demo_seed"], device=cfg["device"], gamma=cfg["gamma"], shaping=cfg["shaping"],
                           auto_reset=False, camfwd=cf)
    if cf:
        demo_env.bank = bank
    demos = collect_demos(cfg, demo_env, cfg["demo_episodes"], log)
    del demo_env
    log(f"demos: {cfg['demo_episodes']} episodes in {time.time() - t0:.0f} s, expert success {demos.success_rate:.3f}")
    db = demos.data
    agent.norm.update(make_x(db["obs"].reshape(-1, env.obs_dim), to_base(db["goal"], db["base"]).reshape(-1, 3)))
    buf = Buffer(cfg["buffer_steps"], cfg["n_envs"], env.obs_dim, dev)
    rkw = dict(gamma=cfg["gamma"], shaping=cfg["shaping"], tol=env.tol, gen=gen, reward_fn=PickHoldEnv.reward_fn,
               her_stable=bool(cfg.get("her_stable", False)))
    logf = open(run_dir / "log.jsonl", "a")

    def log_json(d):
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    # ---- BC pre-training (actor), then critic warm-up on demos
    for i in range(cfg["bc_pretrain_updates"]):
        b = demos.sample(cfg["batch"], her_p=0.0, n_step=cfg["n_step"], **rkw)
        info = agent.update(b, n_demo=cfg["batch"], actor_only=True, bc_only=True)
        if i % 1000 == 0:
            log(f"bc pretrain {i}: bc {info.get('bc', 0):.4f}")
    for i in range(cfg["critic_warmup_updates"]):
        b = demos.sample(cfg["batch"], her_p=cfg["her_p"], n_step=cfg["n_step"], **rkw)
        info = agent.update(b, n_demo=0, critic_only=True)
    agent.actor_t.load_state_dict(agent.actor.state_dict())
    agent.critic_t.load_state_dict(agent.critic.state_dict())
    agent.actor_bc = copy.deepcopy(agent.actor).eval()
    for p_ in agent.actor_bc.parameters():
        p_.requires_grad_(False)
    m = evaluate(agent, eval_env, val_layouts)
    log(f"after BC: val success {m['success']}/{m['n']}")
    log_json({"iter": 0, "env_steps": 0, "phase": "bc", "val": {k: v for k, v in m.items() if k != "per_episode_success"}})
    best = m["success_rate"]
    torch.save(agent.state(), run_dir / "best.pt")
    torch.save(agent.state(), run_dir / "bc.pt")          # BC-only baseline, same demos and architecture
    # ---- RL
    obs, goal = env.reset()
    it, env_steps, t_start = 0, 0, time.time()
    stage = 0
    ep_ret = torch.zeros(env.n, device=dev)
    recent = {"success": [], "term": []}
    while env_steps < cfg["total_env_steps"]:
        it += 1
        if cfg["start_curriculum"] and stage < len(cfg["curriculum_iters"]) and it >= cfg["curriculum_iters"][stage]:
            stage += 1
        if cfg["start_curriculum"]:
            env.start_dist = tuple(cfg["start_curriculum"][min(stage, len(cfg["start_curriculum"]) - 1)])
        base = env.base_pose()
        a = agent.act(obs, to_base(goal, base), explore=True, gen=gen)
        out = env.step(a)
        tr = transition(env, obs, goal, a, out, base)
        done = out.terminated | out.truncated
        buf.add(tr, done)
        if cfg["update_normalizer"]:
            agent.norm.update(make_x(obs, to_base(goal, base)))
        if done.any():
            recent["success"].append(out.info["success"][done].float().mean().item())
            recent["term"].append(out.terminated[done].float().mean().item())
        obs, goal = out.obs, out.goal
        env_steps += env.n
        if it < cfg["warmup_iters"]:
            continue
        info = {}
        if cfg["anchor_decay_iters"]:
            fr = min(1.0, max(0, it - cfg["warmup_iters"] - cfg["actor_freeze_iters"]) / cfg["anchor_decay_iters"])
            agent.anchor_w = cfg["lambda_anchor"] * (1 - fr) + cfg["lambda_anchor"] * cfg["anchor_floor"] * fr
        for _ in range(cfg["updates_per_iter"]):
            b = merge(buf.sample(cfg["batch"], her_p=cfg["her_p"], n_step=cfg["n_step"], **rkw),
                      demos.sample(cfg["demo_batch"], her_p=0.0, n_step=cfg["n_step"], **rkw))
            info = agent.update(b, n_demo=cfg["demo_batch"], critic_only=it < cfg["warmup_iters"] + cfg["actor_freeze_iters"])
        if it % 50 == 0:
            sps = env_steps / (time.time() - t_start)
            rs = float(np.mean(recent["success"][-200:])) if recent["success"] else 0.0
            rt = float(np.mean(recent["term"][-200:])) if recent["term"] else 0.0
            log_json({"iter": it, "env_steps": env_steps, "train_success": rs, "train_fail": rt, "sps": sps,
                      "gate": agent.actor.gate.describe(), **info})
            if it % 500 == 0:
                log(f"it {it} steps {env_steps / 1e6:.1f}M sps {sps:.0f} train succ {rs:.3f} fail {rt:.3f} "
                    f"q {info.get('q_mean', 0):.2f} bc {info.get('bc', 0):.4f} qf {info.get('qf_pass', 0):.2f}")
        if it % cfg["eval_every_iters"] == 0:
            m = evaluate(agent, eval_env, val_layouts)
            mm = {k: v for k, v in m.items() if k != "per_episode_success"}
            log_json({"iter": it, "env_steps": env_steps, "val": mm, "gate": agent.actor.gate.describe()})
            log(f"EVAL it {it} ({env_steps / 1e6:.1f}M): success {m['success']}/{m['n']} coll {m['collision']} obst {m['obstacle_collision']} "
                f"fell {m['fell_or_tipped']} both {m['both_active_frac']:.3f} gate {agent.actor.gate.describe()}")
            if m["success_rate"] > best:
                best = m["success_rate"]
                torch.save(agent.state(), run_dir / "best.pt")
                (run_dir / "best.json").write_text(json.dumps({"iter": it, "env_steps": env_steps, **mm}, indent=1))
        if it % cfg["save_every_iters"] == 0:
            torch.save(agent.state(), run_dir / "last.pt")
    torch.save(agent.state(), run_dir / "last.pt")
    logf.close()
    return best


def train_gen(cfg, run_dir: Path, log=print):
    """Generalisation phase (configs/gen.yaml, cmrl.genenv): same recipe as train(); environments render the ZED every
    step (teacher map), layouts come from a cached visible-start bank of the training family."""
    from .genenv import GenEnv
    dev = torch.device(cfg["device"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    G, fam = cfg["gen"], cfg["gen_family"]
    t0 = time.time()
    env = GenEnv(cfg["n_envs"], gen=G, family=fam, seed=cfg["seed"], device=cfg["device"], gamma=cfg["gamma"],
                 shaping=cfg["shaping"], obs_noise=cfg["obs_noise"], dr=cfg["dr"])
    bank = env.layouts_cached(cfg["seed"] * 1000 + 17, cfg["bank_size"])
    env.bank = bank
    eval_env = GenEnv(cfg["eval_episodes"], gen=G, family=fam, seed=cfg["val_seed"], device=cfg["device"],
                      gamma=cfg["gamma"], shaping=cfg["shaping"], auto_reset=False)
    val_layouts = eval_env.layouts_cached(cfg["val_seed"], cfg["eval_episodes"])
    log(f"gen: {cfg['bank_size']} training layouts + {cfg['eval_episodes']} validation layouts in {time.time() - t0:.0f} s")
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 99)
    agent = Agent(cfg, env.obs_dim, dev)
    log(f"actor params {count_params(agent.actor)} ({cfg['arch']}), critic params {count_params(agent.critic)}, obs {env.obs_dim}")
    t0 = time.time()
    demo_env = GenEnv(cfg["demo_envs"], gen=G, family=fam, seed=cfg["demo_seed"], device=cfg["device"], gamma=cfg["gamma"],
                      shaping=cfg["shaping"], auto_reset=False)
    demo_env.bank = bank
    demos = collect_demos(cfg, demo_env, cfg["demo_episodes"], log)
    import gc
    demo_env = None
    gc.collect()                       # the env references itself (camera / sensors): collect the cycle
    torch.cuda.empty_cache()
    log(f"demos: {cfg['demo_episodes']} episodes in {time.time() - t0:.0f} s, expert success {demos.success_rate:.3f}")
    return _train_loop(cfg, run_dir, log, env, eval_env, val_layouts, agent, demos, gen, dev)


def _train_loop(cfg, run_dir, log, env, eval_env, val_layouts, agent, demos, gen, dev):
    """BC pre-training, critic warm-up and the TD3 + HER + demos loop of train(), for an already built set of
    environments, agent and demonstrations (generalisation phase)."""
    db = demos.data
    agent.norm.update(make_x(db["obs"].reshape(-1, env.obs_dim), to_base(db["goal"], db["base"]).reshape(-1, 3)))
    buf = Buffer(cfg["buffer_steps"], cfg["n_envs"], env.obs_dim, dev)
    rkw = dict(gamma=cfg["gamma"], shaping=cfg["shaping"], tol=env.tol, gen=gen, reward_fn=PickHoldEnv.reward_fn,
               her_stable=bool(cfg.get("her_stable", False)))
    logf = open(run_dir / "log.jsonl", "a")

    def log_json(d):
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    for i in range(cfg["bc_pretrain_updates"]):
        b = demos.sample(cfg["batch"], her_p=0.0, n_step=cfg["n_step"], **rkw)
        info = agent.update(b, n_demo=cfg["batch"], actor_only=True, bc_only=True)
        if i % 1000 == 0:
            log(f"bc pretrain {i}: bc {info.get('bc', 0):.4f}")
    for i in range(cfg["critic_warmup_updates"]):
        b = demos.sample(cfg["batch"], her_p=cfg["her_p"], n_step=cfg["n_step"], **rkw)
        info = agent.update(b, n_demo=0, critic_only=True)
    agent.actor_t.load_state_dict(agent.actor.state_dict())
    agent.critic_t.load_state_dict(agent.critic.state_dict())
    agent.actor_bc = copy.deepcopy(agent.actor).eval()
    for p_ in agent.actor_bc.parameters():
        p_.requires_grad_(False)
    m = evaluate(agent, eval_env, val_layouts)
    log(f"after BC: val success {m['success']}/{m['n']} coll {m['collision']} obst {m['obstacle_collision']} "
        f"fell {m['fell_or_tipped']} timeout {m['timeout']}")
    log_json({"iter": 0, "env_steps": 0, "phase": "bc", "val": {k: v for k, v in m.items() if k != "per_episode_success"}})
    best = m["success_rate"]
    torch.save(agent.state(), run_dir / "best.pt")
    torch.save(agent.state(), run_dir / "bc.pt")
    (run_dir / "best.json").write_text(json.dumps({"iter": 0, "env_steps": 0, **{k: v for k, v in m.items()
                                                                                     if k != "per_episode_success"}}, indent=1))
    obs, goal = env.reset()
    it, env_steps, t_start = 0, 0, time.time()
    recent = {"success": [], "term": []}
    while env_steps < cfg["total_env_steps"]:
        it += 1
        base = env.base_pose()
        a = agent.act(obs, to_base(goal, base), explore=True, gen=gen)
        out = env.step(a)
        tr = transition(env, obs, goal, a, out, base)
        done = out.terminated | out.truncated
        buf.add(tr, done)
        if done.any():
            recent["success"].append(out.info["success"][done].float().mean().item())
            recent["term"].append(out.terminated[done].float().mean().item())
        obs, goal = out.obs, out.goal
        env_steps += env.n
        if it < cfg["warmup_iters"]:
            continue
        info = {}
        if cfg["anchor_decay_iters"]:
            fr = min(1.0, max(0, it - cfg["warmup_iters"] - cfg["actor_freeze_iters"]) / cfg["anchor_decay_iters"])
            agent.anchor_w = cfg["lambda_anchor"] * (1 - fr) + cfg["lambda_anchor"] * cfg["anchor_floor"] * fr
        for _ in range(cfg["updates_per_iter"]):
            b = merge(buf.sample(cfg["batch"], her_p=cfg["her_p"], n_step=cfg["n_step"], **rkw),
                      demos.sample(cfg["demo_batch"], her_p=0.0, n_step=cfg["n_step"], **rkw))
            info = agent.update(b, n_demo=cfg["demo_batch"], critic_only=it < cfg["warmup_iters"] + cfg["actor_freeze_iters"])
        if it % 50 == 0:
            sps = env_steps / (time.time() - t_start)
            rs = float(np.mean(recent["success"][-200:])) if recent["success"] else 0.0
            rt = float(np.mean(recent["term"][-200:])) if recent["term"] else 0.0
            log_json({"iter": it, "env_steps": env_steps, "train_success": rs, "train_fail": rt, "sps": sps,
                      "gate": agent.actor.gate.describe(), **info})
            if it % 500 == 0:
                log(f"it {it} steps {env_steps / 1e6:.1f}M sps {sps:.0f} train succ {rs:.3f} fail {rt:.3f} "
                    f"q {info.get('q_mean', 0):.2f} bc {info.get('bc', 0):.4f} qf {info.get('qf_pass', 0):.2f}")
        if it % cfg["eval_every_iters"] == 0:
            m = evaluate(agent, eval_env, val_layouts)
            mm = {k: v for k, v in m.items() if k != "per_episode_success"}
            log_json({"iter": it, "env_steps": env_steps, "val": mm, "gate": agent.actor.gate.describe()})
            log(f"EVAL it {it} ({env_steps / 1e6:.1f}M): success {m['success']}/{m['n']} coll {m['collision']} "
                f"obst {m['obstacle_collision']} fell {m['fell_or_tipped']} timeout {m['timeout']} both {m['both_active_frac']:.3f}")
            if m["success_rate"] > best:
                best = m["success_rate"]
                torch.save(agent.state(), run_dir / "best.pt")
                (run_dir / "best.json").write_text(json.dumps({"iter": it, "env_steps": env_steps, **mm}, indent=1))
        if it % cfg["save_every_iters"] == 0:
            torch.save(agent.state(), run_dir / "last.pt")
    torch.save(agent.state(), run_dir / "last.pt")
    logf.close()
    return best


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--config", default=None, help="YAML file with overrides")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = copy.deepcopy(DEFAULTS)
    if args.config:
        cfg.update(yaml.safe_load(Path(args.config).read_text()))
    for k, v in parse_set(args.set).items():
        if "." in k:
            a, b = k.split(".", 1)
            cfg[a][b] = v
        else:
            cfg[k] = v
    if args.arch:
        cfg["arch"] = args.arch
    if args.seed is not None:
        cfg["seed"] = args.seed
    if isinstance(cfg.get("gen"), str):              # generalisation phase: store the whole phase config in the run
        from .gen import resolve_gen
        cfg["gen"] = resolve_gen(cfg["gen"])
    if isinstance(cfg.get("camfwd"), str):           # store the whole phase config in the run (reproducible)
        from .camfwd import resolve
        cfg["camfwd"] = resolve(cfg["camfwd"])
    if cfg.get("camfwd_overrides"):                 # e.g. {teacher_obs: {route: true}}, merged one level deep
        for k, v in cfg.pop("camfwd_overrides").items():
            cfg["camfwd"][k] = {**cfg["camfwd"].get(k, {}), **v} if isinstance(v, dict) else v
    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    logtxt = open(run_dir / "train.log", "a")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        logtxt.write(line + "\n")
        logtxt.flush()

    best = train(cfg, run_dir, log)
    log(f"done, best val success {best:.3f}")


if __name__ == "__main__":
    main()
