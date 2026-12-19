"""PPO baseline (algorithm comparison): same environment, demonstrations, BC initialisation and actor architectures
(cmrl.policy) as cmrl.train, but PPO fine-tuning instead of TD3 + HER.

    scripts/py.sh -m cmrl.ppo --name ppo_two_gated_s1 --arch two_gated --seed 1 [--set key=value ...]

Policy: Gaussian on the ungated model outputs, u ~ N(mu(x), sigma), executed action = gates(clip(u)). The log-
probability counts only the action dimensions whose gate is open (a closed gate makes the sample irrelevant).
Reward: the environment reward with the original goal (sparse + potential shaping); failures add the absorbing value
gamma * (-1/(1-gamma)) so the objective matches the TD3 runs; time limits bootstrap from V(final obs).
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

from .env import PickHoldEnv, to_base
from .policy import REACH_IDX, mlp
from .scene import ROOT
from .train import DEFAULTS as TD3_DEFAULTS, Agent, collect_demos, evaluate, fixed_layouts, make_x, parse_set

DEFAULTS = dict(TD3_DEFAULTS)
DEFAULTS.update(rollout=32, ppo_epochs=4, minibatch=8192, lam=0.95, clip=0.2, lr_ppo=1e-4, lr_value=3e-4,
                log_std_init=-1.6, entropy=0.0, value_hidden=[512, 512, 512], ppo_bc_coef=0.1, value_warmup_iters=100,
                max_grad=1.0)


class Value(nn.Module):
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.v = mlp([in_dim, *hidden, 1])

    def forward(self, x):
        return self.v(x).squeeze(-1)


def train_ppo(cfg, run_dir: Path, log=print):
    dev = torch.device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    env = PickHoldEnv(cfg["n_envs"], seed=cfg["seed"], device=cfg["device"], gamma=cfg["gamma"], shaping=cfg["shaping"], dr=cfg["dr"])
    eval_env = PickHoldEnv(cfg["eval_episodes"], seed=cfg["val_seed"], device=cfg["device"], gamma=cfg["gamma"],
                           shaping=cfg["shaping"], auto_reset=False)
    val_layouts = fixed_layouts(eval_env, cfg["val_seed"])
    agent = Agent(cfg, env.obs_dim, dev)
    demo_env = PickHoldEnv(512, seed=cfg["demo_seed"], device=cfg["device"], gamma=cfg["gamma"], shaping=cfg["shaping"], auto_reset=False)
    demos = collect_demos(cfg, demo_env, cfg["demo_episodes"], log)
    del demo_env
    db = demos.data
    agent.norm.update(make_x(db["obs"].reshape(-1, env.obs_dim), to_base(db["goal"], db["base"]).reshape(-1, 3)))
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 99)
    rkw = dict(gamma=cfg["gamma"], shaping=cfg["shaping"], tol=env.tol, gen=gen, reward_fn=PickHoldEnv.reward_fn)
    for i in range(cfg["bc_pretrain_updates"]):
        b = demos.sample(cfg["batch"], her_p=0.0, n_step=1, **rkw)
        agent.update(b, n_demo=cfg["batch"], actor_only=True, bc_only=True)
    m = evaluate(agent, eval_env, val_layouts)
    log(f"after BC: val success {m['success']}/{m['n']}")
    logf = open(run_dir / "log.jsonl", "a")
    logf.write(json.dumps({"iter": 0, "env_steps": 0, "phase": "bc", "val": {k: v for k, v in m.items() if k != "per_episode_success"}}) + "\n")
    best = m["success_rate"]
    torch.save(agent.state(), run_dir / "best.pt")
    actor, norm = agent.actor, agent.norm
    log_std = nn.Parameter(torch.full((6,), cfg["log_std_init"], device=dev))
    value = Value(agent.in_dim, cfg["value_hidden"]).to(dev)
    opt_pi = torch.optim.Adam(list(actor.parameters()) + [log_std], lr=cfg["lr_ppo"])
    opt_v = torch.optim.Adam(value.parameters(), lr=cfg["lr_value"])
    absorb = cfg["gamma"] * (-1.0 / (1.0 - cfg["gamma"]))

    def logp_masked(mu, u, mask):
        std = log_std.exp()
        lp = -0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
        return (lp * mask).sum(-1)

    def gate_mask(d):
        mb, ma = actor.gate(d)
        return torch.cat([(mb > 0).float().expand(-1, 2), (ma > 0).float().expand(-1, 4)], -1)

    obs, goal = env.reset()
    T, n = cfg["rollout"], env.n
    it, env_steps, t0 = 0, 0, time.time()
    recent = []
    while env_steps < cfg["total_env_steps"]:
        it += 1
        X, U, LP, M, R, D, V, Dn = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for t in range(T):
                x = norm(make_x(obs, to_base(goal, env.base_pose())))
                d = obs[:, REACH_IDX]
                mu = actor.raw(x)
                u = mu + log_std.exp() * torch.randn(mu.shape, device=dev, generator=gen)
                mask = gate_mask(d)
                a = actor.apply_gate(torch.clamp(u, -1, 1), d)
                out = env.step(a)
                r = out.reward + torch.where(out.terminated, torch.full_like(out.reward, absorb), torch.zeros_like(out.reward))
                if out.truncated.any():   # bootstrap the time limit from the final observation
                    fo = out.info["final_obs"]
                    xf = norm(make_x(fo, to_base(out.info["goal"], out.info["base_next"])))
                    r = r + torch.where(out.truncated, cfg["gamma"] * value(xf), torch.zeros_like(r))
                done = out.terminated | out.truncated
                X.append(x); U.append(u); LP.append(logp_masked(mu, u, mask)); M.append(mask); R.append(r)
                Dn.append(done.float()); V.append(value(x))
                if done.any():
                    recent.append(out.info["success"][done].float().mean().item())
                obs, goal = out.obs, out.goal
                env_steps += n
            xl = norm(make_x(obs, to_base(goal, env.base_pose())))
            v_last = value(xl)
            adv = torch.zeros(T, n, device=dev)
            gae = torch.zeros(n, device=dev)
            for t in reversed(range(T)):
                nv = v_last if t == T - 1 else V[t + 1]
                delta = R[t] + cfg["gamma"] * nv * (1 - Dn[t]) - V[t]
                gae = delta + cfg["gamma"] * cfg["lam"] * (1 - Dn[t]) * gae
                adv[t] = gae
            ret = adv + torch.stack(V)
        Xf, Uf, LPf, Mf = (torch.cat(z) for z in (X, U, LP, M))
        advf, retf = adv.reshape(-1), ret.reshape(-1)
        advf = (advf - advf.mean()) / (advf.std() + 1e-8)
        N = len(Xf)
        info = {}
        for ep in range(cfg["ppo_epochs"]):
            perm = torch.randperm(N, device=dev, generator=gen)
            for s in range(0, N, cfg["minibatch"]):
                idx = perm[s:s + cfg["minibatch"]]
                vl = ((value(Xf[idx]) - retf[idx]) ** 2).mean()
                opt_v.zero_grad(set_to_none=True)
                vl.backward()
                nn.utils.clip_grad_norm_(value.parameters(), cfg["max_grad"])
                opt_v.step()
                if it <= cfg["value_warmup_iters"]:
                    continue
                mu = actor.raw(Xf[idx])
                lp = logp_masked(mu, Uf[idx], Mf[idx])
                ratio = (lp - LPf[idx]).exp()
                a_ = advf[idx]
                pl = -torch.min(ratio * a_, torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * a_).mean()
                ent = (log_std.sum() * 0 + (Mf[idx] * log_std).sum(-1).mean())
                b = demos.sample(cfg["demo_batch"], her_p=0.0, n_step=1, **rkw)
                xd = norm(make_x(b["obs"], b["goal_b"]))
                bc = ((actor(xd, b["obs"][:, REACH_IDX]) - b["act"]) ** 2).sum(-1).mean()
                loss = pl - cfg["entropy"] * ent + cfg["ppo_bc_coef"] * bc
                opt_pi.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + [log_std], cfg["max_grad"])
                opt_pi.step()
                info = {"policy_loss": float(pl), "value_loss": float(vl), "bc": float(bc), "std": float(log_std.exp().mean()),
                        "ratio_dev": float((ratio - 1).abs().mean())}
        if it % 10 == 0:
            sps = env_steps / (time.time() - t0)
            logf.write(json.dumps({"iter": it, "env_steps": env_steps, "train_success": float(np.mean(recent[-200:])) if recent else 0.0,
                                   "sps": sps, **info}) + "\n")
            logf.flush()
        if it % max(1, cfg["eval_every_iters"] // T) == 0:
            m = evaluate(agent, eval_env, val_layouts)
            mm = {k: v for k, v in m.items() if k != "per_episode_success"}
            logf.write(json.dumps({"iter": it, "env_steps": env_steps, "val": mm}) + "\n")
            logf.flush()
            log(f"EVAL it {it} ({env_steps / 1e6:.1f}M): success {m['success']}/{m['n']} coll {m['collision']} fell {m['fell_or_tipped']} std {info.get('std', 0):.3f}")
            if m["success_rate"] > best:
                best = m["success_rate"]
                torch.save(agent.state(), run_dir / "best.pt")
                (run_dir / "best.json").write_text(json.dumps({"iter": it, "env_steps": env_steps, **mm}, indent=1))
    torch.save(agent.state(), run_dir / "last.pt")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = copy.deepcopy(DEFAULTS)
    for k, v in parse_set(a.set).items():
        cfg[k] = v
    if a.arch:
        cfg["arch"] = a.arch
    if a.seed is not None:
        cfg["seed"] = a.seed
    cfg["algo"] = "ppo"
    run_dir = ROOT / "runs" / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    lf = open(run_dir / "train.log", "a")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        lf.write(line + "\n")
        lf.flush()

    best = train_ppo(cfg, run_dir, log)
    log(f"done, best val success {best:.3f}")


if __name__ == "__main__":
    main()
