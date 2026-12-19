"""Conventional controller + learned bounded corrections (hardware plan, Phase C; residual policy learning,
Johannink et al. 2019 / Silver et al. 2018, arXiv 1812.03201), distilled from the generalisation teacher by DAgger.

    scripts/py.sh -m cmrl.residual --name gen_res_s1 [--seed 1] [--set total_env_steps=3000000 bound=0.5 ...]

Action = clip(a_ctrl + bound * gate(u, d_hat), -1, 1): a_ctrl from cmrl.est_expert (the hand-written controller on
the student's own estimates), u from the camera student's network (gmap_gated: estimated state, route, depth image,
map crop), its outputs gated by the same distance gates so base corrections vanish in the near zone and arm
corrections in the far zone. The last layers start near zero, so training starts from the conventional controller.
Labels: the privileged teacher's action (same DAgger recipe as cmrl.student --gen: teacher executes with probability
beta, decaying to 0 over beta_frac of training). Checkpoints are selected on the same validation score.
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

from .env import to_base
from .est_expert import EstimateExpertPolicy
from .evaluate import load_agent
from .policy import REACH_IDX
from .train import make_x
from .scene import ROOT
from .student import GEN_DEFAULTS, GenFIFO, GenStudent, val_score

RES_DEFAULTS = dict(copy.deepcopy(GEN_DEFAULTS), arch="gmap_gated", bound=0.5, total_env_steps=3_000_000,
                    bank_size=8192, beta_frac=0.2, eval_every_iters=500, save_every_iters=500)


class ResFIFO(GenFIFO):
    def __init__(self, cap, n_x, use_map, device):
        super().__init__(cap, n_x, use_map, device)
        self.a_c = torch.zeros(cap, 6, device=device)

    def add_c(self, a_c):
        k = a_c.shape[0]
        idx = (torch.arange(k, device=self.dev) + self.i - k) % self.cap      # after add(): the same slots
        self.a_c[idx] = a_c

    def sample(self, b, gen, prio=0.0, alpha=1.0):
        out = super().sample(b, gen, prio, alpha)
        return (*out, self.a_c[self.last_idx])


def res_action(actor, x, img, mp, d_hat, a_c, bound):
    u = actor.raw(x, img, mp)
    return torch.clamp(a_c + bound * actor.apply_gate(u, d_hat), -1, 1)


class ResidualPolicy:
    uses = "camera"

    def __init__(self, st, bound, name="residual"):
        self.st, self.bound, self.name, self.gate = st, bound, name, None
        self.ctrl = EstimateExpertPolicy()

    @torch.no_grad()
    def act(self, env, obs, goal):
        a_c, d = self.ctrl.act(env, obs, goal)
        x, img, mp = self.st.inputs(env.cam)
        a = res_action(self.st.actor, x, img, mp, env.cam["d_hat"], a_c, self.bound)
        return torch.where(env.tracker.has[:, None], a, torch.zeros_like(a)), d


def load_residual(run: Path, ckpt: str, device):
    sd = torch.load(run / f"{ckpt}.pt", map_location=device, weights_only=False)
    cfg = sd["cfg"]
    teacher, tcfg = load_agent(ROOT / "runs" / cfg["teacher"], cfg["teacher_ckpt"], device)
    st = GenStudent(cfg, teacher.norm, device)
    st.actor.load_state_dict(sd["actor"])
    st.norm.load_state_dict(sd["norm"])
    st.actor.eval()
    st.gen = tcfg["gen"]
    return ResidualPolicy(st, cfg["bound"], run.name), st


def train(cfg, run_dir: Path, log=print):
    from .gen_evaluate import gen_rollout
    from .genenv import GenEnv
    dev = torch.device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    teacher, tcfg = load_agent(ROOT / "runs" / cfg["teacher"], cfg["teacher_ckpt"], dev)
    G = tcfg["gen"]
    t0 = time.time()
    env = GenEnv(cfg["n_envs"], gen=G, family=tcfg.get("gen_family", "train"), perception=True,
                 cam_mode=cfg["cam_mode_train"], seed=cfg["seed"], device=cfg["device"])
    env.build_bank(cfg["seed"] * 1000 + 17, cfg["bank_size"])
    val_env = GenEnv(cfg["eval_episodes"], gen=G, family=tcfg.get("gen_family", "train"), perception=True,
                     cam_mode="nominal", seed=cfg["val_seed"], auto_reset=False, device=cfg["device"])
    val_lay = val_env.layouts_cached(cfg["val_seed"], cfg["eval_episodes"])
    log(f"layouts: bank {cfg['bank_size']} + validation {cfg['eval_episodes']} in {time.time() - t0:.0f} s")
    st = GenStudent(cfg, teacher.norm, dev)
    with torch.no_grad():                       # start at the conventional controller: last layers ~ 0
        for net in (st.actor.base_net, st.actor.arm_net):
            lin = [m for m in net.modules() if isinstance(m, nn.Linear)][-1]
            lin.weight.mul_(0.01)
            lin.bias.zero_()
    ctrl = EstimateExpertPolicy()
    opt = torch.optim.Adam(st.actor.parameters(), lr=cfg["lr"])
    buf = ResFIFO(cfg["buffer"], st.actor.n_x, st.actor.use_map, dev)
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 5)
    iters = int(math.ceil(cfg["total_env_steps"] / env.n))
    logf = open(run_dir / "log.jsonl", "a")
    obs, goal = env.reset()
    teacher_exec = torch.ones(env.n, dtype=torch.bool, device=dev)
    best, it_t = -1e9, time.time()
    recent = []
    bound = float(cfg["bound"])
    for it in range(1, iters + 1):
        beta = max(0.0, 1.0 - it / max(1.0, cfg["beta_frac"] * iters))
        cam = env.cam
        with torch.no_grad():
            gb = to_base(goal, env.base_pose())
            xt = teacher.norm(make_x(obs, gb))
            u_t = teacher.actor.raw(xt)
            mb, ma = teacher.actor.gate(obs[:, REACH_IDX])
            a_t = torch.cat([u_t[:, :2] * mb, u_t[:, 2:] * ma], -1)
            a_c, _ = ctrl.act(env, obs, goal)
            x_s, img, mp = st.inputs(cam)
            buf.add(x_s, cam["d_hat"], a_t, u_t, torch.zeros_like(a_t), img, mp)
            buf.add_c(a_c)
            a_s = res_action(st.actor, x_s, img, mp, cam["d_hat"], a_c, bound)
            a_s = torch.clamp(a_s + cfg["explore_noise"] * torch.randn(a_s.shape, device=dev, generator=gen), -1, 1)
            a = torch.where(teacher_exec[:, None], a_t, a_s)
        out = env.step(a)
        done = out.terminated | out.truncated
        if done.any():
            recent.append(out.info["success"][done].float().mean().item())
            draw = torch.rand(env.n, device=dev, generator=gen) < beta
            teacher_exec = torch.where(done, draw, teacher_exec)
        obs, goal = out.obs, out.goal
        frac = it / iters
        lr = cfg["lr"] if frac < 1 - cfg["lr_decay_frac"] else \
            cfg["lr_final"] + (cfg["lr"] - cfg["lr_final"]) * (1 - frac) / cfg["lr_decay_frac"]
        for gp in opt.param_groups:
            gp["lr"] = lr
        info = {}
        if buf.n >= cfg["batch"]:
            for _ in range(cfg["updates_per_iter"]):
                x, d_hat, at, _, _, im, m_, ac = buf.sample(cfg["batch"], gen)
                pred = res_action(st.actor, x, im, m_, d_hat, ac, bound)
                loss = ((pred - at) ** 2).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(st.actor.parameters(), 10.0)
                opt.step()
                info = {"act_mse": float(loss)}
        if it % 50 == 0:
            sps = it * env.n / (time.time() - it_t)
            rs = float(np.mean(recent[-200:])) if recent else 0.0
            logf.write(json.dumps({"iter": it, "env_steps": it * env.n, "beta": beta, "lr": lr, "sps": sps,
                                   "train_success": rs, **info}) + "\n")
            logf.flush()
            if it % 250 == 0:
                log(f"it {it}/{iters} ({it * env.n / 1e6:.2f}M) sps {sps:.0f} beta {beta:.2f} train succ {rs:.3f} "
                    + " ".join(f"{k} {v:.4f}" for k, v in info.items()))
        if it % cfg["eval_every_iters"] == 0 or it == iters:
            st.actor.eval()
            m = gen_rollout(ResidualPolicy(st, bound), val_env, val_lay)
            st.actor.train()
            mm = {k: v for k, v in m.items() if k != "per_episode"}
            sc = val_score(m)
            logf.write(json.dumps({"iter": it, "env_steps": it * env.n, "val": mm, "score": sc}) + "\n")
            logf.flush()
            log(f"EVAL it {it} ({it * env.n / 1e6:.2f}M): reached {m['reached_near']}/{m['n']} success {m['success']} "
                f"obst {m['obstacle_collision']} table {m['table_collision']} fell {m['fell_or_tipped']} "
                f"timeout {m['timeout']} score {sc:.3f}")
            sd = {**st.state(), "cfg": cfg}
            if sc > best:
                best = sc
                torch.save(sd, run_dir / "best.pt")
                (run_dir / "best.json").write_text(json.dumps({"iter": it, "score": sc, **mm}, indent=1))
            torch.save(sd, run_dir / "last.pt")
    logf.close()
    return best


def main():
    from .train import parse_set
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = copy.deepcopy(RES_DEFAULTS)
    cfg.update(parse_set(a.set))
    cfg["seed"] = a.seed
    run_dir = ROOT / "runs" / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "kind.json").write_text(json.dumps({"kind": "residual"}))
    logtxt = open(run_dir / "train.log", "a")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        logtxt.write(line + "\n")
        logtxt.flush()
    best = train(cfg, run_dir, log)
    log(f"done, best validation score {best:.3f}")


if __name__ == "__main__":
    main()
