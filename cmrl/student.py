"""Camera-only students distilled from the privileged teacher (DAgger), and their trainer.

    scripts/py.sh -m cmrl.student --name cam_vis_gated_s1 --arch vis_gated --seed 1 [--set key=value ...]

Teacher: runs/main_two_gated_s1/best.pt (the state study's method; privileged bottle / table pose and finger
contact). It labels every visited state from the simulator state; the student acts from the camera-phase inputs
only (cmrl.camenv): x_est = teacher normaliser(est_obs, est_goal) (47) + aux (4), and for the visual students the
policy image (depth + bottle mask, 2 x 45 x 80).

Architectures (`arch`):
  mlp_gated  modular, distilled: the teacher's two models (MLPs) fine-tuned on estimated inputs; initialised from
             the teacher (aux input columns zero), gates from the estimate d_hat
  vis_gated  the method with a visual encoder: CNN(depth, mask) shared by a base model and an arm model, each an MLP
             on [x_est, image features]; smooth distance gates from d_hat; trained from scratch
  vis_mono   visual single-network baseline: same inputs and CNN, one MLP for all six actions (width matched to the
             parameter count of vis_gated's two heads), no gates; trained from scratch

DAgger (Ross et al. 2011): per episode the teacher executes with probability beta (1 -> 0 over the first
`beta_frac` of training), otherwise the student (with small exploration noise before the gates). Every visited
state is labelled by the teacher and appended to a FIFO dataset; the student is trained by supervised regression
on the executed (gated) action, plus, for the two-model students, the teacher's raw model outputs where the
teacher's gate for that model is open.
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

from .camenv import AUX_NAMES, CamPickHoldEnv
from .camfwd import extra_obs_dim
from .env import OBS_NAMES, to_base
from .evaluate import load_agent
from .policy import REACH_IDX, Gate, count_params, mlp
from .scene import ROOT
from .train import make_x

N_X = len(OBS_NAMES) + 6          # make_x: obs + goal_b + (goal_b - obj)
N_AUX = len(AUX_NAMES)
ARCHS = ("mlp_gated", "vis_gated", "vis_mono")

DEFAULTS = dict(
    arch="vis_gated", seed=1, device="cuda:0", teacher="main_two_gated_s1", teacher_ckpt="best",
    n_envs=1024, total_env_steps=10_000_000, buffer=163_840, batch=2048, updates_per_iter=2,
    lr=3e-4, lr_final=1e-5, lr_decay_frac=0.3, weight_decay=0.0,
    beta_frac=0.2, explore_noise=0.05, lambda_raw=0.5,
    cam_mode_train="dr", physics_dr=None, bank_size=32768,
    camfwd_overrides=None,     # camera-forward phase: sections merged onto the teacher's camfwd settings (e.g. perception)
    eval_every_iters=1000, eval_episodes=256, val_seed=777, save_every_iters=1000,
    feat_dim=128, hidden=[256, 256, 256],
)


# ---------------------------------------------------------------------------------------------- models
class Encoder(nn.Module):
    """Depth + mask image (2, 45, 80) -> feature vector."""

    def __init__(self, feat=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 16, 5, stride=2), nn.ReLU(),           # 21 x 38
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),          # 10 x 18
            nn.Conv2d(32, 32, 3, stride=2), nn.ReLU(),          # 4 x 8
            nn.Flatten(), nn.Linear(32 * 4 * 8, feat), nn.LayerNorm(feat), nn.ReLU())

    def forward(self, img):
        return self.net(img)


class StudentActor(nn.Module):
    def __init__(self, arch: str, feat=128, hidden=(256, 256, 256), gate_kw=None):
        super().__init__()
        assert arch in ARCHS, arch
        self.arch = arch
        self.visual = arch.startswith("vis")
        self.gated = arch.endswith("gated")
        self.gate = Gate("smooth" if self.gated else "none", **(gate_kw or {}))
        in_dim = N_X + N_AUX + (feat if self.visual else 0)
        if self.visual:
            self.enc = Encoder(feat)
        if self.gated:
            self.base_net = mlp([in_dim, *hidden, 2], nn.Tanh())
            self.arm_net = mlp([in_dim, *hidden, 4], nn.Tanh())
        else:
            heads = count_params(mlp([in_dim, *hidden, 2])) + count_params(mlp([in_dim, *hidden, 4]))
            w = min(range(64, 1024, 2), key=lambda w: abs(count_params(mlp([in_dim, w, w, w, 6])) - heads))
            self.net = mlp([in_dim, w, w, w, 6], nn.Tanh())
            self.mono_width = w

    def features(self, x, img=None):
        if self.visual:
            return torch.cat([x, self.enc(img)], -1)
        return x

    def raw(self, x, img=None):
        h = self.features(x, img)
        if self.gated:
            return torch.cat([self.base_net(h), self.arm_net(h)], -1)
        return self.net(h)

    def apply_gate(self, u, d):
        mb, ma = self.gate(d)
        return torch.cat([u[:, :2] * mb, u[:, 2:] * ma], -1)

    def forward(self, x, d, img=None):
        return self.apply_gate(self.raw(x, img), d)

    def init_from_teacher(self, teacher_actor):
        """mlp_gated: copy the teacher's two MLPs; the extra (aux) input columns start at zero."""
        assert self.arch == "mlp_gated" and teacher_actor.arch == "two_gated"
        for name in ("base_net", "arm_net"):
            src, dst = getattr(teacher_actor, name), getattr(self, name)
            sd = src.state_dict()
            w0 = sd["0.weight"]
            new = dst.state_dict()
            new["0.weight"].zero_()
            new["0.weight"][:, :w0.shape[1]] = w0
            for k, v in sd.items():
                if k != "0.weight":
                    new[k] = v.clone()
            dst.load_state_dict(new)


class Student:
    """Teacher normaliser (frozen, from the teacher's demonstrations) + StudentActor.

    Camera-forward teachers also observe the privileged obstacle state (n_extra values after OBS_NAMES); the student
    never gets it: its state input is the same 47 values as in camera v1, normalised with the teacher's statistics for
    those columns (the obstacle columns are dropped), and it sees obstacles only in the depth image."""

    def __init__(self, cfg, teacher_norm, device, n_extra: int = 0):
        self.cfg, self.dev, self.n_extra = cfg, device, n_extra
        self.norm = copy.deepcopy(teacher_norm).to(device)
        self.actor = StudentActor(cfg["arch"], cfg["feat_dim"], tuple(cfg["hidden"])).to(device)
        n_obs = len(OBS_NAMES)
        self.keep = torch.tensor(list(range(n_obs)) + list(range(n_obs + n_extra, n_obs + n_extra + 6)), device=device)

    def inputs(self, cam):
        est = cam["est_obs"]
        if self.n_extra:
            est = torch.cat([est, torch.zeros(est.shape[0], self.n_extra, device=est.device)], -1)
        xs = self.norm(make_x(est, cam["est_goal"]))
        if self.n_extra:
            xs = xs[:, self.keep]
        x = torch.cat([xs, cam["aux"]], -1)
        return x, cam["img"] if self.actor.visual else None

    @torch.no_grad()
    def act(self, cam, noise=0.0, gen=None):
        x, img = self.inputs(cam)
        u = self.actor.raw(x, img)
        if noise > 0:
            u = torch.clamp(u + noise * torch.randn(u.shape, device=u.device, generator=gen), -1, 1)
        return self.actor.apply_gate(u, cam["d_hat"])

    def state(self):
        return {"actor": self.actor.state_dict(), "norm": self.norm.state_dict(), "cfg": self.cfg}


def load_student(run: Path, ckpt: str, device):
    st = torch.load(run / f"{ckpt}.pt", map_location=device, weights_only=False)
    cfg = st["cfg"]
    teacher, tcfg = load_agent(ROOT / "runs" / cfg["teacher"], cfg["teacher_ckpt"], device)
    s = Student(cfg, teacher.norm, device, n_extra=extra_obs_dim(tcfg.get("camfwd")))
    s.actor.load_state_dict(st["actor"])
    s.norm.load_state_dict(st["norm"])
    s.actor.eval()
    from .camfwd import merge_overrides
    s.camfwd = merge_overrides(tcfg.get("camfwd"), cfg.get("camfwd_overrides"))
    return s, cfg


# ---------------------------------------------------------------------------------------------- dataset
class FIFO:
    def __init__(self, cap, visual, device):
        self.cap, self.n, self.i, self.dev = cap, 0, 0, device
        z = lambda *s, dt=torch.float32: torch.zeros(cap, *s, dtype=dt, device=device)
        self.x, self.d_hat, self.a_t, self.u_t, self.w_t = z(N_X + N_AUX), z(), z(6), z(6), z(6)
        self.img = z(2, 45, 80, dt=torch.float16) if visual else None

    def add(self, x, d_hat, a_t, u_t, w_t, img=None):
        k = x.shape[0]
        idx = (torch.arange(k, device=self.dev) + self.i) % self.cap
        self.x[idx], self.d_hat[idx], self.a_t[idx], self.u_t[idx], self.w_t[idx] = x, d_hat, a_t, u_t, w_t
        if self.img is not None:
            self.img[idx] = img.half()
        self.i = (self.i + k) % self.cap
        self.n = min(self.n + k, self.cap)

    def sample(self, b, gen):
        j = torch.randint(0, self.n, (b,), device=self.dev, generator=gen)
        return (self.x[j], self.d_hat[j], self.a_t[j], self.u_t[j], self.w_t[j],
                self.img[j].float() if self.img is not None else None)


def student_loss(actor: StudentActor, batch, lambda_raw):
    x, d_hat, a_t, u_t, w_t, img = batch
    u = actor.raw(x, img)
    a = actor.apply_gate(u, d_hat)
    loss = ((a - a_t) ** 2).sum(-1).mean()
    info = {"act_mse": float(loss)}
    if actor.gated and lambda_raw > 0:
        lr_ = (((u - u_t) ** 2) * w_t).sum(-1).mean()
        loss = loss + lambda_raw * lr_
        info["raw_mse"] = float(lr_)
    return loss, info


# ---------------------------------------------------------------------------------------------- training
def train(cfg, run_dir: Path, log=print):
    from .cam_evaluate import StudentPolicy, cam_rollout
    dev = torch.device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    teacher, tcfg = load_agent(ROOT / "runs" / cfg["teacher"], cfg["teacher_ckpt"], dev)
    from .camfwd import merge_overrides     # camera-forward teacher: its phase settings, plus student overrides
    cf = merge_overrides(tcfg.get("camfwd"), cfg.get("camfwd_overrides"))     # (e.g. perception, camfwd_v2)
    env = CamPickHoldEnv(cfg["n_envs"], cam_mode=cfg["cam_mode_train"], seed=cfg["seed"], dr=cfg["physics_dr"], camfwd=cf)
    t0 = time.time()
    env.build_bank(cfg["seed"] * 1000 + 17, cfg["bank_size"])
    log(f"visible-start bank: {cfg['bank_size']} layouts in {time.time() - t0:.0f} s")
    val_env = CamPickHoldEnv(cfg["eval_episodes"], cam_mode="nominal", seed=cfg["val_seed"], auto_reset=False, camfwd=cf)
    val_lay = val_env.visible_layouts(cfg["val_seed"], cfg["eval_episodes"])
    st = Student(cfg, teacher.norm, dev, n_extra=extra_obs_dim(cf))
    if cfg["arch"] == "mlp_gated":
        st.actor.init_from_teacher(teacher.actor)
    log(f"student {cfg['arch']}: actor params {count_params(st.actor)}"
        + (f", mono width {st.actor.mono_width}" if hasattr(st.actor, "mono_width") else ""))
    opt = torch.optim.Adam(st.actor.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    buf = FIFO(cfg["buffer"], st.actor.visual, dev)
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 5)
    iters = int(math.ceil(cfg["total_env_steps"] / env.n))
    logf = open(run_dir / "log.jsonl", "a")
    obs, goal = env.reset()
    teacher_exec = torch.ones(env.n, dtype=torch.bool, device=dev)
    best, it_t = -1.0, time.time()
    recent = {"success": [], "term": []}
    plr = None          # failure-weighted layout resampling exists only in the generalisation trainer
    for it in range(1, iters + 1):
        beta = max(0.0, 1.0 - it / max(1.0, cfg["beta_frac"] * iters))
        cam = env.cam
        with torch.no_grad():
            gb = to_base(goal, env.base_pose())
            xt = teacher.norm(make_x(obs, gb))
            u_t = teacher.actor.raw(xt)
            d_true = obs[:, REACH_IDX]
            mb, ma = teacher.actor.gate(d_true)
            a_t = torch.cat([u_t[:, :2] * mb, u_t[:, 2:] * ma], -1)
            w_t = torch.cat([(mb > 0).float().expand(-1, 2), (ma > 0).float().expand(-1, 4)], -1)
            x_s, img = st.inputs(cam)
            buf.add(x_s, cam["d_hat"], a_t, u_t, w_t, img)
            a_s = st.act(cam, noise=cfg["explore_noise"], gen=gen)
            a = torch.where(teacher_exec[:, None], a_t, a_s)
        out = env.step(a)
        done = out.terminated | out.truncated
        if done.any():
            recent["success"].append(out.info["success"][done].float().mean().item())
            recent["term"].append(out.terminated[done].float().mean().item())
            if plr is not None:
                upd = done & ~teacher_exec                      # student-executed episodes that ended this step
                if upd.any():
                    bi = plr["idx"][upd]
                    failed = (~out.info["success"][upd]).float()
                    plr["score"][bi] = cfg["plr_decay"] * plr["score"][bi] + (1 - cfg["plr_decay"]) * failed
                plr["idx"][done.nonzero().squeeze(-1)] = plr["last"]     # layouts drawn by the auto-reset
            draw = torch.rand(env.n, device=dev, generator=gen) < beta
            teacher_exec = torch.where(done, draw, teacher_exec)
        obs, goal = out.obs, out.goal
        # ---- updates
        frac = it / iters
        lr = cfg["lr"] if frac < 1 - cfg["lr_decay_frac"] else \
            cfg["lr_final"] + (cfg["lr"] - cfg["lr_final"]) * (1 - frac) / cfg["lr_decay_frac"]
        for gparam in opt.param_groups:
            gparam["lr"] = lr
        info = {}
        if buf.n >= cfg["batch"]:
            for _ in range(cfg["updates_per_iter"]):
                loss, info = student_loss(st.actor, buf.sample(cfg["batch"], gen), cfg["lambda_raw"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(st.actor.parameters(), 10.0)
                opt.step()
        if it % 50 == 0:
            sps = it * env.n / (time.time() - it_t)
            rs = float(np.mean(recent["success"][-200:])) if recent["success"] else 0.0
            rt = float(np.mean(recent["term"][-200:])) if recent["term"] else 0.0
            extra = {"plr_score_mean": float(plr["score"].mean())} if plr is not None else {}
            logf.write(json.dumps({"iter": it, "env_steps": it * env.n, "beta": beta, "lr": lr, "sps": sps,
                                   "train_success": rs, "train_fail": rt, **info, **extra}) + "\n")
            logf.flush()
            if it % 500 == 0:
                log(f"it {it}/{iters} ({it * env.n / 1e6:.1f}M) sps {sps:.0f} beta {beta:.2f} train succ {rs:.3f} "
                    f"fail {rt:.3f} " + " ".join(f"{k} {v:.4f}" for k, v in info.items()))
        if it % cfg["eval_every_iters"] == 0 or it == iters:
            st.actor.eval()
            m = cam_rollout(StudentPolicy(st), val_env, val_lay)
            st.actor.train()
            mm = {k: v for k, v in m.items() if k != "per_episode_success"}
            logf.write(json.dumps({"iter": it, "env_steps": it * env.n, "val": mm}) + "\n")
            logf.flush()
            log(f"EVAL it {it} ({it * env.n / 1e6:.1f}M): success {m['success']}/{m['n']} coll {m['collision']} "
                f"obst {m.get('obstacle_collision', 0)} "
                f"fell {m['fell_or_tipped']} arm-in-far(true d) {m['arm_active_in_far_true']:.3f} "
                f"base-in-near(true d) {m['base_active_in_near_true']:.3f}")
            if m["success_rate"] > best:
                best = m["success_rate"]
                torch.save(st.state(), run_dir / "best.pt")
                (run_dir / "best.json").write_text(json.dumps({"iter": it, "env_steps": it * env.n, **mm}, indent=1))
        if it % cfg["save_every_iters"] == 0:
            torch.save(st.state(), run_dir / "last.pt")
    torch.save(st.state(), run_dir / "last.pt")
    logf.close()
    return best


def main():
    from .train import parse_set
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default=None, choices=ARCHS)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = copy.deepcopy(DEFAULTS)
    cfg.update(parse_set(args.set))
    if args.arch:
        cfg["arch"] = args.arch
    if args.seed is not None:
        cfg["seed"] = args.seed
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




# ================================================================================================ generalisation phase
# Students of the generalisation phase (configs/gen.yaml, cmrl.genenv), distilled from a gen teacher by the same DAgger
# recipe. Inputs: the estimated state (41, table features = local edge point and normal from the student's own map),
# the goal (6), aux flags (4), optionally the route from the student's map planner (3), the policy depth image
# (CNN, 2 x 45 x 80) and optionally the egocentric map crop (CNN, 3 x 40 x 40: occupied, tall, observed).
GEN_ARCHS = {               # arch: (use_map, use_route, gated)
    "gmap_gated": (True, True, True),        # main: map + route, two models + distance gates
    "gnoroute_gated": (True, False, True),   # ablation: map crop, no route
    "gold_gated": (False, False, True),      # the previous phase's single-frame design retrained on the new scenes
    "gmap_mono": (True, True, False),        # one network, map + route, no gates
}
GEN_DEFAULTS = dict(
    arch="gmap_gated", seed=1, device="cuda:0", teacher="gen_teacher_s1", teacher_ckpt="best",
    n_envs=1024, total_env_steps=15_000_000, buffer=131_072, batch=2048, updates_per_iter=2,
    lr=3e-4, lr_final=1e-5, lr_decay_frac=0.3, weight_decay=0.0,
    beta_frac=0.2, explore_noise=0.05, lambda_raw=0.5,
    cam_mode_train="dr", physics_dr=None, bank_size=32768,
    eval_every_iters=1000, eval_episodes=256, val_seed=777, save_every_iters=1000,
    feat_dim=128, map_feat=64, hidden=[256, 256, 256],
    # further training methods (off by default):
    init=None,        # RUN[/ckpt]: start the actor from that run's checkpoint (continued DAgger), e.g. gen_gmap_gated_s1/best
    plr=0.0,          # failure-weighted layout resampling (prioritised level replay, Jiang et al. 2021): share of the
                      # layout draws taken in proportion to each bank layout's recent student failure score
    plr_decay=0.5,    # score <- decay * score + (1 - decay) * failed (student-executed episodes only)
    prio=0.0,         # share of each training batch drawn in proportion to the sample's last loss (GenFIFO)
    prio_alpha=1.0,
    update_after=0,   # iterations without updates (data collection only): with `init`, all worlds start their
                      # episodes together, so the first buffer holds only early-episode (far-zone) states; updating
                      # on them makes a trained student forget the near-zone behaviour (smoke run: success 247 -> 103
                      # of 256 after 0.2M steps). 600 iterations = one full episode length
)


class MapEncoder(nn.Module):
    """Egocentric map crop (3, 40, 40) -> feature vector."""

    def __init__(self, feat=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2), nn.ReLU(),           # 18 x 18
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),          # 8 x 8
            nn.Conv2d(32, 32, 3, stride=2), nn.ReLU(),          # 3 x 3
            nn.Flatten(), nn.Linear(32 * 3 * 3, feat), nn.LayerNorm(feat), nn.ReLU())

    def forward(self, m):
        return self.net(m)


def gen_keep_cols(use_route: bool):
    """Columns of the teacher's make_x vector (obs 80 + goal 6) the student gets: the base observation, the route
    (optional) and the goal; never the privileged obstacle features."""
    from .genenv import N_BASE, GEN_OBS_NAMES
    n_obs = len(GEN_OBS_NAMES)
    route = list(range(n_obs - 3, n_obs)) if use_route else []
    return list(range(N_BASE)) + route + list(range(n_obs, n_obs + 6))


class GenStudentActor(nn.Module):
    def __init__(self, arch: str, feat=128, map_feat=64, hidden=(256, 256, 256), gate_kw=None):
        super().__init__()
        assert arch in GEN_ARCHS, arch
        self.arch = arch
        self.use_map, self.use_route, self.gated = GEN_ARCHS[arch]
        self.visual = True
        self.gate = Gate("smooth" if self.gated else "none", **(gate_kw or {}))
        self.n_x = len(gen_keep_cols(self.use_route)) + N_AUX
        in_dim = self.n_x + feat + (map_feat if self.use_map else 0)
        self.enc = Encoder(feat)
        if self.use_map:
            self.menc = MapEncoder(map_feat)
        if self.gated:
            self.base_net = mlp([in_dim, *hidden, 2], nn.Tanh())
            self.arm_net = mlp([in_dim, *hidden, 4], nn.Tanh())
        else:
            heads = count_params(mlp([in_dim, *hidden, 2])) + count_params(mlp([in_dim, *hidden, 4]))
            w = min(range(64, 1024, 2), key=lambda w: abs(count_params(mlp([in_dim, w, w, w, 6])) - heads))
            self.net = mlp([in_dim, w, w, w, 6], nn.Tanh())
            self.mono_width = w

    def features(self, x, img, mp=None):
        f = [x, self.enc(img)]
        if self.use_map:
            f.append(self.menc(mp))
        return torch.cat(f, -1)

    def raw(self, x, img, mp=None):
        h = self.features(x, img, mp)
        if self.gated:
            return torch.cat([self.base_net(h), self.arm_net(h)], -1)
        return self.net(h)

    def apply_gate(self, u, d):
        mb, ma = self.gate(d)
        return torch.cat([u[:, :2] * mb, u[:, 2:] * ma], -1)

    def forward(self, x, d, img, mp=None):
        return self.apply_gate(self.raw(x, img, mp), d)


class GenStudent:
    """Teacher normaliser (frozen) + GenStudentActor. Same interface as Student (inputs / act / state)."""

    def __init__(self, cfg, teacher_norm, device):
        from .genenv import N_BASE, GEN_OBS_NAMES
        self.cfg, self.dev = cfg, device
        self.norm = copy.deepcopy(teacher_norm).to(device)
        self.actor = GenStudentActor(cfg["arch"], cfg["feat_dim"], cfg["map_feat"], tuple(cfg["hidden"])).to(device)
        self.keep = torch.tensor(gen_keep_cols(self.actor.use_route), device=device)
        self.n_base, self.n_obs = N_BASE, len(GEN_OBS_NAMES)

    def inputs(self, cam):
        est = cam["est_obs"]
        n = est.shape[0]
        full = torch.zeros(n, self.n_obs, device=est.device)
        full[:, :self.n_base] = est
        full[:, -3:] = cam["route"]
        xs = self.norm(make_x(full, cam["est_goal"]))[:, self.keep]
        x = torch.cat([xs, cam["aux"]], -1)
        return x, cam["img"], (cam["map"] if self.actor.use_map else None)

    @torch.no_grad()
    def act(self, cam, noise=0.0, gen=None):
        x, img, mp = self.inputs(cam)
        u = self.actor.raw(x, img, mp)
        if noise > 0:
            u = torch.clamp(u + noise * torch.randn(u.shape, device=u.device, generator=gen), -1, 1)
        return self.actor.apply_gate(u, cam["d_hat"])

    def state(self):
        return {"actor": self.actor.state_dict(), "norm": self.norm.state_dict(), "cfg": self.cfg}


class GenFIFO:
    """DAgger dataset; images and map crops stored as uint8 (depth / 4 m and occupancy quantised to 1/255).
    Optional error-prioritised sampling (`prio` share of each batch drawn in proportion to the sample's last training
    loss ** alpha, the rest uniform; new samples enter with the running mean loss): concentrates the updates on the
    rare states the student still imitates badly (prioritised replay, Schaul et al. 2016, used here for supervised
    DAgger data)."""

    def __init__(self, cap, n_x, use_map, device):
        self.cap, self.n, self.i, self.dev = cap, 0, 0, device
        z = lambda *s, dt=torch.float32: torch.zeros(cap, *s, dtype=dt, device=device)
        self.x, self.d_hat, self.a_t, self.u_t, self.w_t = z(n_x), z(), z(6), z(6), z(6)
        self.img = z(2, 45, 80, dt=torch.uint8)
        self.mp = z(3, 40, 40, dt=torch.uint8) if use_map else None
        self.err, self.err_mean, self.last_idx = z(), 1.0, None

    def add(self, x, d_hat, a_t, u_t, w_t, img, mp=None):
        k = x.shape[0]
        idx = (torch.arange(k, device=self.dev) + self.i) % self.cap
        self.x[idx], self.d_hat[idx], self.a_t[idx], self.u_t[idx], self.w_t[idx] = x, d_hat, a_t, u_t, w_t
        self.err[idx] = self.err_mean
        self.img[idx] = (img.clamp(0, 1) * 255).round().to(torch.uint8)
        if self.mp is not None:
            self.mp[idx] = (mp.clamp(0, 1) * 255).round().to(torch.uint8)
        self.i = (self.i + k) % self.cap
        self.n = min(self.n + k, self.cap)

    def update_err(self, ls):
        """Per-sample losses (b,) of the last sampled batch."""
        self.err[self.last_idx] = ls
        self.err_mean = 0.99 * self.err_mean + 0.01 * float(ls.mean())

    def sample(self, b, gen, prio=0.0, alpha=1.0):
        j = torch.randint(0, self.n, (b,), device=self.dev, generator=gen)
        k = int(round(b * prio))
        if k > 0:
            p = self.err[:self.n].clamp(min=1e-8) ** alpha
            j = torch.cat([torch.multinomial(p, k, replacement=True, generator=gen), j[k:]])
        self.last_idx = j
        mp = self.mp[j].float() / 255 if self.mp is not None else None
        return self.x[j], self.d_hat[j], self.a_t[j], self.u_t[j], self.w_t[j], self.img[j].float() / 255, mp


def gen_student_loss(actor, batch, lambda_raw, per_sample=False):
    x, d_hat, a_t, u_t, w_t, img, mp = batch
    u = actor.raw(x, img, mp)
    a = actor.apply_gate(u, d_hat)
    ls = ((a - a_t) ** 2).sum(-1)
    info = {"act_mse": float(ls.mean())}
    if actor.gated and lambda_raw > 0:
        lr_ = (((u - u_t) ** 2) * w_t).sum(-1)
        ls = ls + lambda_raw * lr_
        info["raw_mse"] = float(lr_.mean())
    loss = ls.mean()
    return (loss, info, ls.detach()) if per_sample else (loss, info)


def val_score(m):
    """Checkpoint selection for the generalisation students (navigation first): share of episodes that reached the
    near zone minus the share with any collision (obstacle, wall, table); success breaks ties."""
    n = m["n"]
    return m["reached_near"] / n - (m["obstacle_collision"] + m["table_collision"]) / n + 1e-3 * m["success"] / n


def train_gen_student(cfg, run_dir: Path, log=print):
    from .gen_evaluate import StudentPolicy, gen_rollout
    from .genenv import GenEnv
    dev = torch.device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    teacher, tcfg = load_agent(ROOT / "runs" / cfg["teacher"], cfg["teacher_ckpt"], dev)
    G = tcfg["gen"]
    t0 = time.time()
    env = GenEnv(cfg["n_envs"], gen=G, family=tcfg.get("gen_family", "train"), perception=True,
                 cam_mode=cfg["cam_mode_train"], seed=cfg["seed"], dr=cfg["physics_dr"], device=cfg["device"])
    env.build_bank(cfg["seed"] * 1000 + 17, cfg["bank_size"])
    val_env = GenEnv(cfg["eval_episodes"], gen=G, family=tcfg.get("gen_family", "train"), perception=True,
                     cam_mode="nominal", seed=cfg["val_seed"], auto_reset=False, device=cfg["device"])
    val_lay = val_env.layouts_cached(cfg["val_seed"], cfg["eval_episodes"])
    log(f"layouts: bank {cfg['bank_size']} + validation {cfg['eval_episodes']} in {time.time() - t0:.0f} s")
    st = GenStudent(cfg, teacher.norm, dev)
    log(f"student {cfg['arch']}: actor params {count_params(st.actor)}"
        + (f", mono width {st.actor.mono_width}" if hasattr(st.actor, "mono_width") else ""))
    if cfg.get("init"):
        run_, _, ck_ = str(cfg["init"]).partition("/")
        sd = torch.load(ROOT / "runs" / run_ / f"{ck_ or 'best'}.pt", map_location=dev, weights_only=False)
        assert sd["cfg"]["arch"] == cfg["arch"], (sd["cfg"]["arch"], cfg["arch"])
        st.actor.load_state_dict(sd["actor"])
        log(f"actor initialised from runs/{run_}/{ck_ or 'best'}.pt")
    plr = None
    if cfg.get("plr", 0) > 0:          # failure-weighted resampling of the training layout bank
        B = len(env.bank[0])
        plr = {"score": torch.full((B,), 0.5, device=dev), "idx": torch.zeros(env.n, dtype=torch.long, device=dev),
               "last": None}

        def plr_sample(k):
            w = (1 - cfg["plr"]) / B + cfg["plr"] * plr["score"] / plr["score"].sum().clamp(min=1e-6)
            i = torch.multinomial(w, k, replacement=True, generator=env.g)
            plr["last"] = i
            return tuple(b[i] for b in env.bank)
        env.sample_layout = plr_sample
        log(f"PLR: {cfg['plr']:.2f} of the draws weighted by the student failure score (decay {cfg['plr_decay']})")
    opt = torch.optim.Adam(st.actor.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    buf = GenFIFO(cfg["buffer"], st.actor.n_x, st.actor.use_map, dev)
    gen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 5)
    iters = int(math.ceil(cfg["total_env_steps"] / env.n))
    logf = open(run_dir / "log.jsonl", "a")
    obs, goal = env.reset()
    if plr is not None:
        plr["idx"][:] = plr["last"]
    teacher_exec = torch.ones(env.n, dtype=torch.bool, device=dev)
    best, it_t = -1e9, time.time()
    recent = {"success": [], "term": []}
    for it in range(1, iters + 1):
        beta = max(0.0, 1.0 - it / max(1.0, cfg["beta_frac"] * iters))
        cam = env.cam
        with torch.no_grad():
            gb = to_base(goal, env.base_pose())
            xt = teacher.norm(make_x(obs, gb))
            u_t = teacher.actor.raw(xt)
            mb, ma = teacher.actor.gate(obs[:, REACH_IDX])
            a_t = torch.cat([u_t[:, :2] * mb, u_t[:, 2:] * ma], -1)
            w_t = torch.cat([(mb > 0).float().expand(-1, 2), (ma > 0).float().expand(-1, 4)], -1)
            x_s, img, mp = st.inputs(cam)
            buf.add(x_s, cam["d_hat"], a_t, u_t, w_t, img, mp)
            a_s = st.act(cam, noise=cfg["explore_noise"], gen=gen)
            a = torch.where(teacher_exec[:, None], a_t, a_s)
        out = env.step(a)
        done = out.terminated | out.truncated
        if done.any():
            recent["success"].append(out.info["success"][done].float().mean().item())
            recent["term"].append(out.terminated[done].float().mean().item())
            if plr is not None:
                upd = done & ~teacher_exec                      # student-executed episodes that ended this step
                if upd.any():
                    bi = plr["idx"][upd]
                    failed = (~out.info["success"][upd]).float()
                    plr["score"][bi] = cfg["plr_decay"] * plr["score"][bi] + (1 - cfg["plr_decay"]) * failed
                plr["idx"][done.nonzero().squeeze(-1)] = plr["last"]     # layouts drawn by the auto-reset
            draw = torch.rand(env.n, device=dev, generator=gen) < beta
            teacher_exec = torch.where(done, draw, teacher_exec)
        obs, goal = out.obs, out.goal
        frac = it / iters
        lr = cfg["lr"] if frac < 1 - cfg["lr_decay_frac"] else \
            cfg["lr_final"] + (cfg["lr"] - cfg["lr_final"]) * (1 - frac) / cfg["lr_decay_frac"]
        for gparam in opt.param_groups:
            gparam["lr"] = lr
        info = {}
        if buf.n >= cfg["batch"] and it > cfg["update_after"]:
            for _ in range(cfg["updates_per_iter"]):
                loss, info, ls = gen_student_loss(st.actor, buf.sample(cfg["batch"], gen, cfg["prio"], cfg["prio_alpha"]),
                                                  cfg["lambda_raw"], per_sample=True)
                buf.update_err(ls)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(st.actor.parameters(), 10.0)
                opt.step()
        if it % 50 == 0:
            sps = it * env.n / (time.time() - it_t)
            rs = float(np.mean(recent["success"][-200:])) if recent["success"] else 0.0
            rt = float(np.mean(recent["term"][-200:])) if recent["term"] else 0.0
            extra = {"plr_score_mean": float(plr["score"].mean())} if plr is not None else {}
            logf.write(json.dumps({"iter": it, "env_steps": it * env.n, "beta": beta, "lr": lr, "sps": sps,
                                   "train_success": rs, "train_fail": rt, **info, **extra}) + "\n")
            logf.flush()
            if it % 500 == 0:
                log(f"it {it}/{iters} ({it * env.n / 1e6:.1f}M) sps {sps:.0f} beta {beta:.2f} train succ {rs:.3f} "
                    f"fail {rt:.3f} " + " ".join(f"{k} {v:.4f}" for k, v in info.items()))
        if it % cfg["eval_every_iters"] == 0 or it == iters:
            st.actor.eval()
            m = gen_rollout(StudentPolicy(st), val_env, val_lay)
            st.actor.train()
            mm = {k: v for k, v in m.items() if k != "per_episode"}
            sc = val_score(m)
            logf.write(json.dumps({"iter": it, "env_steps": it * env.n, "val": mm, "score": sc}) + "\n")
            logf.flush()
            log(f"EVAL it {it} ({it * env.n / 1e6:.1f}M): reached {m['reached_near']}/{m['n']} success {m['success']} "
                f"obst {m['obstacle_collision']} table {m['table_collision']} fell {m['fell_or_tipped']} "
                f"timeout {m['timeout']} head {m['heading_err_deg_mean']:.1f} wrong {m['wrong_way_frac']:.3f} "
                f"arm-in-far {m['arm_active_in_far_true']:.3f} base-in-near {m['base_active_in_near_true']:.3f} score {sc:.3f}")
            if sc > best:
                best = sc
                torch.save(st.state(), run_dir / "best.pt")
                (run_dir / "best.json").write_text(json.dumps({"iter": it, "env_steps": it * env.n, "score": sc, **mm}, indent=1))
        if it % cfg["save_every_iters"] == 0:
            torch.save(st.state(), run_dir / "last.pt")
    torch.save(st.state(), run_dir / "last.pt")
    logf.close()
    return best


def load_gen_student(run: Path, ckpt: str, device):
    st = torch.load(run / f"{ckpt}.pt", map_location=device, weights_only=False)
    cfg = st["cfg"]
    teacher, tcfg = load_agent(ROOT / "runs" / cfg["teacher"], cfg["teacher_ckpt"], device)
    s = GenStudent(cfg, teacher.norm, device)
    s.actor.load_state_dict(st["actor"])
    s.norm.load_state_dict(st["norm"])
    s.actor.eval()
    s.gen = tcfg["gen"]
    return s, cfg


def main_gen():
    from .train import parse_set
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default=None, choices=list(GEN_ARCHS))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = copy.deepcopy(GEN_DEFAULTS)
    cfg.update(parse_set(args.set))
    if args.arch:
        cfg["arch"] = args.arch
    if args.seed is not None:
        cfg["seed"] = args.seed
    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "kind.json").write_text(json.dumps({"kind": "gen_student"}))
    logtxt = open(run_dir / "train.log", "a")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        logtxt.write(line + "\n")
        logtxt.flush()

    best = train_gen_student(cfg, run_dir, log)
    log(f"done, best validation score {best:.3f}")


if __name__ == "__main__":
    import sys as _sys
    if "--gen" in _sys.argv:                 # generalisation-phase students: scripts/py.sh -m cmrl.student --gen ...
        _sys.argv.remove("--gen")
        main_gen()
    else:
        main()
