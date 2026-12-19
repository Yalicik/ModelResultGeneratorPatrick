"""Smoothness, payload, tracking, safety and policy-sensitivity metrics for evaluation rollouts.

Success alone does not say whether a policy will run well on Patrick: a policy can succeed with chattering,
saturated or stop-and-go commands that wear the Dynamixel servos and the Kobuki, shake the bottle, or break under
the small timing and sensing differences of the real robot. These metrics are computed on the rollouts of
cmrl.train.evaluate (via its `recorder` hook) from the executed trajectory, not only from the policy output.

Per episode (alive steps only, control rate fs = 10 Hz), then summarised over episodes (mean and median), once over
all episodes with >= MIN_STEPS steps and once over successful episodes only (failed episodes end early, which biases
their numbers; the success-only summary compares like with like):

Smoothness of commands (policy output, per channel group base = (v, w), arm = 3 joint increments):
  caps_sm_*      Mysore et al. 2021 (CAPS) smoothness Sm = 2/(n fs) sum_i M_i f_i over the action spectrum, lower is
                 smoother; 0 for a channel that never changes.
  hf_frac_*      fraction of the (non-DC) action power above fs/4 = 2.5 Hz: chatter. NaN-free mean over episodes with motion.
  sat_*          fraction of steps with an action at the limit (|a| >= 0.98): bang-bang control.
  slew_frac      fraction of steps where the base slew limiter clipped the command (the policy asks for more
                 acceleration than the Kobuki gives).
Smoothness of motion (executed trajectory):
  sparc_tcp, sparc_base   spectral arc length (Balasubramanian et al. 2015) of the TCP speed (world) and the base
                 planar speed; closer to 0 is smoother, stop-and-go and oscillation make it more negative.
  ldlj_tcp, ldlj_base     log dimensionless jerk of the same velocity vectors (duration and amplitude normalised);
                 closer to 0 is smoother.
  rev_arm, rev_base_w, rev_base_v   direction reversals per second (arm: summed over the 3 joints, from measured
                 joint velocity; base yaw rate measured; base forward command), ignoring |x| below a dead zone.
  acc_arm_rms, acc_arm_p99   arm joint acceleration (rad/s^2) from measured joint velocities.
  acc_base_peak  peak forward acceleration of the base (m/s^2).
  zone_switches  gate-zone changes per episode (far / gray / near); a clean approach needs 2, more is gate chatter.
Payload (while the bottle is held and lifted):
  hold_tilt_max  maximum bottle tilt (deg);  hold_angvel_rms  RMS bottle angular velocity (rad/s);
  grip_force_cv  coefficient of variation of the two finger touch forces (grip steadiness).
Tracking (does the policy ask for motion the actuators can follow?):
  track_arm_mean, track_arm_p95   |arm target - measured angle| (rad);  track_v, track_w  |command - measured|.
Safety margin:
  min_clearance  minimum footprint-to-table distance (m), summarised with its 5th percentile as well;
  v_near_table   peak base speed while the footprint is within 0.10 m of the table (m/s).
Policy sensitivity (agents only, `policy_sensitivity`): empirical local Lipschitz constant ||pi(x + delta) - pi(x)||
/ ||delta|| on visited states, delta random with norm eps in the normalised input space; mean and 95th percentile.
Large values mean small sensing errors produce large command changes, which transfers badly.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .env import PickHoldEnv
from .policy import REACH_IDX

MIN_STEPS = 10
HF_FRAC = 0.25          # high-frequency band starts at HF_FRAC * fs
REV_THR = {"arm": 0.05, "base_w": 0.05, "base_v": 0.01}    # dead zones for reversal counting (rad/s, m/s)
NEAR_TABLE = 0.10


# ---------------------------------------------------------------------------------------------- signal metrics
def caps_sm(x: np.ndarray, fs: float) -> float:
    """CAPS smoothness Sm of one channel (Mysore et al. 2021): 2/(n fs) sum M_i f_i, M_i = |FFT| / N."""
    n = len(x)
    if n < 4:
        return float("nan")
    M = np.abs(np.fft.rfft(x)) / n
    f = np.fft.rfftfreq(n, 1.0 / fs)
    return float(2.0 / (len(f) * fs) * np.sum(M * f))


def hf_frac(x: np.ndarray, fs: float, frac: float = HF_FRAC) -> float:
    """Fraction of non-DC power above frac * fs. NaN if the signal does not change."""
    n = len(x)
    if n < 4:
        return float("nan")
    P = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(n, 1.0 / fs)
    tot = P[1:].sum()
    if tot < 1e-12:
        return float("nan")
    return float(P[f > frac * fs].sum() / tot)


def sparc(speed: np.ndarray, fs: float, padlevel: int = 4, fc: float = 10.0, amp_th: float = 0.05) -> float:
    """Spectral arc length (Balasubramanian et al. 2015) of a speed profile. Closer to 0 = smoother."""
    if len(speed) < 4 or np.max(np.abs(speed)) < 1e-6:
        return float("nan")
    nfft = int(2 ** (math.ceil(math.log2(len(speed))) + padlevel))
    f = np.arange(0, fs, fs / nfft)
    Mf = np.abs(np.fft.fft(speed, nfft))
    Mf = Mf / Mf.max()
    fc = min(fc, fs / 2)
    sel = f <= fc
    f_sel, M_sel = f[sel], Mf[sel]
    idx = np.nonzero(M_sel >= amp_th)[0]
    f_sel, M_sel = f_sel[idx[0]:idx[-1] + 1], M_sel[idx[0]:idx[-1] + 1]
    if len(f_sel) < 2:
        return 0.0
    df = np.diff(f_sel) / (f_sel[-1] - f_sel[0])
    return float(-np.sum(np.sqrt(df ** 2 + np.diff(M_sel) ** 2)))


def ldlj(vel: np.ndarray, fs: float) -> float:
    """Log dimensionless jerk of a velocity signal (N,) or (N, k): -ln(T^3 / v_peak^2 * int |jerk|^2 dt)."""
    vel = vel.reshape(len(vel), -1)
    if len(vel) < 5:
        return float("nan")
    vpk = np.max(np.linalg.norm(vel, axis=-1))
    if vpk < 1e-6:
        return float("nan")
    jerk = np.diff(vel, 2, axis=0) * fs * fs
    T = len(vel) / fs
    dj = T ** 3 / vpk ** 2 * np.sum(np.sum(jerk ** 2, -1)) / fs
    return float(-np.log(max(dj, 1e-12)))


def reversals(x: np.ndarray, thr: float) -> int:
    """Sign changes of x, ignoring samples with |x| < thr (dead zone)."""
    s = np.sign(x[np.abs(x) >= thr])
    return int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0


def zone_labels(d: np.ndarray, d_near: float, d_far: float) -> np.ndarray:
    return np.where(d >= d_far, 0, np.where(d <= d_near, 2, 1))


# ---------------------------------------------------------------------------------------------- recorder
class Recorder:
    """Per-step trajectory recorder for cmrl.train.evaluate(recorder=...). Keeps tensors on the device and moves
    them to the CPU once in `finish`."""

    def __init__(self, env: PickHoldEnv, keep_inputs: bool = False):
        self.env, self.keep_inputs = env, keep_inputs
        self.rows: dict[str, list] = {}

    def _put(self, k, v):
        # always copy: simulator buffers (site_xpos, ...) and env state (arm_goal) are updated in place
        self.rows.setdefault(k, []).append(v.detach().clone() if v.dtype == torch.bool else v.detach().float().clone())

    @torch.no_grad()
    def __call__(self, obs, goal_b, a, out, alive):
        env, d = self.env, self.env.d
        base = out.info["base_next"]
        c, s = torch.cos(base[:, 2]), torch.sin(base[:, 2])
        bv = d.qvel[:, env.bd:env.bd + 6]
        self._put("alive", alive)
        self._put("a", a)
        self._put("a_exec", env.last_exec)
        self._put("cmd", env.cmd)
        self._put("v_act", torch.stack([c * bv[:, 0] + s * bv[:, 1], bv[:, 5]], -1))
        self._put("base_xy", base[:, :2])
        self._put("q", torch.stack([d.qpos[:, i] for i in env.arm_q], -1))
        self._put("dq", torch.stack([d.qvel[:, i] for i in env.arm_d], -1))
        self._put("goal", env.arm_goal[:, :3])
        self._put("tcp", env.tcp_world())
        self._put("tilt", out.info["tilt"])
        self._put("held_lifted", out.info["held"] & out.info["lifted"])
        self._put("obj_w", torch.linalg.norm(d.qvel[:, env.od + 3:env.od + 6], dim=-1))
        sd = d.sensordata
        self._put("touch", torch.stack([sd[:, env.s_touch[0]], sd[:, env.s_touch[1]]], -1))
        self._put("clear", env.footprint_clearance(base[:, :2]))
        self._put("reach", obs[:, REACH_IDX])
        if self.keep_inputs and goal_b is not None:
            self._put("obs", obs)
            self._put("goal_b", goal_b)

    def finish(self) -> dict[str, np.ndarray]:
        """(T, n, ...) numpy arrays."""
        return {k: torch.stack(v).cpu().numpy() for k, v in self.rows.items()}

    def inputs(self):
        """Visited (obs, goal_b) on alive steps, for policy_sensitivity (device tensors)."""
        alive = torch.stack(self.rows["alive"])
        obs, gb = torch.stack(self.rows["obs"]), torch.stack(self.rows["goal_b"])
        return obs[alive], gb[alive]


# ---------------------------------------------------------------------------------------------- per-episode metrics
def episode_metrics(tr: dict[str, np.ndarray], env: PickHoldEnv, d_near: float, d_far: float) -> list[dict]:
    fs = 1.0 / env.dt
    lim = np.array([env.acc_v * env.dt, env.acc_w * env.dt])
    vmax = np.array([env.max_v, env.max_w])
    T, n = tr["alive"].shape
    out = []
    for i in range(n):
        al = tr["alive"][:, i]
        L = int(al.sum())                # alive steps are a prefix (episodes end at the first terminal step)
        if L < MIN_STEPS:
            out.append(None)
            continue
        g = lambda k: tr[k][:L, i]
        a, ae, cmd, v_act = g("a"), g("a_exec"), g("cmd"), g("v_act")
        dur = L / fs
        m = {}
        m["caps_sm_base"] = float(np.mean([caps_sm(a[:, j], fs) for j in (0, 1)]))
        m["caps_sm_arm"] = float(np.mean([caps_sm(a[:, j], fs) for j in (2, 3, 4)]))
        m["hf_frac_base"] = hf_frac_group(a[:, :2], fs)
        m["hf_frac_arm"] = hf_frac_group(a[:, 2:5], fs)
        m["sat_base"] = float(np.mean(np.abs(a[:, :2]).max(-1) >= 0.98))
        m["sat_arm"] = float(np.mean(np.abs(a[:, 2:5]).max(-1) >= 0.98))
        tgt = np.clip(ae[:, :2], -1, 1) * vmax
        m["slew_frac"] = float(np.mean((np.abs(tgt - cmd) > 1e-4).any(-1)))
        tcp_v = np.diff(g("tcp"), axis=0) * fs
        base_v = np.diff(g("base_xy"), axis=0) * fs
        m["sparc_tcp"] = sparc(np.linalg.norm(tcp_v, axis=-1), fs)
        m["sparc_base"] = sparc(np.linalg.norm(base_v, axis=-1), fs)
        m["ldlj_tcp"] = ldlj(tcp_v, fs)
        m["ldlj_base"] = ldlj(base_v, fs)
        dq = g("dq")
        m["rev_arm"] = sum(reversals(dq[:, j], REV_THR["arm"]) for j in range(3)) / dur
        m["rev_base_w"] = reversals(v_act[:, 1], REV_THR["base_w"]) / dur
        m["rev_base_v"] = reversals(cmd[:, 0], REV_THR["base_v"]) / dur
        acc = np.diff(dq, axis=0) * fs
        m["acc_arm_rms"] = float(np.sqrt(np.mean(acc ** 2)))
        m["acc_arm_p99"] = float(np.percentile(np.abs(acc), 99))
        m["acc_base_peak"] = float(np.max(np.abs(np.diff(v_act[:, 0]) * fs)))
        z = zone_labels(g("reach"), d_near, d_far)
        m["zone_switches"] = int(np.sum(z[1:] != z[:-1]))
        hl = g("held_lifted")
        if hl.sum() >= 5:
            m["hold_tilt_max"] = float(g("tilt")[hl].max())
            m["hold_angvel_rms"] = float(np.sqrt(np.mean(g("obj_w")[hl] ** 2)))
            f = g("touch")[hl]
            m["grip_force_cv"] = float(np.mean(f.std(0) / np.maximum(f.mean(0), 1e-6)))
        err = np.abs(g("goal") - g("q"))
        m["track_arm_mean"] = float(err.mean())
        m["track_arm_p95"] = float(np.percentile(err, 95))
        m["track_v"] = float(np.mean(np.abs(cmd[:, 0] - v_act[:, 0])))
        m["track_w"] = float(np.mean(np.abs(cmd[:, 1] - v_act[:, 1])))
        cl = g("clear")
        m["min_clearance"] = float(cl.min())
        near = cl < NEAR_TABLE
        m["v_near_table"] = float(np.abs(v_act[near, 0]).max()) if near.any() else 0.0
        out.append(m)
    return out


def hf_frac_group(x: np.ndarray, fs: float) -> float:
    """High-frequency power fraction of a channel group (power summed over channels)."""
    if len(x) < 4:
        return float("nan")
    P = (np.abs(np.fft.rfft(x - x.mean(0), axis=0)) ** 2).sum(-1)
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    tot = P[1:].sum()
    return float(P[f > HF_FRAC * fs].sum() / tot) if tot > 1e-12 else float("nan")


def summarize(per_ep: list, success: list | None = None) -> dict:
    """{metric: {"mean", "median", "n"}} over episodes (optionally successful ones only). min_clearance also p05."""
    eps = [m for j, m in enumerate(per_ep) if m is not None and (success is None or success[j])]
    keys = sorted({k for m in eps for k in m})
    res = {}
    for k in keys:
        v = np.array([m[k] for m in eps if k in m and m[k] is not None and np.isfinite(m[k])], float)
        if len(v) == 0:
            continue
        res[k] = {"mean": float(v.mean()), "median": float(np.median(v)), "n": int(len(v))}
        if k == "min_clearance":
            res[k]["p05"] = float(np.percentile(v, 5))
    return res


# ---------------------------------------------------------------------------------------------- policy sensitivity
@torch.no_grad()
def policy_sensitivity(agent, obs: torch.Tensor, goal_b: torch.Tensor, eps=(0.01, 0.05), n_states: int = 4096,
                       n_dirs: int = 8, seed: int = 0) -> dict:
    """Empirical local Lipschitz constant of the deterministic policy on visited states.

    delta: random direction in the normalised observation space (goal unperturbed), norm eps; the raw observation is
    perturbed by delta * std, so the gate input (reach_dist) is perturbed consistently with what the network sees.
    Returns {f"lip_eps{eps}": {"mean", "p95", "max_dir_mean"}}: mean / p95 over states of the mean over directions,
    and the mean over states of the worst direction."""
    gen = torch.Generator(device=obs.device).manual_seed(seed)
    if len(obs) > n_states:
        idx = torch.randperm(len(obs), generator=gen, device=obs.device)[:n_states]
        obs, goal_b = obs[idx], goal_b[idx]
    k, D = len(obs), obs.shape[1]
    std = agent.norm.std[:D]
    a0 = agent.act(obs, goal_b, explore=False)
    res = {}
    for e in eps:
        u = torch.randn(k, n_dirs, D, generator=gen, device=obs.device)
        u = u / torch.linalg.norm(u, dim=-1, keepdim=True)
        o = (obs[:, None] + e * u * std).reshape(k * n_dirs, D)
        g = goal_b[:, None].expand(k, n_dirs, goal_b.shape[1]).reshape(k * n_dirs, -1)
        a1 = agent.act(o, g, explore=False).reshape(k, n_dirs, -1)
        L = torch.linalg.norm(a1 - a0[:, None], dim=-1) / e
        per_state = L.mean(1)
        res[f"lip_eps{e}"] = {"mean": float(per_state.mean()), "p95": float(torch.quantile(per_state, 0.95)),
                              "max_dir_mean": float(L.max(1).values.mean())}
    return res


def full_metrics(tr, env, d_near, d_far, per_episode_success) -> dict:
    per_ep = episode_metrics(tr, env, d_near, d_far)
    return {"smooth": summarize(per_ep), "smooth_success": summarize(per_ep, per_episode_success)}
