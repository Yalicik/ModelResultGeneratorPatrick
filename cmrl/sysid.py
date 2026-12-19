"""System identification for sim-to-real (hardware plan, Phase C): fit the same small dynamic models to Patrick's
run logs and to the simulator's response to the same command profiles, then compare.

    scripts/py.sh -m cmrl.sysid fit LOGDIR [LOGDIR ...] [--out FILE]        # patrick_robot run logs (samples.csv)
    scripts/py.sh -m cmrl.sysid sim --kind base|arm --out LOGDIR [--perturb delay_ticks=2 servo_scale=0.8 ...]
    scripts/py.sh -m cmrl.sysid compare REAL.json SIM.json                  # parameters side by side + settings

Logs come from deploy/hw/hw_traces.py (base / arm profiles; the `phase` column names the profile and repeat).
`sim` drives the training model (robot/mjcf via cmrl.env, CPU MuJoCo at the physics step) with the same profiles at
the same 50 Hz command rate and writes a log in the same format, so the identical fit runs on both.

Models (per profile segment, state reset at each segment start, 50 Hz):
  base, per axis (forward speed v, yaw rate w): delayed first-order lag
      y[k] = y[k-1] + (1 - exp(-dt/tau)) * (g * u[k-d] - y[k-1])                 params d (ticks), tau (s), g
  arm, per joint: delayed, rate-limited first-order lag (the simulator's servo: target slewed at servo speed, then a
  stiff position loop)
      x[k] = x[k-1] + clip((1 - exp(-dt/tau)) * (r[k-d] - x[k-1]), -vmax*dt, vmax*dt)    params d, tau, vmax
Fit: grid over d (0..15 ticks), Nelder-Mead over the rest, on the training segments; validation on held-out
segments (base: the policy-like sequence `policy_like_val`; arm: the `_ramp` profiles), RMSE and R^2.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ARM = ("shoulder_yaw", "elbow_pitch", "wrist_roll")


# ---------------------------------------------------------------------------------------------- logs
def load_log(d: Path) -> dict:
    rows = list(csv.DictReader(open(Path(d) / "samples.csv")))
    out = {}
    for k in rows[0]:
        if k == "phase":
            out[k] = [r[k] for r in rows]
        else:
            out[k] = np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
    return out


def segments(log: dict, key_filter=None):
    """[(phase name, start, end)] of consecutive rows with the same phase."""
    ph, segs, s = log["phase"], [], 0
    for i in range(1, len(ph) + 1):
        if i == len(ph) or ph[i] != ph[s]:
            if key_filter is None or key_filter(ph[s]):
                segs.append((ph[s], s, i))
            s = i
    return segs


# ---------------------------------------------------------------------------------------------- models
def sim_lag(u, y0, d, tau, g, dt):
    a = 1.0 - math.exp(-dt / max(tau, 1e-4))
    y = np.empty_like(u)
    prev = y0
    for k in range(len(u)):
        uk = u[k - d] if k >= d else u[0]
        prev = prev + a * (g * uk - prev)
        y[k] = prev
    return y


def sim_rate(r, x0, d, tau, vmax, dt):
    a = 1.0 - math.exp(-dt / max(tau, 1e-4))
    x = np.empty_like(r)
    prev, cap = x0, max(vmax, 1e-3) * dt
    for k in range(len(r)):
        rk = r[k - d] if k >= d else r[0]
        prev = prev + min(max(a * (rk - prev), -cap), cap)
        x[k] = prev
    return x


def _grid_loss(segs, kind, d, P1, P2, dt):
    """Vectorised loss over a parameter grid (P1, P2 flat arrays): kind "lag" (tau, g) or "rate" (tau, vmax)."""
    a = 1.0 - np.exp(-dt / np.maximum(P1, 1e-4))
    tot = np.zeros_like(P1)
    n = 0
    for u, y in segs:
        prev = np.full_like(P1, y[0])
        for k in range(len(u)):
            uk = u[k - d] if k >= d else u[0]
            if kind == "lag":
                prev = prev + a * (P2 * uk - prev)
            else:
                prev = prev + np.clip(a * (uk - prev), -P2 * dt, P2 * dt)
            tot += (prev - y[k]) ** 2
        n += len(u)
    return tot / max(n, 1)


def _fit(segs, simf, p0, bounds, dt, dmax=15):
    """segs: [(u, y)], simf(u, y0, d, *p, dt). For each delay d: coarse log grid over both parameters (vectorised),
    then Nelder-Mead (log space) from the best grid point."""
    kind = "lag" if simf is sim_lag else "rate"
    g1 = np.geomspace(*bounds[0], 14)
    g2 = np.geomspace(*bounds[1], 14)
    P1, P2 = (x.ravel() for x in np.meshgrid(g1, g2, indexing="ij"))
    best = None
    for d in range(dmax + 1):
        gl = _grid_loss(segs, kind, d, P1, P2, dt)
        i = int(np.argmin(gl))
        start = np.array([P1[i], P2[i]])

        def loss(lp):
            p = np.exp(lp)
            if any(not (lo <= v <= hi) for v, (lo, hi) in zip(p, bounds)):
                return 1e9
            e = [simf(u, y[0], d, *p, dt) - y for u, y in segs]
            return float(np.mean(np.concatenate(e) ** 2))
        r = minimize(loss, np.log(start), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-12, "maxiter": 300})
        if best is None or r.fun < best[0]:
            best = (r.fun, d, np.exp(r.x))
    return best


def _score(segs, simf, d, p, dt):
    e = np.concatenate([simf(u, y[0], d, *p, dt) - y for u, y in segs])
    yy = np.concatenate([y for _, y in segs])
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "r2": float(1 - np.sum(e ** 2) / max(np.sum((yy - yy.mean()) ** 2), 1e-12)),
            "n": int(len(e))}


def fit_logs(dirs, dt=None):
    logs = [load_log(Path(d)) for d in dirs]
    res = {"logs": [str(d) for d in dirs]}
    dt = dt or float(np.nanmedian(np.concatenate([lg["dt_ms"][1:] for lg in logs]))) / 1000.0
    res["dt"] = dt
    # base
    base = [lg for lg in logs if "v_cmd" in lg]
    if base:
        for ax, (uk, yk) in {"v": ("v_cmd", "v"), "w": ("w_cmd", "w")}.items():
            tr, va = [], []
            for lg in base:
                for name, s, e in segments(lg, lambda p: "#" in p):
                    u, y = lg[uk][s:e], lg[yk][s:e]
                    if np.nanmax(np.abs(u)) < 1e-3 or not np.all(np.isfinite(y)):
                        continue
                    (va if "val" in name else tr).append((u, y))
            if not tr:
                continue
            loss, d, p = _fit(tr, sim_lag, [0.1, 1.0], [(0.005, 2.0), (0.3, 2.0)], dt)
            res[f"base_{ax}"] = {"delay_ticks": d, "delay_s": d * dt, "tau_s": float(p[0]), "gain": float(p[1]),
                                 "train": _score(tr, sim_lag, d, p, dt),
                                 "heldout": _score(va, sim_lag, d, p, dt) if va else None}
    # arm
    for j in ARM:
        tr, va = [], []
        for lg in logs:
            if f"cmd_{j}" not in lg:
                continue
            for name, s, e in segments(lg, lambda p: p.startswith(j + "_")):
                r, x = lg[f"cmd_{j}"][s:e], lg[f"q_{j}"][s:e]
                if np.nanmax(r) - np.nanmin(r) < 1e-3 and abs(r[0] - x[0]) < 1e-3:
                    continue
                (va if "_ramp" in name else tr).append((r, x))
        if not tr:
            continue
        loss, d, p = _fit(tr, sim_rate, [0.05, 1.0], [(0.005, 2.0), (0.05, 10.0)], dt)
        res[f"arm_{j}"] = {"delay_ticks": d, "delay_s": d * dt, "tau_s": float(p[0]), "vmax_rad_s": float(p[1]),
                           "train": _score(tr, sim_rate, d, p, dt), "heldout": _score(va, sim_rate, d, p, dt) if va else None}
    return res


# ---------------------------------------------------------------------------------------------- simulator traces
def sim_traces(kind: str, out: Path, perturb: dict | None = None, seed: int = 0):
    """Run the hw_traces.py profiles on the training model (CPU MuJoCo) and write a run log in the same format.
    perturb: delay_ticks (command delay, 50 Hz ticks), servo_scale (servo slew speed), arm_gain (position-loop kp/kv),
    wheel_gain (wheel actuator gain), odom_gain (scale of the measured base speed) -- for testing the fit."""
    import sys
    import mujoco
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "hw"))
    from hw_traces import BASE_PROFILES, STOW, policy_like_sequence
    from .env import PickHoldEnv
    pt = dict(perturb or {})
    env = PickHoldEnv(1, seed=seed)
    env.reset()
    m = env.sim.mj_model
    d = mujoco.MjData(m)
    d.qpos[:] = env.d.qpos[0].cpu().numpy()
    d.qvel[:] = 0
    fj = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and "base" in m.body(m.jnt_bodyid[j]).name][0]
    qa, va = m.jnt_qposadr[fj], m.jnt_dofadr[fj]
    d.qpos[qa:qa + 2] = [-6.0, -6.0]                      # far from the table and the bottle
    arm_q = [m.jnt_qposadr[m.joint(j).id] for j in ARM]
    aidx = list(env.act_arm)
    servo = env.servo_speed.cpu().numpy() * float(pt.get("servo_scale", 1.0))
    if "arm_gain" in pt:
        for i in aidx[:3]:
            m.actuator_gainprm[i, 0] *= pt["arm_gain"]
            m.actuator_biasprm[i, 1] *= pt["arm_gain"]
            m.actuator_biasprm[i, 2] *= pt["arm_gain"]
    if "wheel_gain" in pt:
        for i in env.act_wheel:
            m.actuator_gainprm[i, 0] *= pt["wheel_gain"]
            m.actuator_biasprm[i, 2] *= pt["wheel_gain"]
    stow = [STOW[j] for j in ARM]
    for k, i in enumerate(arm_q):
        d.qpos[i] = stow[k]
    cur = np.array([d.ctrl[i] for i in aidx], float)
    cur[:3] = stow
    cur[3:] = env.q_open
    for k, i in enumerate(aidx):
        d.ctrl[i] = cur[k]
    mujoco.mj_forward(m, d)
    dt_c, ts = 0.02, m.opt.timestep
    n_sub = int(round(dt_c / ts))
    lag = int(pt.get("delay_ticks", 0))
    acc_v, acc_w = env.acc_v, env.acc_w
    rows, t = [], 0.0
    hist = []

    def settle(sec):
        for _ in range(int(sec / ts)):
            mujoco.mj_step(m, d)

    def base_state():
        yaw = 2 * math.atan2(d.qpos[qa + 6], d.qpos[qa + 3])
        vx, vy = d.qvel[va], d.qvel[va + 1]
        return (vx * math.cos(yaw) + vy * math.sin(yaw)) * float(pt.get("odom_gain", 1.0)), d.qvel[va + 5]

    settle(1.0)
    goal = np.array(cur)
    vc = [0.0, 0.0]
    if kind == "base":
        profs = [(nm, BASE_PROFILES[nm]) for nm in BASE_PROFILES] + [("policy_like_val", policy_like_sequence(1000))]
    else:
        profs = []
        for j in range(3):
            amp = 0.3 if j != 1 else -0.3
            small = math.copysign(0.05, amp)
            steps = [(j, stow[j] + small, 1.5), (j, stow[j], 1.5), (j, stow[j] + amp, 1.5), (j, stow[j], 1.5)]
            dm = [0.08, 0.08, 0.15][j]
            n_up = int(round(abs(amp) / dm))
            seq = [stow[j] + math.copysign(dm * (i + 1), amp) for i in range(n_up)]
            seq += [seq[-1]] * 10 + list(reversed(seq[:-1])) + [stow[j]] * 15
            profs.append((f"{ARM[j]}_step#0", steps))
            profs.append((f"{ARM[j]}_ramp#0", [(j, q, 0.1) for q in seq]))
    for name, prof in profs:
        phase = name if "#" in name else f"{name}#0"
        cmd_goal = np.array(goal)
        for item in prof:
            if kind == "base":
                v_t, w_t, sec = item
            else:
                j, q_t, sec = item
                v_t = w_t = 0.0
                cmd_goal[j] = q_t
            for _ in range(int(round(sec / dt_c))):
                if kind == "base":           # the shield's accel limits at 50 Hz
                    vc[0] += min(max(v_t - vc[0], -acc_v * dt_c), acc_v * dt_c)
                    vc[1] += min(max(w_t - vc[1], -acc_w * dt_c), acc_w * dt_c)
                    hist.append(tuple(vc))
                    v_a, w_a = hist[-1 - lag] if len(hist) > lag else (0.0, 0.0)
                    wl = (v_a - w_a * env.wheel_sep / 2) / env.wheel_r
                    wr = (v_a + w_a * env.wheel_sep / 2) / env.wheel_r
                    sc = max(abs(wl), abs(wr)) / env.max_wheel
                    sc = max(sc, 1.0)
                    d.ctrl[env.act_wheel[0]], d.ctrl[env.act_wheel[1]] = wl / sc, wr / sc
                else:
                    hist.append(np.array(cmd_goal))
                    goal = hist[-1 - lag] if len(hist) > lag else hist[0]
                for _ in range(n_sub):
                    if kind != "base":
                        cur[:3] = cur[:3] + np.clip(goal[:3] - cur[:3], -servo[:3] * ts, servo[:3] * ts)
                        for k, i in enumerate(aidx[:3]):
                            d.ctrl[i] = cur[k]
                    mujoco.mj_step(m, d)
                t += dt_c
                v, w = base_state()
                row = {"t": t, "dt_ms": dt_c * 1000, "phase": phase}
                for k, jn in enumerate(ARM):
                    row[f"q_{jn}"] = d.qpos[arm_q[k]]
                    row[f"cmd_{jn}"] = cmd_goal[k] if kind != "base" else stow[k]
                if kind == "base":
                    row.update(v=v, w=w, v_cmd=vc[0], w_cmd=vc[1])
                rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "samples.csv", "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=list(rows[0]))
        wri.writeheader()
        for r in rows:
            wri.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    (out / "perturb.json").write_text(json.dumps(pt))
    return out


# ---------------------------------------------------------------------------------------------- compare
def compare(real: dict, sim: dict) -> dict:
    out = {}
    for k in sorted(set(real) & set(sim)):
        if not isinstance(real[k], dict) or "delay_ticks" not in real[k]:
            continue
        r, s = real[k], sim[k]
        row = {"delay_s": (r["delay_s"], s["delay_s"]), "tau_s": (r["tau_s"], s["tau_s"])}
        if "gain" in r:
            row["gain"] = (r["gain"], s["gain"])
        if "vmax_rad_s" in r:
            row["vmax_rad_s"] = (r["vmax_rad_s"], s["vmax_rad_s"])
            row["suggest_servo_speed_scale"] = r["vmax_rad_s"] / max(s["vmax_rad_s"], 1e-6)
        row["extra_delay_s"] = r["delay_s"] - s["delay_s"]
        row["suggest_latency_ticks_10hz"] = max(0, round(row["extra_delay_s"] / 0.1))
        out[k] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("logs", nargs="+")
    f.add_argument("--out", default=None)
    s = sub.add_parser("sim")
    s.add_argument("--kind", choices=["base", "arm"], required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--perturb", nargs="*", default=[])
    c = sub.add_parser("compare")
    c.add_argument("real")
    c.add_argument("sim")
    a = ap.parse_args()
    if a.cmd == "fit":
        r = fit_logs(a.logs)
        txt = json.dumps(r, indent=1)
        print(txt)
        if a.out:
            Path(a.out).write_text(txt)
    elif a.cmd == "sim":
        pt = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.perturb}
        print(sim_traces(a.kind, Path(a.out), pt))
    else:
        print(json.dumps(compare(json.loads(Path(a.real).read_text()), json.loads(Path(a.sim).read_text())), indent=1))


if __name__ == "__main__":
    main()
