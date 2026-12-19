"""Adaptation report: how far the model's output was from what the robot accepts (deploy/pmc/scene_to_robot.py).

Input: the per-tick trace of teacher_policy.Policy (world 0 = the scene as measured): what the model asked for each
joint and for the base, the target after the profile's limits, and the command that was sent. Output: per joint and
for the base the numbers and a verdict

    fits                           the profile changed nothing that matters
    adapted                        the profile changed the model's output (waited, slowed, limited) within bounds
    model does not fit the robot   beyond a `does_not_fit` threshold of the profile: a candidate for retraining

Thresholds: `report:` in the robot profile. All angles in degrees (the controller's readings).

    python3 deploy/pmc/adaptation_report.py runs/real/<scene>/<name>     # re-render the .md from the .json
"""
from __future__ import annotations

import math

JOINTS = ("Joint1", "Joint2", "Joint3", "Joint4", "Joint5R", "Joint5L")
ARM_SIM = ("shoulder_yaw", "elbow_pitch", "wrist_roll")
FITS, ADAPTED, NOFIT = "fits", "adapted", "model does not fit the robot"
RANK = {FITS: 0, ADAPTED: 1, NOFIT: 2}
deg = math.degrees


def _verdict(th, run_s, wait_s=0.0, start_gap=0.0, push_s=0.0, changed_s=None):
    """(verdict, reasons) from the profile's thresholds."""
    f, n = th["fits"], th["does_not_fit"]
    bad, changed = [], []
    if start_gap > n["start_gap_deg"]:
        bad.append(f"start pose {start_gap:.1f} deg from the trained one (more than {n['start_gap_deg']:g})")
    elif start_gap > f["max_start_gap_deg"]:
        changed.append(f"start pose moved {start_gap:.1f} deg")
    if push_s > n["limit_push_s"]:
        bad.append(f"asked for motion beyond a limit for {push_s:.1f} s (more than {n['limit_push_s']:g})")
    elif push_s > f["max_limit_push_s"]:
        changed.append(f"asked beyond a limit for {push_s:.1f} s")
    if run_s > 0 and wait_s / run_s > n["wait_fraction"]:
        bad.append(f"the model waited {wait_s:.1f} s of its {run_s:.1f} s for this joint")
    elif wait_s > f["max_wait_s"]:
        changed.append(f"the model waited {wait_s:.1f} s for this joint")
    if changed_s is not None:
        if run_s > 0 and changed_s / run_s > n["changed_fraction"]:
            bad.append(f"speed command changed for {changed_s:.1f} s of {run_s:.1f} s")
        elif changed_s > f["max_changed_s"]:
            changed.append(f"speed command changed for {changed_s:.1f} s")
    if bad:
        return NOFIT, bad + changed
    return (ADAPTED, changed) if changed else (FITS, [])


def build(trace, profile, jm, limits, max_vel, spec, limits_mode="strictest", passes=None, worlds=None) -> dict:
    """trace: Policy.trace of the measured scene; profile: RobotProfile; jm: teacher_policy.JointMap; limits (rad) and
    max_vel (rad/s): what the simulated robot had; spec: policy.json; passes: {name: results dict} of the run."""
    th = profile.d["report"]
    dt = 1.0 / float(spec["rate_hz"])
    c = spec["command"]
    run = [e for e in trace if e["phase"] in ("run", "paused")]
    start = [e for e in trace if e["phase"] == "goto_start"]
    run_s, start_s = len(run) * dt, len(start) * dt
    stow = [spec["start_pose"][n] for n in ARM_SIM]
    stow_hw = jm.arm_to_hw(stow)
    home = profile.home_deg()
    items = []
    for i, n in enumerate(JOINTS):
        j = profile.J[n]
        lo, hi = deg(limits[i][0]), deg(limits[i][1])
        it = {"joint": n, "role": j["role"], "limit_deg": [round(lo, 2), round(hi, 2)],
              "robot_speed_degps": round(deg(max_vel[i]), 1)}
        cmd = [deg(e["cmd"][i]) for e in trace]
        it["received_range_deg"] = [round(min(cmd), 2), round(max(cmd), 2)] if cmd else None
        asked = [deg(e["asked"][i]) for e in run if e["asked"] is not None]
        gaps = [abs(deg(e["asked"][i] - e["cmd"][i])) for e in run if e["asked"] is not None]
        it["asked_range_deg"] = [round(min(asked), 2), round(max(asked), 2)] if asked else None
        it["largest_gap_deg"] = round(max(gaps), 2) if gaps else 0.0
        it["mean_gap_deg"] = round(sum(gaps) / len(gaps), 2) if gaps else 0.0
        push = [abs(deg(e["asked"][i] - e["target"][i])) for e in run if e["phase"] == "run" and e["asked"] is not None]
        it["asked_beyond_limit_s"] = round(sum(p > 0.01 for p in push) * dt, 1)
        it["motion_refused_deg"] = round(sum(p for p in push if p > 0.01), 1)
        if j["role"] == "finger":          # "open" is the fingers' resting end: only the closed end counts as a limit
            cl = float(j["closed_deg"])
            it["at_limit_s"] = round(sum(1 for e in run if abs(deg(e["cmd"][i]) - cl) <= 0.02) * dt, 1)
        else:
            it["at_limit_s"] = round(sum(1 for e in run if hi - lo > 0.05 and (deg(e["cmd"][i]) <= lo + 0.02 or deg(e["cmd"][i]) >= hi - 0.02)) * dt, 1)
        it["waited_s"] = round(sum(1 for e in run if e["phase"] == "paused" and n in e["cause"]) * dt, 1)
        gap0, notes = 0.0, []
        if j["role"] == "model":
            k = ARM_SIM.index(j["model_joint"])
            hk = JOINTS.index(n) - 1
            trained = deg(stow_hw[hk])
            got = min(max(trained, lo), hi)
            gap0 = abs(trained - got)
            off, sg = float(jm.offset[hk]), float(jm.sign[hk])
            m_lo, m_hi = sorted((deg(off + sg * c["arm_lo"][k]), deg(off + sg * c["arm_hi"][k])))
            it.update(model_joint=j["model_joint"], trained_start_deg=round(trained, 2), robot_start_deg=round(got, 2),
                      model_speed_degps=round(deg(c["arm_delta_max"][k]) * spec["rate_hz"], 1),
                      model_range_deg=[round(m_lo, 2), round(m_hi, 2)],
                      model_range_outside_limits_deg=[round(max(lo - m_lo, 0.0), 1), round(max(m_hi - hi, 0.0), 1)],
                      home_to_start_deg=round(abs(got - home[i]), 1))
        elif j["role"] == "finger":
            travel = abs(float(j["closed_deg"]) - float(j["open_deg"]))
            gap0 = abs(home[i] - float(j["open_deg"]))
            it.update(model_closing_s=round(1.0 / (c["closure_delta_max"] * spec["rate_hz"]), 2),
                      robot_closing_s=float(profile.F["closing_time_s"]),
                      model_speed_degps=round(travel * c["closure_delta_max"] * spec["rate_hz"], 1),
                      trained_start_deg=float(j["open_deg"]), robot_start_deg=round(home[i], 2),
                      closed_command_deg=float(j["grip_deg"]), fully_closed_deg=float(j["closed_deg"]))
            if abs(float(j["grip_deg"]) - float(j["closed_deg"])) > 0.05:
                notes.append(f"the model's 'closed' is sent as {float(j['grip_deg']):.2f} deg (profile grip angle), "
                             f"not {float(j['closed_deg']):.2f}")
        else:
            notes.append("no model joint: held at %.2f deg (HOME reading %.2f)" % (float(j["hold_deg"]), home[i]))
        it["start_gap_deg"] = round(gap0, 2)
        v, why = _verdict(th, run_s, it["waited_s"], gap0 if j["role"] == "model" else 0.0, it["asked_beyond_limit_s"])
        if j["role"] == "held":
            v, why = "not a model joint", []
        it.update(verdict=v, reasons=why, notes=notes)
        items.append(it)
    # ---- base
    dv = [abs(e["base_asked"][0] - e["base_out"][0]) for e in run]
    dw = [abs(deg(e["base_asked"][1] - e["base_out"][1])) for e in run]
    moving = lambda e: abs(e["base_asked"][0]) > 0.01 or abs(deg(e["base_asked"][1])) > 1.0
    ch = [a > 0.01 or b > 1.0 for a, b in zip(dv, dw)]
    held = sum(1 for e in run if e["phase"] == "paused" and moving(e)) * dt
    base = {"asked_v_range_mps": [round(min(e["base_asked"][0] for e in run), 3), round(max(e["base_asked"][0] for e in run), 3)] if run else None,
            "sent_v_range_mps": [round(min(e["base_out"][0] for e in run), 3), round(max(e["base_out"][0] for e in run), 3)] if run else None,
            "asked_w_range_degps": [round(min(deg(e["base_asked"][1]) for e in run), 1), round(max(deg(e["base_asked"][1]) for e in run), 1)] if run else None,
            "sent_w_range_degps": [round(min(deg(e["base_out"][1]) for e in run), 1), round(max(deg(e["base_out"][1]) for e in run), 1)] if run else None,
            "largest_gap_v_mps": round(max(dv), 3) if dv else 0.0, "mean_gap_v_mps": round(sum(dv) / len(dv), 4) if dv else 0.0,
            "largest_gap_w_degps": round(max(dw), 1) if dw else 0.0, "mean_gap_w_degps": round(sum(dw) / len(dw), 2) if dw else 0.0,
            "stopped_while_model_waited_s": round(held, 1),
            "changed_while_model_ran_s": round(sum(1 for e, x in zip(run, ch) if x and e["phase"] == "run") * dt, 1),
            "limits": {"max_v_mps": profile.B["max_v_mps"], "max_w_degps": profile.B["max_w_degps"]},
            "model": {"max_v_mps": c["max_v"], "max_w_degps": round(deg(c["max_w"]), 1), "backing_mps": c["v_back_max"]}}
    base["changed_s"] = round(sum(ch) * dt, 1)
    base["verdict"], base["reasons"] = _verdict(th, run_s, changed_s=base["changed_s"])
    causes = {}
    for e in run:
        if e["phase"] == "paused":
            key = " + ".join(e["cause"]) or "?"
            causes[key] = causes.get(key, 0) + 1
    rep = {"limits_mode": limits_mode, "rate_hz": spec["rate_hz"],
           "time": {"arm_to_start_pose_s": round(start_s, 1), "model_running_s": round(run_s, 1),
                    "model_waited_s": round(sum(1 for e in run if e["phase"] == "paused") * dt, 1),
                    "waited_for": {k: round(v * dt, 1) for k, v in causes.items()}},
           "joints": items, "base": base, "passes": passes or {}, "worlds": worlds}
    worst = max([it["verdict"] for it in items if it["verdict"] in RANK] + [base["verdict"]], key=RANK.get)
    outcome = []
    if passes and worlds and "trained" in passes and "profile" in passes:
        drop = (passes["trained"]["success"] - passes["profile"]["success"]) / worlds
        if drop > th["success_drop_worlds_fraction"]:
            worst = NOFIT
            outcome.append(f"successes fall from {passes['trained']['success']} to {passes['profile']['success']} of "
                           f"{worlds} worlds on this robot")
        if passes["trained"]["measured_scene"] == "SUCCESS" and passes["profile"]["measured_scene"] != "SUCCESS":
            worst = NOFIT
            outcome.append("the measured scene succeeds on the trained robot but not on this robot")
    rep["overall"] = {"verdict": worst, "outcome_reasons": outcome}
    rep["retraining"] = retraining_items(rep)
    return rep


def retraining_items(rep) -> list[str]:
    out = []
    for it in rep["joints"]:
        if it["verdict"] != NOFIT:
            continue
        if it.get("start_gap_deg", 0) > 0 and any("start pose" in r for r in it["reasons"]):
            out.append(f"{it['joint']} ({it.get('model_joint')}): the trained start pose {it['trained_start_deg']:.1f} deg is "
                       f"outside {it['limit_deg'][0]:.1f} .. {it['limit_deg'][1]:.1f}; the run starts at "
                       f"{it['robot_start_deg']:.1f} deg, a pose the model was not trained to start from. Retrain with "
                       f"the start pose and the joint range inside the robot's limits.")
        if any("beyond a limit" in r for r in it["reasons"]):
            out.append(f"{it['joint']}: the model keeps asking for motion beyond the limit ({it['motion_refused_deg']:.0f} deg "
                       f"refused). Retrain with this joint range.")
        if any("waited" in r and " of its " in r for r in it["reasons"]):      # the does_not_fit wording only
            out.append(f"{it['joint']}: the model spends most of its time waiting for this joint "
                       f"({it['model_speed_degps']} deg/s trained, {it['robot_speed_degps']} deg/s on the robot). Retrain "
                       f"with this joint speed.")
    if rep["base"]["verdict"] == NOFIT:
        out.append("base: the speed commands are changed most of the time; retrain with the robot's base limits.")
    out += [f"outcome: {r}" for r in rep["overall"]["outcome_reasons"]]
    return out


def markdown(rep, title, checks=None, table_info=None) -> str:
    L = [f"# Adaptation report: {title}", "",
         "What the model asked for and what the robot received, per joint and for the base, on the scene as measured "
         "(world 0). Verdicts: **fits** / **adapted** / **model does not fit the robot** (thresholds: `report:` in the "
         "robot profile). Angles in degrees as the controller reads them.", "",
         f"**Overall: {rep['overall']['verdict']}**" + ("".join(f"\n- {r}" for r in rep["overall"]["outcome_reasons"])), ""]
    if rep["limits_mode"] == "profile":
        L += ["> Limits: the PROFILE's values. Where config.py is stricter (see the check below), the controller "
              "clamps the table until config.py is changed.", ""]
    else:
        L += ["> Limits: per value the stricter of the profile and the controller's config.py (what the robot does today).", ""]
    if checks is not None:
        L += ["## Profile against the controller's config.py", ""]
        if checks:
            L += ["| Item | Profile | Controller | What it means |", "|---|---|---|---|"]
            L += [f"| {c['item']} | {c['profile']} | {c['controller']} | {c['kind']}: {c['effect']} |" for c in checks]
        else:
            L += ["They agree."]
        L += [""]
    p = rep["passes"]
    if p:
        names = {"trained": "model on the robot it was trained for (trained start pose, speeds, ranges)",
                 "profile": "model on this robot profile, closed loop",
                 "table": "the degree table through the robot-side player (what the robot runs)"}
        L += ["## Outcome in simulation", "", f"{rep['worlds']} worlds: world 0 is the scene as measured, the others "
              "have set-up errors (bottle position, base speed gain).", "",
              "| Run | Success | Both fingers on the bottle | Bottle fell | Time-out | Measured scene | Time to success |",
              "|---|---|---|---|---|---|---|"]
        for k, r in p.items():
            ts = r.get("time_to_success_s_measured")
            L.append(f"| {names.get(k, k)} | {r['success']} / {r['worlds']} | {r['both_fingers_touched']} | {r['fell']} | "
                     f"{r['timeout']} | {r['measured_scene']} | {'-' if ts is None else f'{ts:.1f} s'} |")
        L += [""]
    t = rep["time"]
    L += ["## Time", "",
          f"- arm from HOME to the start pose (base waits): {t['arm_to_start_pose_s']} s",
          f"- model running: {t['model_running_s']} s, of which it waited for the robot {t['model_waited_s']} s"
          + ("" if not t["waited_for"] else " (" + ", ".join(f"{k}: {v} s" for k, v in t["waited_for"].items()) + ")"), ""]
    L += ["## Joints", "",
          "| Joint | Model asked | Robot received | Largest / mean gap | At a limit | Asked beyond a limit | Model waited | Start-pose gap | Verdict |",
          "|---|---|---|---|---|---|---|---|---|"]
    rng = lambda r: "-" if r is None else f"{r[0]:.1f} .. {r[1]:.1f}"
    for it in rep["joints"]:
        L.append(f"| {it['joint']}" + (f" ({it['model_joint']})" if it.get("model_joint") else f" ({it['role']})")
                 + f" | {rng(it['asked_range_deg'])} | {rng(it['received_range_deg'])} | {it['largest_gap_deg']:.1f} / "
                 f"{it['mean_gap_deg']:.1f} | {it['at_limit_s']} s | {it['asked_beyond_limit_s']} s"
                 + (f" ({it['motion_refused_deg']} deg refused)" if it["motion_refused_deg"] else "")
                 + f" | {it['waited_s']} s | {it['start_gap_deg']:.1f} | **{it['verdict']}** |")
    L += ["", "Gap = model's target minus the command sent in the same 0.1 s (the command follows at the robot's speed).", ""]
    for it in rep["joints"]:
        lines = list(it["reasons"]) + list(it["notes"])
        if it["role"] == "model":
            o = it["model_range_outside_limits_deg"]
            lines.append(f"limits {it['limit_deg'][0]:.2f} .. {it['limit_deg'][1]:.2f}; the model's own range is "
                         f"{it['model_range_deg'][0]:.1f} .. {it['model_range_deg'][1]:.1f}"
                         + (f" ({o[0]:.1f} deg of it below and {o[1]:.1f} deg above the limits)" if max(o) > 0 else " (inside)"))
            lines.append(f"trained start {it['trained_start_deg']:.2f}, robot start {it['robot_start_deg']:.2f}; "
                         f"speed: model {it['model_speed_degps']} deg/s, robot {it['robot_speed_degps']} deg/s")
        if it["role"] == "finger":
            lines.append(f"closing: model {it['model_closing_s']} s, robot {it['robot_closing_s']} s "
                         f"({it['robot_speed_degps']} deg/s)")
        L += [f"- **{it['joint']}**: " + "; ".join(lines)]
    b = rep["base"]
    L += ["", "## Base", "",
          "| | Model asked | Robot received | Largest / mean gap |", "|---|---|---|---|",
          f"| speed v [m/s] | {rng2(b['asked_v_range_mps'])} | {rng2(b['sent_v_range_mps'])} | {b['largest_gap_v_mps']} / {b['mean_gap_v_mps']} |",
          f"| turn rate w [deg/s] | {rng(b['asked_w_range_degps'])} | {rng(b['sent_w_range_degps'])} | {b['largest_gap_w_degps']} / {b['mean_gap_w_degps']} |",
          "", f"- stopped while the model waited for a joint (model wanted to move): {b['stopped_while_model_waited_s']} s",
          f"- command changed while the model was running (wheel speed limit, no motion while gripping): {b['changed_while_model_ran_s']} s",
          f"- verdict: **{b['verdict']}**" + ("" if not b["reasons"] else " (" + "; ".join(b["reasons"]) + ")"), ""]
    if table_info:
        L += ["## The degree table", ""] + [f"- {x}" for x in table_info] + [""]
    L += ["## What only retraining can fix", ""]
    L += [f"- {x}" for x in rep["retraining"]] or ["Nothing in this run: no item is beyond a `does_not_fit` threshold."]
    L += [""]
    return "\n".join(L)


def rng2(r):
    return "-" if r is None else f"{r[0]:+.3f} .. {r[1]:+.3f}"


if __name__ == "__main__":           # re-render ADAPTATION_REPORT.md of a run folder from its adaptation_report.json
    import json
    import sys
    from pathlib import Path
    d = Path(sys.argv[1])
    r = json.loads((d / "adaptation_report.json").read_text())
    (d / "ADAPTATION_REPORT.md").write_text(markdown(r, r["title"], r["config_check"], r["table_info"]))
    print(d / "ADAPTATION_REPORT.md")
