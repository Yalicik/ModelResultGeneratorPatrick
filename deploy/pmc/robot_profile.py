"""The robot profile (configs/robot_profile_patrick.yaml): the one description of what the real robot accepts.

    python3 deploy/pmc/robot_profile.py [--profile configs/robot_profile_patrick.yaml]     # print it + config check
    python3 deploy/pmc/robot_profile.py --write-joint-map                                  # regenerate joint_map.yaml

The profile is written in degrees (the controller's own joint readings). This module turns it into
  * the joint map teacher_policy.py uses (radians: hw = offset + sign * sim, held joints, finger angles, speeds,
    waiting thresholds) - deploy/pmc/joint_map.yaml is that dictionary written to a file;
  * the limits and speeds the simulated robot gets (`effective`): the profile's values, or the stricter of the profile
    and the controller's config.py, so a table never contains motion the controller would clamp;
  * the list of disagreements between the profile and the controller's config.py (`controller_check`).
Needs PyYAML. Not a robot-side file (the robot only gets the degree table and degree_playback_policy.py).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = ROOT / "configs" / "robot_profile_patrick.yaml"
JOINT_MAP_FILE = Path(__file__).with_name("joint_map.yaml")
ARM_SIM = ("shoulder_yaw", "elbow_pitch", "wrist_roll")
JOINTS = ("Joint1", "Joint2", "Joint3", "Joint4", "Joint5R", "Joint5L")
ARM = JOINTS[1:4]
FINGERS = JOINTS[4:]
TOL_DEG, TOL_SPEED, TOL_BASE = 0.05, 0.1, 1e-3
R6 = lambda x: round(float(x), 6)


class ProfileError(ValueError):
    pass


def _need(d, key, where):
    if key not in d:
        raise ProfileError(f"robot profile: `{key}` missing in {where}")
    return d[key]


class RobotProfile:
    def __init__(self, d: dict, path=None):
        self.d, self.path = d, (Path(path) if path else None)
        if d.get("schema_version") != 1:
            raise ProfileError("robot profile: schema_version must be 1")
        order = tuple(_need(_need(d, "controller", "the profile"), "joint_order", "controller"))
        if order != JOINTS:
            raise ProfileError(f"robot profile: controller.joint_order must be {list(JOINTS)} (got {list(order)})")
        self.J = _need(d, "joints", "the profile")
        for n in JOINTS:
            j = _need(self.J, n, "joints")
            role = _need(j, "role", f"joints.{n}")
            want = "finger" if n in FINGERS else None
            if role not in ("model", "held", "finger") or (want and role != want) or (not want and role == "finger"):
                raise ProfileError(f"robot profile: joints.{n}.role `{role}` not allowed here")
            keys = {"model": ("model_joint", "sign", "home_deg", "limit_deg", "max_speed_degps"),
                    "held": ("hold_deg", "limit_deg", "max_speed_degps"),
                    "finger": ("open_deg", "closed_deg", "grip_deg")}[role]
            for k in keys:
                _need(j, k, f"joints.{n}")
        if self.J["Joint1"]["role"] != "held":
            raise ProfileError("robot profile: Joint1 must be `held` (pinned stepper)")
        used = [self.J[n]["model_joint"] for n in ARM if self.J[n]["role"] == "model"]
        if len(set(used)) != len(used) or any(u not in ARM_SIM for u in used):
            raise ProfileError(f"robot profile: model joints {used} must be distinct names out of {list(ARM_SIM)}")
        self.model_home = _need(_need(d, "model", "the profile"), "home_deg", "model")
        self.unmapped = d["model"].get("unmapped_joints") or {}
        for s in ARM_SIM:
            if s not in used and s not in self.unmapped:
                raise ProfileError(f"robot profile: model joint {s} is neither mapped nor in model.unmapped_joints")
        self.F = _need(d, "fingers", "the profile")
        if float(_need(self.F, "closing_time_s", "fingers")) <= 0:
            raise ProfileError("robot profile: fingers.closing_time_s must be > 0")
        for n in FINGERS:
            j = self.J[n]
            o, c, g = float(j["open_deg"]), float(j["closed_deg"]), float(j["grip_deg"])
            if not (min(o, c) - 1e-9 <= g <= max(o, c) + 1e-9) or abs(c - o) < 1.0:
                raise ProfileError(f"robot profile: joints.{n}.grip_deg must lie between open_deg and closed_deg")
        for n in JOINTS[:4]:
            lo, hi = self.J[n]["limit_deg"]
            if lo > hi:
                raise ProfileError(f"robot profile: joints.{n}.limit_deg lower > upper")
        self.B = _need(d, "base", "the profile")
        self.rate_hz = float(d["controller"].get("rate_hz", 10))
        if d.get("start_pose", "home") != "home":
            raise ProfileError("robot profile: start_pose must be `home` (the only start implemented)")

    # ------------------------------------------------------------------ the profile's own numbers (degrees)
    def offset_deg(self, n):
        """robot = offset + sign * model, from the HOME reading of the robot joint and of the model joint."""
        j = self.J[n]
        return float(j["home_deg"]) - float(j["sign"]) * float(self.model_home[j["model_joint"]])

    def finger_speed_degps(self):
        return max(abs(float(self.J[n]["grip_deg"]) - float(self.J[n]["open_deg"])) for n in FINGERS) / \
            float(self.F["closing_time_s"])

    def limits_deg(self):
        out = []
        for n in JOINTS:
            j = self.J[n]
            out.append(tuple(sorted((float(j["open_deg"]), float(j["closed_deg"]))) if n in FINGERS
                             else (float(j["limit_deg"][0]), float(j["limit_deg"][1]))))
        return out

    def speeds_degps(self):
        fs = self.finger_speed_degps()
        return [fs if n in FINGERS else float(self.J[n]["max_speed_degps"]) for n in JOINTS]

    def home_deg(self):
        """The arm at the start of a run (start_pose: home): the HOME readings; a held joint without one: hold_deg."""
        return [float(self.J[n].get("home_deg", self.J[n].get("hold_deg", 0.0))) for n in JOINTS]

    def base(self):
        b = self.B
        return {"max_v": float(b["max_v_mps"]), "max_w": math.radians(float(b["max_w_degps"])),
                "acc_v": float(b["max_acc_v_mps2"]), "acc_w": math.radians(float(b["max_acc_w_degps2"])),
                "wheel_separation": float(b["wheel_separation_m"])}

    # ------------------------------------------------------------------ joint map for teacher_policy.py (radians)
    def joint_map(self) -> dict:
        rad = math.radians
        joints = {}
        for n in ARM:
            j = self.J[n]
            if j["role"] == "model":
                joints[n] = {"sim": j["model_joint"], "sign": int(j["sign"]), "offset": R6(rad(self.offset_deg(n)))}
            else:
                joints[n] = {"hold": R6(rad(float(j["hold_deg"])))}
        ts = self.d.get("time_scaling") or {}
        return {
            "generated_from": "configs/" + (self.path.name if self.path else "robot_profile_patrick.yaml"),
            "verified": bool(self.d.get("verified", False)),
            "arm": "real",
            "joints": joints,
            "sim_fixed": {k: R6(rad(float(v))) for k, v in self.unmapped.items()},
            "joint1_hold": R6(rad(float(self.J["Joint1"]["hold_deg"]))),
            "fingers": {n: {"open": R6(rad(float(self.J[n]["open_deg"]))), "closed": R6(rad(float(self.J[n]["closed_deg"]))),
                            "grip": R6(rad(float(self.J[n]["grip_deg"])))} for n in FINGERS},
            "finger_full_torque_nm": float(self.F.get("full_torque_nm", 1.8)),
            "time_scaling": {"enabled": bool(ts.get("enabled", True)),
                             "max_lag_rad": {n: R6(rad(float(self.J[n].get("wait_lag_deg", 2.9)))) for n in ARM},
                             "max_lag_finger_rad": R6(rad(float(self.F.get("wait_lag_deg", 1.0)))),
                             "max_pause_s": float(ts.get("max_pause_s", 20.0))},
            "clamp_targets_to_limits": True,
            "max_speed": {n: R6(rad(v)) for n, v in zip(JOINTS, self.speeds_degps())},
            "limits": {n: [R6(rad(lo)), R6(rad(hi))] for n, (lo, hi) in zip(JOINTS, self.limits_deg())},
            "home": [R6(rad(v)) for v in self.home_deg()],
            "match_sim_wheel_limit": bool(self.B.get("match_sim_wheel_limit", True)),
            "wheel_separation": float(self.B["wheel_separation_m"]),
            "base_still_while_gripping": bool(self.B.get("still_while_gripping", False)),
            "closing_threshold": float(self.F.get("closing_threshold", 0.1)),
            "fingers_before_arm": bool(self.F.get("move_before_arm", False)),
        }

    # ------------------------------------------------------------------ the controller's config.py
    def controller_path(self):
        p = os.environ.get("CMRL_PMC_CONFIG") or self.d["controller"].get("config_py")
        if not p:
            return None
        p = Path(os.path.expanduser(str(p)))
        return p if p.is_absolute() else ROOT / p              # a path inside the project: relative to its root

    def controller_config(self):
        """config.py loaded by path (it imports only math). None if the file is not there."""
        p = self.controller_path()
        if p is None or not p.exists():
            return None
        spec = importlib.util.spec_from_file_location("_pmc_config", str(p))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return {"path": str(p), "names": list(mod.JOINT_NAMES), "limits": [tuple(x) for x in mod.JOINT_LIMITS],
                "max_vel": list(mod.JOINT_MAX_VEL), "home": list(mod.HOME),
                "base": {"max_v": mod.BASE_MAX_V, "max_w": mod.BASE_MAX_W, "acc_v": mod.BASE_MAX_ACC_V,
                         "acc_w": mod.BASE_MAX_ACC_W, "wheel_separation": mod.WHEEL_BASE,
                         "send_hz": getattr(mod, "BASE_SEND_HZ", 20)}}

    def controller_check(self, cfg="load") -> list[dict]:
        """Every disagreement between the profile and the controller's config.py.
        kind: `controller stricter` (the controller would clamp / slow what the profile allows),
              `profile stricter` (harmless: the table stays inside the controller's value), `note`."""
        cfg = self.controller_config() if cfg == "load" else cfg
        if cfg is None:
            return [{"item": "config.py", "kind": "note", "profile": "-", "controller": "not found",
                     "effect": f"no check possible ({self.controller_path()}); the profile's values are used"}]
        out = []

        def add(item, kind, prof, ctrl, effect):
            out.append({"item": item, "kind": kind, "profile": prof, "controller": ctrl, "effect": effect})
        if tuple(cfg["names"]) != JOINTS:
            add("joint order", "controller stricter", list(JOINTS), cfg["names"], "the table's columns would go to the wrong joints")
        for n, (plo, phi), (clo, chi), ps, cs, ph, ch in zip(JOINTS, self.limits_deg(), cfg["limits"], self.speeds_degps(),
                                                           cfg["max_vel"], self.home_deg(), cfg["home"]):
            clo, chi, cs, ch = math.degrees(clo), math.degrees(chi), math.degrees(cs), math.degrees(ch)
            for side, p, c, wider in (("lower", plo, clo, plo < clo - TOL_DEG), ("upper", phi, chi, phi > chi + TOL_DEG)):
                if wider:
                    add(f"{n} {side} limit", "controller stricter", f"{p:.2f} deg", f"{c:.2f} deg",
                        f"the controller clamps {n} at {c:.2f} deg until config.py is changed")
                elif abs(p - c) > TOL_DEG:
                    add(f"{n} {side} limit", "profile stricter", f"{p:.2f} deg", f"{c:.2f} deg", "the table stays inside both")
            if ps > cs + TOL_SPEED:
                add(f"{n} max speed", "controller stricter", f"{ps:.1f} deg/s", f"{cs:.1f} deg/s",
                    f"the controller moves {n} at most {cs:.1f} deg/s")
            elif ps < cs - TOL_SPEED:
                add(f"{n} max speed", "profile stricter", f"{ps:.1f} deg/s", f"{cs:.1f} deg/s",
                    "the table itself moves the joint this slowly; the controller would allow more")
            if abs(ph - ch) > 0.5:
                add(f"{n} HOME", "note", f"{ph:.2f} deg (reading)", f"{ch:.2f} deg (config.HOME)",
                    "the run starts from the reading; --home-first drives toward config.HOME")
        pb, cb = self.base(), cfg["base"]
        for k, label, unit, conv in (("max_v", "base max speed", "m/s", 1.0), ("max_w", "base max turn rate", "deg/s", 180 / math.pi),
                                     ("acc_v", "base acceleration", "m/s^2", 1.0),
                                     ("acc_w", "base turn acceleration", "deg/s^2", 180 / math.pi)):
            p, c = pb[k] * conv, cb[k] * conv
            if p > c + max(TOL_BASE, 0.002 * abs(c)):
                add(label, "controller stricter", f"{p:.3g} {unit}", f"{c:.3g} {unit}", "the controller limits the base to its value")
            elif p < c - max(TOL_BASE, 0.002 * abs(c)):
                add(label, "profile stricter", f"{p:.3g} {unit}", f"{c:.3g} {unit}", "the table stays inside both")
        if abs(pb["wheel_separation"] - cb["wheel_separation"]) > TOL_BASE:
            add("wheel separation", "note", f"{pb['wheel_separation']} m", f"{cb['wheel_separation']} m",
                "the wheel speed limit is computed with the profile's value")
        return out

    def effective(self, mode="strictest", cfg="load"):
        """Limits (rad), joint speeds (rad/s) and base limits of the simulated robot.
        mode `strictest`: per value the stricter of profile and config.py (what the robot does TODAY).
        mode `profile`:   the profile's values (what it does once config.py agrees with the profile)."""
        if mode not in ("strictest", "profile"):
            raise ProfileError("limits mode must be `strictest` or `profile`")
        cfg = self.controller_config() if cfg == "load" else cfg
        lim = [(math.radians(lo), math.radians(hi)) for lo, hi in self.limits_deg()]
        vel = [math.radians(v) for v in self.speeds_degps()]
        base = self.base()
        base["send_hz"] = 20
        if cfg is not None:
            base["send_hz"] = cfg["base"]["send_hz"]
            strict = mode == "strictest"
            # mode `profile`: a value within the comparison tolerance of config.py's still takes the stricter of the
            # two, so rounding in the profile (84.80 deg for 1.48 rad) never puts a command outside the controller
            near = lambda a, b, tol: abs(a - b) <= tol
            for i, n in enumerate(JOINTS):
                (lo, hi), (clo, chi), cv = lim[i], cfg["limits"][i], cfg["max_vel"][i]
                if strict or near(lo, clo, math.radians(TOL_DEG)):
                    lo = max(lo, clo)
                if strict or near(hi, chi, math.radians(TOL_DEG)):
                    hi = min(hi, chi)
                if lo > hi + 1e-9:
                    raise ProfileError(f"{n}: the profile's limits and config.py's do not overlap")
                lim[i] = (lo, max(lo, hi))
                if strict or near(vel[i], cv, math.radians(TOL_SPEED)):
                    vel[i] = min(vel[i], cv)
            for k in ("max_v", "max_w", "acc_v", "acc_w"):
                if strict or near(base[k], cfg["base"][k], max(TOL_BASE, 0.002 * abs(cfg["base"][k]))):
                    base[k] = min(base[k], cfg["base"][k])
        return lim, vel, base


def load_profile(path=None) -> RobotProfile:
    p = Path(path or os.environ.get("CMRL_ROBOT_PROFILE") or DEFAULT_PROFILE)
    return RobotProfile(yaml.safe_load(p.read_text()), p)


JOINT_MAP_HEADER = """# GENERATED from {src} by deploy/pmc/robot_profile.py --write-joint-map. Do not edit:
# change the robot profile and regenerate (tests/test_robot_profile.py checks that the two agree).
# Teacher (simulation) joints -> PatrickMovementControllers joints, radians:   hw = offset + sign * sim
# The earlier layout (Joint2 = shoulder_yaw, ...) is kept in joint_map_joint2_yaw.yaml.
"""


def write_joint_map(profile: RobotProfile, out=JOINT_MAP_FILE):
    m = profile.joint_map()
    Path(out).write_text(JOINT_MAP_HEADER.format(src=m["generated_from"]) + yaml.safe_dump(m, sort_keys=False, width=120))
    return Path(out)


def check_text(issues) -> str:
    if not issues:
        return "profile and config.py agree"
    w = max(len(i["item"]) for i in issues)
    return "\n".join(f"  {i['item']:{w}s}  profile {i['profile']:>20s} | controller {i['controller']:>26s} | "
                     f"{i['kind']}: {i['effect']}" for i in issues)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--write-joint-map", action="store_true")
    a = ap.parse_args()
    p = load_profile(a.profile)
    print(f"profile {p.path}")
    print(f"{'joint':8s} {'role':7s} {'limits [deg]':>20s} {'speed [deg/s]':>14s} {'home [deg]':>11s}  mapping")
    for n, (lo, hi), s, h in zip(JOINTS, p.limits_deg(), p.speeds_degps(), p.home_deg()):
        j = p.J[n]
        mp = (f"= {p.offset_deg(n):.2f} {'+' if j['sign'] > 0 else '-'} {j['model_joint']}" if j["role"] == "model"
              else f"held at {j['hold_deg']}" if j["role"] == "held"
              else f"closure 0 -> {j['open_deg']}, 1 -> {j['grip_deg']}")
        print(f"{n:8s} {j['role']:7s} {f'{lo:.2f} .. {hi:.2f}':>20s} {s:14.1f} {h:11.2f}  {mp}")
    issues = p.controller_check()
    print(f"\ncheck against {p.controller_path()}:")
    print(check_text(issues))
    if a.write_joint_map:
        print(f"\nwrote {write_joint_map(p)}")


if __name__ == "__main__":
    main()
