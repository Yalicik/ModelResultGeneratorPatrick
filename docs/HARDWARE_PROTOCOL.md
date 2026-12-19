# Patrick hardware protocol (Phase B): measure, then fit the simulator

This protocol produces the measurements that the simulation fit (Phase C, `cmrl/sysid.py`) and the first real
policy runs depend on. Everything here needs the robot. Every script also runs with `--mock` on the PC, so you can
check it before going to the robot. The run logs are written to `../patrick_robot/logs/<UTC>_<name>/`.

Commands are run from `ChangingModesRL/` unless they start with `./patrick`; those run from `../patrick_robot/`.
`EXPORT` stands for the policy folder you intend to run, for example `exports/fwd2_vis_gated_s1`.

## 0. Before switching on: audit the interface

```bash
scripts/py.sh deploy/patrick_adapter.py exports/fwd2_vis_gated_s1
```

The script exits non-zero if any line is `BLOCK`. With today's `config/robot.yaml` there is one BLOCK: the trained
stow elbow angle is 1.532 rad, but the elbow soft limit is ±1.40 rad. See step 1d.

## 1. Conventions and calibration (arm on the stand, base lifted or blocked)

| Step | Command | Pass when |
|---|---|---|
| 1a. Servo zeros | `./patrick --no-base calibrate servo-zero` with the arm at the CAD zero pose | `config/calibration.yaml` is written; `./patrick status` reads elbow and wrist within 0.02 rad of 0 at that pose |
| 1b. Yaw encoder | `./patrick --no-base calibrate dc-counts --deg 90` | `measured: true`; a 90° move reads 1.571 ± 0.02 rad |
| 1c. Joint signs | `./patrick --no-base move shoulder_yaw=0.2`, then `elbow_pitch=0.2`, from the zero pose | see below |
| 1d. Elbow at the stow angle | shoulder at −1.9 rad, then elbow 1.40 → 1.45 → 1.50 → 1.53 rad with `--speed 0.2`, watching cables and the stand | nothing touches; then set `servos.elbow_pitch.limits_rad: [-1.5708, 1.5708]` in `config/calibration.yaml` |
| 1e. Finger endpoints | each finger fully open, then closed on nothing; `./patrick status` | write the measured angles to `gripper.open_rad` / `closed_rad` (the adapter maps each finger through its own endpoints) |
| 1f. Finger torque | hang a known weight or spring scale on a finger at a known radius, read `load_finger_*` | `cmrl_adapter.finger_full_torque_nm` = torque / load fraction (datasheet guess: 1.8 N·m) |

**Expected joint signs.** These come from the training model's kinematics, with the base frame +x pointing to the
bumper, +y to the left and +z up. At the zero pose the hand is at the camera side (x = −0.50 m, z = 0.37 m).

- `shoulder_yaw` +0.2 rad moves the hand to the robot's right (−y, 7 cm): the arm turns counter-clockwise seen from
  above.
- `elbow_pitch` +0.2 rad raises the hand (+z, 4 cm) and moves it 4 cm further back.
- `wrist_roll` does not move the hand point. Check its direction against the simulator viewer:
  `scripts/py.sh -m cmrl.play`.

If a joint moves the wrong way, set `cmrl_adapter: {joint_sign: {<joint>: -1}}` in `config/calibration.yaml`. Then
re-run step 0.

**Why 1d matters.** We ran the camera-forward policy in simulation through Patrick's real command path, on the same
64 layouts (`deploy/verify_patrick_path.py`, `docs/results/hw/verify_patrick_fwd2.json`):

| Path | Successes |
|---|---|
| Runtime output straight into the simulator | 42/64 |
| Patrick's path with the elbow limit at 1.40 rad | 28/64 |
| Patrick's path with the elbow limit at 1.5708 rad | 40/64 |

If the arm cannot reach 1.53 rad safely, the policy has to be retrained with a stow pose at or below 1.40 rad
(`configs/gen.yaml` `stow.tcp_z`).

## 2. Timing

Record twice: once standing still, then once while you drive the robot with `./patrick teleop` in another terminal.

```bash
scripts/py.sh deploy/hw/zed_record.py --with-robot --seconds 30 --out recordings/timing_static
```

This writes `timing.json` with:

- `exposure_to_receive`: ZED image timestamp to host receive, i.e. the camera latency.
- `frame_period`
- `arm_state_age` and `base_state_age`

Also use the loop timing in every run's `summary.json`.

How the measurements set the simulator:

- **Camera latency.** Set `cam_latency_ticks = round(p50 / 0.1 s)` and `cam_latency_p = 1.0` in
  `configs/camera.yaml` (`dr` section). `cmrl/zed.py` now honours any number of ticks.
- **Command latency.** Use `arm_age_ms` together with the delays fitted in step 3 for `dr.latency_ticks`.

Training uses this convention: depth is delayed, while the joints and odometry are current. The runtime keeps it
because `HardwareMap.meas()` passes the current pose.

## 3. Dynamics (for `cmrl/sysid.py`)

Record on each floor the robot will drive on (tile, carpet, …). The base needs about 1.5 m of free space in the
camera direction.

```bash
scripts/py.sh deploy/hw/hw_traces.py base --floor tile --repeats 2
```

```bash
scripts/py.sh deploy/hw/hw_traces.py arm --repeats 2
```

```bash
scripts/py.sh deploy/hw/hw_traces.py arm --loaded --repeats 2
```

For the loaded run, put a full bottle in the closed gripper first.

What the recordings contain:

- **Base:** steps at 0.10 and 0.25 m/s camera-first, a bumper-first step at 0.05 m/s, turns at 0.5 and 1.0 rad/s in
  both directions, an arc, and a wheel-saturating arc. Each is followed by a stop, which records braking. A seeded
  policy-like sequence is kept for held-out validation.
- **Arm:** 0.05 rad and 0.3 rad steps, plus 10 Hz ramps at the policy's maximum joint speed (held out).

Fit the recordings, then fit the simulator's response to the same profiles, and compare:

```bash
scripts/py.sh -m cmrl.sysid fit ../patrick_robot/logs/*traces_base_tile* --out docs/results/hw/sysid_real_base_tile.json
```

```bash
scripts/py.sh -m cmrl.sysid sim --kind base --out runs/sysid_sim_base
```

```bash
scripts/py.sh -m cmrl.sysid fit runs/sysid_sim_base --out docs/results/hw/sysid_sim_base.json
```

```bash
scripts/py.sh -m cmrl.sysid compare docs/results/hw/sysid_real_base_tile.json docs/results/hw/sysid_sim_base.json
```

Do the same with `--kind arm` and the arm logs. Acceptance: held-out R² ≥ 0.9 on the real logs (the model family
fits the robot).

The comparison then sets three things:

- the extra delay, as latency ticks;
- the servo speed scale, `vmax_real / vmax_sim`;
- the base gain and time constant: wheel actuator gain, and odometry scale error in `configs/robot_reference.yaml`.

Choose the randomisation ranges around the fitted values, spanning floors and repeats. Re-fit on a profile that
was not used for fitting, and check it before training with the new ranges.

**Check of the fitting code (simulator traces with known changes).** We injected a 60 ms command delay, slower
wheels and a 0.95 odometry gain into the base, and a 40 ms delay and a 30 % slower servo into the arm. The fit
recovered:

- **Base delay:** exactly (+3 ticks).
- **Base odometry gain:** a ratio of 0.945, against 0.95 injected.
- **Arm delay:** +2 ticks on the elbow and wrist, +3 on the shoulder.
- **Arm speed:** a ratio of 0.70–0.77, against 0.70 injected.

Held-out R² was at least 0.98. The arm delay is only identifiable because of the small 0.05 rad steps: large steps
saturate the rate limit, which hides the delay.

## 4. Grasp physics

For each fill (full, half, empty), with 3 repeats:

```bash
scripts/py.sh deploy/hw/hw_traces.py grasp --fill full
```

The run does a load-limited grip (`patrick grip`), a 2 s hold, a lift, a 5 s hold and a shoulder swing while holding.
You answer the slip question at the end; the answer goes into the run log.

Then reproduce the same sequence in simulation with the new randomisation flags (`cmrl/env.py`, all off by default):

- `object_friction_mode: pair`: the fingers take the bottle's sampled friction. MuJoCo combines two contacting geoms
  of equal priority by taking the larger friction. With the fingers at 1.0, a bottle friction below 1.0 therefore
  did not change the pad–bottle contact.
- `object_inertia_with_mass: true`: inertia scales with the sampled mass. Before, only the mass changed.
- `object_com_z: [lo, hi]`: shifts the centre of mass to represent the fill level.

Pick the friction range whose simulated slip and hold match the real ones per fill. The real grip is weaker than the
simulated one: 30 % torque limit × 1.8 N·m = 0.54 N·m per finger, against 1.0 N·m in the simulator. This is the
first number to match.

## 5. Perception

Record scenes with the detector you will use (`--detector module:function` returns a bool mask from RGB and depth):

- a clear bottle, a labelled bottle and a partly occluded bottle (behind another object, at the table edge);
- distances of 0.5, 1, 2 and 3 m;
- two tables.

```bash
scripts/py.sh deploy/hw/zed_record.py --detector mydet:detect --seconds 20 --out recordings/clear_1m
```

From the `frame_*.npz` files, measure per condition:

- the depth hole fraction on the bottle and its surroundings;
- depth noise against distance;
- mask misses, mask erosion and dilation (against a hand label on a few frames);
- the confidence map.

Compare these with the `dr` noise ranges in `configs/camera.yaml`. The confidence threshold (`--confidence`) is
recorded with the run.

Bottle position alone is not enough. In simulation, the near-zone bottle error is 2.8 mm (90th percentile), but the
far-zone pre-dock error is 0.56 m (90th percentile, `docs/results/gen/perception_nominal.json`). Measure the
**dock error** too: tape-measure the base's position and heading against the table edge at the moment the arm
starts reaching. Compare it with the simulator's stage measure `dock_pos_err` (`cmrl/phase_c_compare.py`).

## 6. First closed-loop runs (after 1–5)

```python
import sys; sys.path[:0] = ["../patrick_robot", "deploy", "deploy/hw", "exports/fwd2_vis_gated_s1"]
from patrick_robot.config import load_config
from patrick_robot.robot import Robot
from cmrl_cam_runtime import CameraPolicyRuntime
from cmrl_supervisor import RuntimeSupervisor
from patrick_adapter import HardwareMap, run
from zed_record import ZedSource          # deploy/hw
cfg = load_config()
rt = CameraPolicyRuntime("exports/fwd2_vis_gated_s1")
hm = HardwareMap(cfg, rt.spec)
with Robot.connect(cfg=cfg, log_name="cmrl_fwd2") as robot:
    run(robot, rt, hm, ZedSource(detector=my_detector), seconds=60, supervisor=RuntimeSupervisor(rt))
```

Patrick's safety shield still stops the robot on bumper, cliff, wheel drop and stale feedback (`config/robot.yaml`
`safety`). The policy does not read those sensors, but the shield does.

The supervisor (`cmrl/supervisor.py`) adds two things by default:

- a swept-volume check of the chassis, the stowed arm and a carried bottle, for driving and turning;
- a grasp guard: the gripper closes only with the base settled, and after more than two retries the run ends in a
  safe abort.

A third rule exists but is off by default: `fresh_gate=True` turns the camera toward the bottle to re-acquire it when
its estimate is stale. In simulation it cost successes, even with 5 % odometry drift (`docs/DESIGN.md`). Turn it on
only if the real odometry drift measured in step 3 makes stale estimates miss the dock.

Start with the base lifted. Then run on the floor with no obstacles, then with one low obstacle. Record each run's
outcome with the same measures as the simulator comparison:

- reached the bottle;
- any contact;
- minimum clearance;
- dock error;
- retries;
- hold time;
- safe aborts.

## 7. Held-out real evaluation

Lay out N ≥ 20 scenes (table, bottle and obstacle positions drawn once, written down, never used for tuning). Run
each controller on every scene, in a random order:

- the conventional controller on estimates (`cmrl/est_expert.py`);
- the controller with learned corrections (`cmrl/residual.py`);
- the gated student, with and without the supervisor.

Compare them pairwise, with the exact McNemar test (as in `cmrl/gen_evaluate.py`) on success and reached-near, and
the medians of the stage measures. The simulated counterpart uses the same measures:

```bash
scripts/py.sh -m cmrl.phase_c_compare
```
