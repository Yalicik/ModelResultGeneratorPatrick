# Real-robot test of the TD3 teacher without perception

The teacher `gen_teacher_s1` (privileged TD3, generalisation phase) drives Patrick to the table and grasps the bottle.
No camera is used. You measure the scene by hand. The PC builds the same scene in simulation, runs the teacher there,
and produces the robot's movements. The robot then runs them in one of two modes:

| Mode | What runs on the robot | Corrects |
|---|---|---|
| `playback` | the command file of the simulated run, open loop (joint / finger targets and Kobuki v, w every 0.1 s) | nothing |
| `closed` | the teacher itself, every 0.1 s, from the measured scene + Kobuki odometry + joint encoders + finger loads | differences in how the base and the arm actually move |

Neither mode corrects a wrong measurement: if the bottle is 2 cm away from where you measured it, the robot grasps
2 cm next to it. How accurate the measurement must be is in [Results](#results-on-the-example-scene).

> **Which controller.** The robot is driven with `~/Desktop/PatrickMovementControllers` (2026-12-14). Use
> [section 5](#5-on-the-robot-with-patrickmovementcontrollers). Sections 3 and 4 (`deploy/hw/teacher_run.py`) are
> for the `../patrick_robot` controller; the scene measurement (section 2) and the error study apply to both.

> **Robot profile** (2026-12-16): `docs/ROBOT_PROFILE.md`. One file describes the real robot
> (`configs/robot_profile_patrick.yaml`), one command per scene (`deploy/pmc/scene_to_robot.py`) runs the model on
> that robot in simulation and writes the degree table and an adaptation report. Tables are not edited by hand.

> **Hand-placed test scenes** (2026-12-15): `docs/REALTEST.md` (`scripts/py.sh -m realtest ...`) wraps section 5
> into a workflow: a top-view editor to place scenes, one results bundle per scene (replica, expected run, set-up
> sheet, robot commands), and a comparison of each robot log with the simulated run.

## Files

| File | Where it runs | What it does |
|---|---|---|
| `configs/real_scene_example.yaml` | | the measurement sheet (copy it per scene) |
| `deploy/export_teacher_policy.py` | PC | exports the teacher to `exports/gen_teacher_s1/` (done) |
| `deploy/teacher_replica.py` | PC (GPU) | scene check, simulated replica, command file, video, error study |
| `deploy/teacher_scene.py` | PC | scene file -> simulation layout, range checks, `scene_plan.json` |
| `deploy/cmrl_teacher_runtime.py` | robot | the teacher on the robot's own sensors (`closed` mode) |
| `deploy/hw/teacher_run.py` | robot | runs `playback` or `closed` through Patrick's safety shield, logs everything |
| `tests/test_teacher_real.py` | PC | scene parsing, runtime observation and grasp attach, playback on the mock robot |

## 1. Once, before the first run

These come from `docs/HARDWARE_PROTOCOL.md` step 1. The replica assumes the CAD conventions, so a wrong one moves the
robot wrongly in both modes.

1. **Kobuki mount.** In the CAD model the arm and the ZED 2 are on the side opposite the bumper, so the robot drives
   camera-first with the Kobuki going backwards. If yours is mounted the other way, tell me (export setting
   `kobuki_mount.flip`).
2. **Joint zeros and signs** (`./patrick --no-base calibrate servo-zero`, then the sign checks of step 1c).
3. **Elbow at 1.53 rad.** The teacher holds the elbow at about 1.45–1.53 rad while driving. Patrick's soft limit is
   1.40 rad, so today the shield clamps it (the replica does the same and warns). If step 1d shows the arm clears at
   1.53 rad, set the limit to ±1.5708 in `config/calibration.yaml` and add `--elbow-limit 1.5708` to the replica.
4. **Finger endpoints** (step 1e). The grasp is detected from the finger load (above 0.3 of the simulated 1 N·m
   finger torque, while closing and short of fully closed). The real grip is limited to 30 % of 1.8 N·m, so measure
   the load you actually get on a bottle (step 1f) before trusting the grasp detection.
5. **Arm start pose.** The run starts with the arm in the teacher's stow pose: shoulder −1.9 rad, elbow 1.53 rad
   (1.40 clamped), wrist 0, gripper open. `teacher_run.py --goto-start` moves the arm there slowly.

## 2. Measure the scene

Use the robot itself as the frame. It makes the robot's start pose exact by definition, and what matters (the bottle
relative to the robot) becomes a direct measurement:

1. Put the robot at its start. Its origin is the Kobuki centre (midpoint between the two drive wheels).
2. Lay a straight line on the floor (tape, string or a laser line) from the Kobuki centre in the direction the ZED 2
   looks. That line is +x. +y is 90° to its left, seen from above.
3. In the scene file, set `robot_start: {x: 0, y: 0, camera_yaw_deg: 0}`.
4. Measure the bottle centre (`bottle: {x, y}`): its distance along the line, and its distance to the side of the
   line (left is +y). Use a set square at the bottle.
5. Measure the table the same way: its centre, and its rotation from the line (`yaw_deg`). Also give its size and the
   height of the top surface.
6. Measure any obstacle within about 4 m the same way. There can be at most 7. Kinds and fields are listed in the
   example file.

The trained ranges are listed at the top of the example file. The robot should start "a little far": 0.6–1.5 m from
the table edge, with the camera pointing at the bottle within 34°. Then it has to drive, turn, dock and grasp.

## 3. On the PC: build the replica and the command file

```bash
scripts/py.sh deploy/teacher_replica.py configs/my_scene.yaml
```

It prints the scene check (`WARN`: outside the trained ranges, `BLOCK`: cannot run, for example a bottle outside
the top). Then it prints the result of three modes, each on 32 simulated worlds. World 0 is the scene exactly as
measured. Worlds 1–31 differ from it by measurement errors: bottle ±1 cm, start ±1.5 cm and ±1.5° (standard
deviations), and a ±3 % base speed error.

- `teacher_sim`: the teacher with the true positions (the upper bound);
- `closed`: what the robot will do in closed mode;
- `open`: what the robot will do in playback mode.

`--sig-bottle`, `--sig-start`, `--sig-yaw` and `--gain-err` set the assumed errors. Set them to how well you think you
measured.

It writes to `runs/real/my_scene/`:

| File | Content |
|---|---|
| `commands.csv` | one row per 0.1 s: hardware joint / finger targets, Kobuki v / w, and the expected odometry pose (from the start), floor pose, joint angles, zone and grasp state |
| `commands.meta.json` | rate, start pose, joint limits used, outcome of the measured scene |
| `scene_plan.json` | the measured scene in the start's odometry frame (for `closed`) |
| `replica.mp4` | the measured scene's closed-loop run: top view, ZED view, zone, gates, grasp |
| `report.json` | scene check and the three modes' results |

Look at `replica.mp4` before you run the robot. The robot will try to do exactly that.

## 4. On the robot

Copy `ChangingModesRL/` (at least `deploy/`, `exports/gen_teacher_s1/` and `runs/real/my_scene/`) next to
`patrick_robot/` on the robot computer. Playback needs only numpy and patrick_robot. Closed mode also needs torch
(CPU).

First run with the base lifted or blocked. Then run on the floor.

```bash
python3 deploy/hw/teacher_run.py playback runs/real/my_scene/commands.csv --goto-start
```

```bash
python3 deploy/hw/teacher_run.py closed runs/real/my_scene/scene_plan.json --goto-start --seconds 40
```

Before it moves, `teacher_run.py` does these checks:

1. It refuses if the joint limits in `patrick_robot/config` differ from the ones the replica used. Regenerate the
   replica after changing them.
2. It moves the arm to the start pose (`--goto-start`) or refuses if the arm is more than 0.05 rad away.
3. It asks you to type `go` once the robot is at the measured start, the area is clear and the e-stop is in reach.

Patrick's safety shield still applies (joint limits, speed and acceleration limits, bumper, cliff, wheel drop,
stale feedback). Ctrl-C stops the base and holds the arm.

Each run writes the patrick_robot log (`logs/<UTC>_teacher_<mode>/samples.csv` at 50 Hz) and `policy_ticks.csv`
(10 Hz: commands, odometry from the start, and in playback mode the replica's expected values next to them). At the
end it prints the final odometry pose, next to the replica's for playback.

**Measure after each run:**

1. The outcome: grasped and lifted / touched but missed / knocked over / did not reach.
2. With tape, the base position and camera direction when the arm started reaching (the zone turns `near` in
   `policy_ticks.csv`) and at the end.
3. Where the fingers closed relative to the bottle (cm left/right, in front/behind).

Send me the log folder with these notes. The difference between the odometry and your tape measurement is the
odometry error. The difference between the measured and the commanded motion is what the simulation has to learn
(`docs/HARDWARE_PROTOCOL.md` step 3).

## 5. On the robot with PatrickMovementControllers

The teacher runs as a `Policy` of your controller's `deploy.py`. Nothing in the controller changes.

| File | What it does |
|---|---|
| `deploy/pmc/teacher_policy.py` | closed loop: your `obs` -> the teacher runtime -> `arm_q` (6) and `base_vel` |
| `deploy/pmc/playback_policy.py` | open loop: plays `commands_pmc.csv` |
| `deploy/pmc/joint_map.yaml` | teacher joint -> robot joint: `hw = offset + sign * sim` |
| `deploy/pmc/pmc_replica.py` | the simulated replica through the same policy and your controller's safety layer |
| `tests/test_pmc.py` | joint map, start pose, time scaling, virtual arm, frozen fingers |

**How the outputs map.** Joint1 is held at 45°. Joint2 / Joint3 / Joint4 are the teacher's shoulder / elbow / wrist,
through the joint map. Joint5R / Joint5L get the teacher's closure (0 = open, 1 = closed) between your open and closed
angles. `base_vel` is the teacher's Kobuki (v, w), scaled like the simulation when a wheel would exceed 0.28 m/s. In
the other direction: joint angles back through the map, joint velocities from successive readings, `gripper_load`
x 1.8 N m as the finger load, `base_pose` / `base_vel` as the odometry. Your safety layer applies afterwards.

### 5.1 Measure the joint map (once)

`joint_map.yaml` ships with placeholders (`offset: 0`, `sign: 1`, `verified: false`). While it is not verified, the
policy runs in **virtual-arm mode**: the real arm holds still, the teacher sees a simulated arm, and only the base moves.

The simulation's zero pose is the pose the CAD was drawn in; `docs/sim_arm_conventions.png` shows it and which way +
turns each joint. The real arm cannot reach it (it needs Joint4 at 0, below its 0.16 limit). The reference pose is
therefore the controller's **HOME** (`config.HOME = [π/4, 0, π/2, 0]`; Joint4 stops at 0.16). As the user described
it on 2026-12-15, at HOME the red shoulder link points straight out from the robot, the green forearm hangs vertically,
and the hand continues in line. In the simulation that pose is shoulder_yaw −0.2035 and elbow_pitch −0.6921
(`docs/sim_arm_home.png`). Joint by joint:

| Joint | simulation joint | offset | sign |
|---|---|---|---|
| Joint2 (DC) | shoulder_yaw | +0.2035 | +1 (checked 2026-12-16) |
| Joint3 | elbow_pitch | +2.2629 | +1 (checked 2026-12-16; −1 would put the teacher's elbow range entirely outside the limits 1.53 … 3.28) |
| Joint4 | wrist_roll | 0, assumed: the two fingers sit left and right of each other at HOME, as in the simulation at 0 (±π/2 if they sit front and back) | +1 (checked 2026-12-16) |

These values are in `joint_map.yaml` with `verified: true` since 2026-12-16. The finger orientation at HOME and the
step 1 tape check are still open.

1. `python3 tools/arm_cli.py home`. Compare the arm with `docs/sim_arm_home.png`. Then check the model with a tape. The
   simulation has the shoulder pivot 57.7 cm above the floor and 15.0 cm ahead of the Kobuki centre, and the elbow
   pivot 58.3 cm high and 33.0 cm ahead. At HOME the lowest finger point is 30.5 cm above the floor. If a number is
   more than about 1 cm off, the model is off, not the angles.
2. From HOME, run `python3 tools/arm_cli.py move 2 10`, `move 3 10` and `move 4 10`, each followed by `-10` to go back.
   A joint's sign is +1 if it turns the way the simulation's + does, otherwise −1. In the simulation, facing the camera
   direction:
   - +shoulder swings the arm to the robot's **left** (it turns about a vertical axis);
   - +elbow swings the hanging forearm forward and up;
   - +wrist turns the gripper counter-clockwise seen from above (at HOME the hand points down).

   (Before 2026-12-15 this section said +shoulder goes "right": that was facing the bumper.)
3. Write the offsets and signs, set `verified: true`, and rerun the replica (5.2) with `--arm real`. It shows how much
   of the teacher's motion your joint limits clip.

**Why it has to be measured.** The logs cannot show a wrong offset. The encoders report the commanded angle in
hardware terms whatever the map says, so the arm-lag numbers look perfect even when every angle is off. Only an
outside measurement catches it: the picture, a tape, an inclinometer. Repeat step 1's tape check after any servo-horn
refit or servo recalibration (`C` command), because the PC cannot see either.

The teacher's joint ranges on the example scene, in simulation coordinates: shoulder −1.9 (stow) … about 0.05, elbow 0.9 … 1.53, wrist about
−0.05 … 0. Your current limits are Joint2 ±1.48, Joint3 1.53 … 3.28, Joint4 0.16 … 3.89. Depending on the offsets,
the start pose (shoulder −1.9) and part of the reach may be clamped; the replica warns.

### 5.2 On the PC: replica through your controller

```bash
scripts/py.sh deploy/pmc/pmc_replica.py configs/my_scene.yaml --arm virtual --fingers-absent
```

```bash
scripts/py.sh deploy/pmc/pmc_replica.py configs/my_scene.yaml --arm real
```

It writes `runs/real/my_scene_pmc_<arm>/` with `scene_plan.json`, `commands_pmc.csv`, `report.json` and
`replica.mp4`. `--fingers-absent` models today's disconnected fingers (frozen open).

### 5.3 On the robot

Copy `ChangingModesRL/` (at least `deploy/`, `exports/gen_teacher_s1/` and the scene's `runs/real/...` folder) to the
Jetson. The policy needs numpy, torch (CPU) and pyyaml. Run from `PatrickMovementControllers/`, `--dry-run` first:

```bash
python3 deploy.py --policy ../ChangingModesRL/deploy/pmc/teacher_policy.py --model ../ChangingModesRL/runs/real/my_scene_pmc_real/scene_plan.json --hz 10 --dry-run
```

```bash
python3 deploy.py --policy ../ChangingModesRL/deploy/pmc/teacher_policy.py --model ../ChangingModesRL/runs/real/my_scene_pmc_real/scene_plan.json --hz 10 --duration 90
```

Open loop instead:

```bash
python3 deploy.py --policy ../ChangingModesRL/deploy/pmc/playback_policy.py --model ../ChangingModesRL/runs/real/my_scene_pmc_real/commands_pmc.csv --hz 10
```

Use `--base-only` for the first floor run: the arm keys are then empty and the teacher uses its simulated arm.

**What happens in a closed run (real-arm mode).**

1. **Start pose.** The arm drives to the teacher's start pose, clamped to your limits; the base waits. The shoulder
   needs about 12 s for 1.48 rad.
2. **Time scaling.** The teacher runs at 10 Hz. Whenever a joint lags its target by more than 0.05 rad (wrist 0.08),
   the teacher pauses and the base stops until the arm has caught up. This is needed because the real shoulder is
   capped at 0.12 rad/s and the teacher expects 0.8 rad/s. A pause longer than 20 s is ended anyway (printed).
3. **Fingers.** A frozen finger (`arm_valid` False) stays where it is; then no grasp is detected and the teacher
   keeps retrying.

Each run writes `pmc_<time>.csv` next to the scene plan: phase (`goto_start`, `run`, `paused`), zone, reach distance,
closure, grasp detection, commands, measured joints, loads, odometry. Playback writes `playback_<time>.csv` with the
replica's expected odometry next to the measured one.

## Results on the example scene

Simulation only (no real-robot data yet). Scene: `configs/real_scene_example.yaml`. The robot starts about 1 m from the
table edge, with the camera on the bottle. 32 worlds per row: world 0 is the scene as measured, worlds 1–31 have the
listed errors (standard deviations; speed: uniform). Arm start clamped to Patrick's 1.40 rad elbow limit unless stated.
"Knocked over" = the bottle fell or tipped (counted inside the failures). Study scripts: `runs/real/study_*.sh`;
table: `python3 runs/real/study_table.py`.

| Errors in the measurement | teacher, true positions | closed | playback |
|---|---|---|---|
| none (odometry noise only) | 32/32 | 32/32 | – |
| bottle 1 cm, start 1.5 cm, heading 1.5°, speed ±3 % | 32/32 | 19/32 (2 knocked over) | 17/32 (3 knocked over) |
| bottle 0.5 cm | – | 32/32 | 31/32 (1 knocked over) |
| bottle 1 cm | – | 29/32 (2 knocked over) | 30/32 (1 knocked over) |
| heading 0.5° | – | 32/32 | 32/32 |
| heading 1.5° | – | 25/32 (5 knocked over) | 22/32 (7 knocked over) |
| start position 1.5 cm | – | 24/32 (3 knocked over) | 20/32 (8 knocked over) |
| base speed ±3 % | – | 31/32 (1 knocked over) | 32/32 |
| robot-frame measurement: bottle 0.7 cm, speed ±3 % | – | 30/32 (2 knocked over) | 24/32 (4 knocked over) |
| as row 2, elbow limit raised to 1.5708 | 32/32 | 20/32 (2 knocked over) | 19/32 (3 knocked over) |
| 1.5 m start (`runs/real/scene_15m.yaml`), errors as row 2 | 32/32 | 13/32 (4 knocked over) | 12/32 (5 knocked over) |
| 1.5 m start, robot-frame measurement | 32/32 | 24/32 (6 knocked over) | 19/32 |

What this says:

1. **The robot runtime reproduces the teacher.** With exact measurements, closed mode equals the teacher with
   its training inputs (32/32 both). Its observation matches training except at three points:
   - the route cost at the dock (one map cell differs: the depth map of training marked the dock cell blocked);
   - obstacles counted as seen up to 4 ticks earlier (no occlusion in the field-of-view check);
   - the order of two obstacles at nearly equal distance.

   None of the three changed an outcome.
2. **What fails is the bottle's position relative to the robot.** 0.5 cm of bottle error or 0.5° of heading
   error is harmless; 1.5° of heading (about 3 cm sideways at the bottle) or 1.5 cm of start error costs a quarter of
   the grasps, and a missed grasp often knocks the bottle over. Measure in the robot's frame (section 2).
3. **Closed mode is better than playback once errors combine** (30 vs 24 of 32 with robot-frame measurement); alone,
   a ±3 % speed error does not matter on a 0.5 m approach.
4. **Start distance.** From 1 m the robot is already near the teacher's pre-dock point: it first turns about 70° to
   the side, shifts 15 cm and turns back before driving in. From 1.5 m it drives straight in (dock at 7.5 s,
   grasp at 8 s), but the same heading error moves the bottle further sideways (13/32 instead of 19/32). Start at
   1.0–1.5 m and measure in the robot's frame.
5. **The elbow clamp at 1.40 rad** did not change the outcome on this scene (20 vs 19 of 32).
6. **Not modelled:** the real grip force (30 % torque limit), real wheel / servo dynamics and delays, floor slip. The
   first real runs measure these (section 4).

### Through PatrickMovementControllers (`runs/real/study_pmc.sh`)

Same example scene, robot-frame errors (bottle 0.7 cm, speed ±3 %), 32 worlds, through `teacher_policy.py` and an
emulation of the controller's safety layer (its joint speed caps 0.12 / 0.6 / 0.8 rad/s, base limits). The joint map
is not measured yet, so the arm rows ignore the controller's joint LIMITS (`--speed-only`) and show the effect of the
slow joints alone.

| Arm | closed | playback | measured scene |
|---|---|---|---|
| virtual (arm holds), fingers absent | 0/32 (no grasp possible) | 0/32 | base docks 1 cm from the full replica's dock, heading 8° different |
| real, speed caps, time scaling on | 28/32 (3 knocked over) | 27/32 (2 knocked over) | success at 44 s, 32 s of it paused for the shoulder |
| real, speed caps, time scaling off | 0/32 (32 knocked over) | 0/32 (32 knocked over) | base arrives before the arm, bottle knocked over |
| for reference: teacher at the trained joint speeds (table above) | 30/32 | 24/32 | success at 11 s |

Time scaling is what makes the slow shoulder workable. The virtual-arm mode is a base test only: the teacher steers the
base a little differently when its arm is simulated (8° at the dock), so do not judge docking accuracy from it.
