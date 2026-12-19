# Robot profile: from the model's output to the robot's input

The model (`exports/gen_teacher_s1`) was trained on a simulated robot that is not exactly Patrick. Until 2026-12-16
the difference was repaired by editing the degree table after the model had run. Now the real robot is described once,
in **`configs/robot_profile_patrick.yaml`**, and that description is applied **while the model runs in simulation**.
The recorded run is the degree table. Nobody edits it.

## One command per scene

```bash
scripts/py.sh deploy/pmc/scene_to_robot.py scenes/real/small_table_front_90cm.yaml
```

It writes `runs/real/<scene>/profile/` (about 1.5 minutes for 32 worlds on the laptop GPU):

| File | What it is |
|---|---|
| `commands_deg.csv` | the input for the robot, in degrees, one row per 0.1 s |
| `ADAPTATION_REPORT.md` | what the model asked for and what the robot received; a verdict per joint and for the base |
| `HOW_TO_RUN.md` | the three `deploy.py` commands (dry run, arm only, arm and base) |
| `report.json`, `replica.mp4` | simulation outcomes per world, video of the recorded run |
| `robot_profile_used.yaml` | the profile the table was made with |

Options: `--limits profile` (see "Limits" below; writes `profile_limits/`), `--name NAME` (another folder name),
`--worlds`, `--no-video`, `--profile FILE` (another profile).

## What the command does

It runs the same simulated worlds three times (world 0 is the scene as measured, the others have set-up errors):

1. **trained**: the model on the robot it was trained for. This is the reference.
2. **profile**: the model on the robot of the profile, closed loop. World 0 of this pass is the degree table.
3. **table**: the degree table played by the robot-side player (`deploy/pmc/degree_playback_policy.py`), in every world.

How the profile acts inside pass 2, every 0.1 s:

- a model target beyond a joint limit is moved to the limit, and the model sees a joint at its limit;
- the command of each joint moves toward the model's target no faster than the joint's speed in the profile. For the
  fingers that speed follows from `fingers.closing_time_s`;
- the model's "hand closed" ends at the fingers' `grip_deg`;
- **the model waits** (it is not stepped and the base stops) while an arm joint is behind its target or the fingers
  are still on their way. With `fingers.move_before_arm` the arm command also holds until the fingers have arrived.
  Slow fingers and "lift only after the grasp" come from this waiting;
- the base gets no motion command while the hand is closing or closed (`base.still_while_gripping`);
- the arm starts at HOME and first goes to the model's start pose, as far as the limits allow, while the base waits.

The `phase` column of the table (start, approach, close, lift, hold) is a label of what the model was doing in that
row. Rows are not moved or re-timed.

## The adaptation report

For every joint and for the base: the range the model asked for, the range the robot received, the largest and mean
gap, time at a limit, time the model asked for motion beyond a limit, time the model waited, and the start-pose gap.
Each item gets one verdict:

| Verdict | Meaning |
|---|---|
| fits | the profile changed nothing that matters |
| adapted | the profile changed the model's output (waited, slowed, limited) within the bounds in `report:` |
| model does not fit the robot | beyond a `does_not_fit` bound: a candidate for retraining, not for patching |

The overall verdict is the worst item, and also "does not fit" if the profile pass loses more successes against the
trained pass than `report.success_drop_worlds_fraction` allows. The last section lists what only retraining can fix.

## Changing a robot fact

Edit `configs/robot_profile_patrick.yaml` (degrees, as the controller reads them), then:

```bash
python3 deploy/pmc/robot_profile.py --write-joint-map
```

That prints the profile, checks it against the controller's `config.py` and regenerates `deploy/pmc/joint_map.yaml`
(the file `deploy.py`'s `teacher_policy.py` reads; do not edit it by hand). Then rerun the scene command.

| To change | Edit |
|---|---|
| a joint limit | `joints.<Joint>.limit_deg` |
| a joint's top speed | `joints.<Joint>.max_speed_degps` |
| finger closing time | `fingers.closing_time_s` |
| where the fingers stop when the hand closes | `joints.Joint5R.grip_deg`, `joints.Joint5L.grip_deg` |
| the zero of a joint (after re-calibration) | `joints.<Joint>.home_deg` (the reading at HOME) |
| which way + turns | `joints.<Joint>.sign` |
| lift only after the fingers have stopped | `fingers.move_before_arm` |
| base limits | `base.*` |
| when an item counts as "does not fit" | `report.*` |

## Limits: the profile and the controller's `config.py`

The controller clamps every command to `~/Desktop/PatrickMovementControllers/patrick_control/config.py`. Every run
compares the two files and lists each disagreement at the top of the report.

- `--limits strictest` (default): per value the stricter of the two. This is what the robot does **today**, and the
  table never contains motion the controller would clamp.
- `--limits profile`: the profile's own values. This is what the robot does **once `config.py` agrees with the
  profile**. `HOW_TO_RUN.md` then starts with a warning and says how many table values today's controller would clamp.

**Which `config.py`.** The controller the robot runs is on the robot's computer
(`isl7n@isl7n-desktop.local:~/patrick_new_ws/PatrickMovementControllers`). The profile's `controller.config_py`
points at a read-only copy of that file in `configs/robot_snapshots/`; refresh the copy when the robot's file changes.
`~/Desktop/PatrickMovementControllers` on this PC is an older copy.

**State on 2026-12-16, late: every table is marked DO NOT RUN** (`do_not_run:` in the profile). The calibrated
Joint3 limits 15 .. 190 are raw servo degrees. The controller's Joint3 angle, which the profile and the tables use,
is raw + 77.5 deg, so the limits are 92.5 .. 267.5. The robot's `config.py` also notes Joint3's HOME at raw 220.11
deg (297.61), where the profile still has the earlier reading 89.68. Until Joint3's reading at HOME and its direction
are measured again, a table's Joint3 column cannot be trusted. The results below were made with Joint3 limits taken
as 15 .. 190 in controller units and HOME at 89.68; they show that the method works, not what the robot should run.

## Old tools

- `deploy/pmc/commands_to_degrees.py --close-seconds` re-times the grasp after the run. It still works, prints a
  warning and marks the table `manual_override` in its meta file. Use it only for a deliberate one-off.
- `deploy/pmc/pmc_replica.py` and `verify_degree_table.py` still work and now read the generated joint map.
- `deploy/pmc/joint_map_joint2_yaw.yaml` is the earlier, wrong layout, kept for the tests.

## First result: `small_table_front_90cm` (2026-12-16)

Full comparison with the hand-re-timed table of the same day: `runs/real/small_table_front_90cm/COMPARISON.md`.

| | Old controller limit 87.66 deg (`profile_old_config_joint3_87deg/`) | Calibrated Joint3 limits 15 .. 190 deg (`profile_limits/`, and `profile/` after the `config.py` change) |
|---|---|---|
| Measured scene, table through the player | success, 12.8 s | success, 15.4 s |
| 32 worlds, table through the player (repeats) | 31, 30, 31, 28, 31 | 31, 30 (with 14 .. 186 earlier: 30, 31, 30) |
| 32 worlds, model closed loop on the profile | 31, 30, 30, 30, 29 | 31, 30 (earlier: 30, 31, 31) |
| 32 worlds, model on its trained robot | 32 in all five | 32, 30 (earlier: 31, 32, 32) |
| Hand-re-timed table through the player, for comparison | 28, 28 | |
| Overall verdict | model does not fit the robot (Joint3 start pose 95.2 deg off) | model does not fit the robot (Joint3 start pose 22.5 deg off) |

Repeats of the identical command differ by one to three worlds (the GPU simulator is not exactly repeatable), so the
tables without hand edits are not worse than the hand-re-timed one, and not measurably better. Nothing was run on
the real robot.

What only retraining can fix, from the two reports and the profile:

1. **Start pose.** The model was trained to start with the arm swung to the right (Joint3 would read -7.5 deg).
   Joint3 cannot go there (limit 15 deg). The run starts from a pose the model never
   started from in training. It works in this scene; that is not a guarantee for others.
2. **Joint ranges.** In robot degrees the model's shoulder range is -13.7 .. 216.3 (robot 15 .. 190) and its forearm
   range is -42.3 .. 137.7 (robot 9.17 .. 222.88). In this scene the model never asked beyond a limit; a scene that
   needs the arm far to the right or the forearm low would.
3. **Joint3 speed.** 34.4 deg/s on the robot, 45.8 deg/s in training. With the 15 deg limit the model waits 1.6 s for
   Joint3 during the approach, and the base stands still meanwhile.
4. **Finger speed.** 2.5 s on the robot, 0.4 s in training. The model waits 2.2 s. A model trained with slow fingers
   could time the grasp itself instead of being stopped.
5. **Start from HOME.** 3 s of arm motion before the model runs.

Not in the simulation at all, so neither the profile nor this report can see them: Joint4 sagging under load on the
robot, the bottle being narrower in the real hand than in the simulated one, odometry against gyro, and the DC
shoulder (Joint2), which the model does not have.

## What the profile cannot fix, and using it in training

The profile only limits, slows and orders the model's commands. It cannot give the model a start pose or a joint
range it was not trained with; the report marks those "model does not fit the robot".

The same file can constrain the simulated robot in training, so that the model learns on a robot with these facts
(nothing of this is done yet):

| Robot fact (profile) | Training setting it would replace |
|---|---|
| `joints.Joint3/Joint4.limit_deg` (through the offsets) | the arm's control range (`arm_lo`, `arm_hi`; today +-115 and +-90 deg) |
| start pose inside those limits | `configs/gen.yaml` `stow.shoulder_yaw` (today -108.9 deg) |
| `max_speed_degps` | `configs/task.yaml` `arm_delta_max` (today 45.8 / 45.8 / 85.9 deg/s) |
| `fingers.closing_time_s`, `grip_deg` | the closure step per tick in `cmrl/env.py` (today 0.25: open to closed in 0.4 s) |
| `fingers.move_before_arm` | a rule in the environment's step, or a reward term for lifting only after the grasp |
| HOME start and the wait before the model runs | the reset pose of the arm |
| `observed` tracking (Joint4 sag, odometry against gyro) | domain randomisation ranges in `configs/dr.yaml` |

Tests: `tests/test_robot_profile.py`.
