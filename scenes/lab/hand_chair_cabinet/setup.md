# Real-world setup: hand_chair_cabinet

Build this simulated scene in the room, put the robot at its start, then run the exported policy and log the run with `robot_trace.TraceLogger` (see the end of this file).

## Two ways to place it

* **Robot frame (recommended, `setup_sheet.md` / `setup_sheet.png`)**: tape distances from the robot's start (origin = Kobuki centre, +x = where the ZED 2 looks, +y = left). In simulation the error that matters is the bottle relative to the robot.
* **Floor frame (below)**: the coordinates of the scene file, any fixed origin on the floor; positions are also given relative to the table centre (x along the table's long axis).

## Table

* rect top, 0.60 x 0.80 m, top surface **0.500 m** above the floor.
* Centre at x = +3.000, y = +0.000 m (floor frame), long axis at +0.0°.
* The simulated table is a 3 cm top on four thin legs; real legs that stand further out than the top can be hit by the base (the models never saw them).

## Bottle

* 0.5 L bottle, upright, centre at x = +2.780, y = +0.000 m (floor); relative to the table centre: (-0.220, +0.000) m.

## Robot start

* Kobuki centre at x = +0.900, y = +0.090 m (floor); the ZED 2 looks toward **+0.0°** (counter-clockwise from +x). Relative to the table centre: (-2.100, +0.090) m.
* Arm in the side stow pose of `policy.json` `start_pose` (shoulder yaw −1.9 rad, elbow pitch 1.53 rad), gripper open, robot stopped, the bottle in the camera's view.

## Obstacles

Sizes in metres; position = the obstacle's centre on the floor (footprint centre for boxes, axis for round kinds); yaw = its local +x axis. Anything with roughly the same footprint and height works; objects taller than 0.53 m count as tall (above the stowed arm).

| # | kind | size | x, y (floor) | relative to the table centre | yaw | what it is |
|---|---|---|---|---|---|---|
| K1 | chair | w 0.43, seat 0.44, back 0.85 | +1.400, +0.750 | -1.600, +0.750 | +30.0° | square seat w x w at height seat, backrest to height back on the obstacle's -x side |
| K2 | cabinet | w 0.51, d 0.30, h 1.40 | +1.590, -0.900 | -1.410, -0.900 | +0.0° | w x d footprint, h high (tall) |

## Walls

Four walls (1.2 m high in simulation) around x -0.55 .. +4.50, y -2.50 .. +2.35 m (floor frame; room 5.05 x 4.85 m). Use the room's walls or panels.

## Simulated runs of this scene

| model | driven by | camera | seed | outcome | end (s) | reached near (s) | trace |
|---|---|---|---|---|---|---|---|
| expert | simulator-side policy | nominal | 0 | SUCCESS | 14.8 | 11.4 | `expert_seed0_robot.csv` |
| gen_gmap_gated_s1 | robot runtime `exports/gen_gmap_gated_s1` | nominal | 0 | TIMEOUT | 60.0 | 12.1 | `gen_gmap_gated_s1_seed0_robot.csv` |
| gen_teacher_s1 | robot runtime `exports/gen_teacher_s1` | nominal | 0 | SUCCESS | 13.2 | 10.9 | `gen_teacher_s1_seed0_robot.csv` |

## On the robot

1. **Bench check** (robot computer, before driving): the installed runtime must reproduce a trace whose source is the robot runtime:
   `python robot_trace.py bench <this folder>/<model>_..._robot.json --export exports/<model>`
   (the `_frames.npz` next to the trace holds the camera inputs; teacher traces carry their scene plan).
2. **Dry run** with the wheels off the ground: `python robot_trace.py replay <trace>.csv` streams the simulated commands at 10 Hz.
3. **Real run**: log every tick with `TraceLogger(path, meta).log(meas, cmd, rt)`, then compare:
   `python robot_trace.py compare <trace>.csv real_run.csv --plot compare.png`

The camera runtime waits (zero command) until it has detected the bottle once: start with the bottle in view. The teacher runtime takes no camera: it reads the measured scene from `scene_plan.json`, so the real scene must match this file to the centimetre.
