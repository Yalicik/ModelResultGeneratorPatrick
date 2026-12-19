# Real-world setup: ho_dense_seed176490698

Build this simulated scene in the room, put the robot at its start, then run the exported policy and log the run with `robot_trace.TraceLogger` (see the end of this file).

Drawn by the project's scene generator (family `ho_dense`, seed 176490698).

## Two ways to place it

* **Robot frame (recommended, `setup_sheet.md` / `setup_sheet.png`)**: tape distances from the robot's start (origin = Kobuki centre, +x = where the ZED 2 looks, +y = left). In simulation the error that matters is the bottle relative to the robot.
* **Floor frame (below)**: the coordinates of the scene file, any fixed origin on the floor; positions are also given relative to the table centre (x along the table's long axis).

## Table

* round top, diameter 0.81 m, top surface **0.517 m** above the floor.
* Centre at x = -0.822, y = +0.511 m (floor frame), long axis at +99.3°.
* The simulated table is a 3 cm top on four thin legs; real legs that stand further out than the top can be hit by the base (the models never saw them).

## Bottle

* 0.5 L bottle, upright, centre at x = -0.649, y = +0.813 m (floor); relative to the table centre: (+0.270, -0.220) m.

## Robot start

* Kobuki centre at x = -3.062, y = +0.088 m (floor); the ZED 2 looks toward **-9.4°** (counter-clockwise from +x). Relative to the table centre: (-0.056, +2.279) m.
* Arm in the side stow pose of `policy.json` `start_pose` (shoulder yaw −1.9 rad, elbow pitch 1.53 rad), gripper open, robot stopped, the bottle in the camera's view.

## Obstacles

Sizes in metres; position = the obstacle's centre on the floor (footprint centre for boxes, axis for round kinds); yaw = its local +x axis. Anything with roughly the same footprint and height works; objects taller than 0.53 m count as tall (above the stowed arm).

| # | kind | size | x, y (floor) | relative to the table centre | yaw | what it is |
|---|---|---|---|---|---|---|
| K1 | chair | w 0.39, seat 0.44, back 0.79 | -2.189, -0.580 | -0.857, +1.525 | -55.3° | square seat w x w at height seat, backrest to height back on the obstacle's -x side |
| K2 | chair | w 0.43, seat 0.42, back 0.76 | +1.411, -0.964 | -1.816, -1.965 | +111.4° | square seat w x w at height seat, backrest to height back on the obstacle's -x side |
| K3 | box | w 0.38, d 0.22, h 0.72 | +2.366, +4.339 | +3.263, -3.764 | -48.2° | w x d footprint, h high |
| K4 | bin | r 0.14, h 0.90 | -1.947, +1.021 | +0.684, +1.028 | -160.2° | cylinder radius r, height h |
| K5 | chair | w 0.43, seat 0.43, back 0.77 | -3.483, +0.996 | +0.908, +2.548 | -11.4° | square seat w x w at height seat, backrest to height back on the obstacle's -x side |
| K6 | pole | r 0.05, h 1.22, base_r 0.18 | +3.214, +0.775 | -0.390, -4.026 | -141.3° | floor lamp: pole radius r, height h, base disc radius base_r |
| K7 | box | w 0.59, d 0.56, h 0.56 | -0.570, +2.545 | +1.967, -0.577 | -57.8° | w x d footprint, h high |

## Walls

None (open floor). Keep 1 m around the scene clear.

## Simulated runs of this scene

| model | driven by | camera | seed | outcome | end (s) | reached near (s) | trace |
|---|---|---|---|---|---|---|---|
| expert | simulator-side policy | nominal | 0 | SUCCESS | 28.4 | 25.1 | `expert_seed0_robot.csv` |
| gen_gmap_gated_s1 | robot runtime `exports/gen_gmap_gated_s1` | nominal | 0 | SUCCESS | 30.4 | 27.9 | `gen_gmap_gated_s1_seed0_robot.csv` |

## On the robot

1. **Bench check** (robot computer, before driving): the installed runtime must reproduce a trace whose source is the robot runtime:
   `python robot_trace.py bench <this folder>/<model>_..._robot.json --export exports/<model>`
   (the `_frames.npz` next to the trace holds the camera inputs; teacher traces carry their scene plan).
2. **Dry run** with the wheels off the ground: `python robot_trace.py replay <trace>.csv` streams the simulated commands at 10 Hz.
3. **Real run**: log every tick with `TraceLogger(path, meta).log(meas, cmd, rt)`, then compare:
   `python robot_trace.py compare <trace>.csv real_run.csv --plot compare.png`

The camera runtime waits (zero command) until it has detected the bottle once: start with the bottle in view. The teacher runtime takes no camera: it reads the measured scene from `scene_plan.json`, so the real scene must match this file to the centimetre.
