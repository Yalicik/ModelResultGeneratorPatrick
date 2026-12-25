# Patrick Scene Lab (portable package)

Trained models of the Patrick robot (Kobuki base, 3-joint rear arm, 2 fingers, ZED 2 camera) and the simulator form
to try them: build a scene with a table, a bottle and obstacles, run the models on it, and watch what each one does.

The recommended model is **`gen_gmap_gated_s1`**: two networks (one drives the base, one moves the arm) blended by
smooth distance gates, working from the camera's depth image and its own map. `gen_gmap_gated_s2` is the same method
trained with another random seed.

## Start

```bash
./setup.sh
```
```bash
./run_scene_lab.sh
```

`setup.sh` creates `.venv` here and installs the pinned packages (several GB, mostly torch). The pinned packages require Python 3.12 or 3.13; the live viewer was tested on macOS with Python 3.13. The form opens at http://127.0.0.1:8766. Options: `--port 9000`, `--device cpu`.

**No NVIDIA GPU is needed.** With one, a scene takes a few seconds per model. Without one the simulation runs on the
CPU, which is much slower, and the first run also compiles the simulator once (a few minutes).

## Watch Patrick live in MuJoCo

Run `./setup.sh` once from the project root with Python 3.12 or 3.13 installed.
It installs the pinned dependencies in `.venv`. To check the viewer and simulation imports, run

```bash
./scripts/py.sh -c "import mujoco.viewer, mujoco_warp, warp, torch, numpy, yaml, imageio, matplotlib; from PIL import Image; from reaf.simulation.torch import Simulator; from cmrl import play_random"
```

On macOS, use MuJoCo’s `mjpython` launcher from the project root. This command starts the
`gen_gmap_gated_s1` policy on a new random scene using the CPU.

```bash
./scripts/py.sh .venv/bin/mjpython -m cmrl.play_random --live --device cpu --zed
```

On a Linux desktop, use `./scripts/py.sh -m cmrl.play_random --live --device cpu --zed`.

The window opens after model and scene initialization. It updates at each policy step.
Press **Space** to pause or resume. Close the window to stop or dismiss the final result.
The viewer targets 1× speed and can run slower on CPU. `--zed` displays depth, the bottle
mask and the obstacle map. Enlarge the window if the inset is hidden.

Live mode runs one episode. Append `--seed 2005554275` to reproduce the example layout,
or use the seed printed in your terminal. Omit `--live` for recorded playback with multiple episodes.

## Using the form

1. **Build the scene** on the top-down map.
   - Drag the robot, the table and the bottle, or type the numbers. The bottle must stand on the table.
   - **Add obstacle**: pick a kind (box, cabinet, bin, pole, chair, stool, side table, bench, and three kinds the
     models never saw: L sofa, tripod, partition). Drag it, turn it with the round handle, resize it with the square
     handle, delete it with the Delete key or the ✕ in its row. Up to 7 obstacles.
   - **Walls** adds a rectangular room.
   - **Generate** draws a random scene with the project's own scene generator (training-like, or one of the held-out
     families). **Load** takes one of the 512 test layouts and shows what each model did on it in the evaluation.
2. **Check.** Every change is checked live.
   - Red: the scene cannot run (bottle off the table, obstacle on the robot, ...).
   - "Generator would reject": no route to the bottle, or the camera cannot see the bottle from the start. The
     camera models wait for a first detection, so they would stand still. Tick *run anyway* to try it.
   - Yellow: the scene is outside what the models were trained on. It runs, but a failure says less about the model.
3. **Run simulation** with the ticked models. Each model gets a card: success or the reason it failed, times, driven
   distance, closest approach to an obstacle, the far → gray → near timeline, and a video (top view, ZED depth, the
   model's own map). Its path is drawn on the map.
4. **Saved** under `scenes/lab/<name>/`: `scene.json`, and per model a result `.json`, a video `.mp4`, a robot trace
   (`_robot.csv`, `_robot.json`, `_frames.npz`), plus `setup.md` and `setup_sheet.png` for building the same scene in
   the real room.

Without the browser:

```bash
scripts/py.sh -m cmrl.scene_lab run scenes/lab/demo_two_gated/scene.json gen_gmap_gated_s1 expert --video
```

Live 3-D viewer (needs a desktop):

```bash
scripts/py.sh -m cmrl.play gen_gmap_gated_s1 --gen --scene scenes/lab/demo_two_gated/scene.json
```

## A scene file

Metres and degrees, one floor frame. `camera_yaw_deg` is where the ZED 2 looks.

```json
{"name": "my_scene",
 "robot_start": {"x": -0.8, "y": 0.0, "camera_yaw_deg": 0.0},
 "table": {"shape": "rect", "size": [0.6, 0.8], "top_height": 0.5, "center": {"x": 2.0, "y": 0.0, "yaw_deg": 0}},
 "bottle": {"x": 1.78, "y": 0.0},
 "room": "none",
 "obstacles": [{"kind": "chair", "x": 0.03, "y": 0.55, "yaw_deg": 0, "w": 0.43, "seat": 0.44, "back": 0.85}]}
```

## Models

`models.json` lists every checkpoint with its checksum. In the form:

| Group | Models |
|---|---|
| Recommended | `gen_gmap_gated_s1` (two models + gates, camera) |
| Other camera students | seed 2, two retraining variants, one network without gates, two ablations |
| Privileged references | `expert`, `expert_full` (hand-written, see the true state), `gen_teacher_s1` |
| Conventional controllers | `est_expert`, `gen_res_s1` |
| Camera-forward phase | two older students, never trained on scenes with obstacles |

The teacher checkpoints are inference-only (the critics are removed; the builder checked that the actions are
identical). Training cannot resume from them.

## Sim-to-real

`exports/gen_gmap_gated_s1/` and `exports/gen_teacher_s1/` are the robot-side versions (plain Python, torch on the
CPU, no simulator). In the form their runs are marked "driven by the robot runtime": the simulation is driven by the
same code that runs on Patrick, so the trace is what the robot will compute.

```bash
scripts/py.sh deploy/robot_trace.py bench scenes/lab/<scene>/gen_gmap_gated_s1_seed0_robot.json --export exports/gen_gmap_gated_s1
```

checks that the installed runtime reproduces a simulated trace tick by tick. `robot_trace.py replay` streams a trace
at 10 Hz and `compare` plots a real run against the simulated one; `setup.md` in each scene folder has the steps.

## Limits

- The Linux dependency lock targets x86_64 with Python 3.12. The `.bat` files for Windows are an untested starting point.
- The simulator on a GPU is not bit-repeatable: the same scene can differ by about a second from run to run.
- Full project documentation: `docs/PROJECT_README.md` and `docs/DESIGN.md`.
