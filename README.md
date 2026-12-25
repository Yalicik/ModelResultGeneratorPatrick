# ChangingModesRL: distance-gated base + arm policies for Patrick

Patrick (Kobuki + 3-DOF arm + 2 fingers + ZED 2, final CAD) drives to a table, picks up a 0.5 L bottle and holds it.
The policy is the **sum of two models**, a base (Kobuki) model and an arm model, gated by the distance from the
bottle to the arm's reach: far → base only, gray zone → both, near → arm only. Trained with TD3 + HER +
demonstrations + Q-filtered BC (the EEFinalPRojectWork method) on GPU-parallel MuJoCo Playground / MuJoCo Warp, and
compared against six alternatives under one protocol. Method, related work and every design decision with its
evidence: [docs/DESIGN.md](docs/DESIGN.md).

> **Two folders.**
> * `ChangingRLWIthoutCamera` (`/home/yusuf-ali-gundogdu/ee451_ws/ChangingRLWIthoutCamera`) is the **finished
>   state-based study**. The bottle pose is given to the policy (privileged), and every result, export and table
>   below was produced there, as of 2026-12-12.
> * `ChangingModesRL` (`/home/yusuf-ali-gundogdu/ee451_ws/ChangingModesRL`) **continues with camera-based
>   training** (ZED 2). Its code and results may differ from what this README describes.

## Run the Scene Lab from a clone

The full development repository includes the robot model, trained checkpoints,
evaluation tables, videos, saved scene results, training scripts and real-robot
tools. Install Python 3.12 (recommended) or 3.13, then create the simulation environment and open the Scene Lab:

```bash
./setup.sh
./run_scene_lab.sh
```

On Windows, run `setup.bat` and then `run_scene_lab.bat` (Windows has not been validated). The application opens
at http://127.0.0.1:8766. Pass `--device cpu` to run without a GPU, or see
[the Scene Lab usage guide](deploy/PACKAGE_README.md) for more options.
[models.json](models.json) records the Scene Lab checkpoint hashes, including
the full teacher checkpoints used for development. The portable ZIP is generated
separately by `deploy/make_package.py`.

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

## Layout

```
configs/task.yaml          task, control and physics settings (single source of truth)
configs/robot_reference.yaml  TotalProject robot config (joint speeds etc.), read-only reference
robot/mjcf/                patrick_final.xml + meshes (from `revised with zed2 stand.step`, via TotalProject)
cmrl/scene.py              scene MJCF: table, bottle, robot, contact sensors
cmrl/kin.py                arm reach table from MuJoCo FK; reach distance (gate input) and 2-DOF IK
cmrl/env.py                batched pick-and-hold environment on Playground's Simulator (MuJoCo Warp + torch)
cmrl/expert.py             reactive privileged expert (demonstrations, baseline 0)
cmrl/policy.py             gates and actor variants (the method and baselines)
cmrl/buffer.py             GPU replay buffer: per-world episode columns, HER future relabelling, n-step returns
cmrl/train.py              TD3 + HER + demos + Q-filtered BC trainer, validation, checkpoints
cmrl/evaluate.py           held-out test evaluation, Wilson CIs, paired McNemar tests, robustness sweeps (--sweep)
cmrl/metrics.py            smoothness, payload, tracking, safety and policy-sensitivity metrics
cmrl/render.py             offscreen replay to mp4 (tracking view + ZED 2 inset)
cmrl/motion_quality.py     motion-quality metric (smoothness, grasp accuracy, coordination) and its table
cmrl/inspect.py            test one trained model: outcome, motion quality, zone timeline, videos
deploy/export_policy.py    run -> exports/<run>/ (actor.onnx, actor.pt, policy.json) + closed-loop verification
deploy/cmrl_runtime.py     robot-side numpy runtime: measurements in, absolute motor angles + Kobuki (v, w) out
deploy/patrick_adapter.py  sim <-> Patrick conventions (per-finger map, load units, wheel limit), audit, robot run loop
deploy/verify_patrick_path.py  closed loop through patrick_robot's shield + 50 Hz interpolation, MuJoCo as the robot
deploy/cmrl_supervisor.py  the explicit safety layer wired into an exported runtime (robot side)
deploy/hw/hw_traces.py     Phase B recordings: base / arm / grasp profiles (patrick_robot run logs)
deploy/hw/zed_record.py    ZED 2 source for the runtime; depth / mask / timing recordings
cmrl/supervisor.py         safety layer: swept-volume monitor + grasp guard (re-acquire rule optional, off) (sim + robot)
cmrl/supervised_eval.py    policy vs policy + depth stop vs policy + supervisor on the same layouts
cmrl/est_expert.py         conventional controller (the expert) on the student's own estimates
cmrl/residual.py           conventional controller + learned bounded corrections (DAgger from the teacher)
cmrl/phase_c_compare.py    controllers compared with stage measures (dock error, contact, retries, hold, clearance)
cmrl/sysid.py              delay / lag / rate-limit fits to run logs and to the simulator's response; comparison
cmrl/grasp_dr_check.py     effect of the bottle-friction randomisation mode on the expert's grasps
docs/HARDWARE_PROTOCOL.md  Phase B: calibration, timing, dynamics, grasp and perception measurements on Patrick
realtest/                  hand-placed real-robot test scenes: editor, results bundles, set-up sheets, robot-log
                           comparison (docs/REALTEST.md; scenes in scenes/real/, bundles in runs/real/<scene>/)
scripts/py.sh              Playground Python launcher;  scripts/run_matrix.sh  archs x seeds runner
tests/test_metrics.py      smoothness metrics on synthetic signals
tests/test_core.py         gates, zone masking of exploration, n-step HER returns, runtime == training math
tests/test_motion_quality.py  motion-quality measures on a hand-built trajectory
tests/test_hw.py           adapter, mock-robot run loop, supervisor rules, randomisation flags, HER stable relabelling
```

## Commands (from this folder)

```bash
scripts/py.sh -m pytest -q tests/test_core.py
```

```bash
scripts/py.sh -m cmrl.expert 512
```

```bash
scripts/py.sh -m cmrl.train --name two_gated_s1 --arch two_gated --seed 1
```

```bash
scripts/run_matrix.sh main "two_gated mono two two_hard two_hardgray mono_gated two_learned" "1 2 3"
```

```bash
scripts/py.sh -m cmrl.evaluate main_two_gated_s1 main_mono_s1 --episodes 512
```

```bash
scripts/py.sh -m cmrl.evaluate --compare main_two_gated_s1 main_mono_s1
```

```bash
scripts/py.sh deploy/export_policy.py runs/main_two_gated_s1
```

```bash
scripts/py.sh -m cmrl.evaluate main_two_gated_s1 --episodes 256 --sweep all
```

## Testing a model

Test one trained model (any folder in `runs/`, or `--expert`) on the 512 held-out test layouts:

```bash
scripts/py.sh -m cmrl.inspect main_two_gated_s1
```

It prints:
* the outcome: success, collisions, bottle fell / tipped, timeouts;
* the motion-quality composite, its three category scores and every raw measure with its 0–100 sub-score;
* the zone / gate summary and a timeline of the first episodes, e.g.
  `far 0.0-7.4s | gray 7.4-10.7s | near 10.7-14.1s ; grasp 11.7s ; SUCCESS at 14.1s`.

It takes about 30 s and writes nothing to `runs/`. Options:

| option | effect |
|---|---|
| `--dr` | test under the domain randomisation of `configs/dr.yaml` |
| `--video K` | render the first K episodes as captioned mp4s to `docs/media/inspect/`; captions show zone, d, m_base, m_arm, held and the outcome |
| `--ckpt last` | use the final checkpoint instead of the best-validation one |
| `--episodes N` | test fewer layouts. 512 gives exactly the test split of the result files; a smaller N draws other layouts |

To **watch a model live** in a MuJoCo viewer window, run `cmrl.play` in your own terminal (it needs a display):

```bash
scripts/py.sh -m cmrl.play main_two_gated_s1 --episodes 5
```

It takes `RUN [--episodes N] [--dr]`, or `--expert`. Keys:

| key | action |
|---|---|
| Space | pause / resume |
| N / B | next / previous episode |
| R | restart the episode |
| + / - | faster / slower |
| F | camera follow on / off |

To **watch a model while it trains**, run `cmrl.watch_training` in a second terminal next to the training. Training simulates thousands of robots on the GPU and is not drawn. It writes `runs/RUN/last.pt` every 1000 iterations and `best.pt` whenever validation improves. The watcher copies the newest checkpoint and simulates a few test episodes with it. It plays them in the viewer and reloads when training saves a newer checkpoint:

```bash
scripts/py.sh -m cmrl.watch_training gen_gmap_gated_s1 --zed
```

What it does:
* It works for every run kind; generalisation runs are detected automatically and take `--family` and `--first` as in `cmrl.play --gen`.
* It waits if the run has not started yet.
* The overlay shows which checkpoint is playing, when it was saved, and the latest training and validation lines of `train.log`.
* Loading a checkpoint pauses playback while its episodes are simulated: 20–40 s on a free GPU, about 1 min per episode on the CPU.
* `--device auto` (the default, also for `cmrl.play`) simulates on the CPU while a training run is running. A training run takes about 7 GB of this 8 GB GPU, so a viewer on the GPU fails with "out of memory" or could take memory the training needs. `--device cpu` or `--device cuda` force a device (`cmrl/devsel.py`).

Keys:
* the `cmrl.play` keys;
* `U` loads a newer checkpoint now instead of after the current pass;
* `L` plays new test layouts with the same checkpoint.

Options:
* `--follow best` shows only the best-validation checkpoint; on a finished run, that is the evaluated model.
* `--no-viewer` prints the outcomes per checkpoint without a window.

A few episodes per checkpoint show behaviour, not a success rate: GPU simulation is not bit-reproducible, so even the same weights can succeed in one replay and time out in the next.

To **watch the generalisation model on new random scenes** drawn like the training scenes, run `cmrl.play_random`. Each scene has a random table, bottle spot, 0–5 obstacles, possible walls and a start from which the bottle is visible. Every call uses a new layout seed and prints it, so you can replay a scene with `--seed S`:

```bash
scripts/py.sh -m cmrl.play_random gen_gmap_gated_s1 --episodes 3 --zed
```

Options: `--seed S`, `--family ho_dense` (or another held-out family), `--cam dr`, `--ckpt last`, `--device cpu|cuda`. RUN defaults to `gen_gmap_gated_s1`. The keys are the same as in `cmrl.play`.

Example, comparing the method and the whole-body network side by side with two videos each:

```bash
scripts/py.sh -m cmrl.inspect main_two_gated_s1 --video 2
```

```bash
scripts/py.sh -m cmrl.inspect main_mono_s1 --video 2
```

### Scene Lab: build your own scene and run the models on it

A local web form for the generalisation-phase models. You place the robot, the table, the bottle and obstacles on a
top-down map (or let the project's scene generator draw a scene), press **Run simulation**, and get each model's
result.

```bash
scripts/py.sh -m cmrl.scene_lab
```

It opens http://127.0.0.1:8766. Options: `--port`, `--device cpu|cuda`, `--no-open`.

1. **Scene.** Drag the robot, table and bottle or type the numbers. **Add obstacle** offers the 11 kinds of
   `cmrl/gen.py` (up to 7); drag to move, round handle to turn, square handle to resize, Delete to remove. **Walls**
   adds a room. **Generate** draws a random scene from a family (training-like, or held-out ones such as `ho_dense`);
   **Load** takes one of the 512 test layouts and shows what each model did on it in the evaluation.
2. **Live check.** Red = cannot run (bottle off the table, obstacle on the robot). "Generator would reject" = no
   route, or the bottle is not visible from the start: the camera models wait for a first detection and would not
   move (*run anyway* overrides). Yellow = outside the trained ranges; it runs, but a failure says less.
3. **Models.** Default: `gen_gmap_gated_s1` (the two-model gated camera student, recommended) and the expert. Also
   seed 2, the other students, the teacher, the conventional controllers and the camera-forward students.
4. **Results**, one card per model: outcome and reason, times, distance, minimum clearance, the far → gray → near
   timeline, a video (top view, ZED depth, the model's own map) and the path on the map.
5. **Saved** in `scenes/lab/<name>/`: `scene.json`, per model a result `.json`, `.mp4` and robot trace
   (`_robot.csv` / `.json`, camera inputs in `_frames.npz`), plus `setup.md` / `setup_sheet.png` for building the
   scene in the real room.

Exported models (`exports/gen_gmap_gated_s1`, `exports/gen_teacher_s1`) are driven by their robot runtime in these
runs, so the trace is what Patrick's computer would compute. Check an installed runtime against a trace with:

```bash
scripts/py.sh deploy/robot_trace.py bench scenes/lab/demo_two_gated/gen_gmap_gated_s1_seed0_robot.json --export exports/gen_gmap_gated_s1
```

Without the browser, and in the live viewer:

```bash
scripts/py.sh -m cmrl.scene_lab run scenes/lab/demo_two_gated/scene.json gen_gmap_gated_s1 expert --video
```
```bash
scripts/py.sh -m cmrl.play gen_gmap_gated_s1 --gen --scene scenes/lab/demo_two_gated/scene.json
```

**Portable package.** `scripts/py.sh deploy/make_package.py` builds `dist/patrick_scene_lab_<date>.zip` (about
33 MB): the Scene Lab, all its models, the exports and the trace tools. On another computer: unzip, `./setup.sh`,
`./run_scene_lab.sh` ([deploy/PACKAGE_README.md](deploy/PACKAGE_README.md)). Teacher checkpoints in the zip are
inference-only; the builder checks that their actions are identical.

Code: `cmrl/scene_lab.py` + `cmrl/scene_lab.html` (form and server), `cmrl/sim2real.py` and `deploy/robot_trace.py`
(traces), `tests/test_scene_lab.py`.

### Motion-quality table

How each method scores against the privileged expert, which is 100. The score has three categories:
* **smoothness:** jerk, base reversals, arm command flips;
* **grasp accuracy:** grasp offset, extra closures, slip, hold tilt and height, near-to-grasp time;
* **coordination:** both parts moving in the gray zone, gray-zone restarts, hand-over deceleration, arm onset,
  arm-while-far, base-while-near.

The composite is 0.35 · smoothness + 0.35 · grasp + 0.30 · coordination. Success is shown separately. The table
uses 512 test layouts, mean ± std over 3 seeds, and the best checkpoint. "DR" means the same policies tested under
`configs/dr.yaml`.

| method | success | composite | smooth | grasp | coord. | DR success | DR composite | DR smooth | DR grasp | DR coord. |
|---|---|---|---|---|---|---|---|---|---|---|
| **two models, smooth gates (method)** | 0.982 | **85 ± 3** | 74 ± 3 | 95 ± 2 | 86 ± 6 | **0.975** | 74 ± 2 | 46 ± 1 | 93 ± 2 | **86 ± 4** |
| two models, learned gates | 0.967 | 84 ± 1 | 74 ± 1 | 92 ± 0 | 86 ± 2 | 0.870 | 70 ± 1 | 44 ± 3 | 86 ± 4 | 83 ± 2 |
| two models, step gates + gray zone | 0.975 | 82 ± 2 | 72 ± 2 | 91 ± 5 | 82 ± 3 | 0.924 | 71 ± 3 | 46 ± 9 | 89 ± 4 | 78 ± 3 |
| two models, hard switch | 0.973 | 84 ± 0 | **78 ± 1** | 93 ± 2 | 79 ± 2 | 0.887 | **76 ± 3** | **67 ± 2** | 93 ± 2 | 66 ± 6 |
| two models, no gates | 0.977 | 84 ± 1 | 74 ± 2 | **97 ± 0** | 80 ± 2 | 0.847 | 64 ± 2 | 39 ± 4 | 94 ± 1 | 60 ± 4 |
| one network, smooth gates | 0.923 | 84 ± 2 | 73 ± 2 | 90 ± 6 | **88 ± 8** | 0.796 | 73 ± 2 | 52 ± 4 | 82 ± 0 | 86 ± 3 |
| one network (whole-body) | 0.976 | 80 ± 2 | 70 ± 3 | 95 ± 2 | 75 ± 3 | 0.732 | 63 ± 2 | 39 ± 5 | 94 ± 4 | 54 ± 1 |
| PPO, two models + smooth gates | 0.954 | 69 ± 4 | 60 ± 9 | 76 ± 3 | 70 ± 2 | 0.874 | 67 ± 4 | 56 ± 11 | 75 ± 5 | 69 ± 2 |
| PPO, one network | 0.952 | 55 ± 1 | 30 ± 4 | 85 ± 6 | 50 ± 1 | 0.934 | 56 ± 1 | 33 ± 4 | 85 ± 8 | 50 ± 1 |
| method trained with DR (1 seed) | 0.977 | 87 | 75 | 96 | 91 | 0.922 | 76 | 46 | 95 | 88 |
| privileged expert | 1.000 | 100 | 100 | 100 | 100 | 0.725 | 83 | 52 | 99 | 99 |

How to read it:
* The method has the top composite. The other gated TD3 variants are within the seed spread, and the whole-body
  network and PPO are clearly lower.
* The method is **not the smoothest**. The hard switch is smoother, and the method's arm commands flip sign about
  4× as often as the expert's.
* Grasp accuracy is near the expert for every TD3 policy.
* Coordination is where the policies without gates fall behind, most of all under DR.

Details and caveats: Results 1b in [docs/DESIGN.md](docs/DESIGN.md).

Rebuild the motion-quality table for all methods (about 30 s per run and condition):

```bash
scripts/py.sh -m cmrl.motion_quality --expert $(ls -d runs/main_*_s? runs/ppo_*_s? runs/deploy_* | xargs -n1 basename)
```

```bash
scripts/py.sh -m cmrl.motion_quality --expert --dr $(ls -d runs/main_*_s? runs/ppo_*_s? runs/deploy_* | xargs -n1 basename)
```

```bash
scripts/py.sh -m cmrl.motion_quality --table
```

The per-run files are `runs/<RUN>/mq_<tag>.json`. The table goes to `docs/results/motion_quality.md` and `.json`.
Definitions and the reasoning behind the references are in `cmrl/motion_quality.py`, `configs/motion_quality.yaml` and
the Results section of [docs/DESIGN.md](docs/DESIGN.md).

## Deployment

`deploy/export_policy.py` writes `exports/<run>/` with the actor (normalisation and gates inside), `policy.json` and
`cmrl_runtime.py`. On the robot, `GatedPolicyRuntime.step(meas)` takes joint encoders, finger angles and contacts,
Kobuki odometry, and the bottle / table pose (ROS), and returns the Kobuki command and **absolute target angles for
every motor** (shoulder_yaw, elbow_pitch, wrist_roll, finger_right, finger_left, rad) at 10 Hz, plus the active
zone. The export verifies in closed loop that the runtime reproduces the training environment's observations,
actions and motor targets.

### Deploying the exported policy on Patrick

**Use `exports/main_two_gated_s1/`** (exported 2026-12-12): the method, seed 1, trained without domain randomisation.

* **Why this one:** on the same DR test episodes it succeeds in 506/512 vs 470/512 for the DR-trained export
  (McNemar 4/40, p = 2e-8). It also keeps 254/256 at a 100 ms command delay vs 215/256. Nominal: 496/512.
* **Verification** (`verify.json`): 16/16 successes with the training actor and 16/16 with the runtime in closed loop.
  Motor targets match to 1.7e-6 rad.
* **Behaviour:** the arm is never active while far and the base never active while near.
* **Kept as an alternative:** `exports/deploy_two_gated_dr_s1/` (the method trained 60 M steps with DR; 502/512 nominal,
  470/512 under DR). Same interface, so you can swap folders. See the Results section of
  [docs/DESIGN.md](docs/DESIGN.md).

1. Copy the folder to the robot computer. It needs Python 3 with numpy, plus onnxruntime (uses `actor.onnx`) or
   torch (falls back to `actor.pt`). It does not need MuJoCo, ROS or the training code.
2. In your ROS node, build `meas` every tick at **10 Hz** (`policy.json: rate_hz`). Use SI units and radians; world
   is any fixed frame, e.g. `map`. The fields are listed in the docstring at the top of `cmrl_runtime.py`:
   * joint encoders and their velocities, finger angles, finger contacts (0/1)
   * Kobuki odometry: speed and pose
   * table pose
   * bottle position and axis
3. Run the policy:

   ```python
   import sys; sys.path.insert(0, "exports/main_two_gated_s1")
   from cmrl_runtime import GatedPolicyRuntime
   rt = GatedPolicyRuntime("exports/main_two_gated_s1")
   rt.reset(meas)            # once: robot stopped, arm at its start pose; fixes the lift goal (bottle + 6.5 cm)
   while running:            # 10 Hz
       cmd = rt.step(meas)
       kobuki.send(cmd["base_v"], cmd["base_w"])                     # m/s, rad/s, already acceleration-limited
       arm.send(cmd["shoulder_yaw"], cmd["elbow_pitch"], cmd["wrist_roll"],
                cmd["finger_right"], cmd["finger_left"])               # absolute target angles, rad
       log(cmd["zone"], cmd["gate_base"], cmd["gate_arm"], cmd["reach_distance"])
   ```

4. Before running on the robot, test on the stand. Log `zone`, `gate_base` and `gate_arm`, and check that:
   * the arm stays still while `zone == "far"`;
   * the base stops once `zone == "near"`.

**Transfer risks** (simulation sweeps, `docs/results/robustness.md`):
* **Command latency is the main one.** With a command delay of one tick (100 ms) the recommended policy
  `main_two_gated_s1` succeeds in 254/256 episodes; at two ticks, 127/256 (the DR-trained export: 215 and 0/256). Keep the measurement → command path
  well under one control period.
* **Bottle-pose bias above ~5 mm** and **observation noise** also reduce success. Calibrate the bottle-pose estimate
  before the first trial.

## Camera phase v1: ZED 2 + motor sensors only (2026-12-12)

The same task, but the policy sees only what Patrick can measure: the ZED 2 (depth registered to the left image and
a bottle detector mask) and the motor / base sensors (encoders, Dynamixel Present Position / Load, Kobuki odometry).
The robot starts where the bottle is in the camera's view. Design, evidence and results: "Camera phase v1" in
[docs/DESIGN.md](docs/DESIGN.md).

**Main model (user's choice): `cam_vis_gated_s1`**, the gated two-model policy with a visual encoder, distilled
(DAgger, 10 M steps) from `main_two_gated_s1`. Test split (512 visible-start layouts, nominal camera): 489/512
success, 10 collisions, arm never active in the far zone, MQ 88.4. Teacher with privileged state: 500/512; the state
network on camera estimates (modular): 495/512; one visual network without gates: 478/512, 27 collisions, arm active
in 16 % of the far-zone steps.

**Open issue (v1):** the teacher and the students drive forward with the camera facing away, then reverse into the
table (the ZED looks backward over the arm). The user asked for a new teacher / student that keeps the camera on
the bottle while moving; see DESIGN.md. Addressed in the camera-forward phase below.

```
configs/camera.yaml        ZED 2 model, measurement noise (nominal / DR), robot sensors, perception parameters
cmrl/zed.py                simulated ZED 2 on MuJoCo Warp's batched ray tracer (depth, segmentation -> detector mask)
cmrl/sensors.py            encoder quantisation, Dynamixel Present Load, Kobuki odometry
cmrl/perception.py         bottle / table estimation from depth, grasp detector, odometry tracker (also runs on the robot)
cmrl/camenv.py             camera environment: visible start poses, estimated observation, policy image
cmrl/student.py            camera students distilled from the state policy (DAgger)
cmrl/cam_evaluate.py       test protocol, robustness sweeps (--sweep), comparison (--compare)
cmrl/cam_report.py         docs/results/camera/ tables and figures
cmrl/cam_video.py          captioned videos with the ZED view
deploy/export_cam_policy.py, deploy/cmrl_cam_runtime.py   robot export + runtime (ZED SDK depth in, motor commands out)
tests/test_cam.py          estimator on synthetic depth images
scripts/run_cam_students.sh, scripts/cam_eval_all.sh       training queue, all evaluations
```

Watch the main model live (your terminal, needs a display); `--zed` shows the measured depth with the detector mask
(red), the bottle estimate (green cross) and the true bottle (white ring) in the bottom-right corner:

```bash
scripts/py.sh -m cmrl.play cam_vis_gated_s1 --episodes 5 --zed
```

Captioned videos of test layouts (ZED colour view, depth + mask, estimate vs truth, zone / gates / grasp detector):

```bash
scripts/py.sh -m cmrl.cam_video cam_vis_gated_s1 --episodes 3
```

Test it on the 512 test layouts (outcome, zone discipline with d_hat and true d, estimation errors, motion quality):

```bash
scripts/py.sh -m cmrl.cam_evaluate cam_vis_gated_s1
```

Train a student, and export with closed-loop verification:

```bash
scripts/py.sh -m cmrl.student --name cam_vis_gated_s1 --arch vis_gated --seed 1
```

```bash
scripts/py.sh deploy/export_cam_policy.py cam_vis_gated_s1
```

On the robot: copy `exports/cam_vis_gated_s1/` (needs numpy and torch), then per 10 Hz tick pass the ZED depth
(pyzed `MEASURE.DEPTH` in metres or ROS 2 `~/depth/depth_registered`), the left rectified intrinsics, a bottle mask
(e.g. YOLO-seg "bottle"), the joint encoders, finger Present Position / Load and the Kobuki odometry pose to
`CameraPolicyRuntime.step(meas)` (fields: docstring of `cmrl_cam_runtime.py`). It returns the same commands as
`cmrl_runtime.py`. Verified in closed loop: 16/16, actions within 2.4e-4 of the simulator. Before use: calibrate the
camera-to-base pose (the dock tolerance is millimetres), measure the finger Present Load when gripping the bottle
(grasp threshold), confirm the DC05 encoder resolution, and check the ZED depth on the actual bottle (clear PET is
hard for stereo).

## Camera-forward phase: camera-first driving and obstacle avoidance (2026-12-12/13)

The user's review of v1: the robot drove with the ZED 2 facing away and reversed into the table. In this phase the
robot drives **camera-first** (Kobuki `base_v < 0`: in the CAD the arm and the ZED sit at the Kobuki rear), keeps
the arm at its side while driving so the ZED sees ahead, and must avoid **obstacles** (boxes, poles, chairs, 0–4 per
episode) between its start and the table. Everything is switched on by `configs/camfwd.yaml`; without it the
phase-1 and v1 runs behave as before. Design, evidence and full results: "Camera-forward phase" in
[docs/DESIGN.md](docs/DESIGN.md); tables: `docs/results/camfwd/results.md`.

**Results** (512 test layouts; full tables in `docs/results/camfwd/results.md`):

| policy | 0 obstacles: success | 3 obstacles: success | 3 obstacles: obstacle / table collisions | camera-first distance | arm active in far |
|---|---|---|---|---|---|
| camera-first expert (privileged) | 1.000 | 1.000 | 0 / 0 | ≥ 99.9 % | 0 |
| new teacher `fwd_route_two_gated_s1` (privileged) | 1.000 | 0.945 | 0 / 0 | ≥ 99.9 % | 0 |
| **new camera student `fwd2_vis_gated_s1`** | 0.883 | 0.521 | 105 / 43 | ≥ 99.6 % | 0.002 |
| new camera student, one network `fwd2_vis_mono_s1` | 0.889 | 0.594 | 79 / 41 | ≥ 99.7 % | 0.258 |
| v1 student `cam_vis_gated_s1` (old) | 0.818 | 0.123 | 295 / 121 | 4–16 % | 0.001 |

* The new policies drive camera-first (the v1 student drove 84–96 % of its path bumper-first).
* The privileged teacher avoids every obstacle (0 collisions, also under DR).
* **The camera students do not yet avoid obstacles reliably**: 15–21 % of the episodes with 3 obstacles end in an
  obstacle contact although the obstacle is visible in the depth image. Do not use the export near obstacles. The
  likely cause (the teacher steers by a planned route the one-frame student cannot see) and the options are in
  DESIGN.md, "Limitations and options".


```
configs/camfwd.yaml        drive limit, side stow, obstacle catalogue / placement, start area, teacher inputs, table gate
cmrl/camfwd.py             obstacles, placement, privileged obstacle / route features, dock geometry, layout cache
cmrl/expert_fwd.py         camera-first expert with a navigation function around the obstacles (NavField)
cmrl/camfwd_report.py      docs/results/camfwd/ tables and teacher curves
scripts/camfwd_chain.sh, scripts/camfwd_chain2.sh   students + test evaluations (first students; students with the table gate)
```

Watch the new camera student live (your terminal, needs a display). `--obstacles N` fixes the number of obstacles
(default: the training mix of 0–4); the overlay says when the base drives camera-first:

```bash
scripts/py.sh -m cmrl.play fwd2_vis_gated_s1 --episodes 5 --zed
```

```bash
scripts/py.sh -m cmrl.play fwd2_vis_gated_s1 --episodes 5 --zed --obstacles 3
```

The privileged teacher and the expert in the same scene:

```bash
scripts/py.sh -m cmrl.play fwd_route_two_gated_s1 --episodes 5 --zed --obstacles 3
```

```bash
scripts/py.sh -m cmrl.play expert_fwd --episodes 5 --zed --obstacles 3
```

Test on the 512 test layouts (`--obstacles 0` or `3`; `--cam dr --physics-dr` for DR), videos, and the table:

```bash
scripts/py.sh -m cmrl.cam_evaluate fwd2_vis_gated_s1 --obstacles 3
```

```bash
scripts/py.sh -m cmrl.cam_video fwd2_vis_gated_s1 --obstacles 3 --episodes 3 --out docs/media/camfwd
```

```bash
scripts/py.sh -m cmrl.camfwd_report
```

Train (teacher, then a student from it) and export with closed-loop verification:

```bash
scripts/py.sh -m cmrl.train --name fwd_route_two_gated_s1 --arch two_gated --seed 1 --set camfwd=configs/camfwd.yaml "camfwd_overrides={teacher_obs: {route: true}}" total_env_steps=15000000
```

```bash
scripts/py.sh -m cmrl.student --name fwd2_vis_gated_s1 --arch vis_gated --seed 1 --set teacher=fwd_route_two_gated_s1 "camfwd_overrides={perception: {table_gate: true, table_gate_margin: 0.15, table_link: 0.4}}"
```

```bash
scripts/py.sh deploy/export_cam_policy.py fwd2_vis_gated_s1 --verify-obstacles 3
```

**On the robot** (`exports/fwd2_vis_gated_s1/`, same runtime interface as v1): start with the arm in the side stow
pose of `policy.json` `start_pose` (shoulder yaw −1.9 rad, elbow pitch 1.53 rad, gripper open) and the ZED looking at
the bottle. The returned `base_v` is the Kobuki command; it is negative when driving camera-first, and the runtime
limits bumper-first motion to 0.05 m/s. If the real robot has the arm / ZED on the bumper side, set
`policy.json` `"kobuki_mount": {"flip": true}`: the runtime then negates `base_v` and adds 180° to the odometry
heading (verified in closed loop: `verify_flip.json`); no retraining. Bumper and cliff sensors are not used.

## Hardware plan: sim-to-real readiness (2026-12-13)

An external review of the hardware path led to three phases; details, evidence and results are in
`docs/DESIGN.md` ("Hardware readiness"). Phase B needs the robot: `docs/HARDWARE_PROTOCOL.md` lists every step.

Audit an export against Patrick's configuration (exits non-zero on a blocking mismatch):

```bash
scripts/py.sh deploy/patrick_adapter.py exports/fwd2_vis_gated_s1
```

Closed loop through Patrick's command path in simulation (writes `docs/results/hw/verify_patrick_*.json`):

```bash
scripts/py.sh deploy/verify_patrick_path.py exports/fwd2_vis_gated_s1 --episodes 64 --out docs/results/hw/verify_patrick_fwd2.json
```

Safety layer and controller comparison in simulation (test split, seed 2026):

```bash
scripts/py.sh -m cmrl.phase_c_compare --rows est_expert,gen_gmap_gated_s1,gen_gmap_gated_s1+stop,gen_gmap_gated_s1+sup,expert --families train,ho_dense,ho_far
```

Hardware-path tests (no robot needed):

```bash
scripts/py.sh -m pytest -q tests/test_hw.py
```

New simulator options, all off by default (existing runs and the generalisation queue are unchanged):
`configs/camera.yaml` `cam_latency_ticks` (k-tick camera delay, was always 1); `dr` keys `object_friction_mode: pair`,
`object_inertia_with_mass: true`, `object_com_z: [lo, hi]` (`cmrl/env.py`); `her_stable: true` (`cmrl/train.py`,
HER relabels only with stable-grasp goals); `info["arm_touch"]` (any robot-table contact tick).


## Generalisation phase: random tables, obstacles, rooms and starts (2026-12-13)

The user's goal for this phase: the robot must **head the right way around obstacles, reach the bottle and grasp it
in many different situations**; grasp accuracy is secondary. Tables (rectangle / round, 0.42–0.55 m high, any
position and yaw, bottle anywhere along the edge), 0–5 obstacles of 8 kinds, walls in 70 % of the episodes, starts
0.6–3.5 m from the table anywhere around it. Eight **held-out families** are never trained on: narrow desk, oval
table, table height 0.40 m and 0.57 m, unseen obstacle kinds, 7 obstacles with 0.65 m gaps, narrow room, start on the
far side of the table. Everything is switched on by `configs/gen.yaml`; without it the earlier phases behave as
before. Design, evidence and full results: "Generalisation phase" in [docs/DESIGN.md](docs/DESIGN.md); tables:
`docs/results/gen/results.md`.

The design is modular (map + planner + learned policy): both the privileged teacher and the camera student get a
route (carrot + cost-to-go) from the same GPU planner; the student plans on its own 2.5-D map built from ZED depth
and wheel odometry, the teacher on the obstacles the ZED has seen so far.

Test: 512 layouts per family, seed 2026, the same layouts for every policy (4608 paired episodes, nominal camera; full tables with McNemar tests in `docs/results/gen/results.md`):

| policy | reached the bottle (all 9 families) | held-out families [95 % CI] | obstacle contacts | heading error | success |
|---|---|---|---|---|---|
| expert, full map (privileged) | 100.0% (4606/4608) | 100.0% [99.8-100.0] | 0 | 11.5° | 99.9% |
| expert, seen obstacles only (privileged) | 99.7% (4593/4608) | 99.7% [99.5-99.8] | 9 | 14.6° | 99.6% |
| teacher (privileged state + route on the seen-obstacle map) | 99.5% (4586/4608) | 99.5% [99.2-99.7] | 8 | 12.9° | 89.0% |
| **main student, seed 1** (depth + map + route, two models + gates) | 96.6% (4452/4608) | 96.4% [95.7-96.9] | 20 | 18.8° | 90.5% |
| main student, seed 2 | 95.9% (4419/4608) | 95.8% [95.1-96.3] | 17 | 18.2° | 89.3% |
| main student s1 + bottle-acquisition pool (perception switch, no retraining) | 96.4% (4441/4608) | 96.0% [95.4-96.6] | 22 | 18.6° | 90.3% |
| ablation: map crop, no route | 85.1% (3920/4608) | 84.4% [83.3-85.5] | 42 | 31.2° | 79.4% |
| previous single-frame design, retrained on the new scenes | 64.3% (2962/4608) | 63.2% [61.7-64.6] | 230 | 39.3° | 59.6% |
| one network (map + route, no gates) | 96.4% (4443/4608) | 96.1% [95.5-96.7] | 18 | 18.5° | 87.4% |
| previous export fwd2_vis_gated_s1, zero-shot | 12.2% (563/4608) | 12.0% [11.0-13.0] | 189 | 59.7° | 3.8% |

In short: the main student reaches the bottle almost as often as the privileged teacher and expert, with a second seed giving the same result; removing the route costs 11.5 percentage points and doubles the wrong-way steps; the previous phase's single-frame design, retrained on these scenes, still drives into obstacles it has seen. One network without gates navigates as well but knocks the bottle over more often (success 87.4 % vs 90.5 %). Under camera randomisation the student first froze at the start (the far bottle gives too few valid depth pixels); pooling the bottle pixels of the last 10 frames until the first detection (`perception.bottle_accum_frames`, used by the export) raises reached-near from 80.2 % to 90.9 % there. Videos: `docs/media/gen/` (list in DESIGN.md).

```
configs/gen.yaml            every switch of this phase: tables, obstacle catalogue, rooms, starts, map / planner, families
cmrl/gen.py, cmrl/genenv.py layouts, families; GenEnv (per-world scene geometry, teacher map, route, sensing)
cmrl/genmap.py              2.5-D depth map + GPU value-iteration planner + carrot (shared with the robot runtime)
cmrl/gensense.py            student sensing: bottle, table height / edge, own map, route (shared with the robot runtime)
cmrl/student.py --gen       DAgger students
cmrl/gen_evaluate.py        test evaluation (9 families, paired layouts, navigation measures, contact diagnosis)
cmrl/gen_report.py          docs/results/gen/results.md / .json / learning_curves.png
cmrl/gen_video.py           captioned videos: top-down path + ZED depth + the policy's own map
deploy/export_gen_policy.py export + closed-loop verification; deploy/cmrl_gen_runtime.py robot runtime
scripts/gen_queue.sh        one-GPU-job-at-a-time queue (runs/gen_queue.txt; helpers gen_gpu_wait.sh, gen_eval_last_if_differs.sh)
```

Watch the main student live (your terminal, needs a display; while a training run holds the GPU the viewer
simulates on the CPU, about 1 min per episode, `--device cuda` forces the GPU). `--family` is `train` or a held-out family
(`ho_desk`, `ho_oval`, `ho_h040`, `ho_h057`, `ho_shapes`, `ho_dense`, `ho_narrow`, `ho_far`); `--first` picks the
first test layout (0–511). The viewer draws the driven path (blue camera-first, orange bumper-first, grey turning)
and the route carrot (green ball); `--zed` adds the ZED depth with the bottle mask and the student's own map:

```bash
scripts/py.sh -m cmrl.play gen_gmap_gated_s1 --gen --family train --episodes 5 --zed
```

```bash
scripts/py.sh -m cmrl.play gen_gmap_gated_s1 --gen --family ho_dense --episodes 5 --zed
```

The privileged teacher and the expert on the same layouts:

```bash
scripts/py.sh -m cmrl.play gen_teacher_s1 --gen --family ho_dense --episodes 5 --zed
```

```bash
scripts/py.sh -m cmrl.play expert --gen --family ho_dense --episodes 5 --zed
```

Test (512 layouts per family, seed 2026; `--cam dr` for camera DR; `gen_gmap_gated_s1+acc` = with the
bottle-acquisition pool of the deployed export, `--ckpt last` = final instead of best checkpoint), videos
(`--device cpu` renders on the CPU / integrated GPU while the GPU trains), and the tables:

```bash
scripts/py.sh -m cmrl.gen_evaluate gen_gmap_gated_s1 --families all
```

```bash
scripts/py.sh -m cmrl.gen_video gen_gmap_gated_s1 --family ho_dense --pick success --count 2
```

```bash
scripts/py.sh -m cmrl.gen_report
```

Train (teacher, then a student from it) and export with closed-loop verification:

```bash
scripts/py.sh -m cmrl.train --name gen_teacher_s1 --set gen=configs/gen.yaml total_env_steps=15000000 eval_every_iters=1000
```

```bash
scripts/py.sh -m cmrl.student --gen --name gen_gmap_gated_s1 --arch gmap_gated --seed 1 --set teacher=gen_teacher_s1 total_env_steps=12000000
```

```bash
scripts/py.sh deploy/export_gen_policy.py gen_gmap_gated_s1 --acc
```

`--acc` writes the bottle-acquisition pool (`perception.bottle_accum_frames` = 10) into `policy.json`; the export
in `exports/gen_gmap_gated_s1/` was made with it (`verify.json`, `verify_flip.json`: closed-loop check of the
exported runtime against the simulator, normal and flipped Kobuki mount).
