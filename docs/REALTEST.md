# Hand-placed test scenes for the real robot (no perception)

This is a way to test the teacher (`exports/gen_teacher_s1`) on Patrick with scenes you design yourself. Each scene
goes through four steps:

1. **Place.** Lay out the robot, table, bottle and obstacles in a top-view editor. It checks the scene live against
   what the teacher was trained on.
2. **Generate.** Simulate the scene through the same policy code and safety layer that
   `~/Desktop/PatrickMovementControllers` runs on the robot. This gives the expected run, the command files for
   `deploy.py`, a video, and how much set-up error the scene tolerates.
3. **Set up.** Print the set-up sheet: tape distances in the robot's own frame, plus cross-check distances.
4. **Run and compare.** Run `deploy.py` on the robot, then compare its log with the simulated run: the direction it
   heads off in, the zone order, the pose at the dock, the path, the final pose, and speed following.

All commands run on the PC from `ChangingModesRL/` through `scripts/py.sh`, the simulator's Python:

```bash
scripts/py.sh -m realtest edit scenes/real/my_scene.yaml
```

```bash
scripts/py.sh -m realtest generate scenes/real/my_scene.yaml
```

```bash
scripts/py.sh -m realtest compare runs/real/my_scene
```

```bash
scripts/py.sh -m realtest suite
```

| Where | What |
|---|---|
| `scenes/real/*.yaml` | your scenes: the same format as `configs/real_scene_example.yaml`, which also works with `deploy/teacher_replica.py` and `deploy/pmc/pmc_replica.py` |
| `runs/real/<scene>/` | one bundle per scene: simulated results, set-up sheet, robot logs, comparisons |
| `runs/real/SUITE.md` | every scene with its simulated and real results |
| `realtest/` | the code (`editor`, `generate`, `sheet`, `compare`, `suite`; `lite` = the scene check on the CPU) |
| `tests/test_realtest.py` | tests: scene files, frames, the check against the GPU replica, the editor, the comparison |

## 1. Place: the editor

```bash
scripts/py.sh -m realtest edit scenes/real/my_scene.yaml
```

A new file name starts from a template: robot at the origin, table straight ahead, near edge 1.2 m away.

- **Mouse.** Drag an object to move it; positions snap to 1 cm. Dragging the table carries the bottle with it
  (untick *Bottle moves with table* to stop that). Drag the white handle in front of the robot to turn it (1° steps).
  The wheel over the selected object rotates it by 1° (5° with Shift). The wheel anywhere else zooms.
- **Keys** (click the canvas first). Arrows nudge 1 cm (10 cm with Shift). `[` `]` rotate by 1° (`{` `}` by 5°).
  Delete removes the selected obstacle. Ctrl+Z / Ctrl+Y undo and redo. Ctrl+S saves.
- **Right panel.** The exact values of the selection (Enter applies them), add or remove obstacles (at most 7),
  walls, and *Express in robot frame*.
- **Drawing.** The purple ghost robot is the dock: where the base has to be for the grasp. The ✕ is the pre-dock
  point. The green wedge is the heading range the teacher was trained with (camera within 34° of the bottle). The
  dashed green lines are the trained start distances (0.6–3.5 m from the table edge).
- **Scene check.** It is the same check the replica runs (`deploy/teacher_scene.check_scene`), run on the CPU after
  each edit:
  - **BLOCK** means the scene cannot run, for example a bottle off the table or no free route to the table.
  - **WARN** means the scene is outside the trained ranges: table size and height, bottle depth, start distance,
    heading, obstacle clearances. Since 2026-12-15 the check also warns about obstacle-to-table and
    obstacle-to-obstacle gaps, measured as in training.
- **Generate results** saves the scene and runs step 2 in the background (3–7 minutes). The canvas then shows the
  expected path, coloured by zone: blue far, orange gray, red near.

The CPU check computes the dock to within about 3 mm of the GPU replica. On the GPU, the table normal at a straight
edge comes out about 0.25° off because of float rounding. Training computed it the same way, so this does not affect
the robot.

**Place in the robot frame.** Keep the robot at (0, 0) with heading 0, or press *Express in robot frame*. Then every
number in the file is a direct tape measurement from the robot's start. In simulation, the error that mattered was the
bottle's position relative to the robot (`docs/REAL_TEACHER_TEST.md`).

## 2. Generate: the bundle

```bash
scripts/py.sh -m realtest generate scenes/real/a.yaml scenes/real/b.yaml
```

A folder works as well: `scenes/real/` generates every scene in it. Per scene this takes about 2.5 minutes with the
real arm and about 6 minutes with the virtual arm, where every world runs until the time-out. These times are from
earlier replica runs on this PC. The policy runs on the CPU for every world, so generate one scene at a time: two
replicas at once took about 16 minutes each. `--summary-only` redraws a bundle's plots, sheet and instructions from
its simulated results without simulating again.

- `--arm auto`, the default, picks `real` once `deploy/pmc/joint_map.yaml` says `verified: true`. Until then it picks
  `virtual`: the real arm holds still, the teacher sees a simulated arm, and only the base moves.
- `--fingers auto` treats the fingers as absent while the controller does not require servos 4 and 5
  (`REQUIRED_SERVO_IDS`), which is today's state.
- `--start-home` starts the arm at the controller's HOME (`deploy.py --home-first`, added to `RUN_ON_ROBOT.md`); the
  simulated run then includes the policy's move from HOME to the teacher's start pose. `--bottle-fixed` simulates a
  bottle fixed in place (200x heavier: it cannot tip or be lifted, so judge reach and touch, not success).
- The simulated worlds have set-up errors: bottle σ 0.7 cm and speed ±3 %. This is the robot-frame measurement case.
  Change them with `--sig-bottle`, `--sig-start`, `--sig-yaw` and `--gain-err`, and the world count with `--worlds`.

What `runs/real/<scene>/` contains:

| File | Content |
|---|---|
| `scene.yaml` | the scene as simulated. Later edits of the scene file do not change the bundle, and the suite marks it "edited since". |
| `bundle.json` | provenance (hashes of the scene, joint map, controller `config.py` and policy weights; arm and finger mode; errors) and the summary |
| `sim_<arm>/scene_plan.json` | `--model` of `deploy/pmc/teacher_policy.py` (closed loop) |
| `sim_<arm>/commands_pmc.csv` | the expected run, every 0.1 s: commands, expected odometry, zone. It is also the `--model` of `playback_policy.py`. |
| `sim_<arm>/replica.mp4`, `report.json` | the simulated run on the scene as placed; results over all worlds, per world with its set-up error |
| `expected.png`, `expected.json` | the expected path by zone, the time each zone starts, the dock pose, the direction the base heads off in, and the path length |
| `tolerance.png` | each simulated world's bottle error, coloured by outcome: how exactly this scene must be set up |
| `setup_sheet.md`, `setup_sheet.png` | step 3 |
| `RUN_ON_ROBOT.md` | the `deploy.py` commands for this bundle and the recommended `--duration` |
| `notes_template.yaml` | what to write down after a run |

A bundle that already holds robot logs is never overwritten. If the scene or the setup changed (joint map,
controller config, policy, arm mode), the old bundle is renamed `<scene>@<date>` and a new one is made. If nothing
changed, the bundle is reported "up to date" (`--force` regenerates it).

## 3. Set up: the sheet

`setup_sheet.png` is one printable page. `setup_sheet.md` adds the procedure:

1. Before the robot is in place, tape a cross at the robot origin **O** and a line along the camera direction.
2. Place each point by walking its distance *along* the line, then measuring *to the left* with a set square.
3. Check the bottle with the cross-check distances, for example table corner to bottle. That is a second,
   independent tape measurement. All should agree within 0.5 cm.
4. Put the robot on **O**, using rim marks at 0.176 m around the cross, and align the camera with the line.

## 4. Run and compare

`RUN_ON_ROBOT.md` has the exact commands. While the joint map is unverified they use `--base-only`. Run order:

1. `--dry-run`.
2. A closed-loop run with the base lifted or blocked.
3. A closed-loop run on the floor.

The policy writes its log next to the plan: `sim_<arm>/pmc_<time>.csv`, or `playback_<time>.csv` for playback. Dry
runs write one too, and the log does not say which kind it is: delete dry-run logs, or name the robot's log with
`compare --log`. After
each run, write `<log name>.notes.yaml` next to the log (from `notes_template.yaml`). It holds the outcome and, by
tape, the robot's final position and camera heading in the sheet's frame. Bring the folder back to the PC, then:

```bash
scripts/py.sh -m realtest compare runs/real/my_scene
```

It compares the newest log by default (`--all` for every log, `--log FILE` for one). It writes
`compare/<log>.md/.json/.png` and updates `runs.csv` and `SUITE.md`. It compares:

- **Departure direction.** The direction in which the base leaves a 25 cm circle around the start. This checks
  whether the robot heads the way the simulated run did.
- **Zones.** The far → gray → near order. Closed loop only: playback replays the simulated zones.
- **Near-zone pose.** The dock position and camera heading, robot against simulation.
- **Path.** The largest and the mean distance of the odometry path from the simulated path. Distance is measured
  without time, so pauses for the slow shoulder do not count.
- **Final pose.** Odometry against the simulation. With a tape-measured final pose it also gives the **odometry
  error**, the one quantity the robot cannot see itself.
- **Base command following.** Kobuki speed from odometry against the commanded v and w: a gain and a delay, next to
  the same fit on the simulated run. This is a rough check. For the simulator fit use `deploy/hw/hw_traces.py` and
  `cmrl/sysid.py` (`docs/HARDWARE_PROTOCOL.md` section 3).
- **Arm.** Real-arm mode only: commanded against measured Joint2–4 (largest lag, RMS lag, share of time lagging more
  than 0.05 rad).

The comparison warns when the log's arm mode differs from the bundle's. It also warns when the PC's joint map or
controller `config.py` changed since generation. The robot's own copies cannot be checked from the PC, so keep them in
step.

## Building a test set

1. Start with scenes the teacher handles reliably in simulation: inside the trained ranges, start 1.0–1.5 m from the
   table, no obstacles. Run each scene 2–3 times, closed loop and playback.
2. Then vary one thing per scene: the bottle position along the edge, the start angle, then one obstacle beside the
   route, then two.
3. Keep scenes that failed on the robot. Edit a copy under a new name, so the bundle with the logs stays as it was.
4. `runs/real/SUITE.md` is the overview. The per-run measures in `runs.csv` (dock error, path deviation, odometry
   error, speed gain and delay) are the data for adjusting the simulator: odometry scale, base gain and delay, servo
   speeds (`docs/HARDWARE_PROTOCOL.md` section 3).
