# Five test runs in new random environments (2026-12-15)

Policy: `gen_gmap_gated_s1`, the main camera student (ZED depth + its own obstacle map + route, two models with
distance gates), best-validation checkpoint, nominal camera, simulation on the GPU.

Scenes: drawn with the training scene sampler (`configs/gen.yaml`, family `train`) from a fresh layout seed,
**281575206**. They are not in the training bank and not in the fixed 512 test layouts. The first five scenes of the
seed were kept; none was re-drawn or filtered by its outcome.

| run | table | obstacles | room | start → bottle | outcome | near zone reached | first grasp | end | driven path | heading error |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | rectangle 0.55 × 1.14 m, 0.54 m high | stool, cabinet | walls, 5.9 × 7.2 m | 2.03 m | **success** | 36.8 s | 36.8 s | 39.1 s | 5.47 m | 11.4° |
| 2 | rectangle 0.67 × 0.58 m, 0.44 m high | bench, 2 poles | walls, 6.9 × 5.0 m | 3.01 m | **success** | 17.0 s | 17.0 s | 19.3 s | 2.47 m | 23.2° |
| 3 | rectangle 0.95 × 0.79 m, 0.46 m high | box, bin | walls, 4.6 × 7.8 m | 1.49 m | **success** | 13.5 s | 14.5 s | 16.8 s | 1.70 m | 20.1° |
| 4 | rectangle 0.58 × 0.99 m, 0.52 m high | none | walls, 4.8 × 6.9 m | 1.40 m | **success** | 20.6 s | 20.6 s | 22.9 s | 2.90 m | 8.9° |
| 5 | rectangle 0.78 × 0.51 m, 0.46 m high | none | walls, 6.2 × 7.1 m | 2.57 m | **success** | 22.0 s | 22.0 s | 24.3 s | 2.45 m | 19.2° |

All five: 5 / 5 success, 0 obstacle / wall / table contacts, 99.97 % of the driven distance camera-first, arm never
active in the far zone, base never active in the near zone (gate zones).

How to read this:

* Five runs show behaviour, not a success rate. The measured rate on this scene family is 505 / 512 reached the
  bottle and 485 / 512 success (`docs/results/gen/results.md`); over all nine families 96.6 % reached, 90.5 % success.
* By chance all five tables are rectangles and all five rooms have walls (the sampler draws 35 % round tables and
  30 % open floors), and two scenes have no obstacle.
* Run 1 is the long one: the bottle stands on the side of the table away from the start, so the robot drives 5.5 m
  around the table to reach it (start 2.0 m from the bottle in a straight line).
* "Success" = bottle grasped, lifted and held for 2 s. "Heading error" = mean angle between the driven direction and
  the full-knowledge planner's route while far from the bottle.

Files: `runN_success.mp4` (10 fps, real time), `runN_success.png` (last frame), `summary.json` (all numbers).
Video layout: left top view with the driven path (blue = camera-first) and the route carrot (green ball); right the
ZED depth with the bottle mask (red), the policy's own map, and the zone / gate / command captions.

Replay the same scenes live in the viewer (GPU simulation is not bit-reproducible, so a replay can differ slightly):

```bash
scripts/py.sh -m cmrl.play_random gen_gmap_gated_s1 --seed 281575206 --episodes 5 --zed
```

Note on run 1: it was the longest episode, so the recording ended at its last step; the 1.5 s of closing frames with
the outcome caption were appended from its final frame afterwards (the simulation was not re-run).
