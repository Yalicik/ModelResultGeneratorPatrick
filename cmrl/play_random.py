"""Watch the generalisation-phase model on NEW random scenes, drawn exactly like the training scenes.

    scripts/py.sh -m cmrl.play_random [RUN] [--episodes 3] [--seed S] [--family train] [--cam nominal|dr] [--zed]

Every call draws fresh layouts with the training scene sampler (configs/gen.yaml, family "train"): a random table
(rectangular or round, size, height 0.42-0.55 m, pose), the bottle at a random spot on it, 0-5 random obstacles
(box, cabinet, bin, pole, chair, stool, side table, bench), walls in 70 % of the rooms, and a random start 0.6-3.5 m
from the table with the bottle visible to the ZED. Layouts are kept only if a route to the table exists, as in training.
These are not the fixed 512 test layouts of `cmrl.play --gen` (seed 2026) nor the training bank: the seed is random
unless --seed is given, and it is printed so a scene can be replayed.

RUN defaults to gen_gmap_gated_s1, the finished student (depth camera + egocentric obstacle map, gated two-model
policy; best-validation checkpoint). Other choices: gen_teacher_s1 (privileged teacher), gen_gmap_gated_s1c (fine-tune,
uses its latest best.pt while it trains), expert, expert_full, or RUN+stop.

--family picks a held-out family instead (ho_desk, ho_oval, ho_h040, ho_h057, ho_shapes, ho_dense, ho_narrow, ho_far).
--cam dr runs the camera with the training-time camera noise / randomisation instead of the nominal camera.

The episodes are simulated first (GPU: seconds; CPU while a training run holds the GPU: about 1-2 min per episode),
then played back in the MuJoCo viewer with the driven path (blue camera-first, orange bumper-first, grey turning) and
the route carrot (green). Keys: Space pause, N/B next/previous episode, R restart, +/- speed, F camera follow.
"""
from __future__ import annotations

import sys

if __name__ == "__main__":              # choose the simulation device before torch / Warp start (cmrl.devsel)
    from .devsel import select_device
    _DEVICE = select_device(sys.argv)
else:
    _DEVICE = None

import argparse
import random

DEFAULT_RUN = "gen_gmap_gated_s1"
FAMILIES = ["train", "ho_desk", "ho_oval", "ho_h040", "ho_h057", "ho_shapes", "ho_dense", "ho_narrow", "ho_far"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", default=DEFAULT_RUN, help=f"run in runs/ (default {DEFAULT_RUN})")
    ap.add_argument("--episodes", type=int, default=3, help="number of random scenes (default 3)")
    ap.add_argument("--seed", type=int, default=None, help="layout seed (default: a new random one each call)")
    ap.add_argument("--family", default="train", choices=FAMILIES, help="scene family (default: train)")
    ap.add_argument("--cam", default="nominal", choices=["nominal", "dr"], help="camera model (default nominal)")
    ap.add_argument("--ckpt", default="best", help="checkpoint: best (default) or last")
    ap.add_argument("--zed", action="store_true", help="show the ZED depth + bottle mask and the obstacle map")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="simulation device: auto = CPU while a training run uses the GPU (cmrl.devsel)")
    a = ap.parse_args()
    if a.episodes < 1:
        ap.error("--episodes must be >= 1")

    # fields cmrl.play's generalisation rollout and viewer expect
    a.gen, a.expert, a.first, a.dr, a.cf, a.mocap = True, False, 0, False, None, None
    a.layout_seed = a.seed if a.seed is not None else random.randrange(10_000, 2**31 - 1)
    a.dev = "cpu" if _DEVICE == "cpu" else "cuda:0"
    a.n_render = 16 if a.dev == "cpu" else 128           # worlds used to search for visible, reachable starts
    if a.dev == "cpu":
        from .devsel import force_warp_on_cpu
        force_warp_on_cpu()

    from .play import rollout_gen, show
    print(f"model {a.run} ({a.ckpt}), family {a.family}, layout seed {a.layout_seed}, camera {a.cam}, "
          f"{'CPU (about 1-2 min per episode)' if a.dev == 'cpu' else 'GPU'}", flush=True)
    try:
        name, Q, G, INFO, end, outcome, dt, ZED = rollout_gen(a)
    except RuntimeError as e:
        if "out of memory" not in str(e):
            raise
        raise SystemExit("\nThe GPU ran out of memory (is a training run using it? check with nvidia-smi).\n"
                         "Run on the CPU instead:  add  --device cpu") from None
    print(f"replay these scenes with:  scripts/py.sh -m cmrl.play_random {a.run} --seed {a.layout_seed} "
          f"--episodes {a.episodes}" + (f" --family {a.family}" if a.family != "train" else ""), flush=True)
    show(a, False, name, Q, G, INFO, end, outcome, dt, ZED)


if __name__ == "__main__":
    main()
