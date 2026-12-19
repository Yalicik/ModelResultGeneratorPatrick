# Distance-gated two-model policies for mobile pick-and-hold — design and decisions

## Research question

Can a mobile manipulator policy built as the **sum of two models, a base model and an arm model, whose outputs are
gated by the distance between the object and the arm's reachable workspace**, learn whole-body pick-and-hold better
(success, safety, sample efficiency, deployability) than:

* a single whole-body network (standard RL),
* the same two models without gates (factored policy),
* a hard switch (navigate, then manipulate: no gray zone),
* step gates with a gray zone but no smooth ramps,
* a single network with the same gates (separates "two models" from "gating"),
* gates whose boundaries are learned?

### Related work (searched 2026-12-10)

| Work | What it does | Difference |
|---|---|---|
| Haviland, Sünderhauf, Corke, RA-L 2022 ([arXiv 2109.04749](https://arxiv.org/abs/2109.04749)) | QP controller, base joint cost weighted by 1/‖e‖: base favoured when far | optimisation, no learning, no grasp |
| EHC-MM, ICRA 2025 ([arXiv 2409.08527](https://arxiv.org/abs/2409.08527)) | "Distant Mobility, Close Grasping": reachability-based smooth weight in a QP, hardware 95.6 % | optimisation, not RL |
| Phase-gated constrained RL, arXiv 2026 ([2610.15491](https://arxiv.org/abs/2610.15491)) | fixed logistic proximity gate scales the manipulator command of one PPO policy (space capture) | one model, no base-only zone, simulation only |
| Causal MoMa ([arXiv 2305.04866](https://arxiv.org/abs/2305.04866)) | whole-body RL with a causal action–reward factorisation | argues against hand-split actions: the main counter-hypothesis |
| MCP (Peng 2019), MELA (Yang 2020) | mixtures of experts with a *learned* gate | gates are not tied to distance or to base/arm zones |
| Kinematic feasibility RL, ReLMoGen, MoMa-Teleop | RL base + IK / planners for the arm | fixed base/arm split, no blending |

No prior work found that learns a base model and an arm model jointly, summed through distance-to-reach gates with a
base-only, a both-active and an arm-only regime, and deploys it on a wheeled mobile manipulator.

## Method

**Gate input** `d` = distance from the bottle to the arm's reachable set (cmrl/kin.py): the set of TCP positions at
grasp heights is a thin annular sector around the shoulder yaw axis (radius 0.452–0.455 m, ±115° about the rear;
tabulated from the MJCF by MuJoCo FK). `d = 0` while the bottle is held by both fingers (an object in the hand is
within reach; lifting moves it off the grasp-height ring, and without this rule the base restarted while holding
the bottle and tipped it, 61/64 in a test). `d` needs only the bottle position in the base frame and finger contact,
both available on the robot.

**Zones**: far `d ≥ d_far = 0.35 m` (base only), gray `d_near < d < d_far` (both), near `d ≤ d_near = 6 mm` (arm only).

**Policy**: `a = [m_base(d)·B(x) ; m_arm(d)·A(x)]`, B = base model (v, ω), A = arm model (3 joint increments + closure
increment); zero output holds an actuator, so a closed gate stops that part exactly.

* `m_base(d) = 1[d > d_near]·(b0 + (1−b0)·S((d−d_near)/w_base))`, `b0 = 0.25`, `w_base = 3 cm`
* `m_arm(d) = S((d_far − d)/w_arm)`, `w_arm = 10 cm`, `S(x) = 3x² − 2x³` clamped to [0, 1]

The floor `b0` is needed: with a pure smoothstep the base speed vanishes quadratically at the near boundary and the
near zone is approached but never entered (Zeno). Exploration noise is added before the gates, so even exploration
respects the zones (tested in tests/test_core.py). Both models see the full observation and are trained jointly
with one twin critic on the gated action.

## Learning algorithm (shared by every variant)

TD3 + HER + demonstrations + Q-filtered BC (Nair et al. 2018), the method of EEFinalPRojectWork/learning/bottle_rl
(best there: λ_Q = 0.1 with Q-filter, 10/10 kinematic, 9/10 Gazebo), scaled to GPU-parallel simulation:
1024 MuJoCo Warp worlds, batch 8192 + 1024 demo samples, 2 updates per environment step, n-step (3) returns that are
recomputed for HER-relabelled goals, potential-based shaping Φ = −|TCP − bottle| (goal independent, so HER stays
valid and the optimal policy is unchanged), failures (chassis–table contact, 5 arm–table contacts, bottle tipped or
on the floor) absorbing with value −1/(1−γ). Only `arch` changes between compared runs; demonstrations are generated
from a fixed seed, so every run gets the same demos.

## Simulator and model

* MuJoCo Playground 1.0.1 (reaf-sim torch backend), MuJoCo / MuJoCo Warp 4.0.1, torch 2.13, RTX 4070 Laptop.
  The task is written directly on Playground's `Simulator` (batched MuJoCo Warp data as torch tensors, CUDA graphs)
  rather than its config layer, because the gated actor, servo slew limits, differential drive and HER relabelling
  need direct control of the step.
* Robot: `robot/mjcf/patrick_final.xml`, built by TotalProject from `revised with zed2 stand.step` (byte-identical to
  TotalProject/robot/cad/final_zed2_stand.step; verify_report.json passed: FK 0.68 mm vs the CAD draft). Kobuki base,
  shoulder yaw (DC05 + encoder), elbow pitch (RX-64), wrist roll (AX-18A), two AX-18A fingers, ZED 2 on its stand
  (cameras `zed2_left`, `zed2_right`). Perception is out of scope (user decision): bottle and table poses are given.
* Task geometry = TotalProject (0.50 m table 0.6 × 0.6 m, 0.5 L bottle 0.52 kg), so numbers are comparable.

## Decisions with evidence

| Decision | Evidence |
|---|---|
| `impratio` 20 (robot default 5) | expert holding test, 128 episodes: bottle still held at 45 s 17/128 at 5 (soft-friction creep, slips out after 10–12 s), 124/128 at 20 |
| upright tolerance 30° | the arm lifts by elbow pitch, which tilts a pinched bottle by the same angle: ~19° for a 8 cm lift |
| physics step 4 ms for training | expert 502/512 at 4 ms vs 503/512 at 2 ms, 1.8× faster; final policies are re-evaluated at 2 ms |
| reactive expert | the first expert kept its route and phase timers from reset (not a function of the state); BC on it: 0/256, stuck in the gray zone. The reactive version (route replanned every tick, grasp sequence from observable quantities): 511/512 without noise, 510/512 at σ = 0.1, 441/512 at σ = 0.2 action noise |
| `closing` threshold 0.5 | with 0.01, σ = 0.1 noise on the closure channel triggered false closes: 18/512 → 510/512 after the fix |
| held ⇒ d = 0 | without it 61/64 bottles tipped after lifting (base restarted) |
| base-gate floor | Zeno argument above |
| BC pre-training 20 000 updates | with 3 000 the two-model actor was far from converged (18/256 vs 153/256 for mono); 20 000 for every method |
| frozen input normaliser after BC | pilot 3: with running statistics updated from rollouts, validation success changed while the actor was frozen (mono 171 → 1/256 in 0.5 M steps): the statistics shift remaps the pre-trained actor's inputs |
| actor frozen for 1 500 iterations, actor lr 1e-4 | pilots 2–3: the untrained critic's gradient destroyed the BC policy within ~200 actor updates (Q-filter pass rate ~10 %, so BC was mostly off) |
| γ = 0.99, 5-step returns, no uniform-random exploration actions, 3 000-iteration critic-only phase, BC anchor ‖π(s) − π_BC(s)‖² (λ = 1) on agent states | pilot 4 (γ = 0.98, n = 3, 5 % random actions): after the actor unfroze, two_gated 208 → 105/256 and mono 140 → 2/256; critic loss 8–35, Q-filter pass 4–10 %, 40–60 % of exploration episodes failed. With γ = 0.98 the value horizon (~50 steps) is far shorter than a pick (~180 steps). Pilot 5 (these settings): dip after unfreezing, then recovery and improvement over BC: two_gated 223 (BC) → 248/256 at 7.2 M steps, mono 219 → 216/256 |
| environment refreshes kinematics after each control step | TCP observation was one physics substep stale; found by the export verification |
| domain randomisation (opt-in, `dr`) | bottle mass ×[0.5, 1.2], bottle friction [0.6, 1.2], servo kp/kv ×[0.8, 1.2], joint damping ×[0.7, 1.3], 1-tick command latency in 30 % of episodes, bottle-pose estimate noise 3 mm + bias ±5 mm. Expert under this DR: 361/512 when the DR was introduced; 371/512 on the final test evaluation (timeouts only; latency hurts its precise docking) |
| export verification | per-step: obs error ≤ 5e-4, action error ≤ 0.03 (CPU vs GPU float); closed loop driven by the runtime: same success as the training actor (7/8 vs 7/8), motor targets equal to 1e-6 rad |

## Results (finished 2026-12-12)

What was run (protocol: next section). `main_*`: TD3 + HER + demos, seven architectures × seeds 1–3, 40 M
environment steps each, identical configuration except `arch` (seed 1 of `two_gated` and `mono` are the pilot-5 runs,
same configuration, renamed). `ppo_*`: PPO with the same demos, BC initialisation and gates, `two_gated` and `mono` ×
3 seeds, 40 M steps. `deploy_two_gated_dr_s1`: the method trained 60 M steps under `configs/dr.yaml`. Every policy is
the best-validation checkpoint (validation seed 777), evaluated on the 512 held-out test layouts (seed 2026). All runs
exited normally. Numbers below come from `runs/*/test_s2026_*.json` and `runs/*/sweep_s2026_best.json`; the generated
tables are in `docs/results/` (TD3 matrix), `docs/results/ppo/` (PPO) and `docs/results/bc/` (BC checkpoints).
Environment code gained new, default-off perturbation options on 2026-12-11 while the matrix ran; every `config.yaml`
is identical apart from `arch` / `seed`, so the training runs are comparable.

The user's priority: **does the policy perform the intended motion** (drive with the base while far, use both in the
gray zone, only the arm when near, then hold), with success as a secondary "somewhat accurate" check.

### 1. Behaviour: does the robot move as intended?

Videos (test layouts 0–2, captions: zone, d, m_base, m_arm, held, outcome), `docs/media/final/`:

| policy | videos |
|---|---|
| method, two models + smooth gates (`main_two_gated_s1`) | [ep0](media/final/main_two_gated_s1_ep0.mp4) · [ep1](media/final/main_two_gated_s1_ep1.mp4) · [ep2](media/final/main_two_gated_s1_ep2.mp4) |
| one whole-body network (`main_mono_s1`) | [ep0](media/final/main_mono_s1_ep0.mp4) · [ep1](media/final/main_mono_s1_ep1.mp4) · [ep2](media/final/main_mono_s1_ep2.mp4) |
| two models, no gates (`main_two_s1`) | [ep0](media/final/main_two_s1_ep0.mp4) · [ep1](media/final/main_two_s1_ep1.mp4) · [ep2](media/final/main_two_s1_ep2.mp4) |
| deployable, method trained with DR (`deploy_two_gated_dr_s1`) | [ep0](media/final/deploy_two_gated_dr_s1_ep0.mp4) · [ep1](media/final/deploy_two_gated_dr_s1_ep1.mp4) · [ep2](media/final/deploy_two_gated_dr_s1_ep2.mp4) |

Zone discipline, measured on every test step (an actuator group is "active" when its normalised command exceeds
0.02). Mean ± std over 3 seeds; counts per 512 test episodes; "DR" = the same policies evaluated under
`configs/dr.yaml`.

| method | arm active while far | base active while near | both active (share of all steps) | zone changes / episode | collisions | bottle fell / tipped | DR: arm while far | DR: base while near | DR: collisions | DR: fell / tipped |
|---|---|---|---|---|---|---|---|---|---|---|
| **two models, smooth gates (method)** | 0.00 | 0.00 | 0.21 ± 0.02 | 2.01 | 6.0 ± 1.6 | 0.0 | 0.00 | 0.00 | 10.0 ± 2.8 | 0.3 ± 0.5 |
| two models, learned gates | 0.00 | 0.00 | 0.20 ± 0.02 | 2.02 | 14.7 ± 5.6 | 0.0 | 0.00 | 0.00 | 19.7 ± 4.5 | 19.7 ± 19.8 |
| two models, step gates + gray zone | 0.00 | 0.00 | 0.20 ± 0.02 | 2.01 | 7.7 ± 0.9 | 0.0 | 0.00 | 0.00 | 14.0 ± 5.7 | 24.7 ± 17.9 |
| two models, hard switch (no gray zone) | 0.00 | 0.00 | 0.00 | 2.12 | 5.7 ± 2.9 | 5.3 ± 5.4 | 0.00 | 0.00 | 6.7 ± 2.1 | 47.7 ± 10.6 |
| two models, no gates | 0.25 ± 0.04 | 0.12 ± 0.06 | 0.37 ± 0.04 | 2.53 | 10.7 ± 5.9 | 0.7 ± 0.9 | 0.30 ± 0.06 | 0.28 ± 0.12 | 24.7 ± 18.1 | 37.0 ± 35.8 |
| one network, smooth gates | 0.00 | 0.00 | 0.21 ± 0.03 | 2.03 | 8.3 ± 3.3 | 1.7 ± 2.4 | 0.00 | 0.00 | 7.3 ± 4.2 | 5.0 ± 0.0 |
| one network (whole-body) | 0.48 ± 0.02 | 0.22 ± 0.11 | 0.51 ± 0.02 | 2.56 | 9.7 ± 2.6 | 0.0 | 0.59 ± 0.04 | 0.44 ± 0.06 | 35.0 ± 4.3 | 78.3 ± 21.0 |
| PPO, two models + smooth gates | 0.00 | 0.00 | 0.18 ± 0.01 | 2.14 | 21.7 ± 3.4 | 0.3 ± 0.5 | 0.00 | 0.00 | 25.0 ± 2.9 | 16.0 ± 19.9 |
| PPO, one network | 0.98 ± 0.00 | 0.95 ± 0.01 | 0.99 ± 0.00 | 2.43 | 23.0 ± 5.1 | 0.0 | 0.98 ± 0.00 | 0.95 ± 0.01 | 28.7 ± 0.9 | 1.0 ± 0.8 |
| deployable (method + DR training, 1 seed) | 0.00 | 0.00 | 0.22 | 2.03 | 8 | 0 | 0.00 | 0.00 | 16 | 8 |
| privileged expert (reference) | 0.00 | 0.00 | 0.22 | 2.82 | 0 | 0 | 0.00 | 0.00 | 0 | 0 |

* **The method does the intended sequence.** The arm never moves while the bottle is far and the base never moves
  once it is within reach, in every test episode of every seed, nominal and under DR. It uses the gray zone the way
  the expert does: both parts active in 21 % of steps (expert 22 %). The typical episode has 2 zone changes
  (far → gray → near) and then the hold, as in the videos.
* **This discipline comes from the architecture, not from learning.** Any variant with gates (including the
  single network with gates, the hard switch and PPO) scores exactly 0.00 on the two violation columns, because the
  gates multiply the outputs and exploration noise is added before them. The real comparison is with the policies
  that have no gates:
* **Without gates, RL does not find the sequence by itself.** The whole-body network (TD3) moves the arm in 48 % of
  the far steps and the base in 22 % of the near steps. The two ungated models do it in 25 % / 12 %. PPO's single
  network drives everything all the time (98 % / 95 %). Under DR these shares rise further (TD3 mono 59 % / 44 %). On
  a real robot this means the arm swinging while driving and the base creeping during the grasp.
* **Safety.** The method has among the fewest collisions (6.0 per 512; hard switch 5.7, others 7.7–23) and no bottle
  knocked over nominally. The hard switch, which stops the base before the arm can start, knocks the bottle over
  in 5 of 512 episodes nominally and 48 under DR. The whole-body network knocks it over in 78 of 512 under DR. The PPO
  policies collide 2.4–3.6 × more often than the TD3 policies with the same architecture.

### 1b. Motion quality: smoothness, grasp accuracy, coordination

`cmrl/motion_quality.py` scores how well a policy moves, as a complement to the zone counts above. Unlike those
counts, it uses measured motion (base velocity, joint velocities, bottle and TCP positions), not commands. It has 18
per-episode measures in three categories:

* **smoothness:** action jerk (base, arm), arm joint jerk, base jerk, base direction reversals per second, arm
  command sign flips per second;
* **grasp accuracy:** TCP–bottle distance at the grasp, extra gripper closures before the grasp, slip of the bottle
  in the hand during the hold, tilt and height error during the hold, time from entering near to the grasp;
* **coordination of the two parts:** share of gray-zone steps with base and arm both moving, base restarts in the
  gray zone, peak base deceleration at the hand-over to near, peak arm acceleration at its onset, arm moving while
  far, base moving while near.

Each measure is mapped to 0–100. The privileged expert scores 100 (nominal, test split) and a stated "poor" value
scores 0, with clipping. Most poor values are 3 × the expert value. The others are physical tolerances, e.g. the
grasp error poor value is expert + 20 mm (about 60 % of the bottle radius) and the hold-tilt poor value is 30° (the
success limit). Every value and its reason is listed in `configs/motion_quality.yaml`. The score works as follows:

* a category is the mean of its measures;
* composite = 0.35 smoothness + 0.35 grasp accuracy + 0.30 coordination;
* success is not part of the score.

The tables cover all episodes, failures included. Mean ± std are over 3 seeds. Full tables, including every raw
measure: `docs/results/motion_quality.md`. To score one model: `scripts/py.sh -m cmrl.inspect RUN` (README,
"Testing a model").

| method | success | composite | smoothness | grasp | coordination | DR: success | DR: composite | DR: smoothness | DR: grasp | DR: coordination |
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
| method trained with DR (deploy, 1 seed) | 0.977 | 87 | 75 | 96 | 91 | 0.922 | 76 | 46 | 95 | 88 |
| privileged expert (reference) | 1.000 | 100 | 100 | 100 | 100 | 0.725 | 83 | 52 | 99 | 99 |

Findings:

* **Overall.** The method has the highest composite among the 3-seed policies (85 nominal). However, the gated TD3
  variants and the ungated two-model policy all score 82–85 with a seed std of 1–3. The composite does not separate
  them; no significance test was run on it. The clear gaps are:
  * whole-body TD3 network: 80 nominal, 63 under DR;
  * PPO: 69 and 55.

  Under DR the method keeps its coordination (86) and grasp scores (93) and loses smoothness. It ends at 74 with by
  far the highest success (0.975).
* **The method is not the smoothest policy.** The hard switch is smoother (78 vs 74 nominal; 67 vs 46 under DR).
  * All TD3 policies have lower action jerk than the expert (scored 100), but they flip the sign of their arm
    commands much more often. The method flips 0.96 times per second, the hard switch 0.59/s and the expert 0.22/s,
    so the method's arm-flip score is 0. The method also reverses the base direction 0.11 times per second, against
    0.057 for the expert.
  * Under DR the method's arm flips rise to 3.2/s and its arm action jerk is above the poor value. The hard switch
    stays at 1.0/s: it moves the arm only once the base has stopped, so the arm does not react to base disturbances.
    The price is 48 knocked-over bottles per 512 (section 1) and 0.887 success.
  * The expert also loses smoothness under DR (100 → 52). Much of the drop comes from latency and pose noise, not
    from the policies.
  * In the videos this shows up as small fast oscillations of the arm, not as large swings.
* **Grasp accuracy is close to the expert for every TD3 policy (90–97).**
  * Grasp error: the method's TCP is 19.1 mm from the bottle axis at the grasp; the expert's is 19.3 mm.
  * No extra closures, and hold tilt and height error at or better than the expert.
  * The main loss is slip in the hand: 3.0 mm for the method vs 0.7 mm for the expert. The ungated two models
    have the least slip (1.2 mm) and the best grasp score (97).
  * PPO with gates grasps less precisely (32 mm, tilt 26°).
* **Coordination is where gates matter.**
  * Base and arm move together in 25 % of the method's gray-zone steps (expert 45 %, poor 0), so the gray zone is
    used, but less than the expert uses it.
  * The method's hand-over is gentle: peak base deceleration at the hand-over is 0.15 m/s² (expert 0.16) and arm
    onset acceleration is 4.6 rad/s² (expert 4.3).
  * Without gates the arm moves in 9–11 % of far steps and the base in 10–16 % of near-before-grasp steps (measured
    motion). The ungated policies score 75–80; the whole-body network falls to 54 under DR.
  * The gated single network scores as high as the method (88 ± 8) but has the lowest success (0.923).
  * Two artefacts in the measures:
    * the arm still moves in 3 % of far steps for every policy, including the expert: the arm settles at its start
      pose;
    * the method's base moves in 2 % of near steps under DR: it coasts after its command reaches zero.

  So the two "moving" measures do not reach exactly 0 even when the commands do.
* **Caveats.**
  * The expert and poor values were fixed after looking at the expert and a 32-episode run of `main_two_gated_s1`,
    and before the other policies were scored. A different choice of poor values changes the scores but not the raw
    measures; the raw measures are in the full table.
  * GPU evaluation is not bit-reproducible: the success counts in the table differ from `test_*.json` by a few
    episodes. For example:
    * `main_two_gated_s1`: 499 vs 498;
    * `main_mono_s1`: 498 vs 500, and 379 vs 385 under DR;
    * `deploy_two_gated_dr_s1`: 500 vs 502.

    Two separate runs of `main_mono_s1`, `cmrl.inspect` and the table run, gave composites of 81 and 80.9.
  * The scores weigh all episodes equally, so a policy with more failures is also scored on its failed attempts.

### 2. Accuracy (secondary): success rate

Success = bottle held ≥ 4 cm above the table, tilt < 30°, for 2 s. Mean ± std over 3 seeds; pooled 1536 episodes
with Wilson 95 % CI; pooled exact McNemar vs the method on paired episodes (n01 = only the method fails, n10 = only
the method succeeds).

| method | nominal (4 ms physics) | pooled CI | McNemar n01/n10, p | 2 ms physics | under DR | DR McNemar n01/n10, p |
|---|---|---|---|---|---|---|
| **two models, smooth gates (method)** | 0.982 ± 0.010 | 0.974–0.987 | – | 0.984 ± 0.003 | **0.977 ± 0.009** | – |
| two models, learned gates | 0.967 ± 0.014 | 0.957–0.975 | 18/40, p = 0.0054 | 0.970 ± 0.009 | 0.874 ± 0.051 | 18/175, p = 2e-33 |
| two models, step gates + gray zone | 0.980 ± 0.004 | 0.972–0.986 | 20/22, p = 0.88 | 0.981 ± 0.006 | 0.920 ± 0.039 | 23/110, p = 8e-15 |
| two models, hard switch | 0.978 ± 0.005 | 0.969–0.984 | 22/28, p = 0.48 | 0.976 ± 0.007 | 0.883 ± 0.015 | 25/169, p = 2e-27 |
| two models, no gates | 0.977 ± 0.014 | 0.968–0.984 | 19/26, p = 0.37 | 0.977 ± 0.013 | 0.847 ± 0.091 | 22/221, p = 2e-42 |
| one network, smooth gates | 0.929 ± 0.072 | 0.915–0.941 | 23/104, p = 2e-13 | 0.928 ± 0.072 | 0.790 ± 0.064 | 21/308, p = 2e-66 |
| one network (whole-body) | 0.981 ± 0.005 | 0.973–0.987 | 24/25, p = 1.0 | 0.980 ± 0.002 | 0.737 ± 0.013 | 15/383, p = 2e-93 |
| PPO, two models + smooth gates | 0.956 ± 0.009 | 0.944–0.965 | 23/63, p = 2e-5 | 0.955 ± 0.007 | 0.870 ± 0.100 | 25/188, p = 4e-32 |
| PPO, one network | 0.954 ± 0.012 | 0.942–0.963 | 20/63, p = 2e-6 | 0.956 ± 0.007 | 0.934 ± 0.006 | 26/91, p = 1e-9 |
| deployable (method + DR training, 1 seed) | 502/512 = 0.980 | 0.964–0.989 | | | 470/512 = 0.918 (0.891–0.939) | |
| privileged expert | 512/512 = 1.000 | 0.993–1.000 | | | 371/512 = 0.725 (0.684–0.762) | |

* **Nominal: no measurable accuracy gain.** The method (0.982) is statistically indistinguishable from the
  whole-body network (0.981, p = 1.0), the ungated two models, the hard switch and step gates. It is better than
  learned gates (p = 0.005) and the single network with gates (p = 2e-13). Everything stays within 0.3 points at 2 ms
  physics, so the 4 ms training step does not inflate the results.
* **Under DR the method stays accurate and every alternative degrades.** None of these policies was trained with DR.
  The method keeps 0.977 (all 3 seeds 495–506/512). The next best are PPO's whole-body network (0.934) and, among
  the TD3 policies, step gates + gray zone (0.920). TD3's whole-body network drops to 0.737, mostly by knocking the
  bottle over. All differences have p ≤ 1e-9. The expert reaches
  0.725 here (timeouts only: its precise docking does not tolerate the 1-tick latency). The data do not explain the
  mechanism. The ordering smooth > step > hard switch > no gates is consistent with smooth gates plus a gray zone
  making the hand-over tolerant to timing and pose errors.
* **Robustness sweeps** (one perturbation at a time, seed 1 only, 256 episodes per point, `docs/results/robustness.md`):
  * Command latency. At 1 tick (100 ms) the method keeps 254/256 (step gates 200, hard switch 158, whole-body 62). At
    2 ticks it keeps 127/256 and every other policy is at ≤ 64. At 3 ticks every policy is at ≤ 1/256. The expert
    already fails completely at 1 tick.
  * Bottle-pose bias. At 1 cm the method keeps 222/256; the hard switch is better here (248), step gates 212, the
    whole-body network 189.
  * Servo deadband of 0.02 rad: method 223, step gates 245, hard switch 161, whole-body 165. Observation noise of 0.02 (normalised) breaks
    every learned policy (≤ 135/256).
  * Mass, friction, servo gain, damping, control jitter, encoder quantisation and odometry noise over the tested
    ranges change success by ≤ 10 points for every policy.

  The expert reads the true state, so its pose-noise and pose-bias rows are not comparable.
* **Learned gates do not help.** The gate centres stayed at their initial values (d_near 4.7–5.2 mm vs 6 mm, d_far
  0.350–0.351 m). The ramp widths collapsed from 30 / 100 mm to 1.5–6 mm, so the learned gate became a step gate.
  Result: slightly lower success, 2.4 × the collisions, and a large drop under DR (0.874).
* **Two models vs one network with the same gates.** The gated single network is the least reliable variant
  (0.929 ± 0.072). Its seed 3 did not learn from the demos (BC validation 43/256, test 424/512), and it is
  significantly worse than the method nominally and under DR. With gates, giving base and arm their own models
  matters.
* **PPO vs TD3.** PPO is less accurate nominally (−2.6 / −2.7 points, p < 1e-4). It is faster (10.3 s vs 15.5 s to
  success) but collides 2.4–3.6 × more often. Under DR, PPO's whole-body network (0.934) is more robust than
  TD3's (0.737). PPO with gates (0.870 ± 0.100) is not, and seed 1 drops to 374/512 with 44 bottles knocked over.
  PPO training was also unstable: two of six runs ended at ≤ 4 % validation success and are reported through their
  best checkpoint.

### 3. Sample efficiency (learning curves, `docs/results/learning_curves.png`)

* After BC (before any RL), on 256 validation layouts:
  * the method: 219 / 226 / 221
  * whole-body network: 219 / 216 / 209
  * step gates: 211 / 230 / 239
  * hard switch: 133 / 148 / 203 (likely because it has no gray zone, so the demos' simultaneous base-plus-arm moves
    cannot be imitated)
  * ungated two models: 178 / 197 / 217
  * gated single network: 185 / 224 / 43
* First validation ≥ 0.95:
  * the method: 6.7–7.2 M steps, all 3 seeds
  * step gates: 6.7–7.7 M
  * whole-body network: 10.2–12.8 M
  * hard switch: 6.1–18.9 M
  * ungated two models: 6.7–23.6 M
  * learned gates: 5.6–16.9 M
  * gated single network: 22.5–24.1 M (never for seed 3)
  * PPO: 17–37 M or never

  So the method reaches high success early and consistently, but the curves overlap and 3 seeds do not support a
  strong ranking.
* **Every method is unstable after it converges.** Validation success drops by up to ~0.7 between evaluations, for
  example the method's seed 3 falls to 0.31 at 20 M steps and is back at 0.98 at 40 M. The reported test numbers are
  for the best-validation checkpoint, so they describe what checkpoint selection can extract, not the final policy.

### 4. Deployable policy (`exports/deploy_two_gated_dr_s1`)

* **Export verified:** `verify.json` shows 16/16 successes with the training actor and 16/16 with the robot-side
  runtime driving the simulation in closed loop. Motor targets match to 1.9e-6 rad; the largest observation error is
  3.8e-3 and the largest action error 0.024 (CPU vs GPU float). The observation error is larger than the 5e-4 of the
  first export check, but the closed loop is unaffected.
* **Behaviour:** zone discipline as intended (0.00 / 0.00, both active 22 %), 502/512 nominal, 470/512 under DR.
* **Negative result: DR training did not buy robustness here.** Paired on the same DR test episodes, the
  nominal-trained `main_two_gated_s1` succeeds in 506 vs 470 (McNemar 4/40, p = 2e-8). It is also better at 1-tick
  latency (254 vs 215/256) and equal on the other sweeps. The evidence (one DR seed) does not favour the DR-trained
  export over `main_two_gated_s1`.
* **Robot policy chosen: `exports/main_two_gated_s1`** (exported 2026-12-12 on the user's decision, from the evidence
  above). Verification: 16/16 with the training actor and 16/16 with the runtime in closed loop; motor targets match
  to 1.7e-6 rad, largest observation error 2.9e-3, largest action error 0.017. The DR-trained export stays in
  `exports/deploy_two_gated_dr_s1` as an alternative with the same interface.

### Conclusion on the research question

* **Intended motion: yes, guaranteed by the architecture.** The gated two-model policy follows far = base only →
  gray = both → near = arm only → hold in every evaluated episode. Policies without gates learn whole-body motion that
  violates it in 12–98 % of steps.
* **Accuracy: about the same as the whole-body network** (0.982 vs 0.981 nominal). The two-model + gate structure
  does not make RL more accurate on this task in nominal simulation.
* **Robustness and safety: clearly better.** It has the fewest collisions together with the hard switch, no knocked-
  over bottles, and by far the highest success under domain randomisation and command latency it was not trained
  for. Smooth gates beat step gates, which beat the hard switch, which beats no gates.
* **Motion quality: best composite, but not the smoothest.** Section 1b scores the method 85/100 against the
  expert, 74 under DR. That puts it level with the other gated TD3 variants, ahead of the whole-body network (80 / 63)
  and PPO (69 / 55). The hard switch is smoother; the method's arm commands flip sign about 4× as often as the
  expert's.
* **The ablations.** Learning the gate boundaries did not help (the gates collapsed to steps and were less robust).
  One network with the same gates is clearly worse than two models. PPO is less accurate and less safe than TD3 with
  the same structure.

Limitations:
* Simulation only, with no real-robot trial yet. Command latency ≥ 2 ticks remains the main transfer risk for every
  policy.
* 3 seeds per method; the robustness sweeps use seed 1 only; one DR-trained seed.
* Object and table poses are given (perception out of scope).
* One task geometry (one table, one bottle).
* Results depend on best-validation checkpoint selection because training is unstable after convergence.
* The zone metrics measure command activity above a 2 % threshold, not joint motion caused by contact.

## Protocol

* Splits: training layouts random (seed = run seed); validation layouts seed 777 (checkpoint selection only, 256);
  test seed 2026 (512, never used for training or selection). Same layouts and goal heights for every method:
  outcomes are paired → exact McNemar tests; Wilson 95 % CIs; 3 seeds per method, mean ± std across seeds.
* Success: bottle held by both fingers, ≥ 4 cm above the table, tilt < 30°, for 2 s continuously, with no failure.
* Also reported: collisions, falls, time to success, base-active-in-near / arm-active-in-far fractions (zone
  violations), both-active fraction (gray-zone use), action jerk; robustness at 2 ms physics and with
  observation noise.
* **Deployability scorecard** (added 2026-12-11; main objectives are smooth motion and sim-to-real transfer, not
  the last points of success). Success only has to clear a bar (`cmrl.report --min-success`, default 0.9); the
  methods are then compared on `cmrl/metrics.py` metrics from the executed trajectories (median over successful
  episodes): command smoothness (CAPS Sm, high-frequency power fraction, saturation, slew-limited fraction), motion
  smoothness (SPARC and log dimensionless jerk of TCP and base, direction reversals, joint accelerations, gate-zone
  switches), payload handling (bottle tilt, angular velocity, grip-force variation while held), actuator tracking
  error, safety margin (minimum table clearance, base speed near the table) and the policy's empirical local
  Lipschitz constant. Output: `docs/results/smooth_<tag>.md`.
* **Robustness sweeps** (`cmrl.evaluate --sweep all`, `scripts/sweep_matrix.sh`, queued at the end of
  `finalize.sh`): one perturbation at a time beyond the training DR range: command delay 0–3 ticks, bottle pose
  noise / bias, mass, friction, servo gain, joint damping, control-period jitter, encoder quantisation, servo
  deadband, odometry noise, observation noise. Output: `docs/results/robustness.png` and `robustness.md` (range
  over which success stays within 10 points of nominal). First check (main_two_gated_s2, nominal training, 32
  episodes): 32/32 with a 1-tick delay but 2/32 with 2 ticks; jitter, quantisation, deadband and odometry noise
  barely matter. Command latency is the main transfer risk to verify on the robot.
## Camera phase v1: ZED 2 + motor sensors only (2026-12-12)

The user's request (2026-12-12): start from a pose where the bottle is visible, do the same task with feedback only
from the ZED 2 and the motor sensors, compute distance and size from the ZED depth as the SDK does, and use visual
models; shorter trainings than the state study.

**What the policy may use** (everything else of the state study's observation is replaced by an estimate):

| quantity | state study | camera phase |
|---|---|---|
| bottle position, axis | simulator (privileged) | ZED 2 depth + detector mask → cylinder fit, tracked with odometry; attached to the hand while held |
| table pose | simulator | ZED 2 depth → table-top points → square fit (free-space edge test), tracked with odometry |
| finger contact | contact sensors | grasp detector from AX-18A Present Position + Present Load |
| gate input d | true reach distance | reach distance of the estimate (0 while the grasp detector says holding) |
| joint angles / speeds | exact | quantised as the encoders report them |
| base speed | exact | Kobuki odometry (scale error, noise) |
| goal | true start + lift | tracked bottle + lift (frozen while holding) |

### Hardware facts (sources, read 2026-12-12)

* **ZED 2** ([datasheet](https://docs.clearpathrobotics.com/assets/files/clearpath_robotics_023611-TDS1-4397f62e823823822ebb46c234e19834.pdf)):
  side-by-side 2 x 2208x1242 @15, 1920x1080 @30, 1280x720 @60 (2x2 binning), 672x376 @100 fps; FOV max 110° (H) x
  70° (V) x 120° (D); baseline 120 mm; 2.12 mm f/1.8 lenses; 1/3" 4 MP, 2 µm pixels, rolling shutter; depth range
  0.3-20 m; depth accuracy < 1 % up to 3 m, < 5 % up to 15 m; IMU 400 Hz, magnetometer, barometer. Rectified focal
  length, ZED 2 HD720: 528 px, 101° x 68° ([Stereolabs](https://support.stereolabs.com/hc/en-us/articles/360007395634);
  per unit from its calibration). Stereolabs lists the ZED 2 as discontinued and "may no longer be supported by
  newer versions of the ZED SDK" ([calibration docs](https://docs.stereolabs.com/docs/video/camera-calibration)).
* **ZED SDK** ([depth API](https://docs.stereolabs.com/docs/depth-sensing/using-depth),
  [depth settings](https://docs.stereolabs.com/docs/depth-sensing/depth-settings)):
  `retrieve_measure(MEASURE.DEPTH)` (32-bit float, aligned with the left rectified image, unit set by
  `InitParameters.coordinate_units`, default mm), `MEASURE.XYZRGBA` (one 3-D point per depth pixel),
  `MEASURE.CONFIDENCE` (0 high ... 100 low; `confidence_threshold` removes edge / flying pixels,
  `texture_confidence_threshold` low-texture areas); depth modes NEURAL_LIGHT / NEURAL / NEURAL_PLUS / NEURAL_MAX
  (PERFORMANCE / QUALITY / ULTRA deprecated since SDK 5.0); depth resolution grows as Z²
  ([depth overview](https://docs.stereolabs.com/docs/development/zed-sdk/modules/depth-sensing/)). Calibration:
  `get_camera_information().camera_configuration.calibration_parameters` gives the rectified pinhole intrinsics
  (fx, fy, cx, cy, zero distortion) and the baseline; file `/usr/local/zed/settings/SN<serial>.conf` with
  `[LEFT_CAM_HD]`, `[STEREO] Baseline` etc. ROS 2 wrapper ([zed-node](https://docs.stereolabs.com/docs/ros2/zed-node)):
  `~/left/color/rect/image` + `camera_info`, `~/depth/depth_registered`, `~/point_cloud/cloud_registered`,
  `~/confidence/confidence_map`, `~/odom`, `~/imu/data`, `~/obj_det/objects`. zed-open-capture
  ([GitHub](https://github.com/stereolabs/zed-open-capture)): raw side-by-side frames without depth (rectification
  and OpenCV SGBM are left to the user).
* **Dynamixel AX-18A / RX-64** ([AX-18A](https://emanual.robotis.com/docs/en/dxl/ax/ax-18a/),
  [RX-64](https://emanual.robotis.com/docs/en/dxl/rx/rx-64/), Protocol 1.0): Present Position 0-1023 over 300°
  (0.29°), Present Speed 0.111 rpm / unit, Present Load 0-2047 (≈ 0.1 % of max torque, bit 10 = direction),
  Present Voltage (0.1 V), Present Temperature (°C); no current register. The manuals: Present Load "is an inferred
  value based on the internal output value; not a measured value using torque sensor", recommended for "predicting
  the direction and size of the force". Stall torque 1.8 N·m (AX-18A, 12 V) / 5.3 N·m (RX-64, 18.5 V).
* **Kobuki** ([specifications](https://kobuki.readthedocs.io/en/release-1.0.x/specifications.html)): wheel
  encoders 2578.33 ticks / wheel revolution (11.7 ticks / mm), factory-calibrated z gyro (110 °/s), bumpers, cliff
  and wheel-drop sensors, motor current (10 mA units), 50 Hz feedback.
* **DC05 shoulder encoder**: no datasheet found; 0.1° assumed (to be confirmed).

### Simulated ZED 2 (`cmrl/zed.py`, `configs/camera.yaml`)

* **Renderer.** MuJoCo Warp 4.0.1 has a batched ray tracer (`mjw.create_render_context`, `mjw.render`) that writes
  RGB, planar depth (Z along the optical axis, as `MEASURE.DEPTH`) and per-pixel geom segmentation for every world
  on the GPU. Measured on the RTX 4070 Laptop, 1024 worlds, left camera only:

  | resolution | visual meshes (244 k triangles) | collision meshes | physics, one control step |
  |---|---|---|---|
  | 96 x 54 | 28 ms | 20 ms | 27.5 ms |
  | 128 x 72 | 51 ms | 33 ms | |
  | 160 x 90 | 68 ms | 47 ms | |

  Chosen: 160 x 90 (HD720 / 8, f = 66 px) with the visual meshes (the arm's real silhouette matters: it occludes
  the image centre). Rendering every control step costs about 2.5 x the physics; with perception the camera
  environment runs one control step of 1024 worlds in 160 ms (DAgger training ≈ 3.7 k steps / s, 45 min per 10 M
  steps). Lower resolution
  or rendering every k-th step were not needed.
* **Camera model.** MJCF camera `zed2_left` (CAD pose: 0.70 m high, looking backward over the arm, 22.5° down),
  vertical FOV set to the ZED 2's rectified HD720 value 2 atan(360 / 528) = 68.57° (MJCF default 70°). Intrinsics in
  the SDK's (OpenCV) convention, fx = fy = 66.0 px, cx = 79.5, cy = 44.5 at 160 x 90.
* **Measurement model** (nominal = calibrated camera; "dr" ranges used to train the students):
  stereo noise σ_Z = Z² σ_d / (f B) with f = 528 px, B = 0.12 m, σ_d = 0.2 px (dr 0.1-0.4): 1.1 mm at 0.6 m,
  0.9 % at 3 m, matching the datasheet's "< 1 % up to 3 m" and the SDK's Z² law; per-episode depth scale error
  (dr ± 1 %); invalid pixels (NaN) for holes (1 %, dr 0-5 %), depth discontinuities > 5 % (flying pixels removed by
  the confidence threshold, 50 %, dr 30-80 %), extra holes on the clear PET bottle (10 %, dr 0-40 %), and depth
  outside 0.3-20 m. Detector mask = true bottle pixels, missed in a frame with 5 % (dr 0-15 %), boundary eroded or
  dilated by one pixel with 30 % (dr 50 %). dr only: one-tick camera latency in 30 % of the episodes, extrinsic
  calibration error ± 0.5° per axis and ± 5 mm per axis (unknown to the estimator).
* **Start poses.** As in the state study (anywhere in the room around the table, up to 2 m), but the heading is
  "rear toward the bottle" plus an offset of up to ± 0.9 rad, and the layout is kept only if the rendered view shows
  at least 8 bottle pixels beyond 0.3 m. Evidence for rendering instead of a geometric FOV test: with the rear
  pointing straight at the bottle the stowed arm hides it (0-17 visible pixels at 0.75-2.2 m), at ± 0.5 rad offset it
  is clearly visible (66-71 pixels at 1 m). All 512 test layouts (seed 2026) are found in 4 rounds. The teacher
  succeeds from these starts as often as from the state study's (500/512 vs 496/512).

### Perception and tracking (`cmrl/perception.py`, the same file runs on the robot)

1. **Back-projection** with the rectified intrinsics (as `MEASURE.XYZ`) and the camera extrinsics (from the
   MJCF / CAD) into the base frame. Only fixed pseudo-random subsets of the candidate pixels are back-projected
   (bottle ≤ 256, table ≤ 384), identical in simulation and on the robot.
2. **Bottle** (detector mask ∩ valid depth): outliers > 12 cm from the median removed; top = 97th height percentile;
   body points (above the table, below the top rim) fitted with a vertical circle of the bottle radius (robust
   Gauss-Newton, Cauchy weights, 5 mm); centre height = table height + bottle height / 2. Reported dimensions:
   diameter = lateral extent of the body points + one pixel footprint, height = top above the table.
3. **Table**: points within ± 4 cm of the nominal table height, bottle excluded (plane segmentation); orientation =
   smallest-area bounding rectangle (modulo 90°); centre: the known 0.6 m side is placed against the edges that are
   *observed*: free-space probes 4 cm beyond an edge, on the table plane, must project into the image with a larger
   measured depth (the camera sees past the edge). Without this test the far-zone table error had a 90th
   percentile of 22-39 cm (partial views); with it 3.5 cm in the gray zone, and the modular policy went from 469
   to 489/512 (development runs).
4. **Grasp detector** (per finger): closure commanded (> 0.5) and finger stopped short of closed (closure fraction
   < 0.75; closing on nothing reaches ≥ 0.93) and Present Load > 30 % of max. On the teacher's test rollouts: 96.4 % of
   the true two-finger-contact steps detected, false alarms < 0.01 % of the other steps (simulated load; the
   threshold has to be calibrated on the real servos).
5. **Tracker** (odometry frame): the bottle and the table are static until the grasp, so a track is propagated by
   odometry and corrected by gated measurements (scalar Kalman gain; measurement σ = 1 mm + 2 mm·Z², process noise
   from a 3 % odometry and 2 % gyro scale uncertainty; gate max(5 cm, 4σ); re-initialised by a measurement after 3 s
   without an accepted one). Table: gain 0.3 (0.15 with < 3 observed edges), gates 20 cm / 25°. While the grasp
   detector says holding, the bottle is attached to the hand (FK of the measured joint angles), its axis rotates
   with the hand, and the goal (bottle + lift) is frozen. Until the first detection the robot waits (zero command).

**Memory: odometry-fused estimate, not a recurrent policy (evidence).** Along the teacher's rollouts from visible
starts the camera sees the bottle in 19 % of the far-zone steps (it turns around and drives forward to the
pre-dock point; the camera looks backward), 97 % of the gray-zone steps, 99.6 % of the near-zone steps before the
grasp and 100 % while holding. The longest stretch without a view before the grasp is 7.9 s (median) and 13.7 s
(90th percentile), so frame stacking cannot bridge it, and a recurrent policy would have to learn dead reckoning
over 80-140 steps. For a static object the geometric propagation is exact up to odometry error, and the bottle is
back in view for the precise part (docking, grasp). Estimation errors on the teacher's test rollouts (nominal
camera, final code, `runs/cam_eval/teacher/camtest_s2026_cam-nominal_best.json`): bottle track 13.1 mm median /
40 mm p90 in the far zone (odometry drift while out of view), 1.3 / 2.6 mm in the gray zone, 0.9 / 2.0 mm in the near
zone; gate-input error p90 1.8 mm (gray) and 1.3 mm (near); table 2.1 cm median, 9.8 cm p90, yaw p90 6°. A bottle
measurement is available in 17 % of the far-zone, 89 % of the gray-zone, 90 % of the near-zone and 95 % of the
holding steps.

**How accurate does it need to be?** The teacher is insensitive to table-pose errors up to 5 cm / 10°
(498-501/512 vs 500), loses 14/512 at 10 cm; in the state study it kept success within 10 points up to 5 mm of bottle
bias. The reach ring is 3 mm wide and the near zone is d ≤ 6 mm, so the bottle estimate has to be good to a few
millimetres at the dock, which the gray / near-zone errors above satisfy in simulation.

### Policies compared (`cmrl/student.py`, `cmrl/cam_evaluate.py`)

All keep the method's structure where they are gated: base model + arm model summed through the distance gates, with
the gate input computed from the **camera estimate** d_hat (structural zone discipline holds with respect to d_hat;
with respect to the true distance it holds up to the estimation error, reported separately).

* **teacher**: `runs/main_two_gated_s1` on the privileged state (reference, not deployable with the camera).
* **modular, zero-shot**: the same network, unchanged, on the camera estimates (est_obs in the state layout). No
  training.
* **visual students, DAgger** (Ross et al. 2011; teacher–student distillation as in Chen et al. 2019 "Learning by
  cheating", Lee et al. 2020, Agarwal et al. 2022, HERMES 2025): input = est_obs + goal (teacher normaliser) + 4 track
  flags + the policy image (depth / 4 m and the detector mask, 80 x 45, min / max pooled from 160 x 90) through a CNN
  (3 conv layers, 128 features). Labels: the teacher's actions on the simulator state. Per episode the teacher executes
  with probability β (1 → 0 over the first 20 %), otherwise the student (σ = 0.05 noise before the gates). FIFO
  dataset of 163 840 samples, batch 2048, 2 updates per step, Adam 3e-4 decayed to 1e-5 over the last 30 %. Training
  camera = "dr" ranges, physics nominal. **10 M environment steps per run** (the state study: 40 M), seed 1;
  best-validation checkpoint (seed 777, 256 episodes, nominal camera), same protocol as the state study.
  * `cam_vis_gated_s1`, **the method**: shared CNN, base model and arm model (MLPs 256 x 3 each), smooth gates on
    d_hat; from scratch.
  * `cam_vis_mono_s1`, **visual single network**: same inputs and CNN, one MLP (width matched to the two heads'
    parameters), no gates; from scratch.
  * `cam_mlp_gated_s1`, **modular, distilled**: the teacher's two MLPs fine-tuned by DAgger on the estimates
    (no image), initialised from the teacher. Validation (256): 85, 208, 167, 230, 229, 208, 234, 187, 221, 213 at
    1-10 M steps; best 234/256 = 0.914, *below* the unchanged network on the same estimates (modular zero-shot,
    239/256). Fine-tuning a well-trained network by supervised DAgger first degraded it (85/256 at 1 M) and did not
    recover a gain in 10 M steps; the zero-shot modular pipeline is the better modular variant. Not test-evaluated.

**Convergence in the 10 M budget** (validation success every 1 M steps, `runs/cam_*/log.jsonl`):

| run | 1 M | 2 M | 3 M | 4 M | 5 M | 6 M | 7 M | 8 M | 9 M | 10 M | best |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cam_vis_gated_s1 | 131 | 205 | 223 | 224 | 228 | **245** | 228 | 244 | 237 | 228 | 245/256 = 0.957 (6.1 M) |
| cam_vis_mono_s1 | 57 | 202 | 240 | 215 | 230 | 227 | 239 | 236 | 238 | 238 | 240/256 = 0.938 (3.1 M) |

References on the same 256 validation episodes: teacher 248 (0.969), modular zero-shot 239 (0.934). Both visual
students reach the teacher's level within 3-6 M steps and then fluctuate between evaluations (± ~7 points), as
every policy did in the state study; the 10 M budget was enough.

### Results, camera phase v1 (test split, seed 2026, 512 visible-start layouts, nominal camera, nominal physics)

| policy | success | 95 % CI | collisions | fell / tipped | timeout | arm active in far (d_hat / true d) | base active in near (d_hat / true d) | both active | MQ composite (smooth / grasp / coord.) |
|---|---|---|---|---|---|---|---|---|---|
| teacher (privileged, reference) | 500/512 = 0.977 | 0.959-0.987 | 9 | 0 | 3 | 0.000 / 0.000 | 0.000 / 0.000 | 0.19 | 86.1 (76 / 93 / 90) |
| modular, zero-shot | 495/512 = 0.967 | 0.947-0.979 | 13 | 0 | 4 | 0.000 / 0.000 | 0.000 / 0.022 | 0.21 | 84.8 (74 / 93 / 89) |
| **visual, two models + gates (`cam_vis_gated_s1`)** | **489/512 = 0.955** | 0.933-0.970 | **10** | 1 | 12 | **0.000 / 0.000** | **0.000 / 0.018** | 0.22 | **88.4** (82 / 94 / 90) |
| visual, one network (`cam_vis_mono_s1`) | 478/512 = 0.934 | 0.909-0.952 | 27 | 6 | 1 | 0.163 / 0.161 | 0.289 / 0.290 | 0.36 | 82.0 (79 / 90 / 76) |

Exact McNemar on the paired episodes (n01 = only the second succeeds, n10 = only the first): teacher vs modular
8 / 13, p = 0.38; teacher vs `cam_vis_gated_s1` 9 / 20, p = 0.06; teacher vs `cam_vis_mono_s1` 8 / 30, p = 5e-4;
modular vs `cam_vis_gated_s1` 13 / 19, p = 0.38; `cam_vis_gated_s1` vs `cam_vis_mono_s1` 15 / 26, p = 0.12.
Result files: `runs/cam_eval/{teacher,modular}/camtest_s2026_cam-nominal_best.json`,
`runs/cam_vis_*_s1/camtest_s2026_cam-nominal_best.json`. Videos (test layouts 0-2, all successes, with the ZED colour
view, the measured depth + detector mask, the bottle estimate vs truth and zone / gate / grasp-detector captions):
`docs/media/camera/{teacher,modular,cam_vis_gated_s1}_ep{0,1,2}.mp4` (rendered before a caption fix: while
holding they label the bottle estimate "measured" and the size readout includes the lift; the estimate actually
follows the hand by FK).

* **Camera-only works in simulation.** With only the simulated ZED 2 and motor / base sensors, the modular
  pipeline (0.967) and the gated visual student (0.955) are statistically indistinguishable from the privileged
  teacher (0.977; p = 0.38 and 0.06).
* **The method keeps its advantage over one network.** The gated visual student never moves the arm in the far
  zone and never drives the base in the near zone with respect to its gate input; with respect to the true distance
  only 1.8 % of the near-zone steps see the base still moving (estimation lag at the zone boundary). The single
  visual network imitates the same teacher but moves the arm in 16 % of the far-zone steps and the base in 29 % of
  the near-zone steps, collides 2.7 x as often (27 vs 10), knocks the bottle over 6 times (vs 1) and scores lower in
  coordination (76 vs 90). Its success is lower (0.934 vs 0.955) but that difference alone is not significant
  (p = 0.12).
* **Motion quality.** The gated visual student is the smoothest policy (smoothness 82 vs the teacher's 76): the
  supervised regression averages the teacher's small command oscillations.
* Estimation quality is the same for all policies (it does not depend on the policy beyond the visited states).

### Deployment, camera phase v1: `exports/cam_vis_gated_s1/` (user's choice of main model, 2026-12-12)

The user chose `cam_vis_gated_s1` as the camera-phase model to continue with; the others are comparison baselines.

* `deploy/export_cam_policy.py cam_vis_gated_s1` writes `actor.pt` (TorchScript; normaliser and gates inside),
  `policy.json` (camera model and extrinsics, geometry, perception parameters, kinematics, gates, limits),
  `perception.py` (= `cmrl/perception.py`) and `cmrl_cam_runtime.py`.
* `CameraPolicyRuntime.step(meas)` takes the ZED SDK depth of the left rectified image (pyzed `MEASURE.DEPTH` in
  metres, or the ROS 2 wrapper's `~/depth/depth_registered`), the rectified intrinsics, a bottle mask from a detector
  (e.g. YOLO-seg "bottle" on the left image), the joint encoders, the AX-18A Present Position and Present Load of the
  fingers and the Kobuki odometry pose; it resamples depth and mask to the 160 x 90 policy camera (nearest pixel at
  the low-resolution centres, as the simulator renders one ray per pixel), runs the same perception and tracker, and
  returns the same command dictionary as `deploy/cmrl_runtime.py` (Kobuki v, ω and absolute motor angles) plus the
  estimates (bottle position, measured diameter / height, table, grasp detector).
* **Verification** (`exports/cam_vis_gated_s1/verify.json`): 16 test layouts, the runtime fed with the simulator's
  camera frames and sensor readings drives the simulation in closed loop: 16/16 successes, as the in-simulator
  policy (16/16); observation error ≤ 2.2e-6, action error ≤ 2.4e-4, gate-input error ≤ 2.2e-6 (CPU vs GPU float).
  The modular policy is exported the same way (`exports/cam_modular/`, 16/16, errors ≤ 5e-7 / 2.4e-5).
* Not done in v1 (handed over): the camera-DR and physics-DR test evaluations and the robustness sweeps
  (`cmrl.cam_evaluate --cam dr`, `--physics-dr`, `--sweep all`, `scripts/cam_eval_all.sh` — implemented, not run),
  further seeds, and the `cam_mlp_gated_s1` test evaluation.

### Open issue found by the user after v1: the robot drives with the camera facing away, then reverses into the table

The user's review (2026-12-12): "Why both models moving backwards to the object in table it is a safety risk The
robot should be looking to the object while moving and not colliding with obstacles with using zed". Cause: the ZED 2
looks backward over the rear arm, and the teacher (trained in the state study with privileged state) learned the
expert's route: turn, drive **forward** around the table to a pre-dock point (the camera sees the bottle in only 15-17 %
of the far-zone steps), turn, and **reverse** the last ~0.45 m into the dock. The students imitate this route. Two
consequences: the camera cannot see obstacles in the direction of travel during the forward leg, and the final
approach is a reverse manoeuvre toward the table. The user's direction for the next version: train a new teacher
from the start with full state but a route that keeps the ZED on the bottle and avoids obstacles while moving, and
distil the camera student from that teacher (new session).
Done in the next section, "Camera-forward phase".

### Limitations of v1

* Simulation only. The camera model is a measurement model on top of ray-traced geometry: no stereo matching, no
  appearance; the detector is modelled as a noisy ground-truth mask (a real detector on a clear PET bottle may do
  worse). Clear PET is also a hard case for stereo depth.
* The camera extrinsics come from the CAD; the dock tolerance is millimetres, so the camera-to-base calibration on
  the robot matters (0.5° pitch ≈ 5 mm at 0.6 m). The DC05 encoder resolution and the Present Load threshold are
  assumed and must be measured on the robot.
* One seed per student; best-validation checkpoints; robustness sweeps not yet run.

## Camera-forward phase: drive camera-first and avoid obstacles with the ZED 2 (2026-12-12)

The user's request after v1 (2026-12-12): "Why both models moving backwards to the object in table it is a safety
risk The robot should be looking to the object while moving and not colliding with obstacles with using zed update
cam_vis_gated model to use this. I guess for teacher student training you should train teacher from start with
everything known and student from the new teacher". Clarifications during the phase: "looking to the object" means
the camera looks where the robot goes and the bottle may leave the view when necessary; "Hand should be to the side
I mean front by where the camera looks and hand is placed" (front = the camera / arm side; the arm rests at the
side while driving). Every new feature is behind `configs/camfwd.yaml` (passed as `camfwd` to the environment); with
it absent, the phase-1 and camera-v1 runs evaluate exactly as before.

### Which side of the Kobuki is the front (CAD check)

* TotalProject's build matched the CAD Kobuki to the stock `kobuki_description` mesh at a +90° yaw (mean surface
  distance 3.4 mm, 6.3 mm at 270°): `base_link` +x = Kobuki front.
* Independent check (ray-cast height maps of both meshes, 2 cm grid): two asymmetric features agree with +90° and
  are both flipped by 270°: the underside notches behind the bumper (40 mm deep) are on the stock mesh's +x and on
  CAD −y, and the raised top panel is on the stock mesh's −x and on CAD +y; CAD −y maps to base +x under the +90° yaw.
* So in the CAD the arm and the ZED 2 sit at the Kobuki **rear** (the ZED looks along base −x, 22.5° down), the
  MJCF base frame and the `base_v` sign match the real Kobuki, and **camera-first driving is Kobuki `base_v < 0`**.
  The Kobuki's bumper and cliff sensors then trail. The user will check the real robot; the export keeps the
  orientation as one setting (`policy.json` `kobuki_mount.flip`) so a flip needs no retraining. Bumper / cliff
  sensors are not used (user decision).

### Decisions with evidence

| Decision | Evidence |
|---|---|
| hard drive limit instead of a reward term: bumper-first (Kobuki +x) command ≤ 0.05 m/s, camera-first up to 0.25 m/s; `v = a0·max_v` for `a0 < 0`, `a0·v_back` for `a0 > 0` (a = 0 still stops) | the docking manoeuvre needs only slow radial corrections: the camera-first expert under the limit docks 512/512 at 0, 3 and 4 obstacles; a hard limit also binds exploration and the robot runtime (the export applies the same mapping) |
| arm stowed at the side while driving (shoulder yaw −1.9 rad, same pitch) | ZED view ray-cast (CPU `mj_ray`, 160 × 90): with the v1 stow (arm straight back) only 49 % of the driving corridor (±0.25 m, 0.8–2.5 m ahead, heights 0.1–0.8 m) is visible — the arm is a 12°-wide strip in the image centre and leads the robot by 0.55 m; at −1.2 / −1.9 rad 99 %. No self-contact (≥ 9 cm clearance); lowest arm point 0.549 m, reach 0.447 m from the base centre. User confirmed the hand at the side |
| obstacles: fixed catalogue of 9 mocap bodies (4 boxes 0.25–0.40 m tall, 3 poles r 3–6 cm 1.0–1.4 m tall, 2 chairs with seat 0.42 m and backrest 0.85 m), 0–4 per training episode, placed around the start → pre-dock segment | mocap bodies are welded to the world, so they collide only with the robot (and bottle); inactive ones wait under the floor. Heights avoid the table-top band (0.46–0.54 m) of the v1 table detector. Clearances: start 0.55 m (turn in place with the arm out), dock / pre-dock 0.55 m, table 0.65 m, pairs 0.75 m (passages) |
| start area enlarged to 3.0 m from the table, room ±3 m | with v1's 2.0 m only ~1 of 3 requested obstacles could be placed (mean 0.98 of 3) |
| any robot–obstacle contact = failure (absorbing), counted apart from table collisions | the user's "not colliding with obstacles" |
| visible starts with obstacles: render the ZED view, reject until ≥ 8 bottle pixels beyond 0.3 m; heading = camera toward the bottle ± 0.6 rad; fixed-count test layouts redrawn until every obstacle is placed | as v1; the obstacles can occlude the bottle |
| camera-first expert (`cmrl/expert_fwd.py`): per-episode navigation function (5 cm grid, 8-connected cost-to-go to the pre-dock point; cells within 0.25 m of low obstacles / the table or 0.46 m of tall obstacles, + 0.08 m, cost 50×), carrot 0.4 m down it, turn in place when the carrot is behind the camera; the final pre-dock → dock leg and the arm sequence are phase 1's | 512 test layouts: 512/512 at 0, 3 and 4 obstacles, 0 collisions, 99.99 % of the distance camera-first; with action noise σ = 0.1: 509 / 507 / 508, σ = 0.2: 456 / 452 / 463 (timeouts only; phase-1 expert 510 and 441) |
| teacher input: privileged route (the expert's navigation-function carrot in the base frame + cost-to-go), besides the 4 nearest obstacles | teacher v1 without it (`fwd_two_gated_s1`, same recipe, 15 M steps): BC 135/256, best validation 152/256 = 0.594, flat through RL; failures: obstacle contact 60–79 per 256 (far zone), chassis–table 25–55 (gray zone, overshoot). BC-only check with the route input: 243/256 with 0 collisions. The expert follows a global plan over the whole layout; an MLP has to re-derive it from obstacle positions, and the constant BC anchor (λ = 1, phase-1 recipe) keeps RL near a weak BC policy |
| table detector: region-of-interest gate (`configs/camfwd.yaml` perception; students and robot runtime) | the v1 table fit takes every depth point at table height; with obstacles the vertical faces of poles and chair backrests are such points. Measured on single frames along camera-first approaches (256 layouts × 25 ticks): with 3 obstacles the table error when measured was 64.5 cm median, 86 % of measurements > 20 cm (0 obstacles: 1.9 cm, 0.1 %). A flatness test (neighbour image rows at the same height) failed because from 2–3 m the 0.6 m table top is only 1–2 rows tall. The gate keeps table candidates within the table diagonal + 0.15 m of the bottle seen in the frame (≥ 3 valid mask pixels) and, once tracked, inside the tracked table square + 0.15 m, then the patch connected (single linkage 0.4 m) to the point nearest the bottle; with neither seed nor track the frame gives no table measurement. With it: 2.0 cm median, 0.2 % > 20 cm at 3 obstacles (0 obstacles unchanged: 1.9 cm); in closed loop the tracked table error falls from 28.6 to 2.0 cm median. The privileged teacher never uses perception; the first two students were trained without the gate and are kept as a separate row |

### What was trained (all seed 1)

| run | what | budget | result (validation, seed 777, 256 layouts, 0–4 obstacles) |
|---|---|---|---|
| `fwd_two_gated_s1` | teacher v1: phase-1 recipe (TD3 + HER + demos + Q-filtered BC, `two_gated`), privileged state + 4 nearest obstacles | 15 M | **did not converge**: BC 135/256, best 152/256 = 0.594; failed the stop rule (0.85) |
| `fwd_route_two_gated_s1` | **teacher v2**: same + privileged route (`teacher_obs.route`) | 15 M | BC 237/256, best **251/256 = 0.980** at 5.1 M, 0 table and 0 obstacle collisions in every validation |
| `fwd_vis_gated_s1`, `fwd_vis_mono_s1` | first camera students from teacher v2 (`vis_gated` = the `cam_vis_gated` architecture; `vis_mono` = one network), DAgger, without the table gate | 10 M each | best 189/256 = 0.738 and 172/256 = 0.672 |
| `fwd2_vis_gated_s1`, `fwd2_vis_mono_s1` | **camera students** from teacher v2 with the table gate (the only change) | 10 M each | best 189/256 = 0.738 (at 10 M) and 189/256 = 0.738 (at 7 M) |

![teacher curves](results/camfwd/teacher_curves.png)

The students have the v1 architecture unchanged: CNN on the 80 × 45 depth + bottle-mask image, plus the 47 estimated
state values and 4 tracker flags; the teacher's obstacle and route inputs are dropped (they enter the teacher's
normaliser only). The students see obstacles only in the depth image.

Student validation fluctuates by ±20–30 of 256 between consecutive evaluations (e.g. `fwd2_vis_gated_s1`: 176, 165,
189 at 8.2 / 9.2 / 10 M), so with one seed and best-validation checkpoints, differences of a few points between
students are within noise.

### Results, camera-forward phase (test split: seed 2026, 512 visible-start layouts per condition)

Every policy is run in the camera environment (simulated ZED 2, sensors, perception); the expert and the teacher act
on privileged state, the students on camera estimates only. "DR" = camera DR (`configs/camera.yaml`) + physics DR
(`configs/dr.yaml`). McNemar tests are paired against `fwd2_vis_gated_s1` on identical layouts; the v1 student runs
with its own stow pose (straight back) and its own driving, so its visible-start layouts differ and it is unpaired.
Bottle in view = ≥ 6 true bottle pixels in the ZED render, measured from the start until the bottle first enters
the near zone. Camera-first distance = share of the base's path travelled along its −x axis (the ZED direction).
Full tables, including both DR conditions, the estimation errors and every motion-quality measure:
`docs/results/camfwd/results.md` / `.json`; result files `runs/<RUN>/camtest_s2026_cam-*_best_fwd-o{0,3}*.json`.

**Nominal, 3 obstacles**

| policy | success | 95 % CI | table coll. | obstacle coll. | fell / tipped | timeout | arm active in far | base active in near | bottle in view | camera-first distance | MQ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| camera-first expert (privileged) | 512/512 = 1.000 | 0.993–1.000 | 0 | 0 | 0 | 0 | 0.000 | 0.000 | 58 % | 100 % | 98 |
| **new teacher (privileged)** | **484/512 = 0.945** | 0.922–0.962 | **0** | **0** | 13 | 15 | 0.000 | 0.000 | 57 % | 100 % | 91 |
| **new camera student, two models + gates** | 267/512 = 0.521 | 0.478–0.564 | 43 | 105 | 12 | 85 | 0.002 | 0.019 | 69 % | 100 % | 76 |
| new camera student, one network | 304/512 = 0.594 | 0.551–0.635 | 41 | 79 | 24 | 64 | 0.258 | 0.176 | 67 % | 100 % | 75 |
| first student, two models + gates (no table gate) | 284/512 = 0.555 | 0.511–0.597 | 72 | 82 | 11 | 63 | 0.001 | 0.021 | 72 % | 100 % | 77 |
| v1 student `cam_vis_gated_s1` (old) | 63/512 = 0.123 | 0.097–0.154 | 121 | 295 | 0 | 33 | 0.001 | 0.002 | 15 % | 4 % | 93 |

**Nominal, 0 obstacles**

| policy | success | 95 % CI | table coll. | fell / tipped | timeout | arm active in far | base active in near | bottle in view | camera-first distance | MQ |
|---|---|---|---|---|---|---|---|---|---|---|
| camera-first expert (privileged) | 512/512 = 1.000 | 0.993–1.000 | 0 | 0 | 0 | 0.000 | 0.000 | 66 % | 100 % | 99 |
| **new teacher (privileged)** | **512/512 = 1.000** | 0.993–1.000 | 0 | 0 | 0 | 0.000 | 0.000 | 66 % | 100 % | 93 |
| **new camera student, two models + gates** | 452/512 = 0.883 | 0.852–0.908 | 21 | 7 | 32 | 0.000 | 0.024 | 72 % | 100 % | 79 |
| new camera student, one network | 455/512 = 0.889 | 0.858–0.913 | 14 | 25 | 18 | 0.145 | 0.207 | 67 % | 100 % | 79 |
| first student, two models + gates (no table gate) | 471/512 = 0.920 | 0.893–0.940 | 17 | 5 | 19 | 0.000 | 0.034 | 70 % | 100 % | 77 |
| v1 student `cam_vis_gated_s1` (old) | 419/512 = 0.818 | 0.783–0.849 | 53 | 0 | 40 | 0.000 | 0.014 | 31 % | 16 % | 88 |

Under DR (both conditions in `results.md`): teacher 447/512 (0 obstacles) and 386/512 (3 obstacles), still with 0
table and 0 obstacle collisions; expert 325 and 297 (timeouts only: the 1-tick command latency of the DR breaks its
precise docking, as in phase 1); method student 304 and 181, one-network student 392 and 236.

Findings:

* **The camera now looks where the robot goes.** Every policy of this phase travels ≥ 99.6 % of its path
  camera-first in every condition. Bumper-first motion is slow and short: on average 0.3–0.5 mm per episode for
  the expert, ≤ 2.4 mm for the teacher and ≤ 9 mm for the students (at most 27 cm in a single student episode);
  measured bumper-first speed ≤ 0.076 m/s against the 0.05 m/s command limit (the measured speed includes the
  base's response, e.g. while turning). The v1 student drives 84–96 % of its path bumper-first at up to 0.25 m/s, as
  the user observed.
* **Bottle in view.** 57–72 % of the approach time for the new policies, against 15–31 % for the v1 student (14 %
  in the far zone). It is not higher because the robot heads for the pre-dock point beside the table, turns
  around obstacles, and in the gray zone the arm swings from the side over the bottle; the user allowed the bottle
  to leave the view.
* **The teacher meets the goal with privileged state:** 1.000 / 0.945 nominal and 0 collisions of any kind in all
  four conditions; zone discipline exact (gates). Its failures with obstacles are 13 knocked-over bottles and 15
  timeouts.
* **Negative result: the camera students do not avoid obstacles reliably.** With 3 obstacles they collide with an
  obstacle in 15–21 % of the episodes (79–105 / 512) and succeed in 52–59 %; without obstacles in 88–92 %. In the
  validation diagnosis 21 of 22 obstacle hits were in the far zone with the obstacle clearly in the depth image
  (hundreds to ~2000 pixels in the last second): the students see the obstacle but do not steer as the teacher
  does. The likely reason is an information gap the distillation cannot close: the teacher steers by a route
  planned over the whole layout (its route input), the student sees one depth frame without memory. Compared with
  the v1 student in the same scene, the new students quadruple success (0.12 → 0.52–0.59) and cut obstacle hits
  by about 3 × (295 → 79–105), but they are far from the teacher.
* **The table gate removed the perception failure but not the gap.** Retrained with it, the method student's table
  collisions with 3 obstacles fell from 72 to 43, while its obstacle collisions rose from 82 to 105; success is not
  significantly different (0.521 vs 0.555, McNemar 81 / 98, p = 0.23). Without obstacles the first student was
  better (0.920 vs 0.883, p = 0.048); under DR too (0.705 vs 0.594). With one seed per student and the validation
  noise above, these student-to-student differences should not be over-read.
* **Two models + gates vs one network.** The gated student keeps the intended motion (arm active in 0.2 % of the
  far-zone steps, base in 2 % of the near-zone steps w.r.t. the true distance; knocked-over bottles 7–12), the
  single network does not (arm in far 15–26 %, base in near 18–21 %, knocked-over bottles 24–25). In success the
  single network is equal without obstacles (0.889 vs 0.883, p = 0.83) and better with obstacles (0.594 vs 0.521,
  p = 0.011) and under DR (0.766 vs 0.594 and 0.461 vs 0.354); the first pair of students showed the opposite
  order (gated 0.555 vs 0.467 with obstacles). The gate's guarantee of zone discipline holds; its effect on success
  is not stable across the two training rounds.

Videos (`docs/media/camfwd/`, test layouts, captions: zone, gates, base command with "camera-first", grasp detector,
estimate errors, outcome): `fwd2_vis_gated_s1_o3_ep{0,1,2}.mp4` (success, obstacle collision, timeout), `fwd2_vis_gated_s1_o0_ep{0,1}.mp4`,
`fwd_route_two_gated_s1_o3_ep{0,1}.mp4` (teacher), `expert_fwd_o3_ep0.mp4`, `cam_vis_gated_s1_o3_ep0.mp4` (v1
student in the obstacle scene), and the first student `fwd_vis_gated_s1_o{3,0}_ep*.mp4`.

### Export, camera-forward phase: `exports/fwd2_vis_gated_s1/`

* Same runtime interface as v1 (`deploy/cmrl_cam_runtime.py`), plus: the bumper-first limit (`command.v_back_max`
  0.05 m/s, applied with the training mapping), the table region-of-interest gate (perception, with the previous
  tick's table track), the start pose (`start_pose`: shoulder yaw −1.9 rad, elbow 1.53 rad, gripper open), and the
  base orientation as one setting, `kobuki_mount.flip` (false = CAD: arm / ZED at the Kobuki rear, camera-first =
  Kobuki `base_v < 0`). `base_v` in the returned command is the Kobuki command; `base_v_model` and `camera_first` are
  logged.
* **Verification** (`verify.json`, 16 test layouts with 3 obstacles, runtime fed with the simulator's camera frames
  and sensor readings, closed loop): runtime 10/16 = in-simulator policy 10/16; observation error ≤ 7.2e-7, action
  error ≤ 1.7e-3, Kobuki `base_v` command equal to the environment's to 7e-9. With `flip: true` and the odometry
  and speeds fed in the flipped Kobuki convention (`verify_flip.json`): observation error ≤ 9.5e-7, action error
  ≤ 1.1e-3, `base_v` to 7.8e-9 — a flip needs no retraining. (Success counts of repeated verifications vary by ±3
  of 16 because GPU simulation is not bit-reproducible; the runtime-vs-simulation match is the check.)
* **Not recommended for trials with obstacles**: 15–21 % obstacle contacts in simulation. Without obstacles it
  docks camera-first in 88 % of the simulated episodes (21 / 512 table contacts).

### Limitations and options (camera-forward phase)

* One seed per run; best-validation checkpoints; no robustness sweeps for this phase.
* The obstacle catalogue is fixed (9 shapes); heights avoid the table-top band; no walls, no moving obstacles.
* The teacher uses a privileged route from a planner; the students do not. Options to close the student gap, in
  the order I would try them:
  1. **give the student the information the teacher's route stands for**: an egocentric obstacle map built from
     the ZED depth and odometry (a local costmap, as on a ROS robot; it also covers the ZED's blind zone in front
     of the robot and obstacles that left the view), or a short memory (frame stack / recurrent encoder);
  2. a **student-feasible teacher route**: plan only around obstacles the ZED has seen so far;
  3. more DAgger data / steps and more seeds (validation was still noisy at 10 M);
  4. independent of the policy, a **depth-based safety stop** on the robot (stop if the ZED depth in the driving
     corridor is closer than a threshold), since the Kobuki bumper trails when driving camera-first.

### Hand-over: what is already parameterised for a generalisation phase

* Table height and size: `configs/task.yaml` `table.height`, `table.size_xy`; the scene, the environment (`env.top`,
  `env.half`, footprint clearance), the reach ring / gate input (`cmrl/kin.py` grasp band from the table height),
  the camera-first expert, its navigation function, the dock geometry and the obstacle placement read them from
  there (rectangular tables included in the phase code: `cmrl/camfwd.py`, `cmrl/expert_fwd.py` use both half
  extents). Still square-only: the table detector of `cmrl/perception.py` (`geometry.table_size`, one side length)
  and the phase-1 expert (`cmrl/expert.py`, kept unchanged for reproducibility). The table is fixed at the origin
  and axis-aligned; the reach ring is tabulated once per environment.
* Obstacles: count range (`obstacles.count`, or a fixed `--obstacles N`), shapes and sizes (`obstacles.catalogue`),
  placement clearances (`obstacles.placement`) and start area (`start`) are all in `configs/camfwd.yaml`. Shapes
  are a fixed catalogue of mocap bodies (sizes are fixed per slot; per-episode size randomisation would need
  per-world geom sizes or more catalogue slots).

## Hardware readiness: interface, timing, physics, safety (2026-12-13)

An external review of the path from simulation to Patrick asked for four things, plus changes to training and
evaluation:

1. Verify the hardware command interface.
2. Measure timing and dynamics, then fit the simulator.
3. Calibrate grasp physics and perception separately.
4. Give clearance and recovery to explicit controllers.

The user asked for all of it without intermediate check-ins. Each claim was checked against the code first; all held
except one detail, the friction range (below). Phase B needs the robot, which was not available: its scripts and
protocol are ready (`docs/HARDWARE_PROTOCOL.md`), but **no real measurements exist yet**. Every number in this
section comes from simulation.

A generalisation-phase training queue ran on the same GPU throughout. Every simulator change below is behind an
option that is off by default, and the new code is in new modules.

### Claims checked

| Claim | Finding |
|---|---|
| Stow elbow 1.53 rad vs hardware limit 1.40 rad | True. `patrick_robot`'s safety shield clamps every target to ±1.40. The RX-64 servo can reach 1.53 rad (servo angle 178°); the 1.40 limit is unmeasured (`CONFIRM`). |
| Finger conventions differ | True. Simulation: both fingers −0.559 (open) → 0 (closed). Hardware: right −0.90 → −0.35, left +0.90 → +0.35. The runtimes average the two finger angles, so raw hardware angles of an open gripper read as fully closed. |
| Export check runs only in MuJoCo | True. |
| Camera delay length is ignored | True. `cam_latency_ticks` was read and then not used (always 1 tick). |
| Bottle friction randomisation mostly does nothing | True in substance. MuJoCo combines two contacting geoms of equal priority by taking the larger friction, and the finger geoms have 1.0, so a bottle sample below 1.0 leaves the pad–bottle contact unchanged. The range in `configs/dr.yaml` is 0.6–1.2, not 0.4–1.0 as the review said, so samples between 1.0 and 1.2 do change it. |
| Mass randomisation leaves inertia unchanged | True. Only `body_mass` was set. |
| The map only accumulates; blocked cells cost 50, not infinite; the frontal stop ignores turning; the tracker never drops its estimate | All true. |
| The camera trainer references `plr`, which it never defines | True: a NameError at the first episode end. Fixed in `cmrl/student.py`. |
| `arm_strike` needs 5 contact ticks | True. `info["arm_touch"]` now flags any contact tick. |
| Additional mismatches found here | The simulated wheels saturate at 0.28 m/s per wheel and scale v and w together; the Kobuki allows about 0.7 m/s. Finger load units differ: simulation 1.0 = 1 N·m, hardware 1.0 = servo full torque. The real grip is weaker: 30 % torque limit × 1.8 N·m ≈ 0.54 N·m per finger, against 1.0 N·m in simulation. The wrist range differs: simulation ±π, hardware −0.9 to 2.5 rad. |

### Phase A: interface (`deploy/patrick_adapter.py`) and its check through Patrick's command path

**What the adapter does.**

- **Arm joints:** maps each joint with a sign and zero offset (default identity; set from calibration).
- **Fingers:** maps each finger in both directions through its own closure fraction, using its own open and closed
  endpoints.
- **Finger load:** converts hardware load to the simulator's units.
- **Wheels:** applies the simulator's wheel limit in software (default on), so a combined drive-and-turn command moves
  the robot as it did in training.
- **Audit:** compares every simulator limit with the hardware limit. A trained start pose outside the hardware limits
  is a BLOCK, and `run()` refuses to start.
- **Run loop:** `run()` is the robot loop. The policy runs at 10 Hz, `patrick_robot`'s 50 Hz tick (safety shield,
  interpolation) runs between policy steps, and a stale camera frame stops the base.

The adapter is tested on `patrick_robot`'s mocks (bridge line protocol, Kobuki packets), with 15 tests in
`tests/test_hw.py`.

**The check through Patrick's command path** (`deploy/verify_patrick_path.py`). The simulator is the robot. Every
tick, its sensors are converted to hardware conventions, then passed through the adapter, the runtime, the adapter
again, `patrick_robot`'s `TargetInterpolator` (5 ticks at 50 Hz) and its `SafetyShield`. The targets actually sent go
back into the simulator, and every episode starts from the stow pose clamped to the hardware limits.

Camera-forward export `fwd2_vis_gated_s1`, 64 layouts with 3 obstacles each, seed 2026, the same layouts in every
row (`docs/results/hw/verify_patrick_fwd2.json`):

| Path | Success | Reached near | Obstacle | Table | Fell | Elbow clamped (episodes) | vs direct (lost / gained, McNemar p) |
|---|---|---|---|---|---|---|---|
| runtime → simulator (export check) | 42 | 43 | 14 | 4 | 1 | – | – |
| Patrick path, elbow ±1.40 (today's config) | **28** | 38 | 12 | 7 | 3 | 47 | 15 / 1, p = 5e-4 |
| Patrick path, elbow ±1.5708 | 40 | 40 | 13 | 2 | 0 | 0 | 4 / 2, p = 0.69 |

The elbow limit is the main hardware-interface risk. The policy keeps commanding its 1.53 rad stow pose, the shield
clamps it on 23 % of the running ticks, and the robot starts from a pose it was never trained in. With the limit at
the simulator's range, the rest of the path (finger map, load units, wheel limit, shield rate and acceleration
limits, interpolation) changes success by an amount within noise (40 vs 42, p = 0.69).

The shoulder (simulator ±2.007 rad, hardware ±1.955 rad) is clamped in 11 of 64 episodes, and the wheel limit acts
on 2 % of the ticks. The sensor round trip is exact for joints and fingers. The finger-load round-trip error of 0.15
comes from the simulator's noise making a load negative, which a hardware reading (absolute value) cannot reproduce.

**Decision left to the user.** On the robot, move the elbow to 1.53 rad at the stow shoulder angle and check the
clearance (protocol step 1d). If it clears, raise the soft limit. If not, retrain with a stow pose at or below
1.40 rad.

### Phase A: timing and simulator fixes (`cmrl/zed.py`, `cmrl/env.py`, `cmrl/train.py`, `cmrl/buffer.py`)

- **Camera delay:** `cam_latency_ticks` = k now delivers the frame from k ticks earlier, never one from the previous
  episode. With k = 1, 2 and 3 set, the delivered depth matched the true depth from exactly 1, 2 and 3 ticks before
  (mean absolute error 0.016 m at the matching lag, against ≥ 0.085 m at the others). The first frame of an episode
  is current. k = 1 behaves exactly as before.
- **Physics randomisation flags (off by default):**
  - `object_friction_mode: pair`: the finger geoms take the bottle's sampled friction, so the pad–bottle friction
    equals the sample.
  - `object_inertia_with_mass`: inertia scales with the sampled mass.
  - `object_com_z: [lo, hi]`: shifts the centre of mass (fill level).

  The test reads the values back per world. When the flags are off, the random draws happen in the same order as
  before.
- **`her_stable`** (TD3, off by default): goal relabelling uses only achieved goals from steps that ended in a stable
  grasp (held, lifted, upright). Tested on a buffer; no teacher was retrained with it.
- **Not changed:** the runtime pairs depth with the current pose. That is the training convention (depth delayed,
  joints and pose current). The real delay is measured in Phase B; the simulator's delay should then be set from it,
  rather than the convention changed.

### Phase A: explicit safety layer (`cmrl/supervisor.py`; robot side `deploy/cmrl_supervisor.py`)

**The three rules** (the module docstring has the details):

1. **Swept-volume monitor.** It covers driving *and turning*: the chassis column, the stowed arm's link points and a
   carried bottle are swept along the commanded arc. The arc length is the reaction time plus the braking time at the
   simulator's deceleration limits plus a margin. The obstacles are depth points from the last 5 frames, carried along
   with the odometry. The command is scaled to 1, 0.6, 0.3 or 0. The margin is 5 cm in the far zone and 0 at the
   table, where docking needs proximity and the table-top points are above the chassis. If the robot is already
   inside the margin, motions that move it away are still allowed.
2. **Stale target.**
3. **Grasp guard:** closing needs a settled base and a non-stale track. Retries are counted with hysteresis on the
   commanded closure; more than 2 is a safe abort.

**How rule 2 was revised.** It was changed twice on the tuning layouts (seed 777) before the test run:

- *Version 1* required a detection within the last 0.5 s outside the far zone, and aborted after 5 s. It aborted
  13 of 16, then 26 of 64 episodes.
- **Why time was the wrong measure.** On 32 episodes, the track age in the far zone was 0.7 s median and 9.7 s at the
  90th percentile; that is by design, since the camera faces the direction of travel and the bottle leaves the view.
  In the gray zone, 10 % of the ticks ran on an estimate older than 0.5 s, up to 10 s old. Because the tracker
  carries its estimate along with the odometry, the estimate's error grows with the distance driven and the rotation
  since the last detection, not with time.
- *Version 2* defines stale as: the base has driven more than 0.5 m, or turned more than 0.8 rad, since the last
  confirming detection.
  - In the gray zone, a stale track starts an explicit **re-acquire** behaviour: the base turns in place to point the
    camera at the estimate, at most 0.6 rad/s, with the arm holding, until a detection confirms the track.
  - In the near zone, the robot waits.
  - If re-acquiring fails for 6 s, the result is a safe abort.

  On the tuning layouts: train 60/64 against 61/64 without it, ho_dense 58/64 against 63/64, 0 aborts.
- **Bug found by tracing the 6 lost ho_dense episodes.** The re-acquire timer reset whenever the estimate crossed the
  far/gray boundary. In one episode the robot turned for 215 ticks without aborting. The timer now resets only on a
  confirming detection.
- The same trace showed that paired differences between rows are partly noise. Once the supervisor changes one
  action, the trajectory diverges. When the 6 lost episodes were rerun on their own, 4 of them succeeded.

The thresholds are guesses until Phase B measures how fast the real odometry drifts.

### Phase C: system identification (`cmrl/sysid.py`)

**The models**, each with a delay, fitted to 50 Hz run logs: a first-order lag per base axis, and a rate-limited
first-order lag per arm joint. The fit is a grid over the delay, a coarse vectorised grid over the other two
parameters, then Nelder–Mead. `sim` writes the simulator's response to the identical profiles in the same log
format; `compare` turns the differences into simulator settings.

**Check with known changes** (`docs/results/hw/sysid_check_*.json`):

| Injected change | Recovered |
|---|---|
| Base: 60 ms delay, wheel gain × 0.5, odometry gain 0.95 | delay +3 ticks (exact), gain ratio 0.945, slower time constant; held-out R² 0.99 / 0.98 (v / w) |
| Arm: 40 ms delay, servo speed × 0.7 | delay +2 ticks (elbow, wrist), +3 (shoulder); speed ratio 0.70 / 0.70 / 0.77; held-out R² ≥ 0.98 |

The first arm fit, without small steps, missed the delay. With large steps the rate limit dominates and a delay looks
like slower motion. The recordings therefore include 0.05 rad steps (`deploy/hw/hw_traces.py`).

### Phase C: controllers compared in simulation (`cmrl/phase_c_compare.py`)

The rows:

- **Conventional controller on estimates** (`cmrl/est_expert.py`): the hand-written expert fed only what the
  student has at run time (odometry pose, tracked bottle, estimated table height and normal, the student's own map
  route, the reach-distance estimate, the finger-load grasp detector).
- **Learned student:** `gen_gmap_gated_s1`.
- **Student + depth stop** (the existing frontal stop).
- **Student + supervisor.**
- **Privileged expert** (reference).
- **Conventional controller + learned bounded corrections** (`cmrl/residual.py`, residual DAgger from the teacher):
  trained afterwards, separate table.


Test layouts, seed 2026, 256 episodes per family, nominal camera
(`docs/results/hw/phase_c_compare_nominal_s2026.json`):

| Family | Row | Success | Reached near | Obstacle | Table | Dock error median (p90), cm | Clearance < 5 cm | Safe aborts | vs student: lost / gained (p) |
|---|---|---|---|---|---|---|---|---|---|
| train | conventional ctrl on estimates | 127 | 256 | 0 | 0 | 2.7 (8.3) | 0 | – | 121 / 5 (p = 6e-30) |
| train | student | 243 | 250 | 1 | 0 | 2.6 (6.6) | 1 | – | – |
| train | student + depth stop | 241 | 250 | 0 | 0 | 2.6 (6.4) | 0 | – | 3 / 1 (p = 0.62) |
| train | student + supervisor | 234 | 248 | 0 | 0 | 2.9 (9.1) | 0 | 2 | 13 / 4 (p = 0.049) |
| train | privileged expert (ref.) | 255 | 255 | 0 | 0 | 1.1 (1.4) | 0 | – | 0 / 12 (p = 0.00049) |
| ho_dense | conventional ctrl on estimates | 130 | 254 | 0 | 0 | 2.9 (8.2) | 5 | – | 109 / 11 (p = 1.9e-21) |
| ho_dense | student | 228 | 234 | 4 | 1 | 2.8 (7.7) | 6 | – | – |
| ho_dense | student + depth stop | 222 | 230 | 1 | 0 | 2.8 (6.8) | 5 | – | 12 / 6 (p = 0.24) |
| ho_dense | student + supervisor | 215 | 229 | 2 | 0 | 3.3 (9.0) | 6 | 2 | 19 / 6 (p = 0.015) |
| ho_dense | privileged expert (ref.) | 255 | 255 | 1 | 0 | 1.1 (1.3) | 2 | – | 1 / 28 (p = 1.1e-07) |
| ho_far | conventional ctrl on estimates | 120 | 253 | 1 | 0 | 2.9 (8.5) | 0 | – | 129 / 2 (p = 6.4e-36) |
| ho_far | student | 247 | 250 | 1 | 0 | 2.7 (8.3) | 1 | – | – |
| ho_far | student + depth stop | 243 | 249 | 1 | 0 | 2.6 (8.0) | 1 | – | 7 / 3 (p = 0.34) |
| ho_far | student + supervisor | 215 | 235 | 0 | 0 | 3.4 (13.2) | 0 | 3 | 34 / 2 (p = 1.9e-08) |
| ho_far | privileged expert (ref.) | 255 | 255 | 1 | 0 | 1.1 (1.4) | 0 | – | 0 / 8 (p = 0.0078) |

Out of 256 episodes per family. No row had a wall collision. Grasps were held for the full 2 s in every row (median
2.0 s), except the conventional controller (1.9 / 2.0 / 1.3 s). Grasp retries were 0 everywhere.

* **The conventional controller navigates as well as the student or better, but grasps half as often.**
  - It reached the bottle in 253–256 of 256 episodes in every family and touched an obstacle in at most 1.
  - It grasped in 120–130 of 256, against 228–247 for the student (p < 1e-20 in every family).
  - Its dock error equals the student's (2.7–2.9 cm median). The difference is in the arm: the hand-written grasp
    sequence (yaw within 1.5°, descend, close) does not tolerate the estimate errors, while the student learned to
    grasp with them.
  - So the learned part is what makes the grasp work on estimates. That makes "conventional controller plus learned
    corrections" (residual, below) the natural middle ground.
* **Every controller that uses estimates docks with 2.6–3.4 cm median error; the privileged expert docks with 1.1 cm.**
  This floor comes from the estimates, not from the controller.
* **The existing depth stop costs little.** Its changes against the student are within noise (p ≥ 0.24), and it
  removes 3 of the 6 obstacle contacts.
* **The supervisor, as tuned, costs too much in simulation.**
  - Success falls by 9, 13 and 32 (p = 0.049, 0.015, 2e-8).
  - Most of the loss is in far starts. Fewer episodes reach the bottle there (235 against 250), and the dock error
    grows (p90 13 cm against 8 cm).
  - It removes the remaining obstacle and table contacts (0 / 2 / 0 obstacles, 0 table) and ends 2–3 episodes per
    family in a safe abort.
  - Interpretation, being tested by the per-rule ablation and the odometry-drift run below: simulated odometry hardly
    drifts, so docking on an old estimate works in simulation, and the re-acquire turn only adds states the student
    never saw in training. The stale-target rule can only show a benefit when the odometry drifts as it will on the
    robot.
  - **Do not deploy the stale-target rule with these thresholds.** Re-set them once Phase B has measured the real
    odometry drift. The per-rule ablation below confirms that this rule causes the loss, and it is now off by default.

**Conventional controller + learned bounded corrections** (`cmrl/residual.py`, run `gen_res_s1`)

- **Training:** 3M steps. Actions are `clip(a_ctrl + 0.5 · gate(u))`, starting from the controller (the last layers
  start near zero), with DAgger from the teacher.
- **Checkpoint:** the selected checkpoint is the last one, at 3.0M steps: 128 of 128 validation episodes reached the
  bottle and 87 grasped it.
- **Same test layouts as the table above** (`docs/results/hw/phase_c_compare_residual_s2026.json`):

| Family | Success | Reached near | Obstacle | Table | Dock error median (p90), cm | vs conventional: lost / gained (p) | vs student: lost / gained (p) |
|---|---|---|---|---|---|---|---|
| train | 177 | 255 | 0 | 1 | 2.5 (6.8) | 22 / 72 (2e-7) | 73 / 7 (6e-15) |
| ho_dense | 176 | 253 | 1 | 0 | 2.7 (7.0) | 26 / 72 (4e-6) | 65 / 13 (2e-9) |
| ho_far | 171 | 249 | 4 | 1 | 2.6 (7.2) | 25 / 76 (4e-7) | 80 / 4 (2e-19) |

* **Bounded corrections raise the conventional controller's success from 47–51 % to 67–69 %**, every family
  p < 1e-5, while keeping its navigation (249–255 of 256 reached the bottle).
* **It stays clearly below the gated student (89–96 %) at this budget.** The student had 12M steps and is not
  bounded; the residual had 3M steps, bounded at ±0.5.
* **Validation success was still drifting** between 76 and 88 of 128 over the last 1.5M steps. A longer run or a
  wider bound may close part of the gap. Per the agreed rule, this result is reported as it is instead of scaling up.
* **What it buys on the robot:** the hand-written structure stays inspectable, with explicit route following, turn,
  corridor docking and grasp sequence; the network only adjusts it within ±0.5. Whether that matters more than the
  student's higher success rate is a decision for the real-robot comparison (protocol step 7).

**Under combined camera and physics perturbation**

The settings are: camera `dr` noise; `configs/dr.yaml` physics, including a 1-tick command delay in 30 % of the
episodes; and the new flags, friction pair plus inertia scaled with mass. The test layouts are the same, at 256
episodes per family (`docs/results/hw/phase_c_compare_dr_physdr_s2026.json`).

| Family | Row | Success | Reached near | Obstacle | Table | Safe aborts |
|---|---|---|---|---|---|---|
| train | conventional ctrl on estimates | 77 | 196 | 5 | 3 | – |
| train | student | 218 | 226 | 1 | 3 | – |
| train | student + supervisor | 210 | 214 | 0 | 1 | 2 |
| train | controller + corrections | 84 | 208 | 5 | 4 | – |
| ho_dense | conventional ctrl on estimates | 65 | 154 | 3 | 7 | – |
| ho_dense | student | 160 | 178 | 3 | 5 | – |
| ho_dense | student + supervisor | 143 | 158 | 3 | 5 | 4 |
| ho_dense | controller + corrections | 74 | 175 | 3 | 7 | – |

* **Under perturbation the student holds up best.** Success falls from 243 to 218 on train and from 228 to 160 on
  ho_dense.
* **The conventional controller loses its navigation advantage.** It reaches the bottle in 196 and 154 episodes,
  where it reached 256 and 254 nominally. Its rules (yaw within 1.5°, a corridor of ±8 cm) are tuned for clean
  estimates.
* **Most of the residual's gain disappears.** It succeeds in 84 and 74 episodes, against 177 and 176 nominally. Its
  corrections were learned on nominal physics and camera only (`cam_mode_train` = dr, `physics_dr` = None), and
  they are bounded at ±0.5 around a controller that now fails in a different way.
* **The supervisor's trade-off is the same as nominal.** It costs 8 and 17 successes and removes 1 obstacle contact
  and 2 table contacts on train, but none on ho_dense.

**Supervisor rules one at a time, and under odometry drift** (train family, 256 test layouts, nominal; reference: the
student at 243; `docs/results/hw/phase_c_compare_nominal_{monitor_only,fresh_only,grasp_only}_s2026.json`):

| Rule alone | Success | Reached near | Obstacle | Table | vs student: lost / gained (p) |
|---|---|---|---|---|---|
| swept-volume monitor | 242 | 250 | 0 | 0 | 3 / 2 (p = 1) |
| stale-target re-acquire | 228 | 241 | 1 | 0 | 19 / 4 (p = 0.003) |
| grasp guard | 241 | 250 | 0 | 0 | 4 / 2 (p = 0.69) |

With a 5 % odometry distance-scale error (`--odom-scale-err 0.05`, `phase_c_compare_nominal_odom0.05_s2026.json`),
which is the case the stale-target rule was written for:

| Family | Student | Student + full supervisor | Paired lost / gained (p) | Conventional controller |
|---|---|---|---|---|
| train | 246 | 227 | 22 / 3 (p = 2e-4) | 122 |
| ho_dense | 208 | 200 | 25 / 17 (p = 0.28) | 115 |

The drift raises the dock error (student 2.6 → 3.6 cm median on train) but barely changes the student's success.

**Conclusions:**

- **The swept-volume monitor and the grasp guard cost nothing measurable** and remove the remaining contacts.
- **The stale-target rule causes the whole loss**, and it did not pay off under a 5 % drift either.
- **Default changed:** `cmrl/supervisor.py` now has the monitor and the grasp guard on and `fresh_gate` off. The
  re-acquire behaviour is still available (`fresh_gate=True`). Re-evaluate it once Phase B has measured the real
  odometry and gyro drift.
- **The comparison tables above** were run with all three rules on (the old default), so their "student +
  supervisor" rows are the pessimistic case.

**Friction flag** (`cmrl/grasp_dr_check.py`, privileged expert, 128 train layouts, fixed bottle friction;
`docs/results/hw/grasp_friction_check_main.json`, `grasp_friction_check_low.json`):

| Bottle friction | 1.0 | 0.5 | 0.3 | 0.1 | 0.05 |
|---|---|---|---|---|---|
| old mode (only the bottle takes the sample) | 128 | 128 | 128 | 128 | 128 |
| `object_friction_mode: pair` (fingers too) | 128 | 128 | 128 | **0** | **0** |

* **The review's point is confirmed.** In the old mode the pad–bottle friction stayed at the fingers' 1.0, so
  friction randomisation never reached the grasp, even at 0.05.
* **The pair mode reaches it.** A readback in the generalisation environment showed 0.05 on every finger and bottle
  geom in every world, and at 0.1 or below every grasp times out: the bottle cannot be lifted.
* **The simulated grasp has a wide margin down to 0.3.** It fails somewhere between 0.3 and 0.1. That margin should
  be checked against the real pad–bottle friction and the weaker real grip (0.54 against 1.0 N·m), from the protocol's
  grasp tests, before the randomisation range is chosen.

### What remains (needs the robot or more GPU time)

- **All Phase B measurements:** calibration, joint signs, elbow clearance, finger endpoints and torque, camera and
  command delay, base and arm dynamics on each floor, grasp slip per fill, and real depth, mask and confidence
  statistics. The simulator fit and the randomisation ranges follow from them (protocol steps 1–5).
- **Retraining** with fitted ranges, and making the gate transition depend on pose confidence, clearance and base
  speed. Both are training changes that should follow the measurements. Only one student seed exists for the
  generalisation phase; seed 2 is queued by the generalisation session.
- **Held-out real runs** comparing the controllers on the same scenes (protocol step 7).

## Generalisation phase: random tables, obstacles, rooms and starts (2026-12-13)

The user's request: "the accuracy of grasping is not the important part the important thing is that the model is
leading to the correct direction on moving around obstacles and reaching near the object and grasping it in
different occasions. Work on it through and train again and again use different methods if necessary". So this
phase ranks **navigation first** (reaching the near zone, no contacts, heading toward the right route, camera-first)
and grasp success second. Every new switch is in `configs/gen.yaml` (passed as `gen` to the teacher and students);
without it the earlier phases evaluate exactly as before.

### What changed in the task

* **Tables**: rectangle (sides 0.5–1.2 m, independent) or round (0.6–1.0 m), height 0.42–0.55 m, any position and
  yaw; the bottle stands 5–20 cm inside the boundary anywhere along it.
* **Obstacles**: 0–5 per episode of 8 kinds with random sizes (box, cabinet, bin, pole, chair, stool, side table,
  bench); 70 % placed around the start → pre-dock segment, the rest anywhere in the room.
* **Rooms**: four walls in 70 % of the episodes (4.5–8 m sides), open floor otherwise.
* **Starts**: 0.6–3.5 m from the table boundary, anywhere around it, bottle visible in the ZED view (≥ 8 pixels),
  heading = camera toward the bottle ± 0.6 rad; layouts must have a route on the true geometry.
* **Held-out families** (never trained on): narrow desk 1.6 × 0.45 m, oval (stadium) table, table height 0.40 m and
  0.57 m, three unseen obstacle kinds (L-sofa, tripod, partition), 7 obstacles with 0.65 m gaps, narrow room
  (3.0–3.4 m wide), start on the far side of the table (route around it).

### Literature behind the design (checked 2026-12-13)

* Gervet et al., *Navigating to objects in the real world*, Science Robotics 2023 (arXiv 2212.00922): modular
  (map + planner + local policy) 81 % in simulation → 90 % on real robots, end-to-end 77 % → 23 %.
* Chaplot et al., *Active Neural SLAM*, ICLR 2020 (arXiv 2004.05155): mapper + analytical planner + learned local
  policy.
* Miki et al., *Learning robust perceptive locomotion*, Science Robotics 2022 (arXiv 2201.08117): teacher with
  ground-truth terrain, student with a noisy elevation map from onboard sensors.
* Weihs et al., *ADVISOR*, NeurIPS 2021 (arXiv 2007.12173), and Walsman et al., *Impossibly good experts*, ICLR
  2023: the imitation gap when the teacher uses information the student cannot have.
* Cobbe et al., *Procgen*, ICML 2020 (arXiv 1912.01588); Deitke et al., *ProcTHOR*, NeurIPS 2022: generalisation
  improves with the number of distinct training levels (up to ~10 k).
* Jiang et al., *Prioritized Level Replay*, ICML 2021 (arXiv 2010.03934): replay levels with high learning potential.

The previous phase's finding (students saw the obstacle but did not steer around it; the teacher steered by a
planned route the one-frame student could not see) and these papers led to a modular design: **both the teacher
and the student get a route from the same planner**, the teacher's planned on the obstacles the ZED has seen so far
(not the full map, so the student can match it), the student's on its own depth map.

### Decisions with evidence

| Decision | Evidence |
|---|---|
| per-world scene geometry through MuJoCo Warp's batched model fields (geom size / position / bounding box / radius per world) on mocap bodies (table, 7 obstacle slots, walls) | one compiled model for every scene; physics, contacts and the ray-traced ZED render all read the per-world fields: the bottle rests at each world's table height to 0.1 mm. (A first probe with sunk overlapping mocap slabs also worked: 0.1 mm z error, 0 table-floor contacts) |
| table height 0.42–0.55 m (plan: 0.42–0.58), held-out heights 0.40 and 0.57 m (bottle 5–10 cm from the edge) | the grasp band exists for 0.40–0.60 m (FK), but the forearm's lowest point stays at 0.549–0.554 m for every grasp pitch, 0.15–0.28 m inward of the TCP, and strikes the table edge when the bottle stands deep. Expert, 64 layouts per cell: 64/64 at every depth 0.05–0.20 m for 0.40–0.55; 0.56: 57/64 at depth 0.15–0.20; 0.58: 63 / 45 / 0 of 64 at depth 0.05–0.10 / 0.10–0.15 / 0.15–0.20; 0.60: 59 / 15 / 0 |
| route planner: 2.5-D depth map (5 cm cells, 9.6 m, in the odometry frame of the episode start), planner cells 15 cm, 8-connected value iteration on the GPU, replanned every 5 ticks per world (staggered), carrot 0.4 m along the optimal path | GPU value iteration (6 discs + table): 64 × 64 @ 15 cm, 205 worlds 16 ms, 1024 worlds 452 ms; 200 × 200 @ 5 cm 2.3 s / 12.6 s. Staggering keeps the cost at ~16 ms per tick. The same torch code runs on the robot (n = 1, CPU) |
| no corner cutting + pure pursuit along the optimal cell path | the first carrot (descending the bilinear cost-to-go) stalled and flipped between blocked cells; after the fix the full-map expert reached the bottle 128/128 (0 collisions, 0 timeouts) |
| teacher / expert route on the **seen** obstacles (teacher map: ZED depth placed with the true pose), not the full map | a student cannot know unseen obstacles (imitation gap, ADVISOR); the seen-only expert loses almost nothing: 508–511/512 per family vs 511–512 with the full map |
| 60 s episodes (45 s before) | seen-only expert at 45 s: 22/512 timeouts in the dense family (6–9 m detours; 6 of them also time out with the full map) |
| no "shadow fill" (planner treating never-observed cells next to occupied ones as occupied) | tried at 0.25 m against the seen-only expert's 7 arm contacts / 4608 episodes: contacts 6, but table collisions 1 → 10 (the floor hidden behind a table top is where far-side pre-dock points lie) and heading error +6°. Mechanism of the remaining contacts (traces): the robot enters cells that are blocked in truth but free in the depth map, beside faces of tall obstacles the ZED never saw |
| student sensing (`cmrl/gensense.py`, shared with the robot runtime): bottle from the detector mask + depth, table height from the depth points 6–35 cm around the bottle (no nominal height), its own map from depth + wheel-odometry / gyro pose, local table edge and normal from the map, pre-dock point and route from its own planner, 40 × 40 egocentric map crop (0.1 m cells) | perception check along expert trajectories (96 episodes per family, nominal camera, `docs/results/gen/perception_nominal.json`): map recall within 1 m of the path 0.86–0.97, precision 0.87–0.93; table normal error median 3.4–4.6° far (p90 14–40°), 1.6–2.9° in the gray zone; table height error median 0–7 mm; pre-dock point error median 67–94 mm far, 43–62 mm gray; bottle track error median 4–9 mm far, 1–2 mm gray / near |
| privileged teacher observation: the earlier state with the table features replaced by the local edge point and outward normal at the bottle, the 4 nearest **seen** obstacles / walls (footprint rectangle, height, tall flag), and the route (carrot in the base frame + cost-to-go) | the previous phase: a teacher without the route did not converge (0.59), with it 0.98 |
| teacher recipe unchanged (TD3 + HER + demonstrations + Q-filtered BC, `two_gated`, 15 M steps, 65 536 training layouts, validation 256 layouts seed 777); stop rule 0.90 validation success | BC-only check: 198/256 with 0 collisions |
| students: DAgger from the teacher (β 1 → 0 over the first 20 %), 12 M steps (plan: 15 M), camera DR during training, bank of 32 768 layouts; checkpoint = best validation score = reached-near rate − collision rate | measured speed of the student environment: 480 ms per step at 1024 worlds (2.1 k steps/s), so 12 M ≈ 2–2.5 h per student |

### Protocol

* **Test**: 512 layouts per family, seed 2026, the same layouts for every policy (paired), nominal ZED unless the row
  says "camera DR". Validation during training: 256 layouts, seed 777 (never used for test numbers). Wilson 95 % CIs;
  differences between two policies on the same layouts: exact McNemar on the per-episode outcomes.
* **Navigation measures (primary)**: reached the near zone; obstacle / wall contacts; table collisions; heading error
  in the far zone (angle between the base's motion and the direction to the full-knowledge planner's carrot) and the
  share of "wrong-way" steps (> 45°); route efficiency (shortest route on the true geometry + pre-dock leg / driven
  path, episodes that reached the near zone); progress (share of the start's cost-to-go removed); camera-first share
  of the driven distance. **Secondary**: success (grasp + 2 s hold), zone discipline, motion quality
  (`cmrl/motion_quality.py`, the earlier phases' definitions and references; the score never contains success).
* **Contact diagnosis**: every first obstacle / wall contact is classified at the step it happens: zone, whether the
  obstacle had been in the ZED view before, base or arm, commanded motion (camera-first / bumper-first / turning),
  tall or low, wall or obstacle (`obstacle_hits` in each result file).
* **Depth safety stop** (separate row "+stop", never mixed into the student's own numbers): in the far zone, a
  camera-first command is zeroed when ≥ 3 valid depth points (arm points removed) lie in the base-frame corridor
  0–0.25 m ahead of the footprint, within the footprint width + 2 cm, between the floor margin and the robot height.
  Parameters fixed before any evaluation.
* **Old export zero-shot** (`old:fwd2_vis_gated_s1`): the previous phase's camera student with its own perception
  (square-table assumptions) on the new scenes, as the "before" row.

### Files

```
configs/gen.yaml            every switch of this phase: tables, obstacle catalogue, rooms, starts, map / planner, families
cmrl/gen.py                 layout sampling, families, geometry helpers
cmrl/genenv.py              GenEnv: per-world scene geometry (MuJoCo Warp batched fields), teacher map, route, sensing
cmrl/genmap.py              2.5-D depth map + GPU value-iteration planner + carrot (shared with the robot runtime)
cmrl/gensense.py            student sensing (detector mask + depth -> bottle, table height / edge, own map, route)
cmrl/student.py --gen       DAgger students (gmap_gated main, gnoroute_gated, gold_gated, gmap_mono)
cmrl/gen_evaluate.py        test evaluation (9 families, paired, navigation measures, contact diagnosis, MQ, +stop)
cmrl/gen_report.py          docs/results/gen/results.md / .json / learning_curves.png
cmrl/gen_video.py           captioned videos (top-down path + ZED depth + the policy's own map)
cmrl/gen_render.py          offscreen renderer for generalisation scenes (LayoutApplier, GenRenderer)
cmrl/play.py --gen          live viewer on test layouts of any family
cmrl/gen_perception_check.py perception check along expert trajectories (perception_nominal.json)
deploy/export_gen_policy.py export + closed-loop verification (verify.json, verify_flip.json)
deploy/cmrl_gen_runtime.py  robot runtime (n = 1, CPU): sensing, map, planner, policy
scripts/gen_chain.sh        first fixed chain (teacher -> students), replaced by the queue after the teacher started
scripts/gen_queue.sh        one-GPU-job-at-a-time queue (runs/gen_queue.txt, log runs/gen_queue.log)
scripts/gen_gpu_wait.sh     queue step: wait for a free GPU; scripts/gen_eval_last_if_differs.sh: test the final checkpoint too
```

### Methods tried after the first main student (each reported, including the failures)

The first main student (`gen_gmap_gated_s1`, 12 M steps) reached the near zone in 96.4 % of the held-out episodes
against 99.7 % for the seen-only expert. Per the plan ("if the main student navigates much worse than the expert,
diagnose and try other methods"):

1. **Diagnosis of its failures** (per-step traces and re-simulation of failed test episodes, throw-away scripts):
   * many failures are marginal: 14 of 24 re-simulated GPU failures and 10 of 14 "close but not docked" failures
     re-simulated on the CPU succeed (GPU simulation with another world count or the CPU is not bit-identical);
   * "frozen" (17 episodes): perception fine, the route carrot beside / behind the robot, the student outputs v ≈ 0,
     w ≈ 0 although the teacher's label in the same states is a consistent turn (w ≈ −0.95): an imitation error on
     rare states;
   * "wrong way / long detour" and "close but not docked": the student's own map and route differ from the
     teacher's (an obstacle face not yet seen), or the student's local table normal is 20–49° off, so its pre-dock
     point is 0.4–0.9 m off and it oscillates near the table; slow final approaches after long detours.
2. **Continued DAgger** (`gen_gmap_gated_s1c`: +6 M steps from the main checkpoint, lr 1e-4 decaying to 1e-5, β = 0)
   and **failure-weighted layouts + error-prioritised samples** (`gen_gmap_gated_s1p`: the same + prioritised level
   replay 0.5 + loss-prioritised sampling of the DAgger buffer 0.5). A first smoke test collapsed (validation success
   247 → 103 / 256 after 0.2 M steps): all worlds start together, so the first buffer holds only early-episode states;
   fixed with `update_after` (600 iterations of data collection before the first update). Result on the paired test
   (4608 episodes): **both worse than the main student** (reached 4365 and 4325 vs 4452, McNemar p < 1e-4; success
   3785 and 3822 vs 4170). The main checkpoint was the best of 12 validation points at the end of the learning-rate
   decay; the checkpoints chosen for the fine-tunes were mid-run (validation picks among noisy 256-episode scores).
   Their **final** checkpoints (end of the learning-rate decay) were tested too: `s1p@last` stays clearly worse
   (reached 4228, success 3848; PLR + prioritised samples rejected). `s1c@last` reaches the near zone slightly more
   often than the main student (4484 vs 4452; 123 vs 91 discordant episodes, p = 0.034 before correcting for the four
   alternative checkpoints tested, ≈ 0.14 after) with fewer long detours (72 vs 105) and contacts (14 vs 20, not
   significant), but grasps less at the held-out heights (h040 success 443 → 419, h057 441 → 402, p = 0.001); total
   success is equal (4152 vs 4170, p = 0.51). The main student stays `gen_gmap_gated_s1` (fixed before the test;
   choosing among five checkpoints by test results would be selection on the test set), and `s1c@last` is a row of
   the results. Lesson: the 256-layout validation score does not rank checkpoints reliably (s1c's validation pick
   reached 119 fewer episodes than its final checkpoint); the final, learning-rate-decayed checkpoint is the safer
   choice, so seed 2 and the baselines are evaluated at both checkpoints when they differ.
3. **Camera DR** (the camera noise of the earlier phases): the main student lost 10–25 percentage points of reached-near rate (train 98.6 → 88.3 %, dense 92.8 → 67.8 %), mostly by
   **freezing at the start** (35–93 of 512 episodes per family, 235 of 2048). CPU traces: in every frozen episode the bottle
   tracker never acquires the bottle; a bottle 1.5–2.5 m away is about 2 pixels wide in the 160 × 90 depth image,
   nearly all depth-edge pixels, and with edge dropout up to 80 % + bottle holes up to 40 % only 0–4 valid pixels
   remain (6 needed). The environment, like the robot runtime, holds the robot until the first detection. **Fix
   (perception, no retraining)**: `configs/gen.yaml perception.bottle_accum_frames` — until the first detection, the
   bottle points of the last 10 frames are pooled (the robot stands still, so they coincide). CPU check on 32 dense
   layouts under DR: frozen 10 → 0, reached 16 → 23. On the paired DR test (train, dense, far, shapes; 2048 episodes): reached the near zone 80.2 % → 90.9 %
   (1642 → 1861; 261 vs 42 discordant episodes, p < 1e-4), frozen starts 235 → 33; per family train 452 → 488,
   dense 347 → 412, far 404 → 475, shapes 439 → 486. Obstacle contacts 22 → 32: 7 in episodes that used to stand
   still and now drive; in the other episodes 14 new and 11 gone (p ≈ 0.7, episode-level variability). Nominal camera (all 9 families): 4441 vs 4452 reached (p = 0.38), so the pool does no harm when
   the bottle is seen at once. Adopted for the deployed export (`--acc`, written into `policy.json`); training and
   the plain result rows stay "as trained" (`bottle_accum_frames: 0`), the "+acc" rows show the switch.

### Export and closed-loop verification

`deploy/export_gen_policy.py gen_gmap_gated_s1 --acc` writes `exports/gen_gmap_gated_s1/`: the TorchScript actor,
`policy.json` (gates, perception with `bottle_accum_frames` = 10, map / planner settings, kinematics, Kobuki mount)
and copies of `perception.py`, `genmap.py`, `gensense.py` (the same code as the simulator's student sensing), the
runtime `cmrl_gen_runtime.py` (n = 1, CPU) and the supervisor. The verification drives 16 test layouts twice on
the GPU simulator: once with the in-simulator policy, once with the exported runtime fed the simulated sensor
messages (depth, bottle mask, joint states, wheel odometry) and its commands sent back.

| check | simulator | exported runtime | inputs differing by > 0.1 (share of ticks) |
|---|---|---|---|
| normal mount (`verify.json`) | 15 / 16 | 15 / 16 | 0.8 % (max 1.43, table normal) |
| flipped Kobuki mount (`verify_flip.json`, `kobuki_mount.flip`) | 14 / 16 | 14 / 16 | 6.9 % (one episode) |
| export without the acquisition pool, normal mount | 15 / 16 | 15 / 16 | 0.8 % (max 1.40) |

The rare large differences are all in the local table normal and what follows from it (pre-dock point, route,
action). They are not caused by the pool (same without it) and not by a porting error: with the simulator on the
CPU (Warp CPU kernels) the runtime reproduces the simulator's inputs to 1.3e-6 on every one of 13 181 ticks
(48 layouts, both mounts; same map cells, table-height estimates and local-normal sums). With the simulator on the
GPU, floating-point differences occasionally flip a discrete decision (a map cell at the hit threshold, the table
band, the normalised local-normal sum when it is small) and the two estimates part for a while. The robot runs the
CPU path, so it will see this kind of variation; success in closed loop is unchanged in every check
(earlier runs of the same checks: 14 vs 15 and 15 vs 15).

### Results (test seed 2026, 512 layouts per family, 9 families = 4608 paired episodes, nominal camera)

All figures are computed from the result files by `cmrl.gen_report` (`docs/results/gen/results.md`, Summary
table and per-family tables).

| policy | families | reached near zone | held-out pooled [95 % CI] | obstacle / wall contacts | table coll. | heading err. (deg) | wrong-way | long detours | success | reached vs main (row / main only, p) |
|---|---|---|---|---|---|---|---|---|---|---|
| expert, full map (privileged) | 9 | 100.0% (4606/4608) | 100.0% [99.8-100.0] | 0 | 1 | 11.5 | 4.7% | - | 99.9% | 155 / 1, p=3.4e-45 |
| expert, seen obstacles only (privileged) | 9 | 99.7% (4593/4608) | 99.7% [99.5-99.8] | 9 | 2 | 14.6 | 6.7% | - | 99.6% | 153 / 12, p=2.6e-32 |
| teacher (privileged state + route on the seen-obstacle map) | 9 | 99.5% (4586/4608) | 99.5% [99.2-99.7] | 8 | 7 | 12.9 | 5.2% | 10 | 89.0% | 152 / 18, p=1.3e-27 |
| **main student, seed 1** (depth + map + route, two models + gates) | 9 | 96.6% (4452/4608) | 96.4% [95.7-96.9] | 20 | 40 | 18.8 | 8.7% | 105 | 90.5% | (main) |
| main student, seed 2 | 9 | 95.9% (4419/4608) | 95.8% [95.1-96.3] | 17 | 45 | 18.2 | 8.0% | 92 | 89.3% | 130 / 163, p=0.061 |
| main student s1 + bottle-acquisition pool (perception switch, no retraining) | 9 | 96.4% (4441/4608) | 96.0% [95.4-96.6] | 22 | 40 | 18.6 | 8.5% | 108 | 90.3% | 59 / 70, p=0.38 |
| ablation: map crop, no route | 9 | 85.1% (3920/4608) | 84.4% [83.3-85.5] | 42 | 116 | 31.2 | 17.8% | 308 | 79.4% | 96 / 628, p=1.3e-96 |
| previous single-frame design, retrained on the new scenes | 9 | 64.3% (2962/4608) | 63.2% [61.7-64.6] | 230 | 275 | 39.3 | 26.6% | 381 | 59.6% | 66 / 1556, p < 1e-300 |
| one network (map + route, no gates) | 9 | 96.4% (4443/4608) | 96.1% [95.5-96.7] | 18 | 66 | 18.5 | 8.4% | 104 | 87.4% | 130 / 139, p=0.63 |
| previous export fwd2_vis_gated_s1, zero-shot | 9 | 12.2% (563/4608) | 12.0% [11.0-13.0] | 189 | 589 | 59.7 | 47.8% | 493 | 3.8% | 12 / 3901, p < 1e-300 |

* **The main student heads the right way and reaches the bottle almost as often as the privileged policies**:
  96.6 % of all episodes (held-out families pooled 96.4 %, 95 % CI 95.7–96.9) against 99.5 % for the teacher and
  99.7 % for the seen-only expert; 20 obstacle / wall contacts in 4608 episodes (teacher 8, expert 9); mean heading
  error 18.8° (teacher 12.9°), wrong-way steps 8.7 % (5.2 %), route efficiency 1.12 (teacher 1.11), camera-first
  99.9 % of the driven distance. Per family 475–507 of 512; the hardest held-out families are dense (475), desk (484)
  and h057 (485).
* **It reproduces with a second seed**: seed 2 95.9 % (held-out 95.8 %), 17 contacts; paired difference to seed 1
  not significant (130 vs 163 discordant episodes, p = 0.06).
* **The route is what makes the student steer around obstacles**: the same student without the route input
  (map crop only) reaches 85.1 % (final checkpoint 86.8 %), heading error 31.2°, wrong-way 17.8 %, 42 contacts,
  308 long detours (main 105); worst in the dense family (355 vs 475 of 512).
* **The previous phase's single-frame design fails here even when retrained on the new scenes** with the same
  teacher and steps: 64.3 %, 230 contacts, every one with an obstacle the ZED had seen before (the previous phase's
  failure: it sees the obstacle but does not steer around it); the previous export zero-shot reaches 12.2 %.
* **Two models + gates vs one network**: the single-network student (`gmap_mono`, same inputs, no gates)
  navigates as well (96.4 % reached, 18 contacts, heading 18.5°; paired p = 0.63) but grasps less: success 87.4 %
  vs 90.5 % (p = 4e-7), bottle knocked over or tipped 246 times vs 49, mostly at the unseen heights (h057 success
  332 vs 441). The route decides the navigation; the gates keep the grasp stable, as in the earlier phases.
* **Grasp (secondary)**: success 90.5 % (teacher 89.0 %, seed 2 89.3 %); lowest at the held-out heights (h040 443,
  h057 441 of 512) and the desk (420). The teacher itself is weak at h040 (348 of 512); the students learned a
  better grasp there than their teacher, seed 1 more than seed 2 (375).
* **Contacts of the main student** (20): all in the far zone, all with an obstacle the ZED had seen, 19 with tall
  obstacles, 19 by the stowed arm, all while driving camera-first: the arm sweeps the side of a tall obstacle that the
  map holds only partly. The depth safety stop (separate row) gives 16 contacts (n.s.) at 96.3 % reached.
* **Camera domain randomisation** (train, dense, far, shapes; 2048 episodes): 80.2 % without the acquisition pool
  (frozen starts), 90.9 % with it; seed 2 with the pool 88.4 %.

### Videos (`docs/media/gen/`, rendered on the CPU; top view + ZED depth + the student's own map)

* Main student, successes: `gen_gmap_gated_s1_train_ep0.mp4`, `_ho_dense_ep1.mp4`, `_ho_far_ep1.mp4`,
  `_ho_shapes_ep0.mp4`, `_ho_desk_ep0.mp4`, `_ho_narrow_ep0.mp4`.
* Main student, a reproducible failure: `gen_gmap_gated_s1_ho_shapes_ep63.mp4` (timeout: its local table normal is
  20–49° off, so the pre-dock point is wrong and it circles near the table).
* The same dense layout 1 for every policy: main (success), `gen_teacher_s1_ho_dense_ep1.mp4` (success),
  `expert_ho_dense_ep1.mp4` (success), `gen_gnoroute_gated_s1_ho_dense_ep1.mp4` (no route: success),
  `gen_gold_gated_s1_ho_dense_ep1.mp4` (single-frame: drives off, times out 2 m from the bottle; its map panel is
  drawn for comparison but is not an input of that policy), `old_fwd2_vis_gated_s1_ho_dense_ep1.mp4` (previous
  export: obstacle contact).
* Picked GPU-test failures of the main student (dense 0, 18, 52) succeeded when re-simulated on the CPU, so no video
  of them is shown (marginal failures, see above).

### Deviations from the plan (each with its reason)

* Table height 0.42–0.55 m instead of 0.42–0.58 m, and a held-out 0.57 m family with the bottle 5–10 cm from the
  edge: the forearm strikes the table edge above ~0.55 m when the bottle stands deep (expert table above).
* Episodes 60 s instead of 45 s (seen-only expert timeouts in dense rooms at 45 s).
* Students 12 M environment steps instead of 15 M (measured speed: 2.1 k steps/s at 1024 worlds).
* Shadow fill in the planner tried and rejected (table collisions 1 → 10).
* A one-GPU-job queue (`scripts/gen_queue.sh`) replaced the fixed chain after the teacher started, so jobs could be
  reordered; another session's hardware jobs shared the GPU for a while, so every GPU line waits for a free GPU
  (`scripts/gen_gpu_wait.sh`). A power-off at 04:50 on 2026-12-14 killed the no-route baseline at 2.5 M steps; it
  was retrained from scratch.
* Two fine-tuning methods were added (continued DAgger; failure-weighted layouts + error-prioritised samples), both
  rejected; the final checkpoints of seed 2 and the baselines were also tested when they differ from the
  validation pick (only the no-route baseline's did).
* The bottle-acquisition pool was added after the camera-DR test showed frozen starts; it is a perception switch
  (`perception.bottle_accum_frames`, 0 by default), used by the export, not retrained.
* The per-factor camera-DR ablation was dropped once the CPU traces showed the mechanism (no bottle acquisition).

### Limitations

* All results are in simulation. The ZED model, the bottle detector mask and wheel odometry are simulated; the
  export is verified against the simulator, not on the robot.
* Grasp success is lowest at the held-out table heights (h040, h057) and depends on the seed there; the teacher
  itself is weak at 0.40 m.
* The remaining contacts are the stowed arm touching the unseen side of tall obstacles; the depth map cannot hold
  faces the ZED never saw. The depth safety stop lowers them only slightly (20 → 16, not significant).
* Under camera DR, even with the pool, 9–12 % of the DR episodes (seed 1 / seed 2) do not reach the bottle against
  3–4 % at the nominal camera.
* Many single failures are marginal: GPU vs CPU arithmetic or another world count changes their outcome, so
  per-episode differences between rows of a few episodes are noise; the paired McNemar tests account for that.
