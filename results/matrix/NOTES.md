# T12/T13: the experiment matrix, 15 conditions x 3 seeds

Trained on the TMU server (Intel i9-14900K, Windows, 14 envs, one run at a
time) by `scripts/matrix.py` at commit **73f48b2**, from 2026-12-05 00:04
server time. Every run records its commit in `runs/matrix/<run>/git.txt`.
Evaluated on the laptop by `scripts/eval_matrix.py` (14 workers), reduced by
`analyze.py` (seed-level tables) and drawn by `figures.py` (300 dpi).

    .venv/bin/python scripts/eval_matrix.py --matrix runs/matrix --out results/matrix/eval
    .venv/bin/python results/matrix/analyze.py      # per_seed.csv, per_condition.csv
    .venv/bin/python results/matrix/figures.py      # figures/*.png|pdf

## What was run

| condition | what it changes (vs `stage_a`) | steps | answers |
|---|---|---|---|
| `stage_a` | reference worker (Stage A, all gaits, all terrains, curricula on) | 15 M | E1, E2, E3 (1x), the hierarchy's worker |
| `stage_b_task` | the manager over the frozen `stage_a` worker of the **same seed** | 10 M | main result |
| `stage_c` | the `stage_a` worker fine-tuned under the frozen `stage_b_task` manager of the same seed | 5 M | Stage C (extra experiment) |
| `e1_worker_only` | residual over one fixed subgoal: nominal trot, never resampled | 15 M | E1 |
| `e1_end_to_end` | no trajectory generator, `action_scale 1.0`; reward without `residual_magnitude` and `contact_schedule`, `feet_air_time` 1.5 | 50 M | E1 |
| `e2_no_curriculum` | terrain curriculum off | 15 M | E2 (Q1) |
| `e2_no_difficulty_curriculum` | difficulty ladder off (full task from step 0) | 15 M | E2 (Q1) |
| `e3_energy_{0,0p5,2,10,50}x` | worker energy weight 0, 0.5, 2, 10, 50 x 2e-4 | 15 M | E3 (Q2) |
| `stage_b_task_energy{0,5,20}x` | manager energy weight 0, 5, 20 x 2e-4 | 10 M | Q2 |

The TG-only arm (`prior`) is evaluated, not trained. Seeds 0, 1, 2 for every
condition. Each hierarchy run uses the `stage_a` run of its own seed (and
`stage_c` the `stage_b_task` run of its own seed), so a seed is one complete,
independent pipeline.

## Evaluation

The same two sweeps for every run (`scripts/eval_sweep.py`, seeds 1000+,
deterministic policy, noise and randomization off):

- **levels**: 0.5 m/s forward, 20 s; flat (20 episodes) and five terrains x six
  levels x 20 episodes = 620 episodes per run.
- **speed**: flat, 0.2 / 0.35 / 0.5 / 0.65 / 0.8 / 1.0 m/s, 10 episodes each;
  a worker alone with each of its four gaits, a manager with its own choice.

A worker alone is scored on trot (its fixed gait in the levels sweep); a
manager on what it chooses. `e1_end_to_end` is evaluated without the TG and
with `action_scale 1.0` (its training setup); `stage_c` as the manager over the
fine-tuned worker.

The unit is the seed: each run is reduced to one number per metric (its mean
over the episodes), and a condition is the mean of its 3 seeds with a t-based
95 % interval (t = 4.30). Falls, crossing and tracking leave out stones (every
controller falls there); cost of transport (CoT = E / (m g d)) and power use
only episodes without a fall.

## A measurement correction found during T12

The first tables scored crossing as *crossed*: the episode ended with
`out_of_bounds`, i.e. the robot left the arena by **any** edge. The videos of
the no-terrain-curriculum workers (deliverables/videos/6_matrix_baselines)
showed why that is wrong: the command is "0.5 m/s forward, yaw rate 0" in the
robot's own frame and nothing holds the heading, so a policy with a small
turning bias drifts out by the side, or turns round and walks down the stairs
(the stairs descend behind the start), and still counts as crossed.

Two fixes, both evaluation-only (no run was retrained, the original CSVs in
`eval/` are unchanged):

- `exit_side.csv` (`experiments/2026-12_t12/exit_side.py`) replays every
  levels episode (same seeds; path lengths match `eval/` to 0.0 m) and records
  the edge. **crossed_fwd** = left by the far (+x) edge.
- `eval_hold/` (`experiments/2026-12_t12/heading_hold.py`) is the levels sweep
  with a **heading hold**: yaw-rate command = clip(0.5 x heading error, +-1)
  rad/s, legged_gym's `heading_command` gain, not tuned on these results.
  Training samples yaw rates in [-1, 1] rad/s and random headings, so every
  worker has learned to follow one. With gain 0 the script reproduces `eval/`
  exactly. **progress** = final x, at most the 5 m to the edge (negative =
  ended behind the start).

The heading-hold sweep is the fair test of crossing terrain; the open-loop
sweep is kept because heading drift is itself a result. A P-controller leaves a
steady error when the bias is large: `e2_no_curriculum` seed 1 still ends 52 deg
off course with the hold and leaves by the side.

| condition (3 seeds) | crossed (any edge) | crossed_fwd | straightness, flat | crossed_fwd, heading hold |
|---|---|---|---|---|
| prior alone (1 run) | 0.77 | 0.72 | 0.98 | 0.72 |
| worker `stage_a` | 0.80 | 0.32 | 0.91 | 0.76 |
| manager `stage_b_task` | 0.74 | 0.59 | 0.97 | 0.70 |
| manager + `stage_c` worker | 0.76 | 0.68 | 0.99 | 0.72 |
| `e2_no_curriculum` | 0.15 | 0.01 | 0.23 | 0.46 |

All but stones (every controller falls there). The reference worker leaves by
the +y side in 660 of 1197 exits: a steady turn to the left. Its straightness
0.91 hides a heading change of up to ~85 deg over the episode
(chord/arc = 0.91 for an 86 deg arc).

## Results (all 45 runs)

Numbers are seed means (3 seeds) with t-based 95 % intervals; comparisons of
the hierarchy against its own worker are **paired by seed** (each seed is one
pipeline), the others Welch tests on 3 vs 3. With 3 seeds an interval is wide:
"not significant" here often means "not measurable with 3 seeds".

### Main result: manager + worker (Stage B) vs the worker alone

Heading hold, all terrains but stones:

| metric | worker `stage_a` | manager `stage_b_task` | paired difference | p |
|---|---|---|---|---|
| fall rate | 0.077 | 0.027 | -0.050 +- 0.020 | 0.008 |
| falls, stairs L3-5 | 0.41 | 0.05 | -0.36 +- 0.25 | 0.025 |
| reached the edge ahead | 0.76 | 0.70 | -0.06 +- 0.16 | 0.25 |
| progress (m) | 4.00 | 3.79 | -0.21 +- 0.46 | 0.19 |
| cost of transport | 2.58 | 2.06 | -0.52 +- 0.47 | 0.041 |
| power, no hold (W) | 155 | 98 | -58 +- 41 | 0.026 |
| velocity RMSE (m/s) | 0.209 | 0.238 | +0.029 +- 0.049 | 0.13 |

The manager falls about 65 % less and uses about 20 % less energy per metre;
the small losses in crossing, progress and tracking are within the seed spread.
Without the heading hold it also drifts much less (crossed_fwd 0.59 vs 0.32,
straightness 0.97 vs 0.91): the manager closes the loop that the worker alone
leaves open.

Stairs, heading hold, per level (60 episodes per cell, 3 seeds pooled):

| level (rise) | worker: ahead / falls | manager: ahead / falls |
|---|---|---|
| 0 (5 cm) | 1.00 / 0 | 0.98 / 0 |
| 1 (7 cm) | 0.98 / 0 | 0.32 / 0 |
| 2 (9 cm) | 0.28 / 0 | 0 / 0 |
| 3 (11 cm) | 0 / 0.07 | 0 / 0 |
| 4 (13 cm) | 0 / 0.43 | 0 / 0 |
| 5 (15 cm) | 0 / 0.73 | 0 / 0.15 |

Two strategies: the worker pushes on and climbs further on L1-L2 but falls on
L4-L5; the manager slows to ~0.2 m/s and stops falling but does not get up the
L2+ stairs within 20 s. **No controller climbs L3-L5 stairs**: they end behind
the start (progress -0.2 to -1.4 m), mostly while standing, i.e. they slide
back down the staircase. The manager always chooses trot (gait switches ~0):
it is a gait-*parameter* controller, not a gait selector.

### Stage C (extra experiment): fine-tuning the worker under the manager

Paired against Stage B (heading hold): falls 0.022 vs 0.027 (-0.005 +- 0.003,
p = 0.02, small in absolute terms); crossing ahead 0.72 vs 0.70, progress 3.92
vs 3.79, CoT 2.21 vs 2.06, RMSE 0.213 vs 0.238, all p > 0.24. Stairs L3-5
progress -0.25 vs -0.64 m. **Stage C is not measurably better than Stage B**,
which is why Stage B is the main result.

### E1: what each layer adds

| controller (heading hold) | falls | stairs falls | ahead | stairs ahead | steps ahead | CoT |
|---|---|---|---|---|---|---|
| prior alone (TG, 1 run) | 0.104 | 0.33 | 0.72 | 0.31 | 0.65 | 2.94 |
| worker, fixed trot (`e1_worker_only`) | 0.081 | 0.23 | 0.79 | 0.43 | 0.76 | 2.97 |
| worker, all gaits (`stage_a`) | 0.077 | 0.21 | 0.76 | 0.38 | 0.78 | 2.58 |
| manager + worker (`stage_b_task`) | 0.027 | 0.03 | 0.70 | 0.22 | 0.58 | 2.06 |
| end-to-end, no TG (`e1_end_to_end`) | 0.147 | 0.32 | 0.61 | 0.03 | 0.45 | 7.42 |

The residual worker makes the prior safer and better on stairs and steps; the
manager makes it much safer and cheaper. Training the worker over all gaits
(`stage_a`) gives a cheaper trot than training on trot alone (CoT 2.58 vs
2.97 with the hold, 2.47 vs 2.85 without).

End-to-end, 3 seeds: after 50 M steps (the worker had 15 M) all three seeds
cost about 3x the energy (CoT 8.4 / 7.4 / 6.5 vs 2.6 with the hold, p = 0.012;
power 420 / 442 / 401 W vs 155 W without, p = 0.001), track worse (RMSE 0.31 vs
0.21, p = 0.012) and reach the edge ahead less (0.61 vs 0.76, p = 0.007; steps
0.45 vs 0.78, p = 0.006). Falls split the seeds: seeds 0 and 1 fall about as
often as the worker (0.076 / 0.062 vs 0.077), seed 2 four times as often (0.30;
stairs 0.72, steps 0.53), so the mean 0.147 is not separable from the worker
(p = 0.46). In the speed sweep none falls; they draw 320-440 W (seed 0),
340-590 W (seed 1) and 270-430 W (seed 2) from 0.2 to 1.0 m/s, and seeds 0
and 1 overshoot slow commands (0.31 / 0.41 m/s at 0.2; seed 2 0.23). Without
the hold seeds 0 and 2 walk straight (0.99 / 1.00) and seed 1 circles (0.03).

No seed found a reliable way up the stairs. Seeds 0 and 1 avoid them: they
turn and walk sideways along the steps. With the hold, seed 0 ends 13-53 deg
off course and 1.6-4.5 m to the side, and 18 of 20 episodes at 11 cm leave by
the side edge; seed 1 turns 60-90 deg and leaves by the side edge in every
episode at L0-L3. Seed 2 tries to climb: it reaches the top of the 5 cm stairs
in 60 % of episodes (and falls in 35 %), then tips over in 95-100 % of the
episodes at 7 and 9 cm, after about 5 s and 1 m. On the 5 cm stairs the
reference worker and the main manager reach the top in 98-100 % of episodes.
On stones no seed crosses: they hardly leave the start pad (final x about
0.1 m), so they fall less than the controllers with the TG (0.55 / 0 / 0.11).
Training ended with episode fall rates of about 0.2 / 0.1 / 0.3, the same
order as in the evaluation. Videos:
`deliverables/videos/6_matrix_baselines/e1_end_to_end_seed{0,1,2}/`.

### E2 (Q1): do the curricula matter?

- **No terrain curriculum** (difficulty sampled uniformly from the start):
  falls are unchanged (0.086 vs 0.077, p = 0.44), but the workers drift badly
  without the hold (flat straightness 0.23 vs 0.91, p = 0.015; one seed walks
  in circles 0.3 m from its start) and, with the hold, cross less (ahead 0.46 vs
  0.76, p = 0.14; seeds 0.70 / 0.27 / 0.40) and reach the top of the stairs less
  (0.13 vs 0.38, p = 0.053).
- **No difficulty ladder** (full task from step 0): indistinguishable from the
  reference worker on every measure (falls 0.077 vs 0.077, ahead 0.76 vs 0.76,
  all p > 0.38). Without the hold one seed circles (straightness 0.32), so its
  open-loop numbers looked worse; the hold shows that was drift.

### Q2: energy

- **Worker energy weight** (E3, 0-50 x 2e-4): a small step, then flat. Weights 0 and
  0.5x give CoT 2.95 / 2.98 (no hold), weights 1x-50x 2.47-2.70; above the default
  there is no further reduction (50x: 2.57). Spearman over the 18 runs rho = -0.56,
  p = 0.015 (correction 2026-12-15: this bullet first said "no trend"; computed by
  paper/scripts/paper_stats.py). Hold CoT 2.58-3.14; falls 0.055-0.098. Circling seeds appear at 0x, 0.5x, 2x,
  10x and 50x alike, so drift is not caused by the weight.
- **Manager energy weight** (over the same frozen workers): CoT 2.45 / 1.98 /
  1.57 / 1.24 at 0 / 1 / 5 / 20x (hold: 2.58 / 2.06 / 1.67 / 1.31); power 137 to
  56 W; falls at most 0.04. The manager lowers swing height to the 4 cm
  floor, lowers stepping frequency and shortens the stride. The cost is
  climbing: stairs reached-ahead (hold) 0.32 / 0.22 / 0.05 / 0.06, and at 20x it
  walks 16-20 % slower than commanded (at equal actual speed it still saves 31 %).
  5x saves 21 % at the commanded speed on flat, but almost never reaches the
  top of the stairs.

### Open problems

- **Stepping stones**: every controller with the TG falls in 98-100 % of episodes;
  the end-to-end policies fall less (0.55 / 0 / 0.11) only because they barely move.
- **Stairs L3-L5** (11-15 cm risers): nobody climbs them in 20 s.
- **Heading drift** of the worker alone: without a heading hold, 7 of the 24
  workers trained with the terrain curriculum (8 conditions x 3 seeds) have a
  flat straightness below 0.5, i.e. walk in circles; the reference `stage_a`
  seeds do not (0.99 / 0.80 / 0.95).

