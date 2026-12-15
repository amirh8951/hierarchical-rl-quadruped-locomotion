# T10: Stage B with the design's task-level reward (`stage_b_task`), seed 0, 10 M control steps

Trained at **edd993d** (`configs/train/stage_b_task.yaml`: `stage_b.yaml` with
the ten worker motion-shaping reward terms set to 0, leaving the design's
lin/ang velocity tracking, energy, orientation, collision, termination and
alive) on the TMU server, 14 envs, 2026-12-02 01:11-02:01 server time (50
min). Temperature in the XTU screenshots: 56-64 C. Worker:
`runs/stage_a_v2_seed0` (last), frozen. Run: `runs/stage_b_task_seed0`
(git-ignored; copies in `~/TMU-share/runs/` and on the server). Why this run
exists: `results/stage_b/NOTES.md` (the `stage_b` manager stopped at the foot
of stairs >= L3 because those ten terms penalise climbing).

Evaluated on the laptop at 606914e (environment and evaluation code unchanged
since 98894a1). `manager` rows: `levels_stage_b_task_seed0.csv`,
`speed_stage_b_task_seed0.csv`. `policy` (the frozen worker on fixed trot),
`baseline` (v2 prior): `results/stage_a_v2/`; `scripted` and the `stage_b`
manager: `results/stage_b/`. Same seeds, same code.

## Curves (`curves.png`: `stage_b` and `stage_b_task`; last 10 %)

| | stage_b | stage_b_task |
|---|---|---|
| rung | 12 | 12 (from ~1.0 M manager steps) |
| terrain level | 0.25 | **0.42** (0.68 at the end) |
| fall rate | 0.18 | 0.17 |
| velocity RMSE | 0.29 | 0.28 |
| cost of transport | 2.93 | 3.21 |
| approx_kl | 0.018 | 0.018 |

The higher terrain level is the first sign: the terrain curriculum promotes
on distance walked, and the `stage_b` manager walked less.

## Levels sweep (0.5 m/s, 20 episodes per cell)

| | falls (all but stones) | crossed the 12 m terrain | net displacement (m) | RMSE, all episodes | CoT (no fall) |
|---|---|---|---|---|---|
| baseline (v2 prior, trot) | 0.118 | 0.774 | 4.56 | 0.292 | 2.70 |
| policy (worker, fixed trot) | 0.086 | **0.850** | **5.24** | 0.249 | 2.46 |
| scripted (worker, random subgoals) | 0.248 | 0.256 | 3.56 | 0.437 | 2.59 |
| stage_b manager | **0.014** | 0.682 | 4.29 | 0.225 | **1.98** |
| **stage_b_task manager** | 0.018 | 0.778 | 4.81 | **0.195** | 2.59 |

("crossed" = the episode ended at the terrain's edge, `out_of_bounds`; all
columns over the five terrains other than stones.)

Per terrain:

| | flat | rough | slope | stairs | steps | stones |
|---|---|---|---|---|---|---|
| falls, policy | 0 | 0 | 0 | 0.258 | 0.100 | 1.000 |
| falls, stage_b_task | 0 | 0 | 0 | **0** | 0.075 | 0.967 |
| crossed, policy | 1.0 | 1.0 | 1.0 | 0.658 | 0.717 | 0 |
| crossed, stage_b_task | 1.0 | 1.0 | 0.967 | 0.542 | 0.567 | 0 |
| RMSE all episodes, policy | 0.147 | 0.150 | 0.176 | 0.463 | **0.223** | 0.452 |
| RMSE all episodes, stage_b_task | **0.102** | **0.104** | **0.123** | **0.309** | 0.262 | **0.442** |
| RMSE no fall, policy / stage_b_task | 0.147 / 0.102 | 0.150 / 0.104 | 0.176 / 0.123 | 0.304 / 0.309 | 0.212 / 0.260 | - |

Stairs per level:

| | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| falls, policy | 0 | 0 | 0 | 0.20 | 0.55 | 0.80 |
| falls, stage_b / stage_b_task | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| net displacement, policy | 6.0 | 5.5 | 5.0 | 4.9 | 4.1 | 2.0 |
| net displacement, stage_b | 5.4 | 5.4 | 3.6 | 2.1 | 0.6 | 0.9 |
| net displacement, stage_b_task | 5.9 | 6.0 | 5.7 | **4.3** | **3.1** | **2.2** |
| crossed, policy | 1.0 | 0.90 | 0.90 | 0.70 | 0.40 | 0.05 |
| crossed, stage_b_task | 1.0 | **1.00** | **0.95** | 0.15 | 0.05 | 0.10 |
| speed, policy / stage_b_task (m/s) | 0.54 / 0.48 | 0.49 / 0.46 | 0.50 / 0.43 | 0.50 / 0.26 | 0.54 / 0.26 | 0.67 / 0.22 |
| pitch, policy / stage_b_task (deg) | 1.5 / 1.2 | 1.8 / 1.3 | 2.2 / 1.4 | 4.2 / 1.3 | 6.0 / 1.5 | 8.9 / 2.2 |

- **The stall is gone.** On stairs L3-L5 the manager now climbs 2.2-4.3 m in
  20 s (stage_b: 0.6-2.1 m) and still never falls (0 of 120 stairs episodes;
  the worker on fixed trot falls in 31). It climbs slowly (0.22-0.26 m/s
  against a 0.5 m/s command) with the trunk nearly level (pitch 1.3-2.2
  degrees, fixed trot 4-9). So on L3-L4 it crosses the terrain less often
  than fixed trot within 20 s (paired: 21 crossings only by the worker, 7
  only by the manager, p = 0.013), but the worker's extra crossings come with
  its falls.
- Paired exact McNemar, manager vs fixed trot, on falls: stairs 31 vs 0
  (p = 9e-10), steps 6 vs 3 (p = 0.51), all but stones 37 vs 3 (p = 2e-8).
  On crossing, all but stones: 48 vs 12 for the worker (p = 3e-6). Against the
  `stage_b` manager on crossing: 3 vs 51 for `stage_b_task` (p = 3e-12), with
  the same falls (1 vs 3, p = 0.62).
- Steps are the weak terrain: RMSE 0.262 vs 0.223, crossing 0.57 vs 0.72.
- Energy: CoT is higher than `stage_b`'s (the torque term is off and the
  energy weight is small), still below fixed trot on flat (1.75 vs 2.02) but
  above it on stairs (4.09 vs 2.97, where it climbs slowly).

## Speed sweep (flat, 0.2-1.0 m/s, 10 episodes per cell)

| | falls | RMSE | CoT |
|---|---|---|---|
| policy (worker, 4 fixed gaits) | 0.012 | 0.281 | 2.51 |
| stage_b manager | 0 | 0.130 | 1.35 |
| **stage_b_task manager** | **0** | **0.125** | 1.93 |

RMSE 0.071 at 0.2 m/s to 0.209 at 1.0: lower than the worker's every fixed
gait and the prior at every speed (the `stage_b` manager is within 0.01 of it
at every speed). Trot at every speed, 3.37 Hz throughout.

## What it chooses (`gait_usage_stage_b_task.png`, `.csv`)

- **Gait: trot everywhere** (stones 0.1 % gallop). With this worker, trot is
  the best gait at every speed (`results/stage_a_v2/NOTES.md`: the worker's
  pace and gallop track worse than its trot), and the 0.1 switch penalty and
  the trot start make staying in trot the safe choice. The manager acts as a
  gait-*parameter* controller, not a gait selector.
- **Swing height by terrain**: 7.5 cm flat/rough; 8.5-9.2 cm on slope;
  10.3-10.4 cm on stairs L0-L2; 8.6-9.5 cm on stones; 6-7.7 cm on steps
  (lower as the steps get higher).
- **Stride shortens with difficulty**: 1.04 flat/rough, 1.02 -> 0.94 slope,
  0.99 -> 0.80 stairs, 1.04 -> 0.95 steps.
- **Frequency falls with slope steepness**: 3.34 -> 3.00 Hz from slope L0 to L5.
- **Body height**: -5 cm (range edge) everywhere except stones (-1.8 to
  -2.5 cm) and high steps (-4.6 cm).

## T10 check (HRL >= worker-only on falls and RMSE on most terrains; choices differ by terrain)

| | result |
|---|---|
| falls | **pass**: equal or lower on every terrain |
| RMSE (all episodes) | **pass**: lower on flat, rough, slope, stairs, stones; higher on steps (5 of 6) |
| choices differ by terrain | **pass for gait parameters** (swing height, stride, frequency, body height on stones), **not for the gait** (trot everywhere) |

Verdict: **T10 passed with `stage_b_task`**, which is the manager Stage C
fine-tunes under. Caveats for the thesis: one seed; slower than the worker on
hard stairs (it trades speed for never falling); no gait switching, so the
claim is "the manager tunes gait parameters per terrain", not "selects gaits";
stones unsolved by every controller. `stage_b` (the motion-shaping terms left
in) is the ablation that shows why the manager's reward must be task-level.

## Reproduce

    python scripts/train.py --config configs/train/stage_b_task.yaml --seed 0 --envs 14
    python scripts/compare_runs.py curves runs/stage_b_seed0 runs/stage_b_task_seed0 --out results/stage_b_task
    python scripts/eval_sweep.py levels --manager runs/stage_b_task_seed0 --methods manager \
        --workers 14 --out results/stage_b_task/levels_stage_b_task_seed0.csv
    python scripts/eval_sweep.py speed --manager runs/stage_b_task_seed0 --methods manager \
        --episodes 10 --workers 14 --out results/stage_b_task/speed_stage_b_task_seed0.csv
    python scripts/compare_runs.py gaits results/stage_b_task/levels_stage_b_task_seed0.csv \
        --method manager --out results/stage_b_task/gait_usage_stage_b_task.png
