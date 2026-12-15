# T10.4: Stage B manager, seed 0, 10 M control steps (`stage_b`)

Trained at **98894a1** (`configs/train/stage_b.yaml`, unchanged after the
pilot, `results/pilots_b/NOTES.md`) on the TMU server, 14 envs, 2026-12-02
00:05-00:56 server time (51 min, ~680 manager steps/s = ~3,400 control
steps/s). Temperature in the XTU screenshots: 57-65 C at 105-125 W. Worker:
`runs/stage_a_v2_seed0` (last), frozen. Run: `runs/stage_b_seed0` (git-ignored;
copies in `~/TMU-share/runs/` and on the server). Console log: `stage_b_s0.out`.

Evaluated on the laptop at 89bcf46 (code identical to 98894a1). Methods
`manager` and `scripted` are in `levels_stage_b_seed0.csv` / `speed_stage_b_seed0.csv`;
`policy` (the same worker on fixed trot) and `baseline` (the v2 prior) are the
rows of `results/stage_a_v2/*_stage_a_v2_seed0.csv`: same seeds, same code.

**Summary.** The manager is clearly better than every fixed-gait worker on
flat ground (tracking error and energy both roughly halved, no falls). Its
apparent 0 % falls on stairs is **not** a skill: from stairs level 3 up it
stops at the foot of the stairs. The cause is in the reward (below), and
`configs/train/stage_b_task.yaml` (edd993d) is the fix being tested.

## Curves (`curves.png`, x axis in manager steps; tenths of the run)

| | 1st | 2nd | 3rd | 4th | 5th | 6th-10th |
|---|---|---|---|---|---|---|
| rung | 0.7 | 3.0 | 5.6 | 8.3 | 11.1 | 12 |
| command factor | 0.4 | 0.4 | 0.4 | 0.47 | 0.86 | 1.0 |
| terrain level | 2.1 | 2.4 | 1.8 | 1.3 | 0.45 | 0.20-0.26 |
| fall rate | 0.01 | 0.01 | 0.15 | 0.15 | 0.21 | 0.17-0.22 |
| velocity RMSE | 0.17 | 0.16 | 0.16 | 0.17 | 0.27 | 0.28-0.30 |
| cost of transport | 4.0 | 3.4 | 3.3 | 3.1 | 2.7 | 2.8-3.1 |
| approx_kl | 0.024 | 0.023 | 0.022 | 0.021 | 0.019 | 0.018-0.020 |

- Rung 12 (all terrains, all gaits, full command width) at 959 k manager
  steps (4.8 M control); the second half is at the top rung and flat.
- On the top rung the training fall rate is ~0.18, against ~0.6 for the
  Stage A worker on the same rung under its random subgoals
  (`results/stage_a_v2/NOTES.md`), and the terrain level holds at ~0.25
  instead of ~0.04.
- Stable: approx_kl 0.018-0.024, explained variance ~0.82, action std
  0.36 -> 0.32.

## Levels sweep (0.5 m/s, 20 episodes per cell)

Fall rate, all six levels pooled:

| | flat | rough | slope | stairs | steps | stones | all but stones |
|---|---|---|---|---|---|---|---|
| baseline (v2 prior, trot) | 0 | 0 | 0.008 | 0.400 | 0.083 | 0.983 | 0.118 |
| policy (worker, fixed trot) | 0 | 0 | 0 | 0.258 | 0.100 | 1.000 | 0.086 |
| scripted (worker, random subgoals) | 0.15 | 0.10 | 0.092 | 0.550 | 0.267 | 1.000 | 0.248 |
| pilot manager (3 M) | 0 | 0 | 0 | 0.125 | 0.067 | 0.983 | 0.046 |
| **manager** | 0 | 0 | 0 | **0** | **0.058** | 1.000 | **0.014** |

Paired exact McNemar on falls, manager vs fixed trot: stairs 31 vs 0, steps 7
vs 2 (p = 0.18), all terrains but stones 38 vs 2 (p < 1e-8). Manager vs
scripted: 118 vs 1.

Tracking error (RMSE, episodes without a fall; paired on episodes where both
survived, the share where the manager is lower):

| | flat | rough | slope | stairs | steps |
|---|---|---|---|---|---|
| policy (fixed trot) | 0.147 | 0.150 | 0.176 | 0.304 | 0.212 |
| manager | **0.106** | **0.108** | **0.125** | 0.397 | 0.292 |
| manager lower, paired | 100 % | 100 % | 82 % | 16 % | 47 % |

### Stairs: the manager stops, it does not climb

| stairs level | 1 | 3 | 4 | 5 |
|---|---|---|---|---|
| net displacement in 20 s, fixed trot | 5.4 m | 5.0 m | 3.7 m | 2.2 m |
| net displacement in 20 s, manager | 5.5 m | 2.2 m | **0.6 m** | **0.9 m** |
| mean pitch, fixed trot / manager | 1.8 / 1.3 deg | 4.2 / 1.3 | 6.0 / 0.7 | 8.9 / 1.0 |
| episodes reaching the terrain edge (crossed), fixed trot / manager, of 20 | 18 / 13 | 14 / 0 | 8 / 0 | 1 / 0 |

From level 3 up the manager walks two steps (one stair run is 30 cm) and then
stands at the foot of the stairs for the rest of the episode: all 60 of its
L3-L5 episodes time out at 20 s, pitch stays near 1 degree. The fixed-trot
worker climbs (pitch 6-9 degrees) and falls in 20-80 % of episodes. On steps
the same shows at higher levels (net 2.6 m at L4-L5 vs 3.0-4.2 m). Reaching
the edge of the 12 m terrain (out of bounds = crossed): stairs fixed trot 79
of 120 episodes, manager 35; steps 86 vs 57.

**Why** (`stairs_reward_terms.py`, `stairs_reward_terms.csv`: 10 episodes per
level, every reward term the manager is trained on). Per second on stairs L4:

| term | stopped (manager) | climbing (fixed trot) |
|---|---|---|
| lin_vel_tracking + ang_vel_tracking | +1.17 | +1.08 |
| alive | +0.50 | +0.50 |
| stumble | -0.32 | -0.37 |
| joint_limits | -0.02 | -0.38 |
| ang_vel_xy + lin_vel_z | -0.03 | -0.42 |
| joint_accel + torque + energy + foot_slip + orientation | -0.07 | -0.24 |
| collision + termination | 0 | -0.08 |
| **total** | **+1.21** | **+0.04** |

Climbing loses ~1.3 reward/s to the worker's motion-shaping terms; falling
costs 0.05/s. Climbing stairs *requires* vertical body speed (`lin_vel_z`),
pitch rate (`ang_vel_xy`), large knee angles (`joint_limits`) and toe contact
with stair edges (`stumble`), so for the manager these terms penalise the task.
The design (PROJECT_GUIDE section 9, Phase 2) keeps only "tracking, energy,
orientation, collision, termination and alive" for the manager; T9 zeroed only
the three worker-only terms, so the other ten stayed on. `stage_b_task.yaml`
(edd993d) zeroes them; its run `stage_b_task` seed 0 started 2026-12-02 01:12
server time.

## Speed sweep (flat, 0.2-1.0 m/s, 10 episodes per cell)

| | falls | RMSE | CoT |
|---|---|---|---|
| baseline (v2 prior, 4 gaits) | 0.071 | 0.506 | 3.12 |
| policy (worker, 4 fixed gaits) | 0.012 | 0.281 | 2.51 |
| scripted (worker, random subgoals) | 0.100 | 0.308 | 2.63 |
| **manager** | **0** | **0.130** | **1.35** |

Per speed the manager has the lowest RMSE (0.068 at 0.2 m/s to 0.219 at
1.0) and the lowest cost of transport (1.2-1.8) of every method and every
fixed gait. It trots at every speed and raises frequency (3.11 -> 3.31 Hz)
and stride (0.98 -> 1.02) with the command.

## What it chooses (`gait_usage_stage_b.png`, `.csv`)

- **Gait: trot everywhere** except stones (pace 2-11 %, gallop ~1 %). The
  pilot's walk on stairs L5 is gone; with the stall there is nothing to walk
  on.
- **Swing height rises with slope steepness**: 4.8 cm on flat and rough, 5.1
  -> 6.2 cm from slope L0 to L4. On stairs 6.7 cm at L0, falling with level
  as the stall sets in.
- **Stride shortens with difficulty**: 1.0 on flat and rough, 0.97 -> 0.88 on
  slope L0-L5, 0.84 -> 0.70 on stairs, 0.75-0.81 on stones.
- **Body height at the bottom of its range (-5 cm) everywhere**: the action
  saturates. Frequency 3.15-3.25 Hz (3.47 on stones).

## T10 check (HRL >= worker-only on falls and RMSE on most terrains; choices differ by terrain)

| | result |
|---|---|
| falls | **pass**: equal or lower on every terrain (stairs 0 vs 0.26, steps 0.06 vs 0.10; stones 1.0 for both) |
| RMSE | flat, rough, slope better (0.106-0.125 vs 0.147-0.176); stairs and steps worse (it slows or stops); 3 of 5 |
| choices differ by terrain | stride and swing height yes; gait only on stones; body height no (saturated) |

Verdict: **the letter of the check passes, the stairs part does not stand
up**: 0 % stairs falls comes from not climbing. Before T11 the task-reward
run (`stage_b_task`) decides whether the manager can learn to climb when the
reward stops penalising it. Flat-ground results (tracking and energy) are
solid and stand on their own.

## Reproduce

    python scripts/train.py --config configs/train/stage_b.yaml --seed 0 --envs 14
    python scripts/compare_runs.py curves runs/pilot_b_seed0 runs/stage_b_seed0 --out results/stage_b
    python scripts/eval_sweep.py levels --manager runs/stage_b_seed0 --methods manager scripted \
        --workers 14 --out results/stage_b/levels_stage_b_seed0.csv
    python scripts/eval_sweep.py speed --manager runs/stage_b_seed0 --methods manager scripted \
        --episodes 10 --workers 14 --out results/stage_b/speed_stage_b_seed0.csv
    python scripts/compare_runs.py gaits results/stage_b/levels_stage_b_seed0.csv \
        --method manager --out results/stage_b/gait_usage_stage_b.png
    python results/stage_b/stairs_reward_terms.py results/stage_b/stairs_reward_terms.csv
