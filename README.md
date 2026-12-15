# Hierarchical Residual Reinforcement Learning for Quadruped Locomotion on Uneven Terrain

**A gait-parameter manager over a residual joint policy over an analytic trajectory generator: Unitree A1 in PyBullet, trained on CPUs.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Simulator: PyBullet](https://img.shields.io/badge/simulator-PyBullet-orange)
![Hardware: CPU only](https://img.shields.io/badge/training-CPU%20only-lightgrey)

This repository contains the code, configurations, evaluation data and analysis scripts for the paper

> **What does a learned gait-parameter manager add? A controlled simulation study of hierarchical residual reinforcement learning for quadruped locomotion.**
> Amirhosein Zarabadipour and Majid Sadedel, Tarbiat Modares University. *Manuscript in preparation.*

Trained policies for all 49 runs are attached to the [releases](../../releases) of this repository.

| Rough ground | Steps | Stairs | Stepping stones (fails) |
|:---:|:---:|:---:|:---:|
| ![](media/manager_rough.gif) | ![](media/manager_steps.gif) | ![](media/manager_stairs.gif) | ![](media/manager_stones.gif) |

*The manager + worker hierarchy (seed 0) at terrain level 3. The caption shows the gait parameters the manager chooses in real time.*

**Video:** [two-minute overview](media/supplementary_video.mp4) (six terrains, the energy term in the manager's reward, the end-to-end baseline, and the failure cases). All evaluation clips are in [`media/videos/`](media/videos).

---

## What this is

A quadruped controller with three layers, each running at its own rate:

![architecture](media/architecture.png)

| Layer | Rate | What it does | Learned? |
|---|---|---|---|
| **Manager** | 10 Hz | chooses the gait and six gait parameters (frequency, swing height, stride, body height, stance width) from a height scan of the terrain ahead | yes, Stage B |
| **Worker** | 50 Hz | adds a residual of at most 0.25 rad per joint to the trajectory generator's reference | yes, Stage A |
| **Trajectory generator** | 50 Hz | gait clock, Raibert foot placement, swing arc, analytic inverse kinematics | no |
| **Joint PD + physics** | 500 Hz | `tau = kp (q* - q) - kd dq` on the Unitree A1 model in PyBullet | no |

Training is staged: the worker learns first against randomly sampled subgoals (Stage A, 15 M steps). It is then frozen while the manager learns (Stage B, 10 M steps). An optional Stage C fine-tunes the worker under the frozen manager. Everything runs on CPUs; one Stage A run takes about 1.6 h with 14 processes on a 24-core desktop CPU.

## Main findings

From a controlled matrix of 15 conditions × 3 seeds (45 training runs), plus 2 more seeds for the main comparison, all evaluated by the same scripts with seed-level statistics:

- **The manager makes its worker safer and cheaper.** Relative to the same worker on a mid-range trot, falls drop from 7.9 % to 3.2 % of the episodes (paired *p* < 0.001, 5 seeds), mostly through caution on high stairs, and the mechanical cost of transport drops from 2.62 to 1.99 (−24 %, *p* = 0.002), over all terrains except stepping stones. It pays for this with fewer far-edge crossings (0.68 vs 0.77).
- **But the manager is mainly a gait tuner, not an adaptive controller.** The same worker with one fixed subgoal, equal to its manager's average choice, keeps most of both gains (falls 0.031 vs 0.032 for the manager, cost of transport 1.94 vs 1.99). Not any constant gait does: the gait library's preset trot has the same cost of transport (1.99) but falls in 0.068 of the episodes. A blinded manager keeps the gains on average, although individual managers use their terrain view on stairs, each in its own way.
- **Beyond its default weight, the energy penalty works only where the gait parameters are chosen** (exploratory comparisons). Raising its weight from 1× to 20× in the manager's reward lowers the cost of transport by a further 36 % (2.06 → 1.31), at a cost in tracking and stair climbing. In the worker's reward the default weight helps (18 % below no penalty), but more brings no further reduction in the cost of transport, even at 50×.
- **The manager almost always trots,** the gait its worker executes best.
- **The trajectory generator is worth keeping.** Our end-to-end baseline (no generator, 50 M steps) uses about 3× the energy (cost of transport 7.42 vs 2.58). Fine-tuning the worker under the manager brings no benefit of practical size.
- **Limits:** no controller crosses stepping stones, or climbs stairs higher than about 9 cm within 20 s.

<p align="center"><img src="paper/figures/fig_energy.png" width="95%"></p>

*Cost of transport against the weight of the energy penalty, in the worker's reward (blue) and in the manager's reward (orange). Dots are seeds.*

## Installation

Linux, macOS or Windows; Python ≥ 3.10; no GPU.

```bash
git clone https://github.com/amirh8951/hierarchical-rl-quadruped-locomotion.git
cd hierarchical-rl-quadruped-locomotion
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build of PyTorch
pip install -r requirements.txt -r requirements-train.txt
python scripts/doctor.py          # checks this machine: dependencies, robot model, a headless step
python -m pytest tests/ -q        # the test suite (a few minutes)
```

`requirements-video.txt` (Pillow, plus the `ffmpeg` binary) is only needed to record videos.

## Quick start

```bash
# The trajectory generator alone, open loop: walk, trot, pace, gallop on flat ground
python scripts/play_gait.py --all
python scripts/play_gait.py --gait trot --render

# Download the trained policies (release asset) and unpack them into runs/matrix/
# then evaluate the manager over its worker, or the worker alone:
python scripts/evaluate.py --run runs/matrix/stage_a_seed0 --gait trot --terrain stairs
python scripts/eval_sweep.py levels --manager runs/matrix/stage_b_task_seed0 --episodes 20

# Record a captioned video of the manager on every terrain
python scripts/record.py --manager runs/matrix/stage_b_task_seed0 --terrain all --levels 1,3,5
```

## Training

```bash
# Stage A: the worker (15 M steps)
python scripts/train.py --config configs/train/stage_a.yaml --seed 0 --envs 14 --out runs/matrix

# Stage B: the manager over the frozen worker of the same seed (10 M steps)
python scripts/train.py --config configs/train/stage_b_task.yaml --seed 0 --envs 14 --out runs/matrix \
    --set worker_run=runs/matrix/stage_a_seed0

# Stage C (optional): fine-tune the worker under the frozen manager (5 M steps)
python scripts/train.py --config configs/train/stage_c.yaml --seed 0 --envs 14 --out runs/matrix \
    --set manager_run=runs/matrix/stage_b_task_seed0 --set init_run=runs/matrix/stage_a_seed0

# The whole matrix of the paper (15 conditions x 3 seeds), one run at a time, resumable
python scripts/matrix.py --out runs/matrix --envs 14 --dry-run     # print the queue
python scripts/matrix.py --out runs/matrix --envs 14
```

Every run writes `config.resolved.yaml`, the model and its normalisation statistics, a per-episode log and TensorBoard curves to `runs/matrix/<condition>_seed<k>/`, and records the git commit it was trained from. `--resume` is always safe to pass. `approx_kl` (target 0.02) is the first number to check in a new run.

## Reproducing the paper

All evaluation data are in `results/`, so the numbers and figures can be regenerated without training or simulating anything:

```bash
python results/matrix/analyze.py          # per-run and per-condition tables from the evaluation CSVs
python paper/scripts/paper_stats.py       # every number in the paper -> paper/generated/
python paper/scripts/paper_figures.py     # every figure in the paper -> paper/figures/
python paper/scripts/check_claims.py      # tests the paper's qualitative statements against those numbers
```

To regenerate the evaluation data from the trained policies:

```bash
python scripts/eval_matrix.py --matrix runs/matrix --out results/matrix/eval                   # terrain and speed sweeps
python experiments/2026-12_t12/exit_side.py --terrains flat rough slope stairs steps stones --out results/matrix/exit_side.csv
python experiments/2026-12_t12/heading_hold.py --gain 0.5 --out-dir results/matrix/eval_hold    # terrain sweep with heading hold
python experiments/2026-12_paper/robustness.py --out-dir results/paper/robustness               # disturbance tests
python experiments/2026-12_paper/ablations.py record                                             # each manager's average subgoal (non-test episodes)
python experiments/2026-12_paper/ablations.py fixedmgr fixedmgr20 preset blindstrict flatscan noisy fixedspeed
```

Each of these starts many worker processes by default (14, or the number of CPU cores minus a few); each needs about 0.5 GB of memory, so on a machine with 16 GB or less pass `--workers 8` or fewer.

**Evaluation protocol.** Deterministic policies, randomisation off, the same episode seeds for every controller, 0.5 m/s forward for 20 s, six terrains × six levels × 20 episodes. Crossing is scored by the *far* edge, and the main results use a *heading hold* (yaw-rate command = clip(0.5 × heading error, ±1 rad/s), as in legged_gym). Without these, a policy that drifts out through the side of the terrain, or turns round on the stairs, counts as a success. The seed is the unit of analysis: paired *t*-tests between a manager and the worker it was trained on, Welch tests otherwise; because every controller runs the same seeded episodes, individual policies are also compared episode by episode (exact McNemar tests). See `results/matrix/NOTES.md`.

## Repository layout

```
quadruped/            the package
  robot/              A1 model (PyBullet handle, analytic kinematics), PD control
  gait/               gait library, gait clock, swing curves, Raibert placement, trajectory generator, gait blending
  envs/               terrains, height scanners, observations, rewards (20 terms), curricula, randomisation,
                      WorkerEnv (Stage A), ManagerEnv (Stage B), ManagedWorkerEnv (Stage C)
  rl/                 configuration loader, vectorised envs, PPO callbacks (adaptive LR, curricula), checkpoints
configs/              robot constants (configs/robot/a1.yaml) and one YAML file per training condition
assets/a1/            the repaired A1 URDF and meshes (BSD-3, Unitree Robotics)
scripts/              train, evaluate, sweeps, matrix runner, video recording, diagnostics
experiments/          evaluation-only scripts added during the study (exit side, heading hold, robustness)
results/matrix/       evaluation CSVs of all runs, analysis and figure scripts, NOTES.md (results in detail)
results/paper/        robustness-test CSVs
results/stage_b*/     the single-seed manager runs that motivated the task-level manager reward
paper/scripts/        scripts that compute every number and figure of the paper
tests/                pytest suite
media/                videos and animations
```

## Trained policies

The [release](../../releases) contains one folder per run (`<condition>_seed<k>/`) with `last_model.zip` (Stable-Baselines3 PPO), `last_vecnormalize.pkl` (observation statistics; a policy loaded without them behaves like noise), `config.resolved.yaml` and the commit hash. Unpack into `runs/matrix/` and use the commands above.

## The robot model

`assets/a1/` is derived from Unitree's A1 description in [unitree_ros](https://github.com/unitreerobotics/unitree_ros) (BSD-3-Clause, see `assets/a1/LICENSE.unitree`). `scripts/prepare_assets.py` documents the repairs: mesh paths made relative, inertial data added for five links that had none (PyBullet would otherwise give the robot 18.7 kg instead of 13.7 kg), and the phantom root link removed.

## Citation

If you use this code or data, please cite the paper (citation details will be updated when it is published):

```bibtex
@unpublished{zarabadipour2026hierarchical,
  author = {Zarabadipour, Amirhosein and Sadedel, Majid},
  title  = {What does a learned gait-parameter manager add? A controlled simulation study of hierarchical residual reinforcement learning for quadruped locomotion},
  note   = {Manuscript in preparation},
  year   = {2026}
}
```

## Acknowledgements

The experiments were trained on a computer provided by the Department of Mechanical Engineering, Tarbiat Modares University. The simulation uses [PyBullet](https://pybullet.org) and the learning uses [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

## License

Code: [MIT](LICENSE). Robot model in `assets/a1/`: BSD-3-Clause, Unitree Robotics.
