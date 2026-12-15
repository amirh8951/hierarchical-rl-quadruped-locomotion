"""Train a policy. The entire interface is a config file and a seed.

    python scripts/train.py --config configs/train/stage_a.yaml --seed 0
    python scripts/train.py --config configs/train/stage_a.yaml --seed 0 --resume
    python scripts/train.py --config configs/train/stage_a.yaml --steps 200000 --smoke

Headless and non-interactive by design, because the target is a cluster node
reached over SSH with no display and no ability to answer a prompt. Everything
the run produces lands under ``runs/<name>_seed<N>/``:

    config.resolved.yaml   every setting that shaped this run, after `extends`
    git.txt                the commit the run started (and every resume) from
    last_model.zip         policy weights
    last_vecnormalize.pkl  observation/reward statistics — useless without it
    last_meta.json         step count, for resuming onto the same curves
    episodes.csv           one row per episode
    tb/                    TensorBoard event files

Resuming is the normal case, not the exception: cluster jobs get pre-empted and
laptops get closed. ``--resume`` picks up at the saved step count so the
TensorBoard curves continue instead of restarting at zero.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Must happen before NumPy or PyTorch are imported anywhere: sixteen workers
# each spawning a machine-sized thread pool is ~256 threads on 8 physical cores.
from quadruped.rl.factory import pin_threads  # noqa: E402

pin_threads(1)

import numpy as np  # noqa: E402

from quadruped.rl.callbacks import (  # noqa: E402
    AdaptiveLearningRate,
    CheckpointCallback,
    CurriculumProgressCallback,
    LocomotionMetricsCallback,
    TrainingClock,
)
from quadruped.rl.checkpoint import checkpoint_exists, load_run  # noqa: E402
from quadruped.rl.config import load_config  # noqa: E402
from quadruped.rl.factory import build_vec_env  # noqa: E402

ACTIVATIONS = {"elu": "ELU", "relu": "ReLU", "tanh": "Tanh", "gelu": "GELU"}


def parse_overrides(pairs: list[str]) -> dict:
    """``["ppo.learning_rate=1e-4"]`` -> ``{"ppo": {"learning_rate": 1e-4}}``.

    Values go through YAML so `false`, `[1,2]` and `null` parse as the types
    they look like, with one fix on top: YAML 1.1 does **not** accept `1e-4` as
    a float (it wants `1.0e-4`), so `--set ppo.learning_rate=1e-4` would silently
    arrive as the string "1e-4" and be handed to the optimiser. Anything YAML
    leaves as a string that Python can read as a number is converted.
    """
    import yaml as _yaml

    def coerce(raw: str):
        value = _yaml.safe_load(raw)
        if isinstance(value, str):
            try:
                return float(value) if any(c in value for c in ".eE") else int(value)
            except ValueError:
                return value
        return value

    out: dict = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"--set expects KEY=VALUE, got {pair!r}")
        key, raw = pair.split("=", 1)
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = coerce(raw)
    return out


def git_state(repo: Path = REPO_ROOT) -> str:
    """``<commit>`` or ``<commit>+dirty``: the code a run was trained with.

    Dirty means uncommitted changes under quadruped/, configs/ or scripts/,
    the paths that shape training. Results from different commits are not
    comparable (AGENTS.md), so every run records this. ``unknown`` without git.
    """
    import subprocess

    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "quadruped",
                                "configs", "scripts"], cwd=repo, capture_output=True,
                               text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("+dirty" if dirty else "")


def refuse_to_overwrite(run_dir: Path, resume: bool) -> str | None:
    """Why starting in ``run_dir`` must not happen, or ``None`` if it may.

    Before T7 a fresh start in an existing run directory overwrote its config
    and then its checkpoints: ``--name stage_a --seed 0`` (what AI_TASKS T7
    said to run) would have trained over ``runs/stage_a_seed0``, the only v1
    worker. AGENTS.md: never overwrite anything in ``runs/``. ``--resume``
    continues a run on purpose; anything else needs a new name.
    """
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return None
    if not resume:
        return (f"{run_dir} already exists. Never overwrite a run (AGENTS.md): "
                f"use --resume to continue it, or another --name.")
    # ``scripts/submit.sh`` always passes --resume, and its ``stage_a`` condition
    # is runs/stage_a_seed0. Every run from before commit recording (21bd26f),
    # the v1 worker included, has no git.txt: resuming one would continue it on
    # different code and overwrite its checkpoints.
    if (run_dir / "last_model.zip").is_file() and not (run_dir / "git.txt").is_file():
        return (f"{run_dir} has a checkpoint but no git.txt: it predates commit "
                f"recording, so resuming would continue it on different code and "
                f"overwrite it. Use another --name or --out.")
    return None


def build_model(cfg, vec_env, device: str = "cpu"):
    """A PPO agent configured from ``cfg.ppo``."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import get_linear_fn

    act_name = ACTIVATIONS.get(cfg.ppo.activation.lower())
    if act_name is None:
        raise KeyError(f"unknown activation {cfg.ppo.activation!r}; "
                       f"expected one of {sorted(ACTIVATIONS)}")

    arch = list(cfg.ppo.net_arch)
    policy_kwargs = dict(
        # Separate trunks for actor and critic. Sharing them saves parameters
        # and costs stability: the value function needs to represent "how bad is
        # this fall" while the policy needs "which joint next", and one shared
        # representation ends up serving neither well.
        net_arch=dict(pi=arch, vf=arch),
        activation_fn=getattr(torch.nn, act_name),
        log_std_init=cfg.ppo.log_std_init,
        ortho_init=True,
    )

    lr = cfg.ppo.learning_rate
    if cfg.ppo.lr_schedule == "linear":
        lr = get_linear_fn(cfg.ppo.learning_rate, cfg.ppo.learning_rate * 0.1, 1.0)
    elif cfg.ppo.lr_schedule != "constant":
        raise KeyError(f"lr_schedule must be 'constant' or 'linear', "
                       f"got {cfg.ppo.lr_schedule!r}")

    return PPO(
        "MlpPolicy", vec_env,
        n_steps=cfg.ppo.n_steps,
        batch_size=cfg.ppo.batch_size,
        n_epochs=cfg.ppo.n_epochs,
        learning_rate=lr,
        gamma=cfg.ppo.gamma,
        gae_lambda=cfg.ppo.gae_lambda,
        clip_range=cfg.ppo.clip_range,
        clip_range_vf=cfg.ppo.clip_range_vf,
        ent_coef=cfg.ppo.ent_coef,
        vf_coef=cfg.ppo.vf_coef,
        max_grad_norm=cfg.ppo.max_grad_norm,
        target_kl=cfg.ppo.target_kl,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(Path(cfg.run_dir) / "tb"),
        seed=cfg.seed,
        device=device,
        verbose=0,
    )


def init_from_run(cfg, vec_env, device: str = "cpu"):
    """Stage C: start from ``cfg.init_run``'s weights and normaliser, as this run.

    The PPO settings are the loaded model's (Stage A's: the same ``base.yaml``);
    the learning rate and the seed are this config's. A loaded model also
    remembers its old TensorBoard directory: left alone, the fine-tune would
    write its curves into the Stage A run, which must never change.
    """
    init = Path(cfg.resolve_run(cfg.init_run))
    model, _ = load_run(init, vec_env, cfg.init_tag, device)
    model.tensorboard_log = str(Path(cfg.run_dir) / "tb")
    model.learning_rate = cfg.ppo.learning_rate
    model._setup_lr_schedule()
    model.set_random_seed(cfg.seed)
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None,
                    help="override total_steps")
    ap.add_argument("--envs", type=int, default=None,
                    help="override the worker count")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the last checkpoint if one exists")
    ap.add_argument("--name", default=None, help="override the run name")
    ap.add_argument("--out", default=None, help="override the output directory")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    dest="overrides",
                    help="override any config key, e.g. --set ppo.learning_rate=1e-4 "
                         "--set env.terrain_curriculum=false. Repeatable.")
    ap.add_argument("--smoke", action="store_true",
                    help="short run with frequent checkpoints, to prove the "
                         "config works before spending cluster hours on it")
    args = ap.parse_args()

    cfg = load_config(args.config, seed=args.seed,
                      overrides=parse_overrides(args.overrides))
    if args.name:
        cfg.name = args.name
    if args.out:
        cfg.runtime.out_dir = args.out
    if args.steps:
        cfg.total_steps = args.steps
    if args.envs:
        cfg.runtime.n_envs = args.envs
    if args.smoke:
        cfg.total_steps = args.steps or 20_000
        cfg.runtime.save_every_steps = max(cfg.total_steps // 2, 1)

    n_envs = cfg.runtime.resolve_n_envs()
    run_dir = cfg.run_dir
    if cfg.stage.upper() == "B":
        worker = Path(cfg.manager_kwargs()["worker_run"])
        if not checkpoint_exists(worker, cfg.worker_tag) and not checkpoint_exists(worker, "last"):
            print(f"refusing to start: no Stage A checkpoint in {worker}",
                  file=sys.stderr)
            return 2
    if cfg.stage.upper() == "C":
        for what, run, tag in (("Stage B manager", cfg.manager_run, cfg.manager_tag),
                               ("Stage A worker to fine-tune", cfg.init_run, cfg.init_tag)):
            d = Path(cfg.resolve_run(run))
            if not checkpoint_exists(d, tag) and not checkpoint_exists(d, "last"):
                print(f"refusing to start: no {what} checkpoint in {d}", file=sys.stderr)
                return 2
    refusal = refuse_to_overwrite(run_dir, args.resume)
    if refusal:
        print(f"refusing to start: {refusal}", file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save()
    import datetime
    import platform

    commit = git_state()
    # Appended, not overwritten: a run resumed on another commit shows both.
    with open(run_dir / "git.txt", "a") as fh:
        fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} "
                 f"{platform.node()} {'resume' if args.resume else 'start'} {commit}\n")

    print(f"run        : {cfg.name}  seed {cfg.seed}  stage {cfg.stage}")
    print(f"commit     : {commit}")
    print(f"output     : {run_dir}")
    print(f"workers    : {n_envs}")
    sb3_total = cfg.learner_steps(cfg.total_steps)
    if cfg.stage.upper() == "B":
        print(f"worker     : {cfg.manager_kwargs()['worker_run']} ({cfg.worker_tag}), "
              f"frozen; manager every {cfg.decimation} steps")
        print(f"steps      : {cfg.total_steps:,} control = {sb3_total:,} manager steps "
              "(TensorBoard and checkpoints count manager steps)")
    elif cfg.stage.upper() == "C":
        print(f"manager    : {cfg.resolve_run(cfg.manager_run)} ({cfg.manager_tag}), "
              f"frozen; decides every {cfg.decimation} steps")
        print(f"worker     : fine-tuned from {cfg.resolve_run(cfg.init_run)} "
              f"({cfg.init_tag}), lr {cfg.ppo.learning_rate:g} "
              f"(bounds {cfg.ppo.lr_min:g}-{cfg.ppo.lr_max:g})")
        print(f"steps      : {cfg.total_steps:,}")
    else:
        print(f"steps      : {cfg.total_steps:,}")
    print(f"terrain    : {list(cfg.env.terrain_kinds)} "
          f"({cfg.env.terrain_levels} levels, curriculum "
          f"{'on' if cfg.env.terrain_curriculum else 'off'})")
    print(f"gaits      : {list(cfg.subgoal.gaits)}")
    print(f"rollout    : {cfg.ppo.n_steps} x {n_envs} = "
          f"{cfg.ppo.n_steps * n_envs:,} steps per update", flush=True)

    vec_env = build_vec_env(cfg, n_envs=n_envs, training=True)
    print(f"obs        : {vec_env.observation_space.shape[0]}   "
          f"action: {vec_env.action_space.shape[0]}", flush=True)

    # Only now, with the subprocess workers already spawned on 1 thread each
    # (pin_threads above), may the main process widen its own torch pool. The
    # PPO update runs here and nowhere else, so this is the only place more
    # threads help.
    import torch
    torch.set_num_threads(cfg.runtime.torch_threads)
    print(f"torch      : {torch.get_num_threads()} thread(s) for the PPO update",
          flush=True)

    try:
        done_steps = 0
        if args.resume and checkpoint_exists(run_dir, "last"):
            model, done_steps = load_run(run_dir, vec_env, "last", args.device)
            print(f"resumed    : from {done_steps:,} steps", flush=True)
        elif cfg.stage.upper() == "C":
            model = init_from_run(cfg, vec_env, args.device)
        else:
            model = build_model(cfg, vec_env, args.device)

        remaining = max(sb3_total - done_steps, 0)
        if remaining == 0:
            print("nothing to do — already at the step target.")
            return 0

        callbacks = [
            # First, so it sees each rollout's approx_kl before the next update
            # consumes the rate.
            AdaptiveLearningRate(target_kl=cfg.ppo.target_kl or 0.02,
                                 bounds=(cfg.ppo.lr_min, cfg.ppo.lr_max),
                                 grow_below=cfg.ppo.lr_grow_below),
            # Before the first rollout, so the reward ramp starts from the
            # run's step count (0, or the checkpoint's on a resume).
            TrainingClock(),
            LocomotionMetricsCallback(csv_path=run_dir / "episodes.csv"),
            CurriculumProgressCallback(
                every_steps=max(sb3_total // 100, 5_000)),
            CheckpointCallback(run_dir,
                               cfg.learner_steps(cfg.runtime.save_every_steps)),
        ]

        model.learn(
            total_timesteps=remaining,
            callback=callbacks,
            reset_num_timesteps=not (args.resume and done_steps > 0),
            tb_log_name="ppo",
            progress_bar=False,
        )
        print(f"\ndone — {run_dir}")
        return 0
    finally:
        vec_env.close()


if __name__ == "__main__":
    raise SystemExit(main())
