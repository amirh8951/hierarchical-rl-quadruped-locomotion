"""Saving and restoring a run, completely.

A checkpoint that cannot resume is a checkpoint that has to start over, and
cluster jobs get pre-empted. Three things have to travel together:

1. **The policy weights** — obvious.
2. **The observation and reward normaliser.** ``VecNormalize`` keeps running
   means and variances that the policy's inputs were scaled by. Restore the
   weights without them and the policy loads cleanly, runs, and behaves like
   noise — the worst failure mode, because nothing errors.
3. **The step count**, so a resumed run's TensorBoard curves continue rather
   than restart at zero and overlay themselves.

The curricula are deliberately *not* checkpointed per-environment. They live
inside worker processes that a resume recreates from scratch, and a terrain
level earned by a worker that no longer exists is not meaningful. What is
preserved is the global reward ramp, which is a function of total steps and so
recovers automatically from the step count.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

MODEL = "{tag}_model.zip"
VECNORM = "{tag}_vecnormalize.pkl"
META = "{tag}_meta.json"


def save_run(model, save_dir: Path, tag: str, num_timesteps: int) -> Path:
    """Write policy + normaliser + step count under ``save_dir``."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model.save(save_dir / MODEL.format(tag=tag))

    env = model.get_vec_normalize_env()
    if env is not None:
        env.save(str(save_dir / VECNORM.format(tag=tag)))

    (save_dir / META.format(tag=tag)).write_text(json.dumps({
        "num_timesteps": int(num_timesteps),
        "tag": tag,
    }, indent=2))
    return save_dir / MODEL.format(tag=tag)


def checkpoint_exists(save_dir: Path, tag: str = "last") -> bool:
    return (Path(save_dir) / MODEL.format(tag=tag)).is_file()


def load_meta(save_dir: Path, tag: str = "last") -> dict[str, Any]:
    path = Path(save_dir) / META.format(tag=tag)
    return json.loads(path.read_text()) if path.is_file() else {}


def load_run(save_dir: Path, vec_env, tag: str = "last", device: str = "cpu"):
    """Restore ``(model, steps_already_done)``, normaliser included.

    ``vec_env`` is wrapped in the *saved* ``VecNormalize`` statistics rather than
    the freshly-constructed ones, which is the whole point.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize

    save_dir = Path(save_dir)
    norm_path = save_dir / VECNORM.format(tag=tag)
    if norm_path.is_file():
        inner = vec_env.venv if isinstance(vec_env, VecNormalize) else vec_env
        vec_env = VecNormalize.load(str(norm_path), inner)
        vec_env.training = True

    model = PPO.load(save_dir / MODEL.format(tag=tag), env=vec_env, device=device)
    return model, int(load_meta(save_dir, tag).get("num_timesteps", 0))


def load_policy(save_dir: Path, tag: str = "best", device: str = "cpu"):
    """Load a policy for evaluation, with its normaliser, without an env.

    Returns ``(model, vecnormalize_path_or_None)``. The caller wraps its own
    evaluation env with the normaliser and **must** set ``training=False`` and
    ``norm_reward=False`` — leaving them on lets evaluation keep updating the
    statistics, so the measurement changes what it is measuring.
    """
    from stable_baselines3 import PPO

    save_dir = Path(save_dir)
    tag = tag if checkpoint_exists(save_dir, tag) else "last"
    model = PPO.load(save_dir / MODEL.format(tag=tag), device=device)
    norm = save_dir / VECNORM.format(tag=tag)
    return model, (norm if norm.is_file() else None)
