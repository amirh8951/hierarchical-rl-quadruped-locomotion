"""What gets logged, checkpointed and watched during a run.

TensorBoard's default PPO panel — reward, episode length, losses — tells you
that something is happening, not what. These callbacks add the diagnostics that
actually answer "is this working":

============================== ================================================
``episode/*``                  Cost of Transport, tracking RMSE, slip, fall rate
``reward/*``                   per-term contributions, so a curve that flattens
                               can be traced to the term responsible
``curriculum/terrain_level``   **the single most informative number.** If the
                               mean level is not rising, the policy is not
                               improving, whatever the reward is doing
``curriculum/level_hist_*``    the level histogram — a thesis figure (E2)
``curriculum/command_factor``  how far the command ranges have opened (0.4 on
                               rungs 0-8, then 0.55/0.70/0.85/1.0 on the
                               command rungs). With full commands the prior
                               survives only 0.08-0.20 per rung
                               (experiments/2026-12_t5)
``curriculum/reward_scale``    the penalty ramp (0.1 -> 1.0 over
                               ``reward_ramp_steps`` of the whole run)
``terminations/*``             why episodes end, split by reason
============================== ================================================

The termination split matters more than it sounds. "Fall rate 40%" is one story
if they are tilts and another entirely if they are out-of-bounds truncations,
and averaging them together hides which.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

#: Episode-summary keys worth a TensorBoard scalar. The rest stay in the CSV.
LOGGED_METRICS = (
    "cost_of_transport", "vel_tracking_rmse", "yaw_tracking_rmse",
    "mean_speed_ms", "path_length_m", "straightness", "slip_per_m",
    "mean_power_w", "height_std_m", "mean_abs_roll_deg", "mean_abs_pitch_deg",
    "mean_abs_torque_nm", "duration_s",
)

TERMINATION_REASONS = ("low", "tilt", "contact", "out_of_bounds", "time")


class LocomotionMetricsCallback(BaseCallback):
    """Aggregates per-episode diagnostics into TensorBoard scalars.

    Args:
        window: how many recent episodes to average. 100 is enough to be
            readable without lagging behind a curriculum promotion.
        csv_path: optional per-episode CSV. TensorBoard event files are large;
            the README's disk rules say reduce to CSV once a run finishes, and
            writing it as we go means there is nothing to reduce.
    """

    def __init__(self, window: int = 100, csv_path: Path | None = None,
                 verbose: int = 0) -> None:
        super().__init__(verbose)
        self.window = window
        self.csv_path = csv_path
        self._metrics: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self._rewards: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self._levels: deque = deque(maxlen=window)
        self._stages: deque = deque(maxlen=window)
        self._command_factors: deque = deque(maxlen=window)
        self._reward_scales: deque = deque(maxlen=window)
        self._stage_name: str = ""
        self._reasons: deque = deque(maxlen=window)
        self._n_episodes = 0
        self._csv = None

    def _on_training_start(self) -> None:
        if self.csv_path is not None:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._csv = open(self.csv_path, "a")
            if self._csv.tell() == 0:
                self._csv.write("step,episode," + ",".join(LOGGED_METRICS)
                                + ",terrain_level,reason\n")

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            summary = info.get("episode_metrics")
            if not summary:
                continue
            self._n_episodes += 1

            for key in LOGGED_METRICS:
                v = summary.get(key)
                if v is not None and np.isfinite(v):
                    self._metrics[key].append(float(v))

            for term, value in (info.get("reward_sums") or {}).items():
                self._rewards[term].append(float(value))

            level = info.get("terrain_level")
            if level is not None:
                self._levels.append(int(level))

            stage = info.get("difficulty_stage")
            if stage is not None:
                self._stages.append(int(stage))
                self._stage_name = info.get("difficulty_name", "")

            factor = info.get("command_factor")
            if factor is not None:
                self._command_factors.append(float(factor))
            scale = info.get("reward_scale")
            if scale is not None:
                self._reward_scales.append(float(scale))

            reason = info.get("termination_reason") or "time"
            self._reasons.append(reason)

            if self._csv is not None:
                row = [str(self.num_timesteps), str(self._n_episodes)]
                row += [f"{summary.get(k, float('nan')):.6g}" for k in LOGGED_METRICS]
                row += [str(level), reason]
                self._csv.write(",".join(row) + "\n")

        return True

    def _on_rollout_end(self) -> None:
        if not self._levels and not self._metrics:
            return

        for key, values in self._metrics.items():
            if values:
                self.logger.record(f"episode/{key}", float(np.mean(values)))

        for term, values in self._rewards.items():
            if values:
                self.logger.record(f"reward/{term}", float(np.mean(values)))

        if self._levels:
            levels = np.asarray(self._levels)
            self.logger.record("curriculum/terrain_level", float(levels.mean()))
            self.logger.record("curriculum/terrain_level_max", int(levels.max()))
            for lvl in range(int(levels.max()) + 1):
                self.logger.record(f"curriculum/level_hist_{lvl}",
                                   float((levels == lvl).mean()))

        if self._reasons:
            reasons = list(self._reasons)
            n = len(reasons)
            for reason in TERMINATION_REASONS:
                self.logger.record(f"terminations/{reason}",
                                   reasons.count(reason) / n)
            # A fall is low/tilt/contact. Out-of-bounds is the arena's limit,
            # not the controller's, and folding it in would corrupt the one
            # number the thesis is judged on.
            falls = sum(reasons.count(r) for r in ("low", "tilt", "contact"))
            self.logger.record("episode/fall_rate", falls / n)

        if self._stages:
            stages = np.asarray(self._stages)
            self.logger.record("curriculum/difficulty_stage", float(stages.mean()))
            self.logger.record("curriculum/difficulty_stage_max", int(stages.max()))

        if self._command_factors:
            self.logger.record("curriculum/command_factor",
                               float(np.mean(self._command_factors)))
        if self._reward_scales:
            self.logger.record("curriculum/reward_scale",
                               float(np.mean(self._reward_scales)))

        self.logger.record("episode/count", self._n_episodes)

    def _on_training_end(self) -> None:
        if self._csv is not None:
            self._csv.close()
            self._csv = None


class TrainingClock(BaseCallback):
    """Gives every worker the run's total step count, once per rollout.

    Each worker is its own process with its own env, so anything an env counts
    itself is that worker's share of the run. The reward ramp did exactly that
    until T7: ``reward_ramp_steps: 3_000_000`` meant 42 M steps with 14 workers,
    a different schedule for every worker count, and a resume restarted it at
    the bottom. Pushing ``num_timesteps`` fixes all three; on a resume
    ``num_timesteps`` is the checkpoint's step count, so the ramp continues.
    Between pushes each env counts on by one per step, at most one rollout
    (``n_steps x n_envs`` steps) behind the true count.
    """

    def _on_training_start(self) -> None:
        self._push()

    def _on_rollout_start(self) -> None:
        self._push()

    def _on_step(self) -> bool:
        return True

    def _push(self) -> None:
        self.training_env.env_method("set_training_step", int(self.model.num_timesteps))


class CurriculumProgressCallback(BaseCallback):
    """Prints a one-line progress summary on a fixed step interval.

    Cluster jobs write to a log file nobody watches live, so the line has to
    carry enough to diagnose a run after the fact from the tail alone.
    """

    def __init__(self, every_steps: int = 100_000, verbose: int = 1) -> None:
        super().__init__(verbose)
        self.every_steps = every_steps
        self._next = every_steps
        self._start_step = 0
        self._last: dict[str, float] = {}

    def _on_rollout_end(self) -> None:
        self._last = dict(getattr(self.logger, "name_to_value", {}))

    def _on_training_start(self) -> None:
        import time
        self._t0 = time.perf_counter()
        self._start_step = self.num_timesteps

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next:
            return True
        self._next += self.every_steps

        import time
        done = self.num_timesteps - self._start_step
        elapsed = max(time.perf_counter() - self._t0, 1e-9)
        rate = done / elapsed
        remaining = (self.locals.get("total_timesteps", 0) - self.num_timesteps)
        eta_h = remaining / rate / 3600 if rate > 0 else float("nan")

        # Read the snapshot taken at the last rollout end, not the live logger:
        # SB3 clears `name_to_value` after every dump, so reading it mid-rollout
        # returns an empty dict and every field prints as nan.
        def get(k, default=float("nan")):
            return self._last.get(k, default)

        # Episode reward and length come from the model's own buffer rather than
        # the logger. SB3 writes `rollout/ep_*_mean` in _dump_logs(), which runs
        # *after* _on_rollout_end, so a logger snapshot never contains them.
        buf = getattr(self.model, "ep_info_buffer", None) or []
        ep_rew = float(np.mean([e["r"] for e in buf])) if buf else float("nan")
        ep_len = float(np.mean([e["l"] for e in buf])) if buf else float("nan")

        print(
            f"{self.num_timesteps:>10,} steps | {rate:6.0f}/s | ETA {eta_h:5.1f} h "
            f"| rung {get('curriculum/difficulty_stage'):3.1f} "
            f"| level {get('curriculum/terrain_level'):4.2f} "
            f"| cmd {get('curriculum/command_factor'):4.2f} "
            f"| ep_len {ep_len:6.1f} "
            f"| rew {ep_rew:8.2f} "
            f"| CoT {get('episode/cost_of_transport'):6.2f} "
            f"| fall {get('episode/fall_rate'):4.2f}",
            flush=True,
        )
        return True


class CheckpointCallback(BaseCallback):
    """Saves the model **and** the normaliser, on a step interval.

    Saving the policy without ``VecNormalize``'s running statistics produces a
    checkpoint that loads cleanly and behaves like noise, because the
    observations it sees at evaluation are on a different scale from the ones it
    trained on. They are one artifact and are written together.

    Only ``last`` is kept, overwritten in place — the README's disk rules. A
    15 M-step run at 500 k intervals would otherwise leave 30 copies of a 20 MB
    network for no reason.
    """

    def __init__(self, save_dir: Path, every_steps: int = 500_000,
                 verbose: int = 1) -> None:
        super().__init__(verbose)
        self.save_dir = Path(save_dir)
        self.every_steps = every_steps
        self._next = every_steps

    def _on_training_start(self) -> None:
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._next += self.every_steps
            self.save("last")
        return True

    def save(self, tag: str) -> None:
        from quadruped.rl.checkpoint import save_run
        save_run(self.model, self.save_dir, tag, self.num_timesteps)
        if self.verbose:
            print(f"  checkpoint '{tag}' at {self.num_timesteps:,} steps",
                  flush=True)

    def _on_training_end(self) -> None:
        self.save("last")


class _MutableLR:
    """A picklable stand-in for a learning-rate schedule.

    Deliberately a module-level class holding one float, not a closure. SB3
    calls ``model.save()`` -> ``cloudpickle.dumps(lr_schedule)``, so a lambda
    capturing the callback would drag in ``self.model`` and the whole training
    stack with it. That is not hypothetical: it killed a run at its first
    checkpoint with ``TypeError: cannot pickle \'_thread.lock\' object``, leaving
    a zero-byte model file behind.
    """

    __slots__ = ("lr",)

    def __init__(self, lr: float) -> None:
        self.lr = float(lr)

    def __call__(self, _progress_remaining: float) -> float:
        return self.lr


class AdaptiveLearningRate(BaseCallback):
    """Move the learning rate to hold ``approx_kl`` near its target.

    PPO's trust region is enforced by the clip, but the *size* of the step it
    takes still depends on the learning rate against whatever the advantage
    magnitudes happen to be. Those magnitudes are not constant here: the reward
    curriculum ramps penalties in over the first few million steps, and when it
    completes the landscape sharpens. Measured on a fixed 3e-4:

        approx_kl   648k:0.021  1290k:0.023  2573k:0.058     (ramp incomplete)
                   3214k:0.369  3856k:0.422  4497k:0.916     (ramp at full)

    Healthy for 2.5 M steps, then 45x its target -- and episode length collapsed
    from 903 to 285 behind it. ``target_kl`` alone cannot fix this: SB3 checks it
    *after* a minibatch, so it aborts the rest of an epoch that has already done
    the damage.

    This is ``legged_gym``'s scheme (Rudin et al.): shrink the rate when the
    policy moved too far last update, grow it when it barely moved. It is
    feedback on the thing that actually matters rather than a schedule guessed
    in advance.
    """

    def __init__(self, target_kl: float = 0.02, factor: float = 1.5,
                 bounds: tuple[float, float] = (1e-5, 1e-2),
                 grow_below: float = 0.5,
                 verbose: int = 0) -> None:
        super().__init__(verbose)
        if not 0.0 < grow_below < 2.0:
            raise ValueError(f"grow_below must be in (0, 2), got {grow_below}")
        if not 0.0 < bounds[0] <= bounds[1]:
            raise ValueError(f"bounds must satisfy 0 < lo <= hi, got {bounds}")
        self.target_kl = float(target_kl)
        self.factor = float(factor)
        self.lo, self.hi = bounds
        self.grow_below = float(grow_below)
        self._schedule: _MutableLR | None = None

    def _on_training_start(self) -> None:
        # Read the rate the model was built with, then take over the schedule.
        # SB3 calls `lr_schedule(progress_remaining)` inside every
        # `_update_learning_rate`, so replacing it is the only way to steer a
        # rate that survives the next update.
        # Clamped now, not only after the first update: the first rollout has
        # no approx_kl yet, so it would otherwise train at the model's own rate
        # even when the bounds say otherwise (a Stage C fine-tune pinned at
        # 3e-5 would take its first step at the loaded Stage A model's 3e-4).
        lr0 = float(self.model.lr_schedule(1.0))
        self._schedule = _MutableLR(min(max(lr0, self.lo), self.hi))
        self.model.lr_schedule = self._schedule

    @property
    def _lr(self) -> float | None:
        return None if self._schedule is None else self._schedule.lr

    def _on_rollout_end(self) -> None:
        if self._schedule is None:
            return
        kl = getattr(self.logger, "name_to_value", {}).get("train/approx_kl")
        if kl is None:
            return

        # Asymmetric on purpose: a KL blow-up destroys a policy in one update,
        # while a KL that is too small only wastes samples. Come down fast, go
        # back up slowly.
        lr = self._schedule.lr
        if kl > self.target_kl * 2.0:
            lr = lr / self.factor
        elif kl < self.target_kl * self.grow_below:
            lr = lr * (1.0 + (self.factor - 1.0) * 0.5)
        # Clamp every update, so a raised lr_min also lifts a resumed run's rate.
        self._schedule.lr = min(max(lr, self.lo), self.hi)

        self.logger.record("train/learning_rate_adaptive", lr)

    def _on_step(self) -> bool:
        return True
