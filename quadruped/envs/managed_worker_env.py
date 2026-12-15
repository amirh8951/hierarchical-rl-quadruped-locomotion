"""Stage C: the worker trains again, under subgoals from the FROZEN Stage B manager.

Stage A trained the worker under random subgoals (the scripted sampler). Stage
B trained a manager over that worker, frozen. Stage C (AI_TASKS T11) turns it
around: the manager is frozen, and the worker is fine-tuned on the subgoals
the manager actually chooses, so it can specialise on what it will be asked
to do.

What changes from Stage A
-------------------------
Only where the subgoal comes from. Every ``decimation`` control steps (5 x 20
ms = the manager's 10 Hz) the frozen manager looks at its own observation
(``MANAGER_DEFAULT``, built from the same ``ObsContext`` as the worker's) and
its action becomes the subgoal, through the same mapping Stage B used
(:func:`~quadruped.envs.manager_env.action_to_subgoal`). Everything else is
``WorkerEnv``: the worker's observation, action, and its full Stage A reward
(including the worker-only terms, since it is the worker that learns).

The timing is Stage B's exactly: the manager decides at reset (from the reset
state) and after every ``decimation``-th step, and its choice takes effect on
the next step. An episode never asks the manager after it has ended.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable

import numpy as np

from quadruped.envs.base_env import EnvConfig
from quadruped.envs.manager_env import (
    N_MANAGER_ACTIONS,
    FrozenPolicy,
    action_to_subgoal,
    allowed_gaits,
    start_subgoal,
)
from quadruped.envs.observations import MANAGER_DEFAULT, ObservationBuilder
from quadruped.envs.worker_env import SubgoalRanges, WorkerEnv


class ManagedWorkerEnv(WorkerEnv):
    """A ``WorkerEnv`` whose subgoal comes from a frozen manager (Stage C).

    Args:
        cfg: the worker's env settings (its Stage A ones). ``use_base_scan`` is
            forced on: the manager's observation needs the base scan.
        subgoal_ranges: the ranges the manager's action maps onto (the worker's
            Stage A ``subgoal`` section, which Stage B used too).
        manager_run: the Stage B run directory to freeze.
        manager_tag: its checkpoint tag.
        decimation: control steps per manager decision (Stage B's, 5).
        manager_observations: the manager's observation terms (Stage B's).
        manager: instead of ``manager_run``, any callable ``obs -> action`` with
            ``N_MANAGER_ACTIONS`` outputs (for tests). Exactly one of the two.
    """

    def __init__(
        self,
        cfg: EnvConfig | None = None,
        subgoal_ranges: SubgoalRanges | None = None,
        manager_run: str | Path | None = None,
        manager_tag: str = "last",
        decimation: int = 5,
        manager_observations: tuple[str, ...] = MANAGER_DEFAULT,
        render_mode: str | None = None,
        manager: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        if (manager_run is None) == (manager is None):
            raise ValueError("give exactly one of manager_run and manager")
        if int(decimation) < 1:
            raise ValueError(f"decimation must be >= 1, got {decimation}")
        cfg = cfg if cfg is not None else EnvConfig()
        super().__init__(dataclasses.replace(cfg, use_base_scan=True),
                         subgoal_ranges=subgoal_ranges, render_mode=render_mode)
        self.decimation = int(decimation)
        self.manager = manager if manager is not None else FrozenPolicy(manager_run,
                                                                        manager_tag)
        self.manager_obs = ObservationBuilder(manager_observations,
                                              noise=self.cfg.obs_noise)
        expected = getattr(self.manager, "obs_dim", None)
        if expected is not None and expected != self.manager_obs.dim:
            raise ValueError(
                f"the manager was trained on {expected}-number observations but "
                f"manager_observations gives {self.manager_obs.dim}")
        acts = getattr(self.manager, "act_dim", N_MANAGER_ACTIONS)
        if acts != N_MANAGER_ACTIONS:
            raise ValueError(f"a manager has {N_MANAGER_ACTIONS} actions, this "
                             f"policy has {acts}: is manager_run a Stage B run?")

        # The manager's sensor noise has its own stream, so the worker env's
        # random stream (terrain, commands, spawn) is untouched by it.
        self._manager_seeds: np.random.Generator | None = None
        self._steps_in_block = 0
        self._gait_switches = 0
        self._manager_decisions = 0

    # ------------------------------------------------------------- the manager --
    def allowed_gaits(self) -> tuple[str, ...]:
        return allowed_gaits(self.difficulty.stage.gaits, self._subgoal_ranges)

    def manager_observation(self) -> np.ndarray:
        obs = self.manager_obs.build(self.obs_context())
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    def _decide(self) -> None:
        """Ask the manager for the next subgoal, from the state as it is now."""
        action = self.manager(self.manager_observation())
        subgoal = action_to_subgoal(action, self.allowed_gaits(),
                                    self._subgoal_ranges, self.rcfg)
        if subgoal.gait.name != self.external_subgoal.gait.name:
            self._gait_switches += 1
        self.external_subgoal = subgoal
        self._manager_decisions += 1

    # --------------------------------------------------------------- gym API --
    def reset(self, *, seed: int | None = None,
              options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None or self._manager_seeds is None:
            self._manager_seeds = np.random.default_rng(
                None if seed is None else np.random.SeedSequence(seed, spawn_key=(2,)))
        self.manager_obs.rng = np.random.default_rng(
            int(self._manager_seeds.integers(0, 2**63 - 1)))
        # As Stage B: the reset itself runs under a nominal trot ...
        self.external_subgoal = start_subgoal(self.allowed_gaits(), self.rcfg)
        obs, info = super().reset(seed=seed, options=options)
        self._steps_in_block = 0
        self._gait_switches = 0
        self._manager_decisions = 0
        # ... and the manager's first choice applies from the first step.
        self._decide()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._steps_in_block += 1
        if self._steps_in_block >= self.decimation and not (terminated or truncated):
            self._steps_in_block = 0
            self._decide()
        info["gait"] = self._subgoal.gait.name
        if terminated or truncated:
            info["gait_switches"] = self._gait_switches
            info["manager_decisions"] = self._manager_decisions
        return obs, reward, terminated, truncated, info
