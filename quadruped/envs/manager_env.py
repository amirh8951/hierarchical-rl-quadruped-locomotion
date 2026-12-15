"""Stage B: the manager picks a subgoal every 5 worker steps; a FROZEN worker executes it.

The design is fixed in ``docs/handoff/PROJECT_GUIDE.md`` section 9, Phase 2.

What one manager step is
------------------------
The manager's action (10 numbers in ``[-1, 1]``) becomes a subgoal: a gait and
six continuous parameters. The Stage A worker, loaded from its run directory and
never trained again, then drives the robot for ``decimation`` control steps
(5 x 20 ms = 10 Hz) under that subgoal. The manager's reward is the sum of the
inner rewards over those steps, minus a small penalty when it changes gait.

Action -> subgoal
-----------------
- dims 0-3: one logit per gait in ``GAIT_NAMES`` order (walk, trot, pace,
  gallop). The gait is the argmax over the gaits the current difficulty rung
  allows, so on the early rungs the manager cannot pick a gait the worker was
  not yet trained on there.
- dims 4-9: ``u = (a + 1) / 2`` in ``[0, 1]``, mapped by the same function the
  Stage A scripted sampler uses (:func:`subgoal_from_unit`), over the full
  ``SubgoalRanges``. So the worker only ever receives subgoals from its own
  training distribution: frequency and swing-height spans of the gait, stride
  0.7-1.3, body height -5..+3 cm, stance width -2..+4 cm.

Observation
-----------
``MANAGER_DEFAULT`` (94 numbers: base velocities, gravity, command, the gait
in force, body height over the ground, and the 77-point base height scan),
built from the same ``ObsContext`` as the worker's own observation.

Reward
------
The inner env's ``RewardComposer``, with the three terms that only describe how
the worker moves its joints switched off (``residual_magnitude``,
``action_rate``, ``contact_schedule``): the manager cannot influence them except
through the subgoal, and they would only add noise. Tracking, energy,
orientation, collisions, termination and alive stay as in Stage A.

The frozen worker
-----------------
:class:`FrozenWorker` loads the policy and its ``VecNormalize`` statistics and
normalises observations itself, exactly as ``VecNormalize`` did during Stage A
(statistics frozen). Getting that wrong fails silently: the worker loads, runs,
and walks badly.
"""

from __future__ import annotations

import dataclasses
import pickle
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from quadruped.envs.base_env import EnvConfig
from quadruped.envs.observations import MANAGER_DEFAULT, ObservationBuilder
from quadruped.envs.worker_env import (
    SUBGOAL_PARAMS,
    SubgoalRanges,
    WorkerEnv,
    subgoal_from_unit,
)
from quadruped.gait.gait_library import GAIT_NAMES, get_gait
from quadruped.gait.trajectory_generator import Subgoal

#: Inner reward terms switched off in Stage B (see the module docstring).
WORKER_ONLY_TERMS = ("residual_magnitude", "action_rate", "contact_schedule")

#: Manager action layout: one logit per gait, then the continuous parameters.
N_MANAGER_ACTIONS = len(GAIT_NAMES) + len(SUBGOAL_PARAMS)


class FrozenPolicy:
    """A trained policy as a plain function ``obs -> action``, never trained again.

    Stage B freezes the Stage A worker this way; Stage C freezes the Stage B
    manager. Each keeps the ``VecNormalize`` statistics it was trained with.

    Args:
        run_dir: the run directory (``runs/stage_a_v2_seed0``).
        tag: checkpoint tag, ``"last"`` by default (``"best"`` falls back to it).
    """

    def __init__(self, run_dir: str | Path, tag: str = "last") -> None:
        import torch

        from quadruped.rl.checkpoint import load_policy

        # One thread: there are 14 of these, one per env process.
        torch.set_num_threads(1)
        self.run_dir = Path(run_dir)
        self.model, norm_path = load_policy(self.run_dir, tag)
        self.model.policy.set_training_mode(False)
        for p in self.model.policy.parameters():
            p.requires_grad_(False)
        self.obs_dim = int(self.model.observation_space.shape[0])
        self.act_dim = int(self.model.action_space.shape[0])

        self._mean = self._scale = None
        self._clip = np.inf
        if norm_path is not None:
            with open(norm_path, "rb") as fh:
                vn = pickle.load(fh)
            if vn.norm_obs:
                self._mean = np.asarray(vn.obs_rms.mean, dtype=np.float64)
                self._scale = np.sqrt(np.asarray(vn.obs_rms.var, dtype=np.float64)
                                      + vn.epsilon)
                self._clip = float(vn.clip_obs)
        self.normalized = self._mean is not None

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        """``VecNormalize.normalize_obs`` with the statistics frozen (float32, as it)."""
        if not self.normalized:
            return np.asarray(obs, dtype=np.float32)
        return np.clip((obs - self._mean) / self._scale,
                       -self._clip, self._clip).astype(np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        action, _ = self.model.predict(self.normalize(obs), deterministic=True)
        return np.asarray(action, dtype=np.float64)

    def parameter_hash(self) -> str:
        """A digest of every weight, to prove nothing trains them."""
        import hashlib

        h = hashlib.sha256()
        for name, t in sorted(self.model.policy.state_dict().items()):
            h.update(name.encode())
            h.update(t.detach().cpu().numpy().tobytes())
        return h.hexdigest()


#: Stage B's name for it.
FrozenWorker = FrozenPolicy


# ------------------------------------------------------- action -> subgoal --
def allowed_gaits(rung_gaits, ranges: SubgoalRanges) -> tuple[str, ...]:
    """Gaits a manager may pick: the rung's, within ``ranges``, in ``GAIT_NAMES`` order."""
    allowed = tuple(g for g in GAIT_NAMES if g in rung_gaits and g in ranges.gaits)
    return allowed or (ranges.gaits[0],)


def action_to_subgoal(action: np.ndarray, allowed: tuple[str, ...],
                      ranges: SubgoalRanges, robot_config) -> Subgoal:
    """The subgoal a manager action asks for (the mapping in the module docstring)."""
    a = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)
    if a.size != N_MANAGER_ACTIONS:
        raise ValueError(f"manager action has {N_MANAGER_ACTIONS} numbers, "
                         f"got {a.size}")
    logits = [a[GAIT_NAMES.index(g)] for g in allowed]
    gait = allowed[int(np.argmax(logits))]
    u = 0.5 * (a[len(GAIT_NAMES):] + 1.0)
    return subgoal_from_unit(gait, u, ranges, robot_config)


def start_subgoal(allowed: tuple[str, ...], robot_config) -> Subgoal:
    """Before a manager's first action: a nominal trot, as Stage A starts."""
    gait = "trot" if "trot" in allowed else allowed[0]
    return Subgoal(gait=get_gait(gait), body_height=robot_config.posture.foot_origin_depth)


class ManagerEnv(gym.Env):
    """Stage B: the manager picks a subgoal every ``decimation`` worker steps.

    Args:
        cfg: the inner ``WorkerEnv`` settings. ``observations`` is the
            *worker's* observation and must match the worker's training;
            ``use_base_scan`` is forced on (the manager needs the scan) and the
            :data:`WORKER_ONLY_TERMS` weights are forced to 0.
        subgoal_ranges: the full ranges the manager's action maps onto; the
            worker's Stage A ``subgoal`` section.
        worker_run: the frozen worker's run directory.
        worker_tag: its checkpoint tag.
        decimation: worker steps per manager step (5 -> 10 Hz).
        gait_switch_penalty: subtracted from the reward on every gait change,
            so the manager does not dither between gaits.
        manager_observations: the manager's observation terms.
        worker: instead of ``worker_run``, any callable ``obs -> action`` (for
            tests). Exactly one of the two.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        cfg: EnvConfig | None = None,
        subgoal_ranges: SubgoalRanges | None = None,
        worker_run: str | Path | None = None,
        worker_tag: str = "last",
        decimation: int = 5,
        gait_switch_penalty: float = 0.1,
        manager_observations: tuple[str, ...] = MANAGER_DEFAULT,
        render_mode: str | None = None,
        worker: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        if (worker_run is None) == (worker is None):
            raise ValueError("give exactly one of worker_run and worker")
        if int(decimation) < 1:
            raise ValueError(f"decimation must be >= 1, got {decimation}")
        if gait_switch_penalty < 0.0:
            raise ValueError("gait_switch_penalty is subtracted; give it >= 0, "
                             f"got {gait_switch_penalty}")
        self.decimation = int(decimation)
        self.gait_switch_penalty = float(gait_switch_penalty)
        self.subgoal_ranges = (subgoal_ranges if subgoal_ranges is not None
                               else SubgoalRanges())
        self.render_mode = render_mode

        cfg = cfg if cfg is not None else EnvConfig()
        weights = dict(cfg.reward_weights)
        weights.update({k: 0.0 for k in WORKER_ONLY_TERMS})
        self.cfg = dataclasses.replace(cfg, use_base_scan=True,
                                       reward_weights=weights)
        self.worker_env = WorkerEnv(self.cfg, subgoal_ranges=self.subgoal_ranges,
                                    render_mode=render_mode)

        self.worker = worker if worker is not None else FrozenWorker(worker_run, worker_tag)
        expected = getattr(self.worker, "obs_dim", None)
        got = int(self.worker_env.observation_space.shape[0])
        if expected is not None and expected != got:
            raise ValueError(
                f"the worker was trained on {expected}-number observations but "
                f"env.observations gives {got}: use the worker run's env settings")

        self.obs_builder = ObservationBuilder(manager_observations,
                                              noise=self.cfg.obs_noise)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(self.obs_builder.dim,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(N_MANAGER_ACTIONS,),
                                       dtype=np.float32)

        self._worker_obs: np.ndarray | None = None
        self._gait = "trot"
        self._gait_switches = 0
        self._manager_steps = 0

    # -------------------------------------------------------------- curricula --
    @property
    def difficulty(self):
        return self.worker_env.difficulty

    @property
    def terrain_curriculum(self):
        return self.worker_env.terrain_curriculum

    @property
    def reward_curriculum(self):
        return self.worker_env.reward_curriculum

    def set_training_step(self, steps: int) -> None:
        """``TrainingClock`` counts manager steps; the inner ramp counts worker steps."""
        self.worker_env.set_training_step(int(steps) * self.decimation)

    # ------------------------------------------------------------ the mapping --
    def allowed_gaits(self) -> tuple[str, ...]:
        """Gaits the manager may pick now: the rung's, within ``subgoal_ranges``."""
        return allowed_gaits(self.difficulty.stage.gaits, self.subgoal_ranges)

    def subgoal_for(self, action: np.ndarray) -> Subgoal:
        """The subgoal a manager action asks for."""
        return action_to_subgoal(action, self.allowed_gaits(), self.subgoal_ranges,
                                 self.worker_env.rcfg)

    def _start_subgoal(self) -> Subgoal:
        """Before the manager's first action: a nominal trot, as Stage A starts."""
        return start_subgoal(self.allowed_gaits(), self.worker_env.rcfg)

    # -------------------------------------------------------------- gym API --
    def reset(self, *, seed: int | None = None,
              options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        # The difficulty rung decides the allowed gaits, and it changes only at
        # an episode's end, so the start subgoal can be chosen before the reset.
        self.worker_env.external_subgoal = self._start_subgoal()
        self._worker_obs, info = self.worker_env.reset(seed=seed, options=options)
        # The manager's only randomness is its sensor noise. A spawned stream,
        # so it is not the inner env's (which the same seed also starts).
        self.obs_builder.rng = np.random.default_rng(np.random.SeedSequence(
            int(self.np_random.integers(0, 2**63 - 1)), spawn_key=(1,)))
        self._gait = self.worker_env.external_subgoal.gait.name
        self._gait_switches = 0
        self._manager_steps = 0
        return self._observe(), self._info(info, switched=False)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        subgoal = self.subgoal_for(action)
        switched = subgoal.gait.name != self._gait
        self.worker_env.external_subgoal = subgoal

        total = 0.0
        terminated = truncated = False
        info: dict[str, Any] = {}
        for _ in range(self.decimation):
            worker_action = self.worker(self._worker_obs)
            self._worker_obs, r, terminated, truncated, info = \
                self.worker_env.step(worker_action)
            total += float(r)
            if terminated or truncated:
                break

        if switched:
            total -= self.gait_switch_penalty
            self._gait_switches += 1
        self._gait = subgoal.gait.name
        self._manager_steps += 1
        return (self._observe(), float(total), bool(terminated), bool(truncated),
                self._info(info, switched=switched,
                           episode_end=terminated or truncated))

    # ------------------------------------------------------------ internals --
    def _observe(self) -> np.ndarray:
        obs = self.obs_builder.build(self.worker_env.obs_context())
        return np.nan_to_num(obs, nan=0.0, posinf=10.0,
                             neginf=-10.0).astype(np.float32)

    def _info(self, inner: dict, switched: bool, episode_end: bool = False) -> dict:
        """The inner env's info, plus what the manager chose (gait-usage figure)."""
        s = self.worker_env._subgoal
        info = dict(inner)
        info["gait"] = s.gait.name
        info["gait_switched"] = bool(switched)
        info["subgoal"] = {
            "gait": s.gait.name,
            "frequency": s.resolved_frequency(),
            "swing_height": s.resolved_swing_height(),
            "stride_x": float(s.stride_scale[0]),
            "stride_y": float(s.stride_scale[1]),
            "body_height": float(s.body_height),
            "stance_width": float(s.stance_width_offset),
        }
        info["terrain_kind"] = self.worker_env.terrain.kind
        if episode_end:
            info["gait_switches"] = self._gait_switches
            info["manager_steps"] = self._manager_steps
        return info

    def render(self):
        return self.worker_env.render()

    def close(self) -> None:
        if getattr(self, "worker_env", None) is not None:
            self.worker_env.close()
