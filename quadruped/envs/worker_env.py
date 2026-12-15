"""Stage A: the worker, trained alone against a scripted subgoal randomiser.

Why the manager is a random number generator here
--------------------------------------------------
Training both levels at once makes each one's environment non-stationary: the
worker is learning to satisfy a manager whose subgoals are themselves drifting,
and the manager is being scored through a worker that keeps changing how well it
executes. Neither has a stable target and both learn slowly, if at all.

The staged answer, standard in hierarchical RL, is to train the worker first
against a **scripted** subgoal distribution that is *wider* than anything a
trained manager would produce. Stage B then freezes the worker — a fixed,
well-characterised function the manager can be optimised against. Stage C
unfreezes both at a low learning rate, by which point neither is moving fast
enough to destabilise the other.

The scripted distribution is deliberately broad
------------------------------------------------
It samples every gait, the full frequency and swing-height ranges, stride scales
either side of 1, and body heights from crouched to tall. A worker trained on
the narrow band a good manager would use is a worker that fails the moment the
manager explores, and early in Stage B the manager explores constantly.

Action space
------------
``(12,)`` in ``[-1, 1]``, scaled to a joint-angle residual::

    q_target = q_ref + lambda * a,     lambda = 0.25 rad

Bounded on purpose. With an unbounded residual the policy can ignore ``q_ref``
entirely and the architecture stops being residual-over-a-prior; 0.25 rad is
roughly a seventh of the thigh's range — enough to absorb a missed contact, not
enough to invent a different gait.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from quadruped.envs.base_env import EnvConfig, QuadrupedEnv
from quadruped.gait.gait_library import GAIT_NAMES, GaitParams, get_gait
from quadruped.gait.trajectory_generator import Subgoal
from quadruped.robot.a1_config import N_JOINTS


@dataclass
class SubgoalRanges:
    """Bounds of the scripted subgoal distribution, as fractions of each range."""

    gaits: tuple[str, ...] = GAIT_NAMES
    frequency_span: tuple[float, float] = (0.0, 1.0)      # of the gait's freq_range
    swing_height_span: tuple[float, float] = (0.0, 1.0)   # of swing_height_range
    stride_scale: tuple[float, float] = (0.7, 1.3)
    body_height_delta: tuple[float, float] = (-0.05, 0.03)   # m about nominal
    stance_width_offset: tuple[float, float] = (-0.02, 0.04)
    resample_seconds: float = 2.0

    @classmethod
    def fixed(cls, gait: str = "trot") -> SubgoalRanges:
        """A single gait at its nominal parameters — for evaluation and video."""
        return cls(
            gaits=(gait,), frequency_span=(0.5, 0.5), swing_height_span=(0.5, 0.5),
            stride_scale=(1.0, 1.0), body_height_delta=(0.0, 0.0),
            stance_width_offset=(0.0, 0.0), resample_seconds=float("inf"),
        )


#: The continuous subgoal parameters, in the order of :func:`subgoal_from_unit`'s
#: ``u`` and of the manager's action dims 4-9.
SUBGOAL_PARAMS = ("frequency", "swing_height", "stride_x", "stride_y",
                  "body_height", "stance_width")


def _lerp(span: tuple[float, float], u: float) -> float:
    # The same arithmetic as numpy's Generator.uniform(lo, hi) = lo + (hi-lo)*u,
    # so the sampler's draws are bit-identical to what it produced before the
    # split into draw -> map (tested).
    lo, hi = span
    return lo + (hi - lo) * u


def subgoal_from_unit(gait: str | GaitParams, u, ranges: SubgoalRanges,
                      robot_config) -> Subgoal:
    """Map six numbers in ``[0, 1]`` onto ``ranges``: one place for both users.

    The scripted sampler feeds it uniform draws (Stage A); the manager feeds it
    its action, ``(a + 1) / 2`` (Stage B). Sharing the map is what guarantees
    the manager can only ask for subgoals inside the worker's training
    distribution. ``u`` follows :data:`SUBGOAL_PARAMS`; values outside
    ``[0, 1]`` are clipped.
    """
    gait = get_gait(gait)
    u = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
    if u.size != len(SUBGOAL_PARAMS):
        raise ValueError(f"need {len(SUBGOAL_PARAMS)} unit values "
                         f"{SUBGOAL_PARAMS}, got {u.size}")
    g = ranges

    f_lo, f_hi = gait.freq_range
    frequency = f_lo + _lerp(g.frequency_span, u[0]) * (f_hi - f_lo)
    h_lo, h_hi = gait.swing_height_range
    swing_height = h_lo + _lerp(g.swing_height_span, u[1]) * (h_hi - h_lo)

    return Subgoal(
        gait=gait,
        frequency=float(frequency),
        swing_height=float(swing_height),
        stride_scale=(float(_lerp(g.stride_scale, u[2])),
                      float(_lerp(g.stride_scale, u[3]))),
        body_height=float(robot_config.posture.foot_origin_depth
                          + _lerp(g.body_height_delta, u[4])),
        stance_width_offset=float(_lerp(g.stance_width_offset, u[5])),
    )


class SubgoalSampler:
    """Stands in for the manager during Stage A."""

    def __init__(self, robot_config, ranges: SubgoalRanges | None = None,
                 rng: np.random.Generator | None = None) -> None:
        self.rcfg = robot_config
        self.ranges = ranges if ranges is not None else SubgoalRanges()
        self.rng = rng if rng is not None else np.random.default_rng()
        self._elapsed = 0.0
        self._subgoal = self.sample()

    def draw(self) -> tuple[str, np.ndarray]:
        """A random gait and six uniform numbers, in the order they always were."""
        gait = str(self.rng.choice(self.ranges.gaits))
        return gait, np.array([self.rng.random() for _ in SUBGOAL_PARAMS])

    def sample(self) -> Subgoal:
        gait, u = self.draw()
        return subgoal_from_unit(gait, u, self.ranges, self.rcfg)

    def reset(self) -> Subgoal:
        self._elapsed = 0.0
        self._subgoal = self.sample()
        return self._subgoal

    def step(self, dt: float) -> Subgoal:
        self._elapsed += dt
        if self._elapsed >= self.ranges.resample_seconds:
            self._elapsed = 0.0
            self._subgoal = self.sample()
        return self._subgoal

    @property
    def subgoal(self) -> Subgoal:
        return self._subgoal


class WorkerEnv(QuadrupedEnv):
    """The Stage A environment: residual joint control under scripted subgoals."""

    def __init__(self, cfg: EnvConfig | None = None,
                 subgoal_ranges: SubgoalRanges | None = None,
                 **kw) -> None:
        self._subgoal_ranges = subgoal_ranges if subgoal_ranges is not None \
            else SubgoalRanges()
        #: Stage B: the subgoal the manager chose. While set, it replaces the
        #: scripted sampler at reset and at every step (``ManagerEnv`` sets it).
        self.external_subgoal: Subgoal | None = None
        super().__init__(cfg, **kw)
        self.subgoals = SubgoalSampler(self.rcfg, self._subgoal_ranges)

    def _make_action_space(self) -> spaces.Space:
        return spaces.Box(-1.0, 1.0, shape=(N_JOINTS,), dtype=np.float32)

    def _sample_subgoal(self) -> Subgoal:
        if not hasattr(self, "subgoals"):
            # Called once from the base constructor's episode-state init, before
            # the sampler exists. A nominal trot is the right placeholder.
            return Subgoal(gait=get_gait("trot"),
                           body_height=self.rcfg.posture.foot_origin_depth)
        # Narrow the subgoal distribution to the current difficulty rung. The
        # full range is what a trained manager will eventually produce; handing
        # it to an untrained worker is what made the task unsolvable.
        self.subgoals.ranges = self.difficulty.apply_subgoal(self._subgoal_ranges)
        # Drawn even when the manager decides, so the env's random stream (the
        # next episode's terrain, commands, spawn) is the same either way.
        self.subgoals.rng = np.random.default_rng(
            int(self.np_random.integers(0, 2**31 - 1)))
        if self.external_subgoal is not None:
            return self.external_subgoal
        return self.subgoals.reset()

    def step(self, action):
        # Re-draw the subgoal on schedule, so the worker sees transitions rather
        # than one held subgoal per episode. Gait changes mid-episode are where
        # a gait-conditioned policy is most likely to fall over, and they have to
        # be in the training distribution.
        if self.external_subgoal is not None:
            self._subgoal = self.external_subgoal
        elif hasattr(self, "subgoals"):
            self._subgoal = self.subgoals.step(self.control_dt)
        return super().step(action)
