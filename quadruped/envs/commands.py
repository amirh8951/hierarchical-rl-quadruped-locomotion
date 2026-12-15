"""Velocity command sampling — what the operator is asking the robot to do.

A command is ``[vx, vy, yaw_rate]`` in the robot's own frame. Three details
matter more than they look:

**Resampling inside an episode.** The command is redrawn every few seconds, not
once per episode. Partly this teaches transitions, which is where a gait
controller actually breaks; partly it is what keeps the robot on a 12 m terrain
(see :data:`~quadruped.envs.terrain.DEFAULT_SIZE`). A single command held for a
20 s episode is a 20 m straight line; commands redrawn every 4 s make
displacement a random walk of a few metres.

**Standing still is a command.** With ``zero_probability`` of the draws set to
exactly zero, the policy has to learn to hold a posture rather than to always be
moving. Without it, a policy asked to stop will jog on the spot — it has never
seen a zero command and interpolates badly toward one.

**A dead band around zero.** Commands are snapped to zero below
:data:`MIN_SPEED`, because a 0.02 m/s command is indistinguishable from noise in
the tracking reward and just teaches the policy that the reward is stochastic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Commands with |v| below this are snapped to exactly zero [m/s, rad/s].
MIN_SPEED = 0.10


@dataclass
class CommandRanges:
    """Sampling bounds. The curriculum widens these as the policy improves."""

    lin_vel_x: tuple[float, float] = (-1.0, 1.0)
    lin_vel_y: tuple[float, float] = (-0.6, 0.6)
    yaw_rate: tuple[float, float] = (-1.0, 1.0)

    def scaled(self, factor: float) -> CommandRanges:
        """A copy with every range shrunk toward zero by ``factor`` in [0, 1]."""
        f = float(np.clip(factor, 0.0, 1.0))
        return CommandRanges(
            lin_vel_x=(self.lin_vel_x[0] * f, self.lin_vel_x[1] * f),
            lin_vel_y=(self.lin_vel_y[0] * f, self.lin_vel_y[1] * f),
            yaw_rate=(self.yaw_rate[0] * f, self.yaw_rate[1] * f),
        )

    @property
    def max_speed(self) -> float:
        return float(max(abs(self.lin_vel_x[0]), abs(self.lin_vel_x[1])))


class CommandSampler:
    """Draws velocity commands and re-draws them during an episode.

    Args:
        ranges: sampling bounds.
        resample_seconds: how often to redraw within an episode. ``None``
            disables resampling — useful for evaluation, where a fixed command
            makes the tracking error interpretable.
        zero_probability: fraction of draws that are exactly zero.
        rng: pass the env's generator so a seeded episode is reproducible.
    """

    def __init__(
        self,
        ranges: CommandRanges | None = None,
        *,
        resample_seconds: float | None = 4.0,
        zero_probability: float = 0.1,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.ranges = ranges if ranges is not None else CommandRanges()
        self.resample_seconds = resample_seconds
        self.zero_probability = float(zero_probability)
        self.rng = rng if rng is not None else np.random.default_rng()
        self._command = np.zeros(3)
        self._elapsed = 0.0

    # ------------------------------------------------------------- lifecycle --
    def reset(self, command: np.ndarray | None = None) -> np.ndarray:
        """Start a new episode, optionally with a command pinned for evaluation."""
        self._elapsed = 0.0
        self._command = self.sample() if command is None else np.asarray(
            command, dtype=np.float64
        ).copy()
        return self._command.copy()

    def step(self, dt: float) -> np.ndarray:
        """Advance the clock and redraw if the resample interval has elapsed."""
        self._elapsed += dt
        if self.resample_seconds is not None and self._elapsed >= self.resample_seconds:
            self._elapsed = 0.0
            self._command = self.sample()
        return self._command.copy()

    @property
    def command(self) -> np.ndarray:
        return self._command.copy()

    # ---------------------------------------------------------------- sample --
    def sample(self) -> np.ndarray:
        if self.rng.random() < self.zero_probability:
            return np.zeros(3)
        r = self.ranges
        cmd = np.array([
            self.rng.uniform(*r.lin_vel_x),
            self.rng.uniform(*r.lin_vel_y),
            self.rng.uniform(*r.yaw_rate),
        ])
        # Dead band: a 0.02 m/s command is below the noise floor of the tracking
        # reward, so it teaches the policy that reward is random rather than
        # that it should creep forward.
        cmd[np.abs(cmd) < MIN_SPEED] = 0.0
        return cmd

    def set_ranges(self, ranges: CommandRanges) -> None:
        """Curriculum hook: widen or narrow the sampling bounds."""
        self.ranges = ranges

    @property
    def commanded_distance(self) -> float:
        """Metres the current command would cover per second.

        The curriculum's promote/demote test compares travelled distance against
        this, so it lives here rather than being recomputed by the caller.
        """
        return float(np.linalg.norm(self._command[:2]))

    def __repr__(self) -> str:
        c = self._command
        return f"CommandSampler(vx={c[0]:.2f}, vy={c[1]:.2f}, wz={c[2]:.2f})"
