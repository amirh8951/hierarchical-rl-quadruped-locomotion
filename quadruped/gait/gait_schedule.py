"""The gait clock: whose foot is down, and how far through its stroke.

A single scalar phase advances at the gait frequency and wraps at 1.0. Each leg
reads that clock through its own offset, and the duty factor splits its cycle
into stance and swing. Everything downstream — foot trajectories, contact
scheduling, the policy's phase observation — is a function of this state.

Phase convention
----------------
A leg's phase runs ``[0, 1)`` from **touchdown**:

.. code-block:: text

    leg_phase:  0 ────────── duty ────────── 1
                |── stance ──|──── swing ────|
                ^                            ^
                touchdown                    (wraps to touchdown)

so ``leg_phase == 0`` is the instant the foot lands, and ``leg_phase == duty``
is lift-off. Both ``stance_phase`` and ``swing_phase`` are renormalised to
``[0, 1)`` within their own interval, because trajectory shaping wants "how far
through the swing am I", not the raw cycle position.

Frequency is supplied per ``step`` rather than stored, so the manager can retune
it every decision without the clock jumping: only the *rate* changes, never the
accumulated phase.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quadruped.gait.gait_library import GaitParams
from quadruped.robot.a1_config import N_LEGS


@dataclass
class ScheduleState:
    """What the schedule reports at one instant, per leg."""

    leg_phase: np.ndarray      # (4,) position in the cycle, [0, 1), 0 = touchdown
    in_stance: np.ndarray      # (4,) bool, foot should be loaded
    stance_phase: np.ndarray   # (4,) progress through stance, [0, 1); 0 in swing
    swing_phase: np.ndarray    # (4,) progress through swing,  [0, 1); 0 in stance

    @property
    def in_swing(self) -> np.ndarray:
        return ~self.in_stance

    @property
    def n_feet_down(self) -> int:
        return int(self.in_stance.sum())

    def clock_features(self) -> np.ndarray:
        """(8,) ``[sin, cos]`` of each leg's phase, for the policy observation.

        Raw phase is discontinuous at the wrap point, and a network fed that
        discontinuity has to waste capacity learning around it. The sin/cos pair
        is smooth everywhere and preserves the cyclic topology.
        """
        angle = 2.0 * np.pi * self.leg_phase
        return np.concatenate([np.sin(angle), np.cos(angle)])


class GaitSchedule:
    """Advances the gait clock and reports per-leg stance/swing state."""

    def __init__(self, gait: GaitParams, phase: float = 0.0) -> None:
        self.gait = gait
        self.phase = float(phase) % 1.0
        self._in_stance = self.state().in_stance.copy()
        self._prev_in_stance = self._in_stance.copy()

    # ------------------------------------------------------------------ step --
    def step(self, dt: float, frequency: float | None = None) -> ScheduleState:
        """Advance the clock by ``dt`` seconds and return the new state.

        Args:
            dt: elapsed time [s].
            frequency: cycles per second. Defaults to the gait's nominal value.
                The manager modulates this; passing it per-step rather than
                mutating stored state means a frequency change alters the rate
                without ever discontinuously moving the phase.
        """
        f = self.gait.frequency if frequency is None else float(frequency)
        # The contact set that was in force BEFORE this step: the one the last
        # step returned. Not `self.state()` re-evaluated now: the gait may have
        # changed since (a switch, or a blend moving the duty factor), and the
        # old phase under the new gait can already be past a leg's lift-off.
        # That leg then never produced a lift-off event, the swing started from
        # a stale lift-off point, and the foot target jumped 20 mm in 1 ms
        # (walk -> trot blend, T8). Capturing it after advancing would make it
        # identical to the new state, and every event query would return
        # all-False.
        self._prev_in_stance = self._in_stance
        self.phase = (self.phase + f * dt) % 1.0
        state = self.state()
        self._in_stance = state.in_stance.copy()
        return state

    def state(self, phase: float | None = None) -> ScheduleState:
        """Per-leg state at ``phase`` (default: the current clock)."""
        p = self.phase if phase is None else float(phase) % 1.0
        return schedule_at(p, self.gait.offsets, self.gait.duty_factor)

    # ----------------------------------------------------------------- events --
    def touchdown_events(self) -> np.ndarray:
        """(4,) bool — legs that entered stance on the most recent :meth:`step`.

        Foot placement is recomputed at touchdown, and impact-related reward
        terms fire here, so the transition itself has to be observable rather
        than inferred by comparing states outside.
        """
        return self.state().in_stance & ~self._prev_in_stance

    def liftoff_events(self) -> np.ndarray:
        """(4,) bool — legs that entered swing on the most recent :meth:`step`."""
        return (~self.state().in_stance) & self._prev_in_stance

    # ------------------------------------------------------------------ reset --
    def reset(self, phase: float = 0.0, gait: GaitParams | None = None) -> ScheduleState:
        if gait is not None:
            self.gait = gait
        self.phase = float(phase) % 1.0
        state = self.state()
        self._in_stance = state.in_stance.copy()
        self._prev_in_stance = self._in_stance.copy()
        return state

    def __repr__(self) -> str:
        return f"GaitSchedule(gait={self.gait.name!r}, phase={self.phase:.3f})"


def schedule_at(phase: float | np.ndarray,
                offsets: np.ndarray,
                duty_factor: float) -> ScheduleState:
    """Pure function form of the schedule — no object, no stored state.

    Kept separate so the trajectory generator, the tests and any offline
    analysis can evaluate the schedule at arbitrary phases without constructing
    or mutating a clock.
    """
    leg_phase = (np.asarray(phase, dtype=np.float64)[..., None] + offsets) % 1.0
    leg_phase = leg_phase.reshape(-1, N_LEGS) if leg_phase.ndim > 1 else leg_phase

    in_stance = leg_phase < duty_factor

    # Renormalise each interval to [0, 1). The `where` guards keep the division
    # defined for legs currently in the other interval; those entries are then
    # zeroed, so a caller reading swing_phase for a stance leg gets 0 rather
    # than a meaningless number.
    stance_phase = np.where(in_stance, leg_phase / duty_factor, 0.0)
    swing_phase = np.where(
        in_stance, 0.0, (leg_phase - duty_factor) / (1.0 - duty_factor)
    )

    return ScheduleState(
        leg_phase=leg_phase,
        in_stance=in_stance,
        stance_phase=stance_phase,
        swing_phase=swing_phase,
    )
