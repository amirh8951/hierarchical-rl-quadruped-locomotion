"""Switching gaits without throwing the robot.

Changing gait means changing the phase offsets, and doing that naively is
violent. Going from trot ``[0, .5, .5, 0]`` to pace ``[0, .5, 0, .5]`` moves the
two rear legs half a cycle instantly: a foot mid-stance is suddenly told it is
mid-swing, the inverse kinematics jumps, and the PD layer answers a step change
in target with a torque spike. The robot lurches, and on hardware it would be a
good way to break a leg.

Two mechanisms fix it, and both are needed:

1. **Latching.** A switch request is held until the gait clock reaches a
   boundary where it can be applied cheaply. The default is the wrap point
   ``phase = 0``, which is where the reference gait's own cycle restarts.

2. **Blending.** Once accepted, the offsets and duty factor move to their new
   values over a configurable number of cycles rather than jumping. Offsets are
   *circular* quantities, so they are interpolated along the shorter arc: going
   from 0.9 to 0.1 must travel 0.2 forward through the wrap, not 0.8 backward.

The result is a gait that is continuous in foot position throughout the
transition, at the cost of a brief interval where the robot is running a genuine
hybrid of two gaits. That hybrid is legal — a blended duty factor and offset set
is just another gait — which is precisely why this works.
"""

from __future__ import annotations

import numpy as np

from quadruped.gait.gait_library import GaitParams, get_gait


def circular_lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Interpolate phase offsets along the shorter arc of the unit circle.

    Plain linear interpolation would send an offset from 0.9 to 0.1 the long way
    round, sweeping a leg backwards through an entire cycle mid-transition.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    # Signed shortest distance in [-0.5, 0.5]. An exact half-cycle apart is a
    # genuine tie; resolve it forward so the choice is deterministic rather than
    # a coin flip decided by floating-point noise.
    delta = (b - a) % 1.0
    delta = np.where(delta > 0.5, delta - 1.0, delta)
    return (a + t * delta) % 1.0


class GaitBlender:
    """Latches gait switches to a cycle boundary and blends across them."""

    def __init__(
        self,
        gait: str | int | GaitParams = "trot",
        blend_cycles: float = 1.0,
        latch_to_cycle_boundary: bool = True,
    ) -> None:
        """
        Args:
            gait: the gait to start in.
            blend_cycles: how many cycles the crossfade spans. 0 switches
                instantly once latched — useful for ablations, not for hardware.
            latch_to_cycle_boundary: wait for ``phase`` to wrap before starting.
                Turning this off starts the blend immediately, which is smooth
                in *parameters* but can still move a foot between stance and
                swing mid-stroke.
        """
        self.current = get_gait(gait)
        self.target = self.current
        self.pending: GaitParams | None = None
        self.blend_cycles = float(blend_cycles)
        self.latch = latch_to_cycle_boundary

        self._blend_t = 1.0          # 1.0 means "settled on self.target"
        self._blend_from = self.current
        self._last_phase = 0.0

    # ---------------------------------------------------------------- request --
    def request(self, gait: str | int | GaitParams) -> bool:
        """Ask to switch. Returns True if this changed anything.

        Requesting the gait already in effect, or re-requesting one already
        pending, is a no-op — so a manager emitting the same gait every step at
        10 Hz does not continuously restart the crossfade.
        """
        g = get_gait(gait)
        if g is self.target and self.pending is None:
            return False
        if self.pending is g:
            return False

        if not self.latch:
            self._begin(g)
        else:
            self.pending = g
        return True

    def _begin(self, g: GaitParams) -> None:
        self._blend_from = self.effective()
        self.target = g
        self.pending = None
        self._blend_t = 0.0 if self.blend_cycles > 0.0 else 1.0

    # ----------------------------------------------------------------- update --
    def update(self, phase: float, dt: float, frequency: float) -> GaitParams:
        """Advance the transition and return the gait to use this step.

        Args:
            phase: the gait clock's current global phase, in ``[0, 1)``.
            dt: control timestep [s].
            frequency: current gait frequency [Hz], so the blend is measured in
                cycles rather than wall-clock seconds — a slow walk and a fast
                gallop then take the same number of strides to cross over.
        """
        wrapped = phase < self._last_phase
        self._last_phase = phase

        if self.pending is not None and wrapped:
            self._begin(self.pending)

        if self._blend_t < 1.0 and self.blend_cycles > 0.0:
            self._blend_t = min(1.0, self._blend_t + (frequency * dt) / self.blend_cycles)

        self.current = self.effective()
        return self.current

    # -------------------------------------------------------------- effective --
    def effective(self) -> GaitParams:
        """The gait actually in force right now, blended if mid-transition."""
        if self._blend_t >= 1.0:
            return self.target

        t = self._blend_t
        a, b = self._blend_from, self.target
        return b.with_(
            name=f"{a.name}->{b.name}",
            phase_offsets=tuple(circular_lerp(a.offsets, b.offsets, t)),
            duty_factor=float(a.duty_factor + t * (b.duty_factor - a.duty_factor)),
            frequency=float(a.frequency + t * (b.frequency - a.frequency)),
            freq_range=(
                min(a.freq_range[0], b.freq_range[0]),
                max(a.freq_range[1], b.freq_range[1]),
            ),
            swing_height=float(a.swing_height + t * (b.swing_height - a.swing_height)),
            # Union, like freq_range: a swing height on its way from one gait's
            # range to the other's must not be clipped to the destination's.
            swing_height_range=(
                min(a.swing_height_range[0], b.swing_height_range[0]),
                max(a.swing_height_range[1], b.swing_height_range[1]),
            ),
            max_stride=float(a.max_stride + t * (b.max_stride - a.max_stride)),
            statically_stable=a.statically_stable and b.statically_stable,
        )

    @property
    def progress(self) -> float:
        """Blend progress in ``[0, 1]``; 1 when settled (or still latched)."""
        return self._blend_t

    @property
    def is_transitioning(self) -> bool:
        return self._blend_t < 1.0 or self.pending is not None

    def reset(self, gait: str | int | GaitParams | None = None) -> None:
        if gait is not None:
            self.current = self.target = get_gait(gait)
        else:
            self.current = self.target
        self.pending = None
        self._blend_t = 1.0
        self._blend_from = self.current
        self._last_phase = 0.0

    def __repr__(self) -> str:
        state = (f"{self._blend_from.name}->{self.target.name} "
                 f"({self._blend_t:.2f})" if self.is_transitioning else self.target.name)
        return f"GaitBlender({state})"
