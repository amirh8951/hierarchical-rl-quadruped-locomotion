"""Swing-phase foot trajectory shapes.

During swing a foot travels from where it lifted off to where it will touch
down, arcing up in between. This module supplies the *shape* of that arc as a
pure function of normalised swing phase ``u in [0, 1]``; where the endpoints
actually are is :mod:`foot_placement`'s job.

Every profile returns a pair:

- ``horizontal(u)`` — fraction of the way from lift-off to touchdown, 0 to 1.
- ``vertical(u)``   — height above the straight line between them, in units of
  the requested swing height. Zero at both ends.

What makes a profile good
-------------------------
Two properties matter more than the exact curve:

1. **Zero horizontal velocity at both ends.** A foot still moving forwards when
   it lands scuffs and slips, which wastes energy and confuses contact
   estimation. Every profile here uses the same smoothstep advance, so all of
   them satisfy this.

2. **Vertical behaviour at the ends, which deliberately differs.** ``cubic`` and
   ``cycloid`` also reach zero *vertical* speed at lift-off and touchdown, so
   the foot settles gently. ``sine`` and ``bezier`` do not — they leave the
   ground briskly and descend onto it with real speed. That is a harder impact,
   and on rough terrain it is often what you want: a foot that drops decisively
   plants on whatever is beneath it instead of skimming forward into the edge of
   an obstacle. Which trade wins is an empirical question, which is exactly why
   all four are here.

A note on why the obvious choice is absent: linear advance with a triangular
lift has a corner at the apex, asking for infinite acceleration. The PD layer
answers that with a torque spike and the energy reward duly punishes it.

``cubic`` is the default — it is what Shi et al. (2023) use, so results stay
comparable with the reference paper.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np


class SwingProfile(Protocol):
    """Maps normalised swing phase to (horizontal fraction, vertical fraction)."""

    def __call__(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


def _smoothstep(u: np.ndarray) -> np.ndarray:
    """Hermite smoothstep: 0 to 1 with zero slope at both ends."""
    return u * u * (3.0 - 2.0 * u)


def cubic(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two-piece cubic — the profile from Shi et al. (2023), eqs. 4-8.

    The vertical component rises on one cubic to a peak at mid-swing, then
    falls on its mirror. Both pieces have zero slope at the join, so the apex is
    smooth rather than a corner.
    """
    u = np.asarray(u, dtype=np.float64)
    horizontal = _smoothstep(u)

    first_half = u <= 0.5
    # Rising piece: t runs 0->1 over the first half.
    t = np.clip(2.0 * u, 0.0, 1.0)
    rise = -2.0 * t**3 + 3.0 * t**2
    # Falling piece: t runs 0->1 over the second half.
    t2 = np.clip(2.0 * u - 1.0, 0.0, 1.0)
    fall = 2.0 * t2**3 - 3.0 * t2**2 + 1.0

    vertical = np.where(first_half, rise, fall)
    return horizontal, vertical


def sine(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half-sine lift with a smoothstep advance. The simplest sane choice."""
    u = np.asarray(u, dtype=np.float64)
    return _smoothstep(u), np.sin(np.pi * u)


def cycloid(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cycloidal profile — the path traced by a point on a rolling wheel.

    Classical in legged robotics because both position and velocity are smooth
    and it minimises jerk for a given lift height.
    """
    u = np.asarray(u, dtype=np.float64)
    theta = 2.0 * np.pi * u
    horizontal = u - np.sin(theta) / (2.0 * np.pi)
    vertical = 0.5 * (1.0 - np.cos(theta))
    return horizontal, vertical


def bezier(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bezier swing with an overshoot, in the style of MIT Cheetah controllers.

    The vertical control points rise above 1 so the foot clears its apex early
    and comes down steeply. On rough ground a steep descent is a real advantage:
    the foot drops onto whatever is beneath it rather than skimming forward into
    the edge of an obstacle.
    """
    u = np.asarray(u, dtype=np.float64)
    horizontal = _smoothstep(u)

    # Degree-4 Bezier on control points [0, 0.8, 1.4, 0.8, 0], normalised so the
    # peak sits at exactly 1.0.
    p = np.array([0.0, 0.8, 1.4, 0.8, 0.0])
    n = len(p) - 1
    coeff = np.array([_binom(n, i) for i in range(n + 1)], dtype=np.float64)
    uu = u[..., None]
    basis = coeff * uu**np.arange(n + 1) * (1.0 - uu) ** (n - np.arange(n + 1))
    vertical = basis @ p

    peak = float(np.max((lambda t: (
        np.array([_binom(n, i) for i in range(n + 1)])
        * t[..., None] ** np.arange(n + 1)
        * (1.0 - t[..., None]) ** (n - np.arange(n + 1))
    ) @ p)(np.linspace(0.0, 1.0, 2001))))
    return horizontal, vertical / peak


def _binom(n: int, k: int) -> float:
    from math import comb
    return float(comb(n, k))


PROFILES: dict[str, Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]] = {
    "cubic": cubic,
    "sine": sine,
    "cycloid": cycloid,
    "bezier": bezier,
}

#: Profiles that also reach zero *vertical* speed at lift-off and touchdown, so
#: the foot settles gently rather than arriving with downward momentum. See the
#: module docstring — the others trade a harder impact for decisive placement.
SOFT_LANDING_PROFILES: frozenset[str] = frozenset({"cubic", "cycloid"})

DEFAULT_PROFILE = "cubic"


def get_profile(name: str = DEFAULT_PROFILE) -> SwingProfile:
    """Look up a swing profile by name."""
    try:
        return PROFILES[name]
    except KeyError:
        raise KeyError(
            f"unknown swing profile {name!r}; expected one of {sorted(PROFILES)}"
        ) from None


def swing_position(
    u: np.ndarray,
    p_liftoff: np.ndarray,
    p_touchdown: np.ndarray,
    swing_height: np.ndarray | float,
    profile: SwingProfile | str = DEFAULT_PROFILE,
) -> np.ndarray:
    """Foot position partway through a swing.

    Args:
        u: ``(...,)`` normalised swing phase in ``[0, 1]``.
        p_liftoff:   ``(..., 3)`` where the foot left the ground.
        p_touchdown: ``(..., 3)`` where it is aiming to land.
        swing_height: peak lift above the lift-off/touchdown chord [m].
        profile: name or callable.

    Returns:
        ``(..., 3)`` foot position.
    """
    fn = get_profile(profile) if isinstance(profile, str) else profile
    h_frac, v_frac = fn(np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0))

    p_liftoff = np.asarray(p_liftoff, dtype=np.float64)
    p_touchdown = np.asarray(p_touchdown, dtype=np.float64)

    pos = p_liftoff + (p_touchdown - p_liftoff) * h_frac[..., None]
    lift = np.zeros_like(pos)
    lift[..., 2] = v_frac * np.asarray(swing_height, dtype=np.float64)
    return pos + lift
