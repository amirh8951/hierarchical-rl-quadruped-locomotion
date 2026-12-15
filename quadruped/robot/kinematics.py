"""Analytic forward and inverse kinematics for the A1's legs.

Pure NumPy, vectorised over all four legs and over arbitrary leading batch
dimensions. No PyBullet import — so it is unit-testable, usable in analysis
notebooks, and fast enough to sit inside the trajectory generator's inner loop
(a numerical IK solver there would dominate the simulation cost).

Frames
------
Each leg is solved in its own **leg frame**: origin at that leg's hip joint,
axes parallel to the base frame (x forward, y left, z up). ``RobotConfig.hip_origins``
gives the offsets from the base frame.

The chain, read straight from the URDF:

.. code-block:: text

    hip joint      rotate q1 about  x
                   translate (0, s*l1, 0)      s = +1 left leg, -1 right leg
    thigh joint    rotate q2 about  y
                   translate (0, 0, -l2)
    calf joint     rotate q3 about  y
                   translate (0, 0, -l3)
    foot link origin

**Every position here is the foot LINK ORIGIN, not the contact point.** The
collision sphere means the point that actually touches the ground is
``foot_radius`` (0.02 m) lower. Conflating the two is a silent 20 mm error in
every foot target; :func:`link_origin_to_contact` and
:func:`contact_to_link_origin` convert explicitly.

Solution branch
---------------
Inverse kinematics is genuinely **two-valued**. Rotating the hip preserves
``y^2 + z^2``, which fixes only the *magnitude* of the leg's vertical extension:
``y^2 + z^2 = l1^2 + z_p^2``. Both ``z_p = -L`` (foot hanging below the hip) and
``z_p = +L`` (leg folded up over the body) place the foot at the same point,
via different joint angles.

:meth:`LegKinematics.inverse` always returns the **hanging branch**, ``z_p <= 0``,
paired with the negative-calf ("knee back") elbow solution. The A1's calf limits
are entirely negative so the elbow choice is forced anyway, and no locomotion
gait ever lifts a foot above its own hip. Committing to one branch up front also
stops the solver flipping configurations mid-swing, which would show up as a
discontinuous joint command and a violent kick.

Consequence worth knowing: ``inverse(forward(q)) == q`` holds only for ``q`` on
the hanging branch. Feed it a folded-up pose and you get the equivalent hanging
pose back, not the input.

Conventions
-----------
Joint arrays are flat ``(..., 12)`` in canonical order
``[FR_hip, FR_thigh, FR_calf, FL_hip, ...]``. Foot arrays are ``(..., 4, 3)``.
"""

from __future__ import annotations

import numpy as np

from quadruped.robot.a1_config import N_JOINTS, N_LEGS, RobotConfig

# Targets are pulled this far inside the reachable annulus before solving, so
# that arccos never sees a value grazing +/-1 (which costs precision and can
# produce NaN from rounding alone).
_REACH_MARGIN = 1e-4


class LegKinematics:
    """Closed-form kinematics for the A1's four 3-DOF legs."""

    def __init__(self, config: RobotConfig) -> None:
        self.cfg = config
        k = config.kinematics
        self.l1 = k.l1
        self.l2 = k.l2
        self.l3 = k.l3
        self.foot_radius = k.foot_radius
        # (4,) +1 for the left legs (FL, RL), -1 for the right legs (FR, RR).
        self.side = config.abduction_signs
        self.hip_origins = config.hip_origins           # (4, 3)
        self.d_min, self.d_max = config.planar_reach_bounds

    # ----------------------------------------------------------- conversions --
    def link_origin_to_contact(self, p: np.ndarray) -> np.ndarray:
        """Foot link origin -> the point that touches the ground."""
        out = np.array(p, dtype=np.float64, copy=True)
        out[..., 2] -= self.foot_radius
        return out

    def contact_to_link_origin(self, p: np.ndarray) -> np.ndarray:
        """Desired ground contact point -> the target IK should solve for."""
        out = np.array(p, dtype=np.float64, copy=True)
        out[..., 2] += self.foot_radius
        return out

    def leg_to_base(self, p_leg: np.ndarray) -> np.ndarray:
        """(..., 4, 3) per-leg-frame positions -> base frame."""
        return np.asarray(p_leg, dtype=np.float64) + self.hip_origins

    def base_to_leg(self, p_base: np.ndarray) -> np.ndarray:
        """(..., 4, 3) base-frame positions -> per-leg frames."""
        return np.asarray(p_base, dtype=np.float64) - self.hip_origins

    # --------------------------------------------------------------- forward --
    def forward(self, q: np.ndarray) -> np.ndarray:
        """Foot link origins in each leg's own frame.

        Args:
            q: ``(..., 12)`` joint angles [rad].

        Returns:
            ``(..., 4, 3)`` foot link-origin positions [m].
        """
        q1, q2, q3 = self._split(q)

        # Planar thigh/calf chain, in the frame the hip rotation leaves behind.
        x_p, z_p = self._planar_forward(q2, q3)

        c1, s1 = np.cos(q1), np.sin(q1)
        offset = self.side * self.l1                     # (4,), broadcasts

        x = x_p
        y = offset * c1 - z_p * s1
        z = offset * s1 + z_p * c1
        return np.stack((x, y, z), axis=-1)

    def forward_base(self, q: np.ndarray) -> np.ndarray:
        """Foot link origins in the base frame. ``(..., 12) -> (..., 4, 3)``."""
        return self.leg_to_base(self.forward(q))

    def _planar_forward(self, q2: np.ndarray, q3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Thigh/calf pair as a planar 2-link arm hanging along -z."""
        s2, c2 = np.sin(q2), np.cos(q2)
        s23, c23 = np.sin(q2 + q3), np.cos(q2 + q3)
        x_p = -self.l2 * s2 - self.l3 * s23
        z_p = -self.l2 * c2 - self.l3 * c23
        return x_p, z_p

    def on_hanging_branch(self, q: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        """(..., 4) True where the leg hangs below its hip, i.e. ``z_p <= 0``.

        Only these poses survive an ``inverse(forward(q))`` round trip; see the
        module docstring on solution branches. Every locomotion pose satisfies
        it, so a False here in normal use means something upstream is wrong.
        """
        _, z_p = self._planar_forward(*self._split(q)[1:])
        return z_p <= tol

    # --------------------------------------------------------------- inverse --
    def inverse(self, p: np.ndarray, clip: bool = True) -> np.ndarray:
        """Joint angles placing each foot link origin at ``p``.

        Args:
            p: ``(..., 4, 3)`` targets in each leg's own frame [m].
            clip: clamp the result to the URDF joint limits. Leave on for
                anything that reaches the simulator; turn it off when testing
                the analytic solution against forward kinematics, since a
                clipped answer is deliberately not the exact inverse.

        Returns:
            ``(..., 12)`` joint angles [rad].

        Unreachable targets are projected onto the nearest reachable point
        rather than raising, because the trajectory generator will occasionally
        ask for one mid-swing and a hard failure there would be useless. The
        projection is silent by design; :meth:`reach_error` reports how far off
        a request was if a caller wants to know.
        """
        p = np.asarray(p, dtype=np.float64)
        x, y, z = p[..., 0], p[..., 1], p[..., 2]

        # -- hip abduction ----------------------------------------------------
        # Rotating about x preserves y^2 + z^2, and that quantity splits cleanly
        # into the fixed lateral offset l1 and the planar leg extension:
        #     y^2 + z^2 = l1^2 + L^2
        yz_sq = y * y + z * z
        # A target closer to the hip axis than l1 is geometrically impossible;
        # clamp so the sqrt stays real.
        L = np.sqrt(np.maximum(yz_sq - self.l1**2, 0.0))

        offset = self.side * self.l1
        q1 = np.arctan2(z, y) + np.arctan2(L, offset)
        q1 = _wrap_to_pi(q1)

        # -- planar thigh/calf ------------------------------------------------
        # In the post-hip-rotation frame the foot sits at (x, -L).
        z_p = -L
        d = np.sqrt(x * x + z_p * z_p)
        d = np.clip(d, self.d_min + _REACH_MARGIN, self.d_max - _REACH_MARGIN)

        # Law of cosines: d^2 = l2^2 + l3^2 + 2*l2*l3*cos(q3).
        cos_q3 = (d * d - self.l2**2 - self.l3**2) / (2 * self.l2 * self.l3)
        # The A1's calf limits are entirely negative, so of the two mirror
        # solutions ("knee forward" / "knee back") only the negative branch is
        # ever reachable. Choosing it here rather than post-hoc avoids the
        # solver flipping between elbow configurations mid-gait.
        q3 = -np.arccos(np.clip(cos_q3, -1.0, 1.0))

        # Rescale the planar target onto the clamped radius so q2 stays
        # consistent with the q3 we just committed to.
        scale = np.divide(d, np.sqrt(x * x + z_p * z_p),
                          out=np.ones_like(d), where=(x * x + z_p * z_p) > 1e-12)
        x_c, z_c = x * scale, z_p * scale

        a = self.l2 + self.l3 * np.cos(q3)
        b = self.l3 * np.sin(q3)
        q2 = np.arctan2(-a * x_c + b * z_c, -a * z_c - b * x_c)

        q = np.stack((q1, q2, q3), axis=-1).reshape(*p.shape[:-2], N_JOINTS)
        return self.cfg.clip_joints(q) if clip else q

    def inverse_base(self, p: np.ndarray, clip: bool = True) -> np.ndarray:
        """As :meth:`inverse`, taking base-frame targets."""
        return self.inverse(self.base_to_leg(p), clip=clip)

    def reach_error(self, p: np.ndarray) -> np.ndarray:
        """(..., 4) distance by which each target misses the reachable set.

        Zero when the request was reachable. Useful for asserting that a gait's
        foot trajectory stays inside the workspace instead of silently being
        projected onto its boundary.
        """
        p = np.asarray(p, dtype=np.float64)
        return np.linalg.norm(self.forward(self.inverse(p)) - p, axis=-1)

    # -------------------------------------------------------------- jacobian --
    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Per-leg foot Jacobian in the leg frame.

        Args:
            q: ``(..., 12)`` joint angles [rad].

        Returns:
            ``(..., 4, 3, 3)`` where ``J[..., i, :, :] @ qd_i`` is the linear
            velocity of foot ``i``.

        Needed for foot-space (Cartesian) impedance control and for mapping
        desired ground reaction forces to joint torques via ``tau = J^T f``.
        """
        q1, q2, q3 = self._split(q)
        x_p, z_p = self._planar_forward(q2, q3)

        c1, s1 = np.cos(q1), np.sin(q1)
        s23, c23 = np.sin(q2 + q3), np.cos(q2 + q3)
        offset = self.side * self.l1

        y = offset * c1 - z_p * s1
        z = offset * s1 + z_p * c1

        zero = np.zeros_like(q1)
        # Rows: d(x,y,z)/d(q1,q2,q3). Derived by differentiating `forward`.
        j = np.stack(
            (
                np.stack((zero, z_p, -self.l3 * c23), axis=-1),
                np.stack((-z, x_p * s1, -self.l3 * s23 * s1), axis=-1),
                np.stack((y, -x_p * c1, self.l3 * s23 * c1), axis=-1),
            ),
            axis=-2,
        )
        return j

    # ---------------------------------------------------------------- helpers --
    @staticmethod
    def _split(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(..., 12) -> three (..., 4) arrays of hip, thigh and calf angles."""
        q = np.asarray(q, dtype=np.float64)
        if q.shape[-1] != N_JOINTS:
            raise ValueError(f"expected trailing dimension {N_JOINTS}, got {q.shape}")
        per_leg = q.reshape(*q.shape[:-1], N_LEGS, 3)
        return per_leg[..., 0], per_leg[..., 1], per_leg[..., 2]


def _wrap_to_pi(a: np.ndarray) -> np.ndarray:
    """Map angles into (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi
