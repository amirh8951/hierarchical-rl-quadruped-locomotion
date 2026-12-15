"""Where to put the foot down — the Raibert heuristic.

Timing (:mod:`gait_schedule`) and arc shape (:mod:`foot_trajectory`) say *when*
a foot swings and *how* it arcs. This module answers the question that actually
makes the robot go somewhere and stay upright: **where should it land?**

Two terms, doing two different jobs:

``p = (beta*T/2) * v_cmd  +  k * (v_actual - v_cmd)``

1. **Feed-forward.** Over one stance the body travels ``v * T_stance`` while the
   foot stays planted. Landing half that distance ahead and lifting off half
   behind keeps the stroke symmetric about the hip. Without this the open-loop
   trajectory generator cannot follow a velocity command at all, and the
   residual policy would have to invent locomotion from scratch — exactly the
   burden this architecture exists to avoid.

2. **Feedback (Raibert, 1986).** Landing *further* along the direction of
   unwanted velocity generates a restoring moment that bleeds it off. This is
   what makes a trot self-stabilising rather than something that falls over
   after three steps, and it is why ``k`` is worth tuning before blaming the
   learned layer for poor stability.

Yaw is handled by noting that under a body yaw rate each hip has its own
velocity ``v_hip = v_cmd + omega x r_hip``. Placing each foot against its own
hip velocity is what lets the robot turn rather than skid.
"""

from __future__ import annotations

import numpy as np

from quadruped.robot.a1_config import N_LEGS

# Raibert's original gain. Values much above ~0.1 over-correct and induce
# oscillation; much below and disturbances are not rejected within a stride.
DEFAULT_FEEDBACK_GAIN = 0.06


def hip_velocities(
    v_cmd: np.ndarray,
    yaw_rate: float,
    hip_origins: np.ndarray,
) -> np.ndarray:
    """(4, 2) planar velocity of each hip under a body twist.

    A body rotating at ``yaw_rate`` gives each hip a tangential component
    ``omega x r``, so hips on the outside of a turn need longer strides than
    those on the inside.
    """
    v_cmd = np.asarray(v_cmd, dtype=np.float64)[:2]
    r = np.asarray(hip_origins, dtype=np.float64)[:, :2]
    # omega x r with omega = (0, 0, yaw_rate)  ->  (-w*ry, w*rx)
    tangential = np.stack((-yaw_rate * r[:, 1], yaw_rate * r[:, 0]), axis=-1)
    return v_cmd + tangential


def touchdown_offsets(
    v_cmd: np.ndarray,
    v_actual: np.ndarray,
    yaw_rate: float,
    stance_duration: float,
    hip_origins: np.ndarray,
    feedback_gain: float = DEFAULT_FEEDBACK_GAIN,
    max_stride: float = 0.25,
) -> np.ndarray:
    """(4, 2) planar touchdown position of each foot, relative to its hip.

    Args:
        v_cmd: ``(2,)`` or ``(3,)`` commanded body velocity [m/s].
        v_actual: ``(2,)`` or ``(3,)`` measured body velocity [m/s]. Pass
            ``v_cmd`` to disable feedback (pure feed-forward placement).
        yaw_rate: commanded body yaw rate [rad/s].
        stance_duration: seconds a foot stays down, ``duty / frequency``.
        hip_origins: ``(4, 3)`` hip positions in the base frame.
        feedback_gain: Raibert gain ``k``.
        max_stride: half-stroke cap [m]. Also a workspace guard — the A1's leg
            cannot reach much beyond ~0.18 m from under its hip while holding
            body height, and an unreachable target would be silently projected
            onto the workspace boundary by inverse kinematics, producing a
            distorted gait that is hard to diagnose.

    Returns:
        ``(4, 2)`` x-y offsets from each hip, in the base frame.
    """
    v_cmd = np.asarray(v_cmd, dtype=np.float64)
    v_actual = np.asarray(v_actual, dtype=np.float64)

    feed_forward = 0.5 * stance_duration * hip_velocities(v_cmd, yaw_rate, hip_origins)
    feedback = feedback_gain * (v_actual[:2] - v_cmd[:2])

    offsets = feed_forward + feedback
    return _clip_norm(offsets, max_stride)


def stance_offsets(
    stance_phase: np.ndarray,
    v_cmd: np.ndarray,
    yaw_rate: float,
    stance_duration: float,
    hip_origins: np.ndarray,
    max_stride: float = 0.25,
) -> np.ndarray:
    """(4, 2) where each stance foot should be, relative to its hip.

    A planted foot is stationary in the world, so *relative to the moving hip*
    it slides backward at the body velocity. Driving that motion explicitly —
    rather than leaving the foot fixed in the body frame — is what pushes the
    robot forward, and it keeps the commanded foot velocity consistent with the
    body velocity so the feet do not fight the ground and scrub.

    ``stance_phase`` runs 0 at touchdown to 1 at lift-off, so the offset sweeps
    from ``+half_stroke`` to ``-half_stroke``.
    """
    stance_phase = np.asarray(stance_phase, dtype=np.float64)
    half = 0.5 * stance_duration * hip_velocities(v_cmd, yaw_rate, hip_origins)
    half = _clip_norm(half, max_stride)
    # +half at phase 0, -half at phase 1.
    return half * (1.0 - 2.0 * stance_phase[..., None])


def _clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    """Scale rows down to ``max_norm``, preserving direction."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_norm / np.maximum(norm, 1e-12))
    return v * scale


def default_foot_positions(
    hip_origins: np.ndarray,
    abduction_signs: np.ndarray,
    l1: float,
    body_height: float,
    stance_width_offset: float = 0.0,
) -> np.ndarray:
    """(4, 3) neutral stance foot positions in the base frame.

    Directly below each hip, displaced laterally by the abduction offset ``l1``
    so the hip joints sit at zero. ``stance_width_offset`` widens the stance
    (positive) or narrows it, trading roll stability against energy cost — a
    parameter worth sweeping in the energy experiments.
    """
    hip_origins = np.asarray(hip_origins, dtype=np.float64)
    lateral = abduction_signs * (l1 + stance_width_offset)

    pos = np.zeros((N_LEGS, 3), dtype=np.float64)
    pos[:, 0] = hip_origins[:, 0]
    pos[:, 1] = hip_origins[:, 1] + lateral
    pos[:, 2] = -body_height
    return pos
