"""Joint-space PD controller with torque saturation.

This is the bottom layer of the control stack. Everything above it — the
trajectory generator and the residual RL worker — ultimately expresses itself as
a desired joint position that this controller turns into a torque:

    tau = Kp * (q_target - q) - Kd * qd

As Aractingi et al. (2023) stress, ``q_target`` should not be read as a position
the joint is required to reach. It is an intermediate control variable: the
resulting system behaves like a spring-damper pulling the joint toward the
target, which is what makes position-space actions inherently more stable to
learn than raw torques.

Pure NumPy — no PyBullet import — so it can be unit-tested and reused offline.
"""

from __future__ import annotations

import numpy as np


class PDController:
    """Per-joint PD law with a hard torque clamp.

    Gains may be scalars (shared by all joints) or (12,) arrays (per joint).
    Per-joint gains matter for domain randomisation, where each joint's gains
    are perturbed independently.
    """

    def __init__(
        self,
        kp: float | np.ndarray,
        kd: float | np.ndarray,
        torque_limit: float | np.ndarray,
        n_joints: int = 12,
    ) -> None:
        self.n_joints = n_joints
        self.kp = self._broadcast(kp, "kp")
        self.kd = self._broadcast(kd, "kd")
        self.torque_limit = np.abs(self._broadcast(torque_limit, "torque_limit"))

    def _broadcast(self, value: float | np.ndarray, name: str) -> np.ndarray:
        arr = np.broadcast_to(np.asarray(value, dtype=np.float64), (self.n_joints,))
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
        return np.array(arr)  # own the memory; broadcast_to returns a read-only view

    def compute(
        self,
        q_target: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        qd_target: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the saturated torque for one control step.

        Args:
            q_target: (12,) desired joint positions [rad].
            q:        (12,) measured joint positions [rad].
            qd:       (12,) measured joint velocities [rad/s].
            qd_target: optional (12,) desired joint velocities [rad/s]. Defaults
                to zero, which is the usual choice — the damping term then acts
                purely to suppress motion.

        Returns:
            (12,) joint torques, clamped to +/- ``torque_limit``.
        """
        vel_error = -qd if qd_target is None else (qd_target - qd)
        tau = self.kp * (q_target - q) + self.kd * vel_error
        return np.clip(tau, -self.torque_limit, self.torque_limit)

    def set_gains(
        self, kp: float | np.ndarray | None = None, kd: float | np.ndarray | None = None
    ) -> None:
        """Override gains in place — used by the domain randomiser each reset."""
        if kp is not None:
            self.kp = self._broadcast(kp, "kp")
        if kd is not None:
            self.kd = self._broadcast(kd, "kd")

    def __repr__(self) -> str:
        def fmt(x: np.ndarray) -> str:
            return f"{x[0]:.3g}" if np.allclose(x, x[0]) else f"array(min={x.min():.3g}, max={x.max():.3g})"

        return f"PDController(kp={fmt(self.kp)}, kd={fmt(self.kd)}, tau_max={fmt(self.torque_limit)})"
