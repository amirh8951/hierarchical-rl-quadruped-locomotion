"""Typed access to ``configs/robot/a1.yaml``.

The YAML file is the single source of truth for every physical constant. This
module loads it once into frozen dataclasses and exposes the derived arrays the
rest of the codebase actually wants (12-vectors of joint limits, per-leg hip
origins, and so on), so that no module ever re-derives them by hand.

Leg order is ``FR, FL, RR, RL`` everywhere in this project. Joint order within a
leg is ``hip, thigh, calf``. A flat 12-vector is therefore laid out as::

    [FR_hip, FR_thigh, FR_calf, FL_hip, ..., RL_calf]
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import yaml

# Repository root, resolved from this file's location.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROBOT_CONFIG = REPO_ROOT / "configs" / "robot" / "a1.yaml"

N_LEGS = 4
N_JOINTS_PER_LEG = 3
N_JOINTS = N_LEGS * N_JOINTS_PER_LEG


@dataclass(frozen=True)
class Kinematics:
    """Link geometry of one leg, in metres."""

    hip_offset_x: float
    hip_offset_y: float
    l1: float           # hip -> thigh lateral abduction offset
    l2: float           # thigh length
    l3: float           # calf length
    foot_radius: float  # contact point sits this far below the foot link origin

    # Reachability bounds depend on the calf joint limits as well as the link
    # lengths, so they live on RobotConfig (see planar_reach_bounds) rather than
    # here. Note in particular that the maximum is NOT l2 + l3: the calf cannot
    # straighten past -0.9163 rad, so the leg never fully extends.


@dataclass(frozen=True)
class Limits:
    position_lower: tuple[float, float, float]
    position_upper: tuple[float, float, float]
    torque: float
    velocity: float


@dataclass(frozen=True)
class Control:
    kp: float
    kd: float
    sim_freq: int
    control_freq: int
    manager_freq: int
    action_scale: float

    @property
    def sim_dt(self) -> float:
        return 1.0 / self.sim_freq

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_freq

    @property
    def manager_dt(self) -> float:
        return 1.0 / self.manager_freq

    @property
    def sim_steps_per_control_step(self) -> int:
        """Physics steps executed per policy action. Must divide evenly."""
        ratio = self.sim_freq / self.control_freq
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(
                f"sim_freq ({self.sim_freq}) must be an integer multiple of "
                f"control_freq ({self.control_freq})"
            )
        return int(round(ratio))

    @property
    def control_steps_per_manager_step(self) -> int:
        """Worker actions executed per manager decision. Must divide evenly."""
        ratio = self.control_freq / self.manager_freq
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(
                f"control_freq ({self.control_freq}) must be an integer multiple "
                f"of manager_freq ({self.manager_freq})"
            )
        return int(round(ratio))


@dataclass(frozen=True)
class Posture:
    q_nominal: tuple[float, float, float]
    foot_origin_depth: float   # hip joint -> foot LINK ORIGIN, what IK targets
    base_start_height: float


@dataclass(frozen=True)
class RobotConfig:
    """Everything the rest of the codebase needs to know about the A1."""

    name: str
    urdf_path: Path
    legs: tuple[str, ...]
    joints_per_leg: tuple[str, ...]
    leg_side: dict[str, int]
    leg_end: dict[str, int]
    foot_links: tuple[str, ...]
    base_link: str
    collision_links: tuple[str, ...]
    termination_links: tuple[str, ...]
    kinematics: Kinematics
    limits: Limits
    control: Control
    posture: Posture
    mass: dict[str, float]
    joint_dynamics: dict[str, float]

    # ------------------------------------------------------------------ load --
    @classmethod
    def load(cls, path: str | Path | None = None) -> RobotConfig:
        path = Path(path) if path is not None else DEFAULT_ROBOT_CONFIG
        with open(path) as fh:
            raw = yaml.safe_load(fh)

        urdf = Path(raw["urdf"])
        if not urdf.is_absolute():
            urdf = REPO_ROOT / urdf

        return cls(
            name=raw["name"],
            urdf_path=urdf,
            legs=tuple(raw["legs"]),
            joints_per_leg=tuple(raw["joints_per_leg"]),
            leg_side=dict(raw["leg_side"]),
            leg_end=dict(raw["leg_end"]),
            foot_links=tuple(raw["foot_links"]),
            base_link=raw["base_link"],
            collision_links=tuple(raw["collision_links"]),
            termination_links=tuple(raw["termination_links"]),
            kinematics=Kinematics(**raw["kinematics"]),
            limits=Limits(
                position_lower=tuple(raw["limits"]["position_lower"]),
                position_upper=tuple(raw["limits"]["position_upper"]),
                torque=raw["limits"]["torque"],
                velocity=raw["limits"]["velocity"],
            ),
            control=Control(**raw["control"]),
            posture=Posture(
                q_nominal=tuple(raw["posture"]["q_nominal"]),
                foot_origin_depth=raw["posture"]["foot_origin_depth"],
                base_start_height=raw["posture"]["base_start_height"],
            ),
            mass=dict(raw["mass"]),
            joint_dynamics=dict(raw["joint_dynamics"]),
        )

    # --------------------------------------------------------------- derived --
    @cached_property
    def joint_names(self) -> tuple[str, ...]:
        """The 12 URDF joint names in canonical flat order."""
        return tuple(
            f"{leg}_{joint}_joint"
            for leg in self.legs
            for joint in self.joints_per_leg
        )

    @cached_property
    def q_lower(self) -> np.ndarray:
        """(12,) lower joint limits in canonical flat order."""
        return np.tile(np.asarray(self.limits.position_lower, dtype=np.float64), N_LEGS)

    @cached_property
    def q_upper(self) -> np.ndarray:
        """(12,) upper joint limits in canonical flat order."""
        return np.tile(np.asarray(self.limits.position_upper, dtype=np.float64), N_LEGS)

    @cached_property
    def q_nominal(self) -> np.ndarray:
        """(12,) nominal standing pose in canonical flat order."""
        return np.tile(np.asarray(self.posture.q_nominal, dtype=np.float64), N_LEGS)

    @cached_property
    def torque_limit(self) -> np.ndarray:
        """(12,) per-joint torque saturation."""
        return np.full(N_JOINTS, self.limits.torque, dtype=np.float64)

    @cached_property
    def hip_origins(self) -> np.ndarray:
        """(4, 3) hip-joint positions in the base frame, in leg order.

        These are the origins of the per-leg frames that ``kinematics.py``
        works in.
        """
        k = self.kinematics
        return np.array(
            [
                [
                    self.leg_end[leg] * k.hip_offset_x,
                    self.leg_side[leg] * k.hip_offset_y,
                    0.0,
                ]
                for leg in self.legs
            ],
            dtype=np.float64,
        )

    @cached_property
    def abduction_signs(self) -> np.ndarray:
        """(4,) sign of the ``l1`` lateral offset per leg: +1 left, -1 right."""
        return np.array([self.leg_side[leg] for leg in self.legs], dtype=np.float64)

    @cached_property
    def planar_reach_bounds(self) -> tuple[float, float]:
        """(min, max) distance from the thigh joint to the foot link origin.

        For the planar thigh/calf pair the law of cosines gives
        ``d^2 = l2^2 + l3^2 + 2*l2*l3*cos(q_calf)``, so ``d`` is monotonic in
        ``cos(q_calf)`` and the extremes sit at the calf joint limits.

        Worth stating plainly because the naive guess is wrong: the maximum is
        **not** ``l2 + l3 = 0.4 m``. The A1's calf stops at -0.9163 rad, so a
        fully straight leg is unreachable and the true maximum is ~0.359 m.
        Inverse kinematics has to clamp against these, not against 0.4.
        """
        k = self.kinematics
        calf_lo = self.limits.position_lower[2]
        calf_hi = self.limits.position_upper[2]

        def reach(q_calf: float) -> float:
            return float(np.sqrt(k.l2**2 + k.l3**2 + 2 * k.l2 * k.l3 * np.cos(q_calf)))

        # cos is even and the calf range is entirely negative, so |q| largest
        # (calf_lo) gives the smallest reach and |q| smallest (calf_hi) the largest.
        return reach(calf_lo), reach(calf_hi)

    @cached_property
    def min_reach(self) -> float:
        """Shortest achievable thigh-joint-to-foot distance [m]."""
        return self.planar_reach_bounds[0]

    @cached_property
    def max_reach(self) -> float:
        """Longest achievable thigh-joint-to-foot distance [m]."""
        return self.planar_reach_bounds[1]

    @cached_property
    def contact_depth(self) -> float:
        """Hip joint to the point that actually touches the ground.

        One foot radius below the foot link origin. This is the number to
        compare against a measured standing height; ``foot_origin_depth`` is the
        number to hand to inverse kinematics.
        """
        return self.posture.foot_origin_depth + self.kinematics.foot_radius

    def clip_joints(self, q: np.ndarray) -> np.ndarray:
        """Clip a (..., 12) joint array to the URDF position limits."""
        return np.clip(q, self.q_lower, self.q_upper)


def load_robot_config(path: str | Path | None = None) -> RobotConfig:
    """Convenience wrapper matching the loader style used elsewhere."""
    return RobotConfig.load(path)
