"""Domain randomisation — the only sim-to-real measure this project has.

The thesis is simulation-only, so randomisation is not here to guarantee a
transfer that will never be attempted. It is here for two things that matter
even without hardware:

1. **It stops the policy solving the simulator instead of the task.** A policy
   trained against one exact mass, one exact friction and zero latency will
   exploit all three, and the resulting gait is a statement about PyBullet
   rather than about locomotion.
2. **It is what makes the robustness result reportable.** "Tracks velocity to
   9% across a +-15% mass range and 0.4-1.25 friction" is a claim; "tracks
   velocity to 9%" on fixed parameters is a fit.

What is randomised, and what PyBullet actually allows
------------------------------------------------------
============== ============================== ==============================
Parameter      Range                          Applied
============== ============================== ==============================
trunk mass     x [0.85, 1.15]                 ``changeDynamics(mass=)``
payload        0-2 kg at +-8 cm               added mass + offset gravity
foot friction  [0.4, 1.25]                    ``changeDynamics(lateral=)``
kp             x [0.9, 1.1]                   controller
kd             x [0.9, 1.1]                   controller
motor strength x [0.9, 1.1] per joint         torque multiplier
latency        0-2 control steps              action buffer
pushes         up to 0.6 m/s every ~8 s       ``resetBaseVelocity``
============== ============================== ==============================

**Centre-of-mass offset is an approximation and says so.** PyBullet exposes no
way to move a link's centre of mass after the URDF is loaded. A shifted CoM is
therefore modelled as a *payload*: extra mass on the trunk plus a constant
downward force applied at an offset point, which reproduces the gravitational
moment exactly and the rotational inertia only approximately. That is the part
of the model most worth stating plainly, because an unstated approximation in a
randomisation range is indistinguishable from a bug.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pybullet as p

from quadruped.robot.a1_config import N_JOINTS


@dataclass
class RandomizationRanges:
    """Every range is multiplicative unless the name says otherwise."""

    trunk_mass: tuple[float, float] = (0.85, 1.15)
    payload_kg: tuple[float, float] = (0.0, 2.0)
    payload_offset_m: float = 0.08
    #: Absolute foot friction. The A1's URDF specifies **0.5**, which is the
    #: bottom third of this range on purpose — measured, the analytic generator
    #: degrades sharply as grip rises, because it has no contact feedback and
    #: depends on a little foot slip to absorb its own placement error:
    #:
    #:     mu   0.25  0.40  0.50  0.60  0.80  1.00  1.25
    #:     vx   0.467 0.421 0.416 0.359 0.250 0.266 0.076   (command 0.50 m/s)
    #:
    #: So this range is not decoration. It spans 17% to 85% velocity error for
    #: the no-residual baseline, which makes friction robustness one of the
    #: clearest things the learned layer has to earn (**E1**).
    foot_friction: tuple[float, float] = (0.4, 1.25)
    restitution: tuple[float, float] = (0.0, 0.2)
    kp_scale: tuple[float, float] = (0.9, 1.1)
    kd_scale: tuple[float, float] = (0.9, 1.1)
    motor_strength: tuple[float, float] = (0.9, 1.1)
    latency_steps: tuple[int, int] = (0, 2)
    push_interval_s: float = 8.0
    push_velocity: float = 0.6
    init_joint_noise: float = 0.05      # rad
    init_yaw_noise: float = np.pi       # rad; full heading randomisation
    init_height_noise: float = 0.02     # m

    @classmethod
    def off(cls) -> RandomizationRanges:
        """Everything pinned to nominal — for evaluation and for E-condition A/B."""
        return cls(
            trunk_mass=(1.0, 1.0), payload_kg=(0.0, 0.0), payload_offset_m=0.0,
            # 0.5 is the A1 URDF's own foot friction, not a round number. The
            # first version said 1.0 here, which silently *doubled* the grip
            # whenever randomisation was "off" — and grip is not a benign knob:
            # the analytic gait degrades from 17% to 85% velocity error between
            # mu 0.5 and 1.25. It also matters as the centre a partial
            # randomisation stage blends out from.
            foot_friction=(0.5, 0.5), restitution=(0.0, 0.0),
            kp_scale=(1.0, 1.0), kd_scale=(1.0, 1.0), motor_strength=(1.0, 1.0),
            latency_steps=(0, 0), push_interval_s=float("inf"), push_velocity=0.0,
            init_joint_noise=0.0, init_yaw_noise=0.0, init_height_noise=0.0,
        )


@dataclass
class SampledParameters:
    """One episode's draw. Logged, so a surprising episode can be reproduced."""

    trunk_mass_scale: float = 1.0
    payload_kg: float = 0.0
    payload_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    foot_friction: float = 1.0
    restitution: float = 0.0
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    motor_strength: np.ndarray = field(default_factory=lambda: np.ones(N_JOINTS))
    latency_steps: int = 0

    def as_dict(self) -> dict[str, float]:
        return {
            "trunk_mass_scale": self.trunk_mass_scale,
            "payload_kg": self.payload_kg,
            "payload_offset_x": float(self.payload_offset[0]),
            "payload_offset_y": float(self.payload_offset[1]),
            "foot_friction": self.foot_friction,
            "restitution": self.restitution,
            "kp_scale": self.kp_scale,
            "kd_scale": self.kd_scale,
            "motor_strength_mean": float(np.mean(self.motor_strength)),
            "latency_steps": float(self.latency_steps),
        }


class DomainRandomizer:
    """Draws and applies one parameter set per episode.

    Args:
        robot: the :class:`~quadruped.robot.a1.A1Robot` to perturb.
        ranges: what to draw from. :meth:`RandomizationRanges.off` disables all.
        rng: the env's generator, so an episode is reproducible from its seed.
    """

    def __init__(
        self,
        robot,
        ranges: RandomizationRanges | None = None,
        *,
        rng: np.random.Generator | None = None,
        enabled: bool = True,
    ) -> None:
        self.robot = robot
        self.ranges = ranges if ranges is not None else RandomizationRanges()
        self.rng = rng if rng is not None else np.random.default_rng()
        self.enabled = enabled
        self.params = SampledParameters()
        self._action_buffer: deque = deque()
        self._since_push = 0.0

    # ------------------------------------------------------------- lifecycle --
    def reset(self) -> SampledParameters:
        """Draw a new parameter set and push it into the simulator."""
        self.params = self._sample() if self.enabled else SampledParameters()
        self._apply()
        self._action_buffer = deque(maxlen=max(self.params.latency_steps + 1, 1))
        self._since_push = 0.0
        return self.params

    def _sample(self) -> SampledParameters:
        r = self.rng
        g = self.ranges
        offset = np.zeros(3)
        payload = float(r.uniform(*g.payload_kg))
        if g.payload_offset_m > 0.0 and payload > 0.0:
            offset[:2] = r.uniform(-g.payload_offset_m, g.payload_offset_m, size=2)
        return SampledParameters(
            trunk_mass_scale=float(r.uniform(*g.trunk_mass)),
            payload_kg=payload,
            payload_offset=offset,
            foot_friction=float(r.uniform(*g.foot_friction)),
            restitution=float(r.uniform(*g.restitution)),
            kp_scale=float(r.uniform(*g.kp_scale)),
            kd_scale=float(r.uniform(*g.kd_scale)),
            motor_strength=r.uniform(*g.motor_strength, size=N_JOINTS),
            latency_steps=int(r.integers(g.latency_steps[0], g.latency_steps[1] + 1)),
        )

    def _apply(self) -> None:
        # Disabled means *the model exactly as the URDF defines it*, not "the
        # nominal value I happened to write in a range". Those are different,
        # and the difference was a real bug: `off()` pinned foot friction to
        # 1.0 while the A1's URDF specifies 0.5, so switching randomisation off
        # doubled the grip. That is not a subtle effect -- see
        # `foot_friction` below -- and it silently degraded every evaluation
        # run and every recorded video.
        if not self.enabled:
            return

        pr = self.params
        cfg = self.robot.cfg
        # Payload rides on the trunk: its weight is added to the mass here and
        # its *moment* is applied separately in `apply_payload_force`.
        mass = cfg.mass["trunk"] * pr.trunk_mass_scale + pr.payload_kg
        p.changeDynamics(self.robot.body_id, -1, mass=mass,
                         physicsClientId=self.robot.client)
        for lid in self.robot.foot_link_ids:
            p.changeDynamics(
                self.robot.body_id, lid,
                lateralFriction=pr.foot_friction, restitution=pr.restitution,
                physicsClientId=self.robot.client,
            )

    # ------------------------------------------------------------- per-step --
    def apply_payload_force(self) -> None:
        """Apply the payload's weight at its offset, in the trunk frame.

        This is the CoM shift, modelled as a moment rather than as a moved
        centre of mass. It reproduces the static tilt a badly-packed robot has
        and omits the change in rotational inertia, which is the smaller effect
        for a 2 kg payload on a 13.7 kg robot.
        """
        if self.params.payload_kg <= 0.0:
            return
        p.applyExternalForce(
            self.robot.body_id, -1,
            forceObj=[0.0, 0.0, -self.params.payload_kg * 9.81],
            posObj=self.params.payload_offset.tolist(),
            flags=p.LINK_FRAME, physicsClientId=self.robot.client,
        )

    def delay(self, action: np.ndarray) -> np.ndarray:
        """Return the action from ``latency_steps`` control steps ago.

        Real actuators do not receive a command the instant a policy emits it.
        A policy trained with zero latency learns a control law that depends on
        acting instantly and degrades sharply when it cannot.
        """
        self._action_buffer.append(np.asarray(action, dtype=np.float64).copy())
        if self.params.latency_steps <= 0:
            return self._action_buffer[-1]
        if len(self._action_buffer) <= self.params.latency_steps:
            return self._action_buffer[0]
        return self._action_buffer[-(self.params.latency_steps + 1)]

    def scale_torque(self, tau: np.ndarray) -> np.ndarray:
        """Per-joint actuator strength variation."""
        return np.asarray(tau, dtype=np.float64) * self.params.motor_strength

    def gains(self, kp: float, kd: float) -> tuple[float, float]:
        return kp * self.params.kp_scale, kd * self.params.kd_scale

    def maybe_push(self, dt: float) -> bool:
        """Randomly shove the robot. Returns True if a push was applied.

        Recovery from a disturbance is the clearest single demonstration that a
        controller is doing feedback rather than replaying a trajectory, and it
        is a good figure.
        """
        if not self.enabled or self.ranges.push_velocity <= 0.0:
            return False
        self._since_push += dt
        if self._since_push < self.ranges.push_interval_s:
            return False
        self._since_push = 0.0

        lin, ang = p.getBaseVelocity(self.robot.body_id,
                                     physicsClientId=self.robot.client)
        kick = self.rng.uniform(-self.ranges.push_velocity,
                                self.ranges.push_velocity, size=2)
        p.resetBaseVelocity(
            self.robot.body_id,
            linearVelocity=[lin[0] + kick[0], lin[1] + kick[1], lin[2]],
            angularVelocity=list(ang), physicsClientId=self.robot.client,
        )
        return True

    # ------------------------------------------------------------ init state --
    def initial_pose(self, base_height: float, q_nominal: np.ndarray) \
            -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(base_pos, base_quat, q)`` for a randomised episode start.

        Yaw is randomised over the full circle by default: with terrain features
        that have a direction (stairs, slopes), a robot that always starts facing
        +x only ever learns to climb one way.
        """
        g = self.ranges
        if not self.enabled:
            return (np.array([0.0, 0.0, base_height]),
                    np.array([0.0, 0.0, 0.0, 1.0]), q_nominal.copy())

        yaw = float(self.rng.uniform(-g.init_yaw_noise, g.init_yaw_noise))
        quat = np.asarray(p.getQuaternionFromEuler([0.0, 0.0, yaw]))
        dz = float(self.rng.uniform(0.0, g.init_height_noise))
        q = q_nominal + self.rng.normal(0.0, g.init_joint_noise, size=N_JOINTS) \
            if g.init_joint_noise > 0 else q_nominal.copy()
        return np.array([0.0, 0.0, base_height + dz]), quat, q

    def __repr__(self) -> str:
        return f"DomainRandomizer(enabled={self.enabled}, {self.params.as_dict()})"
