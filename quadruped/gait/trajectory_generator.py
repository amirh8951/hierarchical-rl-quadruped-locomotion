"""The trajectory generator — the analytic gait the RL layer corrects.

This is the middle layer of the control stack. It turns a velocity command and a
subgoal into twelve reference joint angles, with no learning involved:

.. code-block:: text

    subgoal (gait, frequency, swing height, stride, body height)
        |
    gait clock ──> per-leg stance/swing  ──> foot targets (base frame)
        |                                        |
    Raibert placement ──────────────────────────>|
                                                 v
                                      analytic IK ──> q_ref (12)

Two roles, and both matter:

1. **Prior knowledge.** The policy starts from something that already walks, so
   it spends its samples refining locomotion instead of discovering that legs
   should move in a cycle. This is what makes the project trainable on a
   CPU-only machine — residual-over-TG converges in roughly 5-15 M steps against
   30-100 M for end-to-end.
2. **Interpretable subgoal space.** Because the generator is parameterised by
   physically meaningful quantities, the manager's action space *means*
   something ("trot at 2.5 Hz lifting 8 cm"), which is what makes the hierarchy
   analysable rather than a black box stacked on a black box.

The generator is deliberately open-loop in everything except the Raibert
feedback term. Anything reactive belongs in the learned residual, so that
ablating the residual leaves a clean, well-defined baseline to compare against.

Uneven terrain
--------------
Three assumptions of flat ground, and what is done about each:

1. **Foot targets were expressed in the base frame.** When the trunk pitches
   into a slope, "straight down" in the base frame stops being straight down in
   the world, so the whole foot plan tilts with the body and the error compounds
   with every step. *Fixed*: pass ``rot_base_to_world`` and targets are planned
   in a **gravity-aligned, yaw-only frame** and rotated into the base frame only
   at the last moment, just before inverse kinematics.
2. **Touchdown height was a constant.** *Fixed*: pass ``terrain_offsets``, the
   height of the ground under each foot relative to the ground under the body,
   and each foot lands on the terrain instead of on an imaginary plane.
3. **Body height was a constant.** *Already handled* by ``Subgoal.body_height``,
   which the manager drives from its terrain look-ahead.

Both new arguments default to ``None``, which reproduces the flat-ground
behaviour exactly — so the P2 baseline numbers remain the same measurements.

**Early and late contact are deliberately not handled here.** The clock still
says when a foot should land, and on rough ground it will be wrong. Absorbing
that is the residual worker's central job, and leaving the analytic layer naive
is what keeps the "no residual" ablation (E1) a clean, well-defined baseline
rather than a comparison against a controller that already solved half the
problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quadruped.gait.foot_placement import (
    DEFAULT_FEEDBACK_GAIN,
    _clip_norm,
    default_foot_positions,
    stance_offsets,
    touchdown_offsets,
)
from quadruped.gait.foot_trajectory import DEFAULT_PROFILE, swing_position
from quadruped.gait.gait_library import GaitParams, get_gait
from quadruped.gait.gait_schedule import GaitSchedule, ScheduleState
from quadruped.robot.a1_config import N_LEGS, RobotConfig
from quadruped.robot.kinematics import LegKinematics


@dataclass
class Subgoal:
    """What the manager hands down; also what the scripted randomiser samples.

    Deltas are applied on top of the gait preset rather than replacing it, so
    the manager's action space stays bounded and centred on something sane, and
    a zero action is always a valid gait.
    """

    gait: GaitParams
    frequency: float | None = None       # Hz; None -> the gait's nominal
    swing_height: float | None = None    # m;  None -> the gait's nominal
    stride_scale: tuple[float, float] = (1.0, 1.0)   # scales (x, y) stride
    body_height: float = 0.28            # hip-to-foot depth held in stance [m]
    stance_width_offset: float = 0.0     # widen (+) or narrow (-) the stance [m]

    def resolved_frequency(self) -> float:
        f = self.gait.frequency if self.frequency is None else self.frequency
        lo, hi = self.gait.freq_range
        return float(np.clip(f, lo, hi))

    def resolved_swing_height(self) -> float:
        h = self.gait.swing_height if self.swing_height is None else self.swing_height
        lo, hi = self.gait.swing_height_range
        return float(np.clip(h, lo, hi))


def horizontal_to_base(rot_base_to_world: np.ndarray) -> np.ndarray:
    """Rotation taking a vector from the gravity-aligned frame into the base frame.

    The horizontal frame H shares the base's *yaw* and has zero roll and pitch,
    so its z axis is world-up whatever the body is doing. With ``R_wb`` the
    base-to-world rotation and ``R_wh = Rz(yaw)``::

        p_base = R_wb^T @ R_wh @ p_horizontal

    Planning in H and converting at the end is what stops a pitched trunk from
    tilting the entire foot plan with it. Pure NumPy on purpose: the gait package
    stays independent of the simulator, so it can be tested without one.
    """
    R_wb = np.asarray(rot_base_to_world, dtype=np.float64).reshape(3, 3)
    yaw = np.arctan2(R_wb[1, 0], R_wb[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    R_wh = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return R_wb.T @ R_wh


@dataclass
class TGOutput:
    """Everything one generator step produced.

    The extras beyond ``q_ref`` are not incidental: foot targets feed the
    clearance and slip rewards, the schedule feeds the phase observation, and
    the contact schedule feeds the reward terms that compare intended contact
    against actual contact.
    """

    q_ref: np.ndarray                # (12,) reference joint angles [rad]
    foot_targets_base: np.ndarray    # (4, 3) foot link-origin targets, base frame
    schedule: ScheduleState
    frequency: float
    swing_height: float
    reach_error: np.ndarray = field(default_factory=lambda: np.zeros(N_LEGS))


class TrajectoryGenerator:
    """Analytic multi-gait foot trajectory generator with Raibert placement."""

    def __init__(
        self,
        config: RobotConfig,
        kinematics: LegKinematics | None = None,
        swing_profile: str = DEFAULT_PROFILE,
        feedback_gain: float = DEFAULT_FEEDBACK_GAIN,
        continuous_stance: bool = True,
    ) -> None:
        self.cfg = config
        self.kin = kinematics if kinematics is not None else LegKinematics(config)
        self.swing_profile = swing_profile
        self.feedback_gain = feedback_gain
        #: Start each stance sweep where the swing put the foot down, and sweep
        #: it backward at the commanded hip velocity. ``False`` is the v1 rule
        #: (``stance_offsets`` as a pure function of stance phase), which jumps
        #: the planted foot back to ``+half_stroke`` at touchdown and throws
        #: away the Raibert correction. See :meth:`_continuous_stance`.
        self.continuous_stance = continuous_stance

        self.schedule = GaitSchedule(get_gait("trot"))
        # Where each foot left the ground. Swings interpolate from here, so it
        # must be latched at lift-off rather than recomputed: recomputing would
        # let the start of the arc drift during the swing and produce a
        # discontinuous command.
        self._liftoff_pos = np.zeros((N_LEGS, 3))
        self._last_targets = np.zeros((N_LEGS, 3))
        # Continuous stance: the Raibert correction each foot landed with,
        # latched at touchdown and carried through the stance.
        self._stance_shift = np.zeros((N_LEGS, 2))

    # ------------------------------------------------------------------ reset --
    def reset(
        self,
        gait: str | int | GaitParams = "trot",
        phase: float = 0.0,
        body_height: float | None = None,
        terrain_offsets: np.ndarray | None = None,
    ) -> TGOutput:
        """Reset the clock and place every foot at its neutral stance position.

        ``terrain_offsets`` (as in :meth:`step`) puts each neutral foot on the
        ground under it instead of on the plane under the body, so a robot
        spawned on a slope or a step starts with every foot reaching the ground.
        """
        g = get_gait(gait)
        self.schedule.reset(phase=phase, gait=g)

        h = self.cfg.posture.foot_origin_depth if body_height is None else body_height
        neutral = default_foot_positions(
            self.cfg.hip_origins, self.cfg.abduction_signs,
            self.cfg.kinematics.l1, h,
        )
        if terrain_offsets is not None:
            neutral[:, 2] += np.asarray(terrain_offsets, dtype=np.float64).reshape(N_LEGS)
        self._liftoff_pos = neutral.copy()
        self._last_targets = neutral.copy()
        # No foot has landed yet, so there is no correction to carry.
        self._stance_shift[:] = 0.0

        return self.compute(
            Subgoal(gait=g, body_height=h),
            command=np.zeros(3),
            v_actual=np.zeros(3),
            terrain_offsets=terrain_offsets,
        )

    # ------------------------------------------------------------------- step --
    def step(
        self,
        dt: float,
        subgoal: Subgoal,
        command: np.ndarray,
        v_actual: np.ndarray | None = None,
        rot_base_to_world: np.ndarray | None = None,
        terrain_offsets: np.ndarray | None = None,
    ) -> TGOutput:
        """Advance the clock by ``dt`` and return the new reference pose.

        Args:
            dt: control timestep [s].
            subgoal: gait and shape parameters (from the manager, or scripted).
            command: ``(3,)`` desired ``[vx, vy, yaw_rate]`` in the base frame.
            v_actual: ``(3,)`` measured body velocity, for Raibert feedback.
                ``None`` disables feedback, giving a purely open-loop gait.
            rot_base_to_world: ``(3, 3)``; enables gravity-aligned planning.
            terrain_offsets: ``(4,)`` ground height under each foot relative to
                the ground under the body [m].
        """
        if subgoal.gait is not self.schedule.gait:
            self.schedule.gait = subgoal.gait
        self.schedule.step(dt, subgoal.resolved_frequency())
        return self.compute(subgoal, command, v_actual,
                            rot_base_to_world, terrain_offsets)

    # ---------------------------------------------------------------- compute --
    def compute(
        self,
        subgoal: Subgoal,
        command: np.ndarray,
        v_actual: np.ndarray | None = None,
        rot_base_to_world: np.ndarray | None = None,
        terrain_offsets: np.ndarray | None = None,
    ) -> TGOutput:
        """Foot targets and joint angles for the clock's current position.

        With both optional arguments ``None`` this is exactly the flat-ground
        generator the P2 baseline was measured with.
        """
        command = np.asarray(command, dtype=np.float64)
        v_cmd = command[:2]
        yaw_rate = float(command[2]) if command.size > 2 else 0.0
        v_meas = v_cmd if v_actual is None else np.asarray(v_actual, dtype=np.float64)[:2]

        state = self.schedule.state()
        freq = subgoal.resolved_frequency()
        height = subgoal.resolved_swing_height()
        gait = subgoal.gait

        stance_duration = gait.duty_factor / freq
        scale = np.asarray(subgoal.stride_scale, dtype=np.float64)

        neutral = default_foot_positions(
            self.cfg.hip_origins, self.cfg.abduction_signs,
            self.cfg.kinematics.l1, subgoal.body_height,
            stance_width_offset=subgoal.stance_width_offset,
        )

        # -- swing: arc from lift-off to the Raibert touchdown target ---------
        td_xy = touchdown_offsets(
            v_cmd, v_meas, yaw_rate, stance_duration,
            self.cfg.hip_origins, feedback_gain=self.feedback_gain,
            max_stride=gait.max_stride,
        ) * scale

        # -- stance: sweep backward under the body ---------------------------
        stance_xy = stance_offsets(
            state.stance_phase, v_cmd, yaw_rate, stance_duration,
            self.cfg.hip_origins, max_stride=gait.max_stride,
        ) * scale
        if self.continuous_stance:
            half = stance_offsets(
                np.zeros(N_LEGS), v_cmd, yaw_rate, stance_duration,
                self.cfg.hip_origins, max_stride=gait.max_stride,
            ) * scale
            # v1's stroke can exceed max_stride by the stride scale; keep it whole.
            limit = gait.max_stride * max(1.0, float(np.max(np.abs(scale))))
            stance_xy = self._continuous_stance(stance_xy, td_xy, half, limit)

        # -- terrain: lift the whole per-leg plan onto the ground under it -----
        # A single z offset per leg, applied to stance and touchdown alike. The
        # swing arc then interpolates between two points that are both on the
        # terrain, so the foot rises from real ground and lands on real ground
        # rather than tracking a plane that only exists on flat floors.
        if terrain_offsets is not None:
            dz = np.asarray(terrain_offsets, dtype=np.float64).reshape(N_LEGS)
            neutral = neutral.copy()
            neutral[:, 2] += dz

        p_touchdown = neutral.copy()
        p_touchdown[:, :2] += td_xy

        # Latch lift-off positions for legs that have just left the ground.
        liftoff_now = self.schedule.liftoff_events()
        if np.any(liftoff_now):
            self._liftoff_pos[liftoff_now] = self._last_targets[liftoff_now]

        swung = swing_position(
            state.swing_phase, self._liftoff_pos, p_touchdown, height,
            profile=self.swing_profile,
        )

        p_stance = neutral.copy()
        p_stance[:, :2] += stance_xy

        # -- gravity alignment, swing legs only --------------------------------
        # Level the *swing* arc with the world, so a foot lifted 9 cm clears
        # 9 cm of ground rather than 9 cm measured off a tilted trunk. Two
        # details, both learned the hard way:
        #
        # 1. Rotate the **hip-to-foot vector**, not the base-frame position.
        #    The hip joints are bolted to the trunk and do not move when it
        #    tilts; rotating the hip offset too swung the front hips downward,
        #    inverse kinematics chased them, and the trunk pitched to -31 deg
        #    and stayed there.
        # 2. **Stance legs are excluded.** A planted foot cannot move, so
        #    feeding trunk attitude into its commanded position makes the PD
        #    push against the ground, which pitches the trunk further -- a
        #    feedback loop through the terrain. Measured on flat ground at a
        #    0.5 m/s command: correcting every leg gave vx = -0.453 m/s and a
        #    fall at 1.2 s; correcting swing legs only gives +0.423 m/s and a
        #    full episode. It is also the physically right split, because the
        #    stance target is already body-referenced through a hip that moves
        #    with the trunk, so correcting it double-counts the same rotation.
        if rot_base_to_world is not None:
            R = horizontal_to_base(rot_base_to_world)
            hips = self.cfg.hip_origins
            swung = hips + (swung - hips) @ R.T

        targets = np.where(state.in_stance[:, None], p_stance, swung)
        self._last_targets = targets.copy()
        targets_base = targets

        # -- inverse kinematics ------------------------------------------------
        p_leg = self.kin.base_to_leg(targets_base)
        q_ref = self.kin.inverse(p_leg, clip=True)
        reach_err = np.linalg.norm(self.kin.forward(q_ref) - p_leg, axis=-1)

        return TGOutput(
            q_ref=q_ref,
            foot_targets_base=targets_base,
            schedule=state,
            frequency=freq,
            swing_height=height,
            reach_error=reach_err,
        )

    def _continuous_stance(
        self,
        sweep: np.ndarray,
        td_xy: np.ndarray,
        half: np.ndarray,
        limit: float,
    ) -> np.ndarray:
        """(4, 2) stance offsets that start where the foot was put down.

        The v1 rule, ``stance_offsets(stance_phase)`` alone, starts every stance
        at ``+half_stroke`` whatever the touchdown point was. The Raibert term
        moves the touchdown point, so at touchdown the planted foot's target
        jumped by exactly that correction, and a planted foot cannot move: the
        leg pushed the *body* instead, undoing the correction. When the robot is
        slower than commanded (uphill) the foot lands further back, the target
        jumps forward, the body is pushed backward, the robot gets slower still.
        T4 measured it: told to walk uphill at 0.5 m/s, the prior went 1.8-2.2 m
        *down* a 5-20 deg slope in 10 s, and with the Raibert gain at 0 it
        climbed (experiments/2026-12_slope/NOTES.md, cause 2).

        Here the correction each foot landed with, ``td_xy - half``, is latched
        at touchdown and added to the whole stance sweep. The stance then starts
        at the touchdown target and still sweeps at the commanded hip velocity,
        so the correction survives until lift-off instead of being undone in
        the first control step. With ``v_actual == v_cmd`` the correction is 0
        and this is exactly the v1 sweep; it is also 0 after a reset, before any
        foot has landed.

        A latched shift rather than a stance integrated from the touchdown
        point: integrating made the first stance after a reset (begun under the
        hip with a zero command) sweep up to a full stroke further back than v1
        and leave the leg's workspace (3.5 mm reach error, walk, at
        ``[0.6, 0.2, 0.4]``).
        """
        landed = self.schedule.touchdown_events()
        if np.any(landed):
            self._stance_shift[landed] = td_xy[landed] - half[landed]
        # Same workspace guard as the touchdown target (see touchdown_offsets).
        return _clip_norm(sweep + self._stance_shift, limit)

    # ------------------------------------------------------------------ props --
    @property
    def phase(self) -> float:
        return self.schedule.phase

    @property
    def gait(self) -> GaitParams:
        return self.schedule.gait

    def __repr__(self) -> str:
        return (
            f"TrajectoryGenerator(gait={self.gait.name!r}, phase={self.phase:.3f}, "
            f"profile={self.swing_profile!r})"
        )
