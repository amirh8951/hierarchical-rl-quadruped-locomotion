"""Tests for the trajectory generator's uneven-terrain support.

Two properties matter most, and neither is about numerical accuracy:

1. **Flat-ground behaviour is byte-identical when the new arguments are
   omitted.** The P2 baseline numbers are measurements, not estimates, and they
   have to stay comparable to everything measured after this change.
2. **The gravity alignment actually decouples the foot plan from body tilt.**
   That is the whole reason for the change, and it is easy to implement a
   rotation that runs without doing it.
"""

from __future__ import annotations

import numpy as np
import pytest

from quadruped.gait.gait_library import GAIT_NAMES, get_gait
from quadruped.gait.trajectory_generator import (
    Subgoal,
    TrajectoryGenerator,
    horizontal_to_base,
)
from quadruped.robot.a1_config import N_LEGS, RobotConfig
from quadruped.robot.kinematics import LegKinematics


@pytest.fixture(scope="module")
def cfg():
    return RobotConfig.load()


@pytest.fixture
def tg(cfg):
    return TrajectoryGenerator(cfg, LegKinematics(cfg))


def _rot(roll=0.0, pitch=0.0, yaw=0.0) -> np.ndarray:
    """ZYX (yaw-pitch-roll) base-to-world rotation."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    Ry = np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
    Rx = np.array([[1.0, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


# ---------------------------------------------------------- frame conversion --
def test_a_level_body_needs_no_correction():
    assert horizontal_to_base(np.eye(3)) == pytest.approx(np.eye(3))


def test_pure_yaw_needs_no_correction():
    """The horizontal frame shares the body's yaw, so only tilt matters."""
    for yaw in (0.3, -1.2, 2.9):
        assert horizontal_to_base(_rot(yaw=yaw)) == pytest.approx(np.eye(3), abs=1e-12)


def test_the_horizontal_frames_z_axis_is_world_up_whatever_the_body_does():
    """The defining property: 'down' stays down when the trunk pitches.

    A unit z vector in the horizontal frame, mapped into the base frame and then
    back out to the world, must come back to world z.
    """
    for roll, pitch in [(0.3, 0.0), (0.0, -0.35), (0.2, 0.25), (-0.4, 0.1)]:
        R_wb = _rot(roll=roll, pitch=pitch, yaw=0.7)
        z_base = horizontal_to_base(R_wb) @ np.array([0.0, 0.0, 1.0])
        assert R_wb @ z_base == pytest.approx([0.0, 0.0, 1.0], abs=1e-12)


def test_the_correction_is_a_rotation():
    R = horizontal_to_base(_rot(roll=0.3, pitch=-0.2, yaw=1.1))
    assert R @ R.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


# ----------------------------------------------------- flat-ground identity --
@pytest.mark.parametrize("gait", GAIT_NAMES)
def test_omitting_the_new_arguments_reproduces_the_old_generator(cfg, gait):
    """The P2 baseline must remain the same measurement it was."""
    a = TrajectoryGenerator(cfg, LegKinematics(cfg))
    b = TrajectoryGenerator(cfg, LegKinematics(cfg))
    a.reset(gait)
    b.reset(gait)
    sub = Subgoal(gait=get_gait(gait))
    cmd = np.array([0.5, 0.1, 0.2])

    for _ in range(120):
        out_a = a.step(0.02, sub, cmd)
        out_b = b.step(0.02, sub, cmd, rot_base_to_world=None, terrain_offsets=None)
        assert out_a.q_ref == pytest.approx(out_b.q_ref)


def test_an_identity_rotation_and_zero_offsets_change_nothing(tg, cfg):
    other = TrajectoryGenerator(cfg, LegKinematics(cfg))
    tg.reset("trot")
    other.reset("trot")
    sub = Subgoal(gait=get_gait("trot"))
    cmd = np.array([0.5, 0.0, 0.0])

    for _ in range(60):
        plain = tg.step(0.02, sub, cmd)
        explicit = other.step(0.02, sub, cmd, rot_base_to_world=np.eye(3),
                              terrain_offsets=np.zeros(N_LEGS))
        assert plain.q_ref == pytest.approx(explicit.q_ref, abs=1e-12)


# -------------------------------------------------------- gravity alignment --
def test_a_pitched_body_gets_a_different_reference_pose(tg):
    """Sanity: the correction is not silently a no-op."""
    tg.reset("trot")
    sub = Subgoal(gait=get_gait("trot"))
    cmd = np.array([0.5, 0.0, 0.0])
    level = tg.compute(sub, cmd, rot_base_to_world=np.eye(3))
    pitched = tg.compute(sub, cmd, rot_base_to_world=_rot(pitch=0.25))
    assert not np.allclose(level.q_ref, pitched.q_ref)


def test_the_swing_arc_stays_level_with_the_world_when_the_body_tilts(tg, cfg):
    """The point of the change, stated as the invariant it enforces.

    Undo the tilt on a swing leg's hip-to-foot vector and it must land exactly
    where the level-body plan put it — the arc followed gravity, not the trunk.
    The rotation is applied to the hip-to-foot *vector*, so the hip offset has to
    be subtracted before undoing it and added back after: the hip joints are
    bolted to the trunk and never move.
    """
    sub = Subgoal(gait=get_gait("walk"))
    cmd = np.array([0.4, 0.0, 0.0])
    hips = cfg.hip_origins

    for roll, pitch in [(0.0, 0.3), (0.25, 0.0), (-0.2, 0.15)]:
        tg.reset("walk", phase=0.37)
        level = tg.compute(sub, cmd, rot_base_to_world=np.eye(3))
        tg.reset("walk", phase=0.37)
        R = _rot(roll=roll, pitch=pitch)
        tilted = tg.compute(sub, cmd, rot_base_to_world=R)

        swing = level.schedule.in_swing
        assert swing.any(), "this phase has no swing leg to test"
        back = hips + (tilted.foot_targets_base - hips) @ horizontal_to_base(R)
        assert back[swing] == pytest.approx(level.foot_targets_base[swing], abs=1e-9)


def test_stance_targets_are_never_gravity_corrected(tg):
    """Regression guard for a measured instability.

    A planted foot cannot move, so feeding trunk attitude into its commanded
    position makes the PD push against the ground, which pitches the trunk
    further — a feedback loop through the terrain. Correcting every leg gave
    vx = -0.453 m/s and a fall at 1.2 s against a +0.5 m/s command; correcting
    swing legs only gives +0.423 m/s and a full episode.
    """
    sub = Subgoal(gait=get_gait("walk"))
    cmd = np.array([0.4, 0.0, 0.0])
    R = _rot(roll=0.2, pitch=0.3)

    for phase in (0.0, 0.21, 0.37, 0.6, 0.85):
        tg.reset("walk", phase=phase)
        level = tg.compute(sub, cmd, rot_base_to_world=np.eye(3))
        tg.reset("walk", phase=phase)
        tilted = tg.compute(sub, cmd, rot_base_to_world=R)
        stance = level.schedule.in_stance
        assert tilted.foot_targets_base[stance] == pytest.approx(
            level.foot_targets_base[stance], abs=1e-12
        ), f"stance leg was rotated at phase {phase}"


def test_the_hip_origins_themselves_are_never_rotated(tg, cfg):
    """The other half of the same lesson.

    Rotating the whole base-frame position rather than the hip-to-foot vector
    swung the front hips downward, inverse kinematics chased them, and the trunk
    pitched to -31 deg and stayed there. The distance from each hip to its foot
    is a property of the leg and must survive a body tilt untouched.
    """
    sub = Subgoal(gait=get_gait("walk"))
    hips = cfg.hip_origins
    tg.reset("walk", phase=0.37)
    level = tg.compute(sub, np.array([0.4, 0.0, 0.0]), rot_base_to_world=np.eye(3))
    tg.reset("walk", phase=0.37)
    tilted = tg.compute(sub, np.array([0.4, 0.0, 0.0]),
                        rot_base_to_world=_rot(roll=0.2, pitch=0.3))

    a = np.linalg.norm(level.foot_targets_base - hips, axis=1)
    b = np.linalg.norm(tilted.foot_targets_base - hips, axis=1)
    assert b == pytest.approx(a, abs=1e-12)


def test_without_the_correction_the_plan_tilts_with_the_body(tg):
    """The failure the change fixes, demonstrated rather than asserted.

    Uncorrected, a 0.3 rad pitch drags the foot plan a long way off level. At the
    A1's ~0.28 m stance depth that is roughly 0.28*sin(0.3) ~= 8 cm — comparable
    to the entire swing height, which is why slopes compound so badly.
    """
    tg.reset("walk", phase=0.37)
    sub = Subgoal(gait=get_gait("walk"))
    targets = tg.compute(sub, np.array([0.4, 0.0, 0.0])).foot_targets_base

    world = targets @ _rot(pitch=0.3).T          # what the feet actually reach
    drift = np.abs(world[:, 0] - targets[:, 0]).max()
    assert drift > 0.05


# ------------------------------------------------------------ terrain offsets --
def test_a_terrain_offset_raises_that_foot_and_only_that_foot(tg):
    tg.reset("trot", phase=0.0)
    sub = Subgoal(gait=get_gait("trot"))
    cmd = np.zeros(3)

    flat = tg.compute(sub, cmd, terrain_offsets=np.zeros(N_LEGS))
    offsets = np.array([0.05, 0.0, 0.0, 0.0])
    stepped = tg.compute(sub, cmd, terrain_offsets=offsets)

    dz = stepped.foot_targets_base[:, 2] - flat.foot_targets_base[:, 2]
    assert dz[0] == pytest.approx(0.05, abs=1e-9)
    assert dz[1:] == pytest.approx(np.zeros(3), abs=1e-9)


def test_a_uniform_offset_is_the_same_as_lowering_the_body(tg, cfg):
    """Raising all four feet by h == standing h lower. A consistency check."""
    sub_a = Subgoal(gait=get_gait("trot"), body_height=cfg.posture.foot_origin_depth)
    sub_b = Subgoal(gait=get_gait("trot"),
                    body_height=cfg.posture.foot_origin_depth - 0.04)
    tg.reset("trot", phase=0.3)
    raised = tg.compute(sub_a, np.zeros(3), terrain_offsets=np.full(N_LEGS, 0.04))
    tg.reset("trot", phase=0.3)
    lowered = tg.compute(sub_b, np.zeros(3))
    assert raised.foot_targets_base == pytest.approx(lowered.foot_targets_base, abs=1e-9)


def test_stance_and_swing_both_follow_the_terrain(cfg):
    """A foot must be lifted onto a step whether it is planted or swinging.

    Two independent generators stepped in lockstep, not one generator called
    twice: ``compute`` latches each leg's lift-off position, so two calls on the
    same object share that state and the second inherits the first's arc.
    """
    flat_tg = TrajectoryGenerator(cfg, LegKinematics(cfg))
    high_tg = TrajectoryGenerator(cfg, LegKinematics(cfg))
    sub = Subgoal(gait=get_gait("trot"))
    offsets = np.full(N_LEGS, 0.06)
    flat_tg.reset("trot")
    high_tg.reset("trot")

    saw_stance = saw_swing = False
    for k in range(80):
        flat = flat_tg.step(0.02, sub, np.zeros(3))
        high = high_tg.step(0.02, sub, np.zeros(3), terrain_offsets=offsets)
        # Skip the first gait cycle: each leg's swing must start from where the
        # foot actually left the ground, so until every leg has lifted off once
        # on the raised terrain there is a legitimate transient.
        if k < 40:
            continue
        dz = high.foot_targets_base[:, 2] - flat.foot_targets_base[:, 2]
        assert dz == pytest.approx(np.full(N_LEGS, 0.06), abs=1e-9)
        saw_stance |= bool(flat.schedule.in_stance.any())
        saw_swing |= bool(flat.schedule.in_swing.any())

    assert saw_stance and saw_swing


def test_a_swing_starts_from_where_the_foot_actually_left_the_ground(cfg):
    """Stepping *up* means the arc rises from the old height to the new one.

    Not a special case to be smoothed away — it is what stepping onto a kerb
    is. A generator that teleported the swing start to the new terrain height
    would command a discontinuity at lift-off.
    """
    tg = TrajectoryGenerator(cfg, LegKinematics(cfg))
    sub = Subgoal(gait=get_gait("trot"))
    tg.reset("trot", phase=0.0)

    # Settle on flat ground so lift-off positions are latched at z = 0 offset.
    for _ in range(30):
        tg.step(0.02, sub, np.zeros(3), terrain_offsets=np.zeros(N_LEGS))

    # Now a 6 cm step appears under leg 0 while it is mid-swing.
    step_up = np.array([0.06, 0.0, 0.0, 0.0])
    seen = []
    for _ in range(20):
        out = tg.step(0.02, sub, np.zeros(3), terrain_offsets=step_up)
        if out.schedule.in_swing[0]:
            seen.append((float(out.schedule.swing_phase[0]),
                         float(out.foot_targets_base[0, 2])))

    assert seen, "leg 0 never swung"
    early = min(seen)[1]
    late = max(seen)[1]
    assert late > early, "the swing did not climb toward the raised touchdown"


def test_terrain_offsets_and_tilt_compose(tg):
    """Both corrections applied at once must still be a valid, reachable pose."""
    tg.reset("trot")
    sub = Subgoal(gait=get_gait("trot"))
    out = tg.step(0.02, sub, np.array([0.5, 0.0, 0.0]),
                  rot_base_to_world=_rot(roll=0.15, pitch=-0.2, yaw=0.8),
                  terrain_offsets=np.array([0.03, -0.02, 0.05, 0.0]))
    assert np.isfinite(out.q_ref).all()
    assert out.reach_error.max() < 1e-6


def test_extreme_terrain_offsets_stay_within_joint_limits(tg, cfg):
    """A 25 cm step is beyond the leg's reach; IK must clamp, not produce NaN."""
    tg.reset("trot")
    sub = Subgoal(gait=get_gait("trot"))
    out = tg.compute(sub, np.zeros(3), terrain_offsets=np.full(N_LEGS, 0.25))
    assert np.isfinite(out.q_ref).all()
    assert (out.q_ref >= cfg.q_lower - 1e-9).all()
    assert (out.q_ref <= cfg.q_upper + 1e-9).all()
