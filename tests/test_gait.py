"""Gait timing, swing shapes, foot placement, and the trajectory generator.

Everything here is pure NumPy — no simulator — so these tests are fast and
isolate gait logic from contact dynamics. The physics-level verdict (does it
actually walk?) is ``scripts/play_gait.py``, not a unit test.
"""

from __future__ import annotations

import numpy as np
import pytest

from quadruped.gait import foot_placement as fp
from quadruped.gait import foot_trajectory as ft
from quadruped.gait.gait_blender import GaitBlender, circular_lerp
from quadruped.gait.gait_library import (
    GAITS,
    GALLOP,
    N_GAITS,
    PACE,
    TROT,
    WALK,
    gait_index,
    get_gait,
    one_hot,
)
from quadruped.gait.gait_schedule import GaitSchedule, schedule_at
from quadruped.gait.trajectory_generator import Subgoal, TrajectoryGenerator
from quadruped.robot.a1_config import N_LEGS, RobotConfig
from quadruped.robot.kinematics import LegKinematics


@pytest.fixture(scope="module")
def cfg() -> RobotConfig:
    return RobotConfig.load()


@pytest.fixture(scope="module")
def kin(cfg) -> LegKinematics:
    return LegKinematics(cfg)


# ------------------------------------------------------------------- library --
@pytest.mark.parametrize("gait", GAITS, ids=[g.name for g in GAITS])
def test_gait_params_are_wellformed(gait):
    assert 0.0 < gait.duty_factor < 1.0
    assert all(0.0 <= o < 1.0 for o in gait.phase_offsets)
    assert len(gait.phase_offsets) == N_LEGS
    lo, hi = gait.freq_range
    assert lo <= gait.frequency <= hi
    assert gait.swing_height_range[0] <= gait.swing_height <= gait.swing_height_range[1]


def test_gait_support_patterns_match_their_definitions():
    """The support pattern is what distinguishes these gaits; assert it directly."""
    # Walk keeps at least three feet down — the reason it is statically stable.
    assert WALK.min_feet_down() >= 3
    assert WALK.statically_stable

    # Trot and pace both alternate pairs, so exactly two feet at a time.
    assert TROT.min_feet_down() == 2
    assert PACE.min_feet_down() == 2

    # Gallop has a genuine suspension phase: at some instant nothing is down.
    assert GALLOP.min_feet_down() == 0
    assert not GALLOP.statically_stable


def test_trot_pairs_are_diagonal_and_pace_pairs_are_lateral():
    """The single property that tells trot and pace apart."""
    fr, fl, rr, rl = range(4)
    # Trot: FR moves with RL, FL with RR.
    assert TROT.phase_offsets[fr] == TROT.phase_offsets[rl]
    assert TROT.phase_offsets[fl] == TROT.phase_offsets[rr]
    assert TROT.phase_offsets[fr] != TROT.phase_offsets[fl]

    # Pace: FR moves with RR (right side), FL with RL (left side).
    assert PACE.phase_offsets[fr] == PACE.phase_offsets[rr]
    assert PACE.phase_offsets[fl] == PACE.phase_offsets[rl]
    assert PACE.phase_offsets[fr] != PACE.phase_offsets[fl]


def test_gait_lookup_and_one_hot():
    assert get_gait("trot") is TROT
    assert get_gait(gait_index(TROT)) is TROT
    assert get_gait(TROT) is TROT
    v = one_hot("pace")
    assert v.shape == (N_GAITS,) and v.sum() == 1.0 and v[gait_index(PACE)] == 1.0
    with pytest.raises(KeyError):
        get_gait("moonwalk")


def test_invalid_gait_params_rejected():
    with pytest.raises(ValueError):
        TROT.with_(duty_factor=1.5)
    with pytest.raises(ValueError):
        TROT.with_(phase_offsets=(0.0, 1.2, 0.0, 0.0))


# ------------------------------------------------------------------ schedule --
@pytest.mark.parametrize("gait", GAITS, ids=[g.name for g in GAITS])
def test_stance_fraction_equals_duty_factor(gait):
    """Averaged over a cycle, each leg is down exactly `duty_factor` of the time."""
    phases = np.linspace(0.0, 1.0, 20_000, endpoint=False)
    down = np.array([schedule_at(p, gait.offsets, gait.duty_factor).in_stance
                     for p in phases])
    assert np.allclose(down.mean(axis=0), gait.duty_factor, atol=1e-3)


@pytest.mark.parametrize("gait", GAITS, ids=[g.name for g in GAITS])
def test_sub_phases_stay_normalised(gait):
    phases = np.linspace(0.0, 1.0, 500, endpoint=False)
    for p in phases:
        s = schedule_at(p, gait.offsets, gait.duty_factor)
        assert np.all((s.stance_phase >= 0.0) & (s.stance_phase < 1.0))
        assert np.all((s.swing_phase >= 0.0) & (s.swing_phase < 1.0))
        # The inactive sub-phase must read exactly zero, not a stale value.
        assert np.all(s.stance_phase[~s.in_stance] == 0.0)
        assert np.all(s.swing_phase[s.in_stance] == 0.0)


@pytest.mark.parametrize("gait", GAITS, ids=[g.name for g in GAITS])
def test_each_leg_touches_down_exactly_once_per_cycle(gait):
    """Regression guard: events were previously never firing at all.

    `step` used to overwrite its previous-contact snapshot with the *new* state,
    so every event query returned all-False and the trajectory generator never
    latched lift-off positions.
    """
    freq = gait.frequency
    steps_per_cycle = 1000
    dt = 1.0 / (freq * steps_per_cycle)        # one cycle is exactly 1000 steps
    cycles = 2

    # Start away from any leg's transition point. Beginning at phase 0 would put
    # legs whose offset is 0 exactly *at* touchdown, so their first landing is
    # the initial condition rather than an observable transition, and the count
    # comes back one short through no fault of the schedule.
    sched = GaitSchedule(gait, phase=0.123)

    touchdowns = np.zeros(N_LEGS, dtype=int)
    liftoffs = np.zeros(N_LEGS, dtype=int)
    for _ in range(cycles * steps_per_cycle):
        sched.step(dt, freq)
        touchdowns += sched.touchdown_events()
        liftoffs += sched.liftoff_events()

    assert np.all(touchdowns == cycles), f"touchdowns per {cycles} cycles: {touchdowns}"
    assert np.all(liftoffs == cycles), f"liftoffs per {cycles} cycles: {liftoffs}"


def test_clock_features_are_continuous_across_the_wrap():
    sched = GaitSchedule(TROT)
    a = sched.state(0.999).clock_features()
    b = sched.state(0.001).clock_features()
    assert np.max(np.abs(a - b)) < 0.05
    assert sched.state(0.3).clock_features().shape == (2 * N_LEGS,)


def test_frequency_change_does_not_jump_the_phase():
    sched = GaitSchedule(TROT, phase=0.4)
    before = sched.phase
    sched.step(1e-6, frequency=TROT.freq_range[1])
    assert abs(sched.phase - before) < 1e-3


# ------------------------------------------------------------- swing profiles --
@pytest.mark.parametrize("name", sorted(ft.PROFILES))
def test_swing_profile_endpoints(name):
    fn = ft.get_profile(name)
    u = np.array([0.0, 1.0])
    h, v = fn(u)
    assert np.allclose(h, [0.0, 1.0], atol=1e-9), "must span lift-off to touchdown"
    assert np.allclose(v, [0.0, 0.0], atol=1e-9), "must start and end on the ground"


@pytest.mark.parametrize("name", sorted(ft.PROFILES))
def test_every_profile_lands_without_horizontal_speed(name):
    """A foot still moving forwards when it lands scuffs and slips.

    This one is non-negotiable and holds for all four profiles — they share the
    same smoothstep advance.
    """
    fn = ft.get_profile(name)
    eps = 1e-5
    for u0 in (0.0, 1.0):
        u = np.array([u0, u0 + eps if u0 == 0.0 else u0 - eps])
        h, _ = fn(u)
        assert abs(h[1] - h[0]) / eps < 0.05, f"{name}: horizontal speed at u={u0}"


@pytest.mark.parametrize("name", sorted(ft.PROFILES))
def test_vertical_end_speed_matches_the_documented_landing_class(name):
    """Soft-landing profiles settle gently; the others deliberately do not.

    Asserting the *documented* behaviour both ways, so that a profile silently
    changing category is caught rather than quietly altering impact dynamics.
    """
    fn = ft.get_profile(name)
    soft = name in ft.SOFT_LANDING_PROFILES
    eps = 1e-5
    for u0 in (0.0, 1.0):
        u = np.array([u0, u0 + eps if u0 == 0.0 else u0 - eps])
        _, v = fn(u)
        speed = abs(v[1] - v[0]) / eps
        if soft:
            assert speed < 0.05, f"{name} claims soft landing but |dz/du|={speed:.2f} at u={u0}"
        else:
            assert speed > 0.5, f"{name} is documented as a hard lander but |dz/du|={speed:.2f}"


@pytest.mark.parametrize("name", sorted(ft.PROFILES))
def test_swing_profile_lifts_and_peaks_at_one(name):
    fn = ft.get_profile(name)
    u = np.linspace(0.0, 1.0, 1001)
    h, v = fn(u)
    assert np.all(v >= -1e-9), f"{name}: foot must never go below the chord"
    assert np.max(v) == pytest.approx(1.0, abs=1e-3), f"{name}: peak must normalise to 1"
    assert np.all(np.diff(h) >= -1e-9), f"{name}: horizontal advance must not reverse"


def test_swing_position_interpolates_between_endpoints():
    lift = np.array([[0.1, 0.0, -0.28]])
    land = np.array([[0.2, 0.0, -0.28]])
    start = ft.swing_position(0.0, lift, land, 0.09)
    end = ft.swing_position(1.0, lift, land, 0.09)
    mid = ft.swing_position(0.5, lift, land, 0.09)
    assert np.allclose(start, lift)
    assert np.allclose(end, land)
    assert mid[0, 2] == pytest.approx(-0.28 + 0.09, abs=1e-6)


def test_unknown_profile_rejected():
    with pytest.raises(KeyError):
        ft.get_profile("parabola")


# ------------------------------------------------------------ foot placement --
def test_stance_sweeps_foot_backward_to_drive_body_forward(cfg):
    """The sign that determines which way the robot goes.

    Getting this backwards is not a subtle error: the robot walks off in the
    wrong direction at roughly the right speed.
    """
    duration = 0.2
    at_touchdown = fp.stance_offsets(np.zeros(N_LEGS), [0.5, 0.0], 0.0,
                                     duration, cfg.hip_origins)
    at_liftoff = fp.stance_offsets(np.ones(N_LEGS), [0.5, 0.0], 0.0,
                                   duration, cfg.hip_origins)
    assert np.all(at_touchdown[:, 0] > 0), "foot should land ahead of the hip"
    assert np.all(at_liftoff[:, 0] < 0), "foot should leave from behind the hip"
    # Stroke length must equal the distance the body covers during stance.
    stroke = at_touchdown[:, 0] - at_liftoff[:, 0]
    assert np.allclose(stroke, 0.5 * duration, atol=1e-9)


def test_stance_offsets_are_symmetric_about_mid_stance(cfg):
    mid = fp.stance_offsets(np.full(N_LEGS, 0.5), [0.5, 0.0], 0.0, 0.2,
                            cfg.hip_origins)
    assert np.allclose(mid, 0.0, atol=1e-12)


def test_touchdown_feedback_vanishes_when_tracking_perfectly(cfg):
    v = np.array([0.4, 0.0])
    ff = fp.touchdown_offsets(v, v, 0.0, 0.2, cfg.hip_origins)
    expected = 0.5 * 0.2 * v
    assert np.allclose(ff[:, 0], expected[0])


def test_raibert_feedback_steps_into_unwanted_velocity(cfg):
    """Moving faster than commanded must push the foot further forward."""
    v_cmd = np.array([0.0, 0.0])
    slow = fp.touchdown_offsets(v_cmd, np.array([0.0, 0.0]), 0.0, 0.2, cfg.hip_origins)
    fast = fp.touchdown_offsets(v_cmd, np.array([0.5, 0.0]), 0.0, 0.2, cfg.hip_origins)
    assert np.all(fast[:, 0] > slow[:, 0])


def test_yaw_rate_gives_outer_hips_longer_strides(cfg):
    """Turning requires asymmetric strides, otherwise the robot skids."""
    v = fp.hip_velocities(np.array([0.0, 0.0]), 1.0, cfg.hip_origins)
    speeds = np.linalg.norm(v, axis=-1)
    assert np.all(speeds > 0), "a pure yaw command must still move the feet"
    # Left and right hips travel opposite ways about the turn centre.
    fr, fl = 0, 1
    assert np.sign(v[fr, 0]) != np.sign(v[fl, 0])


def test_stride_is_capped(cfg):
    huge = fp.touchdown_offsets(np.array([50.0, 0.0]), np.array([50.0, 0.0]),
                                0.0, 1.0, cfg.hip_origins, max_stride=0.15)
    assert np.all(np.linalg.norm(huge, axis=-1) <= 0.15 + 1e-9)


def test_default_foot_positions_zero_the_hip_joints(cfg, kin):
    """Neutral stance must need no hip abduction, or the robot stands splayed."""
    pos = fp.default_foot_positions(cfg.hip_origins, cfg.abduction_signs,
                                    cfg.kinematics.l1, 0.28)
    q = kin.inverse_base(pos)
    hips = q.reshape(N_LEGS, 3)[:, 0]
    assert np.allclose(hips, 0.0, atol=1e-9)


# ------------------------------------------------------- trajectory generator --
@pytest.mark.parametrize("gait", GAITS, ids=[g.name for g in GAITS])
def test_tg_targets_stay_inside_the_workspace(cfg, kin, gait):
    """Reach error must be zero, or IK is silently distorting the gait."""
    tg = TrajectoryGenerator(cfg, kin)
    tg.reset(gait, body_height=cfg.posture.foot_origin_depth)
    sg = Subgoal(gait=gait, body_height=cfg.posture.foot_origin_depth)
    cmd = np.array([0.6, 0.2, 0.4])

    worst = 0.0
    for _ in range(400):
        out = tg.step(cfg.control.control_dt, sg, cmd, v_actual=cmd)
        worst = max(worst, float(out.reach_error.max()))
    assert worst < 1e-6, f"{gait.name}: max reach error {worst * 1000:.2f} mm"


@pytest.mark.parametrize("gait", GAITS, ids=[g.name for g in GAITS])
def test_tg_foot_targets_are_continuous(cfg, kin, gait):
    """No jumps in commanded foot position — a jump is a torque spike.

    Sampled at 1 kHz rather than the 50 Hz control rate. At control rate a fast
    swing legitimately moves ~30 mm per step (walk's foot covers 0.25 m in
    0.17 s), which is indistinguishable from a real discontinuity. Sampling
    finely separates the two: smooth motion scales down with dt, a genuine jump
    does not. The lift-off latching bug this guards against showed up as ~50 mm.
    """
    tg = TrajectoryGenerator(cfg, kin)
    tg.reset(gait, body_height=cfg.posture.foot_origin_depth)
    sg = Subgoal(gait=gait, body_height=cfg.posture.foot_origin_depth)
    cmd = np.array([0.5, 0.0, 0.0])
    dt = 1e-3

    prev = tg.compute(sg, cmd, cmd).foot_targets_base
    worst = 0.0
    for _ in range(int(3.0 / (gait.frequency * dt))):     # three full cycles
        cur = tg.step(dt, sg, cmd, v_actual=cmd).foot_targets_base
        worst = max(worst, float(np.linalg.norm(cur - prev, axis=-1).max()))
        prev = cur
    assert worst < 0.005, f"{gait.name}: foot target jumped {worst * 1000:.1f} mm in 1 ms"


def test_tg_stance_feet_hold_body_height(cfg, kin):
    tg = TrajectoryGenerator(cfg, kin)
    h = 0.27
    tg.reset("trot", body_height=h)
    sg = Subgoal(gait=get_gait("trot"), body_height=h)
    for _ in range(200):
        out = tg.step(cfg.control.control_dt, sg, np.array([0.4, 0.0, 0.0]))
        stance_z = out.foot_targets_base[out.schedule.in_stance, 2]
        assert np.allclose(stance_z, -h, atol=1e-9)


def test_tg_swing_feet_actually_lift(cfg, kin):
    tg = TrajectoryGenerator(cfg, kin)
    h = 0.27
    tg.reset("trot", body_height=h)
    sg = Subgoal(gait=get_gait("trot"), body_height=h, swing_height=0.09)
    peak = -np.inf
    for _ in range(200):
        out = tg.step(cfg.control.control_dt, sg, np.array([0.4, 0.0, 0.0]))
        if np.any(out.schedule.in_swing):
            peak = max(peak, float(out.foot_targets_base[out.schedule.in_swing, 2].max()))
    assert peak == pytest.approx(-h + 0.09, abs=5e-3)


def test_subgoal_clamps_to_gait_ranges():
    sg = Subgoal(gait=TROT, frequency=99.0, swing_height=99.0)
    assert sg.resolved_frequency() == TROT.freq_range[1]
    assert sg.resolved_swing_height() == TROT.swing_height_range[1]
    assert Subgoal(gait=TROT).resolved_frequency() == TROT.frequency


def test_zero_command_keeps_feet_under_the_hips(cfg, kin):
    """Standing still must not drift the feet fore-aft."""
    tg = TrajectoryGenerator(cfg, kin)
    tg.reset("trot", body_height=0.28)
    sg = Subgoal(gait=get_gait("trot"), body_height=0.28)
    for _ in range(200):
        out = tg.step(cfg.control.control_dt, sg, np.zeros(3))
        xy = out.foot_targets_base[:, :2] - cfg.hip_origins[:, :2]
        assert np.all(np.abs(xy[:, 0]) < 1e-9)


@pytest.mark.parametrize("gait", GAITS, ids=[g.name for g in GAITS])
def test_continuous_stance_is_the_v1_sweep_when_tracking_is_perfect(cfg, kin, gait):
    """With no velocity error there is no correction to carry, so v2 == v1.

    This is what keeps the old flat-ground measurements meaningful: the T5 stance
    rule only changes anything when the Raibert term does.
    """
    sg = Subgoal(gait=gait, body_height=cfg.posture.foot_origin_depth,
                 stride_scale=(1.3, 0.7))
    cmd = np.array([0.5, 0.1, 0.3])
    v2 = TrajectoryGenerator(cfg, kin, continuous_stance=True)
    v1 = TrajectoryGenerator(cfg, kin, continuous_stance=False)
    v2.reset(gait, phase=0.3, body_height=cfg.posture.foot_origin_depth)
    v1.reset(gait, phase=0.3, body_height=cfg.posture.foot_origin_depth)
    for _ in range(300):
        a = v2.step(cfg.control.control_dt, sg, cmd, v_actual=cmd)
        b = v1.step(cfg.control.control_dt, sg, cmd, v_actual=cmd)
        assert np.allclose(a.foot_targets_base, b.foot_targets_base, atol=1e-12)


@pytest.mark.parametrize("continuous", [True, False], ids=["v2", "v1"])
def test_a_planted_foot_does_not_jump_at_touchdown(cfg, kin, continuous):
    """The T4 uphill bug, in isolation: the robot slower than commanded.

    The Raibert term lands the foot further back. v1 then restarted the stance
    at ``+half_stroke``, a jump of the whole correction (here 0.06 * 0.5 m/s =
    30 mm) in one step of a *planted* foot, which shoves the body backward.
    Sampled at 1 kHz as in the continuity test above, so smooth motion stays
    under 5 mm and a jump does not.
    """
    gait = get_gait("trot")
    tg = TrajectoryGenerator(cfg, kin, continuous_stance=continuous)
    tg.reset(gait, body_height=cfg.posture.foot_origin_depth)
    sg = Subgoal(gait=gait, body_height=cfg.posture.foot_origin_depth)
    cmd, slow = np.array([0.5, 0.0, 0.0]), np.zeros(3)
    dt = 1e-3
    prev = tg.compute(sg, cmd, slow).foot_targets_base
    worst = 0.0
    for _ in range(int(3.0 / (gait.frequency * dt))):
        out = tg.step(dt, sg, cmd, v_actual=slow)
        landed = tg.schedule.touchdown_events()
        if np.any(landed):
            jump = np.linalg.norm(out.foot_targets_base[landed] - prev[landed], axis=-1)
            worst = max(worst, float(jump.max()))
        prev = out.foot_targets_base
    if continuous:
        assert worst < 0.005, f"stance target jumped {worst * 1000:.1f} mm at touchdown"
    else:
        assert worst > 0.02, "v1 is expected to jump by the Raibert correction"


def test_the_raibert_correction_lasts_until_lift_off(cfg, kin):
    """A foot that landed 30 mm back lifts off 30 mm further back than v1's."""
    gait = get_gait("trot")
    h = cfg.posture.foot_origin_depth
    sg = Subgoal(gait=gait, body_height=h)
    cmd, slow = np.array([0.5, 0.0, 0.0]), np.zeros(3)
    tgs = {c: TrajectoryGenerator(cfg, kin, continuous_stance=c) for c in (True, False)}
    for tg in tgs.values():
        tg.reset(gait, body_height=h)
    gap = []
    for _ in range(200):
        a = tgs[True].step(cfg.control.control_dt, sg, cmd, v_actual=slow)
        b = tgs[False].step(cfg.control.control_dt, sg, cmd, v_actual=slow)
        st = a.schedule.in_stance
        gap.extend((a.foot_targets_base[st, 0] - b.foot_targets_base[st, 0]).tolist())
    # After the first touchdown every stance foot carries the full correction.
    assert min(gap) == pytest.approx(-0.06 * 0.5, abs=1e-9)
    assert max(gap) == pytest.approx(0.0, abs=1e-12)


def test_reset_can_put_each_foot_on_its_own_ground(cfg, kin):
    """The terrain-aware spawn's pose: per-leg offsets, as at every later step."""
    tg = TrajectoryGenerator(cfg, kin)
    h = cfg.posture.foot_origin_depth
    dz = np.array([0.05, -0.03, 0.0, 0.02])
    out = tg.reset("trot", phase=0.1, body_height=h, terrain_offsets=dz)
    st = out.schedule.in_stance
    assert st.any() and (~st).any()
    assert np.allclose(out.foot_targets_base[st, 2], -h + dz[st], atol=1e-12)
    # Swing feet arc up from their own ground, not from the body's plane.
    assert np.all(out.foot_targets_base[~st, 2] >= -h + dz[~st] - 1e-12)
    flat = TrajectoryGenerator(cfg, kin).reset("trot", phase=0.1, body_height=h)
    assert np.allclose(out.foot_targets_base[:, :2], flat.foot_targets_base[:, :2])


def test_a_gait_change_between_steps_still_reports_the_lift_off():
    """T8: a leg pushed into swing by the gait change itself must fire lift-off.

    The schedule used to re-evaluate "previous" contacts under the *new* gait,
    so a leg already past the new duty factor looked as if it had been in swing
    all along; the swing then started from a stale lift-off point (20 mm jump).
    """
    walk, trot = get_gait("walk"), get_gait("trot")
    sched = GaitSchedule(walk, phase=0.0)
    # FL has offset 0.5 in both gaits; at global phase 0.1 its leg phase is 0.6:
    # stance under walk (duty 0.75), swing under trot (duty 0.5).
    sched.step(0.1, frequency=1.0)
    assert sched.state().in_stance[1]
    sched.gait = trot
    sched.step(0.001, frequency=1.0)
    assert not sched.state().in_stance[1]
    assert sched.liftoff_events()[1], "the gait change moved FL into swing"


def test_the_blended_gait_keeps_both_swing_ranges():
    """A swing height on its way between two gaits must not be clipped."""
    b = GaitBlender("walk", blend_cycles=1.0)
    b.request("gallop")
    b.update(0.9, 0.01, 1.0)
    b.update(0.05, 0.01, 1.0)            # wrapped: the blend starts
    g = b.effective()
    assert 0.0 < b.progress < 1.0
    lo = min(get_gait("walk").swing_height_range[0], get_gait("gallop").swing_height_range[0])
    hi = max(get_gait("walk").swing_height_range[1], get_gait("gallop").swing_height_range[1])
    assert g.swing_height_range == (lo, hi)


# -------------------------------------------------------------------- blender --
def test_circular_lerp_takes_the_short_way_round():
    # 0.9 -> 0.1 is 0.2 forward through the wrap, not 0.8 backward.
    assert circular_lerp(np.array([0.9]), np.array([0.1]), 0.5)[0] == pytest.approx(0.0)
    # 0.6 -> 0.1 is 0.5 backward, not 0.5 forward.
    assert circular_lerp(np.array([0.6]), np.array([0.2]), 0.5)[0] == pytest.approx(0.4)
    # t=0 and t=1 must reproduce the endpoints exactly.
    assert circular_lerp(np.array([0.25]), np.array([0.75]), 0.0)[0] == pytest.approx(0.25)
    assert circular_lerp(np.array([0.25]), np.array([0.75]), 1.0)[0] == pytest.approx(0.75)


def test_circular_lerp_resolves_exact_half_cycle_ties_forward():
    """0.1 -> 0.6 is exactly half a cycle: both directions are equally short.

    Ties are real for trot<->pace, whose offsets differ by exactly 0.5, so the
    tie-break has to be deterministic rather than decided by rounding noise.
    """
    assert circular_lerp(np.array([0.1]), np.array([0.6]), 0.5)[0] == pytest.approx(0.35)


def test_blender_latches_switch_to_the_cycle_boundary():
    b = GaitBlender("trot", blend_cycles=1.0)
    assert b.request("pace")
    # Mid-cycle updates must not start the transition yet.
    for phase in (0.3, 0.5, 0.7, 0.9):
        b.update(phase, 0.02, 2.5)
        assert b.effective().phase_offsets == TROT.phase_offsets
    # Wrapping past zero releases it.
    b.update(0.05, 0.02, 2.5)
    assert b.is_transitioning


def test_blender_reaches_the_target_and_settles():
    b = GaitBlender("trot", blend_cycles=1.0)
    b.request("pace")
    phase = 0.9
    for _ in range(400):
        phase = (phase + 2.5 * 0.02) % 1.0
        b.update(phase, 0.02, 2.5)
    assert not b.is_transitioning
    assert b.effective() is PACE


def test_blender_offsets_move_continuously(cfg, kin):
    """The whole point: no discontinuity in phase offsets during a switch."""
    b = GaitBlender("trot", blend_cycles=2.0)
    b.request("pace")
    phase, prev = 0.95, b.effective().offsets
    worst = 0.0
    for _ in range(400):
        phase = (phase + 2.5 * 0.02) % 1.0
        offs = b.update(phase, 0.02, 2.5).offsets
        delta = np.abs((offs - prev + 0.5) % 1.0 - 0.5)
        worst = max(worst, float(delta.max()))
        prev = offs
    assert worst < 0.05, f"phase offset jumped by {worst:.3f} of a cycle"


def test_blender_ignores_redundant_requests():
    b = GaitBlender("trot")
    assert not b.request("trot")
    assert b.request("walk")
    assert not b.request("walk")
