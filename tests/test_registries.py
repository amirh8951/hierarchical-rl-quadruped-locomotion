"""Tests for the observation and reward registries.

The registries are the load-bearing design decision behind the experiment
matrix: E2, E3, E4 and E7 are meant to be config diffs. So the properties worth
testing are structural — declared dimensions are honest, ordering is stable,
switching a term off actually removes it — rather than "does term X return the
number I expect", which its one-line body already says.
"""

from __future__ import annotations

import numpy as np
import pytest

from quadruped.envs.observations import (
    MANAGER_DEFAULT,
    OBS_TERMS,
    WORKER_BLIND,
    PRESET_DIMS,
    WORKER_FULL,
    ObservationBuilder,
    ObsContext,
)
from quadruped.envs.rewards import (
    DEFAULT_WEIGHTS,
    REWARD_TERMS,
    RewardComposer,
    RewardContext,
)
from quadruped.gait.gait_library import get_gait
from quadruped.gait.trajectory_generator import Subgoal, TrajectoryGenerator
from quadruped.robot.a1_config import N_JOINTS, RobotConfig
from quadruped.robot.kinematics import LegKinematics


@pytest.fixture(scope="module")
def cfg():
    return RobotConfig.load()


class FakeState:
    """A RobotState-shaped stand-in — no simulator needed to test a registry."""

    def __init__(self, cfg, **over):
        self.q = cfg.q_nominal.copy()
        self.qd = np.zeros(N_JOINTS)
        self.tau = np.zeros(N_JOINTS)
        self.base_pos = np.array([0.0, 0.0, 0.30])
        self.base_quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.base_lin_vel = np.zeros(3)
        self.base_ang_vel = np.zeros(3)
        self.foot_pos = np.zeros((4, 3))
        self.foot_vel = np.zeros((4, 3))
        self.foot_contact = np.ones(4)
        self.foot_normal_force = np.zeros(4)
        self.base_lin_vel_local = np.zeros(3)
        self.base_ang_vel_local = np.zeros(3)
        self.projected_gravity = np.array([0.0, 0.0, -1.0])
        for k, v in over.items():
            setattr(self, k, v)


@pytest.fixture
def obs_ctx(cfg):
    tg = TrajectoryGenerator(cfg, LegKinematics(cfg))
    out = tg.reset("trot")
    return ObsContext(
        state=FakeState(cfg),
        command=np.array([0.5, 0.0, 0.0]),
        tg=out,
        subgoal=Subgoal(gait=get_gait("trot")),
        cfg=cfg,
        last_action=np.zeros(N_JOINTS),
        action_history=np.zeros((4, N_JOINTS)),
        target_error_history=np.zeros((4, N_JOINTS)),
        foot_scan=np.zeros((4, 25)),
        base_scan=np.zeros(77),
        foot_pos_base=np.zeros((4, 3)),
    )


@pytest.fixture
def rew_ctx(cfg):
    tg = TrajectoryGenerator(cfg, LegKinematics(cfg))
    out = tg.reset("trot")
    return RewardContext(
        state=FakeState(cfg),
        prev_state=FakeState(cfg),
        command=np.array([0.5, 0.0, 0.0]),
        tg=out,
        subgoal=Subgoal(gait=get_gait("trot")),
        cfg=cfg,
        action=np.zeros(N_JOINTS),
        prev_action=np.zeros(N_JOINTS),
        dt=0.02,
        step_power_w=95.0,
        feet_air_time=np.zeros(4),
        feet_touchdown=np.zeros(4, dtype=bool),
        foot_terrain_height=np.zeros(4),
    )


# ------------------------------------------------------------- observations --
def test_every_registered_term_produces_its_declared_dimension(obs_ctx):
    """A lying `dim` is invisible until a checkpoint fails to load."""
    for name, spec in OBS_TERMS.items():
        v = np.asarray(spec.fn(obs_ctx)).ravel()
        assert v.size == spec.dim, f"{name}: declared {spec.dim}, produced {v.size}"


def test_every_registered_term_is_finite(obs_ctx):
    for name, spec in OBS_TERMS.items():
        assert np.isfinite(np.asarray(spec.fn(obs_ctx))).all(), name


def test_builder_dimension_is_the_sum_of_its_terms(obs_ctx):
    b = ObservationBuilder(WORKER_BLIND)
    assert b.dim == sum(OBS_TERMS[t].dim for t in WORKER_BLIND)
    assert b.build(obs_ctx).shape == (b.dim,)


def test_the_documented_presets_have_the_widths_they_claim(obs_ctx):
    """Pins the numbers quoted in the module docstring so they cannot drift."""
    presets = {"WORKER_BLIND": WORKER_BLIND, "WORKER_FULL": WORKER_FULL,
               "MANAGER_DEFAULT": MANAGER_DEFAULT}
    for name, terms in presets.items():
        b = ObservationBuilder(terms)
        assert b.dim == PRESET_DIMS[name], name
        assert b.build(obs_ctx).size == PRESET_DIMS[name], name


def test_adding_perception_only_appends(obs_ctx):
    """E7's blind-vs-seeing pair must differ by a suffix, not a reshuffle.

    If enabling the scan reordered the earlier terms, the two conditions would
    differ in more than perception and the ablation would not isolate anything.
    """
    blind = ObservationBuilder(WORKER_BLIND)
    seeing = ObservationBuilder(WORKER_BLIND + ("foot_scan",))
    assert seeing.dim == blind.dim + 100
    assert seeing.build(obs_ctx)[:blind.dim] == pytest.approx(blind.build(obs_ctx))


def test_term_order_determines_vector_order(obs_ctx):
    a = ObservationBuilder(("command", "projected_gravity"))
    b = ObservationBuilder(("projected_gravity", "command"))
    va, vb = a.build(obs_ctx), b.build(obs_ctx)
    assert va[:3] == pytest.approx(vb[3:])
    assert va[3:] == pytest.approx(vb[:3])


def test_slices_locate_each_term_in_the_vector(obs_ctx):
    b = ObservationBuilder(("command", "joint_pos", "foot_contact"))
    v = b.build(obs_ctx)
    assert v[b.slices["command"]] == pytest.approx([0.5, 0.0, 0.0])
    assert v[b.slices["joint_pos"]].size == N_JOINTS
    assert v[b.slices["foot_contact"]] == pytest.approx(np.ones(4))


def test_scaling_is_applied(obs_ctx):
    """joint_vel is scaled by 0.05 because the limit is 21 rad/s."""
    obs_ctx.state.qd = np.full(N_JOINTS, 10.0)
    v = ObservationBuilder(("joint_vel",)).build(obs_ctx)
    assert v == pytest.approx(np.full(N_JOINTS, 0.5))


def test_noise_is_off_by_default_and_reproducible_when_on(obs_ctx):
    quiet = ObservationBuilder(("joint_vel",))
    assert quiet.build(obs_ctx) == pytest.approx(quiet.build(obs_ctx))

    a = ObservationBuilder(("joint_vel",), noise=True, rng=np.random.default_rng(0))
    b = ObservationBuilder(("joint_vel",), noise=True, rng=np.random.default_rng(0))
    assert a.build(obs_ctx) == pytest.approx(b.build(obs_ctx))
    # ...and it actually perturbs something.
    c = ObservationBuilder(("joint_vel",), noise=True, rng=np.random.default_rng(1))
    assert c.build(obs_ctx) != pytest.approx(quiet.build(obs_ctx))


def test_command_is_never_noised(obs_ctx):
    """An operator command is not a sensor reading."""
    b = ObservationBuilder(("command",), noise=True, rng=np.random.default_rng(0))
    assert b.build(obs_ctx) == pytest.approx([0.5, 0.0, 0.0])


def test_missing_optional_inputs_degrade_to_zeros_not_crashes(cfg, obs_ctx):
    """A blind env must still be able to name the scan term without exploding."""
    obs_ctx.foot_scan = None
    obs_ctx.base_scan = None
    obs_ctx.target_error_history = None
    v = ObservationBuilder(("foot_scan", "base_scan", "target_error_history")).build(obs_ctx)
    assert v.shape == (100 + 77 + 3 * N_JOINTS,)
    assert v == pytest.approx(np.zeros_like(v))


def test_unknown_observation_term_is_rejected():
    with pytest.raises(KeyError, match="unknown observation terms"):
        ObservationBuilder(("lidar",))


def test_describe_reports_every_term_and_the_total():
    text = ObservationBuilder(WORKER_BLIND).describe()
    for t in WORKER_BLIND:
        assert t in text
    assert "TOTAL" in text
    assert str(PRESET_DIMS["WORKER_BLIND"]) in text


# ------------------------------------------------------------------ rewards --
def test_every_reward_term_returns_a_finite_scalar(rew_ctx):
    for name, spec in REWARD_TERMS.items():
        v = spec.fn(rew_ctx)
        assert np.isscalar(v) or np.asarray(v).ndim == 0, name
        assert np.isfinite(float(v)), name


def test_penalties_are_negative_before_weighting(rew_ctx):
    """The sign convention: terms return something to MAXIMISE.

    Every weight is therefore a positive 'how much do I care'. A term that
    returned a positive penalty would silently reward the thing it names.
    """
    rew_ctx.state.qd = np.full(N_JOINTS, 5.0)
    rew_ctx.state.tau = np.full(N_JOINTS, 10.0)
    rew_ctx.action = np.full(N_JOINTS, 0.5)
    rew_ctx.undesired_contact = True
    rew_ctx.terminated = True
    for name in ("energy", "torque", "action_rate", "residual_magnitude",
                 "collision", "termination", "lin_vel_z", "ang_vel_xy",
                 "orientation", "base_height"):
        assert float(REWARD_TERMS[name].fn(rew_ctx)) <= 0.0, name


def test_tracking_reward_is_one_when_perfect_and_falls_off_smoothly(rew_ctx):
    rew_ctx.state.base_lin_vel_local = np.array([0.5, 0.0, 0.0])
    perfect = REWARD_TERMS["lin_vel_tracking"].fn(rew_ctx)
    assert perfect == pytest.approx(1.0)

    rew_ctx.state.base_lin_vel_local = np.array([0.25, 0.0, 0.0])
    half = REWARD_TERMS["lin_vel_tracking"].fn(rew_ctx)
    assert 0.0 < half < perfect


def test_the_tracking_reward_is_still_alive_at_realistic_errors(rew_ctx):
    """Regression for a sigma that switched the task reward off.

    The tracking term is the *only* thing pulling the policy toward the task.
    If it has already vanished at the errors a learning policy actually has,
    nothing but penalties has gradient — and with clip_negative most steps then
    return exactly 0.0, leaving a flat landscape. Measured consequence at
    sigma=0.25: after 2 M steps the policy was worse than doing nothing, 0.11 m
    with a fall at 0.4 s against the untouched generator's 3.98 m and no falls.
    """
    rew_ctx.command = np.array([0.5, 0.0, 0.0])
    fn = REWARD_TERMS["lin_vel_tracking"].fn

    # A policy mid-training is typically 0.3-0.6 m/s off. The reward has to
    # carry a usable gradient there, not just near perfection.
    for error, floor in ((0.3, 0.5), (0.5, 0.25), (0.62, 0.15)):
        rew_ctx.state.base_lin_vel_local = np.array([0.5 - error, 0.0, 0.0])
        value = float(fn(rew_ctx))
        assert value > floor, (
            f"tracking reward is {value:.4f} at a {error} m/s error — too sharp "
            f"to teach anything to a policy that is not already good")


def test_the_tracking_reward_still_discriminates(rew_ctx):
    """Wide is not the same as flat: closer must still pay strictly better."""
    rew_ctx.command = np.array([0.5, 0.0, 0.0])
    fn = REWARD_TERMS["lin_vel_tracking"].fn
    values = []
    for error in (0.0, 0.2, 0.4, 0.6, 1.0):
        rew_ctx.state.base_lin_vel_local = np.array([0.5 - error, 0.0, 0.0])
        values.append(float(fn(rew_ctx)))
    assert values == sorted(values, reverse=True)
    assert values[0] > values[-1] * 5, "too flat to prefer good tracking"


def test_tracking_reward_is_bounded_so_failure_cannot_dominate(rew_ctx):
    """A robot on its back must not produce an unbounded gradient."""
    rew_ctx.state.base_lin_vel_local = np.array([-99.0, 40.0, 0.0])
    v = REWARD_TERMS["lin_vel_tracking"].fn(rew_ctx)
    assert 0.0 <= v <= 1.0


def test_base_height_is_measured_above_the_terrain_not_above_zero(rew_ctx):
    """Standing on a hill must not be penalised as 'too high'."""
    rew_ctx.subgoal = Subgoal(gait=get_gait("trot"), body_height=0.2787)
    rew_ctx.state.base_pos = np.array([0.0, 0.0, 0.2987])
    on_flat = REWARD_TERMS["base_height"].fn(rew_ctx)

    rew_ctx.state.base_pos = np.array([0.0, 0.0, 1.2987])   # 1 m up a hill...
    rew_ctx.terrain_height = 1.0                            # ...on 1 m of terrain
    on_hill = REWARD_TERMS["base_height"].fn(rew_ctx)
    assert on_hill == pytest.approx(on_flat)


def test_foot_clearance_is_measured_above_the_terrain_under_each_foot(rew_ctx):
    """The point of the term on uneven ground."""
    rew_ctx.tg.schedule.in_stance = np.array([False, False, False, False])
    target = rew_ctx.subgoal.resolved_swing_height()

    rew_ctx.state.foot_pos = np.tile([0.0, 0.0, target], (4, 1))
    rew_ctx.foot_terrain_height = np.zeros(4)
    assert REWARD_TERMS["foot_clearance"].fn(rew_ctx) == pytest.approx(0.0)

    # Same absolute foot height, but the ground has risen underneath: the foot
    # is now scraping and the term must say so.
    rew_ctx.foot_terrain_height = np.full(4, target)
    assert REWARD_TERMS["foot_clearance"].fn(rew_ctx) < 0.0


def test_foot_clearance_does_not_punish_lifting_higher_than_asked(rew_ctx):
    rew_ctx.tg.schedule.in_stance = np.array([False, False, False, False])
    rew_ctx.state.foot_pos = np.tile([0.0, 0.0, 0.5], (4, 1))
    rew_ctx.foot_terrain_height = np.zeros(4)
    assert REWARD_TERMS["foot_clearance"].fn(rew_ctx) == pytest.approx(0.0)


def test_the_air_time_target_follows_the_commanded_gait(rew_ctx):
    """Regression for a term that was unsatisfiable by construction.

    With a fixed 0.3 s target, every gait in this project swings shorter --
    walk 0.167 s, trot 0.200 s, pace 0.200 s, gallop 0.186 s -- so the term was
    negative on every touchdown of every gait, penalising the policy for
    following the gait it had just been told to follow. It reached -1.67 per
    episode, one of the three largest penalties.
    """
    from quadruped.gait.gait_library import GAITS

    fn = REWARD_TERMS["feet_air_time"].fn
    rew_ctx.command = np.array([0.5, 0.0, 0.0])
    rew_ctx.feet_touchdown = np.ones(4, dtype=bool)

    for gait in GAITS:
        rew_ctx.subgoal = Subgoal(gait=gait)
        swing = (1.0 - gait.duty_factor) / rew_ctx.subgoal.resolved_frequency()

        # A foot that swung exactly as long as the gait asked scores zero,
        # not a penalty.
        rew_ctx.feet_air_time = np.full(4, swing)
        assert fn(rew_ctx) == pytest.approx(0.0, abs=1e-9), gait.name

        # Longer than asked is a bonus, shorter is a penalty.
        rew_ctx.feet_air_time = np.full(4, swing * 1.5)
        assert fn(rew_ctx) > 0.0, gait.name
        rew_ctx.feet_air_time = np.full(4, swing * 0.5)
        assert fn(rew_ctx) < 0.0, gait.name


def test_a_gait_following_policy_is_not_penalised_by_air_time(rew_ctx):
    """The property that matters: following the prescribed gait must be free."""
    from quadruped.gait.gait_library import GAITS

    fn = REWARD_TERMS["feet_air_time"].fn
    rew_ctx.command = np.array([0.5, 0.0, 0.0])
    rew_ctx.feet_touchdown = np.ones(4, dtype=bool)

    for gait in GAITS:
        for freq_scale in (0.8, 1.0, 1.2):
            sub = Subgoal(gait=gait,
                          frequency=gait.frequency * freq_scale)
            rew_ctx.subgoal = sub
            swing = (1.0 - gait.duty_factor) / sub.resolved_frequency()
            rew_ctx.feet_air_time = np.full(4, swing)
            assert fn(rew_ctx) == pytest.approx(0.0, abs=1e-9), \
                f"{gait.name} at {freq_scale}x is penalised for obeying its own gait"


def test_air_time_credits_only_the_step_a_foot_lands(rew_ctx):
    """Regression: charging every stance step made the penalty grow with
    episode length, paying the policy to fall over early.

    Measured before the fix: -3.56 per 10 s episode for a robot following the
    prescribed gait perfectly — the single largest penalty on doing nothing
    wrong, and it scaled with survival.
    """
    fn = REWARD_TERMS["feet_air_time"].fn
    rew_ctx.command = np.array([0.5, 0.0, 0.0])
    rew_ctx.feet_air_time = np.zeros(4)

    # Mid-stance: feet are down but none LANDED this step. Nothing is charged.
    rew_ctx.feet_touchdown = np.zeros(4, dtype=bool)
    assert fn(rew_ctx) == 0.0

    # ...and a landing is scored once, on the step it happens.
    swing = ((1.0 - rew_ctx.subgoal.gait.duty_factor)
             / rew_ctx.subgoal.resolved_frequency())
    rew_ctx.feet_touchdown = np.array([True, False, False, False])
    rew_ctx.feet_air_time = np.array([swing * 2, 0.0, 0.0, 0.0])
    assert fn(rew_ctx) == pytest.approx(swing)


def test_air_time_pays_nothing_while_standing_still(rew_ctx):
    """Otherwise the policy is paid to freeze with a foot in the air."""
    rew_ctx.feet_touchdown = np.ones(4, dtype=bool)
    rew_ctx.feet_air_time = np.full(4, 1.0)
    rew_ctx.command = np.array([0.0, 0.0, 0.0])
    assert REWARD_TERMS["feet_air_time"].fn(rew_ctx) == 0.0
    rew_ctx.command = np.array([0.5, 0.0, 0.0])
    assert REWARD_TERMS["feet_air_time"].fn(rew_ctx) > 0.0


def test_contact_schedule_rewards_matching_the_intended_gait(rew_ctx):
    rew_ctx.tg.schedule.in_stance = np.array([True, False, False, True])
    rew_ctx.state.foot_contact = np.array([1.0, 0.0, 0.0, 1.0])
    assert REWARD_TERMS["contact_schedule"].fn(rew_ctx) == pytest.approx(1.0)
    rew_ctx.state.foot_contact = np.array([0.0, 1.0, 1.0, 0.0])
    assert REWARD_TERMS["contact_schedule"].fn(rew_ctx) == pytest.approx(0.0)


def test_composer_total_is_the_weighted_sum_of_its_parts(rew_ctx):
    comp = RewardComposer({"lin_vel_tracking": 1.5, "energy": 2e-4})
    total, parts = comp.compute(rew_ctx)
    assert total == pytest.approx(sum(parts.values()))
    assert set(parts) == {"lin_vel_tracking", "energy"}


def test_zero_weight_terms_are_not_computed_at_all(rew_ctx):
    """Switching a term off in config must cost nothing at runtime."""
    comp = RewardComposer({"lin_vel_tracking": 1.5, "energy": 0.0})
    _, parts = comp.compute(rew_ctx)
    assert "energy" not in parts
    assert comp.terms == ("lin_vel_tracking",)


def test_rate_terms_scale_with_dt_but_events_do_not(rew_ctx):
    """A one-off fall is not a rate, and must not shrink with the timestep."""
    comp = RewardComposer({"alive": 1.0, "termination": 50.0})
    rew_ctx.terminated = True

    rew_ctx.dt = 0.02
    _, a = comp.compute(rew_ctx)
    rew_ctx.dt = 0.01
    _, b = comp.compute(rew_ctx)

    assert b["alive"] == pytest.approx(a["alive"] / 2)
    assert b["termination"] == pytest.approx(a["termination"])


def test_dt_scaling_can_be_switched_off(rew_ctx):
    comp = RewardComposer({"alive": 1.0}, scale_by_dt=False)
    _, parts = comp.compute(rew_ctx)
    assert parts["alive"] == pytest.approx(1.0)


def test_clip_negative_blocks_the_suicide_incentive(rew_ctx):
    """If penalties can make a step net-negative, ending the episode pays."""
    rew_ctx.state.tau = np.full(N_JOINTS, 33.0)
    weights = {"torque": 1.0}
    assert RewardComposer(weights).compute(rew_ctx)[0] < 0.0
    assert RewardComposer(weights, clip_negative=True).compute(rew_ctx)[0] == 0.0


def test_the_termination_penalty_does_not_swamp_the_informative_signal(rew_ctx):
    """Regression for a reward scale that destroyed learning.

    At weight 50 the termination penalty was 48x every other term combined, so
    every gradient was dominated by "the episode ended" -- which says nothing
    about *which action* caused it. approx_kl climbed to 3.079 against a 0.02
    target and episode length went backwards, 112 steps to 44.

    The guard is a ratio, not a number: whatever the weights become, one
    episode's worth of shaping must not be negligible against the death penalty.
    """
    comp = RewardComposer(DEFAULT_WEIGHTS)

    rew_ctx.terminated = False
    per_step = sum(abs(v) for v in comp.compute(rew_ctx)[1].values())
    episode_shaping = per_step * 500          # a modest 10 s episode

    rew_ctx.terminated = True
    death = abs(DEFAULT_WEIGHTS["termination"])

    assert death <= episode_shaping, (
        f"termination ({death}) outweighs a whole episode of shaping "
        f"({episode_shaping:.2f}); gradients will be dominated by the fall")


def test_clipping_never_swallows_the_termination_penalty(rew_ctx):
    """Regression for a bug that made falling free for 500 k training steps.

    Clipping the whole per-step total means the final step reads
    ``(+0.02 rates) + (-50 termination)`` and clips to exactly 0. The penalty
    fired on every episode and never once reached the policy: the fall rate sat
    pinned at 1.000 while mean reward climbed to +0.65.

    Clipping exists to stop a policy learning that ending the episode early is
    cheaper than accumulating penalties. Letting it eat the termination penalty
    inverts it into the very incentive it was added to prevent.
    """
    rew_ctx.terminated = True
    rew_ctx.state.tau = np.full(N_JOINTS, 33.0)      # rates deeply negative too
    weights = {"torque": 1.0, "termination": 50.0, "alive": 0.5}

    unclipped = RewardComposer(weights, clip_negative=False).compute(rew_ctx)[0]
    clipped = RewardComposer(weights, clip_negative=True).compute(rew_ctx)[0]

    assert clipped <= -50.0, "the termination penalty was clipped away"
    assert clipped > unclipped, "clipping should still floor the rate terms"


def test_a_surviving_step_is_never_pushed_negative_by_clipping(rew_ctx):
    """The other half: with no termination, clipping still floors at zero."""
    rew_ctx.terminated = False
    rew_ctx.state.tau = np.full(N_JOINTS, 33.0)
    weights = {"torque": 1.0, "termination": 50.0}
    assert RewardComposer(weights, clip_negative=True).compute(rew_ctx)[0] == 0.0


def test_episode_sums_accumulate_and_reset(rew_ctx):
    comp = RewardComposer({"alive": 1.0})
    for _ in range(5):
        comp.compute(rew_ctx)
    assert comp.episode_sums()["alive"] == pytest.approx(5 * 1.0 * rew_ctx.dt)
    comp.reset()
    assert comp.episode_sums()["alive"] == 0.0


def test_negative_weights_are_rejected_with_a_pointed_message():
    """The bug this guards against actually happened in this file's first draft.

    Terms already return a value to be maximised, so a negative weight
    double-negates: `energy: -2e-4` pays the policy to burn energy. Nothing
    surfaces that except a training run that quietly diverges days later.
    """
    with pytest.raises(ValueError, match="must be non-negative"):
        RewardComposer({"energy": -2.0e-4})


def test_every_default_weight_is_non_negative():
    """The defaults must themselves obey the convention they document."""
    bad = {k: v for k, v in DEFAULT_WEIGHTS.items() if v < 0.0}
    assert not bad, f"these defaults double-negate: {bad}"


def test_default_weights_penalise_the_things_they_name(rew_ctx):
    """End-to-end sign check: doing a bad thing must lower the total."""
    comp = RewardComposer(DEFAULT_WEIGHTS)
    calm, _ = comp.compute(rew_ctx)

    rew_ctx.state.tau = np.full(N_JOINTS, 30.0)
    rew_ctx.state.qd = np.full(N_JOINTS, 8.0)
    rew_ctx.step_power_w = 900.0
    rew_ctx.action = np.full(N_JOINTS, 1.0)
    rew_ctx.undesired_contact = True
    thrashing, _ = comp.compute(rew_ctx)

    assert thrashing < calm


def test_unknown_reward_term_is_rejected():
    with pytest.raises(KeyError, match="unknown reward terms"):
        RewardComposer({"be_awesome": 1.0})


def test_default_weights_cover_every_registered_term():
    assert set(DEFAULT_WEIGHTS) == set(REWARD_TERMS)


def test_the_energy_weight_is_the_one_e3_sweeps(rew_ctx):
    """E3 is `c_E in {0, 1/2, 1, 2} x default` and must be a pure config diff."""
    base = dict(DEFAULT_WEIGHTS)
    totals = []
    for factor in (0.0, 0.5, 1.0, 2.0):
        w = dict(base, energy=base["energy"] * factor)
        totals.append(RewardComposer(w).compute(rew_ctx)[0])
    # Higher energy weight, lower total, for a fixed non-zero power draw.
    assert totals == sorted(totals, reverse=True)
    assert totals[0] != totals[-1]
