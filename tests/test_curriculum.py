"""Tests for commands.py, curriculum.py and randomization.py."""

from __future__ import annotations

import numpy as np
import pytest

from quadruped.envs.commands import MIN_SPEED, CommandRanges, CommandSampler
from quadruped.envs.curriculum import (
    DEMOTE_FRACTION,
    PROMOTE_FRACTION,
    CommandCurriculum,
    RewardCurriculum,
    TerrainCurriculum,
)
from quadruped.envs.randomization import (
    DomainRandomizer,
    RandomizationRanges,
    SampledParameters,
)
from quadruped.envs.rewards import DEFAULT_WEIGHTS
from quadruped.envs.terrain import TERRAIN_KINDS
from quadruped.robot.a1_config import N_JOINTS


# ----------------------------------------------------------------- commands --
def test_sampled_commands_respect_their_ranges():
    s = CommandSampler(CommandRanges((-1, 1), (-0.6, 0.6), (-1, 1)),
                       zero_probability=0.0, rng=np.random.default_rng(0))
    for _ in range(200):
        c = s.sample()
        assert -1 <= c[0] <= 1 and -0.6 <= c[1] <= 0.6 and -1 <= c[2] <= 1


def test_small_commands_snap_to_zero():
    """A 0.02 m/s command is below the tracking reward's noise floor."""
    s = CommandSampler(CommandRanges((-0.05, 0.05), (0, 0), (0, 0)),
                       zero_probability=0.0, rng=np.random.default_rng(0))
    for _ in range(50):
        assert s.sample()[0] == 0.0


def test_zero_command_is_drawn_at_the_configured_rate():
    """Standing still has to be trained, not interpolated toward."""
    s = CommandSampler(zero_probability=1.0, rng=np.random.default_rng(0))
    assert s.sample() == pytest.approx(np.zeros(3))

    s = CommandSampler(zero_probability=0.5, rng=np.random.default_rng(0))
    zeros = sum(1 for _ in range(400) if not np.any(s.sample()))
    assert 0.35 < zeros / 400 < 0.65


def test_command_is_held_until_the_resample_interval_elapses():
    s = CommandSampler(resample_seconds=1.0, zero_probability=0.0,
                       rng=np.random.default_rng(0))
    first = s.reset()
    for _ in range(49):
        assert s.step(0.02) == pytest.approx(first)
    changed = s.step(0.02)                       # 50 * 0.02 = 1.0 s
    assert changed != pytest.approx(first)


def test_resampling_can_be_disabled_for_evaluation():
    s = CommandSampler(resample_seconds=None, zero_probability=0.0,
                       rng=np.random.default_rng(0))
    first = s.reset()
    for _ in range(500):
        assert s.step(0.02) == pytest.approx(first)


def test_reset_can_pin_a_command_for_evaluation():
    s = CommandSampler(rng=np.random.default_rng(0))
    assert s.reset(np.array([0.5, 0.0, 0.0])) == pytest.approx([0.5, 0.0, 0.0])
    assert s.command == pytest.approx([0.5, 0.0, 0.0])


def test_scaled_ranges_shrink_toward_zero():
    full = CommandRanges((-1, 1), (-0.6, 0.6), (-1, 1))
    half = full.scaled(0.5)
    assert half.lin_vel_x == pytest.approx((-0.5, 0.5))
    assert half.max_speed == pytest.approx(0.5)
    assert full.scaled(0.0).max_speed == 0.0


def test_commanded_distance_is_the_planar_speed():
    s = CommandSampler(rng=np.random.default_rng(0))
    s.reset(np.array([0.3, 0.4, 2.0]))
    assert s.commanded_distance == pytest.approx(0.5)   # yaw does not count


# -------------------------------------------------------- terrain curriculum --
def _run(cur: TerrainCurriculum, ratio: float, n: int = 1):
    for _ in range(n):
        cur.start_episode()
        cur.end_episode(travelled_m=ratio * 10.0, commanded_m=10.0)


def test_good_performance_promotes_and_bad_performance_demotes():
    cur = TerrainCurriculum(n_levels=6, rng=np.random.default_rng(0))
    assert cur.level == 0
    _run(cur, ratio=0.9, n=3)
    assert cur.level == 3
    _run(cur, ratio=0.1, n=2)
    assert cur.level == 1


def test_the_hysteresis_band_holds_the_level_steady():
    """Between the demote and promote fractions, nothing should move.

    Without the gap an environment sitting at the boundary flips every episode
    and its terrain never settles.
    """
    cur = TerrainCurriculum(n_levels=6, start_level=3, rng=np.random.default_rng(0))
    middle = (PROMOTE_FRACTION + DEMOTE_FRACTION) / 2
    _run(cur, ratio=middle, n=10)
    assert cur.level == 3


def test_level_cannot_go_below_zero():
    cur = TerrainCurriculum(n_levels=6, rng=np.random.default_rng(0))
    _run(cur, ratio=0.0, n=10)
    assert cur.level == 0


def test_promotion_past_the_top_rerolls_instead_of_pinning():
    """Pinning at max collapses the distribution and the policy forgets flat ground."""
    cur = TerrainCurriculum(n_levels=4, start_level=3, rng=np.random.default_rng(1))
    seen = set()
    for _ in range(60):
        _run(cur, ratio=0.9)
        seen.add(cur.level)
    assert len(seen) > 1, "curriculum pinned at the top level"
    assert max(seen) <= 3


def test_a_fall_never_promotes_however_far_it_travelled():
    """Regression for an inverted curriculum, caught by a 20 k-step smoke run.

    With the commanded distance measured over *elapsed* time, a policy falling
    within 0.8 s had commanded only 0.4 m, travelled 0.35 m, scored 87% and was
    promoted — so a 100% fall rate drove the mean terrain level to 3.4 of 5.
    The curriculum was rewarding falling over quickly.
    """
    cur = TerrainCurriculum(n_levels=6, start_level=3, rng=np.random.default_rng(0))
    cur.start_episode()
    assert cur.end_episode(travelled_m=9.0, commanded_m=10.0, fell=True) < 0
    assert cur.level == 2


def test_a_survived_episode_promotes_on_the_same_numbers():
    """The other half: identical distances, no fall, and it promotes."""
    cur = TerrainCurriculum(n_levels=6, start_level=3, rng=np.random.default_rng(0))
    cur.start_episode()
    assert cur.end_episode(travelled_m=9.0, commanded_m=10.0, fell=False) > 0
    assert cur.level == 4


def test_a_zero_command_never_changes_the_level():
    """Travelling 0 m against a 0 m command is not a failure."""
    cur = TerrainCurriculum(n_levels=6, start_level=2, rng=np.random.default_rng(0))
    cur.start_episode()
    assert cur.end_episode(travelled_m=0.0, commanded_m=0.0) == 0
    assert cur.level == 2


def test_difficulty_spans_zero_to_one_across_the_levels():
    cur = TerrainCurriculum(n_levels=6, rng=np.random.default_rng(0))
    cur.level = 0
    assert cur.difficulty == pytest.approx(0.0)
    cur.level = 5
    assert cur.difficulty == pytest.approx(1.0)


def test_a_single_level_curriculum_does_not_divide_by_zero():
    cur = TerrainCurriculum(n_levels=1, rng=np.random.default_rng(0))
    assert cur.difficulty == 0.0
    _run(cur, ratio=0.9, n=5)
    assert cur.level == 0


def test_terrain_type_is_redrawn_every_episode_but_level_persists():
    cur = TerrainCurriculum(n_levels=6, start_level=2, rng=np.random.default_rng(0))
    kinds = set()
    for _ in range(60):
        k, d = cur.start_episode()
        kinds.add(k)
        assert d == pytest.approx(2 / 5)
    assert len(kinds) > 1


def test_disabled_curriculum_samples_difficulty_uniformly():
    """The E2 control condition: difficulty is random, not earned."""
    cur = TerrainCurriculum(n_levels=6, enabled=False, rng=np.random.default_rng(0))
    levels = set()
    for _ in range(80):
        cur.start_episode()
        levels.add(cur.level)
        cur.end_episode(travelled_m=9.0, commanded_m=10.0)
    assert len(levels) >= 4
    assert cur.n_promotions == 0


def test_histogram_reflects_where_episodes_were_spent():
    cur = TerrainCurriculum(n_levels=4, rng=np.random.default_rng(0))
    _run(cur, ratio=0.9, n=3)
    h = cur.histogram()
    assert h.sum() == pytest.approx(1.0)
    assert h[0] > 0


def test_curriculum_state_round_trips_through_a_checkpoint():
    """A resumed cluster job must not restart the curriculum at level 0."""
    cur = TerrainCurriculum(n_levels=6, rng=np.random.default_rng(0))
    _run(cur, ratio=0.9, n=4)
    saved = cur.state_dict()

    restored = TerrainCurriculum(n_levels=6, rng=np.random.default_rng(0))
    restored.load_state_dict(saved)
    assert restored.level == cur.level
    assert restored.n_promotions == cur.n_promotions
    assert restored.histogram() == pytest.approx(cur.histogram())


def test_unknown_terrain_kind_is_rejected():
    with pytest.raises(KeyError, match="unknown terrain kinds"):
        TerrainCurriculum(kinds=("lava",))


# -------------------------------------------------------- command curriculum --
def test_command_ranges_widen_only_when_tracking_is_good():
    cur = CommandCurriculum(start_factor=0.4, step=0.1, promote_error=0.15)
    cur.update(0.30)
    assert cur.factor == pytest.approx(0.4)
    cur.update(0.10)
    assert cur.factor == pytest.approx(0.5)


def test_command_factor_saturates_at_one():
    cur = CommandCurriculum(start_factor=0.9, step=0.5, promote_error=0.15)
    for _ in range(5):
        cur.update(0.01)
    assert cur.factor == pytest.approx(1.0)
    assert cur.ranges.max_speed == pytest.approx(cur.full.max_speed)


def test_disabled_command_curriculum_gives_the_full_ranges():
    cur = CommandCurriculum(start_factor=0.2, enabled=False)
    assert cur.ranges.max_speed == pytest.approx(cur.full.max_speed)


def test_command_curriculum_ignores_a_nan_error():
    cur = CommandCurriculum(start_factor=0.4)
    cur.update(float("nan"))
    assert cur.factor == pytest.approx(0.4)


# --------------------------------------------------------- reward curriculum --
def test_penalties_start_small_and_reach_full_strength():
    """Full-strength penalties at step zero converge on standing still."""
    cur = RewardCurriculum(start_scale=0.1, ramp_steps=1000)
    assert cur.scale == pytest.approx(0.1)
    cur.step(500)
    assert cur.scale == pytest.approx(0.55)
    cur.step(500)
    assert cur.scale == pytest.approx(1.0)
    cur.step(10_000)
    assert cur.scale == pytest.approx(1.0)


def test_only_the_named_terms_are_ramped():
    """Tracking and survival must be at full strength from the first step."""
    cur = RewardCurriculum(start_scale=0.1, ramp_steps=1000)
    ramped = cur.apply(DEFAULT_WEIGHTS)
    assert ramped["energy"] == pytest.approx(DEFAULT_WEIGHTS["energy"] * 0.1)
    assert ramped["lin_vel_tracking"] == pytest.approx(DEFAULT_WEIGHTS["lin_vel_tracking"])
    assert ramped["termination"] == pytest.approx(DEFAULT_WEIGHTS["termination"])


def test_ramped_weights_stay_non_negative():
    """...so they never violate the reward sign convention."""
    cur = RewardCurriculum(start_scale=0.1, ramp_steps=1000)
    assert all(v >= 0.0 for v in cur.apply(DEFAULT_WEIGHTS).values())


def test_disabled_reward_curriculum_is_a_no_op():
    cur = RewardCurriculum(enabled=False)
    assert cur.scale == 1.0
    assert cur.apply(DEFAULT_WEIGHTS) == DEFAULT_WEIGHTS


def test_reward_curriculum_state_round_trips():
    cur = RewardCurriculum(ramp_steps=1000)
    cur.step(400)
    other = RewardCurriculum(ramp_steps=1000)
    other.load_state_dict(cur.state_dict())
    assert other.scale == pytest.approx(cur.scale)


# ------------------------------------------------------------ randomization --
def test_randomization_off_pins_every_parameter_to_nominal():
    """Nominal means *the URDF's own values*, not round numbers.

    foot_friction is 0.5 because that is what the A1's URDF specifies. It said
    1.0 once, which silently doubled the grip whenever randomisation was "off" —
    and grip is not benign here: the analytic gait degrades from 17% to 85%
    velocity error between mu 0.5 and 1.25.
    """
    r = RandomizationRanges.off()
    assert r.trunk_mass == (1.0, 1.0)          # multiplicative: 1.0 is nominal
    assert r.foot_friction == (0.5, 0.5)       # absolute: the URDF value
    assert r.latency_steps == (0, 0)
    assert r.push_velocity == 0.0


class FakeRobot:
    """Enough of A1Robot to exercise the randomizer without a simulator."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.body_id = -1
        self.client = -1
        self.foot_link_ids = []


@pytest.fixture
def randomizer():
    from quadruped.robot.a1_config import RobotConfig
    cfg = RobotConfig.load()
    rz = DomainRandomizer(FakeRobot(cfg), rng=np.random.default_rng(0))
    # Sample without touching PyBullet.
    rz.params = rz._sample()
    rz.reset = lambda: rz.params      # noqa: E731
    return rz


def test_sampled_parameters_land_inside_their_ranges(randomizer):
    g = RandomizationRanges()
    for _ in range(100):
        pr = randomizer._sample()
        assert g.trunk_mass[0] <= pr.trunk_mass_scale <= g.trunk_mass[1]
        assert g.foot_friction[0] <= pr.foot_friction <= g.foot_friction[1]
        assert g.latency_steps[0] <= pr.latency_steps <= g.latency_steps[1]
        assert pr.motor_strength.shape == (N_JOINTS,)
        assert np.abs(pr.payload_offset[:2]).max() <= g.payload_offset_m + 1e-12


def test_latency_returns_the_action_from_n_steps_ago(randomizer):
    from collections import deque
    randomizer.params = SampledParameters(latency_steps=2)
    randomizer._action_buffer = deque(maxlen=3)
    actions = [np.full(N_JOINTS, float(i)) for i in range(6)]
    got = [randomizer.delay(a) for a in actions]
    # Before the buffer fills, the oldest available action is used.
    assert got[0] == pytest.approx(actions[0])
    assert got[1] == pytest.approx(actions[0])
    assert got[2] == pytest.approx(actions[0])
    assert got[3] == pytest.approx(actions[1])
    assert got[5] == pytest.approx(actions[3])


def test_zero_latency_passes_the_action_straight_through(randomizer):
    from collections import deque
    randomizer.params = SampledParameters(latency_steps=0)
    randomizer._action_buffer = deque(maxlen=1)
    for i in range(5):
        a = np.full(N_JOINTS, float(i))
        assert randomizer.delay(a) == pytest.approx(a)


def test_motor_strength_scales_torque_per_joint(randomizer):
    randomizer.params = SampledParameters(
        motor_strength=np.linspace(0.9, 1.1, N_JOINTS))
    tau = np.ones(N_JOINTS)
    assert randomizer.scale_torque(tau) == pytest.approx(np.linspace(0.9, 1.1, N_JOINTS))


def test_gain_scaling_is_multiplicative(randomizer):
    randomizer.params = SampledParameters(kp_scale=1.1, kd_scale=0.9)
    kp, kd = randomizer.gains(200.0, 2.0)
    assert kp == pytest.approx(220.0)
    assert kd == pytest.approx(1.8)


def test_disabled_randomizer_returns_the_nominal_initial_pose(randomizer):
    randomizer.enabled = False
    pos, quat, q = randomizer.initial_pose(0.32, np.zeros(N_JOINTS))
    assert pos == pytest.approx([0.0, 0.0, 0.32])
    assert quat == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert q == pytest.approx(np.zeros(N_JOINTS))


def test_enabled_randomizer_varies_the_starting_heading(randomizer):
    """Always facing +x means only ever learning to climb stairs one way."""
    yaws = set()
    for _ in range(20):
        _, quat, _ = randomizer.initial_pose(0.32, np.zeros(N_JOINTS))
        yaws.add(round(float(quat[2]), 6))
    assert len(yaws) > 10


def test_sampled_parameters_serialise_for_logging(randomizer):
    d = randomizer.params.as_dict()
    assert set(d) >= {"trunk_mass_scale", "foot_friction", "latency_steps"}
    assert all(np.isfinite(v) for v in d.values())


# ----------------------------------------------------- difficulty curriculum --
def test_the_ladder_only_ever_adds_difficulty():
    """Each rung must be a superset of the one below, or 'promotion' is a lie."""
    from quadruped.envs.curriculum import DEFAULT_STAGES
    prev = None
    for st in DEFAULT_STAGES:
        if prev is not None:
            assert set(prev.gaits) <= set(st.gaits), f"{st.name} dropped a gait"
            assert set(prev.terrains) <= set(st.terrains), f"{st.name} dropped terrain"
            assert st.subgoal_width >= prev.subgoal_width, f"{st.name} narrowed"
            assert st.randomization >= prev.randomization, f"{st.name} eased off"
            assert st.command_factor >= prev.command_factor, f"{st.name} slowed down"
        prev = st
    assert DEFAULT_STAGES[0].randomization == 0.0
    assert DEFAULT_STAGES[-1].subgoal_width == 1.0
    assert DEFAULT_STAGES[-1].randomization == 1.0
    assert len(DEFAULT_STAGES[-1].gaits) == 4


def test_terrain_type_is_on_the_ladder_and_ordered_by_survivability():
    """Regression for a failure that cost a full training run.

    `TerrainCurriculum` ramps how *rough* a type is but picks the *type*
    uniformly at random from episode one. Measured, the analytic prior at the
    easiest level of each type:

        flat 10.00s 5/5   steps 10.00s 5/5   rough 9.35s 4/5
        slope 6.45s 2/5   stones 3.02s 0/5   stairs 0.96s 0/5

    With stairs and stones in from the start, a third of episodes were
    unsurvivable at any level, the ladder pinned at rung 0 for 3.75 M steps and
    episode length fell 416 -> 170.
    """
    from quadruped.envs.curriculum import DEFAULT_STAGES

    first, last = DEFAULT_STAGES[0], DEFAULT_STAGES[-1]
    assert "stairs" not in first.terrains and "stones" not in first.terrains
    assert set(first.terrains) <= {"flat", "rough"}
    assert set(last.terrains) == set(TERRAIN_KINDS)

    # Never removes a terrain on the way up.
    prev = None
    for st in DEFAULT_STAGES:
        if prev is not None:
            assert set(prev.terrains) <= set(st.terrains), f"{st.name} dropped one"
        prev = st


def test_terrain_gating_only_ever_narrows_the_configured_list():
    """A single-terrain study must stay single-terrain."""
    from quadruped.envs.curriculum import DifficultyCurriculum
    cur = DifficultyCurriculum()
    for i in range(len(cur.stages)):
        cur.index = i
        assert set(cur.apply_terrain_kinds(TERRAIN_KINDS)) <= set(TERRAIN_KINDS)
        # A config asking only for stairs still gets stairs, not silently flat.
        assert cur.apply_terrain_kinds(("stairs",)) == ("stairs",)


def test_the_final_rung_is_the_full_task():
    """The ladder must end at exactly what the config asks for, not near it."""
    from quadruped.envs.curriculum import DifficultyCurriculum
    from quadruped.envs.randomization import RandomizationRanges
    from quadruped.envs.worker_env import SubgoalRanges

    cur = DifficultyCurriculum()
    cur.index = len(cur.stages) - 1
    full_sg, full_rz = SubgoalRanges(), RandomizationRanges()
    assert cur.apply_subgoal(full_sg) == full_sg
    assert cur.apply_randomization(full_rz) == full_rz


def test_survival_promotes_and_falling_demotes():
    from quadruped.envs.curriculum import DifficultyCurriculum
    cur = DifficultyCurriculum(window=20, min_episodes=10)
    for _ in range(15):
        cur.end_episode(fell=False)
    assert cur.index == 1

    # Enough falls to flush the window, not just enough to dilute it: the
    # demote band is deliberately wide so a rung does not oscillate.
    for _ in range(25):
        cur.end_episode(fell=True)
    assert cur.index == 0


def test_promotion_clears_the_window_so_rungs_are_not_skipped():
    """The episodes that earned a promotion say nothing about the new rung."""
    from quadruped.envs.curriculum import DifficultyCurriculum
    cur = DifficultyCurriculum(window=20, min_episodes=10)
    for _ in range(11):
        cur.end_episode(fell=False)
    assert cur.index == 1
    # One episode was recorded after the promotion; the ten that earned it are
    # gone, so the new rung cannot promote again until it has its own evidence.
    assert len(cur._recent) < cur.min_episodes


def test_the_ladder_holds_until_enough_episodes_have_been_seen():
    """Promoting on three lucky episodes is noise, not competence."""
    from quadruped.envs.curriculum import DifficultyCurriculum
    cur = DifficultyCurriculum(window=50, min_episodes=30)
    for _ in range(29):
        cur.end_episode(fell=False)
    assert cur.index == 0
    cur.end_episode(fell=False)
    assert cur.index == 1


def test_a_disabled_ladder_is_the_full_task_immediately():
    """The control condition, and what evaluation uses."""
    from quadruped.envs.curriculum import DifficultyCurriculum
    from quadruped.envs.worker_env import SubgoalRanges
    cur = DifficultyCurriculum(enabled=False)
    assert cur.stage.name == "full"
    assert cur.progress == 1.0
    # Logged as the top rung, not as index 0 (Stage C runs with the ladder off).
    assert cur.rung == len(cur.stages) - 1 == 12
    assert DifficultyCurriculum(start_stage=3).rung == 3
    assert cur.apply_subgoal(SubgoalRanges()) == SubgoalRanges()
    for _ in range(100):
        assert cur.end_episode(fell=True) == 0


def test_rung_zero_leaves_the_robot_dynamics_untouched():
    """Randomisation 'off' must mean the URDF's own values, not round numbers.

    Setting foot friction to 1.0 when the URDF says 0.5 doubles the grip, and
    grip is not benign: the analytic gait goes from 17% to 85% velocity error
    between mu 0.5 and 1.25.
    """
    from quadruped.envs.curriculum import DifficultyCurriculum
    from quadruped.envs.randomization import RandomizationRanges
    cur = DifficultyCurriculum()
    cur.index = 0
    rz = cur.apply_randomization(RandomizationRanges())
    assert rz.foot_friction == (0.5, 0.5)
    assert rz.push_velocity == 0.0
    assert rz.latency_steps == (0, 0)


def test_intermediate_rungs_stay_inside_the_full_ranges():
    """A partial stage must interpolate, never overshoot."""
    from quadruped.envs.curriculum import DifficultyCurriculum
    from quadruped.envs.randomization import RandomizationRanges
    from quadruped.envs.worker_env import SubgoalRanges

    cur = DifficultyCurriculum()
    full_rz, full_sg = RandomizationRanges(), SubgoalRanges()
    for i in range(len(cur.stages)):
        cur.index = i
        rz, sg = cur.apply_randomization(full_rz), cur.apply_subgoal(full_sg)
        assert full_rz.foot_friction[0] <= rz.foot_friction[0]
        assert rz.foot_friction[1] <= full_rz.foot_friction[1]
        assert rz.push_velocity <= full_rz.push_velocity
        assert full_sg.body_height_delta[0] <= sg.body_height_delta[0]
        assert sg.body_height_delta[1] <= full_sg.body_height_delta[1]
        assert set(sg.gaits) <= set(full_sg.gaits)


def test_difficulty_state_round_trips_through_a_checkpoint():
    from quadruped.envs.curriculum import DifficultyCurriculum
    cur = DifficultyCurriculum(window=20, min_episodes=10)
    for _ in range(12):
        cur.end_episode(fell=False)
    other = DifficultyCurriculum(window=20, min_episodes=10)
    other.load_state_dict(cur.state_dict())
    assert other.index == cur.index
    assert other.n_promotions == cur.n_promotions


# ------------------------------------------------ command width on the ladder --
def test_the_ladder_opens_the_commands_last_one_step_per_rung():
    """T7: rungs 0-8 at the 40 % the T5 ladder numbers were measured at, then
    one command step per rung up to the full ranges, and nothing else changes
    on those rungs (one new difficulty per rung)."""
    from quadruped.envs.curriculum import DEFAULT_STAGES, V1_STAGES
    names = [st.name for st in DEFAULT_STAGES]
    wide = names.index("wide")
    assert all(st.command_factor == 0.4 for st in DEFAULT_STAGES[:wide + 1])
    assert DEFAULT_STAGES[-1].name == "full"
    assert DEFAULT_STAGES[-1].command_factor == 1.0
    for prev, st in zip(DEFAULT_STAGES[wide:], DEFAULT_STAGES[wide + 1:]):
        assert st.command_factor > prev.command_factor
        assert (st.gaits, st.terrains, st.subgoal_width, st.randomization) == (
            prev.gaits, prev.terrains, prev.subgoal_width, prev.randomization)
    # The v1 ladder leaves the width to the tracking rule, as it did.
    assert all(st.command_factor is None for st in V1_STAGES)


def test_a_ladder_width_switches_the_tracking_rule_off():
    """One lucky episode must not widen the ranges once the rung sets them."""
    cur = CommandCurriculum(start_factor=0.4, step=0.1, promote_error=0.15)
    cur.follow_ladder(0.55)
    assert cur.factor == pytest.approx(0.55)
    for _ in range(5):
        cur.update(0.01)
    assert cur.factor == pytest.approx(0.55)
    assert cur.ranges.lin_vel_x[1] == pytest.approx(0.55 * cur.full.lin_vel_x[1])
    cur.follow_ladder(None)                  # a rung without a width (V1_STAGES)
    cur.update(0.01)
    assert cur.factor == pytest.approx(0.65)


def test_the_reward_ramp_follows_the_run_clock():
    """T7: the ramp is over the whole run's steps, whatever the worker count."""
    cur = RewardCurriculum(start_scale=0.1, ramp_steps=3_000_000)
    cur.set_steps(1_500_000)
    assert cur.scale == pytest.approx(0.55)
    cur.step(300_000)                        # counts on locally between pushes
    assert cur.scale == pytest.approx(0.64)
    cur.set_steps(10_000_000)
    assert cur.scale == pytest.approx(1.0)
