"""Tests for the Gymnasium environment.

These are slower than the rest of the suite because they run real physics. They
earn it: everything below is a property that only appears once the whole stack —
terrain, scanner, generator, PD, rewards, curricula — is wired together, and
which no unit test on any single piece can see.
"""

from __future__ import annotations

import numpy as np
import pytest

from quadruped.envs.base_env import MAX_TILT, MIN_BASE_HEIGHT, EnvConfig, QuadrupedEnv
from quadruped.envs.commands import CommandRanges
from quadruped.envs.observations import WORKER_BLIND, WORKER_FULL
from quadruped.envs.randomization import RandomizationRanges
from quadruped.envs.worker_env import SubgoalRanges, WorkerEnv
from quadruped.robot.a1_config import N_JOINTS


def _cfg(**over) -> EnvConfig:
    """A small, fast config: short episodes on a small terrain."""
    base = dict(episode_seconds=2.0, terrain_size=8.0)
    base.update(over)
    return EnvConfig(**base)


@pytest.fixture
def env():
    e = WorkerEnv(_cfg())
    yield e
    e.close()


# -------------------------------------------------------------- gym contract --
def test_env_passes_the_gymnasium_api_check():
    """The 5-tuple step API and space conformance, checked by gymnasium itself.

    Run on the **evaluation** config, because ``check_env`` asserts that a fresh
    reset with the same seed and action reproduces the same reward — and a
    reward curriculum makes that false by construction. The ramp scales
    penalties by total steps taken, so the second rollout's reward differs from
    the first in the ninth significant digit. That is the curriculum working,
    not a bug, and the config where determinism genuinely must hold is the one
    used to produce results.
    """
    from gymnasium.utils.env_checker import check_env
    # One terrain, one difficulty, so the heightfield is never rebuilt after
    # construction. `check_env` resets twice inside one process and demands
    # identical results; a `replaceHeightfieldIndex` between those two resets
    # clears PyBullet's collision caches and the second episode legitimately
    # differs from the first. See the test below, which measures it. Pinning the
    # terrain scopes this check to what it is for: the env's API contract.
    e = WorkerEnv(EnvConfig.evaluation(
        episode_seconds=2.0, terrain_size=8.0,
        terrain_kinds=("flat",), terrain_levels=1))
    try:
        e.reset(seed=7)
        e.step(np.zeros(N_JOINTS))
        check_env(e, skip_render_check=True)
    finally:
        e.close()


def test_rebuilding_the_terrain_perturbs_that_episode_but_not_later_ones():
    """A measured, bounded caveat rather than a lurking surprise.

    Replacing the heightfield clears PyBullet's collision caches, so the episode
    that triggers a rebuild differs slightly from otherwise-identical episodes
    that reuse the same terrain. Every pair of non-rebuilding episodes is
    bit-identical.

    This costs nothing in practice -- training does not care, and results come
    from fresh processes replaying a seed from the start (the test above) -- but
    an undocumented non-determinism is worth more than the minutes it takes to
    pin down, and it is why `check_env` runs on a pinned terrain.
    """
    e = WorkerEnv(EnvConfig.evaluation(episode_seconds=2.0, terrain_size=8.0,
                                       terrain_kinds=("flat",), terrain_levels=1))
    try:
        e.action_space.seed(123)
        action = e.action_space.sample()
        obs, rebuilds = [], []
        for _ in range(4):
            e.reset(seed=123)
            rebuilds.append(e.terrain_rebuilds)
            obs.append(e.step(action)[0])

        assert rebuilds[1] == rebuilds[-1], "terrain was rebuilt mid-test"
        for i in range(1, 3):
            assert np.array_equal(obs[i], obs[i + 1]), f"episode {i + 1} drifted"
        # The first episode follows the constructor's build, so it is only equal
        # to float32 rounding rather than exactly.
        assert np.abs(obs[0] - obs[1]).max() < 1e-5
    finally:
        e.close()


def test_the_training_config_still_honours_the_five_tuple_api(env):
    """...and the training env, curricula and all, returns the right shapes."""
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs) and isinstance(info, dict)
    out = env.step(env.action_space.sample())
    assert len(out) == 5
    obs, reward, term, trunc, info = out
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float) and isinstance(term, bool)
    assert isinstance(trunc, bool) and isinstance(info, dict)


def test_spaces_match_what_reset_and_step_return(env):
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)

    obs, reward, term, trunc, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(term, bool) and isinstance(trunc, bool)


def test_observation_width_follows_the_configured_terms():
    """The registry's whole point, at env level."""
    blind = WorkerEnv(_cfg(observations=WORKER_BLIND, use_foot_scan=False))
    seeing = WorkerEnv(_cfg(observations=WORKER_FULL))
    try:
        assert blind.observation_space.shape == (69,)
        assert seeing.observation_space.shape == (205,)
    finally:
        blind.close()
        seeing.close()


def test_action_is_twelve_bounded_residuals(env):
    assert env.action_space.shape == (N_JOINTS,)
    assert np.all(env.action_space.low == -1.0)
    assert np.all(env.action_space.high == 1.0)


def test_out_of_range_actions_are_clipped_not_rejected(env):
    env.reset(seed=0)
    obs, r, *_ = env.step(np.full(N_JOINTS, 50.0))
    assert np.isfinite(obs).all() and np.isfinite(r)


# ------------------------------------------------------------- determinism --
def test_the_same_seed_reproduces_the_same_rollout():
    """A result that cannot be reproduced is not a result."""
    def rollout(seed):
        e = WorkerEnv(_cfg())
        try:
            obs, _ = e.reset(seed=seed)
            rng = np.random.default_rng(0)
            trace = [obs.copy()]
            rewards = []
            for _ in range(50):
                obs, r, term, trunc, _ = e.step(rng.uniform(-1, 1, N_JOINTS))
                trace.append(obs.copy())
                rewards.append(r)
                if term or trunc:
                    break
            return np.array(trace), np.array(rewards)
        finally:
            e.close()

    a_obs, a_rew = rollout(1234)
    b_obs, b_rew = rollout(1234)
    assert a_obs.shape == b_obs.shape
    assert a_obs == pytest.approx(b_obs)
    assert a_rew == pytest.approx(b_rew)


def test_a_seeded_episode_does_not_depend_on_the_episodes_before_it():
    """Bit-identical, not approximately equal: chaotic dynamics grow any ulp.

    Two history effects, both measured at ~2.5e-9 in reward: Bullet solved
    contacts in the order it found the pairs, which changes when the terrain is
    rebuilt (every ``terrain_refresh_episodes``, here after 10 episodes); and
    contact points cached from the previous episode survived the teleport to the
    new spawn (here after 6 or 7 episodes). Fixed by
    ``deterministicOverlappingPairs`` in the env and the contact flush in
    ``A1Robot.reset``.
    """
    def first_steps(env):
        obs, _ = env.reset(seed=123)
        rng = np.random.default_rng(5)
        trace, rewards = [obs], []
        for _ in range(25):
            obs, r, *_ = env.step(rng.uniform(-1, 1, N_JOINTS))
            trace.append(obs)
            rewards.append(r)
        return np.array(trace), np.array(rewards)

    cfg = EnvConfig.evaluation(episode_seconds=2.0, terrain_size=8.0,
                               terrain_kinds=("flat",), terrain_levels=1)
    fresh = WorkerEnv(cfg)
    try:
        want = first_steps(fresh)
    finally:
        fresh.close()
    for n_before in (6, 7, 11):
        e = WorkerEnv(cfg)
        try:
            for j in range(n_before):
                e.reset(seed=j)
                e.step(np.zeros(N_JOINTS))
            got = first_steps(e)
            assert np.array_equal(got[0], want[0]), f"after {n_before}: observations differ"
            assert np.array_equal(got[1], want[1]), f"after {n_before}: rewards differ"
        finally:
            e.close()


def test_different_seeds_give_different_rollouts():
    def first_obs(seed):
        e = WorkerEnv(_cfg())
        try:
            return e.reset(seed=seed)[0].copy()
        finally:
            e.close()
    assert not np.allclose(first_obs(1), first_obs(2))


# ----------------------------------------------------------------- episode --
def test_a_passive_robot_survives_a_flat_episode_to_the_time_limit():
    """The trajectory generator alone must still walk. If this fails, the
    baseline the residual is meant to improve on has regressed."""
    e = WorkerEnv(
        _cfg(episode_seconds=6.0,
             terrain_kinds=("flat",), terrain_curriculum=False,
             randomize=False, randomization=RandomizationRanges.off(),
             obs_noise=False, command_resample_seconds=None,
             command_zero_probability=0.0),
        subgoal_ranges=SubgoalRanges.fixed("trot"),
    )
    try:
        e.reset(seed=0, options={"command": np.array([0.4, 0.0, 0.0])})
        for _ in range(int(6.0 * e.control_freq)):
            _, _, term, trunc, info = e.step(np.zeros(N_JOINTS))
            if term or trunc:
                break
        assert not term, f"fell: {info['termination_reason']}"
        assert trunc, "episode should have reached the time limit"
    finally:
        e.close()


def test_episode_truncates_at_the_configured_length(env):
    env.reset(seed=0)
    limit = env.max_steps
    assert limit == int(2.0 * env.control_freq)
    for i in range(limit + 5):
        _, _, term, trunc, _ = env.step(np.zeros(N_JOINTS))
        if term or trunc:
            break
    assert i + 1 <= limit


def test_a_fall_terminates_rather_than_truncates(env):
    """PPO bootstraps differently across the two; conflating them misleads the
    critic about what surviving is worth."""
    env.reset(seed=0)
    for _ in range(env.max_steps):
        _, _, term, trunc, info = env.step(np.random.uniform(-1, 1, N_JOINTS))
        if term:
            assert info["termination_reason"] in ("low", "tilt", "contact")
            assert not trunc
            return
    pytest.skip("no fall occurred in this rollout")


def test_leaving_the_arena_truncates_and_is_not_counted_as_a_fall():
    """Running out of terrain is a property of the arena, not of the controller."""
    e = WorkerEnv(_cfg(terrain_size=8.0, out_of_bounds_margin=1.0))
    try:
        e.reset(seed=0)
        # Teleport past the edge rather than waiting for the robot to walk there.
        import pybullet as p
        p.resetBasePositionAndOrientation(
            e.robot.body_id, [10.0, 0.0, 0.35], [0, 0, 0, 1],
            physicsClientId=e.client)
        _, _, term, trunc, info = e.step(np.zeros(N_JOINTS))
        assert info["termination_reason"] == "out_of_bounds"
        assert trunc and not term
    finally:
        e.close()


def test_reset_clears_episode_state(env):
    env.reset(seed=0)
    for _ in range(20):
        env.step(np.random.uniform(-1, 1, N_JOINTS))
    env.reset(seed=1)
    assert env.step_count == 0
    assert env.metrics.steps == 0
    assert env._termination_reason == ""
    assert env.rewards.episode_sums()[env.rewards.terms[0]] == 0.0


# ----------------------------------------------------------------- terrain --
@pytest.mark.parametrize("kind", ["flat", "rough", "slope", "steps", "stairs", "stones"])
def test_every_terrain_kind_runs_without_exploding(kind):
    e = WorkerEnv(_cfg(terrain_kinds=(kind,), terrain_curriculum=False))
    try:
        obs, _ = e.reset(seed=0)
        assert np.isfinite(obs).all()
        for _ in range(40):
            obs, r, term, trunc, _ = e.step(np.zeros(N_JOINTS))
            assert np.isfinite(obs).all() and np.isfinite(r)
            if term or trunc:
                break
    finally:
        e.close()


def test_the_robot_spawns_standing_on_the_terrain_not_inside_it():
    """The spawn patch exists for exactly this."""
    for kind in ("stairs", "steps", "stones"):
        e = WorkerEnv(_cfg(terrain_kinds=(kind,), terrain_curriculum=False,
                           randomize=False,
                           randomization=RandomizationRanges.off()))
        try:
            e.reset(seed=3)
            st = e.robot.get_state()
            ground = float(e.terrain.height_at(st.base_pos[0], st.base_pos[1]))
            clearance = float(st.base_pos[2]) - ground
            assert MIN_BASE_HEIGHT < clearance < 0.45, f"{kind}: {clearance:.3f} m"
            assert abs(st.base_rpy[0]) < MAX_TILT and abs(st.base_rpy[1]) < MAX_TILT
        finally:
            e.close()


def test_terrain_is_reused_across_episodes_until_it_goes_stale():
    """Rebuilding costs ~27 ms; doing it every reset is a real tax.

    Counted rather than compared by array: reseeding with the same seed
    regenerates a byte-identical terrain, so an array comparison cannot tell a
    skipped rebuild from a repeated one.
    """
    e = WorkerEnv(_cfg(terrain_kinds=("rough",), terrain_curriculum=False,
                       terrain_refresh_episodes=5))
    try:
        e.reset(seed=0)
        after_first = e.terrain_rebuilds
        for _ in range(5):
            e.reset(seed=0)
        assert e.terrain_rebuilds == after_first, "rebuilt before going stale"

        for _ in range(15):
            e.reset(seed=0)
        rebuilds = e.terrain_rebuilds - after_first
        assert rebuilds >= 2, "terrain never refreshed"
        assert rebuilds <= 5, f"refreshed {rebuilds} times in 20 episodes"
    finally:
        e.close()


def test_terrain_is_rebuilt_when_the_curriculum_level_changes():
    e = WorkerEnv(_cfg(terrain_kinds=("rough",), terrain_refresh_episodes=999))
    try:
        e.reset(seed=0)
        before = e.terrain.heights.copy()
        e.terrain_curriculum.level = 5
        e.reset(seed=0)
        assert not np.array_equal(e.terrain.heights, before)
        assert e.terrain.difficulty == pytest.approx(1.0)
    finally:
        e.close()


# ------------------------------------------------------------------ subgoal --
def test_the_scripted_sampler_covers_every_gait():
    """Stage A must expose the worker to all four, or E1's gait claims are empty.

    Curriculum off: rung 0 deliberately samples only walk and trot, so this
    checks the *full* distribution the ladder eventually reaches.
    """
    e = WorkerEnv(_cfg(episode_seconds=1.0, difficulty_curriculum=False))
    try:
        seen = set()
        for s in range(40):
            e.reset(seed=s)
            seen.add(e._subgoal.gait.name)
        assert seen == {"walk", "trot", "pace", "gallop"}
    finally:
        e.close()


def test_the_subgoal_changes_within_an_episode():
    """Gait transitions are where a gait-conditioned policy breaks; they have to
    be in the training distribution, not only across episodes."""
    e = WorkerEnv(_cfg(episode_seconds=8.0, terrain_kinds=("flat",)),
                  subgoal_ranges=SubgoalRanges(resample_seconds=0.5))
    try:
        e.reset(seed=0)
        seen = set()
        for _ in range(200):
            _, _, term, trunc, _ = e.step(np.zeros(N_JOINTS))
            seen.add((e._subgoal.gait.name, round(e._subgoal.resolved_frequency(), 4)))
            if term or trunc:
                break
        assert len(seen) > 1
    finally:
        e.close()


def test_fixed_subgoal_ranges_hold_one_gait_for_evaluation():
    e = WorkerEnv(_cfg(), subgoal_ranges=SubgoalRanges.fixed("walk"))
    try:
        for s in range(5):
            e.reset(seed=s)
            assert e._subgoal.gait.name == "walk"
    finally:
        e.close()


# ---------------------------------------------------------------- curricula --
def test_the_evaluation_config_disables_every_source_of_randomness():
    cfg = EnvConfig.evaluation()
    assert not cfg.randomize and not cfg.obs_noise
    assert cfg.command_resample_seconds is None
    assert not cfg.terrain_curriculum and not cfg.command_curriculum
    assert cfg.randomization.foot_friction == (0.5, 0.5)   # the URDF's own value
    assert not cfg.difficulty_curriculum                    # always the full task


def test_per_step_info_reports_the_diagnostics_training_needs(env):
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(N_JOINTS))
    for key in ("terrain_kind", "terrain_level", "gait", "command",
                "termination_reason"):
        assert key in info


def test_the_reward_breakdown_is_opt_in(env):
    """Off by default -- a 20-key dict per step, for data plotted per episode."""
    env.reset(seed=0)
    assert "reward_terms" not in env.step(np.zeros(N_JOINTS))[4]

    e = WorkerEnv(_cfg(log_reward_terms=True))
    try:
        e.reset(seed=0)
        terms = e.step(np.zeros(N_JOINTS))[4]["reward_terms"]
        assert isinstance(terms, dict) and terms
    finally:
        e.close()


def test_cumulative_training_progress_is_reported_only_at_episode_end(env):
    """Per-step info must depend on the seed and actions alone.

    Curriculum scales grow with total steps taken, so reporting them every step
    made two identically-seeded rollouts produce different info -- and made the
    env fail gymnasium's own determinism check for a real reason.
    """
    env.reset(seed=0)
    _, _, _, _, mid = env.step(np.zeros(N_JOINTS))
    assert "reward_scale" not in mid
    assert "episode_metrics" not in mid

    for _ in range(env.max_steps):
        _, _, term, trunc, end = env.step(np.zeros(N_JOINTS))
        if term or trunc:
            break
    for key in ("episode_metrics", "reward_sums", "command_factor",
                "reward_scale", "terrain_histogram"):
        assert key in end


def test_reward_terms_sum_to_the_returned_reward():
    e = WorkerEnv(_cfg(log_reward_terms=True))
    try:
        e.reset(seed=0)
        _, reward, _, _, info = e.step(np.zeros(N_JOINTS))
        # clip_negative may raise the total above the sum, never lower it.
        assert reward >= sum(info["reward_terms"].values()) - 1e-9
    finally:
        e.close()


def test_command_ranges_start_narrow_under_the_curriculum():
    e = WorkerEnv(_cfg(command_curriculum=True,
                       command_ranges=CommandRanges((-1, 1), (-0.6, 0.6), (-1, 1))))
    try:
        e.reset(seed=0)
        assert e.commands.ranges.max_speed < 1.0
    finally:
        e.close()


def test_penalties_are_ramped_in_at_the_start_of_training(env):
    env.reset(seed=0)
    env.step(np.zeros(N_JOINTS))
    assert env.reward_curriculum.scale < 1.0
    assert env.rewards.weights["energy"] < env.cfg.reward_weights["energy"]


# ------------------------------------------------------------------ render --
def test_rgb_array_render_returns_a_frame():
    """The video recorder depends on this shape and dtype."""
    e = WorkerEnv(_cfg(), render_mode="rgb_array")
    try:
        e.reset(seed=0)
        frame = e.render()
        assert frame.shape == (720, 1280, 3)
        assert frame.dtype == np.uint8
    finally:
        e.close()


def test_render_returns_none_when_headless(env):
    env.reset(seed=0)
    assert env.render() is None


def test_close_is_idempotent():
    e = WorkerEnv(_cfg())
    e.close()
    e.close()


# ------------------------------------------------------- E1 ablation arms --
def test_the_end_to_end_arm_ignores_the_trajectory_generator():
    """E1's end-to-end condition must actually remove the analytic prior.

    Otherwise the arm measures nothing: a config that says "no prior" while
    still adding the residual to `q_ref` is the residual condition wearing a
    different name, and the sample-efficiency claim built on it is empty.
    """
    e = WorkerEnv(_cfg(use_trajectory_generator=False, action_scale=1.0))
    try:
        e.reset(seed=0)
        # A zero action must command exactly the nominal stance, whatever the
        # gait clock is doing.
        e.step(np.zeros(N_JOINTS))
        assert e._q_target == pytest.approx(e.rcfg.q_nominal)
        # ...and it must NOT equal what the generator is asking for, or the two
        # arms are not distinguishable.
        assert not np.allclose(e._tg_out.q_ref, e.rcfg.q_nominal)
    finally:
        e.close()


def test_the_residual_arm_tracks_the_generator():
    """The other half: with the prior on, a zero action follows q_ref."""
    e = WorkerEnv(_cfg())
    try:
        e.reset(seed=0)
        e.step(np.zeros(N_JOINTS))
        assert e._q_target == pytest.approx(e._tg_out.q_ref)
    finally:
        e.close()


def test_action_scale_bounds_the_residual():
    """Authority is a config key, and it has to actually bound the command."""
    for scale in (0.1, 0.25, 1.0):
        e = WorkerEnv(_cfg(action_scale=scale))
        try:
            e.reset(seed=0)
            e.step(np.ones(N_JOINTS))
            deviation = np.abs(e._q_target - e._tg_out.q_ref).max()
            assert deviation <= scale + 1e-9
        finally:
            e.close()


# ------------------------------------------------- difficulty curriculum --
def test_the_env_starts_on_the_easiest_difficulty_rung():
    """The whole point: an untrained policy must start where it can succeed."""
    e = WorkerEnv(_cfg(difficulty_curriculum=True))
    try:
        e.reset(seed=0)
        assert e.difficulty.index == 0
        assert set(e.subgoals.ranges.gaits) <= {"walk", "trot"}
        assert not e.randomizer.enabled, "rung 0 must leave the robot untouched"
    finally:
        e.close()


def test_a_disabled_difficulty_curriculum_gives_the_full_task():
    e = WorkerEnv(_cfg(difficulty_curriculum=False))
    try:
        e.reset(seed=0)
        assert e.difficulty.stage.name == "full"
        assert len(e.subgoals.ranges.gaits) == 4
        assert e.randomizer.enabled
    finally:
        e.close()


def test_promotion_widens_what_the_env_actually_samples():
    """The rung has to change the environment, not just a counter."""
    e = WorkerEnv(_cfg(difficulty_curriculum=True))
    try:
        e.reset(seed=0)
        narrow = e.subgoals.ranges
        e.difficulty.index = len(e.difficulty.stages) - 1
        e.reset(seed=0)
        wide = e.subgoals.ranges
        assert len(wide.gaits) > len(narrow.gaits)
        assert wide.body_height_delta[0] < narrow.body_height_delta[0]
        assert e.randomizer.enabled
    finally:
        e.close()


def test_the_analytic_prior_survives_the_first_rung():
    """The measurement the whole ladder is built on.

    With action = 0 the robot is driven by the trajectory generator alone. If it
    cannot survive rung 0, an untrained policy has nothing to learn from — which
    is exactly what went wrong before the ladder existed: the full task survived
    1.79 s and fell 6/6.
    """
    e = WorkerEnv(_cfg(episode_seconds=10.0, difficulty_curriculum=True,
                       terrain_kinds=("flat",), terrain_levels=1))
    try:
        survived = 0
        for s in range(4):
            e.reset(seed=s)
            steps = 0
            for _ in range(int(10.0 * e.control_freq)):
                _, _, term, trunc, _ = e.step(np.zeros(N_JOINTS))
                steps += 1
                if term or trunc:
                    break
            survived += int(not term)
        assert survived >= 3, f"the prior only survived {survived}/4 at rung 0"
    finally:
        e.close()


def test_the_rung_sets_the_command_ranges():
    """T7: the command width comes from the rung, and the tracking rule is off."""
    full = EnvConfig().command_ranges
    e = WorkerEnv(_cfg(difficulty_curriculum=True))
    try:
        e.reset(seed=0)
        assert e.commands.ranges == full.scaled(0.4)
        e.difficulty.index = [st.name for st in e.difficulty.stages].index("cmd70")
        e.reset(seed=0)
        assert e.commands.ranges == full.scaled(0.7)
        e.command_curriculum.update(0.0)     # a perfect episode
        e.reset(seed=1)
        assert e.commands.ranges == full.scaled(0.7)
    finally:
        e.close()


def test_without_the_ladder_width_the_tracking_rule_is_back():
    from quadruped.envs.curriculum import V1_STAGES
    full = EnvConfig().command_ranges
    for over in (dict(command_from_ladder=False), dict()):
        e = WorkerEnv(_cfg(difficulty_curriculum=True, **over))
        if not over:
            e.difficulty.stages = V1_STAGES
        try:
            e.reset(seed=0)
            assert e.commands.ranges == full.scaled(0.4)
            e.command_curriculum.update(0.0)
            e.reset(seed=1)
            assert e.commands.ranges == full.scaled(0.5)
        finally:
            e.close()


def test_the_run_clock_sets_the_reward_ramp():
    e = WorkerEnv(_cfg(reward_ramp_steps=3_000_000))
    try:
        e.reset(seed=0)
        e.set_training_step(1_500_000)
        assert e.reward_curriculum.scale == pytest.approx(0.55)
    finally:
        e.close()


def test_episode_end_info_reports_the_difficulty_rung():
    e = WorkerEnv(_cfg(episode_seconds=1.0))
    try:
        e.reset(seed=0)
        for _ in range(e.max_steps):
            _, _, term, trunc, info = e.step(np.zeros(N_JOINTS))
            if term or trunc:
                break
        for key in ("difficulty_stage", "difficulty_name", "difficulty_survival"):
            assert key in info
    finally:
        e.close()


# ------------------------------------------------------ termination rule (T3) --
def _flat_env(**over):
    return WorkerEnv(_cfg(terrain_kinds=("flat",), terrain_curriculum=False,
                          randomize=False, randomization=RandomizationRanges.off(),
                          obs_noise=False, log_reward_terms=True, **over),
                     subgoal_ranges=SubgoalRanges.fixed("trot"))


def _contacts_now(robot):
    import pybullet as pb
    pb.performCollisionDetection(physicsClientId=robot.client)
    return robot.has_termination_contact(), robot.has_collision_contact()


def test_the_trunk_resting_on_the_ground_is_a_termination_contact():
    import pybullet as pb
    e = _flat_env()
    try:
        e.reset(seed=0)
        r = e.robot
        assert _contacts_now(r) == (False, False), "standing robot touches with feet only"
        x, y, _ = pb.getBasePositionAndOrientation(r.body_id, physicsClientId=r.client)[0]
        upside_down = pb.getQuaternionFromEuler([np.pi, 0.0, 0.0])
        ground = float(e.terrain.height_at(x, y))
        pb.resetBasePositionAndOrientation(r.body_id, [x, y, ground + 0.04], upside_down,
                                           physicsClientId=r.client)
        term, _ = _contacts_now(r)
        assert term
    finally:
        e.close()


def test_leg_contact_is_penalised_but_does_not_end_the_episode():
    """Calves brushing a stair edge are a penalty, not a fall (T3)."""
    e = _flat_env()
    try:
        e.reset(seed=0)
        e.robot.has_termination_contact = lambda: False
        e.robot.has_undesired_contact = lambda: True     # a calf is touching
        _, _, term, _, info = e.step(np.zeros(N_JOINTS))
        assert not term and info.get("termination_reason") != "contact"
        assert info["reward_terms"]["collision"] < 0.0
    finally:
        e.close()


def test_the_v1_rule_ends_the_episode_on_leg_contact():
    e = _flat_env(terminate_on_leg_contact=True)
    try:
        e.reset(seed=0)
        e.robot.has_termination_contact = lambda: False
        e.robot.has_undesired_contact = lambda: True
        _, _, term, _, info = e.step(np.zeros(N_JOINTS))
        assert term and info["termination_reason"] == "contact"
    finally:
        e.close()


def test_trunk_contact_ends_the_episode():
    e = _flat_env()
    try:
        e.reset(seed=0)
        e.robot.has_termination_contact = lambda: True
        _, _, term, _, info = e.step(np.zeros(N_JOINTS))
        assert term and info["termination_reason"] == "contact"
    finally:
        e.close()


# ------------------------------------------------------------- T5: the prior --
def test_the_raibert_term_gets_the_base_frame_velocity():
    """v1 fed the world-frame velocity into a base-frame formula (T4, cause 3)."""
    import pybullet as pb
    for base_frame in (True, False):
        e = _flat_env(raibert_base_frame=base_frame)
        try:
            e.reset(seed=0)
            r = e.robot
            pos = pb.getBasePositionAndOrientation(r.body_id, physicsClientId=r.client)[0]
            facing_left = pb.getQuaternionFromEuler([0.0, 0.0, np.pi / 2])
            pb.resetBasePositionAndOrientation(r.body_id, pos, facing_left,
                                               physicsClientId=r.client)
            pb.resetBaseVelocity(r.body_id, [0.3, 0.0, 0.0], [0.0, 0.0, 0.0],
                                 physicsClientId=r.client)
            seen = {}
            step = e.tg.step

            def spy(dt, subgoal, command, v_actual=None, **kw):
                seen["v"] = np.asarray(v_actual, dtype=np.float64)
                seen["state"] = r.get_state()
                return step(dt, subgoal, command, v_actual=v_actual, **kw)

            e.tg.step = spy
            e.step(np.zeros(N_JOINTS))
            st = seen["state"]
            want = st.base_lin_vel_local if base_frame else st.base_lin_vel
            assert np.allclose(seen["v"], want)
            # Moving along world +x while facing +y is moving to the robot's right.
            if base_frame:
                assert seen["v"][1] == pytest.approx(-0.3, abs=0.02)
                assert abs(seen["v"][0]) < 0.02
        finally:
            e.close()


def _spawn_env(kind: str, **over) -> WorkerEnv:
    return WorkerEnv(EnvConfig.evaluation(episode_seconds=2.0, terrain_kinds=(kind,),
                                          terrain_levels=6, terrain_size=8.0, **over),
                     subgoal_ranges=SubgoalRanges.fixed("trot"))


@pytest.mark.parametrize("kind,level", [("slope", 5), ("stairs", 3)])
def test_the_terrain_aware_spawn_starts_with_every_stance_foot_on_the_ground(kind, level):
    """T4, cause 4: v1 dropped a level robot from above the highest ground.

    On a 20 deg slope that left the robot 0.38-0.42 m up and still falling at
    ~1 m/s when the first observation was taken; the stance feet hung up to
    15 cm above the ground.
    """
    for aware in (True, False):
        e = _spawn_env(kind, terrain_aware_spawn=aware)
        try:
            e.reset(seed=1, options={"terrain_level": level, "rebuild_terrain": True})
            st = e.robot.get_state()
            ground = float(e.terrain.height_at(st.base_pos[0], st.base_pos[1]))
            clearance = float(st.base_pos[2]) - ground
            stance = e.tg.schedule.state().in_stance
            feet_ground = e.terrain.height_at(st.foot_pos[:, 0], st.foot_pos[:, 1])
            gap = np.abs(st.foot_pos[stance, 2] - feet_ground[stance])
            if aware:
                assert gap.max() < 0.01, f"{kind}: a stance foot {gap.max():.3f} m off the ground"
                assert abs(clearance - e.rcfg.contact_depth) < 0.03, f"{kind}: {clearance:.3f} m"
                assert np.linalg.norm(st.base_lin_vel) < 0.3
                assert np.abs(st.base_rpy[:2]).max() < np.radians(5)
            else:
                assert clearance > e.rcfg.contact_depth + 0.05, "v1 is expected to start in the air"
        finally:
            e.close()


def test_both_spawn_rules_agree_on_flat_ground():
    """Flat ground has nothing to adapt to, and both rules draw the same randoms."""
    obs = []
    for aware in (True, False):
        e = WorkerEnv(_cfg(terrain_kinds=("flat",), difficulty_curriculum=False,
                           terrain_aware_spawn=aware))
        try:
            o, _ = e.reset(seed=4)
            assert e.randomizer.enabled
            obs.append(o)
        finally:
            e.close()
    assert np.allclose(obs[0], obs[1], atol=1e-5)


@pytest.mark.parametrize("gait,vx", [("pace", 0.2), ("gallop", 0.5)])
def test_the_prior_holds_pace_and_gallop_at_the_middle_of_their_swing_range(gait, vx):
    """Where the ladder starts a new gait: the middle of its swing-height range.

    With the v1 ranges (pace 4-18 cm, gallop 5-20 cm) that middle was 11 and
    12.5 cm, and the prior fell in 90 % (pace, 0.2 m/s) and 100 % (gallop, any
    speed) of 10 s episodes.
    """
    e = WorkerEnv(EnvConfig.evaluation(episode_seconds=6.0, terrain_size=8.0,
                                       terrain_kinds=("flat",), terrain_levels=1),
                  subgoal_ranges=SubgoalRanges.fixed(gait))
    try:
        survived = 0
        for seed in range(4):
            e.reset(seed=seed, options={"command": np.array([vx, 0.0, 0.0])})
            for _ in range(int(6.0 * e.control_freq)):
                _, _, term, trunc, _ = e.step(np.zeros(N_JOINTS))
                if term or trunc:
                    break
            survived += int(not term)
        assert survived >= 3, f"{gait}: the prior survived {survived}/4"
    finally:
        e.close()


@pytest.mark.parametrize("blend", [True, False], ids=["blended", "instant"])
def test_a_walk_to_trot_switch_does_not_jump_the_reference_pose(blend):
    """T8: gait switches go through the GaitBlender.

    Sampled at 500 Hz (one physics step per control step) so a real jump is not
    hidden behind ordinary swing motion. Measured, max |dq_ref| per 2 ms step:
    steady walking 0.024 rad; instant switch 0.30; blended 0.029.
    """
    import dataclasses

    from quadruped.envs.worker_env import SubgoalSampler

    e = WorkerEnv(EnvConfig.evaluation(episode_seconds=10.0, terrain_size=8.0,
                                       terrain_kinds=("flat",), terrain_levels=1,
                                       blend_gaits=blend, control_freq=500),
                  subgoal_ranges=SubgoalRanges.fixed("walk"))
    try:
        e.reset(seed=0, options={"command": np.array([0.3, 0.0, 0.0])})
        trot = SubgoalSampler(e.rcfg, SubgoalRanges.fixed("trot")).subgoal
        q = []
        for k in range(1500):
            if k == 600:
                # WorkerEnv re-reads its sampler every step, so switch it there.
                e.subgoals._subgoal = dataclasses.replace(trot)
            _, _, term, _, _ = e.step(np.zeros(N_JOINTS))
            assert not term
            q.append(e._tg_out.q_ref.copy())
        assert e.tg.schedule.gait.name == "trot"
        dq = np.abs(np.diff(np.array(q), axis=0)).max(axis=1)
        steady, switch = dq[300:599].max(), dq[599:1400].max()
        if blend:
            assert switch < 1.5 * steady, f"{switch:.3f} rad vs steady {steady:.3f}"
        else:
            assert switch > 5.0 * steady, "v1 is expected to jump"
    finally:
        e.close()
