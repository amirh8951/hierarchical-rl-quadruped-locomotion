"""Tests for Stage B's ManagerEnv (AI_TASKS T9).

Most tests drive the manager over a stand-in worker that always returns zeros
(the analytic prior alone), which is fast and needs no torch. The tests about
the *frozen* worker train a tiny Stage A policy once, save it like a real run,
and load it back the way Stage B does.
"""

from __future__ import annotations

import numpy as np
import pytest

from quadruped.envs.base_env import EnvConfig
from quadruped.envs.manager_env import (
    N_MANAGER_ACTIONS,
    WORKER_ONLY_TERMS,
    ManagerEnv,
)
from quadruped.envs.observations import MANAGER_DEFAULT, PRESET_DIMS
from quadruped.envs.worker_env import (
    SubgoalRanges,
    SubgoalSampler,
    WorkerEnv,
    subgoal_from_unit,
)
from quadruped.gait.gait_library import GAIT_NAMES, get_gait
from quadruped.gait.trajectory_generator import Subgoal
from quadruped.robot.a1_config import N_JOINTS, RobotConfig


def _cfg(**over) -> EnvConfig:
    base = dict(episode_seconds=2.0, terrain_size=8.0)
    base.update(over)
    return EnvConfig(**base)


def zero_worker(obs: np.ndarray) -> np.ndarray:
    return np.zeros(N_JOINTS)


def _action(gait: str, u: float = 0.0) -> np.ndarray:
    """A manager action that picks ``gait``, all continuous dims at ``u``."""
    a = np.full(N_MANAGER_ACTIONS, u, dtype=np.float64)
    a[:len(GAIT_NAMES)] = -1.0
    a[GAIT_NAMES.index(gait)] = 1.0
    return a


@pytest.fixture
def menv():
    e = ManagerEnv(_cfg(), worker=zero_worker)
    yield e
    e.close()


# --------------------------------------------------------------- the spaces --
def test_spaces_match_the_design(menv):
    assert menv.observation_space.shape == (PRESET_DIMS["MANAGER_DEFAULT"],)
    assert menv.action_space.shape == (10,)
    assert float(menv.action_space.low.min()) == -1.0
    assert float(menv.action_space.high.max()) == 1.0
    obs, _ = menv.reset(seed=0)
    assert obs.shape == menv.observation_space.shape and obs.dtype == np.float32
    assert np.isfinite(obs).all()
    obs, r, term, trunc, _ = menv.step(menv.action_space.sample())
    assert menv.observation_space.contains(obs)
    assert isinstance(r, float) and isinstance(term, bool) and isinstance(trunc, bool)


def test_the_inner_env_gets_the_scan_and_loses_the_worker_only_terms():
    cfg = _cfg(use_base_scan=False)
    e = ManagerEnv(cfg, worker=zero_worker)
    try:
        assert e.worker_env.cfg.use_base_scan
        for term in WORKER_ONLY_TERMS:
            assert e.worker_env.cfg.reward_weights[term] == 0.0
            assert term not in e.worker_env.rewards.weights
        # the rest unchanged
        assert e.worker_env.cfg.reward_weights["lin_vel_tracking"] == \
            cfg.reward_weights["lin_vel_tracking"]
        assert cfg.reward_weights["residual_magnitude"] > 0.0, "caller's cfg untouched"
    finally:
        e.close()


def test_the_manager_sees_the_same_robot_state_as_the_worker():
    e = ManagerEnv(_cfg(obs_noise=False), worker=zero_worker)
    try:
        e.reset(seed=2)
        obs, *_ = e.step(_action("trot"))
        w = e.worker_env
        mine = e.obs_builder.slices
        theirs = w.obs_builder.slices
        worker_obs = w.obs_builder.build(w.obs_context())
        for term in ("base_lin_vel", "base_ang_vel", "projected_gravity", "command"):
            np.testing.assert_array_equal(obs[mine[term]],
                                          worker_obs[theirs[term]].astype(np.float32))
    finally:
        e.close()


# ------------------------------------------------------------ one step = 5 --
def test_one_manager_step_is_five_worker_steps(menv):
    menv.reset(seed=1)
    before = menv.worker_env.step_count
    menv.step(_action("trot"))
    assert menv.worker_env.step_count - before == 5
    e = ManagerEnv(_cfg(), worker=zero_worker, decimation=3)
    try:
        e.reset(seed=1)
        e.step(_action("trot"))
        assert e.worker_env.step_count == 3
    finally:
        e.close()


def test_the_reward_is_the_sum_of_the_inner_rewards():
    """Same seed, same worker actions: the manager reward = sum of 5 inner ones."""
    cfg = _cfg(obs_noise=False)
    e = ManagerEnv(cfg, worker=zero_worker, gait_switch_penalty=0.0)
    inner = WorkerEnv(e.cfg, subgoal_ranges=e.subgoal_ranges)
    try:
        e.reset(seed=4)
        a = _action("trot", 0.2)
        inner.external_subgoal = e._start_subgoal()
        inner.reset(seed=4)
        inner.external_subgoal = e.subgoal_for(a)
        expected = sum(inner.step(np.zeros(N_JOINTS))[1] for _ in range(5))
        _, r, *_ = e.step(a)
        assert r == pytest.approx(expected, rel=1e-12, abs=1e-12)
    finally:
        e.close()
        inner.close()


def test_termination_and_truncation_pass_through_and_stop_the_inner_loop(menv):
    menv.reset(seed=1)
    real_step = menv.worker_env.step
    calls = []

    def falls_on_the_second_step(action):
        obs, r, term, trunc, info = real_step(action)
        calls.append(1)
        return obs, r, len(calls) == 2, False, info

    menv.worker_env.step = falls_on_the_second_step
    _, _, term, trunc, info = menv.step(_action("trot"))
    assert (term, trunc) == (True, False)
    assert len(calls) == 2, "the inner loop must stop at the fall"
    assert "gait_switches" in info and info["manager_steps"] == 1

    def times_out(action):
        obs, r, _, _, info = real_step(action)
        return obs, r, False, True, info

    menv.worker_env.step = times_out
    _, _, term, trunc, _ = menv.step(_action("trot"))
    assert (term, trunc) == (False, True)


def test_an_episode_lasts_the_worker_episode_divided_by_the_decimation():
    e = ManagerEnv(_cfg(episode_seconds=1.0), worker=zero_worker)
    try:
        e.reset(seed=0)
        n, trunc = 0, False
        while not trunc:
            _, _, term, trunc, _ = e.step(_action("trot"))
            n += 1
            assert not term
        assert n == 50 // 5
    finally:
        e.close()


# ------------------------------------------------------- action -> subgoal --
def _inside(s: Subgoal, ranges: SubgoalRanges, depth: float) -> bool:
    g = s.gait
    f_lo, f_hi = g.freq_range
    h_lo, h_hi = g.swing_height_range
    fs = [f_lo + t * (f_hi - f_lo) for t in ranges.frequency_span]
    hs = [h_lo + t * (h_hi - h_lo) for t in ranges.swing_height_span]
    eps = 1e-12
    return (g.name in ranges.gaits
            and fs[0] - eps <= s.frequency <= fs[1] + eps
            and hs[0] - eps <= s.swing_height <= hs[1] + eps
            and all(ranges.stride_scale[0] - eps <= x <= ranges.stride_scale[1] + eps
                    for x in s.stride_scale)
            and ranges.body_height_delta[0] - eps <= s.body_height - depth
            <= ranges.body_height_delta[1] + eps
            and ranges.stance_width_offset[0] - eps <= s.stance_width_offset
            <= ranges.stance_width_offset[1] + eps)


def test_a_zero_action_is_a_valid_subgoal_at_the_middle_of_the_ranges(menv):
    menv.reset(seed=0)
    depth = menv.worker_env.rcfg.posture.foot_origin_depth
    s = menv.subgoal_for(np.zeros(N_MANAGER_ACTIONS))
    assert _inside(s, menv.subgoal_ranges, depth)
    r = menv.subgoal_ranges
    assert s.stride_scale == (pytest.approx(1.0), pytest.approx(1.0))
    assert s.body_height - depth == pytest.approx(np.mean(r.body_height_delta))
    assert s.stance_width_offset == pytest.approx(np.mean(r.stance_width_offset))


def test_every_action_maps_inside_the_ranges_and_the_extremes_reach_their_ends(menv):
    menv.reset(seed=0)
    menv.difficulty.index = len(menv.difficulty.stages) - 1     # all four gaits
    depth = menv.worker_env.rcfg.posture.foot_origin_depth
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = rng.uniform(-1.5, 1.5, N_MANAGER_ACTIONS)          # beyond the box too
        assert _inside(menv.subgoal_for(a), menv.subgoal_ranges, depth)
    lo = menv.subgoal_for(_action("walk", -1.0))
    hi = menv.subgoal_for(_action("walk", 1.0))
    walk, r = get_gait("walk"), menv.subgoal_ranges
    assert lo.frequency == pytest.approx(walk.freq_range[0])
    assert hi.frequency == pytest.approx(walk.freq_range[1])
    assert lo.stride_scale[0] == pytest.approx(r.stride_scale[0])
    assert hi.body_height - depth == pytest.approx(r.body_height_delta[1])


def test_the_gait_is_the_argmax_over_the_gaits_the_rung_allows(menv):
    menv.reset(seed=0)
    menv.difficulty.index = 0
    rung0 = menv.difficulty.stage.gaits
    assert menv.allowed_gaits() == tuple(g for g in GAIT_NAMES if g in rung0)
    # gallop has the largest logit, but rung 0 does not allow it
    a = np.array([0.1, 0.3, 0.5, 0.9] + [0.0] * 6)
    assert "gallop" not in rung0
    assert menv.subgoal_for(a).gait.name == "trot"
    menv.difficulty.index = len(menv.difficulty.stages) - 1
    assert menv.subgoal_for(a).gait.name == "gallop"
    for g in GAIT_NAMES:
        assert menv.subgoal_for(_action(g)).gait.name == g


def test_the_chosen_subgoal_is_what_the_worker_runs_and_observes(menv):
    menv.reset(seed=0)
    a = _action("walk", 0.4)
    _, _, _, _, info = menv.step(a)
    s = menv.subgoal_for(a)
    assert menv.worker_env._subgoal == s
    assert info["gait"] == "walk" and info["subgoal"]["gait"] == "walk"
    assert info["subgoal"]["frequency"] == pytest.approx(s.frequency)
    assert info["terrain_kind"] == menv.worker_env.terrain.kind
    # and the manager's gait one-hot shows it
    obs = menv._observe()
    sl = menv.obs_builder.slices["gait_one_hot"]
    assert int(np.argmax(obs[sl])) == GAIT_NAMES.index("walk")


# ---------------------------------------------------------- gait switching --
def test_a_gait_change_costs_exactly_the_penalty():
    """Two identical envs that differ only in the penalty: the rewards differ by
    the penalty on a switch, and not at all when the gait is held."""
    cfg = _cfg(obs_noise=False)
    a, b = (ManagerEnv(cfg, worker=zero_worker, gait_switch_penalty=p)
            for p in (0.1, 0.0))
    try:
        a.reset(seed=3)
        b.reset(seed=3)
        _, ra, _, _, ia = a.step(_action("walk"))     # trot -> walk: a switch
        _, rb, *_ = b.step(_action("walk"))
        assert ia["gait_switched"]
        assert ra == pytest.approx(rb - 0.1, abs=1e-12)
        _, ra, _, _, ia = a.step(_action("walk"))     # held
        _, rb, *_ = b.step(_action("walk"))
        assert not ia["gait_switched"]
        assert ra == rb
    finally:
        a.close()
        b.close()


def test_an_episode_starts_in_trot_so_holding_trot_is_never_a_switch(menv):
    obs, info = menv.reset(seed=0)
    assert info["gait"] == "trot"
    _, _, _, _, info = menv.step(_action("trot"))
    assert not info["gait_switched"]


# --------------------------------------------------------- determinism etc. --
def test_a_seeded_episode_is_reproducible():
    cfg = EnvConfig.evaluation(episode_seconds=1.0, terrain_size=8.0,
                               terrain_kinds=("flat",), terrain_levels=1)
    runs = []
    for _ in range(2):
        e = ManagerEnv(cfg, worker=zero_worker)
        try:
            obs, _ = e.reset(seed=11)
            rng = np.random.default_rng(5)
            out = [obs]
            for _ in range(4):
                o, r, *_ = e.step(rng.uniform(-1, 1, N_MANAGER_ACTIONS))
                out += [o, np.array([r])]
            runs.append(np.concatenate(out))
        finally:
            e.close()
    np.testing.assert_array_equal(runs[0], runs[1])


def test_the_manager_passes_the_gymnasium_api_check():
    from gymnasium.utils.env_checker import check_env
    e = ManagerEnv(EnvConfig.evaluation(episode_seconds=1.0, terrain_size=8.0,
                                        terrain_kinds=("flat",), terrain_levels=1),
                   worker=zero_worker)
    try:
        e.reset(seed=7)
        e.step(np.zeros(N_MANAGER_ACTIONS))
        check_env(e, skip_render_check=True)
    finally:
        e.close()


def test_the_training_clock_is_converted_to_worker_steps(menv):
    menv.set_training_step(1000)
    assert menv.reward_curriculum._steps == 5000


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError, match="exactly one"):
        ManagerEnv(_cfg())
    with pytest.raises(ValueError, match="decimation"):
        ManagerEnv(_cfg(), worker=zero_worker, decimation=0)
    with pytest.raises(ValueError, match="gait_switch_penalty"):
        ManagerEnv(_cfg(), worker=zero_worker, gait_switch_penalty=-0.1)


# ------------------------------------------- the scripted sampler is intact --
def test_the_sampler_split_into_draw_and_map_kept_every_draw():
    """Stage A must not change: the draw -> map sampler reproduces v2's draws."""
    rc = RobotConfig.load()

    def old_sample(r, g):          # SubgoalSampler.sample before T9, verbatim
        gait = get_gait(str(r.choice(g.gaits)))
        f_lo, f_hi = gait.freq_range
        t = r.uniform(*g.frequency_span)
        frequency = f_lo + t * (f_hi - f_lo)
        h_lo, h_hi = gait.swing_height_range
        t = r.uniform(*g.swing_height_span)
        swing_height = h_lo + t * (h_hi - h_lo)
        return Subgoal(
            gait=gait, frequency=float(frequency), swing_height=float(swing_height),
            stride_scale=(float(r.uniform(*g.stride_scale)),
                          float(r.uniform(*g.stride_scale))),
            body_height=float(rc.posture.foot_origin_depth
                              + r.uniform(*g.body_height_delta)),
            stance_width_offset=float(r.uniform(*g.stance_width_offset)),
        )

    for ranges in (SubgoalRanges(), SubgoalRanges.fixed("walk"),
                   SubgoalRanges(frequency_span=(0.3, 0.7), stride_scale=(0.9, 1.1))):
        for seed in range(50):
            s = SubgoalSampler(rc, ranges, rng=np.random.default_rng(seed))
            r = np.random.default_rng(seed)
            old_sample(r, ranges)                     # the constructor's draw
            for _ in range(5):
                assert s.sample() == old_sample(r, ranges)


def test_subgoal_from_unit_clips_and_checks_its_input():
    rc = RobotConfig.load()
    a = subgoal_from_unit("trot", [2.0, -1.0, 0.5, 0.5, 0.5, 0.5], SubgoalRanges(), rc)
    b = subgoal_from_unit("trot", [1.0, 0.0, 0.5, 0.5, 0.5, 0.5], SubgoalRanges(), rc)
    assert a == b
    with pytest.raises(ValueError, match="6 unit values"):
        subgoal_from_unit("trot", [0.5] * 5, SubgoalRanges(), rc)


def test_an_external_subgoal_replaces_the_sampler_but_not_the_random_stream():
    cfg = _cfg(obs_noise=False)
    fixed = Subgoal(gait=get_gait("walk"), frequency=1.2, body_height=0.27)
    a, b = WorkerEnv(cfg), WorkerEnv(cfg)
    try:
        a.external_subgoal = fixed
        a.reset(seed=9)
        b.reset(seed=9)
        assert a._subgoal == fixed
        for _ in range(120):                       # past a 2 s resample
            a.step(np.zeros(N_JOINTS))
            assert a._subgoal == fixed
        # same terrain and command in the next episode either way
        a.reset()
        b.reset()
        assert a.terrain.kind == b.terrain.kind
        np.testing.assert_array_equal(a.commands.command, b.commands.command)
    finally:
        a.close()
        b.close()


# ------------------------------------------------------ the frozen worker --
def _tiny_env_cfg() -> EnvConfig:
    return EnvConfig(episode_seconds=1.0, terrain_size=8.0,
                     terrain_kinds=("flat",), terrain_levels=1,
                     use_foot_scan=False,
                     observations=("command", "joint_pos", "joint_vel", "clock"))


@pytest.fixture(scope="module")
def worker_run(tmp_path_factory):
    """A tiny Stage A policy, trained and saved the way train.py does it."""
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    import sys
    from pathlib import Path

    from quadruped.rl.checkpoint import save_run
    from quadruped.rl.config import RunConfig, RuntimeConfig
    from quadruped.rl.factory import build_vec_env

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train import build_model

    out = tmp_path_factory.mktemp("worker")
    cfg = RunConfig(name="w", seed=0, total_steps=256, env=_tiny_env_cfg(),
                    runtime=RuntimeConfig(n_envs=1, out_dir=str(out)))
    cfg.ppo.n_steps, cfg.ppo.batch_size, cfg.ppo.n_epochs = 64, 32, 1
    cfg.ppo.net_arch = (32, 32)
    vec = build_vec_env(cfg, n_envs=1, training=True)
    try:
        model = build_model(cfg, vec, device="cpu")
        model.learn(total_timesteps=128, progress_bar=False)
        save_run(model, out, "last", num_timesteps=128)
    finally:
        vec.close()
    return out


def test_the_frozen_worker_normalises_exactly_like_vecnormalize(worker_run):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from quadruped.envs.manager_env import FrozenWorker

    w = FrozenWorker(worker_run)
    env = WorkerEnv(_tiny_env_cfg())
    try:
        assert w.normalized and w.obs_dim == env.observation_space.shape[0]
        obs, _ = env.reset(seed=0)
        venv = VecNormalize.load(str(worker_run / "last_vecnormalize.pkl"),
                                 DummyVecEnv([lambda: WorkerEnv(_tiny_env_cfg())]))
        venv.training = False
        np.testing.assert_array_equal(w.normalize(obs), venv.normalize_obs(obs))
        expected, _ = w.model.predict(venv.normalize_obs(obs), deterministic=True)
        np.testing.assert_array_equal(w(obs), expected)
        venv.close()
    finally:
        env.close()


def test_the_worker_must_match_the_env_observation(worker_run):
    with pytest.raises(ValueError, match="observations"):
        ManagerEnv(_cfg(), worker_run=worker_run)        # WORKER_FULL: 205 numbers


def test_training_the_manager_leaves_the_worker_untouched(worker_run):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    vec = DummyVecEnv([lambda: ManagerEnv(_tiny_env_cfg(), worker_run=worker_run)])
    try:
        frozen = vec.envs[0].worker
        before = frozen.parameter_hash()
        model = PPO("MlpPolicy", vec, n_steps=32, batch_size=16, n_epochs=2,
                    policy_kwargs=dict(net_arch=[16]), seed=0)
        manager_before = [p.detach().clone() for p in model.policy.parameters()]
        model.learn(total_timesteps=64, progress_bar=False)
        assert frozen.parameter_hash() == before
        assert any(not torch.equal(a, b) for a, b in
                   zip(manager_before, model.policy.parameters())), \
            "the manager itself should have trained"
    finally:
        vec.close()


def test_stage_b_configs_and_the_factory(worker_run, tmp_path):
    from quadruped.rl.config import RunConfig, load_config
    from quadruped.rl.factory import make_env

    with pytest.raises(ValueError, match="worker_run"):
        RunConfig(stage="B").validate()
    with pytest.raises(ValueError, match="stage"):
        RunConfig(stage="D").validate()
    assert RunConfig(stage="A").manager_kwargs() is None
    kw = RunConfig(stage="B", worker_run="runs/x", decimation=4).manager_kwargs()
    assert kw["worker_run"].endswith("runs/x") and kw["decimation"] == 4
    assert kw["worker_run"].startswith("/"), "relative runs resolve from the repo"

    with pytest.raises(ValueError, match="worker_run"):
        make_env(_tiny_env_cfg(), SubgoalRanges(), seed=0, stage="B")
    env = make_env(_tiny_env_cfg(), SubgoalRanges(), seed=0, stage="B",
                   manager={"worker_run": str(worker_run)})()
    try:
        assert isinstance(env, ManagerEnv)
        assert env.obs_builder.terms == MANAGER_DEFAULT
    finally:
        env.close()

    y = tmp_path / "b.yaml"
    y.write_text("stage: B\nworker_run: runs/stage_a_v2_seed0\ndecimation: 5\n")
    cfg = load_config(y)
    assert cfg.stage == "B" and cfg.manager_kwargs()["gait_switch_penalty"] == 0.1
    y.write_text("stage: B\n")
    with pytest.raises(ValueError, match="worker_run"):
        load_config(y)


def test_the_environments_are_registered():
    import gymnasium

    import quadruped.envs  # noqa: F401

    assert "A1Worker-v0" in gymnasium.registry
    assert "A1Manager-v0" in gymnasium.registry
    env = gymnasium.make("A1Manager-v0", cfg=_cfg(), worker=zero_worker)
    try:
        assert env.unwrapped.action_space.shape == (10,)
    finally:
        env.close()


# ------------------------------------------------- Stage B config and scripts --
def test_stage_b_counts_control_steps_and_sb3_counts_manager_steps():
    from quadruped.rl.config import RunConfig

    assert RunConfig(stage="B", worker_run="x").learner_steps(10_000_000) == 2_000_000
    assert RunConfig(stage="B", worker_run="x", decimation=4).learner_steps(400) == 100
    assert RunConfig(stage="A").learner_steps(10_000_000) == 10_000_000


def test_the_stage_b_config_is_the_design():
    from quadruped.rl.config import load_config

    b = load_config("configs/train/stage_b.yaml")
    a = load_config("configs/train/stage_a.yaml")
    assert b.stage == "B" and b.worker_run == "runs/stage_a_v2_seed0"
    assert b.total_steps == 10_000_000 and b.learner_steps(b.total_steps) == 2_000_000
    assert (b.decimation, b.gait_switch_penalty) == (5, 0.1)
    assert (b.ppo.gamma, b.ppo.n_steps) == (0.97, 128)
    assert b.ppo.net_arch == a.ppo.net_arch, "same network sizes as the worker"
    for term in WORKER_ONLY_TERMS:
        assert b.env.reward_weights[term] == 0.0
    # The worker must see exactly what it was trained on.
    assert b.env.observations == a.env.observations
    assert b.env.use_foot_scan == a.env.use_foot_scan
    assert b.subgoal == a.subgoal, "the manager maps onto the worker's own ranges"


def test_the_stage_b_task_config_keeps_only_the_design_reward_terms():
    # PROJECT_GUIDE section 9, Phase 2: "tracking, energy, orientation,
    # collision, termination and alive stay on". Everything else is the
    # worker's motion shaping, which made the stage_b manager stall on stairs.
    from quadruped.envs.rewards import REWARD_TERMS
    from quadruped.rl.config import load_config

    t = load_config("configs/train/stage_b_task.yaml")
    b = load_config("configs/train/stage_b.yaml")
    kept = {"lin_vel_tracking", "ang_vel_tracking", "energy", "orientation",
            "collision", "termination", "alive"}
    w = t.env.reward_weights
    assert set(w) == set(REWARD_TERMS), "every term has an explicit weight"
    assert {k for k, v in w.items() if v > 0} == kept
    for term in kept:
        assert w[term] == b.env.reward_weights[term], "kept terms at stage_b's weights"
    # Otherwise it is stage_b: same worker, decimation, PPO, ranges, steps.
    assert (t.stage, t.worker_run, t.worker_tag) == (b.stage, b.worker_run, b.worker_tag)
    assert (t.decimation, t.gait_switch_penalty, t.total_steps) == (
        b.decimation, b.gait_switch_penalty, b.total_steps)
    assert t.ppo == b.ppo and t.subgoal == b.subgoal
    assert t.env.observations == b.env.observations
    assert t.name == "stage_b_task"


def test_train_refuses_a_stage_b_run_whose_worker_is_missing(tmp_path, monkeypatch, capsys):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train

    monkeypatch.setattr(sys, "argv", [
        "train.py", "--config", "configs/train/stage_b.yaml",
        "--set", f"worker_run={tmp_path / 'no_such_worker'}",
        "--out", str(tmp_path / "out"), "--name", "b"])
    assert train.main() == 2
    assert "no Stage A checkpoint" in capsys.readouterr().err
    assert not (tmp_path / "out").exists(), "nothing written before the refusal"


def _evaluate_module():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate
    return evaluate


def test_the_shared_episode_runner_matches_the_old_evaluation_loop():
    """evaluate.py's loop before T10, verbatim, against run_episode (baseline)."""
    ev = _evaluate_module()
    cfg = EnvConfig.evaluation(episode_seconds=3.0, terrain_kinds=("steps",),
                               terrain_levels=6, terrain_size=12.0)
    opts = dict(seed=1003, vx=0.5, level=4, seconds=3.0)

    old = WorkerEnv(cfg, subgoal_ranges=SubgoalRanges.fixed("trot"))
    try:
        obs, _ = old.reset(seed=opts["seed"], options={
            "command": np.array([0.5, 0.0, 0.0]), "rebuild_terrain": True,
            "terrain_level": opts["level"]})
        info = {}
        for _ in range(int(opts["seconds"] * old.control_freq)):
            obs, _, term, trunc, info = old.step(np.zeros(N_JOINTS, dtype=np.float32))
            if term or trunc:
                break
        old.metrics.fell = info.get("termination_reason") in ("low", "tilt", "contact")
        expected = old.metrics.summary()
    finally:
        old.close()

    new = WorkerEnv(cfg, subgoal_ranges=SubgoalRanges.fixed("trot"))
    try:
        summary, reason, sub = ev.run_episode(
            new, lambda o: np.zeros(N_JOINTS, dtype=np.float32), **opts)
    finally:
        new.close()
    assert summary == expected
    assert sub["gait_trot"] == 1.0 and sub["body_height_delta_m"] == 0.0


def test_the_episode_runner_covers_a_whole_manager_episode():
    ev = _evaluate_module()
    e = ManagerEnv(EnvConfig.evaluation(episode_seconds=2.0, terrain_size=8.0,
                                        terrain_kinds=("flat",), terrain_levels=1),
                   worker=zero_worker)
    try:
        rng = np.random.default_rng(0)
        summary, reason, sub = ev.run_episode(
            e, lambda o: rng.uniform(-1, 1, N_MANAGER_ACTIONS),
            seed=5, vx=0.4, level=0, seconds=2.0)
    finally:
        e.close()
    assert reason in ("timeout", "low", "tilt", "contact")
    if reason == "timeout":
        assert summary["duration_s"] == pytest.approx(2.0)
    assert sum(sub[f"gait_{g}"] for g in GAIT_NAMES) == pytest.approx(1.0)
    assert sub["gait_switches"] >= 0
    assert -0.05 - 1e-9 <= sub["body_height_delta_m"] <= 0.03 + 1e-9


def test_evaluation_env_overrides_reach_every_method_and_typos_are_refused():
    ev = _evaluate_module()
    import eval_sweep

    over = eval_sweep.parse_env_overrides(
        ["raibert_base_frame=false", "continuous_stance=false", "gait_blend_cycles=2"])
    assert over == {"raibert_base_frame": False, "continuous_stance": False,
                    "gait_blend_cycles": 2}
    with pytest.raises(SystemExit):
        eval_sweep.parse_env_overrides(["raibert_frame=false"])
    env, _ = ev.build_method("baseline", run_dir=None, manager_dir=None, tag="last",
                             gait="trot", terrain="flat", seconds=1.0,
                             env_overrides=over)
    try:
        assert env.cfg.raibert_base_frame is False and env.cfg.continuous_stance is False
        assert env.cfg.randomize is False, "still the evaluation config"
    finally:
        env.close()


def test_an_unsplit_env_override_is_refused_not_read_as_true():
    """zsh passes an unquoted $VAR as one word: "a=false b=false" must fail."""
    _evaluate_module()
    import eval_sweep

    with pytest.raises(SystemExit, match="true/false"):
        eval_sweep.parse_env_overrides(
            ["raibert_base_frame=false continuous_stance=false"])
    with pytest.raises(SystemExit, match="number"):
        eval_sweep.parse_env_overrides(["gait_blend_cycles=fast"])
    assert eval_sweep.parse_env_overrides(["terrain_kinds=[flat, steps]"]) == \
        {"terrain_kinds": ("flat", "steps")}


def test_the_gait_usage_figure_averages_the_chosen_method_per_cell(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    import argparse
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_runs

    rows = []
    for method, walk in (("manager", 1.0), ("manager", 0.5), ("scripted", 0.0)):
        rows.append(dict(method=method, terrain="stairs", level=2, fell=0,
                         gait_walk=walk, gait_trot=1 - walk, gait_pace=0.0,
                         gait_gallop=0.0, body_height_delta_m=-0.02,
                         swing_height_m=0.1, frequency_hz=1.5, gait_switches=1))
    csv = tmp_path / "levels.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    out = tmp_path / "fig.png"
    assert compare_runs.cmd_gaits(argparse.Namespace(
        csvs=[str(csv)], method="manager", title=None, out=out)) == 0
    assert out.is_file()
    table = pd.read_csv(out.with_suffix(".csv"))
    assert len(table) == 1 and table.loc[0, "episodes"] == 2
    assert table.loc[0, "gait_walk"] == pytest.approx(0.75)   # scripted excluded
