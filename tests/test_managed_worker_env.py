"""Tests for Stage C: the worker under a frozen manager (AI_TASKS T11).

Most tests drive ``ManagedWorkerEnv`` with a stand-in manager (a plain
function of the manager observation), so they need no torch. The tests about
the frozen manager and about ``train.py`` train a tiny Stage B manager once
over a tiny Stage A worker and save both the way real runs are saved.
"""

from __future__ import annotations

import dataclasses
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

from quadruped.envs.base_env import EnvConfig
from quadruped.envs.managed_worker_env import ManagedWorkerEnv
from quadruped.envs.manager_env import (
    N_MANAGER_ACTIONS,
    ManagerEnv,
    action_to_subgoal,
    start_subgoal,
)
from quadruped.envs.observations import MANAGER_DEFAULT, PRESET_DIMS
from quadruped.envs.worker_env import SubgoalRanges, WorkerEnv
from quadruped.gait.gait_library import GAIT_NAMES
from quadruped.robot.a1_config import N_JOINTS
from tests.test_manager_env import _tiny_env_cfg, worker_run, zero_worker  # noqa: F401

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _cfg(**over) -> EnvConfig:
    base = dict(episode_seconds=2.0, terrain_size=8.0)
    base.update(over)
    return EnvConfig(**base)


class CountingManager:
    """A stand-in manager: a fixed function of its observation, counting calls.

    The gait follows the sign of two observation entries and the continuous
    dims follow others, so the subgoal changes as the robot moves.
    """

    obs_dim = PRESET_DIMS["MANAGER_DEFAULT"]
    act_dim = N_MANAGER_ACTIONS

    def __init__(self) -> None:
        self.calls = 0
        self.seen: list[np.ndarray] = []

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        self.calls += 1
        self.seen.append(np.array(obs))
        a = np.tanh(obs[:N_MANAGER_ACTIONS] * 3.0)
        return a.astype(np.float64)


def _actions(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.uniform(-0.3, 0.3, N_JOINTS).astype(np.float32) for _ in range(n)]


# ------------------------------------------------------------ the env itself --
def test_spaces_are_the_workers_and_the_scan_is_on():
    e = ManagedWorkerEnv(_cfg(), manager=CountingManager())
    w = WorkerEnv(_cfg())
    try:
        assert e.observation_space == w.observation_space
        assert e.action_space == w.action_space
        assert e.cfg.use_base_scan
        assert e.manager_obs.terms == MANAGER_DEFAULT
        assert e.cfg.reward_weights == w.cfg.reward_weights, \
            "the worker keeps its whole Stage A reward"
    finally:
        e.close()
        w.close()


def test_the_manager_decides_at_reset_and_after_every_fifth_step():
    m = CountingManager()
    e = ManagedWorkerEnv(_cfg(episode_seconds=4.0), manager=m, decimation=5)
    try:
        e.reset(seed=0)
        assert m.calls == 1, "the first subgoal comes from the reset state"
        assert m.seen[0].shape == (PRESET_DIMS["MANAGER_DEFAULT"],)
        for i, a in enumerate(_actions(12), start=1):
            _, _, term, trunc, _ = e.step(a)
            assert not (term or trunc)
            assert m.calls == 1 + i // 5
    finally:
        e.close()


def test_the_subgoal_is_the_managers_mapped_action():
    m = CountingManager()
    e = ManagedWorkerEnv(_cfg(obs_noise=False), manager=m)
    try:
        e.reset(seed=3)
        # Without sensor noise the manager sees the same observation again, so
        # mapping its action by hand must give the subgoal chosen at reset.
        expected = action_to_subgoal(m(e.manager_observation()), e.allowed_gaits(),
                                     e._subgoal_ranges, e.rcfg)
        np.testing.assert_array_equal(m.seen[0], m.seen[1])
        got = e.external_subgoal
        assert got.gait.name == expected.gait.name
        assert got.body_height == expected.body_height
        assert got.resolved_frequency() == expected.resolved_frequency()
        assert tuple(got.stride_scale) == tuple(expected.stride_scale)
        e.step(_actions(1)[0])
        assert e._subgoal is e.external_subgoal, "the worker runs the chosen subgoal"
    finally:
        e.close()


def test_stage_c_is_a_worker_env_under_the_managers_subgoals():
    """Same seed, same actions, same subgoal sequence -> bit-identical to WorkerEnv."""
    cfg = _cfg(episode_seconds=3.0)
    m = CountingManager()
    e = ManagedWorkerEnv(cfg, manager=m)
    w = WorkerEnv(dataclasses.replace(cfg, use_base_scan=True))
    acts = _actions(60, seed=1)
    try:
        obs_e, _ = e.reset(seed=11)
        subgoals, rec = [], []
        for a in acts:
            subgoals.append(e.external_subgoal)
            o, r, term, trunc, _ = e.step(a)
            rec.append((o, r, term, trunc))
            if term or trunc:
                break
        assert len({s.gait.name for s in subgoals} | {round(s.body_height, 4)
                                                       for s in subgoals}) > 2, \
            "the stand-in manager should actually change the subgoal"

        w.external_subgoal = start_subgoal(e.allowed_gaits(), w.rcfg)
        obs_w, _ = w.reset(seed=11)
        np.testing.assert_array_equal(obs_e, obs_w)
        for s, a, (o, r, term, trunc) in zip(subgoals, acts, rec):
            w.external_subgoal = s
            o2, r2, term2, trunc2, _ = w.step(a)
            np.testing.assert_array_equal(o, o2)
            assert r == r2 and term == term2 and trunc == trunc2
    finally:
        e.close()
        w.close()


def test_no_decision_after_the_episode_ends():
    m = CountingManager()
    e = ManagedWorkerEnv(_cfg(episode_seconds=0.5), manager=m, decimation=5)
    try:
        e.reset(seed=0)
        n = 0
        while True:
            n += 1
            _, _, term, trunc, info = e.step(np.zeros(N_JOINTS, dtype=np.float32))
            if term or trunc:
                break
        assert m.calls == 1 + (n - 1) // 5
        assert info["manager_decisions"] == m.calls
        assert info["gait_switches"] >= 0 and info["gait"] in GAIT_NAMES
    finally:
        e.close()


def test_the_managers_noise_does_not_touch_the_workers_random_stream():
    """With obs noise on, the env's own stream (terrain, commands) is WorkerEnv's."""
    cfg = _cfg(obs_noise=True)
    e = ManagedWorkerEnv(cfg, manager=CountingManager())
    w = WorkerEnv(dataclasses.replace(cfg, use_base_scan=True))
    try:
        for seed in (0, 1):
            e.reset(seed=seed)
            w.external_subgoal = start_subgoal(e.allowed_gaits(), w.rcfg)
            w.reset(seed=seed)
            np.testing.assert_array_equal(e.commands.command, w.commands.command)
            assert e.np_random.integers(1 << 30) == w.np_random.integers(1 << 30)
    finally:
        e.close()
        w.close()


def test_a_seeded_episode_is_reproducible():
    def run():
        e = ManagedWorkerEnv(_cfg(obs_noise=True), manager=CountingManager())
        try:
            e.reset(seed=4)
            return [e.step(a)[1] for a in _actions(20, seed=2)]
        finally:
            e.close()
    assert run() == run()


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError, match="exactly one"):
        ManagedWorkerEnv(_cfg())
    with pytest.raises(ValueError, match="decimation"):
        ManagedWorkerEnv(_cfg(), manager=CountingManager(), decimation=0)

    class Wrong(CountingManager):
        obs_dim = 205
    with pytest.raises(ValueError, match="observations"):
        ManagedWorkerEnv(_cfg(), manager=Wrong())

    class NotAManager(CountingManager):
        act_dim = N_JOINTS
    with pytest.raises(ValueError, match="Stage B"):
        ManagedWorkerEnv(_cfg(), manager=NotAManager())


def test_the_env_passes_the_gymnasium_api_check():
    from gymnasium.utils.env_checker import check_env

    # The evaluation config on one flat terrain, as tests/test_env.py explains:
    # a reward ramp or a heightfield rebuild between check_env's two resets
    # makes the second episode differ in the ninth digit, for WorkerEnv too.
    e = ManagedWorkerEnv(EnvConfig.evaluation(episode_seconds=1.0, terrain_size=8.0,
                                              terrain_kinds=("flat",), terrain_levels=1),
                         manager=CountingManager())
    try:
        e.reset(seed=7)
        e.step(np.zeros(N_JOINTS, dtype=np.float32))
        check_env(e, skip_render_check=True)
    finally:
        e.close()


def test_the_environment_is_registered():
    import gymnasium

    import quadruped.envs  # noqa: F401

    env = gymnasium.make("A1ManagedWorker-v0", cfg=_cfg(), manager=CountingManager())
    try:
        assert env.unwrapped.action_space.shape == (N_JOINTS,)
    finally:
        env.close()


# --------------------------------------------- frozen manager, config, train --
@pytest.fixture(scope="module")
def manager_run(worker_run, tmp_path_factory):  # noqa: F811
    """A tiny Stage B manager over the tiny worker, saved like a real run."""
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from quadruped.rl.checkpoint import save_run
    from quadruped.rl.config import RunConfig, RuntimeConfig

    out = tmp_path_factory.mktemp("manager")
    vec = VecNormalize(DummyVecEnv([lambda: ManagerEnv(_tiny_env_cfg(),
                                                       worker_run=worker_run)]))
    try:
        model = PPO("MlpPolicy", vec, n_steps=32, batch_size=16, n_epochs=1,
                    policy_kwargs=dict(net_arch=[16]), seed=0)
        model.learn(total_timesteps=32, progress_bar=False)
        save_run(model, out, "last", num_timesteps=32)
    finally:
        vec.close()
    RunConfig(name="m", stage="B", worker_run=str(worker_run), env=_tiny_env_cfg(),
              runtime=RuntimeConfig(n_envs=1, out_dir=str(out))).save(
                  out / "config.resolved.yaml")
    return out


def _tree_digest(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        h.update(str(p.relative_to(d)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def test_a_frozen_stage_b_manager_drives_the_worker(manager_run):
    e = ManagedWorkerEnv(_tiny_env_cfg(), manager_run=manager_run)
    try:
        assert e.manager.act_dim == N_MANAGER_ACTIONS
        before = e.manager.parameter_hash()
        e.reset(seed=0)
        for a in _actions(10):
            e.step(a)
        assert e.manager.parameter_hash() == before
    finally:
        e.close()


def test_a_worker_run_is_refused_as_a_manager(worker_run):  # noqa: F811
    with pytest.raises(ValueError, match="observations"):
        ManagedWorkerEnv(_tiny_env_cfg(), manager_run=worker_run)


def test_stage_c_config_validation_and_factory(manager_run, tmp_path):
    from quadruped.rl.config import RunConfig, load_config
    from quadruped.rl.factory import make_env

    with pytest.raises(ValueError, match="manager_run"):
        RunConfig(stage="C", init_run="x").validate()
    with pytest.raises(ValueError, match="init_run"):
        RunConfig(stage="C", manager_run="x").validate()
    kw = RunConfig(stage="C", manager_run="runs/m", init_run="runs/w",
                   decimation=4).validate().manager_kwargs()
    assert kw["manager_run"].startswith("/") and kw["manager_run"].endswith("runs/m")
    assert kw["decimation"] == 4 and "worker_run" not in kw
    assert RunConfig(stage="C", manager_run="m", init_run="w").learner_steps(500) == 500

    with pytest.raises(ValueError, match="manager_run"):
        make_env(_tiny_env_cfg(), SubgoalRanges(), seed=0, stage="C")
    env = make_env(_tiny_env_cfg(), SubgoalRanges(), seed=0, stage="C",
                   manager={"manager_run": str(manager_run)})()
    try:
        assert isinstance(env, ManagedWorkerEnv)
    finally:
        env.close()

    c = load_config("configs/train/stage_c.yaml")
    a = load_config("configs/train/stage_a.yaml")
    b = load_config("configs/train/stage_b_task.yaml")
    assert c.stage == "C" and c.total_steps == 5_000_000
    assert (c.manager_run, c.init_run) == ("runs/stage_b_task_seed0", "runs/stage_a_v2_seed0")
    assert c.decimation == b.decimation
    assert c.ppo.learning_rate == c.ppo.lr_min == c.ppo.lr_max == 3.0e-5
    assert not c.env.difficulty_curriculum and not c.env.reward_curriculum
    assert c.env.terrain_curriculum
    # The worker's own reward and observation, and the manager's ranges.
    assert c.env.reward_weights == a.env.reward_weights
    assert c.env.observations == a.env.observations
    assert c.subgoal == b.subgoal == a.subgoal
    for k in ("n_steps", "batch_size", "n_epochs", "gamma", "net_arch"):
        assert getattr(c.ppo, k) == getattr(a.ppo, k), k


def test_the_adaptive_rate_is_clamped_before_the_first_update():
    from stable_baselines3 import PPO

    from quadruped.rl.callbacks import AdaptiveLearningRate

    model = PPO("MlpPolicy", "Pendulum-v1", n_steps=64, batch_size=32,
                learning_rate=3e-4, seed=0)
    cb = AdaptiveLearningRate(bounds=(3e-5, 3e-5))
    cb.init_callback(model)
    cb.on_training_start({}, {})
    assert model.lr_schedule(1.0) == pytest.approx(3e-5)
    # Inside the bounds nothing changes (every Stage A/B config).
    model = PPO("MlpPolicy", "Pendulum-v1", n_steps=64, learning_rate=3e-4, seed=0)
    cb = AdaptiveLearningRate(bounds=(5e-5, 1e-2))
    cb.init_callback(model)
    cb.on_training_start({}, {})
    assert model.lr_schedule(1.0) == pytest.approx(3e-4)


def _stage_c_yaml(tmp_path: Path, worker_run: Path, manager_run: Path) -> Path:  # noqa: F811
    y = tmp_path / "c.yaml"
    y.write_text(
        "stage: C\n"
        f"manager_run: {manager_run}\n"
        f"init_run: {worker_run}\n"
        "total_steps: 128\n"
        "env:\n"
        "  episode_seconds: 1.0\n  terrain_size: 8.0\n  terrain_kinds: [flat]\n"
        "  terrain_levels: 1\n  use_foot_scan: false\n"
        "  observations: [command, joint_pos, joint_vel, clock]\n"
        "  difficulty_curriculum: false\n  reward_curriculum: false\n"
        "ppo:\n  n_steps: 64\n  batch_size: 32\n  n_epochs: 1\n  net_arch: [32, 32]\n"
        "  learning_rate: 3.0e-5\n  lr_min: 3.0e-5\n  lr_max: 3.0e-5\n"
        "runtime:\n  n_envs: 1\n  save_every_steps: 64\n")
    return y


def test_init_from_run_loads_the_worker_and_retargets_it(worker_run, manager_run, tmp_path):  # noqa: F811
    import torch

    from quadruped.rl.checkpoint import load_policy
    from quadruped.rl.config import load_config
    from quadruped.rl.factory import build_vec_env

    sys.path.insert(0, str(SCRIPTS))
    import train

    cfg = load_config(_stage_c_yaml(tmp_path, worker_run, manager_run))
    cfg.runtime.out_dir = str(tmp_path / "out")
    vec = build_vec_env(cfg, n_envs=1, training=True)
    try:
        model = train.init_from_run(cfg, vec)
        ref, _ = load_policy(worker_run, "last")
        for (k, p), (_, q) in zip(model.policy.state_dict().items(),
                                  ref.policy.state_dict().items()):
            assert torch.equal(p, q), k
        assert Path(model.tensorboard_log) == cfg.run_dir / "tb"
        assert model.lr_schedule(1.0) == pytest.approx(3e-5)
        norm = model.get_vec_normalize_env()
        import pickle
        with open(worker_run / "last_vecnormalize.pkl", "rb") as fh:
            saved = pickle.load(fh)
        np.testing.assert_array_equal(norm.obs_rms.mean, saved.obs_rms.mean)
    finally:
        vec.close()


def test_train_fine_tunes_stage_c_and_never_writes_into_the_init_run(
        worker_run, manager_run, tmp_path, monkeypatch, capsys):  # noqa: F811
    sys.path.insert(0, str(SCRIPTS))
    import train

    before_w, before_m = _tree_digest(worker_run), _tree_digest(manager_run)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--config", str(_stage_c_yaml(tmp_path, worker_run, manager_run)),
        "--out", str(out), "--name", "c"])
    assert train.main() == 0
    text = capsys.readouterr().out
    assert "fine-tuned from" in text and "frozen; decides every 5 steps" in text
    run = out / "c_seed0"
    assert (run / "last_model.zip").is_file() and (run / "tb").is_dir()
    assert _tree_digest(worker_run) == before_w, "the Stage A run must not change"
    assert _tree_digest(manager_run) == before_m, "the Stage B run must not change"


def test_train_refuses_stage_c_without_its_runs(worker_run, tmp_path, monkeypatch, capsys):  # noqa: F811
    sys.path.insert(0, str(SCRIPTS))
    import train

    monkeypatch.setattr(sys, "argv", [
        "train.py", "--config", "configs/train/stage_c.yaml",
        "--set", f"manager_run={tmp_path / 'no_manager'}",
        "--set", f"init_run={worker_run}",
        "--out", str(tmp_path / "out"), "--name", "c"])
    assert train.main() == 2
    assert "no Stage B manager checkpoint" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_the_evaluation_can_pair_a_manager_with_another_worker(manager_run, worker_run):  # noqa: F811
    sys.path.insert(0, str(SCRIPTS))
    import evaluate

    over = dict(observations=("command", "joint_pos", "joint_vel", "clock"),
                use_foot_scan=False)
    env, act = evaluate.build_method(
        "manager", run_dir=None, manager_dir=manager_run, tag="last", gait="auto",
        terrain="flat", seconds=1.0, env_overrides=over, worker_dir=worker_run)
    try:
        assert Path(env.worker.run_dir) == Path(worker_run)
    finally:
        env.close()


# ------------------------------------------------- videos (scripts/record.py) --
class _FrameList:
    """Stands in for record.VideoWriter: keeps the frames, needs no ffmpeg."""
    made: list = []

    def __init__(self, path, width, height, fps):
        self.frames, self.fps = [], fps
        _FrameList.made.append(self)

    def append(self, frame):
        self.frames.append(frame)

    def close(self):
        pass


def test_a_video_films_the_manager_at_every_other_control_step(
        manager_run, worker_run, tmp_path, monkeypatch):  # noqa: F811
    sys.path.insert(0, str(SCRIPTS))
    import record

    _FrameList.made = []
    monkeypatch.setattr(record, "VideoWriter", _FrameList)
    over = dict(observations=("command", "joint_pos", "joint_vel", "clock"),
                use_foot_scan=False)
    row = record.record_clip(
        "manager", tmp_path / "m.mp4", manager_dir=manager_run, worker_dir=worker_run,
        terrain="flat", seconds=0.3, seed=1000, width=64, height=48,
        env_overrides=over)
    (writer,) = _FrameList.made
    steps = int(round(row["duration_s"] * 50))
    # One frame at reset, one per 2 control steps *inside* each 5-step manager
    # step, then one second held at the end.
    assert len(writer.frames) == 1 + steps // 2 + writer.fps
    assert writer.frames[0].shape == (48, 64, 3)
    assert row["gait"] == "auto" and row["method"] == "manager"
    assert row["termination_reason"] in ("timeout", "low", "tilt", "contact",
                                         "out_of_bounds")


def test_a_video_of_the_prior_is_the_evaluation_episode(tmp_path, monkeypatch):
    sys.path.insert(0, str(SCRIPTS))
    import evaluate
    import record

    _FrameList.made = []
    monkeypatch.setattr(record, "VideoWriter", _FrameList)
    row = record.record_clip("baseline", tmp_path / "b.mp4", gait="trot",
                             terrain="flat", seconds=0.5, seed=1000,
                             width=64, height=48)
    env, act = evaluate.build_method("baseline", run_dir=None, manager_dir=None,
                                     tag="last", gait="trot", terrain="flat",
                                     seconds=0.5)
    try:
        summary, reason, _ = evaluate.run_episode(env, act, seed=1000, vx=0.5,
                                                  level=0, seconds=0.5)
    finally:
        env.close()
    assert row["termination_reason"] == reason
    assert row["net_displacement_m"] == pytest.approx(summary["net_displacement_m"],
                                                      abs=1e-6)
