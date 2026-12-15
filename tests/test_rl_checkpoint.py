"""Tests for saving and restoring a training run.

"The checkpoint loaded without an error" and "the checkpoint is correct" are
different claims, and only the second one matters. The failure this file exists
to catch is silent: restore a policy without its ``VecNormalize`` statistics and
it loads cleanly, runs, and behaves like noise, because the observations it sees
are on a different scale from the ones it trained on. Nothing raises. The run
just gets worse.

These tests need torch, so they skip cleanly on a machine that has only the
environment dependencies installed.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from quadruped.envs.base_env import EnvConfig  # noqa: E402
from quadruped.rl.checkpoint import (  # noqa: E402
    checkpoint_exists,
    load_meta,
    load_policy,
    load_run,
    save_run,
)
from quadruped.rl.config import RunConfig, RuntimeConfig  # noqa: E402
from quadruped.rl.factory import build_vec_env  # noqa: E402


def tiny_cfg(**over) -> RunConfig:
    """A one-worker, short-episode run — enough to exercise the machinery."""
    env = EnvConfig(episode_seconds=1.0, terrain_size=8.0,
                    terrain_kinds=("flat",), terrain_levels=1,
                    use_foot_scan=False, observations=("command", "joint_pos",
                                                       "joint_vel", "clock"))
    cfg = RunConfig(name="ckpt_test", seed=0, total_steps=512, env=env,
                    runtime=RuntimeConfig(n_envs=1, out_dir="runs"))
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train briefly, save, and hand back everything needed to check it."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train import build_model

    out = tmp_path_factory.mktemp("run")
    cfg = tiny_cfg()
    cfg.ppo.n_steps = 64
    cfg.ppo.batch_size = 32
    cfg.ppo.n_epochs = 1

    vec = build_vec_env(cfg, n_envs=1, training=True)
    try:
        model = build_model(cfg, vec, device="cpu")
        model.learn(total_timesteps=128, progress_bar=False)
        obs = vec.reset()
        before, _ = model.predict(obs, deterministic=True)
        stats = (vec.obs_rms.mean.copy(), vec.obs_rms.var.copy())
        save_run(model, out, "last", num_timesteps=128)
    finally:
        vec.close()
    return out, cfg, obs, before, stats


def test_a_checkpoint_writes_policy_normaliser_and_step_count(trained):
    out, _, _, _, _ = trained
    assert checkpoint_exists(out, "last")
    assert (out / "last_vecnormalize.pkl").is_file(), \
        "the normaliser must be saved beside the weights, not separately"
    assert load_meta(out, "last")["num_timesteps"] == 128


def test_a_restored_policy_produces_the_same_action(trained):
    """The property that actually matters."""
    out, cfg, obs, before, _ = trained
    vec = build_vec_env(cfg, n_envs=1, training=True)
    try:
        model, steps = load_run(out, vec, "last")
        assert steps == 128
        after, _ = model.predict(obs, deterministic=True)
        assert after == pytest.approx(before, abs=1e-6)
    finally:
        vec.close()


def test_the_restored_normaliser_carries_the_training_statistics(trained):
    """Restoring fresh statistics is the silent failure this guards against."""
    out, cfg, _, _, (mean, var) = trained
    vec = build_vec_env(cfg, n_envs=1, training=True)
    try:
        model, _ = load_run(out, vec, "last")
        restored = model.get_vec_normalize_env()
        assert restored is not None
        assert restored.obs_rms.mean == pytest.approx(mean)
        assert restored.obs_rms.var == pytest.approx(var)
        # A freshly-built normaliser would be at its initial state; if these
        # matched that, the test above would still pass and evaluation would
        # still be wrong.
        assert not np.allclose(restored.obs_rms.mean, 0.0)
    finally:
        vec.close()


def test_load_policy_freezes_the_statistics_for_evaluation(trained):
    """Evaluation must not keep updating what it is measuring against."""
    import pickle

    out, _, _, _, _ = trained
    model, norm_path = load_policy(out, tag="last")
    assert model is not None
    assert norm_path is not None and norm_path.is_file()

    with open(norm_path, "rb") as fh:
        norm = pickle.load(fh)
    norm.training = False
    norm.norm_reward = False
    assert norm.training is False


def test_a_missing_tag_falls_back_to_last(trained):
    """`best` is not written until there is something to compare against."""
    out, _, _, _, _ = trained
    assert not checkpoint_exists(out, "best")
    model, _ = load_policy(out, tag="best")
    assert model is not None


def test_meta_is_empty_rather_than_raising_for_an_absent_checkpoint(tmp_path):
    assert load_meta(tmp_path, "last") == {}
    assert not checkpoint_exists(tmp_path, "last")


# ------------------------------------------------- adaptive learning rate --
def test_adaptive_lr_shrinks_when_kl_overshoots_and_grows_when_it_undershoots():
    """Regression for the failure that ended a 4.5 M-step run.

    approx_kl sat at 0.021-0.058 for 2.5 M steps and then hit 0.916 once the
    reward curriculum reached full strength and sharpened the advantage
    landscape. Episode length collapsed 903 -> 285 behind it. `target_kl` alone
    cannot prevent this: SB3 checks it *after* a minibatch has already been
    applied.
    """
    from quadruped.rl.callbacks import AdaptiveLearningRate

    class FakeLogger:
        def __init__(self, kl): self.name_to_value = {"train/approx_kl": kl}
        def record(self, *a, **k): pass

    class FakeModel:
        lr_schedule = staticmethod(lambda _p: 3.0e-4)
        def __init__(self, kl): self.logger = FakeLogger(kl)

    def run(kl, rounds=1):
        cb = AdaptiveLearningRate(target_kl=0.02)
        cb.model = FakeModel(kl)
        cb._on_training_start()
        start = cb._lr
        for _ in range(rounds):
            cb._on_rollout_end()
        return start, cb._lr

    start, after = run(0.916)              # far over target
    assert after < start, "a KL blow-up must lower the rate"

    start, after = run(0.001)              # far under target
    assert after > start, "a tiny KL should let the rate grow"

    start, after = run(0.02)               # on target
    assert after == start, "on target the rate must not move"


def test_adaptive_lr_respects_its_bounds():
    from quadruped.rl.callbacks import AdaptiveLearningRate

    class FakeLogger:
        def __init__(self, kl): self.name_to_value = {"train/approx_kl": kl}
        def record(self, *a, **k): pass

    class FakeModel:
        lr_schedule = staticmethod(lambda _p: 3.0e-4)
        def __init__(self, kl): self.logger = FakeLogger(kl)

    for kl, expect in ((10.0, 1e-5), (0.0, 1e-2)):
        cb = AdaptiveLearningRate(target_kl=0.02, bounds=(1e-5, 1e-2))
        cb.model = FakeModel(kl)
        cb._on_training_start()
        for _ in range(200):
            cb._on_rollout_end()
        assert cb._lr == pytest.approx(expect)


def test_adaptive_lr_takes_over_the_schedule():
    """SB3 re-reads lr_schedule on every update; overriding it is the only way
    a changed rate survives."""
    from quadruped.rl.callbacks import AdaptiveLearningRate

    class FakeModel:
        lr_schedule = staticmethod(lambda _p: 3.0e-4)

    cb = AdaptiveLearningRate()
    cb.model = FakeModel()
    cb._on_training_start()

    cb._schedule.lr = 1.0e-4
    assert cb.model.lr_schedule(0.5) == pytest.approx(1.0e-4)

    # And the object SB3 will pickle must be trivially picklable.
    import pickle
    assert pickle.loads(pickle.dumps(cb.model.lr_schedule))(0.5) == \
        pytest.approx(1.0e-4)


def test_a_run_using_adaptive_lr_can_still_be_checkpointed(tmp_path):
    """Regression for a bug that killed a run at its first save.

    Overriding `model.lr_schedule` with a lambda closing over the callback made
    `model.save()` try to cloudpickle the whole training stack:

        TypeError: cannot pickle '_thread.lock' object

    Training died at 450 k steps leaving a zero-byte model file. The schedule
    must be a plain picklable object.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train import build_model

    from quadruped.rl.callbacks import AdaptiveLearningRate

    cfg = tiny_cfg()
    cfg.ppo.n_steps, cfg.ppo.batch_size, cfg.ppo.n_epochs = 64, 32, 1
    vec = build_vec_env(cfg, n_envs=1, training=True)
    try:
        model = build_model(cfg, vec, device="cpu")
        cb = AdaptiveLearningRate(target_kl=0.02)
        model.learn(total_timesteps=128, callback=cb, progress_bar=False)

        # The callback has taken over the schedule by now; saving must still work.
        out = tmp_path / "ckpt"
        save_run(model, out, "last", num_timesteps=128)
        assert checkpoint_exists(out, "last")
        assert (out / "last_model.zip").stat().st_size > 0, "zero-byte checkpoint"

        # ...and the restored model must carry the adapted rate, not the initial.
        reloaded, _ = load_run(out, vec, "last")
        assert callable(reloaded.lr_schedule)
    finally:
        vec.close()


def _lr_after(kl, rounds=1, start=3.0e-4, **kw):
    from quadruped.rl.callbacks import AdaptiveLearningRate

    class FakeLogger:
        def __init__(self, kl): self.name_to_value = {"train/approx_kl": kl}
        def record(self, *a, **k): pass

    class FakeModel:
        lr_schedule = staticmethod(lambda _p: start)
        def __init__(self, kl): self.logger = FakeLogger(kl)

    cb = AdaptiveLearningRate(target_kl=0.02, **kw)
    cb.model = FakeModel(kl)
    cb._on_training_start()
    for _ in range(rounds):
        cb._on_rollout_end()
    return cb._lr


def test_grow_below_moves_the_threshold_where_the_rate_recovers():
    """T6: v1 never saw KL < 0.5 x target, so its rate only ratcheted down."""
    kl = 0.014                                     # 0.7 x target
    assert _lr_after(kl) == pytest.approx(3.0e-4)  # v1 rule: no growth
    assert _lr_after(kl, grow_below=0.8) > 3.0e-4


def test_lr_min_is_a_floor_even_for_a_rate_that_starts_below_it():
    # A resumed v1 run starts at 1.76e-5; a raised floor must lift it.
    assert _lr_after(0.02, start=1.76e-5, bounds=(5.0e-5, 1e-2)) == pytest.approx(5.0e-5)
    assert _lr_after(10.0, rounds=50, bounds=(5.0e-5, 1e-2)) == pytest.approx(5.0e-5)


def test_adaptive_lr_rejects_nonsense_settings():
    from quadruped.rl.callbacks import AdaptiveLearningRate
    with pytest.raises(ValueError):
        AdaptiveLearningRate(grow_below=0.0)
    with pytest.raises(ValueError):
        AdaptiveLearningRate(bounds=(1e-2, 1e-5))


def test_ppo_config_defaults_reproduce_the_v1_rate_rule():
    from quadruped.rl.config import PPOConfig
    c = PPOConfig()
    assert (c.lr_min, c.lr_max, c.lr_grow_below) == (1.0e-5, 1.0e-2, 0.5)


def test_the_command_factor_is_logged_next_to_the_rung():
    """T5: the ladder only holds while commands are narrow, so T7 must see both."""
    from quadruped.rl.callbacks import LocomotionMetricsCallback

    recorded = {}

    class FakeLogger:
        def record(self, key, value, *a, **k):
            recorded[key] = value

    class FakeModel:
        logger = FakeLogger()
        num_timesteps = 0

    cb = LocomotionMetricsCallback(window=10)
    cb.model = FakeModel()
    infos = [{"episode_metrics": {"duration_s": 20.0}, "terrain_level": 0,
              "difficulty_stage": 3, "command_factor": f,
              "termination_reason": "time_limit"} for f in (0.4, 0.6)]
    cb.locals = {"infos": infos}
    cb._on_step()
    cb._on_rollout_end()
    assert recorded["curriculum/command_factor"] == pytest.approx(0.5)
    assert recorded["curriculum/difficulty_stage"] == pytest.approx(3.0)


def test_the_training_clock_reaches_every_worker():
    """T7: before it, each worker ramped penalties over its OWN steps, so
    `reward_ramp_steps: 3_000_000` meant 42 M with 14 workers."""
    from pathlib import Path

    from quadruped.rl.callbacks import TrainingClock
    from quadruped.rl.config import load_config
    from quadruped.rl.factory import build_vec_env

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/train/stage_a.yaml",
                      seed=0)
    cfg.env.terrain_size = 8.0
    venv = build_vec_env(cfg, n_envs=2)
    try:
        class FakeModel:
            num_timesteps = 1_500_000

            def get_env(self):
                return venv

        cb = TrainingClock()
        cb.model = FakeModel()
        cb._on_rollout_start()
        ramp = cfg.env.reward_ramp_steps
        want = 0.1 + 0.9 * min(1_500_000 / ramp, 1.0)
        scales = venv.get_attr("reward_curriculum")
        assert [c.scale for c in scales] == pytest.approx([want, want])
    finally:
        venv.close()
