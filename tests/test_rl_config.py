"""Tests for the training config loader.

The experiment matrix is 24 runs whose validity rests entirely on "two configs
that are supposed to differ in one key actually differ in one key". So these
tests are about the loader's contract, not about any particular value: layering
composes, typos are rejected, and numbers arrive as numbers.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from quadruped.envs.randomization import RandomizationRanges
from quadruped.envs.rewards import DEFAULT_WEIGHTS
from quadruped.rl.config import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "train"
CONDITIONS = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml") if p.stem != "base")


def write(tmp_path: Path, name: str, body: dict) -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(body))
    return path


# ------------------------------------------------------------ real configs --
@pytest.mark.parametrize("name", CONDITIONS)
def test_every_shipped_condition_loads(name):
    cfg = load_config(CONFIG_DIR / f"{name}.yaml", seed=0)
    assert cfg.name
    assert cfg.total_steps >= 0
    assert cfg.runtime.resolve_n_envs() >= 1


@pytest.mark.parametrize("name", CONDITIONS)
def test_no_config_smuggles_a_string_where_a_number_belongs(name):
    """Regression for a YAML 1.1 trap that took down a training run.

    PyYAML implements YAML 1.1, whose float grammar requires a **signed**
    exponent: ``1.0e9`` is the string "1.0e9" while ``1.0e+9`` is a float. The
    string travelled all the way into a worker subprocess and surfaced there,
    minutes into training, as
    ``TypeError: '>=' not supported between instances of 'float' and 'str'``.
    """
    cfg = load_config(CONFIG_DIR / f"{name}.yaml", seed=0)
    numeric = {
        "total_steps": cfg.total_steps,
        "ppo.learning_rate": cfg.ppo.learning_rate,
        "ppo.log_std_init": cfg.ppo.log_std_init,
        "ppo.gamma": cfg.ppo.gamma,
        "subgoal.resample_seconds": cfg.subgoal.resample_seconds,
        "env.episode_seconds": cfg.env.episode_seconds,
        "env.terrain_size": cfg.env.terrain_size,
    }
    for key, value in numeric.items():
        assert isinstance(value, (int, float)), f"{key} is {type(value).__name__}"
    for term, weight in cfg.env.reward_weights.items():
        assert isinstance(weight, (int, float)), f"reward_weights.{term}"


@pytest.mark.parametrize("name", CONDITIONS)
def test_no_config_violates_the_reward_sign_convention(name):
    """Weights must be non-negative; the composer would reject them anyway,
    but failing here means failing before a job is queued rather than after."""
    cfg = load_config(CONFIG_DIR / f"{name}.yaml", seed=0)
    bad = {k: v for k, v in cfg.env.reward_weights.items() if v < 0}
    assert not bad, f"{name} has negative weights: {bad}"


def test_the_experiment_arms_actually_differ_from_the_reference():
    """An ablation that does not ablate anything is worse than no ablation."""
    ref = load_config(CONFIG_DIR / "stage_a.yaml", seed=0)

    e2 = load_config(CONFIG_DIR / "e2_no_curriculum.yaml", seed=0)
    assert ref.env.terrain_curriculum and not e2.env.terrain_curriculum

    worker = load_config(CONFIG_DIR / "e1_worker_only.yaml", seed=0)
    assert len(ref.subgoal.gaits) == 4 and len(worker.subgoal.gaits) == 1

    e2e = load_config(CONFIG_DIR / "e1_end_to_end.yaml", seed=0)
    assert ref.env.use_trajectory_generator
    assert not e2e.env.use_trajectory_generator

    energies = {
        n: load_config(CONFIG_DIR / f"{n}.yaml", seed=0).env.reward_weights["energy"]
        for n in ("e3_energy_0x", "e3_energy_0p5x", "e3_energy_1x", "e3_energy_2x")
    }
    assert energies["e3_energy_0x"] == 0.0
    assert sorted(energies.values()) == list(energies.values())
    assert len(set(energies.values())) == 4


# ---------------------------------------------------------------- layering --
def test_extends_layers_a_parent_config(tmp_path):
    write(tmp_path, "parent.yaml", {"name": "p", "total_steps": 100,
                                    "ppo": {"n_epochs": 5, "gamma": 0.99}})
    child = write(tmp_path, "child.yaml",
                  {"extends": "parent.yaml", "name": "c",
                   "ppo": {"gamma": 0.95}})
    cfg = load_config(child)
    assert cfg.name == "c"                    # child wins
    assert cfg.total_steps == 100             # inherited
    assert cfg.ppo.gamma == 0.95              # overridden
    assert cfg.ppo.n_epochs == 5              # sibling key survives the merge


def test_reward_weights_merge_onto_the_defaults(tmp_path):
    """Naming one weight must not switch the other nineteen off."""
    path = write(tmp_path, "c.yaml", {"env": {"reward_weights": {"energy": 1.0}}})
    cfg = load_config(path)
    assert cfg.env.reward_weights["energy"] == 1.0
    assert set(cfg.env.reward_weights) == set(DEFAULT_WEIGHTS)
    assert cfg.env.reward_weights["lin_vel_tracking"] == \
        DEFAULT_WEIGHTS["lin_vel_tracking"]


def test_randomization_can_be_switched_off_by_name(tmp_path):
    path = write(tmp_path, "c.yaml", {"env": {"randomization": "off"}})
    cfg = load_config(path)
    assert cfg.env.randomization == RandomizationRanges.off()


def test_observation_presets_resolve_by_name(tmp_path):
    path = write(tmp_path, "c.yaml", {"env": {"observations": "WORKER_BLIND"}})
    assert len(load_config(path).env.observations) == 11


def test_seed_argument_overrides_the_file(tmp_path):
    path = write(tmp_path, "c.yaml", {"seed": 7})
    assert load_config(path).seed == 7
    assert load_config(path, seed=3).seed == 3


def test_overrides_apply_on_top_of_everything(tmp_path):
    path = write(tmp_path, "c.yaml", {"ppo": {"gamma": 0.99}})
    cfg = load_config(path, overrides={"ppo": {"gamma": 0.9}})
    assert cfg.ppo.gamma == 0.9


# ------------------------------------------------------------------ typos --
def test_a_duplicate_key_is_rejected_rather_than_silently_overwritten(tmp_path):
    """PyYAML keeps only the last value for a repeated key, silently.

    This actually bit: `clip_negative_reward` appeared twice in base.yaml, the
    intended `false` near the top was discarded in favour of a forgotten `true`
    near the bottom, and the run trained with the setting it was meant to have
    changed. Nothing in the output said so.
    """
    path = tmp_path / "dup.yaml"
    path.write_text("env:\n  obs_noise: true\n  obs_noise: false\n")
    with pytest.raises(KeyError, match="duplicate key"):
        load_config(path)


def test_an_unknown_key_is_rejected_rather_than_ignored(tmp_path):
    """A silently ignored typo trains perfectly well on the wrong settings —
    the most expensive mistake available in a 24-run matrix."""
    path = write(tmp_path, "c.yaml", {"ppo": {"learnign_rate": 1e-4}})
    with pytest.raises(KeyError, match="unknown key"):
        load_config(path)


def test_an_unknown_reward_term_is_rejected(tmp_path):
    path = write(tmp_path, "c.yaml",
                 {"env": {"reward_weights": {"be_awesome": 1.0}}})
    with pytest.raises(KeyError, match="unknown reward term"):
        load_config(path)


def test_an_unknown_observation_term_is_rejected(tmp_path):
    path = write(tmp_path, "c.yaml", {"env": {"observations": ["lidar"]}})
    with pytest.raises(KeyError, match="unknown observation term"):
        load_config(path)


def test_an_unknown_observation_preset_is_rejected(tmp_path):
    path = write(tmp_path, "c.yaml", {"env": {"observations": "EVERYTHING"}})
    with pytest.raises(KeyError, match="unknown observation preset"):
        load_config(path)


# ----------------------------------------------------------------- output --
def test_the_resolved_config_round_trips(tmp_path):
    """What gets written beside the checkpoints must reload to the same run."""
    cfg = load_config(CONFIG_DIR / "stage_a.yaml", seed=4)
    cfg.runtime.out_dir = str(tmp_path)
    path = cfg.save()
    assert path.is_file()

    again = load_config(path, seed=4)
    assert again.name == cfg.name
    assert again.total_steps == cfg.total_steps
    assert again.ppo.net_arch == cfg.ppo.net_arch
    assert again.env.reward_weights == cfg.env.reward_weights
    assert again.env.observations == cfg.env.observations


def test_run_dir_is_named_by_condition_and_seed():
    a = load_config(CONFIG_DIR / "stage_a.yaml", seed=0).run_dir
    b = load_config(CONFIG_DIR / "stage_a.yaml", seed=1).run_dir
    assert a != b
    assert a.name.endswith("_seed0") and b.name.endswith("_seed1")


def test_worker_count_comes_from_the_environment(monkeypatch, tmp_path):
    """Never hard-coded: the cluster node decides, not the config."""
    path = write(tmp_path, "c.yaml", {"runtime": {"n_envs": "auto"}})
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "48")
    assert load_config(path).runtime.resolve_n_envs() == 48
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    assert load_config(path).runtime.resolve_n_envs() >= 1


def test_an_explicit_worker_count_wins_over_the_environment(monkeypatch, tmp_path):
    path = write(tmp_path, "c.yaml", {"runtime": {"n_envs": 4}})
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "48")
    assert load_config(path).runtime.resolve_n_envs() == 4


def test_torch_threads_defaults_to_one_and_is_read_from_yaml(tmp_path):
    # T2: scripts/train.py now applies runtime.torch_threads to the PPO update.
    # The shipped default must stay 1 so v1 runs keep their behavior.
    assert load_config(CONFIG_DIR / "stage_a.yaml", seed=0).runtime.torch_threads == 1
    path = tmp_path / "c.yaml"
    path.write_text("runtime:\n  torch_threads: 4\n")
    assert load_config(path).runtime.torch_threads == 4


def test_a_run_records_the_commit_it_was_trained_with():
    """AGENTS.md: record `git rev-parse HEAD` with every run."""
    import re
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train import git_state

    state = git_state()
    assert state == "unknown" or re.fullmatch(r"[0-9a-f]{40}(\+dirty)?", state)
    assert git_state(Path("/")) == "unknown"


def test_a_fresh_run_never_trains_over_an_existing_one(tmp_path):
    """AGENTS.md: never overwrite anything in runs/. Before T7, `--name stage_a
    --seed 0` would have trained over runs/stage_a_seed0 (the v1 worker)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train import refuse_to_overwrite

    run = tmp_path / "stage_a_seed0"
    assert refuse_to_overwrite(run, resume=False) is None        # new run
    run.mkdir()
    assert refuse_to_overwrite(run, resume=False) is None        # empty dir
    (run / "last_model.zip").write_bytes(b"weights")
    assert "already exists" in refuse_to_overwrite(run, resume=False)
    # A run from before commit recording (the v1 worker): not even --resume,
    # which scripts/submit.sh always passes.
    assert "git.txt" in refuse_to_overwrite(run, resume=True)
    (run / "git.txt").write_text("2026-12-01T00:00:00 host start abc\n")
    assert refuse_to_overwrite(run, resume=True) is None         # on purpose


def test_power_throttling_opt_out_is_a_no_op_off_windows():
    """Speed only: it must never change behaviour, and elsewhere it does nothing."""
    import sys

    from quadruped.rl.factory import no_power_throttling
    assert no_power_throttling() is (False if sys.platform != "win32" else no_power_throttling())
