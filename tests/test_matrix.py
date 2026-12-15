"""The T12 matrix: its conditions, their wiring, and the one-machine queue (scripts/matrix.py)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import matrix  # noqa: E402

from quadruped.rl.config import load_config  # noqa: E402

#: submit.sh's array before T12; its indices must keep their meaning.
OLD_CONDITIONS = ["stage_a", "e1_worker_only", "e1_end_to_end", "e2_no_curriculum",
                  "e2_no_difficulty_curriculum", "e3_energy_0x", "e3_energy_0p5x",
                  "e3_energy_1x", "e3_energy_2x"]


def _submit_conditions() -> list[str]:
    text = (REPO / "scripts/submit.sh").read_text()
    body = re.search(r"CONDITIONS=\((.*?)\n\)", text, re.S).group(1)
    return [line.split()[0] for line in body.splitlines()
            if line.strip() and not line.strip().startswith("#")]


def test_every_condition_has_a_config_that_loads():
    for c in matrix.PLAN:
        cfg = load_config(REPO / c.config)
        assert cfg.name == c.name
        assert cfg.stage == ("B" if c.needs_worker else "C" if c.needs_manager else "A")


def test_submit_sh_keeps_its_old_indices_and_lists_every_matrix_condition():
    conds = _submit_conditions()
    assert conds[:len(OLD_CONDITIONS)] == OLD_CONDITIONS
    assert {c.name for c in matrix.PLAN} <= set(conds)
    n = int(re.search(r"#SBATCH --array=0-(\d+)", (REPO / "scripts/submit.sh").read_text()).group(1))
    assert n == 3 * len(conds) - 1


def test_each_hierarchy_run_comes_after_the_runs_it_is_built_on():
    jobs = matrix.plan("runs/matrix")
    order = {f"runs/matrix/{j.name}": i for i, j in enumerate(jobs)}
    checked = 0
    for i, j in enumerate(jobs):
        for dep in j.inputs():
            assert order[dep] < i, f"{j.name} runs before its input {dep}"
            checked += 1
    assert checked == 3 * 4 + 3 * 2    # 4 manager conditions, stage_c needs two


def test_the_wiring_points_at_the_same_seed():
    (job,) = matrix.plan("runs/matrix", ["stage_c"], (2,))
    assert job.sets() == ["manager_run=runs/matrix/stage_b_task_seed2",
                          "init_run=runs/matrix/stage_a_seed2"]
    (job,) = matrix.plan("runs/matrix", ["stage_b_task_energy5x"], (1,))
    argv = job.argv(14)
    assert argv[argv.index("--set") + 1] == "worker_run=runs/matrix/stage_a_seed1"
    assert "--resume" in argv and argv[argv.index("--out") + 1] == "runs/matrix"


@pytest.mark.parametrize("name, base", [
    ("e3_energy_10x", "stage_a"),
    ("e3_energy_50x", "stage_a"),
    ("stage_b_task_energy0x", "stage_b_task"),
    ("stage_b_task_energy5x", "stage_b_task"),
    ("stage_b_task_energy20x", "stage_b_task"),
])
def test_an_energy_condition_differs_from_its_base_only_in_the_energy_weight(name, base):
    a = load_config(REPO / f"configs/train/{name}.yaml").to_dict()
    b = load_config(REPO / f"configs/train/{base}.yaml").to_dict()
    ea, eb = a["env"]["reward_weights"].pop("energy"), b["env"]["reward_weights"].pop("energy")
    assert ea != eb
    for d in (a, b):
        d.pop("name"), d.pop("notes")
    assert a == b


# ------------------------------------------------------------------ the queue --
@pytest.fixture
def clean_repo(monkeypatch):
    monkeypatch.setattr(matrix, "git_head", lambda repo=None: ("a" * 40, False))


def _fake_runner(fail: set[str] = frozenset()):
    calls = []

    def run(job, envs, out_dir):
        calls.append(job.name)
        if job.name in fail:
            return 1
        d = out_dir / job.name
        d.mkdir(parents=True, exist_ok=True)
        (d / "last_model.zip").write_text("weights")
        return 0
    run.calls = calls
    return run


def test_the_queue_runs_copies_and_then_skips_what_is_done(tmp_path, clean_repo):
    out = tmp_path / "matrix"
    jobs = matrix.plan(str(out), ["stage_a", "stage_b_task", "stage_c"], (0,))
    runner = _fake_runner()
    assert matrix.run_queue(jobs, envs=2, copy_to=tmp_path / "share", runner=runner) == 0
    assert runner.calls == ["stage_a_seed0", "stage_b_task_seed0", "stage_c_seed0"]
    assert (tmp_path / "share/stage_c_seed0/last_model.zip").is_file()
    log = (out / "matrix_log.txt").read_text()
    assert log.count("COPIED") == 3 and "ALL-DONE failed_or_blocked=0" in log

    again = _fake_runner()
    assert matrix.run_queue(jobs, envs=2, runner=again) == 0
    assert again.calls == [], "a finished run is never trained again"


def test_a_failed_worker_blocks_the_runs_built_on_it(tmp_path, clean_repo):
    out = tmp_path / "matrix"
    jobs = matrix.plan(str(out), ["stage_a", "stage_b_task", "stage_c", "e3_energy_0x"], (0,))
    runner = _fake_runner(fail={"stage_a_seed0"})
    assert matrix.run_queue(jobs, envs=2, runner=runner) == 3
    assert runner.calls == ["stage_a_seed0", "e3_energy_0x_seed0"]
    log = (out / "matrix_log.txt").read_text()
    assert "BLOCKED stage_b_task_seed0" in log and "BLOCKED stage_c_seed0" in log
    assert not (out / ".done/stage_a_seed0").exists()


def test_the_matrix_refuses_to_mix_commits(tmp_path, clean_repo, monkeypatch):
    monkeypatch.setattr(matrix, "same_code", lambda a, b, repo=None: False)
    out = tmp_path / "matrix"
    out.mkdir()
    (out / "matrix_commit.txt").write_text("b" * 40 + "\n")
    runner = _fake_runner()
    jobs = matrix.plan(str(out), ["stage_a"], (0,))
    assert matrix.run_queue(jobs, envs=2, runner=runner) == -1
    assert runner.calls == []
    assert "ABORT matrix started at bbbbbbb" in (out / "matrix_log.txt").read_text()


def test_a_docs_only_commit_does_not_block_a_restart(tmp_path, clean_repo, monkeypatch):
    monkeypatch.setattr(matrix, "same_code", lambda a, b, repo=None: True)
    out = tmp_path / "matrix"
    out.mkdir()
    (out / "matrix_commit.txt").write_text("b" * 40 + "\n")
    runner = _fake_runner()
    assert matrix.run_queue(matrix.plan(str(out), ["stage_a"], (0,)), envs=2, runner=runner) == 0
    assert runner.calls == ["stage_a_seed0"]
    assert (out / "matrix_commit.txt").read_text().startswith("b" * 40)
    assert "same code as the matrix commit bbbbbbb" in (out / "matrix_log.txt").read_text()


def test_same_code_compares_only_the_training_code():
    import subprocess
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                          text=True).stdout.strip()
    if not head:
        pytest.skip("not a git checkout")
    assert matrix.same_code(head, head)
    # The two historical commits exist only in the development repository, not in the
    # public one, which starts from a fresh history.
    known = subprocess.run(["git", "cat-file", "-e", "fd1aedb^{commit}"], cwd=REPO,
                           capture_output=True).returncode == 0
    if known:
        assert not matrix.same_code("fd1aedb", "61b693f")     # fd1aedb added scripts/matrix.py


def test_the_matrix_refuses_uncommitted_code(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "git_head", lambda repo=None: ("a" * 40, True))
    runner = _fake_runner()
    assert matrix.run_queue(matrix.plan(str(tmp_path / "m"), ["stage_a"], (0,)),
                            envs=2, runner=runner) == -1
    assert runner.calls == []


def test_dry_run_and_refusals(capsys):
    assert matrix.main(["--only", "stage_c", "--seeds", "1", "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "manager_run=runs/matrix/stage_b_task_seed1" in text
    assert "init_run=runs/matrix/stage_a_seed1" in text
    with pytest.raises(SystemExit):
        matrix.main(["--out", "runs", "--dry-run"])
    with pytest.raises(SystemExit):
        matrix.main(["--only", "nonsense", "--dry-run"])


# ------------------------------------------------- evaluation (eval_matrix.py) --
def test_each_condition_is_evaluated_the_way_it_was_trained():
    import eval_matrix

    (lv, lv_args), (sp, sp_args) = eval_matrix.eval_args("stage_c_seed2", "runs/matrix")
    assert (lv, sp) == ("levels", "speed")
    assert lv_args[:4] == ["--manager", "runs/matrix/stage_b_task_seed2",
                           "--worker", "runs/matrix/stage_c_seed2"]
    assert sp_args[-2:] == ["--episodes", "10"]
    (_, a), _ = eval_matrix.eval_args("stage_b_task_energy5x_seed0", "runs/matrix")
    assert a == ["--manager", "runs/matrix/stage_b_task_energy5x_seed0", "--methods", "manager"]
    (_, a), _ = eval_matrix.eval_args("e1_end_to_end_seed1", "runs/matrix")
    assert a[a.index("--env") + 1:] == eval_matrix.E2E_ENV
    (_, a), _ = eval_matrix.eval_args("e3_energy_10x_seed0", "runs/matrix")
    assert a == ["--run", "runs/matrix/e3_energy_10x_seed0", "--methods", "policy"]


def test_the_end_to_end_overrides_are_env_fields():
    import eval_matrix
    from eval_sweep import parse_env_overrides

    assert parse_env_overrides(eval_matrix.E2E_ENV) == {"use_trajectory_generator": False,
                                                        "action_scale": 1.0}


def test_eval_matrix_skips_what_exists(tmp_path):
    import eval_matrix

    m = tmp_path / "m"
    for run in ("stage_a_seed0", "stage_b_task_seed0", "half_done_seed0"):
        (m / run).mkdir(parents=True)
    (m / "stage_a_seed0/last_model.zip").write_text("w")
    (m / "stage_b_task_seed0/last_model.zip").write_text("w")
    out = tmp_path / "eval"
    out.mkdir()
    (out / "levels_stage_a_seed0.csv").write_text("done")
    todo = eval_matrix.jobs(m, out, None, "runs/m")
    names = [d.name for _, _, d in todo]
    assert names == ["levels_prior.csv", "speed_prior.csv", "speed_stage_a_seed0.csv",
                     "levels_stage_b_task_seed0.csv", "speed_stage_b_task_seed0.csv"]


def test_a_missing_share_never_stops_the_queue_and_is_caught_up_later(tmp_path, clean_repo):
    out = tmp_path / "matrix"
    share = tmp_path / "share"
    share.write_text("not a directory: the RDP drive is gone")
    jobs = matrix.plan(str(out), ["stage_a", "stage_b_task"], (0,))
    runner = _fake_runner()
    gone_log = tmp_path / "no_such_dir" / "matrix.log"
    assert matrix.run_queue(jobs, envs=2, copy_to=share, log_path=gone_log, runner=runner) == 0
    assert runner.calls == ["stage_a_seed0", "stage_b_task_seed0"]
    log = (out / "matrix_log.txt").read_text()
    assert "COPY-FAILED stage_a_seed0" in log and "COPIED" not in log

    share.unlink()                                  # the laptop reconnects
    again = _fake_runner()
    assert matrix.run_queue(jobs, envs=2, copy_to=share, runner=again) == 0
    assert again.calls == []
    assert (share / "stage_a_seed0/last_model.zip").is_file()
    assert (share / "stage_b_task_seed0/last_model.zip").is_file()
    assert (out / "matrix_log.txt").read_text().count("COPIED") == 2
