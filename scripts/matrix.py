"""Run the experiment matrix (AI_TASKS T12) on one machine: one run at a time, in order.

    python scripts/matrix.py --out runs/matrix --envs 14 --dry-run      # print the plan
    python scripts/matrix.py --out runs/matrix --envs 14                # run it all
    python scripts/matrix.py --out runs/matrix --only stage_a,stage_b_task --seeds 0
    python scripts/matrix.py ... --copy-to //tsclient/TMU-share/runs/matrix --log //tsclient/TMU-share/matrix.log

Why a queue and not ``submit.sh`` with ``xargs -P``: the hierarchy conditions
depend on earlier runs. Stage B's manager (seed k) freezes the matrix's own
Stage A worker of seed k, and Stage C (seed k) fine-tunes that worker under that
manager. A queue in :data:`PLAN` order guarantees each run's inputs exist, and
one run at a time is what the TMU server's heat limit allows (14 workers, see
TRAINING_GUIDE section 12).

Rules it enforces:

- **One code version for the whole matrix** (AGENTS.md: results from different
  commits are not comparable). The first start writes ``<out>/matrix_commit.txt``;
  a later start is refused if the code under ``quadruped/``, ``scripts/`` or
  ``configs/`` differs from that commit's, or has uncommitted changes. (A commit
  that only adds results or documentation does not block a restart.)
- **Never redo or overwrite a finished run.** A run that exited 0 gets a marker
  in ``<out>/.done/``; later starts skip it. An interrupted run is resumed
  (``train.py --resume``), which continues from its last checkpoint.
- A run whose input run is missing (its Stage A worker failed, say) is logged as
  BLOCKED and skipped; the queue goes on with the rest.

Progress goes to ``<out>/matrix_log.txt`` (and ``--log``): ``START``, ``END rc=``,
``COPIED``, ``SKIP``, ``BLOCKED``, then ``ALL-DONE``.

``--log`` and ``--copy-to`` may point at a network share that comes and goes
(the TMU server's RDP drive vanishes whenever the laptop disconnects): writing
there is best-effort, and a finished run that could not be copied is copied
again after every later run (``COPY-FAILED`` until it succeeds). Training never
waits for, or dies with, the share.
"""

from __future__ import annotations

import argparse
import datetime
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Condition:
    """One matrix condition: a config, and which earlier runs it is built on."""
    name: str
    needs_worker: bool = False      # Stage B: worker_run <- stage_a of the same seed
    needs_manager: bool = False     # Stage C: manager_run <- stage_b_task, init_run <- stage_a
    note: str = ""
    extra: tuple[str, ...] = field(default=())

    @property
    def config(self) -> str:
        return f"configs/train/{self.name}.yaml"


#: Priority order (PROJECT_GUIDE section 9 Phase 4, updated 2026-12-04): the
#: worker every hierarchy condition needs, the main result, energy (the
#: proposal's objective 2), then the rest. Every seed of a condition runs
#: before the next condition, so a cut-short matrix still has whole conditions.
PLAN: tuple[Condition, ...] = (
    Condition("stage_a", note="E1/E2/E3 reference worker; the hierarchy's worker"),
    Condition("stage_b_task", needs_worker=True, note="the manager (main result)"),
    Condition("e3_energy_0x", note="E3: worker energy weight 0"),
    Condition("e3_energy_2x", note="E3: worker energy weight x2"),
    Condition("e3_energy_10x", note="E3: worker energy weight x10"),
    Condition("e3_energy_50x", note="E3: worker energy weight x50"),
    Condition("stage_b_task_energy0x", needs_worker=True, note="manager energy weight 0"),
    Condition("stage_b_task_energy5x", needs_worker=True, note="manager energy weight x5"),
    Condition("stage_b_task_energy20x", needs_worker=True, note="manager energy weight x20"),
    Condition("stage_c", needs_manager=True, note="Stage C (extra experiment)"),
    Condition("e2_no_curriculum", note="E2: terrain curriculum off"),
    Condition("e1_worker_only", note="E1: residual over a fixed trot"),
    Condition("e3_energy_0p5x", note="E3: worker energy weight x0.5"),
    Condition("e2_no_difficulty_curriculum", note="E2: difficulty ladder off"),
    Condition("e1_end_to_end", note="E1: no trajectory generator (50 M steps)"),
)


@dataclass(frozen=True)
class Job:
    condition: Condition
    seed: int
    out: str                         # the matrix directory, as given (repo-relative or absolute)

    @property
    def name(self) -> str:
        return f"{self.condition.name}_seed{self.seed}"

    def run(self, cond: str) -> str:
        """Path of another condition's run of the same seed, as train.py resolves it."""
        return f"{self.out}/{cond}_seed{self.seed}"

    def inputs(self) -> list[str]:
        if self.condition.needs_manager:
            return [self.run("stage_b_task"), self.run("stage_a")]
        if self.condition.needs_worker:
            return [self.run("stage_a")]
        return []

    def sets(self) -> list[str]:
        if self.condition.needs_manager:
            return [f"manager_run={self.run('stage_b_task')}",
                    f"init_run={self.run('stage_a')}"]
        if self.condition.needs_worker:
            return [f"worker_run={self.run('stage_a')}"]
        return []

    def argv(self, envs: int) -> list[str]:
        a = ["scripts/train.py", "--config", self.condition.config, "--seed", str(self.seed),
             "--envs", str(envs), "--resume", "--out", self.out]
        for s in self.sets():
            a += ["--set", s]
        return a + list(self.condition.extra)


def plan(out: str, only: list[str] | None = None, seeds=SEEDS) -> list[Job]:
    """The queue: every (condition, seed) in :data:`PLAN` order."""
    names = {c.name for c in PLAN}
    unknown = sorted(set(only or ()) - names)
    if unknown:
        raise SystemExit(f"unknown condition(s) {unknown}; known: {[c.name for c in PLAN]}")
    return [Job(c, s, out) for c in PLAN if not only or c.name in only for s in seeds]


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _has_checkpoint(run_dir: Path) -> bool:
    return (run_dir / "last_model.zip").is_file()


def git_head(repo: Path = REPO_ROOT) -> tuple[str, bool]:
    """``(commit, dirty)``; dirty = uncommitted changes in the paths that shape training."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                          text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "quadruped", "scripts",
                            "configs"], cwd=repo, capture_output=True, text=True,
                           check=True).stdout.strip()
    return head, bool(dirty)


def same_code(a: str, b: str, repo: Path = REPO_ROOT) -> bool:
    """True if commits ``a`` and ``b`` have identical training code."""
    return subprocess.run(["git", "diff", "--quiet", a, b, "--", "quadruped", "scripts",
                           "configs"], cwd=repo).returncode == 0


class Log:
    def __init__(self, *paths: Path | None) -> None:
        self.paths = [p for p in paths if p is not None]

    def __call__(self, line: str) -> None:
        stamp = datetime.datetime.now().strftime("%m-%d %H:%M")
        for i, p in enumerate(self.paths):
            try:
                with open(p, "a", encoding="utf-8") as fh:
                    fh.write(f"{line} {stamp}\n")
            except OSError:
                if i == 0:
                    raise                   # the matrix's own log must work
        print(f"{stamp} {line}", flush=True)


def train(job: Job, envs: int, out_dir: Path) -> int:
    """Run one job to completion; console output to ``<out>/logs/<name>.out/.err``."""
    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / f"{job.name}.out", "a") as o, open(logs / f"{job.name}.err", "a") as e:
        return subprocess.run([sys.executable, *job.argv(envs)], cwd=REPO_ROOT,
                              stdout=o, stderr=e).returncode


def sync_copies(out_dir: Path, copy_to: Path, log: Log) -> None:
    """Copy every finished run that is not yet at ``copy_to`` (best-effort)."""
    copied = out_dir / ".copied"
    copied.mkdir(exist_ok=True)
    for done in sorted((out_dir / ".done").iterdir()):
        name = done.name
        if (copied / name).is_file():
            continue
        try:
            shutil.copytree(out_dir / name, copy_to / name, dirs_exist_ok=True)
            for ext in (".out", ".err"):
                src = out_dir / "logs" / f"{name}{ext}"
                if src.is_file():
                    (copy_to / "logs").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, copy_to / "logs")
        except OSError as exc:
            log(f"COPY-FAILED {name} ({type(exc).__name__})")
            continue
        (copied / name).write_text("")
        log(f"COPIED {name}")


def run_queue(jobs: list[Job], *, envs: int, copy_to: Path | None = None,
              log_path: Path | None = None, allow_commit_change: bool = False,
              runner=train) -> int:
    """Run ``jobs`` in order. Returns the number of failed or blocked jobs."""
    out_dir = _resolve(jobs[0].out) if jobs else REPO_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".done").mkdir(exist_ok=True)
    log = Log(out_dir / "matrix_log.txt", log_path)

    head, dirty = git_head()
    if dirty:
        log("ABORT uncommitted changes under quadruped/ scripts/ configs/")
        return -1
    pin = out_dir / "matrix_commit.txt"
    pinned = pin.read_text().split()[0] if pin.is_file() else head
    if pinned != head and not allow_commit_change:
        if not same_code(pinned, head):
            log(f"ABORT matrix started at {pinned[:7]}, repo is at {head[:7]} with other code")
            return -1
        log(f"NOTE repo at {head[:7]}: same code as the matrix commit {pinned[:7]}")
    if not pin.is_file():
        pin.write_text(head + "\n")
    if copy_to is not None:
        sync_copies(out_dir, copy_to, log)

    bad = 0
    for job in jobs:
        done = out_dir / ".done" / job.name
        if done.is_file():
            log(f"SKIP {job.name} (done)")
            continue
        missing = [p for p in job.inputs() if not _has_checkpoint(_resolve(p))]
        if missing:
            log(f"BLOCKED {job.name} (no checkpoint in {', '.join(missing)})")
            bad += 1
            continue
        (out_dir / "matrix_current.txt").write_text(job.name + "\n")
        log(f"START {job.name}")
        rc = runner(job, envs, out_dir)
        log(f"END {job.name} rc={rc}")
        run_dir = out_dir / job.name
        if rc != 0 or not _has_checkpoint(run_dir):
            bad += 1
            continue
        done.write_text(head + "\n")
        if copy_to is not None:
            sync_copies(out_dir, copy_to, log)
    (out_dir / "matrix_current.txt").write_text("done\n")
    log(f"ALL-DONE failed_or_blocked={bad}")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="runs/matrix",
                    help="matrix directory (never runs/: runs/stage_a_seed0 is the v1 worker)")
    ap.add_argument("--envs", type=int, default=14)
    ap.add_argument("--only", default=None, help="comma-separated conditions")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--copy-to", type=Path, default=None,
                    help="copy each finished run (and its console log) here")
    ap.add_argument("--log", type=Path, default=None, help="also append progress here")
    ap.add_argument("--dry-run", action="store_true", help="print the queue and exit")
    ap.add_argument("--allow-commit-change", action="store_true",
                    help="continue a matrix started on another commit (you are mixing code)")
    args = ap.parse_args(argv)
    if Path(args.out).resolve() == (REPO_ROOT / "runs").resolve():
        ap.error("--out runs would put the matrix's stage_a on top of runs/stage_a_seed0")
    jobs = plan(args.out, args.only.split(",") if args.only else None,
                tuple(int(s) for s in args.seeds.split(",")))
    if args.dry_run:
        for i, j in enumerate(jobs):
            print(f"{i:3d}  {j.name:34s} python {' '.join(j.argv(args.envs))}")
        return 0
    bad = run_queue(jobs, envs=args.envs, copy_to=args.copy_to, log_path=args.log,
                    allow_commit_change=args.allow_commit_change)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
