"""Evaluate every finished run of the experiment matrix the same way (T12/T13).

    python scripts/eval_matrix.py --matrix runs/matrix --out results/matrix/eval --dry-run
    python scripts/eval_matrix.py --matrix runs/matrix --out results/matrix/eval
    python scripts/eval_matrix.py ... --only stage_a_seed0,stage_b_task_seed0

For each run in ``--matrix`` with a checkpoint, the levels sweep (every terrain x
level, 0.5 m/s, 20 episodes) and the speed sweep (flat, 0.2-1.0 m/s, 10 episodes)
go to ``<out>/levels_<run>.csv`` and ``<out>/speed_<run>.csv``, through
``eval_sweep.py`` with its default seeds (1000+). What is evaluated depends on
the condition:

- a worker condition: ``policy`` (the worker on fixed trot for levels, all four
  gaits for speed). ``e1_end_to_end`` is evaluated as it was trained, without the
  trajectory generator (``use_trajectory_generator=false action_scale=1.0``).
- ``stage_b_task*``: ``manager`` (the manager over its frozen worker).
- ``stage_c``: ``manager`` over the fine-tuned worker (``--worker``), plus that
  worker alone (``policy``).
- once per matrix: the prior alone (``baseline``, the E1 TG-only arm) as
  ``levels_prior.csv`` / ``speed_prior.csv``.

A file that exists is not evaluated again (delete it to redo). Every compared
condition must be evaluated on one machine (TRAINING_GUIDE section 12).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
E2E_ENV = ["use_trajectory_generator=false", "action_scale=1.0"]


def eval_args(run: str, matrix: str) -> list[tuple[str, list[str]]]:
    """``[(sweep, extra eval_sweep args)]`` for one run directory name."""
    m = re.fullmatch(r"(.+)_seed(\d+)", run)
    if m is None:
        raise ValueError(f"not a run name: {run}")
    cond, seed = m.group(1), m.group(2)
    path = f"{matrix}/{run}"
    if cond.startswith("stage_b_task"):
        common = ["--manager", path, "--methods", "manager"]
    elif cond == "stage_c":
        common = ["--manager", f"{matrix}/stage_b_task_seed{seed}", "--worker", path,
                  "--methods", "manager", "policy"]
    else:
        common = ["--run", path, "--methods", "policy"]
        if cond == "e1_end_to_end":
            common += ["--env", *E2E_ENV]
    return [("levels", common), ("speed", common + ["--episodes", "10"])]


def jobs(matrix: Path, out: Path, only: list[str] | None, matrix_arg: str):
    runs = sorted(p.name for p in matrix.iterdir()
                  if (p / "last_model.zip").is_file()) if matrix.is_dir() else []
    if only:
        runs = [r for r in runs if r in only]
    todo = []
    for sweep in ("levels", "speed"):
        dst = out / f"{sweep}_prior.csv"
        if not dst.exists() and (not only or "prior" in only):
            extra = ["--methods", "baseline"] + (["--episodes", "10"] if sweep == "speed" else [])
            todo.append((sweep, extra, dst))
    for run in runs:
        for sweep, extra in eval_args(run, matrix_arg):
            dst = out / f"{sweep}_{run}.csv"
            if not dst.exists():
                todo.append((sweep, extra, dst))
    return todo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--matrix", default="runs/matrix")
    ap.add_argument("--out", type=Path, default=Path("results/matrix/eval"))
    ap.add_argument("--only", default=None, help="comma-separated run names (or 'prior')")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    matrix = Path(args.matrix)
    matrix = matrix if matrix.is_absolute() else REPO_ROOT / matrix
    out = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    todo = jobs(matrix, out, args.only.split(",") if args.only else None, args.matrix)
    for sweep, extra, dst in todo:
        cmd = [sys.executable, "scripts/eval_sweep.py", sweep, *extra,
               "--workers", str(args.workers), "--out", str(dst)]
        print(" ".join(cmd[1:]), flush=True)
        if args.dry_run:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst.with_suffix(".log"), "w") as log:
            rc = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            dst.unlink(missing_ok=True)       # never leave a half-written table
            print(f"FAILED ({rc}): {dst.name}, see {dst.with_suffix('.log').name}", flush=True)
            return rc
    print(f"{len(todo)} evaluation(s) {'planned' if args.dry_run else 'done'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
