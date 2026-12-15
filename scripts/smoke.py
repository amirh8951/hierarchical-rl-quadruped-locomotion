"""Prove every experiment condition runs, before spending cluster hours on it.

    python scripts/smoke.py                 # every config in configs/train/
    python scripts/smoke.py --steps 20000
    python scripts/smoke.py --configs stage_a e2_no_curriculum

For each condition this trains briefly, checkpoints, **resumes from that
checkpoint**, and reports throughput. Resume is included on purpose: a config
that trains but cannot resume is a config that starts over every time a cluster
job is pre-empted, and you find out at hour six.

Discovering a broken config after six hours of cluster time is the expensive
failure mode this script exists to prevent. It costs about a minute per
condition.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs" / "train"


def run(cmd: list[str], log: Path) -> tuple[int, str]:
    with open(log, "w") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                              cwd=REPO_ROOT)
    return proc.returncode, log.read_text()


def rate_from(text: str) -> float:
    for line in reversed(text.splitlines()):
        if "steps |" in line and "/s |" in line:
            try:
                return float(line.split("|")[1].strip().rstrip("/s"))
            except ValueError:
                pass
    return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12_000)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--out", type=Path,
                    default=Path("/tmp/quadruped_smoke"))
    args = ap.parse_args()

    names = args.configs or sorted(
        p.stem for p in CONFIG_DIR.glob("*.yaml") if p.stem != "base"
    )
    python = sys.executable
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"smoke-testing {len(names)} condition(s), "
          f"{args.steps:,} steps each on {args.envs} workers\n")
    print(f"{'condition':22} {'train':>8} {'resume':>8} {'steps/s':>9}  notes")
    print("-" * 72)

    failures = []
    for name in names:
        cfg = CONFIG_DIR / f"{name}.yaml"
        log = args.out / f"{name}.log"
        base = [python, "scripts/train.py", "--config", str(cfg),
                "--seed", "0", "--envs", str(args.envs),
                "--out", str(args.out), "--name", f"smoke_{name}"]

        t0 = time.perf_counter()
        code, text = run(base + ["--steps", str(args.steps)], log)
        train_ok = code == 0
        rate = rate_from(text)

        # A zero-step condition (the TG-only baseline) has nothing to resume.
        resume_ok = True
        if train_ok and "nothing to do" not in text:
            code2, text2 = run(
                base + ["--steps", str(args.steps * 2), "--resume"],
                args.out / f"{name}.resume.log")
            resume_ok = code2 == 0 and "resumed" in text2

        note = ""
        if not train_ok:
            note = f"train failed — see {log}"
            failures.append(name)
        elif not resume_ok:
            note = f"resume failed — see {args.out / f'{name}.resume.log'}"
            failures.append(name)
        elif "nothing to do" in text:
            note = "zero-step config (evaluate, do not train)"

        print(f"{name:22} {'ok' if train_ok else 'FAIL':>8} "
              f"{'ok' if resume_ok else 'FAIL':>8} {rate:9.0f}  {note}",
              flush=True)

    print()
    if failures:
        print(f"{len(failures)} condition(s) failed: {failures}")
        return 1
    print("every condition trains, checkpoints and resumes.")
    shutil.rmtree(args.out, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
