"""Measure environment throughput, so the training budget is arithmetic.

Every number in the plan's cost table comes from here. Run it on any machine
before committing time to it:

    python scripts/benchmark.py                    # worker scaling
    python scripts/benchmark.py --scan-cost        # what perception costs
    python scripts/benchmark.py --terrain-cost     # what each terrain costs
    python scripts/benchmark.py --workers 8 16 32  # a cluster node

Parallel envs are spawned with ``gymnasium.vector.AsyncVectorEnv`` under the
**spawn** start method. Not a detail: PyBullet keeps process-global state, so a
forked worker inherits a half-initialised physics client and either hangs or
segfaults. ``spawn`` also requires the env factory to be importable, which is why
:func:`make_env` lives at module level rather than being a closure.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quadruped.envs.base_env import EnvConfig  # noqa: E402
from quadruped.envs.terrain import TERRAIN_KINDS  # noqa: E402
from quadruped.envs.worker_env import WorkerEnv  # noqa: E402


def make_env(terrain: str = "rough", foot_scan: bool = True,
             base_scan: bool = True, size: float = 12.0):
    """Env factory. Must be importable — see the module docstring on `spawn`."""
    def _thunk():
        return WorkerEnv(EnvConfig(
            terrain_kinds=(terrain,) if terrain != "all" else TERRAIN_KINDS,
            terrain_size=size,
            use_foot_scan=foot_scan,
            use_base_scan=base_scan,
        ))
    return _thunk


def rss_mb() -> float:
    """Resident memory of this process in MB; NaN where /proc is missing (Windows)."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, AttributeError, ValueError):
        return float("nan")


# ------------------------------------------------------------------- single --
def bench_single(steps: int = 2000, **kw) -> float:
    env = make_env(**kw)()
    try:
        env.reset(seed=0)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        env.step(action)                       # warm
        t0 = time.perf_counter()
        done_count = 0
        for _ in range(steps):
            _, _, term, trunc, _ = env.step(action)
            if term or trunc:
                env.reset()
                done_count += 1
        return steps / (time.perf_counter() - t0)
    finally:
        env.close()


# ----------------------------------------------------------------- parallel --
def bench_parallel(n: int, steps: int = 1500, **kw) -> tuple[float, float]:
    """``(steps_per_second, rss_mb)`` for ``n`` worker processes."""
    from gymnasium.vector import AsyncVectorEnv

    before = rss_mb()
    venv = AsyncVectorEnv([make_env(**kw) for _ in range(n)], context="spawn")
    try:
        venv.reset(seed=0)
        actions = np.zeros((n,) + venv.single_action_space.shape, dtype=np.float32)
        for _ in range(5):
            venv.step(actions)                 # warm
        t0 = time.perf_counter()
        iters = max(steps // n, 20)
        for _ in range(iters):
            venv.step(actions)
        elapsed = time.perf_counter() - t0
        return (iters * n) / elapsed, rss_mb() - before
    finally:
        venv.close()


# ------------------------------------------------------------------ reports --
def report_scaling(workers: list[int], steps: int, **kw) -> None:
    print(f"\n{'workers':>8} {'steps/s':>10} {'per worker':>11} "
          f"{'efficiency':>11} {'RSS MB':>9}")
    print("-" * 54)
    single = bench_single(steps=min(steps, 1500), **kw)
    print(f"{1:>8} {single:10.0f} {single:11.0f} {'100%':>11} {'-':>9}  (in-process)")
    for n in workers:
        if n == 1:
            continue
        rate, mem = bench_parallel(n, steps=steps, **kw)
        print(f"{n:>8} {rate:10.0f} {rate / n:11.0f} "
              f"{100 * rate / (n * single):10.0f}% {mem:9.0f}")
    print("\nPPO's own update adds roughly 25% on CPU, so budget about "
          "0.75x the best number above.")


def report_scan_cost(steps: int) -> None:
    print(f"\n{'perception':>28} {'steps/s':>10} {'cost':>10}")
    print("-" * 52)
    base = None
    for label, kw in [
        ("blind (no scan)", dict(foot_scan=False, base_scan=False)),
        ("foot scan only  (100 pts)", dict(foot_scan=True, base_scan=False)),
        ("base scan only  ( 77 pts)", dict(foot_scan=False, base_scan=True)),
        ("both           (177 pts)", dict(foot_scan=True, base_scan=True)),
    ]:
        rate = bench_single(steps=steps, **kw)
        if base is None:
            base = rate
        print(f"{label:>28} {rate:10.0f} {100 * (base / rate - 1):9.1f}%")


def report_terrain_cost(steps: int) -> None:
    print(f"\n{'terrain':>12} {'steps/s':>10} {'vs flat':>10}")
    print("-" * 36)
    base = None
    for kind in TERRAIN_KINDS:
        rate = bench_single(steps=steps, terrain=kind)
        if base is None:
            base = rate
        print(f"{kind:>12} {rate:10.0f} {100 * (base / rate - 1):9.1f}%")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+",
                    default=[1, 2, 4, 8, 12, 16])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--terrain", default="rough",
                    choices=list(TERRAIN_KINDS) + ["all"])
    ap.add_argument("--scan-cost", action="store_true")
    ap.add_argument("--terrain-cost", action="store_true")
    args = ap.parse_args()

    cores = os.cpu_count() or 1
    print(f"machine: {cores} logical cores")
    print(f"terrain: {args.terrain}")

    if args.scan_cost:
        report_scan_cost(args.steps)
    elif args.terrain_cost:
        report_terrain_cost(args.steps)
    else:
        report_scaling(args.workers, args.steps, terrain=args.terrain)

    print("\nTraining budget, at the best rate above:")
    print("  Stage A worker 15 M | Stage B manager 10 M | Stage C fine-tune 5 M")
    return 0


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    raise SystemExit(main())
