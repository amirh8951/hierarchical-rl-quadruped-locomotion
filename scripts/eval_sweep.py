"""Per-episode evaluation sweeps for the analytic baseline and a trained policy.

``evaluate.py`` reports one averaged row per cell. That is right for a console
table but cannot give confidence intervals, so this script runs the *same*
episode loop and keeps every episode as its own CSV row.

    python scripts/eval_sweep.py levels --run runs/stage_a_seed0 --episodes 20
    python scripts/eval_sweep.py speed  --run runs/stage_a_seed0 --episodes 10
    python scripts/eval_sweep.py levels --manager runs/stage_b_seed0 --episodes 20
    python scripts/eval_sweep.py levels --manager runs/stage_b_task_seed0 \
        --worker runs/stage_c_seed0 --methods manager policy      # Stage C

Methods (``--methods``; see ``evaluate.METHODS``): ``baseline`` the prior alone,
``policy`` the worker under a fixed gait, ``scripted`` the worker under Stage
A's random subgoal sampler, ``manager`` the Stage B manager over its frozen
worker. Default: baseline and policy; with ``--manager`` all four (``--run``
then defaults to the manager's worker). ``scripted`` and ``manager`` choose
their own gaits, so they run once per cell with gait ``random`` / ``auto``.
``--worker`` runs the manager over another worker (a Stage C fine-tune) and is
then also ``--run``'s default.

Sweeps
------
levels  trot, every terrain, every difficulty level (flat: level 0 only),
        command 0.5 m/s. Extends E1 from 3 episodes/cell to N, across levels.
speed   flat ground, every gait, a range of forward commands. This is E5
        (Cost of Transport vs speed, per gait) - evaluation only.

Each (method, cell) pair is one process task, so the sweep scales with cores.
Evaluation conditions are exactly those of ``evaluate.py``: deterministic
policy, no domain randomisation, no observation noise, curricula frozen.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from quadruped.rl.factory import pin_threads  # noqa: E402

pin_threads(1)

import numpy as np  # noqa: E402

from quadruped.envs.terrain import TERRAIN_KINDS  # noqa: E402
from quadruped.gait.gait_library import GAIT_NAMES  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from evaluate import (  # noqa: E402
    METHODS,
    SUBGOAL_FIELDS,
    build_method,
    run_episode,
)

FIELDS = [
    "method", "gait", "terrain", "level", "vx", "episode", "fell",
    "termination_reason", "duration_s", "path_length_m", "net_displacement_m",
    "mean_speed_ms", "vel_tracking_rmse", "yaw_tracking_rmse",
    "cost_of_transport", "mean_power_w", "slip_per_m", "mean_abs_roll_deg",
    "mean_abs_pitch_deg", "mean_abs_torque_nm", "height_std_m",
    *SUBGOAL_FIELDS,
]
#: Columns read from the worker env's episode metrics.
METRIC_FIELDS = FIELDS[8:FIELDS.index(SUBGOAL_FIELDS[0])]


def run_cell(task: dict) -> list[dict]:
    """All episodes of one (method, gait, terrain, level, vx) cell."""
    terrain = task["terrain"]
    env, act = build_method(
        task["method"], run_dir=None if task["run"] is None else Path(task["run"]),
        manager_dir=None if task["manager"] is None else Path(task["manager"]),
        tag=task["tag"], gait=task["gait"], terrain=terrain, seconds=task["seconds"],
        env_overrides=task.get("env"),
        worker_dir=None if task.get("worker") is None else Path(task["worker"]))
    rows = []
    try:
        for ep in range(task["episodes"]):
            s, reason, sub = run_episode(env, act, seed=task["seed"] + ep,
                                         vx=task["vx"], level=task["level"],
                                         seconds=task["seconds"])
            row = {
                "method": task["method"], "gait": task["gait"], "terrain": terrain,
                "level": task["level"], "vx": task["vx"], "episode": ep,
                "fell": int(reason in ("low", "tilt", "contact")),
                "termination_reason": reason,
            }
            for k in METRIC_FIELDS:
                row[k] = s.get(k, float("nan"))
            row.update(sub)
            rows.append(row)
    finally:
        env.close()
    return rows


#: The gait label of the methods that choose their own gaits.
OWN_GAIT = {"scripted": "random", "manager": "auto"}


def parse_env_overrides(pairs: list[str]) -> dict:
    """``["blend_gaits=false"]`` -> ``{"blend_gaits": False}``, unknown keys refused."""
    import dataclasses

    import yaml

    from quadruped.envs.base_env import EnvConfig

    defaults = {f.name: getattr(EnvConfig(), f.name) for f in dataclasses.fields(EnvConfig)}
    out = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or key not in defaults:
            raise SystemExit(f"--env expects KEY=VALUE with an EnvConfig field, got {pair!r}")
        value = yaml.safe_load(raw)
        # Type-check against the default. A string is truthy, so "--env
        # 'a=false b=false'" (one unsplit word, which zsh passes for an
        # unquoted $VAR) once set a=True silently and evaluated the wrong prior.
        d = defaults[key]
        if isinstance(d, bool) and not isinstance(value, bool):
            raise SystemExit(f"--env {key} needs true/false, got {raw!r}")
        if isinstance(d, (int, float)) and not isinstance(d, bool) and (
                isinstance(value, bool) or not isinstance(value, (int, float))):
            raise SystemExit(f"--env {key} needs a number, got {raw!r}")
        out[key] = tuple(value) if isinstance(value, list) else value
    return out


def build_tasks(args) -> list[dict]:
    run = None if args.run is None else str(args.run)
    manager = None if args.manager is None else str(args.manager)
    worker = None if args.worker is None else str(args.worker)
    base = dict(tag=args.tag, seconds=args.seconds, episodes=args.episodes,
                seed=args.seed, run=run, manager=manager, worker=worker, env=args.env)
    tasks = []
    for method in args.methods:
        if args.sweep == "levels":
            gaits = [OWN_GAIT.get(method, "trot")]
            cells = [(t, lv, args.vx) for t in TERRAIN_KINDS
                     for lv in ([0] if t == "flat" else range(6))]
        else:
            gaits = [OWN_GAIT[method]] if method in OWN_GAIT else list(GAIT_NAMES)
            cells = [("flat", 0, vx) for vx in args.speeds]
        for gait in gaits:
            for terrain, level, vx in cells:
                tasks.append(dict(base, method=method, gait=gait,
                                  terrain=terrain, level=level, vx=vx))
    # Longest-first keeps the pool busy until the end.
    tasks.sort(key=lambda t: (t["terrain"] == "flat", -t["level"]))
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep", choices=["levels", "speed"])
    ap.add_argument("--run", type=Path, default=None,
                    help="the worker run (policy, scripted)")
    ap.add_argument("--manager", type=Path, default=None,
                    help="a Stage B run (manager); --run defaults to its worker")
    ap.add_argument("--worker", type=Path, default=None,
                    help="run the manager over this worker instead of its own "
                         "(a Stage C fine-tune); also --run's default")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=None,
                    help="default: baseline policy; with --manager all four")
    ap.add_argument("--tag", default="last")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--speeds", type=float, nargs="+",
                    default=[0.2, 0.35, 0.5, 0.65, 0.8, 1.0])
    ap.add_argument("--seed", type=int, default=1000,
                    help="episode seeds start here (evaluate.py uses 0)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--env", nargs="+", default=[], metavar="KEY=VALUE",
                    help="override EnvConfig fields for every method, e.g. the "
                         "v1 prior: raibert_base_frame=false continuous_stance=false "
                         "terrain_aware_spawn=false")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.env = parse_env_overrides(args.env)

    if args.worker is not None and args.manager is None:
        ap.error("--worker needs --manager")
    if args.worker is not None and args.run is None:
        args.run = args.worker
    if args.manager is not None and args.run is None:
        from quadruped.rl.config import load_config
        worker = load_config(args.manager / "config.resolved.yaml").worker_run
        args.run = Path(worker) if Path(worker).is_absolute() else REPO_ROOT / worker
    if args.methods is None:
        args.methods = list(METHODS) if args.manager is not None else ["baseline", "policy"]
    if args.run is None and set(args.methods) & {"policy", "scripted"}:
        ap.error("--run is needed for the policy and scripted methods")
    if args.manager is None and "manager" in args.methods:
        ap.error("--manager is needed for the manager method")
    tasks = build_tasks(args)
    print(f"{args.sweep}: {len(tasks)} cells x {args.episodes} episodes, "
          f"{args.workers} workers")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(args.out, "w", newline="") as fh, Pool(args.workers) as pool:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for i, rows in enumerate(pool.imap_unordered(run_cell, tasks), 1):
            writer.writerows(rows)
            fh.flush()
            r = rows[0]
            print(f"[{i:3d}/{len(tasks)}] {time.time() - t0:6.0f}s  {r['method']:8} "
                  f"{r['gait']:6} {r['terrain']:6} L{r['level']} vx={r['vx']:.2f}  "
                  f"fall {np.mean([x['fell'] for x in rows]):.2f}", flush=True)
    print(f"wrote {args.out} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
