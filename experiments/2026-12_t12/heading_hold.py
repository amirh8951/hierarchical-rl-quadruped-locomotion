"""T12 extra evaluation: the levels sweep with a heading hold.

The matrix's levels sweep (scripts/eval_sweep.py) gives every episode the fixed
command "0.5 m/s forward, yaw rate 0" in the robot's own frame. Nothing holds
the heading, so a small turning bias adds up over 20 s and the robot leaves the
arena by its side or walks in a circle (exit_side.py, crossed_fwd). That mixes
two abilities: crossing the terrain, and not drifting.

Here the yaw-rate command closes the loop on heading, as legged_gym's
``heading_command`` mode does (yaw rate = clip(0.5 x heading error, -1, 1);
the gain is legged_gym's, not tuned on these results). Training samples yaw
rates in [-1, 1] rad/s, so every worker has learned to follow one. Everything
else - methods, seeds (1000 + episode), 0.5 m/s, 20 s, terrains and levels - is
the levels sweep's, and ``--gain 0`` reproduces its CSVs exactly (checked).

The new command is set before each env step, so the policy's observation lags
it by one step (20 ms for a worker, 100 ms for a manager).

    .venv/bin/python experiments/2026-12_t12/heading_hold.py --out-dir results/matrix/eval_hold
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(HERE))

from quadruped.rl.factory import pin_threads  # noqa: E402

pin_threads(1)

import numpy as np  # noqa: E402
import pybullet as p  # noqa: E402

from eval_sweep import FIELDS, METRIC_FIELDS  # noqa: E402
from evaluate import build_method  # noqa: E402
from exit_side import run_spec, side  # noqa: E402
from quadruped.envs.terrain import TERRAIN_KINDS  # noqa: E402
from quadruped.gait.gait_library import GAIT_NAMES  # noqa: E402

OUT_FIELDS = FIELDS + ["exit_side", "final_x", "final_y", "final_yaw_deg"]


def yaw_of(worker) -> float:
    _, q = p.getBasePositionAndOrientation(worker.robot.body_id,
                                           physicsClientId=worker.robot.client)
    return p.getEulerFromQuaternion(q)[2]


def run_episode_hold(env, act, *, seed, vx, level, seconds, gain):
    """``evaluate.run_episode`` plus the heading hold (identical when gain = 0)."""
    worker = getattr(env, "worker_env", env)
    obs, _ = env.reset(seed=seed,
                       options={"command": np.array([vx, 0.0, 0.0]),
                                "rebuild_terrain": True,
                                "terrain_level": level})
    target = yaw_of(worker)
    depth = worker.rcfg.posture.foot_origin_depth
    sums = np.zeros(4)
    n = 0
    info: dict = {}
    control_steps = int(seconds * worker.control_freq)
    per_step = getattr(env, "decimation", 1)
    for _ in range(-(-control_steps // per_step)):
        if gain:
            err = (target - yaw_of(worker) + np.pi) % (2 * np.pi) - np.pi
            worker.commands._command[2] = float(np.clip(gain * err, -1.0, 1.0))
        before = worker.step_count
        obs, _, term, trunc, info = env.step(act(obs))
        k = worker.step_count - before
        s = worker._subgoal
        sums += k * np.array([s.resolved_frequency(), s.resolved_swing_height(),
                              s.body_height - depth, s.stride_scale[0]])
        n += k
        if term or trunc:
            break
    reason = info.get("termination_reason") or "timeout"
    worker.metrics.fell = reason in ("low", "tilt", "contact")
    summary = worker.metrics.summary()
    means = sums / max(n, 1)
    sub = {f"gait_{g}": summary.get(f"gait_usage_{i}", float("nan"))
           for i, g in enumerate(GAIT_NAMES)}
    sub.update(frequency_hz=means[0], swing_height_m=means[1],
               body_height_delta_m=means[2], stride_x=means[3],
               gait_switches=info.get("gait_switches", float("nan")))
    return summary, reason, sub


def run_cell(task: dict) -> tuple[str, list[dict]]:
    gait = "auto" if task["method"] == "manager" else "trot"
    env, act = build_method(
        task["method"], run_dir=None if task["run"] is None else Path(task["run"]),
        manager_dir=None if task["manager"] is None else Path(task["manager"]),
        tag="last", gait=gait, terrain=task["terrain"], seconds=20.0,
        env_overrides=task["env"],
        worker_dir=None if task["worker"] is None else Path(task["worker"]))
    worker = getattr(env, "worker_env", env)
    rows = []
    try:
        for ep in range(task["episodes"]):
            s, reason, sub = run_episode_hold(env, act, seed=1000 + ep, vx=0.5,
                                              level=task["level"], seconds=20.0,
                                              gain=task["gain"])
            x, y, _ = p.getBasePositionAndOrientation(
                worker.robot.body_id, physicsClientId=worker.robot.client)[0]
            row = {"method": task["method"], "gait": gait, "terrain": task["terrain"],
                   "level": task["level"], "vx": 0.5, "episode": ep,
                   "fell": int(reason in ("low", "tilt", "contact")),
                   "termination_reason": reason}
            for k in METRIC_FIELDS:
                row[k] = s.get(k, float("nan"))
            row.update(sub)
            row.update(exit_side=side(reason, x, y, worker.terrain.bounds),
                       final_x=round(x, 3), final_y=round(y, 3),
                       final_yaw_deg=round(float(np.degrees(yaw_of(worker))), 1))
            rows.append(row)
    finally:
        env.close()
    return task["name"], rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="runs/matrix")
    ap.add_argument("--gain", type=float, default=0.5)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--terrains", nargs="+", default=list(TERRAIN_KINDS))
    ap.add_argument("--only", default=None, help="comma-separated run names (or 'prior')")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    names = ["prior"] + sorted(q.name for q in Path(args.matrix).iterdir()
                               if (q / "last_model.zip").is_file())
    if args.only:
        names = [n for n in names if n in args.only.split(",")]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # One finished CSV per run, written only when all its cells are done, so a
    # killed sweep leaves no half file; a run with a CSV is not evaluated again.
    names = [n for n in names if not (args.out_dir / f"levels_{n}.csv").exists()]
    tasks = []
    for name in names:
        spec = run_spec(name, args.matrix)
        for t in args.terrains:
            for lv in ([0] if t == "flat" else range(6)):
                tasks.append(dict(spec, name=name, terrain=t, level=lv,
                                  episodes=args.episodes, gain=args.gain))
    # Run by run, so each run's CSV appears as soon as it can.
    print(f"{len(tasks)} cells from {len(names)} runs, gain {args.gain}, "
          f"{args.workers} workers", flush=True)
    pending = {n: [] for n in names}
    left = {n: sum(t["name"] == n for t in tasks) for n in names}
    with Pool(args.workers) as pool:
        for name, rows in pool.imap_unordered(run_cell, tasks):
            pending[name] += rows
            left[name] -= 1
            if left[name] == 0:
                tmp = args.out_dir / f".levels_{name}.csv.part"
                with open(tmp, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=OUT_FIELDS)
                    w.writeheader()
                    w.writerows(sorted(pending.pop(name),
                                       key=lambda r: (r["terrain"], r["level"], r["episode"])))
                tmp.rename(args.out_dir / f"levels_{name}.csv")
                print(f"done {name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
