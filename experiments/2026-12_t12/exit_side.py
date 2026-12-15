"""T12 check: which edge of the arena did a "crossed" episode leave by?

``results/matrix/analyze.py`` counts an episode as *crossed* when it ends with
``out_of_bounds``, whichever edge the robot left by. The stairs terrain climbs
for x > 0 and descends for x < 0 (``terrain.stairs_terrain``), and the command
is "forward" in the robot's own frame, so a policy that turns round walks *down*
the stairs and still counts as crossed. The no-terrain-curriculum workers (E2)
do exactly that in their videos (deliverables/videos/6_matrix_baselines).

This replays the levels sweep's episodes - same build_method / run_episode, same
seeds (1000 + episode), 0.5 m/s, 20 s - and records where each episode ended.
It does not touch results/matrix/eval/. The replayed path length is written
next to the one in the eval CSV so the replay can be checked against it.

    .venv/bin/python experiments/2026-12_t12/exit_side.py --terrains stairs \
        --out results/matrix/exit_side_stairs.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from quadruped.rl.factory import pin_threads  # noqa: E402

pin_threads(1)

import numpy as np  # noqa: E402

from eval_matrix import E2E_ENV  # noqa: E402
from eval_sweep import parse_env_overrides  # noqa: E402
from evaluate import build_method, run_episode  # noqa: E402

FIELDS = ["run", "condition", "seed", "method", "terrain", "level", "episode",
          "termination_reason", "exit_side", "final_x", "final_y", "final_yaw_deg",
          "path_length_m", "net_displacement_m"]


def run_spec(run: str, matrix: str) -> dict:
    """What eval_matrix.py evaluates for this run, as build_method arguments."""
    if run == "prior":
        return dict(method="baseline", run=None, manager=None, worker=None, env={},
                    condition="prior", seed=0)
    m = re.fullmatch(r"(.+)_seed(\d+)", run)
    cond, seed = m.group(1), int(m.group(2))
    spec = dict(condition=cond, seed=seed, run=f"{matrix}/{run}", manager=None,
                worker=None, env={}, method="policy")
    if cond.startswith("stage_b_task"):
        from quadruped.rl.config import load_config
        w = load_config(Path(f"{matrix}/{run}") / "config.resolved.yaml").worker_run
        spec.update(method="manager", manager=f"{matrix}/{run}",
                    run=w if Path(w).is_absolute() else str(REPO_ROOT / w))
    elif cond == "stage_c":
        # analyze.py reads the manager rows of stage_c (method_of), so replay those.
        spec.update(method="manager", manager=f"{matrix}/stage_b_task_seed{seed}",
                    worker=f"{matrix}/{run}")
    elif cond == "e1_end_to_end":
        spec["env"] = parse_env_overrides(E2E_ENV)
    return spec


def side(reason: str, x: float, y: float, bounds) -> str:
    if reason != "out_of_bounds":
        return ""
    x0, x1, y0, y1 = bounds
    gaps = {"+x": x1 - x, "-x": x - x0, "+y": y1 - y, "-y": y - y0}
    return min(gaps, key=gaps.get)


def run_cell(task: dict) -> list[dict]:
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
            s, reason, _ = run_episode(env, act, seed=1000 + ep, vx=0.5,
                                       level=task["level"], seconds=20.0)
            st = worker.robot.get_state()
            x, y = float(st.base_pos[0]), float(st.base_pos[1])
            rows.append(dict(
                run=task["name"], condition=task["condition"], seed=task["seed"],
                method=task["method"], terrain=task["terrain"], level=task["level"],
                episode=ep, termination_reason=reason,
                exit_side=side(reason, x, y, worker.terrain.bounds),
                final_x=round(x, 3), final_y=round(y, 3),
                final_yaw_deg=round(float(np.degrees(st.base_rpy[2])), 1),
                path_length_m=s.get("path_length_m", float("nan")),
                net_displacement_m=s.get("net_displacement_m", float("nan"))))
    finally:
        env.close()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="runs/matrix")
    ap.add_argument("--terrains", nargs="+", default=["stairs"])
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--only", default=None, help="comma-separated run names (or 'prior')")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    names = ["prior"] + sorted(p.name for p in Path(args.matrix).iterdir()
                               if (p / "last_model.zip").is_file())
    if args.only:
        names = [n for n in names if n in args.only.split(",")]
    # Resume by cell. A cell's rows are written together, but a replay killed in
    # the middle (laptop shut down) can leave a cut-off last line: keep only the
    # complete cells and rewrite the file with them before appending.
    done: set[tuple[str, str, str]] = set()
    if args.out.exists():
        text = args.out.read_text()
        if not text.endswith("\n"):
            text = text[:text.rfind("\n") + 1]
        rows = [r for r in csv.DictReader(text.splitlines())
                if None not in r and None not in r.values()]
        n = Counter((r["run"], r["terrain"], r["level"]) for r in rows)
        done = {c for c, k in n.items() if k >= args.episodes}
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(r for r in rows if (r["run"], r["terrain"], r["level"]) in done)
    tasks = []
    for name in names:
        spec = None
        for t in args.terrains:
            for lv in ([0] if t == "flat" else range(6)):
                if (name, t, str(lv)) in done:
                    continue
                spec = spec or run_spec(name, args.matrix)
                tasks.append(dict(spec, name=name, terrain=t, level=lv,
                                  episodes=args.episodes))
    tasks.sort(key=lambda t: -t["level"])
    print(f"{len(tasks)} cells from {len({t['name'] for t in tasks})} runs, "
          f"{args.workers} workers", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new = not args.out.exists()
    with open(args.out, "a", newline="") as fh, Pool(args.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, rows in enumerate(pool.imap_unordered(run_cell, tasks), 1):
            w.writerows(rows)
            fh.flush()
            if i % 20 == 0:
                print(f"{i}/{len(tasks)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
