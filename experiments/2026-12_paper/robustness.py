"""Paper (RAS) robustness test: one disturbance at a time, evaluation only.

The matrix measured every controller on nominal dynamics (randomisation off).
A reviewer's first question is what happens when the robot is disturbed. This
script answers it without retraining anything: it re-runs the heading-hold
levels protocol (experiments/2026-12_t12/heading_hold.py: 0.5 m/s, 20 s,
seeds 1000 + episode, yaw-rate command = clip(0.5 x heading error, +-1)) with
the environment's own domain randomiser switched on for exactly one parameter,
pinned to one value. Everything else stays at the URDF's nominal value, and the
start pose is not randomised.

Disturbances (training ranges, for comparison: pushes up to 0.6 m/s every 8 s,
payload 0-2 kg at +-8 cm, friction 0.4-1.25, motor strength x0.9-1.1,
latency 0-2 control steps):

    nominal      nothing (same code path, randomiser on with pinned values)
    push05/10    base-velocity kick, uniform in +-0.5 / +-1.0 m/s in x and y, every 4 s
    load3/load5  3 / 5 kg on the trunk at its centre (22 / 36 % of the 13.7 kg robot)
    mu03/mu10    foot friction 0.3 (slippery) / 1.0 (high grip); nominal is 0.5
    motor08      every motor at 80 % strength
    lat2         actions delayed by 2 control steps (40 ms)

Terrains: flat, rough level 3, slope level 3, stairs level 1 (every controller
survives these when undisturbed). One CSV per run, written when all its cells are
done; runs that already have a CSV are skipped, so the script can be re-run as
new runs arrive.

    .venv/bin/python experiments/2026-12_paper/robustness.py --out-dir results/paper/robustness
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "2026-12_t12"))

import heading_hold as hh  # noqa: E402  (sets the scripts/ path and pins threads)
import pybullet as p  # noqa: E402

from evaluate import build_method  # noqa: E402
from exit_side import run_spec, side  # noqa: E402
from quadruped.envs.randomization import DomainRandomizer, RandomizationRanges  # noqa: E402

NOMINAL = RandomizationRanges.off()

# PyBullet recomputes a link's local inertia from its collision shape whenever
# changeDynamics sets its mass, so DomainRandomizer._apply, which always sets the
# trunk mass, also replaces the URDF's trunk inertia (0.0159, 0.0378, 0.0457) with
# the collision box's (0.0262, 0.0432, 0.0557) kg m^2, even at the nominal mass.
# The matrix evaluation ran with the randomiser off (URDF inertia), so without this
# patch the "nominal" row here would not be the paper's nominal. The patch puts the
# URDF inertia back after every _apply, scaled with the trunk-mass factor; a payload
# sits at the trunk's centre of mass and adds no inertia about it. Checked: with the
# patch, "nominal" reproduces results/matrix/eval_hold episode for episode.
_orig_apply = DomainRandomizer._apply


def _apply_keep_urdf_inertia(self) -> None:
    if not self.enabled:
        return
    rb = self.robot
    if not hasattr(self, "_urdf_inertia"):
        self._urdf_inertia = p.getDynamicsInfo(rb.body_id, -1,
                                               physicsClientId=rb.client)[2]
    _orig_apply(self)
    s = self.params.trunk_mass_scale
    p.changeDynamics(rb.body_id, -1,
                     localInertiaDiagonal=[s * v for v in self._urdf_inertia],
                     physicsClientId=rb.client)


DomainRandomizer._apply = _apply_keep_urdf_inertia


def _r(**kw) -> RandomizationRanges:
    return dataclasses.replace(NOMINAL, **kw)


PERTURBATIONS: dict[str, RandomizationRanges] = {
    "nominal": NOMINAL,
    "push05": _r(push_velocity=0.5, push_interval_s=4.0),
    "push10": _r(push_velocity=1.0, push_interval_s=4.0),
    "load3": _r(payload_kg=(3.0, 3.0)),
    "load5": _r(payload_kg=(5.0, 5.0)),
    "mu03": _r(foot_friction=(0.3, 0.3)),
    "mu10": _r(foot_friction=(1.0, 1.0)),
    "motor08": _r(motor_strength=(0.8, 0.8)),
    "lat2": _r(latency_steps=(2, 2)),
}
CELLS = [("flat", 0), ("rough", 3), ("slope", 3), ("stairs", 1)]
OUT_FIELDS = hh.OUT_FIELDS + ["perturbation"]
DEFAULT_CONDITIONS = ("stage_a", "stage_b_task", "e1_end_to_end")


def run_cell(task: dict) -> tuple[str, list[dict]]:
    gait = "auto" if task["method"] == "manager" else "trot"
    env_over = dict(task["env"], randomize=True,
                    randomization=PERTURBATIONS[task["perturbation"]])
    env, act = build_method(
        task["method"], run_dir=None if task["run"] is None else Path(task["run"]),
        manager_dir=None if task["manager"] is None else Path(task["manager"]),
        tag="last", gait=gait, terrain=task["terrain"], seconds=20.0,
        env_overrides=env_over,
        worker_dir=None if task["worker"] is None else Path(task["worker"]))
    worker = getattr(env, "worker_env", env)
    rows = []
    try:
        for ep in range(task["episodes"]):
            s, reason, sub = hh.run_episode_hold(env, act, seed=1000 + ep, vx=0.5,
                                                 level=task["level"], seconds=20.0,
                                                 gain=task["gain"])
            x, y, _ = p.getBasePositionAndOrientation(
                worker.robot.body_id, physicsClientId=worker.robot.client)[0]
            row = {"method": task["method"], "gait": gait, "terrain": task["terrain"],
                   "level": task["level"], "vx": 0.5, "episode": ep,
                   "fell": int(reason in ("low", "tilt", "contact")),
                   "termination_reason": reason, "perturbation": task["perturbation"]}
            for k in hh.METRIC_FIELDS:
                row[k] = s.get(k, float("nan"))
            row.update(sub)
            row.update(exit_side=side(reason, x, y, worker.terrain.bounds),
                       final_x=round(x, 3), final_y=round(y, 3),
                       final_yaw_deg=round(float(hh.np.degrees(hh.yaw_of(worker))), 1))
            rows.append(row)
    finally:
        env.close()
    return task["name"], rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--matrix", default="runs/matrix")
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS),
                    help="matrix conditions to test (all their seeds), plus the prior")
    ap.add_argument("--only", default=None, help="comma-separated run names (or 'prior')")
    ap.add_argument("--perturbations", default=",".join(PERTURBATIONS))
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--gain", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    conds = set(args.conditions.split(","))
    names = ["prior"] + sorted(
        q.name for q in Path(args.matrix).iterdir()
        if (q / "last_model.zip").is_file() and q.name.rsplit("_seed", 1)[0] in conds)
    if args.only:
        names = [n for n in names if n in args.only.split(",")]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = [n for n in names if not (args.out_dir / f"robust_{n}.csv").exists()]
    perts = args.perturbations.split(",")
    unknown = set(perts) - set(PERTURBATIONS)
    if unknown:
        raise SystemExit(f"unknown perturbation(s) {sorted(unknown)}")
    tasks = []
    for name in names:
        spec = run_spec(name, args.matrix)
        for pert in perts:
            for terrain, level in CELLS:
                tasks.append(dict(spec, name=name, terrain=terrain, level=level,
                                  perturbation=pert, episodes=args.episodes,
                                  gain=args.gain))
    print(f"{len(tasks)} cells from {len(names)} runs ({', '.join(names)}), "
          f"{args.workers} workers", flush=True)
    pending = {n: [] for n in names}
    left = {n: sum(t["name"] == n for t in tasks) for n in names}
    with Pool(args.workers) as pool:
        for name, rows in pool.imap_unordered(run_cell, tasks):
            pending[name] += rows
            left[name] -= 1
            if left[name] == 0:
                tmp = args.out_dir / f".robust_{name}.csv.part"
                with open(tmp, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=OUT_FIELDS)
                    w.writeheader()
                    w.writerows(sorted(pending.pop(name), key=lambda r: (
                        r["perturbation"], r["terrain"], r["level"], r["episode"])))
                tmp.rename(args.out_dir / f"robust_{name}.csv")
                print(f"done {name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
