"""Paper (RAS) review response: evaluation-only ablations of the manager. No retraining.

Every mode runs the heading-hold terrain sweep of experiments/2026-12_t12/heading_hold.py
(0.5 m/s, 20 s, seeds 1000 + episode, yaw-rate command = clip(0.5 x heading error, +-1),
all six terrains x six levels x 20 episodes), so its CSVs compare directly with
results/matrix/eval_hold/.

    record      run each manager over the non-stone cells (4 episodes per cell) and store the
                time-weighted mean of every subgoal field it chose -> mgr_subgoal_<run>.json
    fixedmgr    the worker of seed k with ONE fixed subgoal: the mean subgoal of the manager
                of seed k (stage_b_task). Asks whether the manager adds more than better
                constant gait parameters.
    fixedmgr20  the same with the mean subgoal of the 20x-energy manager of seed k. Asks
                whether those parameters alone give the low cost of transport.
    blind       the manager of seed k, but its 77-point look-ahead scan replaced by a flat
                plane at the median height of the true scan (its own ground level). Asks
                whether the manager uses the terrain preview.
    noisy       worker and manager of seed k with the training-time domain randomisation
                (full strength) and observation noise switched on. Asks whether the main
                comparison survives the training perturbations.

    .venv/bin/python experiments/2026-12_paper/ablations.py record
    .venv/bin/python experiments/2026-12_paper/ablations.py fixedmgr fixedmgr20 blind noisy

Outputs in results/paper/ablations/ (one CSV per mode and run, written when complete;
existing files are skipped).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "2026-12_t12"))

import heading_hold as hh  # noqa: E402  (also puts scripts/ on the path, pins threads)
import numpy as np  # noqa: E402
import pybullet as p  # noqa: E402

from evaluate import build_method  # noqa: E402
from exit_side import side  # noqa: E402
from quadruped.envs.randomization import RandomizationRanges  # noqa: E402
from quadruped.gait.gait_library import get_gait  # noqa: E402
from quadruped.gait.trajectory_generator import Subgoal  # noqa: E402

OUT = REPO_ROOT / "results/paper/ablations"
MATRIX = REPO_ROOT / "runs/matrix"
FIELDS = ["frequency", "swing_height", "stride_x", "stride_y", "body_height", "stance_width"]
CELLS_NO_STONES = [("flat", 0)] + [(t, lv) for t in ("rough", "slope", "stairs", "steps") for lv in range(6)]
CELLS_ALL = CELLS_NO_STONES + [("stones", lv) for lv in range(6)]
OUT_FIELDS = hh.OUT_FIELDS + ["mode"]


def worker_of(manager_run: Path) -> Path:
    from quadruped.rl.config import load_config
    w = Path(load_config(manager_run / "config.resolved.yaml").worker_run)
    return w if w.is_absolute() else REPO_ROOT / w


def subgoal_values(s) -> np.ndarray:
    return np.array([s.resolved_frequency(), s.resolved_swing_height(), s.stride_scale[0],
                     s.stride_scale[1], s.body_height, s.stance_width_offset])


# ------------------------------------------------------------------ record --
RECORD_SEED = 5000   # episode seeds for recording averages: disjoint from the test seeds 1000+
SCAN = slice(17, 94)  # MANAGER_DEFAULT: ... gait_one_hot [12:16], "base_height" [16], base_scan [17:94]
ELEV = 16             # the input named base_height: median ground elevation of the scan area


def record_cell(task: dict) -> tuple[str, str, np.ndarray, int, float, int]:
    env, act = build_method("manager", run_dir=Path(task["worker"]), manager_dir=Path(task["manager"]),
                            tag="last", gait="auto", terrain=task["terrain"], seconds=20.0)
    worker = env.worker_env
    sums, n = np.zeros(len(FIELDS)), 0
    scan_sum, scan_n = 0.0, 0
    try:
        for ep in range(task["episodes"]):
            obs, _ = env.reset(seed=RECORD_SEED + ep, options={"command": np.array([0.5, 0.0, 0.0]),
                                                         "rebuild_terrain": True,
                                                         "terrain_level": task["level"]})
            target = hh.yaw_of(worker)
            for _ in range(-(-int(20.0 * worker.control_freq) // env.decimation)):
                err = (target - hh.yaw_of(worker) + np.pi) % (2 * np.pi) - np.pi
                worker.commands._command[2] = float(np.clip(0.5 * err, -1.0, 1.0))
                before = worker.step_count
                obs, _, term, trunc, _ = env.step(act(obs))
                k = worker.step_count - before
                sums += k * subgoal_values(worker._subgoal)
                n += k
                if task["terrain"] == "flat":
                    scan_sum += float(np.mean(np.asarray(obs)[SCAN]))
                    scan_n += 1
                if term or trunc:
                    break
    finally:
        env.close()
    return task["name"], task["terrain"], sums, n, scan_sum, scan_n


def record(names: list[str], workers: int, episodes: int) -> None:
    tasks = []
    for name in names:
        if (OUT / f"mgr_subgoal_{name}.json").exists():
            continue
        m = MATRIX / name
        for terrain, level in CELLS_NO_STONES:
            tasks.append(dict(name=name, manager=str(m), worker=str(worker_of(m)), terrain=terrain,
                              level=level, episodes=episodes))
    if not tasks:
        return
    print(f"record: {len(tasks)} cells", flush=True)
    acc: dict = {}
    flat_scan: dict = {}
    with Pool(workers) as pool:
        for name, terrain, sums, n, ssum, sn in pool.imap_unordered(record_cell, tasks):
            if sn:
                fs = flat_scan.setdefault(name, [0.0, 0])
                fs[0] += ssum
                fs[1] += sn
            a = acc.setdefault(name, {"all": [np.zeros(len(FIELDS)), 0]})
            a["all"][0] += sums
            a["all"][1] += n
            t = a.setdefault(terrain, [np.zeros(len(FIELDS)), 0])
            t[0] += sums
            t[1] += n
    for name, a in acc.items():
        res = {k: dict(zip(FIELDS, (v[0] / max(v[1], 1)).round(5).tolist()), steps=int(v[1]))
               for k, v in a.items()}
        fs = flat_scan.get(name, [0.0, 0])
        res["flat_scan_obs"] = round(fs[0] / max(fs[1], 1), 6)
        res["record_seeds"] = f"{RECORD_SEED}..{RECORD_SEED + episodes - 1}"
        (OUT / f"mgr_subgoal_{name}.json").write_text(json.dumps(res, indent=1))
        print("recorded", name, res["all"], flush=True)


# -------------------------------------------------------------- evaluation --
class FlatScanAct:
    """Manager sees its scan flattened to the scan's median (spatial structure removed).

    The input named base_height (index 16) still carries the median ground elevation of the
    scanned area, and the flattened scan its median clearance, so this is NOT a blind manager.
    """

    def __init__(self, act):
        self.act = act

    def __call__(self, obs):
        o = np.array(obs, dtype=np.float64, copy=True)
        o[SCAN] = np.median(o[SCAN])
        return self.act(o.astype(np.float32))


class BlindAct:
    """Strictly blind manager: it always sees flat ground at elevation 0.

    The scan is held at the mean reading this manager observes on flat ground (recorded), and the
    elevation input at its flat-ground value, 0. Nothing in the observation depends on the terrain
    any more except through the robot's own motion.
    """

    def __init__(self, act, flat_scan_obs: float):
        self.act, self.c = act, float(flat_scan_obs)

    def __call__(self, obs):
        o = np.array(obs, dtype=np.float64, copy=True)
        o[SCAN] = self.c
        o[ELEV] = 0.0
        return self.act(o.astype(np.float32))


def run_cell(task: dict) -> tuple[str, list[dict]]:
    mode = task["mode"]
    env_over = {}
    if mode == "noisy":
        # training ranges at full strength, except the start heading: the robot must face +x
        env_over = dict(randomize=True, randomization=RandomizationRanges(init_yaw_noise=0.0),
                        obs_noise=True)
    if task["method"] == "manager":
        env, act = build_method("manager", run_dir=Path(task["worker"]), manager_dir=Path(task["manager"]),
                                tag="last", gait="auto", terrain=task["terrain"], seconds=20.0,
                                env_overrides=env_over)
        if mode in ("blind", "flatscan"):
            act = FlatScanAct(act)
        elif mode == "blindstrict":
            act = BlindAct(act, task["flat_scan_obs"])
        gait = "auto"
    else:
        env, act = build_method("policy", run_dir=Path(task["worker"]), manager_dir=None, tag="last",
                                gait="trot", terrain=task["terrain"], seconds=20.0, env_overrides=env_over)
        gait = "trot"
        if mode == "preset":
            from quadruped.rl.config import load_config as _lc  # noqa: F401
            env.external_subgoal = Subgoal(gait=get_gait("trot"), frequency=None, swing_height=None,
                                           stride_scale=(1.0, 1.0),
                                           body_height=env.rcfg.posture.foot_origin_depth,
                                           stance_width_offset=0.0)
            gait = "preset"
        elif task.get("subgoal"):
            sg = task["subgoal"]
            env.external_subgoal = Subgoal(
                gait=get_gait("trot"), frequency=sg["frequency"], swing_height=sg["swing_height"],
                stride_scale=(sg["stride_x"], sg["stride_y"]), body_height=sg["body_height"],
                stance_width_offset=sg["stance_width"])
            gait = "fixed"
    worker = getattr(env, "worker_env", env)
    rows = []
    try:
        for ep in range(task["episodes"]):
            s, reason, sub = hh.run_episode_hold(env, act, seed=1000 + ep, vx=0.5, level=task["level"],
                                                 seconds=20.0, gain=0.5)
            x, y, _ = p.getBasePositionAndOrientation(worker.robot.body_id,
                                                      physicsClientId=worker.robot.client)[0]
            row = {"method": task["method"], "gait": gait, "terrain": task["terrain"],
                   "level": task["level"], "vx": 0.5, "episode": ep,
                   "fell": int(reason in ("low", "tilt", "contact")),
                   "termination_reason": reason, "mode": mode}
            for k in hh.METRIC_FIELDS:
                row[k] = s.get(k, float("nan"))
            row.update(sub)
            row.update(exit_side=side(reason, x, y, worker.terrain.bounds), final_x=round(x, 3),
                       final_y=round(y, 3), final_yaw_deg=round(float(np.degrees(hh.yaw_of(worker))), 1))
            rows.append(row)
    finally:
        env.close()
    return task["key"], rows


SPEEDS = (0.2, 0.35, 0.5, 0.65, 0.8, 1.0)


def speed_cell(task: dict) -> tuple[str, list[dict]]:
    """The speed sweep of scripts/eval_sweep.py (flat, 20 s, seeds 1000 + episode, no heading hold)
    for the worker with one fixed subgoal (its manager's average choice)."""
    from evaluate import run_episode
    env, act = build_method("policy", run_dir=Path(task["worker"]), manager_dir=None, tag="last",
                            gait="trot", terrain="flat", seconds=20.0)
    sg = task["subgoal"]
    env.external_subgoal = Subgoal(
        gait=get_gait("trot"), frequency=sg["frequency"], swing_height=sg["swing_height"],
        stride_scale=(sg["stride_x"], sg["stride_y"]), body_height=sg["body_height"],
        stance_width_offset=sg["stance_width"])
    rows = []
    try:
        for ep in range(task["episodes"]):
            s, reason, sub = run_episode(env, act, seed=1000 + ep, vx=task["vx"], level=0, seconds=20.0)
            row = {"method": "policy", "gait": "fixed", "terrain": "flat", "level": 0, "vx": task["vx"],
                   "episode": ep, "fell": int(reason in ("low", "tilt", "contact")),
                   "termination_reason": reason, "mode": "fixedspeed"}
            for k in hh.METRIC_FIELDS:
                row[k] = s.get(k, float("nan"))
            row.update(sub)
            rows.append(row)
    finally:
        env.close()
    return task["key"], rows


def speed_tasks(seeds: list[int], episodes: int) -> list[dict]:
    tasks = []
    for k in seeds:
        wrk = MATRIX / f"stage_a_seed{k}"
        f = OUT / f"mgr_subgoal_stage_b_task_seed{k}.json"
        key = f"fixedmgr_stage_a_seed{k}"
        if not wrk.exists() or not f.exists() or (OUT / f"speed_{key}.csv").exists():
            continue
        sg = json.loads(f.read_text())["all"]
        for vx in SPEEDS:
            tasks.append(dict(key=key, worker=str(wrk), subgoal=sg, vx=vx, episodes=episodes))
    return tasks


def eval_tasks(modes: list[str], seeds: list[int], episodes: int) -> list[dict]:
    tasks = []
    for mode in modes:
        for k in seeds:
            mgr = MATRIX / f"stage_b_task_seed{k}"
            wrk = MATRIX / f"stage_a_seed{k}"
            jobs = []
            if mode in ("fixedmgr", "fixedmgr20"):
                src = mgr if mode == "fixedmgr" else MATRIX / f"stage_b_task_energy20x_seed{k}"
                f = OUT / f"mgr_subgoal_{src.name}.json"
                if not f.exists() or not wrk.exists():
                    print(f"skip {mode} seed {k}: no {f.name}")
                    continue
                sg = json.loads(f.read_text())["all"]
                jobs.append((f"{mode}_stage_a_seed{k}", dict(method="policy", worker=str(wrk), subgoal=sg)))
            elif mode in ("blind", "flatscan"):
                if mgr.exists():
                    jobs.append((f"flatscan_stage_b_task_seed{k}", dict(method="manager", manager=str(mgr),
                                                                       worker=str(worker_of(mgr)))))
            elif mode == "blindstrict":
                f = OUT / f"mgr_subgoal_{mgr.name}.json"
                if mgr.exists() and f.exists():
                    fso = json.loads(f.read_text()).get("flat_scan_obs")
                    if fso:
                        jobs.append((f"blindstrict_stage_b_task_seed{k}",
                                     dict(method="manager", manager=str(mgr), worker=str(worker_of(mgr)),
                                          flat_scan_obs=fso)))
            elif mode == "preset":
                if wrk.exists():
                    jobs.append((f"preset_stage_a_seed{k}", dict(method="policy", worker=str(wrk))))
            elif mode == "noisy":
                if wrk.exists():
                    jobs.append((f"noisy_stage_a_seed{k}", dict(method="policy", worker=str(wrk))))
                if mgr.exists():
                    jobs.append((f"noisy_stage_b_task_seed{k}", dict(method="manager", manager=str(mgr),
                                                                    worker=str(worker_of(mgr)))))
            for key, spec in jobs:
                if (OUT / f"levels_{key}.csv").exists():
                    continue
                for terrain, level in CELLS_ALL:
                    tasks.append(dict(spec, key=key, mode=mode, terrain=terrain, level=level,
                                      episodes=episodes))
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("modes", nargs="+", choices=["record", "fixedmgr", "fixedmgr20", "flatscan", "blindstrict",
                                                  "noisy", "preset", "fixedspeed"])
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--record-episodes", type=int, default=4)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    if "record" in a.modes:
        names = [f"{c}_seed{k}" for c in ("stage_b_task", "stage_b_task_energy20x") for k in seeds
                 if (MATRIX / f"{c}_seed{k}" / "last_model.zip").is_file()]
        record(names, a.workers, a.record_episodes)
    if "fixedspeed" in a.modes:
        st = speed_tasks(seeds, 10)
        if st:
            keys = sorted({t["key"] for t in st})
            pend = {k: [] for k in keys}
            left = {k: sum(t["key"] == k for t in st) for k in keys}
            print(f"speed: {len(st)} cells for {len(keys)} runs", flush=True)
            with Pool(a.workers) as pool:
                for key, rows in pool.imap_unordered(speed_cell, st):
                    pend[key] += rows
                    left[key] -= 1
                    if left[key] == 0:
                        with open(OUT / f"speed_{key}.csv", "w", newline="") as fh:
                            w = csv.DictWriter(fh, fieldnames=list(pend[key][0].keys()))
                            w.writeheader()
                            w.writerows(sorted(pend[key], key=lambda r: (r["vx"], r["episode"])))
                        print("done speed", key, flush=True)
    modes = [m for m in a.modes if m not in ("record", "fixedspeed")]
    tasks = eval_tasks(modes, seeds, a.episodes)
    if not tasks:
        return 0
    keys = sorted({t["key"] for t in tasks})
    print(f"{len(tasks)} cells for {len(keys)} runs: {', '.join(keys)}", flush=True)
    pending = {k: [] for k in keys}
    left = {k: sum(t["key"] == k for t in tasks) for k in keys}
    with Pool(a.workers) as pool:
        for key, rows in pool.imap_unordered(run_cell, tasks):
            pending[key] += rows
            left[key] -= 1
            if left[key] == 0:
                tmp = OUT / f".levels_{key}.csv.part"
                with open(tmp, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=OUT_FIELDS)
                    w.writeheader()
                    w.writerows(sorted(pending.pop(key), key=lambda r: (r["terrain"], r["level"], r["episode"])))
                tmp.rename(OUT / f"levels_{key}.csv")
                print("done", key, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
