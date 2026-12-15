"""Per-term episode reward on stairs: manager (stage_b) vs worker on fixed trot.

Run from the repo root: python results/stage_b/stairs_reward_terms.py results/stage_b/stairs_reward_terms.csv
"""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from quadruped.rl.factory import pin_threads
pin_threads(1)
import numpy as np
import pandas as pd
from evaluate import build_method, run_episode

WORKER_ONLY = ("residual_magnitude", "action_rate", "contact_schedule")

def cell(args):
    method, level = args
    env, act = build_method(method, run_dir=Path("runs/stage_a_v2_seed0"), manager_dir=Path("runs/stage_b_seed0"),
                            tag="last", gait="trot", terrain="stairs", seconds=20.0)
    worker = getattr(env, "worker_env", env)
    rows = []
    for ep in range(10):
        s, reason, _ = run_episode(env, act, seed=1000 + ep, vx=0.5, level=level, seconds=20.0)
        sums = {k: v for k, v in worker.rewards.episode_sums().items() if k not in WORKER_ONLY}
        rows.append(dict(method=method, level=level, ep=ep, reason=reason, steps=worker.step_count,
                         net=s.get("net_displacement_m"), **sums))
    env.close()
    return rows

if __name__ == "__main__":
    tasks = [(m, lv) for m in ("policy", "manager") for lv in (1, 3, 4, 5)]
    with Pool(8) as p:
        rows = [r for rs in p.map(cell, tasks) for r in rs]
    d = pd.DataFrame(rows)
    d.to_csv(sys.argv[1], index=False)
    terms = [c for c in d.columns if c not in ("method", "level", "ep", "reason", "steps", "net")]
    d["total"] = d[terms].sum(axis=1)
    g = d.groupby(["level", "method"])
    out = g[["net", "steps", "total"] + terms].mean()
    out = out.loc[:, (out.abs() > 0.005).any()]
    pd.set_option("display.width", 250)
    print(out.round(3).to_string())
    print(d.groupby(["level", "method"]).reason.value_counts().unstack().fillna(0).astype(int).to_string())
