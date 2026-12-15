"""Numbers from the training logs (TensorBoard) that the paper cites.

    .venv/bin/python paper/scripts/tb_stats.py      # -> paper/generated/tb_stats.csv

Per run, over the last 10 % of its training steps:
- energy_share: |mean episode reward from the energy term| / mean episode reward from linear
  velocity tracking (both as logged, i.e. weighted and after the penalty ramp). This makes the
  energy weights of the two levels comparable in the units each policy actually optimised.
And, per run, the control step at which the difficulty ladder first reached rung 6 (pace
available) and rung 7 (gallop available).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_runs import read_scalars  # noqa: E402

RUNS = ROOT / "runs/matrix"
CONDS = ["stage_a", "e3_energy_0x", "e3_energy_0p5x", "e3_energy_2x", "e3_energy_10x", "e3_energy_50x",
         "stage_b_task", "stage_b_task_energy0x", "stage_b_task_energy5x", "stage_b_task_energy20x",
         "e1_end_to_end", "e1_worker_only"]
TAGS = ["reward/energy", "reward/lin_vel_tracking", "curriculum/difficulty_stage"]


def first_step_at(series: np.ndarray, level: float) -> float:
    hit = np.nonzero(series[:, 1] >= level)[0]
    return float(series[hit[0], 0]) if len(hit) else float("nan")


def main() -> int:
    rows = []
    for cond in CONDS:
        for run in sorted(RUNS.glob(f"{cond}_seed[0-9]")):
            s = read_scalars(run, TAGS)
            if not all(t in s and len(s[t]) for t in TAGS[:2]):
                continue
            e, tr = s["reward/energy"], s["reward/lin_vel_tracking"]
            end = e[-1, 0]
            m_e = e[e[:, 0] >= 0.9 * end, 1].mean()
            m_t = tr[tr[:, 0] >= 0.9 * end, 1].mean()
            st = s.get("curriculum/difficulty_stage")
            rows.append(dict(condition=cond, seed=int(run.name.rsplit("seed", 1)[1]), steps=end,
                             energy_reward=m_e, tracking_reward=m_t,
                             energy_share=abs(m_e) / m_t if m_t else np.nan,
                             rung6_step=first_step_at(st, 6) if st is not None else np.nan,
                             rung7_step=first_step_at(st, 7) if st is not None else np.nan))
            print(f"{run.name:32s} share {rows[-1]['energy_share']:.3f}  rung6 {rows[-1]['rung6_step']/1e6:.2f} M",
                  flush=True)
    out = ROOT / "paper/generated/tb_stats.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
