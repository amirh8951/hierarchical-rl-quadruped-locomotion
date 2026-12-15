"""T12/T13: seed-level tables of the experiment matrix, from results/matrix/eval/.

    .venv/bin/python results/matrix/analyze.py            # tables -> results/matrix/*.csv

The unit is the seed (compare_runs.py's rule): each run is first reduced to
one number per metric (its mean over all evaluation episodes of that cell),
then a condition is the mean of its seeds with a t-based 95 % interval
(n = 3 -> t = 4.30; with fewer seeds finished, the interval is wider or absent).
Cost of transport and power use only the episodes that did not fall.

Conditions and what they are evaluated as: see scripts/eval_matrix.py.

"crossed" counts an episode that left the arena by any edge. The stairs climb
for x > 0 and descend for x < 0, so a robot that turns round and walks down
also counts. ``exit_side.csv`` (experiments/2026-12_t12/exit_side.py replays
the same episodes and records the edge) gives ``crossed_fwd``: left by the far
(+x) edge, the way the robot was facing at the start and was commanded to go.

``eval_hold/`` is the same levels sweep with a heading hold (the yaw-rate command
closes the loop on heading, experiments/2026-12_t12/heading_hold.py). Its columns
carry the prefix ``hold_``: falls, forward crossings, and ``progress_m``, how far
the robot got along +x (final x, at most the 5 m to the edge).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EVAL = HERE / "eval"
EXITS = HERE / "exit_side.csv"
HOLD = HERE / "eval_hold"
TERRAINS = ["flat", "rough", "slope", "stairs", "steps", "stones"]
T95 = {1: np.nan, 2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}

#: Display order and labels.
CONDITIONS = {
    "prior": "prior alone (E1 TG-only)",
    "e1_worker_only": "worker, fixed trot only (E1)",
    "stage_a": "worker (E1 reference)",
    "e1_end_to_end": "end-to-end, no TG (E1)",
    "stage_b_task": "manager + worker (main)",
    "stage_c": "manager + Stage C worker",
    "e2_no_curriculum": "no terrain curriculum (E2)",
    "e2_no_difficulty_curriculum": "no difficulty ladder (E2)",
    "e3_energy_0x": "worker energy 0x (E3)",
    "e3_energy_0p5x": "worker energy 0.5x (E3)",
    "e3_energy_2x": "worker energy 2x (E3)",
    "e3_energy_10x": "worker energy 10x (E3)",
    "e3_energy_50x": "worker energy 50x (E3)",
    "stage_b_task_energy0x": "manager energy 0x",
    "stage_b_task_energy5x": "manager energy 5x",
    "stage_b_task_energy20x": "manager energy 20x",
}
#: Energy weight (x default) of each energy-sweep condition.
WORKER_ENERGY = {"e3_energy_0x": 0, "e3_energy_0p5x": 0.5, "stage_a": 1, "e3_energy_2x": 2,
                 "e3_energy_10x": 10, "e3_energy_50x": 50}
MANAGER_ENERGY = {"stage_b_task_energy0x": 0, "stage_b_task": 1, "stage_b_task_energy5x": 5,
                  "stage_b_task_energy20x": 20}


def method_of(cond: str) -> str:
    if cond == "prior":
        return "baseline"
    return "manager" if cond.startswith(("stage_b_task", "stage_c")) else "policy"


def runs(kind: str) -> dict[str, list[tuple[int, Path]]]:
    """``{condition: [(seed, csv)]}`` for the finished evaluations of one sweep."""
    out: dict[str, list] = {}
    for f in sorted(EVAL.glob(f"{kind}_*.csv")):
        name = f.stem[len(kind) + 1:]
        if name == "prior":
            out.setdefault("prior", []).append((0, f))
            continue
        m = re.fullmatch(r"(.+)_seed(\d+)", name)
        if m:
            out.setdefault(m.group(1), []).append((int(m.group(2)), f))
    return out


def run_levels(csv: Path, cond: str) -> dict[str, float]:
    """One run's levels sweep reduced to one number per metric."""
    d = pd.read_csv(csv)
    d = d[d.method == method_of(cond)]
    if method_of(cond) != "manager":
        d = d[d.gait == "trot"]
    r: dict[str, float] = {}
    nb = d[d.terrain != "stones"]
    ok = nb[nb.fell == 0]
    r["falls"] = nb.fell.mean()
    r["crossed"] = (nb.termination_reason == "out_of_bounds").mean()
    r["rmse"] = nb.vel_tracking_rmse.mean()
    r["cot"] = ok.cost_of_transport.mean()
    r["power_w"] = ok.mean_power_w.mean()
    for t in TERRAINS:
        g = d[d.terrain == t]
        r[f"falls_{t}"] = g.fell.mean()
        r[f"crossed_{t}"] = (g.termination_reason == "out_of_bounds").mean()
        r[f"rmse_{t}"] = g.vel_tracking_rmse.mean()
        r[f"cot_{t}"] = g[g.fell == 0].cost_of_transport.mean()
    hard = d[(d.terrain == "stairs") & (d.level >= 3)]
    r["stairs_L3_5_net_m"] = hard.net_displacement_m.mean()
    # Straightness = net displacement / path length. The command is "forward, no turn" in the
    # robot's own frame and nothing holds the heading, so a policy with a yaw bias walks in a
    # circle: velocity tracking still looks fine, but it never reaches the edge ("crossed" = 0).
    flat = d[d.terrain == "flat"]
    r["straight_flat"] = (flat.net_displacement_m / flat.path_length_m.clip(lower=1e-6)).mean()
    if method_of(cond) == "manager":
        # What the manager asked for (episode means of its subgoals), per terrain.
        for t in TERRAINS:
            g = d[d.terrain == t]
            r[f"swing_cm_{t}"] = 100 * g.swing_height_m.mean()
            r[f"freq_hz_{t}"] = g.frequency_hz.mean()
            r[f"stride_x_{t}"] = g.stride_x.mean()
            r[f"body_dz_cm_{t}"] = 100 * g.body_height_delta_m.mean()
            r[f"trot_share_{t}"] = g.gait_trot.mean()
            r[f"switches_{t}"] = g.gait_switches.mean()
    return r


def run_speed(csv: Path, cond: str) -> dict[str, float]:
    """One run's speed sweep: the manager, or the worker's best fixed gait per speed and trot."""
    d = pd.read_csv(csv)
    d = d[d.method == method_of(cond)]
    r: dict[str, float] = {}
    if method_of(cond) == "manager":
        groups = {"": d}
    else:
        groups = {f"_{g}": d[d.gait == g] for g in sorted(d.gait.unique())}
    for suffix, g in groups.items():
        ok = g[g.fell == 0]
        r[f"speed_falls{suffix}"] = g.fell.mean()
        r[f"speed_rmse{suffix}"] = g.vel_tracking_rmse.mean()
        r[f"speed_cot{suffix}"] = ok.cost_of_transport.mean()
        r[f"speed_power_w{suffix}"] = ok.mean_power_w.mean()
        r[f"speed_straight{suffix}"] = (g.net_displacement_m / g.path_length_m.clip(lower=1e-6)).mean()
        for vx, h in ok.groupby("vx"):
            r[f"cot{suffix}@{vx:.2f}"] = h.cost_of_transport.mean()
    return r


def run_exits(ex: pd.DataFrame, name: str) -> dict[str, float]:
    """Forward crossings of one run: share of episodes that left by the +x edge."""
    d = ex[ex.run == name]
    if len(d) < 620:      # 20 flat + 5 terrains x 6 levels x 20: a replay still running
        return {}
    fwd = d.exit_side == "+x"
    out = d.termination_reason == "out_of_bounds"
    nb = d.terrain != "stones"
    r = {"crossed_fwd": fwd[nb].mean(),
         "wrong_way_share": (out[nb] & ~fwd[nb]).sum() / max(out[nb].sum(), 1)}
    for t in TERRAINS:
        r[f"crossed_fwd_{t}"] = fwd[d.terrain == t].mean()
    return r


def run_hold(csv: Path) -> dict[str, float]:
    """The heading-hold levels sweep of one run (its CSV holds only that run's method)."""
    d = pd.read_csv(csv)
    d = d.assign(progress=d.final_x.clip(upper=5.0), fwd=d.exit_side == "+x")
    nb = d[d.terrain != "stones"]
    ok = nb[nb.fell == 0]
    r = {"hold_falls": nb.fell.mean(), "hold_crossed_fwd": nb.fwd.mean(),
         "hold_progress_m": nb.progress.mean(), "hold_rmse": nb.vel_tracking_rmse.mean(),
         "hold_cot": ok.cost_of_transport.mean(),
         "hold_straight_flat": (lambda f: (f.net_displacement_m
                                           / f.path_length_m.clip(lower=1e-6)).mean())(
             d[d.terrain == "flat"])}
    for t in TERRAINS:
        g = d[d.terrain == t]
        r[f"hold_falls_{t}"] = g.fell.mean()
        r[f"hold_crossed_fwd_{t}"] = g.fwd.mean()
        r[f"hold_progress_{t}"] = g.progress.mean()
    hard = d[(d.terrain == "stairs") & (d.level >= 3)]
    r["hold_stairs_L3_5_progress_m"] = hard.progress.mean()
    r["hold_stairs_L3_5_falls"] = hard.fell.mean()
    return r


def per_seed() -> pd.DataFrame:
    rows = []
    lv, sp = runs("levels"), runs("speed")
    ex = pd.read_csv(EXITS) if EXITS.exists() else pd.DataFrame(columns=["run"])
    for cond in sorted(set(lv) | set(sp)):
        seeds = {s for s, _ in lv.get(cond, [])} | {s for s, _ in sp.get(cond, [])}
        for seed in sorted(seeds):
            row = {"condition": cond, "seed": seed}
            for s, f in lv.get(cond, []):
                if s == seed:
                    row.update(run_levels(f, cond))
            for s, f in sp.get(cond, []):
                if s == seed:
                    row.update(run_speed(f, cond))
            name = "prior" if cond == "prior" else f"{cond}_seed{seed}"
            row.update(run_exits(ex, name))
            if (HOLD / f"levels_{name}.csv").exists():
                row.update(run_hold(HOLD / f"levels_{name}.csv"))
            rows.append(row)
    return pd.DataFrame(rows)


def per_condition(seeds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [c for c in seeds.columns if c not in ("condition", "seed")]
    for cond, g in seeds.groupby("condition"):
        n = len(g)
        row = {"condition": cond, "label": CONDITIONS.get(cond, cond), "seeds": n}
        for m in metrics:
            x = g[m].dropna().to_numpy()
            mean = x.mean() if len(x) else np.nan
            half = T95.get(len(x), np.nan) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
            row[m], row[f"{m}_ci"] = mean, half
        rows.append(row)
    order = {c: i for i, c in enumerate(CONDITIONS)}
    return pd.DataFrame(rows).sort_values("condition", key=lambda s: s.map(order).fillna(99))


def main() -> int:
    seeds = per_seed()
    if seeds.empty:
        print("no evaluations in", EVAL)
        return 1
    seeds.to_csv(HERE / "per_seed.csv", index=False, float_format="%.4f")
    cond = per_condition(seeds)
    cond.to_csv(HERE / "per_condition.csv", index=False, float_format="%.4f")
    cols = ["label", "seeds", "falls", "falls_ci", "crossed", "crossed_ci", "crossed_fwd", "rmse", "rmse_ci",
            "cot", "cot_ci", "power_w", "straight_flat"]
    pd.set_option("display.width", 220)
    print(cond[[c for c in cols if c in cond]].round(3).to_string(index=False))
    hold = ["label", "seeds", "hold_falls", "hold_crossed_fwd", "hold_crossed_fwd_ci",
            "hold_progress_m", "hold_crossed_fwd_stairs", "hold_stairs_L3_5_progress_m",
            "hold_rmse", "hold_cot"]
    if "hold_falls" in cond:
        print("\nwith heading hold (eval_hold/):")
        print(cond[[c for c in hold if c in cond]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
