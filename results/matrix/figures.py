"""T13: thesis figures of the T12 experiment matrix (300 dpi PNG + PDF).

    .venv/bin/python results/matrix/analyze.py     # first: per_seed.csv
    .venv/bin/python results/matrix/figures.py     # -> results/matrix/figures/

Reads ``per_seed.csv`` and, for the curriculum curves, the TensorBoard logs in
``runs/matrix/`` (read-only). Works on a partial matrix: conditions without a
finished seed are left out of a panel, and a figure with nothing to show is
skipped. Every panel shows each seed as a dot and the seed mean with its
t-based 95 % interval, drawn once a condition has 3 seeds (analyze.py's rule:
the seed is the unit).

Colours: Okabe-Ito, one fixed colour per condition in every figure; the two
energy sweeps use one sequential hue each (darker = heavier energy weight).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze import MANAGER_ENERGY, T95, TERRAINS, WORKER_ENERGY  # noqa: E402

OUT = HERE / "figures"
RUNS = ROOT / "runs" / "matrix"
SPEEDS = [0.2, 0.35, 0.5, 0.65, 0.8, 1.0]

LABEL = {
    "prior": "TG only (prior)",
    "e1_worker_only": "worker, fixed trot",
    "stage_a": "worker (Stage A)",
    "e1_end_to_end": "end-to-end, no TG",
    "stage_b_task": "manager + worker (Stage B)",
    "stage_c": "manager + Stage C worker",
    "e2_no_curriculum": "no terrain curriculum",
    "e2_no_difficulty_curriculum": "no difficulty ladder",
}
COLOR = {
    "prior": "#4d4d4d",
    "e1_worker_only": "#56B4E9",
    "stage_a": "#0072B2",
    "e1_end_to_end": "#CC79A7",
    "stage_b_task": "#D55E00",
    "stage_c": "#E69F00",
    "e2_no_curriculum": "#009E73",
    "e2_no_difficulty_curriculum": "#000000",
}
BLUES = ["#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]
REDS = ["#fcbba1", "#fb6a4a", "#cb181d", "#67000d"]
TERRAIN_LABEL = {"flat": "flat", "rough": "rough", "slope": "slope", "steps": "steps",
                 "stairs": "stairs", "stones": "stones"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def mean_ci(x) -> tuple[float, float]:
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if not len(x):
        return np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), np.nan
    return float(x.mean()), float(T95.get(len(x), 2.0) * x.std(ddof=1) / np.sqrt(len(x)))


def values(ps: pd.DataFrame, cond: str, col: str) -> np.ndarray:
    if col not in ps:
        return np.array([])
    return ps.loc[ps.condition == cond, col].dropna().to_numpy(dtype=float)


def have(ps: pd.DataFrame, conds) -> list[str]:
    return [c for c in conds if (ps.condition == c).any()]


def seeds_and_mean(ax, x: float, v: np.ndarray, color: str, width: float = 0.18) -> None:
    """Seed dots, a mean tick and (from 3 seeds) its 95 % interval at position x."""
    if not len(v):
        return
    jitter = np.linspace(-width / 3, width / 3, len(v)) if len(v) > 1 else [0.0]
    ax.scatter(x + np.asarray(jitter), v, s=14, color=color, alpha=0.55, lw=0, zorder=3)
    m, h = mean_ci(v)
    ax.plot([x - width / 2, x + width / 2], [m, m], color=color, lw=2.2, zorder=4,
            solid_capstyle="round")
    if np.isfinite(h) and len(v) >= 3:   # a 2-seed t interval (t = 12.7) says only "unknown"
        ax.plot([x, x], [m - h, m + h], color=color, lw=1.0, zorder=4)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ------------------------------------------------------------------ figures --
#: Per-terrain panels. "crossed_fwd" (left by the far edge) replaced "crossed" (any
#: edge), which counted robots that turned round or drifted out by the side.
OPEN = [("falls", "fall rate"), ("crossed_fwd", "reached the edge ahead"),
        ("rmse", "velocity tracking RMSE (m/s)")]
HOLD = [("hold_falls", "fall rate"), ("hold_crossed_fwd", "reached the edge ahead"),
        ("hold_progress", "progress along the\ncommand (m, edge at 5)")]


def by_terrain(ps: pd.DataFrame, conds, name: str, title: str, metrics=OPEN,
               note: str = "no heading hold") -> None:
    """Falls, crossing and tracking (or progress) per terrain, one colour per condition."""
    conds = [c for c in have(ps, conds) if len(values(ps, c, f"{metrics[0][0]}_flat"))]
    if len(conds) < 2:
        return
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.4), sharex=True)
    n = len(conds)
    step = min(0.8 / n, 0.2)
    for ax, (m, ylabel) in zip(axes, metrics):
        for i, c in enumerate(conds):
            for j, t in enumerate(TERRAINS):
                seeds_and_mean(ax, j + (i - (n - 1) / 2) * step, values(ps, c, f"{m}_{t}"),
                               COLOR.get(c, "#444"), width=step * 0.8)
        ax.set_ylabel(ylabel)
        if "falls" in m or "crossed" in m:
            ax.set_ylim(-0.04, 1.04)
        if "progress" in m:
            ax.axhline(0, color="#999", lw=0.8, zorder=1)
            ax.set_ylim(min(ax.get_ylim()[0], -0.5), 5.3)
        ax.set_xticks(range(len(TERRAINS)), [TERRAIN_LABEL[t] for t in TERRAINS])
        for j in range(1, len(TERRAINS)):
            ax.axvline(j - 0.5, color="#d0d0d0", lw=0.6, zorder=1)
        ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([], [], color=COLOR.get(c, "#444"), lw=2.2,
                          label=f"{LABEL.get(c, c)} (n={len(values(ps, c, metrics[0][0]))})")
               for c in conds]
    # Below the plot: inside it, wide intervals (e.g. end-to-end stairs falls) ran through the labels.
    axes[-1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False)
    axes[0].set_title(title, loc="left")
    axes[-1].set_xlabel(f"terrain (all six levels pooled; 20 episodes per level, 0.5 m/s; {note})")
    save(fig, name)


def sweep(ps: pd.DataFrame, weights: dict[str, float], ramp, name: str, title: str,
          extra: list[tuple[str, str]] = ()) -> None:
    """Energy-weight sweep: one panel per metric, x = weight (x default)."""
    conds = [c for c in sorted(weights, key=weights.get) if (ps.condition == c).any()]
    if len(conds) < 2:
        return
    metrics = [("cot", "cost of transport\n(levels, no stones, no falls)"),
               ("rmse", "tracking RMSE (m/s)"), ("falls", "fall rate (no stones)"),
               ("crossed_fwd", "reached the edge ahead")] + list(extra)
    cols = 3 if len(metrics) > 4 else 2
    rows = int(np.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.6 * rows), squeeze=False)
    order = sorted(weights, key=weights.get)
    for ax, (m, ylabel) in zip(axes.flat, metrics):
        xs, ms = [], []
        for c in conds:
            x = order.index(c)
            v = values(ps, c, m)
            seeds_and_mean(ax, x, v, ramp[min(x, len(ramp) - 1)], width=0.3)
            if len(v):
                xs.append(x)
                ms.append(mean_ci(v)[0])
        ax.plot(xs, ms, color="#555", lw=0.8, zorder=2)
        ax.set_xticks(range(len(order)), [f"{weights[c]:g}x" for c in order])
        if m in ("falls", "crossed_fwd", "straight_flat"):
            ax.set_ylim(-0.04, 1.04)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(metrics):]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.supxlabel("energy weight (x the default 2e-4)", fontsize=9)
    fig.tight_layout()
    save(fig, name)


def energy_vs_speed(ps: pd.DataFrame) -> None:
    """Cost of transport against commanded speed on flat ground (speed sweep)."""
    lines = []
    if (ps.condition == "prior").any():
        lines.append(("prior", "cot_trot@{:.2f}", "TG only, trot", COLOR["prior"], "--"))
    if (ps.condition == "stage_a").any():
        lines.append(("stage_a", "cot_trot@{:.2f}", "worker, trot", COLOR["stage_a"], "--"))
        lines.append(("stage_a", "best", "worker, cheapest fixed gait", COLOR["stage_a"], "-"))
    if (ps.condition == "stage_b_task").any():
        lines.append(("stage_b_task", "cot@{:.2f}", "manager + worker", COLOR["stage_b_task"], "-"))
    if len(lines) < 2:
        return
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for cond, pat, label, color, ls in lines:
        means, halves = [], []
        for vx in SPEEDS:
            if pat == "best":
                g = ps[ps.condition == cond]
                cols = [c for c in g.columns if c.startswith("cot_") and c.endswith(f"@{vx:.2f}")]
                v = g[cols].min(axis=1, skipna=True).dropna().to_numpy() if cols else np.array([])
            else:
                v = values(ps, cond, pat.format(vx))
            m, h = mean_ci(v)
            means.append(m)
            halves.append(h)
        means, halves = np.array(means), np.array(halves)
        ax.plot(SPEEDS, means, ls, color=color, lw=1.8, marker="o", ms=4, label=label)
        ok = np.isfinite(halves)
        if ok.any():
            ax.fill_between(np.array(SPEEDS)[ok], (means - halves)[ok], (means + halves)[ok],
                            color=color, alpha=0.15, lw=0)
    ax.set_xlabel("commanded forward speed (m/s), flat ground")
    ax.set_ylabel("cost of transport")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    ax.set_title("Energy against speed (falls excluded; band = 95 % CI over seeds)", loc="left")
    save(fig, "energy_vs_speed_seeds")


def manager_params(ps: pd.DataFrame) -> None:
    """What the managers ask for on each terrain, by energy weight."""
    conds = [c for c in sorted(MANAGER_ENERGY, key=MANAGER_ENERGY.get) if (ps.condition == c).any()]
    if not conds:
        return
    params = [("swing_cm", "swing height (cm)"), ("freq_hz", "step frequency (Hz)"),
              ("stride_x", "stride scale (x nominal)")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    order = sorted(MANAGER_ENERGY, key=MANAGER_ENERGY.get)
    n = len(conds)
    step = min(0.8 / max(n, 1), 0.2)
    for ax, (p, ylabel) in zip(axes, params):
        for c in conds:
            i = order.index(c)
            color = REDS[min(i, len(REDS) - 1)]
            k = conds.index(c)
            for j, t in enumerate(TERRAINS):
                seeds_and_mean(ax, j + (k - (n - 1) / 2) * step, values(ps, c, f"{p}_{t}"),
                               color, width=step * 0.8)
        ax.set_xticks(range(len(TERRAINS)), [TERRAIN_LABEL[t] for t in TERRAINS], rotation=30)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([], [], color=REDS[min(order.index(c), len(REDS) - 1)], lw=2.2,
                          label=f"manager energy {MANAGER_ENERGY[c]:g}x") for c in conds]
    axes[0].legend(handles=handles, frameon=False, loc="best")
    fig.suptitle("Subgoals the manager chooses, per terrain (episode means; every manager picks trot)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, "manager_subgoals")


def curves(conds, name: str, title: str) -> None:
    """Training curves (mean line, min-max band over seeds) from TensorBoard."""
    try:
        from compare_runs import read_scalars
    except Exception as exc:  # tensorboard missing
        print("skip curves:", exc)
        return
    tags = [("curriculum/difficulty_stage", "difficulty rung (0-12)"),
            ("curriculum/terrain_level", "mean terrain level (0-5)"),
            ("episode/fall_rate", "training fall rate")]
    data = {}
    for c in conds:
        runs = sorted(RUNS.glob(f"{c}_seed[0-9]"))
        if runs:
            data[c] = [read_scalars(r, [t for t, _ in tags]) for r in runs]
    if len(data) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for ax, (tag, ylabel) in zip(axes, tags):
        for c, per_run in data.items():
            series = [s[tag] for s in per_run if tag in s and len(s[tag])]
            if not series:
                continue
            end = min(s[-1, 0] for s in series)
            grid = np.linspace(0, end, 200)
            ys = np.array([np.interp(grid, s[:, 0], s[:, 1]) for s in series])
            color = COLOR.get(c, "#444")
            ax.plot(grid / 1e6, ys.mean(0), color=color, lw=1.6,
                    label=f"{LABEL.get(c, c)} (n={len(series)})")
            if len(series) > 1:
                ax.fill_between(grid / 1e6, ys.min(0), ys.max(0), color=color, alpha=0.15, lw=0)
        ax.set_xlabel("training steps (M)")
        ax.set_ylabel(ylabel)
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, name)


def main() -> int:
    f = HERE / "per_seed.csv"
    if not f.exists():
        print("run analyze.py first")
        return 1
    ps = pd.read_csv(f)
    by_terrain(ps, ["prior", "e1_worker_only", "stage_a", "e1_end_to_end", "stage_b_task"],
               "e1_by_terrain", "E1: what each layer adds")
    by_terrain(ps, ["stage_a", "stage_b_task", "stage_c"], "stage_b_vs_c",
               "Stage B (worker frozen) vs Stage C (worker fine-tuned under the manager)")
    by_terrain(ps, ["stage_a", "e2_no_curriculum", "e2_no_difficulty_curriculum"],
               "e2_by_terrain", "E2: training without the curricula, evaluated on the same levels")
    hold = dict(metrics=HOLD, note="heading hold")
    by_terrain(ps, ["prior", "e1_worker_only", "stage_a", "e1_end_to_end", "stage_b_task"],
               "e1_by_terrain_hold", "E1 with a heading hold: what each layer adds", **hold)
    by_terrain(ps, ["stage_a", "stage_b_task", "stage_c"], "stage_b_vs_c_hold",
               "Stage B vs Stage C, with a heading hold", **hold)
    by_terrain(ps, ["stage_a", "e2_no_curriculum", "e2_no_difficulty_curriculum"],
               "e2_by_terrain_hold", "E2 with a heading hold", **hold)
    sweep(ps, WORKER_ENERGY, BLUES, "e3_worker_energy",
          "E3: worker energy weight (worker alone, trot)",
          extra=[("speed_cot_trot", "cost of transport\n(flat speed sweep, trot)"),
                 ("straight_flat", "straightness on flat\n(net / path length)")])
    sweep(ps, MANAGER_ENERGY, REDS, "manager_energy",
          "Manager energy weight (over the frozen Stage A worker of the same seed)",
          extra=[("swing_cm_flat", "swing height on flat (cm)"),
                 ("swing_cm_stairs", "swing height on stairs (cm)")])
    energy_vs_speed(ps)
    manager_params(ps)
    curves(["stage_a", "e2_no_curriculum", "e2_no_difficulty_curriculum"], "e2_curves",
           "E2: curriculum progress during training")
    curves(["stage_a", "e1_worker_only", "e1_end_to_end"], "e1_curves",
           "E1: training progress, residual vs end-to-end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
