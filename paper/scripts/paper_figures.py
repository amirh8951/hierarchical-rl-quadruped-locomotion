"""Figures for the paper, from the same tables as paper_stats.py (vector PDF + PNG preview).

    .venv/bin/python paper/scripts/paper_figures.py [--only terrain,stairs,...]

Style: Okabe-Ito colours (as in results/matrix/figures.py), seeds as dots, condition
mean as a bar, t-based 95 % interval as a line; no titles (captions carry them).
Widths are for the elsarticle preprint text block (about 6.3 in).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/figures"
GEN = ROOT / "paper/generated"
PER_SEED = ROOT / "results/matrix/per_seed.csv"
RUNS = ROOT / "runs/matrix"
W = 6.3  # inches

COLOR = {"prior": "#4d4d4d", "e1_worker_only": "#56B4E9", "stage_a": "#0072B2",
         "e1_end_to_end": "#CC79A7", "stage_b_task": "#D55E00", "stage_c": "#E69F00",
         "e2_no_curriculum": "#009E73", "e2_no_difficulty_curriculum": "#000000"}
LABEL = {"prior": "TG only", "e1_worker_only": "worker, fixed trot", "stage_a": "worker",
         "e1_end_to_end": "end-to-end (no TG)", "stage_b_task": "manager + worker",
         "stage_c": "manager + Stage C worker"}
TERRAINS = ["flat", "rough", "slope", "stairs", "steps", "stones"]
MATRIX_SEEDS = (0, 1, 2)

plt.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def ci(x) -> float:
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def seeds_and_mean(ax, x, ys, color, width=0.16, marker="o", label=None):
    ys = np.asarray([v for v in ys if np.isfinite(v)], dtype=float)
    if not len(ys):
        return
    jitter = np.linspace(-width * 0.45, width * 0.45, len(ys)) if len(ys) > 1 else [0.0]
    ax.scatter(x + np.asarray(jitter), ys, s=9, color=color, alpha=0.55, lw=0, zorder=3, marker=marker)
    m = ys.mean()
    ax.plot([x - width / 2, x + width / 2], [m, m], color=color, lw=2.0, zorder=4,
            solid_capstyle="butt", label=label)
    if len(ys) > 1:   # range of the seeds (t-intervals of 3 seeds overshoot physical bounds)
        ax.plot([x, x], [ys.min(), ys.max()], color=color, lw=0.9, zorder=4)


d = pd.read_csv(PER_SEED)
HOLD = ROOT / "results/matrix/eval_hold"


def hold_vals(cond, column, terrain=None, seeds=MATRIX_SEEDS, scale=1.0):
    """Per-seed episode means from the heading-hold sweep (manager rows / worker trot rows)."""
    out = []
    for sd in seeds:
        f = HOLD / f"levels_{cond}_seed{sd}.csv"
        if not f.exists():
            continue
        g = pd.read_csv(f)
        meth = "manager" if cond.startswith(("stage_b_task", "stage_c")) else "policy"
        g = g[g.method == meth]
        if meth == "policy":
            g = g[g.gait == "trot"]
        if terrain is not None:
            g = g[g.terrain == terrain]
        out.append(scale * g[column].mean())
    return np.array(out, dtype=float)


def vals(cond, metric, seeds=MATRIX_SEEDS):
    g = d[d.condition == cond]
    if cond != "prior" and seeds is not None:
        g = g[g.seed.isin(seeds)]
    return g[metric].to_numpy(dtype=float)


# ------------------------------------------------------------------ figures --
def fig_terrain():
    conds = ["prior", "e1_worker_only", "stage_a", "stage_b_task", "e1_end_to_end"]
    rows = [("hold_falls", "fall rate", (0, 1.02)), ("hold_crossed_fwd", "reached ahead", (0, 1.02)),
            ("hold_progress", "progress (m)", None)]
    fig, axes = plt.subplots(3, 1, figsize=(W, 5.0), sharex=True)
    step = 0.17
    for ax, (metric, ylab, ylim) in zip(axes, rows):
        for ti, t in enumerate(TERRAINS):
            col = f"{metric}_{t}" if metric != "hold_progress" else f"hold_progress_{t}"
            for ci_, c in enumerate(conds):
                x = ti + (ci_ - (len(conds) - 1) / 2) * step
                # the worker and the manager have five seeds (the main comparison); the rest three
                sd_ = None if c in ("stage_a", "stage_b_task") else MATRIX_SEEDS
                seeds_and_mean(ax, x, vals(c, col, seeds=sd_), COLOR[c], width=0.13,
                               label=LABEL[c] if (ti == 0 and ax is axes[0]) else None)
            if ti:
                ax.axvline(ti - 0.5, color="#d9d9d9", lw=0.5, zorder=0)
        ax.set_ylabel(ylab)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(axis="x", visible=False)
    axes[2].axhline(0, color="#999", lw=0.6)
    axes[2].set_xticks(range(len(TERRAINS)), TERRAINS)
    axes[2].set_xlim(-0.55, len(TERRAINS) - 0.45)
    fig.legend(loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03),
               handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "fig_terrain")


def fig_stairs():
    specs = [("stage_a", "w"), ("stage_b_task", "m")]
    frames = {c: pd.read_csv(GEN / f"stairs_levels_{c}.csv") for c, _ in specs
              if (GEN / f"stairs_levels_{c}.csv").exists()}
    if len(frames) < 2:
        print("skip stairs (run paper_stats.py first)")
        return
    rises = [5, 7, 9, 11, 13, 15]
    panels = [("fell", "fall rate"), ("ahead", "reached ahead"), ("final_x", "progress (m)"),
              ("speed_ok", "speed, no fall (m/s)")]
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.0))
    for ax, (k, ylab) in zip(axes, panels):
        for c, _ in specs:
            g = frames[c].copy()
            g["ahead"] = (g.exit_side == "+x").astype(float)
            g["final_x"] = g.final_x.clip(upper=5.0)
            g["speed_ok"] = g.mean_speed_ms.where(g.fell == 0)
            means = g.groupby("level")[k].mean()
            ax.plot([rises[i] for i in means.index], means.values, "-o", ms=3, lw=1.3,
                    color=COLOR[c], label=LABEL[c] if ax is axes[0] else None)
        ax.set_xticks(rises, [str(r) for r in rises], fontsize=6.8)
        ax.set_xlabel("stair rise (cm)")
        ax.set_ylabel(ylab)
        if k in ("fell", "ahead"):
            ax.set_ylim(-0.03, 1.03)
        if k == "final_x":
            ax.axhline(0, color="#999", lw=0.6)
    fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_stairs")


def fig_energy():
    worker = [("e3_energy_0x", 0), ("e3_energy_0p5x", 0.5), ("stage_a", 1), ("e3_energy_2x", 2),
              ("e3_energy_10x", 10), ("e3_energy_50x", 50)]
    manager = [("stage_b_task_energy0x", 0), ("stage_b_task", 1), ("stage_b_task_energy5x", 5),
               ("stage_b_task_energy20x", 20)]
    pos = {0: 0, 0.5: 1, 1: 2, 2: 3, 5: 4, 10: 5, 20: 6, 50: 7}
    ticks = ["0", "0.5", "1", "2", "5", "10", "20", "50"]
    fig = plt.figure(figsize=(W, 2.45))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.9, 1, 1, 1])
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    ax = axes[0]
    for series, c, lab in ((worker, COLOR["stage_a"], "in the worker's reward"),
                           (manager, COLOR["stage_b_task"], "in the manager's reward")):
        xs, ms = [], []
        for cond, w in series:
            y = vals(cond, "hold_cot")
            seeds_and_mean(ax, pos[w], y, c, width=0.45)
            xs.append(pos[w]); ms.append(np.nanmean(y))
        ax.plot(xs, ms, color=c, lw=0.9, alpha=0.8, label=lab)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_xlim(-0.6, 7.6)
    ax.set_ylim(0.9, 4.4)
    ax.legend(frameon=False, loc="upper right", fontsize=7.5, handlelength=1.2)
    ax.set_ylabel("cost of transport")
    ax.set_xlabel("energy weight (\u00d7 default)")
    mpos = {0: 0, 1: 1, 5: 2, 20: 3}
    getters = [(lambda c: hold_vals(c, "swing_height_m", "flat", scale=100), "manager swing height (cm)"),
               (lambda c: hold_vals(c, "frequency_hz", "flat"), "manager step freq. (Hz)"),
               (lambda c: vals(c, "hold_crossed_fwd_stairs"), "stairs reached ahead")]
    for ax_, (getter, ylab) in zip(axes[1:], getters):
        xs, ms = [], []
        for cond, w in manager:
            y = getter(cond)
            seeds_and_mean(ax_, mpos[w], y, COLOR["stage_b_task"], width=0.4)
            xs.append(mpos[w]); ms.append(np.nanmean(y))
        ax_.plot(xs, ms, color=COLOR["stage_b_task"], lw=0.9, alpha=0.8)
        ax_.set_ylabel(ylab)
        ax_.set_xticks(range(4), ["0", "1", "5", "20"])
        ax_.set_xlim(-0.5, 3.5)
        ax_.set_xlabel("manager weight")
    axes[3].set_ylim(-0.02, 0.6)
    fig.tight_layout(w_pad=0.9)
    save(fig, "fig_energy")


def fig_manager():
    seeds = sorted(d[d.condition == "stage_b_task"].seed.unique())
    panels = [("swing_height_m", 100, "swing height (cm)"), ("frequency_hz", 1, "step frequency (Hz)"),
              ("stride_x", 1, "stride scale"), ("body_height_delta_m", 100, "body height offset (cm)")]
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.9))
    markers = ["o", "s", "^", "D", "v"]
    for ax, (k, sc, ylab) in zip(axes, panels):
        per_seed = np.array([[hold_vals("stage_b_task", k, t, seeds=[sd], scale=sc)[0]
                              for t in TERRAINS] for sd in seeds])
        for si, row in enumerate(per_seed):
            ax.plot(range(len(TERRAINS)), row, color="#999999", lw=0.6, zorder=2,
                    marker=markers[si % len(markers)], ms=3, mfc="white", mec="#666666", mew=0.6,
                    label=f"seed {seeds[si]}" if ax is axes[0] else None)
        means = per_seed.mean(axis=0)
        for ti, m in enumerate(means):
            ax.plot([ti - 0.25, ti + 0.25], [m, m], color=COLOR["stage_b_task"], lw=2.0, zorder=4,
                    solid_capstyle="butt", label="mean" if (ax is axes[0] and ti == 0) else None)
        ax.set_xticks(range(len(TERRAINS)), TERRAINS, rotation=55, fontsize=6.8)
        ax.set_ylabel(ylab)
    axes[3].axhline(-5, color="#999", lw=0.6, ls="--")   # lower limit of the body-height range
    fig.legend(loc="upper center", ncol=len(seeds) + 1, frameon=False, bbox_to_anchor=(0.5, 1.07),
               fontsize=7, handlelength=1.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_manager")


def fig_robust():
    f = GEN / "robustness_per_seed.csv"
    if not f.exists():
        print("skip robust (run paper_stats.py after the robustness sweep)")
        return
    r = pd.read_csv(f)
    order = ["nominal", "push05", "push10", "load3", "load5", "mu03", "mu10", "motor08", "lat2"]
    names = {"nominal": "none", "push05": "push\n0.5 m/s", "push10": "push\n1.0 m/s", "load3": "load\n3 kg",
             "load5": "load\n5 kg", "mu03": "friction\n0.3", "mu10": "friction\n1.0",
             "motor08": "motors\n80 %", "lat2": "latency\n40 ms"}
    conds = [c for c in ["prior", "stage_a", "stage_b_task", "e1_end_to_end"] if c in set(r.cond)]
    order = [o for o in order if o in set(r.pert)]
    fig, axes = plt.subplots(3, 1, figsize=(W, 4.9), sharex=True)
    step = 0.19
    for ax, (k, ylab) in zip(axes, [("falls", "fall rate"), ("ahead", "reached ahead"),
                                   ("progress", "progress (m)")]):
        for pi_, pert in enumerate(order):
            for ci_, c in enumerate(conds):
                x = pi_ + (ci_ - (len(conds) - 1) / 2) * step
                y = r[(r.cond == c) & (r.pert == pert)][k].to_numpy()
                seeds_and_mean(ax, x, y, COLOR[c], width=0.15,
                               label=LABEL[c] if (pi_ == 0 and ax is axes[0]) else None)
            if pi_:
                ax.axvline(pi_ - 0.5, color="#d9d9d9", lw=0.5, zorder=0)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(-0.01, 0.30)
    axes[1].set_ylim(-0.02, 1.04)
    axes[2].set_xticks(range(len(order)), [names[o] for o in order], fontsize=7)
    axes[2].set_xlim(-0.55, len(order) - 0.45)
    fig.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig_robust")


def fig_curves():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from compare_runs import read_scalars
    except Exception as exc:
        print("skip curves:", exc)
        return
    conds = ["stage_a", "e1_end_to_end", "e1_worker_only"]
    tags = [("curriculum/difficulty_stage", "difficulty rung"),
            ("episode/fall_rate", "training fall rate")]
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.9))
    for c in conds:
        runs = [RUNS / f"{c}_seed{s}" for s in MATRIX_SEEDS if (RUNS / f"{c}_seed{s}").exists()]
        per = [read_scalars(r, [t for t, _ in tags]) for r in runs]
        for ax, (tag, ylab) in zip(axes[:2], tags):
            series = [p[tag] for p in per if tag in p and len(p[tag])]
            if not series:
                continue
            end = min(s[-1, 0] for s in series)
            grid = np.linspace(0, end, 300)
            ys = np.array([np.interp(grid, s[:, 0], s[:, 1]) for s in series])
            ax.plot(grid / 1e6, ys.mean(0), color=COLOR[c], lw=1.2, label=LABEL[c])
            ax.fill_between(grid / 1e6, ys.min(0), ys.max(0), color=COLOR[c], alpha=0.15, lw=0)
            ax.set_ylabel(ylab)
        # CoT from the per-episode training log, smoothed
        ax = axes[2]
        cots = []
        for r in runs:
            e = pd.read_csv(r / "episodes.csv", usecols=["step", "cost_of_transport"]).dropna()
            e = e[(e.cost_of_transport > 0) & (e.cost_of_transport < 30)]
            bins = np.linspace(0, e.step.max(), 60)
            idx = np.digitize(e.step, bins)
            m = e.groupby(idx).cost_of_transport.median()
            cots.append((bins[np.clip(m.index - 1, 0, len(bins) - 1)], m.values))
        if cots:
            end = min(x[-1] for x, _ in cots)
            grid = np.linspace(0, end, 200)
            ys = np.array([np.interp(grid, x, y) for x, y in cots])
            ax.plot(grid / 1e6, ys.mean(0), color=COLOR[c], lw=1.2)
            ax.fill_between(grid / 1e6, ys.min(0), ys.max(0), color=COLOR[c], alpha=0.15, lw=0)
    axes[2].set_ylabel("training CoT (median)")
    for ax in axes:
        ax.set_xlabel("control steps (millions)")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks([0, 1, 5, 15, 50], ["0", "1", "5", "15", "50"])
    axes[0].legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_curves")


FIGS = {"terrain": fig_terrain, "stairs": fig_stairs, "energy": fig_energy,
        "manager": fig_manager, "robust": fig_robust, "curves": fig_curves}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(FIGS))
    a = ap.parse_args()
    for k in a.only.split(","):
        FIGS[k]()
