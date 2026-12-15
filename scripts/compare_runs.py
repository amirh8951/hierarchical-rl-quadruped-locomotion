"""Compare finished runs: training curves across seeds, and evaluation CSVs.

Two jobs, both read-only on ``runs/``:

    # 1. Training curves. Runs are grouped by condition: "stage_a_seed0",
    #    "stage_a_seed1" ... -> condition "stage_a". Mean line, min-max band.
    python scripts/compare_runs.py curves runs/stage_a_seed* runs/e3_energy_0x_seed* \
        --out results/curves

    # 2. Evaluation tables from scripts/eval_sweep.py CSVs. The label of each
    #    CSV is its file name unless --labels is given (same order).
    python scripts/compare_runs.py eval results/eval/levels_*.csv --out results/eval_summary.csv

Why a separate script: ``evaluate.py`` and ``eval_sweep.py`` measure ONE policy.
A thesis claim is about a CONDITION, and a condition is several seeds. The unit
of comparison is the seed, not the episode: 3 seeds x 20 episodes is 3
independent samples of "what this training recipe produces", not 60.

Needs pandas and matplotlib (``pip install -r requirements-analysis.txt``).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

#: The panels that decide whether a run worked, in reading order. See
#: docs/handoff/TRAINING_GUIDE.md section 6 for what healthy looks like.
DEFAULT_TAGS = [
    "curriculum/difficulty_stage",
    "curriculum/command_factor",       # since T5; absent in v1 runs
    "curriculum/reward_scale",         # since T7
    "curriculum/terrain_level",
    "episode/fall_rate",
    "rollout/ep_len_mean",
    "episode/vel_tracking_rmse",
    "episode/cost_of_transport",
    "train/approx_kl",
    "train/learning_rate_adaptive",
]


def condition_of(run_dir: Path) -> tuple[str, int | None]:
    m = re.match(r"(.+)_seed(\d+)$", run_dir.name)
    return (m.group(1), int(m.group(2))) if m else (run_dir.name, None)


def read_scalars(run_dir: Path, tags: list[str]) -> dict[str, np.ndarray]:
    """{tag: array of (step, value)} from every event file of one run.

    A resumed run writes a second event file (``tb/ppo_2``...). They are merged
    and de-duplicated by step, keeping the later write.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    files = sorted((run_dir / "tb").rglob("events.out.tfevents.*"))
    merged: dict[str, dict[int, float]] = {t: {} for t in tags}
    for f in files:
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
        acc.Reload()
        have = set(acc.Tags().get("scalars", []))
        for t in tags:
            if t in have:
                for ev in acc.Scalars(t):
                    merged[t][int(ev.step)] = float(ev.value)
    return {t: np.array(sorted(v.items()), dtype=float).reshape(-1, 2)
            for t, v in merged.items() if v}


def smooth(y: np.ndarray, frac: float = 0.02) -> np.ndarray:
    k = max(int(len(y) * frac), 1)
    if k <= 1:
        return y
    kernel = np.ones(k) / k
    pad = np.pad(y, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, kernel, mode="valid")


def cmd_curves(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    runs = [Path(r) for r in args.runs if (Path(r) / "tb").is_dir()]
    if not runs:
        print("no run directories with a tb/ folder were given", file=sys.stderr)
        return 1
    tags = args.tags or DEFAULT_TAGS
    args.out.mkdir(parents=True, exist_ok=True)

    data: dict[str, dict[int | None, dict[str, np.ndarray]]] = {}
    for r in runs:
        cond, seed = condition_of(r)
        data.setdefault(cond, {})[seed] = read_scalars(r, tags)
        print(f"read {r}  ->  condition={cond} seed={seed}")

    # ---- final-window summary: mean of the last `--final` fraction of each curve
    rows = []
    for cond, seeds in data.items():
        for seed, curves in seeds.items():
            row = {"condition": cond, "seed": seed}
            for t, arr in curves.items():
                n = max(int(len(arr) * args.final), 1)
                row[t] = float(np.nanmean(arr[-n:, 1]))
                row["steps"] = max(row.get("steps", 0), int(arr[-1, 0]))
            rows.append(row)
    per_run = pd.DataFrame(rows).sort_values(["condition", "seed"])
    per_run.to_csv(args.out / "final_per_run.csv", index=False)
    value_cols = [c for c in per_run.columns if c not in ("condition", "seed")]
    agg = per_run.groupby("condition")[value_cols].agg(["mean", "std", "count"])
    agg.to_csv(args.out / "final_per_condition.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 50,
                           "display.float_format", "{:.4g}".format):
        print(f"\nfinal {args.final:.0%} of each curve, mean over seeds (std in final_per_condition.csv):")
        print(per_run.groupby("condition")[value_cols].mean().T.to_string())

    # ---- figure: one panel per tag, one colour per condition
    cols = 2
    rows_n = math.ceil(len(tags) / cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(12, 3.2 * rows_n), squeeze=False)
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, t in enumerate(tags):
        ax = axes[i // cols][i % cols]
        for j, (cond, seeds) in enumerate(sorted(data.items())):
            curves = [c[t] for c in seeds.values() if t in c and len(c[t])]
            if not curves:
                continue
            hi = min(c[-1, 0] for c in curves)
            grid = np.linspace(0, hi, 300)
            ys = np.array([np.interp(grid, c[:, 0], smooth(c[:, 1])) for c in curves])
            col = colours[j % len(colours)]
            ax.plot(grid / 1e6, ys.mean(0), color=col, lw=1.6,
                    label=f"{cond} (n={len(curves)})")
            if len(curves) > 1:
                ax.fill_between(grid / 1e6, ys.min(0), ys.max(0), color=col, alpha=0.18)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("steps (M)")
        ax.grid(alpha=0.3)
        if t == "train/approx_kl":
            ax.axhline(0.02, color="k", ls=":", lw=1)
    for k in range(len(tags), rows_n * cols):
        axes[k // cols][k % cols].axis("off")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "curves.png", dpi=130)
    print(f"\nwrote {args.out / 'curves.png'}, final_per_run.csv, final_per_condition.csv")
    return 0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion; sane at 0/n and n/n, unlike +-2 SE."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(c - h, 0.0), min(c + h, 1.0))


def cmd_eval(args) -> int:
    import pandas as pd

    labels = args.labels or [Path(f).stem for f in args.csvs]
    if len(labels) != len(args.csvs):
        print("--labels must have one entry per CSV", file=sys.stderr)
        return 1
    frames = []
    for f, lab in zip(args.csvs, labels):
        df = pd.read_csv(f)
        df.insert(0, "label", lab)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    keys = ["label", "method", "gait", "terrain", "level", "vx"]
    rows = []
    for key, g in df.groupby(keys):
        k, n = int(g["fell"].sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append(dict(zip(keys, key), n=n, fall=k / n, fall_lo=lo, fall_hi=hi,
                         speed=g["mean_speed_ms"].mean(),
                         rmse=g["vel_tracking_rmse"].mean(),
                         rmse_sd=g["vel_tracking_rmse"].std(),
                         cot_median=g["cost_of_transport"].median(),
                         duration=g["duration_s"].mean()))
    out = pd.DataFrame(rows).round(4)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index=False)
        print(f"wrote {args.out}")
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(out.to_string(index=False))

    # ---- condition level: labels like "stage_a_seed1" are grouped into
    #      "stage_a", and the SEED is the unit -- each seed contributes one
    #      number per cell (its episode mean), and the CI is over those numbers.
    out["condition"] = [condition_of(Path(str(lab)))[0] for lab in out["label"]]
    if out.groupby("condition")["label"].nunique().max() > 1:
        from scipy import stats

        ckeys = ["condition", "method", "gait", "terrain", "level", "vx"]
        crows = []
        for key, g in out.groupby(ckeys):
            row = dict(zip(ckeys, key), n_seeds=len(g))
            for metric in ("fall", "speed", "rmse", "cot_median"):
                vals = g[metric].dropna().to_numpy()
                m = float(np.mean(vals)) if len(vals) else float("nan")
                half = (float(stats.t.ppf(0.975, len(vals) - 1) * np.std(vals, ddof=1)
                              / math.sqrt(len(vals))) if len(vals) > 1 else float("nan"))
                row[metric] = m
                row[f"{metric}_ci95"] = half
            crows.append(row)
        cond = pd.DataFrame(crows).round(4)
        if args.out:
            cpath = args.out.with_name(args.out.stem + "_by_condition.csv")
            cond.to_csv(cpath, index=False)
            print(f"\nwrote {cpath}")
        with pd.option_context("display.width", 220, "display.max_rows", 400):
            print("\nper condition, seeds as the unit (value = mean over seeds, ci95 = half-width):")
            print(cond.to_string(index=False))
    return 0


#: Gait colours, fixed per gait (never by rank), checked for colour-blind
#: separation between neighbouring stack segments.
GAIT_COLOURS = {"walk": "#257de0", "trot": "#f47230", "pace": "#00b894",
                "gallop": "#f2a600"}
TERRAIN_ORDER = ("flat", "rough", "slope", "steps", "stairs", "stones")
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def cmd_gaits(args) -> int:
    """Gait usage by terrain and level (the interpretability figure, T10.6).

    Reads ``eval_sweep.py`` CSVs (their ``gait_*`` and subgoal columns), keeps
    one method (the manager by default), averages over every CSV given (seeds)
    and every episode, and draws: stacked gait fractions per terrain x level,
    then the mean body-height change and swing height the method chose. The
    numbers behind the figure go to a CSV beside it.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    df = pd.concat([pd.read_csv(f) for f in args.csvs], ignore_index=True)
    gait_cols = [f"gait_{g}" for g in GAIT_COLOURS]
    missing = [c for c in gait_cols + ["body_height_delta_m", "swing_height_m"]
               if c not in df.columns]
    if missing:
        print(f"no subgoal columns {missing}: these CSVs predate T10", file=sys.stderr)
        return 1
    df = df[df["method"] == args.method]
    if df.empty:
        print(f"no rows for method {args.method!r}", file=sys.stderr)
        return 1

    g = df.groupby(["terrain", "level"])
    table = g[gait_cols + ["body_height_delta_m", "swing_height_m", "frequency_hz",
                           "gait_switches", "fell"]].mean()
    table["episodes"] = g.size()
    table = table.reset_index()
    rank = {t: i for i, t in enumerate(TERRAIN_ORDER)}
    table = table.sort_values(["terrain", "level"],
                              key=lambda s: s.map(rank) if s.name == "terrain" else s)
    table = table.reset_index(drop=True)

    # x: levels side by side, a gap between terrains.
    xs, ticks, groups, x = [], [], [], 0.0
    for terrain, sub in table.groupby("terrain", sort=False):
        start = x
        for lv in sub["level"]:
            xs.append(x)
            ticks.append(str(int(lv)))
            x += 1.0
        groups.append((terrain, (start + x - 1.0) / 2))
        x += 0.8
    xs = np.asarray(xs)

    fig, (ax_g, ax_h, ax_s) = plt.subplots(
        3, 1, figsize=(11, 7.2), sharex=True,
        gridspec_kw=dict(height_ratios=[2.2, 1, 1], hspace=0.12))
    bottom = np.zeros(len(table))
    for gait, colour in GAIT_COLOURS.items():
        v = table[f"gait_{gait}"].to_numpy()
        ax_g.bar(xs, v, bottom=bottom, width=0.82, color=colour, label=gait,
                 edgecolor="white", linewidth=1.0)      # surface gap between segments
        bottom += v
    ax_g.set_ylim(0, 1)
    ax_g.set_ylabel("share of time", color=INK_2)
    ax_g.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0),
                labelcolor=INK)
    title = args.title or f"Gaits chosen by the {args.method}, by terrain and level"
    ax_g.set_title(title, color=INK, loc="left", pad=26, fontsize=12)

    for ax, col, scale, label in ((ax_h, "body_height_delta_m", 100.0, "body height\nchange (cm)"),
                                  (ax_s, "swing_height_m", 100.0, "swing height\n(cm)")):
        ax.plot(xs, table[col].to_numpy() * scale, "o", ms=5, color=GAIT_COLOURS["walk"])
        ax.set_ylabel(label, color=INK_2)
    ax_h.axhline(0.0, color=AXIS, lw=1.0, zorder=0)

    for ax in (ax_g, ax_h, ax_s):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK_2, labelsize=8)
    ax_s.set_xticks(xs, ticks)
    for terrain, centre in groups:
        ax_s.annotate(terrain, (centre, 0), xycoords=("data", "axes fraction"),
                      xytext=(0, -24), textcoords="offset points", ha="center",
                      color=INK, fontsize=10)
    ax_s.set_xlabel("terrain level", color=INK_2, labelpad=22)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight", facecolor="white")
    csv_path = args.out.with_suffix(".csv")
    table.round(4).to_csv(csv_path, index=False)
    print(f"wrote {args.out} and {csv_path} ({len(df)} episodes, "
          f"{len(args.csvs)} file(s), method {args.method})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("curves", help="training curves from TensorBoard logs")
    c.add_argument("runs", nargs="+")
    c.add_argument("--tags", nargs="*", default=None)
    c.add_argument("--final", type=float, default=0.1,
                   help="fraction of each curve averaged for the summary table")
    c.add_argument("--out", type=Path, default=Path("results/curves"))
    c.set_defaults(fn=cmd_curves)

    e = sub.add_parser("eval", help="tables from eval_sweep.py CSVs")
    e.add_argument("csvs", nargs="+")
    e.add_argument("--labels", nargs="*", default=None)
    e.add_argument("--out", type=Path, default=None)
    e.set_defaults(fn=cmd_eval)

    g = sub.add_parser("gaits", help="gait usage by terrain (Stage B figure)")
    g.add_argument("csvs", nargs="+", help="eval_sweep.py levels CSVs (one per seed)")
    g.add_argument("--method", default="manager",
                   help="which method's choices to draw (manager, scripted, ...)")
    g.add_argument("--title", default=None)
    g.add_argument("--out", type=Path, default=Path("results/figures/gait_usage.png"))
    g.set_defaults(fn=cmd_gaits)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
