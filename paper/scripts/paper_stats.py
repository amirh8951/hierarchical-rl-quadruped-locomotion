"""Every number the paper prints, computed from the result tables (no hand copying).

    .venv/bin/python paper/scripts/paper_stats.py

Reads results/matrix/per_seed.csv (written by results/matrix/analyze.py) and, when
present, the robustness CSVs in results/paper/robustness/. Writes

    paper/generated/numbers.tex   \\defval{key}{value} for every number in the text
    paper/generated/stats.md      the same numbers, readable, with their sources

Statistics (the unit is the seed; one seed = one complete training pipeline):
- a condition's value = mean over its seeds of the per-run means;
  95 % interval = t-based half-width, t(0.975, n-1) * sd / sqrt(n);
- the hierarchy vs its own worker (stage_b_task vs stage_a, stage_c vs stage_b_task):
  paired t-test over seeds (each manager is trained on the worker of its seed);
- other comparisons: Welch's t-test (two-sided).
The ablation matrix (E1-E3, manager energy, Stage C) was designed with seeds 0-2,
so those comparisons use seeds 0-2 only; the main comparison uses every seed that
has both a worker and a manager (seeds 0-4 once the two extra seeds are evaluated).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PER_SEED = ROOT / "results/matrix/per_seed.csv"
ROBUST = ROOT / "results/paper/robustness"
OUT = ROOT / "paper/generated"
MATRIX_SEEDS = (0, 1, 2)

vals: dict[str, str] = {}
lines: list[str] = []


def fmt(x: float, nd: int) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def pfmt(p: float) -> str:
    if p is None or math.isnan(p):
        return "n/a"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def put(key: str, value: str, note: str = "") -> None:
    if key in vals and vals[key] != value:
        raise SystemExit(f"key {key} defined twice with different values")
    vals[key] = value
    lines.append(f"| `{key}` | {value} | {note} |")


def ci(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return float("nan")
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))


d = pd.read_csv(PER_SEED)


def col(cond: str, metric: str, seeds=None) -> pd.Series:
    g = d[d.condition == cond].set_index("seed")[metric].sort_index()
    if seeds is not None:
        g = g[g.index.isin(seeds)]
    return g


def cond_value(key: str, cond: str, metric: str, nd: int, seeds=MATRIX_SEEDS,
               scale: float = 1.0) -> float:
    s = col(cond, metric, seeds) * scale
    m = s.mean()
    put(f"{key}", fmt(m, nd), f"{cond}.{metric} mean of seeds {list(s.index)}")
    put(f"{key}.ci", fmt(ci(s.values), nd), "t-based 95% half-width")
    put(f"{key}.n", str(len(s)), "seeds")
    return m


def paired(key: str, a: str, b: str, metric: str, nd: int, seeds=None,
           scale: float = 1.0) -> None:
    """b - a, paired by seed."""
    sa, sb = col(a, metric, seeds) * scale, col(b, metric, seeds) * scale
    common = sorted(set(sa.index) & set(sb.index))
    sa, sb = sa.loc[common], sb.loc[common]
    diff = (sb - sa).values
    t, p = stats.ttest_rel(sb.values, sa.values)
    put(f"{key}.a", fmt(sa.mean(), nd), f"{a}.{metric}, seeds {common}")
    put(f"{key}.b", fmt(sb.mean(), nd), f"{b}.{metric}, seeds {common}")
    put(f"{key}.d", fmt(diff.mean(), nd), "paired mean difference b - a")
    put(f"{key}.dci", fmt(ci(diff), nd), "t-based 95% half-width of the difference")
    put(f"{key}.p", pfmt(p), "paired t-test, two-sided")
    put(f"{key}.n", str(len(common)), "seed pairs")
    rel = 100 * diff.mean() / sa.mean() if sa.mean() else float("nan")
    put(f"{key}.rel", fmt(abs(rel), 0), "|relative change| in % of a")


def welch(key: str, a: str, b: str, metric: str, nd: int, seeds=MATRIX_SEEDS) -> None:
    sa, sb = col(a, metric, seeds).dropna(), col(b, metric, seeds).dropna()
    t, p = stats.ttest_ind(sb.values, sa.values, equal_var=False)
    put(f"{key}.a", fmt(sa.mean(), nd), f"{a}.{metric}")
    put(f"{key}.b", fmt(sb.mean(), nd), f"{b}.{metric}")
    put(f"{key}.p", pfmt(p), "Welch t-test, two-sided")


def section(title: str) -> None:
    lines.append(f"\n## {title}\n\n| key | value | source |\n|---|---|---|")


# ----------------------------------------------------------------- main result --
section("Main: manager + worker (stage_b_task) vs worker alone (stage_a), paired by seed")
both = sorted(set(col("stage_a", "falls").index) & set(col("stage_b_task", "falls").index))
put("main.seeds", ",".join(map(str, both)), "seeds with both a worker and a manager")
put("main.nseeds", str(len(both)), "")
MAIN = [  # key, metric, decimals, scale
    ("falls", "hold_falls", 3, 1), ("stairsfalls", "hold_stairs_L3_5_falls", 2, 1),
    ("ahead", "hold_crossed_fwd", 2, 1), ("progress", "hold_progress_m", 2, 1),
    ("cot", "hold_cot", 2, 1), ("power", "power_w", 0, 1), ("rmse", "hold_rmse", 3, 1),
    ("aheadnohold", "crossed_fwd", 2, 1), ("straight", "straight_flat", 2, 1),
    ("speedrmse", "speed_rmse", 3, 1),
]
for k, m, nd, sc in MAIN:
    paired(f"main.{k}", "stage_a", "stage_b_task", m, nd, seeds=both, scale=sc)
# The same comparison restricted to the matrix seeds, for the table note.
for k, m, nd, sc in MAIN[:7]:
    paired(f"main3.{k}", "stage_a", "stage_b_task", m, nd, seeds=MATRIX_SEEDS, scale=sc)
# Worker speed sweep with trot (its fixed gait) vs the manager.
paired("main.speedrmsetrot", "stage_a", "stage_b_task", "speed_rmse_trot", 3, seeds=both)

# Per-terrain values (heading hold) for the text.
for cond, tag in (("stage_a", "w"), ("stage_b_task", "m")):
    for t in ("flat", "rough", "slope", "stairs", "steps", "stones"):
        cond_value(f"terr.{tag}.falls.{t}", cond, f"hold_falls_{t}", 2, seeds=both)
        cond_value(f"terr.{tag}.ahead.{t}", cond, f"hold_crossed_fwd_{t}", 2, seeds=both)
        cond_value(f"terr.{tag}.prog.{t}", cond, f"hold_progress_{t}", 2, seeds=both)

# Stairs per level (heading hold), episodes pooled over the main seeds.
section("Stairs per level, heading hold, episodes pooled over the main seeds")
HOLD = ROOT / "results/matrix/eval_hold"
for cond, tag, method in (("stage_a", "w", "policy"), ("stage_b_task", "m", "manager")):
    frames = []
    for s in both:
        f = HOLD / f"levels_{cond}_seed{s}.csv"
        if f.exists():
            g = pd.read_csv(f)
            g = g[(g.method == method) & (g.terrain == "stairs")]
            if method == "policy":
                g = g[g.gait == "trot"]
            frames.append(g)
    st = pd.concat(frames)
    for lv, g in st.groupby("level"):
        put(f"stairs.{tag}.L{lv}.falls", fmt(g.fell.mean(), 2), f"{cond}, {len(g)} episodes")
        put(f"stairs.{tag}.L{lv}.ahead", fmt((g.exit_side == "+x").mean(), 2), "")
        put(f"stairs.{tag}.L{lv}.prog", fmt(g.final_x.clip(upper=5).mean(), 2), "mean final x (m)")
        put(f"stairs.{tag}.L{lv}.speed", fmt(g.mean_speed_ms.mean(), 2), "mean speed (m/s)")
        put(f"stairs.{tag}.L{lv}.n", str(len(g)), "episodes")
    st.to_csv(OUT / f"stairs_levels_{cond}.csv", index=False) if OUT.exists() else None

# Training wall-clock on the server (matrix log), hours per run.
section("Training time on the server (results/matrix logs, START/END)")
logf = Path.home() / "TMU-share/matrixlog.txt"
if logf.exists():
    import datetime as _dt
    txt = logf.read_bytes().replace(b"\x00", b"").decode("utf-8", "replace").replace("\r", "")
    starts, hours = {}, {}
    for ln in txt.splitlines():
        sp = ln.split()
        if len(sp) >= 4 and sp[0] == "START":
            starts[sp[1]] = _dt.datetime.strptime(f"2026-{sp[2]} {sp[3]}", "%Y-%m-%d %H:%M")
        elif len(sp) >= 5 and sp[0] == "END" and sp[2] == "rc=0" and sp[1] in starts:
            t1 = _dt.datetime.strptime(f"2026-{sp[3]} {sp[4]}", "%Y-%m-%d %H:%M")
            hours[sp[1]] = (t1 - starts[sp[1]]).total_seconds() / 3600
    for cond in ("stage_a", "stage_b_task", "stage_c", "e1_end_to_end", "e1_worker_only"):
        h = [v for k, v in hours.items() if k.rsplit("_seed", 1)[0] == cond]
        if h:
            put(f"time.{cond}.h", fmt(float(np.mean(h)), 1), f"mean of {len(h)} runs")
    put("time.total.h", fmt(sum(hours.values()), 0), f"{len(hours)} runs")
    put("time.nruns", str(len(hours)), "")

# ---------------------------------------------------------------------- E1 ----
section("E1: what each layer adds (seeds 0-2; prior is one deterministic run)")
E1 = ["prior", "e1_worker_only", "stage_a", "stage_b_task", "e1_end_to_end"]
for c in E1:
    seeds = (0,) if c == "prior" else MATRIX_SEEDS
    for k, m, nd in (("falls", "hold_falls", 3), ("stairsfalls", "hold_falls_stairs", 2),
                     ("ahead", "hold_crossed_fwd", 2), ("stairsahead", "hold_crossed_fwd_stairs", 2),
                     ("stepsahead", "hold_crossed_fwd_steps", 2), ("cot", "hold_cot", 2),
                     ("cotnohold", "cot", 2), ("rmse", "hold_rmse", 3), ("power", "power_w", 0),
                     ("progress", "hold_progress_m", 2)):
        cond_value(f"e1.{c}.{k}", c, m, nd, seeds=seeds)
for k, m, nd in (("cot", "hold_cot", 2), ("falls", "hold_falls", 3), ("ahead", "hold_crossed_fwd", 2),
                 ("rmse", "hold_rmse", 3), ("power", "power_w", 0), ("stepsahead", "hold_crossed_fwd_steps", 2)):
    welch(f"e1.e2e_vs_worker.{k}", "stage_a", "e1_end_to_end", m, nd)
    welch(f"e1.trot_vs_worker.{k}", "stage_a", "e1_worker_only", m, nd)
for s in MATRIX_SEEDS:
    put(f"e1.e2e.falls.s{s}", fmt(col("e1_end_to_end", "hold_falls", (s,)).iloc[0], 3), "per seed")
    put(f"e1.e2e.cot.s{s}", fmt(col("e1_end_to_end", "hold_cot", (s,)).iloc[0], 1), "per seed")
    put(f"e1.e2e.power.s{s}", fmt(col("e1_end_to_end", "power_w", (s,)).iloc[0], 0), "per seed, no hold")

# ---------------------------------------------------------------------- E2 ----
section("E2: curricula (Welch vs stage_a, seeds 0-2)")
for c, tag in (("e2_no_curriculum", "noterrain"), ("e2_no_difficulty_curriculum", "noladder")):
    for k, m, nd in (("falls", "hold_falls", 3), ("ahead", "hold_crossed_fwd", 2),
                     ("straight", "straight_flat", 2), ("stairsahead", "hold_crossed_fwd_stairs", 2),
                     ("progress", "hold_progress_m", 2), ("cot", "hold_cot", 2)):
        cond_value(f"e2.{tag}.{k}", c, m, nd)
        welch(f"e2.{tag}_vs_ref.{k}", "stage_a", c, m, nd)
    for s in MATRIX_SEEDS:
        put(f"e2.{tag}.ahead.s{s}", fmt(col(c, "hold_crossed_fwd", (s,)).iloc[0], 2), "per seed")
        put(f"e2.{tag}.straight.s{s}", fmt(col(c, "straight_flat", (s,)).iloc[0], 2), "per seed")
for s in MATRIX_SEEDS:
    put(f"e2.ref.straight.s{s}", fmt(col("stage_a", "straight_flat", (s,)).iloc[0], 2), "per seed")

# ---------------------------------------------------------------- energy ----
section("Energy: worker weight (E3) and manager weight (seeds 0-2)")
WORKER_E = {"e3_energy_0x": "0", "e3_energy_0p5x": "0.5", "stage_a": "1", "e3_energy_2x": "2",
            "e3_energy_10x": "10", "e3_energy_50x": "50"}
MANAGER_E = {"stage_b_task_energy0x": "0", "stage_b_task": "1", "stage_b_task_energy5x": "5",
             "stage_b_task_energy20x": "20"}
wx, wy = [], []
for c, w in WORKER_E.items():
    for k, m, nd in (("cot", "cot", 2), ("holdcot", "hold_cot", 2), ("falls", "hold_falls", 3),
                     ("power", "power_w", 0), ("ahead", "hold_crossed_fwd", 2)):
        cond_value(f"e3.w{w}.{k}", c, m, nd)
    for s, v in col(c, "cot", MATRIX_SEEDS).items():
        wx.append(float(w)); wy.append(v)
rho, p = stats.spearmanr(wx, wy)
put("e3.spearman.rho", fmt(rho, 2), "Spearman, worker energy weight vs CoT (no hold), 18 runs")
put("e3.spearman.p", pfmt(p), "")
for key, metric in (("cotmin", "cot"), ("holdcotmin", "hold_cot"), ("fallsmin", "hold_falls")):
    v = [col(c, metric, MATRIX_SEEDS).mean() for c in WORKER_E]
    put(f"e3.{key}", fmt(min(v), 3 if "falls" in key else 2), f"min over worker weights of {metric}")
    put(f"e3.{key.replace('min', 'max')}", fmt(max(v), 3 if "falls" in key else 2),
        f"max over worker weights of {metric}")
mx, my = [], []
for c, w in MANAGER_E.items():
    for k, m, nd in (("cot", "cot", 2), ("holdcot", "hold_cot", 2), ("falls", "hold_falls", 3),
                     ("power", "power_w", 0), ("ahead", "hold_crossed_fwd", 2),
                     ("stairsahead", "hold_crossed_fwd_stairs", 2), ("rmse", "hold_rmse", 3),
                     ("swing", "swing_cm_flat", 1), ("freq", "freq_hz_flat", 2),
                     ("stride", "stride_x_flat", 2), ("speedrmse", "speed_rmse", 3)):
        cond_value(f"me.w{w}.{k}", c, m, nd)
    for s, v in col(c, "cot", MATRIX_SEEDS).items():
        mx.append(float(w)); my.append(v)
rho, p = stats.spearmanr(mx, my)
put("me.spearman.rho", fmt(rho, 2), "Spearman, manager energy weight vs CoT (no hold), 12 runs")
put("me.spearman.p", pfmt(p), "")
welch("me.w20_vs_w1.cot", "stage_b_task", "stage_b_task_energy20x", "cot", 2)
welch("me.w0_vs_w1.cot", "stage_b_task", "stage_b_task_energy0x", "cot", 2)
c0 = col("stage_b_task_energy0x", "cot", MATRIX_SEEDS).mean()
c20 = col("stage_b_task_energy20x", "cot", MATRIX_SEEDS).mean()
put("me.saving20", fmt(100 * (1 - c20 / c0), 0), "% CoT saved, manager energy 20x vs 0x (no hold)")

# ---------------------------------------------------------- manager behaviour ----
section("What the manager chooses (stage_b_task, all seeds with a manager)")
mseeds = sorted(col("stage_b_task", "falls").index)
for t in ("flat", "rough", "slope", "stairs", "steps", "stones"):
    for k, m, nd in (("swing", f"swing_cm_{t}", 1), ("freq", f"freq_hz_{t}", 2),
                     ("stride", f"stride_x_{t}", 2), ("body", f"body_dz_cm_{t}", 1),
                     ("trot", f"trot_share_{t}", 3), ("switches", f"switches_{t}", 2)):
        cond_value(f"mgr.{t}.{k}", "stage_b_task", m, nd, seeds=mseeds)

# Worker gaits in the speed sweep (stage_a, seeds 0-2), to explain the manager's choice.
section("Worker alone, speed sweep by gait (stage_a, seeds 0-2)")
for g in ("walk", "trot", "pace", "gallop"):
    cond_value(f"wgait.{g}.falls", "stage_a", f"speed_falls_{g}", 3)
    cond_value(f"wgait.{g}.rmse", "stage_a", f"speed_rmse_{g}", 3)
    cond_value(f"wgait.{g}.cot", "stage_a", f"speed_cot_{g}", 2)
cond_value("mspeed.rmse", "stage_b_task", "speed_rmse", 3)
cond_value("mspeed.cot", "stage_b_task", "speed_cot", 2)
cond_value("mspeed.falls", "stage_b_task", "speed_falls", 3)

# Evaluation pitfalls: crossing by any edge, and circling workers (no heading hold).
section("Evaluation pitfalls (seeds 0-2)")
cond_value("pit.worker.crossedany", "stage_a", "crossed", 2)
cond_value("pit.worker.crossedfwd", "stage_a", "crossed_fwd", 2)
put("pit.worker.crossedany.pct", fmt(100 * col("stage_a", "crossed", MATRIX_SEEDS).mean(), 0), "%")
put("pit.worker.crossedfwd.pct", fmt(100 * col("stage_a", "crossed_fwd", MATRIX_SEEDS).mean(), 0), "%")
CURR_WORKERS = ["stage_a", "e1_worker_only", "e2_no_difficulty_curriculum", "e3_energy_0x",
                "e3_energy_0p5x", "e3_energy_2x", "e3_energy_10x", "e3_energy_50x"]
sf = d[d.condition.isin(CURR_WORKERS) & d.seed.isin(MATRIX_SEEDS)]
put("pit.circling.n", str(int((sf.straight_flat < 0.5).sum())), "workers with flat straightness < 0.5")
put("pit.circling.of", str(len(sf)), "workers trained with the terrain curriculum (8 conditions x 3 seeds)")
circ = sorted(set(sf[sf.straight_flat < 0.5].condition))
put("pit.circling.conds", str(len(circ)), "conditions with at least one circling seed: " + ", ".join(circ))

# ---------------------------------------------------------------- Stage C ----
section("Stage C vs Stage B (paired by seed, seeds 0-2)")
for k, m, nd in (("falls", "hold_falls", 3), ("ahead", "hold_crossed_fwd", 2),
                 ("progress", "hold_progress_m", 2), ("cot", "hold_cot", 2), ("rmse", "hold_rmse", 3),
                 ("stairsprog", "hold_stairs_L3_5_progress_m", 2)):
    paired(f"sc.{k}", "stage_b_task", "stage_c", m, nd, seeds=MATRIX_SEEDS)

# ------------------------------------------------------------- robustness ----
section("Robustness (results/paper/robustness, heading hold, 20 episodes per cell)")
files = sorted(ROBUST.glob("robust_*.csv")) if ROBUST.exists() else []
if files:
    rows = []
    for f in files:
        name = f.stem[len("robust_"):]
        cond, seed = (("prior", 0) if name == "prior" else
                      (name.rsplit("_seed", 1)[0], int(name.rsplit("_seed", 1)[1])))
        r = pd.read_csv(f)
        method = {"prior": "baseline", "stage_b_task": "manager"}.get(cond, "policy")
        r = r[r.method == method]
        for (pert, terr), g in r.groupby(["perturbation", "terrain"]):
            ok = g[g.fell == 0]
            rows.append(dict(cond=cond, seed=seed, pert=pert, terrain=terr,
                             falls=g.fell.mean(),
                             ahead=(g.exit_side == "+x").mean(),
                             progress=g.final_x.clip(upper=5.0).mean(),
                             rmse=g.vel_tracking_rmse.mean(),
                             cot=ok.cost_of_transport.mean()))
    rb = pd.DataFrame(rows)
    rb.to_csv(OUT / "robustness_per_seed_terrain.csv", index=False)
    # pooled over the four terrains, per seed
    pooled = rb.groupby(["cond", "seed", "pert"], as_index=False)[["falls", "ahead", "progress", "rmse", "cot"]].mean()
    pooled.to_csv(OUT / "robustness_per_seed.csv", index=False)
    for (c, pert), g in pooled.groupby(["cond", "pert"]):
        for k, nd in (("falls", 3), ("ahead", 2), ("progress", 2), ("rmse", 3), ("cot", 2)):
            put(f"rob.{c}.{pert}.{k}", fmt(g[k].mean(), nd), f"seeds {sorted(g.seed)}")
            put(f"rob.{c}.{pert}.{k}.ci", fmt(ci(g[k].values), nd), "")
        put(f"rob.{c}.{pert}.n", str(len(g)), "seeds")
    # paired manager vs worker per perturbation
    for pert in sorted(pooled.pert.unique()):
        a = pooled[(pooled.cond == "stage_a") & (pooled.pert == pert)].set_index("seed")
        b = pooled[(pooled.cond == "stage_b_task") & (pooled.pert == pert)].set_index("seed")
        common = sorted(set(a.index) & set(b.index))
        if len(common) >= 2:
            for k, nd in (("falls", 3), ("ahead", 2), ("progress", 2)):
                t, p = stats.ttest_rel(b.loc[common, k], a.loc[common, k])
                put(f"robcmp.{pert}.{k}.p", pfmt(p), f"paired, seeds {common}")
                put(f"robcmp.{pert}.{k}.d", fmt((b.loc[common, k] - a.loc[common, k]).mean(), nd), "")
else:
    lines.append("(no robustness CSVs yet)")

# ---------------------------------------------------------------- output ----
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "numbers.tex", "w") as fh:
    fh.write("% Generated by paper/scripts/paper_stats.py -- do not edit by hand.\n")
    for k, v in vals.items():
        fh.write(f"\\defval{{{k}}}{{{v}}}\n")
with open(OUT / "stats.md", "w") as fh:
    fh.write("# Paper numbers (generated by paper/scripts/paper_stats.py)\n")
    fh.write("\n".join(lines) + "\n")
print(f"{len(vals)} values -> {OUT / 'numbers.tex'}")
