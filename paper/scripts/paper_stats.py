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

import json

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PER_SEED = ROOT / "results/matrix/per_seed.csv"
ROBUST = ROOT / "results/paper/robustness"
OUT = ROOT / "paper/generated"
MATRIX_SEEDS = (0, 1, 2)
ALL_SEEDS = (0, 1, 2, 3, 4)   # seeds 3-4 exist for stage_a and stage_b_task only
TERRAINS = ("flat", "rough", "slope", "stairs", "steps", "stones")

vals: dict[str, str] = {}
lines: list[str] = []


def fmt(x: float, nd: int) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    out = f"{x:.{nd}f}"
    if out.startswith("-"):
        out = "0." + "0" * nd if float(out) == 0 else "\\ensuremath{-}" + out[1:]
        out = out.rstrip(".") if nd == 0 else out
    return out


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
    ekey = key + "e" if key.endswith(".p") else (key + ".pe" if key.startswith("holm.") else None)
    if ekey:
        # running-text form with its relation sign, for "$p \\val{key.pe}$"
        vals[ekey] = ("<\\," + value[1:]) if value.startswith("<") else ("=\\," + value)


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
        put(f"stairs.{tag}.L{lv}.speednf", fmt(g[g.fell == 0].mean_speed_ms.mean(), 2),
            "mean speed of the episodes without a fall (m/s), as in the stairs figure")
    nf = {lv: g[g.fell == 0].mean_speed_ms.mean() for lv, g in st.groupby("level")}
    lo_ = [nf[lv] for lv in (0, 1, 2) if lv in nf]; hi_ = [nf[lv] for lv in (2, 3, 4, 5) if lv in nf]
    put(f"stairs.{tag}.low.speednf.min", fmt(min(lo_), 2), "rises 5-9 cm"); put(f"stairs.{tag}.low.speednf.max", fmt(max(lo_), 2), "")
    put(f"stairs.{tag}.high.speednf.min", fmt(min(hi_), 2), "rises 9-15 cm"); put(f"stairs.{tag}.high.speednf.max", fmt(max(hi_), 2), "")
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
    mat = {k: v for k, v in hours.items() if int(k.rsplit("_seed", 1)[1]) in MATRIX_SEEDS}
    ext = {k: v for k, v in hours.items() if int(k.rsplit("_seed", 1)[1]) not in MATRIX_SEEDS}
    put("time.matrix.h", fmt(sum(mat.values()), 0), f"{len(mat)} matrix runs (seeds 0-2)")
    put("time.matrix.n", str(len(mat)), "")
    put("time.extra.h", fmt(sum(ext.values()), 0), f"{len(ext)} extra runs (seeds 3-4)")
    put("time.extra.n", str(len(ext)), "")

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
    cond_value(f"wgait.{g}.falls", "stage_a", f"speed_falls_{g}", 3, seeds=sorted(set(d[d.condition == "stage_a"].seed)))
    cond_value(f"wgait.{g}.rmse", "stage_a", f"speed_rmse_{g}", 3, seeds=sorted(set(d[d.condition == "stage_a"].seed)))
    cond_value(f"wgait.{g}.cot", "stage_a", f"speed_cot_{g}", 2, seeds=sorted(set(d[d.condition == "stage_a"].seed)))
cond_value("mspeed.rmse", "stage_b_task", "speed_rmse", 3)
cond_value("mspeed.cot", "stage_b_task", "speed_cot", 2)
cond_value("mspeed.falls", "stage_b_task", "speed_falls", 3)

# Evaluation pitfalls: crossing by any edge, and circling workers (no heading hold).
section("Evaluation pitfalls (every seed of each condition)")
_sa = sorted(set(d[d.condition == "stage_a"].seed))
cond_value("pit.worker.crossedany", "stage_a", "crossed", 2, seeds=_sa)
cond_value("pit.worker.crossedfwd", "stage_a", "crossed_fwd", 2, seeds=_sa)
put("pit.worker.crossedany.pct", fmt(100 * col("stage_a", "crossed", _sa).mean(), 0), f"%, seeds {_sa}")
put("pit.worker.crossedfwd.pct", fmt(100 * col("stage_a", "crossed_fwd", _sa).mean(), 0), f"%, seeds {_sa}")
put("pit.worker.nseeds", str(len(_sa)), "")
CURR_WORKERS = ["stage_a", "e1_worker_only", "e2_no_difficulty_curriculum", "e3_energy_0x",
                "e3_energy_0p5x", "e3_energy_2x", "e3_energy_10x", "e3_energy_50x"]
sf = d[d.condition.isin(CURR_WORKERS)]
put("pit.circling.n", str(int((sf.straight_flat < 0.5).sum())), "workers with flat straightness < 0.5")
put("pit.circling.of", str(len(sf)), "workers trained with the terrain curriculum (8 conditions, all seeds)")
_mg = d[d.condition == "stage_b_task"]
put("pit.circling.mgr.n", str(int((_mg.straight_flat < 0.5).sum())), "default managers with straightness < 0.5")
put("pit.circling.mgr.of", str(len(_mg)), "default managers")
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
    # worst disturbance per controller (mean fall rate over seeds), for "at most ..." statements
    for c, g in pooled.groupby("cond"):
        worst = g.groupby("pert").falls.mean()
        put(f"rob.{c}.maxfalls", fmt(worst.max(), 3), f"highest mean fall rate, under {worst.idxmax()}")
        put(f"rob.{c}.nseeds", str(g.seed.nunique()), "seeds")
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

# ------------------------------------------------- review-driven analyses ----
section("Review: attribution of the main result, primary endpoints, energy comparability")
EVAL = ROOT / "results/matrix/eval"


def hold_df(cond: str, seed: int) -> pd.DataFrame | None:
    f = HOLD / f"levels_{cond}_seed{seed}.csv"
    if not f.exists():
        return None
    g = pd.read_csv(f)
    meth = "manager" if cond.startswith(("stage_b_task", "stage_c")) else "policy"
    g = g[g.method == meth]
    if meth == "policy":
        g = g[g.gait == "trot"]
    return g


# Where the avoided falls are (episodes per run: flat 20, others 120 each; stones excluded).
EPS = {"flat": 20, "rough": 120, "slope": 120, "stairs": 120, "steps": 120}
dec = {t: (col("stage_a", f"hold_falls_{t}", both).mean() - col("stage_b_task", f"hold_falls_{t}", both).mean()) * n
       for t, n in EPS.items()}
tot = sum(dec.values())
for t, v in dec.items():
    put(f"main.avoided.{t}.pct", fmt(100 * v / tot if tot else float("nan"), 0), "% of avoided falls per run")
put("main.avoided.perrun", fmt(tot, 1), "falls avoided per run of 500 episodes")

# The manager WITHOUT an energy term against the worker (paired, seeds 0-2).
for k, m, nd in (("falls", "hold_falls", 3), ("cot", "hold_cot", 2), ("ahead", "hold_crossed_fwd", 2),
                 ("rmse", "hold_rmse", 3), ("stairsfalls", "hold_stairs_L3_5_falls", 2)):
    paired(f"mgr0.{k}", "stage_a", "stage_b_task_energy0x", m, nd, seeds=MATRIX_SEEDS)

# Manager energy weights, paired by seed (the runs of one seed share the worker).
for (a_, b_, tag) in (("stage_b_task_energy0x", "stage_b_task", "w0w1"),
                      ("stage_b_task_energy0x", "stage_b_task_energy20x", "w0w20"),
                      ("stage_b_task", "stage_b_task_energy20x", "w1w20")):
    for k, m, nd in (("cot", "hold_cot", 2), ("ahead", "hold_crossed_fwd", 2), ("rmse", "hold_rmse", 3),
                     ("stairsahead", "hold_crossed_fwd_stairs", 2), ("falls", "hold_falls", 3)):
        paired(f"me.{tag}.{k}", a_, b_, m, nd, seeds=MATRIX_SEEDS)
slopes = []
for sd in MATRIX_SEEDS:
    xs = [np.log2(1 + w) for w in (0, 1, 5, 20)]
    ys = [col(c, "hold_cot", (sd,)).iloc[0] for c in ("stage_b_task_energy0x", "stage_b_task",
                                                       "stage_b_task_energy5x", "stage_b_task_energy20x")]
    slopes.append(np.polyfit(xs, ys, 1)[0])
    put(f"me.slope.s{sd}", fmt(slopes[-1], 2), "CoT change per doubling of (1+w), hold, this seed")
t_, p_ = stats.ttest_1samp(slopes, 0.0)
put("me.slope.mean", fmt(float(np.mean(slopes)), 2), "mean per-seed slope of hold CoT vs log2(1+w)")
put("me.slope.p", pfmt(p_), "one-sample t-test of the per-seed slopes")
wslopes = []
for sd in MATRIX_SEEDS:
    ws = [(c, w) for c, w in (("e3_energy_0x", 0), ("e3_energy_0p5x", 0.5), ("stage_a", 1), ("e3_energy_2x", 2),
                               ("e3_energy_10x", 10), ("e3_energy_50x", 50))]
    xs = [np.log2(1 + w) for _, w in ws]
    ys = [col(c, "hold_cot", (sd,)).iloc[0] for c, _ in ws]
    wslopes.append(np.polyfit(xs, ys, 1)[0])
t_, p_w = stats.ttest_1samp(wslopes, 0.0)
put("e3.slope.mean", fmt(float(np.mean(wslopes)), 2), "mean per-seed slope of hold CoT vs log2(1+w), worker")
put("e3.slope.p", pfmt(p_w), "one-sample t-test of the per-seed slopes, worker")

# Energy term as a share of the tracking reward (training logs, last 10 % of steps).
tbf = OUT / "tb_stats.csv"
if tbf.exists():
    tb = pd.read_csv(tbf)
    for c, g in tb.groupby("condition"):
        put(f"tb.share.{c}", fmt(g.energy_share.mean(), 2), "|energy| / linear-tracking reward, end of training")
    for lvl, key in (("rung6_step", "rung6"), ("rung7_step", "rung7")):
        w_ = tb[tb.condition == "stage_a"][lvl].mean() / 1e6
        m_ = tb[tb.condition == "stage_b_task"][lvl].mean() / 1e6
        put(f"tb.{key}.worker", fmt(w_, 1), "million control steps")
        put(f"tb.{key}.manager", fmt(m_, 2), "million manager steps (of 2)")

# Cost of transport at matched ACTUAL speed (speed sweep, flat): interpolate each run's curve.
def cot_at(cond: str, seed: int, v: float) -> float:
    f = EVAL / f"speed_{cond}_seed{seed}.csv"
    if not f.exists():
        return float("nan")
    g = pd.read_csv(f)
    meth = "manager" if cond.startswith("stage_b_task") else "policy"
    g = g[(g.method == meth) & (g.fell == 0)]
    if meth == "policy":
        g = g[g.gait == "trot"]
    c = g.groupby("vx")[["mean_speed_ms", "cost_of_transport"]].mean().sort_values("mean_speed_ms")
    xs, ys = c.mean_speed_ms.to_numpy(), c.cost_of_transport.to_numpy()
    return float(np.interp(v, xs, ys)) if xs.min() <= v <= xs.max() else float("nan")


for v in (0.3, 0.5):
    rows_ = {c: [cot_at(c, sd, v) for sd in MATRIX_SEEDS]
             for c in ("stage_a", "stage_b_task_energy0x", "stage_b_task", "stage_b_task_energy20x")}
    for c, ys in rows_.items():
        put(f"vmatch.{int(v*100)}.{c}", fmt(float(np.nanmean(ys)), 2), f"CoT at actual {v} m/s, flat, seeds 0-2")
    a_, b_ = np.array(rows_["stage_b_task_energy0x"]), np.array(rows_["stage_b_task_energy20x"])
    ok = ~(np.isnan(a_) | np.isnan(b_))
    if ok.sum() >= 2:
        put(f"vmatch.{int(v*100)}.saving20", fmt(100 * (1 - b_[ok].mean() / a_[ok].mean()), 0), "% vs 0x")
        put(f"vmatch.{int(v*100)}.saving20.p", pfmt(stats.ttest_rel(b_[ok], a_[ok])[1]), "paired")

# Mean power and the manager's chosen parameters from the HEADING-HOLD sweep (consistency).
for cond in ("stage_a", "stage_b_task", "stage_b_task_energy0x", "stage_b_task_energy20x", "e1_end_to_end"):
    seeds_ = both if cond in ("stage_a", "stage_b_task") else MATRIX_SEEDS
    pw = []
    for sd in seeds_:
        g = hold_df(cond, sd)
        if g is None:
            continue
        ok = g[(g.terrain != "stones") & (g.fell == 0)]
        pw.append(ok.mean_power_w.mean())
    put(f"holdpow.{cond}", fmt(float(np.mean(pw)), 0) if pw else "n/a", "mean power, hold sweep, W")
for t in TERRAINS:
    vals_ = {k: [] for k in ("swing", "freq", "stride", "body", "trot", "switches")}
    for sd in both:
        g = hold_df("stage_b_task", sd)
        if g is None:
            continue
        g = g[g.terrain == t]
        vals_["swing"].append(100 * g.swing_height_m.mean())
        vals_["freq"].append(g.frequency_hz.mean())
        vals_["stride"].append(g.stride_x.mean())
        vals_["body"].append(100 * g.body_height_delta_m.mean())
        vals_["trot"].append(g.gait_trot.mean())
        vals_["switches"].append(g.gait_switches.mean())
    for k, nd in (("swing", 1), ("freq", 2), ("stride", 2), ("body", 1), ("trot", 3), ("switches", 2)):
        put(f"hmgr.{t}.{k}", fmt(float(np.mean(vals_[k])), nd), "hold sweep, all manager seeds")
        put(f"hmgr.{t}.{k}.min", fmt(float(np.min(vals_[k])), nd), "")
        put(f"hmgr.{t}.{k}.max", fmt(float(np.max(vals_[k])), nd), "")

# Mean power from the heading-hold sweep, paired by seed (main comparison).
hp_a, hp_b = [], []
for sd in both:
    ga, gb = hold_df("stage_a", sd), hold_df("stage_b_task", sd)
    if ga is None or gb is None:
        continue
    hp_a.append(ga[(ga.terrain != "stones") & (ga.fell == 0)].mean_power_w.mean())
    hp_b.append(gb[(gb.terrain != "stones") & (gb.fell == 0)].mean_power_w.mean())
if len(hp_a) >= 2:
    dd = np.array(hp_b) - np.array(hp_a)
    put("main.hpower.a", fmt(float(np.mean(hp_a)), 0), "W, hold sweep, worker")
    put("main.hpower.b", fmt(float(np.mean(hp_b)), 0), "W, hold sweep, manager")
    put("main.hpower.d", fmt(float(dd.mean()), 0), "paired difference")
    put("main.hpower.dci", fmt(ci(dd), 0), "")
    put("main.hpower.p", pfmt(stats.ttest_rel(hp_b, hp_a)[1]), "paired")

# Primary endpoints, Holm-corrected: main falls, main CoT, manager-energy slope, worker-energy slope.
prim = {"main.falls": vals["main.falls.p"], "main.cot": vals["main.cot.p"],
        "me.slope": vals["me.slope.p"], "e3.slope": vals["e3.slope.p"]}
def _pnum(x: str) -> float:
    return 0.0009 if x == "<0.001" else float(x)
names = sorted(prim, key=lambda k: _pnum(prim[k]))
m_ = len(names)
running = 0.0
for i, k in enumerate(names):
    adj = min(1.0, max(running, (m_ - i) * _pnum(prim[k])))
    running = adj
    put(f"holm.{k}", pfmt(adj), f"Holm-adjusted over {m_} primary endpoints")

# Robustness relative to each controller's own undisturbed result.
if files:
    for (c, pert), g in pooled.groupby(["cond", "pert"]):
        base = pooled[(pooled.cond == c) & (pooled.pert == "nominal")].set_index("seed")
        gg = g.set_index("seed")
        common = sorted(set(base.index) & set(gg.index))
        for k, nd in (("progress", 2), ("ahead", 2), ("falls", 3)):
            put(f"robd.{c}.{pert}.{k}", fmt((gg.loc[common, k] - base.loc[common, k]).mean(), nd),
                "change from the same controller undisturbed")

# ----------------------------------------------------------- ablations ----
section("Ablations (results/paper/ablations): fixed manager parameters, blind manager, noisy")
ABL = ROOT / "results/paper/ablations"


def run_summary(g: pd.DataFrame) -> dict:
    nb = g[g.terrain != "stones"]
    ok = nb[nb.fell == 0]
    st = nb[(nb.terrain == "stairs") & (nb.level >= 3)]
    return dict(falls=nb.fell.mean(), ahead=(nb.exit_side == "+x").mean(),
                progress=nb.final_x.clip(upper=5.0).mean(), rmse=nb.vel_tracking_rmse.mean(),
                cot=ok.cost_of_transport.mean(), power=ok.mean_power_w.mean(),
                stairsfalls=st.fell.mean(),
                stairsahead=(nb[nb.terrain == "stairs"].exit_side == "+x").mean(),
                stepsahead=(nb[nb.terrain == "steps"].exit_side == "+x").mean())


def ref_summary(cond: str, seed: int) -> dict | None:
    g = hold_df(cond, seed)
    return None if g is None else run_summary(g)


abl_rows = []
for f in sorted(ABL.glob("levels_*.csv")) if ABL.exists() else []:
    key = f.stem[len("levels_"):]
    mode, rest = key.split("_", 1)
    run, seed = rest.rsplit("_seed", 1)
    abl_rows.append(dict(mode=mode, run=run, seed=int(seed), **run_summary(pd.read_csv(f))))
abl = pd.DataFrame(abl_rows)
if len(abl):
    abl.to_csv(OUT / "ablations_per_seed.csv", index=False)
    METRICS = (("falls", 3), ("ahead", 2), ("progress", 2), ("rmse", 3), ("cot", 2), ("power", 0),
               ("stairsfalls", 2), ("stairsahead", 2), ("stepsahead", 2))
    for (mode, run), g in abl.groupby(["mode", "run"]):
        for k, nd in METRICS:
            put(f"abl.{mode}.{run}.{k}", fmt(g[k].mean(), nd), f"seeds {sorted(g.seed)}")
        put(f"abl.{mode}.{run}.n", str(len(g)), "seeds")

    def abl_paired(tag, mode, run, ref_cond, metrics=METRICS):
        g = abl[(abl["mode"] == mode) & (abl.run == run)].set_index("seed")
        for k, nd in metrics:
            a_, b_ = [], []
            for sd in g.index:
                r = ref_summary(ref_cond, sd)
                if r is not None:
                    a_.append(r[k]); b_.append(g.loc[sd, k])
            if len(a_) >= 2:
                if k == metrics[0][0]:
                    put(f"{tag}.n", str(len(a_)), "seeds in the paired comparison")
                put(f"{tag}.{k}.ref", fmt(float(np.mean(a_)), nd), f"{ref_cond}, same seeds")
                put(f"{tag}.{k}.d", fmt(float(np.mean(np.array(b_) - np.array(a_))), nd), "paired difference")
                put(f"{tag}.{k}.p", pfmt(stats.ttest_rel(b_, a_)[1]), "paired t-test")

    # worker + manager's mean parameters vs the worker (nominal trot) and vs the manager
    abl_paired("fx_vs_w", "fixedmgr", "stage_a", "stage_a")
    abl_paired("fx_vs_m", "fixedmgr", "stage_a", "stage_b_task")
    abl_paired("fx20_vs_m20", "fixedmgr20", "stage_a", "stage_b_task_energy20x")
    abl_paired("fx20_vs_w", "fixedmgr20", "stage_a", "stage_a")
    abl_paired("flat_vs_m", "flatscan", "stage_b_task", "stage_b_task")
    abl_paired("blind_vs_m", "blindstrict", "stage_b_task", "stage_b_task")
    abl_paired("preset_vs_w", "preset", "stage_a", "stage_a")
    abl_paired("preset_vs_m", "preset", "stage_a", "stage_b_task")
    # noisy: manager vs worker under training perturbations, paired by seed
    gw = abl[(abl["mode"] == "noisy") & (abl.run == "stage_a")].set_index("seed")
    gm = abl[(abl["mode"] == "noisy") & (abl.run == "stage_b_task")].set_index("seed")
    common = sorted(set(gw.index) & set(gm.index))
    if len(common) >= 2:
        for k, nd in METRICS:
            put(f"noisy.{k}.w", fmt(gw.loc[common, k].mean(), nd), f"seeds {common}")
            put(f"noisy.{k}.m", fmt(gm.loc[common, k].mean(), nd), "")
            put(f"noisy.{k}.p", pfmt(stats.ttest_rel(gm.loc[common, k], gw.loc[common, k])[1]), "paired")
            if gw.loc[common, k].mean():
                put(f"noisy.{k}.rel", fmt(abs(100 * (gm.loc[common, k].mean() / gw.loc[common, k].mean() - 1)), 0), "%")
# Fraction of the manager's effect (vs the nominal worker) that each ablation keeps, seeds 0-2.
def frac_kept(mode, run, metric):
    g = abl[(abl["mode"] == mode) & (abl.run == run)].set_index("seed")
    num, den = [], []
    for sd in g.index:
        rw, rm = ref_summary("stage_a", sd), ref_summary("stage_b_task", sd)
        if rw is None or rm is None:
            continue
        num.append(rw[metric] - g.loc[sd, metric]); den.append(rw[metric] - rm[metric])
    return 100 * np.sum(num) / np.sum(den) if den and np.sum(den) else float("nan")
if len(abl) and ((abl["mode"] == "fixedmgr20") & (abl.run == "stage_a")).any():
    _g = abl[(abl["mode"] == "fixedmgr20") & (abl.run == "stage_a")].set_index("seed")
    _num, _den = [], []
    for sd in _g.index:
        rw, rm = ref_summary("stage_a", sd), ref_summary("stage_b_task_energy20x", sd)
        if rw is not None and rm is not None:
            _num.append(rw["cot"] - _g.loc[sd, "cot"]); _den.append(rw["cot"] - rm["cot"])
    if _den:
        put("kept.fixedmgr20.cot", fmt(100 * np.sum(_num) / np.sum(_den), 0), "% of the 20x manager's CoT reduction")
if len(abl):
    for mode, run in (("fixedmgr", "stage_a"), ("flatscan", "stage_b_task"), ("blindstrict", "stage_b_task"),
                      ("preset", "stage_a")):
        if ((abl["mode"] == mode) & (abl.run == run)).any():
            for metric in ("falls", "cot", "stairsfalls"):
                put(f"kept.{mode}.{metric}", fmt(frac_kept(mode, run, metric), 0), "% of the manager's effect")


# Episode-level paired tests per policy (same seeded episodes): exact McNemar on binary outcomes.
def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    n01 = int(((a == 1) & (b == 0)).sum()); n10 = int(((a == 0) & (b == 1)).sum())
    n = n01 + n10
    pv = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(n01, n10), n, 0.5))
    return n01, n10, pv


def episodes(path_or_df, cond=None):
    g = pd.read_csv(path_or_df) if isinstance(path_or_df, (str, Path)) else path_or_df
    g = g[g.terrain != "stones"].copy()
    g["ahead"] = (g.exit_side == "+x").astype(int)
    return g.set_index(["terrain", "level", "episode"]).sort_index()


ep_rows = []
for mode, run, ref in (("fixedmgr", "stage_a", "stage_b_task"), ("blindstrict", "stage_b_task", "stage_b_task"),
                       ("flatscan", "stage_b_task", "stage_b_task")):
    for sd in ALL_SEEDS:
        f = ABL / f"levels_{mode}_{run}_seed{sd}.csv"
        r = hold_df(ref, sd)
        if not f.exists() or r is None:
            continue
        A = episodes(f); B = episodes(r)
        common = A.index.intersection(B.index)
        A, B = A.loc[common], B.loc[common]
        st = [t == "stairs" for t, _, _ in common]
        for metric, sub in (("fell", slice(None)), ("ahead_stairs", st), ("fell_stairs", st)):
            col_ = "ahead" if metric == "ahead_stairs" else "fell"
            a = A[col_].to_numpy()[sub]; b = B[col_].to_numpy()[sub]
            n01, n10, pv = mcnemar(a, b)
            ep_rows.append(dict(comparison=f"{mode} vs {ref}", seed=sd, metric=metric,
                                ablation=round(a.mean(), 3), reference=round(b.mean(), 3),
                                only_ablation=n01, only_reference=n10, p=pv))
        ok = (A.fell.to_numpy() == 0) & (B.fell.to_numpy() == 0)
        ca, cb = A.cost_of_transport.to_numpy()[ok], B.cost_of_transport.to_numpy()[ok]
        m_ = ~(np.isnan(ca) | np.isnan(cb))
        if m_.sum() > 10:
            ep_rows.append(dict(comparison=f"{mode} vs {ref}", seed=sd, metric="cot_bothok",
                                ablation=round(np.mean(ca[m_]), 3), reference=round(np.mean(cb[m_]), 3),
                                only_ablation=np.nan, only_reference=np.nan,
                                p=stats.wilcoxon(ca[m_], cb[m_]).pvalue))
if ep_rows:
    epd = pd.DataFrame(ep_rows)
    epd.to_csv(OUT / "episode_level_tests.csv", index=False)
    for _, r in epd.iterrows():
        k = f"ep.{r.comparison.split()[0]}.s{r.seed}.{r.metric}"
        put(f"{k}.abl", fmt(r.ablation, 2), "episode mean, ablation")
        put(f"{k}.ref", fmt(r.reference, 2), "episode mean, reference")
        put(f"{k}.p", pfmt(r.p), "exact McNemar (binary) or Wilcoxon (CoT)")
        if not pd.isna(r.only_ablation):
            put(f"{k}.n01", str(int(r.only_ablation)), "episodes where only the ablation has the outcome")
            put(f"{k}.n10", str(int(r.only_reference)), "episodes where only the reference has it")

    # Per-seed table (appendix): manager vs blinded manager vs constant average subgoal, same episodes.
    # Stars: Holm-adjusted p < 0.05 over every test in the table.
    def _row(comp, sd, metric):
        g = epd[(epd.comparison == f"{comp} vs stage_b_task") & (epd.seed == sd) & (epd.metric == metric)]
        return None if g.empty else g.iloc[0]
    seeds_ep = sorted(set(epd[epd.comparison == "blindstrict vs stage_b_task"].seed))
    cells = {}                                   # (seed, metric, comp) -> row
    for sd in seeds_ep:
        for metric in ("ahead_stairs", "fell_stairs", "cot_bothok"):
            for comp in ("blindstrict", "fixedmgr"):
                r = _row(comp, sd, metric)
                if r is not None:
                    cells[(sd, metric, comp)] = r
    keys_ = sorted(cells, key=lambda k: cells[k].p)
    m_ = len(keys_); run_ = 0.0; holm_ = {}
    for i_, k in enumerate(keys_):
        run_ = max(run_, min(1.0, (m_ - i_) * cells[k].p)); holm_[k] = run_
    star = lambda k: r"$^{*}$" if holm_.get(k, 1.0) < 0.05 else ""
    tl = [r"\begin{tabular}{lcccccccc}", r"\toprule",
          r"& \multicolumn{3}{c}{Reached the far edge} & \multicolumn{3}{c}{Fell} & \multicolumn{2}{c}{CoT change (\%)} \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
          r"Seed & Manager & Blind & Constant & Manager & Blind & Constant & Blind & Constant \\", r"\midrule"]
    changed, changed_holm = set(), set()
    for sd in seeds_ep:
        row = [str(sd)]
        for metric in ("ahead_stairs", "fell_stairs"):
            ref = cells.get((sd, metric, "blindstrict"))
            row.append(f"{ref.reference:.2f}" if ref is not None else "--")
            for comp in ("blindstrict", "fixedmgr"):
                r = cells.get((sd, metric, comp))
                row.append("--" if r is None else f"{r.ablation:.2f}{star((sd, metric, comp))}")
                if r is not None and comp == "blindstrict" and r.p < 0.05:
                    changed.add(sd)
                if r is not None and comp == "blindstrict" and holm_[(sd, metric, comp)] < 0.05:
                    changed_holm.add(sd)
        for comp in ("blindstrict", "fixedmgr"):
            r = cells.get((sd, "cot_bothok", comp))
            if r is None:
                row.append("--")
            else:
                rel = 100 * (r.ablation / r.reference - 1)
                row.append(f"{rel:+.1f}".replace("-", "$-$") + star((sd, "cot_bothok", comp)))
                put(f"ep.{comp}.s{sd}.cot_bothok.rel", fmt(rel, 0), "% change of the CoT vs the manager")
                put(f"ep.{comp}.s{sd}.cot_bothok.absrel", fmt(abs(rel), 0), "|% change| of the CoT vs the manager")
        tl.append(" & ".join(row) + r" \\")
    tl += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_stairs_per_seed.tex").write_text("\n".join(tl) + "\n")
    put("epb.nseeds", str(len(seeds_ep)), "managers in the per-seed table")
    put("epb.ntests", str(m_), "tests in the per-seed table (Holm family)")
    put("epb.n.any", str(len(changed)), f"managers whose stair crossing or falls change when blinded (p<0.05, uncorrected): seeds {sorted(changed)}")
    put("epb.n.any.holm", str(len(changed_holm)), f"same after Holm over the table: seeds {sorted(changed_holm)}")
    for (sd, metric, comp), v in holm_.items():
        put(f"ep.{comp}.s{sd}.{metric}.pholm", pfmt(v), "Holm-adjusted over the per-seed table")

# Main comparison, CoT paired over episodes in which neither controller fell (per seed).
rel = []
for sd in both:
    A, B = hold_df("stage_a", sd), hold_df("stage_b_task", sd)
    if A is None or B is None:
        continue
    A, B = episodes(A), episodes(B)
    common = A.index.intersection(B.index)
    A, B = A.loc[common], B.loc[common]
    ok = (A.fell == 0) & (B.fell == 0)
    ca, cb = A.cost_of_transport[ok], B.cost_of_transport[ok]
    m_ = ~(ca.isna() | cb.isna())
    rel.append(100 * (cb[m_].mean() / ca[m_].mean() - 1))
    put(f"main.cotbothok.s{sd}", fmt(rel[-1], 0), "% change, episodes where neither fell")
if rel:
    # reductions (positive = the manager is cheaper); 'lo'..'hi' range over seeds
    put("main.cotbothok.lo", fmt(-max(rel), 0), "% lower, smallest reduction over seeds")
    put("main.cotbothok.hi", fmt(-min(rel), 0), "% lower, largest reduction over seeds")
    put("main.cotbothok.allneg", "yes" if max(rel) < 0 else "no", "manager cheaper in every seed")

# Straightness on flat ground without the heading hold, per seed (worker vs manager).
_w = col("stage_a", "straight_flat", both); _m = col("stage_b_task", "straight_flat", both)
_circ = [sd for sd in both if _m[sd] < 0.5]
_ok = [sd for sd in both if _m[sd] >= 0.5]
put("straight.mgr.circling.n", str(len(_circ)), f"managers with straightness < 0.5: seeds {_circ}")
put("straight.mgr.circling.seed", ", ".join(str(x) for x in _circ) or "none", "")
if _circ:
    put("straight.mgr.circling.val", fmt(min(_m[sd] for sd in _circ), 2), "straightness of the circling manager(s)")
    put("straight.mgr.circling.aheadnohold", fmt(min(col("stage_b_task", "crossed_fwd", _circ)), 2),
        "reached ahead without the hold")
if _ok:
    put("straight.mgr.others.min", fmt(min(_m[sd] for sd in _ok), 2), f"other managers, seeds {_ok}")
    put("straight.mgr.others.max", fmt(max(_m[sd] for sd in _ok), 2), "")
    put("straight.mgr.others.n", str(len(_ok)), "")
    put("straight.mgr.others.better", str(sum(_m[sd] > _w[sd] for sd in _ok)), "of them straighter than their worker")
put("straight.wrk.min", fmt(_w.min(), 2), "workers, all seeds"); put("straight.wrk.max", fmt(_w.max(), 2), "")

paired("main3.straight", "stage_a", "stage_b_task", "straight_flat", 2, seeds=MATRIX_SEEDS)
paired("main3.ahead", "stage_a", "stage_b_task", "hold_crossed_fwd", 2, seeds=MATRIX_SEEDS)

_st = d[d.condition != "e1_end_to_end"].groupby("condition").hold_falls_stones.mean()
put("stones.tg.falls.min", fmt(100 * _st.min(), 0), f"% of episodes, lowest TG-based condition ({_st.idxmin()})")
put("stones.tg.falls.max", fmt(100 * _st.max(), 0), "% of episodes, highest")

# Absolute fall rates (percent of episodes) and the difference in percentage points.
put("main.falls.a.pct", fmt(100 * col("stage_a", "hold_falls", both).mean(), 1), "% of episodes")
put("main.falls.b.pct", fmt(100 * col("stage_b_task", "hold_falls", both).mean(), 1), "% of episodes")
put("main.falls.d.pp", fmt(100 * abs(col("stage_b_task", "hold_falls", both).mean()
                                     - col("stage_a", "hold_falls", both).mean()), 1), "percentage points")

# Per-seed spread of the no-energy manager against its worker (hold CoT).
dd0 = [col("stage_b_task_energy0x", "hold_cot", (sd,)).iloc[0] - col("stage_a", "hold_cot", (sd,)).iloc[0]
       for sd in MATRIX_SEEDS]
put("mgr0.cot.dmin", fmt(min(dd0), 2), "most negative per-seed difference")
put("mgr0.cot.dmax", fmt(max(dd0), 2), "most positive per-seed difference")
put("holdpow.stage_a.s012", fmt(float(np.mean([hold_df("stage_a", sd)[(hold_df("stage_a", sd).terrain != "stones") & (hold_df("stage_a", sd).fell == 0)].mean_power_w.mean() for sd in MATRIX_SEEDS])), 0), "W, seeds 0-2")

paired("post.m0m1", "stage_b_task_energy0x", "stage_b_task", "hold_cot", 2, seeds=MATRIX_SEEDS)
_d01 = [col("stage_b_task", "hold_cot", (sd,)).iloc[0] - col("stage_b_task_energy0x", "hold_cot", (sd,)).iloc[0]
        for sd in MATRIX_SEEDS]
put("post.m0m1.nlower", str(sum(x < 0 for x in _d01)), "seeds in which 1x is cheaper than 0x")
# Energy contrasts (post hoc): worker 0 -> 1x (Welch), manager 1x -> 20x (paired), matched share.
welch("post.w0w1.cot", "e3_energy_0x", "stage_a", "hold_cot", 2)
put("post.w0w1.cot.rel", fmt(100 * (1 - col("stage_a", "hold_cot", MATRIX_SEEDS).mean()
                                    / col("e3_energy_0x", "hold_cot", MATRIX_SEEDS).mean()), 0), "% lower at 1x")
paired("post.m1m20", "stage_b_task", "stage_b_task_energy20x", "hold_cot", 2, seeds=MATRIX_SEEDS)
welch("post.share", "e3_energy_10x", "stage_b_task_energy20x", "hold_cot", 2)

# Fixed subgoal on the speed sweep vs the manager and the worker's trot (flat, no hold).
sp_rows = []
for sd in ALL_SEEDS:
    f = ABL / f"speed_fixedmgr_stage_a_seed{sd}.csv"
    if not (f.exists() and (EVAL / f"speed_stage_b_task_seed{sd}.csv").exists()
            and (EVAL / f"speed_stage_a_seed{sd}.csv").exists()
            and (EVAL / f"speed_stage_b_task_seed{sd}.csv").stat().st_size > 0):
        continue
    fx = pd.read_csv(f)
    mg = pd.read_csv(EVAL / f"speed_stage_b_task_seed{sd}.csv"); mg = mg[mg.method == "manager"]
    wk = pd.read_csv(EVAL / f"speed_stage_a_seed{sd}.csv"); wk = wk[(wk.method == "policy") & (wk.gait == "trot")]
    for name, g in (("fixed", fx), ("manager", mg), ("worker", wk)):
        ok = g[g.fell == 0]
        sp_rows.append(dict(seed=sd, ctrl=name, falls=g.fell.mean(), rmse=g.vel_tracking_rmse.mean(),
                            cot=ok.cost_of_transport.mean()))
if sp_rows:
    spd = pd.DataFrame(sp_rows)
    for name, g in spd.groupby("ctrl"):
        for k, nd in (("falls", 3), ("rmse", 3), ("cot", 2)):
            put(f"spd.{name}.{k}", fmt(g[k].mean(), nd), f"speed sweep, seeds {sorted(g.seed)}")
    a_ = spd[spd.ctrl == "manager"].set_index("seed"); b_ = spd[spd.ctrl == "fixed"].set_index("seed")
    cm = sorted(set(a_.index) & set(b_.index))
    if len(cm) >= 2:
        for k in ("rmse", "cot"):
            put(f"spd.fixed_vs_m.{k}.p", pfmt(stats.ttest_rel(b_.loc[cm, k], a_.loc[cm, k])[1]), "paired")

# How each manager's choices change with the commanded speed (flat ground, speed sweep).
for sd in ALL_SEEDS:
    f = EVAL / f"speed_stage_b_task_seed{sd}.csv"
    if not f.exists() or f.stat().st_size == 0:      # absent, or still being written
        continue
    mg = pd.read_csv(f); mg = mg[mg.method == "manager"]
    if mg.vx.nunique() < 6:                            # sweep not finished
        continue
    by = mg.groupby("vx")[["frequency_hz", "swing_height_m"]].mean()
    lo, hi = by.index.min(), by.index.max()
    put(f"mspeed.s{sd}.freq.lo", fmt(by.loc[lo, "frequency_hz"], 2), f"Hz at {lo} m/s")
    put(f"mspeed.s{sd}.freq.hi", fmt(by.loc[hi, "frequency_hz"], 2), f"Hz at {hi} m/s")
    put(f"mspeed.s{sd}.swing.lo", fmt(100 * by.loc[lo, "swing_height_m"], 1), f"cm at {lo} m/s")
    put(f"mspeed.s{sd}.swing.hi", fmt(100 * by.loc[hi, "swing_height_m"], 1), f"cm at {hi} m/s")

# the mean subgoals used by the fixed-parameter modes
for f in sorted(ABL.glob("mgr_subgoal_*.json")) if ABL.exists() else []:
    import json as _json
    d_ = _json.loads(f.read_text())["all"]
    nm = f.stem[len("mgr_subgoal_"):]
    put(f"msg.{nm}.swing", fmt(100 * d_["swing_height"], 1), "cm")
    put(f"msg.{nm}.freq", fmt(d_["frequency"], 2), "Hz")
    put(f"msg.{nm}.stride", fmt(d_["stride_x"], 2), "")
    put(f"msg.{nm}.body", fmt(100 * (d_["body_height"] - 0.2787), 1), "cm from nominal")
_sw = [100 * json.loads(f.read_text())["all"]["swing_height"]
       for f in sorted(ABL.glob("mgr_subgoal_stage_b_task_seed*.json"))] if ABL.exists() else []
if _sw:
    put("msg.default.swing.min", fmt(min(_sw), 1), f"cm, default managers ({len(_sw)} seeds)")
    put("msg.default.swing.max", fmt(max(_sw), 1), "cm, default managers")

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
