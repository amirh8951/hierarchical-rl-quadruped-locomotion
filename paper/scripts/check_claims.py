"""Check the qualitative claims of the manuscript against the generated values.

    .venv/bin/python paper/scripts/check_claims.py        (after paper_stats.py)

Every number in the text is generated, but words such as "lower", "every seed", "almost
never" or "hardest" are not. This script tests each such statement against
paper/generated/numbers.tex and the per-seed CSVs, and prints PASS or FAIL with the
values. A FAIL means the sentence (named by its section) must be rewritten.
Exit status 1 if anything fails.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "paper/generated"
ABL = ROOT / "results/paper/ablations"
HOLD = ROOT / "results/matrix/eval_hold"

V: dict[str, str] = {m.group(1): m.group(2) for m in re.finditer(
    r"^\\defval\{([^}]*)\}\{(.*)\}\s*$", (GEN / "numbers.tex").read_text(), re.M)}
fails: list[str] = []


def num(key: str) -> float:
    s = V[key].replace("\\ensuremath{-}", "-").replace("\\,", "").replace("=", "").strip()
    if s.startswith("<"):                      # a bound such as "<0.001": just below it
        return float(s[1:]) * 0.9
    return float(s)


def check(where: str, claim: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  [{where}] {claim}" + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(f"[{where}] {claim}")


# ---------------------------------------------------------------- 5.1 main
check("5.1", "the manager's CoT is lower in every seed (episodes where neither fell)",
      V.get("main.cotbothok.allneg") == "yes",
      f"{V.get('main.cotbothok.lo')}..{V.get('main.cotbothok.hi')} %")
check("5.1", "the manager crosses less, progresses less and tracks worse (directions)",
      num("main.ahead.b") < num("main.ahead.a") and num("main.progress.b") < num("main.progress.a")
      and num("main.rmse.b") > num("main.rmse.a"),
      f"ahead p {V['main.ahead.p']}, progress p {V['main.progress.p']}, rmse p {V['main.rmse.p']}")
check("5.1", "most avoided falls are on stairs", num("main.avoided.stairs.pct") > 50,
      f"{V['main.avoided.stairs.pct']} %")

# ------------------------------------------------------- 5.5 manager learns
for t in ("flat", "rough", "slope", "stairs", "steps"):
    check("5.5", f"managers almost always trot on {t}", num(f"hmgr.{t}.trot") >= 0.9, V[f"hmgr.{t}.trot"])
check("5.5", "stones: the only terrain with frequent switches",
      all(num(f"hmgr.stones.switches") > num(f"hmgr.{t}.switches") for t in ("flat", "rough", "slope", "stairs", "steps")),
      f"stones {V['hmgr.stones.switches']}")
check("5.5", "on stairs the managers lower the swing (vs flat)", num("hmgr.stairs.swing") < num("hmgr.flat.swing"),
      f"{V['hmgr.stairs.swing']} vs {V['hmgr.flat.swing']} cm")
check("5.5", "on stairs the step frequency stays within 0.1 Hz of flat ground",
      abs(num("hmgr.stairs.freq") - num("hmgr.flat.freq")) <= 0.1,
      f"{V['hmgr.stairs.freq']} vs {V['hmgr.flat.freq']} Hz")
check("5.5", "on stones: higher swing, lower frequency, shorter stride",
      num("hmgr.stones.swing") > num("hmgr.flat.swing") and num("hmgr.stones.freq") < num("hmgr.flat.freq")
      and num("hmgr.stones.stride") < num("hmgr.flat.stride"),
      f"swing {V['hmgr.stones.swing']}, f {V['hmgr.stones.freq']}, stride {V['hmgr.stones.stride']}")
check("5.5", "crouch at or near the lower body limit (-5 cm) on flat ground", num("hmgr.flat.body") <= -4.0,
      f"{V['hmgr.flat.body']} cm")

# ------------------------------------------------------ 5.6 what it adds
check("5.6", "fixed average subgoal keeps most of the fall and CoT reduction",
      num("kept.fixedmgr.falls") >= 50 and num("kept.fixedmgr.cot") >= 50,
      f"falls {V['kept.fixedmgr.falls']} %, CoT {V['kept.fixedmgr.cot']} %")
check("5.6", "fixed vs manager: differences unresolved",
      min(num("fx_vs_m.falls.p"), num("fx_vs_m.ahead.p"), num("fx_vs_m.cot.p")) >= 0.05,
      f"p {V['fx_vs_m.falls.p']}, {V['fx_vs_m.ahead.p']}, {V['fx_vs_m.cot.p']}")
check("5.6", "preset trot: as economical as the manager (CoT not higher, unresolved)",
      num("abl.preset.stage_a.cot") <= num("preset_vs_m.cot.ref") * 1.05 and num("preset_vs_m.cot.p") >= 0.05,
      f"{V['abl.preset.stage_a.cot']} vs {V['preset_vs_m.cot.ref']}, p {V['preset_vs_m.cot.p']}")
check("5.6", "preset trot falls more than the manager (resolved)",
      num("abl.preset.stage_a.falls") > num("preset_vs_m.falls.ref") and num("preset_vs_m.falls.p") < 0.05,
      f"{V['abl.preset.stage_a.falls']} vs {V['preset_vs_m.falls.ref']}, p {V['preset_vs_m.falls.p']}")
check("5.6", "preset keeps only a small part of the fall reduction", num("kept.preset.falls") < 50,
      f"{V['kept.preset.falls']} %")
check("5.6", "preset falls nearly as often as the nominal trot (unresolved difference)",
      num("preset_vs_w.falls.p") >= 0.05, f"{V['abl.preset.stage_a.falls']} vs {V['preset_vs_w.falls.ref']}, p {V['preset_vs_w.falls.p']}")
if "fx20_vs_m20.cot.ref" in V:
    check("5.6", "20x average subgoal accounts for the 20x manager's saving",
          abs(num("abl.fixedmgr20.stage_a.cot") / num("fx20_vs_m20.cot.ref") - 1) < 0.15
          and num("fx20_vs_w.cot.p") < 0.05,
          f"{V['abl.fixedmgr20.stage_a.cot']} vs {V['fx20_vs_m20.cot.ref']} (manager), "
          f"{V['fx20_vs_w.cot.ref']} worker p {V['fx20_vs_w.cot.p']}")
check("5.6", "strictly blind manager keeps the seed-level benefit",
      num("kept.blindstrict.falls") >= 50 and num("kept.blindstrict.cot") >= 50,
      f"falls {V['kept.blindstrict.falls']} %, CoT {V['kept.blindstrict.cot']} %")
check("5.6", "fixed subgoal tracks speed as well as the manager (unresolved)",
      num("spd.fixed_vs_m.rmse.p") >= 0.05, f"{V['spd.fixed.rmse']} vs {V['spd.manager.rmse']}, p {V['spd.fixed_vs_m.rmse.p']}")

# Terrain view, per manager (5.6 and the discussion): the sentences name seeds 1, 2 and 3.
E = lambda k: num(f"ep.{k}")
check("5.6", "seed 1 blinded crosses more stairs (view holds it back), no stair falls either way",
      E("blindstrict.s1.ahead_stairs.abl") > E("blindstrict.s1.ahead_stairs.ref") and E("blindstrict.s1.ahead_stairs.p") < 0.05
      and E("blindstrict.s1.fell_stairs.abl") == 0 and E("blindstrict.s1.fell_stairs.ref") == 0)
check("5.6", "seed 2 blinded crosses fewer stairs (view helps it climb)",
      E("blindstrict.s2.ahead_stairs.abl") < E("blindstrict.s2.ahead_stairs.ref") and E("blindstrict.s2.ahead_stairs.p") < 0.05)
check("5.6", "seed 3 blinded crosses about as often but falls less on the stairs",
      E("blindstrict.s3.ahead_stairs.p") >= 0.05 and E("blindstrict.s3.fell_stairs.abl") < E("blindstrict.s3.fell_stairs.ref")
      and E("blindstrict.s3.fell_stairs.p") < 0.05)
check("5.6", "seed 3: the constant subgoal halves the stair crossings (blinding does not)",
      E("fixedmgr.s3.ahead_stairs.abl") <= 0.6 * E("fixedmgr.s3.ahead_stairs.ref") and E("fixedmgr.s3.ahead_stairs.p") < 0.05)
check("5.6", "speed: seed 1 raises its swing; seed 2 keeps it at the floor and raises its frequency",
      num("mspeed.s1.swing.hi") > num("mspeed.s1.swing.lo") + 1 and num("mspeed.s2.swing.hi") <= 4.3
      and num("mspeed.s2.freq.hi") > num("mspeed.s2.freq.lo"))
check("5.6", "the fixed subgoal also cuts falls vs the nominal trot (resolved)", num("fx_vs_w.falls.p") < 0.05,
      f"p {V['fx_vs_w.falls.p']}")

# Added after the final review (abstract, 5.1, 5.2, 5.4, 5.6, 6.1, 6.5).
fx_a, fx_f, fx_c = num("abl.fixedmgr.stage_a.ahead"), num("abl.fixedmgr.stage_a.falls"), num("abl.fixedmgr.stage_a.cot")
check("abstract", "average setting: safer than both trots, as economical as the better, crosses less than both",
      fx_f < num("abl.preset.stage_a.falls") and fx_f < num("fx_vs_w.falls.ref")
      and fx_c <= 1.05 * min(num("abl.preset.stage_a.cot"), num("fx_vs_w.cot.ref"))
      and fx_a < num("abl.preset.stage_a.ahead") and fx_a < num("fx_vs_w.ahead.ref"),
      f"falls {fx_f}, CoT {fx_c}, ahead {fx_a}")
check("5.6", "the average setting crosses less than the nominal trot (resolved)", num("fx_vs_w.ahead.p") < 0.05,
      f"p {V['fx_vs_w.ahead.p']}")
check("5.6", "preset has the same mean CoT as the manager (within 5 %, unresolved)",
      abs(num("abl.preset.stage_a.cot") / num("preset_vs_m.cot.ref") - 1) <= 0.05 and num("preset_vs_m.cot.p") >= 0.05)
check("5.1", "exactly one manager circles; the four others walk straight (>= 0.9)",
      V["straight.mgr.circling.n"] == "1" and V["straight.mgr.others.n"] == "4" and num("straight.mgr.others.min") >= 0.9)
check("5.1", "straightness and crossing without the hold: no resolved difference",
      num("main.straight.p") >= 0.05 and num("main.aheadnohold.p") >= 0.05)
check("5.1", "the 0x manager falls less on the highest stairs (resolved)",
      num("mgr0.stairsfalls.b") < num("mgr0.stairsfalls.a") and num("mgr0.stairsfalls.p") < 0.05)
check("5.4", "worker 0 -> 1x lowers the CoT (resolved); manager 0 -> 1x not resolved",
      num("post.w0w1.cot.b") < num("post.w0w1.cot.a") and num("post.w0w1.cot.p") < 0.05 and num("post.m0m1.p") >= 0.05)
check("5.4", "neither pre-specified slope test survives Holm", num("holm.me.slope") >= 0.05 and num("holm.e3.slope") >= 0.05)
check("5.2", "the manager almost never falls below a 15 cm rise (<= 2 % per level)",
      max(num(f"stairs.m.L{k}.falls") for k in range(5)) <= 0.02)
check("5.2", "on 5-9 cm stairs the worker walks close to the commanded 0.5 m/s (>= 0.38)", num("stairs.w.low.speednf.min") >= 0.38)
check("5.9", "of the worker and the manager only the worker reaches the top of the 9 cm stairs",
      num("stairs.w.L2.ahead") > 0 and num("stairs.m.L2.ahead") == 0)
check("5.6", "seed 4: crosses a few stairs only with its view; falls more often with it (both resolved, uncorrected)",
      E("blindstrict.s4.ahead_stairs.abl") < E("blindstrict.s4.ahead_stairs.ref") and E("blindstrict.s4.ahead_stairs.p") < 0.05
      and E("blindstrict.s4.fell.abl") < E("blindstrict.s4.fell.ref") and E("blindstrict.s4.fell.p") < 0.05)
check("5.6", "blinded CoT: lower for seeds 0 and 4, higher for seed 1, each p < 0.001",
      E("blindstrict.s0.cot_bothok.rel") < 0 and E("blindstrict.s1.cot_bothok.rel") > 0 and E("blindstrict.s4.cot_bothok.rel") < 0
      and max(E(f"blindstrict.s{k}.cot_bothok.p") for k in (0, 1, 4)) < 0.001)
check("5.6", "flat scan: no resolved seed-level difference; halves the seed-2 stair crossings",
      min(num(f"flat_vs_m.{k}.p") for k in ("falls", "ahead", "cot", "stairsfalls", "stairsahead")) >= 0.05
      and E("flatscan.s2.ahead_stairs.abl") <= 0.6 * E("flatscan.s2.ahead_stairs.ref") and E("flatscan.s2.ahead_stairs.p") < 0.05)
check("6.1", "most managers use their view (>= 3 of 5, uncorrected); Holm count as stated", int(V["epb.n.any"]) >= 3)
check("6.5", "with seeds 0-2 the managers looked straighter and the crossing cost was unresolved",
      num("main3.straight.b") > num("main3.straight.a") and num("main3.ahead.p") >= 0.05)
check("5.6", "the 20x average keeps most of the 20x saving (>= 80 %)", num("kept.fixedmgr20.cot") >= 80)

print("\nper-seed stair behaviour (episode level, share reaching the far edge of the stairs):")
ep = pd.read_csv(GEN / "episode_level_tests.csv")
for comp in ("blindstrict vs stage_b_task", "fixedmgr vs stage_b_task"):
    g = ep[(ep.comparison == comp) & (ep.metric.isin(["ahead_stairs", "fell_stairs", "fell"]))]
    print(" ", comp)
    for sd, gg in g.groupby("seed"):
        cells = ", ".join(f"{r.metric} {r.ablation:.2f} vs {r.reference:.2f} (p {r.p:.3g})" for r in gg.itertuples())
        print(f"    seed {sd}: {cells}")

print("\nspeed dependence of each manager (0.2 -> 1.0 m/s, flat):")
for sd in range(5):
    k = f"mspeed.s{sd}"
    if f"{k}.swing.lo" in V:
        print(f"    seed {sd}: swing {V[k + '.swing.lo']} -> {V[k + '.swing.hi']} cm, "
              f"f {V[k + '.freq.lo']} -> {V[k + '.freq.hi']} Hz")

# Highest stairs: no controller of the ablation table reaches the far edge.
hi = []
for f in list(ABL.glob("levels_*.csv")) + [HOLD / f"levels_stage_{c}_seed{s}.csv" for c in ("a", "b_task") for s in range(5)]:
    if f.exists():
        d = pd.read_csv(f)
        st = d[(d.terrain == "stairs") & (d.level >= 3)]
        if len(st):
            hi.append((f.stem, (st.exit_side == "+x").mean()))
check("5.6", "no controller crosses the highest stairs", all(a == 0 for _, a in hi),
      ", ".join(f"{n} {a:.2f}" for n, a in hi if a > 0) or f"{len(hi)} runs, all 0")

# ------------------------------------------------------------- robustness
rb = pd.read_csv(GEN / "robustness_per_seed.csv")
check("5.8", "worker and manager almost never fall (worst disturbance <= 2 %)",
      num("rob.stage_a.maxfalls") <= 0.02 and num("rob.stage_b_task.maxfalls") <= 0.02,
      f"{V['rob.stage_a.maxfalls']}, {V['rob.stage_b_task.maxfalls']}")
for c, want in (("prior", "mu03"), ("stage_a", "mu03"), ("stage_b_task", "mu03"), ("e1_end_to_end", "load5")):
    g = rb[rb.cond == c].groupby("pert").progress.mean()
    worst = (g - g["nominal"]).idxmin()
    check("5.8", f"hardest disturbance for {c} is {want}", worst == want, f"worst: {worst}")
m = rb[rb.cond == "stage_b_task"].groupby("pert").progress.mean()
w = rb[rb.cond == "stage_a"].groupby("pert").progress.mean()
slower = [p for p in m.index if p in w.index and m[p] < w[p]]
check("5.8", "the manager progresses more slowly than the worker under every disturbance",
      len(slower) == len(m), f"slower under {len(slower)} of {len(m)}")
check("5.8", "the worker keeps its progress under pushes, payloads, high friction, weak motors (|change| < 0.1 m)",
      all(abs(num(f"robd.stage_a.{p}.progress")) < 0.1 for p in ("push05", "push10", "load3", "load5", "mu10", "motor08")))

# -------------------------------------------------------------- energy
ps = pd.read_csv(ROOT / "results/matrix/per_seed.csv")
a = ps[ps.condition == "stage_b_task"].set_index("seed").hold_cot
b = ps[ps.condition == "stage_b_task_energy20x"].set_index("seed").hold_cot
common = sorted(set(a.index) & set(b.index))
check("5.4", "1x -> 20x lowers the manager's CoT in every seed", all(b[s] < a[s] for s in common),
      ", ".join(f"s{s} {a[s]:.2f}->{b[s]:.2f}" for s in common))
z = ps[ps.condition == "stage_b_task_energy0x"].set_index("seed").hold_cot
check("5.4", "20x is lower than weight 0 in every seed", all(b[s] < z[s] for s in common))
check("5.3", "end-to-end uses about three times the energy (CoT ratio 2.5-3.5)",
      2.5 <= num("e1.e1_end_to_end.cot") / num("e1.stage_a.cot") <= 3.5,
      f"{V['e1.e1_end_to_end.cot']} / {V['e1.stage_a.cot']}")

print(f"\n{len(fails)} claim(s) to rewrite" if fails else "\nall checked claims hold")
sys.exit(1 if fails else 0)
