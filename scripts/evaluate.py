"""Measure a trained policy, or the analytic baseline, under identical conditions.

    python scripts/evaluate.py --run runs/stage_a_seed0
    python scripts/evaluate.py --run runs/stage_a_seed0 --gait trot --terrain stairs
    python scripts/evaluate.py --baseline               # no policy: the TG alone
    python scripts/evaluate.py --run runs/stage_a_seed0 --record

Both halves of every comparison go through this one script. That matters more
than it sounds: a baseline measured by a different script differs from the
policy in whatever else those two scripts do differently, and the resulting
table compares two things that were never the same experiment.

Evaluation is deterministic by construction — no domain randomisation, no
observation noise, commands fixed for the episode, curricula frozen. A number
measured under randomisation is a number about the randomisation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from quadruped.rl.factory import pin_threads  # noqa: E402

pin_threads(1)

import numpy as np  # noqa: E402

from quadruped.envs.base_env import EnvConfig  # noqa: E402
from quadruped.envs.terrain import TERRAIN_KINDS  # noqa: E402
from quadruped.envs.worker_env import SubgoalRanges, WorkerEnv  # noqa: E402
from quadruped.gait.gait_library import GAIT_NAMES  # noqa: E402
from quadruped.utils.metrics import RunAccumulator, format_value  # noqa: E402


def load_policy_and_norm(run_dir: Path, tag: str):
    """``(model, VecNormalize-or-None)``, or ``(None, None)`` for the baseline."""
    from quadruped.rl.checkpoint import load_policy
    model, norm_path = load_policy(run_dir, tag=tag)
    norm = None
    if norm_path is not None:
        import pickle
        with open(norm_path, "rb") as fh:
            norm = pickle.load(fh)
        # Freeze the statistics. Leaving them updating lets evaluation change
        # what it is measuring, and the drift is invisible in the output.
        norm.training = False
        norm.norm_reward = False
    return model, norm


# ----------------------------------------------------------------- methods --
#: What can be evaluated. ``baseline``: the analytic prior alone (fixed gait).
#: ``policy``: the worker under one fixed gait. ``scripted``: the worker under
#: Stage A's random subgoal sampler (every gait, full ranges, a new subgoal
#: every 2 s). ``manager``: the Stage B manager choosing subgoals for its frozen
#: worker (HRL). The last two need ``--manager`` or the worker's own config.
METHODS = ("baseline", "policy", "scripted", "manager")

#: The per-episode subgoal summary columns (the gait-usage figure).
SUBGOAL_FIELDS = ("gait_walk", "gait_trot", "gait_pace", "gait_gallop",
                  "frequency_hz", "swing_height_m", "body_height_delta_m",
                  "stride_x", "gait_switches")


def _policy_fn(model, norm, deterministic: bool = True):
    def act(obs):
        x = obs.reshape(1, -1)
        if norm is not None:
            x = norm.normalize_obs(x)
        action, _ = model.predict(x, deterministic=deterministic)
        return action.reshape(-1)
    return act


def build_method(method: str, *, run_dir: Path | None, manager_dir: Path | None,
                 tag: str, gait: str, terrain: str, seconds: float,
                 deterministic: bool = True, env_overrides: dict | None = None,
                 worker_dir: Path | None = None, render_mode: str | None = None):
    """``(env, act)`` for one evaluation cell; ``act(obs) -> action``.

    Every method gets ``EnvConfig.evaluation`` with the same terrain settings,
    so a difference between methods is a difference between controllers.
    ``env_overrides`` changes ``EnvConfig`` fields for every method alike, e.g.
    the v1 prior flags to evaluate ``runs/stage_a_seed0`` on its own prior.
    ``worker_dir`` runs the ``manager`` over a different worker than the one
    it was trained with, e.g. the Stage C fine-tune of that worker.
    ``render_mode="rgb_array"`` is for ``scripts/record.py``: it rebuilds the
    terrain body outright so the picture shows the ground the robot is on
    (``TerrainBody``); the tables are measured headless, with ``None``.
    """
    from quadruped.rl.config import load_config

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    levels = 1 if terrain == "flat" else 6
    cfg = EnvConfig.evaluation(**{**dict(episode_seconds=seconds,
                                         terrain_kinds=(terrain,),
                                         terrain_levels=levels, terrain_size=12.0),
                                  **(env_overrides or {})})

    if method == "manager":
        from quadruped.envs.manager_env import ManagerEnv
        mcfg = load_config(Path(manager_dir) / "config.resolved.yaml")
        kw = mcfg.manager_kwargs()
        if worker_dir is not None:
            kw["worker_run"] = str(worker_dir)
        env = ManagerEnv(cfg, subgoal_ranges=mcfg.subgoal, render_mode=render_mode,
                         **kw)
        model, norm = load_policy_and_norm(Path(manager_dir), tag)
        return env, _policy_fn(model, norm, deterministic)

    if method == "scripted":
        # Exactly Stage A's distribution: the worker run's own subgoal ranges.
        ranges = load_config(Path(run_dir) / "config.resolved.yaml").subgoal
    else:
        ranges = SubgoalRanges.fixed(gait)
    env = WorkerEnv(cfg, subgoal_ranges=ranges, render_mode=render_mode)
    if method == "baseline":
        return env, lambda obs: np.zeros(env.action_space.shape, dtype=np.float32)
    model, norm = load_policy_and_norm(Path(run_dir), tag)
    return env, _policy_fn(model, norm, deterministic)


def run_episode(env, act, *, seed: int, vx: float, level: int,
                seconds: float) -> tuple[dict, str, dict]:
    """One episode: ``(metrics summary, termination reason, subgoal summary)``.

    Works for a ``WorkerEnv`` (one step = one control step) and a
    ``ManagerEnv`` (one step = ``decimation`` control steps); the metrics are
    always the inner worker env's.
    """
    worker = getattr(env, "worker_env", env)
    obs, _ = env.reset(seed=seed,
                       options={"command": np.array([vx, 0.0, 0.0]),
                                "rebuild_terrain": True,
                                "terrain_level": level})
    depth = worker.rcfg.posture.foot_origin_depth
    sums = np.zeros(4)
    n = 0
    info: dict = {}
    control_steps = int(seconds * worker.control_freq)
    per_step = getattr(env, "decimation", 1)
    for _ in range(-(-control_steps // per_step)):
        before = worker.step_count
        obs, _, term, trunc, info = env.step(act(obs))
        k = worker.step_count - before          # control steps this step covered
        s = worker._subgoal
        sums += k * np.array([s.resolved_frequency(), s.resolved_swing_height(),
                              s.body_height - depth, s.stride_scale[0]])
        n += k
        if term or trunc:
            break
    reason = info.get("termination_reason") or "timeout"
    worker.metrics.fell = reason in ("low", "tilt", "contact")
    summary = worker.metrics.summary()
    means = sums / max(n, 1)
    sub = {f"gait_{g}": summary.get(f"gait_usage_{i}", float("nan"))
           for i, g in enumerate(GAIT_NAMES)}
    sub.update(frequency_hz=means[0], swing_height_m=means[1],
               body_height_delta_m=means[2], stride_x=means[3],
               gait_switches=info.get("gait_switches", float("nan")))
    return summary, reason, sub


def evaluate(
    run_dir: Path | None,
    gait: str,
    terrain: str,
    *,
    episodes: int = 5,
    seconds: float = 20.0,
    vx: float = 0.5,
    level: int = 3,
    tag: str = "last",
    seed: int = 0,
    deterministic: bool = True,
    manager_dir: Path | None = None,
) -> dict:
    """One (gait, terrain) cell of a results table.

    ``manager_dir`` evaluates the Stage B manager over its frozen worker
    instead (``gait`` is then the manager's choice, reported as ``auto``).
    """
    if manager_dir is not None:
        method, label = "manager", f"{Path(manager_dir).name} (manager)"
        gait = "auto"
    elif run_dir is None:
        method, label = "baseline", "TG only"
    else:
        method, label = "policy", run_dir.name
    env, act = build_method(method, run_dir=run_dir, manager_dir=manager_dir,
                            tag=tag, gait=gait, terrain=terrain, seconds=seconds,
                            deterministic=deterministic)
    run = RunAccumulator()
    try:
        for ep in range(episodes):
            summary, _, _ = run_episode(env, act, seed=seed + ep, vx=vx,
                                        level=level, seconds=seconds)
            run.add(summary)
    finally:
        env.close()

    s = run.summary()
    return {
        "gait": gait, "terrain": terrain, "episodes": episodes,
        "policy": label,
        "distance_m": s.get("path_length_m_mean", float("nan")),
        "speed_ms": s.get("mean_speed_ms_mean", float("nan")),
        "vel_rmse": s.get("vel_tracking_rmse_mean", float("nan")),
        "cost_of_transport": s.get("cost_of_transport_mean", float("nan")),
        "power_w": s.get("mean_power_w_mean", float("nan")),
        "slip_per_m": s.get("slip_per_m_mean", float("nan")),
        "fall_rate": s.get("fall_rate", float("nan")),
        "duration_s": s.get("duration_s_mean", float("nan")),
    }


def print_table(rows: list[dict]) -> None:
    hdr = (f"{'gait':8} {'terrain':8} {'dist':>7} {'speed':>7} {'rmse':>7} "
           f"{'CoT':>7} {'P(W)':>7} {'slip/m':>7} {'fall':>6} {'dur':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['gait']:8} {r['terrain']:8} "
              f"{format_value(r['distance_m'])} {format_value(r['speed_ms'], precision=3)} "
              f"{format_value(r['vel_rmse'], precision=3)} {format_value(r['cost_of_transport'])} "
              f"{format_value(r['power_w'], precision=1)} {format_value(r['slip_per_m'], precision=3)} "
              f"{format_value(r['fall_rate'], width=6, precision=2)} "
              f"{format_value(r['duration_s'], width=6, precision=1)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=None,
                    help="run directory containing a checkpoint")
    ap.add_argument("--baseline", action="store_true",
                    help="no policy: the analytic generator alone")
    ap.add_argument("--manager", type=Path, default=None,
                    help="a Stage B run: the manager choosing subgoals for its "
                         "frozen worker (--gait is ignored)")
    ap.add_argument("--tag", default="last")
    ap.add_argument("--gait", default="trot",
                    choices=list(GAIT_NAMES) + ["all"])
    ap.add_argument("--terrain", default="all",
                    choices=list(TERRAIN_KINDS) + ["all"])
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stochastic", action="store_true",
                    help="sample from the policy instead of taking the mean")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    if sum([args.baseline, args.run is not None, args.manager is not None]) != 1:
        ap.error("pass exactly one of --run <dir>, --manager <dir>, --baseline")
    run_dir = None if args.baseline else args.run

    gaits = list(GAIT_NAMES) if args.gait == "all" else [args.gait]
    if args.manager is not None:
        gaits = ["auto"]
    terrains = list(TERRAIN_KINDS) if args.terrain == "all" else [args.terrain]

    label = ("analytic generator (no policy)" if args.baseline
             else f"{args.manager} (manager + frozen worker)" if args.manager
             else str(run_dir))
    print(f"\nevaluating: {label}")
    print(f"{args.episodes} episodes x {args.seconds:.0f} s per cell, "
          f"command {args.vx} m/s, terrain level {args.level}\n")

    rows = []
    for terrain in terrains:
        for gait in gaits:
            rows.append(evaluate(
                run_dir, gait, terrain, episodes=args.episodes,
                seconds=args.seconds, vx=args.vx, level=args.level,
                tag=args.tag, seed=args.seed,
                deterministic=not args.stochastic, manager_dir=args.manager))
    print_table(rows)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
