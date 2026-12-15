"""Record videos of the robot walking, for the thesis and for showing people.

    python scripts/record.py                          # 4 gaits on flat ground, the prior alone
    python scripts/record.py --terrain all            # every gait x every terrain
    python scripts/record.py --gait trot --terrain stairs --seconds 15
    python scripts/record.py --documentary            # the full set, captioned
    python scripts/record.py --run runs/stage_a_v2_seed0 --gait all --terrain all --levels 3
    python scripts/record.py --manager runs/stage_b_task_seed0 --terrain all --levels 1,3,5
    python scripts/record.py --manager runs/stage_b_task_seed0 --worker runs/stage_c_seed0 ...
    python scripts/record.py --run runs/e1_end_to_end_seed0 --gait trot --terrain all --levels 3 \
        --env use_trajectory_generator=false action_scale=1.0   # the end-to-end baseline

Videos land in ``videos/`` (or ``--out``) as MP4, with a ``summary.csv`` of
what happened in each. Each frame is captioned with the controller, the terrain
and its level, commanded versus measured speed, the subgoal in force (for the
manager: what it chose), and whether the robot is still upright.

Each clip is one evaluation episode. The env and the controller come from
``evaluate.build_method``, the function behind every results table: the same
``EnvConfig.evaluation``, pinned terrain level, fixed command and seeding. So
``--seed 1000`` films the setup of episode 0 of the matching ``eval_sweep.py``
cell. The one difference is the picture's need: the terrain body is recreated
rather than replaced in place (``TerrainBody``, ``visual=True``), so contacts
can differ slightly from that table row. Measured on 2026-12-04 over 44 clips
(v2 worker on trot, both managers; seed 1000): 37 identical to the table's
episode 0, 7 with the same outcome (fell / crossed / still walking) but a
different distance (by up to 1.2 m). ``summary.csv`` says what each clip showed.

Headless by design
------------------
Rendering uses PyBullet's **software** rasteriser (``ER_TINY_RENDERER``), which
needs no display, no GPU and no OpenGL context. That means this runs unchanged
over SSH on a cluster node, where the trained policies live.

What you are watching, before any training
-------------------------------------------
With no policy loaded the action is zero, so the robot is driven by the analytic
trajectory generator alone. That is the honest "before" half of the comparison.
With the T5 prior, walk and trot walk on flat ground, and pace and gallop walk
only with their narrowed (low) swing heights; on hard terrain the blind prior
falls, which is the argument for the learned layers.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pybullet as p

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import build_method  # noqa: E402  (pins torch to 1 thread)

from quadruped.envs.terrain import TERRAIN_KINDS  # noqa: E402
from quadruped.gait.gait_library import GAIT_NAMES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "videos"


# ------------------------------------------------------------------- overlay --
def _font(size: int):
    from PIL import ImageFont
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def caption(frame: np.ndarray, lines: list[str], colour=(255, 255, 255)) -> np.ndarray:
    """Burn text into a frame. Pillow rather than an ffmpeg filter, so the
    overlay works the same whether or not ffmpeg is available."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    big, small = _font(30), _font(21)

    pad, lh = 14, 30
    height = pad * 2 + lh + (len(lines) - 1) * 26
    draw.rectangle([0, 0, img.width, height], fill=(0, 0, 0, 150))
    draw.text((pad, pad), lines[0], font=big, fill=colour)
    for i, line in enumerate(lines[1:], start=1):
        draw.text((pad, pad + lh + (i - 1) * 26), line, font=small,
                  fill=(220, 220, 220))
    return np.asarray(img)


# -------------------------------------------------------------------- writer --
class VideoWriter:
    """Frames to MP4 through an ffmpeg pipe, or to PNGs if ffmpeg is missing."""

    def __init__(self, path: Path, width: int, height: int, fps: int) -> None:
        self.path = path
        self.fps = fps
        self.frames_dir: Path | None = None
        self.proc: subprocess.Popen | None = None
        path.parent.mkdir(parents=True, exist_ok=True)

        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error",
                 "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                 "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                 "-crf", "20", "-preset", "medium", str(path)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        else:
            self.frames_dir = path.with_suffix("")
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            self._n = 0
            print(f"  ffmpeg not found — writing PNG frames to {self.frames_dir}")

    def append(self, frame: np.ndarray) -> None:
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        else:
            from PIL import Image
            Image.fromarray(frame).save(self.frames_dir / f"{self._n:05d}.png")
            self._n += 1

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                err = self.proc.stderr.read().decode(errors="replace")
                raise RuntimeError(f"ffmpeg failed:\n{err}")


# -------------------------------------------------------------------- camera --
def frame_from(env, width: int, height: int, distance: float = 1.9,
               yaw: float = 50.0, pitch: float = -22.0) -> np.ndarray:
    pos = env.robot.get_state().base_pos.tolist()
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[pos[0], pos[1], pos[2] + 0.05],
        distance=distance, yaw=yaw, pitch=pitch, roll=0, upAxisIndex=2,
        physicsClientId=env.client)
    proj = p.computeProjectionMatrixFOV(
        fov=60, aspect=width / height, nearVal=0.05, farVal=60.0,
        physicsClientId=env.client)
    # TINY_RENDERER: pure software, so this works over SSH with no GPU.
    _, _, rgb, _, _ = p.getCameraImage(
        width, height, view, proj, renderer=p.ER_TINY_RENDERER,
        flags=p.ER_NO_SEGMENTATION_MASK, physicsClientId=env.client)
    return np.asarray(rgb, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]


# ------------------------------------------------------------------- capture --
FALL_REASONS = ("low", "tilt", "contact")
GREEN, RED = (120, 255, 120), (255, 110, 110)


def describe(method: str, gait: str, run_dir, manager_dir, worker_dir,
             env_overrides: dict | None = None) -> tuple[str, str]:
    """``(headline, who)``: the controller in a few words, then the runs behind it."""
    if method == "baseline":
        return gait.upper(), "trajectory generator alone (no learning)"
    if method == "policy" and (env_overrides or {}).get("use_trajectory_generator") is False:
        return "END-TO-END", f"policy {Path(run_dir).name} alone, no trajectory generator"
    if method == "policy":
        return gait.upper(), f"worker {Path(run_dir).name} alone, fixed gait"
    if worker_dir is None:
        from quadruped.rl.config import load_config
        worker_dir = load_config(Path(manager_dir) / "config.resolved.yaml").worker_run
    return ("MANAGER + WORKER",
            f"manager {Path(manager_dir).name}   worker {Path(worker_dir).name}")


def record_clip(method: str, out: Path, *, gait: str = "trot", terrain: str = "flat",
                level: int = 3, seconds: float = 10.0, vx: float = 0.5, seed: int = 0,
                run_dir: Path | None = None, manager_dir: Path | None = None,
                worker_dir: Path | None = None, tag: str = "last",
                width: int = 960, height: int = 540, render_every: int = 2,
                env_overrides: dict | None = None) -> dict:
    """Film one evaluation episode and return what happened in it.

    ``method`` is ``baseline`` (prior alone, fixed ``gait``), ``policy`` (the
    worker in ``run_dir`` on fixed ``gait``) or ``manager`` (the manager in
    ``manager_dir`` over its frozen worker, or over ``worker_dir``). Frames are
    taken inside the worker env's step, so a manager step (5 control steps)
    is filmed at the same frame rate as a worker step. ``env_overrides`` as
    in ``evaluate.build_method`` (e.g. the v1 prior flags).
    """
    level = 0 if terrain == "flat" else int(level)
    env, act = build_method(method, run_dir=run_dir, manager_dir=manager_dir,
                            tag=tag, gait=gait, terrain=terrain, seconds=seconds,
                            worker_dir=worker_dir, env_overrides=env_overrides,
                            render_mode="rgb_array")
    worker = getattr(env, "worker_env", env)
    title, runs = describe(method, gait, run_dir, manager_dir, worker_dir, env_overrides)
    who = "manager chose" if method == "manager" else "subgoal"
    depth = worker.rcfg.posture.foot_origin_depth
    writer = None
    try:
        obs, _ = env.reset(seed=seed, options={"command": np.array([vx, 0.0, 0.0]),
                                               "rebuild_terrain": True,
                                               "terrain_level": level})
        start_x = float(worker.robot.get_state().base_pos[0])
        fps = max(int(round(worker.control_freq / render_every)), 1)
        writer = VideoWriter(out, width, height, fps)

        def shoot(status: str = "upright", colour=GREEN) -> None:
            st = worker.robot.get_state()
            s = worker._subgoal
            writer.append(caption(frame_from(worker, width, height), [
                f"{title}   |   {terrain}, level {level}",
                runs,
                f"t {worker.step_count / worker.control_freq:5.2f} s    "
                f"command {vx:.2f} m/s    measured {st.base_lin_vel_local[0]:+.2f} m/s    "
                f"forward {st.base_pos[0] - start_x:+.1f} m",
                f"{who}: {s.gait.name}   {s.resolved_frequency():.2f} Hz   "
                f"swing {100 * s.resolved_swing_height():.1f} cm   "
                f"stride x{s.stride_scale[0]:.2f}   "
                f"body {100 * (s.body_height - depth):+.1f} cm",
                f"roll {np.degrees(st.base_rpy[0]):+5.1f} deg   "
                f"pitch {np.degrees(st.base_rpy[1]):+5.1f} deg   "
                f"feet down {int(st.foot_contact.sum())}/4   {status}"], colour))

        step = worker.step

        def step_and_film(action):
            result = step(action)
            if worker.step_count % render_every == 0:
                shoot()
            return result

        worker.step = step_and_film        # ManagerEnv steps its worker env 5x
        shoot()
        info: dict = {}
        per_step = getattr(env, "decimation", 1)
        for _ in range(-(-int(seconds * worker.control_freq) // per_step)):
            obs, _, term, trunc, info = env.step(act(obs))
            if term or trunc:
                break
        reason = info.get("termination_reason") or "timeout"
        fell = reason in FALL_REASONS
        if fell:
            status, colour = f"FELL ({reason})", RED
        elif reason == "out_of_bounds":
            status, colour = "CROSSED: reached the end of the 12 m terrain", GREEN
        else:
            status, colour = f"{seconds:.0f} s, still walking", GREEN
        for _ in range(fps):               # hold the last second on screen
            shoot(status, colour)

        worker.metrics.fell = fell
        m = worker.metrics.summary()
        return {"file": out.name, "method": method,
                "gait": "auto" if method == "manager" else gait,
                "terrain": terrain, "level": level, "seed": seed, "vx": vx,
                "termination_reason": reason, "fell": int(fell),
                "crossed": int(reason == "out_of_bounds"),
                "duration_s": m.get("duration_s", float("nan")),
                "net_displacement_m": m.get("net_displacement_m", float("nan")),
                "mean_speed_ms": m.get("mean_speed_ms", float("nan")),
                "vel_tracking_rmse": m.get("vel_tracking_rmse", float("nan"))}
    finally:
        if writer is not None:
            writer.close()
        env.close()


def _record(job: dict) -> dict:
    """Process-pool entry point."""
    out = job.pop("out")
    return record_clip(job.pop("method"), out, **job)


def build_jobs(args, method: str) -> list[dict]:
    if args.documentary:
        pairs = [(g, "flat") for g in GAIT_NAMES]
        pairs += [("trot", t) for t in TERRAIN_KINDS if t != "flat"]
    else:
        gaits = list(GAIT_NAMES) if args.gait == "all" else [args.gait]
        if method == "manager":
            gaits = ["trot"]               # the manager chooses; not a variable
        terrains = list(TERRAIN_KINDS) if args.terrain == "all" else [args.terrain]
        pairs = [(g, t) for t in terrains for g in gaits]
    if args.levels:
        levels = [int(x) for x in str(args.levels).split(",")]
    else:
        levels = [int(round(args.difficulty * 5))]
    jobs, seen = [], set()
    for gait, terrain in pairs:
        for level in ([0] if terrain == "flat" else levels):
            if (gait, terrain, level) in seen:
                continue
            seen.add((gait, terrain, level))
            who = {"baseline": gait, "policy": f"{gait}_policy",
                   "manager": "manager"}[method]
            name = f"{len(jobs) + 1:02d}_{terrain}_L{level}_{who}.mp4"
            jobs.append(dict(
                method=method, out=args.out / name, gait=gait, terrain=terrain,
                level=level, seconds=args.seconds, vx=args.vx, seed=args.seed,
                run_dir=args.run, manager_dir=args.manager, worker_dir=args.worker,
                tag=args.tag, width=args.width, height=args.height,
                render_every=args.render_every, env_overrides=args.env))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait", default="all",
                    choices=list(GAIT_NAMES) + ["all"])
    ap.add_argument("--terrain", default="flat",
                    choices=list(TERRAIN_KINDS) + ["all"])
    ap.add_argument("--documentary", action="store_true",
                    help="every gait on flat, then trot over every terrain")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--render-every", type=int, default=2,
                    help="render 1 frame per N control steps (2 -> 25 fps)")
    ap.add_argument("--levels", default=None,
                    help="terrain levels 0-5, comma-separated (flat is always 0); "
                         "default: round(5 x --difficulty)")
    ap.add_argument("--difficulty", type=float, default=0.6,
                    help="level as a fraction of 5, when --levels is not given")
    ap.add_argument("--seed", type=int, default=0,
                    help="episode seed; 1000 = episode 0 of eval_sweep.py's cells")
    ap.add_argument("--run", type=Path, default=None,
                    help="worker run directory; omit for the analytic generator "
                         "alone (the 'before' half of E1)")
    ap.add_argument("--manager", type=Path, default=None,
                    help="Stage B run: film the manager over its frozen worker")
    ap.add_argument("--worker", type=Path, default=None,
                    help="with --manager: a different worker (e.g. the Stage C one)")
    ap.add_argument("--tag", default="last")
    ap.add_argument("--jobs", type=int, default=1, help="clips recorded in parallel")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--env", nargs="+", default=[], metavar="KEY=VALUE",
                    help="EnvConfig overrides, as in eval_sweep.py (the end-to-end "
                         "baseline needs use_trajectory_generator=false action_scale=1.0)")
    args = ap.parse_args()
    from eval_sweep import parse_env_overrides
    args.env = parse_env_overrides(args.env) or None
    if args.worker is not None and args.manager is None:
        ap.error("--worker needs --manager")
    if args.manager is not None and args.run is not None:
        ap.error("give --run (a worker on fixed gaits) or --manager, not both")
    method = "manager" if args.manager else ("policy" if args.run else "baseline")

    jobs = build_jobs(args, method)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"recording {len(jobs)} clip(s) into {args.out}/\n", flush=True)
    if args.jobs > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as pool:
            rows = list(pool.map(_record, jobs))
    else:
        rows = [_record(dict(j)) for j in jobs]

    import csv
    with open(args.out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'file':34} {'result':18} {'forward':>8} {'speed':>6}")
    for r in rows:
        result = ("FELL " + r["termination_reason"] if r["fell"]
                  else "crossed" if r["crossed"] else "walking at the end")
        print(f"{r['file']:34} {result:18} {r['net_displacement_m']:7.1f}m "
              f"{r['mean_speed_ms']:5.2f}")
    print(f"\n{len(rows)} video(s) and summary.csv in {args.out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
