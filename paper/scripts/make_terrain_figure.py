"""High-resolution terrain figure for the paper: the manager-controlled A1 on each terrain.

    .venv/bin/python paper/scripts/make_terrain_figure.py   # -> paper/figures/fig_terrains.png

Renders one frame per terrain with PyBullet's software renderer at 1600 x 1000 (no caption),
after a few seconds of the manager + worker of seed 0 walking at 0.5 m/s with the heading hold,
and tiles them 3 x 2 (about 4.8k pixels wide, above the journal's 2244-pixel full-width minimum).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "2026-12_t12"))

import heading_hold as hh  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from evaluate import build_method  # noqa: E402
from record import frame_from  # noqa: E402

W, H = 1600, 1000
#            terrain, level, seconds walked, camera yaw, pitch, distance
SHOTS = [("flat", 0, 3.0, 50, -20, 2.0, "(a) flat"),
         ("rough", 5, 3.0, 50, -16, 1.8, "(b) rough, level 5"),
         ("slope", 3, 3.0, 35, -18, 2.4, "(c) slope, level 3"),
         ("steps", 3, 4.0, 40, -30, 2.4, "(d) steps, level 3"),
         ("stairs", 3, 2.5, 0, -12, 2.6, "(e) stairs, level 3"),
         ("stones", 0, 0.6, 40, -38, 2.2, "(f) stones, level 0")]


def shot(terrain, level, seconds, yaw, pitch, dist):
    mgr = ROOT / "runs/matrix/stage_b_task_seed0"
    env, act = build_method("manager", run_dir=ROOT / "runs/matrix/stage_a_seed0", manager_dir=mgr,
                            tag="last", gait="auto", terrain=terrain, seconds=20.0)
    worker = env.worker_env
    try:
        obs, _ = env.reset(seed=1003, options={"command": np.array([0.5, 0.0, 0.0]),
                                               "rebuild_terrain": True, "terrain_level": level})
        target = hh.yaw_of(worker)
        for _ in range(int(seconds * worker.control_freq / env.decimation)):
            err = (target - hh.yaw_of(worker) + np.pi) % (2 * np.pi) - np.pi
            worker.commands._command[2] = float(np.clip(0.5 * err, -1.0, 1.0))
            obs, _, term, trunc, _ = env.step(act(obs))
            if term or trunc:
                break
        return frame_from(worker, W, H, distance=dist, yaw=yaw, pitch=pitch)
    finally:
        env.close()


def main() -> int:
    font = ImageFont.truetype("DejaVuSans.ttf", 46)
    tiles = []
    for terrain, level, secs, yaw, pitch, dist, label in SHOTS:
        im = Image.fromarray(shot(terrain, level, secs, yaw, pitch, dist))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, d.textlength(label, font=font) + 30, 70), fill=(255, 255, 255))
        d.text((15, 10), label, fill=(0, 0, 0), font=font)
        tiles.append(im)
        print("rendered", label, flush=True)
    g = 16
    sheet = Image.new("RGB", (3 * W + 2 * g, 2 * H + g), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 3) * (W + g), (i // 3) * (H + g)))
    out = ROOT / "paper/figures/fig_terrains.png"
    sheet.save(out, dpi=(300, 300))
    print("wrote", out, sheet.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
