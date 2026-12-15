"""Supplementary video for the paper (about two minutes, 1280x720, no audio).

    .venv/bin/python paper/scripts/make_video.py [--out paper/supplementary_video.mp4]

Built only from the evaluation clips in deliverables/videos (recorded by scripts/record.py
from the trained policies; each clip's caption shows the run, terrain, command, measured
speed and the gait parameters the manager chose). Title cards are drawn with Pillow;
ffmpeg scales, labels and joins the segments.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
VID = ROOT / "deliverables/videos"
W, H, FPS = 1280, 720, 25
FONT = "DejaVuSans.ttf"
FONT_B = "DejaVuSans-Bold.ttf"
ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-r", str(FPS), "-an"]


def card(path: Path, title: str, lines: list[str], image: Path | None = None) -> None:
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    ft, fl = ImageFont.truetype(FONT_B, 40), ImageFont.truetype(FONT, 28)
    y = 70 if image else 230
    for i, t in enumerate(title.split("\n")):
        d.text((W // 2, y + 52 * i), t, fill=(20, 20, 20), font=ft, anchor="mm")
    y += 52 * len(title.split("\n")) + 30
    for t in lines:
        d.text((W // 2, y), t, fill=(70, 70, 70), font=fl, anchor="mm")
        y += 42
    if image:
        a = Image.open(image).convert("RGB")
        s = min((W - 120) / a.width, (H - y - 30) / a.height)
        a = a.resize((int(a.width * s), int(a.height * s)), Image.LANCZOS)
        im.paste(a, ((W - a.width) // 2, y + 10))
    im.save(path)


def still(png: Path, seconds: float, out: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(png), "-t", str(seconds),
                    "-vf", f"scale={W}:{H}", *ENC, str(out)], check=True)


def clip(src: Path, start: float, seconds: float, out: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(seconds), "-i", str(src),
                    "-vf", f"scale={W}:{H}:flags=lanczos", *ENC, str(out)], check=True)


def pair(left: Path, right: Path, lab_l: str, lab_r: str, start: float, seconds: float, out: Path) -> None:
    hw, hh = W // 2, H // 2
    txt = "drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:fontsize=30:fontcolor=black"
    fc = (f"[0:v]scale={hw}:{hh}[a];[1:v]scale={hw}:{hh}[b];[a][b]hstack=inputs=2,"
          f"pad={W}:{H}:0:{(H - hh) // 2}:white,"
          f"{txt}:text='{lab_l}':x={hw // 2}-text_w/2:y=110,"
          f"{txt}:text='{lab_r}':x={hw + hw // 2}-text_w/2:y=110")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-t", str(seconds), "-i", str(left),
                    "-ss", str(start), "-t", str(seconds), "-i", str(right), "-filter_complex", fc,
                    *ENC, str(out)], check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "paper/supplementary_video.mp4")
    a = ap.parse_args()
    m0 = VID / "4_matrix_manager_seeds/seed0"
    e0, e20 = VID / "5_matrix_manager_energy/w00x", VID / "5_matrix_manager_energy/w20x"
    tmp = Path(tempfile.mkdtemp())
    segs: list[Path] = []

    def add_card(name, title, lines, secs, image=None):
        png = tmp / f"{name}.png"
        card(png, title, lines, image)
        out = tmp / f"{len(segs):02d}_{name}.mp4"
        still(png, secs, out)
        segs.append(out)

    def add_clip(src, start, secs):
        out = tmp / f"{len(segs):02d}_clip.mp4"
        clip(src, start, secs, out)
        segs.append(out)

    add_card("title", "Hierarchical residual reinforcement learning\nfor quadruped locomotion on uneven terrain",
             ["A controlled multi-seed study", "Supplementary video", "Unitree A1 in PyBullet, simulation"], 5)
    add_card("arch", "The controller", ["manager (10 Hz) sets gait parameters  >  worker (50 Hz) corrects a trajectory generator"],
             7, ROOT / "paper/figures/architecture.png")
    add_card("s1", "1. Manager + worker on six terrains",
             ["seed 0; the caption shows the gait parameters the manager chooses"], 3)
    for name, start, secs in (("01_flat_L0_manager", 1, 5), ("02_rough_L3_manager", 1, 6),
                              ("04_slope_L3_manager", 1, 6), ("06_steps_L3_manager", 1, 6),
                              ("08_stairs_L3_manager", 0, 9)):
        add_clip(m0 / f"{name}.mp4", start, secs)
    add_card("s2", "2. The energy term in the manager's reward",
             ["weight 0 (left) vs 20x the default (right), same frozen worker",
              "with 20x the manager lowers swing height and step frequency"], 4)
    out = tmp / f"{len(segs):02d}_pair.mp4"
    pair(e0 / "01_flat_L0_manager.mp4", e20 / "01_flat_L0_manager.mp4", "energy weight 0", "energy weight 20x", 1, 8, out)
    segs.append(out)
    if (e20 / "08_stairs_L3_manager.mp4").exists():
        out = tmp / f"{len(segs):02d}_pair.mp4"
        pair(e0 / "08_stairs_L3_manager.mp4", e20 / "08_stairs_L3_manager.mp4", "energy weight 0", "energy weight 20x", 0, 9, out)
        segs.append(out)
    add_card("s3", "3. Without the trajectory generator",
             ["end-to-end policy, 50 M steps: about 3x the energy", "seed 0 walks along the stairs; seed 2 tries and tips over"], 4)
    add_clip(VID / "6_matrix_baselines/e1_end_to_end_seed0/05_stairs_L3_trot_policy.mp4", 0, 8)
    add_clip(VID / "6_matrix_baselines/e1_end_to_end_seed2/05_stairs_L3_trot_policy.mp4", 0, 8)
    add_card("s4", "4. Limits", ["no controller crosses stepping stones", "no controller climbs stairs above about 9 cm in 20 s"], 4)
    add_clip(m0 / "10_stones_L3_manager.mp4", 0, 6)
    add_clip(m0 / "09_stairs_L5_manager.mp4", 0, 9)
    add_card("end", "Code, data and trained policies",
             ["github.com/amirh8951/hierarchical-rl-quadruped-locomotion"], 5)

    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{s}'\n" for s in segs))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(a.out)], check=True)
    shutil.rmtree(tmp)
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
