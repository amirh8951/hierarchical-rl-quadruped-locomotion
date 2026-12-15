"""Generate a clean, self-contained A1 URDF into ``assets/a1/``.

The stock Unitree URDF is written for ROS/Gazebo and has three properties that
cause real problems under PyBullet. Rather than paper over them at runtime, this
script produces a corrected asset once, so every consumer — simulation, tests,
analysis — sees the same well-formed robot.

What it fixes, and why each matters:

1. **``package://`` mesh URIs.** PyBullet resolves these against the *current
   working directory*, not ``setAdditionalSearchPath``, so the URDF loads from
   one directory and fails from another. Rewritten to absolute paths.

2. **Five links with no ``<inertial>`` tag.** PyBullet silently assigns each a
   default mass of 1 kg, inflating the robot from 13.741 kg to 18.741 kg. A 36%
   mass error would propagate into every Cost-of-Transport and energy figure —
   this project's headline metrics.

3. **A phantom ``base`` root link.** ``base`` is a 1 mm cosmetic box that the
   real trunk hangs from by a fixed joint, and being the URDF root it becomes
   PyBullet's multibody base. Neither available workaround survives contact:
   leaving it at the default 1 kg keeps the mass wrong, while setting it to 0 kg
   makes the entire multibody *static* (gravity stops acting on the robot).
   Even a tiny nonzero mass leaves a near-zero-inertia floating base carrying a
   6 kg fixed child, which is numerically ill-conditioned — under PD control the
   robot rolls over and saturates its actuators. All three were verified
   experimentally. Removing the link outright and promoting ``trunk`` to root
   is the only clean answer, and ``trunk`` already carries a full inertia tensor.

Usage:
    python scripts/prepare_assets.py [--force]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The source is Unitree's own A1 description from https://github.com/unitreerobotics/unitree_ros
#: (BSD-3-Clause), ``robots/a1_description``; the URDF used for this project is byte-identical
#: to its ``urdf/a1.urdf``. Point ``UNITREE_ROS`` at a checkout of that repository, or set
#: ``A1_URDF`` and ``A1_MESHES`` directly. Only needed to regenerate ``assets/a1/``, which is
#: committed.
UNITREE_ROS = Path(os.environ.get("UNITREE_ROS", REPO_ROOT.parent / "unitree_ros"))
SRC_URDF = Path(os.environ.get(
    "A1_URDF", UNITREE_ROS / "robots" / "a1_description" / "urdf" / "a1.urdf"))
SRC_MESHES = UNITREE_ROS / "robots" / "a1_description" / "meshes"
SRC_MESHES_FALLBACK = Path(os.environ.get("A1_MESHES", SRC_MESHES))

OUT_DIR = REPO_ROOT / "assets" / "a1"
OUT_URDF = OUT_DIR / "a1.urdf"
OUT_MESHES = OUT_DIR / "meshes"

PHANTOM_ROOT_LINK = "base"
PHANTOM_ROOT_JOINT = "floating_base"
MESH_URI_PREFIX = "package://a1_description/meshes/"


def resolve_mesh_source() -> Path:
    for candidate in (SRC_MESHES, SRC_MESHES_FALLBACK):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"No mesh directory found. Looked in:\n  {SRC_MESHES}\n  {SRC_MESHES_FALLBACK}"
    )


def add_zero_inertial(link: ET.Element) -> None:
    """Give a link an explicit zero-mass inertial block.

    Collision and visual geometry are preserved — these links still occupy
    space, they simply must not add phantom mass.
    """
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", {"rpy": "0 0 0", "xyz": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": "0.0"})
    ET.SubElement(
        inertial, "inertia",
        {"ixx": "0.0", "ixy": "0.0", "ixz": "0.0",
         "iyy": "0.0", "iyz": "0.0", "izz": "0.0"},
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="regenerate even if the output already exists")
    args = ap.parse_args()

    if OUT_URDF.exists() and not args.force:
        print(f"{OUT_URDF} already exists — pass --force to regenerate.")
        return 0

    if not SRC_URDF.is_file():
        print(f"Source URDF not found: {SRC_URDF}", file=sys.stderr)
        return 1

    mesh_src = resolve_mesh_source()
    OUT_MESHES.mkdir(parents=True, exist_ok=True)
    for mesh in mesh_src.iterdir():
        if mesh.is_file():
            shutil.copy2(mesh, OUT_MESHES / mesh.name)
    print(f"meshes      : {mesh_src}  ->  {OUT_MESHES}")

    tree = ET.parse(SRC_URDF)
    root = tree.getroot()

    # -- 1. repo-relative mesh paths -----------------------------------------
    # Relative to the URDF's own directory, not absolute and not relative to the
    # cwd. PyBullet resolves a bare `meshes/trunk.dae` against the directory the
    # URDF was loaded from, which is the only form that survives the repository
    # being cloned somewhere else, copied to a cluster, or run from any cwd.
    # Verified by loading the URDF from an unrelated directory: 21 joints,
    # 13.741 kg. Absolute paths were the previous behaviour and silently pinned
    # the asset to one machine.
    n_meshes = 0
    for mesh in root.iter("mesh"):
        filename = mesh.get("filename", "")
        if filename.startswith(MESH_URI_PREFIX):
            mesh.set("filename", f"meshes/{filename[len(MESH_URI_PREFIX):]}")
            n_meshes += 1
    print(f"mesh URIs   : rewrote {n_meshes} package:// references to "
          f"URDF-relative paths")

    # -- 1b. duplicate <material> definitions --------------------------------
    # The stock file redefines `orange` 18 times. PyBullet prints a
    # "Duplicate material" warning per repeat, straight to stdout with no
    # trailing newline, which corrupts any table printed alongside it -- it ate
    # the rows of a throughput benchmark before this was fixed. Keep the first
    # full definition of each name and reduce the rest to a bare reference.
    seen: set[str] = set()
    n_dupes = 0
    for parent in root.iter():
        for material in list(parent.findall("material")):
            name = material.get("name")
            if name is None:
                continue
            if name in seen:
                for child in list(material):
                    material.remove(child)
                n_dupes += 1
            elif len(material):
                seen.add(name)
    print(f"materials   : collapsed {n_dupes} duplicate definitions "
          f"({len(seen)} unique)")

    # -- 2. drop the phantom root, promoting trunk ---------------------------
    removed = []
    for link in root.findall("link"):
        if link.get("name") == PHANTOM_ROOT_LINK:
            root.remove(link)
            removed.append(f"link:{PHANTOM_ROOT_LINK}")
    for joint in root.findall("joint"):
        if joint.get("name") == PHANTOM_ROOT_JOINT:
            root.remove(joint)
            removed.append(f"joint:{PHANTOM_ROOT_JOINT}")
    # Gazebo blocks referencing the removed link would dangle.
    for gazebo in root.findall("gazebo"):
        if gazebo.get("reference") == PHANTOM_ROOT_LINK:
            root.remove(gazebo)
            removed.append(f"gazebo:{PHANTOM_ROOT_LINK}")
    print(f"phantom root: removed {', '.join(removed) or 'nothing'} — trunk is now the root link")

    # -- 3. explicit zero inertials for the remaining massless links ---------
    patched = []
    for link in root.findall("link"):
        if link.find("inertial") is None:
            add_zero_inertial(link)
            patched.append(link.get("name", "?"))
    print(f"inertials   : added zero-mass inertial to {len(patched)} link(s): {', '.join(patched)}")

    ET.indent(tree, space="  ")
    tree.write(OUT_URDF, encoding="utf-8", xml_declaration=True)
    print(f"wrote       : {OUT_URDF}")

    # -- verify ---------------------------------------------------------------
    declared = sum(
        float(m.get("value", 0.0))
        for link in root.findall("link")
        for inertial in [link.find("inertial")]
        if inertial is not None
        for m in [inertial.find("mass")]
        if m is not None
    )
    print(f"declared total mass: {declared:.3f} kg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
