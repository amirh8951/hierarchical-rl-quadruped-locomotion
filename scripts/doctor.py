"""Check that this machine can run the project, and say exactly what is missing.

    python scripts/doctor.py

Run this first on any new laptop, server or cluster node. It checks the Python
version, the four required packages, the optional ones, the generated asset, and
that a physics client can actually be created and stepped — which is the check
that matters, because "pybullet imports" and "pybullet works headless" are
different things.

Exit code 0 means everything needed to run the environment is present.
"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

OK, WARN, BAD = "  ok  ", " warn ", " FAIL "


def line(status: str, label: str, detail: str = "") -> None:
    print(f"[{status}] {label:34} {detail}")


def check_python() -> bool:
    v = sys.version_info
    good = (v.major, v.minor) >= (3, 10)
    line(OK if good else BAD, "python >= 3.10",
         f"{platform.python_version()} at {sys.executable}")
    return good


def check_package(name: str, import_name: str | None = None,
                  required: bool = True, note: str = "") -> bool:
    try:
        mod = importlib.import_module(import_name or name)
        version = getattr(mod, "__version__", "?")
        line(OK, name, str(version))
        return True
    except Exception as exc:                      # noqa: BLE001
        line(BAD if required else WARN, name,
             f"missing ({type(exc).__name__}) {note}")
        return not required


def check_assets() -> bool:
    urdf = REPO_ROOT / "assets" / "a1" / "a1.urdf"
    meshes = REPO_ROOT / "assets" / "a1" / "meshes"
    if not urdf.is_file():
        line(BAD, "assets/a1/a1.urdf",
             "missing — run: python scripts/prepare_assets.py")
        return False
    n = len(list(meshes.glob("*"))) if meshes.is_dir() else 0
    text = urdf.read_text()
    absolute = "filename=\"/" in text
    if absolute:
        line(WARN, "assets/a1/a1.urdf",
             "has absolute mesh paths — regenerate with --force to make it portable")
    else:
        line(OK, "assets/a1/a1.urdf", f"{n} mesh files, portable relative paths")
    return True


def check_physics() -> bool:
    """Load the robot and step it. The only check that proves anything."""
    try:
        import pybullet as p

        from quadruped.robot.a1 import A1Robot
        from quadruped.robot.a1_config import RobotConfig

        cfg = RobotConfig.load()
        client = p.connect(p.DIRECT)
        try:
            robot = A1Robot(cfg, client)
            p.setGravity(0, 0, -9.81, physicsClientId=client)
            for _ in range(10):
                p.stepSimulation(physicsClientId=client)
            mass = robot.total_mass()
            n_joints = len(robot.joint_ids)
            good = abs(mass - cfg.mass["total"]) < 1e-3 and n_joints == 12
            line(OK if good else BAD, "headless physics",
                 f"{n_joints} joints, {mass:.3f} kg "
                 f"(expected {cfg.mass['total']:.3f})")
            return good
        finally:
            p.disconnect(physicsClientId=client)
    except Exception as exc:                      # noqa: BLE001
        line(BAD, "headless physics", f"{type(exc).__name__}: {exc}")
        return False


def check_env() -> bool:
    try:
        from quadruped.envs.base_env import EnvConfig
        from quadruped.envs.worker_env import WorkerEnv

        env = WorkerEnv(EnvConfig(episode_seconds=1.0, terrain_size=8.0))
        try:
            import numpy as np
            obs, _ = env.reset(seed=0)
            env.step(np.zeros(env.action_space.shape, dtype=np.float32))
            line(OK, "gymnasium environment",
                 f"obs {obs.shape[0]}, action {env.action_space.shape[0]}")
            return True
        finally:
            env.close()
    except Exception as exc:                      # noqa: BLE001
        line(BAD, "gymnasium environment", f"{type(exc).__name__}: {exc}")
        return False


def main() -> int:
    print(f"\n{platform.platform()}")
    print(f"{os.cpu_count()} logical cores\n")

    required = [
        check_python(),
        check_package("numpy"),
        check_package("pybullet"),
        check_package("gymnasium"),
        check_package("yaml", note="pip install PyYAML"),
        check_assets(),
    ]

    print()
    check_package("torch", required=False,
                  note="— training only (P4+): pip install torch "
                       "--index-url https://download.pytorch.org/whl/cpu")
    check_package("stable_baselines3", required=False,
                  note="— training only (P4+)")
    check_package("PIL", "PIL", required=False,
                  note="— video captions only: pip install Pillow")
    line(OK if shutil.which("ffmpeg") else WARN, "ffmpeg",
         shutil.which("ffmpeg") or "not found — record.py will write PNG frames")
    check_package("pytest", required=False, note="— tests only")

    print()
    required.append(check_physics())
    required.append(check_env())

    print()
    if all(required):
        print("Everything needed to run the environment is present.")
        print("Try:  python scripts/play_gait.py --all")
        return 0
    print("Something above is missing. Start with:")
    print("  pip install -r requirements.txt")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
