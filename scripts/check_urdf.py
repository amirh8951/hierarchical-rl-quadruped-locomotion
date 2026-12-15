"""P0 sanity check: does the A1 load, and does it stand?

Verifies that what ``configs/robot/a1.yaml`` claims matches what PyBullet
actually builds from the URDF, then runs a PD stand test. Every later phase
assumes these numbers, so a mismatch here would silently poison everything
downstream.

Usage:
    python scripts/check_urdf.py                # headless
    python scripts/check_urdf.py --render       # watch it stand
    python scripts/check_urdf.py --render --on-rack   # hang it in the air
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quadruped.control.pd_controller import PDController  # noqa: E402
from quadruped.robot.a1 import A1Robot  # noqa: E402
from quadruped.robot.a1_config import N_JOINTS, RobotConfig  # noqa: E402

PASS, FAIL = "  ok ", "FAIL "
_failures: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"{PASS if ok else FAIL} {label}{('  — ' + detail) if detail else ''}")
    if not ok:
        _failures.append(label)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true", help="open the PyBullet GUI")
    ap.add_argument("--on-rack", action="store_true", help="fix the base in the air")
    ap.add_argument("--seconds", type=float, default=2.0, help="stand-test duration")
    args = ap.parse_args()

    cfg = RobotConfig.load()

    print("=" * 72)
    print(f"  {cfg.name.upper()}  —  {cfg.urdf_path}")
    print("=" * 72)

    check("URDF file exists", cfg.urdf_path.is_file(), str(cfg.urdf_path))
    check(
        "URDF has no unresolved package:// refs",
        "package://" not in cfg.urdf_path.read_text(),
    )

    # ------------------------------------------------------------------ setup --
    client = p.connect(p.GUI if args.render else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    p.setTimeStep(cfg.control.sim_dt, physicsClientId=client)
    p.loadURDF("plane.urdf", physicsClientId=client)
    if args.render:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
        p.resetDebugVisualizerCamera(1.2, 45, -25, [0, 0, 0.25], physicsClientId=client)

    robot = A1Robot(cfg, client, fixed_base=args.on_rack)

    # ------------------------------------------------------------- structure --
    print("\n--- structure " + "-" * 58)
    check("12 revolute joints resolved", len(robot.joint_ids) == N_JOINTS,
          f"indices {robot.joint_ids}")
    check("4 foot links resolved", len(robot.foot_link_ids) == 4,
          f"indices {robot.foot_link_ids}")

    print("\n  joint                 idx      lower      upper   effort   vel")
    for name, jid in zip(cfg.joint_names, robot.joint_ids):
        info = p.getJointInfo(robot.body_id, jid, physicsClientId=client)
        print(f"  {name:20} {jid:4}  {info[8]:9.4f}  {info[9]:9.4f} "
              f"{info[10]:8.1f} {info[11]:6.1f}")

    urdf_lower = np.array([p.getJointInfo(robot.body_id, j, physicsClientId=client)[8]
                           for j in robot.joint_ids])
    urdf_upper = np.array([p.getJointInfo(robot.body_id, j, physicsClientId=client)[9]
                           for j in robot.joint_ids])
    check("config joint limits match URDF",
          np.allclose(urdf_lower, cfg.q_lower) and np.allclose(urdf_upper, cfg.q_upper))

    # ------------------------------------------------------------------ mass --
    print("\n--- mass " + "-" * 63)
    total = robot.total_mass()
    print(f"  simulated total mass : {total:.3f} kg")
    print(f"  config total mass    : {cfg.mass['total']:.3f} kg")
    if args.on_rack:
        # PyBullet reports a fixed base as 0 kg, so the trunk's 6 kg vanishes
        # from the sum. Nothing is wrong with the model; the check simply does
        # not apply in this mode.
        print("  (skipped: a fixed base reports 0 kg, hiding the trunk mass)")
    else:
        check("total mass matches config",
              abs(total - cfg.mass["total"]) < 1e-3,
              f"delta {total - cfg.mass['total']:+.4f} kg")

    # ------------------------------------------------------------ kinematics --
    print("\n--- nominal posture " + "-" * 52)
    robot.reset()
    for _ in range(3):
        p.stepSimulation(physicsClientId=client)
    st = robot.get_state()
    hip_z = np.array([
        p.getLinkState(robot.body_id, jid, computeForwardKinematics=1,
                       physicsClientId=client)[0][2]
        for jid in robot.joint_ids[0::3]
    ])
    # st.foot_pos is the *contact point*, one foot radius below the link origin,
    # so it must be compared against contact_depth rather than foot_origin_depth.
    depth = float(np.mean(hip_z - st.foot_pos[:, 2]))
    print(f"  q_nominal            : {np.asarray(cfg.posture.q_nominal)}")
    print(f"  hip -> foot origin   : {depth - cfg.kinematics.foot_radius:.4f} m"
          f"   (config: {cfg.posture.foot_origin_depth:.4f} m)")
    print(f"  hip -> contact point : {depth:.4f} m"
          f"   (config: {cfg.contact_depth:.4f} m)")
    check("nominal pose gives expected stand height",
          abs(depth - cfg.contact_depth) < 0.005,
          f"delta {depth - cfg.contact_depth:+.4f} m")

    # ------------------------------------------------------------ stand test --
    print("\n--- PD stand test " + "-" * 54)
    pd = PDController(cfg.control.kp, cfg.control.kd, cfg.torque_limit)
    print(f"  {pd}")
    robot.reset()

    # The PD loop runs at SIMULATION rate, not control rate. Only the target
    # q_target is held across a control step; the torque is recomputed every
    # physics step from fresh q, qd. Sampling the damping term at 50 Hz instead
    # leaves a 20 ms zero-order hold on -Kd*qd, which is enough to drive this
    # robot unstable — it saturates its actuators and rolls over. Aractingi et
    # al. (2023) make the same split: policy at 100 Hz, PD beneath it at 1 kHz.
    n_control_steps = int(args.seconds * cfg.control.control_freq)
    substeps = cfg.control.sim_steps_per_control_step
    heights, torques = [], []

    q_target = cfg.q_nominal  # what a policy would emit, held for one control step
    for _ in range(n_control_steps):
        st = robot.get_state()
        heights.append(st.base_pos[2])
        peak = 0.0
        for _ in range(substeps):
            st_inner = robot.get_state()
            tau = pd.compute(q_target, st_inner.q, st_inner.qd)
            robot.apply_torque(tau)
            p.stepSimulation(physicsClientId=client)
            peak = max(peak, float(np.abs(tau).max()))
            if args.render:
                time.sleep(cfg.control.sim_dt)
        torques.append(peak)

    st = robot.get_state()
    settled = float(np.mean(heights[-len(heights) // 4:]))
    print(f"  base height  start {heights[0]:.4f} m  ->  settled {settled:.4f} m")
    print(f"  peak |torque|       : {max(torques):.2f} N*m  (limit {cfg.limits.torque})")
    print(f"  feet in contact     : {int(st.foot_contact.sum())} / 4")
    print(f"  roll, pitch         : {np.degrees(st.base_rpy[:2])} deg")

    if not args.on_rack:
        check("robot did not collapse", settled > 0.18, f"settled at {settled:.4f} m")
        check("all four feet on the ground", st.foot_contact.sum() == 4)
        check("body stayed level", np.all(np.abs(st.base_rpy[:2]) < 0.15),
              f"rpy {np.degrees(st.base_rpy[:2]).round(2)} deg")
        check("no non-foot contact", not robot.has_undesired_contact())
        check("torque within limit", max(torques) <= cfg.limits.torque + 1e-6)

    p.disconnect(physicsClientId=client)

    print("\n" + "=" * 72)
    if _failures:
        print(f"  {len(_failures)} CHECK(S) FAILED: " + ", ".join(_failures))
        return 1
    print("  all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
