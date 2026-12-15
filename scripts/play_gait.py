"""P2: drive the A1 with the open-loop trajectory generator. No RL.

This is the baseline the learned residual will later correct, and the honest
"before" half of the before/after comparison.

    python scripts/play_gait.py --gait trot --render
    python scripts/play_gait.py --gait gallop --render --on-rack
    python scripts/play_gait.py --all                    # benchmark all four

Expect **walk and trot to work, pace to roll, and gallop to fall.** That is the
correct result, not a bug: pace puts both feet of one side down together so the
support line runs directly under the body, and gallop has a suspension phase
with no feet down at all. Neither is stabilisable by an open-loop trajectory —
which is precisely the argument for the learned layer.

Run with ``--on-rack`` first when something looks wrong. With the body fixed in
the air the foot trajectories are visible on their own, with no contact dynamics
confounding what you are seeing.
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
from quadruped.gait.gait_library import GAIT_NAMES, gait_index, get_gait  # noqa: E402
from quadruped.gait.trajectory_generator import Subgoal, TrajectoryGenerator  # noqa: E402
from quadruped.robot.a1 import A1Robot  # noqa: E402
from quadruped.robot.a1_config import RobotConfig  # noqa: E402
from quadruped.robot.kinematics import LegKinematics  # noqa: E402
from quadruped.utils.metrics import (  # noqa: E402
    EpisodeAccumulator,
    format_value,
    mechanical_power,
)


def run_gait(
    gait_name: str,
    cfg: RobotConfig,
    *,
    render: bool = False,
    on_rack: bool = False,
    seconds: float = 8.0,
    vx: float = 0.5,
    vy: float = 0.0,
    yaw_rate: float = 0.0,
    profile: str = "cubic",
    body_height: float | None = None,
    trace_feet: bool = False,
    kp: float | None = None,
    kd: float | None = None,
) -> dict:
    """Run one gait open-loop and return summary metrics."""
    gait = get_gait(gait_name)
    height = cfg.posture.foot_origin_depth if body_height is None else body_height

    client = p.connect(p.GUI if render else p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        p.setGravity(0, 0, -9.81, physicsClientId=client)
        p.setTimeStep(cfg.control.sim_dt, physicsClientId=client)
        plane = p.loadURDF("plane.urdf", physicsClientId=client)
        p.changeDynamics(plane, -1, lateralFriction=1.0, physicsClientId=client)

        if render:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
            p.resetDebugVisualizerCamera(1.6, 50, -20, [0, 0, 0.25],
                                         physicsClientId=client)
            p.addUserDebugText(
                f"{gait_name.upper()}   cmd vx = {vx:.2f} m/s",
                [0, 0, 0.55], textColorRGB=[0, 0, 0], textSize=1.6,
                physicsClientId=client,
            )
            # Reference stripes every 0.5 m, so forward progress is visible even
            # with the camera following the robot.
            for m in range(-1, 12):
                shade = [0.75, 0.2, 0.2] if m % 2 == 0 else [0.4, 0.4, 0.4]
                p.addUserDebugLine([m * 0.5, -0.6, 0.001], [m * 0.5, 0.6, 0.001],
                                   shade, 2, physicsClientId=client)

        robot = A1Robot(cfg, client, fixed_base=on_rack)
        kin = LegKinematics(cfg)
        tg = TrajectoryGenerator(cfg, kin, swing_profile=profile)
        pd = PDController(
            cfg.control.kp if kp is None else kp,
            cfg.control.kd if kd is None else kd,
            cfg.torque_limit,
        )

        # Start the robot standing in the pose the generator will ask for, so
        # the first control step is not a step change the PD has to chase.
        out = tg.reset(gait, phase=0.0, body_height=height)
        robot.reset(q=out.q_ref)
        for _ in range(10):
            p.stepSimulation(physicsClientId=client)

        subgoal = Subgoal(gait=gait, body_height=height)
        command = np.array([vx, vy, yaw_rate])

        n_control = int(seconds * cfg.control.control_freq)
        substeps = cfg.control.sim_steps_per_control_step
        dt = cfg.control.control_dt

        start_xy = robot.get_state().base_pos[:2].copy()
        # One implementation of every metric, shared with the RL envs. In
        # particular CoT is gated on distance travelled here, so the on-rack runs
        # report "—" instead of the meaningless 972431 they used to.
        acc = EpisodeAccumulator(mass_kg=cfg.mass["total"], dt=dt,
                                 n_gaits=len(GAIT_NAMES))
        gait_idx = gait_index(gait)
        vxs, reach = [], []
        fell_at = None
        prev_foot = None

        for k in range(n_control):
            st = robot.get_state()
            out = tg.step(dt, subgoal, command, v_actual=st.base_lin_vel)
            q_target = out.q_ref

            if trace_feet and render:
                foot_w = st.foot_pos
                if prev_foot is not None:
                    for i in range(4):
                        if out.schedule.in_swing[i]:
                            p.addUserDebugLine(prev_foot[i], foot_w[i],
                                               [1, 0.4, 0], 2, 4.0,
                                               physicsClientId=client)
                prev_foot = foot_w.copy()

            # PD runs at SIMULATION rate; only q_target is held across the
            # control step. See README section 2 -- sampling the damping term at
            # control rate destabilises this robot.
            #
            # Power is integrated here too, not once per control step: tau and
            # qd both swing within a control step, so sampling at 50 Hz
            # under-counts the energy the robot actually spent.
            step_power = 0.0
            last_tau = np.zeros(12)
            for _ in range(substeps):
                q, qd = robot.read_joints()
                tau = pd.compute(q_target, q, qd)
                robot.apply_torque(tau)
                p.stepSimulation(physicsClientId=client)
                step_power += mechanical_power(tau, qd)
                last_tau = tau
                if render:
                    time.sleep(cfg.control.sim_dt)
            step_power /= substeps

            if render and not on_rack:
                # Track the robot, or it walks out of frame within a few seconds.
                p.resetDebugVisualizerCamera(
                    1.6, 50, -20, robot.get_state().base_pos.tolist(),
                    physicsClientId=client,
                )

            st = robot.get_state()
            acc.update(
                tau=last_tau, qd=st.qd,
                base_pos=st.base_pos, base_rpy=st.base_rpy,
                base_lin_vel_local=st.base_lin_vel_local,
                base_ang_vel_local=st.base_ang_vel_local,
                command=command,
                foot_pos=st.foot_pos, foot_contact=st.foot_contact,
                gait_index=gait_idx,
                power_w=step_power,
            )
            vxs.append(st.base_lin_vel[0])
            reach.append(out.reach_error.max())

            if not on_rack and fell_at is None:
                if st.base_pos[2] < 0.15 or abs(st.base_rpy[0]) > 0.8 or abs(st.base_rpy[1]) > 0.8:
                    fell_at = k * dt
                    acc.fell = True

        if render:
            time.sleep(1.5)   # hold the final frame before the window closes

        st = robot.get_state()
        summary = acc.summary()
        travelled_x = float(st.base_pos[0] - start_xy[0])
        # Ignore the first second while the gait settles into steady state.
        # Kept signed and separate from the accumulator's unsigned path length:
        # a robot dragging itself *backwards* against the command is a failure
        # mode we have actually hit, and only a signed number shows it.
        warm = cfg.control.control_freq
        mean_vx = float(np.mean(vxs[warm:])) if len(vxs) > warm else float(np.mean(vxs))

        return {
            **summary,
            "gait": gait_name,
            "survived": fell_at is None,
            "fell_at": fell_at,
            "distance": summary["net_displacement_m"],
            "travelled_x": travelled_x,
            "mean_vx": mean_vx,
            "cmd_vx": vx,
            "vx_error_pct": 100.0 * abs(mean_vx - vx) / max(abs(vx), 1e-6),
            "mean_height": summary["mean_height_m"],
            "mean_power_W": summary["mean_power_w"],
            "max_reach_error_mm": float(np.max(reach) * 1000.0),
            "min_feet_down": gait.min_feet_down(),
        }
    finally:
        p.disconnect(physicsClientId=client)


def print_table(rows: list[dict]) -> None:
    hdr = (f"{'gait':8} {'ok':>4} {'dist':>7} {'vx':>7} {'cmd':>6} {'err%':>7} "
           f"{'roll°':>7} {'pitch°':>7} {'P(W)':>7} {'CoT':>7} {'slip/m':>7} "
           f"{'reach':>7} {'feet':>5}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        ok = " ok " if r["survived"] else "FELL"
        # CoT and slip/m go through format_value: both are undefined when the
        # robot did not travel, and "—" says so where a number would lie.
        print(f"{r['gait']:8} {ok:>4} {r['distance']:7.2f} {r['mean_vx']:7.3f} "
              f"{r['cmd_vx']:6.2f} {r['vx_error_pct']:7.1f} "
              f"{r['mean_abs_roll_deg']:7.2f} {r['mean_abs_pitch_deg']:7.2f} "
              f"{r['mean_power_W']:7.1f} {format_value(r['cost_of_transport'])} "
              f"{format_value(r['slip_per_m'], precision=3)} "
              f"{r['max_reach_error_mm']:6.1f}m {r['min_feet_down']:5}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait", default="trot", choices=list(GAIT_NAMES))
    ap.add_argument("--all", action="store_true", help="run every gait and tabulate")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--on-rack", action="store_true", help="fix the base in the air")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--vx", type=float, default=0.5)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--yaw-rate", type=float, default=0.0)
    ap.add_argument("--profile", default="cubic",
                    choices=["cubic", "sine", "cycloid", "bezier"])
    ap.add_argument("--body-height", type=float, default=None)
    ap.add_argument("--trace-feet", action="store_true",
                    help="draw swing-phase foot paths (needs --render)")
    args = ap.parse_args()

    cfg = RobotConfig.load()
    gaits = list(GAIT_NAMES) if args.all else [args.gait]

    rows = []
    for name in gaits:
        rows.append(run_gait(
            name, cfg,
            render=args.render, on_rack=args.on_rack, seconds=args.seconds,
            vx=args.vx, vy=args.vy, yaw_rate=args.yaw_rate,
            profile=args.profile, body_height=args.body_height,
            trace_feet=args.trace_feet,
        ))

    print()
    print_table(rows)
    print()
    for r in rows:
        if not r["survived"]:
            print(f"  {r['gait']}: fell at t={r['fell_at']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
