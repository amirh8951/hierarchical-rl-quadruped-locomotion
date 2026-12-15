"""PyBullet handle for the Unitree A1.

Owns everything that touches the simulator for one robot instance: loading the
URDF, resolving joint and link indices into this project's canonical
``FR, FL, RR, RL`` order, reading sensors, and applying torques.

Deliberately *not* a Gym environment. It has no reward, no episode, no
observation vector — those live in ``quadruped/envs``. Keeping this layer thin
means the trajectory generator and controllers can be tested against a bare
robot with no RL machinery in the way.

The physics client is passed in rather than created here, so a single process
can host several robots (parallel envs) or reuse a GUI connection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pybullet as p

from quadruped.robot.a1_config import N_JOINTS, N_LEGS, RobotConfig


@dataclass
class RobotState:
    """One snapshot of the robot, in SI units and canonical joint order.

    Everything an observation or reward term could want, gathered in a single
    round-trip to the simulator. Assembling it once per control step avoids the
    scattered ``getJointState`` calls that dominate PyBullet profiles.
    """

    q: np.ndarray            # (12,) joint positions [rad]
    qd: np.ndarray           # (12,) joint velocities [rad/s]
    tau: np.ndarray          # (12,) applied joint torques [N*m]
    base_pos: np.ndarray     # (3,)  world position of the trunk [m]
    base_quat: np.ndarray    # (4,)  world orientation, PyBullet xyzw order
    base_lin_vel: np.ndarray  # (3,) world-frame linear velocity [m/s]
    base_ang_vel: np.ndarray  # (3,) world-frame angular velocity [rad/s]
    foot_pos: np.ndarray     # (4, 3) world position of each foot's contact point
    foot_vel: np.ndarray     # (4, 3) world linear velocity of each foot
    foot_contact: np.ndarray  # (4,) 1.0 if the foot touches anything, else 0.0
    foot_normal_force: np.ndarray  # (4,) total normal contact force [N]

    @property
    def base_rpy(self) -> np.ndarray:
        """(3,) roll, pitch, yaw [rad]."""
        return np.asarray(p.getEulerFromQuaternion(self.base_quat), dtype=np.float64)

    @property
    def rot_base_to_world(self) -> np.ndarray:
        """(3, 3) rotation matrix taking base-frame vectors into the world."""
        return np.asarray(p.getMatrixFromQuaternion(self.base_quat), dtype=np.float64).reshape(3, 3)

    @property
    def projected_gravity(self) -> np.ndarray:
        """Gravity direction expressed in the base frame.

        Preferred over roll/pitch as a policy input: it is continuous
        everywhere, has no gimbal singularity, and is directly measurable by an
        IMU accelerometer on hardware.
        """
        return self.rot_base_to_world.T @ np.array([0.0, 0.0, -1.0])

    @property
    def base_lin_vel_local(self) -> np.ndarray:
        """(3,) linear velocity in the base frame."""
        return self.rot_base_to_world.T @ self.base_lin_vel

    @property
    def base_ang_vel_local(self) -> np.ndarray:
        """(3,) angular velocity in the base frame."""
        return self.rot_base_to_world.T @ self.base_ang_vel


class A1Robot:
    """A single Unitree A1 in a PyBullet world."""

    def __init__(self, config: RobotConfig, client: int, fixed_base: bool = False) -> None:
        """
        Args:
            config: parsed ``configs/robot/a1.yaml``.
            client: PyBullet physics client id.
            fixed_base: hang the trunk in the air. Invaluable for debugging gaits
                — the legs cycle freely with no contact dynamics to confound
                what you are looking at.
        """
        self.cfg = config
        self.client = client
        self.fixed_base = fixed_base

        self.body_id: int = -1
        self.joint_ids: list[int] = []
        self.foot_link_ids: list[int] = []
        self.collision_link_ids: list[int] = []
        self.termination_link_ids: list[int] = []
        self._last_tau = np.zeros(N_JOINTS)

        self._load()

    # ------------------------------------------------------------------ load --
    def _load(self) -> None:
        cfg = self.cfg
        self.body_id = p.loadURDF(
            str(cfg.urdf_path),
            basePosition=[0.0, 0.0, cfg.posture.base_start_height],
            baseOrientation=[0.0, 0.0, 0.0, 1.0],
            useFixedBase=self.fixed_base,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=self.client,
        )
        self._build_index_maps()
        self._disable_default_motors()

    def _build_index_maps(self) -> None:
        """Resolve URDF names to PyBullet indices, in canonical order.

        Ordering by name rather than by URDF declaration order is not merely
        defensive: it makes the whole codebase independent of the URDF's
        internal layout, so swapping in a Go1 or a Solo12 later is a config
        change rather than a hunt for off-by-one bugs.
        """
        cfg = self.cfg
        joint_by_name: dict[str, int] = {}
        link_by_name: dict[str, int] = {}

        for idx in range(p.getNumJoints(self.body_id, physicsClientId=self.client)):
            info = p.getJointInfo(self.body_id, idx, physicsClientId=self.client)
            joint_by_name[info[1].decode()] = idx
            link_by_name[info[12].decode()] = idx

        missing = [n for n in cfg.joint_names if n not in joint_by_name]
        if missing:
            raise RuntimeError(f"URDF is missing expected joints: {missing}")
        self.joint_ids = [joint_by_name[n] for n in cfg.joint_names]

        missing = [n for n in cfg.foot_links if n not in link_by_name]
        if missing:
            raise RuntimeError(f"URDF is missing expected foot links: {missing}")
        self.foot_link_ids = [link_by_name[n] for n in cfg.foot_links]

        # Trunk is the base link (index -1 in PyBullet), not a joint child link.
        self.collision_link_ids = self._resolve_links(cfg.collision_links, link_by_name)
        self.termination_link_ids = self._resolve_links(cfg.termination_links, link_by_name)

    def _resolve_links(self, names, link_by_name) -> list[int]:
        """Link names -> PyBullet indices; the base link (trunk) is index -1."""
        ids = []
        for n in names:
            if n == self.cfg.base_link:
                ids.append(-1)
            elif n in link_by_name:
                ids.append(link_by_name[n])
            else:
                raise RuntimeError(f"URDF has no link named {n!r}")
        return ids

    def total_mass(self) -> float:
        """Sum of all link masses as the simulator sees them, in kg."""
        total = p.getDynamicsInfo(self.body_id, -1, physicsClientId=self.client)[0]
        for idx in range(p.getNumJoints(self.body_id, physicsClientId=self.client)):
            total += p.getDynamicsInfo(self.body_id, idx, physicsClientId=self.client)[0]
        return float(total)

    def _disable_default_motors(self) -> None:
        """Turn off PyBullet's implicit velocity motors.

        Every revolute joint ships with a velocity motor enabled at a large
        default force. Left alone it fights every torque command, and the usual
        symptom is a robot that feels inexplicably stiff. Zeroing the force
        yields true torque control.
        """
        for jid in self.joint_ids:
            p.setJointMotorControl2(
                self.body_id, jid,
                controlMode=p.VELOCITY_CONTROL,
                force=0.0,
                physicsClientId=self.client,
            )
        # Enable torque sensing so we can log true joint torques.
        for jid in self.joint_ids:
            p.enableJointForceTorqueSensor(self.body_id, jid, 1, physicsClientId=self.client)

    # ----------------------------------------------------------------- reset --
    def reset(
        self,
        base_pos: np.ndarray | None = None,
        base_quat: np.ndarray | None = None,
        q: np.ndarray | None = None,
    ) -> None:
        """Teleport the robot to a pose with zero velocity."""
        cfg = self.cfg
        if base_pos is None:
            base_pos = np.array([0.0, 0.0, cfg.posture.base_start_height])
        if base_quat is None:
            base_quat = np.array([0.0, 0.0, 0.0, 1.0])
        if q is None:
            q = cfg.q_nominal

        # Drop every cached contact first: lift the robot clear of the world and
        # let the broadphase see it, which releases each overlapping pair and its
        # contact manifold. Teleporting straight to the new pose kept contact
        # points from the previous episode wherever a foot happened to land near
        # one, and their warm-start impulses changed the first steps (~2.5e-9 in
        # reward). Together with the env's deterministicOverlappingPairs this
        # makes a seeded episode bit-identical whatever ran before it (14 of 14
        # histories; either fix alone: 2 or 10 of 14 still differed).
        p.resetBasePositionAndOrientation(
            self.body_id, [0.0, 0.0, 1000.0], [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client,
        )
        p.performCollisionDetection(physicsClientId=self.client)

        p.resetBasePositionAndOrientation(
            self.body_id, base_pos.tolist(), base_quat.tolist(), physicsClientId=self.client
        )
        p.resetBaseVelocity(
            self.body_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], physicsClientId=self.client
        )
        for jid, angle in zip(self.joint_ids, q):
            p.resetJointState(
                self.body_id, jid, targetValue=float(angle), targetVelocity=0.0,
                physicsClientId=self.client,
            )
        self._last_tau = np.zeros(N_JOINTS)

    # ---------------------------------------------------------------- action --
    def apply_torque(self, tau: np.ndarray) -> None:
        """Command joint torques, saturated to the URDF effort limit."""
        tau = np.clip(np.asarray(tau, dtype=np.float64), -self.cfg.torque_limit, self.cfg.torque_limit)
        p.setJointMotorControlArray(
            self.body_id,
            self.joint_ids,
            controlMode=p.TORQUE_CONTROL,
            forces=tau.tolist(),
            physicsClientId=self.client,
        )
        self._last_tau = tau

    # ---------------------------------------------------------------- sensors --
    def read_joints(self) -> tuple[np.ndarray, np.ndarray]:
        """``(q, qd)`` only — the fast path for the PD inner loop.

        PD runs at simulation rate (500 Hz), ten times per control step, and
        needs nothing but joint positions and velocities. Calling
        :meth:`get_state` there instead costs a base pose query, a base velocity
        query, four link states *with* forward kinematics and velocities, and a
        full contact sweep — all discarded. Measured at ~3x the single-threaded
        throughput on this machine (680 vs 215 steps/s); the margin narrows under
        full parallelism as the machine becomes memory-bound, but it is free.
        """
        states = p.getJointStates(self.body_id, self.joint_ids, physicsClientId=self.client)
        return (
            np.array([s[0] for s in states], dtype=np.float64),
            np.array([s[1] for s in states], dtype=np.float64),
        )

    def get_state(self) -> RobotState:
        """Read a full RobotState in as few simulator calls as possible."""
        joint_states = p.getJointStates(self.body_id, self.joint_ids, physicsClientId=self.client)
        q = np.array([s[0] for s in joint_states], dtype=np.float64)
        qd = np.array([s[1] for s in joint_states], dtype=np.float64)

        base_pos, base_quat = p.getBasePositionAndOrientation(self.body_id, physicsClientId=self.client)
        lin_vel, ang_vel = p.getBaseVelocity(self.body_id, physicsClientId=self.client)

        link_states = p.getLinkStates(
            self.body_id, self.foot_link_ids,
            computeLinkVelocity=1, computeForwardKinematics=1,
            physicsClientId=self.client,
        )
        foot_pos = np.array([s[0] for s in link_states], dtype=np.float64)
        foot_vel = np.array([s[6] for s in link_states], dtype=np.float64)
        # The link origin sits at the centre of the collision sphere; the point
        # that actually touches the ground is one radius lower.
        foot_pos[:, 2] -= self.cfg.kinematics.foot_radius

        contact, normal_force = self._read_contacts()

        return RobotState(
            q=q, qd=qd, tau=self._last_tau.copy(),
            base_pos=np.asarray(base_pos, dtype=np.float64),
            base_quat=np.asarray(base_quat, dtype=np.float64),
            base_lin_vel=np.asarray(lin_vel, dtype=np.float64),
            base_ang_vel=np.asarray(ang_vel, dtype=np.float64),
            foot_pos=foot_pos, foot_vel=foot_vel,
            foot_contact=contact, foot_normal_force=normal_force,
        )

    def _read_contacts(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-foot contact flag and summed normal force.

        One ``getContactPoints`` call for the whole body is markedly cheaper
        than four filtered calls, so we bucket the results by link index.
        """
        contact = np.zeros(N_LEGS)
        force = np.zeros(N_LEGS)
        foot_to_slot = {lid: i for i, lid in enumerate(self.foot_link_ids)}

        for pt in p.getContactPoints(bodyA=self.body_id, physicsClientId=self.client):
            slot = foot_to_slot.get(pt[3])
            if slot is not None:
                contact[slot] = 1.0
                force[slot] += pt[9]
        return contact, force

    def has_undesired_contact(self) -> bool:
        """True if anything other than a foot is touching the world.

        The collision penalty uses this, unchanged since v1. Until T3 it was
        also the termination rule; ``has_termination_contact`` replaced it there.
        """
        allowed = set(self.foot_link_ids)
        for pt in p.getContactPoints(bodyA=self.body_id, physicsClientId=self.client):
            if pt[3] not in allowed:
                return True
        return False

    def _touches(self, link_ids) -> bool:
        wanted = set(link_ids)
        return any(pt[3] in wanted for pt in
                   p.getContactPoints(bodyA=self.body_id, physicsClientId=self.client))

    def has_termination_contact(self) -> bool:
        """True if a ``termination_links`` link (the trunk) touches the world."""
        return self._touches(self.termination_link_ids)

    def has_collision_contact(self) -> bool:
        """True if a ``collision_links`` link (trunk, thighs, calves) touches."""
        return self._touches(self.collision_link_ids)

    # ------------------------------------------------------------- randomise --
    def set_foot_friction(self, friction: float) -> None:
        for lid in self.foot_link_ids:
            p.changeDynamics(self.body_id, lid, lateralFriction=friction, physicsClientId=self.client)

    def set_base_mass_scale(self, scale: float) -> None:
        """Scale trunk mass. PyBullet indexes the base link as -1."""
        p.changeDynamics(
            self.body_id, -1,
            mass=self.cfg.mass["trunk"] * scale,
            physicsClientId=self.client,
        )
