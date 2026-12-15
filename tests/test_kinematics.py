"""Kinematics correctness.

Three independent lines of evidence, deliberately not sharing a derivation:

1. ``FK(IK(p)) == p`` — internal consistency of the closed-form solution.
2. Forward kinematics agrees with PyBullet's own link states — catches a wrong
   frame convention or a sign error that a self-consistent pair of functions
   would happily agree on.
3. The analytic Jacobian matches finite differences of forward kinematics.
"""

from __future__ import annotations

import numpy as np
import pytest

from quadruped.robot.a1_config import N_JOINTS, N_LEGS, RobotConfig
from quadruped.robot.kinematics import LegKinematics

RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def cfg() -> RobotConfig:
    return RobotConfig.load()


@pytest.fixture(scope="module")
def kin(cfg: RobotConfig) -> LegKinematics:
    return LegKinematics(cfg)


def random_joints(cfg: RobotConfig, n: int, margin: float = 0.05) -> np.ndarray:
    """Uniform samples strictly inside the joint limits.

    The margin keeps samples off the boundary, where IK's deliberate clamping
    would make an exact round-trip the wrong thing to expect.
    """
    lo = cfg.q_lower + margin
    hi = cfg.q_upper - margin
    return RNG.uniform(lo, hi, size=(n, N_JOINTS))


def random_hanging_joints(cfg: RobotConfig, kin: LegKinematics, n: int,
                          margin: float = 0.05) -> np.ndarray:
    """Random poses restricted to the branch IK actually solves for.

    IK is two-valued (see the kinematics module docstring); it returns the
    "foot hangs below the hip" branch. Sampling the raw joint box would include
    folded-up poses whose round trip is the *equivalent* hanging pose rather
    than the input — a correct answer to a question no gait ever asks.
    Rejection-sample instead, per leg, so every sample is round-trippable.
    """
    kept = np.empty((0, N_JOINTS))
    while len(kept) < n:
        batch = random_joints(cfg, max(n, 256), margin)
        batch = batch[np.all(kin.on_hanging_branch(batch), axis=-1)]
        kept = np.concatenate([kept, batch])
    return kept[:n]


# --------------------------------------------------------------- round trip --
def test_ik_inverts_fk(cfg, kin):
    """IK recovers exactly the joint angles FK was given."""
    q = random_hanging_joints(cfg, kin, 2000)
    q_rt = kin.inverse(kin.forward(q), clip=False)
    assert np.allclose(q, q_rt, atol=1e-9), f"max error {np.abs(q - q_rt).max():.3e}"


def test_fk_inverts_ik(cfg, kin):
    """FK reproduces exactly the foot position IK was asked for.

    Holds on both branches: even when IK returns the *other* solution, that
    solution must still reach the requested point.
    """
    p = kin.forward(random_joints(cfg, 2000))
    p_rt = kin.forward(kin.inverse(p, clip=False))
    err = np.linalg.norm(p - p_rt, axis=-1)
    assert err.max() < 1e-9, f"max error {err.max():.3e} m"


def test_reach_error_zero_inside_workspace(cfg, kin):
    p = kin.forward(random_hanging_joints(cfg, kin, 500))
    assert kin.reach_error(p).max() < 1e-9


def test_ik_always_returns_the_hanging_branch(cfg, kin):
    """Even fed a folded-up pose, IK must come back on the hanging branch."""
    q_any = random_joints(cfg, 1000)
    q_solved = kin.inverse(kin.forward(q_any), clip=False)
    assert np.all(kin.on_hanging_branch(q_solved, tol=1e-9))


def test_nominal_pose_is_on_the_hanging_branch(cfg, kin):
    assert np.all(kin.on_hanging_branch(cfg.q_nominal))


def test_nominal_pose_matches_config(cfg, kin):
    """q_nominal must put the foot at exactly the documented depth."""
    p = kin.forward(cfg.q_nominal)
    assert p.shape == (N_LEGS, 3)
    # Foot directly below the hip, no fore/aft offset.
    assert np.allclose(p[:, 0], 0.0, atol=1e-12)
    # Lateral offset is the abduction offset l1, signed per side.
    assert np.allclose(p[:, 1], cfg.abduction_signs * cfg.kinematics.l1, atol=1e-12)
    # Depth matches the value the config advertises for IK targets.
    assert np.allclose(p[:, 2], -cfg.posture.foot_origin_depth, atol=1e-4)


def test_contact_conversion_round_trip(kin):
    p = kin.forward(np.zeros(N_JOINTS) + [0, 0.8, -1.6] * N_LEGS)
    back = kin.contact_to_link_origin(kin.link_origin_to_contact(p))
    assert np.allclose(p, back)
    # And it is exactly one radius, applied downward.
    assert np.allclose(kin.link_origin_to_contact(p)[..., 2],
                       p[..., 2] - kin.foot_radius)


# ------------------------------------------------------------------ batching --
def test_batch_shapes_and_equivalence(cfg, kin):
    """Leading batch dimensions must not change the answer."""
    q = random_joints(cfg, 24).reshape(2, 3, 4, N_JOINTS)
    p = kin.forward(q)
    assert p.shape == (2, 3, 4, N_LEGS, 3)
    assert kin.inverse(p, clip=False).shape == q.shape
    assert kin.jacobian(q).shape == (2, 3, 4, N_LEGS, 3, 3)

    flat = kin.forward(q.reshape(-1, N_JOINTS))
    assert np.allclose(p.reshape(-1, N_LEGS, 3), flat)


def test_base_frame_helpers_are_inverses(cfg, kin):
    q = random_hanging_joints(cfg, kin, 100)
    p_leg = kin.forward(q)
    p_base = kin.forward_base(q)
    assert np.allclose(p_base - p_leg, cfg.hip_origins)
    assert np.allclose(kin.inverse_base(p_base, clip=False), q, atol=1e-9)


# ------------------------------------------------------------- unreachable --
def test_unreachable_targets_are_projected_not_nan(kin):
    """Out-of-workspace requests must degrade gracefully, never produce NaN."""
    far = np.tile(np.array([0.0, 0.0, -2.0]), (N_LEGS, 1))   # far below
    near = np.tile(np.array([0.0, 0.0, -0.01]), (N_LEGS, 1))  # inside the hip
    for target in (far, near):
        q = kin.inverse(target)
        assert np.all(np.isfinite(q)), "IK produced non-finite joints"
        assert np.all(np.isfinite(kin.forward(q)))


def test_clip_keeps_joints_within_limits(cfg, kin):
    far = np.tile(np.array([0.3, 0.0, -0.9]), (N_LEGS, 1))
    q = kin.inverse(far, clip=True)
    assert np.all(q >= cfg.q_lower - 1e-12)
    assert np.all(q <= cfg.q_upper + 1e-12)


def test_max_reach_is_not_the_naive_sum(cfg):
    """The calf limit, not l2+l3, sets maximum extension."""
    k = cfg.kinematics
    assert cfg.max_reach < k.l2 + k.l3
    assert cfg.max_reach == pytest.approx(0.3587, abs=1e-3)
    assert cfg.min_reach == pytest.approx(0.0891, abs=1e-3)


# ------------------------------------------------------------------ jacobian --
def test_jacobian_matches_finite_differences(cfg, kin):
    q = random_joints(cfg, 40, margin=0.2)
    analytic = kin.jacobian(q)

    eps = 1e-6
    for leg in range(N_LEGS):
        for dof in range(3):
            idx = leg * 3 + dof
            dq = np.zeros(N_JOINTS)
            dq[idx] = eps
            numeric = (kin.forward(q + dq)[:, leg] - kin.forward(q - dq)[:, leg]) / (2 * eps)
            assert np.allclose(analytic[:, leg, :, dof], numeric, atol=1e-6), (
                f"leg {leg} dof {dof}: max error "
                f"{np.abs(analytic[:, leg, :, dof] - numeric).max():.3e}"
            )


# ------------------------------------------------------- cross-check vs sim --
def test_forward_kinematics_matches_pybullet(cfg, kin):
    """Independent confirmation from PyBullet's own forward kinematics.

    The strongest check here: if a frame convention or an axis sign were wrong,
    FK and IK could still invert each other perfectly while both disagreed with
    the actual robot.
    """
    pybullet = pytest.importorskip("pybullet")

    client = pybullet.connect(pybullet.DIRECT)
    try:
        body = pybullet.loadURDF(
            str(cfg.urdf_path), [0, 0, 0], [0, 0, 0, 1],
            useFixedBase=True, physicsClientId=client,
        )
        name_to_joint, name_to_link = {}, {}
        for i in range(pybullet.getNumJoints(body, physicsClientId=client)):
            info = pybullet.getJointInfo(body, i, physicsClientId=client)
            name_to_joint[info[1].decode()] = i
            name_to_link[info[12].decode()] = i

        joint_ids = [name_to_joint[n] for n in cfg.joint_names]
        foot_ids = [name_to_link[n] for n in cfg.foot_links]

        for q in random_joints(cfg, 60):
            for jid, angle in zip(joint_ids, q):
                pybullet.resetJointState(body, jid, float(angle), 0.0,
                                         physicsClientId=client)
            states = pybullet.getLinkStates(body, foot_ids,
                                            computeForwardKinematics=1,
                                            physicsClientId=client)
            # Base is fixed at the origin with identity orientation, so world
            # coordinates are base coordinates.
            sim = np.array([s[4] for s in states])   # URDF link frame origin
            ours = kin.forward_base(q)
            err = np.linalg.norm(sim - ours, axis=-1).max()
            assert err < 1e-6, f"FK disagrees with PyBullet by {err:.3e} m"
    finally:
        pybullet.disconnect(physicsClientId=client)
