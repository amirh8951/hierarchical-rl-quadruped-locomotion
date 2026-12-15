"""Tests for quadruped/envs/heightmap.py.

The important ones cross-check the fast array backend against real ray casts on
terrain whose height is known in closed form. A scanner that agrees only with
itself would let a transposed pattern, a dropped yaw rotation, or a sign flip
through unnoticed.
"""

from __future__ import annotations

import numpy as np
import pybullet as p
import pytest

from quadruped.envs.heightmap import (
    BASE_PATTERN,
    FOOT_PATTERN,
    HeightScanner,
    ScanPattern,
    base_scanner,
    concentric_pattern,
    foot_scanner,
    grid_pattern,
)
from quadruped.envs.terrain import TERRAIN_KINDS, Terrain, TerrainBody, make_terrain

SIZE = 8.0


@pytest.fixture
def client():
    cid = p.connect(p.DIRECT)
    yield cid
    p.disconnect(physicsClientId=cid)


def _ramp(grade: float = 0.2, n: int = 201, hs: float = 0.05) -> Terrain:
    """Closed-form terrain: height is exactly ``grade * x``, flat in y."""
    x = (np.arange(n) - (n - 1) / 2) * hs
    return Terrain(heights=np.tile(x[:, None] * grade, (1, n)), horizontal_scale=hs)


# ------------------------------------------------------------------ patterns --
def test_foot_pattern_has_the_documented_twenty_five_points():
    assert len(FOOT_PATTERN) == 25          # 1 + 6 + 8 + 10
    assert FOOT_PATTERN.radius == pytest.approx(0.10)


def test_base_pattern_has_the_documented_seventy_seven_points():
    assert len(BASE_PATTERN) == 77          # 11 x 7


def test_concentric_rings_sit_at_their_stated_radii():
    pat = concentric_pattern(radii=(0.0, 0.05), counts=(1, 4))
    r = np.linalg.norm(pat.offsets, axis=1)
    assert len(pat) == 5
    assert r[0] == pytest.approx(0.0)
    assert r[1:] == pytest.approx(0.05)


def test_concentric_ring_points_are_evenly_spread():
    pat = concentric_pattern(radii=(0.0, 0.06), counts=(1, 8))
    ang = np.sort(np.arctan2(pat.offsets[1:, 1], pat.offsets[1:, 0]))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
    assert gaps == pytest.approx(np.full(8, 2 * np.pi / 8))


def test_base_grid_looks_forward_not_backward():
    pat = grid_pattern(n_forward=4, n_lateral=3, spacing=0.15, forward_offset=0.3)
    assert len(pat) == 12
    assert pat.offsets[:, 0].min() == pytest.approx(0.30)
    assert pat.offsets[:, 0].max() == pytest.approx(0.30 + 3 * 0.15)
    # ...and is symmetric across the body axis.
    assert pat.offsets[:, 1].min() == pytest.approx(-pat.offsets[:, 1].max())


def test_mismatched_radii_and_counts_are_rejected():
    with pytest.raises(ValueError, match="same length"):
        concentric_pattern(radii=(0.0, 0.1), counts=(1,))


def test_pattern_shape_is_validated():
    with pytest.raises(ValueError, match=r"\(n, 2\)"):
        ScanPattern(np.zeros((4, 3)))


# ------------------------------------------------------------ sample points --
def test_sample_points_translate_to_the_origin():
    scanner = HeightScanner(ScanPattern(np.array([[0.1, 0.0], [0.0, 0.2]])),
                            terrain=make_terrain("flat", size=SIZE))
    pts = scanner.sample_points(np.array([[1.0, 2.0]]), yaw=0.0)
    assert pts.shape == (1, 2, 2)
    assert pts[0, 0] == pytest.approx([1.1, 2.0])
    assert pts[0, 1] == pytest.approx([1.0, 2.2])


def test_sample_points_rotate_with_yaw():
    """A 90 deg yaw sends a forward sample to the robot's left."""
    scanner = HeightScanner(ScanPattern(np.array([[0.1, 0.0]])),
                            terrain=make_terrain("flat", size=SIZE))
    pts = scanner.sample_points(np.array([[0.0, 0.0]]), yaw=np.pi / 2)
    assert pts[0, 0] == pytest.approx([0.0, 0.1], abs=1e-12)


def test_sample_points_handle_several_origins():
    scanner = foot_scanner(make_terrain("flat", size=SIZE))
    origins = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert scanner.sample_points(origins, 0.3).shape == (4, 25, 2)


# ----------------------------------------------------------- sign convention --
def test_a_reading_is_positive_when_the_ground_is_below():
    scanner = foot_scanner(make_terrain("flat", size=SIZE))
    readings = scanner.scan(np.array([[0.0, 0.0]]), yaw=0.0, reference_z=0.30)
    assert readings.shape == (1, 25)
    assert readings == pytest.approx(np.full((1, 25), 0.30))


def test_a_reading_is_negative_when_the_ground_is_above():
    """An obstacle taller than the reference reads negative."""
    t = Terrain(heights=np.full((81, 81), 0.25), horizontal_scale=0.05)
    scanner = foot_scanner(t)
    readings = scanner.scan(np.array([[0.0, 0.0]]), yaw=0.0, reference_z=0.05)
    assert readings == pytest.approx(np.full((1, 25), -0.20))


def test_readings_are_clipped_at_the_configured_limit():
    """A 1 m void and a 3 m void should read the same: do not step there."""
    t = make_terrain("stones", difficulty=1.0, rng=0, size=SIZE)
    scanner = foot_scanner(t, clip=0.5)
    readings = scanner.scan(np.array([[2.0, 2.0]]), yaw=0.0, reference_z=0.3)
    assert readings.max() <= 0.5 + 1e-12
    assert readings.min() >= -0.5 - 1e-12


def test_per_origin_reference_heights_are_applied_independently():
    scanner = foot_scanner(make_terrain("flat", size=SIZE))
    readings = scanner.scan(np.zeros((3, 2)), yaw=0.0,
                            reference_z=np.array([0.1, 0.2, 0.3]))
    assert readings[:, 0] == pytest.approx([0.1, 0.2, 0.3])


def test_scan_flat_matches_the_flattened_scan():
    scanner = foot_scanner(make_terrain("rough", difficulty=1.0, rng=0, size=SIZE))
    origins = np.array([[0.5, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5]])
    a = scanner.scan(origins, 0.4, 0.3)
    b = scanner.scan_flat(origins, 0.4, 0.3)
    assert b.shape == (100,)
    assert b == pytest.approx(a.ravel())


# ------------------------------------------------------ closed-form geometry --
def test_readings_on_a_ramp_match_the_closed_form():
    """Height is exactly 0.2*x, so every sample's expected value is known."""
    t = _ramp(grade=0.2)
    scanner = HeightScanner(BASE_PATTERN, terrain=t)
    origin = np.array([[1.0, 0.5]])
    readings = scanner.scan(origin, yaw=0.0, reference_z=0.4)
    pts = scanner.sample_points(origin, yaw=0.0)
    expected = 0.4 - 0.2 * pts[..., 0]
    assert readings == pytest.approx(expected, abs=1e-9)


def test_readings_on_stairs_match_the_closed_form():
    t = make_terrain("stairs", difficulty=1.0, rng=0, size=SIZE, spawn_radius=0.0)
    rise, run = t.metadata["rise"], t.metadata["run"]
    scanner = HeightScanner(ScanPattern(np.array([[0.0, 0.0]])), terrain=t)
    for k in (0, 1, 3, -2):
        x = (k + 0.5) * run
        got = scanner.scan(np.array([[x, 0.0]]), yaw=0.0, reference_z=0.0)
        assert got[0, 0] == pytest.approx(-k * rise, abs=1e-9)


def test_a_yawed_scan_reads_the_terrain_the_robot_is_facing():
    """On a ramp rising in +x, facing +y must read level ground ahead."""
    scanner = HeightScanner(grid_pattern(n_forward=5, n_lateral=1, spacing=0.2),
                            terrain=_ramp(grade=0.2))
    facing_x = scanner.scan(np.zeros((1, 2)), yaw=0.0, reference_z=0.0)
    facing_y = scanner.scan(np.zeros((1, 2)), yaw=np.pi / 2, reference_z=0.0)
    assert np.ptp(facing_x) > 0.1            # climbing
    assert np.ptp(facing_y) == pytest.approx(0.0, abs=1e-9)   # across the slope


# ------------------------------------------------- backend cross-validation --
@pytest.mark.parametrize("kind", TERRAIN_KINDS)
def test_field_backend_agrees_with_real_ray_casts(client, kind):
    """The load-bearing test: the fast path tells the truth.

    Ray casts are the independent measurement — they traverse Bullet's actual
    collision geometry, not the array the terrain was built from.

    Exact equality is the wrong assertion, and knowing why matters: Bullet
    splits each cell into two triangles while the array lookup is bilinear over
    the quad. They coincide on any planar surface and diverge only *inside* a
    cell that straddles a discontinuity, bounded by about half that cell's
    height step. So the invariant is stated in two parts — sub-millimetre for
    the overwhelming majority of samples, and never worse than the local cliff.
    """
    t = make_terrain(kind, difficulty=0.8, rng=0, size=SIZE)
    body = TerrainBody(client, t)

    field = HeightScanner(FOOT_PATTERN, terrain=t, backend="field")
    rays = HeightScanner(FOOT_PATTERN, terrain=t, client=client,
                         terrain_body_id=body.body_id, backend="ray")

    origins = np.array([[1.3, 0.7], [-2.1, 1.1], [0.4, -1.9], [2.2, 2.2]])
    a = field.scan(origins, yaw=0.6, reference_z=0.3)
    b = rays.scan(origins, yaw=0.6, reference_z=0.3)

    d = np.abs(a - b)
    cell_step = max(
        float(np.abs(np.diff(t.heights, axis=0)).max()),
        float(np.abs(np.diff(t.heights, axis=1)).max()),
    )
    assert np.percentile(d, 90) < 1e-3, f"{kind}: bulk disagreement is too large"
    assert d.max() <= 0.55 * cell_step + 1e-4, f"{kind}: disagreement exceeds the cliff"


def test_field_and_ray_backends_are_identical_on_smooth_terrain(client):
    """With no discontinuity there is no triangulation artefact to excuse."""
    t = make_terrain("slope", difficulty=1.0, rng=0, size=SIZE)
    body = TerrainBody(client, t)
    field = HeightScanner(FOOT_PATTERN, terrain=t, backend="field")
    rays = HeightScanner(FOOT_PATTERN, terrain=t, client=client,
                         terrain_body_id=body.body_id, backend="ray")
    origins = np.array([[1.3, 0.7], [-2.1, 1.1], [0.4, -1.9]])
    assert field.scan(origins, 0.6, 0.3) == pytest.approx(
        rays.scan(origins, 0.6, 0.3), abs=1e-6
    )


def test_ray_backend_casts_through_the_robots_own_legs(client):
    """A body between the ray and the ground must not read as ground.

    This is the whole reason terrain gets its own collision group. Without the
    filter a front foot's scan stops on that leg's own calf and the policy is
    told the ground is 25 cm higher than it is.
    """
    t = make_terrain("flat", size=SIZE)
    body = TerrainBody(client, t)

    # A slab where a leg would be: above the terrain, right over the samples.
    slab = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.3, 0.3, 0.02],
                                  physicsClientId=client)
    p.createMultiBody(0, slab, basePosition=[0.0, 0.0, 0.25], physicsClientId=client)

    filtered = HeightScanner(FOOT_PATTERN, terrain=t, client=client,
                             terrain_body_id=body.body_id, backend="ray")
    unfiltered = HeightScanner(FOOT_PATTERN, terrain=t, client=client,
                               backend="ray", collision_mask=None)

    origin = np.zeros((1, 2))
    assert filtered.scan(origin, 0.0, 0.3) == pytest.approx(np.full((1, 25), 0.3))
    # Without the filter the slab is mistaken for the ground, 27 cm too high.
    assert unfiltered.scan(origin, 0.0, 0.3).max() == pytest.approx(0.03, abs=1e-3)


def test_terrain_sits_in_its_own_collision_group(client):
    """...and ordinary contact still works after the regrouping.

    Regression guard: moving terrain out of the default collision group is what
    makes the ray filter possible, and it would be an easy way to accidentally
    make the robot fall through the world.
    """
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    t = make_terrain("flat", size=SIZE)
    TerrainBody(client, t)

    ball = p.createCollisionShape(p.GEOM_SPHERE, radius=0.05, physicsClientId=client)
    bid = p.createMultiBody(1.0, ball, basePosition=[2.0, 2.0, 0.5],
                            physicsClientId=client)
    for _ in range(500):
        p.stepSimulation(physicsClientId=client)
    z = p.getBasePositionAndOrientation(bid, physicsClientId=client)[0][2]
    assert z == pytest.approx(0.05, abs=0.02)


def test_ray_backend_reports_voids_as_deep(client):
    """Off the edge of the terrain there is nothing to hit."""
    t = make_terrain("flat", size=SIZE)
    body = TerrainBody(client, t)
    rays = HeightScanner(ScanPattern(np.array([[0.0, 0.0]])), terrain=t,
                         client=client, terrain_body_id=body.body_id,
                         backend="ray", clip=5.0)
    off = np.array([[50.0, 50.0]])
    assert rays.scan(off, 0.0, 0.3)[0, 0] > 1.0


# ------------------------------------------------------------ configuration --
def test_field_backend_requires_a_terrain():
    with pytest.raises(ValueError, match="needs a terrain"):
        HeightScanner(FOOT_PATTERN, backend="field")


def test_ray_backend_requires_a_client():
    with pytest.raises(ValueError, match="needs a physics client"):
        HeightScanner(FOOT_PATTERN, terrain=make_terrain("flat", size=SIZE),
                      backend="ray")


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="backend must be"):
        HeightScanner(FOOT_PATTERN, terrain=make_terrain("flat", size=SIZE),
                      backend="lidar")


def test_set_terrain_repoints_the_scanner_after_a_curriculum_rebuild():
    scanner = foot_scanner(make_terrain("flat", size=SIZE))
    assert scanner.scan(np.zeros((1, 2)), 0.0, 0.3) == pytest.approx(
        np.full((1, 25), 0.3)
    )
    scanner.set_terrain(Terrain(heights=np.full((81, 81), 0.1), horizontal_scale=0.05))
    assert scanner.scan(np.zeros((1, 2)), 0.0, 0.3) == pytest.approx(
        np.full((1, 25), 0.2)
    )


def test_declared_shape_matches_what_scan_returns():
    scanner = base_scanner(make_terrain("flat", size=SIZE))
    assert scanner.shape(1) == (1, 77)
    assert scanner.scan(np.zeros((1, 2)), 0.0, 0.3).shape == (1, 77)
