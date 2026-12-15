"""Tests for quadruped/envs/terrain.py.

Two layers, deliberately separated:

1. **Array tests** — no simulator at all. A stair's rise is a property of the
   height grid; asserting it needs no physics and runs in microseconds.
2. **PyBullet tests** — that the array the generator produced is the surface a
   ray actually hits. This is the layer that catches transposed indexing and
   Bullet's vertical recentring, neither of which an array test can see.
"""

from __future__ import annotations

import numpy as np
import pybullet as p
import pytest

from quadruped.envs.terrain import (
    DEFAULT_SIZE,
    GAP_DEPTH,
    TERRAIN_KINDS,
    Terrain,
    TerrainBody,
    make_terrain,
)

# Small terrains keep the PyBullet tests fast; the conventions under test do not
# depend on extent.
SIZE = 8.0
PROBES = [(2.1, 1.3), (-3.4, 2.2), (0.7, -2.9), (-1.1, -1.7), (3.3, 3.3),
          (0.0, 0.0), (-2.5, 0.4)]


@pytest.fixture
def client():
    cid = p.connect(p.DIRECT)
    yield cid
    p.disconnect(physicsClientId=cid)


# ------------------------------------------------------------------ geometry --
def test_grid_spans_the_requested_size():
    t = make_terrain("flat", size=10.0, horizontal_scale=0.05)
    assert t.rows == 201 and t.cols == 201          # (10 / 0.05) + 1
    assert t.size_x == pytest.approx(10.0)
    assert t.size_y == pytest.approx(10.0)
    assert t.bounds == pytest.approx((-5.0, 5.0, -5.0, 5.0))


def test_contains_respects_the_margin():
    t = make_terrain("flat", size=10.0)
    assert t.contains(4.9, 0.0)
    assert not t.contains(5.1, 0.0)
    assert not t.contains(4.9, 0.0, margin=0.5)


def test_heights_must_be_two_dimensional():
    with pytest.raises(ValueError, match="2-D"):
        Terrain(heights=np.zeros(10))


def test_unknown_kind_is_rejected():
    with pytest.raises(KeyError, match="unknown terrain"):
        make_terrain("lava")


# -------------------------------------------------------------- interpolation --
def test_height_at_recovers_exact_cell_values():
    hs = 0.05
    n = 41
    x = (np.arange(n) - (n - 1) / 2) * hs
    H = np.tile(x[:, None] * 0.3, (1, n))           # 30% grade along +x
    t = Terrain(heights=H, horizontal_scale=hs)
    for xi in (-0.5, -0.05, 0.0, 0.05, 0.5):
        assert t.height_at(xi, 0.0) == pytest.approx(0.3 * xi)


def test_height_at_interpolates_between_cells():
    t = Terrain(heights=np.array([[0.0, 0.0], [1.0, 1.0]]), horizontal_scale=1.0)
    # Grid spans x in [-0.5, +0.5]; halfway up is 0.5.
    assert t.height_at(0.0, 0.0) == pytest.approx(0.5)
    assert t.height_at(-0.5, 0.0) == pytest.approx(0.0)
    assert t.height_at(0.5, 0.0) == pytest.approx(1.0)


def test_height_at_clamps_outside_the_grid_instead_of_raising():
    t = Terrain(heights=np.array([[0.0, 0.0], [1.0, 1.0]]), horizontal_scale=1.0)
    assert t.height_at(-99.0, 0.0) == pytest.approx(0.0)
    assert t.height_at(99.0, 0.0) == pytest.approx(1.0)


def test_height_at_is_vectorised():
    t = make_terrain("stairs", difficulty=0.5, rng=0, size=SIZE)
    xs = np.array([-1.0, 0.0, 1.0])
    ys = np.zeros(3)
    got = t.height_at(xs, ys)
    assert got.shape == (3,)
    assert got == pytest.approx([t.height_at(x, 0.0) for x in xs])


# ---------------------------------------------------------------- generators --
def test_every_kind_generates_a_finite_grid_of_the_right_shape():
    for kind in TERRAIN_KINDS:
        t = make_terrain(kind, difficulty=1.0, rng=0, size=SIZE)
        assert t.heights.shape == (t.rows, t.cols)
        assert np.isfinite(t.heights).all(), kind
        assert t.kind == kind


def test_flat_is_exactly_flat():
    assert np.all(make_terrain("flat", size=SIZE).heights == 0.0)


def test_rough_amplitude_scales_with_difficulty():
    easy = make_terrain("rough", difficulty=0.0, rng=0, size=SIZE)
    hard = make_terrain("rough", difficulty=1.0, rng=0, size=SIZE)
    assert easy.metadata["amplitude"] == pytest.approx(0.01)
    assert hard.metadata["amplitude"] == pytest.approx(0.05)
    assert np.ptp(hard.heights) > np.ptp(easy.heights)


def test_rough_is_correlated_not_white_noise():
    """Adjacent cells must be similar, or the height map is unusable.

    White noise at 5 cm is below foot scale: the policy cannot plan against it
    and learns to ignore perception, which would quietly gut experiment E7.
    """
    t = make_terrain("rough", difficulty=1.0, rng=0, size=SIZE, spawn_radius=0.0)
    h = t.heights
    neighbour_step = np.abs(np.diff(h, axis=0)).mean()
    full_range = np.ptp(h)
    # Correlated terrain moves only a small fraction of its range per 5 cm cell.
    assert neighbour_step < 0.1 * full_range


def test_slope_grade_matches_the_requested_angle():
    for difficulty, expect_deg in [(0.0, 5.0), (1.0, 20.0)]:
        t = make_terrain("slope", difficulty=difficulty, rng=0, size=SIZE,
                         heading=0.0, spawn_radius=0.0)
        assert t.metadata["angle_deg"] == pytest.approx(expect_deg)
        # Measured gradient along x must equal tan(angle).
        grad = np.diff(t.heights[:, t.cols // 2]).mean() / t.horizontal_scale
        assert grad == pytest.approx(np.tan(np.radians(expect_deg)), rel=1e-6)


def test_slope_heading_rotates_the_gradient():
    """heading = 90 deg puts the rise along y, not x."""
    t = make_terrain("slope", difficulty=1.0, rng=0, size=SIZE,
                     heading=np.pi / 2, spawn_radius=0.0)
    grad_x = np.diff(t.heights[:, t.cols // 2]).mean() / t.horizontal_scale
    grad_y = np.diff(t.heights[t.rows // 2, :]).mean() / t.horizontal_scale
    assert grad_x == pytest.approx(0.0, abs=1e-9)
    assert grad_y == pytest.approx(np.tan(np.radians(20.0)), rel=1e-6)


def test_stairs_rise_is_exactly_one_step_per_run():
    t = make_terrain("stairs", difficulty=1.0, rng=0, size=SIZE, spawn_radius=0.0)
    rise, run = t.metadata["rise"], t.metadata["run"]
    assert rise == pytest.approx(0.15)
    assert run == pytest.approx(0.30)
    # Sample the middle of tread k; height must be exactly k * rise.
    for k in (0, 1, 2, 5, -1, -3):
        x = (k + 0.5) * run
        assert t.height_at(x, 0.0) == pytest.approx(k * rise, abs=1e-9)


def test_stairs_run_perpendicular_to_x_not_y():
    """Regression: a transposed grid makes stairs run sideways."""
    t = make_terrain("stairs", difficulty=1.0, rng=0, size=SIZE, spawn_radius=0.0)
    row = t.heights[t.rows // 2, :]
    assert np.ptp(row) == pytest.approx(0.0, abs=1e-12)     # constant along y
    col = t.heights[:, t.cols // 2]
    assert np.ptp(col) > 1.0                                 # varies along x


def test_steps_height_scales_and_uses_both_signs():
    t = make_terrain("steps", difficulty=1.0, rng=0, size=SIZE, spawn_radius=0.0)
    assert t.metadata["obstacle_height"] == pytest.approx(0.12)
    assert t.heights.max() == pytest.approx(0.12)
    assert t.heights.min() == pytest.approx(-0.12)


def test_stones_gap_scales_with_difficulty_and_voids_are_deep():
    easy = make_terrain("stones", difficulty=0.0, rng=0, size=SIZE)
    hard = make_terrain("stones", difficulty=1.0, rng=0, size=SIZE)
    assert easy.metadata["gap"] == pytest.approx(0.10)
    assert hard.metadata["gap"] == pytest.approx(0.25)
    assert hard.heights.min() == pytest.approx(GAP_DEPTH)
    # Bigger gaps mean less standable ground.
    assert (hard.heights > GAP_DEPTH / 2).mean() < (easy.heights > GAP_DEPTH / 2).mean()


# -------------------------------------------------------------- spawn patch --
def _disc_samples(t, radius=0.5):
    """(x, y, h) over a grid inside the spawn disc."""
    g = np.arange(-radius, radius + 1e-9, 0.05)
    X, Y = np.meshgrid(g, g, indexing="ij")
    keep = np.hypot(X, Y) <= radius
    x, y = X[keep], Y[keep]
    return x, y, t.height_at(x, y)


@pytest.mark.parametrize("kind", TERRAIN_KINDS)
def test_spawn_patch_is_planar_for_every_kind(kind):
    """The robot must never spawn inside a step, a void, or a rough patch.

    *Planar*, not *level* — a spawn pad levelled into a hillside is a plateau
    with an edge steeper than the hill (see ``_smooth_spawn``). Standing on a
    plane at any grade is fine; standing on a discontinuity is not.
    """
    t = make_terrain(kind, difficulty=1.0, rng=0, size=SIZE, spawn_radius=0.6)
    x, y, h = _disc_samples(t)
    residual = h - np.stack([np.ones_like(x), x, y], axis=1) @ np.linalg.lstsq(
        np.stack([np.ones_like(x), x, y], axis=1), h, rcond=None
    )[0]
    assert np.abs(residual).max() < 1e-9, f"{kind} spawn patch is not planar"


@pytest.mark.parametrize("kind", ["flat", "rough", "steps", "stones"])
def test_spawn_patch_is_gently_graded_on_terrain_that_is_not_a_slope(kind):
    """On non-slope terrain the pad must be no steeper than the mildest slope.

    Not *exactly* level: the plane is fitted through real samples, so on stepping
    stones it inherits a couple of degrees from the +-3 cm top jitter the stones
    are built with. Comparing against the 5° easy-slope setting says what
    actually matters — the robot can stand on it — instead of pinning a number
    that only reflects one generator's jitter amplitude.
    """
    t = make_terrain(kind, difficulty=1.0, rng=0, size=SIZE, spawn_radius=0.6)
    x, y, h = _disc_samples(t)
    _, bx, by = np.linalg.lstsq(np.stack([np.ones_like(x), x, y], axis=1), h,
                                rcond=None)[0]
    grade_deg = np.degrees(np.arctan(np.hypot(bx, by)))
    assert grade_deg < 5.0, f"{kind} spawn patch is tilted {grade_deg:.1f}°"


def test_spawn_patch_follows_the_grade_on_a_slope():
    """On a 20° slope the patch is the slope — blending it away is the bug."""
    t = make_terrain("slope", difficulty=1.0, rng=0, size=SIZE,
                     heading=0.0, spawn_radius=0.6)
    expected = np.tan(np.radians(20.0))
    measured = (t.height_at(0.4, 0.0) - t.height_at(-0.4, 0.0)) / 0.8
    assert measured == pytest.approx(expected, rel=1e-6)


def test_spawn_patch_does_not_fill_in_the_voids():
    """Blending toward the patch height must not quietly delete gaps."""
    t = make_terrain("stones", difficulty=1.0, rng=0, size=SIZE, spawn_radius=0.6)
    assert t.heights.min() == pytest.approx(GAP_DEPTH)


@pytest.mark.parametrize("kind", ["stairs", "steps", "rough", "slope"])
def test_the_spawn_blend_never_makes_the_terrain_harder(kind):
    """The invariant that matters: blending must not out-step the terrain itself.

    Stated as a comparison rather than an absolute threshold — the largest legal
    jump is whatever the generator already produces, and hard-coding a number
    would only re-encode the generator's parameters in a second place.
    """
    blended = make_terrain(kind, difficulty=1.0, rng=0, size=SIZE, spawn_radius=0.6)
    raw = make_terrain(kind, difficulty=1.0, rng=0, size=SIZE, spawn_radius=0.0)

    xs = np.arange(-2.0, 2.0, blended.horizontal_scale)
    ys = np.zeros_like(xs)
    worst_blended = np.abs(np.diff(blended.height_at(xs, ys))).max()
    worst_raw = np.abs(np.diff(raw.height_at(xs, ys))).max()

    # A few percent of overshoot where the band crosses a riser is expected; a
    # blend that doubles the step is not.
    assert worst_blended <= worst_raw * 1.15 + 1e-9


# ------------------------------------------------------------- determinism --
def test_same_seed_gives_the_same_terrain():
    a = make_terrain("rough", difficulty=0.7, rng=123, size=SIZE)
    b = make_terrain("rough", difficulty=0.7, rng=123, size=SIZE)
    assert np.array_equal(a.heights, b.heights)


def test_different_seeds_give_different_terrain():
    a = make_terrain("rough", difficulty=0.7, rng=1, size=SIZE)
    b = make_terrain("rough", difficulty=0.7, rng=2, size=SIZE)
    assert not np.array_equal(a.heights, b.heights)


def test_difficulty_is_clipped_not_extrapolated():
    over = make_terrain("rough", difficulty=5.0, rng=0, size=SIZE)
    at_one = make_terrain("rough", difficulty=1.0, rng=0, size=SIZE)
    assert over.difficulty == 1.0
    assert np.array_equal(over.heights, at_one.heights)


# ---------------------------------------------------------- pybullet layer --
def _ray_z(client: int, body_id: int, x: float, y: float) -> float | None:
    hit = p.rayTest([x, y, 30.0], [x, y, -30.0], physicsClientId=client)[0]
    return None if hit[0] != body_id else float(hit[3][2])


def test_the_surface_a_ray_hits_matches_height_at(client):
    """The load-bearing test: array truth == simulator truth, for every kind."""
    body = TerrainBody(client, make_terrain("flat", size=SIZE))
    for kind in TERRAIN_KINDS:
        t = make_terrain(kind, difficulty=0.8, rng=0, size=SIZE)
        body.rebuild(t)
        for (x, y) in PROBES:
            z = _ray_z(client, body.body_id, x, y)
            assert z is not None, f"{kind}: ray missed the terrain at ({x}, {y})"
            assert z == pytest.approx(float(t.height_at(x, y)), abs=1e-4), \
                f"{kind} at ({x}, {y})"


def test_rows_map_to_x_and_columns_to_y_in_the_simulator(client):
    """Regression: a transposed heightfield puts the ramp along the wrong axis.

    Only a physics probe can catch this — the array is self-consistent either
    way, so every array-level test passes on a transposed world.
    """
    hs = 0.05
    n = 161
    x = (np.arange(n) - (n - 1) / 2) * hs
    ramp = Terrain(heights=np.tile(x[:, None] * 0.1, (1, n)), horizontal_scale=hs)
    body = TerrainBody(client, ramp)

    # Climbing along +x...
    assert _ray_z(client, body.body_id, 2.0, 0.0) == pytest.approx(0.2, abs=1e-4)
    assert _ray_z(client, body.body_id, -2.0, 0.0) == pytest.approx(-0.2, abs=1e-4)
    # ...and dead level along y.
    assert _ray_z(client, body.body_id, 0.0, 2.0) == pytest.approx(0.0, abs=1e-4)


def test_first_build_cancels_bullets_midpoint_recentring(client):
    """A fresh shape is recentred by -(min+max)/2; the body must undo it.

    Measured in PyBullet 3.2.7: creating a heightfield puts its local origin at
    the middle of the height range, so a strongly asymmetric field (stones, with
    -1 m voids) lands half a metre off unless corrected. Only the ``visual``
    path builds a fresh shape from real data; the default path primes with a
    symmetric checkerboard first, so its offset is ~0 (next tests).
    """
    t = make_terrain("stones", difficulty=0.8, rng=0, size=SIZE)
    mid = (t.heights.min() + t.heights.max()) / 2.0
    assert abs(mid) > 0.1, "this test needs an asymmetric terrain to be meaningful"

    body = TerrainBody(client, t, visual=True)
    assert body.z_offset == pytest.approx(mid, abs=1e-6)
    for (x, y) in PROBES:
        assert _ray_z(client, body.body_id, x, y) == pytest.approx(
            float(t.height_at(x, y)), abs=1e-4
        )


def test_replace_inherits_the_original_origin_and_needs_no_offset(client):
    """The other half of the recentring story, and why we measure it.

    ``replaceHeightfieldIndex`` keeps the original shape's local origin, so no
    new recentring is applied and the correct offset is zero — the opposite of
    the first-build case above. Any hard-coded formula gets one of these wrong.
    """
    body = TerrainBody(client, make_terrain("flat", size=SIZE))   # mid == 0
    t = make_terrain("stones", difficulty=0.8, rng=0, size=SIZE)
    body.rebuild(t)
    assert body.z_offset == pytest.approx(0.0, abs=1e-6)
    for (x, y) in PROBES:
        assert _ray_z(client, body.body_id, x, y) == pytest.approx(
            float(t.height_at(x, y)), abs=1e-4
        )


def test_rebuild_keeps_the_body_id_stable(client):
    """Friction and contact filtering are set per body; churning ids loses them."""
    body = TerrainBody(client, make_terrain("flat", size=SIZE))
    first = body.body_id
    for kind in ("rough", "stairs", "stones"):
        body.rebuild(make_terrain(kind, difficulty=0.5, rng=0, size=SIZE))
        assert body.body_id == first


def test_rebuild_actually_changes_the_geometry(client):
    """Guards against a silently-failing replace that leaves the old terrain."""
    body = TerrainBody(client, make_terrain("flat", size=SIZE))
    assert _ray_z(client, body.body_id, 2.1, 1.3) == pytest.approx(0.0, abs=1e-4)

    body.rebuild(make_terrain("stairs", difficulty=1.0, rng=0, size=SIZE))
    stepped = _ray_z(client, body.body_id, 2.1, 1.3)
    assert abs(stepped) > 0.5


def test_a_dropped_box_lands_on_the_terrain_surface(client):
    """End-to-end: collision geometry, not just ray geometry, is in the right place.

    Ray casts and rigid-body contact use the same shape, but only this proves the
    robot will stand on the surface rather than sink through it or hover.
    """
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    t = make_terrain("stairs", difficulty=0.6, rng=0, size=SIZE)
    body = TerrainBody(client, t)

    x, y = 1.55, 0.4
    surface = float(t.height_at(x, y))
    half = 0.05
    box = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half] * 3,
                                 physicsClientId=client)
    cube = p.createMultiBody(1.0, box, basePosition=[x, y, surface + 0.5],
                             physicsClientId=client)
    for _ in range(600):
        p.stepSimulation(physicsClientId=client)

    z = p.getBasePositionAndOrientation(cube, physicsClientId=client)[0][2]
    assert z == pytest.approx(surface + half, abs=0.02)
    assert body.body_id >= 0


def test_in_place_rebuild_leaves_the_render_mesh_stale(client):
    """A measured PyBullet limitation, pinned so it cannot surprise anyone twice.

    `replaceHeightfieldIndex` updates collision geometry but not the visual
    mesh. Physics is correct and the picture is not, which is invisible during
    training and ruins every video: the first recorded clips showed the robot
    walking on flat ground while pitching 24 degrees and falling over, because
    the stairs it was really on had never been drawn.
    """
    flat = make_terrain("flat", size=SIZE)
    stairs = make_terrain("stairs", difficulty=0.8, rng=0, size=SIZE)

    body = TerrainBody(client, flat)
    body.rebuild(stairs)
    assert body.n_body_creations == 1, "in-place rebuild should not recreate"
    # Collision geometry did update -- that half works.
    assert abs(_ray_z(client, body.body_id, 2.1, 1.3)) > 0.3


def test_visual_rebuild_recreates_the_body_so_the_render_mesh_matches(client):
    """The fix: `visual=True` destroys and recreates, so the picture is right."""
    flat = make_terrain("flat", size=SIZE)
    stairs = make_terrain("stairs", difficulty=0.8, rng=0, size=SIZE)

    body = TerrainBody(client, flat, visual=True)
    body.rebuild(stairs)
    # PyBullet recycles body ids after removeBody, so the id can legitimately
    # come back the same -- count the creations instead.
    assert body.n_body_creations == 2, "visual rebuild must recreate the body"

    # ...and everything else still holds after the recreation.
    for (x, y) in PROBES:
        assert _ray_z(client, body.body_id, x, y) == pytest.approx(
            float(stairs.height_at(x, y)), abs=1e-4
        )


def test_visual_rebuild_keeps_the_terrain_collision_group(client):
    """Recreating the body must not drop the group the ray filter depends on."""
    from quadruped.envs.terrain import TERRAIN_COLLISION_GROUP
    body = TerrainBody(client, make_terrain("flat", size=SIZE), visual=True)
    body.rebuild(make_terrain("rough", difficulty=0.5, rng=0, size=SIZE))
    hit = p.rayTestBatch([[0.5, 0.5, 20.0]], [[0.5, 0.5, -20.0]],
                         collisionFilterMask=TERRAIN_COLLISION_GROUP,
                         physicsClientId=client)[0]
    assert hit[0] == body.body_id


# ------------------------------------------- contact after a replace (T4) --
def _rest_error(client, terrain, xs, ys, half=0.02):
    """Drop small boxes; return |resting bottom - height_at(resting xy)| per box (m).

    A box that falls through the terrain returns a large error. Boxes, not
    balls: on a slope a ball rolls away from where it was dropped.
    """
    p.setGravity(0, 0, -9.81, physicsClientId=client)
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half] * 3, physicsClientId=client)
    hs = terrain.height_at(np.asarray(xs), np.asarray(ys))
    boxes = [p.createMultiBody(0.1, shape, basePosition=[x, y, h + half + 0.005],
                               physicsClientId=client) for x, y, h in zip(xs, ys, hs)]
    for b in boxes:
        p.changeDynamics(b, -1, lateralFriction=5.0, physicsClientId=client)
    for _ in range(150):
        p.stepSimulation(physicsClientId=client)
    err = []
    for b in boxes:
        pos = p.getBasePositionAndOrientation(b, physicsClientId=client)[0]
        err.append(abs(pos[2] - half - float(terrain.height_at(pos[0], pos[1]))))
        p.removeBody(b, physicsClientId=client)
    return np.array(err)


def test_ground_far_from_z0_is_solid_after_a_rebuild(client):
    """Regression for the bug that broke slopes, stairs and steps until 2026-12-01.

    The env builds a flat placeholder and then replaces it. Bullet keeps the
    first shape's per-region height bounds, so with a flat first shape only
    ground within ~5.5 cm of z = 0 was solid: rays hit the new surface (every
    ray test above passed) while feet went straight through it. Rays cannot
    catch this; only contact can.
    """
    body = TerrainBody(client, make_terrain("flat", size=SIZE))
    slope = make_terrain("slope", difficulty=1.0, rng=0, size=SIZE, heading=0.0)
    body.rebuild(slope)
    xs = np.linspace(-2.5, 2.5, 11)                    # heights -0.91 .. +0.91 m
    err = _rest_error(client, slope, xs, np.zeros_like(xs))
    assert np.all(err < 0.01), f"fell through at x = {xs[err >= 0.01]}"


def test_every_terrain_height_fits_the_primed_band():
    from quadruped.envs.terrain import HEIGHT_BOUND
    for kind in TERRAIN_KINDS:
        for seed in range(5):
            t = make_terrain(kind, difficulty=1.0, rng=seed, size=DEFAULT_SIZE)
            assert np.abs(t.heights).max() <= HEIGHT_BOUND, kind


def test_a_terrain_outside_the_band_is_refused(client):
    from quadruped.envs.terrain import HEIGHT_BOUND
    body = TerrainBody(client, make_terrain("flat", size=SIZE))
    tall = Terrain(heights=np.full((41, 41), HEIGHT_BOUND + 1.0), horizontal_scale=0.05)
    with pytest.raises(ValueError):
        body.rebuild(tall)
