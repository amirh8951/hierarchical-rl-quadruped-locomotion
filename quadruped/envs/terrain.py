"""Procedural terrain — the uneven ground the thesis is named after.

Six generators, one collision shape, one code path
--------------------------------------------------
Every terrain here is a single PyBullet ``GEOM_HEIGHTFIELD``. Gaps and stepping
stones are expressed as *deep negative cells* rather than as separate box bodies,
so adding a terrain type never adds a body-management path, a contact-filtering
special case, or a second thing for the height scanner to know about.

Difficulty is one scalar in ``[0, 1]``
-------------------------------------
Each generator maps ``difficulty`` linearly onto its own parameter range, so the
curriculum in :mod:`quadruped.envs.curriculum` can promote and demote without
knowing what any particular terrain *is*. The ranges:

======== ================================================ ========================
Kind     Parameter                                        difficulty 0 -> 1
======== ================================================ ========================
flat     —                                                —
rough    peak-to-peak amplitude                           1 cm -> 5 cm
slope    inclination                                      5° -> 20°
steps    obstacle height                                  2 cm -> 12 cm
stairs   rise (run fixed at 30 cm)                        5 cm -> 15 cm
stones   gap between stones                               10 cm -> 25 cm
======== ================================================ ========================

The spawn patch
---------------
A disc around the origin is replaced by its local tangent plane and blended into
the surroundings, because a robot that spawns half-inside a 12 cm step is not a
hard episode — it is a broken one, and the resulting termination teaches the
policy nothing. Note *tangent plane*, not *level*: the patch removes
discontinuities, not grade. See :func:`_smooth_spawn` for why the difference
matters.

Bullet's vertical recentring, as measured
-----------------------------------------
``btHeightfieldTerrainShape`` puts its local origin at the *midpoint of the
height range*, so a field of constant 1.5 m lands at world z = 0. Measured in
PyBullet 3.2.7:

======================================= ==================== ==================
Path                                    Shift Bullet applies Measured on stones
======================================= ==================== ==================
first ``createCollisionShape``          ``-(min + max)/2``   -0.4851 m
``replaceHeightfieldIndex``             none — the original  0.0000 m
                                        shape's origin is
                                        kept
======================================= ==================== ==================

So the correction depends on *how the shape was made*, not only on the data. A
hard-coded midpoint formula is wrong for the replace path and a hard-coded zero
is wrong for the first build. :class:`TerrainBody` therefore *measures* it with
one ray cast after every rebuild; both paths then agree with
:meth:`Terrain.height_at` to 0.00000 m over off-centre probe points.

Ray agreement is not contact agreement. A replaced shape only *collides*
within the height bounds it was first built with, so :class:`TerrainBody`
primes every shape with a +/-:data:`HEIGHT_BOUND` checkerboard before the first
replace. Since that prime is symmetric, the replace path's offset is ~0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pybullet as p

#: Terrain kinds in curriculum-column order. Index is what a config refers to.
TERRAIN_KINDS: tuple[str, ...] = ("flat", "rough", "slope", "steps", "stairs", "stones")

#: Default grid resolution [m]. 5 cm resolves a 30 cm stair tread into 6 cells
#: and the A1's 4 cm foot into roughly one, which is the useful limit: finer
#: costs memory for detail the foot cannot feel.
DEFAULT_HORIZONTAL_SCALE = 0.05

#: Default terrain extent [m]. Chosen by measurement, not by covering the
#: worst case — a 20 s episode at max command speed could travel 20 m, and a
#: terrain the robot provably cannot leave would have to be 40 m across:
#:
#: ==== ========= ========= ============ ========== ==================
#: size cells     generate  rebuild      total      RSS per worker
#: ==== ========= ========= ============ ========== ==================
#:  8 m 161 x 161    3.0 ms     8.9 ms     11.8 ms    66 MB
#: 12 m 241 x 241    5.3 ms    21.6 ms     26.9 ms    ~60 MB
#: 16 m 321 x 321    8.6 ms    49.5 ms     58.1 ms   112 MB
#: 20 m 401 x 401   12.8 ms    64.5 ms     77.3 ms   192 MB
#: ==== ========= ========= ============ ========== ==================
#:
#: Cost is quadratic in extent, and at 8 workers a 20 m terrain is ~1.5 GB of
#: RAM for terrain alone. 12 m keeps a reset under ~27 ms and the fleet under
#: ~0.5 GB. Episodes stay inside it because velocity commands are resampled
#: several times per episode, so displacement is a random walk of a few metres
#: rather than a 20 m straight line; the rare episode that does reach the edge
#: terminates out-of-bounds, which is logged as its own reason rather than
#: being folded into the fall rate.
DEFAULT_SIZE = 12.0

#: Depth of a "gap" cell [m]. Deep enough that a foot entering one is committed.
GAP_DEPTH = -1.0

#: Radius of the flattened spawn disc [m], and the blend band beyond it.
SPAWN_RADIUS = 0.6
SPAWN_BLEND = 0.6

#: Collision filter group for terrain, distinct from the default group 1 that
#: every other body uses. This is what lets the height scanner's ray backend
#: cast *through* the robot's own legs: ``rayTestBatch(collisionFilterMask=8)``
#: reports terrain hits only. The mask stays -1, so ordinary robot-terrain
#: contact is unaffected — verified by dropping a ball onto a regrouped terrain.
TERRAIN_COLLISION_GROUP = 8

#: Every terrain height must lie within +/- this [m]. The generators reach
#: +/-3.09 m (20 deg slope and level-5 stairs at the far corners of a 12 m
#: field); 4 m leaves margin. :class:`TerrainBody` primes its heightfield to this
#: band, because Bullet only collides with ground that lies within the height
#: bounds the shape was *first created* with (see :class:`TerrainBody`).
HEIGHT_BOUND = 4.0


# --------------------------------------------------------------------- terrain --
@dataclass
class Terrain:
    """A height grid plus everything needed to place and query it.

    ``heights`` is ``(rows, cols)`` in **metres**, with ``rows`` along world x and
    ``cols`` along world y, centred on the origin. Keeping the array in metres
    (rather than in Bullet's scaled integers) means every assertion in the tests
    is in the same units as the thing being asserted.
    """

    heights: np.ndarray
    horizontal_scale: float = DEFAULT_HORIZONTAL_SCALE
    kind: str = "flat"
    difficulty: float = 0.0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.heights = np.ascontiguousarray(self.heights, dtype=np.float64)
        if self.heights.ndim != 2:
            raise ValueError(f"heights must be 2-D, got shape {self.heights.shape}")

    # ------------------------------------------------------------- geometry --
    @property
    def rows(self) -> int:
        return int(self.heights.shape[0])

    @property
    def cols(self) -> int:
        return int(self.heights.shape[1])

    @property
    def size_x(self) -> float:
        """World extent along x [m]. ``rows - 1`` spans, not ``rows``."""
        return (self.rows - 1) * self.horizontal_scale

    @property
    def size_y(self) -> float:
        return (self.cols - 1) * self.horizontal_scale

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(x_min, x_max, y_min, y_max)`` of the walkable area [m]."""
        return (-self.size_x / 2, self.size_x / 2, -self.size_y / 2, self.size_y / 2)

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        x0, x1, y0, y1 = self.bounds
        return (x0 + margin <= x <= x1 - margin) and (y0 + margin <= y <= y1 - margin)

    # ---------------------------------------------------------------- query --
    def height_at(self, x, y):
        """Bilinearly interpolated ground height [m] at world ``(x, y)``.

        The analytic counterpart to a ray cast. Having both, and a test that they
        agree, is what makes the height-map scanner trustworthy: a ray cast alone
        can only be checked against another ray cast.

        Queries outside the grid clamp to the edge rather than raising, so a
        robot that walks off the terrain still gets a finite number and the
        episode terminates for being out of bounds rather than for an exception.
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        hs = self.horizontal_scale

        fr = np.clip((x + self.size_x / 2) / hs, 0.0, self.rows - 1)
        fc = np.clip((y + self.size_y / 2) / hs, 0.0, self.cols - 1)

        r0 = np.floor(fr).astype(np.int64)
        c0 = np.floor(fc).astype(np.int64)
        r1 = np.minimum(r0 + 1, self.rows - 1)
        c1 = np.minimum(c0 + 1, self.cols - 1)
        tr = fr - r0
        tc = fc - c0

        h = self.heights
        top = h[r0, c0] * (1 - tc) + h[r0, c1] * tc
        bot = h[r1, c0] * (1 - tc) + h[r1, c1] * tc
        return top * (1 - tr) + bot * tr

    # ------------------------------------------------------------- pybullet --
    def pybullet_data(self) -> list[float]:
        """Flat height list in Bullet's ``index = row + col * num_rows`` order.

        That is column-major over a ``(rows, cols)`` array, i.e. Fortran order.
        Getting this wrong transposes the world — stairs run sideways and every
        test still passes if the terrain happens to be symmetric, which is why
        the asymmetric ramp test in ``tests/test_terrain.py`` exists.
        """
        return self.heights.flatten(order="F").tolist()


# ------------------------------------------------------------------ helpers --
def _grid(size: float, horizontal_scale: float) -> tuple[int, int]:
    n = int(round(size / horizontal_scale)) + 1
    return n, n


def _coords(rows: int, cols: int, hs: float) -> tuple[np.ndarray, np.ndarray]:
    """World ``(X, Y)`` meshgrids for every cell, centred on the origin."""
    x = (np.arange(rows) - (rows - 1) / 2.0) * hs
    y = (np.arange(cols) - (cols - 1) / 2.0) * hs
    return np.meshgrid(x, y, indexing="ij")


def _upsample(coarse: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Bilinearly resize a coarse grid to ``(rows, cols)``.

    Roughness sampled independently per 5 cm cell is white noise at foot scale:
    the robot cannot plan against it and the policy learns to ignore the height
    map entirely. Sampling coarse and interpolating gives terrain with the
    ~20 cm correlation length real ground has, which is what makes perception
    worth having (and makes the blind-vs-seeing ablation, E7, mean something).
    """
    cr, cc = coarse.shape
    fr = np.linspace(0, cr - 1, rows)
    fc = np.linspace(0, cc - 1, cols)
    r0 = np.floor(fr).astype(int)
    c0 = np.floor(fc).astype(int)
    r1 = np.minimum(r0 + 1, cr - 1)
    c1 = np.minimum(c0 + 1, cc - 1)
    tr = (fr - r0)[:, None]
    tc = (fc - c0)[None, :]

    top = coarse[np.ix_(r0, c0)] * (1 - tc) + coarse[np.ix_(r0, c1)] * tc
    bot = coarse[np.ix_(r1, c0)] * (1 - tc) + coarse[np.ix_(r1, c1)] * tc
    return top * (1 - tr) + bot * tr


def _smooth_spawn(
    heights: np.ndarray,
    hs: float,
    radius: float = SPAWN_RADIUS,
    blend: float = SPAWN_BLEND,
) -> np.ndarray:
    """Replace a disc at the origin with its local tangent plane, blended out.

    The patch exists to remove *discontinuities* near the spawn point — risers,
    voids, sharp roughness — not to remove grade. Those are different things,
    and conflating them is a bug: flattening a disc into a 20° hillside builds a
    plateau whose edge is three times steeper than the hill it sits in, so the
    "safe" spawn area becomes the hardest terrain in the episode. Measured, on a
    20° slope: 0.036 m per 5 cm cell against the slope's own 0.012 m.

    Fitting a plane instead makes the patch a no-op on pure slopes (the plane
    *is* the terrain), a ramp onto stairs, and a level pad on rough or flat
    ground — the right answer in each case, from one rule.

    Two further rules, resolved by radius:

    - **Inside the disc the ground is solid**, voids included. On stepping
      stones the origin cell is as often as not a gap, and a robot spawned over
      a 1 m void is not a hard episode.
    - **Outside the disc a void stays a void.** Blending one part-way toward the
      plane would leave a shallow dip that reads as ground to the height scanner
      and is a trap to a foot.
    """
    rows, cols = heights.shape
    X, Y = _coords(rows, cols, hs)
    r = np.hypot(X, Y)
    is_gap = heights <= GAP_DEPTH / 2

    inside = r <= radius
    solid = inside & ~is_gap
    if solid.any():
        # Least-squares fit of h = a + b*x + c*y over the real ground in the disc.
        A = np.stack([np.ones(solid.sum()), X[solid], Y[solid]], axis=1)
        a, b, c = np.linalg.lstsq(A, heights[solid], rcond=None)[0]
        plane = a + b * X + c * Y
    else:
        plane = np.zeros_like(heights)

    # 1 inside the disc, 0 beyond the blend band, cosine in between.
    w = np.clip((r - radius) / max(blend, 1e-9), 0.0, 1.0)
    w = 0.5 * (1.0 + np.cos(np.pi * w))          # 1 -> 0, smooth at both ends
    blended = heights * (1.0 - w) + plane * w

    return np.where(inside, plane, np.where(is_gap, heights, blended))


def _bounds_primer(rows: int, cols: int) -> list[float]:
    """A +/-HEIGHT_BOUND checkerboard, so every cell of a new heightfield
    shape records the full height band. See :class:`TerrainBody`."""
    i, j = np.indices((rows, cols))
    board = np.where((i + j) % 2 == 0, HEIGHT_BOUND, -HEIGHT_BOUND)
    return board.flatten(order="F").tolist()


def _lerp(difficulty: float, lo: float, hi: float) -> float:
    return float(lo + np.clip(difficulty, 0.0, 1.0) * (hi - lo))


# --------------------------------------------------------------- generators --
def flat_terrain(rows: int, cols: int, hs: float, **_) -> tuple[np.ndarray, dict]:
    return np.zeros((rows, cols)), {}


def rough_terrain(
    rows: int, cols: int, hs: float, difficulty: float,
    rng: np.random.Generator, correlation_length: float = 0.20, **_,
) -> tuple[np.ndarray, dict]:
    """Correlated random roughness, peak-to-peak 1 cm (easy) to 5 cm (hard)."""
    amplitude = _lerp(difficulty, 0.01, 0.05)
    step = max(int(round(correlation_length / hs)), 1)
    coarse = rng.uniform(
        -amplitude / 2, amplitude / 2,
        size=(rows // step + 2, cols // step + 2),
    )
    return _upsample(coarse, rows, cols), {
        "amplitude": amplitude,
        "correlation_length": correlation_length,
    }


def slope_terrain(
    rows: int, cols: int, hs: float, difficulty: float,
    rng: np.random.Generator, heading: float | None = None, **_,
) -> tuple[np.ndarray, dict]:
    """A uniform plane inclined 5° (easy) to 20° (hard) at a random heading.

    Random heading rather than always-uphill-in-+x: a policy trained only on
    sagittal slopes never learns the lateral weight shift a side slope needs,
    and side slopes are where a trot's two-foot support line is least forgiving.
    """
    angle = np.radians(_lerp(difficulty, 5.0, 20.0))
    if heading is None:
        heading = float(rng.uniform(0.0, 2 * np.pi))
    X, Y = _coords(rows, cols, hs)
    grade = np.tan(angle)
    h = grade * (X * np.cos(heading) + Y * np.sin(heading))
    return h, {"angle_deg": float(np.degrees(angle)), "heading": heading,
               "grade": float(grade)}


def steps_terrain(
    rows: int, cols: int, hs: float, difficulty: float,
    rng: np.random.Generator, n_obstacles: int = 60,
    size_range: tuple[float, float] = (0.4, 1.4), **_,
) -> tuple[np.ndarray, dict]:
    """Scattered rectangular platforms, 2 cm (easy) to 12 cm (hard) tall."""
    height = _lerp(difficulty, 0.02, 0.12)
    h = np.zeros((rows, cols))
    for _i in range(n_obstacles):
        w = int(round(rng.uniform(*size_range) / hs))
        d = int(round(rng.uniform(*size_range) / hs))
        r = int(rng.integers(0, max(rows - w, 1)))
        c = int(rng.integers(0, max(cols - d, 1)))
        # Up and down in equal measure: a field of only-up obstacles is a field
        # of ramps once the robot is standing on top of them.
        h[r:r + w, c:c + d] = height * rng.choice([-1.0, 1.0])
    return h, {"obstacle_height": height, "n_obstacles": n_obstacles}


def stairs_terrain(
    rows: int, cols: int, hs: float, difficulty: float,
    rng: np.random.Generator, run: float = 0.30, **_,
) -> tuple[np.ndarray, dict]:
    """A staircase running along x: rise 5 cm (easy) to 15 cm (hard), run 30 cm.

    Ascending for ``x > 0`` and descending for ``x < 0``, so a single terrain
    exercises both directions and the episode does not have to guess which way
    the robot will be commanded.
    """
    rise = _lerp(difficulty, 0.05, 0.15)
    X, _ = _coords(rows, cols, hs)
    return rise * np.floor(X / run), {
        "rise": rise, "run": run,
        "slope_deg": float(np.degrees(np.arctan2(rise, run))),
    }


def stones_terrain(
    rows: int, cols: int, hs: float, difficulty: float,
    rng: np.random.Generator, stone_size: float = 0.35,
    height_jitter: float = 0.03, **_,
) -> tuple[np.ndarray, dict]:
    """Stepping stones over a void; gaps 10 cm (easy) to 25 cm (hard).

    Gaps are cells at :data:`GAP_DEPTH`, not missing geometry, so the terrain is
    still one heightfield and the ray-cast scanner sees the void as a very low
    reading — exactly the signal a policy needs to avoid stepping into it.
    """
    gap = _lerp(difficulty, 0.10, 0.25)
    pitch = stone_size + gap
    X, Y = _coords(rows, cols, hs)

    # Position within one stone-plus-gap tile, in [0, pitch).
    u = np.mod(X + pitch / 2, pitch)
    v = np.mod(Y + pitch / 2, pitch)
    on_stone = (u < stone_size) & (v < stone_size)

    tile_x = np.floor((X + pitch / 2) / pitch).astype(int)
    tile_y = np.floor((Y + pitch / 2) / pitch).astype(int)
    jitter = rng.uniform(-height_jitter, height_jitter,
                         size=(tile_x.max() - tile_x.min() + 1,
                               tile_y.max() - tile_y.min() + 1))
    tops = jitter[tile_x - tile_x.min(), tile_y - tile_y.min()]

    return np.where(on_stone, tops, GAP_DEPTH), {
        "gap": gap, "stone_size": stone_size, "pitch": pitch,
    }


GENERATORS = {
    "flat": flat_terrain,
    "rough": rough_terrain,
    "slope": slope_terrain,
    "steps": steps_terrain,
    "stairs": stairs_terrain,
    "stones": stones_terrain,
}


def make_terrain(
    kind: str = "flat",
    difficulty: float = 0.0,
    rng: np.random.Generator | int | None = None,
    size: float = DEFAULT_SIZE,
    horizontal_scale: float = DEFAULT_HORIZONTAL_SCALE,
    spawn_radius: float = SPAWN_RADIUS,
    **kwargs,
) -> Terrain:
    """Build one terrain.

    Args:
        kind: one of :data:`TERRAIN_KINDS`.
        difficulty: ``0`` easiest, ``1`` hardest. Clipped, so a curriculum that
            overshoots saturates instead of extrapolating into nonsense.
        rng: generator or seed. Given a seed, the same terrain comes back every
            time — which is what makes an evaluation episode reproducible.
    """
    if kind not in GENERATORS:
        raise KeyError(f"unknown terrain {kind!r}; expected one of {TERRAIN_KINDS}")
    if not isinstance(rng, np.random.Generator):
        rng = np.random.default_rng(rng)

    rows, cols = _grid(size, horizontal_scale)
    heights, meta = GENERATORS[kind](
        rows=rows, cols=cols, hs=horizontal_scale,
        difficulty=float(np.clip(difficulty, 0.0, 1.0)), rng=rng, **kwargs,
    )
    if spawn_radius > 0.0 and kind != "flat":
        heights = _smooth_spawn(heights, horizontal_scale, spawn_radius)

    return Terrain(
        heights=heights,
        horizontal_scale=horizontal_scale,
        kind=kind,
        difficulty=float(np.clip(difficulty, 0.0, 1.0)),
        metadata=meta,
    )


# -------------------------------------------------------------------- body --
class TerrainBody:
    """Owns the PyBullet heightfield body for one environment.

    Rebuilding in place via ``replaceHeightfieldIndex`` rather than removing and
    re-creating the body: measured at 27 ms for a 12 m terrain, against a 20 s
    episode, and it keeps the body id stable so contact filtering and friction
    settings survive a reset.

    **The first shape is primed with a +/-HEIGHT_BOUND checkerboard.** Bullet
    keeps per-region height bounds from the shape as first created, and a
    ``replaceHeightfieldIndex`` does not update them: ray casts see the new
    surface, but rigid bodies only collide with it where it lies inside the old
    bounds. Until 2026-12-01 the first shape was the env's flat placeholder, so
    only ground within about +/-5.5 cm of z = 0 was solid, and feet went through
    every slope, all stairs and steps from level 2 up -- in all training and
    evaluation before that date. Measured by dropping boxes after a replace:
    flat-primed, 8 % of probe points on a 20 deg slope were solid and 0 % on
    level-5 stairs; checkerboard-primed, 100 % and 88 %, the same as a freshly
    created shape (88 %; the rest are boxes tipping off step edges). Creating a
    fresh shape per rebuild would also work but leaks ~40 MB per rebuild in
    PyBullet (``removeCollisionShape`` refuses a heightfield) and takes 117 ms.

    **The in-place path updates collision geometry but not the render mesh.**
    The physics is right and the picture is wrong — a robot visibly walking on
    flat ground while pitching 24 degrees and falling over, because the stairs it
    is really on were never drawn. Invisible during training, ruinous for a
    video or a GUI session, so ``visual=True`` recreates the body outright.
    """

    def __init__(
        self,
        client: int,
        terrain: Terrain | None = None,
        friction: float = 1.0,
        restitution: float = 0.0,
        visual: bool = False,
    ) -> None:
        self.client = client
        self.friction = friction
        self.restitution = restitution
        self.visual = visual
        self.shape_id: int = -1
        self.body_id: int = -1
        self._dims: tuple[int, int] = (0, 0)
        self.terrain: Terrain | None = None
        self._z_offset: float = 0.0
        #: How many times the body has been created. PyBullet recycles ids after
        #: removeBody, so a stable id proves nothing either way -- this counter
        #: is the only reliable evidence a visual rebuild actually happened.
        self.n_body_creations: int = 0
        if terrain is not None:
            self.rebuild(terrain)

    # ------------------------------------------------------------- rebuild --
    def rebuild(self, terrain: Terrain) -> None:
        """Swap in a new height grid.

        In place by default. With ``visual=True`` the body is destroyed and
        recreated, because an in-place replace leaves the *rendered* mesh
        showing the terrain the shape was first built with.
        """
        lo, hi = float(terrain.heights.min()), float(terrain.heights.max())
        if lo < -HEIGHT_BOUND or hi > HEIGHT_BOUND:
            raise ValueError(
                f"terrain heights {lo:+.2f}..{hi:+.2f} m exceed HEIGHT_BOUND "
                f"+/-{HEIGHT_BOUND} m; the in-place replace would not collide there")
        if self.visual and self.body_id >= 0:
            p.removeBody(self.body_id, physicsClientId=self.client)
            self.body_id = -1
            self.shape_id = -1
        if self.shape_id >= 0 and self._dims != (terrain.rows, terrain.cols):
            # replaceHeightfieldIndex needs the same grid; start a new shape.
            p.removeBody(self.body_id, physicsClientId=self.client)
            self.body_id = -1
            self.shape_id = -1

        first = self.shape_id < 0
        if first and not self.visual:
            # Prime the shape with a +/-HEIGHT_BOUND checkerboard, then replace
            # it with the real heights below. See the class docstring: a shape
            # first built from flat ground stays solid only within +/-5.5 cm.
            self._create_body(terrain, _bounds_primer(terrain.rows, terrain.cols))
            first = False
        kwargs = dict(
            shapeType=p.GEOM_HEIGHTFIELD,
            meshScale=[terrain.horizontal_scale, terrain.horizontal_scale, 1.0],
            heightfieldTextureScaling=(terrain.rows - 1) / 2,
            heightfieldData=terrain.pybullet_data(),
            numHeightfieldRows=terrain.rows,
            numHeightfieldColumns=terrain.cols,
            physicsClientId=self.client,
        )
        if not first:
            kwargs["replaceHeightfieldIndex"] = self.shape_id

        if first:
            self._create_body(terrain, kwargs["heightfieldData"])
        else:
            self.shape_id = p.createCollisionShape(**kwargs)
        p.changeDynamics(
            self.body_id, -1,
            lateralFriction=self.friction, restitution=self.restitution,
            physicsClientId=self.client,
        )
        p.setCollisionFilterGroupMask(
            self.body_id, -1,
            collisionFilterGroup=TERRAIN_COLLISION_GROUP, collisionFilterMask=-1,
            physicsClientId=self.client,
        )
        self.terrain = terrain
        self._align()

    def _create_body(self, terrain: Terrain, data: list[float]) -> None:
        """A new heightfield shape from ``data`` (Bullet order) and its body."""
        self.shape_id = p.createCollisionShape(
            shapeType=p.GEOM_HEIGHTFIELD,
            meshScale=[terrain.horizontal_scale, terrain.horizontal_scale, 1.0],
            heightfieldTextureScaling=(terrain.rows - 1) / 2,
            heightfieldData=data,
            numHeightfieldRows=terrain.rows,
            numHeightfieldColumns=terrain.cols,
            physicsClientId=self.client,
        )
        self.body_id = p.createMultiBody(0, self.shape_id, physicsClientId=self.client)
        p.changeVisualShape(self.body_id, -1, rgbaColor=[0.55, 0.55, 0.58, 1.0],
                            physicsClientId=self.client)
        self._dims = (terrain.rows, terrain.cols)
        self.n_body_creations += 1

    def _align(self) -> None:
        """Cancel Bullet's vertical recentring by measuring it.

        One ray cast at the origin says where the surface actually landed; the
        gap from where :meth:`Terrain.height_at` says it should be is the
        correction. Measured rather than derived because the shift differs
        between the first build and a ``replaceHeightfieldIndex`` — see the
        module docstring. A single sample suffices because the discrepancy is a
        pure vertical translation, which the off-centre probes confirm.
        """
        assert self.terrain is not None
        p.resetBasePositionAndOrientation(
            self.body_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client,
        )
        want = float(self.terrain.height_at(0.0, 0.0))
        measured = self._raycast_z(0.0, 0.0)
        self._z_offset = 0.0 if measured is None else want - measured
        p.resetBasePositionAndOrientation(
            self.body_id, [0.0, 0.0, self._z_offset], [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client,
        )

    def _raycast_z(self, x: float, y: float, from_z: float = 20.0,
                   to_z: float = -20.0) -> float | None:
        hit = p.rayTest([x, y, from_z], [x, y, to_z], physicsClientId=self.client)[0]
        if hit[0] != self.body_id:
            return None
        return float(hit[3][2])

    # -------------------------------------------------------------- queries --
    @property
    def z_offset(self) -> float:
        """Vertical correction currently applied to the body [m]."""
        return self._z_offset

    def height_at(self, x, y):
        """Ground height [m] from the height grid — cheap, no ray cast."""
        assert self.terrain is not None
        return self.terrain.height_at(x, y)

    def spawn_height(self, x: float = 0.0, y: float = 0.0) -> float:
        """Terrain height at the spawn point, for placing the robot."""
        return float(self.height_at(x, y))

    def remove(self) -> None:
        if self.body_id >= 0:
            p.removeBody(self.body_id, physicsClientId=self.client)
            self.body_id = -1
            self.shape_id = -1
            self.terrain = None
