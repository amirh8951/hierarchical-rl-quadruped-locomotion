"""The height-map scanner — how the policy sees the ground it is about to step on.

Two scans, two consumers
------------------------
======= ============================================= ====== =========================
Scan    Layout                                        Rays   Consumer
======= ============================================= ====== =========================
foot    4 feet x 25 points: concentric rings of        100    worker, at 50 Hz
        radius 0/3/6/10 cm with 1/6/8/10 points
        (Shi et al. 2023)
base    11 x 7 grid ahead of the trunk, 15 cm pitch     77    manager, at 10 Hz
======= ============================================= ====== =========================

Sampled in a **gravity-aligned, yaw-only frame**, so the pattern stays flat on
the world when the body pitches into a slope. Rotating the scan with the body
would mean the policy's picture of the ground tilts exactly when the terrain
stops being flat, which is the moment it matters.

Two backends, and how far they actually agree
----------------------------------------------
``"field"`` (default) reads :meth:`Terrain.height_at` — a bilinear lookup in the
array the terrain was generated from. ``"ray"`` casts with ``p.rayTestBatch``
against Bullet's real collision geometry.

They are not identical, and the difference is structural rather than numerical:
Bullet splits every grid cell into **two triangles**, while the array lookup is
**bilinear** over the quad. Those coincide on any planar surface and differ
inside a cell that spans a discontinuity. Measured over 500 random points per
terrain at difficulty 0.8:

======== ========== ========== ========== ==================
kind     mean\\|d\\|  p95        max\\|d\\|   local cell step
======== ========== ========== ========== ==================
flat      0.00000    0.00000    0.00000    —
slope     0.00000    0.00000    0.00000    0.010 m
rough     0.00008    0.00031    0.00058    0.010 m
stairs    0.00002    0.00005    0.00192    0.130 m
steps     0.00021    0.00006    0.02992    0.200 m
stones    0.00300    0.00003    0.20126    1.030 m
======== ========== ========== ========== ==================

So: sub-millimetre for 95% of samples on every terrain, with the large maxima
confined to the single cell straddling a cliff edge, bounded by about half that
cell's height step. For a policy input that is immaterial — a foot near the lip
of a 1 m void reads "very deep" either way — and the bilinear surface has the
continuous gradient the discontinuous one lacks.

The field backend is the default for two reasons:

- **Ray casts hit the robot.** A ray dropped from above a front foot passes
  through that leg's own calf. This is solved (terrain sits in its own collision
  group, see :data:`~quadruped.envs.terrain.TERRAIN_COLLISION_GROUP`) but it is
  a solved problem the array never has.
- **The array is far cheaper**, and cost is not academic here: the scan runs
  every control step of every worker for tens of millions of steps. Measured,
  against the ~3.4 ms a single worker spends per RL step:

  ========= ========== ========== ==========================
  scan      field      ray        share of the step budget
  ========= ========== ========== ==========================
  foot 100  122 us     347 us     3.6% vs 10.2%
  base 77   121 us     299 us     3.6% vs  8.8%
  ========= ========== ========== ==========================

  Perception costs ~3.6% rather than the ~13% budgeted from ray casts, which is
  cheap enough that the blind-vs-seeing ablation (E7) is a question about
  performance rather than about affordability.

The ray backend is kept as the independent check that the field backend tells
the truth, and because it still works if terrain is ever loaded as a mesh.

Sign convention
---------------
A reading is ``reference_z - ground_z``, clipped:

- **positive** — the ground is *below* the reference. Normal; ~0.30 m under a
  standing trunk, ~0 under a planted foot.
- **negative** — the ground is *above* the reference: an obstacle to clear.
- **clipped at** :data:`DEFAULT_CLIP` — a 1 m void and a 3 m void call for the
  same action (do not step there), and letting rare deep readings dominate the
  observation's scale only makes normalisation harder.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pybullet as p

from quadruped.envs.terrain import TERRAIN_COLLISION_GROUP, Terrain

#: Readings are clipped to +-this [m]. See the sign convention above.
DEFAULT_CLIP = 1.0

#: Ray backend: cast from this far above the reference, to this far below.
RAY_ABOVE = 1.0
RAY_BELOW = 2.0


# ------------------------------------------------------------------ patterns --
@dataclass(frozen=True)
class ScanPattern:
    """Sample offsets in a local, yaw-aligned, horizontal frame [m]."""

    offsets: np.ndarray      # (n, 2)
    name: str = "pattern"

    def __post_init__(self) -> None:
        arr = np.ascontiguousarray(self.offsets, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"offsets must be (n, 2), got {arr.shape}")
        object.__setattr__(self, "offsets", arr)

    def __len__(self) -> int:
        return int(self.offsets.shape[0])

    @property
    def radius(self) -> float:
        """Largest sample distance from the origin [m]."""
        return float(np.linalg.norm(self.offsets, axis=1).max()) if len(self) else 0.0


def concentric_pattern(
    radii: tuple[float, ...] = (0.0, 0.03, 0.06, 0.10),
    counts: tuple[int, ...] = (1, 6, 8, 10),
    name: str = "foot",
) -> ScanPattern:
    """Rings of samples around a foot.

    Denser near the centre because that is where the foot will actually land;
    the outer ring exists to notice an edge the foot is about to be placed over,
    not to map the terrain.
    """
    if len(radii) != len(counts):
        raise ValueError("radii and counts must be the same length")
    pts: list[tuple[float, float]] = []
    for r, n in zip(radii, counts):
        if n <= 0:
            continue
        if r == 0.0:
            pts.append((0.0, 0.0))
            continue
        # Stagger each ring's phase so samples do not line up radially and
        # leave blind spokes between them.
        phase = np.pi / max(n, 1)
        for a in np.linspace(0.0, 2 * np.pi, n, endpoint=False) + phase:
            pts.append((r * np.cos(a), r * np.sin(a)))
    return ScanPattern(np.array(pts, dtype=np.float64), name)


def grid_pattern(
    n_forward: int = 11,
    n_lateral: int = 7,
    spacing: float = 0.15,
    forward_offset: float = 0.30,
    name: str = "base",
) -> ScanPattern:
    """A rectangular grid ahead of the trunk, for the manager.

    Biased forward rather than centred: the manager's job is to choose a gait
    and a body height for terrain the robot is *about to* reach, and the ground
    already under it is the worker's problem.
    """
    fx = np.arange(n_forward) * spacing + forward_offset
    ly = (np.arange(n_lateral) - (n_lateral - 1) / 2.0) * spacing
    X, Y = np.meshgrid(fx, ly, indexing="ij")
    return ScanPattern(np.stack([X.ravel(), Y.ravel()], axis=1), name)


#: 25 points per foot; x4 feet = 100 rays, the worker's view.
FOOT_PATTERN = concentric_pattern()
#: 11 x 7 = 77 points ahead of the base, the manager's view.
BASE_PATTERN = grid_pattern()


# ------------------------------------------------------------------ scanner --
class HeightScanner:
    """Samples terrain height around a set of origins.

    Args:
        pattern: sample layout in the local horizontal frame.
        terrain: the height grid, for the ``"field"`` backend.
        client: PyBullet client id, for the ``"ray"`` backend.
        terrain_body_id: with the ray backend, a final check that a hit really
            was the terrain. Belt and braces behind ``collision_mask``.
        collision_mask: restricts ray casts to this collision group.
            :data:`~quadruped.envs.terrain.TERRAIN_COLLISION_GROUP` by default,
            which is what makes rays pass through the robot's own legs instead
            of stopping on them. Pass ``None`` to hit everything.
        clip: readings saturate at +-this [m].
    """

    def __init__(
        self,
        pattern: ScanPattern,
        *,
        terrain: Terrain | None = None,
        client: int | None = None,
        terrain_body_id: int | None = None,
        backend: str = "field",
        clip: float = DEFAULT_CLIP,
        collision_mask: int | None = TERRAIN_COLLISION_GROUP,
    ) -> None:
        if backend not in ("field", "ray"):
            raise ValueError(f"backend must be 'field' or 'ray', got {backend!r}")
        if backend == "field" and terrain is None:
            raise ValueError("backend='field' needs a terrain")
        if backend == "ray" and client is None:
            raise ValueError("backend='ray' needs a physics client")

        self.pattern = pattern
        self.terrain = terrain
        self.client = client
        self.terrain_body_id = terrain_body_id
        self.backend = backend
        self.clip = float(clip)
        self.collision_mask = collision_mask

    # ------------------------------------------------------------- lifecycle --
    def set_terrain(self, terrain: Terrain, terrain_body_id: int | None = None) -> None:
        """Point the scanner at a new terrain after a curriculum rebuild."""
        self.terrain = terrain
        if terrain_body_id is not None:
            self.terrain_body_id = terrain_body_id

    @property
    def n_points(self) -> int:
        return len(self.pattern)

    def shape(self, n_origins: int) -> tuple[int, int]:
        return (n_origins, self.n_points)

    # ------------------------------------------------------------------ scan --
    def sample_points(self, origins_xy: np.ndarray, yaw: float) -> np.ndarray:
        """``(m, n, 2)`` world xy of every sample, for one yaw.

        Exposed separately so tests and the debug visualiser can draw exactly
        the points the policy is reading, rather than a reconstruction of them.
        """
        origins = np.atleast_2d(np.asarray(origins_xy, dtype=np.float64))
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        local = self.pattern.offsets @ rot.T          # (n, 2)
        return origins[:, None, :] + local[None, :, :]

    def scan(
        self,
        origins_xy: np.ndarray,
        yaw: float,
        reference_z: np.ndarray | float,
    ) -> np.ndarray:
        """``(m, n)`` clipped ``reference_z - ground_z`` readings [m]."""
        pts = self.sample_points(origins_xy, yaw)
        ground = (
            self._ground_field(pts) if self.backend == "field" else self._ground_ray(pts)
        )
        ref = np.asarray(reference_z, dtype=np.float64).reshape(-1, 1)
        return np.clip(ref - ground, -self.clip, self.clip)

    def scan_flat(self, origins_xy: np.ndarray, yaw: float,
                  reference_z: np.ndarray | float) -> np.ndarray:
        """:meth:`scan` flattened to ``(m * n,)`` for the observation vector."""
        return self.scan(origins_xy, yaw, reference_z).ravel()

    # --------------------------------------------------------------- backends --
    def _ground_field(self, pts: np.ndarray) -> np.ndarray:
        assert self.terrain is not None
        return self.terrain.height_at(pts[..., 0], pts[..., 1])

    def _ground_ray(self, pts: np.ndarray) -> np.ndarray:
        flat = pts.reshape(-1, 2)
        # Start well above anything the terrain can reach, so a tall obstacle is
        # not missed by a ray that began underneath it.
        top = float(self.terrain.heights.max()) + RAY_ABOVE if self.terrain else RAY_ABOVE
        bottom = float(self.terrain.heights.min()) - RAY_BELOW if self.terrain else -RAY_BELOW

        froms = np.column_stack([flat, np.full(len(flat), top)]).tolist()
        tos = np.column_stack([flat, np.full(len(flat), bottom)]).tolist()
        kwargs = {"physicsClientId": self.client}
        if self.collision_mask is not None:
            # Cast through everything that is not terrain -- above all, through
            # the robot's own calf, which sits directly over its foot's samples.
            kwargs["collisionFilterMask"] = self.collision_mask
        hits = p.rayTestBatch(froms, tos, **kwargs)

        # A ray that hits nothing is a genuine void (off the terrain edge, or a
        # gap cell): reporting the floor of the search is the right answer, and
        # the caller clips it.
        out = np.full(len(flat), bottom, dtype=np.float64)
        for i, hit in enumerate(hits):
            body = hit[0]
            if body < 0:
                continue
            if self.terrain_body_id is not None and body != self.terrain_body_id:
                continue
            out[i] = hit[3][2]
        return out.reshape(pts.shape[:-1])


# ------------------------------------------------------------------ helpers --
def foot_scanner(terrain: Terrain, **kw) -> HeightScanner:
    """The worker's 4 x 25 foot scanner."""
    return HeightScanner(FOOT_PATTERN, terrain=terrain, **kw)


def base_scanner(terrain: Terrain, **kw) -> HeightScanner:
    """The manager's 11 x 7 look-ahead scanner."""
    return HeightScanner(BASE_PATTERN, terrain=terrain, **kw)


def draw_scan(client: int, points: np.ndarray, heights: np.ndarray,
              life_time: float = 0.1) -> None:
    """Draw the sampled points in the GUI, for eyeballing what the policy sees.

    Green where the ground is near the reference, red where it is far — the
    quickest way to confirm the scan is looking where you think it is.
    """
    pts = points.reshape(-1, 2)
    hs = heights.reshape(-1)
    span = max(float(np.abs(hs).max()), 1e-6)
    for (x, y), h in zip(pts, hs):
        t = min(abs(float(h)) / span, 1.0)
        p.addUserDebugLine(
            [x, y, 0.0], [x, y, 0.02], [t, 1.0 - t, 0.0],
            lineWidth=3, lifeTime=life_time, physicsClientId=client,
        )
