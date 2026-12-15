"""The four gaits, expressed as data rather than code.

A gait is fully described by *when* each foot is on the ground. Everything else
— foot trajectories, body motion, joint angles — follows from that timing plus
the robot's geometry. Keeping gaits as plain parameter records means adding a
fifth (bound, pronk, amble) is a new entry here, not a new code path anywhere.

Phase offsets are fractions of one cycle in ``[0, 1)``, always in this project's
canonical leg order **FR, FL, RR, RL**. A leg's own phase is
``(global_phase + offset) mod 1``, and it is in stance while that value is below
the duty factor.

Gait design notes
-----------------
- **Walk** — lateral-sequence walk, the footfall order almost all quadrupeds use
  at low speed: RL, FL, RR, FR. With duty 0.75 at least three feet are always
  down, so the support polygon never collapses. Statically stable, hence the
  easiest to run open-loop.
- **Trot** — diagonal pairs (FR+RL, then FL+RR). Only two feet down at a time,
  so it is *dynamically* stable only: the body is always falling toward the
  diagonal it is about to catch. Still forgiving, and the standard workhorse
  gait for quadruped RL.
- **Pace** — lateral pairs (FR+RR, then FL+RL). Both feet on one side lift
  together, so the support line runs fore-aft directly under the body and the
  robot rolls side to side. Real pacing animals counter it with lateral body
  sway the trajectory generator does not produce, so open-loop pace only holds
  with a low swing: measured (T5), 0 falls in 10 s at 4-6 cm, 20-50 % at 7-9 cm
  and 0.2 m/s (none faster), 40 % at 11 cm and 20 % even at 0.5-0.8 m/s.
  Hence ``swing_height_range`` 4-9 cm (was 4-18 cm).
- **Gallop** — transverse gallop, footfall RL, RR, FL, FR, with a suspension
  phase where nothing touches the ground (duty 0.35 means each foot is down only
  a third of the time, and the offsets are clustered so the gaps overlap).
  Open-loop it falls within ~1 s at the old nominal 11 cm swing, but a low swing
  holds: measured (T5), 0 falls at 3-4 cm, at 5 cm 0 at 0.3 and 0.6 m/s and
  10-30 % at 1 m/s, from 6 cm 70-100 % at 0.6 m/s and up, 100 % at 10-11 cm.
  Hence ``swing_height_range`` 3-7 cm (was 5-20 cm). A higher-clearance gallop is still something the residual can
  learn; it just cannot be where an untrained policy starts.

The ladder samples swing heights around the *middle* of each range
(``DifficultyCurriculum.apply_subgoal``), so the range, not the nominal
``swing_height``, decides what an untrained policy meets. With the old ranges
the ladder rung that added pace and gallop survived 0.18 with the prior alone;
with these, the pace rung 0.77 and the gallop rung 0.67
(experiments/2026-12_t5/NOTES.md).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# Index into the canonical leg order, for readability below.
FR, FL, RR, RL = 0, 1, 2, 3


@dataclass(frozen=True)
class GaitParams:
    """Timing and shape parameters for one gait."""

    name: str
    phase_offsets: tuple[float, float, float, float]  # FR, FL, RR, RL, in [0, 1)
    duty_factor: float          # fraction of the cycle spent in stance
    frequency: float            # nominal cycles per second [Hz]
    freq_range: tuple[float, float]
    swing_height: float         # nominal peak foot lift during swing [m]
    swing_height_range: tuple[float, float]
    max_stride: float           # nominal stride length cap [m]
    statically_stable: bool     # >= 3 feet down at all times

    def __post_init__(self) -> None:
        if not 0.0 < self.duty_factor < 1.0:
            raise ValueError(f"{self.name}: duty_factor must be in (0, 1)")
        if not all(0.0 <= o < 1.0 for o in self.phase_offsets):
            raise ValueError(f"{self.name}: phase offsets must be in [0, 1)")
        lo, hi = self.freq_range
        if not lo <= self.frequency <= hi:
            raise ValueError(f"{self.name}: nominal frequency outside freq_range")

    @property
    def offsets(self) -> np.ndarray:
        """(4,) phase offsets as an array."""
        return np.asarray(self.phase_offsets, dtype=np.float64)

    @property
    def period(self) -> float:
        """Duration of one full cycle at the nominal frequency [s]."""
        return 1.0 / self.frequency

    @property
    def stance_duration(self) -> float:
        """Seconds one foot spends on the ground per cycle, at nominal freq."""
        return self.duty_factor / self.frequency

    @property
    def swing_duration(self) -> float:
        """Seconds one foot spends in the air per cycle, at nominal freq."""
        return (1.0 - self.duty_factor) / self.frequency

    def min_feet_down(self, samples: int = 1000) -> int:
        """Fewest feet simultaneously in contact over one cycle.

        Sampled rather than solved: the exact answer needs interval arithmetic
        over four wrapped intervals, and a dense sample answers the question
        ("does the support polygon ever collapse?") just as well.
        """
        phases = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
        leg_phase = (phases + self.offsets) % 1.0
        return int((leg_phase < self.duty_factor).sum(axis=1).min())

    def with_(self, **changes) -> GaitParams:
        """Return a copy with fields replaced — for sweeps and randomisation."""
        return replace(self, **changes)


WALK = GaitParams(
    name="walk",
    phase_offsets=(0.00, 0.50, 0.75, 0.25),
    duty_factor=0.75,
    frequency=1.5,
    freq_range=(1.0, 2.0),
    swing_height=0.08,
    swing_height_range=(0.04, 0.15),
    max_stride=0.20,
    statically_stable=True,
)

TROT = GaitParams(
    name="trot",
    phase_offsets=(0.00, 0.50, 0.50, 0.00),
    duty_factor=0.50,
    frequency=2.5,
    freq_range=(2.0, 3.5),
    swing_height=0.09,
    swing_height_range=(0.04, 0.18),
    max_stride=0.25,
    statically_stable=False,
)

PACE = GaitParams(
    name="pace",
    phase_offsets=(0.00, 0.50, 0.00, 0.50),
    duty_factor=0.50,
    frequency=2.5,
    freq_range=(2.0, 3.5),
    swing_height=0.065,
    swing_height_range=(0.04, 0.09),
    max_stride=0.25,
    statically_stable=False,
)

GALLOP = GaitParams(
    name="gallop",
    phase_offsets=(0.00, 0.10, 0.50, 0.60),
    duty_factor=0.35,
    frequency=3.5,
    freq_range=(2.5, 4.5),
    swing_height=0.05,
    swing_height_range=(0.03, 0.07),
    max_stride=0.30,
    statically_stable=False,
)

# Order matters: this is the index the manager's gait one-hot refers to, and the
# order gait logits are emitted in. Do not reorder without retraining.
GAITS: tuple[GaitParams, ...] = (WALK, TROT, PACE, GALLOP)
GAIT_NAMES: tuple[str, ...] = tuple(g.name for g in GAITS)
GAIT_BY_NAME: dict[str, GaitParams] = {g.name: g for g in GAITS}
N_GAITS = len(GAITS)


def get_gait(key: str | int | GaitParams) -> GaitParams:
    """Look a gait up by name, index, or pass one straight through."""
    if isinstance(key, GaitParams):
        return key
    if isinstance(key, (int, np.integer)):
        return GAITS[int(key)]
    try:
        return GAIT_BY_NAME[key]
    except KeyError:
        raise KeyError(f"unknown gait {key!r}; expected one of {GAIT_NAMES}") from None


def gait_index(key: str | int | GaitParams) -> int:
    """Index of a gait in :data:`GAITS` — the position in the one-hot vector."""
    return GAITS.index(get_gait(key))


def one_hot(key: str | int | GaitParams) -> np.ndarray:
    """(4,) one-hot encoding of a gait, for the policy observation."""
    v = np.zeros(N_GAITS, dtype=np.float64)
    v[gait_index(key)] = 1.0
    return v
