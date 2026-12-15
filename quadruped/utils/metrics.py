"""Locomotion metrics — the numbers that go in the thesis tables.

Everything here is pure NumPy with no simulator dependency, so each quantity can
be unit-tested against a hand-computed answer rather than against whatever the
physics happened to produce.

Cost of Transport
-----------------
The headline energy metric, and the one this thesis optimises:

.. math::  \\mathrm{CoT} = \\frac{E}{m g d}

Dimensionless: joules spent per joule-equivalent of weight moved one metre.
Lower is better; a walking human sits near 0.2, a quadruped robot typically
between 0.5 and 3.

**It is undefined when the robot does not travel.** Dividing by ``d = 0`` is what
made the on-rack runs report ``CoT = 972431`` — a number with no meaning that
would nonetheless average happily into a results table and quietly ruin it. Every
function here returns ``nan`` instead, because ``nan`` propagates *visibly*:
``np.mean`` of a column containing it is ``nan``, and someone notices.

Three power conventions, and the difference is not cosmetic
-----------------------------------------------------------
============================ ================================ =======================
Convention                   Formula                          Models
============================ ================================ =======================
``"abs"``     (default)      :math:`\\sum |\\tau_i \\omega_i|`      A drive that dissipates
                                                              braking energy as heat.
``"positive"``               :math:`\\sum \\max(0, \\tau_i \\omega_i)`  A drive that neither
                                                              recovers nor pays for
                                                              negative work.
``"electrical"``             above :math:`+\\ \\alpha \\sum \\tau_i^2`  Adds ohmic (Joule)
                                                              heating in the windings.
============================ ================================ =======================

``"abs"`` is the default because it is what ``scripts/play_gait.py`` already used
for the P2 baseline numbers, so old and new figures stay comparable. It is also
the conservative choice for a robot with no regenerative drive.

The electrical model needs :math:`\\alpha = R/K_t^2` — winding resistance over
squared torque constant, in W/(N·m)². **No verified value for the Unitree A1's
actuators is available**, and the reference implementations do not supply one
(``motion_imitation``'s A1 motor model returns zero viscous damping and carries
no electrical constants). Rather than invent a plausible-looking number that
would silently set the scale of every energy result, ``electrical_power``
requires the coefficient and the CoT helpers return ``nan`` without it. Measure
it, cite it, or report mechanical CoT — all three are defensible; a fabricated
constant is not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

GRAVITY = 9.81

#: Below this path length (m) an episode has not locomoted and CoT is undefined.
MIN_COT_DISTANCE = 0.10

#: Below this speed (m/s) the instantaneous CoT is undefined.
MIN_COT_SPEED = 0.05

POWER_CONVENTIONS = ("abs", "positive", "electrical")


# --------------------------------------------------------------------- power --
def mechanical_power(
    tau: np.ndarray,
    qd: np.ndarray,
    convention: str = "abs",
) -> float:
    """Instantaneous joint mechanical power [W].

    Args:
        tau: ``(..., n)`` joint torques [N·m].
        qd: ``(..., n)`` joint velocities [rad/s].
        convention: ``"abs"`` or ``"positive"`` — see the module docstring.
    """
    work_rate = np.asarray(tau, dtype=np.float64) * np.asarray(qd, dtype=np.float64)
    if convention == "abs":
        return float(np.abs(work_rate).sum())
    if convention == "positive":
        return float(np.maximum(work_rate, 0.0).sum())
    raise ValueError(
        f"convention must be 'abs' or 'positive', got {convention!r}. "
        "For 'electrical' use electrical_power(), which needs a Joule coefficient."
    )


def electrical_power(
    tau: np.ndarray,
    qd: np.ndarray,
    joule_coefficient: float,
    convention: str = "positive",
) -> float:
    """Mechanical power plus ohmic loss [W].

    ``P = P_mech + alpha * sum(tau^2)`` where ``alpha = R / K_t^2``.

    The Joule term dominates when a robot stands still under load: torques are
    large, velocities are zero, so mechanical power reads 0 W while the motors
    are in fact getting hot. Any energy claim about a *standing* posture is
    meaningless without it.

    Args:
        joule_coefficient: ``R/K_t^2`` in W/(N·m)². Must be measured or cited for
            the actuator in question; there is no sane default (see module doc).
    """
    if joule_coefficient < 0.0:
        raise ValueError("joule_coefficient must be non-negative")
    tau = np.asarray(tau, dtype=np.float64)
    return (
        mechanical_power(tau, qd, convention)
        + float(joule_coefficient) * float(np.square(tau).sum())
    )


# ------------------------------------------------------------------ transport --
def cost_of_transport(
    energy_j: float,
    mass_kg: float,
    distance_m: float,
    min_distance: float = MIN_COT_DISTANCE,
) -> float:
    """Dimensionless CoT over a finished episode: ``E / (m g d)``.

    Returns ``nan`` when ``distance_m`` is below ``min_distance``. That is the
    honest answer — a robot that stayed put has no cost *per metre*, not an
    enormous one — and it keeps a failed run from poisoning an averaged table.
    """
    if not np.isfinite(distance_m) or abs(distance_m) < min_distance:
        return float("nan")
    return float(energy_j / (mass_kg * GRAVITY * abs(distance_m)))


def cost_of_transport_instant(
    power_w: float,
    mass_kg: float,
    speed_ms: float,
    min_speed: float = MIN_COT_SPEED,
) -> float:
    """CoT from instantaneous power and speed, for per-step logging.

    Prefer :func:`cost_of_transport` for anything reported: integrating first and
    dividing once is numerically better behaved than averaging a quotient whose
    denominator passes near zero every stride.
    """
    if not np.isfinite(speed_ms) or abs(speed_ms) < min_speed:
        return float("nan")
    return float(power_w / (mass_kg * GRAVITY * abs(speed_ms)))


# ----------------------------------------------------------------------- slip --
def foot_slip(
    foot_pos: np.ndarray,
    foot_pos_prev: np.ndarray,
    contact: np.ndarray,
    contact_prev: np.ndarray,
) -> np.ndarray:
    """(4,) horizontal distance each stance foot slid this step [m].

    A foot that is loaded should be stationary; anything it moves is slip. Only
    feet in contact at *both* samples count, so the swing-to-stance transition —
    where the foot legitimately travels between samples — is not miscounted.

    Vertical motion is excluded deliberately: on uneven terrain a loaded foot can
    settle into compliant contact without sliding, and counting that as slip
    would penalise exactly the terrain the thesis is about.
    """
    held = np.asarray(contact, dtype=bool) & np.asarray(contact_prev, dtype=bool)
    delta = np.asarray(foot_pos, dtype=np.float64)[..., :2] - np.asarray(
        foot_pos_prev, dtype=np.float64
    )[..., :2]
    return np.where(held, np.linalg.norm(delta, axis=-1), 0.0)


# ----------------------------------------------------------------- statistics --
def rmse(errors: Sequence[float] | np.ndarray) -> float:
    """Root-mean-square of an error sequence; ``nan`` if empty."""
    e = np.asarray(errors, dtype=np.float64)
    if e.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(e))))


def _safe_mean(values: Sequence[float] | np.ndarray) -> float:
    v = np.asarray(values, dtype=np.float64)
    return float(np.mean(v)) if v.size else float("nan")


# ------------------------------------------------------------------- episode --
@dataclass
class EpisodeAccumulator:
    """Streaming metrics for one episode, updated once per control step.

    Streaming rather than log-everything-then-reduce: at 2000 steps/s across 8
    workers, holding full per-step histories for a 30 M-step run is gigabytes of
    RAM for numbers nobody reads. Only the reductions are kept.

    Args:
        mass_kg: total robot mass, for CoT.
        dt: control timestep [s], for integrating power into energy.
        power_convention: ``"abs"``, ``"positive"`` or ``"electrical"``.
        joule_coefficient: required by ``"electrical"``; ``None`` otherwise.
    """

    mass_kg: float
    dt: float
    power_convention: str = "abs"
    joule_coefficient: float | None = None
    min_cot_distance: float = MIN_COT_DISTANCE
    n_gaits: int = 4

    # -- running totals -----------------------------------------------------
    steps: int = field(default=0, init=False)
    energy_j: float = field(default=0.0, init=False)
    path_length_m: float = field(default=0.0, init=False)
    slip_m: float = field(default=0.0, init=False)
    _start_xy: np.ndarray | None = field(default=None, init=False, repr=False)
    _last_xy: np.ndarray | None = field(default=None, init=False, repr=False)
    _last_foot_pos: np.ndarray | None = field(default=None, init=False, repr=False)
    _last_contact: np.ndarray | None = field(default=None, init=False, repr=False)
    _vel_err: list[float] = field(default_factory=list, init=False, repr=False)
    _yaw_err: list[float] = field(default_factory=list, init=False, repr=False)
    _heights: list[float] = field(default_factory=list, init=False, repr=False)
    _rolls: list[float] = field(default_factory=list, init=False, repr=False)
    _pitches: list[float] = field(default_factory=list, init=False, repr=False)
    _torques: list[float] = field(default_factory=list, init=False, repr=False)
    _gait_counts: np.ndarray | None = field(default=None, init=False, repr=False)
    fell: bool = field(default=False, init=False)
    terrain_level: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.power_convention not in POWER_CONVENTIONS:
            raise ValueError(
                f"power_convention must be one of {POWER_CONVENTIONS}, "
                f"got {self.power_convention!r}"
            )
        if self.power_convention == "electrical" and self.joule_coefficient is None:
            raise ValueError(
                "power_convention='electrical' needs joule_coefficient = R/K_t^2 "
                "[W/(N*m)^2]. No verified value exists for the A1 actuators; "
                "measure it or use the mechanical conventions."
            )
        self.reset()

    # ------------------------------------------------------------- lifecycle --
    def reset(self) -> None:
        self.steps = 0
        self.energy_j = 0.0
        self.path_length_m = 0.0
        self.slip_m = 0.0
        self._start_xy = None
        self._last_xy = None
        self._last_foot_pos = None
        self._last_contact = None
        self._vel_err.clear()
        self._yaw_err.clear()
        self._heights.clear()
        self._rolls.clear()
        self._pitches.clear()
        self._torques.clear()
        self._gait_counts = np.zeros(self.n_gaits, dtype=np.int64)
        self.fell = False
        self.terrain_level = 0

    # ---------------------------------------------------------------- update --
    def update(
        self,
        *,
        tau: np.ndarray,
        qd: np.ndarray,
        base_pos: np.ndarray,
        base_rpy: np.ndarray,
        base_lin_vel_local: np.ndarray,
        base_ang_vel_local: np.ndarray,
        command: np.ndarray,
        foot_pos: np.ndarray,
        foot_contact: np.ndarray,
        gait_index: int | None = None,
        power_w: float | None = None,
    ) -> None:
        """Fold one control step into the running totals.

        Args:
            power_w: pre-computed power, if the caller already integrated it at
                simulation rate. Sampling ``tau·qd`` only at 50 Hz under-counts
                energy, because both factors swing within a control step — so the
                env should accumulate at 500 Hz and pass the mean in here.
        """
        base_pos = np.asarray(base_pos, dtype=np.float64)
        xy = base_pos[:2]

        if power_w is None:
            if self.power_convention == "electrical":
                power_w = electrical_power(tau, qd, float(self.joule_coefficient))
            else:
                power_w = mechanical_power(tau, qd, self.power_convention)
        self.energy_j += float(power_w) * self.dt

        if self._start_xy is None:
            self._start_xy = xy.copy()
        else:
            self.path_length_m += float(np.linalg.norm(xy - self._last_xy))
        self._last_xy = xy.copy()

        foot_pos = np.asarray(foot_pos, dtype=np.float64)
        contact = np.asarray(foot_contact, dtype=np.float64) > 0.5
        if self._last_foot_pos is not None:
            self.slip_m += float(
                foot_slip(foot_pos, self._last_foot_pos, contact, self._last_contact).sum()
            )
        self._last_foot_pos = foot_pos.copy()
        self._last_contact = contact.copy()

        command = np.asarray(command, dtype=np.float64)
        v = np.asarray(base_lin_vel_local, dtype=np.float64)
        self._vel_err.append(float(np.linalg.norm(v[:2] - command[:2])))
        self._yaw_err.append(
            float(np.asarray(base_ang_vel_local, dtype=np.float64)[2] - command[2])
        )

        self._heights.append(float(base_pos[2]))
        rpy = np.asarray(base_rpy, dtype=np.float64)
        self._rolls.append(float(rpy[0]))
        self._pitches.append(float(rpy[1]))
        self._torques.append(float(np.abs(np.asarray(tau, dtype=np.float64)).mean()))

        if gait_index is not None:
            self._gait_counts[int(gait_index)] += 1

        self.steps += 1

    # --------------------------------------------------------------- summary --
    def summary(self) -> dict[str, float]:
        """Reduce to the row this episode contributes to a results table."""
        if self.steps == 0:
            return {"steps": 0}

        net = (
            float(np.linalg.norm(self._last_xy - self._start_xy))
            if self._start_xy is not None
            else 0.0
        )
        duration = self.steps * self.dt
        mean_power = self.energy_j / duration if duration > 0 else float("nan")
        counts = self._gait_counts.astype(np.float64)
        usage = counts / counts.sum() if counts.sum() else counts

        return {
            "steps": float(self.steps),
            "duration_s": duration,
            "path_length_m": self.path_length_m,
            "net_displacement_m": net,
            # 1.0 = travelled in a straight line; low means it wandered or spun,
            # which a distance-only column hides completely.
            "straightness": net / self.path_length_m if self.path_length_m > 1e-9 else float("nan"),
            "mean_speed_ms": self.path_length_m / duration if duration > 0 else float("nan"),
            "energy_j": self.energy_j,
            "mean_power_w": mean_power,
            "cost_of_transport": cost_of_transport(
                self.energy_j, self.mass_kg, self.path_length_m, self.min_cot_distance
            ),
            "vel_tracking_rmse": rmse(self._vel_err),
            "yaw_tracking_rmse": rmse(self._yaw_err),
            "slip_m": self.slip_m,
            "slip_per_m": self.slip_m / self.path_length_m
            if self.path_length_m > 1e-9
            else float("nan"),
            "mean_height_m": _safe_mean(self._heights),
            "height_std_m": float(np.std(self._heights)) if self._heights else float("nan"),
            "mean_abs_roll_deg": float(np.degrees(_safe_mean(np.abs(self._rolls)))),
            "mean_abs_pitch_deg": float(np.degrees(_safe_mean(np.abs(self._pitches)))),
            "mean_abs_torque_nm": _safe_mean(self._torques),
            "fell": float(self.fell),
            "terrain_level": float(self.terrain_level),
            **{f"gait_usage_{i}": float(u) for i, u in enumerate(usage)},
        }


# ----------------------------------------------------------------------- run --
class RunAccumulator:
    """Aggregates episode summaries into the mean ± std a table reports.

    ``nan`` entries are skipped per-column rather than poisoning the whole
    aggregate, so a run where two episodes out of fifty failed to travel still
    yields a usable CoT — with ``cost_of_transport_n`` recording how many
    episodes actually contributed. A mean over 48 of 50 is a fine number; a mean
    that silently pretends it had 50 is not.
    """

    def __init__(self) -> None:
        self._rows: list[dict[str, float]] = []

    def add(self, summary: dict[str, float]) -> None:
        if summary.get("steps", 0):
            self._rows.append(dict(summary))

    def extend(self, summaries: Iterable[dict[str, float]]) -> None:
        for s in summaries:
            self.add(s)

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def fall_rate(self) -> float:
        """Fraction of episodes that ended in a fall; ``nan`` with no episodes."""
        if not self._rows:
            return float("nan")
        return float(np.mean([r.get("fell", 0.0) for r in self._rows]))

    def summary(self) -> dict[str, float]:
        if not self._rows:
            return {"episodes": 0.0, "fall_rate": float("nan")}

        keys = sorted({k for r in self._rows for k in r})
        out: dict[str, float] = {"episodes": float(len(self._rows))}
        for k in keys:
            vals = np.array([r[k] for r in self._rows if k in r], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                out[f"{k}_mean"] = float("nan")
                out[f"{k}_std"] = float("nan")
            else:
                out[f"{k}_mean"] = float(finite.mean())
                out[f"{k}_std"] = float(finite.std())
            if finite.size != vals.size:
                out[f"{k}_n"] = float(finite.size)
        out["fall_rate"] = self.fall_rate
        return out


# -------------------------------------------------------------------- render --
def format_value(value: float, width: int = 7, precision: int = 2) -> str:
    """Render a metric for a console table, with ``nan`` shown as an em dash.

    Printing ``nan`` as ``—`` is not decoration: it reads as "not applicable",
    which is what it means, whereas ``nan`` reads as "something broke" and
    ``972431`` reads as a measurement.
    """
    if not np.isfinite(value):
        return f"{'—':>{width}}"
    return f"{value:{width}.{precision}f}"
