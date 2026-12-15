"""Observation registry — what the policy is allowed to know.

Every observation is a **named term** with a declared dimension, a scale, and a
noise level. A config lists the terms it wants; the builder concatenates them in
that order and reports the total width. Nothing else in the codebase decides what
goes into an observation.

Why a registry and not just a function
--------------------------------------
The experiment matrix has 36 runs, and several of them differ *only* in which
observations exist — blind versus seeing (E7), with and without the contact
history (E4). As a function with flags, each of those is a branch, the branches
multiply, and the observation width becomes something you work out by reading
code. As a registry they are one line of YAML:

.. code-block:: yaml

    observations: [base_ang_vel, projected_gravity, command, joint_pos,
                   joint_vel, last_action, clock, gait_one_hot]   # blind
    # ...append `foot_scan` for the seeing condition. Nothing else changes.

Scaling
-------
Each term carries a ``scale`` that brings it to roughly unit variance, because
PPO's value function and its advantage normalisation both behave badly when one
input block is two orders of magnitude larger than another. Joint velocities run
to ±21 rad/s and projected gravity is bounded by 1; without scaling the former
dominates the first layer's gradients purely by magnitude.

Noise
-----
``noise`` is the standard deviation of additive Gaussian noise **in scaled
units**, applied only when the builder is constructed with ``noise=True``.
Observation noise is a sim-to-real measure, so it belongs with domain
randomisation and is switched off for evaluation — a policy is graded on what it
does, not on how well it copes with an artificially blurred sensor.

What is deliberately *not* observable
--------------------------------------
The base's world position and its linear velocity in the world frame. Neither is
measurable on the real A1 without external tracking, and a policy that learns to
depend on them is a policy that cannot be transferred or honestly reported.
Base *linear* velocity in the body frame is included but flagged: it needs state
estimation on hardware, and it is one of the terms E7-style ablations should
question.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from quadruped.gait.gait_library import N_GAITS, gait_index
from quadruped.robot.a1_config import N_JOINTS, N_LEGS


# ------------------------------------------------------------------ context --
@dataclass
class ObsContext:
    """Everything any observation term is allowed to read.

    Assembled once per control step by the env. Passing one context rather than
    a long argument list means adding a term never changes a signature, which is
    what keeps the registry genuinely open to extension.
    """

    state: object                      # RobotState
    command: np.ndarray                # (3,) [vx, vy, yaw_rate]
    tg: object                         # TGOutput
    subgoal: object                    # Subgoal
    cfg: object                        # RobotConfig
    last_action: np.ndarray = field(default_factory=lambda: np.zeros(N_JOINTS))
    action_history: np.ndarray | None = None        # (H, 12)
    target_error_history: np.ndarray | None = None  # (H, 12)
    foot_scan: np.ndarray | None = None             # (4, 25) or flat
    base_scan: np.ndarray | None = None             # (77,)
    foot_pos_base: np.ndarray | None = None         # (4, 3)


ObsFn = Callable[[ObsContext], np.ndarray]


@dataclass(frozen=True)
class ObsTerm:
    name: str
    dim: int
    fn: ObsFn
    scale: float = 1.0
    noise: float = 0.0
    note: str = ""


OBS_TERMS: dict[str, ObsTerm] = {}


def register_obs(name: str, dim: int, scale: float = 1.0, noise: float = 0.0,
                 note: str = "") -> Callable[[ObsFn], ObsFn]:
    """Decorator registering one observation term."""
    def deco(fn: ObsFn) -> ObsFn:
        if name in OBS_TERMS:
            raise KeyError(f"observation term {name!r} is already registered")
        OBS_TERMS[name] = ObsTerm(name, dim, fn, scale, noise, note)
        return fn
    return deco


# -------------------------------------------------------------------- terms --
@register_obs("base_lin_vel", 3, scale=2.0, noise=0.1,
              note="needs state estimation on hardware; a fair ablation target")
def _base_lin_vel(c: ObsContext) -> np.ndarray:
    return c.state.base_lin_vel_local


@register_obs("base_ang_vel", 3, scale=0.25, noise=0.2,
              note="directly measured by the IMU gyro")
def _base_ang_vel(c: ObsContext) -> np.ndarray:
    return c.state.base_ang_vel_local


@register_obs("projected_gravity", 3, scale=1.0, noise=0.05,
              note="IMU accelerometer; continuous, no gimbal singularity")
def _projected_gravity(c: ObsContext) -> np.ndarray:
    return c.state.projected_gravity


@register_obs("command", 3, scale=1.0,
              note="what the operator asked for; never noisy")
def _command(c: ObsContext) -> np.ndarray:
    return np.asarray(c.command, dtype=np.float64)[:3]


@register_obs("joint_pos", N_JOINTS, scale=1.0, noise=0.01,
              note="relative to the nominal stance, so zero means 'standing'")
def _joint_pos(c: ObsContext) -> np.ndarray:
    return c.state.q - c.cfg.q_nominal


@register_obs("joint_vel", N_JOINTS, scale=0.05, noise=1.5,
              note="scaled by 0.05: the limit is 21 rad/s")
def _joint_vel(c: ObsContext) -> np.ndarray:
    return c.state.qd


@register_obs("last_action", N_JOINTS, scale=1.0,
              note="lets the policy smooth its own output")
def _last_action(c: ObsContext) -> np.ndarray:
    return c.last_action


@register_obs("clock", 2 * N_LEGS, scale=1.0,
              note="sin/cos of each leg's gait phase; smooth across the wrap")
def _clock(c: ObsContext) -> np.ndarray:
    return c.tg.schedule.clock_features()


@register_obs("gait_one_hot", N_GAITS, scale=1.0,
              note="which gait the manager selected")
def _gait_one_hot(c: ObsContext) -> np.ndarray:
    v = np.zeros(N_GAITS)
    v[gait_index(c.subgoal.gait)] = 1.0
    return v


@register_obs("subgoal", 5, scale=1.0,
              note="the manager's continuous parameters, normalised to ~[-1, 1]")
def _subgoal(c: ObsContext) -> np.ndarray:
    g = c.subgoal
    f_lo, f_hi = g.gait.freq_range
    h_lo, h_hi = g.gait.swing_height_range
    return np.array([
        2.0 * (g.resolved_frequency() - f_lo) / max(f_hi - f_lo, 1e-9) - 1.0,
        2.0 * (g.resolved_swing_height() - h_lo) / max(h_hi - h_lo, 1e-9) - 1.0,
        g.stride_scale[0] - 1.0,
        g.stride_scale[1] - 1.0,
        (g.body_height - c.cfg.posture.foot_origin_depth) * 10.0,
    ])


@register_obs("foot_contact", N_LEGS, scale=1.0, noise=0.0,
              note="binary; on hardware this comes from foot force sensors")
def _foot_contact(c: ObsContext) -> np.ndarray:
    return np.asarray(c.state.foot_contact, dtype=np.float64)


@register_obs("foot_pos_base", 3 * N_LEGS, scale=5.0,
              note="where the feet actually are, in the base frame")
def _foot_pos_base(c: ObsContext) -> np.ndarray:
    if c.foot_pos_base is None:
        return np.zeros(3 * N_LEGS)
    return np.asarray(c.foot_pos_base, dtype=np.float64).ravel()


@register_obs("tg_q_ref", N_JOINTS, scale=1.0,
              note="what the trajectory generator is asking for; the residual "
                   "is defined relative to this, so seeing it is not optional")
def _tg_q_ref(c: ObsContext) -> np.ndarray:
    return c.tg.q_ref - c.cfg.q_nominal


@register_obs("target_error_history", 3 * N_JOINTS, scale=5.0,
              note="q_target(t-1) - q(t) over three steps (Aractingi et al. 2023). "
                   "A joint that is commanded somewhere and does not arrive is "
                   "loaded, so this encodes contact and terrain compliance with "
                   "no force sensor at all")
def _target_error_history(c: ObsContext) -> np.ndarray:
    if c.target_error_history is None:
        return np.zeros(3 * N_JOINTS)
    h = np.asarray(c.target_error_history, dtype=np.float64)
    return h[-3:].ravel() if h.shape[0] >= 3 else np.zeros(3 * N_JOINTS)


@register_obs("action_history", 2 * N_JOINTS, scale=1.0,
              note="the two previous residuals, for smoothness")
def _action_history(c: ObsContext) -> np.ndarray:
    if c.action_history is None:
        return np.zeros(2 * N_JOINTS)
    h = np.asarray(c.action_history, dtype=np.float64)
    return h[-2:].ravel() if h.shape[0] >= 2 else np.zeros(2 * N_JOINTS)


@register_obs("foot_scan", 100, scale=5.0, noise=0.02,
              note="4 feet x 25 points. The seeing half of ablation E7")
def _foot_scan(c: ObsContext) -> np.ndarray:
    if c.foot_scan is None:
        return np.zeros(100)
    return np.asarray(c.foot_scan, dtype=np.float64).ravel()


@register_obs("base_scan", 77, scale=5.0, noise=0.02,
              note="11 x 7 look-ahead grid; the manager's terrain preview")
def _base_scan(c: ObsContext) -> np.ndarray:
    if c.base_scan is None:
        return np.zeros(77)
    return np.asarray(c.base_scan, dtype=np.float64).ravel()


@register_obs("base_height", 1, scale=5.0, noise=0.05,
              note="trunk height above the terrain directly beneath it")
def _base_height(c: ObsContext) -> np.ndarray:
    h = float(c.state.base_pos[2])
    if c.base_scan is not None:
        return np.array([h - float(np.median(np.asarray(c.base_scan)))])
    return np.array([h])


#: The worker's default observation, blind. **69 dims** — the blind half of E7.
WORKER_BLIND = (
    "base_lin_vel", "base_ang_vel", "projected_gravity", "command",
    "joint_pos", "joint_vel", "last_action", "clock", "gait_one_hot",
    "subgoal", "foot_contact",
)

#: Blind plus contact history plus perception. **205 dims** — the seeing half.
#: Appended, never interleaved, so the two conditions differ by a suffix and the
#: ablation isolates perception rather than a reshuffled input layout.
WORKER_FULL = WORKER_BLIND + ("target_error_history", "foot_scan")

#: The manager's observation: coarse, low-rate, terrain-forward. **94 dims**.
MANAGER_DEFAULT = (
    "base_lin_vel", "base_ang_vel", "projected_gravity", "command",
    "gait_one_hot", "base_height", "base_scan",
)

#: Preset widths, asserted in the tests so the docstrings above cannot drift.
PRESET_DIMS = {"WORKER_BLIND": 69, "WORKER_FULL": 205, "MANAGER_DEFAULT": 94}


# ------------------------------------------------------------------ builder --
class ObservationBuilder:
    """Concatenates the configured terms into one flat vector.

    Args:
        terms: term names, in the order they will appear in the vector. The
            order is part of the trained policy's interface — reordering it
            invalidates every checkpoint, so it lives in the config, not in code.
        noise: apply each term's declared sensor noise. Off for evaluation.
        rng: source of that noise; pass the env's generator so a seeded episode
            is reproducible down to the sensor noise.
    """

    def __init__(
        self,
        terms: tuple[str, ...] | list[str] = WORKER_BLIND,
        *,
        noise: bool = False,
        rng: np.random.Generator | None = None,
    ) -> None:
        unknown = [t for t in terms if t not in OBS_TERMS]
        if unknown:
            raise KeyError(
                f"unknown observation terms {unknown}; "
                f"registered: {sorted(OBS_TERMS)}"
            )
        self.terms = tuple(terms)
        self.noise = noise
        self.rng = rng if rng is not None else np.random.default_rng()
        self._specs = [OBS_TERMS[t] for t in self.terms]

    @property
    def dim(self) -> int:
        return sum(s.dim for s in self._specs)

    @property
    def slices(self) -> dict[str, slice]:
        """Where each term lives in the vector — for debugging and for figures."""
        out, i = {}, 0
        for s in self._specs:
            out[s.name] = slice(i, i + s.dim)
            i += s.dim
        return out

    def build(self, ctx: ObsContext) -> np.ndarray:
        """The observation vector for one control step."""
        parts = []
        for s in self._specs:
            v = np.asarray(s.fn(ctx), dtype=np.float64).ravel()
            if v.size != s.dim:
                raise ValueError(
                    f"observation term {s.name!r} declared dim {s.dim} but "
                    f"produced {v.size}"
                )
            v = v * s.scale
            if self.noise and s.noise > 0.0:
                v = v + self.rng.normal(0.0, s.noise, size=v.shape)
            parts.append(v)
        return np.concatenate(parts) if parts else np.zeros(0)

    def describe(self) -> str:
        """A human-readable map of the vector, for the thesis appendix."""
        lines = [f"{'term':24} {'dim':>4} {'range':>12} {'scale':>7} {'noise':>7}"]
        lines.append("-" * 60)
        i = 0
        for s in self._specs:
            lines.append(f"{s.name:24} {s.dim:4d} {f'{i}:{i + s.dim}':>12} "
                         f"{s.scale:7.3f} {s.noise:7.3f}")
            i += s.dim
        lines.append("-" * 60)
        lines.append(f"{'TOTAL':24} {self.dim:4d}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"ObservationBuilder({len(self.terms)} terms, dim={self.dim})"
