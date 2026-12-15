"""Reward registry — what the policy is being paid for.

Same shape as :mod:`quadruped.envs.observations`: named terms, one weight each,
composed by config. That is what makes the energy sweep (**E3**) four YAML files
instead of four code paths, and what makes every reported reward decomposable
into its parts in TensorBoard.

Sign convention, and why it is enforced rather than documented
---------------------------------------------------------------
**Every term returns a quantity to be *maximised*.** Penalties are already
negative when they leave their function, so a weight is always a positive
"how much do I care", never a sign to get backwards.

:class:`RewardComposer` **rejects negative weights**. That is not fussiness: the
first draft of this file documented exactly the convention above and then gave
every penalty a negative default anyway. Weight times term double-negates, so
the defaults paid the policy to burn energy, saturate its actuators and fall
over — and nothing would have surfaced it except a slowly-diverging training run
weeks later. A convention a caller can violate silently is not a convention.

(``legged_gym`` uses the opposite convention — terms return positive magnitudes
and scales carry the sign. Either is fine; mixing them is what bites.)

Tracking terms use ``exp(-e^2 / sigma^2)``, and sigma is load-bearing
----------------------------------------------------------------------
Bounded in ``(0, 1]``, so tracking cannot be traded off against an unbounded
penalty by simply going faster, and its gradient vanishes for large errors —
which stops a hopeless episode (robot on its back, error 3 m/s) from dominating
the batch. ``sigma`` sets the error at which the reward has fallen to ``1/e``.

**That vanishing is a knife edge, and the first value chosen was on the wrong
side of it.** At ``sigma = 0.25`` the reward is already negligible at errors a
learning policy actually has:

    |v - cmd|      sigma=0.25      sigma=0.50
      0.10 m/s        0.852           0.961
      0.30 m/s        0.237           0.698
      0.50 m/s        0.018           0.368
      0.62 m/s        0.002           0.215     <- this run's actual RMSE

At 0.002 the task reward is *off*. Only the penalties had gradient; combined
with ``clip_negative`` most steps returned exactly 0.0, leaving a nearly flat
reward landscape. The policy drifted, ``approx_kl`` ran 10-23x its target, and
after 2 M steps it was **worse than doing nothing**: 0.11 m and a fall at 0.4 s,
against the untouched generator's 3.98 m with no falls.

``sigma = 0.5`` matches ``legged_gym``'s ``tracking_sigma = 0.25`` (they divide
by sigma directly where this divides by sigma squared) — the value that scheme
was actually tuned with.

Why the termination penalty is small
-------------------------------------
It was 50, on the reasoning that falling must outweigh anything risk-taking could
earn. That reasoning is wrong, and measurably so. Over 5 M steps of Stage A, per
episode:

    positives total          +1.04
    all other penalties      -2.06
    termination             -50.00      <- 48x everything else combined

Every gradient was then dominated by "the episode ended" — a signal that says
almost nothing about *which action* caused it. The value function could not fit
it, advantage estimates swung by tens against an informative signal of ~0.01 per
step, and ``approx_kl`` climbed from 0.027 to **3.079** against a 0.02 target:
150x over, meaning every update tore the policy apart. Episode length went
*backwards*, 112 steps to 44, and the fall rate never left 1.000.

Termination is already punished structurally: the episode stops, so the policy
stops collecting the alive bonus and the tracking reward for the remaining ~950
steps. With ``gamma=0.99`` that lost future is worth far more than any explicit
penalty needs to be. ``legged_gym`` sets this to zero for exactly this reason.
1.0 keeps an explicit signal without swamping the one that carries information.

The energy term is the thesis
------------------------------
The proposal's objective is efficient locomotion on uneven terrain, so
``energy`` is not a regulariser here — it is half the point. It is kept as its
own term (rather than folded into ``torque``) precisely so its weight can be
swept independently in E3 and the resulting Cost of Transport reported against
it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from quadruped.robot.a1_config import N_LEGS


# ------------------------------------------------------------------ context --
@dataclass
class RewardContext:
    """Everything any reward term is allowed to read."""

    state: object                       # RobotState
    prev_state: object | None           # RobotState one control step earlier
    command: np.ndarray                 # (3,)
    tg: object                          # TGOutput
    subgoal: object                     # Subgoal
    cfg: object                         # RobotConfig
    action: np.ndarray                  # (12,) residual, in policy units
    prev_action: np.ndarray             # (12,)
    dt: float                           # control timestep [s]
    step_power_w: float = 0.0           # integrated at simulation rate
    terrain_height: float = 0.0         # ground height under the trunk [m]
    foot_terrain_height: np.ndarray | None = None   # (4,) ground under each foot
    undesired_contact: bool = False
    terminated: bool = False
    feet_air_time: np.ndarray | None = None         # (4,) airborne seconds, pre-reset
    feet_touchdown: np.ndarray | None = None        # (4,) landed on THIS step


RewardFn = Callable[[RewardContext], float]


@dataclass(frozen=True)
class RewardTerm:
    name: str
    fn: RewardFn
    default_weight: float
    note: str = ""


REWARD_TERMS: dict[str, RewardTerm] = {}


def register_reward(name: str, default_weight: float, note: str = "") \
        -> Callable[[RewardFn], RewardFn]:
    def deco(fn: RewardFn) -> RewardFn:
        if name in REWARD_TERMS:
            raise KeyError(f"reward term {name!r} is already registered")
        REWARD_TERMS[name] = RewardTerm(name, fn, default_weight, note)
        return fn
    return deco


#: Width of the tracking reward's Gaussian [m/s and rad/s]. See the module
#: docstring: too sharp and the task reward is zero wherever learning happens.
TRACKING_SIGMA = 0.5


def _sq(x) -> float:
    return float(np.square(np.asarray(x, dtype=np.float64)).sum())


# ------------------------------------------------------------------ tracking --
@register_reward("lin_vel_tracking", 1.5,
                 note="the primary task: go where you were told")
def _lin_vel_tracking(c: RewardContext, sigma: float = TRACKING_SIGMA) -> float:
    err = _sq(c.state.base_lin_vel_local[:2] - np.asarray(c.command)[:2])
    return float(np.exp(-err / sigma**2))


@register_reward("ang_vel_tracking", 0.75,
                 note="turn rate; weighted below linear tracking because a "
                      "heading error is recoverable and a fall is not")
def _ang_vel_tracking(c: RewardContext, sigma: float = TRACKING_SIGMA) -> float:
    err = (float(c.state.base_ang_vel_local[2]) - float(c.command[2])) ** 2
    return float(np.exp(-err / sigma**2))


# ------------------------------------------------------------- body posture --
@register_reward("lin_vel_z", 2.0,
                 note="bouncing wastes energy and destabilises the next touchdown")
def _lin_vel_z(c: RewardContext) -> float:
    return -float(c.state.base_lin_vel_local[2]) ** 2


@register_reward("ang_vel_xy", 0.05,
                 note="roll and pitch rate: the pace failure mode is exactly this")
def _ang_vel_xy(c: RewardContext) -> float:
    return -_sq(c.state.base_ang_vel_local[:2])


@register_reward("orientation", 1.0,
                 note="keep the trunk level. On a slope 'level' is still level: "
                      "the robot should not lie down parallel to the hill")
def _orientation(c: RewardContext) -> float:
    return -_sq(c.state.projected_gravity[:2])


@register_reward("base_height", 10.0,
                 note="measured above the terrain, not above z=0, or the term "
                      "punishes the robot for standing on a hill")
def _base_height(c: RewardContext) -> float:
    target = c.subgoal.body_height + c.cfg.kinematics.foot_radius
    actual = float(c.state.base_pos[2]) - float(c.terrain_height)
    return -((actual - target) ** 2)


# ------------------------------------------------------------------- effort --
@register_reward("energy", 2.0e-4,
                 note="THE thesis objective. Mechanical work rate, integrated "
                      "at simulation rate by the env because tau and qd both "
                      "swing within a control step")
def _energy(c: RewardContext) -> float:
    return -float(c.step_power_w)


@register_reward("torque", 1.0e-4,
                 note="ohmic heating proxy; distinct from `energy`, which is "
                      "mechanical. Keeping them separate lets E3 sweep one")
def _torque(c: RewardContext) -> float:
    return -_sq(c.state.tau)


@register_reward("joint_accel", 2.5e-7,
                 note="jerk-limiting; large accelerations wreck real gearboxes")
def _joint_accel(c: RewardContext) -> float:
    if c.prev_state is None:
        return 0.0
    return -_sq((c.state.qd - c.prev_state.qd) / max(c.dt, 1e-9))


@register_reward("action_rate", 0.01,
                 note="penalise a twitchy residual; the single most effective "
                      "term for making a learned gait look natural")
def _action_rate(c: RewardContext) -> float:
    return -_sq(c.action - c.prev_action)


@register_reward("residual_magnitude", 0.02,
                 note="stay near the trajectory generator. Without it the "
                      "residual grows until the analytic prior is irrelevant, "
                      "and the whole argument for the architecture goes with it")
def _residual_magnitude(c: RewardContext) -> float:
    return -_sq(c.action)


@register_reward("joint_limits", 5.0,
                 note="hinge penalty near the URDF stops, where the PD saturates")
def _joint_limits(c: RewardContext, margin: float = 0.1) -> float:
    q = np.asarray(c.state.q, dtype=np.float64)
    lo = c.cfg.q_lower + margin
    hi = c.cfg.q_upper - margin
    over = np.clip(q - hi, 0.0, None) + np.clip(lo - q, 0.0, None)
    return -float(over.sum())


# ---------------------------------------------------------------- foot terms --
@register_reward("foot_slip", 0.1,
                 note="a loaded foot that moves is sliding; on stones and "
                      "stairs this is the difference between climbing and "
                      "scrabbling")
def _foot_slip(c: RewardContext) -> float:
    contact = np.asarray(c.state.foot_contact, dtype=bool)
    if not contact.any():
        return 0.0
    return -float(np.square(np.asarray(c.state.foot_vel)[contact, :2]).sum())


@register_reward("foot_clearance", 1.0,
                 note="swing feet must clear the ground they are over -- "
                      "measured against the *terrain under the foot*, which is "
                      "the whole point on uneven ground")
def _foot_clearance(c: RewardContext) -> float:
    sched = c.tg.schedule
    swing = np.asarray(sched.in_swing, dtype=bool)
    if not swing.any():
        return 0.0
    ground = (np.zeros(N_LEGS) if c.foot_terrain_height is None
              else np.asarray(c.foot_terrain_height, dtype=np.float64))
    height = np.asarray(c.state.foot_pos)[:, 2] - ground
    target = c.subgoal.resolved_swing_height()
    # Only shortfall is penalised: lifting higher than asked is wasteful, but
    # `energy` already charges for that and double-penalising it makes the
    # robot shuffle.
    shortfall = np.clip(target - height, 0.0, None)
    return -float(np.square(shortfall[swing]).sum())


@register_reward("feet_air_time", 1.0,
                 note="reward strides that last, at touchdown only. The target "
                      "comes from the commanded gait, not a constant -- see below")
def _feet_air_time(c: RewardContext) -> float:
    """Credit each touchdown for how long that foot was airborne.

    The target is **the gait's own swing duration**, ``(1 - duty) / frequency``,
    not a fixed number. A constant target is not a stylistic choice here, it is
    a bug: every gait in this project swings shorter than the 0.3 s originally
    used --

        walk 0.167 s   trot 0.200 s   pace 0.200 s   gallop 0.186 s

    -- so the term was negative on *every touchdown of every gait*, penalising
    the policy for following the gait it had just been told to follow. It
    accumulated to -1.67 per episode, one of the three largest penalties, and it
    was unsatisfiable by construction.

    In ``legged_gym`` this term exists to make a gait *emerge* from nothing. Here
    the gait is prescribed by the trajectory generator and ``contact_schedule``
    already rewards matching it, so what is left for this term to do is reward
    committing to a full stride rather than stuttering. Measured against the
    commanded swing duration, that is exactly what it now does.
    """
    if c.feet_air_time is None:
        return 0.0
    gait = c.subgoal.gait
    target = (1.0 - gait.duty_factor) / max(c.subgoal.resolved_frequency(), 1e-6)

    # Only the step a foot actually LANDS, not every step it is in stance.
    # Using the stance mask charged the shortfall once per stance-leg per step,
    # so the penalty scaled with episode length and paid the policy to fall over
    # early: -3.56 per 10 s episode for a robot following the gait perfectly.
    if c.feet_touchdown is None:
        return 0.0
    touchdown = np.asarray(c.feet_touchdown, dtype=bool)
    if not touchdown.any():
        return 0.0
    air = np.asarray(c.feet_air_time, dtype=np.float64)
    credit = float(np.sum((air - target) * touchdown))
    # No credit while standing still, or the robot is paid to freeze mid-swing.
    return credit if np.linalg.norm(np.asarray(c.command)[:2]) > 0.1 else 0.0


@register_reward("stumble", 1.0,
                 note="large horizontal foot force means the foot hit a wall "
                      "rather than a floor -- the classic stair-toe-stub")
def _stumble(c: RewardContext) -> float:
    vel = np.asarray(c.state.foot_vel)
    contact = np.asarray(c.state.foot_contact, dtype=bool)
    horiz = np.linalg.norm(vel[:, :2], axis=1)
    return -float(np.sum(contact & (horiz > 0.5)))


@register_reward("contact_schedule", 0.5,
                 note="reward matching the gait's intended contact pattern. "
                      "This is what keeps a *gait-conditioned* policy actually "
                      "conditioned: without it, every gait converges to trot")
def _contact_schedule(c: RewardContext) -> float:
    want = np.asarray(c.tg.schedule.in_stance, dtype=bool)
    got = np.asarray(c.state.foot_contact, dtype=bool)
    return float(np.sum(want == got)) / N_LEGS


# ------------------------------------------------------------- safety terms --
@register_reward("collision", 1.0,
                 note="anything but a foot touching the world")
def _collision(c: RewardContext) -> float:
    return -1.0 if c.undesired_contact else 0.0


@register_reward("termination", 1.0,
                 note="falling. Deliberately SMALL -- see below; a large value "
                      "destroys learning rather than discouraging falls")
def _termination(c: RewardContext) -> float:
    return -1.0 if c.terminated else 0.0


@register_reward("alive", 0.5,
                 note="a small per-step bonus so that early in training, before "
                      "any tracking reward is earnable, surviving is still "
                      "better than falling over immediately")
def _alive(c: RewardContext) -> float:
    return 1.0


#: Default weights. Tuned as a set — individual values are not independently
#: meaningful, since PPO only ever sees the sum.
DEFAULT_WEIGHTS: dict[str, float] = {n: t.default_weight for n, t in REWARD_TERMS.items()}

#: Stage A (worker) reward: everything except the manager-only shaping.
WORKER_WEIGHTS: dict[str, float] = dict(DEFAULT_WEIGHTS)


# ----------------------------------------------------------------- composer --
class RewardComposer:
    """Weighted sum of the configured terms, with a per-term breakdown.

    Args:
        weights: term name -> weight. Terms absent from the dict are not
            computed at all, so switching a term off costs nothing.
        scale_by_dt: multiply the total by the control timestep. Standard in
            legged RL: it makes the return independent of control frequency, so
            a 50 Hz and a 100 Hz policy can be compared without rescaling every
            weight. ``termination`` is exempt — a one-off event is not a rate.
        clip_negative: clamp the per-step total at zero. Rudin et al. use this
            to stop a policy discovering that early termination is cheaper than
            accumulating penalties — the "suicide" failure mode.
    """

    #: Terms that are events, not rates, and so are not scaled by dt.
    EVENT_TERMS = frozenset({"termination"})

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        *,
        scale_by_dt: bool = True,
        clip_negative: bool = False,
    ) -> None:
        weights = DEFAULT_WEIGHTS if weights is None else weights
        unknown = [k for k in weights if k not in REWARD_TERMS]
        if unknown:
            raise KeyError(
                f"unknown reward terms {unknown}; registered: {sorted(REWARD_TERMS)}"
            )
        negative = {k: v for k, v in weights.items() if v < 0.0}
        if negative:
            raise ValueError(
                f"reward weights must be non-negative, got {negative}. Terms in "
                "this registry already return a value to be MAXIMISED — a "
                "penalty is negative before it is weighted — so a negative "
                "weight double-negates and rewards the thing it names. Use "
                f"{ {k: abs(v) for k, v in negative.items()} } instead."
            )
        self.weights = {k: float(v) for k, v in weights.items() if v != 0.0}
        self.scale_by_dt = scale_by_dt
        self.clip_negative = clip_negative
        self._episode_sums: dict[str, float] = {k: 0.0 for k in self.weights}

    @property
    def terms(self) -> tuple[str, ...]:
        return tuple(self.weights)

    def reset(self) -> None:
        self._episode_sums = {k: 0.0 for k in self.weights}

    def compute(self, ctx: RewardContext) -> tuple[float, dict[str, float]]:
        """``(total, per-term contributions)`` for one control step.

        The breakdown is the diagnostic that matters most during training: a
        reward curve that is flat tells you nothing, whereas a breakdown showing
        ``energy`` at -40 and ``lin_vel_tracking`` at +0.9 tells you exactly
        which weight is wrong.
        """
        parts: dict[str, float] = {}
        rates = 0.0
        events = 0.0
        for name, w in self.weights.items():
            raw = float(REWARD_TERMS[name].fn(ctx))
            value = w * raw
            if name in self.EVENT_TERMS:
                events += value
            else:
                if self.scale_by_dt:
                    value *= ctx.dt
                rates += value
            parts[name] = value
            self._episode_sums[name] += value

        # Clip the *rate* terms only, then add the events. The order is the
        # whole point, and getting it backwards silently removes the largest
        # penalty in the reward.
        #
        # Measured, with events inside the clip: a -50 termination penalty fired
        # on every single episode for 500 k steps and never once reached the
        # policy, because the final step's total was (+0.02 rates) + (-50) and
        # clipped to exactly 0. Falling was free, and the fall rate sat pinned at
        # 1.000 while mean reward climbed happily to +0.65.
        #
        # Clipping exists to stop a policy discovering that ending the episode
        # early is cheaper than accumulating penalties (Rudin et al.). Letting it
        # eat the termination penalty inverts that into the exact incentive it
        # was added to prevent.
        if self.clip_negative:
            rates = max(rates, 0.0)
        return rates + events, parts

    def episode_sums(self) -> dict[str, float]:
        """Per-term totals since the last :meth:`reset` — a TensorBoard panel."""
        return dict(self._episode_sums)

    def describe(self) -> str:
        lines = [f"{'term':24} {'weight':>12}  note"]
        lines.append("-" * 78)
        for name, w in sorted(self.weights.items(), key=lambda kv: -abs(kv[1])):
            lines.append(f"{name:24} {w:12.6g}  {REWARD_TERMS[name].note[:40]}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"RewardComposer({len(self.weights)} terms)"
