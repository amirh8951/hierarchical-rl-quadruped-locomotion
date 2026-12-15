"""Curricula — keeping every environment at the edge of its own ability.

Three independent ramps, deliberately not merged into one "difficulty" knob,
because they answer different questions and E2 needs to switch off exactly one
of them:

=============================== ======================================================
:class:`TerrainCurriculum`      which terrain, how hard                        (**E2**)
:class:`DifficultyCurriculum`   which gaits, how wide the subgoal, how much
                                domain randomisation
:class:`CommandCurriculum`      how fast the robot is asked to go (set by
                                the difficulty ladder's rungs since T7)
:class:`RewardCurriculum`       how hard the penalties bite
=============================== ======================================================

**Four axes, and forgetting three of them is what broke the first training
runs.** A terrain curriculum alone still starts the policy on all four gaits,
full-width subgoals and full domain randomisation simultaneously. Measured with
``action = 0``, that combination survives 1.79 s and falls 6/6 — the policy never
experiences a successful step, so there is nothing to learn from. The same
config with one rung of each axis removed survives the full 10 s episode.

Terrain: the "game-inspired" scheme
------------------------------------
From Rudin et al. (*Learning to Walk in Minutes*), and the reason it works is
worth stating: a fixed distribution over difficulties wastes most of its samples.
Early on, hard terrain produces nothing but falls, from which almost no gradient
survives; late on, easy terrain is solved and produces no gradient either. Per-
environment promotion keeps each worker on terrain it can *almost* do.

- Terrain is a grid: **rows are difficulty, columns are type**.
- **Promote** when the robot covered more than half the distance its command
  asked for; **demote** below a quarter. The band between is a hysteresis gap,
  without which an environment at the boundary oscillates every episode.
- An environment promoted past the top row is **re-rolled to a random row**
  rather than pinned at the maximum. Pinning collapses the distribution onto the
  hardest terrain and the policy forgets how to walk on flat ground — the
  classic catastrophic-forgetting failure of a one-way curriculum.

The level histogram over all workers is the single most informative training
diagnostic, and a thesis figure in its own right.

Rewards: why penalties ramp in
-------------------------------
Energy, torque and action-rate penalties are all satisfied perfectly by standing
still. Applied at full strength from step zero they dominate the tracking reward
before the policy can walk at all, and the run converges on a robot that has
learned to do nothing efficiently. Ramping them in over the first few million
steps lets locomotion appear first and efficiency be optimised second.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from quadruped.envs.commands import CommandRanges
from quadruped.envs.terrain import TERRAIN_KINDS

#: Fraction of the commanded distance that earns a promotion / forces a demotion.
PROMOTE_FRACTION = 0.5
DEMOTE_FRACTION = 0.25


# ------------------------------------------------------------------ terrain --
class TerrainCurriculum:
    """Per-environment terrain difficulty, promoted and demoted by performance.

    Args:
        n_levels: difficulty rows. Level ``i`` maps to difficulty
            ``i / (n_levels - 1)``, so level 0 is the generator's easy end.
        kinds: terrain types (the columns). Restrict this for a single-terrain
            study; the default is all six.
        start_level: where a fresh environment begins.
        enabled: ``False`` freezes the level — this is the E2 control condition,
            where difficulty is instead sampled uniformly at random.
    """

    def __init__(
        self,
        n_levels: int = 6,
        kinds: tuple[str, ...] = TERRAIN_KINDS,
        *,
        start_level: int = 0,
        enabled: bool = True,
        rng: np.random.Generator | None = None,
    ) -> None:
        if n_levels < 1:
            raise ValueError("n_levels must be >= 1")
        unknown = [k for k in kinds if k not in TERRAIN_KINDS]
        if unknown:
            raise KeyError(f"unknown terrain kinds {unknown}")

        self.n_levels = int(n_levels)
        self.kinds = tuple(kinds)
        self.enabled = enabled
        self.rng = rng if rng is not None else np.random.default_rng()
        self.level = int(np.clip(start_level, 0, self.n_levels - 1))
        self.kind = self.kinds[0]
        self._visits = np.zeros(self.n_levels, dtype=np.int64)
        self.n_promotions = 0
        self.n_demotions = 0

    # ---------------------------------------------------------------- query --
    @property
    def difficulty(self) -> float:
        """Level as the ``[0, 1]`` scalar the terrain generators take."""
        if self.n_levels == 1:
            return 0.0
        return self.level / (self.n_levels - 1)

    def histogram(self) -> np.ndarray:
        """Normalised count of episodes started at each level."""
        total = self._visits.sum()
        return self._visits / total if total else self._visits.astype(np.float64)

    # ------------------------------------------------------------- lifecycle --
    def start_episode(self) -> tuple[str, float]:
        """Pick this episode's ``(kind, difficulty)``.

        The *type* is redrawn every episode while the *level* persists: a robot
        that can handle 8 cm steps should meet 8 cm stairs too, and letting type
        drift with performance would confound "harder" with "different".
        """
        self.kind = str(self.rng.choice(self.kinds))
        if not self.enabled:
            # E2 control: difficulty sampled uniformly instead of earned.
            self.level = int(self.rng.integers(0, self.n_levels))
        self._visits[self.level] += 1
        return self.kind, self.difficulty

    def end_episode(self, travelled_m: float, commanded_m: float,
                    fell: bool = False) -> int:
        """Promote, demote or hold. Returns the change in level.

        Args:
            travelled_m: distance actually covered.
            commanded_m: distance the command asked for over a **full-length**
                episode — not over the time the robot survived. See below.
            fell: whether the episode ended in a fall.

        The denominator has to be the full episode, and getting that wrong
        inverts the curriculum. Measured on a 20 k-step smoke run: with the
        denominator taken over *elapsed* time, a policy falling within 0.8 s had
        commanded only 0.4 m, travelled 0.35 m, scored 87% and was **promoted** —
        so a 100% fall rate drove the mean terrain level to 3.4 out of 5. The
        curriculum was rewarding falling over quickly.

        A fall also never promotes, independently of the ratio. The distance
        test asks "did it get where it was going"; that question is not
        meaningful about an episode that ended on its side, and the explicit
        guard says so rather than relying on the arithmetic to work out.
        """
        if not self.enabled or commanded_m <= 1e-6:
            return 0
        ratio = travelled_m / commanded_m
        if fell:
            ratio = min(ratio, DEMOTE_FRACTION * 0.999)
        before = self.level

        if ratio > PROMOTE_FRACTION:
            if self.level >= self.n_levels - 1:
                # Re-roll rather than pin: a worker parked on the hardest
                # terrain forever stops producing easy-terrain experience, and
                # the policy forgets flat ground.
                self.level = int(self.rng.integers(0, self.n_levels))
                self.n_promotions += 1
            else:
                self.level += 1
                self.n_promotions += 1
        elif ratio < DEMOTE_FRACTION:
            self.level = max(self.level - 1, 0)
            if self.level != before:
                self.n_demotions += 1

        return self.level - before

    def state_dict(self) -> dict:
        """For checkpointing — a resumed run must not restart at level 0."""
        return {"level": self.level, "visits": self._visits.tolist(),
                "n_promotions": self.n_promotions, "n_demotions": self.n_demotions}

    def load_state_dict(self, state: dict) -> None:
        self.level = int(state["level"])
        self._visits = np.array(state["visits"], dtype=np.int64)
        self.n_promotions = int(state.get("n_promotions", 0))
        self.n_demotions = int(state.get("n_demotions", 0))

    def __repr__(self) -> str:
        return (f"TerrainCurriculum(level={self.level}/{self.n_levels - 1}, "
                f"kind={self.kind!r}, difficulty={self.difficulty:.2f})")


# ------------------------------------------------------------------ command --
class CommandCurriculum:
    """Widens the velocity command ranges as tracking improves.

    Global rather than per-environment: command difficulty should reflect how
    good the *policy* is, and the policy is shared across workers.

    **Superseded by the difficulty ladder** when the env's
    ``command_from_ladder`` is on (the default since T7): :meth:`follow_ladder`
    then sets the width from the rung and :meth:`update` does nothing. The
    tracking rule below is kept for :data:`V1_STAGES` and old runs. Its flaw,
    measured in results/pilots_t8: one episode under ``promote_error`` widens
    the ranges for good, so the width ends wherever the luckiest early episodes
    left it (0.42 or 0.90 in runs that differed only in learning rate).
    """

    def __init__(
        self,
        full_ranges: CommandRanges | None = None,
        *,
        start_factor: float = 0.4,
        step: float = 0.1,
        promote_error: float = 0.15,
        enabled: bool = True,
    ) -> None:
        self.full = full_ranges if full_ranges is not None else CommandRanges()
        self.factor = float(np.clip(start_factor, 0.0, 1.0))
        self.step = float(step)
        self.promote_error = float(promote_error)
        self.enabled = enabled
        self._from_ladder = False

    @property
    def ranges(self) -> CommandRanges:
        return self.full if not self.enabled else self.full.scaled(self.factor)

    def follow_ladder(self, factor: float | None) -> None:
        """Take the width from the difficulty rung; ``None`` hands it back to
        the tracking rule (a ladder whose rungs do not set one)."""
        self._from_ladder = factor is not None
        if self._from_ladder:
            self.factor = float(np.clip(factor, 0.0, 1.0))

    def update(self, tracking_rmse: float) -> float:
        """Widen the ranges once mean tracking error drops below the threshold."""
        if not self.enabled or self._from_ladder or not np.isfinite(tracking_rmse):
            return self.factor
        if tracking_rmse < self.promote_error:
            self.factor = float(np.clip(self.factor + self.step, 0.0, 1.0))
        return self.factor

    def state_dict(self) -> dict:
        return {"factor": self.factor}

    def load_state_dict(self, state: dict) -> None:
        self.factor = float(state["factor"])

    def __repr__(self) -> str:
        return f"CommandCurriculum(factor={self.factor:.2f})"


# ------------------------------------------------------------------- reward --
@dataclass
class RewardCurriculum:
    """Ramps penalty weights in over the first ``ramp_steps`` of training.

    ``ramp_steps`` counts the **whole run's** environment steps, which each
    worker learns from :meth:`set_steps` (``quadruped.rl.callbacks.
    TrainingClock`` calls it through the env at every rollout). Until T7 only
    :meth:`step` existed, so each worker counted its *own* steps: with 14
    workers the documented 3 M-step ramp took 42 M, every run so far ended with
    penalties at 0.21 (5 M pilots) to 0.42 (stage_a_seed0, 15 M) of their
    weights, and a resumed run restarted at ``start_scale``. Without the
    callback (a single env, a script of its own) it still counts locally.

    Args:
        ramp_terms: which weights are ramped. Tracking and survival terms are
            deliberately excluded — they need to be at full strength from the
            first step or there is nothing to learn toward.
        start_scale: multiplier at step 0.
        ramp_steps: environment steps over which it reaches 1.0.
    """

    ramp_terms: tuple[str, ...] = (
        "energy", "torque", "joint_accel", "action_rate",
        "residual_magnitude", "foot_slip", "stumble",
    )
    start_scale: float = 0.1
    ramp_steps: int = 3_000_000
    enabled: bool = True
    _steps: int = field(default=0, init=False)

    @property
    def scale(self) -> float:
        if not self.enabled or self.ramp_steps <= 0:
            return 1.0
        t = min(self._steps / self.ramp_steps, 1.0)
        return float(self.start_scale + (1.0 - self.start_scale) * t)

    def step(self, n: int = 1) -> None:
        self._steps += int(n)

    def set_steps(self, n: int) -> None:
        """Set the run's total step count (the global clock)."""
        self._steps = max(int(n), 0)

    def apply(self, weights: dict[str, float]) -> dict[str, float]:
        """Return ``weights`` with the ramped terms scaled by :attr:`scale`."""
        s = self.scale
        return {k: (v * s if k in self.ramp_terms else v) for k, v in weights.items()}

    def state_dict(self) -> dict:
        return {"steps": self._steps}

    def load_state_dict(self, state: dict) -> None:
        self._steps = int(state["steps"])

    def __repr__(self) -> str:
        return f"RewardCurriculum(scale={self.scale:.3f}, steps={self._steps})"


# -------------------------------------------------------------- difficulty --
@dataclass
class DifficultyStage:
    """One rung of the task-difficulty ladder.

    Args:
        name: shown in logs and TensorBoard.
        gaits: which gaits the scripted subgoal sampler may draw.
        subgoal_width: 0 pins every continuous subgoal parameter at its nominal
            value, 1 opens the full configured range.
        randomization: 0 disables domain randomisation, 1 applies it in full.
        promote_at: fraction of recent episodes that must survive to move up.
        command_factor: how far the velocity-command ranges are open on this
            rung (``CommandRanges.scaled``). ``None`` leaves the width to
            :class:`CommandCurriculum`'s own tracking rule (the v1 behaviour,
            and what :data:`V1_STAGES` does).
    """

    name: str
    gaits: tuple[str, ...]
    terrains: tuple[str, ...]
    subgoal_width: float
    randomization: float
    promote_at: float = 0.5
    command_factor: float | None = None


#: The ladder, easiest first. Each rung adds **one** kind of difficulty, so a run
#: that stalls says which one it stalled on.
#:
#: **Terrain type is on the ladder, and leaving it off cost a whole training
#: run.** ``TerrainCurriculum`` ramps how *rough* a given type is, but picks the
#: *type* uniformly at random from episode one. With every type in from the start
#: a third of all episodes were unsurvivable at any level, the ladder pinned at
#: rung 0 for 3.75 M steps, and episode length fell 416 -> 170 while the policy
#: trained mostly on failure.
#:
#: **v2 (T5, 2026-12).** The v1 ladder was tuned while slopes, stairs and steps
#: >= L2 had no collision (fixed in ea29acb) and over a prior with three faults
#: (fixed in T5, see ``EnvConfig.continuous_stance``). Re-measured with the
#: analytic prior alone (``action = 0``), training config, rung frozen, terrain
#: level 0, 20 s, 60 episodes per rung (experiments/2026-12_t5):
#:
#:     ladder:  v1        v1        v1            v2
#:     prior:   v1 (old   v1        v2            v2
#:              ranges)
#:     0 basic       0.80      0.83      0.78    0 basic   0.78
#:     1 shaped      0.73      0.83      0.77    1 shaped  0.77
#:     2 robust      0.67      0.63      0.83    2 robust  0.83
#:     3 sloped      0.75      0.72      0.78    3 sloped  0.78
#:     4 all_gaits   0.10      0.52      0.85    4 stairs  0.82
#:     5 hard_ground 0.02      0.32      0.70    5 stones  0.75
#:     6 full        0.08      0.17      0.62    6 pace    0.77
#:                                               7 gallop  0.67
#:                                               8 full    0.55
#:
#: ("old ranges": pace and gallop swing heights before T5, see gait_library.)
#: After T8 (gait blending and the schedule's lift-off fix) the v2 column reads
#: 0.73 0.72 0.72 0.80 0.87 0.75 0.70 0.70 0.68 (experiments/2026-12_t8).
#: What made the top rungs survivable is the fixed prior and the pace/gallop
#: swing ranges: with both, even the v1 ladder clears 0.5 on every rung. The
#: ladder itself was changed for a different reason, its own rule above: v1's
#: ``all_gaits`` added pace *and* gallop and ``hard_ground`` stairs *and*
#: stones, so a run stalling there could not say which one it stalled on. Now
#: terrain comes before gaits (walk and trot master the ground first) and every
#: terrain type and gait has its own rung. The cost is two more promotions.
#:
#: Stairs alone on rung 4: 0.87 (v1 prior 0.47). **Stones survive 0 on every
#: rung**, by design rather than a tuning miss: the prior is blind, and a gap
#: becomes a trench at least one 5 cm heightfield cell wide that a foot steps
#: into. With no gap 0 falls; 2 cm is borderline (0-100 % depending on seeds and
#: gait); 4 cm and up 40-100 %; the level-0 gap, 10 cm, 90-100 %. Making level 0
#: easier would mean gaps that are not gaps. Crossing stones is what the foot
#: scan is for.
#:
#: **These numbers hold only while the command curriculum is still narrow** (it
#: starts at 40 % of the ranges). With the full ranges (vx +/-1 m/s, vy
#: +/-0.6 m/s, yaw rate +/-1 rad/s, drawn independently) the prior survives 0.08-0.20 on
#: every rung, rung 0 included: walk cannot go faster than ~0.8 m/s, and trot
#: alone survives 0.18. Rung 0 at the narrow ranges is also not 100 %: the
#: falls are mostly walk at 0.5-0.7 m/s once the command curriculum has widened
#: within the rung.
_EASY = ("flat", "rough")
_MID = _EASY + ("steps",)
_SLOPED = _MID + ("slope",)
_STAIRS = _SLOPED + ("stairs",)
_WT = ("walk", "trot")
_ALL_GAITS = ("walk", "trot", "pace", "gallop")

#:
#: **Command width is on the ladder too (T7, 2026-12).** Rungs 0-8 hold the
#: commands at 40 % of their ranges, the width every number above was measured
#: at; rungs 9-12 then open them, one step per rung, to the full ranges, so the
#: top rung is the full task. Before, :class:`CommandCurriculum` widened them on
#: its own, by 0.1 for *any single episode* with tracking RMSE < 0.15, and never
#: narrowed them. Six 5 M pilots (results/pilots_t8) showed that rule measures
#: luck, not tracking: the median episode RMSE was the same in every run
#: (0.21-0.25 in the first 1 M steps), but 14 vs 55 lucky tail episodes left
#: runs that differed only in learning rate at 0.42 or 0.90, and after ~2 M
#: steps no episode qualified any more (RMSE rises to ~0.4 with the rung, at
#: any width: 0.39 at 0.42), so the width froze where early luck left it. On
#: the ladder the width is gated by survival, like everything else.
_CMD = 0.4

DEFAULT_STAGES: tuple[DifficultyStage, ...] = (
    DifficultyStage("basic",  _WT,               _EASY,         0.2, 0.0, command_factor=_CMD),
    DifficultyStage("shaped", _WT,               _MID,          0.6, 0.0, command_factor=_CMD),
    DifficultyStage("robust", _WT,               _MID,          0.6, 0.5, command_factor=_CMD),
    DifficultyStage("sloped", _WT,               _SLOPED,       0.6, 0.5, command_factor=_CMD),
    DifficultyStage("stairs", _WT,               _STAIRS,       0.6, 0.5, command_factor=_CMD),
    DifficultyStage("stones", _WT,               TERRAIN_KINDS, 0.6, 0.5, command_factor=_CMD),
    DifficultyStage("pace",   _WT + ("pace",),   TERRAIN_KINDS, 0.6, 0.5, command_factor=_CMD),
    DifficultyStage("gallop", _ALL_GAITS,        TERRAIN_KINDS, 0.6, 0.5, command_factor=_CMD),
    DifficultyStage("wide",   _ALL_GAITS,        TERRAIN_KINDS, 1.0, 1.0, command_factor=_CMD),
    DifficultyStage("cmd55",  _ALL_GAITS,        TERRAIN_KINDS, 1.0, 1.0, command_factor=0.55),
    DifficultyStage("cmd70",  _ALL_GAITS,        TERRAIN_KINDS, 1.0, 1.0, command_factor=0.70),
    DifficultyStage("cmd85",  _ALL_GAITS,        TERRAIN_KINDS, 1.0, 1.0, command_factor=0.85),
    DifficultyStage("full",   _ALL_GAITS,        TERRAIN_KINDS, 1.0, 1.0, command_factor=1.0),
)

#: The v1 ladder that runs/stage_a_seed0 trained on, kept to reproduce it
#: (``DifficultyCurriculum(stages=V1_STAGES)``).
V1_STAGES: tuple[DifficultyStage, ...] = (
    DifficultyStage("basic",       _WT,        _EASY,         0.2, 0.0),
    DifficultyStage("shaped",      _WT,        _MID,          0.6, 0.0),
    DifficultyStage("robust",      _WT,        _MID,          0.6, 0.5),
    DifficultyStage("sloped",      _WT,        _SLOPED,       0.6, 0.5),
    DifficultyStage("all_gaits",   _ALL_GAITS, _SLOPED,       0.6, 0.5),
    DifficultyStage("hard_ground", _ALL_GAITS, TERRAIN_KINDS, 0.6, 0.5),
    DifficultyStage("full",        _ALL_GAITS, TERRAIN_KINDS, 1.0, 1.0),
)


class DifficultyCurriculum:
    """Promotes through :data:`DEFAULT_STAGES` as the policy stops falling.

    The terrain curriculum answers "how rough a floor can this policy handle".
    This one answers the other three questions that made the task unsolvable
    from step zero: **which gaits**, **how wide a subgoal**, and **how much
    domain randomisation**.

    Global rather than per-environment, unlike terrain. Terrain difficulty is a
    property of one worker's patch of ground; which gaits exist in the training
    distribution is a property of the run, and letting workers disagree about it
    would make the sampled distribution depend on how many workers happened to
    be at each rung.

    Promotion is on **survival rate over recent episodes**, not on distance:
    these axes are about whether the policy can cope at all, and an episode that
    ends on its back has not coped however far it travelled first.
    """

    def __init__(
        self,
        stages: tuple[DifficultyStage, ...] = DEFAULT_STAGES,
        *,
        window: int = 50,
        min_episodes: int = 30,
        enabled: bool = True,
        start_stage: int = 0,
    ) -> None:
        if not stages:
            raise ValueError("need at least one difficulty stage")
        self.stages = stages
        self.window = window
        self.min_episodes = min_episodes
        self.enabled = enabled
        self.index = int(np.clip(start_stage, 0, len(stages) - 1))
        self._recent: deque = deque(maxlen=window)
        self.n_promotions = 0
        self.n_demotions = 0

    # ---------------------------------------------------------------- query --
    @property
    def stage(self) -> DifficultyStage:
        """The rung currently in force. Full difficulty when disabled."""
        return self.stages[-1] if not self.enabled else self.stages[self.index]

    @property
    def rung(self) -> int:
        """The rung in force, for logging: the top one when disabled.

        ``index`` stays 0 when the ladder is off, but the env then runs at full
        difficulty (:attr:`stage`), and a curve reading 0 would say the opposite.
        """
        return self.index if self.enabled else len(self.stages) - 1

    @property
    def progress(self) -> float:
        """Position on the ladder in ``[0, 1]``, for logging."""
        if not self.enabled:
            return 1.0
        return self.index / max(len(self.stages) - 1, 1)

    @property
    def survival_rate(self) -> float:
        return float(np.mean(self._recent)) if self._recent else float("nan")

    # ------------------------------------------------------------- lifecycle --
    def end_episode(self, fell: bool) -> int:
        """Record one episode and promote or demote. Returns the rung change."""
        if not self.enabled:
            return 0
        self._recent.append(0.0 if fell else 1.0)
        if len(self._recent) < self.min_episodes:
            return 0

        rate = self.survival_rate
        before = self.index
        if rate >= self.stage.promote_at and self.index < len(self.stages) - 1:
            self.index += 1
            self.n_promotions += 1
            # Clear the window: the rung just changed, so the episodes that
            # earned the promotion say nothing about the new one. Keeping them
            # would promote again immediately and skip a rung.
            self._recent.clear()
        elif rate < self.stage.promote_at * 0.4 and self.index > 0:
            self.index -= 1
            self.n_demotions += 1
            self._recent.clear()
        return self.index - before

    # ------------------------------------------------------------- appliers --
    def apply_terrain_kinds(self, full: tuple[str, ...]) -> tuple[str, ...]:
        """Restrict terrain *types* to those this rung allows.

        Intersected with the config's own list rather than replacing it, so a
        single-terrain study stays single-terrain and the ladder only ever
        removes, never adds something the config did not ask for.
        """
        allowed = tuple(k for k in full if k in self.stage.terrains)
        return allowed or full[:1]

    def apply_subgoal(self, full: "SubgoalRanges") -> "SubgoalRanges":
        """Narrow a subgoal range toward its nominal centre by the stage width."""
        import dataclasses

        w = float(np.clip(self.stage.subgoal_width, 0.0, 1.0))

        def shrink(span: tuple[float, float], centre: float) -> tuple[float, float]:
            lo, hi = span
            return (centre + (lo - centre) * w, centre + (hi - centre) * w)

        return dataclasses.replace(
            full,
            gaits=tuple(g for g in full.gaits if g in self.stage.gaits) or full.gaits[:1],
            frequency_span=shrink(full.frequency_span, 0.5),
            swing_height_span=shrink(full.swing_height_span, 0.5),
            stride_scale=shrink(full.stride_scale, 1.0),
            body_height_delta=shrink(full.body_height_delta, 0.0),
            stance_width_offset=shrink(full.stance_width_offset, 0.0),
        )

    def apply_randomization(self, full: "RandomizationRanges") -> "RandomizationRanges":
        """Interpolate every randomisation range from nominal toward full."""
        import dataclasses

        from quadruped.envs.randomization import RandomizationRanges

        s = float(np.clip(self.stage.randomization, 0.0, 1.0))
        if s <= 0.0:
            return RandomizationRanges.off()
        if s >= 1.0:
            return full

        off = RandomizationRanges.off()

        def blend(name):
            a, b = getattr(off, name), getattr(full, name)
            if isinstance(b, tuple):
                return tuple(x + (y - x) * s for x, y in zip(a, b))
            return a + (b - a) * s

        fields = {f.name: blend(f.name) for f in dataclasses.fields(full)}
        # Latency is a step count, so it has to stay an integer pair.
        fields["latency_steps"] = tuple(int(round(v)) for v in fields["latency_steps"])
        # push_interval_s blends from infinity when off; take the full value once
        # randomisation is on at all rather than an infinite intermediate.
        fields["push_interval_s"] = full.push_interval_s
        fields["push_velocity"] = full.push_velocity * s
        return RandomizationRanges(**fields)

    # ---------------------------------------------------------- checkpoint --
    def state_dict(self) -> dict:
        return {"index": self.index, "recent": list(self._recent),
                "n_promotions": self.n_promotions, "n_demotions": self.n_demotions}

    def load_state_dict(self, state: dict) -> None:
        self.index = int(state["index"])
        self._recent = deque(state.get("recent", []), maxlen=self.window)
        self.n_promotions = int(state.get("n_promotions", 0))
        self.n_demotions = int(state.get("n_demotions", 0))

    def __repr__(self) -> str:
        return (f"DifficultyCurriculum(stage={self.index}/{len(self.stages) - 1} "
                f"{self.stage.name!r}, survival={self.survival_rate:.2f})")
