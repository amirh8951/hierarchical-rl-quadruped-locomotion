"""The Gymnasium environment: one A1, one terrain, one episode.

Control stack, top to bottom, with the rate each layer runs at:

.. code-block:: text

    manager        10 Hz   subgoal: gait, frequency, swing height, stride, body height
        |                  (Stage A: a scripted randomiser stands in for it)
    worker         50 Hz   residual dq  ->  q_target = q_ref + lambda * dq
        |
    trajectory     50 Hz   q_ref from the gait clock + Raibert placement
    generator
        |
    PD            500 Hz   tau = kp (q_target - q) - kd qd
        |
    PyBullet      500 Hz

**PD runs at simulation rate, not control rate.** Only ``q_target`` is held
across a control step. This is not a detail: sampling the damping term at 50 Hz
made the robot roll 112° with all twelve actuators saturated, against 1.5° of
pitch and a 10.4 N·m peak when the loop was moved inside. See README section 2.

``terminated`` versus ``truncated``
------------------------------------
Kept strictly separate because PPO bootstraps differently across them. A fall is
``terminated`` — the value of that state genuinely is the end. Hitting the time
limit is ``truncated`` — the episode would have continued, so the value function
must bootstrap from the final observation. Collapsing the two into one ``done``
flag (the old Gym API this project deliberately does not use) teaches the critic
that surviving to 20 s is worth as much as falling, and it is a silent,
slow-acting bug.

Out of bounds is its own termination reason, not a fall. The terrain is 12 m
across for cost reasons, so a fast straight-line episode can reach the edge; that
is a limit of the arena, and folding it into the fall rate would corrupt the one
number the whole thesis is judged on.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces

from quadruped.control.pd_controller import PDController
from quadruped.envs.commands import CommandRanges, CommandSampler
from quadruped.envs.curriculum import (
    CommandCurriculum,
    DifficultyCurriculum,
    RewardCurriculum,
    TerrainCurriculum,
)
from quadruped.envs.heightmap import BASE_PATTERN, FOOT_PATTERN, HeightScanner
from quadruped.envs.observations import WORKER_FULL, ObservationBuilder, ObsContext
from quadruped.envs.randomization import DomainRandomizer, RandomizationRanges
from quadruped.envs.rewards import DEFAULT_WEIGHTS, RewardComposer, RewardContext
from quadruped.envs.terrain import TERRAIN_KINDS, TerrainBody, make_terrain
from quadruped.gait.foot_placement import default_foot_positions
from quadruped.gait.gait_blender import GaitBlender
from quadruped.gait.gait_library import GAIT_NAMES, get_gait
from quadruped.gait.trajectory_generator import Subgoal, TrajectoryGenerator
from quadruped.robot.a1 import A1Robot
from quadruped.robot.a1_config import N_JOINTS, N_LEGS, RobotConfig
from quadruped.robot.kinematics import LegKinematics
from quadruped.utils.metrics import EpisodeAccumulator, mechanical_power

#: Terminate below this trunk height above local terrain [m].
MIN_BASE_HEIGHT = 0.15
#: Terminate beyond this roll or pitch [rad].
MAX_TILT = 1.0
#: Trunk collision box (length, width) from assets/a1/a1.urdf, centred on the
#: base origin [m]. The terrain-aware spawn keeps the ground under it clear.
TRUNK_FOOTPRINT = (0.267, 0.194)
#: Minimum spawn height of the base origin above the highest ground under the
#: trunk: half the box height (0.057 m) plus a margin [m].
TRUNK_SPAWN_CLEARANCE = 0.08


@dataclass
class EnvConfig:
    """Everything the environment reads. One object, so a run is one YAML file."""

    # -- episode --
    episode_seconds: float = 20.0
    control_freq: int | None = None          # None -> the robot config's value

    # -- observation and reward --
    observations: tuple[str, ...] = WORKER_FULL
    reward_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_WEIGHTS))
    obs_noise: bool = True
    clip_negative_reward: bool = True

    # -- terrain --
    terrain_kinds: tuple[str, ...] = TERRAIN_KINDS
    terrain_size: float = 12.0
    terrain_levels: int = 6
    terrain_curriculum: bool = True
    terrain_refresh_episodes: int = 10       # regenerate even if the level held

    # -- perception --
    use_foot_scan: bool = True
    use_base_scan: bool = True

    # -- commands --
    command_ranges: CommandRanges = field(default_factory=CommandRanges)
    command_resample_seconds: float | None = 4.0
    command_zero_probability: float = 0.1
    command_curriculum: bool = True
    #: Let the difficulty rung set the command width (``DifficultyStage.
    #: command_factor``: 40 % on rungs 0-8, then 55/70/85/100 %) instead of
    #: ``CommandCurriculum``'s tracking rule, which widened on any one episode
    #: under 0.15 m/s RMSE and so ended at 0.42 or 0.90 in pilots that differed
    #: only in learning rate (T7, results/pilots_t8). False reproduces v1.
    command_from_ladder: bool = True

    # -- randomisation --
    randomize: bool = True
    randomization: RandomizationRanges = field(default_factory=RandomizationRanges)

    # -- reward ramp --
    reward_curriculum: bool = True
    #: Whole-run environment steps, given to each worker by the TrainingClock
    #: callback (before T7 each worker counted its own: 14 workers -> 42 M).
    reward_ramp_steps: int = 3_000_000

    #: Ramp task difficulty — which gaits, subgoal width, randomisation strength
    #: — as the policy stops falling. Without it the policy starts on all four
    #: gaits, full-width subgoals and full randomisation at once, which the
    #: analytic prior survives for 1.79 s. See DifficultyCurriculum.
    difficulty_curriculum: bool = True
    #: v1 rule: any non-foot contact (a calf brushing a stair edge) ends the
    #: episode. Off since T3: only ``termination_links`` (the trunk) end it and
    #: leg contact is left to the ``collision`` penalty. Trunk-only gave 7-25x
    #: longer baseline episodes on stairs/steps
    #: (experiments/nov2026/termination_trunk_only.csv). True reproduces v1,
    #: e.g. to re-evaluate runs/stage_a_seed0 exactly as it was trained.
    terminate_on_leg_contact: bool = False

    # -- misc --
    swing_profile: str = "cubic"
    #: Level the swing arc with gravity instead of with the trunk. **Off by
    #: default, because measurement did not support it.** The idea is sound --
    #: a foot lifted 9 cm should clear 9 cm of ground, not 9 cm measured off a
    #: tilted body -- but for this controller it costs more than it earns.
    #: Open-loop, 8 s at a 0.5 m/s command, velocity-tracking RMSE:
    #:
    #:     terrain   gait    off      on
    #:     flat      trot    0.176    0.664   (and fell at 6.0 s)
    #:     rough     trot    0.183    0.787
    #:     steps     trot    0.193    0.390
    #:     flat      walk    0.262    0.218
    #:     rough     walk    0.259    0.212
    #:
    #: It helps walk slightly and hurts trot badly, and trot is the workhorse.
    #: Kept as a flag rather than deleted because it is a real ablation: the
    #: learned residual may well make the correction pay off, and that is a
    #: question worth answering with a config diff rather than a rewrite.
    gravity_aligned_swing: bool = False
    #: Feed the Raibert term the base-frame velocity. v1 passed the world-frame
    #: ``base_lin_vel`` into a base-frame formula, which is right only while the
    #: robot faces +x; training randomises the heading over the full circle, so
    #: the feedback was biased in most episodes (T4, cause 3). False reproduces v1.
    raibert_base_frame: bool = True
    #: Start each stance sweep from the touchdown point instead of jumping to the
    #: nominal ``+half_stroke`` (``TrajectoryGenerator.continuous_stance``; T4,
    #: cause 2). False reproduces v1.
    continuous_stance: bool = True
    #: Spawn with each foot on the ground under it (legs of different lengths,
    #: trunk level, ``contact_depth`` above the ground under the base). v1
    #: dropped a robot with equal legs from above the *highest* ground in the
    #: footprint, so on >= 14 deg slopes it was still in the air when the
    #: episode began (T4, cause 4). False reproduces v1.
    terrain_aware_spawn: bool = True
    #: Route gait changes through a ``GaitBlender`` (T8): a switch waits for the
    #: gait clock to wrap, then the phase offsets and duty factor cross over in
    #: ``gait_blend_cycles`` cycles. Until the wrap the generator keeps running
    #: the previous subgoal, so its frequency and swing height never mismatch
    #: the gait still in force. False swaps instantly (v1): walk -> trot moved
    #: two legs a quarter cycle in one step, a foot mid-stance told it is
    #: mid-swing. Measured (T8, 500 Hz control): the largest per-step jump in
    #: q_ref at a switch is 0.23-0.42 rad instant, 0.023-0.033 blended, against
    #: 0.012-0.024 in steady walking; prior survival over the ladder 0.741
    #: blended vs 0.730 instant (experiments/2026-12_t8).
    blend_gaits: bool = True
    gait_blend_cycles: float = 1.0
    #: Use the analytic trajectory generator as the reference pose. ``False``
    #: replaces ``q_ref`` with the fixed nominal stance, so the policy has to
    #: produce the entire gait itself. That is the **end-to-end** arm of E1, and
    #: it exists to measure what the analytic prior is worth: the same task, the
    #: same reward, the same everything, minus the prior.
    use_trajectory_generator: bool = True
    #: Residual authority in radians, overriding the robot config's 0.25. Small
    #: on purpose when the generator is on — with an unbounded residual the
    #: policy can ignore ``q_ref`` entirely and the architecture stops being
    #: residual-over-a-prior. The end-to-end arm needs full joint range instead.
    action_scale: float | None = None
    out_of_bounds_margin: float = 1.0
    #: Physics substeps spent letting the robot settle onto the terrain before
    #: the first observation. 50 substeps is 100 ms; measured, that is the
    #: difference between the policy's first input being a robot standing at
    #: 0.2877 m and a robot still falling through 0.2457 m. It also makes the
    #: episode reproducible: mid-fall, an identically-seeded rerun diverged by
    #: 0.105 in observation units because the transient amplified rounding,
    #: against 1.2e-07 (float32 epsilon) once settled.
    settle_substeps: int = 50
    #: Put the per-term reward breakdown in every step's ``info``. Off by
    #: default: at 2000 steps/s across 8 workers that is a 20-key dict per step
    #: for data only ever plotted per episode (``reward_sums`` carries that),
    #: and it makes ``info`` carry raw floats that differ in their last digits
    #: between otherwise-identical rollouts. Turn it on to debug a reward.
    log_reward_terms: bool = False

    @classmethod
    def evaluation(cls, **over) -> EnvConfig:
        """A deterministic config for measuring, not training.

        Randomisation and observation noise off, commands fixed for the episode,
        curricula frozen. A number measured under randomisation is a number about
        the randomisation, and the results tables need the other kind.
        """
        base = dict(
            randomize=False, randomization=RandomizationRanges.off(),
            obs_noise=False, command_resample_seconds=None,
            command_zero_probability=0.0, terrain_curriculum=False,
            command_curriculum=False, reward_curriculum=False,
            # Evaluation is always on the FULL task. Measuring a policy on a
            # narrowed rung would report a number about the curriculum.
            difficulty_curriculum=False,
        )
        base.update(over)
        return cls(**base)


class QuadrupedEnv(gym.Env):
    """Base environment. Subclasses supply the action space and the subgoal.

    Args:
        cfg: environment settings.
        robot_config: parsed ``configs/robot/a1.yaml``.
        render_mode: ``None`` headless, ``"human"`` a GUI window,
            ``"rgb_array"`` frames from :meth:`render` for video recording.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        cfg: EnvConfig | None = None,
        robot_config: RobotConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else EnvConfig()
        self.rcfg = robot_config if robot_config is not None else RobotConfig.load()
        self.render_mode = render_mode

        ctrl = self.rcfg.control
        self.control_freq = self.cfg.control_freq or ctrl.control_freq
        self.control_dt = 1.0 / self.control_freq
        self.sim_dt = ctrl.sim_dt
        self.substeps = int(round(self.sim_dt**-1 / self.control_freq))
        self.max_steps = int(self.cfg.episode_seconds * self.control_freq)

        self._connect()
        self.robot = A1Robot(self.rcfg, self.client)
        self.kin = LegKinematics(self.rcfg)
        self.tg = TrajectoryGenerator(self.rcfg, self.kin,
                                      swing_profile=self.cfg.swing_profile,
                                      continuous_stance=self.cfg.continuous_stance)
        self.pd = PDController(ctrl.kp, ctrl.kd, self.rcfg.torque_limit)
        self.gait_blender = GaitBlender("trot", blend_cycles=self.cfg.gait_blend_cycles)

        # Placeholder terrain so the body exists before the first reset; the
        # first rebuild replaces it in place.
        self.terrain = make_terrain("flat", size=self.cfg.terrain_size)
        # `visual=True` whenever anyone is going to look at this: an in-place
        # heightfield replace updates collision but not the render mesh, so a
        # recorded video would show the robot walking on the *placeholder* flat
        # terrain while its physics is on stairs. Costs a body recreation per
        # rebuild, which only render modes pay.
        self.terrain_body = TerrainBody(self.client, self.terrain,
                                        visual=render_mode is not None)

        self.foot_scanner = HeightScanner(FOOT_PATTERN, terrain=self.terrain,
                                          client=self.client,
                                          terrain_body_id=self.terrain_body.body_id)
        self.base_scanner = HeightScanner(BASE_PATTERN, terrain=self.terrain,
                                          client=self.client,
                                          terrain_body_id=self.terrain_body.body_id)

        self.commands = CommandSampler(
            self.cfg.command_ranges,
            resample_seconds=self.cfg.command_resample_seconds,
            zero_probability=self.cfg.command_zero_probability,
        )
        self.randomizer = DomainRandomizer(
            self.robot, self.cfg.randomization, enabled=self.cfg.randomize)
        self.terrain_curriculum = TerrainCurriculum(
            self.cfg.terrain_levels, self.cfg.terrain_kinds,
            enabled=self.cfg.terrain_curriculum)
        self.command_curriculum = CommandCurriculum(
            self.cfg.command_ranges, enabled=self.cfg.command_curriculum)
        self.difficulty = DifficultyCurriculum(
            enabled=self.cfg.difficulty_curriculum)
        self.reward_curriculum = RewardCurriculum(
            ramp_steps=self.cfg.reward_ramp_steps,
            enabled=self.cfg.reward_curriculum)

        self.obs_builder = ObservationBuilder(self.cfg.observations,
                                             noise=self.cfg.obs_noise)
        self.rewards = RewardComposer(
            self.cfg.reward_weights,
            clip_negative=self.cfg.clip_negative_reward)
        self.metrics = EpisodeAccumulator(
            mass_kg=self.rcfg.mass["total"], dt=self.control_dt,
            n_gaits=len(GAIT_NAMES))

        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(self.obs_builder.dim,), dtype=np.float32)
        self.action_space = self._make_action_space()

        # -- episode state --
        self.step_count = 0
        self.episode_count = 0
        self.total_steps = 0
        self._subgoal = Subgoal(gait=get_gait("trot"),
                                body_height=self.rcfg.posture.foot_origin_depth)
        self._action = np.zeros(N_JOINTS)
        self._prev_action = np.zeros(N_JOINTS)
        self._action_history = np.zeros((4, N_JOINTS))
        self._target_error_history = np.zeros((4, N_JOINTS))
        self._prev_state = None
        self._feet_air_time = np.zeros(N_LEGS)
        self._feet_touchdown = np.zeros(N_LEGS, dtype=bool)
        self._air_time_at_touchdown = np.zeros(N_LEGS)
        self._start_xy = np.zeros(2)
        self._commanded_speed_sum = 0.0
        self._termination_reason = ""
        self._q_target = self.rcfg.q_nominal.copy()
        self._episodes_on_terrain = 0
        self.terrain_rebuilds = 0

    # ---------------------------------------------------------------- setup --
    def _connect(self) -> None:
        mode = p.GUI if self.render_mode == "human" else p.DIRECT
        self.client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(),
                                  physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(self.sim_dt, physicsClientId=self.client)
        # Solve contacts in a sorted pair order rather than the order Bullet
        # happened to find them in. Without it a seeded episode depended on the
        # episodes before it: the first step after a reset differed by ~2.5e-9
        # in reward (one float32 ulp in the observation), so gymnasium's
        # check_env failed 3 of 6 histories; with it, 0 of 6, and a seeded
        # episode is bit-identical whatever ran before. Measured cost ~3 %
        # (478 vs 494 steps/s, one env, rough/steps).
        p.setPhysicsEngineParameter(deterministicOverlappingPairs=1,
                                    physicsClientId=self.client)
        if self.render_mode == "human":
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0,
                                       physicsClientId=self.client)

    def _make_action_space(self) -> spaces.Space:
        """Subclasses override. The base env is the worker's residual space."""
        return spaces.Box(-1.0, 1.0, shape=(N_JOINTS,), dtype=np.float32)

    # ---------------------------------------------------------------- reset --
    def reset(self, *, seed: int | None = None,
              options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._seed_components()

        # Gate terrain *type* by difficulty rung too, not just roughness. Two
        # of the six are unsurvivable for the analytic prior at any level, and
        # leaving them in from episode one pins the ladder at rung 0 forever.
        self.terrain_curriculum.kinds = self.difficulty.apply_terrain_kinds(
            tuple(self.cfg.terrain_kinds))
        kind, difficulty = self.terrain_curriculum.start_episode()

        # A pinned level, for measuring. `start_episode` *re-draws* the level
        # when the curriculum is disabled (the E2 control condition wants a
        # uniform difficulty), so setting `terrain_curriculum.level` before
        # reset is silently discarded -- which meant every evaluation ran at a
        # random difficulty and the baseline and policy were never compared on
        # the same ground. Override after, not before.
        pinned = (options or {}).get("terrain_level")
        if pinned is not None:
            self.terrain_curriculum.level = int(
                np.clip(pinned, 0, self.terrain_curriculum.n_levels - 1))
            difficulty = self.terrain_curriculum.difficulty
        self._maybe_rebuild_terrain(kind, difficulty, options)

        if self.cfg.command_from_ladder:
            self.command_curriculum.follow_ladder(self.difficulty.stage.command_factor)
        self.commands.set_ranges(self.command_curriculum.ranges)
        cmd = self.commands.reset((options or {}).get("command"))

        # Difficulty rung decides how much randomisation this episode gets.
        # Disabled outright at rung 0 rather than given "off" ranges, so the
        # robot's own URDF dynamics are left untouched.
        stage = self.difficulty.stage
        self.randomizer.ranges = self.difficulty.apply_randomization(
            self.cfg.randomization)
        self.randomizer.enabled = self.cfg.randomize and stage.randomization > 0.0
        self.randomizer.reset()
        self._reset_robot()
        self._reset_episode_state(cmd)

        return self._observe().astype(np.float32), self._info()

    def set_training_step(self, steps: int) -> None:
        """Tell this worker how many steps the whole run has taken.

        Called through ``VecEnv.env_method`` by ``TrainingClock`` at every
        rollout, so the reward ramp follows the run, not this one worker, and a
        resumed run picks up where it was.
        """
        self.reward_curriculum.set_steps(steps)

    def _seed_components(self) -> None:
        """Give every stochastic component a stream derived from the env seed.

        Independent streams rather than one shared generator: with a shared one,
        changing how many random numbers the terrain draws would silently change
        every command sampled afterwards, and two runs that differ only in
        terrain settings would no longer be comparable.
        """
        seeds = self.np_random.integers(0, 2**31 - 1, size=5)
        self._terrain_rng = np.random.default_rng(int(seeds[0]))
        self.commands.rng = np.random.default_rng(int(seeds[1]))
        self.randomizer.rng = np.random.default_rng(int(seeds[2]))
        self.terrain_curriculum.rng = np.random.default_rng(int(seeds[3]))
        self.obs_builder.rng = np.random.default_rng(int(seeds[4]))

    def _maybe_rebuild_terrain(self, kind: str, difficulty: float,
                               options: dict | None) -> None:
        """Regenerate the heightfield, but only when it is worth ~27 ms.

        A rebuild costs about as much as 8 control steps, so doing it every
        episode is a real tax. It is worth paying when the difficulty or the type
        changed, and periodically regardless so the policy does not memorise one
        instance of the terrain it is currently on.
        """
        forced = bool((options or {}).get("rebuild_terrain"))
        changed = (kind != self.terrain.kind
                   or abs(difficulty - self.terrain.difficulty) > 1e-9)
        stale = self._episodes_on_terrain >= self.cfg.terrain_refresh_episodes

        if not (forced or changed or stale):
            self._episodes_on_terrain += 1
            return

        self.terrain = make_terrain(
            kind, difficulty, rng=self._terrain_rng, size=self.cfg.terrain_size)
        self.terrain_body.rebuild(self.terrain)
        # A visual rebuild recreates the body, so its id can change.
        self.foot_scanner.set_terrain(self.terrain, self.terrain_body.body_id)
        self.base_scanner.set_terrain(self.terrain, self.terrain_body.body_id)
        self._episodes_on_terrain = 0
        self.terrain_rebuilds += 1

    def _reset_robot(self) -> None:
        # Start at a random point in the gait cycle, in the pose the generator
        # would command there, so the first control step is not a step change
        # the PD has to chase. The randomiser's joint noise is applied on top of
        # that pose rather than on top of the nominal stance.
        phase = float(self.np_random.random())
        depth = self.rcfg.posture.foot_origin_depth
        if self.cfg.terrain_aware_spawn:
            pos, quat, q = self._terrain_aware_spawn(phase, depth)
        else:
            # v1: clear the *highest* ground under the robot's footprint, not
            # the height at the origin. The spawn patch is a fitted tangent
            # plane, so on stairs it is a ~26 deg ramp: a robot placed level at
            # the centre height has its downhill end buried and terminates on
            # trunk contact at the very first step.
            reach = float(np.abs(self.rcfg.hip_origins[:, :2]).max()) + 0.15
            g = np.linspace(-reach, reach, 7)
            gx, gy = np.meshgrid(g, g, indexing="ij")
            spawn_z = float(np.max(self.terrain.height_at(gx, gy)))
            stand = self.rcfg.contact_depth + spawn_z
            self._tg_out = self.tg.reset("trot", phase=phase, body_height=depth)
            pos, quat, q = self.randomizer.initial_pose(stand, self._tg_out.q_ref)

        self.robot.reset(base_pos=pos, base_quat=quat, q=self.rcfg.clip_joints(q))
        self._q_target = self.robot.get_state().q.copy()
        # Let the robot settle onto the terrain before the first observation.
        # See EnvConfig.settle_substeps: too short and the policy's first input
        # is a robot in free fall, which is both wrong and non-reproducible.
        for _ in range(self.cfg.settle_substeps):
            self._pd_substep()

    def _terrain_aware_spawn(self, phase: float, depth: float) \
            -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(base_pos, base_quat, q)`` with every foot on the ground under it.

        The trunk is level and ``contact_depth`` above the ground under the base,
        and each leg is lengthened or shortened by the height of the ground under
        its foot, the same per-leg ``terrain_offsets`` the generator applies at
        every step. So the first command after the settle is the pose the robot
        is already in. Raised only if the ground under the trunk box would come
        closer than ``TRUNK_SPAWN_CLEARANCE`` (a stair edge under the belly).

        The randomiser is consulted first, with the flat pose, because where the
        feet are depends on the heading it draws; its joint noise is then moved
        onto the terrain pose. It draws the same random numbers in the same
        order as the v1 spawn, so both spawn rules see the same episode.
        """
        flat = self.tg.reset("trot", phase=phase, body_height=depth)
        pos, quat, q_noisy = self.randomizer.initial_pose(0.0, flat.q_ref)

        R = np.asarray(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        neutral = default_foot_positions(self.rcfg.hip_origins, self.rcfg.abduction_signs,
                                         self.rcfg.kinematics.l1, depth)
        feet = neutral @ R.T
        h_feet = np.asarray(self.terrain.height_at(feet[:, 0], feet[:, 1]), dtype=np.float64)
        h_body = float(self.terrain.height_at(0.0, 0.0))

        half_l, half_w = 0.5 * TRUNK_FOOTPRINT[0], 0.5 * TRUNK_FOOTPRINT[1]
        tx, ty = np.meshgrid(np.linspace(-half_l, half_l, 7),
                             np.linspace(-half_w, half_w, 5), indexing="ij")
        trunk = np.stack((tx.ravel(), ty.ravel(), np.zeros(tx.size)), axis=-1) @ R.T
        trunk_floor = float(np.max(self.terrain.height_at(trunk[:, 0], trunk[:, 1])))

        base_z = max(h_body + self.rcfg.contact_depth, trunk_floor + TRUNK_SPAWN_CLEARANCE)
        offsets = h_feet - (base_z - self.rcfg.contact_depth)
        self._tg_out = self.tg.reset("trot", phase=phase, body_height=depth,
                                     terrain_offsets=offsets)
        q = q_noisy - flat.q_ref + self._tg_out.q_ref
        return pos + np.array([0.0, 0.0, base_z]), quat, q

    def _reset_episode_state(self, cmd: np.ndarray) -> None:
        self.step_count = 0
        self.episode_count += 1
        self._action[:] = 0.0
        self._prev_action[:] = 0.0
        self._action_history[:] = 0.0
        self._target_error_history[:] = 0.0
        self._prev_state = None
        self._feet_air_time[:] = 0.0
        self._feet_touchdown[:] = False
        self._air_time_at_touchdown[:] = 0.0
        self._termination_reason = ""
        self._commanded_speed_sum = 0.0
        self._start_xy = self.robot.get_state().base_pos[:2].copy()
        self.rewards.reset()
        self.metrics.reset()
        self._subgoal = self._sample_subgoal()
        # The generator was reset in trot (see _reset_robot), so the blender
        # starts there too; the first step requests the subgoal's own gait.
        self.gait_blender.reset("trot")
        self._held_subgoal = Subgoal(gait=get_gait("trot"),
                                     body_height=self.rcfg.posture.foot_origin_depth)
        self._executed_subgoal = self._blend_from = self._held_subgoal

    def _sample_subgoal(self) -> Subgoal:
        """Subclasses override. The base env holds a fixed trot."""
        return Subgoal(gait=get_gait("trot"),
                       body_height=self.rcfg.posture.foot_origin_depth)

    # ----------------------------------------------------------------- step --
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action = np.clip(np.asarray(action, dtype=np.float64).ravel(),
                         -1.0, 1.0)
        self._prev_action = self._action.copy()
        self._action = action

        cmd = self.commands.step(self.control_dt)
        self._commanded_speed_sum += self.commands.commanded_distance

        state = self.robot.get_state()
        self._executed_subgoal = self._tg_subgoal()
        tg_out = self.tg.step(
            self.control_dt, self._executed_subgoal, cmd,
            v_actual=(state.base_lin_vel_local if self.cfg.raibert_base_frame
                      else state.base_lin_vel),
            rot_base_to_world=(state.rot_base_to_world
                               if self.cfg.gravity_aligned_swing else None),
            terrain_offsets=self._terrain_offsets(state),
        )
        self._tg_out = tg_out

        delayed = self.randomizer.delay(action)
        scale = (self.cfg.action_scale if self.cfg.action_scale is not None
                 else self.rcfg.control.action_scale)
        reference = (tg_out.q_ref if self.cfg.use_trajectory_generator
                     else self.rcfg.q_nominal)
        q_target = reference + scale * delayed
        self._q_target = self.rcfg.clip_joints(q_target)

        power = self._simulate_one_control_step()
        self.randomizer.maybe_push(self.control_dt)

        new_state = self.robot.get_state()
        self._update_histories(new_state)
        self._air_time_at_touchdown = self._feet_air_time.copy()
        self._update_air_time(tg_out, new_state)

        terminated, truncated = self._check_done(new_state)
        reward = self._reward(new_state, cmd, power, terminated)
        self._record(new_state, cmd, power)

        self.step_count += 1
        self.total_steps += 1
        self.reward_curriculum.step()
        self._prev_state = new_state

        done = terminated or truncated
        if done:
            self._finish_episode()

        return (self._observe().astype(np.float32), float(reward),
                bool(terminated), bool(truncated), self._info(episode_end=done))

    def _tg_subgoal(self) -> Subgoal:
        """The subgoal the trajectory generator runs this step.

        ``self._subgoal`` is what was asked for (the manager's output, or the
        scripted sampler's); observations keep showing that. With
        ``blend_gaits`` a gait change goes through the blender: while it waits
        for the clock to wrap, the previous subgoal stays in force whole; from
        the wrap on, the gait *and* the continuous parameters move from the
        last executed subgoal to the new one together. Blending the gait alone
        is not enough: the stance stroke is ``0.5 * duty / frequency * v``, so
        a frequency that steps from walk's 1.5 Hz to trot's 2.75 Hz moves a
        planted foot's target by centimetres in one step.
        """
        wanted = self._subgoal
        if not self.cfg.blend_gaits:
            return wanted
        self.gait_blender.request(wanted.gait)
        was_pending = self.gait_blender.pending is not None
        gait = self.gait_blender.update(self.tg.schedule.phase, self.control_dt,
                                        self._held_subgoal.resolved_frequency())
        if self.gait_blender.pending is not None:
            return self._held_subgoal            # latched: nothing changes yet
        if was_pending:                          # the crossover starts now
            self._blend_from = self._executed_subgoal
        self._held_subgoal = wanted
        t = self.gait_blender.progress
        if t >= 1.0:
            return wanted
        a, b = self._blend_from, wanted

        def mix(x: float, y: float) -> float:
            return float(x + t * (y - x))

        return Subgoal(
            gait=gait,
            frequency=mix(a.resolved_frequency(), b.resolved_frequency()),
            swing_height=mix(a.resolved_swing_height(), b.resolved_swing_height()),
            stride_scale=(mix(a.stride_scale[0], b.stride_scale[0]),
                          mix(a.stride_scale[1], b.stride_scale[1])),
            body_height=mix(a.body_height, b.body_height),
            stance_width_offset=mix(a.stance_width_offset, b.stance_width_offset),
        )

    def _simulate_one_control_step(self) -> float:
        """Run the PD inner loop and return the mean power over the step [W]."""
        total = 0.0
        for _ in range(self.substeps):
            total += self._pd_substep()
        return total / self.substeps

    def _pd_substep(self) -> float:
        kp, kd = self.randomizer.gains(self.rcfg.control.kp, self.rcfg.control.kd)
        self.pd.kp, self.pd.kd = kp, kd
        q, qd = self.robot.read_joints()
        tau = self.randomizer.scale_torque(self.pd.compute(self._q_target, q, qd))
        self.robot.apply_torque(tau)
        self.randomizer.apply_payload_force()
        p.stepSimulation(physicsClientId=self.client)
        return mechanical_power(tau, qd)

    # ------------------------------------------------------------- terrain --
    def _terrain_offsets(self, state) -> np.ndarray:
        """(4,) ground height under each foot, relative to the ground under the body.

        Sampled at each foot's *current* xy rather than at its predicted
        touchdown point, which would be circular — the touchdown offset is
        exactly what this feeds into. At 50 Hz the estimate refreshes faster than
        the foot travels, so it converges onto the right cell well before
        touchdown.
        """
        h_body = float(self.terrain.height_at(state.base_pos[0], state.base_pos[1]))
        h_feet = self.terrain.height_at(state.foot_pos[:, 0], state.foot_pos[:, 1])
        return np.asarray(h_feet, dtype=np.float64) - h_body

    # ---------------------------------------------------------------- done --
    def _check_done(self, state) -> tuple[bool, bool]:
        ground = float(self.terrain.height_at(state.base_pos[0], state.base_pos[1]))
        height = float(state.base_pos[2]) - ground
        rpy = state.base_rpy

        if height < MIN_BASE_HEIGHT:
            self._termination_reason = "low"
        elif abs(rpy[0]) > MAX_TILT or abs(rpy[1]) > MAX_TILT:
            self._termination_reason = "tilt"
        elif (self.robot.has_undesired_contact() if self.cfg.terminate_on_leg_contact
              else self.robot.has_termination_contact()):
            self._termination_reason = "contact"
        elif not self.terrain.contains(state.base_pos[0], state.base_pos[1],
                                       margin=self.cfg.out_of_bounds_margin):
            # Its own reason, never folded into the fall rate: leaving a 12 m
            # arena is a property of the arena, not of the controller.
            self._termination_reason = "out_of_bounds"

        terminated = self._termination_reason in ("low", "tilt", "contact")
        truncated = (self.step_count + 1 >= self.max_steps
                     or self._termination_reason == "out_of_bounds")
        return terminated, truncated

    # -------------------------------------------------------------- reward --
    def _reward(self, state, cmd: np.ndarray, power: float, terminated: bool) -> float:
        h_body = float(self.terrain.height_at(state.base_pos[0], state.base_pos[1]))
        ctx = RewardContext(
            state=state, prev_state=self._prev_state, command=cmd,
            # The subgoal the generator actually ran: during a gait transition
            # the swing-height and air-time targets must match what was
            # commanded, not the gait still waiting for the clock to wrap.
            tg=self._tg_out, subgoal=self._executed_subgoal, cfg=self.rcfg,
            action=self._action, prev_action=self._prev_action,
            dt=self.control_dt, step_power_w=power,
            terrain_height=h_body,
            foot_terrain_height=self.terrain.height_at(
                state.foot_pos[:, 0], state.foot_pos[:, 1]),
            undesired_contact=self.robot.has_undesired_contact(),
            terminated=terminated,
            feet_air_time=self._air_time_at_touchdown,
            feet_touchdown=self._feet_touchdown,
        )
        self.rewards.weights = self.reward_curriculum.apply(
            {k: abs(v) for k, v in self.cfg.reward_weights.items() if v != 0.0})
        total, self._reward_parts = self.rewards.compute(ctx)
        return total

    # ------------------------------------------------------------ bookkeeping --
    def _update_histories(self, state) -> None:
        self._action_history = np.roll(self._action_history, -1, axis=0)
        self._action_history[-1] = self._action
        self._target_error_history = np.roll(self._target_error_history, -1, axis=0)
        self._target_error_history[-1] = self._q_target - state.q

    def _update_air_time(self, tg_out, state) -> None:
        """Accumulate airborne time and flag the step a foot lands.

        The reset must happen *after* the reward has read the value, and the
        touchdown flag must mark the transition, not the whole stance. Resetting
        first meant the air-time reward saw 0 for every foot on the ground and
        charged a shortfall on every stance step — a penalty that grew with
        episode length, so the policy was paid to end episodes early. Measured
        at -3.56 per 10 s episode on a robot doing nothing wrong.
        """
        contact = np.asarray(state.foot_contact, dtype=bool)
        self._feet_touchdown = contact & (self._feet_air_time > 0.0)
        self._feet_air_time = np.where(
            contact, 0.0, self._feet_air_time + self.control_dt)

    def _record(self, state, cmd: np.ndarray, power: float) -> None:
        self.metrics.update(
            tau=state.tau, qd=state.qd,
            base_pos=state.base_pos, base_rpy=state.base_rpy,
            base_lin_vel_local=state.base_lin_vel_local,
            base_ang_vel_local=state.base_ang_vel_local,
            command=cmd, foot_pos=state.foot_pos, foot_contact=state.foot_contact,
            gait_index=GAIT_NAMES.index(self._subgoal.gait.name),
            power_w=power,
        )
        self.metrics.terrain_level = self.terrain_curriculum.level

    def _finish_episode(self) -> None:
        fell = self._termination_reason in ("low", "tilt", "contact")
        self.metrics.fell = fell
        travelled = float(np.linalg.norm(
            self.robot.get_state().base_pos[:2] - self._start_xy))

        # Commanded distance over a FULL-length episode, not over the time the
        # robot happened to survive. Dividing by elapsed time makes a fast fall
        # score well -- see TerrainCurriculum.end_episode for the measurement.
        mean_cmd_speed = (self._commanded_speed_sum / max(self.step_count, 1))
        commanded = mean_cmd_speed * self.max_steps * self.control_dt
        self.terrain_curriculum.end_episode(travelled, commanded, fell=fell)
        self.difficulty.end_episode(fell)
        summary = self.metrics.summary()
        self.command_curriculum.update(summary.get("vel_tracking_rmse", float("nan")))
        self._episode_summary = summary

    # --------------------------------------------------------- observation --
    def _observe(self) -> np.ndarray:
        state = self.robot.get_state()
        yaw = float(state.base_rpy[2])
        foot_scan = base_scan = None
        if self.cfg.use_foot_scan:
            foot_scan = self.foot_scanner.scan(
                state.foot_pos[:, :2], yaw, state.foot_pos[:, 2])
        if self.cfg.use_base_scan:
            base_scan = self.base_scanner.scan(
                state.base_pos[None, :2], yaw, state.base_pos[2])

        ctx = ObsContext(
            state=state, command=self.commands.command, tg=self._tg_out,
            subgoal=self._subgoal, cfg=self.rcfg, last_action=self._action,
            action_history=self._action_history,
            target_error_history=self._target_error_history,
            foot_scan=foot_scan, base_scan=base_scan,
            foot_pos_base=self.kin.leg_to_base(self.kin.forward(state.q)),
        )
        self._obs_ctx = ctx
        obs = self.obs_builder.build(ctx)
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)

    def obs_context(self) -> ObsContext:
        """The context the last observation was built from.

        For a second observer of the same robot state (Stage B's manager), so
        its observation is built from exactly what the worker saw, scans
        included, without casting them twice.
        """
        if getattr(self, "_obs_ctx", None) is None:
            self._observe()
        return self._obs_ctx

    def _info(self, episode_end: bool = False) -> dict[str, Any]:
        """Per-step diagnostics, plus an episode summary on the final step.

        Per-step ``info`` contains only quantities determined by the seed and
        the actions taken, so two identically-seeded rollouts produce identical
        info — which is what makes a divergence debuggable, and what
        ``gymnasium.utils.env_checker`` insists on.

        Cumulative *training* progress (the curriculum scales, the level
        histogram) is therefore reported at episode end only. It is a property
        of the run, not of the step, and putting it in every step made the env's
        info depend on how many steps had ever been taken.
        """
        info: dict[str, Any] = {
            "terrain_kind": self.terrain.kind,
            "terrain_level": self.terrain_curriculum.level,
            "terrain_difficulty": self.terrain.difficulty,
            "gait": self._subgoal.gait.name,
            "command": self.commands.command,
            "termination_reason": self._termination_reason,
        }
        if self.cfg.log_reward_terms and getattr(self, "_reward_parts", None):
            info["reward_terms"] = dict(self._reward_parts)
        if episode_end:
            info["episode_metrics"] = getattr(self, "_episode_summary", {})
            info["reward_sums"] = self.rewards.episode_sums()
            info["command_factor"] = self.command_curriculum.factor
            info["reward_scale"] = self.reward_curriculum.scale
            info["terrain_histogram"] = self.terrain_curriculum.histogram()
            info["terrain_rebuilds"] = self.terrain_rebuilds
            info["difficulty_stage"] = self.difficulty.rung
            info["difficulty_name"] = self.difficulty.stage.name
            info["difficulty_survival"] = self.difficulty.survival_rate
        return info

    # --------------------------------------------------------------- render --
    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        state = self.robot.get_state()
        target = state.base_pos.tolist()
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=target, distance=1.8,
            yaw=50, pitch=-20, roll=0, upAxisIndex=2,
            physicsClientId=self.client)
        proj = p.computeProjectionMatrixFOV(
            fov=60, aspect=1280 / 720, nearVal=0.1, farVal=100.0,
            physicsClientId=self.client)
        _, _, rgb, _, _ = p.getCameraImage(
            1280, 720, view, proj, renderer=p.ER_BULLET_HARDWARE_OPENGL,
            physicsClientId=self.client)
        return np.asarray(rgb, dtype=np.uint8).reshape(720, 1280, 4)[:, :, :3]

    def close(self) -> None:
        if getattr(self, "client", None) is not None and self.client >= 0:
            try:
                p.disconnect(physicsClientId=self.client)
            except p.error:
                pass
            self.client = -1

    def __del__(self) -> None:
        self.close()
