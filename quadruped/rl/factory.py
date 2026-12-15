"""Building vectorised environments, and the two ways it goes wrong.

**Subprocesses must be spawned, not forked.** PyBullet keeps process-global
state, so a forked worker inherits a half-initialised physics client and either
hangs or segfaults — usually after several minutes of apparently fine training.
``spawn`` re-imports the module in each child, which is why :func:`make_env`
lives at module level and takes only picklable arguments.

**Each worker must run single-threaded.** NumPy and PyTorch both spawn thread
pools sized to the machine, so sixteen workers on a sixteen-core box create
~256 threads fighting for eight physical cores. Measured, setting
``OMP_NUM_THREADS=1`` recovered about 18% of throughput. The environment
variables have to be set *before* NumPy is imported in the child, which spawn
handles correctly and fork does not.
"""

from __future__ import annotations

import os
from typing import Callable

from quadruped.envs.base_env import EnvConfig
from quadruped.envs.worker_env import SubgoalRanges, WorkerEnv

#: Thread-pool variables that must be pinned in every worker process.
_THREAD_VARS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
)


def pin_threads(n: int = 1) -> None:
    """Pin every BLAS/OpenMP pool to ``n`` threads. Call before importing NumPy.

    Also opts the process out of Windows power throttling (see
    :func:`no_power_throttling`): every caller is a CPU-bound training or
    evaluation process.
    """
    for var in _THREAD_VARS:
        os.environ.setdefault(var, str(n))
    no_power_throttling()


def no_power_throttling() -> bool:
    """Ask Windows to run this process at full speed (no EcoQoS). No-op elsewhere.

    Windows 11 on a hybrid CPU treats a process without a foreground window as
    background work and schedules it on the efficiency cores. Measured on the
    TMU server (i9-14900K, 2026-12-01): three training runs started minimised
    ran entirely on logical processors 16-31 (the E-cores, 48-78 % busy) while
    0-15 (the P-cores) sat at 0-6 %, ~950 steps/s per run. Opting out is a
    per-process call that needs no administrator rights. Returns True if the
    call was made and succeeded.
    """
    import sys

    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class _State(ctypes.Structure):          # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    process_power_throttling = 4             # PROCESS_INFORMATION_CLASS value
    execution_speed = 0x1                    # PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    # ControlMask says which policy we set, StateMask 0 says "off": always HighQoS.
    state = _State(1, execution_speed, 0)
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # Declare the types: without them ctypes passes the pseudo-handle -1 as
        # a 32-bit int, which is not the 64-bit HANDLE the call expects.
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int,
                                              ctypes.c_void_p, wintypes.DWORD)
        k32.SetProcessInformation.restype = wintypes.BOOL
        ok = k32.SetProcessInformation(k32.GetCurrentProcess(), process_power_throttling,
                                       ctypes.byref(state), ctypes.sizeof(state))
    except (AttributeError, OSError):
        return False
    return bool(ok)


def make_env(
    env_cfg: EnvConfig,
    subgoal_ranges: SubgoalRanges,
    seed: int,
    rank: int = 0,
    render_mode: str | None = None,
    stage: str = "A",
    manager: dict | None = None,
) -> Callable[[], WorkerEnv]:
    """A picklable factory for one worker.

    Each worker gets ``seed + rank`` so the fleet explores different terrain and
    commands, while the whole run stays reproducible from the single seed.

    ``stage="B"`` builds a :class:`~quadruped.envs.manager_env.ManagerEnv`
    instead; ``manager`` holds its keyword arguments (``worker_run`` is
    required, plus optionally ``worker_tag``, ``decimation``,
    ``gait_switch_penalty``). ``stage="C"`` trains the worker again under a
    frozen manager: a
    :class:`~quadruped.envs.managed_worker_env.ManagedWorkerEnv`, with
    ``manager`` holding ``manager_run`` (required), ``manager_tag``,
    ``decimation``.
    """
    stage = str(stage).upper()
    if stage not in ("A", "B", "C"):
        raise ValueError(f"stage must be A, B or C, got {stage!r}")
    if stage == "B" and not (manager or {}).get("worker_run"):
        raise ValueError("stage B needs manager={'worker_run': <Stage A run dir>}")
    if stage == "C" and not (manager or {}).get("manager_run"):
        raise ValueError("stage C needs manager={'manager_run': <Stage B run dir>}")

    def _init():
        pin_threads(1)
        if stage == "B":
            from quadruped.envs.manager_env import ManagerEnv
            env = ManagerEnv(env_cfg, subgoal_ranges=subgoal_ranges,
                             render_mode=render_mode, **manager)
        elif stage == "C":
            from quadruped.envs.managed_worker_env import ManagedWorkerEnv
            env = ManagedWorkerEnv(env_cfg, subgoal_ranges=subgoal_ranges,
                                   render_mode=render_mode, **manager)
        else:
            env = WorkerEnv(env_cfg, subgoal_ranges=subgoal_ranges,
                            render_mode=render_mode)
        env.reset(seed=seed + rank)
        return env
    return _init


def build_vec_env(cfg, n_envs: int | None = None, training: bool = True):
    """Vectorised, normalised environments for ``cfg``.

    Returns a ``VecNormalize`` wrapper. Observation and reward normalisation
    matter more here than they look: reward terms span five orders of magnitude
    (``joint_accel`` at 2.5e-7 against ``termination`` at 50), and PPO's value
    loss is scale-sensitive. The running statistics are part of the policy —
    :func:`~quadruped.rl.checkpoint.save_run` stores them with the weights,
    because a checkpoint restored without them produces nonsense.
    """
    from stable_baselines3.common.vec_env import (
        DummyVecEnv,
        SubprocVecEnv,
        VecMonitor,
        VecNormalize,
    )

    n = n_envs if n_envs is not None else cfg.runtime.resolve_n_envs()
    factories = [
        make_env(cfg.env, cfg.subgoal, seed=cfg.seed, rank=i, stage=cfg.stage,
                 manager=cfg.manager_kwargs())
        for i in range(n)
    ]

    # One env in-process: subprocess overhead dominates, and a traceback from a
    # crashed worker is far easier to read when there is no pipe in the way.
    if n == 1:
        vec = DummyVecEnv(factories)
    else:
        vec = SubprocVecEnv(factories, start_method="spawn")

    vec = VecMonitor(vec)
    return VecNormalize(
        vec,
        training=training,
        norm_obs=cfg.runtime.normalize_obs,
        norm_reward=cfg.runtime.normalize_reward and training,
        clip_obs=10.0,
        gamma=cfg.ppo.gamma,
    )


def build_eval_env(cfg, n_envs: int = 1):
    """A deterministic env for measuring: no randomisation, no curricula.

    A number measured under domain randomisation is a number about the
    randomisation. Results tables need the other kind.
    """
    import dataclasses

    from quadruped.envs.randomization import RandomizationRanges

    eval_cfg = dataclasses.replace(
        cfg.env,
        randomize=False,
        randomization=RandomizationRanges.off(),
        obs_noise=False,
        command_resample_seconds=None,
        command_zero_probability=0.0,
        terrain_curriculum=False,
        command_curriculum=False,
        reward_curriculum=False,
    )
    eval_run = dataclasses.replace(cfg, env=eval_cfg)
    return build_vec_env(eval_run, n_envs=n_envs, training=False)
