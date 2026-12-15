"""The environments, registered with Gymnasium for ``gymnasium.make``.

Entry points are strings, so importing this package does not import PyBullet,
torch or Stable-Baselines3; the training code builds the classes directly
(``quadruped.rl.factory.make_env``).

- ``A1Worker-v0``: Stage A, residual joint control under scripted subgoals
  (:class:`~quadruped.envs.worker_env.WorkerEnv`).
- ``A1Manager-v0``: Stage B, subgoal choice over a frozen worker
  (:class:`~quadruped.envs.manager_env.ManagerEnv`; needs ``worker_run=``).
- ``A1ManagedWorker-v0``: Stage C, the worker under a frozen manager's subgoals
  (:class:`~quadruped.envs.managed_worker_env.ManagedWorkerEnv`; needs
  ``manager_run=``).
"""

from gymnasium.envs.registration import register, registry

for _id, _entry in (("A1Worker-v0", "quadruped.envs.worker_env:WorkerEnv"),
                    ("A1Manager-v0", "quadruped.envs.manager_env:ManagerEnv"),
                    ("A1ManagedWorker-v0",
                     "quadruped.envs.managed_worker_env:ManagedWorkerEnv")):
    if _id not in registry:
        register(id=_id, entry_point=_entry)
