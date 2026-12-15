"""One YAML file describes one training run, completely.

A run is reproducible only if everything that shaped it is written down in one
place — the environment, the reward weights, the PPO hyperparameters, the seed.
Scattering those across code, defaults and command-line flags is how you end up
with a results table you cannot regenerate six months later.

So: ``python scripts/train.py --config configs/train/stage_a.yaml --seed 0`` is
the entire interface. Anything not in the YAML comes from a documented default
in this file, and the resolved config is written next to the checkpoints.

Layered configs
---------------
``extends:`` pulls in another YAML and overlays this one on top, recursively for
nested mappings. The experiment matrix is then a base file plus a one-key diff
per condition, which is what keeps E1/E2/E3 honest — two conditions that are
supposed to differ in one thing provably differ in one thing.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from quadruped.envs.base_env import EnvConfig
from quadruped.envs.commands import CommandRanges
from quadruped.envs.observations import (
    MANAGER_DEFAULT,
    OBS_TERMS,
    WORKER_BLIND,
    WORKER_FULL,
)
from quadruped.envs.randomization import RandomizationRanges
from quadruped.envs.rewards import DEFAULT_WEIGHTS, REWARD_TERMS
from quadruped.envs.worker_env import SubgoalRanges

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Named observation presets, so a config can say `WORKER_FULL` instead of
#: listing thirteen term names and risking a typo that silently changes width.
OBS_PRESETS = {
    "WORKER_BLIND": WORKER_BLIND,
    "WORKER_FULL": WORKER_FULL,
    "MANAGER_DEFAULT": MANAGER_DEFAULT,
}


@dataclass
class PPOConfig:
    """PPO hyperparameters.

    Defaults follow ``legged_gym`` (Rudin et al.) rather than SB3's, because
    those were tuned on exactly this problem — a quadruped tracking velocity
    commands over rough terrain — and SB3's defaults are tuned for Atari and
    MuJoCo Gym tasks with very different reward scales and episode lengths.

    The one that matters most is ``net_arch``: [512, 256, 128] with ELU. A
    smaller network underfits the 205-dimensional observation; Tanh saturates
    and slows early learning.
    """

    n_steps: int = 64                    # per environment, per rollout
    batch_size: int = 256
    n_epochs: int = 5
    learning_rate: float = 3.0e-4
    lr_schedule: str = "constant"        # "constant" or "linear"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: float | None = None
    ent_coef: float = 0.0
    vf_coef: float = 1.0
    max_grad_norm: float = 1.0
    target_kl: float | None = 0.02       # early-stop an epoch that moves too far
    # AdaptiveLearningRate knobs (T6). The defaults reproduce v1, where the LR
    # only ever shrank: KL never fell below 0.5 x target, so it ratcheted down
    # to 1.76e-5 in runs/stage_a_seed0. Raise lr_min, or lr_grow_below towards
    # 1, to let it recover.
    lr_min: float = 1.0e-5
    lr_max: float = 1.0e-2
    lr_grow_below: float = 0.5           # grow when approx_kl < this x target_kl
    net_arch: tuple[int, ...] = (512, 256, 128)
    activation: str = "elu"
    log_std_init: float = -1.0           # start with ~0.37 rad of exploration


@dataclass
class RuntimeConfig:
    """Where the run happens and what it leaves behind."""

    n_envs: int | str = "auto"           # "auto" -> SLURM_CPUS_PER_TASK or cores-2
    save_every_steps: int = 500_000
    log_every_steps: int = 2_000
    keep_checkpoints: int = 2            # only `best` and `last`, per the disk rules
    out_dir: str = "runs"
    # Threads for the PPO update in the main process only; env workers always
    # run on 1 (scripts/train.py). 1 keeps the v1 behavior; 2-4 helps on big
    # machines.
    torch_threads: int = 1
    normalize_obs: bool = True
    normalize_reward: bool = True

    def resolve_n_envs(self) -> int:
        """Worker count from the environment, never hard-coded.

        ``SLURM_CPUS_PER_TASK`` on a cluster node, otherwise the machine's cores
        less two so the box stays usable. Capped at 32: past that the rollout
        buffer grows faster than PPO can use it.
        """
        if isinstance(self.n_envs, int):
            return max(self.n_envs, 1)
        slurm = os.environ.get("SLURM_CPUS_PER_TASK")
        if slurm and slurm.isdigit():
            return max(int(slurm), 1)
        return max(min((os.cpu_count() or 4) - 2, 32), 1)


@dataclass
class RunConfig:
    """Everything about one training run."""

    name: str = "run"
    seed: int = 0
    total_steps: int = 15_000_000
    stage: str = "A"                     # A worker, B manager, C fine-tune
    notes: str = ""

    # -- Stage B only: the frozen worker the manager drives --
    #: Run directory of the Stage A worker (relative paths are from the repo).
    worker_run: str | None = None
    worker_tag: str = "last"
    #: Worker steps per manager step: 5 x 20 ms = 10 Hz.
    decimation: int = 5
    #: Subtracted from the manager's reward on every gait change.
    gait_switch_penalty: float = 0.1

    # -- Stage C only: the frozen manager, and the worker to fine-tune --
    #: Run directory of the Stage B manager whose subgoals the worker trains on.
    manager_run: str | None = None
    manager_tag: str = "last"
    #: The run whose weights and normaliser the worker starts from (Stage A).
    init_run: str | None = None
    init_tag: str = "last"

    env: EnvConfig = field(default_factory=EnvConfig)
    subgoal: SubgoalRanges = field(default_factory=SubgoalRanges)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @property
    def run_dir(self) -> Path:
        d = Path(self.runtime.out_dir)
        if not d.is_absolute():
            d = REPO_ROOT / d
        return d / f"{self.name}_seed{self.seed}"

    def learner_steps(self, control_steps: int) -> int:
        """SB3 timesteps for ``control_steps`` of simulated control.

        ``total_steps`` and ``save_every_steps`` are always control (worker)
        steps, so a 10 M Stage B run simulates as much as a 10 M Stage A run.
        SB3 counts environment steps, and a Stage B env step is ``decimation``
        control steps.
        """
        if self.stage.upper() == "B":
            return max(int(control_steps) // int(self.decimation), 1)
        return int(control_steps)

    @staticmethod
    def resolve_run(run: str | None) -> str | None:
        """A run directory as an absolute path (relative ones are from the repo)."""
        if not run:
            return None
        p = Path(run)
        return str(p if p.is_absolute() else REPO_ROOT / p)

    def manager_kwargs(self) -> dict[str, Any] | None:
        """The stage's env arguments: ``ManagerEnv``'s for Stage B,
        ``ManagedWorkerEnv``'s for Stage C, ``None`` for Stage A."""
        stage = self.stage.upper()
        if stage == "B":
            return {"worker_run": self.resolve_run(self.worker_run),
                    "worker_tag": self.worker_tag, "decimation": self.decimation,
                    "gait_switch_penalty": self.gait_switch_penalty}
        if stage == "C":
            return {"manager_run": self.resolve_run(self.manager_run),
                    "manager_tag": self.manager_tag, "decimation": self.decimation}
        return None

    def validate(self) -> RunConfig:
        """Reject a stage setting that would only fail inside a worker process."""
        if self.stage.upper() not in ("A", "B", "C"):
            raise ValueError(f"stage must be A, B or C, got {self.stage!r}")
        if self.stage.upper() == "B" and not self.worker_run:
            raise ValueError("stage B needs worker_run: the Stage A run to freeze "
                             "(e.g. runs/stage_a_v2_seed0)")
        if self.stage.upper() == "C" and not self.manager_run:
            raise ValueError("stage C needs manager_run: the Stage B run to freeze "
                             "(e.g. runs/stage_b_task_seed0)")
        if self.stage.upper() == "C" and not self.init_run:
            raise ValueError("stage C needs init_run: the Stage A run whose worker "
                             "it fine-tunes (e.g. runs/stage_a_v2_seed0)")
        if int(self.decimation) < 1:
            raise ValueError(f"decimation must be >= 1, got {self.decimation}")
        if self.gait_switch_penalty < 0:
            raise ValueError("gait_switch_penalty is subtracted; give it >= 0, "
                             f"got {self.gait_switch_penalty}")
        return self

    def to_dict(self) -> dict[str, Any]:
        """Plain dict, for writing the resolved config beside the checkpoints."""
        return _to_plain(dataclasses.asdict(self))

    def save(self, path: Path | None = None) -> Path:
        path = path or (self.run_dir / "config.resolved.yaml")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
        return path


# ------------------------------------------------------------------ loading --
def _to_plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _deep_merge(base: dict, over: dict) -> dict:
    """Overlay ``over`` onto ``base``, recursing into nested mappings."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _coerce_numbers(node):
    """Turn numeric-looking strings into numbers, recursively.

    YAML 1.1 -- which PyYAML implements -- requires a **signed** exponent, so
    ``1.0e9`` parses as the string ``"1.0e9"`` while ``1.0e+9`` parses as a
    float. That is not a rule anyone writing a config should have to know, and
    the failure it causes is remote from its source: the string travels all the
    way into the environment and surfaces as

        TypeError: '>=' not supported between instances of 'float' and 'str'

    inside a worker subprocess, several minutes into training. Caught here
    instead, once, for every config.
    """
    if isinstance(node, dict):
        return {k: _coerce_numbers(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_coerce_numbers(v) for v in node]
    if isinstance(node, str):
        try:
            return float(node) if any(c in node for c in ".eE") else int(node)
        except ValueError:
            return node
    return node


class _StrictLoader(yaml.SafeLoader):
    """A YAML loader that refuses duplicate keys.

    PyYAML silently keeps the *last* value for a repeated key. In a config file
    long enough to have sections, that means an edit near the top can be
    overwritten by a forgotten line near the bottom and nothing says so — which
    is exactly what happened: ``clip_negative_reward`` was set twice, the
    intended ``false`` was silently discarded, and the run trained with the
    setting it was supposed to have changed.
    """


def _no_duplicates(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise KeyError(
                f"duplicate key {key!r} at line {key_node.start_mark.line + 1} "
                f"— PyYAML would silently keep only the last value"
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicates)


def _read_yaml(path: Path) -> dict:
    """Read one YAML, resolving ``extends:`` first so this file wins."""
    with open(path) as fh:
        raw = _coerce_numbers(yaml.load(fh, Loader=_StrictLoader) or {})
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    parent_path = Path(parent)
    if not parent_path.is_absolute():
        parent_path = (path.parent / parent_path).resolve()
    return _deep_merge(_read_yaml(parent_path), raw)


def _build(cls, data: dict, name: str):
    """Instantiate a dataclass from a dict, rejecting unknown keys loudly.

    Silently ignoring an unknown key is how a config typo becomes a run that
    trains perfectly well on the wrong settings — the most expensive kind of
    mistake in an experiment matrix, because nothing looks wrong until the
    results disagree with themselves.
    """
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = [k for k in data if k not in fields]
    if unknown:
        raise KeyError(
            f"unknown key(s) in `{name}`: {unknown}. "
            f"Valid keys: {sorted(fields)}"
        )
    kwargs = {}
    for k, v in data.items():
        f = fields[k]
        if isinstance(v, list) and "tuple" in str(f.type):
            v = tuple(v)
        kwargs[k] = v
    return cls(**kwargs)


def _env_from(data: dict) -> EnvConfig:
    data = dict(data)

    obs = data.get("observations")
    if isinstance(obs, str):
        if obs not in OBS_PRESETS:
            raise KeyError(f"unknown observation preset {obs!r}; "
                           f"expected one of {sorted(OBS_PRESETS)} or a list")
        data["observations"] = OBS_PRESETS[obs]
    elif isinstance(obs, list):
        bad = [t for t in obs if t not in OBS_TERMS]
        if bad:
            raise KeyError(f"unknown observation term(s) {bad}")
        data["observations"] = tuple(obs)

    if "reward_weights" in data:
        weights = data["reward_weights"]
        bad = [k for k in weights if k not in REWARD_TERMS]
        if bad:
            raise KeyError(f"unknown reward term(s) {bad}")
        # Merge onto the defaults rather than replacing them, so a config that
        # tunes one weight does not silently switch every other term off.
        merged = dict(DEFAULT_WEIGHTS)
        merged.update({k: float(v) for k, v in weights.items()})
        data["reward_weights"] = merged

    if "command_ranges" in data:
        data["command_ranges"] = _build(
            CommandRanges,
            {k: tuple(v) for k, v in data["command_ranges"].items()},
            "env.command_ranges")

    if "randomization" in data:
        r = data["randomization"]
        if r is False or r == "off":
            data["randomization"] = RandomizationRanges.off()
        else:
            conv = {k: (tuple(v) if isinstance(v, list) else v) for k, v in r.items()}
            data["randomization"] = _build(RandomizationRanges, conv,
                                           "env.randomization")

    for key in ("terrain_kinds", "observations"):
        if isinstance(data.get(key), list):
            data[key] = tuple(data[key])

    return _build(EnvConfig, data, "env")


def load_config(path: str | Path, seed: int | None = None,
                overrides: dict | None = None) -> RunConfig:
    """Load a run config, apply ``extends``, then command-line overrides."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    raw = _read_yaml(path)
    if overrides:
        raw = _deep_merge(raw, overrides)

    sections = {
        "env": _env_from(raw.pop("env", {})),
        "subgoal": _build(SubgoalRanges, _tuplify(raw.pop("subgoal", {})), "subgoal"),
        "ppo": _build(PPOConfig, _tuplify(raw.pop("ppo", {})), "ppo"),
        "runtime": _build(RuntimeConfig, raw.pop("runtime", {}), "runtime"),
    }
    cfg = _build(RunConfig, {**raw, **sections}, "top level")
    if seed is not None:
        cfg.seed = int(seed)
    return cfg.validate()


def _tuplify(d: dict) -> dict:
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
