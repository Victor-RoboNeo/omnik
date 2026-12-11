"""One editable JSON configuration for training, reward thresholds and FlashSAC."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from omnik.omni_ik.env.fk_rewards import FKRewardConfig

from .flashsac import FlashSACConfig


DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("flashsac.json")
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class TrainConfig:
  num_envs: int = 1024
  total_steps: int = 5_000_000
  warmup_steps: int = 20_480
  batch_size: int = 2048
  replay_capacity: int = 262_144
  updates_per_batch: int = 2
  log_every_steps: int = 10_240
  checkpoint_every_steps: int = 1_000_000
  seed: int = 0
  fps: float = 30.0
  input_basis: str = "robot"
  future_steps: int = 4
  edge_substeps: int = 3
  compile_fk: bool = False
  random_warmup: bool = False
  collision_backend: str = "auto"
  max_episodes: int | None = None
  robot_config: str | None = None
  replay_type: str = "standard"
  dher_candidate_count: int = 32
  dher_hindsight_probability: float = 0.8
  reward: FKRewardConfig = field(default_factory=FKRewardConfig)
  flashsac: FlashSACConfig = field(default_factory=FlashSACConfig)

  def validate(self):
    positive = ("num_envs", "total_steps", "batch_size", "replay_capacity",
                "updates_per_batch", "log_every_steps", "checkpoint_every_steps",
                "future_steps", "edge_substeps")
    for name in (*positive, "seed", "warmup_steps"):
      value = getattr(self, name)
      if isinstance(value, bool) or not isinstance(value, int) or value < (1 if name in positive else 0):
        raise ValueError(f"Invalid integer setting {name}: {value}")
    if self.replay_capacity < max(self.batch_size, self.num_envs):
      raise ValueError("replay_capacity must fit at least one batch and one environment step")
    if isinstance(self.fps, bool) or not isinstance(self.fps, (int, float)) or not math.isfinite(self.fps) or self.fps <= 0:
      raise ValueError("fps must be finite and positive")
    if self.input_basis not in {"robot", "pico"}:
      raise ValueError("input_basis must be robot or pico")
    if self.collision_backend not in {"auto", "native", "gpu"}:
      raise ValueError("collision_backend must be auto, native or gpu")
    for name in ("compile_fk", "random_warmup"):
      if not isinstance(getattr(self, name), bool):
        raise ValueError(f"{name} must be boolean")
    if self.max_episodes is not None and (isinstance(self.max_episodes, bool)
        or not isinstance(self.max_episodes, int) or self.max_episodes < 1):
      raise ValueError("max_episodes must be a positive integer or null")
    if self.robot_config is not None and (not isinstance(self.robot_config, str)
        or not self.robot_config.strip()):
      raise ValueError("robot_config must be a nonempty string or null")
    if self.replay_type not in {"standard", "dher"}:
      raise ValueError("replay_type must be standard or dher")
    if (isinstance(self.dher_candidate_count, bool)
        or not isinstance(self.dher_candidate_count, int) or self.dher_candidate_count < 2):
      raise ValueError("dher_candidate_count must be an integer >= 2")
    if (isinstance(self.dher_hindsight_probability, bool)
        or not isinstance(self.dher_hindsight_probability, (int, float))
        or not math.isfinite(self.dher_hindsight_probability)
        or not 0 <= self.dher_hindsight_probability <= 1):
      raise ValueError("dher_hindsight_probability must be in [0,1]")
    if hasattr(self.reward, "validate"):
      self.reward.validate()
    if hasattr(self.flashsac, "validate"):
      self.flashsac.validate()
    return self

  def to_dict(self):
    return asdict(self)


def _construct(cls, value, label):
  if not isinstance(value, dict):
    raise ValueError(f"{label} must be a JSON object")
  unknown = set(value) - {item.name for item in fields(cls)}
  if unknown:
    raise ValueError(f"Unknown {label} fields: {sorted(unknown)}")
  return cls(**value)


def resolve_robot_config_path(value, *, config_path=None):
  """CLI paths use cwd; JSON src/... uses repo root, other paths its directory."""
  if value is None:
    return None
  if not isinstance(value, str) or not value.strip():
    raise ValueError("robot_config must be a nonempty string or null")
  candidate = Path(value).expanduser()
  if not candidate.is_absolute() and config_path is not None:
    base = REPOSITORY_ROOT if candidate.parts[0] == "src" else Path(config_path).parent
    candidate = base / candidate
  return str(candidate.resolve())


def load_config(path=None, overrides=None):
  """Read the editable package JSON by default and return resolved robot paths."""
  config_path = (DEFAULT_CONFIG_PATH if path is None else Path(path)).expanduser().resolve()
  raw = json.loads(config_path.read_text())
  if not isinstance(raw, dict):
    raise ValueError("Training configuration must be a JSON object")
  raw = dict(raw)
  raw["reward"] = _construct(FKRewardConfig, raw.get("reward", {}), "reward")
  raw["flashsac"] = _construct(FlashSACConfig, raw.get("flashsac", {}), "flashsac")
  config = _construct(TrainConfig, raw, "training")
  overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
  config = replace(config, **overrides).validate()
  robot_path = resolve_robot_config_path(config.robot_config,
    config_path=None if "robot_config" in overrides else config_path)
  return replace(config, robot_config=robot_path)
