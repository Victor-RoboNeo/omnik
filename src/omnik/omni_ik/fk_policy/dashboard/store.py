"""Bounded, incremental readers and stable experiment summaries."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import threading
import time


MAX_METADATA_BYTES = 2 * 1024 * 1024
MAX_LINE_BYTES = 256 * 1024
MAX_SERIES_ROWS = 20_000
MAX_POINTS = 1000
STALE_AFTER_SECONDS = 60.0
_SECRET_KEY = re.compile(r"password|passwd|secret|token|api[_-]?key|private[_-]?key|credential", re.I)


def _reject_constant(value):
  raise ValueError(f"Non-finite JSON number: {value}")


def _finite_float(value):
  result = float(value)
  if not math.isfinite(result):
    raise ValueError("Non-finite JSON number")
  return result


def _numeric(value):
  if not isinstance(value, (int, float)) or isinstance(value, bool):
    return False
  try:
    return math.isfinite(value)
  except OverflowError:
    return False


def _positive(*values):
  return next((value for value in values if _numeric(value) and value > 0), None)


def redact(value, depth=0):
  """Remove obvious credentials from recursively nested metadata."""
  if depth > 16:
    return "[maximum depth]"
  if isinstance(value, dict):
    return {str(key): ("[redacted]" if _SECRET_KEY.search(str(key)) else redact(item, depth + 1))
      for key, item in value.items()}
  if isinstance(value, list):
    return [redact(item, depth + 1) for item in value]
  if isinstance(value, str):
    return value[:16_384]
  return value


def downsample(rows, max_points=MAX_POINTS):
  """Retain endpoints and important extrema, then bucket peaks and coverage.

  Every returned row is a real sample. Sparse path bonuses and global pose-error
  extrema take priority over regular spacing, so isolated events remain visible.
  """
  max_points = max(1, min(MAX_POINTS, int(max_points)))
  rows = list(rows)
  if len(rows) <= max_points:
    return list(rows)
  if max_points == 1:
    return [rows[-1]]
  selected = {0, len(rows) - 1}
  tracked = (
    "mean_reward_complete_path_bonus", "mean_max_hand_position_error_m",
    "mean_max_hand_orientation_error_rad", "mean_max_hand_orientation_error_deg",
    "position_error_m", "orientation_error_rad", "mean_reward", "reward",
  )
  ranges = {}
  for metric in tracked:
    values = [(index, row[metric]) for index, row in enumerate(rows) if _numeric(row.get(metric))]
    if not values:
      continue
    low = min(values, key=lambda item: item[1])
    high = max(values, key=lambda item: item[1])
    ranges[metric] = high[1] - low[1]
    for index, _ in (high, low):
      if len(selected) < max_points:
        selected.add(index)
  remaining = max_points - len(selected)
  buckets = max(1, remaining // 2)
  candidates = {}
  for bucket in range(buckets):
    begin = 1 + bucket * (len(rows) - 2) // buckets
    end = 1 + (bucket + 1) * (len(rows) - 2) // buckets
    peaks = {}
    for metric, span in ranges.items():
      if span <= 0:
        continue
      values = [(index, rows[index][metric]) for index in range(begin, end)
        if _numeric(rows[index].get(metric))]
      if not values:
        continue
      baseline = (values[0][1] + values[-1][1]) / 2
      for index, value in (min(values, key=lambda item: item[1]), max(values, key=lambda item: item[1])):
        peaks[index] = max(peaks.get(index, 0), abs(value - baseline) / span)
    for index, score in sorted(peaks.items(), key=lambda item: (-item[1], item[0]))[:2]:
      if index not in selected:
        candidates[index] = score
  for index, _ in sorted(candidates.items(), key=lambda item: (-item[1], item[0])):
    if len(selected) >= max_points:
      break
    selected.add(index)
  for index in (point * (len(rows) - 1) // (max_points - 1) for point in range(max_points)):
    if len(selected) >= max_points:
      break
    selected.add(index)
  if len(selected) < max_points:
    for index in range(len(rows)):
      selected.add(index)
      if len(selected) >= max_points:
        break
  return [rows[index] for index in sorted(selected)]


class IncrementalJSONL:
  """Read completed lines once, keeping an unfinished tail for the next poll.

  Inode changes, shrinking files and rewritten boundary bytes reset the reader.
  File offsets count bytes, including an unfinished line. Large or malformed
  lines are counted and skipped without growing the retained memory.
  """

  def __init__(self, max_rows=MAX_SERIES_ROWS):
    self.rows = deque(maxlen=max_rows)
    self.offset = 0
    self.pending = b""
    self.identity = None
    self.prefix = b""
    self.anchor = b""
    self.mtime_ns = 0
    self.updated_unix_s = 0.0
    self.metrics_count = 0
    self.parse_errors = 0
    self.reset_count = 0
    self.numeric_keys = set()
    self._skipping_large_line = False

  def _reset(self):
    self.rows.clear()
    self.offset = 0
    self.pending = b""
    self.prefix = self.anchor = b""
    self.metrics_count = self.parse_errors = 0
    self.numeric_keys.clear()
    self._skipping_large_line = False
    self.reset_count += 1

  def _feed(self, data):
    if self._skipping_large_line:
      newline = data.find(b"\n")
      if newline < 0:
        return
      data = data[newline + 1:]
      self._skipping_large_line = False
    lines = (self.pending + data).split(b"\n")
    self.pending = lines.pop()
    for line in lines:
      if not line.strip():
        continue
      if len(line) > MAX_LINE_BYTES:
        self.parse_errors += 1
        continue
      try:
        row = json.loads(line, parse_constant=_reject_constant, parse_float=_finite_float)
        if not isinstance(row, dict):
          raise ValueError("Metric rows must be objects")
      except (ValueError, UnicodeError, RecursionError):
        self.parse_errors += 1
        continue
      self.rows.append(row)
      self.metrics_count += 1
      self.numeric_keys.update(key for key, value in row.items() if _numeric(value))
    if len(self.pending) > MAX_LINE_BYTES:
      self.pending = b""
      self._skipping_large_line = True
      self.parse_errors += 1

  def update(self, path):
    path = Path(path)
    if path.is_symlink():
      raise ValueError("Symbolic-link log files are not served")
    try:
      with path.open("rb") as stream:
        stat = stream.fileno()
        info = os.fstat(stat)
        identity = (info.st_dev, info.st_ino)
        reset = self.identity is not None and (identity != self.identity or info.st_size < self.offset)
        if not reset and self.offset and info.st_mtime_ns != self.mtime_ns:
          stream.seek(0)
          reset = stream.read(len(self.prefix)) != self.prefix
          if not reset and self.anchor:
            stream.seek(self.offset - len(self.anchor))
            reset = stream.read(len(self.anchor)) != self.anchor
        if reset:
          self._reset()
        self.identity = identity
        stream.seek(self.offset)
        while True:
          chunk = stream.read(1024 * 1024)
          if not chunk:
            break
          self._feed(chunk)
          self.offset += len(chunk)
        stream.seek(0)
        self.prefix = stream.read(min(64, self.offset))
        stream.seek(max(0, self.offset - 64))
        self.anchor = stream.read(min(64, self.offset))
        self.mtime_ns = info.st_mtime_ns
        self.updated_unix_s = info.st_mtime
    except FileNotFoundError:
      return


def _safe_file(run_path, name):
  path = run_path / name
  if path.is_symlink() or not path.is_file():
    return None
  if not path.resolve().is_relative_to(run_path):
    return None
  return path


def _small_json(run_path, name, errors):
  path = _safe_file(run_path, name)
  if path is None:
    return {}, 0.0
  try:
    with path.open("rb") as stream:
      content = stream.read(MAX_METADATA_BYTES + 1)
    if len(content) > MAX_METADATA_BYTES:
      raise ValueError("metadata exceeds 2 MiB")
    value = json.loads(content, parse_constant=_reject_constant, parse_float=_finite_float)
    if not isinstance(value, dict):
      raise ValueError("metadata must be an object")
    return value, path.stat().st_mtime
  except (OSError, ValueError, UnicodeError, RecursionError) as exc:
    errors.append(f"{name}: {exc}")
    return {}, 0.0


def normalize_config(resolved, job_state, fallback=None, latest=None):
  """Expose per-rank settings consistently for old and new run formats."""
  config = dict(resolved["config"] if isinstance(resolved.get("config"), dict) else fallback or {})
  latest = latest or {}
  distributed = dict(resolved.get("distributed") or config.get("distributed") or {})
  world = _positive(distributed.get("world_size"), latest.get("world_size"), config.get("world_size"),
    job_state.get("gpu_count"), config.get("num_gpus"))
  per_rank = _positive(distributed.get("num_envs_per_rank"), config.get("num_envs_per_rank"),
    config.get("num_envs"), job_state.get("num_envs_per_gpu"))
  global_envs = _positive(distributed.get("global_num_envs"), latest.get("global_num_envs"), job_state.get("global_num_envs"))
  if world is None and global_envs and per_rank:
    world = global_envs / per_rank
  if per_rank is None and global_envs and world:
    per_rank = global_envs / world
  if global_envs is None and per_rank and world:
    global_envs = per_rank * world
  for name, value in (("world_size", world), ("num_envs_per_rank", per_rank), ("global_num_envs", global_envs)):
    if value is not None:
      config[name] = value
      distributed[name] = value
  for name, alternatives in {
    "batch_size_per_rank": (distributed.get("batch_size_per_rank"), config.get("batch_size")),
    "replay_capacity_per_rank": (distributed.get("replay_capacity_per_rank"), config.get("replay_capacity"),
      job_state.get("replay_capacity_per_gpu")),
  }.items():
    value = _positive(*alternatives)
    if value is not None:
      config[name] = value
  config["distributed"] = distributed
  flashsac = dict(config.get("flashsac") or {})
  flashsac.setdefault("fixed_temperature", job_state.get("fixed_temperature"))
  flashsac.setdefault("initial_temperature", job_state.get("initial_temperature", .01))
  flashsac.setdefault("bc_alpha", 0.0)
  config["flashsac"] = flashsac
  config["temperature_mode"] = "adaptive" if flashsac["fixed_temperature"] is None else "fixed"
  config.setdefault("replay_type", resolved.get("replay_type", "standard"))
  for name in ("robot_config", "input", "action_dim", "observation_dim", "trajectories", "real_target_frames"):
    if name not in config and name in resolved:
      config[name] = resolved[name]
  return redact(config)


def normalize_metric(row, config):
  """Add exact linear aliases only; never estimate rewards from mean errors."""
  row = dict(row)
  for canonical, aliases in {
    "steps": ("global_steps", "global_step", "env_steps", "step"),
    "mean_reward": ("reward",),
    "mean_max_hand_position_error_m": ("position_error_m",),
    "mean_max_hand_orientation_error_rad": ("orientation_error_rad",),
    "actor_loss": ("policy_loss",), "critic_loss": ("value_loss",),
    "temperature": ("alpha",),
  }.items():
    if canonical not in row:
      for alias in aliases:
        if _numeric(row.get(alias)):
          row[canonical] = row[alias]
          break
  world = _positive(row.get("world_size"), config.get("world_size"))
  per_rank = _positive(row.get("num_envs_per_rank"), row.get("num_envs_per_gpu"), config.get("num_envs_per_rank"))
  global_envs = _positive(row.get("global_num_envs"), per_rank * world if per_rank and world else None,
    config.get("global_num_envs"))
  if _numeric(row.get("steps")) and global_envs:
    row["control_steps"] = row["steps"] / global_envs
  for kind in ("position", "orientation"):
    names = [f"mean_reward_{kind}_tier{tier}" for tier in (1, 2, 3)]
    if f"mean_reward_{kind}" not in row and all(_numeric(row.get(name)) for name in names):
      row[f"mean_reward_{kind}"] = sum(row[name] for name in names)
  angle = row.get("mean_max_hand_orientation_error_rad")
  if _numeric(angle):
    row["mean_max_hand_orientation_error_deg"] = math.degrees(angle)
  return redact(row)


@dataclass
class _Run:
  id: str
  path: Path
  metrics: IncrementalJSONL = field(default_factory=IncrementalJSONL)
  checkpoint_reader: IncrementalJSONL = field(default_factory=lambda: IncrementalJSONL(max_rows=64))
  config: dict = field(default_factory=dict)
  job_state: dict = field(default_factory=dict)
  checkpoints: list = field(default_factory=list)
  errors: list = field(default_factory=list)
  updated_unix_s: float = 0.0

  def refresh(self):
    self.errors = []
    resolved, resolved_time = _small_json(self.path, "resolved_config.json", self.errors)
    self.job_state, job_time = _small_json(self.path, "job_state.json", self.errors)
    fallback, config_time = {}, 0.0
    if not isinstance(resolved.get("config"), dict):
      for name in ("run_config.json", "run_config_72h.json", "config.json"):
        fallback, config_time = _small_json(self.path, name, self.errors)
        if fallback:
          break
    try:
      metrics_path = _safe_file(self.path, "metrics.jsonl")
      if metrics_path:
        self.metrics.update(metrics_path)
      history_path = _safe_file(self.path, "checkpoint_history.jsonl")
      if history_path:
        self.checkpoint_reader.update(history_path)
      self.checkpoints = [redact(row) for row in reversed(self.checkpoint_reader.rows)]
      if not self.checkpoints:
        checkpoint = _safe_file(self.path, "checkpoint.pt")
        if checkpoint:
          stat = checkpoint.stat()
          self.checkpoints = [{"path": str(checkpoint), "size_bytes": stat.st_size,
            "updated_unix_s": stat.st_mtime}]
    except (OSError, ValueError) as exc:
      self.errors.append(f"run files: {exc}")
    try:
      self.config = normalize_config(resolved, self.job_state, fallback,
        self.metrics.rows[-1] if self.metrics.rows else None)
    except (TypeError, ValueError):
      self.config = {}
      self.errors.append("configuration contains invalid field types")
    self.job_state = redact(self.job_state)
    self.updated_unix_s = max(resolved_time, job_time, config_time,
      self.metrics.updated_unix_s, self.checkpoint_reader.updated_unix_s)

  def overview(self):
    latest = normalize_metric(self.metrics.rows[-1], self.config) if self.metrics.rows else None
    available = set(self.metrics.numeric_keys)
    if latest:
      available.update(key for key, value in latest.items() if _numeric(value))
    heartbeat = _positive(self.job_state.get("heartbeat_unix_s"))
    freshness_time = heartbeat or self.metrics.updated_unix_s or self.updated_unix_s
    age = max(0.0, time.time() - freshness_time) if freshness_time else None
    stale = age is None or age > STALE_AFTER_SECONDS
    status = self.job_state.get("stage", self.job_state.get("status", "unknown"))
    if stale and status in ("training", "running", "recovering", "allocation_ready", "preflight"):
      status = "stale"
    return dict(id=self.id, name=self.id, path=str(self.path), job_state=self.job_state,
      latest=latest, config=self.config, checkpoints=self.checkpoints,
      metrics_count=self.metrics.metrics_count, retained_metrics_count=len(self.metrics.rows),
      available_metrics=sorted(available), updated_unix_s=self.updated_unix_s,
      status=status, stale=stale, heartbeat_age_s=age,
      stale_after_seconds=STALE_AFTER_SECONDS,
      parse_errors=self.metrics.parse_errors, log_reset_count=self.metrics.reset_count,
      checkpoint_parse_errors=self.checkpoint_reader.parse_errors, errors=list(self.errors))

  def detailed(self, max_points):
    return {**self.overview(), "series": [normalize_metric(row, self.config)
      for row in downsample(self.metrics.rows, max_points)]}


class ExperimentStore:
  """Discover immediate child runs and expose only registered experiment IDs."""

  def __init__(self, root, refresh_seconds=2.0):
    if not math.isfinite(refresh_seconds) or refresh_seconds <= 0:
      raise ValueError("refresh_seconds must be finite and positive")
    self.root = Path(root).expanduser().resolve()
    self.refresh_seconds = float(refresh_seconds)
    self._runs = {}
    self._lock = threading.RLock()
    self._last_refresh = -math.inf

  def refresh(self, force=False):
    with self._lock:
      now = time.monotonic()
      if not force and now - self._last_refresh < self.refresh_seconds:
        return
      discovered = {}
      if self.root.is_dir():
        for path in self.root.iterdir():
          if path.is_symlink() or not path.is_dir():
            continue
          if not any(_safe_file(path, name) for name in ("metrics.jsonl", "resolved_config.json", "job_state.json")):
            continue
          discovered[path.name] = self._runs.get(path.name) or _Run(path.name, path.resolve())
      self._runs = discovered
      for run in self._runs.values():
        run.refresh()
      self._last_refresh = time.monotonic()

  @staticmethod
  def validate_id(run_id):
    if (not isinstance(run_id, str) or not run_id or len(run_id) > 255 or run_id in (".", "..")
        or any(character in run_id for character in ("/", "\\", "\x00"))):
      raise ValueError("Invalid experiment id")

  def snapshot(self, run_ids=None, max_points=MAX_POINTS):
    self.refresh()
    with self._lock:
      if run_ids is None:
        runs = [run.overview() for run in self._runs.values()]
        runs.sort(key=lambda run: (-run["updated_unix_s"], run["id"]))
      else:
        if len(run_ids) > 4:
          raise ValueError("Select at most four experiments")
        runs = []
        for run_id in run_ids:
          self.validate_id(run_id)
          if run_id not in self._runs:
            raise KeyError(run_id)
          runs.append(self._runs[run_id].detailed(max_points))
      return {"server_time": time.time(), "root": str(self.root), "runs": runs}

  def get_run(self, run_id, max_points=MAX_POINTS):
    snapshot = self.snapshot([run_id], max_points)
    return {"server_time": snapshot["server_time"], "run": snapshot["runs"][0]}
