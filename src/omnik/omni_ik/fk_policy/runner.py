"""Collect exact-FK transitions and train the model-free FlashSAC policy."""

from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from omnik.omni_ik.data.gd.io import file_sha256, write_json
from omnik.omni_ik.env.fk_collision import make_collision_checker
from omnik.omni_ik.env.fk_env import FKTrajectoryEnv, REWARD_COMPONENT_NAMES
from omnik.omni_ik.env.fk_rewards import FKRewardConfig

from . import FORMAT
from .data import load_robot, load_trajectories, make_components, robot_spec
from .distributed import DistributedContext
from .flashsac import FlashSAC, FlashSACConfig
from .replay import ReplayBuffer


def _device(value):
  device = torch.device(value)
  if device.type == "cuda":
    if not torch.cuda.is_available():
      raise RuntimeError("CUDA was requested but is unavailable")
    if device.index is None:
      device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
  elif device.type != "cpu":
    raise ValueError("Supported training devices: cpu or cuda:N")
  return device


def _atomic_checkpoint(path, checkpoint):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_name(f".{path.name}.{os.getpid()}.pending")
  try:
    torch.save(checkpoint, temporary)
    with temporary.open("rb") as stream:
      os.fsync(stream.fileno())
    os.replace(temporary, path)
  finally:
    temporary.unlink(missing_ok=True)


def _publish_checkpoint(run_dir, checkpoint, *, reason):
  """Keep immutable step snapshots and atomically publish the compatible latest path.

  Called only by rank zero. Repeating a save at the same step preserves the
  existing snapshot and history entry. A completed snapshot with interrupted
  latest/history publication can be safely republished on a subsequent call.
  """
  run_dir = Path(run_dir)
  steps = int(checkpoint["steps"])
  snapshot = run_dir / "checkpoints" / f"step_{steps:012d}.pt"
  if not snapshot.exists():
    _atomic_checkpoint(snapshot, checkpoint)
  digest = file_sha256(snapshot)
  history_path = run_dir / "checkpoint_history.jsonl"
  history = []
  if history_path.exists():
    history = [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
  matching = [entry for entry in history if entry["steps"] == steps]
  if matching and any(entry["sha256"] != digest for entry in matching):
    raise ValueError(f"Checkpoint snapshot changed after publication: {snapshot}")
  latest = run_dir / "checkpoint.pt"
  temporary = run_dir / f".checkpoint.pt.{os.getpid()}.pending-link"
  try:
    temporary.unlink(missing_ok=True)
    try:
      os.link(snapshot, temporary)
    except OSError:
      shutil.copyfile(snapshot, temporary)
    os.replace(temporary, latest)
  finally:
    temporary.unlink(missing_ok=True)
  if not matching:
    created = time.time()
    history.append({"steps": steps, "updates": int(checkpoint["learner"]["updates"]),
      "path": str(snapshot), "sha256": digest, "size_bytes": snapshot.stat().st_size,
      "created_unix_s": created,
      "created_utc": datetime.fromtimestamp(created, timezone.utc).isoformat(),
      "reason": reason, "retention_checkpoints": 8})
    pending = run_dir / f".checkpoint_history.{os.getpid()}.pending"
    try:
      with pending.open("w") as stream:
        for entry in history:
          stream.write(json.dumps(entry, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
      os.replace(pending, history_path)
    finally:
      pending.unlink(missing_ok=True)
  # Publish the complete snapshot/latest/history set before removing old files.
  # Only this runner's numeric snapshot names in this run directory are managed.
  candidates = [path for path in snapshot.parent.iterdir()
    if not path.is_symlink() and path.is_file()
    and re.fullmatch(r"step_[0-9]{12,}\.pt", path.name)]
  candidates.sort(key=lambda path: int(path.stem.removeprefix("step_")), reverse=True)
  retained = {snapshot, *[path for path in candidates if path != snapshot][:7]}
  for path in candidates:
    if path not in retained:
      path.unlink()
  return snapshot


def _deadline_reached(deadline_unix_s, context, device):
  """Rank zero owns wall-clock stop decisions; every rank follows one result."""
  if deadline_unix_s is None:
    return False
  reached = int(context.is_main and time.time() >= deadline_unix_s)
  flag = torch.tensor(reached, device=device, dtype=torch.int32)
  return bool(context.max(flag).item())


def make_env(robot, dataset, spec, config, *, device, num_envs=None, auto_reset=True,
             seed=None):
  num_envs = config.num_envs if num_envs is None else num_envs
  kinematics, executor = make_components(spec, device)
  checker = make_collision_checker(robot, num_envs=num_envs, device=device,
    edge_substeps=config.edge_substeps, backend=config.collision_backend)
  if not checker.checked:
    raise ValueError("FK policy training requires collision_check=true in the robot configuration")
  env = FKTrajectoryEnv(kinematics, executor, dataset.targets, dataset.lengths,
    dataset.initial_state, num_envs=num_envs, reward_config=config.reward,
    collision_checker=checker, future_steps=config.future_steps,
    seed=config.seed if seed is None else seed,
    auto_reset=auto_reset, compile_fk=config.compile_fk)
  return env, checker


def _seed_rank(seed, rank, steps=0):
  value = (int(seed) + 100_003 * rank + steps) % (2**32)
  random.seed(value)
  np.random.seed(value)
  torch.manual_seed(value)
  return value


def _assert_run_agreement(context, signature):
  if context is None or not context.enabled:
    return
  signatures = [None] * context.world_size
  dist.all_gather_object(signatures, signature)
  if any(item != signatures[0] for item in signatures):
    raise ValueError("All FK policy ranks must use identical data, robot, configuration and run paths")


def _accumulate_metrics(accumulator, metrics):
  for key, value in metrics.items():
    value = value.detach().float()
    if key not in accumulator:
      accumulator[key] = [value.clone(), value.new_ones(())]
    else:
      accumulator[key][0].add_(value)
      accumulator[key][1].add_(1)


def _mean_metrics(accumulator, context):
  if not accumulator:
    return {}
  keys = sorted(accumulator)
  packed = torch.stack([torch.stack(accumulator[key]) for key in keys])
  context.sum(packed)
  values = (packed[:, 0] / packed[:, 1].clamp_min(1)).cpu().tolist()
  accumulator.clear()
  return dict(zip(keys, values, strict=True))


def _reward_breakdown_metrics(component_sums, transitions, mean_reward):
  """Match mean_reward: global rollout-window sums / collected transitions.

  Components already include weights, signs and dense dt scaling. They are
  environment rewards before the learner's changing reward normalization.
  """
  means = [value / transitions for value in component_sums]
  return {
    **{f"mean_reward_{name}": value for name, value in
       zip(REWARD_COMPONENT_NAMES, means, strict=True)},
    "mean_reward_dense": sum(means[:-1]),
    "mean_reward_reconstruction_error": sum(means) - mean_reward,
  }


class _WindowTimings:
  """Stream timings without per-step synchronization; read at an existing log sync.

  Each record bounds action selection, environment FK/reward/collision, replay
  collection, and learner updates. CUDA events include stream dependencies and
  launch gaps; wall time additionally includes host and distributed overhead.
  Across ranks the slowest accumulated segment is reported, not their sum.
  """

  def __init__(self, device):
    self.device = device
    self.records = []
    self.started = time.perf_counter()

  def mark(self):
    if self.device.type == "cuda":
      event = torch.cuda.Event(enable_timing=True)
      event.record(torch.cuda.current_stream(self.device))
      return event
    return time.perf_counter()

  def summarize(self, context, *, transitions, learner_updates):
    count = len(self.records)
    totals = [0.0] * 4
    for record in self.records:
      for index in range(4):
        if self.device.type == "cuda":
          totals[index] += record[index].elapsed_time(record[index + 1]) / 1000
        else:
          totals[index] += record[index + 1] - record[index]
    packed = torch.tensor([time.perf_counter() - self.started, *totals],
                          device=self.device, dtype=torch.float64)
    values = context.max(packed).cpu().tolist()
    wall, action, environment, collection, learning = values
    return {
      "window_vector_steps": count,
      "window_learner_updates": learner_updates,
      "window_wall_s": wall,
      "window_transitions_per_s": transitions / max(wall, 1e-9),
      "vector_step_wall_s": wall / max(count, 1),
      "action_step_s": action / max(count, 1),
      "env_step_s": environment / max(count, 1),
      "collection_overhead_step_s": collection / max(count, 1),
      "learner_updates_step_s": learning / max(count, 1),
      "learner_update_s": learning / learner_updates if learner_updates else 0.0,
    }

  def reset(self):
    self.records.clear()
    self.started = time.perf_counter()


@torch.no_grad()
def _replica_error(learner, context):
  """One end-of-run check, excluding deliberately rank-local exploration state."""
  if not context.enabled:
    return 0.0
  values = torch.cat([value.detach().float().reshape(-1)
    for value in learner.state_dict().values()])
  reference = values.clone()
  dist.broadcast(reference, src=0)
  error = (values - reference).abs().max()
  context.max(error)
  result = float(error.cpu())
  if not math.isfinite(result) or result > 1e-5:
    raise RuntimeError(f"FK policy replicas diverged: max state difference={result}")
  return result


def train(input_path, robot_config, run_dir, config, *, device="cuda:0", resume=None,
          dry_run=False, deadline_unix_s=None):
  """One learner replica per GPU; counts and budgets are global transitions.

  torchrun supplies LOCAL_RANK. Environment count, replay capacity and sampled
  batch size remain per rank. Only rank zero writes shared artifacts. A resume
  restores optimizer/global statistics and recollects rank-local rollout state.
  """
  config.validate()
  if deadline_unix_s is not None:
    if (isinstance(deadline_unix_s, bool)
        or not isinstance(deadline_unix_s, (int, float))
        or not math.isfinite(deadline_unix_s) or deadline_unix_s <= 0):
      raise ValueError("deadline_unix_s must be a finite positive Unix timestamp")
    deadline_unix_s = float(deadline_unix_s)
  if dry_run:
    return _train(input_path, robot_config, run_dir, config, device="cpu",
      resume=resume, dry_run=True, context=None, deadline_unix_s=deadline_unix_s)
  if int(os.environ.get("WORLD_SIZE", "1")) > 1 and torch.device(device).type != "cuda":
    raise ValueError("Multi-GPU FK training under torchrun requires a CUDA device")
  context = DistributedContext.from_environment(device)
  try:
    return _train(input_path, robot_config, run_dir, config, device=context.device,
      resume=resume, dry_run=False, context=context, deadline_unix_s=deadline_unix_s)
  finally:
    context.close()


def _train(input_path, robot_config, run_dir, config, *, device, resume, dry_run,
           context, deadline_unix_s=None):
  robot = load_robot(robot_config)
  # A dry run reads and validates inputs without touching CUDA or allocating replay.
  selected_device = torch.device("cpu") if dry_run else _device(device)
  rank = int(os.environ.get("RANK", "0")) if context is None else context.rank
  world_size = int(os.environ.get("WORLD_SIZE", "1")) if context is None else context.world_size
  is_main = rank == 0
  rank_seed = _seed_rank(config.seed, rank)
  dataset = load_trajectories(input_path, robot, fps=config.fps,
    input_basis=config.input_basis, device=selected_device, max_episodes=config.max_episodes)
  spec = robot_spec(robot, dt=dataset.dt)
  obs_dim = 2 * spec["action_dim"] + 9 * len(spec["eef_names"]) + 11 * config.future_steps * len(spec["eef_names"]) + 4
  report = {
    "format": FORMAT, "input": str(Path(input_path).expanduser().resolve()),
    "robot_config": str(Path(robot_config).expanduser().resolve()),
    "model_fingerprint": robot.fingerprint, "trajectories": dataset.num_episodes,
    "real_target_frames": int(dataset.lengths.sum().item()),
    "observation_dim": obs_dim, "action_dim": spec["action_dim"],
    "device": str(selected_device), "config": config.to_dict(),
    "sources": dataset.sources,
    "source_sha256": [file_sha256(p) for p in dataset.sources],
    "reward_gradients_through_fk": False,
    "reward_logging": {
      "components": list(REWARD_COMPONENT_NAMES),
      "aggregation": "global_transition_mean_over_logging_window",
      "before_learner_reward_normalization": True,
      "penalties_are_negative": True,
      "dense_scaled_by_dt": config.reward.scale_dense_by_dt,
    },
    "deadline_unix_s": deadline_unix_s,
    "checkpoint_retention": 8,
    "distributed": {
      "world_size": world_size, "num_envs_per_rank": config.num_envs,
      "global_num_envs": config.num_envs * world_size,
      "batch_size_per_rank": config.batch_size,
      "global_batch_size": config.batch_size * world_size,
      "replay_capacity_per_rank": config.replay_capacity,
      "replay_layout": "rank_local", "gradient_reduction": "mean_before_clipping",
      "normalization": "global_training_batch_moments",
    },
  }
  if dry_run:
    report["dry_run"] = True
    return report
  run_dir = Path(run_dir).expanduser().resolve()
  _assert_run_agreement(context, {
    "run_dir": str(run_dir), "config": config.to_dict(),
    "robot_spec": spec, "sources": dataset.sources,
    "sha256": report["source_sha256"],
    "deadline_unix_s": deadline_unix_s,
    "resume": None if resume is None else str(Path(resume).expanduser().resolve()),
  })
  if is_main:
    run_dir.mkdir(parents=True, exist_ok=True)
  context.barrier()
  checkpoint_path = run_dir / "checkpoint.pt"
  if checkpoint_path.exists() and resume is None:
    raise FileExistsError(f"Run already has a checkpoint; choose a new run directory or --resume: {run_dir}")
  env, checker = make_env(robot, dataset, spec, config, device=selected_device,
    seed=rank_seed)
  learner = FlashSAC(env.observation_dim, env.action_dim, config.flashsac,
    selected_device, distributed=context)
  if config.replay_type == "dher":
    from .dher import DHERReplayBuffer

    replay = DHERReplayBuffer(config.replay_capacity, env.observation_dim,
      env.action_dim, selected_device, env=env,
      candidate_count=config.dher_candidate_count,
      hindsight_probability=config.dher_hindsight_probability)
  else:
    replay = ReplayBuffer(config.replay_capacity, env.observation_dim, env.action_dim, selected_device)
  steps, initial_steps = 0, 0
  if resume is not None:
    saved = torch.load(Path(resume).expanduser(), map_location=selected_device, weights_only=False)
    prior_config, requested_config = dict(saved["train_config"]), config.to_dict()
    # Older adaptive runs predate the optional fixed_temperature setting.
    prior_config["flashsac"] = FlashSACConfig(**prior_config["flashsac"]).to_dict()
    # Missing pose_reward_shape means historical inverse-quadratic shaping.
    # Normalize its default before comparison; changing reward still rejects
    # resume so old critic targets cannot silently acquire new semantics.
    prior_config["reward"] = asdict(FKRewardConfig(**prior_config["reward"]))
    for name in ("replay_type", "dher_candidate_count", "dher_hindsight_probability"):
      prior_config.setdefault(name, getattr(config.__class__(), name))
    for runtime_setting in ("total_steps", "log_every_steps", "checkpoint_every_steps", "robot_config"):
      prior_config.pop(runtime_setting, None)
      requested_config.pop(runtime_setting, None)
    if (saved.get("format") != FORMAT or saved["robot_spec"] != spec
        or prior_config != requested_config
        or saved["dataset_sha256"] != report["source_sha256"]):
      raise ValueError("Resume requires the same robot, input sources and per-GPU configuration; total_steps and log/checkpoint intervals may change")
    learner.load_checkpoint_state(saved["learner"], restore_rng=False)
    steps = initial_steps = int(saved["steps"])
    if config.total_steps < steps:
      raise ValueError("Resume total_steps must be at least the saved global transition count")
    # This is an optimizer warm restart. New replay is deliberately recollected,
    # and old episode return/noise histories must not cross the reset boundary.
    learner.reward_normalizer.returns = torch.zeros(config.num_envs, device=selected_device)
    learner._noise = learner._noise_count = learner._noise_duration = None
    env.generator.manual_seed(_seed_rank(config.seed, rank, steps))
  context.broadcast_model(learner)
  report.update(collision=checker.describe(), replay_bytes=sum(
    tensor.numel() * tensor.element_size() for tensor in replay.storage.values()),
    replay_type=config.replay_type,
    replay_auxiliary_bytes=getattr(replay, "auxiliary_bytes", 0),
    observation_status=["remaining_fraction", "prefix_all_pass", "collision_verified", "prefix_complete_tier_div3"],
    resume_semantics="optimizer_and_statistics_restored_replay_and_episodes_recollected")
  if is_main:
    write_json(run_dir / "resolved_config.json", report)
  context.barrier()
  obs = env.reset()
  counters = torch.zeros(8 + len(REWARD_COMPONENT_NAMES) + 3, device=selected_device)
  metric_totals = {}
  last_log, last_checkpoint = steps, steps
  if selected_device.type == "cuda":
    torch.cuda.synchronize(selected_device)
  started = time.perf_counter()
  timings = _WindowTimings(selected_device)
  last_log_updates = learner.updates

  def checkpoint(reason="interval"):
    if is_main:
      _publish_checkpoint(run_dir, {
        "format": FORMAT, "steps": steps, "robot_spec": spec,
        "train_config": config.to_dict(), "dataset_sha256": report["source_sha256"],
        "collision": checker.describe(), "learner": learner.checkpoint_state(),
        "distributed": report["distributed"],
        "deadline_unix_s": deadline_unix_s,
      }, reason=reason)
    context.barrier()

  # Every rank advances the same number of slots; the global step counter and
  # update schedule are identical. Replay successors are always pre-reset.
  deadline_reached = _deadline_reached(deadline_unix_s, context, selected_device)
  while steps < config.total_steps and not deadline_reached:
    timing_marks = [timings.mark()]
    if config.random_warmup and steps - initial_steps < config.warmup_steps:
      action = torch.rand((config.num_envs, env.action_dim), device=selected_device) * 2 - 1
    else:
      action = learner.act(obs)
    timing_marks.append(timings.mark())
    next_obs, reward, terminated, truncated, info = env.step(action)
    timing_marks.append(timings.mark())
    replay_args = (obs, action, reward, info["transition_next_obs"], terminated, truncated)
    if config.replay_type == "dher":
      replay.add(*replay_args, info=info)
    else:
      replay.add(*replay_args)
    learner.observe_rewards(reward, terminated, truncated)
    learner.reset_noise(terminated | truncated)
    obs = next_obs
    steps += config.num_envs * world_size
    counters += torch.cat((torch.stack((reward.sum(), terminated.sum(),
      info["whole_path_success"].sum(), info["episode_pose_pass"].sum(),
      info["episode_collision_free"].sum(), info["position_error_m"].sum(),
      info["orientation_error_rad"].sum(), info["episode_return"].sum())),
      info["reward_components"].sum(dim=0),
      torch.stack([(info["episode_complete_tier"] == tier).sum()
        for tier in (1, 2, 3)])))
    timing_marks.append(timings.mark())
    if steps - initial_steps >= config.warmup_steps and len(replay) >= config.batch_size:
      for _ in range(config.updates_per_batch):
        _accumulate_metrics(metric_totals, learner.update(replay.sample(config.batch_size)))
      if config.replay_type == "dher":
        _accumulate_metrics(metric_totals, replay.stats())
    timing_marks.append(timings.mark())
    timings.records.append(timing_marks)
    logged = False
    if steps - last_log >= config.log_every_steps or steps >= config.total_steps:
      if selected_device.type == "cuda":
        torch.cuda.synchronize(selected_device)
      timing_metrics = timings.summarize(context, transitions=steps - last_log,
        learner_updates=learner.updates - last_log_updates)
      context.sum(counters)
      values = counters.cpu().tolist()
      elapsed_tensor = torch.tensor(time.perf_counter() - started, device=selected_device)
      elapsed = float(context.max(elapsed_tensor).cpu())
      deadline_reached = _deadline_reached(deadline_unix_s, context, selected_device)
      interval = steps - last_log
      finished = max(values[1], 1)
      row = {
        "steps": steps, "updates": learner.updates,
        "replay_size": len(replay) * world_size, "replay_size_per_rank": len(replay),
        "world_size": world_size, "global_num_envs": config.num_envs * world_size,
        "deadline_reached": deadline_reached,
        "elapsed_s": elapsed, "transitions_per_s": (steps - initial_steps) / max(elapsed, 1e-9),
        **timing_metrics,
        "mean_reward": values[0] / interval, "finished_paths": int(values[1]),
        "whole_path_success_rate": values[2] / finished,
        "pose_path_success_rate": values[3] / finished,
        "collision_free_path_rate": values[4] / finished,
        "mean_max_hand_position_error_m": values[5] / interval,
        "mean_max_hand_orientation_error_rad": values[6] / interval,
        "mean_episode_return": values[7] / finished,
        **_reward_breakdown_metrics(values[8:8 + len(REWARD_COMPONENT_NAMES)], interval, values[0] / interval),
        **{f"complete_path_tier{tier}_rate": values[8 + len(REWARD_COMPONENT_NAMES) + tier - 1] / finished
          for tier in (1, 2, 3)},
        **_mean_metrics(metric_totals, context),
      }
      if not all(math.isfinite(v) for v in row.values()):
        raise FloatingPointError("Nonfinite training metric; refusing to report a successful update")
      if is_main:
        with (run_dir / "metrics.jsonl").open("a") as stream:
          stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
      counters.zero_()
      last_log = steps
      last_log_updates = learner.updates
      logged = True
    if steps - last_checkpoint >= config.checkpoint_every_steps:
      checkpoint()
      last_checkpoint = steps
    if logged:
      # Exclude the just-completed log and checkpoint from the next window.
      timings.reset()
  replica_error = _replica_error(learner, context)
  termination_reason = "deadline" if deadline_reached else "total_steps"
  checkpoint(reason=termination_reason)
  report.update(steps=steps, updates=learner.updates, elapsed_s=time.perf_counter() - started,
    checkpoint=str(checkpoint_path), functional_run_completed=True,
    policy_quality_certified=False, max_replica_state_difference=replica_error,
    termination_reason=termination_reason, completed_unix_s=time.time())
  if is_main:
    write_json(run_dir / "summary.json", report)
  context.barrier()
  return report
