"""Direct conditional flow matching IL, with optional two-GPU DDP training."""

from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from omnik.omni_ik.policy.evaluation import (
  _rotation_error, checkpoint_rank, evaluate_direct_policy,
)
from omnik.omni_ik.env.execution import JointGoalExecutor
from omnik.omni_ik.env.kinematics import DifferentiableKinematics

from .data import build_rollout_index, load_training_data
from .model import FlowJointPolicy, conditional_flow_matching_loss
from .rollout import closed_loop_tracking_loss

CHECKPOINT_FORMAT = "ik-flow-history-joint-chunk-v2"


class FlowMatchingObjective(nn.Module):
  """CFM and generated-feedback supervision share DDP's forward path."""

  def __init__(self, model, *, rollout_options=None, rollout_weight=.1):
    super().__init__()
    self.model = model
    self.rollout_options = rollout_options
    self.rollout_weight = rollout_weight
    if rollout_options is not None:
      self.executor = JointGoalExecutor.from_policy_spec(model.spec)
      self.kinematics = DifferentiableKinematics(model.spec["kinematics"])

  def forward(self, state, trajectory, mask, target_action, target_mask, noise, flow_time,
              rollout=None):
    cfm = conditional_flow_matching_loss(
      self.model, state, trajectory, mask, target_action,
      noise=noise, time=flow_time, target_mask=target_mask,
    )
    terms = {}
    if rollout is not None:
      terms = closed_loop_tracking_loss(
        self.model, executor=self.executor, kinematics=self.kinematics,
        **rollout, **self.rollout_options,
      )
    auxiliary = terms.get("loss", cfm.new_zeros(()))
    total = cfm + self.rollout_weight * auxiliary
    return total, cfm.detach(), {key: value.detach() for key, value in terms.items()}


class FlowEvaluationAdapter(nn.Module):
  """Replan the whole chunk each frame and execute only its first joint goal."""

  def __init__(self, model):
    super().__init__()
    self.model = model
    self.spec = model.spec

  @property
  def actor(self):
    return self.model.actor

  def forward(self, history, *, trajectory, trajectory_mask):
    return self.model.sample_normalized(history, trajectory, trajectory_mask)[:, 0]


def _sha256(path):
  digest = hashlib.sha256()
  with Path(path).expanduser().open("rb") as stream:
    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def _atomic_save(path, value, *, json_file=False):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
  try:
    if json_file:
      temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    else:
      torch.save(value, temporary)
    os.replace(temporary, path)
  finally:
    temporary.unlink(missing_ok=True)


def _rng_state(device):
  return {
    "cpu": torch.get_rng_state().cpu(),
    "cuda": torch.cuda.get_rng_state(device).cpu() if device.type == "cuda" else None,
  }


def _restore_rng(state, device):
  torch.set_rng_state(state["cpu"].cpu())
  if device.type == "cuda":
    torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def load_flow_policy(checkpoint, *, device="cpu"):
  """Load a joint-goal inference model; its inputs contain no joint answers."""
  saved = torch.load(Path(checkpoint).expanduser(), map_location="cpu", weights_only=True)
  if saved["format"] != CHECKPOINT_FORMAT:
    raise ValueError("Expected an ik_flow state-history/joint-chunk checkpoint")
  model = FlowJointPolicy(saved["spec"]).to(device)
  model.load_state_dict(saved["state_dict"], strict=True)
  return model.eval(), saved


@torch.no_grad()
def evaluate_flow(model, dataset, tensors, *, batch_size=128, seed=0):
  """Report heldout CFM loss, teacher-forced errors and generated-feedback IK.

  Validation noise/time use their own generator. Joint-goal inference uses a
  fixed zero initial flow state, with no best-of-N selection or future joints.
  """
  device = next(model.parameters()).device
  rows = dataset.heldout_indices
  split = "heldout"
  if not len(rows):
    rows, split = dataset.train_indices, "train_no_heldout_available"
  indices = torch.as_tensor(rows, dtype=torch.long, device=device)
  kinematics = DifferentiableKinematics(model.spec["kinematics"]).to(device)
  executor = JointGoalExecutor.from_policy_spec(model.spec).to(device)
  generator = torch.Generator(device=device).manual_seed(seed + 9173)
  was_training = model.training
  model.eval()
  total_loss, total_loss_weight, total_count = 0.0, 0, 0
  length = model.spec["prediction_length"]
  statistics = [{
    "samples": 0, "joint_squared": 0.0, "joint_count": 0,
    "pos_sum": 0.0, "pos_count": 0, "rot_sum": 0.0, "rot_count": 0,
    "constrained_count": 0, "passed_count": 0,
  } for _ in range(length)]
  chunk_passed, chunk_constrained = 0, 0
  active = model.active_action_mask
  try:
    for selected in indices.split(batch_size):
      history, trajectory, mask, label, target_mask = (
        tensors[key][selected] for key in ("state", "trajectory", "mask", "target", "target_mask")
      )
      noise = torch.randn(label.shape, generator=generator, device=device)
      flow_time = torch.rand((len(selected), 1), generator=generator, device=device)
      loss = conditional_flow_matching_loss(
        model, history, trajectory, mask, label, noise=noise, time=flow_time,
        target_mask=target_mask,
      )
      valid_frames = int(target_mask.sum())
      total_loss += float(loss) * valid_frames
      total_loss_weight += valid_frames
      total_count += len(selected)
      actions = model.sample_normalized(history, trajectory, mask)
      current = history[:, -1]
      all_passed = torch.ones(len(selected), dtype=torch.bool, device=device)
      any_constrained = torch.zeros_like(all_passed)
      for horizon in range(length):
        valid = target_mask[:, horizon].bool()
        following = executor(current, actions[:, horizon])
        reference = executor.decode(label[:, horizon])
        joint_error = (following[:, :model.spec["nv"]] - reference)[valid][:, active]
        poses = kinematics.eef_poses(following)
        target = trajectory[:, horizon].reshape(len(selected), len(kinematics.eef_names), 11)
        pmask = target[..., 9].bool() & valid[:, None]
        omask = target[..., 10].bool() & valid[:, None]
        position = (poses[..., :3] - target[..., :3]).norm(dim=-1)
        rotation = _rotation_error(poses[..., 3:], target[..., 3:9])
        constrained = (pmask | omask).any(-1)
        passed = ((~pmask | (position <= .02)) & (~omask | (rotation <= np.deg2rad(3)))).all(-1)
        stats = statistics[horizon]
        stats["samples"] += int(valid.sum())
        stats["joint_squared"] += float(joint_error.square().sum())
        stats["joint_count"] += joint_error.numel()
        stats["pos_sum"] += float(position[pmask].sum())
        stats["pos_count"] += int(pmask.sum())
        stats["rot_sum"] += float(rotation[omask].sum())
        stats["rot_count"] += int(omask.sum())
        stats["constrained_count"] += int(constrained.sum())
        stats["passed_count"] += int((passed & constrained).sum())
        all_passed &= passed | ~constrained
        any_constrained |= constrained
        current = torch.where(valid[:, None], following, current)
      chunk_passed += int((all_passed & any_constrained).sum())
      chunk_constrained += int(any_constrained.sum())
    direct = evaluate_direct_policy(
      FlowEvaluationAdapter(model), kinematics, executor, dataset.data, rows,
      batch_size=batch_size, trajectory_windows=dataset.trajectory,
      trajectory_masks=dataset.trajectory_mask,
    )
  finally:
    model.train(was_training)

  def summary(stats):
    return {
      "samples": stats["samples"],
      "active_joint_position_rmse": (stats["joint_squared"] / max(stats["joint_count"], 1)) ** .5,
      "joint_error_units": "physical_neutral_tangent_chart_rad_or_m_per_dof",
      "eef_position_mean_m": stats["pos_sum"] / stats["pos_count"] if stats["pos_count"] else None,
      "eef_orientation_mean_deg": float(np.rad2deg(stats["rot_sum"] / stats["rot_count"])) if stats["rot_count"] else None,
      "step_success_rate": stats["passed_count"] / max(stats["constrained_count"], 1),
    }

  combined = {key: sum(stats[key] for stats in statistics) for key in statistics[0]}
  return {
    "split": split,
    "flow_sampling": "deterministic_zero_initial_state",
    "flow_steps": model.spec["flow_steps"],
    "history_length": model.spec["history_length"],
    "prediction_length": length,
    "closed_loop_execution": "replan_each_frame_execute_first_of_chunk",
    "reference_joint_inputs": False,
    "cfm_loss": total_loss / max(total_loss_weight, 1),
    "teacher_forced": {**summary(statistics[0]), "horizon": 1},
    "teacher_forced_chunk": {
      **summary(combined), "input_windows": total_count,
      "chunk_success_rate": chunk_passed / max(chunk_constrained, 1),
      "per_horizon": [{"horizon": h + 1, **summary(stats)} for h, stats in enumerate(statistics)],
    },
    "direct_eef_eval": direct,
  }


def _evaluation_summary(metrics):
  direct = metrics["direct_eef_eval"]
  return {
    "cfm_loss": metrics["cfm_loss"],
    "split": metrics["split"],
    "teacher_forced": metrics["teacher_forced"],
    "teacher_forced_chunk": metrics["teacher_forced_chunk"],
    "closed_loop": {key: direct[key] for key in (
      "paths", "transitions", "step_success_rate", "complete_path_success_rate",
      "position_error_m", "orientation_error_deg", "joint_motion",
    )},
  }


def train_flow_policy(
  dataset_path, output, *, robot_config=None, steps=200000, batch_size=2048,
  history_length=10, trajectory_length=5, hidden_dims=(2048, 1024, 512, 256), latent_dim=32,
  flow_steps=16, lr=2e-4, weight_decay=1e-4, save_interval=1000,
  log_interval=100, device="cuda", seed=0, resume=None, compile_model=None,
  evaluation_batch_size=128, init_checkpoint=None,
  rollout_horizon=8, rollout_batch_size=32, rollout_weight=.1,
  rollout_position_weight=1., rollout_orientation_weight=1.,
  rollout_velocity_weight=.1, rollout_acceleration_weight=.01,
  rollout_joint_limit_weight=.1, rollout_checkpoint_flow=True,
):
  """Train CFM plus differentiable generated-feedback trajectory supervision.

  A step is one optimizer update, unlike the RL runner's control-frame unit.
  torchrun supplies two independent minibatches/noise draws and DDP averages
  their gradients. Normalizers are fitted once from training inputs and frozen.
  """
  created_group = False
  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  if world_size > 1 and not dist.is_initialized():
    if torch.device(device).type == "cuda":
      device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
      torch.cuda.set_device(device)
    dist.init_process_group("nccl" if torch.device(device).type == "cuda" else "gloo",
                            timeout=timedelta(minutes=30))
    created_group = True
  device = torch.device(device)
  rank = dist.get_rank() if dist.is_initialized() else 0
  world_size = dist.get_world_size() if dist.is_initialized() else 1
  if min(steps, batch_size, save_interval, log_interval, evaluation_batch_size) < 1:
    raise ValueError("Training steps, batch sizes and intervals must be positive")
  if resume is not None and init_checkpoint is not None:
    raise ValueError("Use resume for the same run or init_checkpoint for a new run")
  if (isinstance(rollout_horizon, bool) or int(rollout_horizon) != rollout_horizon
      or rollout_horizon < 0 or rollout_batch_size < 1):
    raise ValueError("Rollout horizon must be nonnegative and its batch size positive")
  weights = [rollout_weight, rollout_position_weight, rollout_orientation_weight,
             rollout_velocity_weight, rollout_acceleration_weight, rollout_joint_limit_weight]
  if not np.isfinite(weights).all() or min(weights) < 0:
    raise ValueError("Rollout weights must be finite and nonnegative")
  compile_model = device.type == "cuda" if compile_model is None else bool(compile_model)
  if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
  dataset = load_training_data(dataset_path, trajectory_length=trajectory_length,
                               history_length=history_length, seed=seed, robot_config=robot_config)
  spec = dataset.model_spec(hidden_dims=hidden_dims, latent_dim=latent_dim, flow_steps=flow_steps)
  output = Path(output).expanduser()
  if resume is None and output.exists():
    raise FileExistsError(output)
  output.parent.mkdir(parents=True, exist_ok=True)
  metrics_file = output.parent / "metrics.jsonl"
  config = {
    "method": "conditional_flow_matching_imitation_learning",
    "step_unit": "optimizer_update", "batch_size_per_rank": batch_size,
    "global_batch_size": batch_size * world_size, "world_size": world_size,
    "history_length": history_length, "prediction_length": trajectory_length,
    "optimizer": "AdamW", "lr": lr, "weight_decay": weight_decay,
    "grad_clip_norm": 1.0, "seed": seed, "torch_compile": compile_model,
    "normalization": "train_split_inputs_fit_once_then_frozen",
    "flow_matching_noise": "independent_standard_gaussian_on_active_joints",
    "flow_matching_time": "uniform_0_1", "world_model": False,
    "critic": False, "reward": False,
    "rollout_horizon": rollout_horizon, "rollout_batch_size_per_rank": rollout_batch_size,
    "rollout_weight": rollout_weight,
    "rollout_position_weight": rollout_position_weight,
    "rollout_orientation_weight": rollout_orientation_weight,
    "rollout_velocity_weight": rollout_velocity_weight,
    "rollout_acceleration_weight": rollout_acceleration_weight,
    "rollout_joint_limit_weight": rollout_joint_limit_weight,
    "rollout_checkpoint_flow": rollout_checkpoint_flow,
    "rollout_sampling": "zero_initial_state_same_euler_steps_as_inference",
    "rollout_execution": "replan_each_frame_execute_first_feedback_without_detach",
  }
  provenance = {"dataset_sha256": _sha256(dataset_path)}
  torch.manual_seed(seed)
  model = FlowJointPolicy(spec).to(device)
  tensors = {key: torch.as_tensor(value, dtype=torch.float32, device=device)
             for key, value in {
               "state": dataset.history, "trajectory": dataset.trajectory,
               "mask": dataset.trajectory_mask, "target": dataset.target_action,
               "target_mask": dataset.target_mask,
             }.items()}
  train_rows = torch.as_tensor(dataset.train_indices, dtype=torch.long, device=device)
  rollout_rows = rollout_acceleration_mask = None
  if rollout_horizon:
    index = build_rollout_index(dataset, horizon=rollout_horizon)
    if not len(index.rows):
      raise ValueError(f"No complete train-only rollouts of horizon {rollout_horizon}")
    rollout_rows = torch.as_tensor(index.rows, dtype=torch.long, device=device)
    rollout_acceleration_mask = torch.as_tensor(index.acceleration_mask, dtype=torch.float32, device=device)
    tensors["reference_state"] = torch.as_tensor(dataset.state, dtype=torch.float32, device=device)
    tensors["reference_next_state"] = torch.as_tensor(dataset.data["next_state"], dtype=torch.float32, device=device)
    config["rollout_training_windows"] = len(index.rows)
  # All ranks make these same calls: the original empirical normalizer already
  # all-reduces sufficient statistics. Duplicate observations retain exact means.
  for selected in train_rows.split(8192):
    model.update_normalization(tensors["state"][selected], tensors["trajectory"][selected],
                                tensors["mask"][selected])
  if world_size > 1:
    for buffer in model.buffers():
      dist.broadcast(buffer, src=0)
  optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                                fused=device.type == "cuda")
  start_step, best_rank, best_step = 0, None, None
  resume_state = None
  initialization = None
  if init_checkpoint is not None:
    saved = torch.load(Path(init_checkpoint).expanduser(), map_location=device, weights_only=True)
    if (saved["format"] != CHECKPOINT_FORMAT or saved["spec"] != spec
        or saved["provenance"]["dataset_sha256"] != provenance["dataset_sha256"]
        or saved["split"] != dataset.split):
      raise ValueError("Initialization requires the same architecture, data and source split")
    model.load_state_dict(saved["state_dict"], strict=True)
    initialization = {"checkpoint": str(Path(init_checkpoint).expanduser().resolve()),
                      "sha256": _sha256(init_checkpoint), "parent_step": saved["step"],
                      "optimizer": "fresh_AdamW"}
  if resume is not None:
    saved = torch.load(Path(resume).expanduser(), map_location=device, weights_only=True)
    if (saved["format"] != CHECKPOINT_FORMAT or saved["spec"] != spec
        or saved["training_config"] != config or saved["provenance"] != provenance):
      raise ValueError("Resume model, data or training configuration differs")
    model.load_state_dict(saved["state_dict"], strict=True)
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    start_step, best_rank, best_step = saved["step"], saved["best_rank"], saved["best_step"]
    resume_state = saved["rank_rng_states"][rank]
    initialization = saved.get("initialization")
    if steps < start_step:
      raise ValueError("--steps is the total optimizer-update target")
  if compile_model:
    from torch._dynamo import config as dynamo_config
    from torch._inductor import config as inductor_config

    os.environ.pop("TORCH_COMPILE_DISABLE", None)
    dynamo_config.disable = False
    inductor_config.triton.cudagraphs = False
    # Both CFM supervision and repeated Euler rollout steps share these kernels.
    # Keep the outer control loop eager so checkpointing retains its full graph.
    model._condition = torch.compile(model._condition, fullgraph=True)
    model._velocity = torch.compile(model._velocity, fullgraph=True)
  rollout_options = None
  if rollout_horizon:
    rollout_options = dict(
      position_weight=rollout_position_weight, orientation_weight=rollout_orientation_weight,
      velocity_weight=rollout_velocity_weight, acceleration_weight=rollout_acceleration_weight,
      joint_limit_weight=rollout_joint_limit_weight, checkpoint_flow=rollout_checkpoint_flow,
    )
  objective = FlowMatchingObjective(model, rollout_options=rollout_options,
                                   rollout_weight=rollout_weight).to(device)
  if world_size > 1:
    objective = DistributedDataParallel(
      objective, device_ids=[device.index] if device.type == "cuda" else None,
      broadcast_buffers=False, static_graph=True,
    )
  torch.manual_seed(seed + 1000003 * rank)
  if resume_state is not None:
    _restore_rng(resume_state, device)
  model.train()
  started = time.monotonic()
  latest_metrics = {}

  def emit(record):
    if rank == 0:
      text = json.dumps(record)
      with metrics_file.open("a", encoding="utf-8") as stream:
        stream.write(text + "\n")
      print(text, flush=True)

  def save(step, train_statistics):
    nonlocal best_rank, best_step, latest_metrics
    local_rng = _rng_state(device)
    rank_rng = [None] * world_size
    if world_size > 1:
      dist.all_gather_object(rank_rng, local_rng)
    else:
      rank_rng = [local_rng]
    status = [None]
    if rank == 0:
      try:
        evaluation = evaluate_flow(model, dataset, tensors,
          batch_size=evaluation_batch_size, seed=seed)
        candidate_rank = list(checkpoint_rank(evaluation["direct_eef_eval"]))
        improved = best_rank is None or tuple(candidate_rank) > tuple(best_rank)
        if improved:
          best_rank, best_step = candidate_rank, step
        latest_metrics = {
          "stage": "checkpoint", "step": step, "target_steps": steps,
          "step_unit": "optimizer_update", **train_statistics,
          "elapsed_s": time.monotonic() - started,
          "best_step": best_step, "evaluation": evaluation,
        }
        saved = {
          "format": CHECKPOINT_FORMAT, "spec": spec,
          "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
          "optimizer_state_dict": optimizer.state_dict(), "step": step,
          "best_rank": best_rank, "best_step": best_step,
          "training_config": config, "provenance": provenance,
          "initialization": initialization,
          "split": dataset.split, "rank_rng_states": rank_rng,
          "metrics": latest_metrics,
        }
        _atomic_save(output, saved)
        if improved:
          _atomic_save(output.with_name(output.stem + "_best.pt"), saved)
        _atomic_save(Path(str(output) + ".metrics.json"), latest_metrics, json_file=True)
        _atomic_save(output.parent / "evaluations" / f"step_{step:09d}.json", evaluation, json_file=True)
        emit({**{k: v for k, v in latest_metrics.items() if k != "evaluation"},
              "evaluation": _evaluation_summary(evaluation)})
      except Exception:
        status[0] = traceback.format_exc()
    if world_size > 1:
      dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
      raise RuntimeError("Checkpoint/evaluation failed on rank 0:\n" + status[0])

  emit({"stage": "flow_started", "start_step": start_step, "target_steps": steps,
        "spec": spec, "training_config": config, "split": dataset.split})
  running_statistics, running_count = None, 0
  try:
    for step in range(start_step + 1, steps + 1):
      selected = train_rows[torch.randint(len(train_rows), (batch_size,), device=device)]
      state, trajectory, mask, target, target_mask = (
        tensors[key][selected] for key in ("state", "trajectory", "mask", "target", "target_mask")
      )
      noise = torch.randn_like(target)
      flow_time = torch.rand((batch_size, 1), device=device)
      optimizer.zero_grad(set_to_none=True)
      rollout = None
      if rollout_rows is not None:
        choice = torch.randint(len(rollout_rows), (rollout_batch_size,), device=device)
        rows = rollout_rows[choice]
        rollout = dict(
          initial_history=tensors["state"][rows[:, 0]],
          trajectory=tensors["trajectory"][rows], trajectory_mask=tensors["mask"][rows],
          reference_next_state=tensors["reference_next_state"][rows],
          reference_state=tensors["reference_state"][rows],
          acceleration_mask=rollout_acceleration_mask[choice],
        )
      loss, cfm_loss, rollout_terms = objective(
        state, trajectory, mask, target, target_mask, noise, flow_time, rollout)
      loss.backward()
      grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      optimizer.step()
      statistics = {"train_total_loss": loss.detach(), "train_cfm_loss": cfm_loss,
                    "train_rollout_loss": rollout_terms.get("loss", cfm_loss.new_zeros(())),
                    **{f"rollout_{key}": value for key, value in rollout_terms.items() if key != "loss"}}
      if running_statistics is None:
        running_statistics = {key: value.clone() for key, value in statistics.items()}
      else:
        for key, value in statistics.items():
          running_statistics[key] += value
      running_count += 1
      if step == 1 or step % log_interval == 0 or step % save_interval == 0 or step == steps:
        keys = list(running_statistics)
        stats = torch.stack([running_statistics[key] / running_count for key in keys]
                            + [grad_norm.detach()])
        if world_size > 1:
          dist.all_reduce(stats, op=dist.ReduceOp.SUM)
          stats /= world_size
        if not torch.isfinite(stats).all():
          raise FloatingPointError("Nonfinite flow-matching loss or gradient norm")
        train_statistics = dict(zip(keys + ["grad_norm"], stats.tolist(), strict=True))
        emit({"stage": "flow_progress", "step": step, "target_steps": steps,
              "step_unit": "optimizer_update", **train_statistics,
              "elapsed_s": time.monotonic() - started})
        running_statistics, running_count = None, 0
      if step == 1 or step % save_interval == 0 or step == steps:
        save(step, train_statistics)
  finally:
    if created_group:
      dist.destroy_process_group()
  return latest_metrics
