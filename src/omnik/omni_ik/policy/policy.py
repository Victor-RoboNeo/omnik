"""EEF-trajectory controller trained by the original SuperMimic loop.

Persistent kinematic executions supply one online control frame per iteration.
The original replay ratio schedules ten world-model minibatches, one BPTT actor
update and the GAE critic updates. Actor imagination uses the learned world
model, while direct heldout evaluation executes joint position goals exactly.
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import torch
from tensordict import TensorDict
from torch import nn

from omnik.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
)
from omnik.models import MultiEncoderAE, build_mlp
from omnik.utils.ratio import Ratio

from omnik.omni_ik.data.data import ACTION_GOAL_LAYOUT, ACTION_GOAL_REFERENCE, KINEMATIC_ACTION_KIND, kinematics_spec, load_dataset, action_dof_indices as _action_dof_indices
from omnik.omni_ik.data.io import metadata
from omnik.omni_ik.env.kinematics import DifferentiableKinematics
from omnik.omni_ik.env.execution import JointGoalExecutor
from omnik.omni_ik.runner.online_replay import BODY_FIELDS, IKPolicyCollector
from omnik.omni_ik.policy.evaluation import evaluate_direct_policy, checkpoint_rank
from omnik.omni_ik.runner import distributed as distributed_training
from omnik.omni_ik.env.rollout_env import IKTrajectoryWorldModelEnv
from omnik.omni_ik.runner.sequences import transition_windows, padded_transition_windows
from omnik.omni_ik.env.task_rewards import TASK_REWARD_CONFIG
from omnik.omni_ik.world_model.tokens import _restore_training_state, _save_checkpoint, _training_state
from omnik.omni_ik.data.trajectory import dataset_trajectory_windows, trajectory_goal
from omnik.omni_ik.world_model.world_model import _atomic_write, _sha256, load_world_model, split_by_clip


@dataclass(frozen=True)
class IKTaskSpec:
  """TaskSpec structural interface without registering simulator/G1 tasks."""

  name: str
  goal_dim: int


def _condition_signature(info):
  return {
    key: info.get(key)
    for key in (
      "eef_names",
      "eef_target_layout",
    )
  }


class ChunkActor(MultiEncoderAE):
  """Keep the original encoder/decoder and emit K future active joint goals."""

  def __init__(self, *, action_dim: int, action_chunk: int = 1, **kwargs):
    if (isinstance(action_chunk, bool)
        or not isinstance(action_chunk, (int, np.integer)) or action_chunk < 1):
      raise ValueError("action_chunk must be a positive integer")
    super().__init__(action_dim=action_dim * int(action_chunk), **kwargs)
    self.action_dim = action_dim
    self.action_chunk = int(action_chunk)

  def _reshape_action(self, action: torch.Tensor) -> torch.Tensor:
    if self.action_chunk == 1:
      return action
    return action.reshape(*action.shape[:-1], self.action_chunk, self.action_dim)

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    return self._reshape_action(super().forward(obs_td))


class JointGoalDropoutActor(ChunkActor):
  """Keep EEF/state conditioning while dropping an entire joint-goal group.

  The base actor is configured with one ``trajectory`` task whose goal width
  is ``eef_pack_dim + joint_goal_dim + 1`` and slot fraction is one. Its
  encoder, latent and shared decoder retain the original MLP architecture.

  Observations contain ``history``, ``goal_trajectory`` (the original EEF
  pack, including current state), ``goal_motion`` (the complete, unmasked
  joint reference), and ``joint_goal_mask`` with shape ``[B, 1]``. A mask of
  zero represents an unavailable joint reference; the EEF pack and robot's
  own history are always retained.
  """

  def __init__(self, *args, joint_goal_dim: int, **kwargs):
    super().__init__(*args, **kwargs)
    self.joint_goal_dim = joint_goal_dim
    self._joint_goal_available_fraction: torch.Tensor | None = None

  def _raw_goal(self, obs_td: TensorDict) -> torch.Tensor:
    return torch.cat(
      [
        obs_td["goal_trajectory"],
        obs_td["goal_motion"],
        obs_td["joint_goal_mask"].to(dtype=obs_td["goal_trajectory"].dtype),
      ],
      dim=-1,
    )

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    raw_goal = self._raw_goal(obs_td)
    goal_n = self.goal_normalizers["trajectory"](raw_goal)
    joint_start = goal_n.shape[-1] - self.joint_goal_dim - 1
    mask = obs_td["joint_goal_mask"]
    # Normalize the complete reference first, then remove it. Otherwise a
    # placeholder zero would be remapped by the running mean and std.
    joint_n = torch.where(
      mask != 0,
      goal_n[:, joint_start:-1],
      torch.zeros_like(goal_n[:, joint_start:-1]),
    )
    # Availability is a literal 0/1 feature, never an empirically normalized
    # value whose meaning could drift as dropout probability changes.
    encoder_goal = torch.cat(
      [goal_n[:, :joint_start], joint_n, mask.to(dtype=goal_n.dtype)], dim=-1
    )
    z = torch.tanh(self.encoders["trajectory"](encoder_goal))
    history_n = self.obs_normalizer(obs_td["history"])
    self._aux_loss = raw_goal.new_zeros(raw_goal.shape[0])
    self._joint_goal_available_fraction = mask.to(dtype=raw_goal.dtype).mean().detach()
    action = self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))
    return self._reshape_action(action)

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    stats = super().auxiliary_stats()
    if self._joint_goal_available_fraction is not None:
      stats["joint_goal_available_fraction"] = self._joint_goal_available_fraction
    return stats

  @torch.jit.unused
  def update_normalization(self, obs_td: TensorDict) -> None:
    self.obs_normalizer.update(obs_td["history"][:, -1])
    # Statistics always see the full reference, independently of dropout.
    # The mask's normalized coordinate is overwritten in forward().
    self.goal_normalizers["trajectory"].update(self._raw_goal(obs_td))


class TrajectoryPolicy(nn.Module):
  """Predict normalized next-cycle joint position goals from EEF trajectories."""

  def __init__(self, spec):
    super().__init__()
    self.spec = dict(spec)
    nv = spec["nv"]
    action_dim = len(_action_dof_indices(spec, nv))
    self.action_dim = action_dim
    self.action_chunk = spec.get("action_chunk", 1)
    self.spec["action_dim"] = action_dim
    self.spec["action_dof_indices"] = _action_dof_indices(spec, nv)
    trajectory_dim = spec["trajectory_length"] * (spec["eef_goal_dim"] + 1)
    self.joint_goal_dropout = bool(spec.get("joint_goal_dropout", False))
    if self.joint_goal_dropout:
      tasks = [IKTaskSpec(name="trajectory", goal_dim=trajectory_dim + 4 * nv + 1)]
      actor_class, actor_kwargs = JointGoalDropoutActor, {"joint_goal_dim": 2 * nv}
      slot_mix = {"trajectory": 1.0}
    else:
      tasks = [
        IKTaskSpec(name="motion", goal_dim=2 * nv),
        IKTaskSpec(name="trajectory", goal_dim=trajectory_dim + 2 * nv),
      ]
      actor_class, actor_kwargs = ChunkActor, {}
      slot_mix = {"motion": 0.5, "trajectory": 0.5}
    self.actor = actor_class(
      obs_dim=2 * nv,
      action_dim=action_dim,
      action_chunk=self.action_chunk,
      task_specs=tasks,
      slot_mix=slot_mix,
      latent_dim=spec["latent_dim"],
      hidden_dims=tuple(spec["hidden_dims"]),
      latent_bc_weight=spec["latent_bc_weight"],
      history_length=spec["history_length"],
      **actor_kwargs,
    )
    self.action_chunk = self.actor.action_chunk
    self.spec["action_chunk"] = self.action_chunk

  def forward(self, history, trajectory=None, trajectory_mask=None, motion_goal=None,
              joint_goal_mask=None):
    if isinstance(history, TensorDict):
      return self.actor(history)
    if trajectory is None or trajectory.shape != (
      history.shape[0], self.spec["trajectory_length"], self.spec["eef_goal_dim"]
    ):
      raise ValueError("trajectory must have shape [B,trajectory_length,eef_goal_dim]")
    if trajectory_mask is None:
      trajectory_mask = trajectory.new_ones(trajectory.shape[:2])
    if trajectory_mask.shape != trajectory.shape[:2]:
      raise ValueError("trajectory_mask must have shape [B,trajectory_length]")
    if self.joint_goal_dropout:
      if motion_goal is None:
        if joint_goal_mask is not None:
          raise ValueError("An explicit joint_goal_mask requires a motion_goal tensor")
        # None is an absent privileged reference, never the measured state.
        motion_goal = torch.zeros_like(history[:, -1])
        joint_goal_mask = history.new_zeros((history.shape[0], 1))
      elif joint_goal_mask is None:
        joint_goal_mask = history.new_ones((history.shape[0], 1))
      if motion_goal.shape != history[:, -1].shape:
        raise ValueError("motion_goal must have shape [B,2*nv]")
      if joint_goal_mask.shape != (history.shape[0], 1):
        raise ValueError("joint_goal_mask must have shape [B,1]")
    elif motion_goal is None:
      self.actor.set_slot_mix({"trajectory": 1.0})
      motion_goal = history[:, -1]
    else:
      self.actor.set_slot_mix({"motion": 0.5, "trajectory": 0.5})
    observations = TensorDict(
      {
        "history": history,
        "goal_motion": motion_goal,
        "goal_trajectory": trajectory_goal(trajectory, trajectory_mask, history[:, -1]),
      },
      batch_size=[history.shape[0]],
      device=history.device,
    )
    if self.joint_goal_dropout:
      observations["joint_goal_mask"] = joint_goal_mask
    return self.actor(observations)

  def auxiliary_loss(self):
    return self.actor.auxiliary_loss()

  def auxiliary_stats(self):
    return self.actor.auxiliary_stats()


def _history(data, length):
  state = np.asarray(data["state"], np.float32)
  candidates = np.asarray(data.get("candidate_id", np.zeros(len(state), dtype=int)))
  lookup = {
    (str(source), int(candidate), int(index)): row
    for row, (source, candidate, index) in enumerate(
      zip(data["clip_id"], candidates, data["transition_index"], strict=True)
    )
  }
  output = np.empty((len(state), length, state.shape[1]), np.float32)
  for row, (source, candidate, index) in enumerate(
    zip(data["clip_id"], candidates, data["transition_index"], strict=True)
  ):
    for h in range(length):
      previous = max(0, int(index) - (length - 1 - h))
      old = lookup.get((str(source), int(candidate), previous), row)
      output[row, h] = state[old]
  return output


def joint_goal_dropout_probability(step, *, warmup_steps=20000, ramp_steps=80000,
                                   max_probability=0.8):
  """Whole-reference dropout scheduled by completed physical control steps."""
  if step < 0 or warmup_steps < 0 or ramp_steps < 1:
    raise ValueError("Dropout step/warmup must be nonnegative and ramp must be positive")
  if not 0 <= max_probability <= 1:
    raise ValueError("Maximum joint-goal dropout must be between zero and one")
  fraction = min(1.0, max(0.0, (step - warmup_steps) / ramp_steps))
  return float(max_probability * fraction)


def _nonfinite_training_diagnostic(rank, step, metrics, learner, batches):
  """Report the failing tensors without changing training or sanitizing values."""
  def tensor_stats(value):
    value = value.detach()
    finite = torch.isfinite(value)
    finite_values = value[finite]
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "nonfinite": int((~finite).sum().item()),
            "min_finite": (float(finite_values.to(torch.float32).min().item())
                           if finite_values.numel() else None),
            "max_finite": (float(finite_values.to(torch.float32).max().item())
                           if finite_values.numel() else None),
            "max_finite_abs": (float(finite_values.to(torch.float32).abs().max().item())
                               if finite_values.numel() else None)}

  def summarize(named):
    bad, maximum, largest = [], None, None
    for name, value in named:
      stats = tensor_stats(value)
      if stats["nonfinite"]:
        bad.append({"name": name, **stats})
      magnitude = stats["max_finite_abs"]
      if magnitude is not None and (maximum is None or magnitude > maximum):
        maximum, largest = magnitude, name
    return {"nonfinite_tensors": bad, "max_finite_abs": maximum,
            "largest_tensor": largest}

  models = {}
  for name, module in (("actor", learner.actor), ("critic", learner.critic),
                       ("world_model", learner.wm_env.dynamics)):
    models[name] = {
      "parameters": summarize(module.named_parameters()),
      "gradients": summarize((key, value.grad) for key, value in module.named_parameters()
                             if value.grad is not None),
      "buffers": summarize(module.named_buffers()),
      "normalization": {key: tensor_stats(value)
                        for key, value in module.named_buffers()
                        if key.endswith(("_var", "_std", "_mean"))},
    }
  def tensor_leaves(batch, prefix=()):
    for key, value in batch.items():
      name = prefix + (str(key),)
      if isinstance(value, torch.Tensor):
        yield "/".join(name), value
      elif hasattr(value, "items"):
        yield from tensor_leaves(value, name)

  inputs = {}
  for name, batch in batches.items():
    inputs[name] = {key: tensor_stats(value) for key, value in tensor_leaves(batch)}
  return {"stage": "nonfinite_training_diagnostic", "rank": rank,
          "physical_control_step": step,
          "nonfinite_metrics": {key: value.detach().cpu().tolist()
                                 for key, value in metrics.items()
                                 if not bool(torch.isfinite(value).all().item())},
          "all_metrics": {key: value.detach().cpu().tolist()
                          for key, value in metrics.items()},
          "models": models, "inputs": inputs}


def train_inverse_policy(
  dataset_path, output, *, world_model, steps=1000, batch_size=2048,
  device="cpu", history_length=1, trajectory_length=5, latent_dim=32,
  hidden_dims=(2048, 1024, 512, 256), latent_bc_weight=0.1, lr=2e-4,
  horizon=32, num_batches=1, seed=0, force=False, resume=None,
  save_interval=1000, robot_config=None, wm_horizon=8, replay_capacity=1000,
  num_envs=2048, wm_batch_size=1024, wm_num_batches=10, replay_ratio=16.0,
  joint_goal_dropout=False, joint_goal_dropout_warmup_steps=20000,
  joint_goal_dropout_ramp_steps=80000, joint_goal_dropout_max=0.8,
  task_rewards=False, action_chunk=1,
):
  """Original SuperMimic collection/Ratio/WM/actor-critic loop for EEF tasks.

  ``steps`` counts physical control frames. Each rank advances ``num_envs``
  persistent kinematic environments once, then the original replay ratio
  determines learner events. Actor imagination uses the learned world model.
  """
  from omnik.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
  from importlib import import_module
  reward_module = import_module("omnik.utils.tracking_reward")
  task_reward_module = import_module("omnik.omni_ik.env.task_rewards")
  if int(os.environ.get("WORLD_SIZE", "1")) > 1 and not torch.distributed.is_initialized():
    if torch.device(device).type == "cuda":
      device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
      torch.cuda.set_device(device)
    torch.distributed.init_process_group(
      "nccl" if torch.device(device).type == "cuda" else "gloo",
      timeout=timedelta(minutes=30),
    )
  rank, world_size = distributed_training.rank(), distributed_training.world_size()
  compilation = {
    "individual_torch_compile": os.environ.get("TORCH_COMPILE_DISABLE", "0") != "1",
    "optimizer_capture": False,
  }
  if torch.device(device).type == "cuda":
    compilation = distributed_training.configure_compilation()
  distributed_training.install_global_return_sampler()

  output = Path(output).expanduser()
  metrics_path = Path(str(output) + ".metrics.json")
  best_path = output.with_name(output.stem + "_best.pt")
  wm_output = output.with_name("world_model.pt")
  same_resume = resume is not None and Path(resume).expanduser().resolve() == output.resolve()
  if not force and not same_resume and (output.exists() or metrics_path.exists()):
    raise FileExistsError(output)
  if min(steps, batch_size, num_batches, save_interval, history_length, trajectory_length,
         num_envs, wm_batch_size, wm_num_batches, replay_capacity) < 1:
    raise ValueError("Training steps, batch sizes and save interval must be positive")
  if horizon < 1:
    raise ValueError("Policy horizon must be positive")
  if (isinstance(action_chunk, bool)
      or not isinstance(action_chunk, (int, np.integer))
      or not 1 <= action_chunk <= horizon):
    raise ValueError("action_chunk must be an integer between 1 and the policy horizon")
  dropout_config = {
    "warmup_steps": joint_goal_dropout_warmup_steps,
    "ramp_steps": joint_goal_dropout_ramp_steps,
    "max_probability": joint_goal_dropout_max,
  }
  joint_goal_dropout_probability(0, **dropout_config)
  wm_horizon = min(8, horizon + 1) if wm_horizon is None else int(wm_horizon)
  if not 2 <= wm_horizon <= horizon + 1:
    raise ValueError("WM horizon must contain between 2 and horizon+1 states")
  data = load_dataset(dataset_path, robot_config=robot_config)
  info = metadata(data)
  if robot_config is not None:
    from omnik.ik_gen.kinematics import RobotModel
    robot = RobotModel(robot_config)
    if list(robot.eef_names) != info["eef_names"]:
      raise ValueError("Robot configuration differs from the dataset robot/EEFs")
    info["kinematics"] = kinematics_spec(robot)
  if "end_effectors" not in info["kinematics"]:
    raise ValueError("Exact TCP evaluation needs EEF kinematics; supply --robot-config")
  nv = data["state"].shape[-1] // 2
  action_dof_indices = _action_dof_indices(info, nv)
  action_dim = len(action_dof_indices)
  if robot_config is not None and action_dof_indices != robot.active_dofs.tolist():
    raise ValueError("Dataset action DOFs differ from robot-config active DOFs; rebuild the data")
  if data["kinematic_action"].shape[1] != action_dim:
    raise ValueError("Dataset joint goals must contain only the configured active DOFs")
  if np.asarray(data["token_context"]).shape != (len(data["state"]), 0):
    raise ValueError("Rebuild transitions without joint-answer context")
  dynamics, saved = load_world_model(world_model, device=device)
  wm_spec = saved["model_spec"]
  if (wm_spec["token_dim"] != 0 or wm_spec["action_dim"] != action_dim
      or _action_dof_indices(wm_spec, nv) != action_dof_indices
      or wm_spec["nv"] != nv or wm_spec["action_input_kind"] != KINEMATIC_ACTION_KIND
      or wm_spec.get("action_layout") != ACTION_GOAL_LAYOUT
      or wm_spec.get("action_reference") != ACTION_GOAL_REFERENCE
      or not np.isclose(wm_spec["dt"], info["dt"])
      or wm_spec["substep_coeff"] != 1.0):
    raise ValueError("World model must use this dataset and kinematic joint-goal actions")
  spec = {
    "input_kind": "eef_trajectory_and_robot_history", "nv": nv,
    "action_dim": action_dim, "action_dof_indices": action_dof_indices,
    "action_chunk": int(action_chunk),
    "eef_goal_dim": data["eef_target"].shape[1], "history_length": history_length,
    "trajectory_length": trajectory_length,
    "trajectory_layout": "next_eef_targets,valid_mask,current_robot_state",
    "latent_dim": latent_dim, "hidden_dims": list(hidden_dims),
    "latent_bc_weight": latent_bc_weight, "dt": float(info["dt"]),
    "model_fingerprint": info["model_fingerprint"],
    "command_semantics": "joint_position_goal", "action_layout": ACTION_GOAL_LAYOUT,
    "action_reference": ACTION_GOAL_REFERENCE,
    "action_scale": wm_spec["action_scale"], "action_offset": wm_spec["action_offset"],
    "kinematics": info["kinematics"],
    "training_execution": "learned_world_model_imagined_rollout",
    **_condition_signature(info),
  }
  if joint_goal_dropout:
    spec.update(
      joint_goal_dropout=True,
      input_kind="eef_trajectory_robot_history_and_optional_reference_joint_goal",
      joint_goal_layout="next_reference_joint_position_and_velocity,availability_mask",
      joint_goal_missing="zero_after_normalization_with_explicit_mask",
      latent_bc_weight=0.0,
    )
  torch.manual_seed(seed)
  rng = np.random.default_rng(seed + 1000003 * rank)
  train, heldout, split = split_by_clip(data["clip_id"], seed=seed)
  if task_rewards:
    train_windows, train_valid, train_clip_end = padded_transition_windows(data, train, horizon + 1)
    heldout_windows, heldout_valid, heldout_clip_end = padded_transition_windows(data, heldout, horizon + 1)
  else:
    train_windows = transition_windows(data, train, horizon + 1)
    heldout_windows = transition_windows(data, heldout, horizon + 1)
  tensors = {key: torch.as_tensor(data[key], dtype=torch.float32, device=device)
             for key in ["state", "next_state"]}
  trajectories, trajectory_masks = dataset_trajectory_windows(data, trajectory_length)
  tensors["trajectory"] = torch.as_tensor(trajectories, device=device)
  tensors["trajectory_mask"] = torch.as_tensor(trajectory_masks, device=device)
  histories = torch.as_tensor(_history(data, history_length), device=device)
  policy = TrajectoryPolicy(spec).to(device)
  representation = dynamics._apply_prediction.__self__
  executor = JointGoalExecutor.from_model_spec(wm_spec).to(device)
  kinematics = DifferentiableKinematics(info["kinematics"]).to(device)
  env = IKTrajectoryWorldModelEnv(dynamics, representation, kinematics,
                                  history_length=history_length, executor=executor,
                                  joint_goal_dropout=joint_goal_dropout,
                                  task_rewards=task_rewards)
  critic_input_dim = 7 * nv + 4 if task_rewards else 4 * nv
  critic_spec = {
    "input_kind": "robot_state_and_motion_goal", "input_dim": critic_input_dim,
    "hidden_dims": [256, 128], "output_dim": 1,
    "observation_layout": "current_robot_state,next_reference_robot_state",
    "terminal_goal": "next_reference_robot_state",
  }
  if task_rewards:
    critic_spec.update(
      input_kind="robot_state_motion_goal_and_reward_context",
      observation_layout="current_state,next_reference_state,previous_3_decoded_goals,prefix_pass,prefix_complete,remaining_fraction,goal_history_fraction",
    )
  critic = build_mlp(critic_input_dim, (256, 128), output_dim=1).to(device)
  cfg = ActorCriticPolicyLearnerCfg(lr=lr, batch_size=batch_size,
                                   horizon=horizon, num_batches=num_batches)
  learner = ActorCriticPolicyLearner(policy, critic, env, cfg, device=device)
  wm_cfg = WorldModelLearnerCfg(lr=lr, batch_size=wm_batch_size,
                               horizon=wm_horizon, num_batches=wm_num_batches)
  wm_learner = WorldModelLearner(dynamics, representation, wm_cfg, device=device)
  # The upstream motion library caches reference body poses. Match that once
  # here instead of recomputing FK for B x (horizon+2) targets every update.
  reference_bodies = {}
  with torch.no_grad():
    for name in ("state", "next_state"):
      parts = [[] for _ in BODY_FIELDS]
      for chunk in tensors[name].split(2048):
        for values, value in zip(parts, env._body_state(chunk), strict=True):
          values.append(value)
      reference_bodies[name] = TensorDict(
        {key: torch.cat(values, 0) for key, values in zip(BODY_FIELDS, parts, strict=True)},
        batch_size=[len(tensors[name])], device=device)
  train_window_tensor = torch.as_tensor(train_windows, dtype=torch.long, device=device)
  timeline_rows = transition_windows(data, train, 1)[:, 0]
  candidates = np.asarray(data.get("candidate_id", np.zeros(len(data["state"]), dtype=int)))
  timeline_keys = [(str(data["clip_id"][row]), int(candidates[row]),
                    int(data["transition_index"][row])) for row in timeline_rows]
  timeline_lookup = {key: frame for frame, key in enumerate(timeline_keys)}
  next_frames = [timeline_lookup.get((source, candidate, frame + 1), -1)
                 for source, candidate, frame in timeline_keys]
  timeline = torch.as_tensor(timeline_rows, dtype=torch.long, device=device)
  following = torch.as_tensor(next_frames, dtype=torch.long, device=device)
  collector_path_options = {}
  if task_rewards:
    train_valid_tensor = torch.as_tensor(train_valid, dtype=torch.bool, device=device)
    train_clip_end_tensor = torch.as_tensor(train_clip_end, dtype=torch.bool, device=device)
    groups = {}
    for frame, (source, candidate, _) in enumerate(timeline_keys):
      groups.setdefault((source, candidate), []).append(frame)
    starts = np.zeros(len(timeline_rows), dtype=bool)
    remaining = np.zeros(len(timeline_rows), dtype=np.int64)
    totals = np.zeros(len(timeline_rows), dtype=np.int64)
    start_frames = np.zeros(len(timeline_rows), dtype=np.int64)
    for frames in groups.values():
      first_frame = frames[0]
      indices = np.asarray(data["transition_index"])[timeline_rows[frames]]
      if not np.array_equal(indices, np.arange(len(frames))):
        raise ValueError("Task path rewards require complete, contiguous source paths starting at transition zero")
      encoded = np.asarray(data["eef_target"])[timeline_rows[frames]].reshape(len(frames), -1, 11)
      starts[first_frame] = bool((encoded[..., 9:11] > 0).any())
      remaining[frames] = np.arange(len(frames), 0, -1)
      totals[frames] = len(frames)
      start_frames[frames] = first_frame
    collector_path_options = {
      "path_starts": torch.as_tensor(starts, device=device),
      "episode_remaining_steps": torch.as_tensor(remaining, device=device),
      "episode_total_steps": torch.as_tensor(totals, device=device),
      "episode_start_frames": torch.as_tensor(start_frames, device=device),
    }
  torch.manual_seed(seed + 1000003 * rank)
  collector = IKPolicyCollector(policy, executor, kinematics, tensors, histories,
    train_window_tensor, reference_bodies, timeline=timeline, following=following,
    body_state=env._body_state,
    num_envs=num_envs, buffer_size=replay_capacity,
    dt=representation.dt, action_noise=cfg.noise, termination_softness=env.termination_softness,
    joint_goal_dropout=joint_goal_dropout, task_rewards=task_rewards,
    **collector_path_options)
  replay = collector.replay
  optimizers = [*learner.actor_optimizers, *learner.critic_optimizers, *wm_learner.optimizers]
  reward_path = Path(reward_module.__file__)
  provenance = {"dataset_sha256": _sha256(dataset_path),
                "world_model_sha256": _sha256(world_model),
                "reward_sha256": _sha256(reward_path)}
  if task_rewards:
    provenance["task_reward_sha256"] = _sha256(task_reward_module.__file__)
  training_config = {
    "learner": asdict(cfg), "learner_type": "ActorCriticPolicyLearner",
    "critic": critic_spec, "world_model_learner": asdict(wm_cfg),
    "execution": spec["training_execution"], "replay_capacity": replay_capacity,
    "replay_layout": "original_per_environment_time_ring", "seed": seed,
    "collection_steps_per_iteration": 1, "num_envs_per_rank": num_envs,
    "action_chunk": int(action_chunk),
    "action_chunk_execution": "predict_K_goals_then_execute_one_per_physical_control_step",
    "replay_ratio": replay_ratio, "step_unit": "physical_control_step",
    "network_precision": "cuda_bf16_autocast_fp32_parameters_and_outputs",
    "sampling_mode": "return", "return_sampler": asdict(collector.sampler.cfg),
    "collection_slot_mix": {"motion": .5, "trajectory": .5},
    "motion_branch_privileged_training_only": True,
    "reset_timeline": "complete_train_trajectories",
    "actor_start_sampling": "online_replay_frames_with_unpadded_future_goal_window",
    "return_sampler_bin_seconds": 0.2,
    "compilation": compilation,
    "resume_semantics": "restore_models_optimizers_normalizers_sampler_rng_rebuild_environment_replay",
    "distributed": {"world_size": world_size, "batch_size_per_rank": batch_size,
                    "global_batch_size": batch_size * world_size},
    "evaluation": {"position_tolerance_m": 0.02, "orientation_tolerance_deg": 3.0,
                   "input": "eef_only", "split": "complete_heldout_source_paths"},
  }
  if task_rewards:
    training_config.update(
      task_rewards=dict(TASK_REWARD_CONFIG),
      actor_start_sampling="online_replay_frames_with_masked_terminal_padding",
      reset_timeline="return_sampler_selected_complete_path_start",
      complete_path_prefix="actual_collected_execution_no_reference_prefix_substitution",
    )
  if joint_goal_dropout:
    training_config.update(
      collection_slot_mix={"trajectory": 1.0},
      motion_branch_privileged_training_only=False,
      joint_goal_dropout={
        **dropout_config, "unit": "physical_control_step",
        "granularity": "entire_reference_joint_goal_per_collection_episode_and_bptt_rollout",
        "eef_always_present": True, "measured_state_always_present": True,
        "evaluation_reference_joint_goal": None,
      },
    )
  start_step, wm_update_steps, learner_updates = 0, 0, 0
  best_state = {"step": None, "rank": None, "metrics": None}
  if resume is not None:
    checkpoint = torch.load(Path(resume).expanduser(), map_location=device, weights_only=True)
    # Resume compatible models without file/hash provenance validation.
    current_spec = {key: value for key, value in spec.items() if key != "model_fingerprint"}
    previous_spec = {key: value for key, value in checkpoint["spec"].items()
                     if key != "model_fingerprint"}
    if previous_spec != current_spec:
      raise ValueError("Resume checkpoint model configuration differs")
    resume_config = dict(training_config)
    # Precision and replay scheduling can change while restoring model/optimizer
    # state. Keep all architecture, batch, dataset layout and execution checks.
    resume_config["replay_ratio"] = checkpoint["training_config"]["replay_ratio"]
    if "network_precision" in checkpoint["training_config"]:
      resume_config["network_precision"] = checkpoint["training_config"]["network_precision"]
    else:
      resume_config.pop("network_precision")
    if task_rewards:
      # Reward changes are intentional during fine-tuning.
      resume_config["task_rewards"] = checkpoint["training_config"]["task_rewards"]
    if joint_goal_dropout:
      # The curriculum may change on resume; every other setting stays exact.
      previous_dropout = checkpoint["training_config"]["joint_goal_dropout"]
      resume_config["joint_goal_dropout"] = {
        **training_config["joint_goal_dropout"],
        **{key: previous_dropout[key] for key in dropout_config},
      }
    if checkpoint["training_config"] != resume_config:
      raise ValueError("Resume training configuration differs")
    policy.load_state_dict(checkpoint["state_dict"], strict=True)
    critic.load_state_dict(checkpoint["critic_state_dict"], strict=True)
    dynamics.load_state_dict(checkpoint["world_model_state_dict"], strict=True)
    local_checkpoint = checkpoint
    if world_size > 1:
      local_state = checkpoint["distributed_rank_states"][rank]
      local_checkpoint = {**checkpoint, "training_state": local_state["training_state"]}
    best_state = checkpoint["best_state"]
    collector.load_sampler_state_dict(checkpoint["return_sampler_state_dict"])
    wm_update_steps = int(checkpoint["wm_update_steps"])
    learner_updates = int(checkpoint["learner_updates"])
    start_step = _restore_training_state(local_checkpoint, optimizers, rng)
    if rank == 0:
      print(json.dumps({"stage": "policy_resume", "start_step": start_step,
        "hash_validation": False, "task_rewards": dict(TASK_REWARD_CONFIG) if task_rewards else None}),
        flush=True)
    if steps < start_step:
      raise ValueError("--steps is the total target and is below the resumed step")
    if joint_goal_dropout and rank == 0:
      previous_schedule = {key: previous_dropout[key] for key in dropout_config}
      if previous_schedule != dropout_config:
        print(json.dumps({"stage": "joint_goal_dropout_resume", "start_step": start_step,
          "previous_schedule": previous_schedule, "new_schedule": dropout_config,
          "unit": "physical_control_step"}), flush=True)
  if joint_goal_dropout:
    # Resumption rebuilds collection episodes. Start them at the restored
    # curriculum stage rather than briefly reverting to fully visible goals.
    collector.set_joint_goal_dropout_probability(
      joint_goal_dropout_probability(start_step, **dropout_config))
    collector.joint_goal_mask = collector.sample_joint_goal_mask(num_envs)

  def start_batch(windows, count, *, online=None):
    if online is None:
      choices = rng.choice(len(windows), size=count, replace=True)
      rows = torch.as_tensor(windows[choices],
                             dtype=torch.long, device=device)
      first = rows[:, 0]
      state, history = tensors["state"][first], histories[first]
      previous = collector._state_action(state)
    else:
      frame, history = online
      rows = train_window_tensor[collector.actor_window_by_frame[frame["motion_time"]]]
      first = rows[:, 0]
      state, previous = frame["state"], frame["prev_action"]
    masks = tensors["trajectory_mask"][rows]
    bodies = torch.cat([reference_bodies["state"][first][:, None],
                        reference_bodies["next_state"][rows]], dim=1)
    start = TensorDict({
      "state": state, "history": history,
      "reference_state": torch.cat([tensors["state"][first, None], tensors["next_state"][rows]], dim=1),
      "reference_bodies": bodies,
      "trajectory": tensors["trajectory"][rows], "trajectory_mask": masks,
      "prev_action": previous,
    }, batch_size=[count], device=device)
    if joint_goal_dropout:
      start["joint_goal_mask"] = (state.new_zeros((count, 1)) if online is None
                                  else frame["joint_goal_mask"])
    if task_rewards:
      if online is None:
        valid = train_valid if windows is train_windows else heldout_valid
        ends = train_clip_end if windows is train_windows else heldout_clip_end
        start["transition_valid"] = torch.as_tensor(valid[choices], dtype=torch.bool, device=device)
        start["clip_end"] = torch.as_tensor(ends[choices], dtype=torch.bool, device=device)
        start["prefix_all_pass"] = torch.ones(count, dtype=torch.bool, device=device)
        # Artificial mid-path starts have no actual executed prefix to certify.
        start["prefix_complete"] = torch.zeros(count, dtype=torch.bool, device=device)
        start["prefix_first_failure"] = torch.full((count,), -1, dtype=torch.long, device=device)
        start["prev_goal_positions"] = state.new_zeros((count, 3, nv))
        start["goal_history_count"] = torch.zeros(count, dtype=torch.long, device=device)
        available_steps = start["transition_valid"].sum(-1)
        start["episode_remaining_steps"] = available_steps
        start["episode_total_steps"] = available_steps
      else:
        window_indices = collector.actor_window_by_frame[frame["motion_time"]]
        start["transition_valid"] = train_valid_tensor[window_indices]
        start["clip_end"] = train_clip_end_tensor[window_indices]
        for key in ("prefix_all_pass", "prefix_complete", "prefix_first_failure",
                    "prev_goal_positions", "goal_history_count",
                    "episode_remaining_steps", "episode_total_steps"):
          start[key] = frame[key]
    return start

  @torch.no_grad()
  def refresh_normalization(fresh):
    # rsl-rl's normalizers already synchronize sufficient statistics over ranks.
    wm_learner.update_normalization(fresh["state"], fresh["action"])
    policy.actor.train()
    policy.actor.update_normalization(fresh["actor_inputs"])

  def cpu_state(module):
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}

  def direct_evaluation():
    # Evaluation has its own complete heldout paths and must not perturb any
    # training RNG, normalization statistics, or actor task routing.
    state = _training_state(0, rng)
    try:
      rows = heldout if len(heldout) else train
      metrics = evaluate_direct_policy(policy, kinematics, executor, data, rows,
        batch_size=min(batch_size, 128), trajectory_windows=trajectories,
        trajectory_masks=trajectory_masks)
      metrics["split"] = "heldout" if len(heldout) else "train_no_heldout_available"
      return metrics
    finally:
      torch.set_rng_state(state["torch_rng_state"].cpu())
      if state["cuda_rng_state_all"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng_state_all"]])
      rng.bit_generator.state = state["numpy_rng_state"]

  def save_checkpoint(completed_step, metrics, training_state=None):
    nonlocal last_saved_updates
    last_saved_updates = learner_updates
    local_state = {
      "training_state": _training_state(completed_step, rng) if training_state is None else training_state,
    }
    rank_states = None
    if world_size > 1:
      rank_states = [None] * world_size
      torch.distributed.all_gather_object(rank_states, local_state)
      if rank != 0:
        torch.distributed.barrier()
        return metrics
    direct = direct_evaluation()
    evaluation_rank = list(checkpoint_rank(direct))
    improved = best_state["rank"] is None or tuple(evaluation_rank) > tuple(best_state["rank"])
    if improved:
      best_state.update(step=completed_step, rank=evaluation_rank, metrics=direct)
    metrics = {**metrics, "direct_eef_eval": direct, "best_step": best_state["step"],
               "wm_update_steps": wm_update_steps, "learner_updates": learner_updates,
               "physical_control_step": completed_step, "step_unit": "physical_control_step",
               "elapsed_s": time.monotonic() - started,
               "replay_transitions": replay.num_transitions * num_envs}
    if joint_goal_dropout:
      metrics["joint_goal_dropout_probability"] = joint_goal_dropout_probability(
        completed_step, **dropout_config)
    checkpoint = {
      "format": "omniik-trajectory-joint-goal-policy-v2", "spec": spec,
      "state_dict": cpu_state(policy), "critic_spec": critic_spec,
      "critic_state_dict": cpu_state(critic), "world_model_state_dict": cpu_state(dynamics),
      "optimizer_state_dicts": [optimizer.state_dict() for optimizer in optimizers],
      "optimizer_groups": {"actor": len(learner.actor_optimizers),
        "critic": len(learner.critic_optimizers), "world_model": len(wm_learner.optimizers)},
      "learner_cfg": asdict(cfg), "world_model_spec": wm_spec,
      "world_model_learner_cfg": asdict(wm_cfg),
      "return_sampler_state_dict": collector.sampler_state_dict(),
      "learner_updates": learner_updates, "wm_update_steps": wm_update_steps,
      "best_state": dict(best_state), "metrics": metrics, "provenance": provenance,
      "training_config": training_config,
      "training_state": local_state["training_state"],
    }
    if rank_states is not None:
      checkpoint["distributed_rank_states"] = rank_states
    _save_checkpoint(output, checkpoint, force=True)
    if improved:
      _save_checkpoint(best_path, checkpoint, force=True)
    # The complete resumable training state lives in the policy checkpoint.
    # Export a paired inference WM without stale offline optimizer/RNG fields.
    refreshed_wm = {
      "format": saved["format"], "model_spec": wm_spec,
      "state_dict": cpu_state(dynamics), "provenance": saved["provenance"],
      "metrics": {"steps": completed_step, "stage": "online_policy_execution_refresh",
                  "source": "canonical_kinematic_joint_goal_executor", "physical_dynamics": False},
      "online_training": {"policy_checkpoint": str(output), "wm_update_steps": wm_update_steps,
                          "resume_from_policy_checkpoint": True},
    }
    _atomic_write(wm_output, lambda stream: torch.save(refreshed_wm, stream))
    _atomic_write(metrics_path, lambda stream: stream.write(json.dumps(metrics, indent=2).encode("utf-8")))
    evaluation_path = output.parent / "evaluations" / f"step_{completed_step:09d}.json"
    _atomic_write(evaluation_path, lambda stream: stream.write(json.dumps(direct, indent=2).encode("utf-8")))
    if world_size > 1:
      torch.distributed.barrier()
    return metrics

  final_update = {} if resume is None else checkpoint["metrics"].get("final_update", {})
  reported_update = final_update
  should_train = Ratio(num_envs / wm_cfg.num_batches / wm_cfg.batch_size
                       / wm_cfg.horizon * replay_ratio)
  if start_step:
    should_train(start_step - 1)
  started = time.monotonic()
  last_saved_updates = -1
  if rank == 0:
    print(json.dumps({"stage": "policy_started", "world_size": world_size,
      "robot_nv": nv, "action_dim": action_dim, "action_dof_indices": action_dof_indices,
      "action_chunk": int(action_chunk),
      "batch_size_per_rank": batch_size, "global_batch_size": batch_size * world_size,
      "num_envs_per_rank": num_envs, "global_num_envs": num_envs * world_size,
      "wm_batch_size_per_rank": wm_batch_size, "wm_num_batches": wm_num_batches,
      "learner_events_per_control_step": should_train._ratio, "compilation": compilation,
      "network_precision": training_config["network_precision"],
      "step_unit": "physical_control_step", "start_step": start_step,
      "learner_updates": learner_updates, "target_steps": steps, "device": str(device)}), flush=True)
    if joint_goal_dropout:
      print(json.dumps({"stage": "joint_goal_dropout_config", **training_config["joint_goal_dropout"]}),
            flush=True)
    if task_rewards:
      print(json.dumps({"stage": "task_reward_config", **TASK_REWARD_CONFIG}), flush=True)
  for step in range(start_step, steps):
    if joint_goal_dropout:
      collector.set_joint_goal_dropout_probability(
        joint_goal_dropout_probability(step, **dropout_config))
    fresh = collector.step()
    refresh_normalization(fresh)
    for _ in range(should_train(step)):
      if replay.num_transitions < wm_horizon:
        continue
      try:
        wm_batches = [collector.wm_batch(wm_batch_size, wm_horizon)
                      for _ in range(wm_num_batches)]
        actor_starts = [start_batch(train_windows, batch_size,
          online=collector.actor_frames(batch_size, history_length)) for _ in range(num_batches)]
        available = True
      except RuntimeError as error:
        if "no valid sequences" not in str(error) and "no eligible current frames" not in str(error):
          raise
        available = False
      flag = torch.tensor(int(available), device=device)
      if world_size > 1:
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
      if not flag.item():
        continue
      wm_stats = {key: value.detach().clone() for key, value in wm_learner.update(wm_batches).items()}
      wm_update_steps += wm_num_batches
      final_update = learner.update(actor_starts)
      learner_updates += 1
      final_update = {**final_update, **{f"WM/{key}": value for key, value in wm_stats.items()}}
      if task_rewards:
        final_update.update({f"Collection/task_{key}": value.detach()
                             for key, value in fresh["task_reward_stats"].items()})
      finite = torch.stack([torch.isfinite(value).all() for value in final_update.values()]).all().int()
      if world_size > 1:
        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
      if not finite.item():
        print(json.dumps({"stage": "nonfinite_metrics", "rank": rank,
          "physical_control_step": step + 1,
          "metrics": {key: value.detach().cpu().tolist()
                      for key, value in final_update.items()
                      if not bool(torch.isfinite(value).all().item())}}), flush=True)
        diagnostic_batches = {"fresh": fresh}
        diagnostic_batches.update({f"actor_start_{index}": value
                                   for index, value in enumerate(actor_starts)})
        diagnostic_batches.update({f"wm_batch_{index}": value
                                   for index, value in enumerate(wm_batches)})
        print(json.dumps(_nonfinite_training_diagnostic(
          rank, step + 1, final_update, learner, diagnostic_batches)), flush=True)
        raise FloatingPointError("Nonfinite learner metrics on at least one rank")
    save_due = ((step + 1) % save_interval == 0 or step + 1 == steps
                or (learner_updates == 1 and last_saved_updates != learner_updates))
    log_due = (step + 1) % 100 == 0
    if learner_updates and (log_due or save_due):
      reported_update = distributed_training.mean_stats(final_update)
    if save_due:
      if not learner_updates:
        continue
      progress = {"steps": step + 1, "target_steps": steps, "status": "running",
                  "final_update": {key: float(value) for key, value in reported_update.items()}}
      progress = save_checkpoint(step + 1, progress)
      if rank == 0:
        print(json.dumps({"stage": "policy", **progress}), flush=True)
    elif rank == 0 and log_due:
      print(json.dumps({"stage": "policy_progress", "steps": step + 1,
        "physical_control_step": step + 1, "learner_updates": learner_updates,
        "wm_update_steps": wm_update_steps, "elapsed_s": time.monotonic() - started,
        "step_unit": "physical_control_step", "target_steps": steps,
        **({"joint_goal_dropout_probability": joint_goal_dropout_probability(
          step + 1, **dropout_config)} if joint_goal_dropout else {}),
        "final_update": {key: float(value) for key, value in reported_update.items()}}), flush=True)
  final_training_state = _training_state(steps, rng)
  policy.eval()
  policy.actor.set_slot_mix({"trajectory": 1.0} if joint_goal_dropout
                            else {"motion": 0.0, "trajectory": 1.0})

  def evaluate(windows):
    if not len(windows):
      return None
    with torch.no_grad():
      obs = env.reset(start_batch(windows, min(batch_size, len(windows))))
      rewards, positions, velocities, valid_frames = [], [], [], []
      action_plan = None
      for frame in range(horizon):
        valid = (env.transition_valid[:, frame] & ~env.episode_finished
                 if task_rewards else torch.ones(obs.batch_size[0], dtype=torch.bool, device=device))
        if frame % policy.action_chunk == 0:
          action_plan = policy(obs)
        action = action_plan if policy.action_chunk == 1 else action_plan[:, frame % policy.action_chunk]
        obs, reward, _ = env.step(action)
        error = env.rep_state - env.reference_state[:, frame + 1]
        rewards.append(reward)
        positions.append(torch.where(valid[:, None], error[:, :nv].square(), 0))
        velocities.append(torch.where(valid[:, None], error[:, nv:].square(), 0))
        valid_frames.append(valid)
      valid_count = torch.stack(valid_frames).sum().clamp(min=1)
      return {"return": float(torch.stack(rewards).sum(0).mean()),
              "reward_per_second": float(torch.stack(rewards).sum() / valid_count / representation.dt),
              "position_rmse": float((torch.stack(positions).sum() / (valid_count * nv)).sqrt()),
              "velocity_rmse": float((torch.stack(velocities).sum() / (valid_count * nv)).sqrt())}

  metrics = {
    "backend": "omnik.models.MultiEncoderAE",
    "method": "original_actor_critic_online_world_model_imagination",
    "learner": "omnik.learners.policy_learner.ActorCriticPolicyLearner",
    "steps": steps, "resumed_from_step": start_step, "steps_this_run": steps - start_step,
    "status": "completed", "horizon": horizon, "num_batches": num_batches,
    "gamma": cfg.gamma, "gae_lambda": cfg.lam, "critic": critic_spec,
    "train_windows": len(train_windows), "heldout_windows": len(heldout_windows),
    "final_update": {key: float(value) for key, value in reported_update.items()},
    "train_rollout": evaluate(train_windows), "heldout_rollout": evaluate(heldout_windows),
    "world_model_frozen": False, "world_model_frozen_during_actor_update": True,
    "execution": spec["training_execution"], "split": split,
    "command_semantics": spec["command_semantics"], "input_kind": spec["input_kind"],
    "trajectory_length": trajectory_length, "joint_answer_context": bool(joint_goal_dropout),
    "action_chunk": int(action_chunk),
  }
  if joint_goal_dropout:
    metrics["evaluation_joint_answer_context"] = False
  return save_checkpoint(steps, metrics, final_training_state)

def load_inverse_policy(path, *, device="cpu"):
  saved = torch.load(path, map_location="cpu", weights_only=True)
  if (
    saved.get("format") != "omniik-trajectory-joint-goal-policy-v2"
    or saved.get("spec", {}).get("command_semantics") != "joint_position_goal"
    or saved.get("spec", {}).get("action_layout") != ACTION_GOAL_LAYOUT
  ):
    raise ValueError(
      "This controller requires a newly trained trajectory joint-position-goal checkpoint"
    )
  model = TrajectoryPolicy(saved["spec"]).to(device)
  model.load_state_dict(saved["state_dict"], strict=True)
  model.actor.set_slot_mix({"trajectory": 1.0})
  return model.eval(), saved
