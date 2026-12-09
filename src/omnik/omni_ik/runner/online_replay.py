"""One-control-step collection backed by SuperMimic's per-environment replay."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat
from tensordict import TensorDict

from omnik.replay_buffer import FieldSpec, ReplayBuffer
from omnik.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from omnik.utils.tracking_reward import tracking_reward

from omnik.omni_ik.env.kinematics import _rotate
from omnik.omni_ik.data.trajectory import trajectory_goal
from omnik.omni_ik.world_model.world_model import _quat_product

BODY_FIELDS = ("root", "pos", "quat", "linvel", "angvel")


def eef_poses_from_bodies(kinematics, body_state, body_indices):
  """Apply exact TCP offsets to already-computed world body transforms."""
  positions, quaternions = body_state[1:3]
  position = positions[..., body_indices, :]
  quaternion = quaternions[..., body_indices, :]
  position = position + _rotate(quaternion, kinematics.eef_position.expand_as(position))
  quaternion = _quat_product(
    quaternion, kinematics.eef_quaternion.to(quaternion).expand_as(quaternion)
  )
  return torch.cat([position, quaternion], dim=-1)


class IKPolicyCollector:
  """Advance persistent motion/EEF training slots one frame at a time.

  Collection traverses source/candidate trajectories. Task-reward runs include
  actor starts in short tails and retain facts about the actually executed
  prefix, rather than treating a short actor rollout as an entire trajectory.
  """

  def __init__(self, policy, executor, kinematics, tensors, histories, windows,
               reference_bodies, *, timeline, following, body_state, num_envs,
               buffer_size, dt, action_noise=.1, termination_softness=.05,
               joint_goal_dropout=False, task_rewards=False, path_starts=None,
               episode_remaining_steps=None, episode_total_steps=None,
               episode_start_frames=None):
    self.policy, self.executor, self.kinematics = policy, executor, kinematics
    self.tensors, self.histories, self.windows = tensors, histories, windows
    self.timeline, self.following = timeline, following
    self.reference_bodies = reference_bodies
    self._body_state = body_state
    self.num_envs, self.dt = int(num_envs), float(dt)
    self.termination_softness = termination_softness
    self.action_noise = float(action_noise)
    self.device = tensors["state"].device
    self.joint_goal_dropout = bool(joint_goal_dropout)
    self.task_rewards = bool(task_rewards)
    # Keep this tensor's identity stable so captured collection/learner graphs
    # observe probability updates without a new graph or a CPU scalar read.
    self.joint_goal_dropout_probability = torch.zeros((), device=self.device)
    nv = tensors["state"].shape[-1] // 2
    action_dim = self.executor.action_dim
    self.action_chunk = int(getattr(policy, "action_chunk", 1))
    if self.action_chunk < 1:
      raise ValueError("action_chunk must be positive")
    if self.action_chunk > 1:
      self._action_chunk = tensors["state"].new_zeros(
        (self.num_envs, self.action_chunk, action_dim))
      self._chunk_position = torch.full(
        (self.num_envs,), self.action_chunk, dtype=torch.long, device=self.device)
      self._environment_indices = torch.arange(self.num_envs, device=self.device)
    schema = {
      "state": FieldSpec(2 * nv), "action": FieldSpec(action_dim),
      "prev_action": FieldSpec(action_dim), "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool), "truncated": FieldSpec(dtype=torch.bool),
      "actor_eligible": FieldSpec(dtype=torch.bool),
    }
    if self.task_rewards:
      from omnik.omni_ik.env.task_rewards import compute_task_reward, maximum_step_reward

      if any(value is None for value in
             (path_starts, episode_remaining_steps, episode_total_steps, episode_start_frames)):
        raise ValueError("Task rewards require true path starts and episode lengths")
      self._task_reward = compute_task_reward
      self.path_starts = torch.as_tensor(path_starts, dtype=torch.bool, device=self.device)
      self.episode_remaining_steps = torch.as_tensor(
        episode_remaining_steps, dtype=torch.long, device=self.device)
      self.episode_total_steps = torch.as_tensor(
        episode_total_steps, dtype=torch.long, device=self.device)
      self.episode_start_frames = torch.as_tensor(
        episode_start_frames, dtype=torch.long, device=self.device)
      if any(value.shape != timeline.shape for value in
             (self.path_starts, self.episode_remaining_steps, self.episode_total_steps,
              self.episode_start_frames)):
        raise ValueError("Task reward path metadata must align with the collection timeline")
      self._eef_body_indices = tuple(
        kinematics.body_order.index(body) for body in kinematics.eef_body_ids
      )
      schema.update({
        "prefix_all_pass": FieldSpec(dtype=torch.bool),
        "prefix_complete": FieldSpec(dtype=torch.bool),
        "prefix_first_failure": FieldSpec(dtype=torch.long),
        "prev_goal_positions": FieldSpec(3 * nv),
        "goal_history_count": FieldSpec(dtype=torch.long),
      })
    self.replay = ReplayBuffer(schema, int(buffer_size), self.num_envs, device=self.device)
    row_to_window = torch.full((len(tensors["state"]),), -1, dtype=torch.long, device=self.device)
    row_to_window[windows[:, 0]] = torch.arange(len(windows), device=self.device)
    self.actor_window_by_frame = row_to_window[timeline]
    bins = int(len(timeline) // (.2 / self.dt)) + 1
    max_step_reward = maximum_step_reward(self.dt) if self.task_rewards else 5.0 * self.dt
    self.sampler = ReturnSampler(ReturnSamplerCfg(), bins, len(timeline), self.num_envs,
                                 max_step_reward=max_step_reward, device=self.device)
    self.reset_distribution = torch.full((bins,), 1 / bins, device=self.device)
    self.motion_time = self._reset_frames()
    rows = self.timeline[self.motion_time]
    self.state = tensors["state"][rows].clone()
    self.history = histories[rows].clone()
    self.prev_action = self._state_action(self.state)
    if self.task_rewards:
      self.prev_goal_positions = self.state.new_zeros((self.num_envs, 3, nv))
      self.goal_history_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
      self.prefix_all_pass = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
      self.prefix_complete = self.path_starts[self.motion_time].clone()
      self.prefix_first_failure = torch.full(
        (self.num_envs,), -1, dtype=torch.long, device=self.device)
    if self.joint_goal_dropout:
      self.joint_goal_mask = self.sample_joint_goal_mask(self.num_envs)

  def _state_action(self, state):
    nv = state.shape[-1] // 2
    return self.executor.encode(state[..., :nv])

  def set_reset_distribution(self, weights):
    self.reset_distribution = weights

  def set_joint_goal_dropout_probability(self, probability):
    """Update joint-reference dropout without replacing the device tensor."""
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
      raise ValueError("Joint-goal dropout probability must be between zero and one")
    self.joint_goal_dropout_probability.fill_(probability)

  def sample_joint_goal_mask(self, batch_size):
    """Return [B,1] availability of the complete privileged joint goal."""
    available = (
      torch.rand(batch_size, device=self.device)
      >= self.joint_goal_dropout_probability
    )
    return available[:, None].to(self.tensors["state"].dtype)

  def _reset_frames(self):
    # Match mjlab MotionCommand's bin -> uniformly sampled frame conversion.
    bins = torch.multinomial(self.reset_distribution, self.num_envs, replacement=True)
    lo = bins * len(self.timeline) // self.sampler.bin_count
    span = (((bins + 1) * len(self.timeline) // self.sampler.bin_count) - lo).clamp(min=1)
    frames = (lo + (torch.rand(self.num_envs, device=self.device) * span).long()).clamp(max=len(self.timeline) - 1)
    # Keep the original return sampler's choice of source/candidate, but begin
    # new task-reward episodes at the real path head. Actor replay still draws
    # arbitrary actually-executed states, including trajectory tails.
    return self.episode_start_frames[frames] if self.task_rewards else frames

  @torch.no_grad()
  def step(self):
    frames = self.motion_time.clone()
    rows = self.timeline[frames]
    state, history, previous = self.state, self.history, self.prev_action
    observation = TensorDict({
      "history": history, "goal_motion": self.tensors["next_state"][rows],
      "goal_trajectory": trajectory_goal(self.tensors["trajectory"][rows],
        self.tensors["trajectory_mask"][rows], state),
    }, batch_size=[self.num_envs], device=self.device)
    if self.joint_goal_dropout:
      observation["joint_goal_mask"] = self.joint_goal_mask
    # Keep both goal tensors intact. The explicit availability mask represents
    # a missing joint reference; EEF trajectory inputs remain available.
    if self.action_chunk == 1:
      action = self.policy(observation).float()
    else:
      refresh = self._chunk_position >= self.action_chunk
      if bool(refresh.any()):
        prediction = self.policy(observation).float()
        self._action_chunk = torch.where(
          refresh[:, None, None], prediction, self._action_chunk)
        self._chunk_position = torch.where(
          refresh, torch.zeros_like(self._chunk_position), self._chunk_position)
      action = self._action_chunk[self._environment_indices, self._chunk_position]
    action = action + torch.randn_like(action) * self.action_noise
    reached = self.executor(state, action)
    actual = self._body_state(reached)
    target = tuple(self.reference_bodies["next_state"][key][rows] for key in BODY_FIELDS)
    root, pos, quat, linvel, angvel = actual
    target_root, target_pos, target_quat, target_linvel, target_angvel = target
    reward = tracking_reward(root, pos, matrix_from_quat(quat), linvel, angvel, reached,
      action, previous, target_pos, target_quat, target_linvel, target_angvel,
      self.kinematics.soft_joint_pos_limits, self.dt)
    height_error = (target_root[..., 2] - root[..., 2]).abs()
    target_gravity_z = 2 * target_root[..., 4:6].square().sum(-1) - 1
    gravity_z = 2 * root[..., 4:6].square().sum(-1) - 1
    normalized_error = torch.maximum(height_error / .25, (target_gravity_z - gravity_z).abs() / .8)
    terminated = normalized_error > 1
    following = self.following[frames]
    clip_end = following < 0
    done = terminated | clip_end
    record = {
      "state": state, "action": action, "prev_action": previous,
      "motion_time": frames, "terminated": terminated & ~clip_end, "truncated": clip_end,
      "actor_eligible": self.actor_window_by_frame[frames] >= 0,
    }
    if self.task_rewards:
      goal_positions = self.executor.decode(action)
      task = self._task_reward(
        eef_poses_from_bodies(self.kinematics, actual, self._eef_body_indices),
        self.tensors["trajectory"][rows, 0], goal_positions,
        self.prev_goal_positions, self.goal_history_count, self.dt,
      )
      path_all_pass = self.prefix_all_pass & task["exact_pass"]
      completed = (clip_end & (self.episode_remaining_steps[frames] == 1)
                   & ~terminated & self.prefix_complete & path_all_pass)
      terminal_bonus = completed.to(reward.dtype)
      base_reward = reward
      reward = reward + task["dense_reward"] + terminal_bonus
      first_failure = torch.where(
        (self.prefix_first_failure < 0) & ~task["exact_pass"],
        self.episode_total_steps[frames] - self.episode_remaining_steps[frames],
        self.prefix_first_failure,
      )
      record.update({
        "prefix_all_pass": self.prefix_all_pass,
        "prefix_complete": self.prefix_complete,
        "prefix_first_failure": self.prefix_first_failure,
        # Store issued goals, not states from the reference motion library.
        "prev_goal_positions": self.prev_goal_positions.flatten(start_dim=1),
        "goal_history_count": self.goal_history_count,
      })
    self.replay.insert(TensorDict(record, batch_size=[self.num_envs], device=self.device))
    weights = self.sampler.record(frames, reward, terminated & ~clip_end, clip_end,
                                  torch.zeros_like(done))
    if weights is not None:
      self.set_reset_distribution(weights)
    reset_frames = self._reset_frames()
    next_frames = torch.where(done, reset_frames, following)
    reset_rows = self.timeline[next_frames]
    next_state = torch.where(done[:, None], self.tensors["state"][reset_rows], reached)
    next_history = torch.cat([history[:, 1:], reached[:, None]], dim=1)
    self.state = next_state
    self.history = torch.where(done[:, None, None], self.histories[reset_rows], next_history)
    self.prev_action = torch.where(done[:, None], self._state_action(next_state), action)
    self.motion_time = next_frames
    if self.action_chunk > 1:
      # Never carry the previous episode's queued goals across a reset.
      self._chunk_position = torch.where(
        done, self.action_chunk, self._chunk_position + 1)
    if self.task_rewards:
      goal_history = torch.cat([self.prev_goal_positions[:, 1:], goal_positions[:, None]], dim=1)
      self.prev_goal_positions = torch.where(
        done[:, None, None], torch.zeros_like(goal_history), goal_history)
      self.goal_history_count = torch.where(
        done, torch.zeros_like(self.goal_history_count), (self.goal_history_count + 1).clamp(max=3))
      self.prefix_all_pass = torch.where(done, torch.ones_like(path_all_pass), path_all_pass)
      self.prefix_complete = torch.where(done, self.path_starts[next_frames], self.prefix_complete)
      self.prefix_first_failure = torch.where(
        done, torch.full_like(first_failure, -1), first_failure)
    if self.joint_goal_dropout:
      # A trajectory keeps one input contract until it ends or terminates.
      # Probability changes apply to newly reset environments only.
      self.joint_goal_mask = torch.where(
        done[:, None], self.sample_joint_goal_mask(self.num_envs), self.joint_goal_mask
      )
    fresh = {
      "state": state, "action": action, "history": history,
      "reference_state": self.tensors["next_state"][rows],
      "trajectory": self.tensors["trajectory"][rows],
      "trajectory_mask": self.tensors["trajectory_mask"][rows],
      "reward": reward, "actor_inputs": observation,
    }
    if self.task_rewards:
      fresh["task_reward_stats"] = {
        "base_tracking_reward": base_reward.mean() / self.dt,
        "tcp_reward": task["tcp_reward"].mean(),
        "jerk_reward": task["jerk_reward"].mean(),
        "frame_bonus": task["frame_bonus"].mean(),
        "path_bonus": terminal_bonus.mean(),
        "frame_pass_rate": (task["exact_pass"] & task["constrained"]).float().sum()
                           / task["constrained"].sum().clamp(min=1),
        "constrained_rate": task["constrained"].float().mean(),
        "whole_path_success_rate": completed.float().sum() / clip_end.sum().clamp(min=1),
        "prefix_complete_rate": record["prefix_complete"].float().mean(),
        "prefix_eligible_rate": (record["prefix_complete"] & record["prefix_all_pass"]).float().mean(),
        "prefix_all_pass_rate": path_all_pass.float().mean(),
        "first_failure_step": torch.where(
          first_failure >= 0, first_failure.float(), torch.zeros_like(first_failure).float()
        ).sum() / (first_failure >= 0).sum().clamp(min=1),
      }
    return fresh

  def wm_batch(self, batch_size, horizon):
    batch = self.replay.sample(horizon, batch_size).select("state", "action")
    batch["sim_ctx"] = batch["state"].new_empty((batch_size, horizon, 0))
    return batch

  def actor_frames(self, batch_size, history_length):
    history, _ = self.replay.sample_causal(history_length, batch_size, eligible_field="actor_eligible")
    frame = history[:, -1]
    if self.task_rewards:
      frame["prev_goal_positions"] = frame["prev_goal_positions"].reshape(batch_size, 3, -1)
      frame["episode_remaining_steps"] = self.episode_remaining_steps[frame["motion_time"]]
      frame["episode_total_steps"] = self.episode_total_steps[frame["motion_time"]]
    if self.joint_goal_dropout:
      # Replay retains physical collection facts; joint-goal availability is
      # resampled at today's probability instead of replaying an older stage.
      frame["joint_goal_mask"] = self.sample_joint_goal_mask(batch_size)
    return frame, history["state"]

  def sampler_state_dict(self):
    return {**{key: getattr(self.sampler, key).detach().cpu().clone()
               for key in ("value", "count", "effort")},
            "reset_distribution": self.reset_distribution.detach().cpu().clone()}

  def load_sampler_state_dict(self, state):
    for key in ("value", "count", "effort"):
      getattr(self.sampler, key).copy_(state[key].to(self.device))
    self.set_reset_distribution(state["reset_distribution"].to(self.device))
