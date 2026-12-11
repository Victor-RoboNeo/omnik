"""GPU-batched, model-free trajectory environment with exact joint-goal FK.

Every slot starts at the real default pose and executes all real target frames.
The transition and rewards intentionally run under no_grad; FlashSAC learns
through its replay/critic objective rather than backpropagating through FK.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from omnik.omni_ik.env.fk_rewards import (
  FKRewardConfig,
  complete_bonus_for_tier,
  compute_fk_reward,
  quaternion_matrix,
  target_rotation,
)


# Signed, weighted per-transition contributions, in reward_components order.
# Dense terms include dt scaling; the event bonus is never scaled by dt.
REWARD_COMPONENT_NAMES = (
  "position_tier1", "position_tier2", "position_tier3",
  "orientation_tier1", "orientation_tier2", "orientation_tier3",
  "velocity", "acceleration", "default_pose",
  "collision", "joint_limit", "invalid_action", "complete_path_bonus",
)


@torch.no_grad()
def build_fk_observation(
  state: torch.Tensor,
  eef_poses: torch.Tensor,
  future_targets: torch.Tensor,
  future_valid: torch.Tensor,
  executor,
  *,
  prefix_all_pass: torch.Tensor | None = None,
  prefix_complete_tier: torch.Tensor | None = None,
  remaining_fraction: torch.Tensor | None = None,
  collision_verified: bool = False,
  position_scale_m: float = 1.0,
  velocity_scale_rad_s: float = 1.0,
) -> torch.Tensor:
  """Shared train/inference features; never reads a reference joint solution.

  Inputs are state [B,2nv], actual EEF xyz+wxyz [B,E,7], target preview
  [B,H,E,11] (or [B,H,E*11]), and availability [B,H]. Output order is normalized
  q, qvel, current EEF xyz/rotation6d, relative future xyz/rotation6d/masks,
  remaining fraction, prefix certificate, and collision-validation availability.
  Supplying ``prefix_complete_tier`` appends its value divided by three. Omit
  it only when constructing observations for a legacy three-status checkpoint.
  """
  batch, num_eefs = eef_poses.shape[:2]
  if future_targets.ndim == 3:
    future_targets = future_targets.reshape(batch, future_targets.shape[1], num_eefs, 11)
  horizon = future_targets.shape[1]
  if future_targets.shape != (batch, horizon, num_eefs, 11):
    raise ValueError("future_targets must be [batch,horizon,EEF,11]")
  if future_valid.shape != (batch, horizon):
    raise ValueError("future_valid must be [batch,horizon]")
  position, velocity = state.split(executor.nv, -1)
  q = position.index_select(-1, executor.action_dof_indices)
  v = velocity.index_select(-1, executor.action_dof_indices)
  q = (q - executor.action_offset) / executor.action_scale
  v = v / velocity_scale_rad_s
  current_rotation = quaternion_matrix(eef_poses[..., 3:7])
  relative_rotation = current_rotation[:, None].transpose(-1, -2) @ target_rotation(future_targets)
  relative_position = (future_targets[..., :3] - eef_poses[:, None, :, :3]) / position_scale_m
  position_mask = future_targets[..., 9:10] * future_valid[:, :, None, None]
  rotation_mask = future_targets[..., 10:11] * future_valid[:, :, None, None]
  future = torch.cat([
    relative_position * position_mask,
    relative_rotation[..., :2].reshape(batch, horizon, num_eefs, 6) * rotation_mask,
    position_mask, rotation_mask,
  ], -1).flatten(1)
  current = torch.cat([
    eef_poses[..., :3] / position_scale_m,
    current_rotation[..., :2].reshape(batch, num_eefs, 6),
  ], -1).flatten(1)
  if prefix_all_pass is None:
    prefix_all_pass = (torch.ones(batch, dtype=q.dtype, device=q.device)
      if prefix_complete_tier is None else prefix_complete_tier > 0)
  if remaining_fraction is None:
    remaining_fraction = torch.ones(batch, dtype=q.dtype, device=q.device)
  verified = torch.full((batch,), float(collision_verified), dtype=q.dtype, device=q.device)
  status = torch.stack([
    remaining_fraction.to(q).clamp(0, 1), prefix_all_pass.to(q), verified,
  ], -1)
  if prefix_complete_tier is not None:
    if prefix_complete_tier.shape != (batch,):
      raise ValueError("prefix_complete_tier must have shape [batch]")
    status = torch.cat((status, prefix_complete_tier.to(q)[:, None] / 3), -1)
  return torch.cat([q, v, current, future, status], -1)


class FKTrajectoryEnv:
  """Fixed-size vector environment, with GPU resident targets and histories.

  ``targets`` is [trajectory,time,EEF,11] (or flattened EEF*11). Each EEF uses
  xyz, row-major first two rotation columns, position mask, orientation mask.
  ``collision_checker(next_state, previous_state)`` must validate both endpoint
  and the commanded edge and return collision-free bool[num_envs]. Missing
  validation disables complete-path success and bonuses, rather than silently
  certifying an unchecked rollout. This is ideal kinematics, not motor physics.
  """

  def __init__(
    self,
    kinematics,
    executor,
    targets: torch.Tensor,
    lengths: torch.Tensor,
    initial_state: torch.Tensor,
    *,
    num_envs: int,
    reward_config: FKRewardConfig | None = None,
    collision_checker: Callable | None = None,
    future_steps: int = 4,
    seed: int = 0,
    auto_reset: bool = True,
    compile_fk: bool = False,
    position_scale_m: float = 1.0,
    velocity_scale_rad_s: float = 1.0,
  ):
    if isinstance(num_envs, bool) or int(num_envs) != num_envs or num_envs < 1:
      raise ValueError("num_envs must be a positive integer")
    if isinstance(future_steps, bool) or int(future_steps) != future_steps or future_steps < 1:
      raise ValueError("future_steps must be a positive integer")
    if position_scale_m <= 0 or velocity_scale_rad_s <= 0:
      raise ValueError("Observation scales must be positive")
    self.kinematics, self.executor = kinematics, executor
    self.device = executor.action_scale.device
    self.num_envs, self.future_steps = int(num_envs), int(future_steps)
    self.action_dim, self.nv = executor.action_dim, executor.nv
    self.dt = executor.dt
    self.reward_config = reward_config or FKRewardConfig()
    self.collision_checker = collision_checker
    self.auto_reset = bool(auto_reset)
    self.position_scale_m = float(position_scale_m)
    self.velocity_scale_rad_s = float(velocity_scale_rad_s)
    self.active_indices = executor.action_dof_indices
    # Joint finite differences have an unambiguous meaning for the fixed-root
    # scalar-joint robot this environment is designed for.
    active = set(self.active_indices.detach().cpu().tolist())
    if any(active.intersection(range(start, start + 3)) for start in executor.rotation_blocks):
      raise ValueError("FK policy active joints must be scalar hinge/slide coordinates")
    targets = torch.as_tensor(targets, device=self.device, dtype=torch.float32)
    if targets.ndim == 3 and targets.shape[-1] % 11 == 0:
      targets = targets.reshape(*targets.shape[:2], -1, 11)
    if targets.ndim != 4 or targets.shape[-1] != 11 or min(targets.shape[:3]) < 1:
      raise ValueError("targets must have shape [trajectory,time,EEF,11]")
    if targets.shape[2] != len(kinematics.eef_names):
      raise ValueError("Target EEF count differs from the compiled robot")
    if not torch.isfinite(targets).all():
      raise ValueError("All target data, including padding, must be finite")
    self.targets = targets.contiguous()
    self.num_trajectories, self.max_frames, self.num_eefs = targets.shape[:3]
    self.lengths = torch.as_tensor(lengths, device=self.device, dtype=torch.long)
    if self.lengths.shape != (self.num_trajectories,):
      raise ValueError("lengths must contain one integer per trajectory")
    if ((self.lengths < 1) | (self.lengths > self.max_frames)).any():
      raise ValueError("Trajectory lengths must lie inside padded targets")
    real = torch.arange(self.max_frames, device=self.device)[None] < self.lengths[:, None]
    if (~(targets[..., 9:11] > 0).any(dim=(-1, -2)) & real).any():
      raise ValueError("Every real frame must constrain at least one EEF component")
    initial_state = torch.as_tensor(initial_state, device=self.device, dtype=torch.float32)
    if initial_state.shape == (2 * self.nv,):
      initial_state = initial_state.expand(self.num_trajectories, -1).clone()
    if initial_state.shape != (self.num_trajectories, 2 * self.nv):
      raise ValueError("initial_state must be [2nv] or [trajectory,2nv]")
    if not torch.isfinite(initial_state).all() or (initial_state[..., self.nv:] != 0).any():
      raise ValueError("Initial default states must be finite and have zero velocity")
    self.initial_states = initial_state.clone()
    self.default_positions = initial_state[..., :self.nv].index_select(-1, self.active_indices)
    self.joint_lower, self.joint_upper = kinematics.soft_joint_pos_limits.index_select(0, self.active_indices).unbind(-1)
    self._eef_poses = kinematics.eef_poses
    if compile_fk and self.device.type == "cuda":
      self._eef_poses = torch.compile(self._eef_poses, fullgraph=True)
    with torch.no_grad():
      self.initial_eef_poses = kinematics.eef_poses(initial_state)
    self.generator = torch.Generator(device=self.device)
    self.generator.manual_seed(int(seed))
    self.future_offsets = torch.arange(self.future_steps, device=self.device)
    self.episode_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.frame_indices = torch.zeros_like(self.episode_ids)
    self.history_count = torch.zeros_like(self.episode_ids)
    self.finished = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.prefix_all_pass = torch.ones_like(self.finished)
    self.prefix_complete_tier = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
    self.prefix_pose_pass = torch.ones_like(self.finished)
    self.prefix_collision_free = torch.ones_like(self.finished)
    self.episode_returns = torch.zeros(self.num_envs, device=self.device)
    self.state = torch.zeros(self.num_envs, 2 * self.nv, device=self.device)
    self.previous_positions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
    self.eef_poses = torch.zeros(self.num_envs, self.num_eefs, 7, device=self.device)
    self.observation_dim = 2 * self.action_dim + 9 * self.num_eefs + 11 * self.future_steps * self.num_eefs + 4
    initial_indices = self.future_offsets[None].expand(self.num_trajectories, -1)
    initial_valid = initial_indices < self.lengths[:, None]
    initial_indices = torch.minimum(initial_indices, self.lengths[:, None] - 1)
    initial_targets = self.targets[
      torch.arange(self.num_trajectories, device=self.device)[:, None], initial_indices,
    ]
    # Cached reset features avoid a second target/FK feature pass on every
    # training step merely to support asynchronous automatic path resets.
    self.initial_observations = build_fk_observation(
      self.initial_states, self.initial_eef_poses, initial_targets, initial_valid, self.executor,
      prefix_complete_tier=torch.ones(self.num_trajectories, dtype=torch.long, device=self.device),
      collision_verified=self.collision_checker is not None,
      position_scale_m=self.position_scale_m, velocity_scale_rad_s=self.velocity_scale_rad_s,
    )
    self.reset()

  @torch.no_grad()
  def reset(self, episode_ids: torch.Tensor | None = None) -> torch.Tensor:
    """Start real paths at frame zero; explicit IDs make evaluation repeatable."""
    if episode_ids is None:
      episode_ids = self._sample_episodes()
    else:
      episode_ids = torch.as_tensor(episode_ids, device=self.device, dtype=torch.long)
      if episode_ids.shape != (self.num_envs,):
        raise ValueError("episode_ids must contain one trajectory ID per environment")
      if ((episode_ids < 0) | (episode_ids >= self.num_trajectories)).any():
        raise ValueError("episode_ids contains an out-of-range trajectory")
    self._reset_slots(torch.ones_like(self.finished), episode_ids)
    return self.initial_observations[episode_ids].clone()

  def _sample_episodes(self):
    return torch.randint(self.num_trajectories, (self.num_envs,), device=self.device, generator=self.generator)

  @torch.no_grad()
  def _reset_slots(self, reset_mask: torch.Tensor, episode_ids: torch.Tensor):
    self.episode_ids = torch.where(reset_mask, episode_ids, self.episode_ids)
    self.frame_indices = torch.where(reset_mask, 0, self.frame_indices)
    self.history_count = torch.where(reset_mask, 0, self.history_count)
    self.finished = self.finished & ~reset_mask
    self.prefix_all_pass = self.prefix_all_pass | reset_mask
    self.prefix_complete_tier = torch.where(
      reset_mask, torch.ones_like(self.prefix_complete_tier), self.prefix_complete_tier)
    self.prefix_pose_pass = self.prefix_pose_pass | reset_mask
    self.prefix_collision_free = self.prefix_collision_free | reset_mask
    self.episode_returns = torch.where(reset_mask, 0, self.episode_returns)
    self.state = torch.where(reset_mask[:, None], self.initial_states[episode_ids], self.state)
    self.eef_poses = torch.where(reset_mask[:, None, None], self.initial_eef_poses[episode_ids], self.eef_poses)
    q = self.state[..., :self.nv].index_select(-1, self.active_indices)
    self.previous_positions = torch.where(reset_mask[:, None], q, self.previous_positions)

  @torch.no_grad()
  def _observation(self) -> torch.Tensor:
    indices = self.frame_indices[:, None] + self.future_offsets[None]
    lengths = self.lengths[self.episode_ids]
    valid = (indices < lengths[:, None]) & ~self.finished[:, None]
    safe_indices = torch.minimum(indices, lengths[:, None] - 1)
    target = self.targets[self.episode_ids[:, None], safe_indices]
    remaining_fraction = (lengths - self.frame_indices).clamp(min=0) / lengths
    return build_fk_observation(
      self.state, self.eef_poses, target, valid, self.executor,
      prefix_all_pass=self.prefix_all_pass, remaining_fraction=remaining_fraction,
      prefix_complete_tier=self.prefix_complete_tier,
      collision_verified=self.collision_checker is not None,
      position_scale_m=self.position_scale_m, velocity_scale_rad_s=self.velocity_scale_rad_s,
    )

  @torch.no_grad()
  def observation_from(
    self, state, future_targets, future_valid,
    prefix_all_pass=None, remaining_fraction=None, prefix_complete_tier=None,
  ):
    """Build inference features from caller-owned state and EEF preview."""
    if prefix_complete_tier is None:
      prefix_complete_tier = (torch.ones(len(state), dtype=torch.long, device=self.device)
        if prefix_all_pass is None else prefix_all_pass.to(dtype=torch.long, device=self.device))
    return build_fk_observation(
      state, self._eef_poses(state), future_targets, future_valid, self.executor,
      prefix_all_pass=prefix_all_pass, remaining_fraction=remaining_fraction,
      prefix_complete_tier=prefix_complete_tier,
      collision_verified=self.collision_checker is not None,
      position_scale_m=self.position_scale_m, velocity_scale_rad_s=self.velocity_scale_rad_s,
    )

  @torch.no_grad()
  def step(self, action: torch.Tensor):
    """Advance one real target, with a reset-safe replay successor in info."""
    action = torch.as_tensor(action, device=self.device, dtype=torch.float32)
    if action.shape != (self.num_envs, self.action_dim):
      raise ValueError("action must have shape [num_envs,action_dim]")
    active = ~self.finished
    action_valid = torch.isfinite(action).all(-1) & (action.abs() <= 1 + 1e-6).all(-1)
    safe_action = torch.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
    previous_state = self.state
    predicted = self.executor(previous_state, safe_action)
    next_state = torch.where(active[:, None], predicted, previous_state)
    next_eef = self._eef_poses(next_state)
    if self.collision_checker is None:
      collision_free = torch.zeros_like(active)
    else:
      collision_free = self.collision_checker(next_state, previous_state)
      if (not isinstance(collision_free, torch.Tensor) or collision_free.shape != active.shape
          or collision_free.dtype != torch.bool or collision_free.device != self.device):
        raise ValueError("collision_checker must return collision-free bool[num_envs] on the environment device")
    safe_frame = torch.minimum(self.frame_indices, self.lengths[self.episode_ids] - 1)
    target = self.targets[self.episode_ids, safe_frame]
    previous_q = previous_state[..., :self.nv].index_select(-1, self.active_indices)
    q = next_state[..., :self.nv].index_select(-1, self.active_indices)
    task = compute_fk_reward(
      next_eef, target, q, previous_q, self.previous_positions,
      self.history_count >= 1, self.default_positions[self.episode_ids],
      self.executor.action_scale, self.joint_lower, self.joint_upper,
      collision_free, self.collision_checker is not None, self.dt, self.reward_config,
    )
    frame_tier = torch.where(action_valid, task["complete_tier"], torch.zeros_like(task["complete_tier"]))
    failed = (self.prefix_complete_tier == 0) | (frame_tier == 0)
    combined_tier = torch.where(
      failed, torch.zeros_like(frame_tier), torch.maximum(self.prefix_complete_tier, frame_tier))
    self.prefix_complete_tier = torch.where(active, combined_tier, self.prefix_complete_tier)
    self.prefix_all_pass &= ~active | (combined_tier > 0)
    self.prefix_pose_pass &= ~active | task["pose_pass"]
    self.prefix_collision_free &= ~active | (collision_free & (self.collision_checker is not None))
    terminated = active & (self.frame_indices + 1 == self.lengths[self.episode_ids])
    path_success = terminated & (combined_tier > 0)
    path_bonus = torch.where(
      terminated, complete_bonus_for_tier(combined_tier, self.reward_config).to(q.dtype),
      torch.zeros(self.num_envs, device=self.device))
    invalid_cost = (~action_valid).to(q.dtype) * self.reward_config.joint_limit_penalty
    invalid_cost *= self.dt if self.reward_config.scale_dense_by_dt else 1.0
    reward = torch.where(active, task["dense_reward"] - invalid_cost, torch.zeros_like(path_bonus)) + path_bonus
    dense_scale = self.dt if self.reward_config.scale_dense_by_dt else 1.0
    dense_components = torch.stack((
      task["position_reward_tier1"], task["position_reward_tier2"], task["position_reward_tier3"],
      task["orientation_reward_tier1"], task["orientation_reward_tier2"], task["orientation_reward_tier3"],
      task["velocity_reward"], task["acceleration_reward"],
      -task["default_pose_penalty"], -task["collision_penalty"],
      -task["joint_limit_penalty"],
    ), dim=-1) * dense_scale
    components = torch.cat((dense_components, -invalid_cost[:, None], path_bonus[:, None]), dim=-1)
    components = torch.where(active[:, None], components, torch.zeros_like(components))
    self.episode_returns += reward
    self.previous_positions = torch.where(active[:, None], previous_q, self.previous_positions)
    self.state = next_state
    self.eef_poses = next_eef
    self.frame_indices += active.to(self.frame_indices.dtype)
    self.history_count += active.to(self.history_count.dtype)
    self.finished |= terminated
    # This clone is the replay successor before reset, never the next path's
    # initial observation. True path endings are terminal, not timeouts.
    transition_next_obs = self._observation().clone()
    info = {
      key: torch.where(active, value, torch.zeros_like(value)) for key, value in task.items()
    }
    info.update(
      reward_components=components,
      achieved_next_eef=next_eef.clone(),
      frame_certificate=(task["within_joint_limits"] & task["motion_pass"]
        & task["collision_free"] & task["collision_checked"] & action_valid & active),
      transition_next_obs=transition_next_obs,
      active=active,
      episode_id=self.episode_ids.clone(),
      frame_index=(self.frame_indices - active.to(self.frame_indices.dtype)).clone(),
      whole_path_success=path_success,
      # Exclusive worst tiers: their terminal counts sum to whole_path_success.
      whole_path_success_tier1=terminated & (combined_tier == 1),
      whole_path_success_tier2=terminated & (combined_tier == 2),
      whole_path_success_tier3=terminated & (combined_tier == 3),
      episode_complete_tier=torch.where(terminated, combined_tier, torch.zeros_like(combined_tier)),
      prefix_complete_tier=self.prefix_complete_tier.clone(),
      complete_path_bonus=path_bonus,
      episode_finished=terminated,
      episode_return=torch.where(terminated, self.episode_returns, torch.zeros_like(reward)),
      episode_pose_pass=terminated & self.prefix_pose_pass,
      episode_collision_free=terminated & self.prefix_collision_free,
      action_valid=action_valid,
    )
    info.update({f"reward_{name}": value for name, value in
      zip(REWARD_COMPONENT_NAMES, components.unbind(-1), strict=True)})
    # Keep aggregate aliases for existing reward consumers; logging uses tiers.
    info["reward_position"] = components[:, :3].sum(-1)
    info["reward_orientation"] = components[:, 3:6].sum(-1)
    if self.auto_reset:
      new_episodes = self._sample_episodes()
      self._reset_slots(terminated, new_episodes)
      obs = torch.where(terminated[:, None], self.initial_observations[new_episodes], transition_next_obs)
    else:
      obs = transition_next_obs
    return obs, reward, terminated, torch.zeros_like(terminated), info
