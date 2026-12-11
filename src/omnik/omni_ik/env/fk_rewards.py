"""Bounded kinematic rewards for model-free joint-goal policy learning.

No policy gradient passes through this module. All angles are radians in the
calculations; the explicitly named ``*_deg`` configuration fields are degrees.
Dense terms are reward rates (multiplied by dt); path bonuses are event rewards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch


@dataclass
class FKRewardConfig:
  """Reward thresholds, weights, and independent complete-path tolerances.

  ``velocity_full_reward_rad_s`` and ``acceleration_full_reward_rad_s2`` are
  the small-motion plateaus the user can tune. They are not hard speed limits.
  Optional success limits affect the path certificate, never clip commands.
  """

  position_reward_tier1_weight: float = 0.2
  position_reward_tier2_weight: float = 0.3
  orientation_reward_tier1_weight: float = 0.2
  orientation_reward_tier2_weight: float = 0.3
  position_full_reward_tier1_m: float = 0.01
  position_decay_tier1_m: float = 0.05
  position_full_reward_tier2_m: float = 0.1
  position_decay_tier2_m: float = 0.1
  orientation_full_reward_tier1_deg: float = 2.0
  orientation_decay_tier1_deg: float = 5.0
  orientation_full_reward_tier2_deg: float = 10.0
  orientation_decay_tier2_deg: float = 10.0
  position_success_tier1_m: float = 0.01
  position_success_tier2_m: float = 0.05
  orientation_success_tier1_deg: float = 2.0
  orientation_success_tier2_deg: float = 10.0
  velocity_reward_weight: float = 0.1
  velocity_full_reward_rad_s: float = 0.05
  velocity_decay_rad_s: float = 0.5
  acceleration_reward_weight: float = 0.1
  acceleration_full_reward_rad_s2: float = 0.1
  acceleration_decay_rad_s2: float = 5.0
  default_pose_penalty_weight: float = 0.005
  collision_penalty: float = 1.0
  joint_limit_penalty: float = 0.1
  complete_tier1_path_bonus: float = 50.0
  complete_tier2_path_bonus: float = 5.0
  velocity_success_limit_rad_s: float | None = None
  acceleration_success_limit_rad_s2: float | None = None
  scale_dense_by_dt: bool = True

  def __post_init__(self):
    for item in fields(self):
      value = getattr(self, item.name)
      if item.name == "scale_dense_by_dt":
        if not isinstance(value, bool):
          raise ValueError("scale_dense_by_dt must be a bool")
        continue
      if value is None and item.name.endswith(("_rad_s", "_rad_s2")):
        if "success_limit" in item.name:
          continue
      if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{item.name} must be a finite nonnegative number")
      if not math.isfinite(value) or value < 0:
        raise ValueError(f"{item.name} must be a finite nonnegative number")
      if "decay" in item.name and value <= 0:
        raise ValueError(f"{item.name} must be positive")


def quaternion_matrix(quaternion: torch.Tensor) -> torch.Tensor:
  """Unit-wxyz quaternion to matrix, preserving arbitrary leading dimensions."""
  q = quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(1e-12)
  w, x, y, z = q.unbind(-1)
  return torch.stack([
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ], -1).reshape(*q.shape[:-1], 3, 3)


def target_rotation(target: torch.Tensor) -> torch.Tensor:
  """Decode the canonical row-major first-two-columns rotation6d layout."""
  columns = target[..., 3:9].reshape(*target.shape[:-1], 3, 2)
  third = torch.linalg.cross(columns[..., 0], columns[..., 1]).unsqueeze(-1)
  return torch.cat([columns, third], -1)


def eef_pose_errors(eef_poses: torch.Tensor, target: torch.Tensor):
  """Return per-EEF metric position and SO(3) geodesic errors and masks."""
  if target.ndim == eef_poses.ndim - 1:
    target = target.reshape(*target.shape[:-1], -1, 11)
  position = (eef_poses[..., :3] - target[..., :3]).norm(dim=-1)
  relative = quaternion_matrix(eef_poses[..., 3:7]).transpose(-1, -2) @ target_rotation(target)
  skew = torch.stack([
    relative[..., 2, 1] - relative[..., 1, 2],
    relative[..., 0, 2] - relative[..., 2, 0],
    relative[..., 1, 0] - relative[..., 0, 1],
  ], -1)
  sine = 0.5 * skew.norm(dim=-1)
  cosine = 0.5 * (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
  orientation = torch.atan2(sine, cosine.clamp(-1, 1))
  return position, orientation, target[..., 9] > 0, target[..., 10] > 0


def plateau_reward(error: torch.Tensor, tolerance: float, decay: float):
  """A unit plateau followed by an inverse-quadratic, nonzero tail."""
  return 1 / (1 + ((error - tolerance).clamp_min(0) / decay).square())


@torch.no_grad()
def compute_fk_reward(
  eef_poses: torch.Tensor,
  target: torch.Tensor,
  joint_positions: torch.Tensor,
  previous_joint_positions: torch.Tensor,
  previous_previous_joint_positions: torch.Tensor,
  has_three_frames: torch.Tensor,
  default_joint_positions: torch.Tensor,
  joint_scales: torch.Tensor,
  joint_lower: torch.Tensor,
  joint_upper: torch.Tensor,
  collision_free: torch.Tensor,
  collision_checked: bool,
  dt: float,
  cfg: FKRewardConfig,
) -> dict[str, torch.Tensor]:
  """Compute one transition; real path history and terminal bonus live in env.

  All joint tensors use configured active-DOF order and neutral-chart units.
  The first velocity uses the real reset pose and first commanded pose. The
  first acceleration is unavailable until a second command supplies three real
  poses. Missing collision validation never certifies a successful frame.
  """
  position, orientation, pmask, rmask = eef_pose_errors(eef_poses, target)
  constrained = (pmask | rmask).any(-1)
  pos_error_tier1 = torch.where(pmask, position, torch.zeros_like(position)).amax(-1)
  rot_error_tier1 = torch.where(rmask, orientation, torch.zeros_like(orientation)).amax(-1)
  pos_error_tier2 = torch.where(pmask, position, torch.zeros_like(position)).amax(-1)
  rot_error_tier2 = torch.where(rmask, orientation, torch.zeros_like(orientation)).amax(-1)
  position_reward_tier1 = cfg.position_reward_tier1_weight * plateau_reward(
    pos_error_tier1, cfg.position_full_reward_tier1_m, cfg.position_decay_tier1_m,
  ) * pmask.any(-1) # fine grained position reward
  orientation_reward_tier1 = cfg.orientation_reward_tier1_weight * plateau_reward(
    rot_error_tier1, math.radians(cfg.orientation_full_reward_tier1_deg), math.radians(cfg.orientation_decay_tier1_deg),
  ) * rmask.any(-1) # fine grained orientation reward
  position_reward_tier2 = cfg.position_reward_tier2_weight * plateau_reward(
    pos_error_tier2, cfg.position_full_reward_tier2_m, cfg.position_decay_tier2_m,
  ) * pmask.any(-1) # coarse grained position reward
  orientation_reward_tier2 = cfg.orientation_reward_tier2_weight * plateau_reward(
    rot_error_tier2, math.radians(cfg.orientation_full_reward_tier2_deg), math.radians(cfg.orientation_decay_tier2_deg),
  ) * rmask.any(-1)
  position_reward = position_reward_tier1 + position_reward_tier2
  orientation_reward = orientation_reward_tier1 + orientation_reward_tier2
  velocity = (joint_positions - previous_joint_positions) / dt
  acceleration = (joint_positions - 2 * previous_joint_positions + previous_previous_joint_positions) / dt**2
  max_velocity = velocity.abs().amax(-1)
  max_acceleration = acceleration.abs().amax(-1)
  velocity_reward = cfg.velocity_reward_weight * plateau_reward(
    max_velocity, cfg.velocity_full_reward_rad_s, cfg.velocity_decay_rad_s,
  )
  acceleration_reward = cfg.acceleration_reward_weight * plateau_reward(
    max_acceleration, cfg.acceleration_full_reward_rad_s2, cfg.acceleration_decay_rad_s2,
  ) * has_three_frames

  # Saturate each joint separately before reducing: no joint can dominate
  # unboundedly, and the total small posture penalty never exceeds its weight.
  default_distance = ((joint_positions - default_joint_positions) / joint_scales).square()
  default_pose_penalty = cfg.default_pose_penalty_weight * default_distance.clamp(max=1).mean(-1)
  finite = torch.isfinite(joint_positions).all(-1)
  within_limits = finite & ((joint_positions >= joint_lower) & (joint_positions <= joint_upper)).all(-1)
  pose_pass_tier1 = (
    (~pmask | (pos_error_tier1 <= cfg.position_success_tier1_m))
    & (~rmask | (rot_error_tier1 <= math.radians(cfg.orientation_success_tier1_deg)))
  ).all(-1) & constrained
  motion_pass_tier1 = torch.ones_like(pose_pass_tier1)
  if cfg.velocity_success_limit_rad_s is not None:
    motion_pass_tier1 &= max_velocity <= cfg.velocity_success_limit_rad_s
  if cfg.acceleration_success_limit_rad_s2 is not None:
    motion_pass_tier1 &= ~has_three_frames | (max_acceleration <= cfg.acceleration_success_limit_rad_s2)
  checked_tier1 = torch.full_like(pose_pass_tier1, collision_checked)
  exact_pass_tier1 = pose_pass_tier1 & within_limits & motion_pass_tier1 & collision_free & checked_tier1
  collision_cost_tier1 = cfg.collision_penalty * (~collision_free & checked_tier1)
  limit_cost_tier1 = cfg.joint_limit_penalty * ~within_limits
  rate = position_reward + orientation_reward + velocity_reward + acceleration_reward - default_pose_penalty
  dense = (rate - collision_cost_tier1 - limit_cost) * (dt if cfg.scale_dense_by_dt else 1.0)
  return {
    "dense_reward": dense,
    "position_reward": position_reward,
    "orientation_reward": orientation_reward,
    "velocity_reward": velocity_reward,
    "acceleration_reward": acceleration_reward,
    "default_pose_penalty": default_pose_penalty,
    "collision_penalty": collision_cost,
    "joint_limit_penalty": limit_cost,
    "position_error_tier1_m": pos_error_tier1,
    "orientation_error_tier1_rad": rot_error_tier1,
    "joint_velocity_rad_s": max_velocity,
    "joint_acceleration_rad_s2": torch.where(has_three_frames, max_acceleration, torch.zeros_like(max_acceleration)),
    "acceleration_valid": has_three_frames,
    "constrained": constrained,
    "pose_pass_tier1": pose_pass_tier1,
    "within_joint_limits": within_limits,
    "motion_pass_tier1": motion_pass_tier1,
    "collision_free": collision_free,
    "collision_checked_tier1": checked_tier1,
    "exact_pass_tier1": exact_pass_tier1,
  }
