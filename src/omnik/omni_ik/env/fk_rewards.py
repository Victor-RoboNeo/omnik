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

  t1 is the strictest completion. Position and orientation pay every reached
  tier. A finished path pays its worst tier's ``complete_tier*_path_bonus``.
  New training JSON pays 50/5/1; omitted t3 bonus preserves historical zero.
  ``velocity_full_reward_rad_s`` and ``acceleration_full_reward_rad_s2`` are
  the small-motion plateaus the user can tune. They are not hard speed limits.
  Optional success limits affect the path certificate, never clip commands.
  The editable training JSON selects tanh pose shaping. Omitted shape retains
  inverse-quadratic semantics for historical configs and checkpoints.
  """

  pose_reward_shape: str = "inverse_quadratic"
  position_reward_tier1_weight: float = 0.5
  position_reward_tier2_weight: float = 0.3
  position_reward_tier3_weight: float = 0.2
  orientation_reward_tier1_weight: float = 0.5
  orientation_reward_tier2_weight: float = 0.3
  orientation_reward_tier3_weight: float = 0.2
  position_full_reward_tier1_m: float = 0.01
  position_decay_tier1_m: float = 0.05
  position_full_reward_tier2_m: float = 0.1
  position_decay_tier2_m: float = 0.1
  position_full_reward_tier3_m: float = 0.2
  position_decay_tier3_m: float = 0.2
  orientation_full_reward_tier1_deg: float = 2.0
  orientation_decay_tier1_deg: float = 5.0
  orientation_full_reward_tier2_deg: float = 10.0
  orientation_decay_tier2_deg: float = 10.0
  orientation_full_reward_tier3_deg: float = 30.0
  orientation_decay_tier3_deg: float = 30.0
  position_success_tier1_m: float = 0.01
  position_success_tier2_m: float = 0.05
  position_success_tier3_m: float = 0.1
  orientation_success_tier1_deg: float = 2.0
  orientation_success_tier2_deg: float = 10.0
  orientation_success_tier3_deg: float = 30.0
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
  complete_tier3_path_bonus: float = 0.0
  velocity_success_limit_rad_s: float | None = None
  acceleration_success_limit_rad_s2: float | None = None
  scale_dense_by_dt: bool = True

  def __post_init__(self):
    for item in fields(self):
      value = getattr(self, item.name)
      if item.name == "pose_reward_shape":
        if value not in ("inverse_quadratic", "tanh"):
          raise ValueError("pose_reward_shape must be inverse_quadratic or tanh")
        continue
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


def plateau_reward(error: torch.Tensor, tolerance: float, decay: float, *,
                   shape: str = "inverse_quadratic"):
  """Unit reward inside tolerance, then a configurable bounded decay.

  tanh uses 1 - tanh(x) = 2 * sigmoid(-2*x), evaluated in the latter form
  to avoid cancellation to exact zero in float32 at moderately large x.
  Motion rewards keep the historical inverse-quadratic default.
  """
  excess = (error - tolerance).clamp_min(0) / decay
  if shape == "tanh":
    return 2 * torch.sigmoid(-2 * excess)
  if shape == "inverse_quadratic":
    return 1 / (1 + excess.square())
  raise ValueError("Unknown plateau reward shape")


def _pose_pass(position_error, orientation_error, position_mask, orientation_mask,
               position_tolerance, orientation_tolerance, constrained):
  return (
    (~position_mask | (position_error <= position_tolerance))
    & (~orientation_mask | (orientation_error <= orientation_tolerance))
  ).all(-1) & constrained


def complete_bonus_for_tier(tier: torch.Tensor, cfg: FKRewardConfig) -> torch.Tensor:
  """One terminal path bonus for the worst passing tier; a miss pays zero."""
  bonus = torch.zeros(tier.shape, dtype=torch.float32, device=tier.device)
  bonus = torch.where(tier == 1, torch.full_like(bonus, cfg.complete_tier1_path_bonus), bonus)
  bonus = torch.where(tier == 2, torch.full_like(bonus, cfg.complete_tier2_path_bonus), bonus)
  bonus = torch.where(tier == 3, torch.full_like(bonus, cfg.complete_tier3_path_bonus), bonus)
  return bonus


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
  position_active, orientation_active = pmask.any(-1), rmask.any(-1)
  position_error = torch.where(pmask, position, torch.zeros_like(position)).amax(-1)
  orientation_error = torch.where(rmask, orientation, torch.zeros_like(orientation)).amax(-1)
  tier_rewards = {}
  for tier in (1, 2, 3):
    tier_rewards[f"position_reward_tier{tier}"] = (
      getattr(cfg, f"position_reward_tier{tier}_weight") * plateau_reward(
        position_error, getattr(cfg, f"position_full_reward_tier{tier}_m"),
        getattr(cfg, f"position_decay_tier{tier}_m"),
        shape=cfg.pose_reward_shape) * position_active)
    tier_rewards[f"orientation_reward_tier{tier}"] = (
      getattr(cfg, f"orientation_reward_tier{tier}_weight") * plateau_reward(
        orientation_error, math.radians(getattr(cfg, f"orientation_full_reward_tier{tier}_deg")),
        math.radians(getattr(cfg, f"orientation_decay_tier{tier}_deg")),
        shape=cfg.pose_reward_shape) * orientation_active)
  position_reward = (tier_rewards["position_reward_tier1"]
    + tier_rewards["position_reward_tier2"] + tier_rewards["position_reward_tier3"])
  orientation_reward = (tier_rewards["orientation_reward_tier1"]
    + tier_rewards["orientation_reward_tier2"] + tier_rewards["orientation_reward_tier3"])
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
  pose_pass_tier1 = _pose_pass(
    position, orientation, pmask, rmask,
    cfg.position_success_tier1_m, math.radians(cfg.orientation_success_tier1_deg), constrained)
  pose_pass_tier2 = _pose_pass(
    position, orientation, pmask, rmask,
    cfg.position_success_tier2_m, math.radians(cfg.orientation_success_tier2_deg), constrained)
  pose_pass_tier3 = _pose_pass(
    position, orientation, pmask, rmask,
    cfg.position_success_tier3_m, math.radians(cfg.orientation_success_tier3_deg), constrained)
  motion_pass = torch.ones_like(pose_pass_tier1)
  if cfg.velocity_success_limit_rad_s is not None:
    motion_pass &= max_velocity <= cfg.velocity_success_limit_rad_s
  if cfg.acceleration_success_limit_rad_s2 is not None:
    motion_pass &= ~has_three_frames | (max_acceleration <= cfg.acceleration_success_limit_rad_s2)
  checked = torch.full_like(pose_pass_tier1, collision_checked)
  certificate = within_limits & motion_pass & collision_free & checked
  exact_pass_tier1 = pose_pass_tier1 & certificate
  exact_pass_tier2 = pose_pass_tier2 & certificate
  exact_pass_tier3 = pose_pass_tier3 & certificate
  # 1 is strictest. A later, looser tier does not replace a stricter pass.
  complete_tier = torch.zeros(position_error.shape, dtype=torch.long, device=position_error.device)
  complete_tier = torch.where(exact_pass_tier3, torch.full_like(complete_tier, 3), complete_tier)
  complete_tier = torch.where(exact_pass_tier2, torch.full_like(complete_tier, 2), complete_tier)
  complete_tier = torch.where(exact_pass_tier1, torch.full_like(complete_tier, 1), complete_tier)
  collision_cost = cfg.collision_penalty * (~collision_free & checked)
  limit_cost = cfg.joint_limit_penalty * ~within_limits
  rate = position_reward + orientation_reward + velocity_reward + acceleration_reward - default_pose_penalty
  dense = (rate - collision_cost - limit_cost) * (dt if cfg.scale_dense_by_dt else 1.0)
  return {
    **tier_rewards,
    "dense_reward": dense,
    "position_reward": position_reward,
    "orientation_reward": orientation_reward,
    "velocity_reward": velocity_reward,
    "acceleration_reward": acceleration_reward,
    "default_pose_penalty": default_pose_penalty,
    "collision_penalty": collision_cost,
    "joint_limit_penalty": limit_cost,
    "position_error_m": position_error,
    "orientation_error_rad": orientation_error,
    "joint_velocity_rad_s": max_velocity,
    "joint_acceleration_rad_s2": torch.where(has_three_frames, max_acceleration, torch.zeros_like(max_acceleration)),
    "acceleration_valid": has_three_frames,
    "constrained": constrained,
    "pose_pass": pose_pass_tier1 | pose_pass_tier2 | pose_pass_tier3,
    "pose_pass_tier1": pose_pass_tier1,
    "pose_pass_tier2": pose_pass_tier2,
    "pose_pass_tier3": pose_pass_tier3,
    "within_joint_limits": within_limits,
    "motion_pass": motion_pass,
    "collision_free": collision_free,
    "collision_checked": checked,
    "exact_pass": complete_tier > 0,
    "exact_pass_tier1": exact_pass_tier1,
    "exact_pass_tier2": exact_pass_tier2,
    "exact_pass_tier3": exact_pass_tier3,
    "complete_tier": complete_tier,
  }
