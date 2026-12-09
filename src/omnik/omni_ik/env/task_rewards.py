"""Exact TCP success bonuses and smooth joint-goal tracking rewards.

Dense tracking/smoothness weights use reward per second, like SuperMimic's
body terms. The explicit frame and completed-path bonuses are event rewards:
0.02 per successful frame and 1.0 once at the real source path's end.
"""

from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import matrix_from_quat


TASK_REWARD_CONFIG = {
  "frame_success_bonus": 0.02,
  "position_tolerance_m": 0.02,
  "orientation_tolerance_deg": 3.0,
  "complete_path_bonus": 1.0,
  "complete_path_scope": "every_constrained_frame_from_real_source_path_start_to_end",
  "tcp_max_reward": 1.5,
  "tcp_full_reward_tolerance_m": 0.005,
  "tcp_decay_scale_m": 0.02,
  "tcp_decay": "inverse_quadratic_after_full_reward_plateau",
  "tcp_reduction": "maximum_position_error_over_constrained_end_effectors",
  "tcp_orientation_max_reward": 1.5,
  "tcp_orientation_full_reward_tolerance_deg": 3.0,
  "tcp_orientation_decay_scale_deg": 15.0,
  "tcp_orientation_decay": "inverse_quadratic_after_full_reward_plateau",
  "tcp_orientation_reduction": "maximum_orientation_error_over_constrained_end_effectors",
  "jerk_max_reward": 0.5,
  "jerk_full_reward_tolerance": 0.05,
  "jerk_decay_scale": 0.05,
  "jerk_decay": "inverse_quadratic_after_full_reward_plateau",
  "jerk_definition": "decoded_joint_goal_third_difference_rad_without_dt_cubed",
  "jerk_reduction": "maximum_absolute_joint_component",
  "jerk_history": "three_previous_actually_issued_goals_no_reference_padding",
  "scaling": "dt_times_dense_terms_plus_unscaled_frame_and_path_event_bonuses",
}


def maximum_step_reward(dt: float) -> float:
  """Upper bound including the one-time terminal bonus (body maximum is 5)."""
  return (5.0 + 1.5 + TASK_REWARD_CONFIG["tcp_orientation_max_reward"] + 0.5) * dt + 0.02 + 1.0


def eef_errors(eef_poses: torch.Tensor, eef_target: torch.Tensor):
  """Position and exact geodesic errors for the dataset's xyz/rot6/mask layout."""
  target = eef_target.reshape(*eef_target.shape[:-1], -1, 11)
  position = torch.linalg.vector_norm(eef_poses[..., :3] - target[..., :3], dim=-1)
  quaternion = eef_poses[..., 3:7]
  quaternion = quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(1e-12)
  predicted = matrix_from_quat(quaternion)
  columns = target[..., 3:9].reshape(*target.shape[:-1], 3, 2)
  rotation = torch.cat(
    [columns, torch.linalg.cross(columns[..., 0], columns[..., 1]).unsqueeze(-1)], -1
  )
  relative = predicted.transpose(-1, -2) @ rotation
  skew = torch.stack(
    [relative[..., 2, 1] - relative[..., 1, 2],
     relative[..., 0, 2] - relative[..., 2, 0],
     relative[..., 1, 0] - relative[..., 0, 1]], -1
  )
  sine = torch.linalg.vector_norm(skew, dim=-1) * 0.5
  cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5
  orientation = torch.atan2(sine, cosine)
  return position, orientation, target[..., 9] > 0, target[..., 10] > 0


def compute_task_reward(
  eef_poses: torch.Tensor,
  eef_target: torch.Tensor,
  goal_positions: torch.Tensor,
  previous_goal_positions: torch.Tensor,
  goal_history_count: torch.Tensor,
  dt: float,
) -> dict[str, torch.Tensor]:
  """Calculate rewards without pretending a BPTT window is a complete path.

  ``previous_goal_positions`` holds the previous three decoded joint goals in
  oldest-to-newest order. No jerk reward is issued before three real commands
  exist. Complete-path eligibility and its terminal event belong to the caller.
  """
  position, orientation, position_mask, orientation_mask = eef_errors(eef_poses, eef_target)
  constrained = (position_mask | orientation_mask).any(-1)
  exact_pass = (
    (~position_mask | (position <= 0.02))
    & (~orientation_mask | (orientation <= math.radians(3.0)))
  ).all(-1)
  tcp_error = torch.where(position_mask, position, torch.zeros_like(position)).amax(-1)
  tcp_reward = 1.5 / (1.0 + ((tcp_error - 0.005).clamp_min(0) / 0.02).square())
  tcp_reward = torch.where(position_mask.any(-1), tcp_reward, torch.zeros_like(tcp_reward))
  tcp_orientation_error = torch.where(
    orientation_mask, orientation, torch.zeros_like(orientation)
  ).amax(-1)
  orientation_tolerance = math.radians(
    TASK_REWARD_CONFIG["tcp_orientation_full_reward_tolerance_deg"]
  )
  orientation_scale = math.radians(TASK_REWARD_CONFIG["tcp_orientation_decay_scale_deg"])
  tcp_orientation_reward = TASK_REWARD_CONFIG["tcp_orientation_max_reward"] / (
    1.0 + ((tcp_orientation_error - orientation_tolerance).clamp_min(0) / orientation_scale).square()
  )
  tcp_orientation_reward = torch.where(
    orientation_mask.any(-1), tcp_orientation_reward, torch.zeros_like(tcp_orientation_reward)
  )

  q0, q1, q2 = previous_goal_positions.unbind(-2)
  third_difference = goal_positions - 3.0 * q2 + 3.0 * q1 - q0
  jerk_magnitude = third_difference.abs().amax(-1)
  jerk_reward = 0.5 / (1.0 + ((jerk_magnitude - 0.05).clamp_min(0) / 0.05).square())
  jerk_valid = goal_history_count >= 3
  jerk_reward = torch.where(jerk_valid, jerk_reward, torch.zeros_like(jerk_reward))
  frame_bonus = (constrained & exact_pass).to(position.dtype) * 0.02
  return {
    "exact_pass": exact_pass,
    "constrained": constrained,
    "tcp_reward": tcp_reward,
    "tcp_orientation_reward": tcp_orientation_reward,
    "jerk_reward": jerk_reward,
    "frame_bonus": frame_bonus,
    "dense_reward": dt * (tcp_reward + tcp_orientation_reward + jerk_reward) + frame_bonus,
    "tcp_error_m": tcp_error,
    "orientation_error_rad": torch.where(
      orientation_mask, orientation, torch.zeros_like(orientation)
    ).amax(-1),
    "jerk_magnitude": jerk_magnitude,
    "jerk_valid": jerk_valid,
  }
