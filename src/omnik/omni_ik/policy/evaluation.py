"""EEF-only, closed-loop joint-goal validation independent of the learned WM."""

from __future__ import annotations

import math

import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from omnik.omni_ik.data.trajectory import dataset_trajectory_windows


def _episodes(data, rows):
  """Group heldout rows without crossing sources, IK branches or time gaps."""
  candidates = np.asarray(data.get("candidate_id", np.zeros(len(data["state"]), int)))
  indices = np.asarray(data["transition_index"])
  grouped = {}
  for row in np.asarray(rows, dtype=np.int64):
    key = (str(data["clip_id"][row]), int(candidates[row]))
    grouped.setdefault(key, []).append(int(row))
  episodes = []
  for (clip, candidate), selected in sorted(grouped.items()):
    selected.sort(key=lambda row: int(indices[row]))
    segment = []
    for row in selected:
      if segment:
        previous = segment[-1]
        gap = int(indices[row]) - int(indices[previous])
        if gap == 0:
          raise ValueError("Duplicate validation source/candidate/transition index")
        if gap != 1:
          episodes.append((clip, candidate, segment))
          segment = []
        elif not np.allclose(
          data["next_state"][previous], data["state"][row], rtol=1e-5, atol=1e-6
        ):
          raise ValueError("Validation transitions disagree on their boundary state")
      segment.append(row)
    if segment:
      episodes.append((clip, candidate, segment))
  return episodes


def _statistics(value):
  value = torch.as_tensor(value, dtype=torch.float64).flatten()
  if not value.numel():
    return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
  return {
    "count": value.numel(),
    "mean": float(value.mean()),
    "p50": float(torch.quantile(value, 0.5)),
    "p95": float(torch.quantile(value, 0.95)),
    "p99": float(torch.quantile(value, 0.99)),
    "max": float(value.max()),
  }


def _rotation_error(predicted_quat, target_six):
  """Geodesic angle, with exact zero at identical rotations."""
  predicted_quat = predicted_quat / predicted_quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
  predicted = matrix_from_quat(predicted_quat)
  columns = target_six.reshape(*target_six.shape[:-1], 3, 2)
  target = torch.cat(
    [columns, torch.linalg.cross(columns[..., 0], columns[..., 1]).unsqueeze(-1)], -1
  )
  relative = predicted.transpose(-1, -2) @ target
  skew = torch.stack(
    [
      relative[..., 2, 1] - relative[..., 1, 2],
      relative[..., 0, 2] - relative[..., 2, 0],
      relative[..., 1, 0] - relative[..., 0, 1],
    ],
    -1,
  )
  sine = skew.norm(dim=-1) * 0.5
  cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5
  return torch.atan2(sine, cosine)


def _coordinate_kinds(kinematics):
  angular, linear = [], []
  for kind, start in zip(kinematics.jnt_type, kinematics.jnt_dofadr, strict=True):
    if kind == 0:
      linear.extend(range(start, start + 3))
      angular.extend(range(start + 3, start + 6))
    elif kind == 1:
      angular.extend(range(start, start + 3))
    elif kind == 2:
      linear.append(start)
    else:
      angular.append(start)
  return angular, linear


def checkpoint_rank(metrics):
  """Prefer complete feasible tracking, then per-frame accuracy and smoothness."""
  if metrics["transitions"] == 0:
    return (-math.inf,) * 5
  angular = metrics["joint_motion"]["angular_step_deg"]["p99"]
  return (
    metrics["complete_path_success_rate"],
    metrics["step_success_rate"],
    -(metrics["position_error_m"]["mean"] or 0.0),
    -(metrics["orientation_error_deg"]["mean"] or 0.0),
    -(angular or 0.0),
  )


@torch.no_grad()
def evaluate_direct_policy(
  policy,
  kinematics,
  executor,
  data,
  rows,
  *,
  batch_size=128,
  position_tolerance=0.02,
  orientation_tolerance_deg=3.0,
  angular_jump_threshold_deg=10.0,
  trajectory_windows=None,
  trajectory_masks=None,
):
  """Run complete heldout trajectories with only EEF inputs and generated feedback.

  Recorded joint states initialize each independent episode only. Every later
  state/history frame is the canonical executor's response to the policy's
  actual goal. The learned WM is deliberately absent from this acceptance test.
  Position/orientation masks are respected, and a path succeeds only if every
  constrained frame simultaneously meets all configured EEF tolerances.
  """
  if batch_size < 1 or min(position_tolerance, orientation_tolerance_deg) <= 0:
    raise ValueError("Validation batch size and tracking tolerances must be positive")
  episodes = _episodes(data, rows)
  device = kinematics.neutral.device
  nv = kinematics.nv
  length = int(policy.spec["trajectory_length"])
  history_length = int(policy.spec["history_length"])
  action_chunk = int(policy.spec.get("action_chunk", 1))
  if (trajectory_windows is None) != (trajectory_masks is None):
    raise ValueError("Provide both preview windows and preview masks")
  if trajectory_windows is None:
    trajectory_windows, trajectory_masks = dataset_trajectory_windows(data, length)
  previews = torch.as_tensor(trajectory_windows, dtype=torch.float32, device=device)
  masks = torch.as_tensor(trajectory_masks, dtype=torch.float32, device=device)
  targets = torch.as_tensor(data["eef_target"], dtype=torch.float32, device=device)
  states = torch.as_tensor(data["state"], dtype=torch.float32, device=device)
  angular, linear = _coordinate_kinds(kinematics)
  orientation_tolerance = math.radians(orientation_tolerance_deg)
  position_errors, orientation_errors, position_masks, orientation_masks = [], [], [], []
  velocities, accelerations, joint_steps, joint_limit_errors = [], [], [], []
  frame_pass, frame_valid, per_path = [], [], []
  was_training = policy.training
  slot_fractions = list(policy.actor._slot_fractions)
  policy.eval()
  try:
    for start in range(0, len(episodes), batch_size):
      selected = episodes[start : start + batch_size]
      count = len(selected)
      lengths = np.asarray([len(episode[2]) for episode in selected])
      first = torch.tensor([episode[2][0] for episode in selected], device=device)
      current = states[first].clone()
      history = current[:, None].repeat(1, history_length, 1)
      successful = torch.ones(count, dtype=torch.bool, device=device)
      constrained_steps = torch.zeros(count, dtype=torch.long, device=device)
      valid_passes = torch.zeros_like(constrained_steps)
      path_pos_sum = torch.zeros(count, device=device)
      path_pos_count = torch.zeros(count, device=device)
      path_rot_sum = torch.zeros(count, device=device)
      path_rot_count = torch.zeros(count, device=device)
      all_finite = torch.ones((), dtype=torch.bool, device=device)
      for frame in range(int(lengths.max())):
        active = torch.as_tensor(frame < lengths, device=device)
        row = torch.tensor(
          [episode[2][min(frame, len(episode[2]) - 1)] for episode in selected],
          device=device,
        )
        if action_chunk == 1:
          action = policy(history, trajectory=previews[row], trajectory_mask=masks[row])
        else:
          if frame % action_chunk == 0:
            planned = policy(history, trajectory=previews[row], trajectory_mask=masks[row])
          action = planned[:, frame % action_chunk]
        following = executor(current, action.float())
        following = torch.where(active[:, None], following, current)
        all_finite &= torch.isfinite(following).all()
        poses = kinematics.eef_poses(following)
        target = targets[row].reshape(count, len(kinematics.eef_names), 11)
        pmask, omask = target[..., 9].bool(), target[..., 10].bool()
        pos_error = (poses[..., :3] - target[..., :3]).norm(dim=-1)
        rot_error = _rotation_error(poses[..., 3:], target[..., 3:9])
        passed = ((~pmask | (pos_error <= position_tolerance)) & (
          ~omask | (rot_error <= orientation_tolerance)
        )).all(-1)
        constrained = (pmask | omask).any(-1) & active
        successful &= passed | ~constrained
        constrained_steps += constrained
        valid_passes += passed & constrained
        path_pos_sum += (pos_error * pmask).sum(-1) * active
        path_pos_count += pmask.sum(-1) * active
        path_rot_sum += (rot_error * omask).sum(-1) * active
        path_rot_count += omask.sum(-1) * active
        position_errors.append(pos_error[active])
        orientation_errors.append(torch.rad2deg(rot_error[active]))
        position_masks.append(pmask[active])
        orientation_masks.append(omask[active])
        frame_pass.append(passed[active])
        frame_valid.append(constrained[active])
        velocity = following[..., nv:]
        velocities.append(velocity[active])
        accelerations.append(((velocity - current[..., nv:]) / executor.dt)[active])
        joint_steps.append((velocity * executor.dt)[active].abs())
        lo, hi = kinematics.soft_joint_pos_limits.unbind(-1)
        joint_limit_errors.append(
          (((following[..., :nv] < lo) | (following[..., :nv] > hi)).any(-1))[active]
        )
        current = torch.where(active[:, None], following, current)
        next_history = torch.cat([history[:, 1:], current[:, None]], dim=1)
        history = torch.where(active[:, None, None], next_history, history)
      if not all_finite:
        raise FloatingPointError("Direct-goal validation generated nonfinite joint states")
      counts = constrained_steps.cpu().tolist()
      passes = valid_passes.cpu().tolist()
      successes = successful.cpu().tolist()
      position_means = (path_pos_sum / path_pos_count.clamp_min(1)).cpu().tolist()
      orientation_means = torch.rad2deg(path_rot_sum / path_rot_count.clamp_min(1)).cpu().tolist()
      position_counts = path_pos_count.cpu().tolist()
      orientation_counts = path_rot_count.cpu().tolist()
      for index, (clip, candidate, episode_rows) in enumerate(selected):
        valid = counts[index]
        per_path.append({
          "clip_id": clip,
          "candidate_id": candidate,
          "start_transition": int(data["transition_index"][episode_rows[0]]),
          "transitions": len(episode_rows),
          "constrained_steps": valid,
          "successful_steps": passes[index],
          "success": successes[index] and valid > 0,
          "position_mean_m": position_means[index] if position_counts[index] else None,
          "orientation_mean_deg": orientation_means[index] if orientation_counts[index] else None,
        })
  finally:
    policy.actor._slot_fractions = slot_fractions
    policy.train(was_training)

  eefs = len(kinematics.eef_names)
  pos = torch.cat(position_errors).cpu() if position_errors else torch.empty(0, eefs)
  rot = torch.cat(orientation_errors).cpu() if orientation_errors else torch.empty(0, eefs)
  pmask = torch.cat(position_masks).cpu() if position_masks else torch.empty(0, eefs, dtype=torch.bool)
  omask = torch.cat(orientation_masks).cpu() if orientation_masks else torch.empty(0, eefs, dtype=torch.bool)
  valid = torch.cat(frame_valid).cpu() if frame_valid else torch.empty(0, dtype=torch.bool)
  passed = torch.cat(frame_pass).cpu() if frame_pass else torch.empty(0, dtype=torch.bool)
  step = torch.cat(joint_steps).cpu() if joint_steps else torch.empty(0, nv)
  velocity = torch.cat(velocities).cpu() if velocities else torch.empty(0, nv)
  acceleration = torch.cat(accelerations).cpu() if accelerations else torch.empty(0, nv)
  limits = torch.cat(joint_limit_errors).cpu() if joint_limit_errors else torch.empty(0, dtype=torch.bool)
  angular_step = torch.rad2deg(step[:, angular])
  jump_frames = (angular_step > angular_jump_threshold_deg).any(-1)
  constrained_paths = [path for path in per_path if path["constrained_steps"]]
  result = {
    "execution": "canonical_ideal_joint_position_goal",
    "action_chunk": action_chunk,
    "conditioning": "eef_only_with_generated_robot_history",
    "reference_joint_inputs": False,
    "position_tolerance_m": float(position_tolerance),
    "orientation_tolerance_deg": float(orientation_tolerance_deg),
    "paths": len(episodes),
    "transitions": len(pos),
    "constrained_frames": int(valid.sum()),
    "step_success_rate": float(passed[valid].float().mean()) if valid.any() else 0.0,
    "complete_path_success_rate": sum(path["success"] for path in constrained_paths)
    / len(constrained_paths) if constrained_paths else 0.0,
    "position_error_m": _statistics(pos[pmask]),
    "orientation_error_deg": _statistics(rot[omask]),
    "per_eef": {
      name: {
        "position_error_m": _statistics(pos[:, index][pmask[:, index]]),
        "orientation_error_deg": _statistics(rot[:, index][omask[:, index]]),
      }
      for index, name in enumerate(kinematics.eef_names)
    },
    "joint_motion": {
      "angular_step_deg": _statistics(angular_step),
      "linear_step_m": _statistics(step[:, linear]),
      "angular_velocity_rad_s": _statistics(velocity[:, angular].abs()),
      "linear_velocity_m_s": _statistics(velocity[:, linear].abs()),
      "angular_velocity_change_rad_s2": _statistics(acceleration[:, angular].abs()),
      "linear_velocity_change_m_s2": _statistics(acceleration[:, linear].abs()),
      "angular_jump_threshold_deg": float(angular_jump_threshold_deg),
      "angular_jump_frames": int(jump_frames.sum()),
      "angular_jump_frame_rate": float(jump_frames.float().mean()) if len(jump_frames) else 0.0,
      "joint_limit_violation_frame_rate": float(limits.float().mean()) if len(limits) else 0.0,
    },
    "per_path": per_path,
  }
  return result
