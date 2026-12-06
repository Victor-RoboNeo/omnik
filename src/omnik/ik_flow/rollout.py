"""Short differentiable, receding-horizon rollouts for the flow controller.

The policy sees only executed state history and EEF previews. Recorded joint
states supervise velocity/acceleration after execution; they never replace the
policy's history. Every Euler flow step and every executed control step remain
in the gradient graph. This is ideal kinematic execution, not a learned world
model or a model of robot actuator dynamics.
"""

from __future__ import annotations

import math

import torch

from omnik.omni_ik.policy.evaluation import _rotation_error


def _masked_mean(value, mask):
  """Reduce over valid scalar errors, including the all-masked case."""
  mask = torch.broadcast_to(mask, value.shape)
  return torch.where(mask, value, 0.0).sum() / mask.sum().clamp_min(1)


def _clean_preview(trajectory, valid, eef_count):
  """Erase unavailable frames and unconstrained EEF fields before conditioning."""
  blocks = trajectory.reshape(*trajectory.shape[:-1], eef_count, 11)
  position_mask = valid[..., None] & (blocks[..., 9] > 0)
  orientation_mask = valid[..., None] & (blocks[..., 10] > 0)
  clean = torch.cat([
    torch.where(position_mask[..., None], blocks[..., :3], 0.0),
    torch.where(orientation_mask[..., None], blocks[..., 3:9], 0.0),
    position_mask[..., None].to(trajectory.dtype),
    orientation_mask[..., None].to(trajectory.dtype),
  ], dim=-1)
  return clean.flatten(start_dim=-2)


def closed_loop_tracking_loss(
  model, initial_history, trajectory, trajectory_mask, reference_next_state, *,
  executor, kinematics, reference_state=None, rollout_mask=None,
  acceleration_mask=None, initial_noise=None, num_flow_steps=None,
  checkpoint_flow=False, position_scale=0.02, orientation_scale=math.pi / 60,
  velocity_scale=3.0, acceleration_scale=30.0,
  position_weight=1.0, orientation_weight=1.0, velocity_weight=1.0,
  acceleration_weight=1.0, joint_limit_weight=0.01,
):
  """Replan and execute one chunk entry per control frame, without detaching.

  Shapes are history ``[B,H,2nv]``, previews ``[B,R,P,E*11]``, preview validity
  ``[B,R,P]``, and recorded current/next states ``[B,R,2nv]``. An EEF block is
  ``xyz, rotation6d, position_mask, orientation_mask``. Preview entry zero is
  the next pose to reach; later chunk entries are never executed directly.

  ``R`` is normally eight. Invalid rollout steps and preview gaps terminate a
  sample's valid prefix. ``acceleration_mask[B,R]`` additionally excludes
  unknown predecessor velocities at source/candidate starts or temporal gaps.
  If current reference states are omitted, the initial measured velocity and
  preceding reference next velocities define the acceleration targets.

  Velocity and acceleration losses track the recorded nonzero derivatives;
  they do not penalize motion toward zero. Joint limits are a soft penalty on
  the reached neutral-tangent coordinates, with no action or speed clipping.
  FK is evaluated once on all reached states after the sequential policy loop.
  Returned entries are differentiable scalar losses, including ``loss``.
  """
  nv = int(model.spec["nv"])
  if initial_history.ndim != 3 or initial_history.shape[-1] != 2 * nv:
    raise ValueError("initial_history must have shape [B,H,2nv]")
  batch = initial_history.shape[0]
  if trajectory.ndim != 4 or trajectory.shape[0] != batch:
    raise ValueError("trajectory must have shape [B,R,P,E*11]")
  _, horizon, preview_length, goal_width = trajectory.shape
  eef_count = len(kinematics.eef_names)
  if horizon < 1 or preview_length < 1 or goal_width != eef_count * 11:
    raise ValueError("EEF previews must match the kinematics EEF count")
  if trajectory_mask.shape != trajectory.shape[:3]:
    raise ValueError("trajectory_mask must have shape [B,R,P]")
  if reference_next_state.shape != (batch, horizon, 2 * nv):
    raise ValueError("reference_next_state must have shape [B,R,2nv]")
  if reference_state is not None and reference_state.shape != reference_next_state.shape:
    raise ValueError("reference_state must have shape [B,R,2nv]")
  for name, value in [("rollout_mask", rollout_mask), ("acceleration_mask", acceleration_mask)]:
    if value is not None and value.shape != (batch, horizon):
      raise ValueError(f"{name} must have shape [B,R]")
  if initial_noise is not None and initial_noise.shape != (batch, horizon, preview_length, nv):
    raise ValueError("initial_noise must have shape [B,R,P,nv]")
  for scale in (position_scale, orientation_scale, velocity_scale, acceleration_scale):
    if not math.isfinite(scale) or scale <= 0:
      raise ValueError("Tracking normalization scales must be positive and finite")

  # A later one after padding cannot restore a missing temporal predecessor.
  preview_valid = (trajectory_mask > 0).to(torch.int64).cumprod(dim=-1).bool()
  step_valid = preview_valid[..., 0]
  if rollout_mask is not None:
    step_valid = step_valid & (rollout_mask > 0)
  step_valid = step_valid.to(torch.int64).cumprod(dim=1).bool()
  preview_valid = preview_valid & step_valid[..., None]
  clean_trajectory = _clean_preview(trajectory, preview_valid, eef_count)
  active = model.active_action_mask.to(device=initial_history.device, dtype=torch.bool)

  history, reached = initial_history, []
  for step in range(horizon):
    action_chunk = model.sample_normalized_differentiable(
      history, clean_trajectory[:, step],
      preview_valid[:, step].to(trajectory.dtype),
      initial_noise=None if initial_noise is None else torch.where(
        preview_valid[:, step, :, None] & active, initial_noise[:, step], 0.0,
      ),
      num_flow_steps=num_flow_steps, checkpoint_flow=checkpoint_flow,
    )
    following = executor(history[:, -1], action_chunk[:, 0])
    following = torch.where(step_valid[:, step, None], following, history[:, -1])
    reached.append(following)
    history = torch.cat([history[:, 1:], following[:, None]], dim=1)
  states = torch.stack(reached, dim=1)
  # The general tree traversal runs once for all eight steps, not once per
  # policy call. reshape retains the complete action/history gradient graph.
  poses = kinematics.eef_poses(states.reshape(batch * horizon, 2 * nv))
  poses = poses.reshape(batch, horizon, eef_count, 7)
  target = clean_trajectory[:, :, 0].reshape(batch, horizon, eef_count, 11)
  position_valid = step_valid[..., None] & (target[..., 9] > 0)
  orientation_valid = step_valid[..., None] & (target[..., 10] > 0)
  position_error = ((poses[..., :3] - target[..., :3]) / position_scale).square().sum(-1)
  identity_six = target.new_tensor([1., 0., 0., 1., 0., 0.])
  target_six = torch.where(orientation_valid[..., None], target[..., 3:9], identity_six)
  orientation_error = (_rotation_error(poses[..., 3:], target_six) / orientation_scale).square()

  joint_valid = step_valid[..., None] & active
  reference_velocity = torch.where(
    joint_valid, reference_next_state[..., nv:], 0.0,
  )
  velocity_error = ((states[..., nv:] - reference_velocity) / velocity_scale).square()

  predicted_previous = torch.cat([
    initial_history[:, -1:, nv:], states[:, :-1, nv:],
  ], dim=1)
  if reference_state is None:
    reference_previous = torch.cat([
      initial_history[:, -1:, nv:], reference_next_state[:, :-1, nv:],
    ], dim=1)
  else:
    reference_previous = reference_state[..., nv:]
  acceleration_valid = joint_valid
  if acceleration_mask is not None:
    acceleration_valid = acceleration_valid & (acceleration_mask[..., None] > 0)
  # Mask reference fields before arithmetic so NaN padding cannot enter the
  # backwards graph even when a whole sample has no valid acceleration labels.
  ref_acceleration = (
    torch.where(acceleration_valid, reference_next_state[..., nv:], 0.0)
    - torch.where(acceleration_valid, reference_previous, 0.0)
  ) / executor.dt
  predicted_acceleration = (states[..., nv:] - predicted_previous) / executor.dt
  acceleration_error = ((predicted_acceleration - ref_acceleration) / acceleration_scale).square()

  lo, hi = kinematics.soft_joint_pos_limits.to(states).unbind(-1)
  position = states[..., :nv]
  below = torch.where(
    torch.isfinite(lo), torch.relu(torch.where(torch.isfinite(lo), lo, 0.0) - position), 0.0,
  )
  above = torch.where(
    torch.isfinite(hi), torch.relu(position - torch.where(torch.isfinite(hi), hi, 0.0)), 0.0,
  )
  joint_scale = model.action_scale.to(states).abs().clamp_min(1e-3)
  limit_error = ((below + above) / joint_scale).square()
  losses = {
    "position": _masked_mean(position_error, position_valid),
    "orientation": _masked_mean(orientation_error, orientation_valid),
    "velocity": _masked_mean(velocity_error, joint_valid),
    "acceleration": _masked_mean(acceleration_error, acceleration_valid),
    "joint_limits": _masked_mean(limit_error, joint_valid),
  }
  losses["loss"] = (
    position_weight * losses["position"]
    + orientation_weight * losses["orientation"]
    + velocity_weight * losses["velocity"]
    + acceleration_weight * losses["acceleration"]
    + joint_limit_weight * losses["joint_limits"]
  )
  return losses
