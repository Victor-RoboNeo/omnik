"""Tensor mathematics for the fixed-base, scalar-joint GD builder.

Quaternions are wxyz; rotational residuals and geometric angular Jacobians are
expressed in world coordinates. These helpers also run on CPU for verification.
"""

from __future__ import annotations

import torch


def normalize_quaternion(quaternion):
  return quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(1e-15)


def quat_conjugate(quaternion):
  return torch.cat((quaternion[..., :1], -quaternion[..., 1:]), dim=-1)


def quat_multiply(left, right):
  lw, lv = left[..., :1], left[..., 1:]
  rw, rv = right[..., :1], right[..., 1:]
  return torch.cat((lw * rw - (lv * rv).sum(dim=-1, keepdim=True),
                    lw * rv + rw * lv + torch.linalg.cross(lv, rv)), dim=-1)


def quat_rotate(quaternion, vector):
  cross = torch.linalg.cross(quaternion[..., 1:], vector)
  return vector + 2 * (quaternion[..., :1] * cross
                       + torch.linalg.cross(quaternion[..., 1:], cross))


def rotation_vector_to_quaternion(vector):
  angle = vector.norm(dim=-1, keepdim=True)
  # torch.sinc(x) = sin(pi*x)/(pi*x), including its exact zero limit.
  imaginary = .5 * torch.sinc(angle / (2 * torch.pi)) * vector
  return torch.cat((torch.cos(.5 * angle), imaginary), dim=-1)


def matrix_to_quaternion(matrix):
  """Stable wxyz conversion, selecting the best-conditioned quaternion entry."""
  m00, m01, m02 = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
  m10, m11, m12 = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
  m20, m21, m22 = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
  squared = torch.stack((1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
                         1 - m00 + m11 - m22, 1 - m00 - m11 + m22), -1)
  magnitude = squared.clamp_min(0).sqrt()
  candidates = torch.stack((
    torch.stack((squared[..., 0], m21 - m12, m02 - m20, m10 - m01), -1),
    torch.stack((m21 - m12, squared[..., 1], m10 + m01, m02 + m20), -1),
    torch.stack((m02 - m20, m10 + m01, squared[..., 2], m12 + m21), -1),
    torch.stack((m10 - m01, m02 + m20, m12 + m21, squared[..., 3]), -1),
  ), -2) / (2 * magnitude.clamp_min(.1)[..., :, None])
  index = magnitude.argmax(dim=-1)[..., None, None].expand(*matrix.shape[:-2], 1, 4)
  return normalize_quaternion(candidates.gather(-2, index).squeeze(-2))


def so3_log(quaternion):
  """Shortest SO(3) log, stable at zero and up to the unavoidable pi branch."""
  quaternion = normalize_quaternion(quaternion)
  quaternion = torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)
  imaginary = quaternion[..., 1:]
  sine = imaginary.norm(dim=-1, keepdim=True)
  angle = 2 * torch.atan2(sine, quaternion[..., :1].clamp_min(0))
  scale = torch.where(sine > 1e-7, angle / sine.clamp_min(1e-15),
                      2 + sine.square() / 3 + 3 * sine.pow(4) / 20)
  return imaginary * scale


def skew(vector):
  x, y, z = vector.unbind(-1)
  zero = torch.zeros_like(x)
  return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(
    *vector.shape[:-1], 3, 3)


def inverse_right_jacobian(vector):
  """SO(3) Jr^-1 for Log(R_target R_actual.T) and world angular Jacobians."""
  theta2 = vector.square().sum(dim=-1, keepdim=True)
  theta = theta2.clamp_min(1e-30).sqrt()
  half = .5 * theta
  coefficient = (1 - half * torch.cos(half) / torch.sin(half).clamp_min(1e-15)) / theta2.clamp_min(1e-30)
  coefficient = torch.where(theta2 < 1e-6,
    1 / 12 + theta2 / 720 + theta2.square() / 30240, coefficient)
  cross = skew(vector)
  identity = torch.eye(3, dtype=vector.dtype, device=vector.device)
  return identity + .5 * cross + coefficient[..., None] * (cross @ cross)


def pose_error(poses, targets):
  position = targets[..., :3] - poses[..., :3]
  relative = quat_multiply(targets[..., 3:], quat_conjugate(poses[..., 3:]))
  return position, so3_log(relative)


def task_system(poses, targets, geometric_jacobian, position_scale, rotation_scale):
  """Return e,J with e(q+dq) ~= e(q)-J*dq and true per-EEF errors.

  Position and rotation rows remain interleaved per EEF. The small solve uses
  float64, while poses and MuJoCo-Warp geometric Jacobians may be float32.
  """
  position, rotation = pose_error(poses.double(), targets.double())
  error = torch.cat((position / position_scale, rotation / rotation_scale), -1)
  if geometric_jacobian is None:
    jacobian = None
  else:
    geometric_jacobian = geometric_jacobian.double()
    angular = inverse_right_jacobian(rotation) @ geometric_jacobian[..., 3:, :]
    jacobian = torch.cat((geometric_jacobian[..., :3, :] / position_scale,
                          angular / rotation_scale), -2).flatten(1, 2)
  return error.flatten(1), jacobian, position.norm(dim=-1), rotation.norm(dim=-1)


def scale_joint_step(delta, joint_ranges, maximum_fraction):
  """Proportionally scale the whole vector in joint-range normalized units."""
  fraction = (delta.abs() / joint_ranges).amax(dim=-1, keepdim=True)
  return delta * (maximum_fraction / fraction.clamp_min(1e-15)).clamp_max(1)


def projected_lm_direction(delta, gradient, hessian, q, lower, upper,
                           joint_ranges, damping, maximum_fraction):
  """Preserve a descent direction when box projection destroys an LM step.

  This remains projected LM, not an exact box-QP. The fallback is a projected
  gradient step in joint-range normalized coordinates. An absolute row-sum
  bound on the scaled Hessian supplies a conservative step size without an
  extra factorization or FK. Both directions share the normal FK line search.
  """
  delta = scale_joint_step(delta, joint_ranges, maximum_fraction)
  projected = torch.maximum(lower, torch.minimum(upper, q + delta)) - q
  predicted = -(gradient * projected).sum(-1) - .5 * (
    projected * (hessian @ projected.unsqueeze(-1)).squeeze(-1)).sum(-1)
  normalized_hessian = hessian * joint_ranges[None, :, None] * joint_ranges[None, None, :]
  lipschitz = normalized_hessian.abs().sum(-1).amax(-1) + damping * joint_ranges.square().amax()
  fallback = -gradient * joint_ranges.square() / lipschitz[:, None].clamp_min(1e-15)
  fallback = scale_joint_step(fallback, joint_ranges, maximum_fraction)
  return torch.where((torch.isfinite(predicted) & (predicted > 1e-15))[:, None],
                     delta, fallback)


def build_frame_bounds(previous, previous2, dt, joint_lower, joint_upper,
                       velocity_limits, acceleration_limits, history_count):
  """Intersect scalar joint, velocity, and three-frame acceleration boxes.

  Inputs use active-joint order. ``dt`` and ``history_count`` are [B]; limits
  may be [n] or [B,n]. No history means no temporal hard bounds; one previous
  frame enables velocity, and two enable acceleration. Returns low, high and a
  per-row nonempty mask. The caller validates positive finite dt before use.
  """
  h = dt[..., None]
  velocity_window = velocity_limits * h
  lower = torch.maximum(torch.broadcast_to(joint_lower, previous.shape),
    torch.where(history_count[..., None] >= 1, previous - velocity_window,
                torch.full_like(previous, -torch.inf)))
  upper = torch.minimum(torch.broadcast_to(joint_upper, previous.shape),
    torch.where(history_count[..., None] >= 1, previous + velocity_window,
                torch.full_like(previous, torch.inf)))
  predicted = 2 * previous - previous2
  acceleration_window = acceleration_limits * h.square()
  lower = torch.maximum(lower,
    torch.where(history_count[..., None] >= 2, predicted - acceleration_window,
                torch.full_like(previous, -torch.inf)))
  upper = torch.minimum(upper,
    torch.where(history_count[..., None] >= 2, predicted + acceleration_window,
                torch.full_like(previous, torch.inf)))
  return lower, upper, (lower <= upper).all(dim=-1)
