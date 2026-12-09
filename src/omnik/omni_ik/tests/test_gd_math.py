"""Independent CPU checks of the GD solver's residual and temporal geometry."""

import numpy as np
import pytest
import torch

from omnik.omni_ik.data.gd.backend import GDBackend
from omnik.omni_ik.data.gd.math import (
  build_frame_bounds,
  inverse_right_jacobian,
  matrix_to_quaternion,
  pose_error,
  projected_lm_direction,
  quat_conjugate,
  quat_multiply,
  quat_rotate,
  rotation_vector_to_quaternion,
  scale_joint_step,
  so3_log,
  task_system,
)


@pytest.mark.parametrize("angle", [0., 1e-9, .4, 2.4, np.pi - 1e-5])
def test_so3_residual_jacobian_matches_independent_finite_difference(angle):
  axis = torch.tensor([.3, -.4, .5], dtype=torch.float64)
  axis = axis / axis.norm()
  actual = rotation_vector_to_quaternion(torch.tensor([.2, -.1, .4], dtype=torch.float64))
  target = quat_multiply(rotation_vector_to_quaternion(axis * angle), actual)
  residual = so3_log(quat_multiply(target, quat_conjugate(actual)))
  analytic = inverse_right_jacobian(residual)
  epsilon = 1e-7
  numerical = []
  for coordinate in range(3):
    perturbation = torch.eye(3, dtype=torch.float64)[coordinate] * epsilon
    plus = quat_multiply(rotation_vector_to_quaternion(perturbation), actual)
    minus = quat_multiply(rotation_vector_to_quaternion(-perturbation), actual)
    error_plus = so3_log(quat_multiply(target, quat_conjugate(plus)))
    error_minus = so3_log(quat_multiply(target, quat_conjugate(minus)))
    numerical.append(-(error_plus - error_minus) / (2 * epsilon))
  torch.testing.assert_close(analytic, torch.stack(numerical, -1), atol=3e-8, rtol=3e-7)
  torch.testing.assert_close(so3_log(-target), so3_log(target))


def test_matrix_quaternion_roundtrip_including_pi():
  vector = torch.tensor([[0., 0., 0.], [np.pi, 0., 0.], [0., np.pi, 0.],
                          [0., 0., np.pi], [.2, -.5, .9]], dtype=torch.float64)
  original = rotation_vector_to_quaternion(vector)
  basis = torch.eye(3, dtype=torch.float64).expand(len(vector), -1, -1)
  columns = quat_rotate(original[:, None].expand(-1, 3, -1), basis).transpose(-1, -2)
  converted = matrix_to_quaternion(columns)
  error = so3_log(quat_multiply(converted, quat_conjugate(original)))
  torch.testing.assert_close(error, torch.zeros_like(error), atol=1e-12, rtol=0)


def test_dual_pose_system_keeps_shared_waist_and_correct_units():
  poses = torch.zeros((2, 2, 7), dtype=torch.float32)
  poses[..., 3] = 1
  goals = poses.clone()
  goals[:, 0, 0], goals[:, 1, 1] = .01, .02
  goals[:, 1, 3:] = rotation_vector_to_quaternion(torch.tensor([0., 0., .3]))
  geometric = torch.zeros((2, 2, 6, 3), dtype=torch.float32)
  geometric[:, :, 0, 0] = 1
  geometric[:, 0, 1, 1] = 1
  geometric[:, 1, 1, 2] = 1
  geometric[:, :, 5, 0] = .2
  error, jacobian, position, rotation = task_system(poses, goals, geometric, .01, .1)
  assert error.shape == (2, 12) and jacobian.shape == (2, 12, 3)
  assert error.dtype == jacobian.dtype == torch.float64
  assert torch.all(jacobian[:, 0, 0] == 100)
  assert torch.all(jacobian[:, 6, 0] == 100)
  torch.testing.assert_close(position, torch.tensor([[.01, .02], [.01, .02]], dtype=torch.float64))
  torch.testing.assert_close(rotation[:, 1], torch.full((2,), .3, dtype=torch.float64))
  dp, dr = pose_error(poses, goals)
  torch.testing.assert_close(error.reshape(2, 2, 6)[..., :3], dp.double() / .01)
  torch.testing.assert_close(error.reshape(2, 2, 6)[..., 3:], dr.double() / .1)


def test_acceleration_bounds_project_initialization_and_preserve_history():
  previous = torch.tensor([[.2, -.1], [.2, -.1], [.2, -.1]], dtype=torch.float64)
  previous2 = torch.tensor([[0., -.1], [0., -.1], [0., -.1]], dtype=torch.float64)
  snapshot = previous.clone()
  lower, upper, okay = build_frame_bounds(previous, previous2,
    torch.full((3,), .1), torch.tensor([-1., -1.]), torch.tensor([1., 1.]),
    torch.tensor([3., 3.]), torch.tensor([1., 2.]), torch.tensor([0, 1, 2]))
  assert okay.all()
  torch.testing.assert_close(lower[0], torch.tensor([-1., -1.], dtype=torch.float64))
  torch.testing.assert_close(upper[1], torch.tensor([.5, .2], dtype=torch.float64))
  torch.testing.assert_close(lower[2], torch.tensor([.39, -.12], dtype=torch.float64))
  torch.testing.assert_close(upper[2], torch.tensor([.41, -.08], dtype=torch.float64))
  # The previous accepted posture is outside the next acceleration box.
  assert previous[2, 0] < lower[2, 0]
  torch.testing.assert_close(previous, snapshot)
  _, _, impossible = build_frame_bounds(previous, previous2,
    torch.full((3,), .1), torch.tensor([-1., -1.]), torch.tensor([1., 1.]),
    torch.tensor([.1, .1]), torch.tensor([.1, .1]), torch.full((3,), 2))
  assert not impossible.any()


def test_temporal_bounds_scale_with_physical_dt():
  previous = torch.zeros((2, 1), dtype=torch.float64)
  lower, upper, okay = build_frame_bounds(previous, previous,
    torch.tensor([.1, .2]), torch.tensor([-5.]), torch.tensor([5.]),
    torch.tensor([10.]), torch.tensor([2.]), torch.tensor([2, 2]))
  assert okay.all()
  torch.testing.assert_close(upper[:, 0], torch.tensor([.02, .08], dtype=torch.float64))
  torch.testing.assert_close(lower, -upper)


def test_range_scaled_step_preserves_joint_direction():
  step = torch.tensor([[.6, -.3, .06], [0., 0., 0.]], dtype=torch.float64)
  ranges = torch.tensor([2., 1., 3.], dtype=torch.float64)
  result = scale_joint_step(step, ranges, .1)
  torch.testing.assert_close(result[0], step[0] / 3)
  assert (result.abs() / ranges).amax() <= .1 + 1e-12
  assert torch.isfinite(result).all()


def test_acceleration_cost_uses_physical_dt_and_immutable_reference():
  # Isolate the pure tensor objective from CUDA setup. No production fallback.
  backend = GDBackend.__new__(GDBackend)
  backend.ranges = torch.tensor([2., 3.], dtype=torch.float64)
  backend.joint_weights = torch.tensor([4., 1.], dtype=torch.float64)
  backend.acceleration_scale = torch.tensor([2., 3.], dtype=torch.float64)
  backend.posture_weight, backend.acceleration_weight = .1, .2
  backend.previous = torch.zeros((3, 2), dtype=torch.float64)
  backend.previous2 = torch.zeros_like(backend.previous)
  backend.dt = torch.tensor([.1, .2, .1], dtype=torch.float64)
  backend.history_count = torch.tensor([2, 2, 1])
  q = torch.tensor([[.01, .02]] * 3, dtype=torch.float64)
  snapshot = backend.previous.clone()
  diagonal, gradient, cost = backend._smooth_terms(q)
  posture_cost = .5 * (backend.posture_weight * backend.joint_weights
                        / backend.ranges.square() * q.square()).sum(-1)
  torch.testing.assert_close(cost[0] - posture_cost[0], 16 * (cost[1] - posture_cost[1]))
  torch.testing.assert_close(cost[2], posture_cost[2])
  torch.testing.assert_close(gradient, diagonal * q)
  epsilon = 1e-7
  for joint in range(2):
    perturbation = torch.zeros_like(q)
    perturbation[:, joint] = epsilon
    plus = backend._smooth_terms(q + perturbation)[2]
    minus = backend._smooth_terms(q - perturbation)[2]
    torch.testing.assert_close(gradient[:, joint], (plus - minus) / (2 * epsilon),
                               atol=1e-8, rtol=1e-8)
  torch.testing.assert_close(backend.previous, snapshot)


def test_projection_safeguard_recovers_descent_at_a_coupled_joint_boundary():
  hessian = torch.tensor([[[1., -2.], [-2., 5.]]], dtype=torch.float64)
  gradient = torch.tensor([[-1., 1.]], dtype=torch.float64)
  q = torch.zeros((1, 2), dtype=torch.float64)
  lower = torch.tensor([[-1., -1.]], dtype=torch.float64)
  upper = torch.tensor([[0., 1.]], dtype=torch.float64)
  damping = torch.tensor([.001], dtype=torch.float64)
  delta = torch.linalg.solve(hessian + damping[:, None, None] * torch.eye(2),
                              -gradient.unsqueeze(-1)).squeeze(-1)
  ranges = torch.tensor([1., 2.], dtype=torch.float64)
  unsafe = torch.maximum(lower, torch.minimum(upper,
    q + scale_joint_step(delta, ranges, .2))) - q
  assert (gradient * unsafe).sum() > 0
  safe_delta = projected_lm_direction(delta, gradient, hessian, q, lower, upper,
                                      ranges, damping, .2)
  safe = torch.maximum(lower, torch.minimum(upper, q + safe_delta)) - q
  predicted = -(gradient * safe).sum() - .5 * (safe * (
    hessian @ safe.unsqueeze(-1)).squeeze(-1)).sum()
  assert predicted > 0 and (gradient * safe).sum() < 0
  assert safe[0, 0] == 0 and safe[0, 1] < 0
