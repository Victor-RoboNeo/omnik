"""Rotation helpers and tracking-reward reanchoring kept by the IK policy."""

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_error_magnitude,
  quat_mul,
)

from omnik.utils.helpers import quat_to_rot6d, rot6d_to_matrix, rotation_error_magnitude
from omnik.utils.tracking_reward import _reanchor_targets

NUM_BODIES = 16


class TestRot6dToMatrix:
  def test_recovers_matrix_from_quat(self):
    torch.manual_seed(0)
    quats = torch.randn(100, 4)
    quats = quats / quats.norm(dim=-1, keepdim=True)
    expected = matrix_from_quat(quats)
    actual = rot6d_to_matrix(quat_to_rot6d(quats))
    assert torch.allclose(actual, expected, atol=1e-5)

  def test_output_is_proper_rotation(self):
    torch.manual_seed(2)
    rot6d = quat_to_rot6d(torch.randn(50, 4))
    mat = rot6d_to_matrix(rot6d)
    eye = torch.eye(3).expand(50, -1, -1)
    assert torch.allclose(mat.transpose(-1, -2) @ mat, eye, atol=1e-5)
    assert torch.allclose(torch.det(mat), torch.ones(50), atol=1e-5)


class TestRotationErrorMagnitude:
  def test_matches_quat_error_magnitude(self):
    torch.manual_seed(3)
    q1 = torch.randn(200, 4)
    q1 = q1 / q1.norm(dim=-1, keepdim=True)
    q2 = torch.randn(200, 4)
    q2 = q2 / q2.norm(dim=-1, keepdim=True)
    err_quat = quat_error_magnitude(q1, q2)
    err_mat = rotation_error_magnitude(matrix_from_quat(q1), matrix_from_quat(q2))
    assert torch.allclose(err_quat, err_mat, atol=1e-5)

  def test_pi_for_180_degree_rotation(self):
    m1 = torch.eye(3).unsqueeze(0)
    m2 = torch.tensor([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]]).unsqueeze(0)
    err = rotation_error_magnitude(m1, m2)
    assert torch.allclose(err, torch.tensor([torch.pi]), atol=1e-3)


class TestReanchorTargets:
  def test_reanchor_follows_predicted_root(self):
    torch.manual_seed(7)
    bodies = NUM_BODIES
    target_pos = torch.randn(4, bodies, 3)
    target_quat = torch.randn(4, bodies, 4)
    target_quat = target_quat / target_quat.norm(dim=-1, keepdim=True)
    vel = torch.randn(4, bodies, 3)
    root = torch.cat([target_pos[:, 0], target_quat[:, 0]], dim=-1)

    tgt_pos, tgt_mat, *_ = _reanchor_targets(target_pos, target_quat, vel, vel, root)

    assert torch.allclose(tgt_pos, target_pos, atol=1e-5)
    assert torch.allclose(tgt_mat, matrix_from_quat(target_quat), atol=1e-5)

    turn = torch.tensor([0.6, 0.0, 0.0, 0.8]).expand(4, bodies, 4)
    root[:, 3:] = quat_mul(turn[:, 0], target_quat[:, 0])
    *_, lin_vel, ang_vel = _reanchor_targets(target_pos, target_quat, vel, vel, root)
    assert torch.allclose(lin_vel, quat_apply(turn, vel), atol=1e-5)
    assert torch.allclose(ang_vel, quat_apply(turn, vel), atol=1e-5)
