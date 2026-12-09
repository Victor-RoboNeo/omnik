"""Differentiable MuJoCo body kinematics for the original tracking reward."""

from __future__ import annotations

import torch
from torch import nn

from omnik.omni_ik.world_model.world_model import _quat_product, _rotation_quat


def _rotate(quaternion, vector):
  vector = vector.to(quaternion)
  cross = torch.linalg.cross(quaternion[..., 1:], vector)
  return vector + 2 * (
    quaternion[..., :1] * cross + torch.linalg.cross(quaternion[..., 1:], cross)
  )


class DifferentiableKinematics(nn.Module):
  """World body poses/twists from the robot's neutral chart and velocity.

  This adapter handles fixed, hinge, slide, ball and free joints. All constants
  come from the compiled model, so no XML paths or mesh assets are needed during
  imagined rollouts. Returned body zero is the robot root used by SuperMimic.
  """

  def __init__(self, spec):
    super().__init__()
    self.nv = int(spec["nv"])
    for name in ["neutral", "qpos0", "body_pos", "body_quat", "jnt_pos", "jnt_axis"]:
      self.register_buffer(name, torch.tensor(spec[name], dtype=torch.float32))
    for name in [
      "body_parentid",
      "body_jntadr",
      "body_jntnum",
      "jnt_type",
      "jnt_qposadr",
      "jnt_dofadr",
      "body_order",
    ]:
      setattr(self, name, tuple(int(x) for x in spec[name]))
    limits = [
      [-torch.inf if lo is None else lo, torch.inf if hi is None else hi]
      for lo, hi in spec["soft_joint_pos_limits"]
    ]
    self.register_buffer(
      "soft_joint_pos_limits", torch.tensor(limits, dtype=torch.float32)
    )
    self.eef_names = tuple(item["name"] for item in spec["end_effectors"])
    self.eef_body_ids = tuple(int(item["body_id"]) for item in spec["end_effectors"])
    self.register_buffer(
      "eef_position",
      torch.tensor([item["position"] for item in spec["end_effectors"]], dtype=torch.float32),
    )
    self.register_buffer(
      "eef_quaternion",
      torch.tensor([item["quaternion"] for item in spec["end_effectors"]], dtype=torch.float32),
    )

  def _world_body_state(self, state):
    """Compute all compiled bodies, including world, in MuJoCo body order."""
    chart, velocity = state.split(self.nv, dim=-1)
    zero = state.new_zeros((*state.shape[:-1], 3))
    identity = torch.cat([state.new_ones((*state.shape[:-1], 1)), zero], -1)
    positions, quaternions, linear, angular = [zero], [identity], [zero], [zero]
    for body in range(1, len(self.body_parentid)):
      parent = self.body_parentid[body]
      parent_p, parent_q = positions[parent], quaternions[parent]
      offset = _rotate(parent_q, self.body_pos[body].expand_as(zero))
      pos = parent_p + offset
      quat = _quat_product(parent_q, self.body_quat[body].to(state).expand_as(identity))
      omega = angular[parent]
      lin = linear[parent] + torch.linalg.cross(omega, offset)
      first = self.body_jntadr[body]
      for joint in range(first, first + self.body_jntnum[body]):
        kind = self.jnt_type[joint]
        q, v = self.jnt_qposadr[joint], self.jnt_dofadr[joint]
        if kind == 0:  # MuJoCo free: world translation, local angular velocity.
          pos = self.neutral[q : q + 3] + chart[..., v : v + 3]
          quat = _quat_product(
            self.neutral[q + 3 : q + 7].to(state).expand_as(identity),
            _rotation_quat(chart[..., v + 3 : v + 6]),
          )
          lin = velocity[..., v : v + 3]
          omega = _rotate(quat, velocity[..., v + 3 : v + 6])
          continue
        if kind == 2:  # slide
          axis = _rotate(quat, self.jnt_axis[joint].expand_as(zero))
          displacement = axis * (
            self.neutral[q] + chart[..., v : v + 1] - self.qpos0[q]
          )
          pos = pos + displacement
          lin = (
            lin
            + torch.linalg.cross(omega, displacement)
            + axis * velocity[..., v : v + 1]
          )
          continue
        anchor = pos + _rotate(quat, self.jnt_pos[joint].expand_as(zero))
        if kind == 1:  # ball
          turn = _quat_product(
            self.neutral[q : q + 4].to(state).expand_as(identity),
            _rotation_quat(chart[..., v : v + 3]),
          )
          new_quat = _quat_product(quat, turn)
          joint_omega = _rotate(new_quat, velocity[..., v : v + 3])
        else:  # hinge
          delta = self.neutral[q] + chart[..., v : v + 1] - self.qpos0[q]
          turn = _rotation_quat(self.jnt_axis[joint] * delta)
          new_quat = _quat_product(quat, turn)
          joint_omega = (
            _rotate(quat, self.jnt_axis[joint].expand_as(zero))
            * velocity[..., v : v + 1]
          )
        new_pos = anchor - _rotate(new_quat, self.jnt_pos[joint].expand_as(zero))
        lin = (
          lin
          + torch.linalg.cross(omega, new_pos - pos)
          + torch.linalg.cross(joint_omega, new_pos - anchor)
        )
        omega, pos, quat = omega + joint_omega, new_pos, new_quat
      positions.append(pos)
      quaternions.append(quat)
      linear.append(lin)
      angular.append(omega)
    return positions, quaternions, linear, angular

  def body_state(self, state):
    """Return root pose, body xyz/wxyz and world linear/angular velocities."""
    positions, quaternions, linear, angular = self._world_body_state(state)
    root = self.body_order[0]
    aux = torch.cat([positions[root], quaternions[root]], -1)
    ordered = [
      torch.stack([values[i] for i in self.body_order], dim=-2)
      for values in [positions, quaternions, linear, angular]
    ]
    return aux, *ordered

  def eef_poses(self, state):
    """Return exact configured site/body-offset EEF xyz+wxyz in world frame.

    Local TCP offsets and orientations come from the compiled MuJoCo model;
    a similarly named body origin is never substituted for a configured site.
    """
    positions, quaternions, _, _ = self._world_body_state(state)
    eef_pos = torch.stack([positions[i] for i in self.eef_body_ids], dim=-2)
    eef_quat = torch.stack([quaternions[i] for i in self.eef_body_ids], dim=-2)
    eef_pos = eef_pos + _rotate(eef_quat, self.eef_position.expand_as(eef_pos))
    eef_quat = _quat_product(
      eef_quat, self.eef_quaternion.to(state).expand_as(eef_quat)
    )
    return torch.cat([eef_pos, eef_quat], dim=-1)
