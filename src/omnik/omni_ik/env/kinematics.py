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

    self._build_depth_groups()

  def _build_depth_groups(self):
    # Parents are always at the preceding depth. Group bodies by their joint
    # sequence so siblings share tensor operations, including fixed bodies as
    # identity hinges. No per-body traversal remains in the forward graph.
    depths = [0] * len(self.body_parentid)
    levels = []
    for body in range(1, len(depths)):
      depths[body] = depths[self.body_parentid[body]] + 1
    previous, packed = [0], [0]
    for depth in range(1, max(depths) + 1):
      groups = {}
      for body in range(1, len(depths)):
        if depths[body] != depth:
          continue
        first = self.body_jntadr[body]
        joints = tuple(range(first, first + self.body_jntnum[body])) or (-1,)
        signature = tuple(self.jnt_type[j] if j >= 0 else 3 for j in joints)
        groups.setdefault(signature, []).append((body, joints))
      modules, current = [], []
      for signature, entries in groups.items():
        bodies = [body for body, _ in entries]
        parents = [previous.index(self.body_parentid[body]) for body in bodies]
        modules.append(_BodyBatch(self, bodies, parents, signature, entries))
        current.extend(bodies)
      levels.append(nn.ModuleList(modules))
      previous = current
      packed.extend(current)
    self.depth_groups = nn.ModuleList(levels)
    for name, indices in [
      ("_world_indices", [packed.index(i) for i in range(len(packed))]),
      ("_body_indices", list(self.body_order)),
      ("_eef_indices", list(self.eef_body_ids)),
    ]:
      self.register_buffer(name, torch.tensor(indices, dtype=torch.long), persistent=False)

  def _world_body_state(self, state):
    """Compute world bodies in batches at each depth, then restore body order."""
    chart, velocity = state.split(self.nv, dim=-1)
    # The last coordinate is a constant zero for identity hinges on fixed bodies.
    chart = torch.cat([chart, chart.new_zeros((*chart.shape[:-1], 1))], -1)
    velocity = torch.cat([velocity, velocity.new_zeros((*velocity.shape[:-1], 1))], -1)
    zero = state.new_zeros((*state.shape[:-1], 1, 3))
    identity = torch.cat([state.new_ones((*state.shape[:-1], 1, 1)), zero], -1)
    previous = (zero, identity, zero, zero)
    levels = [previous]
    for groups in self.depth_groups:
      outputs = [group(chart, velocity, previous) for group in groups]
      previous = tuple(torch.cat(parts, dim=-2) for parts in zip(*outputs))
      levels.append(previous)
    return tuple(
      torch.cat(parts, dim=-2).index_select(-2, self._world_indices)
      for parts in zip(*levels)
    )

  def body_state(self, state):
    """Return root pose, body xyz/wxyz and world linear/angular velocities."""
    positions, quaternions, linear, angular = self._world_body_state(state)
    root = self.body_order[0]
    aux = torch.cat([positions[..., root, :], quaternions[..., root, :]], -1)
    ordered = [
      values.index_select(-2, self._body_indices)
      for values in [positions, quaternions, linear, angular]
    ]
    return aux, *ordered

  def eef_poses(self, state):
    """Return exact configured site/body-offset EEF xyz+wxyz in world frame.

    Local TCP offsets and orientations come from the compiled MuJoCo model;
    a similarly named body origin is never substituted for a configured site.
    """
    positions, quaternions, _, _ = self._world_body_state(state)
    eef_pos = positions.index_select(-2, self._eef_indices)
    eef_quat = quaternions.index_select(-2, self._eef_indices)
    eef_pos = eef_pos + _rotate(eef_quat, self.eef_position.expand_as(eef_pos))
    eef_quat = _quat_product(
      eef_quat, self.eef_quaternion.to(state).expand_as(eef_quat)
    )
    return torch.cat([eef_pos, eef_quat], dim=-1)


class _BodyBatch(nn.Module):
  """Bodies at one depth with the same ordered joint types."""

  def __init__(self, fk, bodies, parents, signature, entries):
    super().__init__()
    self.register_buffer("parents", torch.tensor(parents, dtype=torch.long), persistent=False)
    self.register_buffer("position", fk.body_pos[bodies].clone(), persistent=False)
    self.register_buffer("quaternion", fk.body_quat[bodies].clone(), persistent=False)
    self.joints = nn.ModuleList(
      _JointBatch(fk, kind, [joints[slot] for _, joints in entries])
      for slot, kind in enumerate(signature)
    )

  def forward(self, chart, velocity, previous):
    parent_p, parent_q, parent_v, omega = [
      value.index_select(-2, self.parents) for value in previous
    ]
    offset = _rotate(parent_q, self.position.expand_as(parent_p))
    pos = parent_p + offset
    quat = _quat_product(parent_q, self.quaternion.to(chart).expand_as(parent_q))
    lin = parent_v + torch.linalg.cross(omega, offset)
    for joint in self.joints:
      pos, quat, lin, omega = joint(chart, velocity, pos, quat, lin, omega)
    return pos, quat, lin, omega


class _JointBatch(nn.Module):
  """Vectorized MuJoCo joint transform, retaining anchor and twist semantics."""

  def __init__(self, fk, kind, joints):
    super().__init__()
    self.kind = kind
    q_width = 7 if kind == 0 else 4 if kind == 1 else 1
    v_width = 6 if kind == 0 else 3 if kind == 1 else 1
    indices, neutral, reference, axes, anchors = [], [], [], [], []
    for joint in joints:
      if joint < 0:
        indices.append([fk.nv])
        neutral.append([0.0])
        reference.append([0.0])
        axes.append([0.0, 0.0, 0.0])
        anchors.append([0.0, 0.0, 0.0])
      else:
        q, v = fk.jnt_qposadr[joint], fk.jnt_dofadr[joint]
        indices.append(list(range(v, v + v_width)))
        neutral.append(fk.neutral[q:q + q_width].tolist())
        reference.append(fk.qpos0[q:q + q_width].tolist())
        axes.append(fk.jnt_axis[joint].tolist())
        anchors.append(fk.jnt_pos[joint].tolist())
    for name, value in [("indices", indices), ("neutral", neutral),
                        ("reference", reference), ("axis", axes), ("anchor", anchors)]:
      self.register_buffer(name, torch.tensor(value, dtype=(
        torch.long if name == "indices" else torch.float32)), persistent=False)

  def forward(self, chart, velocity, pos, quat, lin, omega):
    displacement = chart[..., self.indices]
    speed = velocity[..., self.indices]
    if self.kind == 0:
      pos = self.neutral[..., :3] + displacement[..., :3]
      quat = _quat_product(
        self.neutral[..., 3:7].to(chart).expand_as(quat),
        _rotation_quat(displacement[..., 3:6]),
      )
      return pos, quat, speed[..., :3], _rotate(quat, speed[..., 3:6])
    if self.kind == 2:
      axis = _rotate(quat, self.axis.expand_as(pos))
      delta = axis * (self.neutral + displacement - self.reference)
      return (pos + delta, quat,
              lin + torch.linalg.cross(omega, delta) + axis * speed, omega)
    anchor_offset = self.anchor.expand_as(pos)
    anchor = pos + _rotate(quat, anchor_offset)
    if self.kind == 1:
      turn = _quat_product(self.neutral.to(chart).expand_as(quat),
                           _rotation_quat(displacement))
      new_quat = _quat_product(quat, turn)
      joint_omega = _rotate(new_quat, speed)
    else:
      delta = self.neutral + displacement - self.reference
      turn = _rotation_quat(self.axis * delta)
      new_quat = _quat_product(quat, turn)
      joint_omega = _rotate(quat, self.axis.expand_as(pos)) * speed
    new_pos = anchor - _rotate(new_quat, anchor_offset)
    lin = (lin + torch.linalg.cross(omega, new_pos - pos)
           + torch.linalg.cross(joint_omega, new_pos - anchor))
    return new_pos, new_quat, lin, omega + joint_omega
