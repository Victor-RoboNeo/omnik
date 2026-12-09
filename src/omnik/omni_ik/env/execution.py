"""Canonical ideal execution of absolute joint-position goals.

This is the common kinematic transition used for collection, direct-goal
evaluation and inference. It does not represent actuator lag or dynamics.
The state is ``[neutral-tangent joint position, joint velocity]``; actions are
normalized absolute position goals, never velocities and never dt-scaled.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from omnik.omni_ik.data.data import action_dof_indices
from omnik.omni_ik.world_model.world_model import (
  _inverse_rotate,
  _quat_product,
  _rotation_quat,
  _rotation_vector,
)


def rotation_blocks_from_kinematics(kinematics):
  """SO(3) chart starts in a compiled MuJoCo kinematic tree."""
  return tuple(
    int(address) + (3 if int(kind) == 0 else 0)
    for kind, address in zip(
      kinematics["jnt_type"], kinematics["jnt_dofadr"], strict=True
    )
    if int(kind) in (0, 1)  # MuJoCo free and ball joints.
  )


class JointGoalExecutor(nn.Module):
  """Reach a position goal during one dt, with interval-consistent velocity.

  Scalar coordinates use backward finite differences. Ball/free rotations use
  the shortest relative SO(3) rotation, expressed at the current joint frame,
  then transport its velocity into the next joint frame as GenCoord does.
  ``forward`` is pure tensor math and CUDA-graph safe; no limits or speed
  clipping are silently inserted into the action semantics. Actions contain
  only configured active DOFs; all other positions are held at current feedback
  and their commanded velocity is zero.
  """

  def __init__(self, nv, dt, action_scale, action_offset, rotation_blocks=(),
               action_dof_indices=None):
    super().__init__()
    self.nv = int(nv)
    self.dt = float(dt)
    self.rotation_blocks = tuple(int(x) for x in rotation_blocks)
    indices = np.asarray(
      list(range(self.nv)) if action_dof_indices is None else action_dof_indices,
      dtype=np.int64,
    )
    if (indices.ndim != 1 or not len(indices) or len(set(indices.tolist())) != len(indices)
        or np.any(indices < 0) or np.any(indices >= self.nv)):
      raise ValueError("Action DOFs must be distinct configured robot DOF indices")
    self.action_dim = len(indices)
    scale = np.asarray(action_scale, dtype=np.float32)
    offset = np.asarray(action_offset, dtype=np.float32)
    if (
      self.nv < 1 or not np.isfinite(self.dt) or self.dt <= 0
      or scale.shape != (self.action_dim,) or offset.shape != (self.action_dim,)
      or not np.isfinite(scale).all() or not np.isfinite(offset).all()
      or np.any(scale <= 0)
    ):
      raise ValueError("Joint-goal execution requires positive active-action scales and dt")
    previous_end = 0
    for start in self.rotation_blocks:
      if start < previous_end or start + 3 > self.nv:
        raise ValueError("SO(3) blocks must be ordered and nonoverlapping")
      previous_end = start + 3
    self.register_buffer("action_scale", torch.from_numpy(scale))
    self.register_buffer("action_offset", torch.from_numpy(offset))
    self.register_buffer("action_dof_indices", torch.from_numpy(indices), persistent=False)
    active = np.zeros(self.nv, dtype=bool)
    active[indices] = True
    self.register_buffer("active_dof_mask", torch.from_numpy(active), persistent=False)

  @classmethod
  def from_model_spec(cls, spec):
    from omnik.omni_ik.world_model.world_model import _rotation_blocks

    return cls(
      spec["nv"], spec["dt"], spec["action_scale"], spec["action_offset"],
      _rotation_blocks(spec.get("dof_schema"), spec["nv"]),
      action_dof_indices(spec, spec["nv"]),
    )

  @classmethod
  def from_policy_spec(cls, spec):
    return cls(
      spec["nv"], spec["dt"], spec["action_scale"], spec["action_offset"],
      rotation_blocks_from_kinematics(spec["kinematics"]),
      action_dof_indices(spec, spec["nv"]),
    )

  def decode(self, action):
    """Decode an action to the canonical neutral-tangent position chart."""
    if action.shape[-1] != self.action_dim:
      raise ValueError("Expected normalized active joint goals [...,action_dim]")
    active_goal = action * self.action_scale + self.action_offset
    goal = action.new_zeros((*action.shape[:-1], self.nv)).index_copy(
      -1, self.action_dof_indices, active_goal)
    parts, cursor = [], 0
    for start in self.rotation_blocks:
      parts.extend([
        goal[..., cursor:start],
        _rotation_vector(_rotation_quat(goal[..., start : start + 3])),
      ])
      cursor = start + 3
    parts.append(goal[..., cursor:])
    return torch.cat(parts, dim=-1)

  def encode(self, position):
    """Select configured active DOFs from a full neutral-tangent position chart."""
    if position.shape[-1] != self.nv:
      raise ValueError("Expected full neutral-tangent positions [...,nv]")
    active_position = position.index_select(-1, self.action_dof_indices)
    return (active_position - self.action_offset) / self.action_scale

  def forward(self, state, action):
    """Return the actually reached ideal state without reading any reference."""
    if state.shape[-1] != 2 * self.nv or action.shape != state.shape[:-1] + (self.action_dim,):
      raise ValueError("Expected state [...,2nv] and action [...,action_dim]")
    position = state[..., :self.nv]
    goal = torch.where(self.active_dof_mask, self.decode(action), position)
    velocities, cursor = [], 0
    for start in self.rotation_blocks:
      velocities.append((goal[..., cursor:start] - position[..., cursor:start]) / self.dt)
      current = _rotation_quat(position[..., start : start + 3])
      current_inv = torch.cat([current[..., :1], -current[..., 1:]], dim=-1)
      delta = _quat_product(current_inv, _rotation_quat(goal[..., start : start + 3]))
      velocity = _rotation_vector(delta) / self.dt
      velocities.append(_inverse_rotate(delta, velocity))
      cursor = start + 3
    velocities.append((goal[..., cursor:] - position[..., cursor:]) / self.dt)
    velocity = torch.where(
      self.active_dof_mask, torch.cat(velocities, dim=-1), torch.zeros_like(position))
    return torch.cat([goal, velocity], dim=-1)
