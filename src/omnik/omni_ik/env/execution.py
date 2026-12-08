"""Turn a normalized joint-position goal into an absolute chart and interval velocity."""

from __future__ import annotations

import mujoco
import torch
from torch import nn


def rotation_blocks_from_kinematics(model) -> list[int]:
  """3-DOF rotation blocks for ball joints and the rotational part of a free joint."""
  kinds = model["jnt_type"]
  addresses = model["jnt_dofadr"]
  blocks = []
  ball = int(mujoco.mjtJoint.mjJNT_BALL)
  free = int(mujoco.mjtJoint.mjJNT_FREE)
  for joint_id, kind in enumerate(kinds):
    kind = int(kind)
    start = int(addresses[joint_id])
    if kind == ball:
      blocks.append(start)
    elif kind == free:
      blocks.append(start + 3)
  return blocks


class JointGoalExecutor(nn.Module):
  """Absolute neutral-chart goal from ``action * scale + offset``.

  Interval velocity is the chart change from the measured position divided by
  ``dt``. ``dt`` does not scale the position goal. Hinge and slide joints use
  that difference directly. Ball and free rotation blocks are left to the same
  chart difference when no orientation transport is required by the caller.
  """

  def __init__(self, nv, dt, scale, offset, rotation_blocks=None):
    super().__init__()
    self.nv = int(nv)
    self.dt = float(dt)
    if self.nv < 1 or not self.dt > 0:
      raise ValueError("JointGoalExecutor needs a positive nv and dt")
    scale = torch.as_tensor(scale, dtype=torch.float32).reshape(-1)
    offset = torch.as_tensor(offset, dtype=torch.float32).reshape(-1)
    if scale.shape != (self.nv,) or offset.shape != (self.nv,):
      raise ValueError("scale and offset must have length nv")
    self.register_buffer("scale", scale)
    self.register_buffer("offset", offset)
    self.rotation_blocks = tuple(int(start) for start in (rotation_blocks or []))

  def forward(self, state, action):
    if state.shape[-1] != 2 * self.nv or action.shape[-1] != self.nv:
      raise ValueError("Expected state [...,2*nv] and action [...,nv]")
    scale = self.scale.to(dtype=action.dtype, device=action.device)
    offset = self.offset.to(dtype=action.dtype, device=action.device)
    goal = action * scale + offset
    current = state[..., : self.nv]
    velocity = (goal - current) / self.dt
    return torch.cat([goal, velocity], dim=-1)
