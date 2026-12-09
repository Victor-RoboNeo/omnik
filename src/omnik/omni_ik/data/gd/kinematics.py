"""Persistent tensor-only MuJoCo-Warp kinematics for the GD builder."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch

from .math import matrix_to_quaternion, quat_multiply, quat_rotate


class MjlabKinematics:
  """Fixed-capacity GPU FK/Jacobians, without stepping simulation or contacts.

  Only the configured scalar active coordinates can change. Inactive scalar,
  ball and free-joint qpos entries always retain the exact configured neutral.
  ``evaluate`` returns live CUDA tensors, never a NumPy diagnostic round trip.
  """

  def __init__(self, robot, *, device, capacity):
    if robot.active_ball_names or robot.free_base is not None:
      raise ValueError("build_gd requires scalar active joints and a fixed base")
    if len(robot.active_qpos) != len(robot.active_dofs) or not len(robot.active_qpos):
      raise ValueError("build_gd requires nonempty scalar qpos/DOF mappings")
    self.device = torch.device(device)
    if self.device.type != "cuda" or not torch.cuda.is_available():
      raise RuntimeError("build_gd requires an available CUDA GPU")
    if self.device.index is None:
      self.device = torch.device("cuda", torch.cuda.current_device())
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
      raise ValueError("capacity must be a positive integer")
    import mujoco
    import mujoco_warp as mjwarp
    import warp as wp

    self.robot, self.capacity = robot, capacity
    self.wp, self.mjwarp = wp, mjwarp
    wp.init()
    self.stream = torch.cuda.Stream(device=self.device)
    self.wp_stream = wp.stream_from_torch(self.stream)
    data = mujoco.MjData(robot.model)
    data.qpos[:] = robot.neutral
    mujoco.mj_kinematics(robot.model, data)
    mujoco.mj_comPos(robot.model, data)
    with self.scope():
      self.model = mjwarp.put_model(robot.model)
      self.data = mjwarp.put_data(robot.model, data, nworld=capacity,
        nconmax=0, nccdmax=0, njmax=0, naconmax=0, naccdmax=0)
      self.qpos = wp.to_torch(self.data.qpos)
      self.neutral = torch.as_tensor(robot.neutral.copy(), device=self.device, dtype=torch.float32)
      self.active_qpos = torch.as_tensor(robot.active_qpos, device=self.device, dtype=torch.long)
      self.active_dofs = torch.as_tensor(robot.active_dofs, device=self.device, dtype=torch.long)
      self.jacp = [wp.zeros((capacity, 3, robot.model.nv), dtype=float) for _ in robot.eefs]
      self.jacr = [wp.zeros((capacity, 3, robot.model.nv), dtype=float) for _ in robot.eefs]
      self.points = [wp.zeros(capacity, dtype=wp.vec3) for _ in robot.eefs]
      self.jacp_views = [wp.to_torch(value) for value in self.jacp]
      self.jacr_views = [wp.to_torch(value) for value in self.jacr]
      self.point_views = [wp.to_torch(value) for value in self.points]
      self.bodies, self.offsets, self.orientations = [], {}, {}
      for e, (kind, index, offset, orientation) in enumerate(robot.eefs):
        body = int(robot.model.site_bodyid[index]) if kind == "site" else index
        self.bodies.append(wp.array(np.full(capacity, body, dtype=np.int32), dtype=wp.int32))
        if kind == "body":
          quaternion = orientation.as_quat()[[3, 0, 1, 2]]
          self.offsets[e] = torch.as_tensor(offset.copy(), device=self.device, dtype=torch.float32).expand(capacity, -1).contiguous()
          self.orientations[e] = torch.as_tensor(quaternion, device=self.device, dtype=torch.float32).expand(capacity, -1).contiguous()
      self.site_position = wp.to_torch(self.data.site_xpos)
      self.site_matrix = wp.to_torch(self.data.site_xmat)
      self.body_position = wp.to_torch(self.data.xpos)
      self.body_quaternion = wp.to_torch(self.data.xquat)
      self.qpos.copy_(self.neutral.expand(capacity, -1))

  @contextmanager
  def scope(self):
    with torch.cuda.device(self.device), torch.cuda.stream(self.stream), \
         self.wp.ScopedDevice(str(self.device)), self.wp.ScopedStream(self.wp_stream):
      yield

  def evaluate(self, active_qpos, *, with_jacobian=True):
    """Return poses [B,E,7] and world geometric Jacobians [B,E,6,n].

    The caller operates inside ``scope()``. This separate accepted-state input
    prevents rejected trial FK state from becoming the next iterate's Jacobian.
    """
    if active_qpos.shape != (self.capacity, len(self.robot.active_qpos)):
      raise ValueError("active_qpos must match the fixed GPU capacity")
    self.qpos.copy_(self.neutral.expand(self.capacity, -1))
    self.qpos[:, self.active_qpos] = active_qpos.float()
    self.mjwarp.kinematics(self.model, self.data)
    if with_jacobian:
      self.mjwarp.com_pos(self.model, self.data)
    poses, jacobians = [], []
    for e, (kind, index, _, _) in enumerate(self.robot.eefs):
      if kind == "site":
        position = self.site_position[:, index]
        quaternion = matrix_to_quaternion(self.site_matrix[:, index].reshape(-1, 3, 3))
      else:
        source = self.body_quaternion[:, index]
        position = self.body_position[:, index] + quat_rotate(source, self.offsets[e])
        quaternion = quat_multiply(source, self.orientations[e])
      poses.append(torch.cat((position, quaternion), dim=-1))
      if with_jacobian:
        self.point_views[e].copy_(position)
        self.mjwarp.jac(self.model, self.data, self.jacp[e], self.jacr[e],
                       self.points[e], self.bodies[e])
        jacobians.append(torch.cat((self.jacp_views[e], self.jacr_views[e]), dim=1)
                         .index_select(-1, self.active_dofs))
    return torch.stack(poses, dim=1), torch.stack(jacobians, dim=1) if with_jacobian else None

  def describe(self):
    return dict(backend="mjlab/mujoco_warp+torch", device=str(self.device),
      gpu=torch.cuda.get_device_name(self.device), capacity=self.capacity,
      fk_dtype="float32", solve_dtype="float64", gpu_collisions=False,
      active_qpos_indices=self.robot.active_qpos.tolist(),
      active_dof_indices=self.robot.active_dofs.tolist())
