"""Offline, batched multi-EEF IK using mjlab's MuJoCo Warp/Torch stack.

This module deliberately does not use an Action or advance the simulator.
Every iteration writes qpos, runs kinematics/com_pos, evaluates all world-frame
Jacobians, and performs one joint solve. Only scalar active joints are supported;
locked free/ball joints keep their full MuJoCo qpos representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch


def normal_equations(jacobian, error, weights, displacement, diagonal, damping,
                     temporal_weight):
  """J' W J + damping**2 I + mu D, J' W e - mu D (q-q_prev).

  ``weights`` are entries of W, not residual multipliers. ``diagonal`` is
  per-branch D, including a zero row for seeds without a previous-frame reference.
  This pure tensor helper can also be checked on CPU in float64.
  """
  jt = jacobian.transpose(-1, -2)
  weighted = jt * weights.unsqueeze(-2)
  regularizer = temporal_weight * diagonal
  a = weighted @ jacobian + torch.diag_embed(regularizer + damping**2)
  b = (weighted @ error.unsqueeze(-1)).squeeze(-1) - regularizer * displacement
  return a, b


def reference_bounds(ranges, previous, reference_mask, velocity, dt):
  """Intersect joint ranges with a window about an immutable frame reference."""
  previous = np.asarray(previous, dtype=float)
  mask = np.asarray(reference_mask, dtype=bool)
  ranges = np.asarray(ranges, dtype=float)
  low = np.broadcast_to(ranges[:, 0], previous.shape).copy()
  high = np.broadcast_to(ranges[:, 1], previous.shape).copy()
  if np.any(mask):
    if not np.isfinite(dt) or dt <= 0:
      raise ValueError("A positive finite reference dt is required")
    window = np.asarray(velocity, dtype=float) * dt
    low[mask] = np.maximum(low[mask], previous[mask] - window)
    high[mask] = np.minimum(high[mask], previous[mask] + window)
  if np.any(low > high):
    raise ValueError("Previous-frame reference has no joint/velocity-feasible window")
  return low, high


@dataclass
class BatchResult:
  qpos: np.ndarray
  converged: np.ndarray
  iterations: np.ndarray
  position_error_m: np.ndarray
  orientation_error_rad: np.ndarray


class MjlabGPUBackend:
  """Persistent GPU model, zero-copy Warp views and optional CUDA graph replay.

  A batch may contain seeds from different trajectories/frames; every row has its
  own goals, masks and fixed reference. The trajectory builder advances temporal
  warm starts in order, then validates the actual DP predecessor independently.
  """

  def __init__(self, robot, *, device="cuda:0", batch_size=256, damping=0.02,
               temporal_weight=1e-5, temporal_joint_weights=None, max_dq=0.2,
               position_weight=1.0, orientation_weight=0.3, cuda_graph=True):
    if robot.active_ball_names or robot.free_base is not None:
      raise ValueError("build_mjlab_gpu supports scalar active joints only; active ball/free-base coordinates are unsupported")
    if len(robot.active_qpos) != len(robot.active_dofs) or not len(robot.active_qpos):
      raise ValueError("Expected nonempty scalar active qpos/DOF mappings")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
      raise ValueError("gpu_batch_size must be a positive integer")
    for value, name, allow_zero in (
      (damping, "damping", False), (temporal_weight, "temporal_weight", True),
      (max_dq, "max_dq", False), (position_weight, "position_weight", False),
      (orientation_weight, "orientation_weight", False),
    ):
      if not np.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    weights = np.asarray(1.0 if temporal_joint_weights is None else temporal_joint_weights, float)
    if weights.size == 1:
      weights = np.full(len(robot.active_names), weights.item())
    if weights.shape != (len(robot.active_names),) or not np.isfinite(weights).all() or np.any(weights < 0):
      raise ValueError("temporal_joint_weights must be nonnegative scalar or active-joint-order vector")
    self.device = torch.device(device)
    if self.device.type != "cuda" or not torch.cuda.is_available():
      raise RuntimeError("build_mjlab_gpu requires a CUDA GPU; run inside a Slurm GPU allocation")
    if self.device.index is None:
      self.device = torch.device("cuda", torch.cuda.current_device())
    # Lazy imports keep the normal omni_ik commands independent of the GPU stack.
    import mujoco
    import mujoco_warp as mjwarp
    import warp as wp
    from mjlab.utils.lab_api.math import (
      compute_pose_error,
      quat_apply,
      quat_from_matrix,
      quat_mul,
    )

    self.robot, self.mjwarp, self.wp = robot, mjwarp, wp
    self.pose_error, self.quat_apply = compute_pose_error, quat_apply
    self.quat_from_matrix, self.quat_mul = quat_from_matrix, quat_mul
    self.batch_size, self.damping, self.temporal_weight = batch_size, damping, temporal_weight
    self.temporal_joint_weights = weights
    self.max_dq = float(max_dq)
    self.position_weight, self.orientation_weight = position_weight, orientation_weight
    self.cuda_graph = bool(cuda_graph)
    wp.init()
    self.stream = torch.cuda.Stream(device=self.device)
    self.wp_stream = wp.stream_from_torch(self.stream)
    self.buffers = {}
    self.statistics = dict(batches=0, seeds=0, solve_wall_s=0.0, graph_captures=0,
                           graph_setup_s=0.0)
    with wp.ScopedDevice(str(self.device)), torch.cuda.stream(self.stream), wp.ScopedStream(self.wp_stream):
      self.model = mjwarp.put_model(robot.model)
    self.cpu_data = mujoco.MjData(robot.model)
    self.cpu_data.qpos[:] = robot.neutral
    mujoco.mj_kinematics(robot.model, self.cpu_data)
    mujoco.mj_comPos(robot.model, self.cpu_data)

  def describe(self):
    return dict(
      backend="mjlab/mujoco_warp+torch", device=str(self.device),
      gpu=torch.cuda.get_device_name(self.device), gpu_batch_size=self.batch_size,
      active_joints=list(self.robot.active_names), active_qpos_indices=self.robot.active_qpos.tolist(),
      active_dof_indices=self.robot.active_dofs.tolist(), dtype="float32",
      damping=self.damping, damping_diagonal=self.damping**2,
      temporal_weight=self.temporal_weight, temporal_joint_weights=self.temporal_joint_weights.tolist(),
      position_weight=self.position_weight, orientation_weight=self.orientation_weight,
      weight_convention="diagonal entries of W, not squared residual multipliers",
      max_dq=self.max_dq, cuda_graph=self.cuda_graph,
    )

  def _buffer(self, capacity):
    if capacity not in self.buffers:
      self.buffers[capacity] = _Batch(self, capacity)
    return self.buffers[capacity]

  @torch.inference_mode()
  def refine(self, seeds, goals, pmask, omask, *, previous=None, reference_mask=None,
             velocity=None, dt=1.0, max_iterations=80, position_tolerance=0.001,
             orientation_tolerance=np.pi / 900):
    seeds = np.asarray(seeds, dtype=float)
    n, nq, eefs = len(seeds), self.robot.model.nq, len(self.robot.eefs)
    if seeds.shape != (n, nq) or not n or not np.isfinite(seeds).all():
      raise ValueError(f"seeds must be nonempty finite [N,{nq}]")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
      raise ValueError("max_iterations must be a positive integer")
    for value in (position_tolerance, orientation_tolerance):
      if not np.isfinite(value) or value <= 0:
        raise ValueError("IK tolerances must be finite and positive")
    goals = np.broadcast_to(np.asarray(goals, float), (n, eefs, 7)).copy()
    pmask = np.broadcast_to(np.asarray(pmask, bool), (n, eefs))
    omask = np.broadcast_to(np.asarray(omask, bool), (n, eefs))
    if not np.isfinite(goals[..., :3][pmask]).all():
      raise ValueError("Constrained target positions must be finite")
    quat = goals[..., 3:]
    norm = np.linalg.norm(quat, axis=-1)
    if np.any(~np.isfinite(quat[omask])) or np.any(norm[omask] < 1e-10):
      raise ValueError("Constrained target orientations must be nonzero finite quaternions")
    goals[..., :3] = np.where(pmask[..., None], goals[..., :3], 0.0)
    goals[..., 3:] = np.where(omask[..., None], quat / np.maximum(norm[..., None], 1e-10), [1., 0., 0., 0.])
    previous = seeds if previous is None else np.asarray(previous, float)
    mask = np.zeros(n, bool) if reference_mask is None else np.asarray(reference_mask, bool)
    if previous.shape != seeds.shape or not np.isfinite(previous).all() or mask.shape != (n,):
      raise ValueError("previous must be finite [N,nq] and reference_mask [N]")
    velocity = np.full(self.robot.model.nv, np.inf) if velocity is None else np.broadcast_to(np.asarray(velocity, float), (self.robot.model.nv,))
    if np.isnan(velocity).any() or np.any(velocity <= 0):
      raise ValueError("velocity limits must be positive (infinity is allowed)")
    low, high = reference_bounds(self.robot.ranges, previous[:, self.robot.active_qpos],
                                mask, velocity[self.robot.active_dofs], dt)
    result = []
    start = perf_counter()
    with torch.cuda.device(self.device), torch.cuda.stream(self.stream), self.wp.ScopedDevice(str(self.device)), self.wp.ScopedStream(self.wp_stream):
      for offset in range(0, n, self.batch_size):
        end = min(n, offset + self.batch_size)
        count = end - offset
        capacity = min(self.batch_size, max(1, 1 << (count - 1).bit_length()))
        buf = self._buffer(capacity)
        buf.load(seeds[offset:end], goals[offset:end], pmask[offset:end], omask[offset:end],
                 previous[offset:end], mask[offset:end], low[offset:end], high[offset:end],
                 position_tolerance, orientation_tolerance)
        buf.run(max_iterations)
        # A single packed host transfer per batch, never in the iteration loop.
        packed = torch.cat((buf.best_q, buf.best_pe, buf.best_oe,
                            buf.steps[:, None].float()), dim=1)[:count].cpu().numpy()
        result.append(packed)
        self.statistics["batches"] += 1
    self.statistics["seeds"] += n
    self.statistics["solve_wall_s"] += perf_counter() - start
    packed = np.concatenate(result)
    pe, oe = packed[:, nq:nq + eefs], packed[:, nq + eefs:nq + 2 * eefs]
    converged = np.all(pe <= position_tolerance, axis=1) & np.all(oe <= orientation_tolerance, axis=1)
    # Restore exact locked coordinates and snap FP32 boundary roundoff into
    # the original float64 frame window. Candidate FK/collisions are checked
    # independently by the builder after this conversion.
    qpos = np.repeat(self.robot.neutral[None], n, axis=0)
    qpos[:, self.robot.active_qpos] = np.clip(packed[:, :nq][:, self.robot.active_qpos], low, high)
    return BatchResult(qpos, converged,
                       packed[:, -1].astype(int), pe, oe)

  @torch.inference_mode()
  def fk_jacobian(self, qpos):
    """Diagnostic FK/Jacobian, with full nv columns for native MuJoCo comparison."""
    qpos = np.asarray(qpos, float)
    if qpos.ndim != 2 or qpos.shape[1] != self.robot.model.nq or not len(qpos) or not np.isfinite(qpos).all():
      raise ValueError("qpos must be nonempty finite [N,nq]")
    poses, jacobians = [], []
    with torch.cuda.device(self.device), torch.cuda.stream(self.stream), self.wp.ScopedDevice(str(self.device)), self.wp.ScopedStream(self.wp_stream):
      for start in range(0, len(qpos), self.batch_size):
        rows = qpos[start:start + self.batch_size]
        buf = self._buffer(len(rows))
        buf.q.copy_(torch.as_tensor(rows, device=self.device, dtype=torch.float32))
        p, j = buf.kinematics()
        poses.append(p.cpu().numpy())
        jacobians.append(j.cpu().numpy())
    return np.concatenate(poses), np.concatenate(jacobians)


class _Batch:
  def __init__(self, backend, capacity):
    self.b, self.capacity = b, n = backend, capacity
    wp, robot, dev = b.wp, b.robot, b.device
    self.data = b.mjwarp.put_data(robot.model, b.cpu_data, nworld=n, nconmax=0,
                                 nccdmax=0, njmax=0, naconmax=0, naccdmax=0)
    self.q = wp.to_torch(self.data.qpos)
    self.active_q = torch.as_tensor(robot.active_qpos, device=dev)
    self.active_dof = torch.as_tensor(robot.active_dofs, device=dev)
    self.neutral = torch.as_tensor(robot.neutral, device=dev, dtype=torch.float32)
    self.targets = torch.zeros((n, len(robot.eefs), 7), device=dev)
    self.pmask = torch.zeros((n, len(robot.eefs)), dtype=torch.bool, device=dev)
    self.omask = torch.zeros_like(self.pmask)
    self.previous = torch.zeros((n, len(robot.active_qpos)), device=dev)
    self.diagonal = torch.zeros_like(self.previous)
    self.low, self.high = torch.zeros_like(self.previous), torch.zeros_like(self.previous)
    self.weights = torch.zeros((n, 6 * len(robot.eefs)), device=dev)
    self.ptol, self.otol = torch.ones((), device=dev), torch.ones((), device=dev)
    self.seed = torch.zeros_like(self.q)
    self.best_q = torch.zeros_like(self.q)
    self.best_score = torch.full((n,), torch.inf, device=dev)
    self.best_pe = torch.zeros_like(self.pmask, dtype=torch.float32)
    self.best_oe = torch.zeros_like(self.best_pe)
    self.steps = torch.zeros(n, device=dev, dtype=torch.int32)
    self.graphs = {}
    self.jacp = [wp.zeros((n, 3, robot.model.nv), dtype=float) for _ in robot.eefs]
    self.jacr = [wp.zeros((n, 3, robot.model.nv), dtype=float) for _ in robot.eefs]
    self.points = [wp.zeros(n, dtype=wp.vec3) for _ in robot.eefs]
    self.bodies = []
    for kind, idx, _, _ in robot.eefs:
      body = int(robot.model.site_bodyid[idx]) if kind == "site" else idx
      self.bodies.append(wp.array(np.full(n, body, dtype=np.int32), dtype=wp.int32))
    self.point_views = [wp.to_torch(p) for p in self.points]
    self.jacp_views = [wp.to_torch(p) for p in self.jacp]
    self.jacr_views = [wp.to_torch(p) for p in self.jacr]
    self.site_pos, self.site_mat = wp.to_torch(self.data.site_xpos), wp.to_torch(self.data.site_xmat)
    self.body_pos, self.body_quat = wp.to_torch(self.data.xpos), wp.to_torch(self.data.xquat)
    self.offsets, self.orientations = {}, {}
    for e, (kind, _, offset, orient) in enumerate(robot.eefs):
      if kind == "body":
        self.offsets[e] = torch.as_tensor(offset, device=dev, dtype=torch.float32).expand(n, -1).contiguous()
        from omnik.ik_gen.kinematics import wxyz
        self.orientations[e] = torch.as_tensor(wxyz(orient), device=dev, dtype=torch.float32).expand(n, -1).contiguous()

  def load(self, seeds, goals, pmask, omask, previous, mask, low, high, ptol, otol):
    def put(destination, value):
      value = np.asarray(value)
      if len(value) < self.capacity:
        value = np.concatenate((value, np.repeat(value[-1:], self.capacity - len(value), axis=0)))
      destination.copy_(torch.as_tensor(value.copy(), device=destination.device, dtype=destination.dtype))

    full = np.repeat(self.b.robot.neutral[None], len(seeds), axis=0)
    full[:, self.b.robot.active_qpos] = np.clip(seeds[:, self.b.robot.active_qpos], low, high)
    put(self.seed, full)
    put(self.targets, goals)
    put(self.pmask, pmask)
    put(self.omask, omask)
    put(self.previous, previous[:, self.b.robot.active_qpos])
    put(self.diagonal, mask[:, None] * self.b.temporal_joint_weights[None])
    put(self.low, low)
    put(self.high, high)
    self.ptol.fill_(ptol)
    self.otol.fill_(otol)
    w = torch.cat((self.pmask[..., None].expand(-1, -1, 3) * self.b.position_weight,
                   self.omask[..., None].expand(-1, -1, 3) * self.b.orientation_weight), dim=-1)
    self.weights.copy_(w.reshape(self.capacity, -1))

  def kinematics(self):
    b = self.b
    b.mjwarp.kinematics(b.model, self.data)
    b.mjwarp.com_pos(b.model, self.data)
    poses, jacobians = [], []
    for e, (kind, idx, _, _) in enumerate(b.robot.eefs):
      if kind == "site":
        pos = self.site_pos[:, idx]
        quat = b.quat_from_matrix(self.site_mat[:, idx].reshape(-1, 3, 3))
      else:
        source = self.body_quat[:, idx]
        pos = self.body_pos[:, idx] + b.quat_apply(source, self.offsets[e])
        quat = b.quat_mul(source, self.orientations[e])
      self.point_views[e].copy_(pos)
      b.mjwarp.jac(b.model, self.data, self.jacp[e], self.jacr[e], self.points[e], self.bodies[e])
      poses.append(torch.cat((pos, quat), dim=-1))
      jacobians.append(torch.cat((self.jacp_views[e], self.jacr_views[e]), dim=1))
    return torch.stack(poses, dim=1), torch.stack(jacobians, dim=1)

  def evaluate(self):
    poses, jacobian = self.kinematics()
    pe, oe = self.b.pose_error(poses[..., :3].reshape(-1, 3), poses[..., 3:].reshape(-1, 4),
                               self.targets[..., :3].reshape(-1, 3), self.targets[..., 3:].reshape(-1, 4))
    pe, oe = pe.reshape(self.capacity, -1, 3), oe.reshape(self.capacity, -1, 3)
    pe = torch.where(self.pmask[..., None], pe, 0.0)
    oe = torch.where(self.omask[..., None], oe, 0.0)
    pn, on = pe.norm(dim=-1), oe.norm(dim=-1)
    score = ((pn / self.ptol)**2 + (on / self.otol)**2).sum(dim=-1)
    better = torch.isfinite(score) & (score < self.best_score)
    self.best_score.copy_(torch.where(better, score, self.best_score))
    self.best_q.copy_(torch.where(better[:, None], self.q, self.best_q))
    self.best_pe.copy_(torch.where(better[:, None], pn, self.best_pe))
    self.best_oe.copy_(torch.where(better[:, None], on, self.best_oe))
    done = (pn <= self.ptol).all(dim=-1) & (on <= self.otol).all(dim=-1)
    error = torch.cat((pe, oe), dim=-1).reshape(self.capacity, -1)
    return error, jacobian.flatten(1, 2).index_select(-1, self.active_dof), done

  def iterate(self):
    error, jacobian, done = self.evaluate()
    q = self.q.index_select(-1, self.active_q)
    a, rhs = normal_equations(jacobian, error, self.weights, q - self.previous,
                               self.diagonal, self.b.damping, self.b.temporal_weight)
    # The damped normal matrix is SPD. This path is capture-safe on BASAL's
    # CUDA 12.6 stack also for 14/18 DOFs, where solve_ex's LU dispatch may
    # allocate outside the captured stream. check_errors=False avoids a host
    # synchronization; failed factors are rejected with the device-side mask.
    factor, info = torch.linalg.cholesky_ex(a, check_errors=False)
    intermediate = torch.linalg.solve_triangular(factor, rhs.unsqueeze(-1), upper=False)
    dq = torch.linalg.solve_triangular(factor.transpose(-1, -2), intermediate, upper=True)
    dq = dq.squeeze(-1)
    valid = (info == 0) & torch.isfinite(dq).all(dim=-1) & ~done
    # Clamp the complete frame displacement separately from this iteration step.
    update = q + dq.clamp(-self.b.max_dq, self.b.max_dq)
    update = torch.maximum(self.low, torch.minimum(self.high, update))
    self.q[:, self.active_q] = torch.where(valid[:, None], update, q)
    self.steps.add_((~done).int())

  def execute(self, iterations):
    self.q.copy_(self.seed)
    self.best_q.copy_(self.seed)
    self.best_score.fill_(torch.inf)
    self.best_pe.fill_(torch.inf)
    self.best_oe.fill_(torch.inf)
    self.steps.zero_()
    for _ in range(iterations):
      self.iterate()
    self.evaluate()  # Re-evaluate the last update; never return stale FK/errors.

  def run(self, iterations):
    if not self.b.cuda_graph:
      self.execute(iterations)
      return
    if iterations not in self.graphs:
      start = perf_counter()
      # Warm up Warp kernels, TorchScript specializations and factorization before
      # capture. All Warp launches use the same stream as Torch.
      self.execute(2)
      self.b.stream.synchronize()
      graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(graph, stream=self.b.stream):
        self.execute(iterations)
      self.graphs[iterations] = graph
      self.b.statistics["graph_captures"] += 1
      self.b.statistics["graph_setup_s"] += perf_counter() - start
    self.graphs[iterations].replay()
