"""GPU-resident projected LM with per-slot REACH and SMOOTH phases.

Only chunk boundaries expose events to the CPU. A proposal is deliberately not
an accepted trajectory frame: the scheduler must perform native validation and
commit its own immutable history before advancing that trajectory.
"""

from __future__ import annotations

import numpy as np
import torch

from .kinematics import MjlabKinematics
from .math import projected_lm_direction, task_system

FREE, REACH, SMOOTH, READY, FAILED = range(5)
OK, EMPTY_BOUNDS, ITERATION_LIMIT, NUMERICAL_FAILURE = range(4)
REASONS = {OK: "ok", EMPTY_BOUNDS: "empty_bounds",
           ITERATION_LIMIT: "iteration_limit", NUMERICAL_FAILURE: "numerical_failure"}


def _active_vector(value, robot, label, default):
  value = np.asarray(default if value is None else value, dtype=float)
  if value.ndim == 0:
    value = np.full(len(robot.active_qpos), value.item())
  elif value.shape == (robot.model.nv,):
    value = value[robot.active_dofs]
  if value.shape != (len(robot.active_qpos),) or not np.isfinite(value).all() or (value <= 0).any():
    raise ValueError(f"{label} must be a positive scalar, active-joint or full-nv vector")
  return value


class GDBackend:
  """One changing frame per fixed slot; previous references never mutate here."""

  def __init__(self, robot, config, *, device, capacity):
    self.robot, self.config, self.capacity = robot, config, capacity
    self.kinematics = MjlabKinematics(robot, device=device, capacity=capacity)
    self.device = self.kinematics.device
    self.n = len(robot.active_qpos)
    self.e = len(robot.eefs)
    # Leave a small float32-FK margin for the independent native checker.
    self.position_tolerance = .95 * float(config.position_tolerance)
    self.orientation_tolerance = .95 * float(config.orientation_tolerance)
    self.reach_iterations = int(config.reach_iterations)
    self.smooth_iterations = int(config.smooth_iterations)
    self.retry_iterations = int(config.retry_iterations)
    self.chunk = int(config.iteration_chunk)
    self.damping_initial = float(config.damping)
    self.damping_min, self.damping_max = float(config.damping_min), float(config.damping_max)
    self.maximum_fraction = float(config.max_step_fraction)
    self.posture_weight = float(config.posture_weight)
    self.acceleration_weight = float(config.acceleration_weight)
    self.task_metric = float(getattr(config, "smooth_task_metric_weight", 1.))
    self.has_smoothing = self.smooth_iterations > 0 and (
      self.posture_weight > 0 or self.acceleration_weight > 0)
    values = (self.position_tolerance, self.orientation_tolerance,
      self.damping_initial, self.damping_min, self.damping_max, self.maximum_fraction)
    if not all(np.isfinite(x) and x > 0 for x in values):
      raise ValueError("GD tolerances, damping and maximum step fraction must be positive")
    if not self.damping_min <= self.damping_initial <= self.damping_max:
      raise ValueError("damping must lie between damping_min and damping_max")
    if min(self.reach_iterations, self.retry_iterations, self.chunk) < 1 or self.smooth_iterations < 0:
      raise ValueError("GD iteration budgets must be positive; smooth_iterations may be zero")
    if not all(np.isfinite(x) and x >= 0 for x in (
      self.posture_weight, self.acceleration_weight, self.task_metric)):
      raise ValueError("GD objective and metric weights must be finite and nonnegative")
    ranges = np.diff(robot.ranges, axis=1).ravel()
    acceleration_scale = _active_vector(getattr(config, "acceleration_scale", None),
      robot, "acceleration_scale", ranges)
    torso_weight = float(config.torso_weight)
    if not np.isfinite(torso_weight) or torso_weight <= 0:
      raise ValueError("torso_weight must be finite and positive")
    explicit_torso = getattr(config, "torso_joint_names", None)
    torso_names = (set(explicit_torso) if explicit_torso is not None else
      {name for name in robot.active_names if "torso" in name.lower() or "waist" in name.lower()})
    if torso_names - set(robot.active_names):
      raise ValueError("torso_joint_names must name optimized scalar joints")
    self.torso_joint_names = sorted(torso_names)
    weights = np.asarray([torso_weight if name in torso_names else 1.
                          for name in robot.active_names])
    self.generator = torch.Generator(device=self.device)
    self.generator.manual_seed(int(config.seed))
    with self.kinematics.scope():
      def zeros(*shape, dtype=torch.float64):
        return torch.zeros(shape, dtype=dtype, device=self.device)

      self.ranges = torch.as_tensor(ranges, device=self.device, dtype=torch.float64)
      self.joint_weights = torch.as_tensor(weights, device=self.device, dtype=torch.float64)
      self.acceleration_scale = torch.as_tensor(acceleration_scale, device=self.device, dtype=torch.float64)
      self.q = torch.as_tensor(robot.neutral[robot.active_qpos].copy(), device=self.device,
                               dtype=torch.float64).expand(capacity, -1).clone()
      self.previous, self.previous2 = self.q.clone(), self.q.clone()
      self.lower = torch.as_tensor(robot.ranges[:, 0].copy(), device=self.device,
                                   dtype=torch.float64).expand(capacity, -1).clone()
      self.upper = torch.as_tensor(robot.ranges[:, 1].copy(), device=self.device,
                                   dtype=torch.float64).expand(capacity, -1).clone()
      self.goals = zeros(capacity, self.e, 7)
      self.goals[..., 3] = 1
      self.dt = torch.ones(capacity, device=self.device, dtype=torch.float64)
      self.history_count = zeros(capacity, dtype=torch.int64)
      self.phase = zeros(capacity, dtype=torch.int64)
      self.reason = zeros(capacity, dtype=torch.int64)
      self.reported = zeros(capacity, dtype=torch.bool)
      self.iterations = zeros(capacity, dtype=torch.int64)
      self.reach_steps = zeros(capacity, dtype=torch.int64)
      self.smooth_steps = zeros(capacity, dtype=torch.int64)
      self.budget = torch.full((capacity,), self.reach_iterations, device=self.device, dtype=torch.int64)
      self.damping = torch.full((capacity,), self.damping_initial, device=self.device, dtype=torch.float64)
      self.position_error = zeros(capacity, self.e)
      self.orientation_error = zeros(capacity, self.e)
      self.identity = torch.eye(self.n, device=self.device, dtype=torch.float64)
    self.graph = None
    self.graph_error = None
    if bool(getattr(config, "cuda_graph", True)):
      self._capture()

  def _capture(self):
    # Capture before any real slots are assigned. Warmup cannot advance history
    # or consume a trajectory: all phases are FREE throughout setup.
    try:
      with self.kinematics.scope(), torch.inference_mode():
        for _ in range(2):
          self._iteration()
        self.kinematics.stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.kinematics.stream):
          for _ in range(self.chunk):
            self._iteration()
        self.graph = graph
    except RuntimeError as exc:
      # An unsupported graph remains a CUDA implementation, and is recorded in
      # metadata. There is never a silent CPU IK fallback.
      self.graph_error = str(exc)
      self.kinematics.stream.synchronize()

  def _ids(self, slot_ids):
    ids = np.asarray(slot_ids, dtype=np.int64)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or (
      (ids < 0).any() or (ids >= self.capacity).any()):
      raise ValueError("slot_ids must be distinct indices inside GPU capacity")
    return ids

  @torch.inference_mode()
  def begin_frame(self, slot_ids, goals, previous, previous2, history_count, dt,
                  lower, upper, *, retry=False, seed_kind="previous"):
    ids = self._ids(slot_ids)
    if not len(ids):
      return
    count = len(ids)
    goals = np.asarray(goals, dtype=float)
    previous, previous2 = np.asarray(previous, dtype=float), np.asarray(previous2, dtype=float)
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    history_count, dt = np.asarray(history_count), np.asarray(dt, dtype=float)
    expected = (count, self.robot.model.nq)
    if previous.shape != expected or previous2.shape != expected or (
      goals.shape != (count, self.e, 7)) or lower.shape != (count, self.n) or upper.shape != lower.shape:
      raise ValueError("GD frame shapes do not match slot count, full qpos and active joints")
    if history_count.shape != (count,) or dt.shape != (count,) or (
      not np.isfinite(dt).all()) or (dt <= 0).any() or (history_count < 0).any():
      raise ValueError("history_count must be nonnegative and dt must be positive finite [N]")
    if not all(np.isfinite(x).all() for x in (goals, previous, previous2, lower, upper)):
      raise ValueError("GD frame inputs must be finite")
    norms = np.linalg.norm(goals[..., 3:], axis=-1)
    if (norms < 1e-12).any():
      raise ValueError("GD targets require nonzero wxyz quaternions")
    goals = goals.copy()
    goals[..., 3:] /= norms[..., None]
    if seed_kind not in {"previous", "predicted", "predict", "current", "jitter"}:
      raise ValueError(f"Unknown GD seed_kind: {seed_kind}")
    with self.kinematics.scope():
      index = torch.as_tensor(ids.copy(), device=self.device)

      def put(destination, value):
        source = torch.as_tensor(np.asarray(value).copy(), device=self.device, dtype=destination.dtype)
        destination.index_copy_(0, index, source)

      put(self.goals, goals)
      put(self.previous, previous[:, self.robot.active_qpos])
      put(self.previous2, previous2[:, self.robot.active_qpos])
      put(self.history_count, history_count)
      put(self.dt, dt)
      put(self.lower, lower)
      put(self.upper, upper)
      reference = self.previous.index_select(0, index)
      lo, hi = self.lower.index_select(0, index), self.upper.index_select(0, index)
      if seed_kind in {"predicted", "predict"}:
        seed = 2 * reference - self.previous2.index_select(0, index)
      elif seed_kind == "current":
        seed = self.q.index_select(0, index)
      elif seed_kind == "jitter":
        random = torch.rand((count, self.n), generator=self.generator,
                            dtype=torch.float64, device=self.device)
        seed = reference + (2 * random - 1) * .2 * (hi - lo).clamp_min(0)
      else:
        seed = reference
      seed = torch.maximum(lo, torch.minimum(hi, seed))
      self.q.index_copy_(0, index, seed)
      nonempty = (lo <= hi).all(dim=-1)
      self.phase.index_copy_(0, index, torch.where(nonempty,
        torch.full_like(index, REACH), torch.full_like(index, FAILED)))
      self.reason.index_copy_(0, index, torch.where(nonempty,
        torch.full_like(index, OK), torch.full_like(index, EMPTY_BOUNDS)))
      self.reported[index] = False
      self.iterations[index], self.reach_steps[index], self.smooth_steps[index] = 0, 0, 0
      self.damping[index] = self.damping_initial
      self.budget[index] = self.retry_iterations if retry else self.reach_iterations
      # Empty boxes can fail before a chunk ever evaluates them.
      self.position_error[index] = torch.inf
      self.orientation_error[index] = torch.inf

  def _smooth_terms(self, q):
    posture_diagonal = self.posture_weight * self.joint_weights / self.ranges.square()
    acceleration_diagonal = (self.acceleration_weight * self.joint_weights
      / self.acceleration_scale.square())[None] / self.dt[:, None].pow(4)
    acceleration_diagonal = torch.where(self.history_count[:, None] >= 2,
                                         acceleration_diagonal, 0.)
    displacement = q - self.previous
    acceleration_displacement = q - (2 * self.previous - self.previous2)
    diagonal = posture_diagonal[None] + acceleration_diagonal
    gradient = posture_diagonal * displacement + acceleration_diagonal * acceleration_displacement
    cost = .5 * (posture_diagonal * displacement.square()
                  + acceleration_diagonal * acceleration_displacement.square()).sum(-1)
    return diagonal, gradient, cost

  def _evaluate(self, q, *, with_jacobian):
    poses, jacobian = self.kinematics.evaluate(q, with_jacobian=with_jacobian)
    return task_system(poses, self.goals, jacobian,
                        self.position_tolerance, self.orientation_tolerance)

  def _iteration(self):
    error, jacobian, position_error, rotation_error = self._evaluate(self.q, with_jacobian=True)
    self.position_error.copy_(position_error)
    self.orientation_error.copy_(rotation_error)
    active = (self.phase == REACH) | (self.phase == SMOOTH)
    finite = torch.isfinite(error).all(-1) & torch.isfinite(jacobian).all(dim=(-2, -1))
    bad = active & ~finite
    self.phase.copy_(torch.where(bad, FAILED, self.phase))
    self.reason.copy_(torch.where(bad, NUMERICAL_FAILURE, self.reason))
    within = (position_error <= self.position_tolerance).all(-1) & (
      rotation_error <= self.orientation_tolerance).all(-1)
    reached = (self.phase == REACH) & within
    destination = SMOOTH if self.has_smoothing else READY
    self.phase.copy_(torch.where(reached, destination, self.phase))
    exhausted = (self.phase == REACH) & (self.reach_steps >= self.budget)
    self.phase.copy_(torch.where(exhausted, FAILED, self.phase))
    self.reason.copy_(torch.where(exhausted, ITERATION_LIMIT, self.reason))
    self.phase.copy_(torch.where((self.phase == SMOOTH) & (
      self.smooth_steps >= self.smooth_iterations), READY, self.phase))
    reach, smooth = self.phase == REACH, self.phase == SMOOTH
    active = reach | smooth
    jt = jacobian.transpose(-1, -2)
    task_hessian = jt @ jacobian
    task_gradient = -(jt @ error.unsqueeze(-1)).squeeze(-1)
    diagonal, smooth_gradient, smooth_cost = self._smooth_terms(self.q)
    hessian = torch.where(smooth[:, None, None],
      self.task_metric * task_hessian + torch.diag_embed(diagonal), task_hessian)
    gradient = torch.where(smooth[:, None], smooth_gradient, task_gradient)
    matrix = hessian + self.damping[:, None, None] * self.identity
    # Free/terminal slots still occupy the fixed graph, but use a trivial SPD
    # system rather than propagating irrelevant or stale numerical failures.
    matrix = torch.where(active[:, None, None], matrix, self.identity)
    rhs = torch.where(active[:, None], -gradient, 0.)
    factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
    middle = torch.linalg.solve_triangular(factor, rhs.unsqueeze(-1), upper=False)
    delta = torch.linalg.solve_triangular(factor.transpose(-1, -2), middle, upper=True).squeeze(-1)
    valid = active & (info == 0) & torch.isfinite(delta).all(-1)
    numerical_failure = active & ~valid
    self.phase.copy_(torch.where(numerical_failure, FAILED, self.phase))
    self.reason.copy_(torch.where(numerical_failure, NUMERICAL_FAILURE, self.reason))
    delta = torch.where(valid[:, None], delta, 0.)
    delta = projected_lm_direction(delta, gradient, hessian, self.q,
      self.lower, self.upper, self.ranges, self.damping, self.maximum_fraction)
    base = self.q.clone()
    update = base.clone()
    task_cost = .5 * error.square().sum(-1)
    old_cost = torch.where(smooth, smooth_cost, task_cost)
    accepted = torch.zeros_like(valid)
    accepted_ratio = torch.zeros_like(old_cost)
    for scale in (1., .5, .25, .125, .0625):
      trial = torch.maximum(self.lower, torch.minimum(self.upper, base + scale * delta))
      trial_error, _, trial_position, trial_rotation = self._evaluate(trial, with_jacobian=False)
      _, _, trial_smooth_cost = self._smooth_terms(trial)
      new_cost = torch.where(smooth, trial_smooth_cost, .5 * trial_error.square().sum(-1))
      actual_step = trial - base
      predicted = -(gradient * actual_step).sum(-1) - .5 * (
        actual_step * (hessian @ actual_step.unsqueeze(-1)).squeeze(-1)).sum(-1)
      ratio = (old_cost - new_cost) / predicted.clamp_min(1e-30)
      pose_ok = (trial_position <= self.position_tolerance).all(-1) & (
        trial_rotation <= self.orientation_tolerance).all(-1)
      improved = (valid & ~accepted & torch.isfinite(new_cost) & (predicted > 1e-15)
        & (new_cost < old_cost - 1e-13) & (ratio > 1e-4) & (~smooth | pose_ok))
      update = torch.where(improved[:, None], trial, update)
      accepted_ratio = torch.where(improved, ratio, accepted_ratio)
      accepted = accepted | improved
    self.q.copy_(update)
    changed_damping = torch.where(accepted,
      torch.where(accepted_ratio > .75, self.damping * .5,
        torch.where(accepted_ratio < .25, self.damping * 2, self.damping)), self.damping * 4)
    self.damping.copy_(torch.where(active,
      changed_damping.clamp(self.damping_min, self.damping_max), self.damping))
    self.iterations.add_(active.to(self.iterations.dtype))
    self.reach_steps.add_(reach.to(self.reach_steps.dtype))
    self.smooth_steps.add_(smooth.to(self.smooth_steps.dtype))
    # A rejected smoothing step keeps the already valid configuration. Ending
    # smoothing here is safe; a failed reaching step needs further LM retries.
    self.phase.copy_(torch.where(smooth & ~accepted & ~numerical_failure, READY, self.phase))
    _, _, final_position, final_rotation = self._evaluate(self.q, with_jacobian=False)
    self.position_error.copy_(final_position)
    self.orientation_error.copy_(final_rotation)
    within = (final_position <= self.position_tolerance).all(-1) & (
      final_rotation <= self.orientation_tolerance).all(-1)
    reached = (self.phase == REACH) & within
    self.phase.copy_(torch.where(reached, destination, self.phase))
    self.phase.copy_(torch.where((self.phase == SMOOTH) & (
      self.smooth_steps >= self.smooth_iterations), READY, self.phase))
    exhausted = (self.phase == REACH) & (self.reach_steps >= self.budget)
    self.phase.copy_(torch.where(exhausted, FAILED, self.phase))
    self.reason.copy_(torch.where(exhausted, ITERATION_LIMIT, self.reason))

  @torch.inference_mode()
  def iterate_chunk(self):
    with self.kinematics.scope():
      if self.graph is not None:
        self.graph.replay()
      else:
        for _ in range(self.chunk):
          self._iteration()
      terminal = (self.phase == READY) | (self.phase == FAILED)
      events = torch.where(terminal & ~self.reported, self.phase, FREE)
      self.reported.logical_or_(terminal)
      # One fixed-size host synchronization for scheduling, never per iteration.
      states = events.cpu().numpy()
    return {"ready": np.flatnonzero(states == READY).tolist(),
            "failed": np.flatnonzero(states == FAILED).tolist()}

  @torch.inference_mode()
  def proposal(self, slot_id):
    ids = self._ids([slot_id])
    slot = int(ids[0])
    with self.kinematics.scope():
      packed = torch.cat((self.q[slot], self.position_error[slot],
        self.orientation_error[slot], self.iterations[slot, None].double(),
        self.phase[slot, None].double(), self.reason[slot, None].double())).cpu().numpy()
    position = packed[self.n:self.n + self.e].copy()
    orientation = packed[self.n + self.e:self.n + 2 * self.e].copy()
    phase, reason = int(packed[-2]), int(packed[-1])
    if phase not in {READY, FAILED}:
      raise RuntimeError("A GD proposal is available only after a ready/failed event")
    qpos = self.robot.neutral.copy()
    qpos[self.robot.active_qpos] = packed[:self.n]
    return dict(qpos=qpos, position_error_m=position, orientation_error_rad=orientation,
      errors={"position_error_m": position, "orientation_error_rad": orientation},
      iterations=int(packed[-3]), reason=REASONS[reason], converged=phase == READY)

  @torch.inference_mode()
  def release(self, slot_ids):
    ids = self._ids(slot_ids)
    if len(ids):
      with self.kinematics.scope():
        index = torch.as_tensor(ids.copy(), device=self.device)
        self.phase[index] = FREE
        self.reported[index] = False

  def describe(self):
    result = self.kinematics.describe()
    with self.kinematics.scope():
      acceleration_scale = self.acceleration_scale.cpu().numpy().tolist()
    result.update(solver="projected_lm_reach_then_smooth",
      projection_method="box_projection_with_range_scaled_descent_safeguard",
      orientation_jacobian="SO3_inverse_right_jacobian_times_world_angular_jacobian",
      damping_convention="lambda diagonal, not squared",
      cuda_graph=self.graph is not None, cuda_graph_error=self.graph_error,
      iteration_chunk=self.chunk, torso_joint_names=self.torso_joint_names,
      inner_position_tolerance_m=self.position_tolerance,
      inner_orientation_tolerance_rad=self.orientation_tolerance,
      acceleration_soft_cost="0.5*beta*D*((q-2*qprev+qprev2)/(dt^2*acceleration_scale))^2",
      acceleration_scale=acceleration_scale,
      proposal_contract="native validation required before history commit")
    return result

  def close(self):
    """Finish the private stream before the worker drops its Warp buffers."""
    self.kinematics.stream.synchronize()
    self.graph = None
