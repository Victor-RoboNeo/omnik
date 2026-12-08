"""ROTO-inspired whole-trajectory IK with hard pose tolerance constraints.

This is an independent sequential conic implementation, not the ROTO package.
All active coordinates must be scalar joints; inactive coordinates (including
a floating root) remain at the robot's configured neutral. Each subproblem
uses exact second-order cones for linearized xyz and SO(3) error norms. An
elastic feasibility phase may temporarily violate constraints internally; only
complete paths passing the existing nonlinear validator are ever returned.
Collision and tracking checks cover knots and configured interior samples,
not a mathematical certificate over the continuous interpolation.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy import sparse

from omnik.ik_gen.kinematics import rotation
from omnik.ik_gen.trajectory import (
  _errors,
  _limit,
  _slerp,
  _within,
  complete_trajectory,
)
from omnik.omni_ik.data.search import (
  _clock_metadata,
  _cost,
  _diverse_indices,
  _input,
  _positive_integer,
)


class RotoSolveError(ValueError):
  """No complete verified path was found within the finite solve budget."""

  def __init__(self, message, diagnostics):
    super().__init__(message)
    self.diagnostics = diagnostics


class _TimeBudget(RuntimeError):
  pass


def _clarabel():
  try:
    import clarabel
  except ImportError as error:
    raise RuntimeError(
      "build_roto requires clarabel; install dependencies from "
      "src/omnik/omni_ik/requirements_roto.txt into the intended interpreter"
    ) from error
  return clarabel


def _finite(value, label, *, positive=False):
  array = np.asarray(value, dtype=float)
  if (
    isinstance(value, (bool, np.bool_))
    or array.ndim != 0
    or not np.isfinite(array)
    or (array <= 0 if positive else array < 0)
  ):
    raise ValueError(
      f"{label} must be a finite {'positive' if positive else 'nonnegative'} scalar"
    )
  return float(array)


def _log_derivative(vector):
  """Derivative of Log(Exp(dw) Exp(vector)) with respect to world dw."""
  x, y, z = vector
  skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
  angle = float(np.linalg.norm(vector))
  coefficient = (
    1 / 12 + angle * angle / 720
    if angle < 1e-4
    else (1 - 0.5 * angle / np.tan(0.5 * angle)) / (angle * angle)
  )
  return np.eye(3) - 0.5 * skew + coefficient * (skew @ skew)


def _pose_blocks(actual, jacobian, target, pmask, omask):
  for index in np.flatnonzero(pmask):
    yield "position", actual[index, :3] - target[index, :3], jacobian[index, :3]
  for index in np.flatnonzero(omask):
    error = (
      rotation(actual[index, 3:]) * rotation(target[index, 3:]).inv()
    ).as_rotvec()
    yield "orientation", error, _log_derivative(error) @ jacobian[index, 3:]


def _operators(time_s, dimensions):
  """Exact scalar-joint interval velocity and centered acceleration operators."""
  count = len(time_s)
  dt = np.diff(time_s)
  if count == 1:
    empty = sparse.csc_matrix((0, dimensions))
    return empty, empty, dt
  first = sparse.diags([-1 / dt, 1 / dt], [0, 1], shape=(count - 1, count))
  velocity = sparse.kron(first, sparse.eye(dimensions), format="csc")
  if count < 3:
    acceleration = sparse.csc_matrix((0, count * dimensions))
  else:
    scale = 2 / (dt[:-1] + dt[1:])
    second = sparse.diags([-scale, scale], [0, 1], shape=(count - 2, count - 1)) @ first
    acceleration = sparse.kron(second, sparse.eye(dimensions), format="csc")
  return velocity, acceleration, dt


@dataclass
class _Sample:
  left: int
  right: int
  alpha: float
  target: np.ndarray
  pmask: np.ndarray
  omask: np.ndarray
  pairs: dict = field(default_factory=dict)

  def pose(self, path):
    return (1 - self.alpha) * path[self.left] + self.alpha * path[self.right]

  def columns(self, dimensions):
    left = np.arange(self.left * dimensions, (self.left + 1) * dimensions)
    if self.left == self.right:
      return left
    right = np.arange(self.right * dimensions, (self.right + 1) * dimensions)
    return np.r_[left, right]

  def jacobian(self, local):
    if self.left == self.right:
      return local
    return np.hstack([(1 - self.alpha) * local, self.alpha * local])


def _samples(time_s, target, pmask, omask, substeps):
  result = []
  for frame in range(len(time_s)):
    result.append(_Sample(frame, frame, 0.0, target[frame], pmask[frame], omask[frame]))
    if frame == len(time_s) - 1:
      continue
    p, o = pmask[frame] & pmask[frame + 1], omask[frame] & omask[frame + 1]
    for alpha in np.linspace(0, 1, substeps + 2)[1:-1]:
      pose = np.full_like(target[frame], np.nan)
      pose[p, :3] = (1 - alpha) * target[frame, p, :3] + alpha * target[
        frame + 1, p, :3
      ]
      for eef in np.flatnonzero(o):
        pose[eef, 3:] = _slerp(
          target[frame, eef, 3:], target[frame + 1, eef, 3:], alpha
        )
      result.append(_Sample(frame, frame + 1, float(alpha), pose, p, o))
  return result


class _Rows:
  def __init__(self, size, elastic):
    self.size, self.elastic = size, elastic
    self.rows, self.columns, self.values, self.rhs, self.cones = [], [], [], [], []
    self.count = 0

  def add(self, matrix, columns, rhs, kind="linear", *, relax=False):
    matrix = sparse.coo_matrix(matrix)
    rhs = np.atleast_1d(np.asarray(rhs, dtype=float))
    columns = np.asarray(columns, dtype=int)
    if matrix.shape != (len(rhs), len(columns)) or not np.isfinite(rhs).all():
      raise ValueError("Invalid finite conic constraint block")
    self.rows.extend((matrix.row + self.count).tolist())
    self.columns.extend(columns[matrix.col].tolist())
    self.values.extend(matrix.data.tolist())
    if relax and self.elastic:
      indices = (
        [self.count] if kind == "soc" else range(self.count, self.count + len(rhs))
      )
      for row in indices:
        self.rows.append(row)
        self.columns.append(self.size - 1)
        self.values.append(-1.0)
    self.rhs.extend(rhs.tolist())
    self.cones.append((kind, len(rhs)))
    self.count += len(rhs)

  def matrices(self, clarabel):
    constructors = {
      "linear": clarabel.NonnegativeConeT,
      "soc": clarabel.SecondOrderConeT,
      "equal": clarabel.ZeroConeT,
    }
    matrix = sparse.csc_matrix(
      (self.values, (self.rows, self.columns)), shape=(self.count, self.size)
    )
    cones = [constructors[kind](count) for kind, count in self.cones]
    return matrix, np.asarray(self.rhs), cones


class _Problem:
  def __init__(
    self,
    robot,
    time_s,
    target,
    pmask,
    omask,
    *,
    position_tolerance,
    orientation_tolerance,
    max_velocity,
    max_acceleration,
    edge_substeps,
    initial_qpos,
    velocity_weight,
    acceleration_weight,
    posture_weight,
    deadline,
  ):
    self.robot, self.time_s = robot, time_s
    self.qcolumns = np.asarray(robot.active_qpos, dtype=int)
    self.dofs = np.asarray(robot.active_dofs, dtype=int)
    self.dimensions, self.frames = len(self.qcolumns), len(time_s)
    if self.dimensions == 0 or len(self.dofs) != self.dimensions:
      raise ValueError(
        "build_roto currently requires active scalar joints; active ball/free-base coordinates are unsupported"
      )
    expected = np.asarray([robot.scalar[name][2] for name in robot.active_names])
    if not np.array_equal(self.dofs, expected):
      raise ValueError(
        "Active DOFs must correspond exactly to the configured scalar joints"
      )
    self.size = self.frames * self.dimensions
    self.outer_ptol, self.outer_otol = position_tolerance, orientation_tolerance
    # Leave numerical room for nonlinear and final independent verification.
    self.ptol, self.otol = 0.995 * position_tolerance, 0.995 * orientation_tolerance
    self.initial, self.deadline = initial_qpos, deadline
    self.velocity_limit = max_velocity * (1 - 1e-6)
    self.acceleration_limit = max_acceleration * (1 - 1e-6)
    self.penetration = robot.penetration_tolerance - 1e-8
    self.samples = _samples(time_s, target, pmask, omask, edge_substeps)
    self.velocity, self.acceleration, dt = _operators(time_s, self.dimensions)
    diagonal = sparse.eye(self.size, format="csc") * posture_weight
    if len(dt):
      weighted = sparse.diags(np.repeat(dt, self.dimensions))
      diagonal = diagonal + velocity_weight * (
        self.velocity.T @ weighted @ self.velocity
      )
    if len(dt) > 1:
      weighted = sparse.diags(np.repeat((dt[:-1] + dt[1:]) / 2, self.dimensions))
      diagonal = diagonal + acceleration_weight * (
        self.acceleration.T @ weighted @ self.acceleration
      )
    self.hessian = 2 * diagonal
    self.posture_linear = (
      2 * posture_weight * np.tile(robot.neutral[self.qcolumns], self.frames)
    )

  def check_time(self):
    if time.monotonic() >= self.deadline:
      raise _TimeBudget("Episode time budget exhausted")

  def full_path(self, values):
    result = np.tile(self.robot.neutral, (self.frames, 1))
    result[:, self.qcolumns] = values.reshape(self.frames, self.dimensions)
    return result

  def cost(self, values):
    return float(0.5 * values @ (self.hessian @ values) - self.posture_linear @ values)

  def tolerances(self, sample):
    # An immutable anchor may lie exactly on the user's tolerance boundary.
    if self.initial is not None and sample.left == sample.right == 0:
      return self.outer_ptol, self.outer_otol
    return self.ptol, self.otol

  def _contacts(self, sample, q):
    robot = self.robot
    if not robot.collision_check:
      return []
    robot._set(q, collision=True)
    contacts = []
    for contact in robot.data.contact:
      first, second = int(contact.geom1), int(contact.geom2)
      if first < 0 or second < 0:
        raise ValueError("build_roto does not support flex collision contacts")
      pair = (min(first, second), max(first, second))
      normal = np.asarray(contact.frame[:3]).copy()
      if first != pair[0]:
        normal *= -1
      sample.pairs[pair] = normal
      contacts.append(float(contact.dist))
    return contacts

  def violation(self, values):
    self.check_time()
    path = self.full_path(values)
    worst = 0.0
    for sample in self.samples:
      self.check_time()
      q = sample.pose(path)
      actual = self.robot.fk(q)
      errors = _errors(actual, sample.target, sample.pmask, sample.omask)
      for error, tolerance in zip(errors, self.tolerances(sample), strict=True):
        finite = error[np.isfinite(error)]
        if len(finite):
          worst = max(worst, float(np.max(finite) / tolerance - 1))
      for name, bounds in self.robot.workspace.items():
        point = actual[self.robot.eef_names.index(name), :3]
        worst = max(
          worst,
          float(
            np.max(np.r_[np.asarray(bounds)[0] - point, point - np.asarray(bounds)[1]])
            / self.ptol
          ),
        )
      for distance in self._contacts(sample, q):
        worst = max(worst, (-distance - self.penetration) / self.ptol)
    for operator, limit in [
      (self.velocity, self.velocity_limit[self.dofs]),
      (self.acceleration, self.acceleration_limit[self.dofs]),
    ]:
      if operator.shape[0]:
        values_at_time = (operator @ values).reshape(-1, self.dimensions)
        finite = np.isfinite(limit)
        if finite.any():
          worst = max(
            worst, float(np.max(np.abs(values_at_time[:, finite]) / limit[finite]) - 1)
          )
    return max(0.0, worst)

  def _collision_rows(self, rows, sample, q, columns):
    robot = self.robot
    if not robot.collision_check:
      return
    self._contacts(sample, q)
    for (first, second), fallback in list(sample.pairs.items()):
      segment = np.zeros(6)
      cutoff = max(0.05, 2 * robot.penetration_tolerance)
      distance = float(
        mujoco.mj_geomDistance(robot.model, robot.data, first, second, cutoff, segment)
      )
      if distance >= cutoff:
        continue
      normal = (
        (segment[3:] - segment[:3]) / distance if abs(distance) > 1e-9 else fallback
      )
      if np.linalg.norm(normal) < 1e-9:
        normal = fallback
      normal = normal / max(np.linalg.norm(normal), 1e-12)
      first_jac, second_jac = (
        np.zeros((3, robot.model.nv)),
        np.zeros((3, robot.model.nv)),
      )
      mujoco.mj_jac(
        robot.model,
        robot.data,
        first_jac,
        None,
        segment[:3],
        int(robot.model.geom_bodyid[first]),
      )
      mujoco.mj_jac(
        robot.model,
        robot.data,
        second_jac,
        None,
        segment[3:],
        int(robot.model.geom_bodyid[second]),
      )
      gradient = normal @ (second_jac - first_jac)[:, self.dofs]
      matrix = -sample.jacobian(gradient[None]) / self.ptol
      rows.add(matrix, columns, [(distance + self.penetration) / self.ptol], relax=True)

  def subproblem(self, values, *, radius, elastic, damping):
    self.check_time()
    clarabel = _clarabel()
    size = self.size + int(elastic)
    rows = _Rows(size, elastic)
    all_columns = np.arange(self.size)
    identity = sparse.eye(self.size, format="csc")
    lower = np.tile(self.robot.ranges[:, 0], self.frames) - values
    upper = np.tile(self.robot.ranges[:, 1], self.frames) - values
    rows.add(identity, all_columns, np.minimum(upper, radius))
    rows.add(-identity, all_columns, -np.maximum(lower, -radius))
    if self.initial is not None:
      rows.add(
        np.eye(self.dimensions),
        np.arange(self.dimensions),
        self.initial[self.qcolumns] - values[: self.dimensions],
        kind="equal",
      )
    for operator, limit in [
      (self.velocity, self.velocity_limit[self.dofs]),
      (self.acceleration, self.acceleration_limit[self.dofs]),
    ]:
      if not operator.shape[0]:
        continue
      limits = np.tile(limit, operator.shape[0] // self.dimensions)
      finite = np.flatnonzero(np.isfinite(limits))
      if len(finite):
        normalized = sparse.diags(1 / limits[finite]) @ operator[finite]
        current = normalized @ values
        rows.add(normalized, all_columns, 1 - current, relax=True)
        rows.add(-normalized, all_columns, 1 + current, relax=True)
    path = self.full_path(values)
    for sample in self.samples:
      self.check_time()
      q = sample.pose(path)
      actual = self.robot.fk(q)
      jacobian = self.robot.jacobian(q)[..., self.dofs]
      columns = sample.columns(self.dimensions)
      position_tolerance, orientation_tolerance = self.tolerances(sample)
      for kind, residual, local in _pose_blocks(
        actual, jacobian, sample.target, sample.pmask, sample.omask
      ):
        tolerance = position_tolerance if kind == "position" else orientation_tolerance
        local = sample.jacobian(local)
        rows.add(
          np.vstack([np.zeros((1, local.shape[1])), -local / tolerance]),
          columns,
          np.r_[1.0, residual / tolerance],
          kind="soc",
          relax=True,
        )
      for name, bounds in self.robot.workspace.items():
        index = self.robot.eef_names.index(name)
        point = actual[index, :3]
        matrix = sample.jacobian(jacobian[index, :3]) / self.ptol
        rows.add(
          matrix, columns, (np.asarray(bounds)[1] - point) / self.ptol, relax=True
        )
        rows.add(
          -matrix, columns, (point - np.asarray(bounds)[0]) / self.ptol, relax=True
        )
      self._collision_rows(rows, sample, q, columns)
    if elastic:
      rows.add([[-1.0]], [size - 1], [0.0])
      hessian = sparse.block_diag(
        (2 * damping * identity, sparse.csc_matrix((1, 1))), format="csc"
      )
      linear = np.r_[np.zeros(self.size), 1.0]
    else:
      hessian = self.hessian + 2 * damping * identity
      linear = self.hessian @ values - self.posture_linear
    matrix, rhs, cones = rows.matrices(clarabel)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 100
    settings.max_threads = 1
    settings.tol_feas = 1e-9
    settings.tol_gap_abs = 1e-8
    settings.tol_gap_rel = 1e-8
    if np.isfinite(self.deadline):
      settings.time_limit = max(0.001, self.deadline - time.monotonic())
    solver = clarabel.DefaultSolver(
      sparse.triu(hessian).tocsc(), np.asarray(linear), matrix, rhs, cones, settings
    )
    solution = solver.solve()
    self.check_time()
    status = str(solution.status)
    if status not in {"Solved", "AlmostSolved"}:
      return None, status
    step = np.asarray(solution.x[: self.size], dtype=float)
    if not np.isfinite(step).all():
      return None, "nonfinite_step"
    return step, status


def _warm_start(problem, seed, target, pmask, omask, *, reverse, initial):
  robot = problem.robot
  path = np.tile(robot.neutral, (problem.frames, 1))
  q = robot.project(seed)
  failures = 0
  order = range(problem.frames - 1, -1, -1) if reverse else range(problem.frames)
  for frame in order:
    problem.check_time()
    if frame == 0 and initial is not None:
      q = initial.copy()
    elif (pmask[frame] | omask[frame]).any():
      q, info = robot.refine(
        q,
        target[frame],
        pmask[frame],
        omask[frame],
        position_tolerance=problem.ptol * 0.5,
        orientation_tolerance=problem.otol * 0.5,
        max_iterations=80,
      )
      failures += int(not info.get("success", False))
      q = robot.project(q)
    path[frame] = q
  return path, failures


def _initializations(
  robot, target, pmask, omask, library, starts, retrieval_count, seed
):
  rng = np.random.default_rng(seed)
  pools = []
  for frame in (0, len(target) - 1):
    pool = [robot.neutral.copy()]
    if library is not None:
      if (pmask[frame] | omask[frame]).any():
        indices = library.query(
          target[frame], pmask[frame], omask[frame], k=retrieval_count
        )
      else:
        indices = np.linspace(
          0, len(library.qpos) - 1, min(retrieval_count, len(library.qpos)), dtype=int
        )
      pool.extend(np.asarray(library.qpos)[indices])
    else:
      pool.extend(
        robot.sample(rng.uniform(size=(max(1, starts), robot.sample_dimension)))
      )
    indices = _diverse_indices(robot, pool, min(starts, len(pool)))
    pools.append([np.asarray(pool[i]).copy() for i in indices])
  for index in range(starts):
    reverse = bool(index % 2)
    pool = pools[int(reverse)]
    yield pool[(index // 2) % len(pool)], reverse


def _optimize(problem, path, max_iterations, radius, damping, progress):
  values = path[:, problem.qcolumns].ravel().copy()
  if problem.initial is not None:
    values[: problem.dimensions] = problem.initial[problem.qcolumns]
  score = None
  history = []
  reason = "iteration_limit"
  try:
    score = problem.violation(values)
    for iteration in range(max_iterations):
      problem.check_time()
      elastic = score > 1e-7
      step, status = problem.subproblem(
        values, radius=radius, elastic=elastic, damping=damping
      )
      record = dict(
        iteration=iteration,
        phase="feasibility" if elastic else "optimization",
        violation=float(score),
        radius=float(radius),
        subproblem=status,
      )
      history.append(record)
      if progress is not None:
        progress(1)
      if step is None:
        radius *= 0.5
      else:
        cost = problem.cost(values)
        accepted = False
        pairs_before = sum(len(sample.pairs) for sample in problem.samples)
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
          trial = values + fraction * step
          if problem.initial is not None:
            trial[: problem.dimensions] = problem.initial[problem.qcolumns]
          trial_score = problem.violation(trial)
          trial_cost = problem.cost(trial)
          improved = (
            (
              trial_score <= 1e-7
              or trial_score < score - 1e-5 * fraction * max(score, 1e-6)
            )
            if elastic
            else (
              trial_score <= 1e-7 and trial_cost < cost - 1e-10 * max(1.0, abs(cost))
            )
          )
          if improved:
            values, score = trial, trial_score
            record.update(accepted_fraction=fraction, resulting_violation=float(score))
            radius = min(radius * 1.25, 0.5)
            accepted = True
            break
        if not accepted:
          # Newly discovered contacts become rows on the next subproblem.
          pairs_after = sum(len(sample.pairs) for sample in problem.samples)
          if pairs_after == pairs_before:
            if not elastic and np.max(np.abs(step)) < 1e-6:
              reason = "stationary"
              break
            radius *= 0.5
      if radius < 1e-6:
        reason = "trust_region_exhausted"
        break
  except _TimeBudget:
    # The last accepted whole path still gets independent final validation.
    reason = "budget_exhausted"
  return problem.full_path(values), dict(
    reason=reason,
    iterations=len(history),
    final_normalized_violation=None if score is None else float(score),
    history=history,
  )


def _pack(robot, checked, costs, trajectory, time_s, metadata):
  path_fields = {
    "qpos",
    "qvel",
    "qacc",
    "eef_poses",
    "position_error_m",
    "orientation_error_rad",
    "joint_pos",
    "root_pos_w",
    "root_quat_w",
  }
  result = {
    name: np.stack([path[name] for path in checked])
    if name in path_fields
    else value.copy()
    for name, value in checked[0].items()
    if name != "metadata_json"
  }
  intervals = np.diff(time_s)
  velocities = np.empty((len(checked), len(intervals), robot.model.nv))
  for index, path in enumerate(result["qpos"]):
    for frame, dt in enumerate(intervals):
      velocities[index, frame] = robot.difference(path[frame], path[frame + 1]) / dt
  uniform, dt = _clock_metadata(trajectory, time_s)
  result.update(
    path_cost=np.asarray(costs),
    interval_qvel=velocities,
    dt_s=intervals,
    dt=np.asarray(dt),
    fps=np.asarray(1 / dt if uniform else np.nan),
    model_fingerprint=np.asarray(robot.fingerprint),
  )
  metadata.update(
    uniform_sampling=uniform,
    fps=1 / dt if uniform else None,
    returned_paths=len(checked),
  )
  for key, name in [
    ("resampling_metadata_json", "resampling"),
    ("clip_metadata_json", "clip"),
  ]:
    if key in trajectory:
      metadata[name] = json.loads(str(np.asarray(trajectory[key]).item()))
  result["metadata_json"] = np.asarray(json.dumps(metadata, allow_nan=False))
  return result


def _path_distance(robot, first, second):
  differences = np.asarray(
    [robot.difference(a, b) for a, b in zip(first, second, strict=True)]
  )
  return float(np.linalg.norm(differences) / np.sqrt(len(first)))


def build_roto(
  robot,
  trajectory,
  library=None,
  *,
  top_k=4,
  starts=8,
  retrieval_count=32,
  position_tolerance=0.01,
  orientation_tolerance=np.pi / 90,
  max_velocity=None,
  max_acceleration=None,
  edge_substeps=3,
  max_iterations=60,
  trust_radius=0.15,
  damping=1e-4,
  velocity_weight=1.0,
  acceleration_weight=0.05,
  posture_weight=1e-4,
  initial_qpos=None,
  max_seconds=0.0,
  seed=0,
  diversity_tolerance=1e-3,
  progress=None,
):
  """Find up to top_k nonlinear-verified full trajectories using finite restarts.

  Call resample_trajectory first for a fixed-rate clock. Supplied qpos is an
  optimization initialization, not a prescribed immutable path. If no EEF
  targets were supplied, its FK defines the targets. The existing robot
  configuration controls collision checking and default velocity/acceleration
  limits; absent motion limits remain unbounded. An explicit initial_qpos
  fixes frame zero and must already satisfy that frame's constraints.

  Input trajectories may be relative/default_eef or absolute/world; the
  existing normalizer resolves them once. Outputs are compatible with search's
  [K,T,...] dataset contract. Failed/partial trajectories are never returned.
  Scalar active joints only; locked coordinates remain neutral. There is no
  retiming, global optimality claim, dynamic balance or continuous collision
  certificate. This function neither trains a policy nor controls hardware.
  """
  _clarabel()
  started = time.monotonic()
  top_k = _positive_integer(top_k, "top_k")
  starts = _positive_integer(starts, "starts")
  retrieval_count = _positive_integer(retrieval_count, "retrieval_count")
  max_iterations = _positive_integer(max_iterations, "max_iterations")
  edge_substeps = _positive_integer(edge_substeps, "edge_substeps")
  if starts < top_k:
    raise ValueError("starts must be >= top_k")
  position_tolerance = _finite(position_tolerance, "position_tolerance", positive=True)
  orientation_tolerance = _finite(
    orientation_tolerance, "orientation_tolerance", positive=True
  )
  if orientation_tolerance > np.pi:
    raise ValueError("orientation_tolerance must not exceed pi radians")
  trust_radius = _finite(trust_radius, "trust_radius", positive=True)
  damping = _finite(damping, "damping", positive=True)
  max_seconds = _finite(max_seconds, "max_seconds")
  diversity_tolerance = _finite(
    diversity_tolerance, "diversity_tolerance", positive=True
  )
  velocity_weight = _finite(velocity_weight, "velocity_weight")
  acceleration_weight = _finite(acceleration_weight, "acceleration_weight")
  posture_weight = _finite(posture_weight, "posture_weight")
  if velocity_weight == acceleration_weight == posture_weight == 0:
    raise ValueError("At least one objective weight must be positive")
  if (
    isinstance(seed, (bool, np.bool_))
    or not isinstance(seed, (int, np.integer))
    or seed < 0
  ):
    raise ValueError("seed must be a nonnegative integer")
  supplied, time_s, target, pmask, omask = _input(robot, trajectory)
  if supplied is not None and not (pmask | omask).any():
    target = np.asarray([robot.fk(q) for q in supplied])
    pmask = np.ones(target.shape[:2], dtype=bool)
    omask = pmask.copy()
  initial = None
  if initial_qpos is not None:
    initial = np.asarray(initial_qpos, dtype=float)
    if initial.shape != (robot.model.nq,) or not np.isfinite(initial).all():
      raise ValueError("initial_qpos must be a finite model.nq vector")
    okay, reason = robot.valid(initial)
    if not okay:
      raise ValueError(f"Invalid initial_qpos: {reason}")
    if not _within(
      _errors(robot.fk(initial), target[0], pmask[0], omask[0]),
      position_tolerance,
      orientation_tolerance,
    ):
      raise ValueError(
        "initial_qpos does not satisfy frame zero; prepend a timed transition"
      )
  config = getattr(robot, "config", {})
  velocity_limit = _limit(
    config.get("velocity_limits") if max_velocity is None else max_velocity,
    robot.model.nv,
    "max_velocity",
  )
  acceleration_limit = _limit(
    config.get("acceleration_limits") if max_acceleration is None else max_acceleration,
    robot.model.nv,
    "max_acceleration",
  )
  deadline = started + max_seconds if max_seconds > 0 else np.inf
  problem = _Problem(
    robot,
    time_s,
    target,
    pmask,
    omask,
    position_tolerance=position_tolerance,
    orientation_tolerance=orientation_tolerance,
    max_velocity=velocity_limit,
    max_acceleration=acceleration_limit,
    edge_substeps=edge_substeps,
    initial_qpos=initial,
    velocity_weight=velocity_weight,
    acceleration_weight=acceleration_weight,
    posture_weight=posture_weight,
    deadline=deadline,
  )
  validation = dict(
    time_s=time_s,
    eef_names=np.asarray(robot.eef_names, dtype=str),
    eef_poses=target,
    pose_mode=np.asarray("absolute"),
    coordinate_frame=np.asarray("world"),
    quaternion_order=np.asarray("wxyz"),
  )
  diagnostics = dict(starts=[], budget_exhausted=False)
  checked, costs = [], []
  seeds = iter(
    _initializations(
      robot, target, pmask, omask, library, starts, retrieval_count, int(seed)
    )
  )
  for attempt in range(starts):
    if diagnostics["budget_exhausted"]:
      break
    record = dict(index=attempt, status="initializing")
    diagnostics["starts"].append(record)
    try:
      problem.check_time()
      if attempt == 0 and supplied is not None:
        path = np.asarray([robot.project(q) for q in supplied])
        record.update(initialization="supplied_joint_path", warm_failures=0)
      else:
        candidate, reverse = next(seeds)
        if initial is not None and not reverse:
          candidate = initial
        path, failures = _warm_start(
          problem, candidate, target, pmask, omask, reverse=reverse, initial=initial
        )
        record.update(
          initialization="backward_ik" if reverse else "forward_ik",
          warm_failures=failures,
        )
      path, info = _optimize(
        problem, path, max_iterations, trust_radius, damping, progress
      )
      record.update(info)
      diagnostics["budget_exhausted"] = info["reason"] == "budget_exhausted"
      verified = complete_trajectory(
        robot,
        dict(validation, qpos=path),
        position_tolerance=position_tolerance,
        orientation_tolerance=orientation_tolerance,
        max_velocity=velocity_limit,
        max_acceleration=acceleration_limit,
        edge_substeps=edge_substeps,
        initial_qpos=initial,
      )
    except _TimeBudget:
      diagnostics["budget_exhausted"] = True
      record["status"] = "budget_exhausted"
      break
    except (ValueError, RuntimeError) as error:
      record.update(status="failed", error=f"{type(error).__name__}: {error}")
      continue
    distance = min(
      (_path_distance(robot, path, old["qpos"]) for old in checked),
      default=np.inf,
    )
    if distance <= diversity_tolerance:
      record["status"] = "duplicate"
      continue
    checked.append(verified)
    costs.append(
      _cost(robot, path, time_s, velocity_weight, acceleration_weight)
      + posture_weight
      * float(
        np.sum((path[:, problem.qcolumns] - robot.neutral[problem.qcolumns]) ** 2)
      )
    )
    record.update(status="verified", path_cost=float(costs[-1]))
    if len(checked) >= top_k:
      break
  diagnostics["elapsed_s"] = time.monotonic() - started
  if not checked:
    raise RotoSolveError(
      "No complete trajectory passed hard constraints and final validation within the finite ROTO solve budget",
      diagnostics,
    )
  order = np.argsort(costs, kind="stable")
  metadata = dict(
    format="omniik-roto-trajectory-v1",
    mode="multi_start_sequential_conic_optimization",
    model_fingerprint=robot.fingerprint,
    frames=len(time_s),
    requested_top_k=top_k,
    requested_starts=starts,
    returned_fewer_than_requested=len(checked) < top_k,
    position_tolerance_m=position_tolerance,
    orientation_tolerance_rad=orientation_tolerance,
    target_tracking="hard Euclidean xyz and SO(3) angle constraints at knots and sampled edge interiors",
    feasibility_slack="internal restoration only; never accepted by final validator",
    velocity_limits=[float(x) if np.isfinite(x) else None for x in velocity_limit],
    acceleration_limits=[
      float(x) if np.isfinite(x) else None for x in acceleration_limit
    ],
    collision_check_enabled=bool(robot.collision_check),
    penetration_tolerance_m=float(robot.penetration_tolerance),
    edge_interior_samples=edge_substeps,
    retiming=False,
    active_coordinates="scalar joints only; inactive coordinates fixed at neutral",
    velocity_weight=velocity_weight,
    acceleration_weight=acceleration_weight,
    posture_weight=posture_weight,
    max_iterations=max_iterations,
    max_seconds=max_seconds,
    seed=int(seed),
    diversity_tolerance=diversity_tolerance,
    exhaustive_ik_solutions=False,
    global_optimum_certified=False,
    continuous_collision_certified=False,
    dynamic_balance_certified=False,
    endpoint_rest_conditions_assumed=False,
    final_validator="omnik.ik_gen.trajectory.complete_trajectory",
    pose_mode="absolute",
    coordinate_frame="world",
    quaternion_order="wxyz",
    position_unit="m",
    joint_angle_unit="rad",
    diagnostics=diagnostics,
  )
  return _pack(
    robot,
    [checked[i] for i in order],
    [costs[i] for i in order],
    trajectory,
    time_s,
    metadata,
  )
