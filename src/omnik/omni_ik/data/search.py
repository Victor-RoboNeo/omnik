"""Finite multi-branch kinematic trajectory search and fixed-rate resampling.

This module does not start a simulator or control a robot. Robot interpolation
and differences use the model's manifold operations, including floating roots.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np

from omnik.ik_gen.trajectory import (
  _candidates,
  _constraints,
  _edge,
  _errors,
  _limit,
  _names,
  _slerp,
  _time,
  _unique,
  _within,
  complete_trajectory,
)


class TrajectorySearchError(ValueError):
  """No complete verified path was produced; diagnostics contain no fake path."""

  def __init__(self, message, diagnostics):
    super().__init__(message)
    self.diagnostics = diagnostics


class SearchBudgetExceeded(TrajectorySearchError):
  """The finite edge-check budget was exhausted before search completed."""


def _positive_integer(value, label):
  if (
    isinstance(value, (bool, np.bool_))
    or not isinstance(value, (int, np.integer))
    or value < 1
  ):
    raise ValueError(f"{label} must be a positive integer")
  return int(value)


def _input(robot, trajectory):
  """Resolve named joints/root fields without guessing names or frame rates."""
  if (
    "model_fingerprint" in trajectory
    and str(np.asarray(trajectory["model_fingerprint"]).item()) != robot.fingerprint
  ):
    raise ValueError("Trajectory model_fingerprint does not match the robot")
  if "qpos" in trajectory:
    qpos = np.asarray(trajectory["qpos"], dtype=float)
    if qpos.ndim != 2 or qpos.shape[1] != robot.model.nq or not np.isfinite(qpos).all():
      raise ValueError(f"qpos must be finite [T, {robot.model.nq}]")
    frames = len(qpos)
  elif "joint_pos" in trajectory:
    if "joint_names" not in trajectory:
      raise ValueError("joint_pos requires explicit joint_names")
    qpos = np.asarray(
      robot.qpos_from_joints(
        trajectory["joint_pos"],
        _names(trajectory["joint_names"]),
        root_pos_w=trajectory.get("root_pos_w"),
        root_quat_w=trajectory.get("root_quat_w"),
      ),
      dtype=float,
    )
    if qpos.ndim != 2 or qpos.shape[1] != robot.model.nq or not np.isfinite(qpos).all():
      raise ValueError("Named joint conversion returned invalid qpos")
    frames = len(qpos)
  elif "eef_poses" in trajectory:
    qpos = None
    poses = np.asarray(trajectory["eef_poses"])
    if poses.ndim != 3:
      raise ValueError("eef_poses must have shape [T, E, 7]")
    frames = len(poses)
  else:
    raise ValueError("Provide qpos, named joint_pos, or named eef_poses")
  if frames < 1:
    raise ValueError("A trajectory needs at least one frame")
  time_s = _time(trajectory, frames)
  target, pmask, omask = _constraints(robot, trajectory, frames)
  return qpos, time_s, target, pmask, omask


def _named_joint_output(robot, qpos):
  result = {}
  if hasattr(robot, "scalar"):
    names = list(robot.scalar)
    result["joint_names"] = np.asarray(names, dtype=str)
    result["joint_pos"] = qpos[..., [robot.scalar[name][1] for name in names]].copy()
  if getattr(robot, "free_joint", None) is not None:
    address = int(robot.model.jnt_qposadr[robot.free_joint])
    result["root_pos_w"] = qpos[..., address : address + 3].copy()
    result["root_quat_w"] = qpos[..., address + 3 : address + 7].copy()
  return result


def resample_trajectory(robot, trajectory, *, fps=30.0, max_frames=1000000):
  """Resample on ``arange(N)/fps``; drop the fractional last interval.

  Time starts at zero and the source offset is recorded in metadata. No short
  extra last interval is appended. A position/quaternion block is interpolated
  only when both adjacent source blocks are constrained; at an exact source
  knot that knot's own mask applies. Thus a gap/constraint switch is never
  filled using a distant finite observation. Positions use linear interpolation
  and quaternions use normalized shortest-arc SLERP. Joint paths use
  ``robot.interpolate`` rather than linear quaternion coordinates.

  Existing joint paths are preserved as joint paths. This function does not
  reinterpret their FK as new EEF targets. It does not certify interpolated
  collision safety; search/final validation performs that check.
  """
  try:
    rate = np.asarray(fps, dtype=float)
  except (TypeError, ValueError) as error:
    raise ValueError("fps must be a finite positive scalar") from error
  if (
    isinstance(fps, (bool, np.bool_))
    or rate.ndim != 0
    or not np.isfinite(rate).all()
    or rate.item() <= 0
  ):
    raise ValueError("fps must be a finite positive scalar")
  fps = float(rate.item())
  max_frames = _positive_integer(max_frames, "max_frames")
  qpos, source_time, target, pmask, omask = _input(robot, trajectory)
  relative = source_time - source_time[0]
  duration = float(relative[-1])
  # Only compensate floating-point roundoff at an exact grid boundary.
  tolerance = 16 * np.finfo(float).eps * max(1.0, duration)
  intervals_float = duration * fps
  if not np.isfinite(intervals_float) or intervals_float > max_frames:
    raise ValueError(f"Resampling exceeds max_frames={max_frames}")
  nearest = round(intervals_float)
  if abs(intervals_float - nearest) <= tolerance * fps:
    intervals = int(nearest)
  else:
    intervals = int(np.floor(intervals_float))
  if intervals + 1 > max_frames:
    raise ValueError(f"Resampling exceeds max_frames={max_frames}")
  grid = np.arange(intervals + 1, dtype=float) / fps
  out_target = np.full((len(grid), len(robot.eef_names), 7), np.nan)
  out_qpos = None if qpos is None else np.empty((len(grid), robot.model.nq))
  for row, time_s in enumerate(grid):
    # searchsorted on the normalized clock avoids adding large epoch offsets.
    right = int(np.searchsorted(relative, time_s, side="left"))
    knot = None
    for index in (right, right - 1):
      if 0 <= index < len(relative) and abs(relative[index] - time_s) <= tolerance:
        knot = index
        break
    if knot is not None:
      out_target[row] = target[knot]
      if out_qpos is not None:
        out_qpos[row] = qpos[knot]
      continue
    if right == 0 or right == len(relative):
      raise ValueError("Fixed-rate grid would extrapolate beyond source trajectory")
    left = right - 1
    alpha = float((time_s - relative[left]) / (relative[right] - relative[left]))
    position = pmask[left] & pmask[right]
    orientation = omask[left] & omask[right]
    out_target[row, position, :3] = (1 - alpha) * target[
      left, position, :3
    ] + alpha * target[right, position, :3]
    for eef in np.flatnonzero(orientation):
      out_target[row, eef, 3:] = _slerp(
        target[left, eef, 3:], target[right, eef, 3:], alpha
      )
    if out_qpos is not None:
      out_qpos[row] = robot.interpolate(qpos[left], qpos[right], alpha)
  metadata = dict(
    format="omniik-resampling-v1",
    fps=fps,
    dt_s=1 / fps,
    source_frames=len(source_time),
    frames=len(grid),
    source_start_time_s=float(source_time[0]),
    source_duration_s=duration,
    sampled_duration_s=float(grid[-1]),
    truncated_tail_s=max(0.0, duration - float(grid[-1])),
    boundary_roundoff_extension_s=max(0.0, float(grid[-1]) - duration),
    last_partial_interval="truncated",
    time_origin="source first frame mapped to zero",
    constraint_interpolation="adjacent shared finite blocks only; exact knots retain own masks",
    position_interpolation="linear",
    quaternion_interpolation="shortest-arc SLERP",
    joint_interpolation="robot.interpolate manifold operation",
    pose_mode="absolute",
    coordinate_frame="world",
    quaternion_order="wxyz",
    resampling_collision_certified=False,
  )
  result = dict(
    time_s=grid,
    fps=np.asarray(fps),
    dt=np.asarray(1 / fps),
    pose_mode=np.asarray("absolute"),
    coordinate_frame=np.asarray("world"),
    quaternion_order=np.asarray("wxyz"),
    model_fingerprint=np.asarray(robot.fingerprint),
    resampling_metadata_json=np.asarray(json.dumps(metadata, allow_nan=False)),
  )
  if out_qpos is not None:
    result["qpos"] = out_qpos
    result.update(_named_joint_output(robot, out_qpos))
  if "eef_poses" in trajectory:
    result.update(
      eef_names=np.asarray(robot.eef_names, dtype=str),
      eef_poses=out_target,
      position_constraint_mask=np.isfinite(out_target[..., :3]).all(-1),
      orientation_constraint_mask=np.isfinite(out_target[..., 3:]).all(-1),
    )
  return result


@dataclass
class _State:
  indices: tuple
  cost: float
  velocity: object = None
  previous_dt: object = None


def _cost(
  robot,
  qpos,
  time_s,
  velocity_weight,
  acceleration_weight,
  previous_v=None,
  previous_dt=None,
):
  total = 0.0
  for first, second, dt in zip(qpos[:-1], qpos[1:], np.diff(time_s), strict=True):
    velocity = robot.difference(first, second) / dt
    total += velocity_weight * float(velocity @ velocity) * dt
    if previous_v is not None:
      acceleration = 2 * (velocity - previous_v) / (dt + previous_dt)
      total += (
        acceleration_weight
        * float(acceleration @ acceleration)
        * (dt + previous_dt)
        / 2
      )
    previous_v, previous_dt = velocity, dt
  return float(total)


def _continue_candidates(
  robot,
  previous,
  states,
  target,
  pmask,
  omask,
  position_tolerance,
  orientation_tolerance,
):
  """Refine each reachable parent independently and retain its child links."""
  choices, children, failures = [], {}, Counter()
  for parent in dict.fromkeys(state.indices[-1] for state in states):
    seed = np.asarray(previous[parent], dtype=float).copy()
    children[parent] = []
    if (pmask | omask).any():
      q, info = robot.refine(
        seed,
        target,
        pmask,
        omask,
        position_tolerance=position_tolerance,
        orientation_tolerance=orientation_tolerance,
        max_iterations=80,
      )
      if not info.get("success", False):
        failures[str(info.get("reason", "refinement_failed"))] += 1
        continue
      q = np.asarray(q, dtype=float)
    else:
      # A missing target permits a hold, never a reset to an unrelated pose.
      q = seed
    okay, reason = robot.valid(q)
    if not okay:
      failures[str(reason)] += 1
      continue
    if not _within(
      _errors(robot.fk(q), target, pmask, omask),
      position_tolerance,
      orientation_tolerance,
    ):
      failures["eef_tolerance"] += 1
      continue
    # Share only identical configurations: near-equal IK endpoints still have
    # distinct edges and can straddle a strict EEF/velocity tolerance.
    index = next(
      (i for i, old in enumerate(choices) if np.array_equal(old, q)), None
    )
    if index is None:
      index = len(choices)
      choices.append(q.copy())
    children[parent].append(index)
  return choices, children, failures


def _clock_metadata(trajectory, time_s):
  differences = np.diff(time_s)
  if len(differences):
    dt = float(differences[0])
    uniform = bool(np.allclose(differences, dt, rtol=1e-10, atol=1e-12))
  elif "fps" in trajectory:
    fps = np.asarray(trajectory["fps"], dtype=float)
    uniform = bool(fps.size == 1 and np.isfinite(fps).all() and fps.item() > 0)
    dt = 1 / float(fps.item()) if uniform else np.nan
  else:
    uniform, dt = False, np.nan
  return uniform, dt if uniform else np.nan


def search_trajectories(
  robot,
  trajectory,
  library=None,
  *,
  top_k=8,
  beam_width=64,
  candidates=12,
  retrieval_count=48,
  position_tolerance=0.01,
  orientation_tolerance=np.pi / 90,
  max_velocity=None,
  max_acceleration=None,
  velocity_weight=1.0,
  acceleration_weight=0.05,
  edge_substeps=3,
  initial_qpos=None,
  initial_qvel=None,
  initial_previous_dt=None,
  max_edge_evaluations=200000,
  progress=None,
):
  """Return up to ``top_k`` distinct complete paths from a finite beam search.

  Call :func:`resample_trajectory` first when a fixed 30 Hz clock is required.
  Search itself uses the actual input timestamps, including nonuniform clocks.
  Each expansion checks interval velocity and centered interior acceleration;
  its cost integrates squared velocity and squared interior acceleration.
  Endpoints do not imply an unprovided at-rest boundary condition.

  EEF-only inputs retrieve/refine candidates at frame zero. Each later frame
  refines only the reachable preceding solutions, preserving parent/child
  links; no library or neutral-pose reset is used after initialization.
  Entirely unconstrained frames hold each reachable preceding pose. Existing
  qpos or named joint inputs represent a prescribed path and return at most one path.
  ``initial_qpos`` fixes frame zero. Limits default to robot.config values.
  For overlapping sequential chunks, pass the last qpos as ``initial_qpos``
  and the last interval velocity/duration as ``initial_qvel`` and
  ``initial_previous_dt`` to check acceleration across the shared frame.
  Independent calls never infer or cache a preceding chunk's state.

  The beam can prune feasible or lower-cost paths. This is neither all IK
  solutions nor a global continuous optimum. Every returned path is finally
  revalidated through ik_gen.complete_trajectory. Edge checks sample interiors
  and do not certify continuous collision freedom or dynamic balance. Budget
  exhaustion raises SearchBudgetExceeded; failure never returns partial paths
  disguised as successful complete ones.
  """
  top_k = _positive_integer(top_k, "top_k")
  beam_width = _positive_integer(beam_width, "beam_width")
  candidates = _positive_integer(candidates, "candidates")
  retrieval_count = _positive_integer(retrieval_count, "retrieval_count")
  edge_substeps = _positive_integer(edge_substeps, "edge_substeps")
  max_edge_evaluations = _positive_integer(max_edge_evaluations, "max_edge_evaluations")
  if beam_width < top_k or retrieval_count < candidates:
    raise ValueError("Need beam_width >= top_k and retrieval_count >= candidates")
  if (
    not np.isfinite(position_tolerance)
    or position_tolerance <= 0
    or not np.isfinite(orientation_tolerance)
    or orientation_tolerance <= 0
  ):
    raise ValueError("EEF tolerances must be finite and positive")
  for label, weight in [
    ("velocity_weight", velocity_weight),
    ("acceleration_weight", acceleration_weight),
  ]:
    if not np.isfinite(weight) or weight < 0:
      raise ValueError(f"{label} must be finite and nonnegative")
  if velocity_weight == acceleration_weight == 0:
    raise ValueError("At least one trajectory cost weight must be positive")
  qpos, time_s, target, pmask, omask = _input(robot, trajectory)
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
  initial = None
  if initial_qpos is not None:
    initial = np.asarray(initial_qpos, dtype=float)
    if initial.shape != (robot.model.nq,) or not np.isfinite(initial).all():
      raise ValueError("initial_qpos has invalid shape or nonfinite values")
    okay, reason = robot.valid(initial)
    if not okay:
      raise ValueError(f"Invalid initial_qpos: {reason}")
  previous_velocity, previous_dt = None, None
  if (initial_qvel is None) != (initial_previous_dt is None):
    raise ValueError("initial_qvel and initial_previous_dt must be provided together")
  if initial_qvel is not None:
    if initial is None:
      raise ValueError("initial_qvel requires initial_qpos at the shared first frame")
    previous_velocity = np.asarray(initial_qvel, dtype=float)
    if (
      previous_velocity.shape != (robot.model.nv,)
      or not np.isfinite(previous_velocity).all()
    ):
      raise ValueError("initial_qvel has invalid shape or nonfinite values")
    duration = np.asarray(initial_previous_dt, dtype=float)
    if (
      isinstance(initial_previous_dt, (bool, np.bool_))
      or duration.ndim != 0
      or not np.isfinite(duration)
      or duration <= 0
    ):
      raise ValueError("initial_previous_dt must be a finite positive scalar")
    previous_dt = float(duration)
    if np.any(np.abs(previous_velocity) > velocity_limit + 1e-10):
      raise ValueError("initial_qvel exceeds max_velocity")
  diagnostics = dict(
    candidate_counts=[],
    rejected_edges={},
    refinement_failures={},
    edge_evaluations=0,
    beam_pruned_states=0,
    max_edge_evaluations=max_edge_evaluations,
  )
  states, layers, rejected = [], [], Counter()
  if qpos is None:
    if library is None:
      raise ValueError("EEF-only search requires a configuration library")
    for frame in range(len(time_s)):
      children = None
      if frame == 0 and initial is not None:
        if not _within(
          _errors(robot.fk(initial), target[frame], pmask[frame], omask[frame]),
          position_tolerance,
          orientation_tolerance,
        ):
          raise ValueError(
            "initial_qpos does not satisfy frame zero; prepend a timed transition"
          )
        choices, failures = [initial.copy()], {}
      elif frame > 0:
        choices, children, failures = _continue_candidates(
          robot,
          layers[-1],
          states,
          target[frame],
          pmask[frame],
          omask[frame],
          position_tolerance,
          orientation_tolerance,
        )
      elif (pmask[frame] | omask[frame]).any():
        choices, failures = _candidates(
          robot,
          library,
          target[frame],
          pmask[frame],
          omask[frame],
          [],
          candidates,
          retrieval_count,
          position_tolerance,
          orientation_tolerance,
        )
      else:
        # With no first-frame target, initialize a finite set of valid seeds.
        seeds = [robot.neutral]
        rows = np.linspace(
          0, len(library.qpos) - 1, min(retrieval_count, len(library.qpos)), dtype=int
        )
        seeds.extend(library.qpos[rows])
        choices, failures = [], Counter()
        for seed in seeds:
          okay, reason = robot.valid(seed)
          if not okay:
            failures[reason] += 1
          elif _unique(robot, choices, seed):
            choices.append(np.asarray(seed).copy())
          if len(choices) >= candidates:
            break
      diagnostics["candidate_counts"].append(len(choices))
      diagnostics["refinement_failures"][str(frame)] = dict(failures)
      if not choices:
        diagnostics["stopped_at_frame"] = frame
        message = (
          f"No reachable parent could continue at frame {frame}"
          if frame > 0
          else "No feasible IK candidates at frame 0"
        )
        raise TrajectorySearchError(
          message, diagnostics
        )
      layers.append(choices)
      if frame == 0:
        states = [
          _State((index,), 0.0, previous_velocity, previous_dt)
          for index in range(len(choices))
        ]
        diagnostics["beam_pruned_states"] += max(0, len(states) - beam_width)
        states = states[:beam_width]
        if progress is not None:
          progress(1)
        continue
      dt = float(time_s[frame] - time_s[frame - 1])
      cache, expanded = {}, []
      for state in states:
        previous_index = state.indices[-1]
        old = layers[frame - 1][previous_index]
        for index in children[previous_index]:
          q = choices[index]
          key = previous_index, index
          if key not in cache:
            if diagnostics["edge_evaluations"] >= max_edge_evaluations:
              diagnostics["rejected_edges"] = dict(rejected)
              diagnostics["stopped_at_frame"] = frame
              raise SearchBudgetExceeded(
                "Finite edge-check budget exhausted", diagnostics
              )
            diagnostics["edge_evaluations"] += 1
            cache[key] = _edge(
              robot,
              old,
              q,
              dt,
              velocity_limit,
              edge_substeps,
              target[frame - 1],
              target[frame],
              pmask[frame - 1],
              pmask[frame],
              omask[frame - 1],
              omask[frame],
              position_tolerance,
              orientation_tolerance,
            )
          okay, reason, velocity_cost = cache[key]
          if not okay:
            rejected[reason] += 1
            continue
          velocity = robot.difference(old, q) / dt
          acceleration_cost = 0.0
          if state.velocity is not None:
            acceleration = 2 * (velocity - state.velocity) / (dt + state.previous_dt)
            if np.any(np.abs(acceleration) > acceleration_limit + 1e-10):
              rejected["acceleration_limit"] += 1
              continue
            acceleration_cost = (
              float(acceleration @ acceleration) * (dt + state.previous_dt) / 2
            )
          cost = (
            state.cost
            + velocity_weight * velocity_cost
            + acceleration_weight * acceleration_cost
          )
          expanded.append(_State(state.indices + (index,), float(cost), velocity, dt))
      diagnostics["rejected_edges"] = dict(rejected)
      if not expanded:
        diagnostics["stopped_at_frame"] = frame
        raise TrajectorySearchError(
          f"No feasible continuous paths reach frame {frame}", diagnostics
        )
      expanded.sort(key=lambda state: (state.cost, state.indices))
      diagnostics["beam_pruned_states"] += max(0, len(expanded) - beam_width)
      states = expanded[:beam_width]
      if progress is not None:
        progress(1)
    candidate_paths = [
      np.asarray([layers[t][index] for t, index in enumerate(state.indices)])
      for state in states
    ]
    candidate_costs = [state.cost for state in states]
  else:
    candidate_paths = [qpos]
    candidate_costs = [
      _cost(
        robot, qpos, time_s, velocity_weight, acceleration_weight,
        previous_velocity, previous_dt,
      )
    ]
    if progress is not None:
      progress(len(time_s))
  verified, costs, final_failures = [], [], Counter()
  validation_input = dict(
    time_s=time_s,
    eef_poses=target,
    eef_names=np.asarray(robot.eef_names, dtype=str),
    pose_mode=np.asarray("absolute"),
    coordinate_frame=np.asarray("world"),
    quaternion_order=np.asarray("wxyz"),
  )
  for path, cost in zip(candidate_paths, candidate_costs, strict=True):
    try:
      if previous_velocity is not None and len(path) > 1:
        first_dt = float(time_s[1] - time_s[0])
        first_velocity = robot.difference(path[0], path[1]) / first_dt
        boundary_acceleration = 2 * (first_velocity - previous_velocity) / (
          first_dt + previous_dt
        )
        if np.any(np.abs(boundary_acceleration) > acceleration_limit + 1e-10):
          raise ValueError("Shared-frame boundary exceeds max_acceleration")
      checked = complete_trajectory(
        robot,
        dict(validation_input, qpos=path),
        position_tolerance=position_tolerance,
        orientation_tolerance=orientation_tolerance,
        max_velocity=velocity_limit,
        max_acceleration=acceleration_limit,
        edge_substeps=edge_substeps,
        initial_qpos=initial,
      )
    except ValueError as error:
      final_failures[str(error)] += 1
      continue
    verified.append(checked)
    costs.append(cost)
    if len(verified) >= top_k:
      break
  if not verified:
    diagnostics["final_validation_failures"] = dict(final_failures)
    raise TrajectorySearchError("No complete path passed final validation", diagnostics)
  result = {}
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
  for name, value in verified[0].items():
    if name == "metadata_json":
      continue
    result[name] = (
      np.stack([path[name] for path in verified])
      if name in path_fields
      else value.copy()
    )
  differences = np.diff(time_s)
  interval_qvel = np.empty((len(verified), len(differences), robot.model.nv))
  for path_index, path in enumerate(result["qpos"]):
    for frame, dt in enumerate(differences):
      interval_qvel[path_index, frame] = (
        robot.difference(path[frame], path[frame + 1]) / dt
      )
  uniform, dt = _clock_metadata(trajectory, time_s)
  result.update(
    path_cost=np.asarray(costs),
    interval_qvel=interval_qvel,
    dt_s=differences,
    dt=np.asarray(dt),
    fps=np.asarray(1 / dt if uniform else np.nan),
    model_fingerprint=np.asarray(robot.fingerprint),
  )
  metadata = dict(
    format="omniik-finite-trajectory-search-v1",
    model_fingerprint=robot.fingerprint,
    mode="prescribed_joint_path"
    if qpos is not None
    else "finite_second_order_beam_search",
    returned_paths=len(verified),
    requested_top_k=top_k,
    frames=len(time_s),
    candidates_per_frame=candidates,
    retrieval_count=retrieval_count,
    beam_width=beam_width,
    candidate_generation="frame zero retrieval; then reachable-parent refinement only",
    parent_child_links_preserved=True,
    initial_velocity_boundary_checked=(previous_velocity is not None and len(time_s) > 1),
    initial_previous_dt_s=previous_dt,
    finite_candidates_only=True,
    exhaustive_ik_solutions=False,
    global_optimum_certified=False,
    continuous_collision_certified=False,
    dynamic_balance_certified=False,
    final_validator="omnik.ik_gen.trajectory.complete_trajectory",
    edge_interior_samples=edge_substeps,
    uniform_sampling=uniform,
    fps=(1 / dt if uniform else None),
    dt_s=(dt if uniform else None),
    velocity_weight=float(velocity_weight),
    acceleration_weight=float(acceleration_weight),
    objective="weighted integral squared interval velocity + squared centered acceleration; includes supplied incoming-velocity boundary",
    acceleration_checked_during_search=True,
    velocity_time_convention="qvel[0]=interval_qvel[0]; qvel[t>0]=interval_qvel[t-1]",
    interval_velocity_convention="interval_qvel[t]=difference(q[t],q[t+1])/dt; no terminal next frame",
    acceleration_time_convention="centered interior finite differences; endpoints copy nearest interior; T<3 zero",
    endpoint_rest_conditions_assumed=False,
    pose_mode="absolute",
    coordinate_frame="world",
    quaternion_order="wxyz",
    position_unit="m",
    joint_angle_unit="rad",
    diagnostics=diagnostics,
    final_validation_failures=dict(final_failures),
    returned_fewer_than_requested=(len(verified) < top_k),
  )
  if "resampling_metadata_json" in trajectory:
    metadata["resampling"] = json.loads(
      str(np.asarray(trajectory["resampling_metadata_json"]).item())
    )
  result["metadata_json"] = np.asarray(json.dumps(metadata, allow_nan=False))
  return result
