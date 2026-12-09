"""Trajectory-conditioned IK candidates and verified whole-trajectory paths.

No precomputed workspace library is needed. EEF targets are sampled around
the requested local increments and solved by numerical IK from the preceding
frame's reachable joint poses. Absolute source poses do not constrain the start.
"""

from __future__ import annotations

import json
import multiprocessing
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from omnik.ik_gen import RobotModel
from omnik.ik_gen.kinematics import rotation, wxyz
from omnik.ik_gen.library import FORMAT
from omnik.ik_gen.trajectory import (
  _compose_relative, _edge, _errors, _limit, _unique, _within, load_trajectory,
)
from omnik.omni_ik.data.basis import map_relative_basis
from omnik.omni_ik.data.io import json_array, metadata, save_npz
from omnik.omni_ik.data.search import (
  SearchBudgetExceeded,
  TrajectorySearchError,
  _State,
  _input,
  _positive_integer,
  _select_beam,
  resample_trajectory,
  search_trajectories,
)


def _target_deltas(robot, target, pmask, omask):
  """Extract local increments; frame zero is an unconstrained starting pose."""
  delta = np.full_like(target, np.nan)
  delta[0, :, :3] = 0.0
  delta[0, :, 3:] = [1.0, 0.0, 0.0, 0.0]
  position = np.zeros_like(pmask)
  orientation = np.zeros_like(omask)
  for frame in range(1, len(target)):
    position[frame] = pmask[frame - 1] & pmask[frame]
    orientation[frame] = omask[frame - 1] & omask[frame]
    if np.any(position[frame] & ~omask[frame - 1]):
      raise ValueError("Local translation deltas require the preceding EEF quaternion")
    for hand in np.flatnonzero(position[frame] | orientation[frame]):
      previous = rotation(target[frame - 1, hand, 3:])
      if position[frame, hand]:
        delta[frame, hand, :3] = previous.inv().apply(
          target[frame, hand, :3] - target[frame - 1, hand, :3])
      if orientation[frame, hand]:
        delta[frame, hand, 3:] = wxyz(
          previous.inv() * rotation(target[frame, hand, 3:]))
  return delta, position, orientation


def _delta_goal(previous, delta, pmask, omask):
  """Apply a local increment to one actual parent EEF configuration."""
  goal = np.full_like(previous, np.nan)
  for hand in np.flatnonzero(pmask | omask):
    parent_rotation = rotation(previous[hand, 3:])
    if pmask[hand]:
      goal[hand, :3] = previous[hand, :3] + parent_rotation.apply(delta[hand, :3])
    if omask[hand]:
      goal[hand, 3:] = wxyz(parent_rotation * rotation(delta[hand, 3:]))
  return goal


def _delta_score(robot, first, second, delta, pmask, omask, ptol, otol):
  goal = _delta_goal(robot.fk(first), delta, pmask, omask)
  pe, oe = _errors(robot.fk(second), goal, pmask, omask)
  return float(np.nansum((pe / ptol) ** 2) + np.nansum((oe / otol) ** 2))


def _delta_edge(robot, first, second, dt, velocity_limit, delta, pmask, omask,
                ptol, otol):
  previous = robot.fk(first)
  goal = _delta_goal(previous, delta, pmask, omask)
  if not _within(_errors(robot.fk(second), goal, pmask, omask), ptol, otol):
    return False, "eef_delta_tolerance", np.inf
  return _edge(robot, first, second, dt, velocity_limit, 3,
               previous, goal, pmask, pmask, omask, omask, ptol, otol)


def _ball(rng, radius):
  """Uniform translation/rotation-vector sample inside a three-dimensional ball."""
  if radius == 0:
    return np.zeros(3)
  vector = rng.normal(size=3)
  return vector * (radius * rng.random() ** (1 / 3) / max(np.linalg.norm(vector), 1e-12))


def _perturb_target(target, pmask, omask, rng, position_radius, orientation_radius):
  """Perturb EEF poses; both radii are norms, not independent axis bounds."""
  proposal = target.copy()
  for hand in np.flatnonzero(pmask):
    proposal[hand, :3] += _ball(rng, position_radius)
  for hand in np.flatnonzero(omask):
    proposal[hand, 3:] = wxyz(
      Rotation.from_rotvec(_ball(rng, orientation_radius)) * rotation(target[hand, 3:]))
  return proposal


def _candidates_at_frame(robot, parents, delta, pmask, omask, rng, *, count,
                         attempts, position_radius, orientation_radius,
                         ik_iterations, ptol, otol,
                         candidate_filter=None, statistics=None):
  choices, failures = [], Counter()
  stats = dict(drawn=0, valid=0, eef_accepted=0, edge_accepted=0,
               unique_accepted=0, retained=0, parent_checks=0,
               ik_calls=0, ik_converged=0, ik_iterations=0, ik_nonconvergence={},
               ik_nonconverged_edge_accepted=0)

  def accept(q, goal, sampled):
    okay, reason = robot.valid(q)
    if not okay:
      if sampled:
        failures[str(reason)] += 1
      return
    if sampled:
      stats["valid"] += 1
    if not _within(_errors(robot.fk(q), goal, pmask, omask), ptol, otol):
      if sampled:
        failures["eef_delta_tolerance"] += 1
      return
    if sampled:
      stats["eef_accepted"] += 1
    if candidate_filter is not None and not candidate_filter(q):
      if sampled:
        failures["no_verified_incoming_edge"] += 1
      return
    if sampled:
      stats["edge_accepted"] += 1
    if _unique(robot, choices, q):
      choices.append(np.asarray(q, dtype=float).copy())
      if sampled:
        stats["unique_accepted"] += 1
    elif sampled:
      failures["duplicate"] += 1

  # Keep valid zero-motion continuations, separately from the random budget.
  # Continuation parents are fixed for this entire frame. Every IK proposal
  # uses one of these actual parent poses, never a newly accepted child seed.
  bases = list(parents) if parents else [robot.neutral.copy()]
  goals = [_delta_goal(robot.fk(base), delta, pmask, omask) for base in bases]
  for seed, goal in zip(bases, goals, strict=True):
    stats["parent_checks"] += 1
    accept(seed, goal, False)
  for iteration in range(attempts):
    index = iteration % len(bases)
    base, goal = bases[index], goals[index]
    # Try the exact centre once per parent before spending the remaining
    # full budget on nearby EEF poses. No random joint seeds are used.
    proposal = goal if iteration < len(bases) else _perturb_target(
      goal, pmask, omask, rng, position_radius, orientation_radius)
    stats["drawn"] += 1
    converged = True
    if (pmask | omask).any():
      q, info = robot.refine(
        base, proposal, pmask, omask,
        position_tolerance=min(0.001, ptol * 0.25),
        orientation_tolerance=min(np.deg2rad(0.2), otol * 0.25),
        max_iterations=ik_iterations,
      )
      stats["ik_calls"] += 1
      stats["ik_iterations"] += int(info["iterations"])
      if info["success"]:
        stats["ik_converged"] += 1
      else:
        converged = False
        reason = str(info["reason"])
        stats["ik_nonconvergence"][reason] = stats["ik_nonconvergence"].get(reason, 0) + 1
    else:
      q = base.copy()
    # The sampled target is an IK proposal only. Acceptance below always
    # checks the original, unperturbed parent-FK + input-delta goal.
    accepted_before = stats["edge_accepted"]
    accept(q, goal, True)
    if not converged and stats["edge_accepted"] > accepted_before:
      stats["ik_nonconverged_edge_accepted"] += 1

  # Preserve smooth continuations and distinct joint branches. Farther joint
  # poses still need valid incoming edges; diversity never licenses a jump.
  costs = []
  for q in choices:
    # A candidate has one FK result. Reuse it and the fixed parent goals
    # instead of repeating FK/rotation conversion for every parent pair.
    actual = robot.fk(q)
    tracking_cost, distance = np.inf, np.inf
    for base, goal in zip(bases, goals, strict=True):
      pe, oe = _errors(actual, goal, pmask, omask)
      score = float(np.nansum((pe / ptol) ** 2) + np.nansum((oe / otol) ** 2))
      tracking_cost = min(tracking_cost, score)
      distance = min(distance, float(np.linalg.norm(robot.difference(base, q))))
    costs.append((tracking_cost, distance))
  selected = sorted(range(len(choices)), key=lambda i: (costs[i], i))[:max(1, count // 2)]
  remaining = [i for i in range(len(choices)) if i not in selected]
  while remaining and len(selected) < count:
    index = max(remaining, key=lambda i: (
      min(float(np.linalg.norm(robot.difference(choices[j], choices[i]))) for j in selected), -i))
    selected.append(index)
    remaining.remove(index)
  choices = [choices[i] for i in selected]
  stats["retained"] = len(choices)
  if statistics is not None:
    statistics.update(stats)
  return choices, failures, attempts


def build2(robot, trajectory, *, candidates=16, top_k=8, beam_width=64,
           position_radius=0.01, orientation_radius=np.deg2rad(1.5),
           ik_iterations=80, attempts_per_frame=1000, position_tolerance=0.02,
           orientation_tolerance=np.deg2rad(3), seed=0,
           max_edge_evaluations=2000000, progress=None, input_basis="pico"):
  """Return ``(verified_paths, frame_atlas)`` without a prebuilt library.

  Frame candidates are bounded by ``candidates``; fewer are reported honestly.
  The graph stores geometrically/rate-verified incoming links; acceleration is
  checked per beam history. No promise of exhaustive IK or dynamic balance.
  Call resample_trajectory first for a fixed-rate output clock.
  """
  for value, label in ((candidates, "candidates"), (top_k, "top_k"),
                       (beam_width, "beam_width"), (attempts_per_frame, "attempts_per_frame"),
                       (max_edge_evaluations, "max_edge_evaluations"),
                       (ik_iterations, "ik_iterations")):
    _positive_integer(value, label)
  if beam_width < max(top_k, candidates):
    raise ValueError("beam_width must be >= both top_k and candidates")
  if not 0 < orientation_tolerance <= np.pi or not np.isfinite(orientation_tolerance):
    raise ValueError("orientation_tolerance must be finite and in (0, pi]")
  if not np.isfinite(position_tolerance) or position_tolerance <= 0:
    raise ValueError("position_tolerance must be finite and positive")
  for value, limit, label in (
      (position_radius, position_tolerance, "position_radius"),
      (orientation_radius, orientation_tolerance, "orientation_radius")):
    if not np.isfinite(value) or not 0 <= value <= limit:
      raise ValueError(f"{label} must be finite, nonnegative and <= the acceptance tolerance")
  trajectory = map_relative_basis(trajectory, input_basis=input_basis)
  reference_qpos, time_s, target, pmask, omask = _input(robot, trajectory)
  if "eef_poses" not in trajectory:
    raise ValueError("build2 requires named EEF trajectory targets")
  delta, pmask, omask = _target_deltas(robot, target, pmask, omask)
  velocity_limit = _limit(robot.config.get("velocity_limits"), robot.model.nv, "max_velocity")
  acceleration_limit = _limit(robot.config.get("acceleration_limits"), robot.model.nv, "max_acceleration")
  rng = np.random.default_rng(seed)
  layers, states, links = [], [], []
  diagnostics = dict(candidate_counts=[], sampling_attempts=[], sampling_counts=[],
                     sampling_failures={}, rejected_edges={}, edge_evaluations=0,
                     max_edge_evaluations=max_edge_evaluations)
  # Only joint validity constrains the starting configuration. The source's
  # absolute first EEF pose never moves or refines the robot's initial pose.
  initial = robot.neutral.copy() if reference_qpos is None else reference_qpos[0].copy()
  initialization = dict(source="neutral" if reference_qpos is None else "input_qpos",
                        refinement_used=False, absolute_eef_pose_ignored=True)
  diagnostics["initialization"] = initialization
  valid, reason = robot.valid(initial)
  initialization["reason"] = str(reason)
  if not valid:
    diagnostics["stopped_at_frame"] = 0
    raise TrajectorySearchError("build2: no valid initial joint configuration", diagnostics)
  # Retain an informational cumulative reference, separate from the per-edge
  # targets used by delta constraints. Step errors may accumulate against it.
  target = delta.copy()
  nominal_pmask, nominal_omask = pmask.copy(), omask.copy()
  nominal_pmask[0] = True
  nominal_omask[0] = True
  for hand, anchor in enumerate(robot.fk(initial)):
    _compose_relative(anchor, target[:, hand], nominal_pmask[:, hand], nominal_omask[:, hand])
  rejected = Counter()
  for frame in range(len(time_s)):
    parent_indices = list(dict.fromkeys(state.indices[-1] for state in sorted(states, key=lambda s: s.cost)))
    parents = [layers[-1][i] for i in parent_indices] if frame else [initial]
    cache = {}

    def edge_to(parent, q):
      key = (parent, q.tobytes())
      if key not in cache:
        if diagnostics["edge_evaluations"] >= max_edge_evaluations:
          diagnostics.update(stopped_at_frame=frame, rejected_edges=dict(rejected))
          raise SearchBudgetExceeded("build2 finite edge-check budget exhausted", diagnostics)
        diagnostics["edge_evaluations"] += 1
        cache[key] = _delta_edge(
          robot, layers[-1][parent], q, float(time_s[frame] - time_s[frame - 1]),
          velocity_limit, delta[frame], pmask[frame], omask[frame],
          position_tolerance, orientation_tolerance,
        )
      return cache[key]

    def can_connect(q):
      dt = float(time_s[frame] - time_s[frame - 1])
      for state in states:
        parent = state.indices[-1]
        okay, reason, _ = edge_to(parent, q)
        if not okay:
          rejected[reason] += 1
          continue
        if state.velocity is not None:
          velocity = robot.difference(layers[-1][parent], q) / dt
          acceleration = 2 * (velocity - state.velocity) / (dt + state.previous_dt)
          if np.any(np.abs(acceleration) > acceleration_limit + 1e-10):
            rejected["acceleration_limit"] += 1
            continue
        return True
      return False

    statistics = {}
    if frame == 0:
      choices, failures, attempts = [initial.copy()], Counter(), 0
      statistics.update(drawn=0, valid=0, eef_accepted=0, edge_accepted=0,
                        unique_accepted=0, retained=1, parent_checks=1,
                        ik_calls=0, ik_converged=0, ik_iterations=0, ik_nonconvergence={},
                        ik_nonconverged_edge_accepted=0)
    else:
      choices, failures, attempts = _candidates_at_frame(
        robot, parents, delta[frame], pmask[frame], omask[frame], rng,
        count=candidates, attempts=attempts_per_frame,
        position_radius=position_radius, orientation_radius=orientation_radius,
        ik_iterations=ik_iterations, ptol=position_tolerance, otol=orientation_tolerance,
        candidate_filter=can_connect, statistics=statistics,
      )
    diagnostics["sampling_attempts"].append(attempts)
    diagnostics["sampling_counts"].append(statistics)
    diagnostics["sampling_failures"][str(frame)] = dict(failures)
    if frame == 0:
      states = [_State((i,), (0.0, 0.0)) for i in range(len(choices))]
      frame_links = []
    else:
      dt = float(time_s[frame] - time_s[frame - 1])
      expanded, accepted_links = [], set()
      for state in states:
        parent = state.indices[-1]
        old = layers[-1][parent]
        for child, q in enumerate(choices):
          key = (parent, child)
          okay, reason, velocity_cost = edge_to(parent, q)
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
            acceleration_cost = float(acceleration @ acceleration) * (dt + state.previous_dt) / 2
          tracking_cost = _delta_score(robot, old, q, delta[frame],
                                       pmask[frame], omask[frame],
                                       position_tolerance, orientation_tolerance)
          cost = (state.cost[0] + tracking_cost,
                  state.cost[1] + velocity_cost + 0.05 * acceleration_cost)
          expanded.append(_State(state.indices + (child,), cost, velocity, dt))
          accepted_links.add(key)
      # Drop isolated candidates: the saved atlas contains only poses with
      # an incoming link compatible with at least one complete beam history.
      reachable = sorted({state.indices[-1] for state in expanded})
      remap = {old: new for new, old in enumerate(reachable)}
      choices = [choices[i] for i in reachable]
      for state in expanded:
        state.indices = state.indices[:-1] + (remap[state.indices[-1]],)
      states = _select_beam(robot, expanded, choices, beam_width, 0.5)
      frame_links = sorted((parent, remap[child]) for parent, child in accepted_links)
    diagnostics["candidate_counts"].append(len(choices))
    diagnostics["rejected_edges"] = dict(rejected)
    if not states:
      diagnostics["stopped_at_frame"] = frame
      raise TrajectorySearchError(
        f"build2: no verified continuous path reaches frame {frame}", diagnostics)
    layers.append(choices)
    links.append(frame_links)
    if progress is not None:
      progress(1)
  verified, costs, delta_costs, seen = [], [], [], []
  for state in sorted(states, key=lambda s: (s.cost, s.indices)):
    path = np.asarray([layers[t][i] for t, i in enumerate(state.indices)])
    if any(np.max(np.abs(path - old)) <= 1e-8 for old in seen):
      continue
    seen.append(path)
    try:
      for frame in range(1, len(time_s)):
        okay, reason, _ = _delta_edge(
          robot, path[frame - 1], path[frame], time_s[frame] - time_s[frame - 1],
          velocity_limit, delta[frame], pmask[frame], omask[frame],
          position_tolerance, orientation_tolerance)
        if not okay:
          raise ValueError(f"Delta segment {frame - 1}->{frame}: {reason}")
      # Reuse prescribed-path validation for joints, collisions and rates;
      # absolute EEF targets are deliberately unconstrained here.
      checked = search_trajectories(
        robot, dict(trajectory, qpos=path, eef_poses=np.full_like(target, np.nan),
                    eef_names=np.asarray(robot.eef_names, dtype=str),
                    position_constraint_mask=np.zeros_like(pmask),
                    orientation_constraint_mask=np.zeros_like(omask),
                    pose_mode=np.asarray("absolute"), coordinate_frame=np.asarray("world")),
        top_k=1, beam_width=1,
        position_tolerance=position_tolerance, orientation_tolerance=orientation_tolerance,
        max_edge_evaluations=max_edge_evaluations,
      )
    except ValueError:
      continue
    actual = checked["eef_poses"][0]
    step_targets = np.full_like(actual, np.nan)
    step_targets[0] = actual[0]
    delta_pe = np.zeros(actual.shape[:2])
    delta_oe = np.zeros(actual.shape[:2])
    for frame in range(1, len(time_s)):
      step_targets[frame] = _delta_goal(actual[frame - 1], delta[frame],
                                       pmask[frame], omask[frame])
      delta_pe[frame], delta_oe[frame] = _errors(
        actual[frame], step_targets[frame], pmask[frame], omask[frame])
    absolute_errors = [_errors(pose, goal, pm, om) for pose, goal, pm, om in
                       zip(actual, target, nominal_pmask, nominal_omask, strict=True)]
    checked.update(
      target_eef_poses=target,
      position_constraint_mask=nominal_pmask,
      orientation_constraint_mask=nominal_omask,
      position_error_m=np.asarray([row[0] for row in absolute_errors])[None],
      orientation_error_rad=np.asarray([row[1] for row in absolute_errors])[None],
      target_eef_deltas=delta,
      delta_position_constraint_mask=pmask,
      delta_orientation_constraint_mask=omask,
      step_target_eef_poses=step_targets[None],
      delta_position_error_m=delta_pe[None],
      delta_orientation_error_rad=delta_oe[None],
    )
    verified.append(checked)
    costs.append(state.cost[1])
    delta_costs.append(state.cost[0])
    if len(verified) >= top_k:
      break
  if not verified:
    raise TrajectorySearchError("build2: no complete path passed final validation", diagnostics)
  result = dict(verified[0])
  path_fields = {"qpos", "qvel", "qacc", "eef_poses", "position_error_m",
                 "orientation_error_rad", "joint_pos", "root_pos_w", "root_quat_w",
                 "interval_qvel", "step_target_eef_poses", "delta_position_error_m",
                 "delta_orientation_error_rad"}
  for key in path_fields & result.keys():
    result[key] = np.concatenate([checked[key] for checked in verified], axis=0)
  result["path_cost"] = np.asarray(costs)
  result["delta_tracking_cost"] = np.asarray(delta_costs)
  info = metadata(result)
  for key in list(info):
    if key == "retrieval_count" or key.startswith("recovery_"):
      del info[key]
  info.update(mode="trajectory_conditioned_delta_ik", returned_paths=len(verified),
              requested_top_k=top_k, candidates_per_frame=candidates, beam_width=beam_width,
              candidate_generation="full-budget EEF target sampling and warm-start numerical IK from previous-frame joint poses",
              continuation_only=True, local_refinement=True,
              constraint_mode="local_eef_delta", first_eef_pose_ignored=True,
              objective="lexicographic summed normalized EEF delta error, then joint velocity/acceleration cost",
              target_eef_poses_semantics="nominal integrated delta reference; absolute tracking error is informational, not constrained",
              delta_error_semantics="per-edge errors against actual parent FK composed with input delta",
              absolute_drift_bounded=False,
              final_validator="local delta endpoints/interiors plus prescribed joint-path collision/rate validation",
              prebuilt_library_required=False, seed=int(seed), diagnostics=diagnostics,
              position_tolerance_m=float(position_tolerance), orientation_tolerance_rad=float(orientation_tolerance),
              position_sampling_radius_m=float(position_radius),
              orientation_sampling_radius_rad=float(orientation_radius),
              ik_max_iterations=ik_iterations,
              ik_position_tolerance_m=min(0.001, position_tolerance * 0.25),
              ik_orientation_tolerance_rad=min(np.deg2rad(0.2), orientation_tolerance * 0.25),
              attempts_per_frame=attempts_per_frame,
              parent_child_links_preserved=True,
              returned_fewer_than_requested=(len(verified) < top_k))
  result["metadata_json"] = json_array(info)
  if "input_basis_transform_json" in trajectory:
    info["input_basis_transform"] = json.loads(str(trajectory["input_basis_transform_json"].item()))
    result["metadata_json"] = json_array(info)
  counts = np.asarray([len(layer) for layer in layers], dtype=np.int64)
  offsets = np.r_[0, np.cumsum(counts)]
  flat_qpos = np.asarray([q for layer in layers for q in layer])
  parent_links, child_links = [], []
  for frame, edges in enumerate(links):
    for parent, child in edges:
      parent_links.append(int(offsets[frame - 1] + parent))
      child_links.append(int(offsets[frame] + child))
  atlas = dict(
    qpos=flat_qpos,
    eef_poses=np.asarray([robot.fk(q) for q in flat_qpos]),
    frame_index=np.repeat(np.arange(len(time_s)), counts),
    frame_offsets=offsets, candidate_counts=counts, time_s=time_s,
    edge_parent=np.asarray(parent_links, dtype=np.int64),
    edge_child=np.asarray(child_links, dtype=np.int64),
    target_eef_poses=target, target_eef_deltas=delta, eef_names=np.asarray(robot.eef_names),
    position_constraint_mask=nominal_pmask, orientation_constraint_mask=nominal_omask,
    delta_position_constraint_mask=pmask, delta_orientation_constraint_mask=omask,
    metadata_json=json_array(dict(
      format=FORMAT, model_fingerprint=robot.fingerprint,
      eef_names=list(robot.eef_names), quaternion_order="wxyz",
      source="trajectory_conditioned_build2", frames=len(time_s),
      candidates_per_frame=candidates, candidate_counts=counts.tolist(),
      position_sampling_radius_m=float(position_radius),
      orientation_sampling_radius_rad=float(orientation_radius),
      ik_max_iterations=ik_iterations, attempts_per_frame=attempts_per_frame,
      continuation_only=True, local_refinement=True,
      constraint_mode="local_eef_delta", first_eef_pose_ignored=True,
      target_eef_poses_semantics="nominal integrated delta reference only",
      absolute_drift_bounded=False,
      position_tolerance_m=float(position_tolerance), orientation_tolerance_rad=float(orientation_tolerance),
      edge_semantics="consecutive frames; collision/EEF/rate verified; acceleration feasibility depends on incoming beam history",
      pose_mode="absolute", coordinate_frame="world", position_unit="m",
      input_basis_transform=info.get("input_basis_transform"),
      exhaustive_ik_solutions=False, dynamic_balance_certified=False,
      continuous_collision_certified=info.get("continuous_collision_certified", False),
      collision_edge_validation=info.get("collision_edge_validation"),
    )),
  )
  return result, atlas


_WORKER_ROBOT = None


def _init_worker(robot_config):
  global _WORKER_ROBOT
  _WORKER_ROBOT = RobotModel(robot_config)


def _episode(job, robot=None, progress=False):
  robot = _WORKER_ROBOT if robot is None else robot
  source, destination = Path(job["input"]), Path(job["output"])
  atlas_path = Path(job["library"])
  try:
    if not job["overwrite"]:
      for path in (destination, atlas_path):
        if path.exists():
          raise FileExistsError(f"Use --overwrite to replace {path}")
    original = map_relative_basis(load_trajectory(source), input_basis=job["options"].get("input_basis", "pico"))
    trajectory = resample_trajectory(robot, original, fps=job["fps"])
    if "input_basis_transform_json" in original:
      trajectory["input_basis_transform_json"] = original["input_basis_transform_json"]
    with tqdm(total=len(trajectory["time_s"]), desc=source.name, unit="frame",
              disable=not progress, leave=False) as bar:
      result, atlas = build2(robot, trajectory, progress=bar.update if progress else None, **job["options"])
    for data in (result, atlas):
      info = metadata(data)
      info["source_trajectory"] = str(source)
      data["metadata_json"] = json_array(info)
    save_npz(atlas_path, atlas, force=job["overwrite"])
    save_npz(destination, result, force=job["overwrite"])
    return dict(input=str(source), output=str(destination), library=str(atlas_path),
                frames=len(trajectory["time_s"]), paths=len(result["qpos"]),
                min_candidates=int(atlas["candidate_counts"].min()),
                max_candidates=int(atlas["candidate_counts"].max()))
  except (ValueError, RuntimeError, OSError) as error:
    failure = dict(input=str(source), error=f"{type(error).__name__}: {error}")
    if hasattr(error, "diagnostics"):
      failure["diagnostics"] = error.diagnostics
    return failure


def build2_directory(robot_config, input_path, output_path, *, fps=30.0,
                     nodes=1, overwrite=False, **options):
  """Solve every whole NPZ episode, with deterministic independent workers."""
  _positive_integer(nodes, "nodes")
  source, output = Path(input_path).expanduser().resolve(), Path(output_path).expanduser().resolve()
  episodes = [source] if source.is_file() else sorted(source.glob("*.npz"))
  if not episodes:
    raise ValueError(f"No NPZ trajectories found in {source}")
  robot_config = str(Path(robot_config).expanduser().resolve())
  options = dict(options)
  seed = int(options.pop("seed", 0))
  jobs = [dict(input=str(episode), output=str(output / "joints" / episode.name),
               library=str(output / "libraries" / episode.name), fps=fps,
               overwrite=overwrite, options=dict(options, seed=seed + i))
          for i, episode in enumerate(episodes)]
  for job in jobs:
    if Path(job["input"]) in (Path(job["output"]), Path(job["library"])):
      raise ValueError("build2 outputs must differ from input trajectories")
  output.mkdir(parents=True, exist_ok=True)
  report = dict(method="trajectory_conditioned_build2", status="running", input=str(source),
                robot_config=robot_config, fps=fps, nodes=min(nodes, len(jobs)),
                total_episodes=len(jobs), outputs=[], failures=[])

  def record(outcome):
    report["failures" if "error" in outcome else "outputs"].append(outcome)
    temporary = output / ".summary.pending"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "summary.json")

  if nodes == 1:
    robot = RobotModel(robot_config)
    for job in tqdm(jobs, desc="build2", unit="episode"):
      record(_episode(job, robot, progress=True))
  else:
    # Spawn creates independent MuJoCo models; no instance or live state is shared.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(nodes, len(jobs)), mp_context=context,
                             initializer=_init_worker, initargs=(robot_config,)) as pool:
      futures = [pool.submit(_episode, job) for job in jobs]
      for future in tqdm(as_completed(futures), total=len(futures), desc="build2", unit="episode"):
        record(future.result())
  report["outputs"].sort(key=lambda item: item["input"])
  report["failures"].sort(key=lambda item: item["input"])
  report["status"] = "completed" if not report["failures"] else "completed_with_failures"
  (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  return report
