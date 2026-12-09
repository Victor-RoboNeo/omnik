"""Fixed absolute EEF goals and exact search in a finite whole-path IK graph.

IK sampling/retention is heuristic. Once retained, every adjacent candidate
pair is checked and K-best second-order dynamic programming is exact. The
certificate concerns this finite graph, never all continuous IK solutions.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from omnik.ik_gen.kinematics import rotation, wxyz
from omnik.ik_gen.library import FORMAT
from omnik.ik_gen.trajectory import (
  _edge,
  _errors,
  _limit,
  _unique,
  _within,
  complete_trajectory,
)
from omnik.omni_ik.data.basis import map_relative_basis
from omnik.omni_ik.data.goal_dp import solve_layered_graph
from omnik.omni_ik.data.io import json_array, metadata
from omnik.omni_ik.data.search import (
  SearchBudgetExceeded,
  TrajectorySearchError,
  _clock_metadata,
  _input,
  _positive_integer,
)


def _ball(rng, radius):
  direction = rng.normal(size=3)
  return direction * (
    radius * rng.random() ** (1 / 3) / max(np.linalg.norm(direction), 1e-12)
  )


def _proposal(goal, pmask, omask, rng, pradius, oradius):
  result = goal.copy()
  for eef in np.flatnonzero(pmask):
    result[eef, :3] += _ball(rng, pradius)
  for eef in np.flatnonzero(omask):
    result[eef, 3:] = wxyz(
      Rotation.from_rotvec(_ball(rng, oradius)) * rotation(goal[eef, 3:])
    )
  return result


def _retain(robot, choices, count):
  """Preserve warm-start branches, then retain joint-space diversity.

  Order is intentional: old retained candidates precede new ones on later
  passes, preserving a core of forward continuations during backward sampling.
  This is candidate construction, not pruning of DP histories.
  """
  if len(choices) <= count:
    return choices
  selected = list(range(max(1, count // 2)))
  remaining = list(range(len(selected), len(choices)))
  distances = {
    i: min(
      float(np.linalg.norm(robot.difference(choices[j], choices[i]))) for j in selected
    )
    for i in remaining
  }
  while remaining and len(selected) < count:
    index = max(remaining, key=lambda i: (distances[i], -i))
    selected.append(index)
    remaining.remove(index)
    for i in remaining:
      distances[i] = min(
        distances[i],
        float(np.linalg.norm(robot.difference(choices[index], choices[i]))),
      )
  return [choices[i] for i in selected]


def _sample_frame(
  robot,
  goal,
  pmask,
  omask,
  old,
  neighbors,
  hint,
  library,
  rng,
  *,
  count,
  attempts,
  retrieval_count,
  ik_iterations,
  ptol,
  otol,
  pradius,
  oradius,
  preserve_old=False,
  seed_offset=0,
):
  choices = [q.copy() for q in old]
  seeds = [q.copy() for q in neighbors] + [q.copy() for q in old]
  if hint is not None:
    seeds.insert(0, np.asarray(hint).copy())
  seeds.append(robot.neutral.copy())
  constrained = bool((pmask | omask).any())
  if library is not None and constrained:
    rows = library.query(goal, pmask, omask, k=retrieval_count)
    seeds.extend(library.qpos[int(row)].copy() for row in rows)
  statistics = dict(
    attempts=attempts,
    ik_calls=0,
    ik_converged=0,
    ik_iterations=0,
    accepted=0,
    unique=0,
    retained=0,
  )
  failures = Counter()
  # Seed warm starts and neutral before random restarts. Random joint seeds
  # are essential to discover branches unrelated to a single local IK solve.
  warm_index = 0
  for attempt in range(attempts):
    if preserve_old and attempt % 4 != 3:
      seed = seeds[(seed_offset + warm_index) % len(seeds)]
      warm_index += 1
    elif not preserve_old and attempt < len(seeds):
      seed = seeds[attempt]
    else:
      seed = robot.sample(rng.random((1, robot.sample_dimension)))[0]
    if constrained:
      # Alternate exact goals and tolerance-ball proposals. All acceptance
      # checks below compare FK to the same original fixed absolute goal.
      proposed = (
        goal
        if attempt % 2 == 0 or (preserve_old and attempt % 8 == 7)
        else _proposal(goal, pmask, omask, rng, pradius, oradius)
      )
      q, info = robot.refine(
        seed,
        proposed,
        pmask,
        omask,
        position_tolerance=min(0.001, ptol * 0.25),
        orientation_tolerance=min(np.deg2rad(0.2), otol * 0.25),
        max_iterations=ik_iterations,
      )
      statistics["ik_calls"] += 1
      statistics["ik_converged"] += int(info["success"])
      statistics["ik_iterations"] += int(info["iterations"])
    else:
      q = robot.project(seed)
    okay, reason = robot.valid(q)
    if not okay:
      failures[str(reason)] += 1
      continue
    if not _within(_errors(robot.fk(q), goal, pmask, omask), ptol, otol):
      failures["fixed_absolute_eef_tolerance"] += 1
      continue
    statistics["accepted"] += 1
    if _unique(robot, choices, q):
      choices.append(np.asarray(q).copy())
      statistics["unique"] += 1
    else:
      failures["duplicate"] += 1
  if preserve_old:
    # Recovery is append-only: indices and previously verified paths survive.
    new = _retain(robot, choices[len(old) :], count) if count else []
    choices = choices[: len(old)] + new
    statistics["new_retained"] = len(new)
  else:
    choices = _retain(robot, choices, count)
  statistics["retained"] = len(choices)
  statistics["failures"] = dict(failures)
  return choices, statistics


def _time_weights(time_s):
  if len(time_s) == 1:
    return np.ones(1)
  dt = np.diff(time_s)
  return np.r_[dt[0] / 2, (dt[:-1] + dt[1:]) / 2, dt[-1] / 2]


def _nonnegative_integer(value, label):
  if (
    isinstance(value, (bool, np.bool_))
    or not isinstance(value, (int, np.integer))
    or value < 0
  ):
    raise ValueError(f"{label} must be a nonnegative integer")
  return int(value)


def _recovery_seeds(robot, layers, frame, time_s, forward, count):
  """Use both neighbors and projected time-weighted branch bridges as seeds."""
  left = layers[frame - 1] if frame else []
  right = layers[frame + 1] if frame + 1 < len(layers) else []
  bridges = []
  if left and right:
    alpha = float(
      (time_s[frame] - time_s[frame - 1]) / (time_s[frame + 1] - time_s[frame - 1])
    )
    for first in left[:count]:
      second = min(
        right, key=lambda q: float(np.linalg.norm(robot.difference(first, q)))
      )
      bridges.append(robot.interpolate(first, second, alpha))
  return bridges + (left + right if forward else right + left)


def build_goal(
  robot,
  trajectory,
  library=None,
  *,
  candidates=16,
  top_k=1,
  attempts_per_frame=64,
  passes=2,
  ik_iterations=80,
  position_radius=0.003,
  orientation_radius=np.pi / 360,
  position_tolerance=0.01,
  orientation_tolerance=np.pi / 90,
  max_velocity=None,
  max_acceleration=None,
  edge_substeps=3,
  max_edge_evaluations=2000000,
  max_transitions=2000000,
  velocity_weight=1.0,
  acceleration_weight=0.05,
  tracking_weight=1.0,
  posture_weight=1e-4,
  initial_qpos=None,
  seed=0,
  input_basis="robot",
  retrieval_count=16,
  retry_rounds=3,
  retry_min_candidates=None,
  retry_window=2,
  progress=None,
):
  """Return ``(paths, frame_atlas)`` with fixed absolute endpoint constraints.

  Relative EEF deltas include frame zero and integrate from default-pose FK.
  They never integrate from a candidate or a measured pose. For fixed-rate
  CLI output, map the basis then call resample_trajectory before this function;
  that integrates the complete input before interpolation. An explicit
  initial_qpos hard-anchors frame zero and must already satisfy its fixed goal.
  Input qpos/joint_pos is only an IK seed hint; EEF targets are required.

  No endpoint rest conditions are inferred. Acceleration is the centered
  interval-velocity difference. Budget exhaustion raises without returning a
  partial result or an optimality certificate. An empty sampled graph does
  not establish physical infeasibility.

  Supplemental rounds double attempts per frame/pass, retain all previous
  candidates, and focus on deficient layers or disconnected edge/triple
  neighborhoods. Each round adds at most candidates nodes per selected frame.
  Edge and DP transition budgets are cumulative across all rounds. Set
  retry_rounds=0 to disable recovery. A nonempty, connected but underfilled
  final graph may return a valid optimum after exhausting the retry rounds.
  """
  for value, label in (
    (candidates, "candidates"),
    (top_k, "top_k"),
    (attempts_per_frame, "attempts_per_frame"),
    (passes, "passes"),
    (ik_iterations, "ik_iterations"),
    (retrieval_count, "retrieval_count"),
    (edge_substeps, "edge_substeps"),
    (max_edge_evaluations, "max_edge_evaluations"),
    (max_transitions, "max_transitions"),
  ):
    _positive_integer(value, label)
  retry_rounds = _nonnegative_integer(retry_rounds, "retry_rounds")
  retry_window = _nonnegative_integer(retry_window, "retry_window")
  seed = _nonnegative_integer(seed, "seed")
  if retry_min_candidates is None:
    retry_min_candidates = candidates
  retry_min_candidates = _positive_integer(retry_min_candidates, "retry_min_candidates")
  if retry_min_candidates > candidates:
    raise ValueError("retry_min_candidates must be <= candidates")
  if not np.isfinite(position_tolerance) or position_tolerance <= 0:
    raise ValueError("position_tolerance must be finite and positive")
  if not np.isfinite(orientation_tolerance) or not 0 < orientation_tolerance <= np.pi:
    raise ValueError("orientation_tolerance must be finite and in (0, pi]")
  for value, limit, label in (
    (position_radius, position_tolerance, "position_radius"),
    (orientation_radius, orientation_tolerance, "orientation_radius"),
  ):
    if not np.isfinite(value) or not 0 <= value <= limit:
      raise ValueError(f"{label} must be finite, nonnegative and <= tolerance")
  weights = dict(
    velocity=velocity_weight,
    acceleration=acceleration_weight,
    tracking=tracking_weight,
    posture=posture_weight,
  )
  if any(not np.isfinite(value) or value < 0 for value in weights.values()):
    raise ValueError("All objective weights must be finite and nonnegative")
  if "eef_poses" not in trajectory:
    raise ValueError("build_goal requires named EEF targets")
  if library is not None and (
    library.robot.fingerprint != robot.fingerprint
    or library.metadata.get("model_fingerprint", robot.fingerprint) != robot.fingerprint
  ):
    raise ValueError("IK library model_fingerprint does not match the robot")
  trajectory = map_relative_basis(trajectory, input_basis=input_basis)
  hint, time_s, target, pmask, omask = _input(robot, trajectory)
  frames = len(time_s)
  vlimit = _limit(
    robot.config.get("velocity_limits") if max_velocity is None else max_velocity,
    robot.model.nv,
    "max_velocity",
  )
  alimit = _limit(
    robot.config.get("acceleration_limits")
    if max_acceleration is None
    else max_acceleration,
    robot.model.nv,
    "max_acceleration",
  )
  diagnostics = dict(
    candidate_counts=[],
    sampling=[],
    edge_evaluations=0,
    max_edge_evaluations=max_edge_evaluations,
    max_transitions=max_transitions,
    rejected_edges={},
  )
  initial = None
  if initial_qpos is not None:
    initial = np.asarray(initial_qpos, dtype=float)
    if initial.shape != (robot.model.nq,) or not np.isfinite(initial).all():
      raise ValueError(f"initial_qpos must be finite [{robot.model.nq}]")
    okay, reason = robot.valid(initial)
    if not okay or not _within(
      _errors(robot.fk(initial), target[0], pmask[0], omask[0]),
      position_tolerance,
      orientation_tolerance,
    ):
      raise TrajectorySearchError(
        f"initial_qpos must be valid and satisfy the fixed first EEF goal ({reason})",
        dict(diagnostics, stopped_at_frame=0),
      )
  rng = np.random.default_rng(seed)
  layers = [[] for _ in range(frames)]
  recovery = dict(
    max_rounds=retry_rounds,
    rounds_used=0,
    exhausted=False,
    minimum_candidates=retry_min_candidates,
    window=retry_window,
    budget_multiplier=2,
    rounds=[],
  )
  diagnostics.update(
    recovery=recovery,
    edge_cache_hits=0,
    transition_evaluations=0,
    acceleration_rejections=0,
  )
  edge_cache, node_cache = {}, {}
  rejected = Counter()
  duration_weights = _time_weights(time_s)

  def sample_frames(selected, round_index):
    budget = attempts_per_frame * 2**round_index
    before = [len(layer) for layer in layers]
    for sweep in range(passes):
      forward = sweep % 2 == 0
      for frame in selected if forward else reversed(selected):
        if frame == 0 and initial is not None:
          layers[0] = [initial.copy()]
          continue
        if round_index:
          # Divide the per-round growth allowance between the remaining
          # sweeps. Old candidates are never removed to make room for new IK.
          remaining = before[frame] + candidates - len(layers[frame])
          count = (remaining + passes - sweep - 1) // (passes - sweep)
          if count <= 0:
            continue
          neighbors = _recovery_seeds(robot, layers, frame, time_s, forward, candidates)
          local_rng = np.random.default_rng(
            np.random.SeedSequence([seed, round_index, sweep, frame])
          )
        else:
          count = candidates
          neighbor = frame - 1 if forward else frame + 1
          neighbors = layers[neighbor] if 0 <= neighbor < frames else []
          local_rng = rng
        layers[frame], statistics = _sample_frame(
          robot,
          target[frame],
          pmask[frame],
          omask[frame],
          layers[frame],
          neighbors,
          None if hint is None else hint[frame],
          library,
          local_rng,
          count=count,
          attempts=budget,
          retrieval_count=retrieval_count,
          ik_iterations=ik_iterations,
          ptol=position_tolerance,
          otol=orientation_tolerance,
          pradius=position_radius,
          oradius=orientation_radius,
          preserve_old=bool(round_index),
          seed_offset=round_index * budget + sweep * candidates,
        )
        diagnostics["sampling"].append(
          dict(round_index=round_index, pass_index=sweep, frame=frame, **statistics)
        )
        if progress is not None:
          progress(1)
    diagnostics["candidate_counts"] = [len(layer) for layer in layers]

  def graph_error(message, kind, failed_frames):
    return TrajectorySearchError(
      message,
      dict(
        diagnostics,
        failure_kind=kind,
        failure_frames=failed_frames,
        stopped_at_frame=failed_frames[0],
      ),
    )

  def search_graph():
    counts = [len(layer) for layer in layers]
    empty = [t for t, count in enumerate(counts) if not count]
    if empty:
      raise graph_error(
        f"build_goal: no sampled IK candidate at fixed goal frame {empty[0]}; "
        "this does not prove physical infeasibility",
        "missing_candidates",
        empty,
      )
    # Indices are stable because recovery only appends nodes. Reuse all old
    # valid/invalid edge checks; only new pairs consume the episode edge budget.
    edge_costs, velocities, empty_edges = [], [], []
    for frame in range(1, frames):
      dt = float(time_s[frame] - time_s[frame - 1])
      costs = np.full((counts[frame - 1], counts[frame]), np.inf)
      velocity = np.zeros(costs.shape + (robot.model.nv,))
      for i, first in enumerate(layers[frame - 1]):
        for j, second in enumerate(layers[frame]):
          key = (frame, i, j)
          if key in edge_cache:
            diagnostics["edge_cache_hits"] += 1
          else:
            if diagnostics["edge_evaluations"] >= max_edge_evaluations:
              raise SearchBudgetExceeded(
                "build_goal: cumulative edge budget exhausted; no optimum certified",
                dict(diagnostics, stopped_at_frame=frame),
              )
            diagnostics["edge_evaluations"] += 1
            okay, reason, cost = _edge(
              robot,
              first,
              second,
              dt,
              vlimit,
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
            edge_cache[key] = (
              okay,
              velocity_weight * cost if okay else np.inf,
              robot.difference(first, second) / dt if okay else None,
            )
            if not okay:
              rejected[str(reason)] += 1
              diagnostics["rejected_edges"] = dict(rejected)
          okay, cost, tangent = edge_cache[key]
          if okay:
            costs[i, j] = cost
            velocity[i, j] = tangent
      edge_costs.append(costs)
      velocities.append(velocity)
      if not np.isfinite(costs).any():
        empty_edges.append(frame)
    if empty_edges:
      raise graph_error(
        f"build_goal: no valid sampled edge reaches frame {empty_edges[0]}; "
        "this does not prove physical infeasibility",
        "edge_disconnect",
        empty_edges,
      )
    node_costs = []
    for frame, layer in enumerate(layers):
      costs = []
      for index, q in enumerate(layer):
        key = (frame, index)
        if key not in node_cache:
          pe, oe = _errors(robot.fk(q), target[frame], pmask[frame], omask[frame])
          tracking = float(
            np.nansum((pe / position_tolerance) ** 2)
            + np.nansum((oe / orientation_tolerance) ** 2)
          )
          posture = robot.difference(robot.neutral, q)
          node_cache[key] = duration_weights[frame] * (
            tracking_weight * tracking + posture_weight * float(posture @ posture)
          )
        costs.append(node_cache[key])
      node_costs.append(np.asarray(costs))

    def triple_cost(t, h, i, j):
      dt0 = float(time_s[t - 1] - time_s[t - 2])
      dt1 = float(time_s[t] - time_s[t - 1])
      acceleration = (
        2 * (velocities[t - 1][i, j] - velocities[t - 2][h, i]) / (dt0 + dt1)
      )
      if np.any(np.abs(acceleration) > alimit + 1e-10):
        diagnostics["acceleration_rejections"] += 1
        return np.inf
      return acceleration_weight * float(acceleration @ acceleration) * (dt0 + dt1) / 2

    remaining = max_transitions - diagnostics["transition_evaluations"]
    # A one-frame graph has no transitions and can be solved with zero remaining.
    if remaining <= 0 and frames > 1:
      raise SearchBudgetExceeded(
        "build_goal: cumulative DP transition budget exhausted; no optimum certified",
        dict(diagnostics),
      )
    try:
      solved = solve_layered_graph(
        counts,
        edge_costs,
        node_costs,
        triple_cost,
        top_k=top_k,
        max_transitions=max(1, remaining),
      )
    except TrajectorySearchError as error:
      diagnostics["transition_evaluations"] += int(
        error.diagnostics.get("transitions", 0)
      )
      diagnostics["search"] = error.diagnostics
      if isinstance(error, SearchBudgetExceeded):
        raise SearchBudgetExceeded(str(error), dict(diagnostics)) from error
      failed = int(error.diagnostics["failure_frame"])
      raise graph_error(str(error), "state_disconnect", [failed]) from error
    diagnostics["transition_evaluations"] += int(solved["transitions"])
    diagnostics["search"] = {
      key: value for key, value in solved.items() if key not in {"paths", "costs"}
    }
    return solved, edge_costs, node_costs

  selected = list(range(frames))
  reason = "initial"
  for round_index in range(retry_rounds + 1):
    record = dict(
      round_index=round_index,
      attempts_per_frame=attempts_per_frame * 2**round_index,
      frames=[t for t in selected if not (t == 0 and initial is not None)],
      reason=reason,
      candidate_counts_before=[len(layer) for layer in layers],
    )
    recovery["rounds"].append(record)
    recovery["rounds_used"] = round_index
    sample_frames(selected, round_index)
    counts = [len(layer) for layer in layers]
    record["candidate_counts_after"] = counts.copy()
    deficient = [
      t
      for t, count in enumerate(counts)
      if count < retry_min_candidates and not (t == 0 and initial is not None)
    ]
    recovery["underfilled_frames"] = deficient
    recovery["minimum_candidate_target_met"] = not deficient
    failure = None
    try:
      solved, edge_costs, node_costs = search_graph()
    except SearchBudgetExceeded:
      record["status"] = "budget_exhausted"
      raise
    except TrajectorySearchError as error:
      failure = error
      record.update(
        status="no_path",
        failure_kind=error.diagnostics["failure_kind"],
        failure_frames=error.diagnostics["failure_frames"],
        error=str(error),
      )
    else:
      record.update(status="path_found", best_cost=float(solved["costs"][0]))
    if failure is None and not deficient:
      break
    if round_index == retry_rounds:
      recovery["exhausted"] = bool(deficient or failure is not None)
      if failure is not None:
        raise TrajectorySearchError(
          str(failure), dict(failure.diagnostics, recovery=recovery)
        ) from failure
      break
    focus = set(deficient)
    if failure is not None:
      kind = failure.diagnostics["failure_kind"]
      for frame in failure.diagnostics["failure_frames"]:
        # An edge needs its two nodes; an acceleration state needs three.
        if kind != "missing_candidates":
          start = frame - (2 if kind == "state_disconnect" else 1) - retry_window
          focus.update(range(max(0, start), min(frames, frame + retry_window + 1)))
      reason = kind if not deficient else "deficient_candidates_and_" + kind
    else:
      reason = "deficient_candidates"
    if initial is not None:
      focus.discard(0)
    selected = sorted(focus)
    if not selected:
      # An immutable anchor cannot be resampled to hide an infeasible boundary.
      if failure is not None:
        raise failure
      break
  fixed = dict(
    trajectory,
    time_s=time_s,
    eef_poses=target,
    eef_names=np.asarray(robot.eef_names, dtype=str),
    position_constraint_mask=pmask,
    orientation_constraint_mask=omask,
    pose_mode=np.asarray("absolute"),
    coordinate_frame=np.asarray("world"),
  )
  verified = []
  for indices in solved["paths"]:
    path = np.asarray([layers[t][i] for t, i in enumerate(indices)])
    try:
      checked = complete_trajectory(
        robot,
        dict(fixed, qpos=path),
        position_tolerance=position_tolerance,
        orientation_tolerance=orientation_tolerance,
        max_velocity=vlimit,
        max_acceleration=alimit,
        edge_substeps=edge_substeps,
        initial_qpos=initial,
      )
    except ValueError as error:
      # Never skip a failed optimum and call a higher-cost survivor optimal.
      raise TrajectorySearchError(
        f"build_goal: selected optimum failed independent validation: {error}",
        diagnostics,
      ) from error
    verified.append(checked)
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
    key: np.stack([row[key] for row in verified])
    if key in path_fields
    else value.copy()
    for key, value in verified[0].items()
    if key != "metadata_json"
  }
  interval_qvel = np.asarray(
    [
      [
        robot.difference(a, b) / dt
        for a, b, dt in zip(
          row["qpos"][:-1], row["qpos"][1:], np.diff(time_s), strict=True
        )
      ]
      for row in verified
    ]
  ).reshape(len(verified), max(0, frames - 1), robot.model.nv)
  uniform, dt = _clock_metadata(trajectory, time_s)
  result.update(
    path_cost=np.asarray(solved["costs"]),
    interval_qvel=interval_qvel,
    selected_candidate_indices=np.asarray(solved["paths"], dtype=np.int64),
    dt_s=np.diff(time_s),
    dt=np.asarray(dt),
    fps=np.asarray(1 / dt if uniform else np.nan),
    model_fingerprint=np.asarray(robot.fingerprint),
  )
  info = metadata(verified[0])
  info.update(
    format="omniik-build-goal-v1",
    mode="fixed_goal_exact_second_order_graph",
    frames=frames,
    returned_paths=len(verified),
    requested_top_k=top_k,
    returned_fewer_than_requested=len(verified) < top_k,
    candidates_per_frame=candidates,
    passes=passes,
    attempts_per_frame=attempts_per_frame,
    retry_rounds=retry_rounds,
    retry_min_candidates=retry_min_candidates,
    retry_window=retry_window,
    recovery_rounds_used=recovery["rounds_used"],
    candidate_counts=counts,
    candidate_growth_per_retry_round=candidates,
    ik_max_iterations=ik_iterations,
    retrieval_count=retrieval_count,
    seed=int(seed),
    candidate_generation="fixed-goal forward/backward warm starts, neutral, random joint and optional library seeds; tolerance-ball IK proposals",
    candidate_retention="initial warm-start core then joint-space diversity; recovery appends candidates without removing or reordering any old node; each graph is frozen before exact search",
    position_sampling_radius_m=float(position_radius),
    orientation_sampling_radius_rad=float(orientation_radius),
    constraint_mode="fixed_absolute_eef_goal",
    absolute_drift_bounded=True,
    first_eef_pose_ignored=False,
    relative_goal_anchor="robot.fk(robot.neutral); includes first input delta",
    initial_qpos_hard_anchor=initial is not None,
    input_joint_path_semantics="seed hints only; explicit initial_qpos is a hard anchor",
    target_eef_poses_semantics="fixed absolute world goals, never recomposed from candidate FK",
    search="exact K-best second-order DP with pair-state backpointers; no beam pruning",
    finite_graph_global_optimum_certified=True,
    graph_global_optimum_scope="retained finite candidates, every checked adjacent edge, centered-acceleration-valid triples, fixed clock and stated additive objective",
    global_optimum_certified=False,
    continuous_global_optimum_certified=False,
    finite_candidates_only=True,
    exhaustive_ik_solutions=False,
    objective="trapezoidal integral normalized squared absolute EEF error and squared neutral-posture displacement + integral squared interval velocity + integral squared centered acceleration",
    single_frame_node_weight=1.0,
    objective_weights={name: float(value) for name, value in weights.items()},
    acceleration_handling="hard centered finite-difference limits checked during exact second-order search",
    acceleration_checked_during_search=True,
    endpoint_rest_conditions_assumed=False,
    acceleration_time_convention="centered interior finite differences; endpoints copy nearest interior; T<3 zero",
    interval_velocity_convention="difference(q[t],q[t+1])/dt; no terminal next frame",
    absolute_eef_interiors_certified=False,
    eef_interior_validation="finite samples against linear xyz and shortest-arc SLERP of shared constraints",
    uniform_sampling=uniform,
    fps=1 / dt if uniform else None,
    final_validator="omnik.ik_gen.trajectory.complete_trajectory prescribed-path branch",
    diagnostics=diagnostics,
  )
  for key in ("resampling_metadata_json", "input_basis_transform_json"):
    if key in trajectory:
      result[key] = np.asarray(trajectory[key]).copy()
      info[key.removesuffix("_json")] = metadata({"metadata_json": trajectory[key]})
  result["metadata_json"] = json_array(info)
  offsets = np.r_[0, np.cumsum(counts)]
  flat_qpos = np.asarray([q for layer in layers for q in layer])
  edge_parent, edge_child, edge_cost = [], [], []
  for t, matrix in enumerate(edge_costs):
    for i, j in zip(*np.where(np.isfinite(matrix)), strict=True):
      edge_parent.append(int(offsets[t] + i))
      edge_child.append(int(offsets[t + 1] + j))
      edge_cost.append(float(matrix[i, j]))
  atlas_info = dict(
    info,
    format=FORMAT,
    trajectory_format=info["format"],
    eef_names=list(robot.eef_names),
    source="trajectory_conditioned_build_goal",
    edge_semantics="all adjacent node pairs checked for velocity, collision and sampled absolute EEF interiors; acceleration validity depends on the preceding edge",
  )
  atlas = dict(
    qpos=flat_qpos,
    eef_poses=np.asarray([robot.fk(q) for q in flat_qpos]),
    frame_index=np.repeat(np.arange(frames), counts),
    frame_offsets=offsets,
    candidate_counts=np.asarray(counts),
    time_s=time_s,
    edge_parent=np.asarray(edge_parent, dtype=np.int64),
    edge_child=np.asarray(edge_child, dtype=np.int64),
    edge_cost=np.asarray(edge_cost),
    node_cost=np.concatenate(node_costs),
    target_eef_poses=target,
    eef_names=np.asarray(robot.eef_names, dtype=str),
    position_constraint_mask=pmask,
    orientation_constraint_mask=omask,
    velocity_limits=vlimit,
    acceleration_limits=alimit,
    model_fingerprint=np.asarray(robot.fingerprint),
    metadata_json=json_array(atlas_info),
  )
  return result, atlas
