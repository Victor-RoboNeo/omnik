"""GPU seed batches and native MuJoCo acceptance for the independent builder."""

from __future__ import annotations

from collections import Counter
from time import perf_counter

import numpy as np

from omnik.ik_gen.trajectory import _errors, _unique, _within
from omnik.omni_ik.data.goal import _proposal, _retain


def sample_frame_gpu(robot, backend, goal, pmask, omask, old, neighbors, hint,
                     library, rng, *, count, attempts, retrieval_count,
                     ik_iterations, ptol, otol, pradius, oradius, references=(),
                     reference_dt=1.0, velocity=None, preserve_old=False,
                     seed_offset=0):
  choices = [q.copy() for q in old]
  warm = [q.copy() for q in neighbors] + [q.copy() for q in old]
  if hint is not None:
    warm.insert(0, np.asarray(hint).copy())
  warm.append(robot.neutral.copy())
  constrained = bool((pmask | omask).any())
  if library is not None and constrained:
    rows = library.query(goal, pmask, omask, k=retrieval_count)
    warm.extend(library.qpos[int(row)].copy() for row in rows)
  seeds, goals, previous, reference_mask = [], [], [], []
  warm_index = 0
  for attempt in range(attempts):
    if preserve_old and attempt % 4 != 3:
      seed = warm[(seed_offset + warm_index) % len(warm)]
      warm_index += 1
    elif not preserve_old and attempt < len(warm):
      seed = warm[attempt]
    else:
      seed = robot.sample(rng.random((1, robot.sample_dimension)))[0]
    seed = robot.project(seed)
    # Keep unrestricted discovery seeds as well as frame-bounded continuation
    # seeds. Only the latter have a reference window (and an optional temporal
    # penalty, disabled by default to match CPU refine); all selected DP
    # edges subsequently face the same hard velocity/acceleration validation.
    use_reference = bool(len(references)) and attempt % 4 != 3
    reference = min(references, key=lambda q: float(np.linalg.norm(robot.difference(q, seed)))) if use_reference else seed
    proposed = goal if attempt % 2 == 0 or (preserve_old and attempt % 8 == 7) else _proposal(goal, pmask, omask, rng, pradius, oradius)
    seeds.append(seed)
    goals.append(proposed)
    previous.append(reference)
    reference_mask.append(use_reference)
  statistics = dict(attempts=attempts, ik_calls=0, ik_converged=0, ik_iterations=0,
                    accepted=0, unique=0, retained=0, gpu_solve_s=0.0,
                    cpu_acceptance_s=0.0, referenced_seeds=sum(reference_mask))
  if constrained:
    start = perf_counter()
    batch = backend.refine(
      np.asarray(seeds), np.asarray(goals), pmask, omask,
      previous=np.asarray(previous), reference_mask=np.asarray(reference_mask),
      velocity=velocity, dt=reference_dt, max_iterations=ik_iterations,
      position_tolerance=min(0.001, ptol * 0.25),
      orientation_tolerance=min(np.deg2rad(0.2), otol * 0.25),
    )
    # The backend keeps every possibly inner-converged iterate and selects the
    # first native-valid one. Inner failure is still eligible for outer checking,
    # following process_goal's acceptance against the unperturbed fixed target.
    solutions = batch.qpos
    statistics.update(ik_calls=attempts, ik_converged=int(batch.converged.sum()),
                      ik_iterations=int(batch.iterations.sum()),
                      gpu_solve_s=perf_counter() - start)
  else:
    # No numerical IK is necessary, but the same full-frame reference bounds
    # apply to unconstrained warm starts.
    from omnik.omni_ik.data.mjlab_gpu_backend import reference_bounds
    low, high = reference_bounds(robot.ranges, np.asarray(previous)[:, robot.active_qpos],
                                 reference_mask, velocity[robot.active_dofs], reference_dt)
    solutions = np.asarray(seeds)
    solutions[:, robot.active_qpos] = np.clip(solutions[:, robot.active_qpos], low, high)
  failures = Counter()
  start = perf_counter()
  for q in solutions:
    if not np.isfinite(q).all() or not _within(_errors(robot.fk(q), goal, pmask, omask), ptol, otol):
      failures["fixed_absolute_eef_tolerance"] += 1
      continue
    okay, reason = robot.valid(q)
    if not okay:
      failures[str(reason)] += 1
      continue
    statistics["accepted"] += 1
    if _unique(robot, choices, q):
      choices.append(np.asarray(q).copy())
      statistics["unique"] += 1
    else:
      failures["duplicate"] += 1
  if preserve_old:
    new = _retain(robot, choices[len(old):], count) if count else []
    choices = choices[:len(old)] + new
    statistics["new_retained"] = len(new)
  else:
    choices = _retain(robot, choices, count)
  statistics.update(retained=len(choices), failures=dict(failures),
                    cpu_acceptance_s=perf_counter() - start)
  return choices, statistics
