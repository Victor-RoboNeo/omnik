"""Persistent, fixed-capacity GPU slots with independent episode clocks.

Only independent trajectories are batched. A slot cannot advance past a frame
until native validation succeeds; failed trials never become temporal history.
Multi-GPU launchers can feed each process an iterator over a shared job queue.
"""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .validation import (
  CPUValidationPool,
  FrameValidationRequest,
  ValidationResult,
  ValidationToken,
)


def _get(config, name, default=None):
  return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def frame_bounds(robot, previous, previous2, history_count, dt,
                 velocity_active, acceleration_active, *, previous_dt=None):
  """Intersect native scalar ranges with whole-frame rate constraints.

  ``previous`` is only a seed when history_count == 0. The unequal-dt formula
  matches ik_gen.trajectory._rates; fixed-rate input reduces to 2*qprev-qprev2.
  """
  lower, upper = np.asarray(robot.ranges, dtype=float).T.copy()
  active = np.asarray(robot.active_qpos, dtype=int)
  if history_count:
    if not np.isfinite(dt) or dt <= 0:
      raise ValueError("Frame dt must be positive and finite")
    old = np.asarray(previous, dtype=float)[active]
    limit = np.asarray(velocity_active, dtype=float) * dt
    lower, upper = np.maximum(lower, old - limit), np.minimum(upper, old + limit)
  if history_count >= 2:
    old_dt = dt if previous_dt is None else previous_dt
    if not np.isfinite(old_dt) or old_dt <= 0:
      raise ValueError("Previous frame dt must be positive and finite")
    older = np.asarray(previous2, dtype=float)[active]
    predicted = old + (old - older) * (dt / old_dt)
    half_width = np.asarray(acceleration_active, dtype=float) * dt * (dt + old_dt) / 2
    lower, upper = np.maximum(lower, predicted - half_width), np.minimum(upper, predicted + half_width)
  return lower, upper


@dataclass
class Slot:
  slot_id: int
  generation: int = 0
  episode_id: str = ""
  job: Any = None
  trajectory: dict | None = None
  phase: str = "EMPTY"
  frame_index: int = 0
  attempt_id: int = 0
  frame_retries: int = 0
  rollback_count: int = 0
  retry: bool = False
  seed_kind: str = "previous"
  qpos: list = field(default_factory=list)
  frames: list = field(default_factory=list)
  recoveries: list = field(default_factory=list)
  last_proposal: dict = field(default_factory=dict)
  started_s: float = 0.0

  def token(self, kind="frame"):
    return ValidationToken(self.slot_id, self.generation, self.episode_id,
                           self.frame_index, self.attempt_id, kind)

  def matches(self, token):
    return (self.generation == token.generation and self.episode_id == token.episode_id
            and self.frame_index == token.frame_index and self.attempt_id == token.attempt_id)


def _job_path(job):
  if isinstance(job, dict):
    for key in ("input", "path", "source", "source_path"):
      if key in job:
        return job[key]
  return job


def _episode_id(job, index):
  if isinstance(job, dict):
    for key in ("episode_id", "id"):
      if key in job:
        return str(job[key])
  return f"{index}:{_job_path(job)}"


def _masks(trajectory):
  poses = np.asarray(trajectory["eef_poses"], dtype=float)
  position = trajectory.get("position_constraint_mask", trajectory.get("position_mask"))
  orientation = trajectory.get("orientation_constraint_mask", trajectory.get("orientation_mask"))
  if position is None:
    position = np.isfinite(poses[..., :3]).all(-1)
  if orientation is None:
    orientation = np.isfinite(poses[..., 3:]).all(-1)
  return np.asarray(position, dtype=bool), np.asarray(orientation, dtype=bool)


def _validate_prepared(robot, trajectory):
  poses = np.asarray(trajectory["eef_poses"], dtype=float)
  times = np.asarray(trajectory["time_s"], dtype=float)
  if poses.ndim != 3 or poses.shape[1:] != (len(robot.eef_names), 7) or not len(poses):
    raise ValueError("Prepared targets must have shape [T, E, 7] and T >= 1")
  if times.shape != (len(poses),) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
    raise ValueError("Prepared targets need a finite increasing time_s")
  if len(times) > 2 and not np.allclose(np.diff(times), np.diff(times)[0], rtol=1e-6, atol=1e-10):
    raise ValueError("GPU temporal solver requires fixed-rate prepared targets")
  position, orientation = _masks(trajectory)
  if position.shape != poses.shape[:2] or orientation.shape != poses.shape[:2]:
    raise ValueError("Prepared constraint masks must have shape [T, E]")
  # Current solver follows complete dual poses, never invents missing constraints.
  if not position.all() or not orientation.all() or not np.isfinite(poses).all():
    raise ValueError("build_gd requires two complete finite EEF poses at every frame")
  quaternion_norm = np.linalg.norm(poses[..., 3:], axis=-1)
  if not np.allclose(quaternion_norm, 1, atol=1e-5):
    raise ValueError("Prepared target quaternions must be normalized wxyz")
  return dict(trajectory, eef_poses=poses, time_s=times,
              position_constraint_mask=position, orientation_constraint_mask=orientation)


def run_slot_scheduler(robot, config, device, job_source, on_result, *,
                       backend_factory=None, prepare=None, serialize=None,
                       validator_factory=None, limits=None, initial_qpos=None,
                       stop_event=None):
  """Run jobs on one GPU; report completed episodes through ``on_result``.

  job_source yields paths or dictionaries containing ``input`` (and optionally
  ``output``). It may be a generator backed by multiprocessing.Queue. Each
  callback receives job, success, result, failure and diagnostics. No partial
  training path is ever reported as a success. Factories support CPU-only tests.
  """
  from .config import resolve_initial_qpos, resolve_limits

  if backend_factory is None:
    from .backend import GDBackend
    backend_factory = GDBackend
  if prepare is None:
    def prepare(robot, path, config):
      from .targets import prepare_episode
      return prepare_episode(robot, path, config)
  if serialize is None:
    from .io import serialize_episode
    serialize = serialize_episode
  capacity = int(_get(config, "slots", 160))
  if capacity < 1:
    raise ValueError("slots must be positive")
  limits = resolve_limits(robot, config) if limits is None else limits
  if initial_qpos is None:
    initial_qpos = resolve_initial_qpos(robot, config)
  startup = str(_get(config, "startup", "solve_first_target"))
  if initial_qpos is None and startup in ("require_default", "require_default_at_first_target"):
    initial_qpos = np.asarray(robot.neutral, dtype=float).copy()
  if initial_qpos is not None:
    initial_qpos = np.asarray(initial_qpos, dtype=float).copy()
    if initial_qpos.shape != (robot.model.nq,) or not np.isfinite(initial_qpos).all():
      raise ValueError("initial_qpos must be a finite full-qpos vector")
  source = iter(job_source)
  source_exhausted = False
  slots = [Slot(i) for i in range(capacity)]
  pending = {}
  started = time.perf_counter()
  stats = dict(episodes=0, succeeded=0, failed=0, committed_frames=0,
               output_frames=0, retries=0, rollbacks=0, validation_s=0.0,
               device=str(device), capacity=capacity)
  backend = backend_factory(robot, config, device=device, capacity=capacity)
  pool_factory = validator_factory or CPUValidationPool
  validators = pool_factory(robot, config, velocity_limits=limits.velocity_full,
                            acceleration_limits=limits.acceleration_full, serializer=serialize)

  def diagnostics(slot):
    return dict(episode_id=slot.episode_id, device=str(device),
                committed_frames=len(slot.qpos), frame_diagnostics=list(slot.frames),
                recoveries=list(slot.recoveries), rollback_count=slot.rollback_count,
                elapsed_s=time.perf_counter() - slot.started_s)

  def finish(slot, success, *, result=None, reason=None):
    detail = diagnostics(slot)
    failure = None if success else dict(reason=str(reason), frame_index=slot.frame_index,
                                       episode_id=slot.episode_id,
                                       committed_frames=len(slot.qpos))
    on_result(dict(job=slot.job, success=bool(success), result=result,
                   failure=failure, diagnostics=detail))
    stats["succeeded" if success else "failed"] += 1
    if success:
      stats["output_frames"] += len(slot.qpos)
    backend.release([slot.slot_id])
    slot.phase, slot.job, slot.trajectory = "EMPTY", None, None
    slot.qpos, slot.frames, slot.recoveries = [], [], []

  def recover(slot, reason, *, final=False):
    slot.recoveries.append(dict(frame_index=slot.frame_index, reason=str(reason),
                                attempt_id=slot.attempt_id, kind="failure"))
    fixed_first = initial_qpos is not None and slot.frame_index == 0
    if not final and not fixed_first and slot.frame_retries < int(_get(config, "retries", 1)):
      slot.frame_retries += 1
      slot.retry = True
      slot.seed_kind = "predicted" if slot.frame_retries % 2 else "jitter"
      slot.phase = "START"
      stats["retries"] += 1
      return
    window = int(_get(config, "rollback_window", 0))
    max_rollbacks = int(_get(config, "max_rollbacks", 0))
    if window > 0 and slot.frame_index > 0 and slot.rollback_count < max_rollbacks:
      start = max(0, slot.frame_index - window)
      if initial_qpos is not None:
        start = max(1, start)
      if start < slot.frame_index:
        old_frame = slot.frame_index
        slot.qpos, slot.frames = slot.qpos[:start], slot.frames[:start]
        slot.frame_index = start
        slot.generation += 1  # Invalidate all certificates from the discarded suffix.
        slot.rollback_count += 1
        slot.frame_retries = 0
        slot.seed_kind, slot.retry, slot.phase = "jitter", True, "START"
        slot.recoveries.append(dict(kind="rollback", from_frame=old_frame,
                                    to_frame=start, generation=slot.generation))
        stats["rollbacks"] += 1
        backend.release([slot.slot_id])
        return
    finish(slot, False, reason=reason)

  def history(slot):
    count = min(len(slot.qpos), 2)
    previous = np.asarray(slot.qpos[-1] if count else robot.neutral, dtype=float)
    previous2 = np.asarray(slot.qpos[-2] if count >= 2 else previous, dtype=float)
    clock = slot.trajectory["time_s"]
    dt = float(clock[slot.frame_index] - clock[slot.frame_index - 1]) if count else 1 / float(_get(config, "fps", 30))
    old_dt = float(clock[slot.frame_index - 1] - clock[slot.frame_index - 2]) if count >= 2 else dt
    return previous, previous2, count, dt, old_dt

  def submit_frame(slot, proposal):
    previous, previous2, count, dt, old_dt = history(slot)
    frame = slot.frame_index
    trajectory = slot.trajectory
    pmask, omask = _masks(trajectory)
    qpos = np.asarray(proposal["qpos"], dtype=float).copy()
    slot.last_proposal = dict(proposal, qpos=qpos.copy())
    request = FrameValidationRequest(
      slot.token(), qpos, trajectory["eef_poses"][frame].copy(),
      pmask[frame].copy(), omask[frame].copy(),
      previous.copy() if count else None, previous2.copy() if count >= 2 else None,
      trajectory["eef_poses"][frame - 1].copy() if count else None,
      pmask[frame - 1].copy() if count else None,
      omask[frame - 1].copy() if count else None,
      dt if count else None, old_dt if count >= 2 else None,
      initial_qpos.copy() if frame == 0 and initial_qpos is not None else None,
    )
    slot.phase = "WAIT_FRAME"
    pending[validators.submit_frame(request)] = request.token

  def launch_pending():
    groups = {}
    for slot in slots:
      if slot.phase != "START":
        continue
      slot.attempt_id += 1
      if slot.frame_index == 0 and initial_qpos is not None:
        submit_frame(slot, dict(qpos=initial_qpos.copy(), iterations=0, reason="fixed_initial_qpos"))
        continue
      previous, previous2, count, dt, old_dt = history(slot)
      lower, upper = frame_bounds(robot, previous, previous2, count, dt,
                                  limits.velocity_active, limits.acceleration_active,
                                  previous_dt=old_dt)
      if np.any(lower > upper):
        # An empty physical intersection cannot be repaired by LM damping.
        slot.frame_retries = int(_get(config, "retries", 1))
        recover(slot, "empty_reference_bounds")
        continue
      key = (slot.retry, slot.seed_kind)
      groups.setdefault(key, []).append((slot, previous, previous2, count, dt, lower, upper))
    for (retry, seed_kind), entries in groups.items():
      backend.begin_frame(
        [row[0].slot_id for row in entries],
        np.asarray([row[0].trajectory["eef_poses"][row[0].frame_index] for row in entries]),
        np.asarray([row[1] for row in entries]), np.asarray([row[2] for row in entries]),
        np.asarray([row[3] for row in entries], dtype=int),
        np.asarray([row[4] for row in entries]),
        np.asarray([row[5] for row in entries]), np.asarray([row[6] for row in entries]),
        retry=retry, seed_kind=seed_kind,
      )
      for row in entries:
        row[0].phase = "GPU"

  try:
    while not source_exhausted or pending or any(slot.phase != "EMPTY" for slot in slots):
      if stop_event is not None and stop_event.is_set():
        for slot in slots:
          if slot.phase != "EMPTY":
            finish(slot, False, reason="cancelled")
        break
      for future in list(pending):
        if not future.done():
          continue
        token = pending.pop(future)
        slot = slots[token.slot_id]
        if not slot.matches(token):
          continue
        try:
          report = future.result()
        except Exception as error:
          report = ValidationResult(token, False, f"validator:{type(error).__name__}:{error}")
        stats["validation_s"] += float(report.elapsed_s)
        if token.kind == "episode":
          if report.valid:
            finish(slot, True, result=report.result)
          else:
            recover(slot, report.reason, final=True)
          continue
        if not report.valid:
          recover(slot, report.reason)
          continue
        # This is the only history commit. Copy storage before starting a frame.
        slot.qpos.append(np.asarray(slot.last_proposal["qpos"], dtype=float).copy())
        slot.frames.append(dict(frame_index=slot.frame_index, attempt_id=slot.attempt_id,
                                iterations=int(slot.last_proposal.get("iterations", 0)),
                                errors=report.errors, native_valid=True))
        slot.frame_index += 1
        stats["committed_frames"] += 1
        slot.frame_retries, slot.retry, slot.seed_kind = 0, False, "previous"
        if slot.frame_index == len(slot.trajectory["time_s"]):
          slot.phase = "FINAL_AUDIT"
          token = slot.token("episode")
          pending[validators.submit_episode(token, slot.trajectory,
                                             np.asarray(slot.qpos), diagnostics(slot))] = token
        else:
          slot.phase = "START"

      for slot in slots:
        while slot.phase == "EMPTY" and not source_exhausted:
          try:
            job = next(source)
          except StopIteration:
            source_exhausted = True
            break
          if job is None:
            source_exhausted = True
            break
          stats["episodes"] += 1
          slot.generation += 1
          slot.episode_id = _episode_id(job, stats["episodes"])
          slot.job, slot.started_s = job, time.perf_counter()
          slot.frame_index = slot.attempt_id = slot.frame_retries = slot.rollback_count = 0
          slot.retry, slot.seed_kind = False, "previous"
          slot.qpos, slot.frames, slot.recoveries, slot.last_proposal = [], [], [], {}
          try:
            supplied = job.get("trajectory") if isinstance(job, dict) else None
            trajectory = supplied if supplied is not None else prepare(robot, _job_path(job), config)
            slot.trajectory = _validate_prepared(robot, trajectory)
          except Exception as error:
            finish(slot, False, reason=f"prepare:{type(error).__name__}:{error}")
            continue
          slot.phase = "START"
      launch_pending()
      if any(slot.phase == "GPU" for slot in slots):
        events = backend.iterate_chunk()
        # Backend terminal failures must leave GPU state and enter recovery.
        for slot_id in events.get("failed", []):
          slot = slots[int(slot_id)]
          if slot.phase != "GPU":
            continue
          proposal = backend.proposal(slot.slot_id)
          slot.last_proposal = dict(proposal)
          backend.release([slot.slot_id])
          recover(slot, proposal.get("reason", "target_not_reached"))
        for slot_id in events.get("ready", []):
          slot = slots[int(slot_id)]
          if slot.phase != "GPU":
            continue
          proposal = backend.proposal(slot.slot_id)
          backend.release([slot.slot_id])
          submit_frame(slot, proposal)
      elif pending:
        # No barrier against one particular episode. Any completed task wakes us.
        wait(tuple(pending), timeout=.05, return_when=FIRST_COMPLETED)
    stats["elapsed_s"] = time.perf_counter() - started
    if hasattr(backend, "describe"):
      stats["backend"] = backend.describe()
    return stats
  finally:
    validators.close()
    if hasattr(backend, "close"):
      backend.close()
