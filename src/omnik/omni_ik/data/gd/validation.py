"""Independent native-MuJoCo validation for GPU IK proposals.

Each CPU executor thread owns its own RobotModel and MjData.  A proposal is
never committed by this module: the scheduler checks its immutable token first.
"""

from __future__ import annotations

import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class ValidationToken:
  slot_id: int
  generation: int
  episode_id: str
  frame_index: int
  attempt_id: int
  kind: str = "frame"


@dataclass(frozen=True)
class FrameValidationRequest:
  token: ValidationToken
  qpos: np.ndarray
  goal: np.ndarray
  position_mask: np.ndarray
  orientation_mask: np.ndarray
  previous: np.ndarray | None = None
  previous2: np.ndarray | None = None
  previous_goal: np.ndarray | None = None
  previous_position_mask: np.ndarray | None = None
  previous_orientation_mask: np.ndarray | None = None
  dt: float | None = None
  previous_dt: float | None = None
  initial_qpos: np.ndarray | None = None


@dataclass
class ValidationResult:
  token: ValidationToken
  valid: bool
  reason: str = "ok"
  errors: dict[str, Any] = field(default_factory=dict)
  result: dict[str, Any] | None = None
  elapsed_s: float = 0.0


def _get(config, name, default=None):
  return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def clone_robot(robot):
  """Rebuild the exact configured model without sharing mutable native data."""
  from ....ik_gen.kinematics import RobotModel

  raw = copy.deepcopy(robot.config)
  raw["model_path"] = str(robot.path)
  return RobotModel(raw, base_dir=robot.path.parent)


def validate_frame(robot, request, config, velocity_limits, acceleration_limits):
  """Check native FK, node validity, the incoming edge and real acceleration."""
  from ....ik_gen.trajectory import _edge, _errors, _within

  started = time.perf_counter()
  errors = {}

  def report(valid, reason="ok"):
    return ValidationResult(request.token, valid, reason, errors,
                            elapsed_s=time.perf_counter() - started)

  q = np.asarray(request.qpos, dtype=float)
  if q.shape != (robot.model.nq,) or not np.isfinite(q).all():
    return report(False, "nonfinite_or_wrong_qpos_shape")
  if request.initial_qpos is not None:
    difference = robot.difference(request.initial_qpos, q)
    if not np.isfinite(difference).all() or np.linalg.norm(difference, ord=np.inf) > 1e-8:
      return report(False, "initial_qpos_mismatch")
  valid, reason = robot.valid(q)
  if not valid:
    return report(False, str(reason))
  actual = np.asarray(robot.fk(q), dtype=float)
  if actual.shape != np.asarray(request.goal).shape or not np.isfinite(actual).all():
    return report(False, "nonfinite_native_fk")
  error = _errors(actual, request.goal, request.position_mask, request.orientation_mask)
  errors.update(position_error_m=error[0], orientation_error_rad=error[1])
  if not _within(error, _get(config, "position_tolerance", .005),
                 _get(config, "orientation_tolerance", np.pi / 180)):
    return report(False, "native_eef_tolerance")
  if request.previous is not None:
    if request.dt is None or not np.isfinite(request.dt) or request.dt <= 0:
      return report(False, "invalid_frame_dt")
    pmask = np.asarray(request.position_mask, dtype=bool)
    omask = np.asarray(request.orientation_mask, dtype=bool)
    pprevious = np.asarray(request.previous_position_mask, dtype=bool)
    oprevious = np.asarray(request.previous_orientation_mask, dtype=bool)
    if not _get(config, "edge_eef_corridor", True):
      pmask, omask = np.zeros_like(pmask), np.zeros_like(omask)
      pprevious, oprevious = np.zeros_like(pprevious), np.zeros_like(oprevious)
    valid, reason, _ = _edge(
      robot, request.previous, q, request.dt, velocity_limits,
      int(_get(config, "edge_substeps", 3)), request.previous_goal, request.goal,
      pprevious, pmask, oprevious, omask,
      float(_get(config, "position_tolerance", .005)),
      float(_get(config, "orientation_tolerance", np.pi / 180)),
    )
    if not valid:
      return report(False, str(reason))
  if request.previous2 is not None:
    old_dt = request.previous_dt
    if old_dt is None or not np.isfinite(old_dt) or old_dt <= 0:
      return report(False, "invalid_previous_frame_dt")
    current_velocity = robot.difference(request.previous, q) / request.dt
    old_velocity = robot.difference(request.previous2, request.previous) / old_dt
    acceleration = 2 * (current_velocity - old_velocity) / (request.dt + old_dt)
    errors["acceleration"] = acceleration
    if not np.isfinite(acceleration).all() or np.any(
        np.abs(acceleration) > np.asarray(acceleration_limits) + 1e-10):
      return report(False, "acceleration_limit")
  return report(True)


class CPUValidationPool:
  """Bounded callers submit one proposal per slot and track the returned futures.

  Native models are compiled once per worker thread, never per frame. Threads
  avoid forking an initialized CUDA runtime. The provided robot factory is also
  useful for CPU-only tests; its result must be private to the calling thread.
  """

  def __init__(self, robot, config, *, velocity_limits, acceleration_limits,
               serializer: Callable | None = None, robot_factory=None):
    self.config = config
    self.velocity_limits = np.asarray(velocity_limits, dtype=float).copy()
    self.acceleration_limits = np.asarray(acceleration_limits, dtype=float).copy()
    self.serializer = serializer
    self._robot_factory = robot_factory or (lambda: clone_robot(robot))
    self._local = threading.local()
    workers = int(_get(config, "validation_workers", 8))
    if workers < 1:
      raise ValueError("validation_workers must be positive")
    self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gd-native")

  def _robot(self):
    if not hasattr(self._local, "robot"):
      self._local.robot = self._robot_factory()
    return self._local.robot

  def submit_frame(self, request):
    return self.executor.submit(self._check_frame, request)

  def _check_frame(self, request):
    return validate_frame(self._robot(), request, self.config,
                          self.velocity_limits, self.acceleration_limits)

  def submit_episode(self, token, trajectory, qpos, diagnostics):
    return self.executor.submit(self._finish_episode, token, trajectory,
                                np.asarray(qpos, dtype=float).copy(), copy.deepcopy(diagnostics))

  def _finish_episode(self, token, trajectory, qpos, diagnostics):
    started = time.perf_counter()
    robot = self._robot()
    serializer = self.serializer
    if serializer is None:
      from .io import serialize_episode
      serializer = serialize_episode
    try:
      result = serializer(robot, trajectory, qpos, self.config, diagnostics,
                          velocity_limits=self.velocity_limits,
                          acceleration_limits=self.acceleration_limits)
      return ValidationResult(token, True, result=result,
                              elapsed_s=time.perf_counter() - started)
    except Exception as error:
      return ValidationResult(token, False,
                              reason=f"final_audit:{type(error).__name__}:{error}",
                              elapsed_s=time.perf_counter() - started)

  def close(self):
    self.executor.shutdown(wait=True, cancel_futures=True)

  def __enter__(self):
    return self

  def __exit__(self, *args):
    self.close()
