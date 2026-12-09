"""Native proposal checks with analytic fake FK and private worker data."""

import threading
from types import SimpleNamespace

import numpy as np

from omnik.omni_ik.data.gd.config import GDConfig
from omnik.omni_ik.data.gd.validation import (
  CPUValidationPool,
  FrameValidationRequest,
  ValidationToken,
  validate_frame,
)


class Robot:
  model = SimpleNamespace(nq=1, nv=1)
  collision_check = False
  eef_names = ["left", "right"]

  def __init__(self):
    self.owner = threading.get_ident()
    self.calls = 0

  def difference(self, first, second):
    return np.asarray(second) - np.asarray(first)

  def interpolate(self, first, second, alpha):
    return np.asarray(first) + alpha * self.difference(first, second)

  def fk(self, q):
    assert threading.get_ident() == self.owner
    self.calls += 1
    return np.array([[q[0], .2, 0, 1, 0, 0, 0], [q[0], -.2, 0, 1, 0, 0, 0]])

  def valid(self, q):
    assert threading.get_ident() == self.owner
    return (True, "ok") if np.isfinite(q).all() and abs(q[0]) < 4 else (False, "joint_limit")


def pose(value):
  return np.array([[value, .2, 0, 1, 0, 0, 0], [value, -.2, 0, 1, 0, 0, 0]])


def request(q=.4, *, previous=.1, previous2=None):
  mask = np.ones(2, dtype=bool)
  return FrameValidationRequest(
    ValidationToken(0, 1, "episode", 2 if previous2 is not None else 1, 1),
    np.array([q]), pose(q), mask, mask,
    None if previous is None else np.array([previous]),
    None if previous2 is None else np.array([previous2]),
    None if previous is None else pose(previous),
    mask if previous is not None else None, mask if previous is not None else None,
    .1 if previous is not None else None, .1 if previous2 is not None else None,
  )


def test_native_validation_checks_full_frame_velocity():
  report = validate_frame(Robot(), request(), GDConfig(), np.array([1.]), np.array([np.inf]))
  assert not report.valid and report.reason == "velocity_limit"


def test_native_validation_checks_three_real_frames_for_acceleration():
  report = validate_frame(Robot(), request(previous2=0), GDConfig(),
                          np.array([np.inf]), np.array([5.]))
  assert not report.valid and report.reason == "acceleration_limit"
  np.testing.assert_allclose(report.errors["acceleration"], [20])


def test_first_frame_does_not_invent_velocity_or_acceleration():
  report = validate_frame(Robot(), request(q=3, previous=None), GDConfig(),
                          np.array([.001]), np.array([.001]))
  assert report.valid


def test_both_native_eef_errors_are_checked_independently():
  pending = request(q=.4, previous=None)
  pending.goal[1, 0] += .1
  report = validate_frame(Robot(), pending, GDConfig(position_tolerance=.01),
                          np.array([np.inf]), np.array([np.inf]))
  assert not report.valid and report.reason == "native_eef_tolerance"
  np.testing.assert_allclose(report.errors["position_error_m"], [0, .1])


def test_cpu_pool_reuses_private_robot_and_never_touches_callers_native_data():
  root_robot = Robot()
  made = []

  def factory():
    instance = Robot()
    made.append(instance)
    return instance

  with CPUValidationPool(root_robot, GDConfig(validation_workers=1),
                         velocity_limits=[np.inf], acceleration_limits=[np.inf],
                         robot_factory=factory) as pool:
    assert pool.submit_frame(request(previous=None)).result(timeout=5).valid
    assert pool.submit_frame(request(previous=None)).result(timeout=5).valid
  assert len(made) == 1 and made[0].owner != threading.get_ident()
  assert made[0].calls == 2 and root_robot.calls == 0


def test_cpu_pool_runs_serializer_once_and_returns_final_audit_failure():
  calls = []

  def serializer(robot, trajectory, qpos, config, diagnostics, **kwargs):
    calls.append(threading.get_ident())
    assert robot.owner == threading.get_ident()
    assert kwargs["acceleration_limits"][0] == np.inf
    raise ValueError("incoming edge invalid")

  with CPUValidationPool(Robot(), GDConfig(validation_workers=1),
                         velocity_limits=[np.inf], acceleration_limits=[np.inf],
                         serializer=serializer, robot_factory=Robot) as pool:
    token = ValidationToken(0, 1, "episode", 3, 1, "episode")
    report = pool.submit_episode(token, {}, np.zeros((3, 1)), {}).result(timeout=5)
  assert not report.valid and "incoming edge invalid" in report.reason
  assert len(calls) == 1 and calls[0] != threading.get_ident()
