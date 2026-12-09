"""Scheduler contracts without CUDA: independent clocks and validated history."""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np

from omnik.omni_ik.data.gd.config import GDConfig, Limits
from omnik.omni_ik.data.gd.scheduler import Slot, frame_bounds, run_slot_scheduler
from omnik.omni_ik.data.gd.validation import ValidationResult


class Robot:
  model = SimpleNamespace(nq=1, nv=1)
  neutral = np.array([0.0])
  active_qpos = np.array([0])
  active_dofs = np.array([0])
  active_names = ["waist"]
  eef_names = ["left", "right"]
  ranges = np.array([[-100.0, 100.0]])
  config = {}


def trajectory(values):
  poses = np.zeros((len(values), 2, 7))
  poses[..., 3] = 1
  poses[..., 0] = np.asarray(values)[:, None]
  return dict(eef_poses=poses, time_s=np.arange(len(values), dtype=float),
              eef_names=np.array(["left", "right"]), pose_mode="absolute",
              coordinate_frame="world", quaternion_order="wxyz")


def unlimited():
  return Limits(*(np.array([np.inf]) for _ in range(4)))


class Backend:
  def __init__(self, robot, config, *, device, capacity):
    self.calls, self.active, self.proposals, self.releases = [], {}, {}, []
    self.unblocked = False
    self.force_rollback = False

  def begin_frame(self, slots, goals, previous, previous2, count, dt, lower, upper,
                  *, retry=False, seed_kind="previous"):
    for row, slot in enumerate(slots):
      goal = float(goals[row, 0, 0])
      self.calls.append(dict(slot=slot, goal=goal, previous=previous[row].copy(),
                             previous2=previous2[row].copy(), count=int(count[row]),
                             seed=seed_kind, retry=retry))
      if seed_kind == "jitter":
        self.unblocked = True
      self.active[slot] = goal
      self.proposals[slot] = dict(qpos=np.array([goal]), iterations=2,
                                  reason="test_stall", converged=True)

  def iterate_chunk(self):
    ready, failed = [], []
    for slot, goal in list(self.active.items()):
      if self.force_rollback and goal >= 2 and not self.unblocked:
        failed.append(slot)
      else:
        ready.append(slot)
      del self.active[slot]
    return dict(ready=ready, failed=failed)

  def proposal(self, slot):
    return self.proposals[slot]

  def release(self, slots):
    self.releases.extend(slots)
    for slot in slots:
      self.active.pop(slot, None)

  def close(self):
    pass

  def describe(self):
    return dict(kind="fake", capacity=len(self.calls))


class Pool:
  def __init__(self, robot, config, **kwargs):
    self.requests, self.final = [], []
    self.reject = None
    self.delay_slot0 = False
    self.delayed = None
    self.fail_final = False

  def submit_frame(self, request):
    self.requests.append(request)
    future = Future()
    if self.delay_slot0 and request.token.slot_id == 0 and request.token.frame_index == 0:
      self.delayed = (future, request.token)
      return future
    valid = not (self.reject is not None and self.reject(request))
    future.set_result(ValidationResult(request.token, valid, "native_rejection"))
    return future

  def submit_episode(self, token, trajectory, qpos, diagnostics):
    self.final.append((token, qpos.copy()))
    if self.delayed is not None:
      future, old_token = self.delayed
      self.delayed = None
      future.set_result(ValidationResult(old_token, True))
    future = Future()
    future.set_result(ValidationResult(token, not self.fail_final, "final_rejection",
                                       result=dict(qpos=qpos.copy())))
    return future

  def close(self):
    pass


def run(jobs, *, config=None, setup_backend=None, setup_pool=None, initial=None):
  outputs, backend_holder, pool_holder = [], [], []
  config = config or GDConfig(slots=2, retries=1, rollback_window=0, max_rollbacks=0)

  def backend_factory(*args, **kwargs):
    backend = Backend(*args, **kwargs)
    if setup_backend:
      setup_backend(backend)
    backend_holder.append(backend)
    return backend

  def validator_factory(*args, **kwargs):
    pool = Pool(*args, **kwargs)
    if setup_pool:
      setup_pool(pool)
    pool_holder.append(pool)
    return pool

  stats = run_slot_scheduler(
    Robot(), config, "fake:0", jobs, outputs.append,
    backend_factory=backend_factory, validator_factory=validator_factory,
    limits=unlimited(), initial_qpos=initial, serialize=lambda *a, **k: {},
  )
  return outputs, stats, backend_holder[0], pool_holder[0]


def test_slots_advance_independently_and_final_audits_are_consumed():
  jobs = [dict(input="slow", trajectory=trajectory([0, 1, 2])),
          dict(input="fast", trajectory=trajectory([10, 11, 12]))]
  outputs, stats, backend, pool = run(jobs, setup_pool=lambda pool: setattr(pool, "delay_slot0", True))
  assert stats["succeeded"] == 2 and stats["output_frames"] == 6
  assert stats["backend"]["kind"] == "fake"
  assert [row["job"]["input"] for row in outputs] == ["fast", "slow"]
  # Fast frame 2 was solved before slow frame 1, while slow frame 0 awaited validation.
  sequence = [(row["slot"], row["goal"]) for row in backend.calls]
  assert sequence.index((1, 12)) < sequence.index((0, 1))
  assert len(pool.final) == 2


def test_validation_failure_does_not_advance_history():
  rejected = set()

  def reject(request):
    if request.token.frame_index == 1 and 1 not in rejected:
      rejected.add(1)
      return True
    return False

  outputs, stats, backend, _ = run(
    [dict(input="retry", trajectory=trajectory([0, 1, 2]))],
    setup_pool=lambda pool: setattr(pool, "reject", reject),
  )
  assert outputs[0]["success"] and stats["retries"] == 1
  attempts = [row for row in backend.calls if row["goal"] == 1]
  assert len(attempts) == 2
  for row in attempts:
    np.testing.assert_array_equal(row["previous"], [0])
    assert row["count"] == 1
  assert attempts[1]["seed"] == "predicted"
  np.testing.assert_array_equal(outputs[0]["result"]["qpos"][:, 0], [0, 1, 2])


def test_backend_failed_event_uses_finite_rollback_and_rebuilds_history():
  outputs, stats, backend, _ = run(
    [dict(input="rollback", trajectory=trajectory([0, 1, 2, 3]))],
    config=GDConfig(slots=1, retries=0, rollback_window=2, max_rollbacks=1),
    setup_backend=lambda backend: setattr(backend, "force_rollback", True),
  )
  assert outputs[0]["success"] and stats["rollbacks"] == 1
  jitter = [row for row in backend.calls if row["seed"] == "jitter"]
  assert len(jitter) == 1 and jitter[0]["goal"] == 0 and jitter[0]["count"] == 0
  np.testing.assert_array_equal(outputs[0]["result"]["qpos"][:, 0], [0, 1, 2, 3])
  assert len(outputs[0]["diagnostics"]["frame_diagnostics"]) == 4


def test_final_failure_is_diagnostic_and_releases_slot():
  outputs, stats, backend, _ = run(
    [dict(input="bad", trajectory=trajectory([0]))],
    setup_pool=lambda pool: setattr(pool, "fail_final", True),
  )
  assert stats["failed"] == 1 and stats["succeeded"] == 0
  assert not outputs[0]["success"] and outputs[0]["result"] is None
  assert outputs[0]["failure"]["reason"] == "final_rejection"
  assert 0 in backend.releases


def test_fixed_initial_anchor_skips_ik_and_starts_real_history():
  outputs, _, backend, pool = run(
    [dict(input="anchor", trajectory=trajectory([0, 1, 2]))], initial=np.array([0.0]),
  )
  assert outputs[0]["success"]
  assert [row["goal"] for row in backend.calls] == [1, 2]
  assert backend.calls[0]["count"] == 1
  assert pool.requests[0].previous is None
  np.testing.assert_array_equal(pool.requests[0].initial_qpos, [0])


def test_generation_token_cannot_commit_reassigned_or_rolled_back_slot():
  slot = Slot(0, generation=1, episode_id="episode", frame_index=4, attempt_id=2)
  old = slot.token()
  assert slot.matches(old)
  slot.generation += 1
  assert not slot.matches(old)
  slot.generation -= 1
  slot.attempt_id += 1
  assert not slot.matches(old)


def test_hard_acceleration_box_can_exclude_previous_pose():
  robot = Robot()
  lower, upper = frame_bounds(robot, [.5], [.45], 2, .1, [3], [2])
  np.testing.assert_allclose(lower, [.53])
  np.testing.assert_allclose(upper, [.57])
  assert .5 < lower[0]
  lower, upper = frame_bounds(robot, [.5], [0], 2, .1, [3], [2])
  assert lower[0] > upper[0]


def test_first_frame_uses_ranges_and_second_frame_has_no_invented_acceleration():
  robot = Robot()
  lower, upper = frame_bounds(robot, [0], [0], 0, .1, [.1], [.01])
  np.testing.assert_array_equal(lower, robot.ranges[:, 0])
  np.testing.assert_array_equal(upper, robot.ranges[:, 1])
  lower, upper = frame_bounds(robot, [.5], [0], 1, .1, [.1], [.01])
  np.testing.assert_allclose(lower, [.49])
  np.testing.assert_allclose(upper, [.51])
