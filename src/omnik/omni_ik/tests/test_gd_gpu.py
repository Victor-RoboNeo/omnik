"""Actual CUDA contracts; never replace the production backend with CPU IK."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from omnik.ik_gen import RobotModel
from omnik.ik_gen.kinematics import rotation
from omnik.omni_ik.data.gd.backend import GDBackend
from omnik.omni_ik.data.gd.config import GDConfig
from omnik.omni_ik.data.gd.kinematics import MjlabKinematics


@pytest.fixture(scope="module")
def gd_robot(tmp_path_factory):
  root = tmp_path_factory.mktemp("gd-gpu")
  model = root / "robot.xml"
  arms = []
  for hand, y in (("left", .3), ("right", -.3)):
    arms.append(f'''<body name="{hand}" pos="0 {y} 0">
      <joint name="{hand}_x" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size=".01" mass="1"/>
      <body><joint name="{hand}_y" type="slide" axis="0 1 0" range="-1 1"/>
        <geom type="sphere" size=".01" mass="1"/>
        <body name="{hand}_wrist"><joint name="{hand}_yaw" axis="0 0 1" range="-3 3"/>
          <geom type="sphere" size=".01" mass="1"/>
          <site name="{hand}_tcp" pos=".03 .02 0"/>
        </body></body></body>''')
  model.write_text('''<mujoco><compiler angle="radian"/>
    <worldbody><body><freejoint/><geom type="sphere" size=".01" mass="1"/>
      <body><joint name="waist" type="slide" axis="1 0 0" range="-.5 .5"/>
        <geom type="sphere" size=".01" mass="1"/>''' + "".join(arms) + '''</body>
      <body><joint name="locked" type="slide" range="-1 1"/>
        <geom type="sphere" size=".01" mass="1"/></body>
    </body></worldbody></mujoco>''')
  return RobotModel(dict(model_path=str(model), collision_check=False,
    active_joints=["waist"] + [f"{h}_{j}" for h in ("left", "right") for j in ("x", "y", "yaw")],
    locked_joints={"locked": .17}, end_effectors={
      "left": {"site": "left_tcp"},
      "right": {"body": "right_wrist", "position": [.03, .02, 0]}}))


@pytest.fixture(autouse=True)
def require_cuda():
  if not torch.cuda.is_available():
    pytest.skip("Actual CUDA allocation required")


def _finish(backend, max_chunks=100):
  for _ in range(max_chunks):
    events = backend.iterate_chunk()
    if events["ready"] or events["failed"]:
      return events
  raise AssertionError("GPU solver emitted no terminal event within its budget")


def test_gpu_kinematics_matches_native_and_free_root_mapping(gd_robot):
  robot = gd_robot
  fk = MjlabKinematics(robot, device="cuda:0", capacity=8)
  qpos = robot.sample(np.random.default_rng(9).random((8, robot.sample_dimension)))
  with fk.scope():
    active = torch.as_tensor(qpos[:, robot.active_qpos], dtype=torch.float64, device=fk.device)
    poses, jacobian = fk.evaluate(active)
    poses, jacobian = poses.cpu().numpy(), jacobian.cpu().numpy()
  assert robot.model.nq != robot.model.nv
  for i, q in enumerate(qpos):
    expected = robot.fk(q)
    np.testing.assert_allclose(poses[i, :, :3], expected[:, :3], atol=2e-6)
    error = (rotation(poses[i, :, 3:]) * rotation(expected[:, 3:]).inv()).magnitude()
    assert error.max() < 2e-6
    np.testing.assert_allclose(jacobian[i], robot.jacobian(q)[..., robot.active_dofs], atol=3e-6)
  np.testing.assert_allclose(jacobian[:, :, 0, 0], 1, atol=1e-7)


def test_gpu_slot_events_history_and_reassignment(gd_robot):
  robot = gd_robot
  cfg = replace(GDConfig(), slots=2, iteration_chunk=2, reach_iterations=50,
    smooth_iterations=3, position_tolerance=.001, orientation_tolerance=.005)
  backend = GDBackend(robot, cfg, device="cuda:0", capacity=2)
  previous = np.repeat(robot.neutral[None], 2, axis=0)
  previous2 = previous.copy()
  goals = np.repeat(robot.fk(robot.neutral)[None], 2, axis=0)
  goals[0, :, 0] += .02
  goals[1, :, 0] += 10
  lower = np.repeat(robot.ranges[None, :, 0], 2, axis=0)
  upper = np.repeat(robot.ranges[None, :, 1], 2, axis=0)
  snapshot = previous.copy()
  backend.begin_frame([0, 1], goals, previous, previous2, [2, 2], [.1, .1], lower, upper)
  received = {}
  for _ in range(40):
    events = backend.iterate_chunk()
    for slot in events["ready"] + events["failed"]:
      assert slot not in received
      received[slot] = backend.proposal(slot)
    if len(received) == 2:
      break
  assert len(received) == 2
  assert received[0]["converged"] and not received[1]["converged"]
  assert received[0]["position_error_m"].max() <= cfg.position_tolerance
  np.testing.assert_array_equal(previous, snapshot)
  with backend.kinematics.scope():
    np.testing.assert_allclose(backend.previous.cpu().numpy(), snapshot[:, robot.active_qpos])
  inactive = np.setdiff1d(np.arange(robot.model.nq), robot.active_qpos)
  np.testing.assert_array_equal(received[0]["qpos"][inactive], robot.neutral[inactive])
  backend.release([0, 1])
  goal = robot.fk(robot.neutral)[None]
  backend.begin_frame([1], goal, previous[1:], previous2[1:], [0], [.1], lower[1:], upper[1:])
  assert _finish(backend)["ready"] == [1]
  again = backend.proposal(1)
  assert again["iterations"] <= cfg.smooth_iterations
  np.testing.assert_allclose(again["qpos"], robot.neutral, atol=1e-8)


def test_gpu_projects_seed_into_fixed_velocity_acceleration_box(gd_robot):
  robot = gd_robot
  cfg = replace(GDConfig(), slots=1, iteration_chunk=2, reach_iterations=12, smooth_iterations=0)
  backend = GDBackend(robot, cfg, device="cuda:0", capacity=1)
  previous = robot.neutral[None].copy()
  previous2 = previous.copy()
  goal = robot.fk(robot.neutral)[None]
  goal[..., 0] += .2
  low = previous[:, robot.active_qpos] - .001
  high = previous[:, robot.active_qpos] + .001
  backend.begin_frame([0], goal, previous, previous2, [2], [.1], low, high,
                      retry=True, seed_kind="jitter")
  assert _finish(backend)["failed"] == [0]
  result = backend.proposal(0)["qpos"][robot.active_qpos]
  assert np.all(result >= low[0] - 1e-12) and np.all(result <= high[0] + 1e-12)


def test_gpu_empty_bounds_fail_without_advancing_history(gd_robot):
  robot = gd_robot
  backend = GDBackend(robot, GDConfig(), device="cuda:0", capacity=1)
  reference = robot.neutral[None]
  low, high = robot.ranges[None, :, 0].copy(), robot.ranges[None, :, 1].copy()
  low[0, 0], high[0, 0] = .2, .1
  backend.begin_frame([0], robot.fk(robot.neutral)[None], reference, reference,
                      [2], [.1], low, high)
  assert backend.iterate_chunk()["failed"] == [0]
  assert backend.proposal(0)["reason"] == "empty_bounds"


def test_gpu_cuda_graph_capture_replays_new_targets_and_matches_eager(gd_robot):
  robot = gd_robot
  cfg = replace(GDConfig(), slots=1, iteration_chunk=2, reach_iterations=40,
                smooth_iterations=2, position_tolerance=.001, orientation_tolerance=.005)
  graph = GDBackend(robot, replace(cfg, cuda_graph=True), device="cuda:0", capacity=1)
  eager = GDBackend(robot, replace(cfg, cuda_graph=False), device="cuda:0", capacity=1)
  assert graph.graph is not None, graph.graph_error
  assert eager.graph is None
  previous = robot.neutral[None].copy()
  lower, upper = robot.ranges[None, :, 0].copy(), robot.ranges[None, :, 1].copy()
  for offset in (.012, -.018):
    goal = robot.fk(robot.neutral)[None]
    goal[..., 0] += offset
    results = []
    for backend in (graph, eager):
      backend.begin_frame([0], goal, previous, previous, [2], [.1], lower, upper)
      assert _finish(backend)["ready"] == [0]
      result = backend.proposal(0)
      assert result["converged"]
      results.append(result)
      backend.release([0])
    np.testing.assert_allclose(results[0]["qpos"], results[1]["qpos"], atol=3e-6)
    assert results[0]["iterations"] == results[1]["iterations"]
  graph.close()
  eager.close()
