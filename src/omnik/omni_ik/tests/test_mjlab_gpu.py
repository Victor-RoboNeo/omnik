"""Independent GPU builder contracts; CUDA comparisons skip without a GPU."""

import argparse
import hashlib
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from omnik.ik_gen import RobotModel
from omnik.ik_gen.kinematics import rotation
from omnik.ik_gen.trajectory import normalize_eef_trajectory
from omnik.ik_gen.trans import _episode
from omnik.omni_ik.data.io import metadata
from omnik.omni_ik.data.mjlab_gpu import build_mjlab_gpu
from omnik.omni_ik.data.mjlab_gpu_backend import (
  MjlabGPUBackend,
  _Batch,
  normal_equations,
  normalized_system,
  reference_bounds,
  scale_step,
  select_native_candidates,
)
from omnik.omni_ik.data.mjlab_gpu_cli import (
  _make_robot,
  add_parser,
  build_mjlab_gpu_directory,
)
from omnik.omni_ik.data.mjlab_gpu_trajectory import frame_step_report, prepare_h5
from omnik.omni_ik.data.search import (
  SearchBudgetExceeded, TrajectorySearchError, resample_trajectory,
)


@pytest.fixture(scope="module")
def robot_config(tmp_path_factory):
  root = tmp_path_factory.mktemp("mjlab-gpu")
  arms = []
  for hand, y in (("left", 0.4), ("right", -0.4)):
    arms.append(f'''<body name="{hand}" pos="0 {y} 0">
      <joint name="{hand}_x" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size=".01" mass="1"/>
      <body><joint name="{hand}_y" type="slide" axis="0 1 0" range="-1 1"/>
      <geom type="sphere" size=".01" mass="1"/>
      <body name="{hand}_wrist"><joint name="{hand}_yaw" axis="0 0 1" range="-3 3"/>
      <geom type="sphere" size=".01" mass="1"/><site name="{hand}_tcp" pos=".03 .02 0"/>
      </body></body></body>''')
  model = root / "bimanual.xml"
  extra = "".join(f'''<body pos="0 0 {2+i}"><joint name="pad_{i}" type="slide" range="-1 1"/>
    <geom type="sphere" size=".01" mass="1"/></body>''' for i in range(11))
  model.write_text('''<mujoco><compiler angle="radian"/><worldbody><body>
    <freejoint/><geom type="sphere" size=".01" mass="1"/>
    <body><joint name="waist" type="slide" axis="1 0 0" range="-.5 .5"/>
    <geom type="sphere" size=".01" mass="1"/>'''+"".join(arms)+'''
    </body><body><joint name="aux" type="slide" range="-1 1"/>
    <geom type="sphere" size=".01" mass="1"/></body>'''+extra+'''</body></worldbody></mujoco>''')
  config = dict(
    model_path=str(model),
    active_joints=["waist"] + [f"{h}_{j}" for h in ("left", "right") for j in ("x", "y", "yaw")],
    locked_joints={"aux": .17},
    end_effectors={"left": {"site": "left_tcp"},
                   "right": {"body": "right_wrist", "position": [.03, .02, 0]}},
    collision_check=False,
  )
  path = root / "robot.json"
  path.write_text(json.dumps(config))
  return path


@pytest.fixture
def robot(robot_config):
  return RobotModel(robot_config)


def trajectory_for(robot, frames=4):
  q = np.repeat(robot.neutral[None], frames, axis=0)
  q[:, robot.scalar["waist"][1]] = np.linspace(.005, .02, frames)
  for hand, sign in (("left", 1), ("right", -1)):
    q[:, robot.scalar[f"{hand}_y"][1]] = sign * np.linspace(.001, .004, frames)
    q[:, robot.scalar[f"{hand}_yaw"][1]] = sign * np.linspace(.01, .04, frames)
  return dict(time_s=np.arange(frames) / 30, eef_names=np.asarray(robot.eef_names),
              eef_poses=np.asarray([robot.fk(row) for row in q]),
              pose_mode=np.asarray("absolute"), coordinate_frame=np.asarray("world")), q


class CPUBackend:
  """Test double for graph/IO tests, never a production fallback."""
  def __init__(self, robot):
    self.robot = robot
    self.calls = 0

  def describe(self):
    return {"backend": "test-double"}

  def refine(self, seeds, goals, pmask, omask, **options):
    self.calls += 1
    rows, steps, done = [], [], []
    for seed, goal in zip(seeds, goals, strict=True):
      q, info = self.robot.refine(seed, goal, pmask, omask,
        max_iterations=options["max_iterations"],
        position_tolerance=options["position_tolerance"],
        orientation_tolerance=options["orientation_tolerance"])
      rows.append(q)
      steps.append(info["iterations"])
      done.append(info["success"])
    return SimpleNamespace(qpos=np.asarray(rows), iterations=np.asarray(steps),
                           converged=np.asarray(done))


def build_options():
  return dict(candidates=2, attempts_per_frame=4, passes=1, retry_rounds=0,
              ik_iterations=60, position_radius=0., orientation_radius=0.,
              position_tolerance=.004, orientation_tolerance=.02, seed=4)


def test_joint_normal_equations_match_independent_least_squares():
  rng = np.random.default_rng(23)
  j, e = rng.normal(size=(3, 12, 7)), rng.normal(size=(3, 12))
  w, d, delta = rng.random((3, 12)), rng.random((3, 7)), rng.normal(size=(3, 7))
  tensors = [torch.tensor(x, dtype=torch.float64) for x in (j, e, w, delta, d)]
  a, b = normal_equations(*tensors, .03, .4)
  actual = torch.linalg.solve(a, b.unsqueeze(-1)).squeeze(-1).numpy()
  for i in range(3):
    matrix = np.vstack((np.sqrt(w[i])[:, None] * j[i], .03 * np.eye(7),
                        np.diag(np.sqrt(.4 * d[i]))))
    rhs = np.r_[np.sqrt(w[i]) * e[i], np.zeros(7), -np.sqrt(.4 * d[i]) * delta[i]]
    np.testing.assert_allclose(actual[i], np.linalg.lstsq(matrix, rhs, rcond=None)[0], atol=1e-11)


def test_cpu_normalized_update_keeps_small_damping_in_redundant_directions():
  rng = np.random.default_rng(87)
  j, e = rng.normal(size=(2, 12, 18)), rng.normal(size=(2, 12))
  pm = np.array([[True, True], [False, True]])
  om = np.array([[True, True], [True, False]])
  scaled_j, scaled_e = normalized_system(torch.tensor(j), torch.tensor(e),
    torch.tensor(pm), torch.tensor(om), .001, np.deg2rad(.2))
  a, rhs = normal_equations(scaled_j, scaled_e, torch.ones((2, 12)),
    torch.zeros((2, 18)), torch.zeros((2, 18)), np.sqrt(.05), 0.)
  delta = scale_step(torch.linalg.solve(a, rhs.unsqueeze(-1)).squeeze(-1), .12).numpy()
  assert a.dtype == torch.float64
  for row in range(2):
    scale = np.concatenate((np.repeat(pm[row, :, None] / .001, 3, axis=1),
      np.repeat(om[row, :, None] / np.deg2rad(.2), 3, axis=1)), axis=1).ravel()
    native_j, native_e = j[row] * scale[:, None], e[row] * scale
    expected = np.linalg.solve(native_j.T @ native_j + .05 * np.eye(18), native_j.T @ native_e)
    expected *= min(1., .12 / max(1e-12, np.max(np.abs(expected))))
    np.testing.assert_allclose(delta[row], expected, atol=2e-9)


def test_step_scaling_preserves_direction_including_zero_update():
  result = scale_step(torch.tensor([[.6, -.3, .06], [.03, -.04, 0.], [0., 0., 0.]]), .12)
  np.testing.assert_allclose(result, [[.12, -.06, .012], [.03, -.04, 0.], [0., 0., 0.]], atol=1e-8)


def line_search_batch(q, objective):
  # Exercise the production batched line search on a nonlinear analytic problem.
  batch = _Batch.__new__(_Batch)
  batch.b = SimpleNamespace(damping=np.sqrt(.05), temporal_weight=0., max_dq=2.)
  batch.q = torch.tensor([[q]], dtype=torch.float64)
  batch.active_q = torch.tensor([0])
  batch.previous = torch.zeros_like(batch.q)
  batch.weights = torch.ones_like(batch.q)
  batch.diagonal = torch.zeros_like(batch.q)
  batch.low, batch.high = torch.full_like(batch.q, -10.), torch.full_like(batch.q, 10.)
  batch.alive = torch.ones(1, dtype=torch.bool)
  batch.evaluate = lambda **kw: (None, None, None, None, objective(batch.q[:, 0]))
  return batch


def test_backtracking_takes_first_improvement_and_freezes_a_stalled_seed():
  batch = line_search_batch(1., lambda q: (q**3 - 2*q + 2)**2)
  batch.iterate(torch.tensor([[-1.]], dtype=torch.float64),
    torch.tensor([[[1.]]], dtype=torch.float64), torch.tensor([1.], dtype=torch.float64))
  # Full and half steps increase the residual; the quarter step improves it.
  assert batch.q.item() == pytest.approx(1. - .25 / 1.05)
  assert batch.alive.item()
  previous = batch.q.clone()
  batch.evaluate = lambda **kw: (None, None, None, None, torch.tensor([1.], dtype=torch.float64))
  batch.iterate(torch.tensor([[1.]], dtype=torch.float64),
    torch.tensor([[[1.]]], dtype=torch.float64), torch.tensor([1.], dtype=torch.float64))
  assert not batch.alive.item()
  torch.testing.assert_close(batch.q, previous)


def test_backtracking_does_not_replace_first_improvement_with_best_trial():
  batch = line_search_batch(.45, lambda q: (1. - q**2)**2)
  batch.iterate(torch.tensor([[1. - .45**2]], dtype=torch.float64),
    torch.tensor([[[.9]]], dtype=torch.float64), torch.tensor([(1. - .45**2)**2], dtype=torch.float64))
  delta = .9 * (1. - .45**2) / (.9**2 + .05)
  assert batch.q.item() == pytest.approx(.45 + delta)
  assert (1. - (.45 + .5*delta)**2)**2 < (1. - batch.q.item()**2)**2


def test_native_selection_keeps_earlier_feasible_iterate_and_failure_final(robot):
  rows = np.repeat(robot.neutral[None], 3, axis=0)
  waist = robot.scalar["waist"][1]
  rows[:, waist] += [.0008, .0005, .0001]
  goal = robot.fk(robot.neutral)
  original_valid = robot.valid
  # Pose keeps improving while native feasibility changes along the path.
  robot.valid = lambda q: (bool(q[waist] >= .0004), "test_clearance")
  history = rows[:, robot.active_qpos][None]
  low = robot.ranges[:, 0][None]
  high = robot.ranges[:, 1][None]
  try:
    batch, counts = select_native_candidates(robot, history, np.ones((1, 3), bool), [2],
      goal[None], np.ones((1, 2), bool), np.ones((1, 2), bool), low, high, .001, .01)
    np.testing.assert_allclose(batch.qpos[0], rows[0])
    assert batch.converged[0] and batch.iterations[0] == 0
    assert counts["intermediate_selected"] == 1
    robot.valid = lambda q: (bool(q[waist] < .0002), "test_clearance")
    batch, _ = select_native_candidates(robot, history, np.ones((1, 3), bool), [2],
      goal[None], np.ones((1, 2), bool), np.ones((1, 2), bool), low, high, .001, .01)
    np.testing.assert_allclose(batch.qpos[0], rows[2])
    assert batch.converged[0] and batch.iterations[0] == 2
    robot.valid = lambda q: (False, "test_clearance")
    batch, _ = select_native_candidates(robot, history, np.ones((1, 3), bool), [2],
      goal[None], np.ones((1, 2), bool), np.ones((1, 2), bool), low, high, .001, .01)
    np.testing.assert_allclose(batch.qpos[0], rows[-1])
    assert not batch.converged[0] and batch.iterations[0] == 2
  finally:
    robot.valid = original_valid


def test_outer_sampler_can_accept_a_valid_inner_failure(robot):
  from omnik.omni_ik.data.mjlab_gpu_sampling import sample_frame_gpu
  q = robot.neutral.copy()
  q[robot.scalar["waist"][1]] += .002
  backend = SimpleNamespace(refine=lambda seeds, *a, **kw: SimpleNamespace(
    qpos=np.repeat(q[None], len(seeds), axis=0),
    converged=np.zeros(len(seeds), bool), iterations=np.ones(len(seeds), int)))
  choices, stats = sample_frame_gpu(robot, backend, robot.fk(robot.neutral),
    np.ones(2, bool), np.ones(2, bool), [], [], None, None, np.random.default_rng(1),
    count=1, attempts=1, retrieval_count=1, ik_iterations=1, ptol=.004, otol=.01,
    pradius=0., oradius=0.)
  assert len(choices) == 1 and stats["accepted"] == 1 and stats["ik_converged"] == 0


def test_full_frame_bounds_remain_about_fixed_reference():
  previous = np.array([[.2, -.1], [.2, -.1]])
  low, high = reference_bounds([[-1., 1.], [-.2, .2]], previous, [True, False], [.3, .6], .1)
  q = previous.copy()
  for _ in range(100):
    q = np.clip(q + .02, low, high)
  np.testing.assert_allclose(q[0], [.23, -.04])
  np.testing.assert_allclose(q[1], [1., .2])
  np.testing.assert_array_equal(previous, [[.2, -.1], [.2, -.1]])


def test_explicit_active_override_does_not_edit_config(robot_config):
  before = robot_config.read_bytes()
  model = _make_robot(robot_config, ["waist", "left_x", "right_x", "aux"])
  assert "aux" in model.active_names
  assert "aux" not in model.config["locked_joints"]
  assert model.neutral[model.scalar["aux"][1]] == .17
  assert robot_config.read_bytes() == before


def test_new_parser_has_independent_options():
  parser = argparse.ArgumentParser()
  add_parser(parser.add_subparsers(dest="command", required=True))
  args = parser.parse_args(["build_mjlab_gpu", "--robot", "r", "--input", "i", "--output", "o",
                           "--no-cuda-graph", "--gpu-batch-size", "128"])
  assert args.gpu_batch_size == 128 and not args.cuda_graph
  assert args.max_frame_position_step == .04
  assert args.max_frame_orientation_step_deg == 7
  assert args.position_tolerance == .015 and args.orientation_tolerance_deg == 1
  assert args.position_radius == .003 and args.orientation_radius_deg == .5
  assert args.damping**2 == pytest.approx(.05)
  assert args.temporal_weight == 0. and args.ik_max_dq == .12
  assert args.ik_position_weight == args.ik_orientation_weight == 1.


def test_sixty_hz_split_then_thirty_hz_preserves_all_deltas(robot, tmp_path):
  source, output = tmp_path / "1.h5", tmp_path / "converted/1.npz"
  poses = np.zeros((3, 7))
  poses[:, 0] = [.03, .025, 0]
  poses[:, 3] = 1
  poses[1, 3] = np.cos(np.deg2rad(6) / 2)
  poses[1, 6] = np.sin(np.deg2rad(6) / 2)
  with h5py.File(source, "w") as handle:
    for name in ("left_pose", "right_pose"):
      dataset = handle.create_dataset(name, data=poses)
      dataset.attrs["columns"] = "x,y,z,qw,qx,qy,qz"
    handle.create_dataset("timestamp_ns", data=np.arange(3, dtype=np.int64) * 16666667)
  before = hashlib.sha256(source.read_bytes()).hexdigest()
  report = prepare_h5(source, output)
  expected = _episode(source, [("left_pose", "left_wrist"), ("right_pose", "right_wrist")], 2, 3)
  with np.load(output, allow_pickle=False) as archive:
    data = {key: archive[key].copy() for key in archive.files}
  assert report["source_fps"] == 60 and len(data["time_s"]) == 5
  np.testing.assert_array_equal(data["eef_poses"], expected["eef_poses"])
  np.testing.assert_allclose(data["time_s"], np.arange(5) / 60, atol=0, rtol=0)
  assert hashlib.sha256(source.read_bytes()).hexdigest() == before
  data["eef_names"] = np.asarray(robot.eef_names)
  complete = normalize_eef_trajectory(robot, data)
  sampled = resample_trajectory(robot, data, fps=30)
  np.testing.assert_allclose(sampled["eef_poses"], complete["eef_poses"][::2], atol=1e-12)
  steps = frame_step_report(sampled["eef_poses"], sampled["position_constraint_mask"],
                            sampled["orientation_constraint_mask"])
  assert not steps["violating_frames"]
  saved = output.read_bytes()
  with pytest.raises(FileExistsError):
    prepare_h5(source, output)
  assert output.read_bytes() == saved


def test_adjacent_step_uses_distance_and_shortest_rotation():
  poses = np.zeros((3, 2, 7))
  poses[..., 3] = 1
  poses[1, :, 0] = .04
  poses[2, :, 0] = .080001
  for frame, degrees in ((1, 7), (2, 14.01)):
    poses[frame, :, 3] = np.cos(np.deg2rad(degrees) / 2)
    poses[frame, :, 6] = np.sin(np.deg2rad(degrees) / 2)
  poses[1, :, 3:] *= -1
  report = frame_step_report(poses, np.ones((3, 2), bool), np.ones((3, 2), bool))
  assert report["violating_frames"] == [2]
  assert report["max_position_step_m"] == pytest.approx(.040001)
  assert np.rad2deg(report["max_orientation_step_rad"]) == pytest.approx(7.01)


def test_oversized_target_step_fails_before_any_ik(robot):
  poses = np.repeat(robot.fk(robot.neutral)[None], 2, axis=0)
  poses[1, :, 0] += .041
  data = dict(time_s=np.arange(2) / 30, eef_names=np.asarray(robot.eef_names),
              eef_poses=poses, pose_mode=np.asarray("absolute"), coordinate_frame=np.asarray("world"))
  backend = CPUBackend(robot)
  with pytest.raises(TrajectorySearchError) as caught:
    build_mjlab_gpu(robot, data, backend=backend, **build_options())
  assert caught.value.diagnostics["failure_kind"] == "target_frame_step_limit"
  assert backend.calls == 0


def test_small_node_error_cannot_hide_excessive_actual_frame_step(robot):
  neutral = robot.fk(robot.neutral)
  poses = np.repeat(neutral[None], 2, axis=0)
  poses[1, :, 0] += .02
  data = dict(time_s=np.arange(2) / 30, eef_names=np.asarray(robot.eef_names),
              eef_poses=poses, pose_mode=np.asarray("absolute"), coordinate_frame=np.asarray("world"))

  class OffsetEndpoints(CPUBackend):
    def refine(self, seeds, goals, *args, **kwargs):
      self.calls += 1
      shift = goals[:, 0, 0] - neutral[0, 0]
      rows = np.repeat(self.robot.neutral[None], len(goals), axis=0)
      rows[:, self.robot.scalar["waist"][1]] = shift + np.where(shift < .01, -.014, .014)
      return SimpleNamespace(qpos=rows, iterations=np.ones(len(rows)), converged=np.ones(len(rows), bool))

  options = dict(build_options(), candidates=1, attempts_per_frame=1,
                 position_tolerance=.015, orientation_tolerance=np.deg2rad(1))
  with pytest.raises(TrajectorySearchError) as caught:
    build_mjlab_gpu(robot, data, backend=OffsetEndpoints(robot), **options)
  assert caught.value.diagnostics["failure_kind"] == "edge_disconnect"
  assert caught.value.diagnostics["rejected_edges"]["actual_eef_frame_step_limit"]
  result, _ = build_mjlab_gpu(robot, data, backend=OffsetEndpoints(robot),
                             max_frame_position_step=.05, **options)
  assert np.nanmax(result["position_error_m"]) == pytest.approx(.014)
  assert np.linalg.norm(np.diff(result["eef_poses"][0, :, 0, :3], axis=0)) == pytest.approx(.048)


@pytest.mark.parametrize("offset_m,yaw_deg", [(.016, 0), (0, 1.1)])
def test_frame_step_allowance_does_not_relax_node_tracking(robot, offset_m, yaw_deg):
  data = dict(time_s=np.array([0.]), eef_names=np.asarray(robot.eef_names),
              eef_poses=robot.fk(robot.neutral)[None], pose_mode=np.asarray("absolute"),
              coordinate_frame=np.asarray("world"))

  class Inaccurate(CPUBackend):
    def refine(self, seeds, goals, *args, **kwargs):
      rows = np.repeat(self.robot.neutral[None], len(goals), axis=0)
      rows[:, self.robot.scalar["waist"][1]] += offset_m
      rows[:, self.robot.scalar["left_yaw"][1]] += np.deg2rad(yaw_deg)
      return SimpleNamespace(qpos=rows, iterations=np.ones(len(rows)), converged=np.ones(len(rows), bool))

  options = dict(build_options(), candidates=1, attempts_per_frame=1,
                 position_tolerance=.015, orientation_tolerance=np.deg2rad(1))
  with pytest.raises(TrajectorySearchError) as caught:
    build_mjlab_gpu(robot, data, backend=Inaccurate(robot), **options)
  assert caught.value.diagnostics["failure_kind"] == "missing_candidates"


def test_fixed_targets_graph_outputs_and_budget_failure(robot):
  trajectory, _ = trajectory_for(robot)
  result, atlas = build_mjlab_gpu(robot, trajectory, backend=CPUBackend(robot), **build_options())
  assert result["qpos"].shape[1:] == (4, robot.model.nq)
  np.testing.assert_allclose(result["target_eef_poses"], trajectory["eef_poses"])
  assert np.nanmax(result["position_error_m"]) <= .004
  assert np.nanmax(result["orientation_error_rad"]) <= .02
  assert metadata(result)["finite_graph_global_optimum_certified"]
  assert metadata(result)["format"] == "omniik-build-mjlab-gpu-v1"
  assert len(atlas["frame_offsets"]) == 5
  np.testing.assert_allclose(result["qpos"][..., robot.scalar["aux"][1]], .17)
  with pytest.raises(SearchBudgetExceeded):
    build_mjlab_gpu(robot, trajectory, backend=CPUBackend(robot), max_edge_evaluations=1, **build_options())


def test_first_relative_delta_is_integrated_from_neutral(robot):
  poses = np.zeros((3, 2, 7))
  poses[..., 0] = .004
  poses[..., 3] = 1.
  data = dict(time_s=np.arange(3) / 30, eef_names=np.asarray(robot.eef_names),
              eef_poses=poses, pose_mode=np.asarray("relative"), coordinate_frame=np.asarray("default_eef"))
  result, _ = build_mjlab_gpu(robot, data, backend=CPUBackend(robot), **build_options())
  expected = robot.fk(robot.neutral)[None, :, :3] + np.arange(1, 4)[:, None, None] * [.004, 0., 0.]
  np.testing.assert_allclose(result["target_eef_poses"][..., :3], expected)


def test_recovery_retains_candidates_and_doubles_selected_budget(robot):
  class Duplicates(CPUBackend):
    def refine(self, *args, **kwargs):
      result = super().refine(*args, **kwargs)
      result.qpos[:] = result.qpos[0]
      return result

  data, _ = trajectory_for(robot, frames=1)
  options = dict(build_options(), candidates=4, retry_rounds=1, retry_min_candidates=4)
  result, _ = build_mjlab_gpu(robot, data, backend=Duplicates(robot), **options)
  rounds = metadata(result)["diagnostics"]["recovery"]["rounds"]
  assert len(rounds) == 2
  assert [row["attempts_per_frame"] for row in rounds] == [4, 8]
  assert rounds[1]["candidate_counts_after"][0] >= rounds[0]["candidate_counts_after"][0]


def test_unreachable_target_fails_without_partial_path(robot):
  data, _ = trajectory_for(robot, frames=1)
  data["eef_poses"][..., 0] = 10.
  with pytest.raises(TrajectorySearchError, match="no sampled IK candidate"):
    build_mjlab_gpu(robot, data, backend=CPUBackend(robot), **build_options())


def test_output_preflight_protects_source_before_gpu_setup(robot_config, robot, tmp_path):
  data, _ = trajectory_for(robot, frames=1)
  source = tmp_path / "out" / "joints" / "episode.npz"
  source.parent.mkdir(parents=True)
  np.savez(source, **data)
  before = source.read_bytes()
  with pytest.raises(ValueError, match="input dependencies"):
    build_mjlab_gpu_directory(robot_config, source, source.parent.parent, overwrite=True)
  assert source.read_bytes() == before


@pytest.fixture(scope="module")
def gpu_backend(robot_config):
  if not torch.cuda.is_available():
    pytest.skip("CUDA allocation required")
  return MjlabGPUBackend(RobotModel(robot_config), batch_size=16, cuda_graph=True)


def test_gpu_fk_jacobians_include_shared_waist_and_nq_nv_mapping(gpu_backend):
  robot = gpu_backend.robot
  q = robot.sample(np.random.default_rng(5).random((8, robot.sample_dimension)))
  poses, jacobian = gpu_backend.fk_jacobian(q)
  assert robot.model.nq != robot.model.nv
  for i, row in enumerate(q):
    expected = robot.fk(row)
    np.testing.assert_allclose(poses[i, :, :3], expected[:, :3], atol=2e-6)
    angles = (rotation(poses[i, :, 3:]).inv() * rotation(expected[:, 3:])).magnitude()
    assert angles.max() < 2e-6
    np.testing.assert_allclose(jacobian[i], robot.jacobian(row), atol=3e-6)
  waist = robot.scalar["waist"][2]
  np.testing.assert_allclose(jacobian[:, :, 0, waist], 1., atol=1e-7)


def test_gpu_graph_replay_targets_masks_quaternion_sign_and_velocity_window(gpu_backend):
  robot = gpu_backend.robot
  data, q = trajectory_for(robot, frames=2)
  seeds = np.repeat(robot.neutral[None], 17, axis=0)
  goal = np.repeat(data["eef_poses"][-1:], 17, axis=0)
  goal[1::2, :, 3:] *= -1
  result = gpu_backend.refine(seeds, goal, [True, True], [True, True], max_iterations=40)
  assert result.converged.all()
  inactive = np.setdiff1d(np.arange(robot.model.nq), robot.active_qpos)
  np.testing.assert_array_equal(result.qpos[:, inactive], np.repeat(robot.neutral[None, inactive], 17, axis=0))
  np.testing.assert_allclose(result.qpos[0], result.qpos[1], atol=3e-6)
  # Replaying the same captured iterations must read new targets and masks.
  masked = goal.copy()
  masked[:, 1, :] = np.nan
  next_result = gpu_backend.refine(seeds, masked, [True, False], [True, False], max_iterations=40)
  assert next_result.converged.all()
  goal[..., 0] += .5
  bounded = gpu_backend.refine(seeds, goal, [True, True], [True, True],
    previous=seeds, reference_mask=np.ones(17, bool), velocity=np.full(robot.model.nv, .03),
    dt=.1, max_iterations=40)
  assert np.max(np.abs(bounded.qpos[:, robot.active_qpos] - seeds[:, robot.active_qpos])) <= .003001
  assert not bounded.converged.any()
  assert gpu_backend.statistics["graph_captures"] >= 1


def test_gpu_graph_captures_realistic_18_dof_normal_matrix(robot_config):
  if not torch.cuda.is_available():
    pytest.skip("CUDA allocation required")
  config = json.loads(robot_config.read_text())
  config["active_joints"] += [f"pad_{i}" for i in range(11)]
  robot = RobotModel(config)
  assert len(robot.active_dofs) == 18
  backend = MjlabGPUBackend(robot, batch_size=32, cuda_graph=True)
  target = robot.fk(robot.neutral)
  target[:, 0] += .02
  seeds = np.repeat(robot.neutral[None], 32, axis=0)
  result = backend.refine(seeds, target, [True, True], [True, True], max_iterations=40)
  assert result.converged.all()
  assert backend.statistics["graph_captures"] == 1


def test_gpu_eager_graph_and_cpu_refine_agree_on_small_reachable_targets(gpu_backend):
  robot = gpu_backend.robot
  data, _ = trajectory_for(robot, frames=2)
  seeds = np.repeat(robot.neutral[None], 4, axis=0)
  goals = np.repeat(data["eef_poses"][-1:], 4, axis=0)
  options = dict(max_iterations=10, position_tolerance=.001, orientation_tolerance=np.deg2rad(.2))
  eager = MjlabGPUBackend(robot, batch_size=16, cuda_graph=False)
  result = gpu_backend.refine(seeds, goals, [True, True], [True, True], **options)
  plain = eager.refine(seeds, goals, [True, True], [True, True], **options)
  native = [robot.refine(seed, target, [True, True], [True, True], **options)
            for seed, target in zip(seeds, goals, strict=True)]
  assert result.converged.all() and plain.converged.all()
  np.testing.assert_allclose(result.qpos, plain.qpos, atol=3e-6)
  np.testing.assert_allclose(result.qpos, [q for q, _ in native], atol=3e-5)
  np.testing.assert_array_equal(result.iterations, plain.iterations)
  np.testing.assert_array_equal(result.iterations, [info["iterations"] for _, info in native])
  # Changing the iteration count must select the matching history on replay.
  zero = gpu_backend.refine(seeds, goals, [True, True], [True, True], max_iterations=0)
  np.testing.assert_array_equal(zero.qpos, seeds)
  assert not zero.converged.any() and not zero.iterations.any()
  replay = gpu_backend.refine(seeds, goals, [True, True], [True, True], **options)
  np.testing.assert_allclose(replay.qpos, result.qpos, atol=1e-7)


def test_gpu_complete_build_and_independent_final_validation(gpu_backend):
  robot = gpu_backend.robot
  data, _ = trajectory_for(robot)
  options = dict(build_options(), ik_iterations=40, attempts_per_frame=8)
  result, atlas = build_mjlab_gpu(robot, data, backend=gpu_backend, **options)
  assert np.nanmax(result["position_error_m"]) < .004
  assert np.nanmax(result["orientation_error_rad"]) < .02
  assert len(atlas["candidate_counts"]) == 4
  assert metadata(result)["gpu"]["dtype"] == "float32"
