"""Hard pose, timing, initialization, collision and file contracts for build_roto."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnik.ik_gen import RobotModel
from omnik.ik_gen.trajectory import complete_trajectory
from omnik.omni_ik import __main__ as cli
from omnik.omni_ik.data.roto import RotoSolveError, _pose_blocks, build_roto

pytest.importorskip("clarabel")


def _robot(tmp_path, *, collision=False, extra=False, active_extra=False):
  obstacle = (
    '<geom name="obstacle" type="sphere" size="0.04" pos="0 0 0"/>' if collision else ""
  )
  child = (
    (
      '<body pos="0 0 0.2"><joint name="extra" axis="0 0 1" range="-2 2"/>'
      '<geom type="sphere" size="0.005" mass="0.01"/></body>'
    )
    if extra
    else ""
  )
  xml = f"""<mujoco><compiler angle="radian"/><worldbody>{obstacle}
  <body><joint name="x" type="slide" axis="1 0 0" range="-1 1"/>
  <joint name="y" type="slide" axis="0 1 0" range="-1 1"/>
  <joint name="yaw" type="hinge" axis="0 0 1" range="-3.14159265 3.14159265"/>
  <geom type="sphere" size="0.04" mass="1"/><site name="tool"/>{child}
  </body></worldbody></mujoco>"""
  model = tmp_path / "robot.xml"
  model.write_text(xml)
  config = dict(
    model_path=str(model),
    end_effectors={"hand": {"site": "tool"}},
    active_joints=["x", "y", "yaw"] + (["extra"] if active_extra else []),
    collision_check=collision,
    penetration_tolerance=0.0,
  )
  if extra and not active_extra:
    config["neutral_joints"] = {"extra": 0.4}
  config_path = tmp_path / "robot.json"
  config_path.write_text(json.dumps(config))
  return RobotModel(config_path), config_path


def _trajectory(robot, positions, *, fps=30.0):
  positions = np.asarray(positions, dtype=float)
  return dict(
    eef_names=np.asarray(robot.eef_names),
    eef_poses=np.asarray([robot.fk(q) for q in positions]),
    pose_mode=np.asarray("absolute"),
    coordinate_frame=np.asarray("world"),
    quaternion_order=np.asarray("wxyz"),
    fps=np.asarray(fps),
  )


def _solve(robot, trajectory, **kwargs):
  options = dict(top_k=1, starts=1, max_iterations=30)
  options.update(kwargs)
  return build_roto(robot, trajectory, **options)


def _info(result):
  return json.loads(str(result["metadata_json"].item()))


def test_full_pose_hard_constraints_survive_large_smoothness_weights(tmp_path):
  robot, _ = _robot(tmp_path)
  q = np.column_stack(
    [np.linspace(0, 0.1, 5), np.linspace(0, 0.1, 5), np.linspace(0, 0.2, 5)]
  )
  result = _solve(
    robot, _trajectory(robot, q), velocity_weight=1e3, acceleration_weight=1e3
  )
  assert result["qpos"].shape == (1, 5, 3)
  assert np.max(result["position_error_m"]) <= 0.01
  assert np.max(result["orientation_error_rad"]) <= np.deg2rad(2)
  assert _info(result)["retiming"] is False
  np.testing.assert_allclose(result["time_s"], np.arange(5) / 30)


def test_position_tolerance_is_euclidean_ball(tmp_path):
  robot, _ = _robot(tmp_path)
  q = np.array([[0.05, 0.05, 0.0]])
  result = _solve(robot, _trajectory(robot, q))
  error = result["qpos"][0, 0, :2] - q[0, :2]
  assert np.linalg.norm(error) <= 0.01
  # A componentwise +/-1cm box would permit sqrt(2)*1cm at this optimum.
  assert np.linalg.norm(error) > 0.009


def test_rotation_log_jacobian_matches_world_finite_differences():
  actual_rotation = Rotation.from_rotvec([0.8, -0.4, 0.3])
  target_rotation = Rotation.from_rotvec([-0.5, 0.2, 0.6])
  actual = np.r_[np.zeros(3), actual_rotation.as_quat()[[3, 0, 1, 2]]][None]
  target = np.r_[np.zeros(3), target_rotation.as_quat()[[3, 0, 1, 2]]][None]
  jacobian = np.zeros((1, 6, 3))
  jacobian[0, 3:] = np.eye(3)
  _, _, analytic = next(
    _pose_blocks(actual, jacobian, target, np.array([False]), np.array([True]))
  )
  finite = np.zeros((3, 3))
  for column in range(3):
    step = np.eye(3)[column] * 1e-6
    plus = (
      Rotation.from_rotvec(step) * actual_rotation * target_rotation.inv()
    ).as_rotvec()
    minus = (
      Rotation.from_rotvec(-step) * actual_rotation * target_rotation.inv()
    ).as_rotvec()
    finite[:, column] = (plus - minus) / 2e-6
  np.testing.assert_allclose(analytic, finite, atol=1e-8)


def test_quaternion_sign_equivalence(tmp_path):
  robot, _ = _robot(tmp_path)
  trajectory = _trajectory(robot, [[0, 0, 0.1], [0.01, 0, 0.15], [0.02, 0, 0.2]])
  first = _solve(robot, trajectory)
  trajectory["eef_poses"][1::2, :, 3:] *= -1
  second = _solve(robot, trajectory)
  np.testing.assert_allclose(first["qpos"], second["qpos"], atol=1e-7)


def test_restoration_changes_whole_path_to_satisfy_acceleration(tmp_path):
  robot, _ = _robot(tmp_path)
  q = np.zeros((5, 3))
  q[:, 0] = np.arange(5) * 0.01
  trajectory = _trajectory(robot, q, fps=10)
  noisy = q.copy()
  noisy[:, 0] += [0, 0.004, -0.004, 0.004, 0]
  trajectory["qpos"] = noisy
  result = _solve(
    robot,
    trajectory,
    position_tolerance=0.005,
    max_velocity=0.3,
    max_acceleration=0.5,
    initial_qpos=q[0],
  )
  assert np.max(np.abs(result["qacc"])) <= 0.5
  assert not np.allclose(result["qpos"][0], noisy)
  assert any(
    item["phase"] == "feasibility"
    for item in _info(result)["diagnostics"]["starts"][0]["history"]
  )


def test_impossible_velocity_raises_without_partial_path(tmp_path):
  robot, _ = _robot(tmp_path)
  trajectory = _trajectory(robot, [[0, 0, 0], [0.2, 0, 0]])
  with pytest.raises(RotoSolveError) as error:
    _solve(
      robot, trajectory, max_velocity=0.1, position_tolerance=0.001, max_iterations=8
    )
  assert error.value.diagnostics["starts"][0]["status"] == "failed"
  assert "qpos" not in error.value.diagnostics


def test_initial_configuration_is_immutable(tmp_path):
  robot, _ = _robot(tmp_path)
  q = np.array([[0, 0, 0], [0.01, 0, 0.01], [0.02, 0, 0.02]])
  initial = np.array([0.003, 0.002, 0.001])
  result = _solve(robot, _trajectory(robot, q), initial_qpos=initial)
  np.testing.assert_array_equal(result["qpos"][0, 0], initial)


def test_bad_initial_configuration_is_not_silently_reprojected(tmp_path):
  robot, _ = _robot(tmp_path)
  trajectory = _trajectory(robot, [[0, 0, 0], [0.01, 0, 0]])
  with pytest.raises(ValueError, match="frame zero"):
    _solve(robot, trajectory, initial_qpos=np.array([0.008, 0.008, 0]))


def test_locked_joint_stays_neutral(tmp_path):
  robot, _ = _robot(tmp_path, extra=True)
  q = np.tile(robot.neutral, (3, 1))
  q[:, 0] = [0, 0.01, 0.02]
  result = _solve(robot, _trajectory(robot, q))
  np.testing.assert_array_equal(result["qpos"][..., 3], np.full((1, 3), 0.4))


def test_collision_in_edge_interior_is_rejected(tmp_path):
  robot, _ = _robot(tmp_path, collision=True)
  q = np.array([[-0.2, 0, 0], [0.2, 0, 0]])
  assert all(robot.valid(row)[0] for row in q)
  trajectory = dict(_trajectory(robot, q), qpos=q)
  with pytest.raises(RotoSolveError):
    _solve(
      robot, trajectory, position_tolerance=0.005, edge_substeps=1, max_iterations=8
    )


def test_feasibility_phase_can_escape_initial_penetration(tmp_path):
  robot, _ = _robot(tmp_path, collision=True)
  assert not robot.valid(robot.neutral)[0]
  result = _solve(robot, _trajectory(robot, [[0, 0, 0]]), position_tolerance=0.1)
  assert robot.valid(result["qpos"][0, 0])[0]
  assert np.linalg.norm(result["qpos"][0, 0, :2]) >= 0.08
  assert result["position_error_m"].max() <= 0.1


def test_nonlinear_dual_arm_whole_path():
  from pathlib import Path

  config = Path(__file__).resolve().parents[2] / "ik_gen" / "examples" / "dual_arm.json"
  # omni_ik/tests -> omni_ik -> omnik, then ik_gen.
  robot = RobotModel(config)
  q = np.tile(robot.neutral, (11, 1))
  q[:, robot.active_qpos] += np.sin(np.linspace(0, np.pi / 2, 11))[:, None] * np.array(
    [0.03, 0.08, -0.03, 0.06, -0.04, 0.02, 0.07]
  )
  result = _solve(robot, _trajectory(robot, q), max_velocity=3, max_acceleration=30)
  assert result["qpos"].shape == (1, 11, 7)
  assert result["position_error_m"].max() <= 0.01
  assert result["orientation_error_rad"].max() <= np.deg2rad(2)
  assert not _info(result)["continuous_collision_certified"]


def test_budget_keeps_last_accepted_path_only_after_validation(tmp_path, monkeypatch):
  from omnik.omni_ik.data import roto

  robot, _ = _robot(tmp_path)
  expired = False
  original = roto._Problem.check_time

  def check(problem):
    if expired:
      raise roto._TimeBudget("test timeout")
    original(problem)

  def progress(increment):
    nonlocal expired
    expired = True

  monkeypatch.setattr(roto._Problem, "check_time", check)
  result = _solve(
    robot, _trajectory(robot, [[0, 0, 0], [0.01, 0, 0]]), progress=progress
  )
  assert _info(result)["diagnostics"]["budget_exhausted"]
  assert result["qpos"].shape == (1, 2, 3)


def test_multistart_returns_distinct_verified_paths(tmp_path):
  robot, _ = _robot(tmp_path, extra=True, active_extra=True)
  q = np.zeros((3, 4))
  q[:, 0] = [0, 0.01, 0.02]
  seeds = np.array([[0, 0, 0, 1], [0, 0, 0, -1]])
  library = SimpleNamespace(qpos=seeds, query=lambda *args, **kwargs: np.arange(2))
  trajectory = _trajectory(robot, q)
  result = _solve(
    robot, trajectory, library=library, starts=6, top_k=2, posture_weight=0
  )
  assert result["qpos"].shape == (2, 3, 4)
  assert np.linalg.norm(result["qpos"][0] - result["qpos"][1]) / np.sqrt(3) > 1e-3
  for path in result["qpos"]:
    complete_trajectory(robot, dict(trajectory, qpos=path))


def test_safe_numpy_fields_and_single_frame_clock(tmp_path):
  robot, _ = _robot(tmp_path)
  result = _solve(robot, _trajectory(robot, [[0.05, 0, 0]]))
  assert result["interval_qvel"].shape == (1, 0, 3)
  assert result["fps"].item() == 30
  saved = tmp_path / "safe.npz"
  np.savez_compressed(saved, **result)
  with np.load(saved, allow_pickle=False) as archive:
    for key in archive.files:
      assert archive[key].dtype.kind != "O"


def test_cli_failed_solve_writes_report_and_no_fake_trajectory(tmp_path):
  robot, config = _robot(tmp_path)
  source, output, report = (
    tmp_path / "target.npz",
    tmp_path / "out.npz",
    tmp_path / "report.json",
  )
  trajectory = _trajectory(robot, [[0, 0, 0], [0, 0, 0]])
  trajectory["eef_poses"][:, 0, 0] = 2.0
  np.savez_compressed(source, **trajectory)
  code = cli.main(
    [
      "build_roto",
      "--robot",
      str(config),
      "--input",
      str(source),
      "--output",
      str(output),
      "--report",
      str(report),
      "--starts",
      "1",
      "--top-k",
      "1",
      "--max-iterations",
      "3",
    ]
  )
  assert code == 2
  assert not output.exists()
  saved_report = json.loads(report.read_text())
  assert len(saved_report["failures"]) == 1
  assert saved_report["outputs"] == []


def test_cli_existing_output_is_preserved(tmp_path):
  robot, config = _robot(tmp_path)
  source, output = tmp_path / "target.npz", tmp_path / "out.npz"
  np.savez_compressed(source, **_trajectory(robot, [[0, 0, 0]]))
  output.write_bytes(b"existing trajectory")
  assert (
    cli.main(
      [
        "build_roto",
        "--robot",
        str(config),
        "--input",
        str(source),
        "--output",
        str(output),
        "--starts",
        "1",
        "--top-k",
        "1",
      ]
    )
    == 2
  )
  assert output.read_bytes() == b"existing trajectory"


def test_directory_parallel_workers_keep_episode_outputs_separate(tmp_path):
  robot, config = _robot(tmp_path)
  source, output = tmp_path / "episodes", tmp_path / "roto"
  source.mkdir()
  for index in range(2):
    np.savez_compressed(
      source / f"episode_{index:06d}.npz",
      **_trajectory(robot, [[0, 0, 0], [0.01, 0, 0]]),
    )
  assert (
    cli.main(
      [
        "build_roto",
        "--robot",
        str(config),
        "--input",
        str(source),
        "--output",
        str(output),
        "--nodes",
        "2",
        "--starts",
        "1",
        "--top-k",
        "1",
        "--max-iterations",
        "3",
      ]
    )
    == 0
  )
  assert len(list(output.glob("*.npz"))) == 2
  for path in output.glob("*.npz"):
    with np.load(path, allow_pickle=False) as archive:
      assert archive["qpos"].shape == (1, 2, 3)


@pytest.mark.parametrize(
  "input_basis, expected_xyz",
  [
    ("robot", [0.03, 0.02, 0.0]),
    ("pico", [-0.02, -0.03, 0.0]),
  ],
)
def test_cli_relative_input_basis_before_default_pose(
  tmp_path, input_basis, expected_xyz
):
  _, config = _robot(tmp_path)
  source, output = tmp_path / "relative.npz", tmp_path / "solved.npz"
  np.savez_compressed(
    source,
    eef_names=np.asarray(["hand"]),
    eef_poses=np.asarray([[[0, 0, 0, 1, 0, 0, 0]], [[0.03, 0.02, 0, 1, 0, 0, 0]]]),
    pose_mode=np.asarray("relative"),
    coordinate_frame=np.asarray("default_eef"),
    quaternion_order=np.asarray("wxyz"),
    fps=np.asarray(30.0),
  )
  assert (
    cli.main(
      [
        "build_roto",
        "--robot",
        str(config),
        "--input",
        str(source),
        "--input-basis",
        input_basis,
        "--output",
        str(output),
        "--starts",
        "1",
        "--top-k",
        "1",
        "--max-iterations",
        "15",
      ]
    )
    == 0
  )
  with np.load(output, allow_pickle=False) as data:
    np.testing.assert_allclose(data["target_eef_poses"][0, 0, :3], 0.0, atol=1e-12)
    np.testing.assert_allclose(
      data["target_eef_poses"][1, 0, :3], expected_xyz, atol=1e-12
    )
    info = json.loads(str(data["metadata_json"].item()))
    assert info["input_basis"] == input_basis
    assert ("input_basis_transform_json" in data) == (input_basis == "pico")


def test_cli_parser_and_alias():
  for name in ["build_roto", "build-roto"]:
    args = cli._parser().parse_args([name, "--robot", "r.json", "--input", "input.npz"])
    assert args.position_tolerance == 0.01
    assert args.orientation_tolerance_deg == 2.0
    assert args.library is None
    assert args.output is None
