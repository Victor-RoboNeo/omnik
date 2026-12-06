"""Finite-search, acceleration-choice, timestamp and quaternion contracts."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# The same test file works beside search.py in staging or inside the package.
_spec = importlib.util.spec_from_file_location(
  "omniik_fusion_search_under_test", Path(__file__).resolve().parents[1] / "data" / "search.py"
)
_search = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _search
_spec.loader.exec_module(_search)
resample_trajectory = _search.resample_trajectory
search_trajectories = _search.search_trajectories


class BranchRobot:
  eef_names = ["hand", "chest"]
  model = SimpleNamespace(nq=1, nv=1)
  neutral = np.array([1.0])
  active_dofs = np.array([0])
  fingerprint = "branches"
  config = {}
  scalar = {"joint": (0, 0, 0)}
  free_joint = None

  def difference(self, first, second):
    return np.asarray(second) - first

  def interpolate(self, first, second, alpha):
    return np.asarray(first) + alpha * self.difference(first, second)

  def valid(self, q):
    return (bool(np.isfinite(q).all() and np.max(np.abs(q)) <= 5), "joint_limit")

  def fk(self, q):
    return np.array(
      [[abs(q[0]), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]
    )

  def refine(self, seed, target, pmask, omask, **kwargs):
    q = np.asarray(seed).copy()
    if pmask[0]:
      if target[0, 0] < 0:
        return q, {"success": False, "reason": "unreachable"}
      q[0] = (-1 if q[0] < 0 else 1) * target[0, 0]
    return q, {"success": True}

  def qpos_from_joints(self, values, names, **kwargs):
    if names != ["joint"]:
      raise ValueError("Unknown joint names")
    return np.asarray(values).copy()


class Library:
  qpos = np.array([[1.0], [-1.0], [2.0], [-2.0]])

  def query(self, target, pmask, omask, k=16):
    return np.arange(min(k, len(self.qpos)))


def targets(values, *, time_s=None):
  poses = np.zeros((len(values), 1, 7))
  poses[:, 0, 0], poses[:, 0, 3] = values, 1
  return dict(
    eef_names=np.array(["hand"]),
    eef_poses=poses,
    pose_mode=np.asarray("absolute"),
    coordinate_frame=np.asarray("world"),
    time_s=np.arange(len(values), dtype=float) if time_s is None else time_s,
  )


class AccelerationRobot(BranchRobot):
  model = SimpleNamespace(nq=2, nv=2)
  neutral = np.array([0.0, 1.0])
  active_dofs = np.array([0, 1])
  fingerprint = "acceleration-branches"
  scalar = {"x": (0, 0, 0), "branch": (1, 1, 1)}

  def fk(self, q):
    result = super().fk(q)
    result[0, 0] = q[0]
    return result

  def valid(self, q):
    if abs(q[1]) < 0.15:
      return False, "branch_collision"
    return super().valid(q)

  def refine(self, seed, target, pmask, omask, **kwargs):
    x = target[0, 0]
    branch = -3 + x if seed[1] < 0 else 1 + max(0, x - 1)
    return np.array([x, branch]), {"success": True}


class RootRobot(BranchRobot):
  model = SimpleNamespace(nq=8, nv=7, jnt_qposadr=np.array([0, 7]))
  neutral = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
  scalar = {"joint": (1, 7, 6)}
  free_joint = 0
  fingerprint = "floating-root"

  def difference(self, first, second):
    yaw0, yaw1 = (
      2 * np.arctan2(first[6], first[3]),
      2 * np.arctan2(second[6], second[3]),
    )
    yaw = np.arctan2(np.sin(yaw1 - yaw0), np.cos(yaw1 - yaw0))
    return np.r_[second[:3] - first[:3], 0.0, 0.0, yaw, second[7] - first[7]]

  def interpolate(self, first, second, alpha):
    q = (1 - alpha) * np.asarray(first) + alpha * np.asarray(second)
    q[3:7] = _search._slerp(first[3:7], second[3:7], alpha)
    return q

  def fk(self, q):
    return np.stack([q[:7], np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])])


class SearchTests(unittest.TestCase):
  def test_returns_multiple_verified_branches_and_safe_numpy_fields(self):
    result = search_trajectories(
      BranchRobot(),
      targets([1, 1.1, 1.2]),
      Library(),
      top_k=2,
      candidates=2,
      retrieval_count=4,
    )
    self.assertEqual(result["qpos"].shape, (2, 3, 1))
    self.assertEqual({int(np.sign(path[0, 0])) for path in result["qpos"]}, {-1, 1})
    np.testing.assert_allclose(np.abs(result["qpos"][:, :, 0]), [[1, 1.1, 1.2]] * 2)
    np.testing.assert_allclose(result["path_cost"], [0.02, 0.02])
    metadata = json.loads(str(result["metadata_json"]))
    self.assertFalse(metadata["exhaustive_ik_solutions"])
    self.assertFalse(metadata["dynamic_balance_certified"])
    self.assertEqual(result["interval_qvel"].shape, (2, 2, 1))
    with tempfile.TemporaryDirectory() as directory:
      output = Path(directory) / "paths.npz"
      np.savez_compressed(output, **result)
      with np.load(output, allow_pickle=False) as saved:
        for key in saved.files:
          self.assertNotEqual(saved[key].dtype.kind, "O")

  def test_acceleration_limit_changes_selected_branch_during_search(self):
    robot = AccelerationRobot()
    library = Library()
    library.qpos = np.array([[0.0, 1.0], [0.0, -3.0]])
    trajectory = targets([0, 1, 2])
    first_order = search_trajectories(
      robot,
      trajectory,
      library,
      top_k=1,
      candidates=2,
      retrieval_count=2,
      acceleration_weight=0,
    )
    np.testing.assert_array_equal(first_order["qpos"][0, :, 1], [1, 1, 2])
    constrained = search_trajectories(
      robot,
      trajectory,
      library,
      top_k=1,
      candidates=2,
      retrieval_count=2,
      max_acceleration=0.5,
    )
    np.testing.assert_array_equal(constrained["qpos"][0, :, 1], [-3, -2, -1])
    self.assertTrue(np.all(np.abs(constrained["qacc"]) <= 0.5 + 1e-10))
    self.assertGreater(
      json.loads(str(constrained["metadata_json"]))["diagnostics"]["rejected_edges"][
        "acceleration_limit"
      ],
      0,
    )

  def test_second_order_cost_prefers_smooth_branch_without_hard_limit(self):
    library = Library()
    library.qpos = np.array([[0.0, 1.0], [0.0, -3.0]])
    result = search_trajectories(
      AccelerationRobot(),
      targets([0, 1, 2]),
      library,
      top_k=1,
      candidates=2,
      retrieval_count=2,
      acceleration_weight=10,
    )
    np.testing.assert_array_equal(result["qpos"][0, :, 1], [-3, -2, -1])

  def test_fixed_30hz_never_appends_short_terminal_interval(self):
    trajectory = dict(
      joint_names=np.array(["joint"]),
      joint_pos=np.array([[0.0], [0.11]]),
      time_s=np.array([5.0, 5.11]),
    )
    result = resample_trajectory(BranchRobot(), trajectory)
    np.testing.assert_allclose(result["time_s"], np.arange(4) / 30)
    np.testing.assert_allclose(np.diff(result["time_s"]), 1 / 30, atol=1e-15)
    np.testing.assert_allclose(result["joint_pos"][:, 0], np.arange(4) / 30)
    metadata = json.loads(str(result["resampling_metadata_json"]))
    self.assertAlmostEqual(metadata["truncated_tail_s"], 0.01)
    self.assertEqual(metadata["source_start_time_s"], 5.0)

  def test_fractional_fps_grid_boundary_and_short_clips(self):
    robot = BranchRobot()
    result = resample_trajectory(
      robot, targets([1, 1.1], time_s=[0, 10 / 29.97]), fps=29.97
    )
    self.assertEqual(len(result["time_s"]), 11)
    np.testing.assert_allclose(np.diff(result["time_s"]), 1 / 29.97)
    short = resample_trajectory(robot, targets([1, 1.01], time_s=[0, 0.01]), fps=30)
    self.assertEqual(len(short["time_s"]), 1)
    self.assertAlmostEqual(
      json.loads(str(short["resampling_metadata_json"]))["truncated_tail_s"], 0.01
    )
    with self.assertRaisesRegex(ValueError, "max_frames"):
      resample_trajectory(robot, targets([1, 2], time_s=[0, 100]), max_frames=100)

  def test_partial_constraints_do_not_interpolate_across_nan_switch(self):
    trajectory = targets([1, 2, 3], time_s=[0, 0.1, 0.2])
    trajectory["eef_poses"][1, 0, :3] = np.nan
    result = resample_trajectory(BranchRobot(), trajectory, fps=20)
    self.assertTrue(np.isfinite(result["eef_poses"][[0, 4], 0, :3]).all())
    self.assertTrue(np.isnan(result["eef_poses"][1:4, 0, :3]).all())
    self.assertTrue(result["orientation_constraint_mask"][:, 0].all())

  def test_eef_quaternion_shortest_arc_and_sign_equivalence(self):
    trajectory = targets([1, 1], time_s=[0, 0.1])
    theta = np.deg2rad([170, -170])
    trajectory["eef_poses"][:, 0, 3:] = np.column_stack(
      [np.cos(theta / 2), np.zeros(2), np.zeros(2), np.sin(theta / 2)]
    )
    result = resample_trajectory(BranchRobot(), trajectory, fps=20)
    self.assertAlmostEqual(abs(result["eef_poses"][1, 0, 6]), 1.0)
    trajectory["eef_poses"][1, 0, 3:] *= -1
    equivalent = resample_trajectory(BranchRobot(), trajectory, fps=20)
    np.testing.assert_allclose(result["eef_poses"][1], equivalent["eef_poses"][1])

  def test_floating_root_manifold_interpolation_and_nv_rates(self):
    robot = RootRobot()
    path = np.repeat(robot.neutral[None], 2, axis=0)
    theta = np.deg2rad([170, -170])
    path[:, 3], path[:, 6] = np.cos(theta / 2), np.sin(theta / 2)
    sampled = resample_trajectory(
      robot, dict(qpos=path, time_s=np.array([0.0, 2 / 30]))
    )
    self.assertAlmostEqual(abs(sampled["qpos"][1, 6]), 1.0)
    result = search_trajectories(robot, sampled, top_k=1)
    self.assertEqual(result["qvel"].shape, (1, 3, 7))
    np.testing.assert_allclose(
      result["interval_qvel"][0, :, 5], np.deg2rad(20) / (2 / 30)
    )
    np.testing.assert_allclose(result["qvel"][0, 0], result["interval_qvel"][0, 0])
    self.assertAlmostEqual(float(result["fps"]), 30)
    self.assertEqual(result["root_quat_w"].shape, (1, 3, 4))

  def test_budget_exhaustion_never_returns_partial_fake_path(self):
    with self.assertRaises(_search.SearchBudgetExceeded) as caught:
      search_trajectories(
        BranchRobot(),
        targets([1, 1.1]),
        Library(),
        top_k=1,
        candidates=2,
        retrieval_count=4,
        max_edge_evaluations=1,
      )
    self.assertEqual(caught.exception.diagnostics["edge_evaluations"], 1)

  def test_unreachable_target_and_invalid_time_fail_explicitly(self):
    with self.assertRaises(_search.TrajectorySearchError):
      search_trajectories(BranchRobot(), targets([-1]), Library(), top_k=1)
    with self.assertRaisesRegex(ValueError, "strictly increasing"):
      resample_trajectory(BranchRobot(), targets([1, 2], time_s=[0, 0]))
    with self.assertRaisesRegex(ValueError, "finite positive"):
      resample_trajectory(BranchRobot(), targets([1]), fps=np.inf)

  def test_nonuniform_clock_uses_real_intervals_and_is_marked(self):
    result = search_trajectories(
      BranchRobot(),
      dict(qpos=np.array([[0.0], [1.0], [2.0]]), time_s=[0.0, 0.5, 2.0]),
      top_k=1,
      max_velocity=2.01,
    )
    np.testing.assert_allclose(result["interval_qvel"][0, :, 0], [2.0, 2 / 3])
    self.assertTrue(np.isnan(result["fps"]))
    self.assertFalse(json.loads(str(result["metadata_json"]))["uniform_sampling"])
    with self.assertRaises(_search.TrajectorySearchError):
      search_trajectories(
        BranchRobot(),
        dict(qpos=np.array([[0.0], [1.0]]), time_s=[0, 0.1]),
        top_k=1,
        max_velocity=1,
      )

  def test_initial_configuration_is_a_hard_anchor(self):
    result = search_trajectories(
      BranchRobot(),
      targets([1, 1.1]),
      Library(),
      top_k=4,
      initial_qpos=np.array([-1.0]),
    )
    np.testing.assert_array_equal(result["qpos"][:, 0], [[-1.0]])
    self.assertTrue(
      json.loads(str(result["metadata_json"]))["returned_fewer_than_requested"]
    )
    with self.assertRaisesRegex(ValueError, "frame zero"):
      search_trajectories(
        BranchRobot(), targets([1]), Library(), initial_qpos=np.array([0.5])
      )

  def test_empty_constraint_frame_is_kept_as_finite_hold_candidates(self):
    trajectory = targets([1, 1, 1.1])
    trajectory["eef_poses"][1] = np.nan
    result = search_trajectories(
      BranchRobot(), trajectory, Library(), top_k=2, candidates=2, retrieval_count=4
    )
    self.assertEqual(len(result["qpos"]), 2)
    self.assertTrue(np.isnan(result["position_error_m"][:, 1]).all())

  def test_model_fingerprint_mismatch_is_rejected(self):
    trajectory = targets([1])
    trajectory["model_fingerprint"] = np.array("another robot")
    with self.assertRaisesRegex(ValueError, "fingerprint"):
      resample_trajectory(BranchRobot(), trajectory)

  @unittest.skipUnless(
    importlib.util.find_spec("mujoco"), "MuJoCo is not installed locally"
  )
  def test_real_mujoco_floating_root_difference_has_nv_coordinates(self):
    from omnik.ik_gen.kinematics import RobotModel

    xml = """<mujoco><worldbody><body name="base"><freejoint name="root"/>
      <geom type="sphere" size=".1" mass="1"/><site name="hand" pos="0 0 .2"/>
      <body name="link" pos="0 0 .2"><joint name="joint" range="-90 90"/>
      <geom type="sphere" size=".05" mass=".1"/></body>
      </body></worldbody></mujoco>"""
    with tempfile.TemporaryDirectory() as directory:
      model_path = Path(directory) / "root.xml"
      model_path.write_text(xml)
      robot = RobotModel(
        dict(
          model_path=str(model_path),
          end_effectors={"hand": "hand"},
          active_joints=["joint"],
          collision_check=False,
          free_base=dict(
            joint="root",
            position_lower=[-1, -1, 0],
            position_upper=[1, 1, 0],
            yaw_range=[-np.pi, np.pi],
          ),
        )
      )
      q = np.repeat(robot.neutral[None], 2, axis=0)
      theta = np.deg2rad([170, -170])
      q[:, 3], q[:, 6] = np.cos(theta / 2), np.sin(theta / 2)
      result = search_trajectories(
        robot, resample_trajectory(robot, dict(qpos=q, time_s=[0, 2 / 30])), top_k=1
      )
      self.assertEqual(result["interval_qvel"].shape, (1, 2, 7))
      np.testing.assert_allclose(
        result["interval_qvel"][0, :, 5], np.deg2rad(20) / (2 / 30)
      )


if __name__ == "__main__":
  unittest.main()
