"""Fixed absolute goals, complete outputs and failure contracts for build_goal."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from omnik.ik_gen import ConfigurationLibrary, RobotModel
from omnik.ik_gen.kinematics import rotation, wxyz
from omnik.omni_ik.data.goal import build_goal
from omnik.omni_ik.data.search import (
  SearchBudgetExceeded,
  TrajectorySearchError,
  resample_trajectory,
)


class BuildGoalTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.directory = tempfile.TemporaryDirectory()
    cls.root = Path(cls.directory.name)
    model = cls.root / "planar_hands.xml"
    bodies = []
    for hand, y in (("left", 0.4), ("right", -0.4)):
      bodies.append(f"""
        <body name="{hand}" pos="0 {y} 0">
          <joint name="{hand}_a" type="slide" axis="1 0 0" range="-1 1"/>
          <geom type="sphere" size="0.02" mass="1"/>
          <body name="{hand}_second">
            <joint name="{hand}_b" type="slide" axis="1 0 0" range="-1 1"/>
            <geom type="sphere" size="0.02" mass="1"/>
            <body name="{hand}_planar">
              <joint name="{hand}_y" type="slide" axis="0 1 0" range="-1 1"/>
              <geom type="sphere" size="0.02" mass="1"/>
              <body name="{hand}_rotating">
                <joint name="{hand}_yaw" type="hinge" axis="0 0 1" range="-3 3"/>
                <geom type="sphere" size="0.02" mass="1"/>
                <site name="{hand}_tcp"/>
              </body>
            </body>
          </body>
        </body>""")
    model.write_text(
      '<mujoco><compiler angle="radian"/><worldbody>'
      + "".join(bodies)
      + """<body name="auxiliary" pos="0 0 1">
        <joint name="aux" type="slide" axis="0 0 1" range="-0.5 0.5"/>
        <geom type="sphere" size="0.02" mass="1"/>
      </body></worldbody></mujoco>"""
    )
    cls.config = {
      "model_path": str(model),
      "active_joints": [
        f"{hand}_{joint}"
        for hand in ("left", "right")
        for joint in ("a", "b", "y", "yaw")
      ],
      "locked_joints": {"aux": 0.17},
      "end_effectors": {
        "left": {"site": "left_tcp"},
        "right": {"site": "right_tcp"},
      },
      "collision_check": False,
    }
    cls.robot = RobotModel(cls.config)
    qpos = np.repeat(cls.robot.neutral[None], 4, axis=0)
    for hand, sign in (("left", 1), ("right", -1)):
      for joint, endpoint in (("a", 0.036), ("y", 0.012), ("yaw", 0.06)):
        qpos[:, cls.robot.scalar[f"{hand}_{joint}"][1]] = sign * np.linspace(
          0.0, endpoint, len(qpos)
        )
    cls.target = np.asarray([cls.robot.fk(q) for q in qpos])
    cls.trajectory = {
      "time_s": np.arange(len(qpos)) / 30,
      "eef_names": np.asarray(cls.robot.eef_names),
      "eef_poses": cls.target,
      "pose_mode": np.asarray("absolute"),
      "coordinate_frame": np.asarray("world"),
      "quaternion_order": np.asarray("wxyz"),
    }
    cls.options = dict(
      candidates=4,
      top_k=2,
      attempts_per_frame=8,
      passes=2,
      retry_rounds=0,
      ik_iterations=80,
      position_radius=0.0,
      orientation_radius=0.0,
      position_tolerance=0.003,
      orientation_tolerance=np.deg2rad(1),
      input_basis="robot",
      seed=31,
    )
    cls.result, cls.atlas = build_goal(cls.robot, cls.trajectory, **cls.options)

  @classmethod
  def tearDownClass(cls):
    cls.directory.cleanup()

  def assert_fixed_goals(self, result, target):
    np.testing.assert_allclose(result["target_eef_poses"], target, atol=1e-12)
    self.assertLessEqual(
      np.nanmax(result["position_error_m"]),
      self.options["position_tolerance"] + 1e-10,
    )
    self.assertLessEqual(
      np.nanmax(result["orientation_error_rad"]),
      self.options["orientation_tolerance"] + 1e-10,
    )
    for path, saved_poses in zip(result["qpos"], result["eef_poses"], strict=True):
      np.testing.assert_allclose(
        np.asarray([self.robot.fk(q) for q in path]), saved_poses, atol=1e-12
      )

  def test_paths_and_atlas_track_fixed_absolute_goals(self):
    result, atlas = self.result, self.atlas
    self.assertEqual(result["qpos"].shape[1:], (4, self.robot.model.nq))
    self.assertGreaterEqual(len(result["qpos"]), 1)
    self.assertLessEqual(len(result["qpos"]), self.options["top_k"])
    self.assert_fixed_goals(result, self.target)
    np.testing.assert_allclose(atlas["target_eef_poses"], self.target)
    counts = atlas["candidate_counts"]
    self.assertTrue(np.all((counts >= 1) & (counts <= self.options["candidates"])))
    np.testing.assert_array_equal(atlas["frame_offsets"], np.r_[0, np.cumsum(counts)])
    np.testing.assert_array_equal(
      np.bincount(atlas["frame_index"], minlength=4), counts
    )
    for parent, child in zip(atlas["edge_parent"], atlas["edge_child"], strict=True):
      self.assertEqual(atlas["frame_index"][child], atlas["frame_index"][parent] + 1)
    address = self.robot.scalar["aux"][1]
    np.testing.assert_allclose(result["qpos"][..., address], 0.17)
    np.testing.assert_allclose(atlas["qpos"][..., address], 0.17)
    self.assertEqual(
      result["qvel"].shape, (len(result["qpos"]), 4, self.robot.model.nv)
    )
    self.assertEqual(
      result["interval_qvel"].shape, (len(result["qpos"]), 3, self.robot.model.nv)
    )
    info = json.loads(str(result["metadata_json"].item()))
    self.assertTrue(info["finite_graph_global_optimum_certified"])
    self.assertFalse(info["continuous_global_optimum_certified"])

  def relative_trajectory(self):
    deltas = np.zeros((3, 2, 7))
    deltas[..., 3] = 1.0
    deltas[:, :, 0] = [[0.02, -0.02], [0.015, -0.01], [0.01, -0.012]]
    angles = np.asarray([[0.25, -0.2], [-0.1, 0.05], [0.05, -0.02]])
    deltas[..., 3:] = wxyz(
      Rotation.from_rotvec(
        np.stack(
          [np.zeros_like(angles), np.zeros_like(angles), angles], axis=-1
        ).reshape(-1, 3)
      )
    ).reshape(3, 2, 4)
    expected = []
    current = self.robot.fk(self.robot.neutral).copy()
    for delta in deltas:
      for hand in range(2):
        previous = rotation(current[hand, 3:])
        current[hand, :3] += previous.apply(delta[hand, :3])
        current[hand, 3:] = wxyz(previous * rotation(delta[hand, 3:]))
      expected.append(current.copy())
    return dict(
      time_s=np.arange(3) / 15,
      eef_names=np.asarray(self.robot.eef_names),
      eef_poses=deltas,
      pose_mode=np.asarray("relative"),
      coordinate_frame=np.asarray("default_eef"),
      quaternion_order=np.asarray("wxyz"),
    ), np.asarray(expected)

  def test_relative_first_delta_and_noncommuting_motion_are_preserved(self):
    trajectory, expected = self.relative_trajectory()
    result, _ = build_goal(self.robot, trajectory, **self.options)
    self.assert_fixed_goals(result, expected)
    self.assertGreater(
      np.max(np.abs(expected[0] - self.robot.fk(self.robot.neutral))), 0.01
    )
    np.testing.assert_array_equal(trajectory["pose_mode"], np.asarray("relative"))

  def test_resampling_integrates_relative_deltas_before_interpolation(self):
    trajectory, expected = self.relative_trajectory()
    sampled = resample_trajectory(self.robot, trajectory, fps=30)
    result, _ = build_goal(self.robot, sampled, **self.options)
    np.testing.assert_allclose(result["target_eef_poses"][::2], expected, atol=1e-12)
    np.testing.assert_allclose(
      result["target_eef_poses"][1, :, :3],
      (expected[0, :, :3] + expected[1, :, :3]) / 2,
      atol=1e-12,
    )

  def test_explicit_start_must_satisfy_the_first_fixed_goal(self):
    trajectory, _ = self.relative_trajectory()
    with self.assertRaises(ValueError):
      build_goal(
        self.robot, trajectory, initial_qpos=self.robot.neutral.copy(), **self.options
      )
    result, _ = build_goal(
      self.robot,
      self.trajectory,
      initial_qpos=self.robot.neutral.copy(),
      **self.options,
    )
    np.testing.assert_allclose(
      result["qpos"][:, 0],
      np.repeat(self.robot.neutral[None], len(result["qpos"]), axis=0),
    )

  def test_missing_constraints_stay_missing(self):
    poses = self.target.copy()
    poses[:, 1] = np.nan
    result, _ = build_goal(
      self.robot, dict(self.trajectory, eef_poses=poses), **self.options
    )
    np.testing.assert_array_equal(result["position_constraint_mask"][:, 1], False)
    np.testing.assert_array_equal(result["orientation_constraint_mask"][:, 1], False)
    self.assertTrue(np.isnan(result["position_error_m"][:, :, 1]).all())
    self.assertTrue(np.isnan(result["orientation_error_rad"][:, :, 1]).all())

  def test_seed_is_deterministic_and_npz_is_pickle_free(self):
    result, atlas = build_goal(self.robot, self.trajectory, **self.options)
    for key in ("qpos", "qvel", "path_cost"):
      np.testing.assert_allclose(result[key], self.result[key])
    for key in ("qpos", "frame_offsets", "edge_parent", "edge_child"):
      np.testing.assert_array_equal(atlas[key], self.atlas[key])
    for name, data in (("paths", result), ("atlas", atlas)):
      file = self.root / f"{name}.npz"
      np.savez_compressed(file, **data)
      with np.load(file, allow_pickle=False) as archive:
        for key in archive.files:
          self.assertNotEqual(archive[key].dtype.kind, "O")
        json.loads(str(archive["metadata_json"].item()))

  def test_joint_inputs_are_hints_and_cannot_replace_fixed_eef_goals(self):
    hints = np.repeat(self.robot.neutral[None], len(self.target), axis=0)
    result, _ = build_goal(
      self.robot, dict(self.trajectory, qpos=hints), **self.options
    )
    self.assert_fixed_goals(result, self.target)
    self.assertGreater(np.max(np.abs(result["qpos"][0, -1] - hints[-1])), 0.005)

  def test_saved_atlas_can_be_reused_as_a_configuration_library(self):
    file = self.root / "reusable_atlas.npz"
    np.savez_compressed(file, **self.atlas)
    library = ConfigurationLibrary.load(file, self.robot)
    np.testing.assert_array_equal(library.qpos, self.atlas["qpos"])
    rows = library.query(self.target[0], np.ones(2, bool), np.ones(2, bool), k=2)
    self.assertGreaterEqual(len(rows), 1)

  def test_unreachable_fixed_target_never_returns_a_partial_path(self):
    target = self.target.copy()
    target[2:, 0, 0] += 10.0
    with self.assertRaises(TrajectorySearchError):
      build_goal(self.robot, dict(self.trajectory, eef_poses=target), **self.options)

  def test_budget_exhaustion_has_no_success_certificate(self):
    with self.assertRaises(SearchBudgetExceeded):
      build_goal(self.robot, self.trajectory, max_edge_evaluations=1, **self.options)

  def test_velocity_limits_are_checked_on_all_returned_edges(self):
    with self.assertRaises(TrajectorySearchError):
      build_goal(self.robot, self.trajectory, max_velocity=0.001, **self.options)


if __name__ == "__main__":
  unittest.main()
