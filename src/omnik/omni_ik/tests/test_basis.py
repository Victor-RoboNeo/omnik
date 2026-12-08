"""Fixed relative-input basis mapping before default-pose anchoring."""

import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from omnik.omni_ik.data.basis import PICO_TO_ROBOT, map_relative_basis


def trajectory(poses):
  return dict(eef_poses=np.asarray(poses, dtype=float),
              eef_names=np.array(["left", "right"]),
              pose_mode=np.asarray("relative"),
              coordinate_frame=np.asarray("default_eef"),
              quaternion_order=np.asarray("wxyz"))


class BasisTests(unittest.TestCase):
  def test_position_and_source_immutable(self):
    source = trajectory([[[1, 2, 3, 1, 0, 0, 0], [-4, 5, -6, 1, 0, 0, 0]]])
    before = source["eef_poses"].copy()
    mapped = map_relative_basis(source)
    np.testing.assert_array_equal(mapped["eef_poses"][..., :3], [[[-2, -1, -3], [-5, 4, 6]]])
    np.testing.assert_array_equal(source["eef_poses"], before)
    self.assertFalse(np.shares_memory(source["eef_poses"], mapped["eef_poses"]))

  def test_orientation_matches_rotation_matrix_conjugation(self):
    random = np.random.default_rng(3)
    rotations = Rotation.from_rotvec(random.normal(size=(20, 3)))
    q = rotations.as_quat()[:, [3, 0, 1, 2]]
    poses = np.zeros((10, 2, 7))
    poses[..., 3:] = q.reshape(10, 2, 4)
    mapped = map_relative_basis(trajectory(poses))["eef_poses"]
    actual = Rotation.from_quat(mapped[..., [4, 5, 6, 3]].reshape(-1, 4)).as_matrix()
    expected = PICO_TO_ROBOT @ rotations.as_matrix() @ PICO_TO_ROBOT.T
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    self.assertAlmostEqual(float(np.linalg.det(PICO_TO_ROBOT)), 1.0)

  def test_quaternion_sign_is_preserved(self):
    poses = np.zeros((1, 2, 7))
    poses[0, 0, 3:] = np.array([1, 2, 3, 4]) / np.sqrt(30)
    poses[0, 1, 3:] = -poses[0, 0, 3:]
    mapped = map_relative_basis(trajectory(poses))["eef_poses"]
    np.testing.assert_array_equal(mapped[0, 0, 3:], -mapped[0, 1, 3:])
    np.testing.assert_array_equal(mapped[0, 0, 3:], poses[0, 0, [3, 5, 4, 6]] * [1, -1, -1, -1])

  def test_idempotence_and_unconstrained_nan_blocks(self):
    source = trajectory([[[np.nan, np.nan, np.nan, 1, 0, 0, 0],
                          [1, 2, 3, np.nan, np.nan, np.nan, np.nan]]])
    once = map_relative_basis(source)
    twice = map_relative_basis(once)
    np.testing.assert_array_equal(once["eef_poses"], twice["eef_poses"])
    self.assertTrue(np.isnan(once["eef_poses"][0, 0, :3]).all())
    self.assertTrue(np.isnan(once["eef_poses"][0, 1, 3:]).all())
    marker = json.loads(once["input_basis_transform_json"].item())
    self.assertEqual(marker["matrix"], PICO_TO_ROBOT.tolist())
    self.assertEqual(marker["output_basis"], "robot")

  def test_absolute_world_and_robot_basis_pass_through(self):
    source = trajectory([[[1, 2, 3, 1, 0, 0, 0], [4, 5, 6, 1, 0, 0, 0]]])
    robot = map_relative_basis(source, input_basis="robot")
    np.testing.assert_array_equal(robot["eef_poses"], source["eef_poses"])
    self.assertNotIn("input_basis_transform_json", robot)
    source["pose_mode"], source["coordinate_frame"] = np.asarray("absolute"), np.asarray("world")
    absolute = map_relative_basis(source)
    np.testing.assert_array_equal(absolute["eef_poses"], source["eef_poses"])
    self.assertNotIn("input_basis_transform_json", absolute)

  def test_untagged_input_is_relative(self):
    source = {"eef_poses": np.array([[[1, 2, 3, 1, 0, 0, 0]]], dtype=float)}
    mapped = map_relative_basis(source)
    np.testing.assert_array_equal(mapped["eef_poses"][0, 0, :3], [-2, -1, -3])
    source["coordinate_frame"] = np.asarray("world")
    np.testing.assert_array_equal(map_relative_basis(source)["eef_poses"], source["eef_poses"])

  def test_relative_xyzw_and_unknown_transform_are_rejected(self):
    source = trajectory([[[1, 2, 3, 1, 0, 0, 0], [4, 5, 6, 1, 0, 0, 0]]])
    source["quaternion_order"] = np.asarray("xyzw")
    with self.assertRaisesRegex(ValueError, "wxyz"):
      map_relative_basis(source)
    source["quaternion_order"] = np.asarray("wxyz")
    source["input_basis_transform_json"] = np.asarray("{}")
    with self.assertRaisesRegex(ValueError, "supported"):
      map_relative_basis(source)


if __name__ == "__main__":
  unittest.main()
