"""EEF trajectory inputs preserve masks, timing and independent IK branches."""

import unittest

import numpy as np

from omnik.omni_ik.data.trajectory import (
  dataset_trajectory_windows,
  encode_eef_targets,
  trajectory_window,
)


def _poses():
  target = np.zeros((3, 2, 7), dtype=np.float64)
  target[..., :3] = np.arange(18).reshape(3, 2, 3) / 10
  target[..., 3:] = np.array([0.8, 0.2, -0.4, 0.4])
  return target


def _dataset():
  # eef_target is already the next-frame command target, not the current EEF.
  # Rows are deliberately shuffled. Source A/candidate 0 has a gap at index 2.
  rows = [
    ("A", 0, 1, 11),
    ("A", 1, 0, 100),
    ("B", 0, 0, 200),
    ("A", 0, 0, 10),
    ("A", 1, 1, 101),
    ("A", 0, 3, 13),
    ("B", 0, 1, 201),
    ("A", 0, 4, 14),
  ]
  return {
    "clip_id": np.asarray([row[0] for row in rows]),
    "candidate_id": np.asarray([row[1] for row in rows]),
    "transition_index": np.asarray([row[2] for row in rows]),
    "eef_target": np.asarray([[row[3], -row[3]] for row in rows], np.float32),
  }


class EEFEncodingTests(unittest.TestCase):
  def test_quaternion_sign_does_not_change_features(self):
    target = _poses()
    negative = target.copy()
    negative[..., 3:] *= -1
    encoded = encode_eef_targets(target)
    self.assertEqual(encoded.shape, (3, 22))
    self.assertEqual(encoded.dtype, np.float32)
    np.testing.assert_allclose(encoded, encode_eef_targets(negative), atol=1e-7)

  def test_explicit_masks_zero_payload_and_preserve_constraint_bits(self):
    target = _poses()
    pmask = np.array([[True, False], [False, True], [True, True]])
    omask = np.array([[False, True], [True, False], [True, True]])
    target[0, 1, :3] = [np.nan, np.inf, 123]
    target[1, 0, :3] = 99  # Finite but unconstrained coordinates are also hidden.
    target[0, 0, 3:] = 0  # An unconstrained orientation need not be a quaternion.
    target[1, 1, 3:] = np.nan
    encoded = encode_eef_targets(target, pmask, omask).reshape(3, 2, 11)
    np.testing.assert_array_equal(encoded[..., 9], pmask)
    np.testing.assert_array_equal(encoded[..., 10], omask)
    np.testing.assert_array_equal(encoded[..., :3][~pmask], 0)
    np.testing.assert_array_equal(encoded[..., 3:9][~omask], 0)
    np.testing.assert_allclose(
      encoded[..., :3][pmask], target[..., :3][pmask], atol=1e-7
    )
    self.assertTrue(np.isfinite(encoded).all())

  def test_implicit_masks_disable_nonfinite_blocks(self):
    target = _poses()
    target[1, 0, 0] = np.nan
    target[2, 1, 4] = np.nan
    encoded = encode_eef_targets(target).reshape(3, 2, 11)
    np.testing.assert_array_equal(encoded[1, 0, :3], 0)
    np.testing.assert_array_equal(encoded[2, 1, 3:9], 0)
    np.testing.assert_array_equal(encoded[1, 0, 9:], [0, 1])
    np.testing.assert_array_equal(encoded[2, 1, 9:], [1, 0])
    self.assertTrue(np.isfinite(encoded).all())

  def test_constrained_zero_quaternion_is_rejected(self):
    target = _poses()
    target[0, 0, 3:] = 0
    with self.assertRaisesRegex(ValueError, "quaternion"):
      encode_eef_targets(target)


class TrajectoryWindowTests(unittest.TestCase):
  def test_end_padding_repeats_last_known_target_with_zero_validity(self):
    targets = np.arange(20, dtype=np.float32).reshape(5, 4)
    window, mask = trajectory_window(targets, start=3, length=4)
    np.testing.assert_array_equal(window, targets[[3, 4, 4, 4]])
    np.testing.assert_array_equal(mask, [1, 1, 0, 0])
    self.assertEqual(window.dtype, np.float32)
    self.assertEqual(mask.dtype, np.float32)
    # The supplied first command is used immediately, with no extra frame shift.
    np.testing.assert_array_equal(window[0], targets[3])

  def test_single_frame_target_has_only_one_available_sample(self):
    targets = np.array([[0.2, -0.5, 1.0]], dtype=np.float32)
    window, mask = trajectory_window(targets, start=0, length=5)
    np.testing.assert_array_equal(window, np.repeat(targets, 5, axis=0))
    np.testing.assert_array_equal(mask, [1, 0, 0, 0, 0])

  def test_window_does_not_alias_caller_trajectory(self):
    targets = np.array([[1.0], [2.0]], dtype=np.float32)
    window, _ = trajectory_window(targets, start=0, length=2)
    window[0, 0] = 99
    np.testing.assert_array_equal(targets, [[1.0], [2.0]])


class DatasetTrajectoryWindowTests(unittest.TestCase):
  def test_sources_and_joint_branches_remain_separate(self):
    data = _dataset()
    windows, masks = dataset_trajectory_windows(data, length=4)
    # A/1 and B/0 use their own continuations, despite sharing frame indices.
    np.testing.assert_array_equal(windows[1, :, 0], [100, 101, 101, 101])
    np.testing.assert_array_equal(windows[2, :, 0], [200, 201, 201, 201])
    np.testing.assert_array_equal(masks[[1, 2]], [[1, 1, 0, 0]] * 2)
    # eef_target rows are already next-frame targets: do not shift a second time.
    np.testing.assert_array_equal(windows[:, 0], data["eef_target"])
    self.assertEqual(windows.shape, (8, 4, 2))
    self.assertEqual(masks.dtype, np.float32)

  def test_temporal_gap_stops_preview_even_if_later_rows_exist(self):
    data = _dataset()
    windows, masks = dataset_trajectory_windows(data, length=5)
    np.testing.assert_array_equal(windows[3, :, 0], [10, 11, 11, 11, 11])
    np.testing.assert_array_equal(masks[3], [1, 1, 0, 0, 0])
    # A later contiguous segment remains available from its own starting frame.
    np.testing.assert_array_equal(windows[5, :, 0], [13, 14, 14, 14, 14])
    np.testing.assert_array_equal(masks[5], [1, 1, 0, 0, 0])

  def test_result_is_independent_of_dataset_row_order(self):
    data = _dataset()
    windows, masks = dataset_trajectory_windows(data, length=4)
    permutation = np.array([7, 3, 5, 1, 6, 0, 2, 4])
    shuffled = {name: values[permutation] for name, values in data.items()}
    shuffled_windows, shuffled_masks = dataset_trajectory_windows(shuffled, length=4)
    np.testing.assert_array_equal(shuffled_windows, windows[permutation])
    np.testing.assert_array_equal(shuffled_masks, masks[permutation])

  def test_duplicate_source_candidate_frame_is_rejected(self):
    data = _dataset()
    duplicate = {
      name: np.concatenate([values, values[:1]], axis=0)
      for name, values in data.items()
    }
    with self.assertRaisesRegex(ValueError, "Duplicate"):
      dataset_trajectory_windows(duplicate, length=4)


if __name__ == "__main__":
  unittest.main()
