"""Figure and trajectory-selection tests. They do not need the T1 asset."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from omnik.visualize.load import load_joint_paths, parse_indices, to_body_frame
from omnik.visualize.plot import (
  plot_joint_histograms,
  plot_joint_paths,
  plot_trajectory_motion,
  plot_wrist_cloud,
  write_index,
)
from omnik.visualize.render import map_named_qpos, playback_counts, yaw_wxyz


class _Sample:
  def __init__(self):
    self.shown = 20
    self.kept = 20
    self.wrist_positions = {
      "left_wrist": np.column_stack(
        [np.linspace(-0.2, 0.2, 20), np.full(20, 0.3), np.full(20, 1.0)]
      ),
      "right_wrist": np.column_stack(
        [np.linspace(-0.2, 0.2, 20), np.full(20, -0.3), np.full(20, 1.0)]
      ),
    }


class _Home:
  def __init__(self):
    self.chains = {
      "torso": np.array([[0.0, 0.0, 0.2], [0.0, 0.0, 1.0]]),
      "left_arm": np.array([[0.0, 0.2, 1.0], [0.3, 0.3, 1.0]]),
      "right_arm": np.array([[0.0, -0.2, 1.0], [0.3, -0.3, 1.0]]),
    }
    self.wrist_positions = {
      "left_wrist": self.chains["left_arm"][-1],
      "right_wrist": self.chains["right_arm"][-1],
    }
    self.joint_pos = np.array([0.0, 0.0])


class _Motion:
  def __init__(self):
    self.label = "demo"
    self.time_s = np.linspace(0.0, 0.3, 4)
    left = np.column_stack(
      [np.linspace(0.2, 0.5, 4), np.full(4, 0.3), np.linspace(1.0, 1.2, 4)]
    )
    right = left.copy()
    right[:, 1] *= -1
    self.wrists = {"left_wrist": left, "right_wrist": right}
    self.chains = {
      "torso": np.repeat(np.array([[[0.0, 0.0, 0.2], [0.0, 0.0, 1.0]]]), 4, axis=0),
      "left_arm": np.stack([np.repeat([[0.0, 0.2, 1.0]], 4, axis=0), left], axis=1),
      "right_arm": np.stack([np.repeat([[0.0, -0.2, 1.0]], 4, axis=0), right], axis=1),
    }


class _Path:
  def __init__(self, label, slope):
    self.label = label
    self.time_s = np.linspace(0.0, 1.0, 8)
    self.joint_names = ("astribot_arm_left_joint_1", "astribot_arm_right_joint_1")
    self.joint_pos = np.column_stack([slope * self.time_s, -slope * self.time_s])


class VisualizeTests(unittest.TestCase):
  def test_parse_indices_rejects_an_unknown_path(self):
    self.assertEqual(parse_indices("0,2", 4), [0, 2])
    with self.assertRaises(ValueError):
      parse_indices("4", 4)

  def test_candidate_file_selects_requested_paths(self):
    names = np.array(["astribot_arm_left_joint_1", "astribot_arm_right_joint_1"])
    joint_pos = np.arange(3 * 5 * 2, dtype=np.float64).reshape(3, 5, 2)
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "candidates.npz"
      np.savez(path, joint_pos=joint_pos, joint_names=names, fps=np.float64(10.0))
      selected = load_joint_paths(path, indices="2,0", joints=tuple(names))
    self.assertEqual(
      [item.label for item in selected], ["candidates#2", "candidates#0"]
    )
    np.testing.assert_allclose(selected[0].joint_pos, joint_pos[2])
    np.testing.assert_allclose(selected[0].stored_pos, joint_pos[2])
    np.testing.assert_allclose(selected[0].time_s, np.arange(5) / 10.0)

  def test_body_frame_removes_chassis_yaw(self):
    world = np.array([[1.0, 1.0, 2.0]])
    body = to_body_frame(world, x=1.0, y=0.0, yaw=np.pi / 2)
    np.testing.assert_allclose(body, [[1.0, 0.0, 2.0]], atol=1e-12)

  def test_figures_write_pngs(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      cloud = plot_wrist_cloud(_Sample(), root / "wrists.png", home=_Home())
      hist = plot_joint_histograms(
        ["astribot_arm_left_joint_1"],
        np.linspace(-1, 1, 30)[:, None],
        root / "library_joints.png",
        title="joints",
        home=np.array([0.25]),
      )
      curves = plot_joint_paths(
        [_Path("a", 0.2), _Path("b", -0.4)],
        root / "trajectory_joints.png",
        title="paths",
        home=np.array([0.0, 0.1]),
      )
      motion = plot_trajectory_motion(
        [_Motion()],
        root / "trajectory_motion.png",
        home=_Home(),
        title="motion",
      )
      for image in (cloud, hist, curves, motion):
        self.assertTrue(image.is_file())
        self.assertGreater(image.stat().st_size, 1000)

  def test_chassis_maps_onto_the_free_joint(self):
    neutral = np.array([0.0, 0.0, 0.095, 1.0, 0.0, 0.0, 0.0, 0.2])
    addresses = {
      "chassis_free": (0, 7),
      "astribot_arm_left_joint_1": (7, 1),
    }
    names = (
      "astribot_chassis_x",
      "astribot_chassis_y",
      "astribot_chassis_zrot",
      "astribot_arm_left_joint_1",
    )
    values = np.array([[0.4, -0.2, np.pi / 2, 1.1]])
    qpos = map_named_qpos(neutral, addresses, names, values)
    np.testing.assert_allclose(qpos[0, :3], [0.4, -0.2, 0.095])
    np.testing.assert_allclose(qpos[0, 3:7], yaw_wxyz(np.pi / 2))
    self.assertAlmostEqual(qpos[0, 7], 1.1)

  def test_scalar_chassis_is_written_directly(self):
    names = (
      "astribot_chassis_x",
      "astribot_chassis_y",
      "astribot_chassis_zrot",
    )
    addresses = {name: (index, 1) for index, name in enumerate(names)}
    values = np.array([[0.3, -0.1, 0.5]])
    qpos = map_named_qpos(np.zeros(3), addresses, names, values)
    np.testing.assert_allclose(qpos, values)

  def test_short_clip_is_stretched_without_changing_the_frame_count_ratio(self):
    counts = playback_counts(
      np.array([0.0, 0.1, 0.2]), output_fps=10.0, min_duration=1.2
    )
    np.testing.assert_array_equal(counts, [4, 4, 4])

  def test_index_embeds_a_video(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      video = root / "clip.mp4"
      video.write_bytes(b"not a real video")
      index = write_index(root, [video], "playback")
      text = index.read_text(encoding="utf-8")
    self.assertIn("<video ", text)
    self.assertIn("clip.mp4", text)


if __name__ == "__main__":
  unittest.main()
