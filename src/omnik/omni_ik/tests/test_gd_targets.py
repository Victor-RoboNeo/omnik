"""Recorded local increments must be integrated before fixed-rate sampling."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from omnik.ik_gen import RobotModel
from omnik.omni_ik.data.gd.config import GDConfig
from omnik.omni_ik.data.gd.targets import prepare_episode
from omnik.omni_ik.data.io import metadata


@pytest.fixture
def target_robot(tmp_path):
  model = tmp_path / "dual.xml"
  model.write_text('''<mujoco><compiler angle="radian"/><worldbody>
    <body pos=".1 .2 .3"><joint name="waist" type="slide" range="-1 1"/>
      <geom type="sphere" size=".01" mass="1"/>
      <site name="left" pos=".1 .2 0"/>
      <site name="right" pos=".1 -.2 0"/>
    </body></worldbody></mujoco>''')
  return RobotModel(dict(model_path=str(model), active_joints=["waist"],
    collision_check=False, neutral_joints={"waist": .25},
    end_effectors={"left": {"site": "left"}, "right": {"site": "right"}}))


def _increments(robot):
  poses = np.zeros((5, 2, 7))
  poses[..., 0] = .01
  # A large rotation makes integrate-before-subsample detectably different.
  quaternion = Rotation.from_euler("z", 20, degrees=True).as_quat()[[3, 0, 1, 2]]
  poses[..., 3:] = quaternion
  return dict(eef_poses=poses, eef_names=np.asarray(robot.eef_names),
              time_s=np.arange(5) / 60, fps=np.asarray(60.),
              pose_mode=np.asarray("relative"), quaternion_order=np.asarray("wxyz"))


def test_delta_zero_is_included_and_all_deltas_precede_resampling(target_robot):
  robot = target_robot
  raw = _increments(robot)
  original = raw["eef_poses"].copy()
  # Joint fields are deliberately wrong; they must not change the target anchor.
  raw["qpos"] = np.full((5, robot.model.nq), .9)
  prepared = prepare_episode(robot, raw, GDConfig())
  expected = []
  current = robot.fk(robot.neutral).copy()
  for delta in original:
    for hand in range(2):
      before = Rotation.from_quat(current[hand, 3:][[1, 2, 3, 0]])
      current[hand, :3] += before.apply(delta[hand, :3])
      after = before * Rotation.from_quat(delta[hand, 3:][[1, 2, 3, 0]])
      current[hand, 3:] = after.as_quat()[[3, 0, 1, 2]]
    expected.append(current.copy())
  np.testing.assert_allclose(prepared["eef_poses"], np.asarray(expected)[[0, 2, 4]], atol=1e-12)
  np.testing.assert_array_equal(raw["eef_poses"], original)
  assert "qpos" not in prepared
  assert metadata({"metadata_json": prepared["gd_input_metadata_json"]})["first_delta_included"]


def test_prefix_is_explicit_and_missing_hand_rotation_rejected(target_robot):
  prepared = prepare_episode(target_robot, _increments(target_robot), replace(GDConfig(), max_frames=2))
  info = metadata({"metadata_json": prepared["gd_input_metadata_json"]})
  assert info["source_resampled_frames"] == 3 and not info["whole_episode"]
  assert len(prepared["time_s"]) == 2
  raw = _increments(target_robot)
  raw["eef_poses"][:, 1, 3:] = np.nan
  with pytest.raises(ValueError, match="both hand"):
    prepare_episode(target_robot, raw, GDConfig())
