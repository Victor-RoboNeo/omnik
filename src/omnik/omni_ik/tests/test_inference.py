"""Inference contracts: EEF-only input, measured feedback and manifold commands."""

import unittest

import mujoco
import numpy as np
from torch import nn

from omnik.omni_ik.policy.inference import (
  TrajectoryJointController,
  _eef_input,
  predict_joint_trajectory,
)
from omnik.omni_ik.data.io import metadata


class _Robot:
  def __init__(self, kind="slide"):
    joint = (
      '<freejoint name="root"/>' if kind == "free"
      else f'<joint name="joint" type="{kind}" limited="false"/>'
    )
    self.model = mujoco.MjModel.from_xml_string(
      '<mujoco><compiler angle="radian"/><worldbody><body>' + joint
      + '<geom type="sphere" size=".1" mass="1"/>'
      + '<site name="hand" pos="0 0 .2"/></body></worldbody></mujoco>'
    )
    self.neutral = self.model.qpos0.copy()
    self.active_dofs = np.arange(self.model.nv)
    self.eef_names = ["hand"]
    self.fingerprint = "inference-test-" + kind

  def difference(self, first, second):
    result = np.zeros(self.model.nv)
    mujoco.mj_differentiatePos(self.model, result, 1.0, first, second)
    return result

  def fk(self, qpos):
    data = mujoco.MjData(self.model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(self.model, data)
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, data.site_xmat[0])
    return np.r_[data.site_xpos[0], quaternion][None]


class _Policy(nn.Module):
  def __init__(self, robot, action=None, *, scale=None, offset=None, action_chunk=1):
    super().__init__()
    nv = robot.model.nv
    active = robot.active_dofs.tolist()
    action_dim = len(active)
    self.spec = {
      "model_fingerprint": robot.fingerprint,
      "eef_names": robot.eef_names,
      "nv": nv,
      "action_dim": action_dim,
      "action_chunk": action_chunk,
      "action_dof_indices": active,
      "dt": 1 / 30,
      "trajectory_length": 5,
      "history_length": 2,
      "eef_goal_dim": 11,
      "action_scale": [1.0] * action_dim if scale is None else scale,
      "action_offset": [0.0] * action_dim if offset is None else offset,
      "command_semantics": "joint_position_goal",
      "action_layout": "neutral_tangent_displacement",
      "action_reference": "next_state_position",
    }
    self.action = action
    self.calls = []

  def forward(self, history, *, trajectory, trajectory_mask):
    self.calls.append((history.clone(), trajectory.clone(), trajectory_mask.clone()))
    if self.action is None:
      if self.spec["action_chunk"] == 1:
        return trajectory[:, 0, :1].expand(-1, self.spec["action_dim"])
      return trajectory[:, :self.spec["action_chunk"], :1].expand(-1, -1, self.spec["action_dim"])
    action = history.new_tensor(self.action)
    return action[None].expand(history.shape[0], *action.shape)


def _trajectory(x):
  poses = np.zeros((len(x), 1, 7))
  poses[:, 0, 0] = x
  poses[..., 3] = 1
  return {
    "eef_names": np.array(["hand"]),
    "eef_poses": poses,
    "time_s": np.arange(len(x)) / 30,
    "coordinate_frame": np.asarray("world"),
    "pose_mode": np.asarray("absolute"),
    "quaternion_order": np.asarray("wxyz"),
  }


class InferenceTests(unittest.TestCase):
  def test_chunk_returns_future_goals_and_executes_first_with_feedback_replanning(self):
    robot = _Robot()
    policy = _Policy(robot, [[.1], [.2], [.3]], action_chunk=3)
    controller = TrajectoryJointController(robot, policy)
    result = controller.step(_trajectory([0., .1, .2, .3]), robot.neutral, np.zeros(1))
    self.assertEqual(result["raw_action"].shape, (1,))
    np.testing.assert_allclose(result["raw_action_chunk"], [[.1], [.2], [.3]], atol=1e-7)
    np.testing.assert_allclose(result["qpos_command_chunk"], [[.1], [.2], [.3]], atol=1e-7)
    np.testing.assert_allclose(result["qpos_command"], [.1], atol=1e-7)
    np.testing.assert_allclose(result["implied_qvel_chunk"], [[3.], [3.], [3.]], atol=1e-5)
    again = controller.step(_trajectory([.4]), np.asarray([.5]), np.zeros(1))
    self.assertEqual(len(policy.calls), 2)
    np.testing.assert_allclose(again["qpos_command"], [.1], atol=1e-7)
    np.testing.assert_allclose(again["implied_qvel"], [-12.], atol=1e-5)
    predicted = predict_joint_trajectory(robot, policy, _trajectory([0., .1, .2, .3]), robot.neutral)
    self.assertEqual(predicted["raw_action_chunk"].shape, (3, 3, 1))
    self.assertEqual(predicted["qpos_command_chunk"].shape, (3, 3, 1))
    np.testing.assert_allclose(predicted["qpos"][:, 0], [0., .1, .1, .1], atol=1e-7)
    self.assertEqual(metadata(predicted)["action_chunk"], 3)

  def test_compact_active_action_keeps_other_measured_joints_fixed(self):
    robot = _Robot("free")
    robot.active_dofs = np.asarray([5, 0])
    policy = _Policy(robot, [.4, .2])
    controller = TrajectoryJointController(robot, policy)
    measured = robot.neutral.copy()
    measured[:3] = [.1, .3, .5]
    result = controller.step(_trajectory([0.]), measured, np.ones(robot.model.nv))
    self.assertEqual(result["raw_action"].shape, (2,))
    self.assertEqual(controller.action_dim, 2)
    np.testing.assert_allclose(result["qpos_command"][:3], [.2, .3, .5], atol=1e-7)
    chart = robot.difference(robot.neutral, result["qpos_command"])
    np.testing.assert_allclose(chart[3:], [0., 0., .4], atol=1e-7)
    np.testing.assert_array_equal(result["implied_qvel"][[1, 2, 3, 4]], 0.)
    predicted = predict_joint_trajectory(robot, policy, _trajectory([0., .1, .2]), measured)
    self.assertEqual(predicted["raw_action"].shape, (2, 2))
    np.testing.assert_array_equal(predicted["action_dof_indices"], [5, 0])
    np.testing.assert_allclose(predicted["qpos"][:, 1:3], [[.3, .5]] * 3)

  def test_policy_active_order_must_match_robot_config(self):
    robot = _Robot("free")
    policy = _Policy(robot, np.zeros(robot.model.nv).tolist())
    robot.active_dofs = np.asarray([5, 0])
    with self.assertRaisesRegex(ValueError, "active DOFs"):
      TrajectoryJointController(robot, policy)

  def test_live_relative_pose_uses_default_tool_local_axes_and_fixed_anchor(self):
    robot = _Robot("free")
    half = np.sqrt(0.5)
    robot.neutral[:] = [0.4, -0.2, 0.7, half, 0.0, 0.0, half]
    policy = _Policy(robot, np.zeros(robot.model.nv).tolist())
    controller = TrajectoryJointController(robot, policy)
    source = {
      "eef_names": np.asarray(["hand"]),
      "eef_poses": np.asarray([[[0.1, 0, 0, half, half, 0, 0]]]),
      "pose_mode": np.asarray("relative"),
      "coordinate_frame": np.asarray("default_eef"),
    }
    self.assertEqual(str(_eef_input(source)["pose_mode"].item()), "relative")
    measured = robot.neutral.copy()
    measured[:3] += [1, 2, 3]
    controller.step(source, measured, np.zeros(robot.model.nv))
    _, window, mask = policy.calls[-1]
    # Default Rz(90) rotates local +x to world +y. The hand site adds z=.2.
    np.testing.assert_allclose(window[0, 0, :3], [0.4, -0.1, 0.9], atol=1e-7)
    # Rz(90) @ Rx(90), first two columns flattened row-major.
    np.testing.assert_allclose(window[0, 0, 3:9], [0, 0, 1, 0, 0, 1], atol=1e-7)
    np.testing.assert_array_equal(mask[0], [1, 0, 0, 0, 0])
    default_source = {key: value for key, value in source.items() if key not in {"pose_mode", "coordinate_frame"}}
    controller.step(default_source, robot.neutral, np.zeros(robot.model.nv))
    np.testing.assert_array_equal(policy.calls[-1][1], window)
    # Normalization must not mutate the caller's local offset.
    np.testing.assert_allclose(source["eef_poses"][0, 0, :3], [0.1, 0, 0])

  def test_offline_relative_trajectory_anchors_once_and_keeps_next_target_alignment(self):
    robot = _Robot("free")
    half = np.sqrt(0.5)
    robot.neutral[:] = [0.4, -0.2, 0.7, half, 0.0, 0.0, half]
    policy = _Policy(robot, np.zeros(robot.model.nv).tolist())
    poses = np.zeros((3, 1, 7))
    poses[:, 0, 0] = [0, 0.1, -0.1]
    poses[..., 3] = 1
    poses[-1, 0, 3:] = [half, half, 0, 0]
    source = {
      "eef_names": np.asarray(["hand"]), "eef_poses": poses,
      "time_s": np.arange(3) / 30,
    }
    result = predict_joint_trajectory(robot, policy, source, robot.neutral)
    expected_positions = [[0.4, -0.2, 0.9], [0.4, -0.1, 0.9], [0.4, -0.3, 0.9]]
    np.testing.assert_allclose(result["eef_poses"][:, 0, :3], expected_positions, atol=1e-7)
    np.testing.assert_allclose(result["eef_poses"][-1, 0, 3:], [0.5] * 4, atol=1e-7)
    np.testing.assert_allclose(policy.calls[0][1][0, :2, :3], expected_positions[1:], atol=1e-7)
    np.testing.assert_allclose(policy.calls[1][1][0, 0, 3:9], [0, 0, 1, 0, 0, 1], atol=1e-7)
    self.assertEqual(str(result["coordinate_frame"].item()), "world")
    self.assertEqual(str(result["pose_mode"].item()), "absolute")
    np.testing.assert_array_equal(source["eef_poses"], poses)

  def test_relative_windows_do_not_accumulate_previous_translation_or_rotation(self):
    robot = _Robot("free")
    half = np.sqrt(0.5)
    robot.neutral[:] = [0.4, -0.2, 0.7, half, 0.0, 0.0, half]
    policy = _Policy(robot, np.zeros(robot.model.nv).tolist())
    poses = np.asarray([
      [[0.1, 0, 0, half, half, 0, 0]],
      [[0.1, 0, 0, 1, 0, 0, 0]],
    ])
    source = {
      "eef_names": np.asarray(["hand"]), "eef_poses": poses.copy(),
      "time_s": np.arange(2) / 30,
      "pose_mode": np.asarray("relative"),
      "coordinate_frame": np.asarray("default_eef"),
    }
    controller = TrajectoryJointController(robot, policy)
    controller.step(source, robot.neutral, np.zeros(robot.model.nv), start=1)
    live_window = policy.calls[-1][1].clone()
    # Each local +x offset uses the default Rz(90), regardless of the first
    # frame's Rx(90) offset. The second orientation is the default orientation.
    np.testing.assert_allclose(live_window[0, 0, :3], [0.4, -0.1, 0.9], atol=1e-7)
    np.testing.assert_allclose(live_window[0, 0, 3:9], [0, -1, 1, 0, 0, 0], atol=1e-7)
    result = predict_joint_trajectory(robot, policy, source, robot.neutral)
    np.testing.assert_allclose(
      result["eef_poses"][:, 0, :3], [[0.4, -0.1, 0.9]] * 2, atol=1e-7,
    )
    np.testing.assert_allclose(result["eef_poses"][-1, 0, 3:], [half, 0, 0, half], atol=1e-7)
    np.testing.assert_array_equal(policy.calls[-1][1], live_window)
    np.testing.assert_array_equal(source["eef_poses"], poses)

  def test_encoded_world_features_are_not_reanchored(self):
    robot = _Robot("free")
    robot.neutral[:3] = [4, 5, 6]
    policy = _Policy(robot, np.zeros(robot.model.nv).tolist())
    controller = TrajectoryJointController(robot, policy)
    target = np.asarray([[7, 8, 9, 1, 0, 0, 1, 0, 0, 1, 1]], dtype=np.float32)
    controller.step(target, robot.neutral, np.zeros(robot.model.nv))
    np.testing.assert_array_equal(policy.calls[-1][1][0, 0], target[0])

  def test_joint_goal_scaling_is_absolute_and_feedback_updates_history(self):
    robot = _Robot()
    robot.neutral[:] = 0.4
    policy = _Policy(robot, [2.0], scale=[3.0], offset=[-1.0])
    controller = TrajectoryJointController(robot, policy)
    first = controller.step(_trajectory([0.4]), [0.2], [0.7])
    np.testing.assert_allclose(first["raw_action"], [2.0])
    np.testing.assert_allclose(first["qpos_command"], [5.4])
    np.testing.assert_allclose(first["implied_qvel"], [(5.4 - 0.2) * 30])
    self.assertNotIn("qvel_command", first)
    # A fixed policy goal is absolute: feedback changes history and diagnostics,
    # while reconstruction remains anchored at neutral, not at measured qpos.
    second = controller.step(_trajectory([0.4]), [-0.1], [-0.2])
    np.testing.assert_array_equal(second["qpos_command"], first["qpos_command"])
    np.testing.assert_allclose(second["implied_qvel"], [(5.4 + 0.1) * 30])
    np.testing.assert_allclose(policy.calls[-1][0][0, -1], [-0.5, -0.2])
    np.testing.assert_allclose(policy.calls[-1][0][0, 0], [-0.2, 0.7])

  def test_ball_and_free_goals_are_absolute_and_do_not_multiply_control_dt(self):
    for kind in ["ball", "free"]:
      with self.subTest(kind=kind):
        robot = _Robot(kind)
        goal_chart = np.linspace(-0.3, 0.6, robot.model.nv)
        mujoco.mj_integratePos(robot.model, robot.neutral, goal_chart, 0.2)
        policy = _Policy(robot, goal_chart.tolist())
        controller = TrajectoryJointController(robot, policy)
        qpos = robot.neutral.copy()
        mujoco.mj_integratePos(robot.model, qpos, -goal_chart, 0.4)
        result = controller.step(_trajectory([0.1]), qpos, np.zeros(robot.model.nv))
        np.testing.assert_allclose(
          robot.difference(robot.neutral, result["qpos_command"]),
          goal_chart,
          atol=1e-7,
        )
        np.testing.assert_allclose(
          result["implied_qvel"],
          robot.difference(qpos, result["qpos_command"]) / controller.dt,
        )
        controller.dt *= 2
        repeated = controller.step(
          _trajectory([0.1]), robot.neutral.copy(), np.zeros(robot.model.nv)
        )
        np.testing.assert_array_equal(repeated["qpos_command"], result["qpos_command"])
        quaternion = result["qpos_command"][-4:]
        self.assertAlmostEqual(float(np.linalg.norm(quaternion)), 1.0)

  def test_single_frame_stream_has_no_fabricated_valid_preview(self):
    robot = _Robot()
    policy = _Policy(robot, [0.0])
    controller = TrajectoryJointController(robot, policy)
    source = _trajectory([0.4])
    # Arbitrary joint-answer payload must not be read or used as a model input.
    source["qpos"] = np.asarray([np.nan])
    source["joint_pos"] = "not an input"
    controller.step(source, [0.0], [0.0])
    _, window, valid = policy.calls[-1]
    np.testing.assert_array_equal(valid[0], [1, 0, 0, 0, 0])
    np.testing.assert_allclose(window[0, :, 0], 0.4)
    source["qpos"] = np.asarray([1e10, -1e10])
    controller.step(source, [0.0], [0.0])
    np.testing.assert_array_equal(policy.calls[-1][1], window)

  def test_offline_rollout_matches_next_frame_training_alignment(self):
    robot = _Robot()
    policy = _Policy(robot)
    source = _trajectory([0.0, 1.0, 2.0])
    source["qpos"] = np.zeros((99, 77))  # Must not influence EEF resampling.
    result = predict_joint_trajectory(robot, policy, source, [0.0])
    self.assertEqual(result["qpos"].shape, (3, 1))
    self.assertEqual(result["implied_qvel"].shape, (2, 1))
    self.assertNotIn("qvel_command", result)
    np.testing.assert_allclose(result["qpos"][:, 0], [0, 1, 2])
    np.testing.assert_allclose(result["qvel"][:, 0], [0, 30, 30])
    np.testing.assert_array_equal(policy.calls[0][2][0], [1, 1, 0, 0, 0])
    np.testing.assert_array_equal(policy.calls[1][2][0], [1, 0, 0, 0, 0])
    self.assertEqual(metadata(result)["prediction_kind"], "ideal_joint_goal_rollout")
    self.assertEqual(metadata(result)["format"], "omniik-joint-goal-prediction-v2")
    self.assertEqual(metadata(result)["command_semantics"], "joint_position_goal")

  def test_step_rejects_mismatched_preview_rate_but_accepts_one_live_target(self):
    robot = _Robot()
    policy = _Policy(robot, [0.0])
    controller = TrajectoryJointController(robot, policy)
    source = _trajectory([0.0, 0.1, 0.2])
    source["time_s"] = np.arange(3) / 90
    with self.assertRaisesRegex(ValueError, "resample_trajectory.*infer"):
      controller.step(source, [0.0], [0.0])
    self.assertEqual(len(policy.calls), 0)
    single = _trajectory([0.1])
    single.pop("time_s")
    single["fps"] = 90.0
    controller.step(single, [0.0], [0.0])
    np.testing.assert_array_equal(policy.calls[-1][2][0], [1, 0, 0, 0, 0])

  def test_offline_rollout_resamples_90hz_targets_before_next_frame_commands(self):
    robot = _Robot()
    policy = _Policy(robot)
    source = _trajectory(np.arange(7) / 3)
    source.pop("time_s")
    source["fps"] = 90.0
    result = predict_joint_trajectory(robot, policy, source, [0.0])
    np.testing.assert_allclose(result["time_s"], np.arange(3) / 30)
    np.testing.assert_allclose(result["eef_poses"][:, 0, 0], [0, 1, 2])
    np.testing.assert_allclose(result["qpos"][:, 0], [0, 1, 2])
    np.testing.assert_allclose(result["implied_qvel"][:, 0], [30, 30])
    np.testing.assert_allclose(policy.calls[0][1][0, :2, 0], [1, 2])
    np.testing.assert_array_equal(policy.calls[0][2][0], [1, 1, 0, 0, 0])

  def test_explicit_mask_and_joint_only_input_contracts(self):
    robot = _Robot()
    policy = _Policy(robot, [0.0])
    controller = TrajectoryJointController(robot, policy)
    window = np.zeros((5, 11), dtype=np.float32)
    mask = [1, 1, 0, 0, 0]
    controller.step(window, [0], [0], trajectory_mask=mask)
    np.testing.assert_array_equal(policy.calls[-1][2][0], mask)
    with self.assertRaisesRegex(ValueError, "eef_poses"):
      controller.step({"qpos": [[0.0]]}, [0], [0])
    with self.assertRaisesRegex(ValueError, "binary"):
      controller.step(window, [0], [0], trajectory_mask=[0, 0, 0, 0, 0])

  def test_checkpoint_robot_binding_is_checked(self):
    robot = _Robot()
    policy = _Policy(robot)
    policy.spec["model_fingerprint"] = "another-model"
    with self.assertRaisesRegex(ValueError, "fingerprints"):
      TrajectoryJointController(robot, policy)

  def test_velocity_or_unspecified_checkpoint_semantics_are_rejected(self):
    robot = _Robot()
    for semantics in [None, "generalized_velocity_not_actuator_action"]:
      with self.subTest(semantics=semantics):
        policy = _Policy(robot)
        if semantics is None:
          del policy.spec["command_semantics"]
        else:
          policy.spec["command_semantics"] = semantics
        with self.assertRaisesRegex(ValueError, "joint_position_goal"):
          TrajectoryJointController(robot, policy)
    policy = _Policy(robot)
    policy.spec["action_layout"] = "velocity"
    with self.assertRaisesRegex(ValueError, "neutral_tangent_displacement"):
      TrajectoryJointController(robot, policy)


if __name__ == "__main__":
  unittest.main()
