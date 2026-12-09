"""Contract tests for timed EEF inputs and offline joint-reference labels."""

import unittest

import mujoco
import numpy as np

from omnik.ik_gen.trajectory import _rates
from omnik.omni_ik.data.data import (
  ACTION_GOAL_LAYOUT,
  KINEMATIC_ACTION_KIND,
  KINEMATIC_ACTION_SEMANTICS,
  TRANSITION_FORMAT,
  make_transitions,
  merge_transitions,
  path_features,
)
from omnik.omni_ik.data.io import json_array, metadata


class _Robot:
  model = mujoco.MjModel.from_xml_string("""<mujoco><compiler angle="radian"/>
    <worldbody><body name="body1">
      <joint name="slide" type="slide" axis="1 0 0" range="-2 2"/>
      <geom type="sphere" size=".1" mass="1"/>
      <site name="left_tcp" pos=".1 0 0"/>
      <body name="body2" pos="0 0 .2">
        <joint name="hinge" type="hinge" axis="0 0 1" range="-2 2"/>
        <geom type="sphere" size=".1" mass="1"/>
        <site name="right_tcp" pos=".1 0 0"/>
      </body>
    </body></worldbody></mujoco>""")
  neutral = np.zeros(2)
  active_dofs = np.arange(2)
  eef_names = ["left", "right"]
  eefs = [
    ("site", model.site("left_tcp").id, None, None),
    ("site", model.site("right_tcp").id, None, None),
  ]
  fingerprint = "timed-test-robot"

  def difference(self, first, second):
    return np.asarray(second) - first


def _fixture(frames=5, fps=30.0):
  robot = _Robot()
  time_s = np.arange(frames) / fps
  qpos = np.stack(
    [
      np.column_stack([0.1 + time_s, -0.2 + 2 * time_s]),
      np.column_stack([-0.3 + 0.5 * time_s, 0.8 - time_s]),
    ]
  )
  rates = [_rates(robot, path, time_s) for path in qpos]
  target = np.zeros((frames, 2, 7))
  target[..., 3] = 1
  target[:, :, 0] = np.arange(frames)[:, None]
  position = np.ones((frames, 2), dtype=bool)
  orientation = np.ones((frames, 2), dtype=bool)
  if frames > 3:
    position[2, 1], orientation[3, 0] = False, False
    # Finite but masked payload must still be zeroed in neural features.
    target[2, 1, :3] = 9
  paths = dict(
    qpos=qpos,
    qvel=np.stack([row[0] for row in rates]),
    qacc=np.stack([row[1] for row in rates]),
    time_s=time_s,
    target_eef_poses=target,
    position_constraint_mask=position,
    orientation_constraint_mask=orientation,
    eef_names=np.array(robot.eef_names),
    target_eef_names=np.array(robot.eef_names),
    fps=np.array(fps),
    dt=np.array(1 / fps),
    metadata_json=json_array(
      dict(model_fingerprint=robot.fingerprint, fps=fps, dt=1 / fps)
    ),
  )
  return robot, paths


class DataTests(unittest.TestCase):
  def test_no_terminal_or_cross_candidate_transitions_and_correct_units(self):
    robot, paths = _fixture()
    result = make_transitions(robot, paths, source_id="one-source")
    self.assertEqual(result["state"].shape, (8, 4))
    np.testing.assert_array_equal(result["qpos"], paths["qpos"][:, :-1].reshape(8, 2))
    np.testing.assert_array_equal(
      result["next_qpos"], paths["qpos"][:, 1:].reshape(8, 2)
    )
    np.testing.assert_array_equal(result["candidate_id"], [0] * 4 + [1] * 4)
    np.testing.assert_array_equal(result["transition_index"], [0, 1, 2, 3] * 2)
    self.assertEqual(set(result["clip_id"].tolist()), {"one-source"})
    np.testing.assert_allclose(result["dt"], 1 / 30)
    np.testing.assert_allclose(
      result["interval_qvel"],
      ((paths["qpos"][:, 1:] - paths["qpos"][:, :-1]) * 30).reshape(8, 2),
    )
    schema = metadata(result)["dof_schema"]
    self.assertEqual([row["velocity_unit"] for row in schema], ["m/s", "rad/s"])
    self.assertFalse(metadata(result)["has_actuator_actions"])

  def test_action_is_next_absolute_joint_goal_in_neutral_chart_without_dt_scale(self):
    robot, paths = _fixture()
    robot.neutral = np.array([0.15, -0.4])
    result = make_transitions(robot, paths)
    expected = (paths["qpos"][:, 1:] - robot.neutral).reshape(-1, 2)
    np.testing.assert_allclose(result["kinematic_action"], expected, atol=1e-7)
    np.testing.assert_array_equal(result["kinematic_action"], result["next_state"][:, :2])
    self.assertFalse(np.allclose(result["kinematic_action"], expected / 30))
    self.assertFalse(np.allclose(result["kinematic_action"], result["interval_qvel"]))
    info = metadata(result)
    self.assertEqual(info["format"], TRANSITION_FORMAT)
    self.assertEqual(info["action_input_kind"], KINEMATIC_ACTION_KIND)
    self.assertEqual(info["action_layout"], ACTION_GOAL_LAYOUT)
    self.assertEqual(info["kinematic_action_semantics"], KINEMATIC_ACTION_SEMANTICS)

  def test_configured_active_dofs_control_goal_width_and_order(self):
    robot, paths = _fixture()
    robot.active_dofs = np.array([1])
    result = make_transitions(robot, paths)
    self.assertEqual(result["state"].shape, (8, 4))
    self.assertEqual(result["kinematic_action"].shape, (8, 1))
    np.testing.assert_array_equal(result["kinematic_action"],
                                  result["next_state"][:, [1]])
    self.assertEqual(metadata(result)["action_dof_indices"], [1])
    self.assertEqual(metadata(result)["action_joint_names"], ["hinge"])
    robot.active_dofs = np.array([1, 0])
    reordered = make_transitions(robot, paths)
    np.testing.assert_array_equal(reordered["kinematic_action"],
                                  reordered["next_state"][:, [1, 0]])
    with self.assertRaisesRegex(ValueError, "action_"):
      merge_transitions([result, reordered])

  def test_same_joint_goal_from_different_start_has_different_displacement(self):
    robot, paths = _fixture()
    changed = dict(paths, qpos=paths["qpos"].copy())
    changed["qpos"][1, 1] = changed["qpos"][0, 1]
    rates = [_rates(robot, path, paths["time_s"]) for path in changed["qpos"]]
    changed["qvel"] = np.stack([row[0] for row in rates])
    changed["qacc"] = np.stack([row[1] for row in rates])
    result = make_transitions(robot, changed)
    first, second = 0, len(paths["time_s"]) - 1
    np.testing.assert_array_equal(
      result["kinematic_action"][first], result["kinematic_action"][second]
    )
    self.assertFalse(np.allclose(result["state"][first, :2], result["state"][second, :2]))
    self.assertFalse(np.allclose(result["interval_qvel"][first], result["interval_qvel"][second]))

  def test_joint_answers_are_not_encoded_as_policy_or_world_model_context(self):
    robot, paths = _fixture()
    result = make_transitions(robot, paths)
    self.assertEqual(result["token_context"].shape, (8, 0))
    self.assertEqual(result["token_context"].dtype, np.float32)
    info = metadata(result)
    self.assertEqual(info["token_context_layout"], "none")
    self.assertNotIn("tokenizer_id", info)

  def test_eef_input_is_unchanged_when_joint_solution_changes(self):
    robot, paths = _fixture()
    first = make_transitions(robot, paths)
    changed = dict(paths, qpos=paths["qpos"] + 0.1)
    rates = [_rates(robot, path, paths["time_s"]) for path in changed["qpos"]]
    changed["qvel"] = np.stack([row[0] for row in rates])
    changed["qacc"] = np.stack([row[1] for row in rates])
    second = make_transitions(robot, changed)
    np.testing.assert_array_equal(first["eef_target"], second["eef_target"])
    np.testing.assert_array_equal(first["clip_id"], second["clip_id"])
    self.assertFalse(np.array_equal(first["state"], second["state"]))
    self.assertEqual(second["token_context"].shape[1], 0)

  def test_saved_source_episode_is_used_and_explicit_source_can_override(self):
    robot, paths = _fixture()
    info = metadata(paths)
    info["pipeline_source_id"] = "umi-original-episode-17"
    saved = dict(paths, metadata_json=json_array(info))
    inherited = make_transitions(robot, saved)
    self.assertEqual(set(inherited["clip_id"]), {"umi-original-episode-17"})
    self.assertEqual(metadata(inherited)["source_id"], "umi-original-episode-17")
    explicit = make_transitions(robot, saved, source_id="explicit-episode")
    self.assertEqual(set(explicit["clip_id"]), {"explicit-episode"})
    self.assertEqual(metadata(explicit)["source_id"], "explicit-episode")

  def test_goal_is_next_frame_and_masked_payload_is_zero(self):
    robot, paths = _fixture()
    result = make_transitions(robot, paths)
    goals = result["eef_target"].reshape(2, 4, 2, 11)
    np.testing.assert_array_equal(
      goals[0, :, :, 9], paths["position_constraint_mask"][1:]
    )
    np.testing.assert_array_equal(
      goals[0, :, :, 10], paths["orientation_constraint_mask"][1:]
    )
    np.testing.assert_array_equal(goals[0, 1, 1, :3], 0)
    np.testing.assert_array_equal(goals[0, 2, 0, 3:9], 0)
    np.testing.assert_array_equal(
      goals[0, 0, 0, :3], paths["target_eef_poses"][1, 0, :3]
    )
    np.testing.assert_array_equal(goals[0], goals[1])

  def test_stored_derivatives_are_checked_against_real_dt(self):
    robot, paths = _fixture()
    for key in ["qvel", "qacc"]:
      altered = paths[key].copy()
      altered[0, 1, 0] += 0.1
      with self.assertRaisesRegex(ValueError, "disagree"):
        make_transitions(robot, dict(paths, **{key: altered}))
    with self.assertRaisesRegex(ValueError, "frequency"):
      path_features(robot, paths, fps=60)

  def test_target_order_mask_shape_and_nonfinite_constraints_fail(self):
    robot, paths = _fixture()
    with self.assertRaisesRegex(ValueError, "order"):
      make_transitions(
        robot, dict(paths, eef_names=np.array(["right", "left"]))
      )
    with self.assertRaisesRegex(ValueError, "dimensions"):
      make_transitions(
        robot, dict(paths, position_constraint_mask=np.zeros((5, 1), bool))
      )
    invalid = paths["target_eef_poses"].copy()
    invalid[1, 0, 0] = np.nan
    with self.assertRaisesRegex(ValueError, "finite"):
      make_transitions(robot, dict(paths, target_eef_poses=invalid))

  def test_merge_preserves_source_groups_and_rejects_wrong_dt_or_layout(self):
    robot, paths = _fixture()
    first = make_transitions(robot, paths, source_id="clip-A")
    second = make_transitions(robot, paths, source_id="clip-B")
    result = merge_transitions([first, second])
    self.assertEqual(len(result["state"]), 16)
    self.assertEqual(metadata(result)["source_ids"], ["clip-A", "clip-B"])
    np.testing.assert_array_equal(result["clip_id"][:8], "clip-A")
    np.testing.assert_array_equal(result["clip_id"][8:], "clip-B")
    for key, value in [
      ("dt", 1 / 60),
      ("token_context_layout", "dof_major_flatten"),
      ("format", "omniik-transitions-v2"),
      ("action_input_kind", "planned_generalized_velocity"),
    ]:
      info = metadata(second)
      info[key] = value
      with self.assertRaises(ValueError):
        merge_transitions([first, dict(second, metadata_json=json_array(info))])


if __name__ == "__main__":
  unittest.main()
