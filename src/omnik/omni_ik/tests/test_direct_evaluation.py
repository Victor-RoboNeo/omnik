"""Actual joint goals, not WM-predicted poses, determine checkpoint acceptance."""

import numpy as np
import pytest
import torch
from torch import nn

from omnik.ik_gen.kinematics import RobotModel
from omnik.ik_gen.trajectory import _rates
from omnik.omni_ik.data.data import kinematics_spec, make_transitions
from omnik.omni_ik.policy.evaluation import checkpoint_rank, evaluate_direct_policy
from omnik.omni_ik.env.execution import JointGoalExecutor
from omnik.omni_ik.data.io import json_array
from omnik.omni_ik.env.kinematics import DifferentiableKinematics


@pytest.fixture
def slides(tmp_path):
  source = tmp_path / "slide.xml"
  source.write_text("""<mujoco><compiler angle="radian"/>
    <worldbody><body name="tool" pos="0 0 1">
      <joint name="x" type="slide" axis="1 0 0" range="-2 2"/>
      <geom type="sphere" size=".1" mass="1"/>
      <site name="left" pos="-.1 0 0"/><site name="right" pos=".1 0 0"/>
    </body></worldbody></mujoco>""")
  robot = RobotModel({
    "model_path": str(source),
    "end_effectors": {"left": {"site": "left"}, "right": {"site": "right"}},
    "collision_check": False,
  })
  qpos = np.arange(5, dtype=float)[None, :, None] * .01
  times = np.arange(5) / 30
  velocity, acceleration = _rates(robot, qpos[0], times)
  target = np.asarray([robot.fk(q) for q in qpos[0]])
  paths = {
    "qpos": qpos, "qvel": velocity[None], "qacc": acceleration[None],
    "time_s": times, "target_eef_poses": target,
    "position_constraint_mask": np.ones(target.shape[:2], bool),
    "orientation_constraint_mask": np.ones(target.shape[:2], bool),
    "eef_names": np.asarray(robot.eef_names),
    "metadata_json": json_array({"model_fingerprint": robot.fingerprint}),
  }
  data = make_transitions(robot, paths, source_id="heldout")
  fk = DifferentiableKinematics(kinematics_spec(robot))
  executor = JointGoalExecutor(1, 1 / 30, [1.], [0.])
  return data, fk, executor


class _GoalPolicy(nn.Module):
  """Read a left-tool target; never receive a joint reference or WM state."""

  def __init__(self, first_bias=0.):
    super().__init__()
    self.spec = {"trajectory_length": 2, "history_length": 2}
    self.actor = nn.Module()
    self.actor._slot_fractions = [.5, .5]
    self.first_bias = first_bias
    self.histories = []

  def forward(self, history, *, trajectory, trajectory_mask):
    self.actor._slot_fractions = [0., 1.]
    self.histories.append(history.clone())
    bias = self.first_bias if len(self.histories) == 1 else 0.
    return trajectory[:, 0, :1] + .1 + bias


def test_direct_evaluation_tracks_both_eefs_without_reference_joint_feedback(slides):
  data, fk, executor = slides
  # Poison every recorded future joint, preserving replay continuity. A
  # teacher-forced evaluator would see this impossible nine-metre jump.
  data["state"][1:, :1] += 9
  data["next_state"][:, :1] += 9
  policy = _GoalPolicy().train()
  rng_state = torch.get_rng_state().clone()
  metrics = evaluate_direct_policy(policy, fk, executor, data, np.arange(4))
  torch.testing.assert_close(torch.get_rng_state(), rng_state, rtol=0, atol=0)
  assert metrics["transitions"] == 4 and metrics["paths"] == 1
  assert metrics["step_success_rate"] == 1.
  assert metrics["complete_path_success_rate"] == 1.
  assert metrics["reference_joint_inputs"] is False
  assert set(metrics["per_eef"]) == {"left", "right"}
  assert metrics["position_error_m"]["max"] < 1e-6
  assert metrics["orientation_error_deg"]["max"] < 1e-5
  torch.testing.assert_close(policy.histories[1][0, -1, 0], torch.tensor(.01))
  assert policy.training and policy.actor._slot_fractions == [.5, .5]
  assert metrics["joint_motion"]["linear_step_m"]["max"] == pytest.approx(.01, abs=1e-6)
  assert metrics["joint_motion"]["angular_step_deg"]["count"] == 0


def test_one_bad_frame_fails_complete_path_and_changes_checkpoint_ranking(slides):
  data, fk, executor = slides
  good = evaluate_direct_policy(_GoalPolicy(), fk, executor, data, np.arange(4))
  failed = evaluate_direct_policy(_GoalPolicy(first_bias=.03), fk, executor, data, np.arange(4))
  assert failed["step_success_rate"] == .75
  assert failed["complete_path_success_rate"] == 0.
  assert failed["position_error_m"]["max"] == pytest.approx(.03, abs=1e-6)
  assert checkpoint_rank(good) > checkpoint_rank(failed)
  assert failed["per_path"][0]["successful_steps"] == 3


@pytest.mark.parametrize("future_bias,success_rate", [(0., 1.), (.03, .5)])
def test_chunk_evaluation_executes_future_heads_before_replanning(slides, future_bias, success_rate):
  data, fk, executor = slides

  class ChunkPolicy(_GoalPolicy):
    def __init__(self):
      super().__init__()
      self.spec["action_chunk"] = 2

    def forward(self, history, *, trajectory, trajectory_mask):
      self.histories.append(history.clone())
      chunk = trajectory[..., :1].clone() + .1
      chunk[:, 1] += future_bias
      return chunk

  policy = ChunkPolicy()
  result = evaluate_direct_policy(policy, fk, executor, data, np.arange(4))
  assert len(policy.histories) == 2
  assert result["action_chunk"] == 2
  assert result["step_success_rate"] == success_rate


def test_validation_does_not_join_a_gap_and_ignores_unconstrained_orientation(slides):
  data, fk, executor = slides
  target = data["eef_target"].reshape(4, 2, 11)
  target[..., 3:9] = 0.
  target[..., 10] = 0.
  result = evaluate_direct_policy(_GoalPolicy(), fk, executor, data, [0, 2, 3])
  assert result["paths"] == 2 and result["transitions"] == 3
  assert result["step_success_rate"] == result["complete_path_success_rate"] == 1.
  assert result["orientation_error_deg"]["count"] == 0
  assert [p["start_transition"] for p in result["per_path"]] == [0, 2]


def test_empty_heldout_does_not_invent_success(slides):
  data, fk, executor = slides
  result = evaluate_direct_policy(_GoalPolicy(), fk, executor, data, [])
  assert result["paths"] == result["transitions"] == 0
  assert result["step_success_rate"] == result["complete_path_success_rate"] == 0.
  assert checkpoint_rank(result) == (-float("inf"),) * 5


def test_validation_restores_training_mode_when_executor_fails(slides):
  data, fk, _ = slides
  class Broken(nn.Module):
    def forward(self, state, action):
      raise RuntimeError("execution failed")
  policy = _GoalPolicy().train()
  with pytest.raises(RuntimeError, match="execution failed"):
    evaluate_direct_policy(policy, fk, Broken(), data, np.arange(4))
  assert policy.training and policy.actor._slot_fractions == [.5, .5]


def test_joint_goal_jumps_and_limit_violations_are_reported(tmp_path):
  source = tmp_path / "hinge.xml"
  source.write_text("""<mujoco><compiler angle="radian"/>
    <worldbody><body name="tool" pos="0 0 1">
      <joint name="angle" axis="0 0 1" range="-.3 .3"/>
      <geom type="sphere" size=".1" mass="1"/><site name="tcp" pos=".2 0 0"/>
    </body></worldbody></mujoco>""")
  robot = RobotModel({
    "model_path": str(source), "end_effectors": {"hand": {"site": "tcp"}},
    "collision_check": False,
  })
  qpos = np.zeros((1, 5, 1)); times = np.arange(5) / 30
  target = np.asarray([robot.fk(q) for q in qpos[0]])
  paths = {
    "qpos": qpos, "qvel": qpos.copy(), "qacc": qpos.copy(), "time_s": times,
    "target_eef_poses": target, "position_constraint_mask": np.ones(target.shape[:2], bool),
    "orientation_constraint_mask": np.ones(target.shape[:2], bool),
    "eef_names": np.asarray(robot.eef_names),
    "metadata_json": json_array({"model_fingerprint": robot.fingerprint}),
  }
  data = make_transitions(robot, paths, source_id="jumps")
  class Jumpy(_GoalPolicy):
    def forward(self, history, *, trajectory, trajectory_mask):
      self.histories.append(history.clone())
      value = .4 if len(self.histories) % 2 else -.4
      return history.new_full((len(history), 1), value)
  result = evaluate_direct_policy(
    Jumpy(), DifferentiableKinematics(kinematics_spec(robot)),
    JointGoalExecutor(1, 1 / 30, [1.], [0.]), data, np.arange(4),
  )
  motion = result["joint_motion"]
  assert motion["angular_jump_frames"] == 4
  assert motion["angular_jump_frame_rate"] == 1.
  assert motion["angular_step_deg"]["max"] == pytest.approx(np.degrees(.8), rel=1e-5)
  assert motion["joint_limit_violation_frame_rate"] == 1.
