"""Closed-loop flow gradients, reference derivatives and padding semantics."""

import numpy as np
import pytest
import torch
from torch import nn

from omnik.ik_flow.model import FlowJointPolicy
from omnik.ik_flow.rollout import closed_loop_tracking_loss
from omnik.ik_gen.kinematics import RobotModel
from omnik.omni_ik.data.data import kinematics_spec
from omnik.omni_ik.env.execution import JointGoalExecutor
from omnik.omni_ik.env.kinematics import DifferentiableKinematics
from omnik.omni_ik.data.trajectory import encode_eef_targets


class _CountingKinematics(DifferentiableKinematics):
  calls = 0

  def eef_poses(self, state):
    self.calls += 1
    return super().eef_poses(state)


def _spec(tmp_path):
  xml = tmp_path / "rollout.xml"
  xml.write_text('''<mujoco><compiler angle="radian"/>
    <worldbody><body name="tool" pos="0 0 1">
      <joint name="x" type="slide" axis="1 0 0" range="-2 2"/>
      <joint name="yaw" axis="0 0 1" range="-2 2"/>
      <geom type="sphere" size=".1" mass="1"/>
      <site name="left" pos="0 .1 0"/>
      <site name="right" pos=".2 -.1 0"/>
    </body></worldbody></mujoco>''')
  robot = RobotModel({
    "model_path": str(xml), "collision_check": False,
    "end_effectors": {"left": {"site": "left"}, "right": {"site": "right"}},
  })
  return {
    "nv": 2, "eef_goal_dim": 22, "history_length": 10,
    "trajectory_length": 5, "prediction_length": 5,
    "hidden_dims": [16, 12], "latent_dim": 4, "flow_steps": 3,
    "action_scale": [1., 1.], "action_offset": [0., 0.],
    "dt": .1, "kinematics": kinematics_spec(robot),
  }


def _inputs(spec, positions=None, batch=2, horizon=8):
  if positions is None:
    t = torch.arange(1, horizon + 1, dtype=torch.float64) * spec["dt"]
    positions = torch.stack([.1 * t + .2 * t.square(), .05 * t + .1 * t.square()], -1)
  positions = positions.expand(batch, horizon, spec["nv"])
  initial = torch.zeros(batch, 2 * spec["nv"], dtype=torch.float64)
  velocity = (positions - torch.cat([initial[:, None, :2], positions[:, :-1]], 1)) / spec["dt"]
  reference_next = torch.cat([positions, velocity], -1)
  reference = torch.cat([initial[:, None], reference_next[:, :-1]], 1)
  fk = DifferentiableKinematics(spec["kinematics"]).double()
  poses = fk.eef_poses(reference_next.reshape(batch * horizon, -1))
  encoded = torch.from_numpy(encode_eef_targets(poses.detach().numpy())).double()
  encoded = encoded.reshape(batch, horizon, -1)
  preview_rows = torch.arange(horizon)[:, None] + torch.arange(spec["trajectory_length"])
  trajectory = encoded[:, preview_rows.clamp_max(horizon - 1)]
  mask = (preview_rows < horizon).expand(batch, -1, -1).double()
  return {
    "initial_history": initial[:, None].expand(batch, spec["history_length"], -1).clone(),
    "trajectory": trajectory,
    "trajectory_mask": mask,
    "reference_next_state": reference_next,
    "reference_state": reference,
    "acceleration_mask": torch.cat([torch.zeros(batch, 1), torch.ones(batch, horizon - 1)], 1),
  }


class _SequencePolicy(nn.Module):
  """Known actions plus optional executed-position feedback, with a bad tail."""

  def __init__(self, spec, positions, feedback=0.):
    super().__init__()
    self.spec = spec
    self.goals = nn.Parameter(positions.clone())
    self.feedback = feedback
    self.histories = []
    self.register_buffer("active_action_mask", torch.tensor([True, True]))
    self.register_buffer("action_scale", torch.tensor(spec["action_scale"]).double())

  def sample_normalized_differentiable(self, history, trajectory, mask, **kwargs):
    step = len(self.histories)
    self.histories.append(history)
    first = self.goals[step] + self.feedback * history[:, -1, :2]
    # Only entry zero is valid execution. A rollout that executes the whole
    # chunk or takes a later entry will miss by hundreds of coordinate units.
    tail = first.new_full((len(history), self.spec["prediction_length"] - 1, 2), 900.)
    return torch.cat([first[:, None], tail], dim=1)


def _loss(model, inputs, **kwargs):
  fk = _CountingKinematics(model.spec["kinematics"]).double()
  executor = JointGoalExecutor.from_policy_spec(model.spec).double()
  result = closed_loop_tracking_loss(model, executor=executor, kinematics=fk, **inputs, **kwargs)
  return result, fk


def test_moving_reference_has_zero_derivative_loss_while_stopping_does_not(tmp_path):
  spec = _spec(tmp_path)
  inputs = _inputs(spec)
  oracle = _SequencePolicy(spec, inputs["reference_next_state"][0, :, :2])
  losses, fk = _loss(oracle, inputs)
  assert losses["velocity"] < 1e-24
  assert losses["acceleration"] < 1e-24
  assert losses["position"] < 1e-10
  assert losses["orientation"] < 1e-10
  assert fk.calls == 1
  assert len(oracle.histories) == 8
  torch.testing.assert_close(oracle.histories[1][:, -1], inputs["reference_next_state"][:, 0])
  stopped = _SequencePolicy(spec, torch.zeros(8, 2, dtype=torch.float64))
  stationary, _ = _loss(stopped, inputs)
  assert stationary["velocity"] > 0
  assert stationary["acceleration"] > 0


def test_last_frame_loss_backpropagates_through_all_eight_executed_states(tmp_path):
  spec = _spec(tmp_path)
  inputs = _inputs(spec, torch.zeros(8, 2, dtype=torch.float64))
  # All steps are executable, but only the final EEF position is supervised.
  blocks = inputs["trajectory"].reshape(2, 8, 5, 2, 11)
  blocks[:, :-1, :, :, 9] = 0
  blocks[..., 10] = 0
  goals = torch.zeros(8, 2, dtype=torch.float64)
  goals[0, 0] = .1
  model = _SequencePolicy(spec, goals, feedback=.7)
  losses, fk = _loss(model, inputs, velocity_weight=0, acceleration_weight=0, joint_limit_weight=0)
  losses["loss"].backward()
  expected = 2 * .1 * .7 ** 14 / .02 ** 2
  torch.testing.assert_close(model.goals.grad[0, 0], torch.tensor(expected, dtype=torch.float64))
  assert (model.goals.grad[:, 0] > 0).all()
  assert fk.calls == 1
  assert model.histories[-1][:, -1, 0].max() < .1


def test_reference_joint_labels_do_not_enter_the_closed_loop_policy(tmp_path):
  spec = _spec(tmp_path)
  inputs = _inputs(spec)
  goals = torch.zeros(8, 2, dtype=torch.float64)
  first = _SequencePolicy(spec, goals, feedback=.4)
  baseline, _ = _loss(first, inputs)
  altered = {key: value.clone() for key, value in inputs.items()}
  altered["reference_next_state"][..., :2] += 7000
  altered["reference_state"][..., :2] -= 9000
  second = _SequencePolicy(spec, goals, feedback=.4)
  changed, _ = _loss(second, altered)
  for expected, actual in zip(first.histories, second.histories, strict=True):
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
  for name in baseline:
    torch.testing.assert_close(baseline[name], changed[name], rtol=0, atol=0)


@pytest.mark.parametrize("checkpoint_flow", [False, True])
def test_real_flow_rollout_reaches_encoder_decoder_and_initial_history(tmp_path, checkpoint_flow):
  torch.manual_seed(14)
  spec = _spec(tmp_path)
  model = FlowJointPolicy(spec).double()
  inputs = _inputs(spec)
  inputs["initial_history"].requires_grad_()
  losses, fk = _loss(model, inputs, checkpoint_flow=checkpoint_flow)
  losses["loss"].backward()
  for parameter in [model.actor.encoders["trajectory"][0].weight, model.actor.decoder[0].weight]:
    assert parameter.grad is not None
    assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
  gradient = inputs["initial_history"].grad
  assert torch.isfinite(gradient).all()
  assert gradient[:, 0].abs().sum() > 0
  assert gradient[:, -1].abs().sum() > 0
  assert fk.calls == 1


def test_padding_nan_and_temporal_gaps_cannot_change_valid_loss_or_gradients(tmp_path):
  torch.manual_seed(19)
  spec = _spec(tmp_path)
  model = FlowJointPolicy(spec).double()
  inputs = _inputs(spec)
  # A zero current-target mask terminates the valid rollout prefix, even
  # though later rows still say valid. A preview gap likewise hides its tail.
  inputs["trajectory_mask"][:, 3, 0] = 0
  inputs["trajectory_mask"][:, 0, 2] = 0
  baseline, _ = _loss(model, inputs)
  baseline["loss"].backward()
  expected_gradients = [p.grad.clone() for p in model.parameters()]
  model.zero_grad(set_to_none=True)
  altered = {key: value.clone() for key, value in inputs.items()}
  altered["trajectory"][:, 3:] = torch.nan
  altered["trajectory"][:, 0, 2:] = torch.nan
  altered["reference_state"][:, 3:] = torch.nan
  altered["reference_next_state"][:, 3:] = torch.nan
  changed, _ = _loss(model, altered)
  changed["loss"].backward()
  for name in baseline:
    torch.testing.assert_close(baseline[name], changed[name], rtol=0, atol=0)
  for expected, parameter in zip(expected_gradients, model.parameters(), strict=True):
    assert torch.isfinite(parameter.grad).all()
    torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0)


def test_unconstrained_eef_fields_and_unknown_acceleration_labels_are_ignored(tmp_path):
  torch.manual_seed(31)
  spec = _spec(tmp_path)
  model = FlowJointPolicy(spec).double()
  inputs = _inputs(spec)
  blocks = inputs["trajectory"].reshape(2, 8, 5, 2, 11)
  blocks[..., 0, 9] = 0
  blocks[..., 1, 10] = 0
  inputs["acceleration_mask"].zero_()
  baseline, _ = _loss(model, inputs)
  altered = {key: value.clone() for key, value in inputs.items()}
  changed_blocks = altered["trajectory"].reshape(2, 8, 5, 2, 11)
  changed_blocks[..., 0, :3] = torch.nan
  changed_blocks[..., 1, 3:9] = torch.nan
  altered["reference_state"][..., 2:] = torch.nan
  changed, _ = _loss(model, altered)
  for name in baseline:
    torch.testing.assert_close(baseline[name], changed[name], rtol=0, atol=0)
  assert changed["acceleration"] == 0
  changed["loss"].backward()
  assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_all_masked_rollout_returns_finite_zero_and_zero_parameter_gradients(tmp_path):
  spec = _spec(tmp_path)
  model = FlowJointPolicy(spec).double()
  inputs = _inputs(spec)
  inputs["trajectory_mask"].zero_()
  inputs["trajectory"].fill_(torch.nan)
  inputs["reference_next_state"].fill_(torch.nan)
  inputs["reference_state"].fill_(torch.nan)
  losses, _ = _loss(model, inputs)
  assert all(torch.isfinite(value) and value == 0 for value in losses.values())
  losses["loss"].backward()
  assert all(torch.isfinite(p.grad).all() and (p.grad == 0).all() for p in model.parameters())
