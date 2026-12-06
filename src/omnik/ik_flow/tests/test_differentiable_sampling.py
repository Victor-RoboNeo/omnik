"""Inference-equivalent flow integration with complete rollout gradients."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from omnik.ik_flow.model import FlowJointPolicy
from omnik.omni_ik.env.execution import JointGoalExecutor


def _model():
  return FlowJointPolicy({
    "nv": 3, "eef_goal_dim": 4, "trajectory_length": 5,
    "history_length": 10, "prediction_length": 5,
    "hidden_dims": [16, 12], "latent_dim": 5, "flow_steps": 16,
    "action_scale": [2.0, 0.0, 0.5], "action_offset": [0.2, 0.7, -0.3],
  }).double().eval()


def _inputs():
  history = torch.randn(2, 10, 6, dtype=torch.float64, requires_grad=True)
  trajectory = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
  mask = torch.ones(2, 5, dtype=torch.float64)
  mask[0, 3:] = 0
  return history, trajectory, mask


@pytest.mark.parametrize("checkpoint_flow", [False, True])
def test_differentiable_samples_match_inference_and_reach_condition(checkpoint_flow):
  torch.manual_seed(117)
  model = _model()
  history, trajectory, mask = _inputs()
  expected = model.sample_normalized(history, trajectory, mask)
  actual = model.sample_normalized_differentiable(
    history, trajectory, mask, checkpoint_flow=checkpoint_flow,
  )
  assert not expected.requires_grad
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  assert torch.count_nonzero(actual[..., 1]) == 0
  assert torch.count_nonzero(actual[0, 3:]) == 0
  actual.square().sum().backward()
  for gradient in [
    model.actor.encoders["trajectory"][0].weight.grad,
    model.actor.decoder[0].weight.grad,
    history.grad[:, 0], history.grad[:, -1], trajectory.grad,
  ]:
    assert gradient is not None and torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0
  assert torch.count_nonzero(trajectory.grad[0, 3:]) == 0


def test_gradient_passes_through_every_one_of_the_sixteen_flow_steps():
  class LinearTransport(FlowJointPolicy):
    def _velocity(self, condition, x_t, time):
      velocity = (0.5 * x_t + self.transport_bias) * self.active_action_mask
      velocity.retain_grad()
      self.steps.append(velocity)
      return velocity

  model = LinearTransport(_model().spec).double().eval()
  model.transport_bias = nn.Parameter(torch.tensor(0.3, dtype=torch.float64))
  model.steps = []
  history, trajectory, mask = _inputs()
  result = model.sample_normalized_differentiable(history, trajectory, mask)
  result.sum().backward()
  assert len(model.steps) == 16
  for velocity in model.steps:
    assert velocity.grad is not None
    assert velocity.grad[..., model.active_action_mask].abs().sum() > 0
  # The full Euler recurrence x[k+1]=(1+0.5/16)x[k]+bias/16 has
  # this exact endpoint sensitivity. Detaching any intermediate step loses it.
  sensitivity = ((1 + 0.5 / 16) ** 16 - 1) / 0.5
  expected = mask.sum() * model.active_action_mask.sum() * sensitivity
  torch.testing.assert_close(model.transport_bias.grad, expected)


def test_checkpointing_preserves_samples_and_all_parameter_input_gradients():
  torch.manual_seed(118)
  plain = _model()
  rematerialized = deepcopy(plain)
  history, trajectory, mask = _inputs()
  second_history = history.detach().clone().requires_grad_()
  second_trajectory = trajectory.detach().clone().requires_grad_()
  noise = torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True)
  second_noise = noise.detach().clone().requires_grad_()
  expected = plain.sample_normalized_differentiable(
    history, trajectory, mask, initial_noise=noise,
  )
  actual = rematerialized.sample_normalized_differentiable(
    second_history, second_trajectory, mask, initial_noise=second_noise,
    checkpoint_flow=True,
  )
  torch.testing.assert_close(actual, expected, rtol=0, atol=0)
  expected.square().sum().backward()
  actual.square().sum().backward()
  for left, right in [
    (history.grad, second_history.grad),
    (trajectory.grad, second_trajectory.grad),
    (noise.grad, second_noise.grad),
    *[(left.grad, right.grad) for left, right in zip(
      plain.parameters(), rematerialized.parameters(), strict=True,
    )],
  ]:
    if left is None:
      assert right is None
    else:
      assert right is not None
      torch.testing.assert_close(left, right, rtol=1e-12, atol=1e-12)
  assert noise.grad[..., plain.active_action_mask].abs().sum() > 0
  assert torch.count_nonzero(noise.grad[..., ~plain.active_action_mask]) == 0
  assert torch.count_nonzero(noise.grad[0, 3:]) == 0


def test_eight_control_steps_retain_gradients_through_generated_history():
  torch.manual_seed(119)
  model = _model()
  history, trajectory, mask = _inputs()
  initial_history = history
  executor = JointGoalExecutor(
    model.spec["nv"], 1 / 30, model.spec["action_scale"], model.spec["action_offset"],
  ).double()
  previous_commands = []
  for _ in range(8):
    action = model.sample_normalized_differentiable(
      history, trajectory, mask, checkpoint_flow=True,
    )[:, 0]
    action.retain_grad()
    previous_commands.append(action)
    following = executor(history[:, -1], action)
    history = torch.cat([history[:, 1:], following[:, None]], dim=1)
  # Score the final reached positions only: earlier commands can contribute
  # solely through the generated state/history supplied to later commands.
  following[:, :model.spec["nv"]].square().sum().backward()
  assert torch.isfinite(initial_history.grad).all()
  assert initial_history.grad.abs().sum() > 0
  for action in previous_commands:
    assert action.grad is not None and torch.isfinite(action.grad).all()
    assert action.grad.abs().sum() > 0
