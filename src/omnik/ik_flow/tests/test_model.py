"""History conditioning, chunk transport and joint-command semantics."""

from io import BytesIO

import pytest
import torch
from torch import nn

from omnik.ik_flow.model import FlowJointPolicy, conditional_flow_matching_loss


def _spec():
  return {
    "nv": 3, "eef_goal_dim": 4, "trajectory_length": 5,
    "prediction_length": 5,
    "hidden_dims": [16, 12], "latent_dim": 5, "history_length": 10,
    "action_scale": [2.0, 0.0, 0.5], "action_offset": [0.2, 0.7, -0.3],
    "flow_steps": 4,
  }


def _inputs(batch=4):
  return torch.randn(batch, 10, 6), torch.randn(batch, 5, 4), torch.ones(batch, 5)


def test_original_mlp_blocks_and_only_required_history_chunk_expansion():
  model = FlowJointPolicy(_spec())
  assert model.actor._task_names == ["trajectory"]
  assert model.actor._slot_fractions == [1.0]
  assert model.actor.history_length == 10
  linear = [layer for layer in model.actor.decoder if isinstance(layer, nn.Linear)]
  assert [(x.in_features, x.out_features) for x in linear] == [(81, 16), (16, 12), (12, 15)]
  encoder = [layer for layer in model.actor.encoders["trajectory"] if isinstance(layer, nn.Linear)]
  assert [(x.in_features, x.out_features) for x in encoder] == [(31, 16), (16, 12), (12, 5)]
  assert len([layer for layer in model.actor.decoder if isinstance(layer, nn.LayerNorm)]) == 2
  assert len([layer for layer in model.actor.decoder if isinstance(layer, nn.GELU)]) == 2


def test_flow_interpolation_and_loss_exclude_frozen_and_unavailable_coordinates():
  class Capture:
    spec = {"nv": 3, "prediction_length": 5}
    active_action_mask = torch.tensor([True, False, True])

    def flow_velocity(self, state, trajectory, mask, x_t, time):
      self.x_t, self.time = x_t, time
      return torch.zeros_like(x_t)

  model = Capture()
  state, trajectory, mask = _inputs(2)
  mask[0, 3:] = 0
  mask[1, 1:] = 0
  target = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3) + 3
  noise = torch.ones_like(target)
  time = torch.tensor([0.25, 0.75])
  loss = conditional_flow_matching_loss(
    model, state, trajectory, mask, target, noise=noise, time=time,
    target_mask=mask,
  )
  valid = mask.unsqueeze(-1) * model.active_action_mask
  expected_noise, expected_target = noise * valid, target * valid
  weight = time[:, None, None]
  assert torch.allclose(model.x_t, (1 - weight) * expected_noise + weight * expected_target)
  assert torch.equal(model.x_t[..., 1], torch.zeros(2, 5))
  assert torch.equal(model.x_t[mask == 0], torch.zeros(6, 3))
  assert torch.allclose(loss, ((expected_target - expected_noise).square() * valid).sum() / valid.sum())


def test_padding_labels_and_noise_cannot_change_the_valid_chunk_loss():
  torch.manual_seed(21)
  model = FlowJointPolicy(_spec()).eval()
  state, trajectory, mask = _inputs()
  mask[:, 3:] = 0
  target, noise = torch.randn(4, 5, 3), torch.randn(4, 5, 3)
  time = torch.full((4, 1), 0.4)
  first = conditional_flow_matching_loss(
    model, state, trajectory, mask, target, noise=noise, time=time,
  )
  target[:, 3:] += 10000
  noise[:, 3:] -= 10000
  second = conditional_flow_matching_loss(
    model, state, trajectory, mask, target, noise=noise, time=time,
    target_mask=mask,
  )
  assert torch.equal(first, second)


def test_euler_transport_decodes_all_five_goals_and_preserves_frozen_joints():
  model = FlowJointPolicy(_spec())
  for parameter in model.actor.decoder.parameters():
    parameter.data.zero_()
  final_linear = [layer for layer in model.actor.decoder if isinstance(layer, nn.Linear)][-1]
  velocity = torch.tensor([[0.25, 100., -0.5]]) * torch.arange(1, 6)[:, None]
  final_linear.bias.data.copy_(velocity.flatten())
  state, trajectory, mask = _inputs(3)
  noise = torch.tensor([[[0.1, 90., 0.2]]]).expand(3, 5, -1)
  action = model.sample_normalized(state, trajectory, mask, initial_noise=noise)
  expected = (noise + velocity) * model.active_action_mask
  assert action.shape == (3, 5, 3)
  assert torch.allclose(action, expected, atol=1e-6)
  joints = model(state, trajectory, mask, initial_noise=noise)
  assert torch.allclose(joints, expected * model.action_scale + model.action_offset, atol=1e-6)
  assert torch.equal(joints[..., 1], torch.full((3, 5), 0.7))


def test_old_state_history_and_available_trajectory_condition_the_velocity():
  torch.manual_seed(18)
  model = FlowJointPolicy(_spec()).eval()
  state, trajectory, mask = _inputs()
  x_t, time = torch.randn(4, 5, 3), torch.full((4, 1), 0.5)
  base = model.flow_velocity(state, trajectory, mask, x_t, time)
  older_changed = state.clone()
  older_changed[:, 0] += 0.5
  assert torch.equal(older_changed[:, -1], state[:, -1])
  changed_history = model.flow_velocity(older_changed, trajectory, mask, x_t, time)
  changed_goal = model.flow_velocity(state, trajectory + 0.5, mask, x_t, time)
  assert not torch.allclose(base, changed_history)
  assert not torch.allclose(base, changed_goal)
  mask[:, 3:] = 0
  altered = trajectory.clone()
  altered[:, 3:] += 100
  altered_noise = x_t.clone()
  altered_noise[:, 3:] -= 100
  assert torch.equal(
    model.flow_velocity(state, trajectory, mask, x_t, time),
    model.flow_velocity(state, altered, mask, altered_noise, time),
  )
  assert torch.equal(model.sample_normalized(state, trajectory, mask)[:, 3:], torch.zeros(4, 2, 3))


def test_normalization_default_sampling_and_state_dict_roundtrip_are_deterministic():
  torch.manual_seed(19)
  model = FlowJointPolicy(_spec())
  state, trajectory, mask = _inputs()
  model.update_normalization(state, trajectory, mask)
  model.eval()
  buffers = {name: value.clone() for name, value in model.named_buffers()}
  expected = model(state, trajectory, mask)
  assert expected.shape == (4, 5, 3)
  assert torch.isfinite(expected).all()
  assert torch.equal(expected, model(state, trajectory, mask))
  assert all(torch.equal(buffers[name], value) for name, value in model.named_buffers())
  stream = BytesIO()
  torch.save(model.state_dict(), stream)
  stream.seek(0)
  restored = FlowJointPolicy(_spec()).eval()
  restored.load_state_dict(torch.load(stream, weights_only=True))
  assert torch.equal(expected, restored(state, trajectory, mask))


def test_loss_reaches_history_encoder_and_sequence_decoder_parameters():
  model = FlowJointPolicy(_spec())
  state, trajectory, mask = _inputs()
  state.requires_grad_()
  loss = conditional_flow_matching_loss(model, state, trajectory, mask, torch.randn(4, 5, 3))
  loss.backward()
  encoder_gradient = model.actor.encoders["trajectory"][0].weight.grad
  decoder_gradient = model.actor.decoder[0].weight.grad
  assert encoder_gradient is not None and torch.isfinite(encoder_gradient).all()
  assert decoder_gradient is not None and torch.isfinite(decoder_gradient).all()
  assert encoder_gradient.abs().sum() > 0
  assert decoder_gradient.abs().sum() > 0
  assert state.grad[:, 0].abs().sum() > 0
  assert state.grad[:, -1].abs().sum() > 0


def test_history_and_prediction_shapes_are_explicit():
  model = FlowJointPolicy(_spec())
  state, trajectory, mask = _inputs()
  with pytest.raises(ValueError, match="history_length"):
    model(state[:, -1], trajectory, mask)
  with pytest.raises(ValueError, match="prediction_length"):
    model.sample_normalized(state, trajectory, mask, initial_noise=torch.randn(4, 3))
  with pytest.raises(ValueError, match="prediction_length"):
    conditional_flow_matching_loss(model, state, trajectory, mask, torch.randn(4, 3))
  bad_spec = _spec()
  bad_spec["prediction_length"] = 4
  with pytest.raises(ValueError, match="prediction_length"):
    FlowJointPolicy(bad_spec)
