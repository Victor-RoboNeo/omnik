"""Imagined rollout values and Jacobians both come from the learned world model."""

import pytest
import torch
from tensordict import TensorDict
from torch import nn

from omnik.omni_ik.env.execution import JointGoalExecutor
from omnik.omni_ik.env.rollout_env import IKTrajectoryWorldModelEnv
from omnik.omni_ik.policy.policy import TrajectoryPolicy


def test_active_action_order_holds_inactive_feedback_and_preserves_gradients():
  execute = JointGoalExecutor(
    4, 0.1, [2., 3.], [.1, .2], action_dof_indices=[2, 0],
  ).double()
  state = torch.tensor([[.3, .7, -.2, -.4, 9., 8., 7., 6.]], dtype=torch.float64)
  action = torch.tensor([[.5, -.5]], dtype=torch.float64, requires_grad=True)
  assert execute.action_dim == 2
  decoded = execute.decode(action)
  torch.testing.assert_close(decoded, torch.tensor([[-1.3, 0., 1.1, 0.]], dtype=torch.float64))
  torch.testing.assert_close(execute.encode(decoded), action)
  result = execute(state, action)
  torch.testing.assert_close(result[:, :4], torch.tensor([[-1.3, .7, 1.1, -.4]], dtype=torch.float64))
  torch.testing.assert_close(result[:, 4:], torch.tensor([[-16., 0., 13., 0.]], dtype=torch.float64))
  result[:, :4].sum().backward()
  torch.testing.assert_close(action.grad, torch.tensor([[2., 3.]], dtype=torch.float64))


@pytest.mark.parametrize("action_chunk", [1, 3])
@pytest.mark.parametrize("joint_goal_dropout", [False, True])
def test_policy_outputs_only_configured_active_dofs(action_chunk, joint_goal_dropout):
  policy = TrajectoryPolicy({
    "nv": 4, "action_dim": 2, "action_dof_indices": [2, 0],
    "trajectory_length": 5, "eef_goal_dim": 11,
    "joint_goal_dropout": joint_goal_dropout, "latent_dim": 4,
    "hidden_dims": [16, 8], "latent_bc_weight": 0., "history_length": 1,
    "action_chunk": action_chunk,
  }).eval()
  output = policy(torch.zeros(3, 1, 8), torch.zeros(3, 5, 11))
  expected_shape = (3, 2) if action_chunk == 1 else (3, action_chunk, 2)
  assert output.shape == expected_shape
  assert policy.action_dim == 2
  assert policy.actor.action_dim == 2
  assert policy.actor.action_chunk == action_chunk
  assert policy.spec["action_chunk"] == action_chunk
  assert torch.isfinite(output).all()
  observations = TensorDict({
    "history": torch.zeros(3, 1, 8),
    "goal_motion": torch.zeros(3, 8),
    "goal_trajectory": torch.zeros(3, 5 * 12 + 8),
    "joint_goal_mask": torch.zeros(3, 1),
  }, batch_size=[3])
  eager = policy.actor(observations)
  assert eager.shape == expected_shape
  eager.sum().backward()
  eager_gradients = [None if parameter.grad is None else parameter.grad.clone()
                     for parameter in policy.actor.parameters()]
  policy.actor.zero_grad(set_to_none=True)
  compiled_actor = torch.compile(policy.actor, backend="aot_eager", fullgraph=True)
  compiled = compiled_actor(observations)
  assert compiled.shape == expected_shape
  torch.testing.assert_close(compiled, eager)
  compiled.sum().backward()
  for parameter, expected_gradient in zip(policy.actor.parameters(), eager_gradients, strict=True):
    if expected_gradient is None:
      assert parameter.grad is None
    else:
      torch.testing.assert_close(parameter.grad, expected_gradient)
  # The decoder contains a separate supervised output for every future frame.
  torch.testing.assert_close(
    policy.actor.decoder[-1].bias.grad.reshape(action_chunk, 2),
    torch.full((action_chunk, 2), 3.),
  )


def test_policy_rejects_invalid_action_chunk():
  with pytest.raises(ValueError, match="action_chunk"):
    TrajectoryPolicy({
      "nv": 4, "action_dim": 2, "action_dof_indices": [2, 0],
      "trajectory_length": 5, "eef_goal_dim": 11, "latent_dim": 4,
      "hidden_dims": [16, 8], "latent_bc_weight": 0., "history_length": 1,
      "action_chunk": 0,
    })


class _AuxRepresentation:
  dt = 1 / 30

  def extract_aux_state(self, state):
    # A nonempty auxiliary channel also exercises its autoregressive dynamics.
    return 2 + .5 * state[..., :1]


class _LinearKinematics(nn.Module):
  """Two translational joints and one identity-oriented body for the reward."""

  def __init__(self):
    super().__init__()
    self.register_buffer("soft_joint_pos_limits", torch.tensor([[-2., 2.], [-2., 2.]]))

  def body_state(self, state):
    zero = torch.zeros_like(state[..., :1])
    pos = torch.cat([state[..., :2], zero], dim=-1)
    quat = torch.cat([torch.ones_like(zero), zero, zero, zero], dim=-1)
    velocity = torch.cat([state[..., 2:], zero], dim=-1)
    return (
      torch.cat([pos, quat], dim=-1),
      pos.unsqueeze(-2),
      quat.unsqueeze(-2),
      velocity.unsqueeze(-2),
      torch.zeros_like(pos).unsqueeze(-2),
    )


class _WrongDifferentiableWorldModel(nn.Module):
  """A deliberately wrong predictor with a known, nonexecutor Jacobian."""

  def __init__(self):
    super().__init__()
    self.register_buffer("state_jacobian", torch.tensor([
      [2., 0., 1., 0.],
      [0., 3., 0., 1.],
      [1., 0., 4., 0.],
      [0., 1., 0., 5.],
    ]))
    self.register_buffer("action_jacobian", torch.tensor([
      [2., 3.], [5., -7.], [11., 13.], [-17., 19.],
    ]))
    # Large errors make it unambiguous whether the imagined rollout uses the
    # world model or replaces its forward values with the canonical executor.
    self.register_buffer("bias", torch.tensor([1e8, -3e8, 7e8, -9e8]))
    self.register_buffer("aux_action_jacobian", torch.tensor([[6., -2.]]))

  def forward(self, state, action, aux, sim_ctx):
    predicted = state @ self.state_jacobian.T + action @ self.action_jacobian.T + self.bias
    predicted_aux = 3 * aux + action @ self.aux_action_jacobian.T + self.bias[:1]
    return predicted_aux, predicted


def _starts(dtype, horizon=1):
  state = torch.tensor([[.13, -.27, .4, -.6], [-.31, .29, -.2, .8]], dtype=dtype)
  reference = state[:, None].repeat(1, horizon + 2, 1)
  reference_bodies = TensorDict(dict(zip(
    ("root", "pos", "quat", "linvel", "angvel"),
    _LinearKinematics().to(dtype=dtype).body_state(reference),
  )), batch_size=[2, horizon + 2])
  return TensorDict({
    "state": state,
    "history": state[:, None].repeat(1, 2, 1),
    # One executed step plus the terminal critic's following reference.
    "reference_state": reference,
    "reference_bodies": reference_bodies,
    "trajectory": torch.zeros(2, horizon + 1, 1, 11, dtype=dtype),
    "trajectory_mask": torch.ones(2, horizon + 1, 1, dtype=dtype),
    "prev_action": torch.zeros(2, 2, dtype=dtype),
  }, batch_size=[2])


def _per_sample_jacobian(output, inputs):
  # Every fixture operation is batch-independent; each row below is one
  # output channel's derivative for every individual sample.
  return torch.stack([
    torch.autograd.grad(channel.sum(), inputs, retain_graph=True)[0]
    for channel in output.unbind(-1)
  ], dim=1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rollout_uses_learned_wm_forward_and_jacobian(dtype):
  representation = _AuxRepresentation()
  dynamics = _WrongDifferentiableWorldModel().to(dtype=dtype)
  executor = JointGoalExecutor(2, representation.dt, [2., .5], [-.1, .2]).to(dtype=dtype)
  env = IKTrajectoryWorldModelEnv(
    dynamics, representation, _LinearKinematics().to(dtype=dtype), executor=executor,
  )
  env.reset(_starts(dtype))
  initial = env.rep_state.detach().clone().requires_grad_()
  env.rep_state = initial
  action = torch.tensor([[.17, -.61], [-.43, .23]], dtype=dtype, requires_grad=True)
  predicted_aux, predicted = dynamics(
    initial, action, env.aux_state, initial.new_empty((len(initial), 0)),
  )
  canonical = executor(initial, action)
  canonical_aux = representation.extract_aux_state(canonical)

  observation, reward, term_prob = env.step(action)

  assert torch.equal(env.rep_state, predicted)
  assert torch.equal(env.aux_state, predicted_aux)
  assert torch.equal(observation["history"][:, -1], predicted)
  assert not torch.equal(env.rep_state, canonical)
  assert not torch.equal(env.aux_state, canonical_aux)
  assert torch.isfinite(reward).all() and torch.isfinite(term_prob).all()

  action_jacobian = _per_sample_jacobian(env.rep_state, action)
  state_jacobian = _per_sample_jacobian(env.rep_state, initial)
  aux_jacobian = _per_sample_jacobian(env.aux_state, action)
  torch.testing.assert_close(
    action_jacobian, dynamics.action_jacobian.expand(2, -1, -1), rtol=0, atol=0,
  )
  torch.testing.assert_close(
    state_jacobian, dynamics.state_jacobian.expand(2, -1, -1), rtol=0, atol=0,
  )
  torch.testing.assert_close(
    aux_jacobian, dynamics.aux_action_jacobian.expand(2, -1, -1), rtol=0, atol=0,
  )
  assert not torch.equal(action_jacobian, _per_sample_jacobian(canonical, action))
  assert not torch.equal(state_jacobian, _per_sample_jacobian(canonical, initial))
  assert not torch.equal(aux_jacobian, _per_sample_jacobian(canonical_aux, action))

  gap = predicted.detach() - canonical.detach()
  diagnostics = env.auxiliary_stats()
  expected = {
    "wm_position_gap_rmse": gap[:, :2].square().mean().sqrt(),
    "wm_velocity_gap_rmse": gap[:, 2:].square().mean().sqrt(),
  }
  assert diagnostics.keys() == expected.keys()
  for name, value in diagnostics.items():
    torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    assert torch.isfinite(value) and value > 0
    assert not value.requires_grad
  assert not torch.equal(predicted.detach(), canonical.detach())
  assert not torch.equal(predicted_aux.detach(), canonical_aux.detach())


def test_compiled_rollout_preserves_32_step_values_and_bptt():
  dynamics = _WrongDifferentiableWorldModel().double()
  with torch.no_grad():
    dynamics.state_jacobian.mul_(.01)
    dynamics.action_jacobian.mul_(.01)
    dynamics.bias.zero_()
  representation = _AuxRepresentation()
  environments = [
    IKTrajectoryWorldModelEnv(
      dynamics, representation, _LinearKinematics().double(),
      executor=JointGoalExecutor(2, representation.dt, [2., .5], [-.1, .2]).double(),
    )
    for _ in range(2)
  ]
  compiled = environments[1]
  compiled.step = torch.compile(compiled.step, backend="aot_eager", fullgraph=True)
  compiled.reset = torch.compile(compiled.reset, backend="aot_eager", fullgraph=True)
  source = torch.linspace(-.1, .1, 2 * 32 * 2, dtype=torch.float64).reshape(2, 32, 2)
  actions = [source.clone().requires_grad_(), source.clone().requires_grad_()]
  results = []
  for environment, action in zip(environments, actions):
    environment.reset(_starts(torch.float64, horizon=32))
    total_reward = 0.
    for frame in range(32):
      _, reward, _ = environment.step(action[:, frame])
      total_reward = total_reward + reward.sum()
    loss = total_reward + environment.rep_state.square().sum()
    loss.backward()
    results.append(environment.rep_state.detach())
    assert int(environment.frame) == 32
    assert torch.isfinite(action.grad).all()
  torch.testing.assert_close(results[1], results[0], rtol=1e-8, atol=1e-10)
  torch.testing.assert_close(actions[1].grad, actions[0].grad, rtol=1e-7, atol=1e-9)
