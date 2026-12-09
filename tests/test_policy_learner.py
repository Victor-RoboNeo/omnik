import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from omnik.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
  gae_returns,
)

NUM_ENVS = 2


class _DummyActor(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.zeros(()))

  def forward(self, obs: TensorDict) -> torch.Tensor:
    return obs["actor"] * self.weight


class _DummyRepresentation(nn.Module):
  dt = 1.0


class _TwoStepEnv:
  """Reward 1 per step; the first step terminates with probability 0.5."""

  max_step_reward = float("inf")

  def __init__(self):
    self.dynamics = nn.Linear(1, 1)
    self.representation = _DummyRepresentation()
    self.step_idx = 0

  def reset(self, batch: TensorDict) -> TensorDict:
    del batch
    self.step_idx = 0
    return self._obs()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    rewards = 1.0 + actions.squeeze(-1)
    term_prob = torch.full((NUM_ENVS,), 0.5 if self.step_idx == 0 else 0.0)
    self.step_idx += 1
    return self._obs(), rewards, term_prob

  def _obs(self) -> TensorDict:
    obs = {"actor": torch.zeros(NUM_ENVS, 1), "critic": torch.zeros(NUM_ENVS, 1)}
    return TensorDict(obs, batch_size=[NUM_ENVS])


class _ConstantCritic(nn.Module):
  def __init__(self, value: float):
    super().__init__()
    self.value = nn.Parameter(torch.tensor(value))

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return obs * 0.0 + self.value


def test_survival_masking_counts_current_transition_reward_before_done():
  learner = BpttPolicyLearner(
    _DummyActor(),
    _TwoStepEnv(),
    BpttPolicyLearnerCfg(horizon=2, gamma=1.0, survival_masking=True),
  )

  stats = learner.update([TensorDict({}, batch_size=[NUM_ENVS])])

  # Return 1 + (1 - 0.5) * 1, averaged over the horizon.
  assert stats["Policy/reward"].item() == pytest.approx(1.5 / 2)


def test_actor_critic_bootstraps_the_surviving_last_state():
  learner = ActorCriticPolicyLearner(
    _DummyActor(),
    _ConstantCritic(1.0),
    _TwoStepEnv(),
    ActorCriticPolicyLearnerCfg(horizon=2, gamma=0.99, survival_masking=True),
  )

  stats = learner.update([TensorDict({}, batch_size=[NUM_ENVS])])

  # Return 1 + 0.99 * 0.5 * 1, plus the value 1 discounted by 0.99^2 and by
  # survival 0.5, averaged over the horizon.
  assert stats["Policy/reward"].item() == pytest.approx((1.495 + 0.49005) / 2)
  assert torch.isfinite(stats["Policy/value_function"])


def test_gae_returns_discount_by_soft_done():
  returns = gae_returns(
    values=torch.zeros(2, 1),
    last_value=torch.zeros(1),
    rewards=torch.ones(2, 1),
    dones=torch.tensor([[0.5], [0.0]]),
    gamma=0.99,
    lam=1.0,
  )

  assert torch.allclose(returns, torch.tensor([[1.495], [1.0]]))


class _ChunkActor(nn.Module):
  def __init__(self, action_chunk):
    super().__init__()
    self.action_chunk = action_chunk
    self.commands = nn.Parameter(torch.arange(1.0, action_chunk + 1)[:, None])
    self.planning_states = []

  def forward(self, obs):
    self.planning_states.append(obs["critic"].detach().clone())
    actions = self.commands[None].expand(NUM_ENVS, -1, -1)
    return actions[:, 0] if self.action_chunk == 1 else actions


class _ChunkEnv:
  max_step_reward = float("inf")

  def __init__(self, horizon, *, terminal_reward=False):
    self.dynamics = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
      self.dynamics.weight.fill_(1.0)
    self.representation = _DummyRepresentation()
    self.horizon = horizon
    self.terminal_reward = terminal_reward
    self.actions = []

  def reset(self, batch):
    del batch
    self.state = torch.zeros(NUM_ENVS, 1)
    self.actions = []
    return self._obs()

  def step(self, action):
    assert action.shape == (NUM_ENVS, 1)
    self.actions.append(action.detach().clone())
    self.state = self.state + self.dynamics(action)
    if self.terminal_reward:
      reward = (-(self.state[:, 0] - 100).square()
                if len(self.actions) == self.horizon else self.state[:, 0] * 0)
    else:
      reward = action[:, 0]
    return self._obs(), reward, torch.zeros_like(reward)

  def _obs(self):
    return TensorDict({"actor": self.state, "critic": self.state},
                      batch_size=[NUM_ENVS])


@pytest.mark.parametrize("action_chunk", [1, 3, 5])
def test_bptt_consumes_every_chunk_head_and_replans_on_physical_frames(action_chunk):
  # K=3 deliberately does not divide the five-frame imagined rollout.
  actor, environment = _ChunkActor(action_chunk), _ChunkEnv(5, terminal_reward=True)
  learner = BpttPolicyLearner(
    actor, environment, BpttPolicyLearnerCfg(horizon=5, lr=0.0), device="cpu")

  learner.update([TensorDict({}, batch_size=[NUM_ENVS])])

  expected = torch.arange(5).remainder(action_chunk).float() + 1
  actual = torch.stack(environment.actions)[:, 0, 0]
  torch.testing.assert_close(actual, expected)
  assert len(actor.planning_states) == (5 + action_chunk - 1) // action_chunk
  for index, state in enumerate(actor.planning_states):
    torch.testing.assert_close(
      state, torch.full_like(state, expected[:index * action_chunk].sum()))
  # Only the terminal state earns reward. Every output head must receive the
  # temporal gradient through all subsequent physical world-model transitions.
  assert actor.commands.grad is not None
  assert torch.isfinite(actor.commands.grad).all()
  assert (actor.commands.grad.abs() > 0).all()
  assert environment.dynamics.weight.grad is None


def test_chunk_actor_critic_keeps_physical_frame_discount_and_bootstrap():
  actor, environment = _ChunkActor(3), _ChunkEnv(5)
  learner = ActorCriticPolicyLearner(
    actor, _ConstantCritic(1.0), environment,
    ActorCriticPolicyLearnerCfg(horizon=5, gamma=0.5, lr=0.0), device="cpu")

  stats = learner.update([TensorDict({}, batch_size=[NUM_ENVS])])

  expected_return = sum(0.5 ** t * value for t, value in enumerate([1, 2, 3, 1, 2]))
  expected_return += 0.5 ** 5
  assert stats["Policy/reward"].item() == pytest.approx(expected_return / 5)
  assert torch.isfinite(stats["Policy/value_function"])


@pytest.mark.parametrize("action_chunk", [0, -1, 6])
def test_chunk_must_fit_a_complete_bptt_rollout(action_chunk):
  actor = _DummyActor()
  actor.action_chunk = action_chunk
  with pytest.raises(ValueError, match="action_chunk"):
    BpttPolicyLearner(actor, _TwoStepEnv(), BpttPolicyLearnerCfg(horizon=5))
