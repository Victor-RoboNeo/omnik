"""Small CPU checks of the FlashSAC math, replay semantics and real updates."""

import io
import math

import pytest
import torch

from omnik.omni_ik.fk_policy.flashsac import (
  FlashSAC,
  FlashSACConfig,
  RewardNormalizer,
  project_distribution,
)
from omnik.omni_ik.fk_policy.networks import FlashActor, normalize_weights
from omnik.omni_ik.fk_policy.replay import ReplayBuffer


@pytest.fixture(scope="module", autouse=True)
def _small_cpu_threads():
  previous = torch.get_num_threads()
  torch.set_num_threads(1)
  yield
  torch.set_num_threads(previous)


def _learner(fixed_temperature=None):
  torch.manual_seed(9)
  cfg = FlashSACConfig(actor_hidden_dim=32, critic_hidden_dim=32,
                       actor_num_blocks=1, critic_num_blocks=1,
                       num_bins=21, use_amp=False, use_compile=False,
                       fixed_temperature=fixed_temperature)
  return FlashSAC(7, 3, cfg, device="cpu")


def _batch(count=16):
  return {
    "obs": torch.randn(count, 7), "next_obs": torch.randn(count, 7),
    "action": torch.randn(count, 3).tanh(), "reward": torch.randn(count),
    "terminated": torch.arange(count) % 5 == 0,
    "truncated": torch.arange(count) % 7 == 0,
  }


def test_categorical_projection_preserves_mass_at_support_endpoints():
  support = torch.linspace(-2.0, 2.0, 5)
  log_prob = torch.full((3, 5), -math.log(5.0))
  projected = project_distribution(
    log_prob, torch.tensor([-2.0, 0.0, 2.0]), torch.ones(3, dtype=torch.bool),
    torch.tensor([-100.0, 100.0, 0.0]), torch.tensor(0.01), support, 0.99)
  torch.testing.assert_close(projected.sum(-1), torch.ones(3))
  torch.testing.assert_close(projected, torch.eye(5)[[0, 2, 4]])


def test_only_true_termination_stops_bootstrap():
  # Row zero represents a time-limit truncation: terminated=False. The caller
  # retains its terminal next_obs, and the learner deliberately bootstraps it.
  support = torch.linspace(-1.0, 1.0, 5)
  log_prob = torch.full((2, 5), -100.0)
  log_prob[:, -1] = 0.0
  projected = project_distribution(
    log_prob, torch.zeros(2), torch.tensor([False, True]), torch.zeros(2),
    torch.tensor(0.0), support, 0.9)
  torch.testing.assert_close(projected.sum(-1), torch.ones(2))
  torch.testing.assert_close((projected * support).sum(-1), torch.tensor([0.9, 0.0]))


def test_terminal_bonus_is_included_before_return_normalizer_resets():
  normalizer = RewardNormalizer(0.99, 5.0, "cpu")
  normalizer.update(torch.tensor([1.0]), torch.tensor([False]), torch.tensor([False]))
  normalizer.update(torch.tensor([50.0]), torch.tensor([True]), torch.tensor([False]))
  torch.testing.assert_close(normalizer.max_abs_return, torch.tensor(50.99))
  torch.testing.assert_close(normalizer.returns, torch.zeros(1))
  # Normalization preserves the bonus/dense-reward ratio, without reward clipping.
  normalized = normalizer.normalize(torch.tensor([1.0, 50.0]))
  torch.testing.assert_close(normalized[1] / normalized[0], torch.tensor(50.0))
  assert normalized[1] > 0


def test_replay_wrap_keeps_terminal_next_observations_and_detaches():
  replay = ReplayBuffer(4, 2, 1, "cpu")
  for start in (0, 3):
    values = torch.arange(start, start + 3).float()
    obs = values[:, None].expand(-1, 2).clone().requires_grad_(True)
    replay.add(obs, values[:, None], values, obs + 100,
               values == 2, values == 4)
  assert len(replay) == 4
  assert set(replay.storage["reward"].tolist()) == {2.0, 3.0, 4.0, 5.0}
  torch.testing.assert_close(replay.storage["next_obs"], replay.storage["obs"] + 100)
  terminal = replay.storage["reward"] == 2
  assert replay.storage["terminated"][terminal].all()
  assert not replay.storage["obs"].requires_grad
  sample = replay.sample(16)
  assert sample["obs"].shape == (16, 2)
  restored = ReplayBuffer(4, 2, 1, "cpu")
  restored.load_state_dict(replay.state_dict())
  assert restored.position == replay.position
  for key in replay.storage:
    torch.testing.assert_close(restored.storage[key], replay.storage[key])


def test_tanh_policy_log_probability_remains_finite_when_saturated():
  actor = FlashActor(7, 3, width=32, blocks=1)
  normalize_weights(actor)
  with torch.no_grad():
    actor.mean_bias.fill_(100.0)
  action, log_probability = actor(torch.randn(16, 7), training=False)
  assert action.shape == (16, 3)
  assert ((action >= -1) & (action <= 1)).all()
  assert torch.isfinite(log_probability).all()
  (-log_probability.mean()).backward()
  assert all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())


def test_updates_change_actor_and_critic_with_exact_parameter_only_target_ema():
  learner = _learner()
  actor_before = [p.detach().clone() for p in learner.actor.parameters()]
  critic_before = [p.detach().clone() for p in learner.critic.parameters()]
  target_before = [p.detach().clone() for p in learner.target_critic.parameters()]
  batch = _batch()
  learner.observe_rewards(batch["reward"], batch["terminated"], batch["truncated"])
  first_metrics = learner.update(batch)
  for previous, current, source in zip(target_before, learner.target_critic.parameters(),
                                      learner.critic.parameters(), strict=True):
    torch.testing.assert_close(current, previous.lerp(source, learner.cfg.tau))
  second_metrics = learner.update(batch)
  assert any(not torch.equal(before, after) for before, after in
             zip(actor_before, learner.actor.parameters(), strict=True))
  assert any(not torch.equal(before, after) for before, after in
             zip(critic_before, learner.critic.parameters(), strict=True))
  assert "actor_loss" in first_metrics and "actor_loss" not in second_metrics
  assert all(torch.isfinite(value).all() for value in first_metrics.values())
  assert all(p.grad is None and not p.requires_grad for p in learner.target_critic.parameters())
  assert learner.critic.support.device.type == "cpu"
  assert learner.critic.support.shape == (21,)
  torch.testing.assert_close(learner.critic.embedder.weight.norm(dim=-1), torch.ones(2, 32))
  assert learner.critic.input_norm.running_mean.abs().sum() > 0
  assert learner.target_critic.input_norm.running_mean.abs().sum() > 0


@pytest.mark.parametrize("fixed_temperature", [None, 0.1])
def test_checkpoint_roundtrip_preserves_policy_optimizers_and_normalizer(fixed_temperature):
  learner = _learner(fixed_temperature)
  batch = _batch()
  learner.act(batch["obs"])
  learner.observe_rewards(batch["reward"], batch["terminated"], batch["truncated"])
  learner.update(batch)
  expected = learner.act(batch["obs"], deterministic=True)
  stream = io.BytesIO()
  torch.save(learner.checkpoint_state(), stream)
  stream.seek(0)
  restored = _learner(fixed_temperature)
  restored.load_checkpoint_state(torch.load(stream, weights_only=False))
  torch.testing.assert_close(restored.act(batch["obs"], deterministic=True), expected)
  torch.testing.assert_close(restored.reward_normalizer.scale(), learner.reward_normalizer.scale())
  assert restored.updates == 1
  assert restored.actor_optimizer.state
  assert restored.critic_optimizer.state
  torch.testing.assert_close(restored._noise_count, learner._noise_count)
  torch.testing.assert_close(restored.temperature, learner.temperature)
  if fixed_temperature is not None:
    assert not restored.temperature_optimizer.state
    assert not restored.log_temperature.requires_grad


def test_fixed_temperature_stays_constant_while_actor_and_critic_learn():
  learner = _learner(0.1)
  actor_before = [p.detach().clone() for p in learner.actor.parameters()]
  critic_before = [p.detach().clone() for p in learner.critic.parameters()]
  temperature_before = learner.temperature.clone()
  log_temperature_before = learner.log_temperature.detach().clone()
  for _ in range(8):
    metrics = learner.update(_batch())
    assert all(torch.isfinite(value).all() for value in metrics.values())
    assert torch.equal(metrics["temperature"], temperature_before)
    if "temperature_loss" in metrics:
      assert metrics["temperature_loss"].item() == 0.0
  assert torch.equal(learner.log_temperature, log_temperature_before)
  assert learner.log_temperature.grad is None
  assert not learner.temperature_optimizer.state
  assert any(not torch.equal(a, b) for a, b in zip(actor_before, learner.actor.parameters()))
  assert any(not torch.equal(a, b) for a, b in zip(critic_before, learner.critic.parameters()))


@pytest.mark.parametrize("value", [0.0, -0.1, float("inf"), float("nan"), True, "0.1"])
def test_fixed_temperature_rejects_invalid_values(value):
  with pytest.raises(ValueError):
    FlashSACConfig(fixed_temperature=value).validate()


def test_legacy_adaptive_checkpoint_remains_loadable():
  learner = _learner()
  learner.update(_batch())
  state = learner.checkpoint_state()
  del state["config"]["fixed_temperature"]
  restored = FlashSAC(7, 3, FlashSACConfig(**state["config"]), device="cpu")
  restored.load_checkpoint_state(state)
  torch.testing.assert_close(restored.temperature, learner.temperature)
  assert restored.temperature_optimizer.state


def test_repeated_exploration_noise_is_reset_per_environment():
  learner = _learner()
  obs = torch.randn(4, 7)
  learner.act(obs)
  learner._noise_duration.fill_(4)
  previous_noise = learner._noise.clone()
  learner.act(obs)
  torch.testing.assert_close(learner._noise, previous_noise)
  counts = learner._noise_count.clone()
  learner.act(obs, deterministic=True)
  torch.testing.assert_close(learner._noise_count, counts)
  learner.reset_noise(torch.tensor([False, True, False, True]))
  assert learner._noise_count[1] == 0 and learner._noise_count[3] == 0
  assert learner._noise_count[0] == counts[0]
