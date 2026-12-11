"""FlashSAC learner for exact kinematic environments; no WM or FK backward.

Algorithm adapted from the MIT-licensed Holiday-Robot/FlashSAC implementation,
commit 87edc9061150ae9e962dd84e6544e27a1554b3ab. The full upstream notice is
preserved in ``networks.py``. This adapter keeps its normalized residual
networks, twin categorical Q, clipped-distribution target, joint current/next
batch normalization, optional automatic temperature and temporally repeated noise.

Integration differences: one-step replay, BF16 instead of FP16/scaler,
per-environment repeat counters, and explicit pre-reset terminal observations.
Compilation is optional to keep short runs and CPU validation inexpensive.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .distributed import DistributedContext
from .networks import FlashActor, FlashCritic, UnitBatchNorm, normalize_weights


@dataclass
class FlashSACConfig:
  actor_hidden_dim: int = 128
  critic_hidden_dim: int = 256
  actor_num_blocks: int = 2
  critic_num_blocks: int = 2
  num_bins: int = 101
  value_min: float = -5.0
  value_max: float = 5.0
  gamma: float = 0.99
  tau: float = 0.01
  learning_rate: float = 3e-4
  learning_rate_end: float = 1.5e-4
  decay_updates: int = 1_000_000
  actor_update_period: int = 2
  initial_temperature: float = 0.01
  fixed_temperature: float | None = None
  target_sigma: float = 0.15
  bc_alpha: float = 0.0
  noise_zeta_mu: float = 2.0
  noise_zeta_max: int = 16
  use_amp: bool = True
  use_compile: bool = False
  compile_mode: str = "default"
  normalize_reward: bool = True
  normalized_return_max: float = 5.0
  grad_clip: float = 10.0

  def validate(self):
    integers = (self.actor_hidden_dim, self.critic_hidden_dim, self.num_bins,
                self.actor_update_period, self.noise_zeta_max)
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in integers):
      raise ValueError("Network widths, bins, update period and noise horizon must be positive integers")
    if self.num_bins < 2 or self.value_min >= self.value_max:
      raise ValueError("Categorical support must contain >=2 ordered bins")
    if min(self.actor_num_blocks, self.critic_num_blocks, self.decay_updates) < 0:
      raise ValueError("Block counts and decay_updates must be nonnegative")
    values = [v for v in asdict(self).values() if isinstance(v, float)]
    if not all(math.isfinite(v) for v in values):
      raise ValueError("FlashSAC settings must be finite")
    if not 0 <= self.gamma <= 1 or not 0 < self.tau <= 1:
      raise ValueError("gamma must be in [0,1] and tau in (0,1]")
    if min(self.learning_rate, self.learning_rate_end, self.initial_temperature,
           self.target_sigma, self.normalized_return_max, self.grad_clip) <= 0:
      raise ValueError("Learning rates, temperature, scales and gradient clip must be positive")
    if self.bc_alpha < 0 or self.noise_zeta_mu <= 0:
      raise ValueError("bc_alpha must be nonnegative and zeta exponent positive")
    if self.fixed_temperature is not None and (
        isinstance(self.fixed_temperature, bool)
        or not isinstance(self.fixed_temperature, (int, float))
        or not math.isfinite(self.fixed_temperature) or self.fixed_temperature <= 0):
      raise ValueError("fixed_temperature must be finite and positive, or null for adaptive temperature")

  def to_dict(self):
    return asdict(self)


def project_distribution(log_probs, reward, terminated, next_log_prob,
                         temperature, support, gamma: float):
  """C51 Bellman projection; truncations deliberately do not stop bootstrap."""
  low, high = support[0], support[-1]
  bins = support.numel()
  targets = (reward[:, None] + gamma * (~terminated.bool()).float()[:, None]
             * (support[None] - temperature * next_log_prob[:, None]))
  fractional = ((targets.clamp(low, high) - low) / ((high - low) / (bins - 1)))
  fractional = fractional.clamp(0, bins - 1)
  lower = fractional.floor().long()
  upper = (lower + 1).clamp(max=bins - 1)
  mix = fractional - lower.float()
  probabilities = log_probs.float().exp()
  result = torch.zeros_like(probabilities)
  result.scatter_add_(1, lower, probabilities * (1.0 - mix))
  result.scatter_add_(1, upper, probabilities * mix)
  return result


class RewardNormalizer:
  """Scale rewards, preserving their ratios and terminal bonuses without clipping.

  Return statistics include the terminal reward in its complete discounted
  episode accumulator, then reset that environment's accumulator. Sampling old
  replay uses the *current* common scale, as in the upstream implementation.
  """

  def __init__(self, gamma: float, maximum: float, device, distributed=None):
    self.gamma, self.maximum, self.device = gamma, maximum, torch.device(device)
    self.distributed = distributed
    self.returns = torch.zeros(0, device=device)
    self.mean = torch.zeros((), device=device)
    self.var = torch.ones((), device=device)
    self.count = torch.zeros((), device=device)
    self.max_abs_return = torch.zeros((), device=device)

  @torch.no_grad()
  def update(self, reward, terminated, truncated):
    if self.returns.shape != reward.shape:
      self.returns = torch.zeros_like(reward)
    values = self.gamma * self.returns + reward
    count = reward.numel()
    if self.distributed is not None and self.distributed.enabled:
      # Float64 sufficient statistics avoid cancellation when combining return
      # distributions from independent local trajectory/replay populations.
      wide = values.double()
      stats = torch.stack([wide.sum(), wide.square().sum(), wide.new_tensor(count)])
      self.distributed.sum(stats)
      count = stats[2]
      safe_count = count.clamp_min(1)
      batch_mean = stats[0] / safe_count
      batch_var = (stats[1] / safe_count - batch_mean.square()).clamp_min(0)
      maximum = values.abs().max() if values.numel() else self.max_abs_return.new_zeros(())
      self.distributed.max(maximum)
      delta = batch_mean - self.mean
      total = self.count + count
      safe_total = total.clamp_min(1)
      new_mean = self.mean + delta * (count / safe_total)
      new_var = (self.var * self.count + batch_var * count
        + delta.square() * self.count * count / safe_total) / safe_total
      self.mean.copy_(torch.where(count > 0, new_mean, self.mean))
      self.var.copy_(torch.where(count > 0, new_var.clamp_min(0), self.var))
      self.count.copy_(total)
      self.max_abs_return.copy_(torch.maximum(self.max_abs_return, maximum))
      self.returns = torch.where(terminated | truncated, torch.zeros_like(values), values)
      return
    if count == 0:
      return
    batch_mean, batch_var = values.mean(), values.var(correction=0)
    delta = batch_mean - self.mean
    total = self.count + count
    new_mean = self.mean + delta * (count / total)
    new_var = (self.var * self.count + batch_var * count
               + delta.square() * self.count * count / total) / total
    self.mean.copy_(new_mean)
    self.var.copy_(new_var.clamp_min(0))
    self.count.copy_(total)
    self.max_abs_return.copy_(torch.maximum(self.max_abs_return, values.abs().max()))
    self.returns = torch.where(terminated | truncated, torch.zeros_like(values), values)

  def scale(self):
    return torch.maximum(torch.sqrt(self.var + 1e-8),
                         self.max_abs_return / self.maximum).clamp_min(1e-6)

  def normalize(self, reward):
    return reward / self.scale()

  def state_dict(self):
    return {key: getattr(self, key).clone() for key in
            ("returns", "mean", "var", "count", "max_abs_return")}

  def load_state_dict(self, state):
    for key, value in state.items():
      setattr(self, key, value.to(self.device).clone())


class FlashSAC(nn.Module):
  def __init__(self, obs_dim: int, action_dim: int,
               cfg: FlashSACConfig | None = None, device="cuda", *, distributed=None):
    super().__init__()
    self.cfg = copy.deepcopy(cfg or FlashSACConfig())
    self.cfg.validate()
    self.device = torch.device(device)
    self.distributed = distributed or DistributedContext(device=self.device)
    self.obs_dim, self.action_dim = int(obs_dim), int(action_dim)
    if min(self.obs_dim, self.action_dim) < 1:
      raise ValueError("Observation and action dimensions must be positive")
    cfg = self.cfg
    if self.distributed.enabled and cfg.use_compile:
      raise ValueError("Multi-GPU FlashSAC currently requires flashsac.use_compile=false; compile_fk remains available")
    self.actor = FlashActor(obs_dim, action_dim, cfg.actor_hidden_dim,
                            cfg.actor_num_blocks).to(device)
    self.critic = FlashCritic(obs_dim, action_dim, cfg.critic_hidden_dim,
                              cfg.critic_num_blocks, cfg.num_bins,
                              cfg.value_min, cfg.value_max).to(device)
    normalize_weights(self.actor)
    normalize_weights(self.critic)
    self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
    temperature = cfg.initial_temperature if cfg.fixed_temperature is None else cfg.fixed_temperature
    self.log_temperature = nn.Parameter(torch.tensor(
      math.log(temperature), device=device), requires_grad=cfg.fixed_temperature is None)
    # Nonpersistent keeps existing adaptive checkpoint model keys compatible.
    self.register_buffer("_constant_temperature", None if cfg.fixed_temperature is None
      else torch.tensor(float(cfg.fixed_temperature), device=device), persistent=False)
    fused = self.device.type == "cuda"
    self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.learning_rate,
                                             fused=fused)
    self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg.learning_rate,
                                              fused=fused)
    self.temperature_optimizer = torch.optim.Adam([self.log_temperature],
                                                   lr=cfg.learning_rate, fused=fused)
    self.target_entropy = (0.5 * action_dim
                           * math.log(2 * math.pi * math.e * cfg.target_sigma**2))
    self.reward_normalizer = RewardNormalizer(cfg.gamma, cfg.normalized_return_max,
      device, distributed=self.distributed)
    for module in self.modules():
      if isinstance(module, UnitBatchNorm):
        module.distributed = self.distributed
    self.distributed.broadcast_model(self)
    self.updates = 0
    self._noise = self._noise_count = self._noise_duration = None
    lengths = torch.arange(1, cfg.noise_zeta_max + 1, device=device).float()
    mass = lengths.pow(-cfg.noise_zeta_mu)
    self._zeta_cdf = (mass / mass.sum()).cumsum(0)
    self._actor_forward = self.actor.forward
    self._actor_parameters = self.actor.distribution_parameters
    self._critic_forward = self.critic.forward
    self._target_forward = self.target_critic.forward
    if cfg.use_compile and self.device.type == "cuda":
      self._actor_forward = torch.compile(self._actor_forward, mode=cfg.compile_mode)
      self._actor_parameters = torch.compile(self._actor_parameters, mode=cfg.compile_mode)
      self._critic_forward = torch.compile(self._critic_forward, mode=cfg.compile_mode)
      self._target_forward = torch.compile(self._target_forward, mode=cfg.compile_mode)

  @property
  def temperature(self):
    if self._constant_temperature is not None:
      return self._constant_temperature
    return self.log_temperature.exp()

  def _autocast(self):
    return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                          enabled=self.cfg.use_amp and self.device.type == "cuda")

  @torch.no_grad()
  def act(self, obs, deterministic: bool = False):
    if obs.ndim != 2 or obs.shape[1] != self.obs_dim:
      raise ValueError("Policy observations must be [batch, obs_dim]")
    with self._autocast():
      mean, log_std = self._actor_parameters(obs, training=False)
    if deterministic:
      return mean.tanh()
    if self._noise is None or self._noise.shape != mean.shape:
      self._noise = torch.zeros_like(mean)
      self._noise_count = torch.zeros((mean.shape[0], 1), device=mean.device, dtype=torch.long)
      self._noise_duration = torch.ones_like(self._noise_count)
    reset = (self._noise_count == 0) | (self._noise_count >= self._noise_duration)
    proposed_noise = torch.randn_like(mean)
    uniform = torch.rand((mean.shape[0], 1), device=mean.device)
    duration = torch.searchsorted(self._zeta_cdf, uniform).add(1)
    duration.clamp_(max=self.cfg.noise_zeta_max)
    self._noise = torch.where(reset, proposed_noise, self._noise)
    self._noise_duration = torch.where(reset, duration, self._noise_duration)
    self._noise_count = torch.where(reset, torch.zeros_like(self._noise_count),
                                    self._noise_count) + 1
    return (mean + log_std.exp() * self._noise).tanh()

  @torch.no_grad()
  def reset_noise(self, done_mask):
    if self._noise_count is not None:
      if done_mask.shape != self._noise_count.shape[:1]:
        raise ValueError("Noise reset mask must be [num_envs]")
      self._noise_count.masked_fill_(done_mask[:, None], 0)

  def observe_rewards(self, reward, terminated, truncated):
    if self.cfg.normalize_reward:
      self.reward_normalizer.update(reward.detach(), terminated.bool(), truncated.bool())

  def _set_learning_rate(self):
    cfg = self.cfg
    fraction = min(self.updates / max(cfg.decay_updates, 1), 1.0)
    if cfg.decay_updates == 0:
      fraction = 0.0
    learning_rate = (cfg.learning_rate_end + 0.5 * (cfg.learning_rate - cfg.learning_rate_end)
                     * (1.0 + math.cos(math.pi * fraction)))
    for optimizer in (self.actor_optimizer, self.critic_optimizer, self.temperature_optimizer):
      for group in optimizer.param_groups:
        group["lr"] = learning_rate

  def _update_actor(self, obs, next_obs, replay_action):
    batch_size = obs.shape[0]
    self.actor_optimizer.zero_grad(set_to_none=True)
    self.critic.requires_grad_(False)
    try:
      with self._autocast():
        actions_all, log_prob_all = self._actor_forward(
          torch.cat([obs, next_obs], dim=0), training=True)
        actions, log_prob = actions_all[:batch_size], log_prob_all[:batch_size]
        values, _ = self._critic_forward(obs, actions, training=False)
        value = values.min(dim=0).values
        actor_loss = (self.temperature.detach() * log_prob - value).mean()
        if self.cfg.bc_alpha:
          actor_loss = (actor_loss + self.cfg.bc_alpha * value.abs().mean().detach()
                        * (actions - replay_action).square().mean())
      actor_loss.backward()
      self.distributed.average_gradients(self.actor.parameters())
      actor_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip,
        error_if_nonfinite=True)
      self.actor_optimizer.step()
    finally:
      self.critic.requires_grad_(True)
    normalize_weights(self.actor)
    entropy = -log_prob.detach().mean()
    temperature_loss = entropy.new_zeros(())
    if self.cfg.fixed_temperature is None:
      temperature_loss = self.temperature * (entropy - self.target_entropy)
      self.temperature_optimizer.zero_grad(set_to_none=True)
      temperature_loss.backward()
      self.distributed.average_gradients([self.log_temperature])
      self.temperature_optimizer.step()
      with torch.no_grad():
        self.log_temperature.clamp_(-20.0, 5.0)
    return {"actor_loss": actor_loss.detach(), "actor_grad_norm": actor_norm.detach(),
            "entropy": entropy, "temperature_loss": temperature_loss.detach()}

  def update(self, batch):
    """One gradient update; all reward/environment tensors are detached here."""
    obs = batch["obs"].detach()
    next_obs = batch["next_obs"].detach()
    action = batch["action"].detach()
    reward = batch["reward"].detach().float()
    terminated = batch["terminated"].detach().bool()
    if obs.shape[0] < 1:
      raise ValueError("Cannot update on an empty batch")
    self._set_learning_rate()
    if self.cfg.normalize_reward:
      reward = self.reward_normalizer.normalize(reward)
    metrics = {}
    if self.updates % self.cfg.actor_update_period == 0:
      metrics.update(self._update_actor(obs, next_obs, action))
    with torch.no_grad(), self._autocast():
      next_action, next_log_prob = self._actor_forward(next_obs, training=False)
      combined_obs = torch.cat([obs, next_obs], dim=0)
      combined_action = torch.cat([action, next_action], dim=0)
      all_values, all_log_probs = self._target_forward(
        combined_obs, combined_action, training=True)
      next_values = all_values[:, obs.shape[0]:]
      next_distributions = all_log_probs[:, obs.shape[0]:]
      minimum_index = next_values.argmin(dim=0)
      target_log_probs = next_distributions.gather(
        0, minimum_index[None, :, None].expand(1, -1, self.cfg.num_bins))[0]
      target = project_distribution(
        target_log_probs, reward, terminated, next_log_prob,
        self.temperature, self.critic.support, self.cfg.gamma)
    self.critic_optimizer.zero_grad(set_to_none=True)
    with self._autocast():
      _, current_log_probs = self._critic_forward(
        combined_obs, combined_action, training=True)
      predicted = current_log_probs[:, :obs.shape[0]]
      critic_loss = -(target[None] * predicted).sum(-1).mean()
    critic_loss.backward()
    self.distributed.average_gradients(self.critic.parameters())
    critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip,
      error_if_nonfinite=True)
    self.critic_optimizer.step()
    normalize_weights(self.critic)
    with torch.no_grad():
      # BN buffers update from the target network's own joint current/next
      # batches; only trainable parameters receive Polyak averaging upstream.
      torch._foreach_lerp_(list(self.target_critic.parameters()),
                           list(self.critic.parameters()), self.cfg.tau)
    self.updates += 1
    metrics.update(critic_loss=critic_loss.detach(), critic_grad_norm=critic_norm.detach(),
                   temperature=self.temperature.detach(),
                   reward_scale=self.reward_normalizer.scale().detach(),
                   target_mass_error=(target.sum(-1) - 1).abs().max().detach(),
                   target_edge_mass=(target[:, 0] + target[:, -1]).mean().detach())
    return metrics

  def checkpoint_state(self):
    state = {"format": "omniik-fk-flashsac-v1", "obs_dim": self.obs_dim,
             "action_dim": self.action_dim, "config": self.cfg.to_dict(),
             "model": self.state_dict(), "updates": self.updates,
             "actor_optimizer": self.actor_optimizer.state_dict(),
             "critic_optimizer": self.critic_optimizer.state_dict(),
             "temperature_optimizer": self.temperature_optimizer.state_dict(),
             "reward_normalizer": self.reward_normalizer.state_dict(),
             "torch_rng": torch.get_rng_state(),
             "noise": self._noise, "noise_count": self._noise_count,
             "noise_duration": self._noise_duration}
    if self.device.type == "cuda":
      state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
    return state

  def load_checkpoint_state(self, state, load_optimizers: bool = True,
                            restore_rng: bool = True):
    if (state.get("format") != "omniik-fk-flashsac-v1"
        or state["obs_dim"] != self.obs_dim or state["action_dim"] != self.action_dim):
      raise ValueError("Checkpoint format or policy dimensions do not match")
    self.load_state_dict(state["model"])
    if self.cfg.fixed_temperature is not None:
      with torch.no_grad():
        self.log_temperature.fill_(math.log(self.cfg.fixed_temperature))
    self.updates = int(state["updates"])
    self.reward_normalizer.load_state_dict(state["reward_normalizer"])
    for key in ("noise", "noise_count", "noise_duration"):
      value = state.get(key)
      setattr(self, "_" + key, None if value is None else value.to(self.device))
    if load_optimizers:
      self.actor_optimizer.load_state_dict(state["actor_optimizer"])
      self.critic_optimizer.load_state_dict(state["critic_optimizer"])
      self.temperature_optimizer.load_state_dict(state["temperature_optimizer"])
    if restore_rng:
      torch.set_rng_state(state["torch_rng"].cpu())
      if self.device.type == "cuda" and "cuda_rng" in state:
        torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)
