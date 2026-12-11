"""Device-resident, one-step off-policy replay with explicit terminal semantics."""

from __future__ import annotations

import torch


class ReplayBuffer:
  def __init__(self, capacity: int, obs_dim: int, action_dim: int, device="cuda"):
    if min(capacity, obs_dim, action_dim) < 1:
      raise ValueError("Replay capacity and dimensions must be positive")
    self.capacity, self.obs_dim, self.action_dim = int(capacity), obs_dim, action_dim
    self.device = torch.device(device)
    self.storage = {
      "obs": torch.empty((capacity, obs_dim), device=device),
      "action": torch.empty((capacity, action_dim), device=device),
      "reward": torch.empty(capacity, device=device),
      "next_obs": torch.empty((capacity, obs_dim), device=device),
      "terminated": torch.empty(capacity, dtype=torch.bool, device=device),
      "truncated": torch.empty(capacity, dtype=torch.bool, device=device),
    }
    self.position, self.size = 0, 0

  def __len__(self):
    return self.size

  @torch.no_grad()
  def add(self, obs, action, reward, next_obs, terminated, truncated):
    """next_obs must be the pre-reset terminal observation for done rows.

    True episode ends stop bootstrap. Time-limit truncations do not: the
    learner masks only ``terminated``, never ``terminated | truncated``.
    """
    batch = dict(obs=obs, action=action, reward=reward, next_obs=next_obs,
                 terminated=terminated, truncated=truncated)
    count = obs.shape[0]
    expected = {"obs": (count, self.obs_dim), "next_obs": (count, self.obs_dim),
                "action": (count, self.action_dim), "reward": (count,),
                "terminated": (count,), "truncated": (count,)}
    if any(tuple(batch[key].shape) != shape for key, shape in expected.items()):
      raise ValueError("Replay transition shapes do not match configured dimensions")
    if count == 0:
      return
    # If a collection batch exceeds capacity, retain its newest transitions.
    if count > self.capacity:
      batch = {key: value[-self.capacity:] for key, value in batch.items()}
      count = self.capacity
    indices = (torch.arange(count, device=self.device) + self.position) % self.capacity
    for key, value in batch.items():
      self.storage[key].index_copy_(0, indices, value.detach().to(self.storage[key]))
    self.position = (self.position + count) % self.capacity
    self.size = min(self.size + count, self.capacity)

  def sample(self, batch_size: int):
    if self.size == 0 or batch_size < 1:
      raise ValueError("Cannot sample empty replay or a nonpositive batch")
    indices = torch.randint(self.size, (batch_size,), device=self.device)
    return {key: value.index_select(0, indices) for key, value in self.storage.items()}

  def state_dict(self):
    return {"capacity": self.capacity, "obs_dim": self.obs_dim,
            "action_dim": self.action_dim, "position": self.position,
            "size": self.size,
            "storage": {k: v[:self.size].clone() for k, v in self.storage.items()}}

  @torch.no_grad()
  def load_state_dict(self, state):
    if (state["capacity"] != self.capacity or state["obs_dim"] != self.obs_dim
        or state["action_dim"] != self.action_dim):
      raise ValueError("Replay checkpoint dimensions/capacity differ")
    self.position, self.size = int(state["position"]), int(state["size"])
    for key, value in state["storage"].items():
      self.storage[key][:self.size].copy_(value.to(self.storage[key]))
