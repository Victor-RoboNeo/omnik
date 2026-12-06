"""Small collectives for replicated actor, critic and world-model training.

Process-group creation and rank-local device selection belong to the launcher.
These helpers leave single-process callers usable without initialization.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def configure_compilation() -> dict[str, bool]:
  """Use the individual compiled kernels from the audited BONES training run.

  Gradient reductions and optimizer steps remain eager on multiple GPUs. The
  actor, dynamics rollout and loss kernels retain ``torch.compile``; neither
  the learner update nor Inductor's generated kernels use CUDA graph replay.
  """
  from mjlab.utils.torch import configure_torch_backends
  from torch._dynamo import config as dynamo_config
  from torch._inductor import config as inductor_config

  configure_torch_backends()
  os.environ.pop("TORCH_COMPILE_DISABLE", None)
  dynamo_config.disable = False
  inductor_config.triton.cudagraphs = False
  return {
    "individual_torch_compile": True,
    "optimizer_capture": False,
    "inductor_cudagraphs": False,
    "allow_tf32": True,
  }


def install_global_return_sampler() -> None:
  """Use the BONES adapter's global visit sums for the original reset sampler."""
  if not enabled():
    return
  from omnik.runners.reset_sampling import ReturnSampler

  def update(self):
    returns, dones = self._returns(), self._dones()
    num_envs, horizon = dones.shape
    episode = torch.cumsum(dones.long(), dim=1) - dones.long()
    envs = torch.arange(num_envs, device=dones.device).unsqueeze(1)
    key = (envs * horizon + episode) * self.bin_count + self._bins(self._frames)
    keys, inverse, visits = torch.unique(
      key.reshape(-1), return_inverse=True, return_counts=True
    )
    samples = torch.zeros(keys.numel(), device=returns.device)
    samples.scatter_add_(0, inverse, returns.reshape(-1))
    samples /= visits
    bins = keys % self.bin_count
    new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
    total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
    combined = torch.stack([new, total])
    dist.all_reduce(combined, op=dist.ReduceOp.SUM)
    new, total = combined.unbind(0)
    self.count = self.count.clamp(max=self.cfg.memory) + new
    self.value = torch.where(
      new > 0, self.value + (total - new * self.value) / self.count, self.value
    )

  ReturnSampler._update = update


def enabled() -> bool:
  return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def rank() -> int:
  return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def world_size() -> int:
  return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


@torch.no_grad()
def all_gather_tensor(tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
  """Concatenate equal-shape tensors in rank order, without autograd.

  Intended for fresh normalization samples, rather than a differentiable model
  forward. Scalar tensors are stacked along their new dimension zero.
  """
  if not enabled():
    return tensor
  value = tensor.detach().contiguous()
  gathered = [torch.empty_like(value) for _ in range(world_size())]
  dist.all_gather(gathered, value)
  if value.ndim == 0:
    if dim not in (0, -1):
      raise IndexError("Scalar all-gather only supports dimension zero")
    return torch.stack(gathered)
  return torch.cat(gathered, dim=dim)


@torch.no_grad()
def mean_stats(stats: dict[str, torch.Tensor | float]) -> dict[str, torch.Tensor]:
  """Return detached scalar statistics averaged across equal-size rank batches.

  Every rank must provide the same keys. Keys are sorted to make dictionary
  insertion order irrelevant. A dictionary containing only Python numbers is
  packed on the current CUDA device for NCCL and on CPU for other backends.
  """
  if not enabled():
    return {key: value.detach() if torch.is_tensor(value) else torch.tensor(float(value))
            for key, value in stats.items()}
  if not stats:
    return {}
  keys = sorted(stats)
  device = next((value.device for value in stats.values() if torch.is_tensor(value)), None)
  if dist.get_backend() == "nccl" and (device is None or device.type != "cuda"):
    device = torch.device("cuda", torch.cuda.current_device())
  elif device is None:
    device = torch.device("cpu")
  values = [torch.as_tensor(stats[key], device=device, dtype=torch.float32).detach().reshape(())
            for key in keys]
  packed = torch.stack(values)
  dist.all_reduce(packed, op=dist.ReduceOp.SUM)
  packed.div_(world_size())
  return {key: packed[index] for index, key in enumerate(keys)}
