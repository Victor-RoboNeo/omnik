"""Small synchronous data-parallel collectives for the FlashSAC learner.

Collection and replay stay local to each rank. Optimizer gradients and the
statistics that define their common objective are shared. A learner opts in
explicitly; merely having an initialized process group never changes inference.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


class _AllReduceSum(torch.autograd.Function):
  """SUM in both directions, needed for gradients through global BN moments."""

  @staticmethod
  def forward(ctx, value):
    result = value.contiguous().clone()
    dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result

  @staticmethod
  def backward(ctx, gradient):
    result = gradient.contiguous().clone()
    dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result


@dataclass
class DistributedContext:
  rank: int = 0
  world_size: int = 1
  local_rank: int = 0
  device: torch.device | str = "cpu"
  owns_process_group: bool = False

  def __post_init__(self):
    self.device = torch.device(self.device)
    if self.world_size < 1 or not 0 <= self.rank < self.world_size:
      raise ValueError("Invalid distributed rank/world_size")

  @property
  def enabled(self):
    return self.world_size > 1

  @property
  def is_main(self):
    return self.rank == 0

  @classmethod
  def from_environment(cls, device="cuda:0", *, initialize=True):
    """Adopt an existing group or initialize the torchrun default group.

    LOCAL_RANK selects the CUDA device under torchrun, even when the caller's
    ordinary single-GPU default is ``cuda:0``. CPU/gloo is supported for tests.
    ``initialize=False`` only describes the environment and owns no resources.
    """
    selected = torch.device(device)
    initialized = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if initialized else int(os.environ.get("WORLD_SIZE", "1"))
    rank = dist.get_rank() if initialized else int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", selected.index or 0))
    if selected.type == "cuda":
      if "LOCAL_RANK" in os.environ:
        selected = torch.device("cuda", local_rank)
      elif selected.index is None:
        selected = torch.device("cuda", torch.cuda.current_device())
      if initialize:
        if not torch.cuda.is_available():
          raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.set_device(selected)
    elif selected.type != "cpu":
      raise ValueError("Distributed FK policy supports CPU or CUDA devices")
    owns = False
    if world_size > 1 and initialize and not initialized:
      if not dist.is_available():
        raise RuntimeError("This PyTorch build has no distributed support")
      dist.init_process_group(backend="nccl" if selected.type == "cuda" else "gloo",
        init_method="env://", rank=rank, world_size=world_size,
        timeout=timedelta(minutes=5))
      owns = True
    if initialized and dist.get_backend() == "nccl" and selected.type != "cuda":
      raise ValueError("An NCCL process group requires a CUDA training device")
    return cls(rank=rank, world_size=world_size, local_rank=local_rank,
      device=selected, owns_process_group=owns)

  def close(self):
    # Do not barrier here: an exception on one rank must not turn cleanup into
    # another blocking collective, and externally managed groups stay owned.
    if self.owns_process_group and dist.is_initialized():
      dist.destroy_process_group()
      self.owns_process_group = False

  def barrier(self):
    if self.enabled:
      if self.device.type == "cuda":
        dist.barrier(device_ids=[self.device.index])
      else:
        dist.barrier()

  def sum(self, value):
    if self.enabled:
      dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value

  def max(self, value):
    if self.enabled:
      dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return value

  def differentiable_sum(self, value):
    return _AllReduceSum.apply(value) if self.enabled else value

  @torch.no_grad()
  def broadcast_model(self, module):
    if self.enabled:
      for value in module.state_dict().values():
        dist.broadcast(value, src=0)

  @torch.no_grad()
  def average_gradients(self, parameters):
    """One fused reduction per dtype/device, before clipping and Adam.

    Unused gradients are zero-filled, so a rank's local data cannot change the
    sequence or shape of collectives. Any nonfinite gradient fails every rank.
    """
    groups = {}
    for parameter in parameters:
      if not parameter.requires_grad:
        continue
      if parameter.grad is None:
        parameter.grad = torch.zeros_like(parameter)
      if parameter.grad.is_sparse:
        raise ValueError("FlashSAC data parallelism requires dense gradients")
      gradient = parameter.grad
      groups.setdefault((gradient.device, gradient.dtype), []).append(gradient)
    for gradients in groups.values():
      flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
      if self.enabled:
        self.sum(flat)
        flat.div_(self.world_size)
      if not torch.isfinite(flat).all().item():
        raise FloatingPointError("Nonfinite synchronized FlashSAC gradient")
      offset = 0
      for gradient in gradients:
        size = gradient.numel()
        gradient.copy_(flat[offset:offset + size].view_as(gradient))
        offset += size


def synchronized_moments(x, batch_dim, context):
  """Differentiable population moments over all ranks, with no host transfer."""
  local_sum = x.sum(dim=batch_dim, keepdim=True)
  # Pack the count with the first moment rather than launch a third forward
  # collective for every normalization layer. Counts are not differentiable.
  packed = torch.cat([local_sum.flatten(), x.new_tensor([x.shape[batch_dim]])])
  combined = context.differentiable_sum(packed)
  count = combined[-1].detach()
  mean = combined[:-1].view_as(local_sum) / count
  centered_sum = (x - mean).square().sum(dim=batch_dim, keepdim=True)
  variance = context.differentiable_sum(centered_sum) / count
  return mean, variance, count
