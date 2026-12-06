"""Shared learner utilities."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from tensordict import TensorDict


def build_optimizers(
  modules: Sequence[nn.Module],
  lr: float,
  betas: tuple[float, float] = (0.9, 0.999),
  device: str = "cpu",
) -> list[torch.optim.Optimizer]:
  """Muon on the Linear weights between the first and the last Linear of each
  ``nn.Sequential`` in ``modules``, fused capturable Adam on the rest, both at
  ``lr``. Muon's ``lr`` is a float, fixed once an update is captured."""
  hidden = [
    linear.weight
    for module in modules
    for seq in module.modules()
    if isinstance(seq, nn.Sequential)
    for linear in [m for m in seq if isinstance(m, nn.Linear)][1:-1]
  ]
  hidden_ids = {id(p) for p in hidden}
  rest = [p for m in modules for p in m.parameters() if id(p) not in hidden_ids]
  cuda = torch.device(device).type == "cuda"
  adam = torch.optim.Adam(
    rest,
    lr=torch.tensor(lr, device=device),
    betas=betas,
    fused=cuda,
    capturable=cuda,
  )
  if not hidden:
    return [adam]
  return [adam, torch.optim.Muon(hidden, lr=lr, adjust_lr_fn="match_rms_adamw")]


def _optimize_step(
  optimizers: Sequence[torch.optim.Optimizer],
  loss: torch.Tensor,
  params: Iterable[torch.Tensor] | None = None,
  max_norm: float | None = None,
  clip_value: float = 0.0,
) -> torch.Tensor | None:
  """Backward -> distributed gradient mean -> optional clip -> optimizer step."""
  for optimizer in optimizers:
    optimizer.zero_grad(set_to_none=True)
  loss.backward()
  # Materialize generators once: synchronization and clipping need the exact
  # same parameters, and critic callers commonly pass ``module.parameters()``.
  parameters = None if params is None else list(params)
  if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
    if parameters is None:
      parameters_to_sync = [
        p for optimizer in optimizers for group in optimizer.param_groups
        for p in group["params"]
      ]
    else:
      parameters_to_sync = parameters
    _average_gradients(parameters_to_sync)
  grad_norm = None
  if parameters is not None and max_norm is not None:
    # Don't set error_if_nonfinite=True: it forces a per-step CPU<->GPU sync.
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm)
    if clip_value > 0:
      torch.nn.utils.clip_grad_value_(parameters, clip_value)
  for optimizer in optimizers:
    optimizer.step()
  return grad_norm


def _average_gradients(params: Iterable[torch.Tensor]) -> None:
  """Average dense gradients once per device/dtype, before any clipping.

  Every rank must supply the same ordered parameters. Presence flags share the
  reduction with the flattened gradients, so a parameter used on only one
  rank receives its global mean everywhere; globally unused parameters retain
  ``grad=None`` and their optimizer momentum is left untouched.
  """
  groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
  seen: set[int] = set()
  for parameter in params:
    if id(parameter) in seen:
      continue
    seen.add(id(parameter))
    groups.setdefault((parameter.device, parameter.dtype), []).append(parameter)
  size = dist.get_world_size()
  with torch.no_grad():
    for group in groups.values():
      present = [parameter.grad is not None for parameter in group]
      pieces = [
        parameter.grad.reshape(-1) if exists else parameter.new_zeros(parameter.numel())
        for parameter, exists in zip(group, present, strict=True)
      ]
      flags = group[0].new_tensor(present)
      flattened = torch.cat([*pieces, flags])
      dist.all_reduce(flattened, op=dist.ReduceOp.SUM)
      flattened.div_(size)
      # Usually every gradient is present, avoiding an unnecessary device sync.
      globally_present = present if all(present) else (flattened[-len(group):] > 0).tolist()
      offset = 0
      for parameter, exists in zip(group, globally_present, strict=True):
        count = parameter.numel()
        if exists:
          value = flattened[offset:offset + count].view_as(parameter)
          if parameter.grad is None:
            parameter.grad = torch.empty_like(parameter)
          parameter.grad.copy_(value)
        else:
          parameter.grad = None
        offset += count


def graph_state(
  modules: Iterable[nn.Module], optimizers: Iterable[torch.optim.Optimizer]
) -> list[torch.Tensor]:
  """What a captured update reads that Python can rebind: parameters, buffers,
  optimizer state and learning-rate tensors."""
  state: list[torch.Tensor] = []
  for module in modules:
    state += [*module.parameters(), *module.buffers()]
  for optimizer in optimizers:
    state += [t for s in optimizer.state.values() for t in s.values()]
    state += [
      group["lr"] for group in optimizer.param_groups if torch.is_tensor(group["lr"])
    ]
  return state


def _identity(state: list[torch.Tensor]) -> list[int]:
  return [x.data_ptr() for x in state]


@functools.cache
def _capture_stream_and_pool(device: torch.device):
  return torch.cuda.Stream(device), torch.cuda.graph_pool_handle()


class CapturedUpdate:
  """Runs ``fn`` eagerly for its first ``warmup`` calls, then records it once as
  a CUDA graph and replays it on the device of ``state()``. ``fn`` must be
  capture-safe: no host syncs, fixed shapes, and every tensor it reads besides
  its inputs updated in place. Python values it reads are fixed at capture, and
  each replay overwrites the outputs it returns. All CapturedUpdates on a device
  record on one stream into one memory pool and must replay in the order they
  were recorded. A replay raises if a tensor in ``state()`` moved; a learning rate
  that changes is a device tensor, changed in place with ``group["lr"].fill_(lr)``."""

  def __init__(
    self,
    fn: Callable[[TensorDict], dict[str, torch.Tensor]],
    state: Callable[[], list[torch.Tensor]],
    warmup: int = 3,
  ):
    self._fn = fn
    self._state = state
    self._warmup = warmup
    self._inputs: TensorDict | None = None
    self._graph: torch.cuda.CUDAGraph | None = None
    self._identity: list[int] = []
    self._outputs: dict[str, torch.Tensor] = {}

  def __call__(self, inputs: TensorDict) -> dict[str, torch.Tensor]:
    # Manual gradient collectives execute eagerly. Recording them into a CUDA
    # graph would also freeze Python routing and checkpoint-time rank control.
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
      return self._fn(inputs)
    state = self._state()
    if not state[0].is_cuda:
      return self._fn(inputs)
    with torch.cuda.device(state[0].device):
      stream, pool = _capture_stream_and_pool(state[0].device)
      if self._inputs is None:
        self._inputs = inputs.clone()
      else:
        self._inputs.update_(inputs)
      if self._warmup > 0:
        self._warmup -= 1
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
          outputs = self._fn(self._inputs)
        torch.cuda.current_stream().wait_stream(stream)
        return outputs
      if self._graph is None:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream):
          self._outputs = self._fn(self._inputs)
        self._graph, self._identity = graph, _identity(self._state())
      elif _identity(state) != self._identity:
        raise RuntimeError("a captured tensor moved")
      self._graph.replay()
      torch.cuda.current_stream().synchronize()
      return self._outputs
