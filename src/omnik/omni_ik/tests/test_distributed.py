"""Two CPU workers verify the same gradient contract used by two CUDA ranks."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from omnik.learners.learner_utils import CapturedUpdate, _optimize_step
from omnik.omni_ik.runner.distributed import (
  all_gather_tensor,
  enabled,
  install_global_return_sampler,
  mean_stats,
  rank,
  world_size,
)


def test_single_process_helpers_and_generator_clipping():
  assert not enabled() and rank() == 0 and world_size() == 1
  value = torch.tensor([[1., 2.]])
  assert all_gather_tensor(value) is value
  assert mean_stats({"a": torch.tensor(2., requires_grad=True)})["a"].requires_grad is False
  model = torch.nn.Linear(1, 1, bias=False)
  model.weight.data.fill_(1.)
  optimizer = torch.optim.SGD(model.parameters(), lr=1.)
  norm = _optimize_step([optimizer], 4 * model.weight.sum(), model.parameters(), max_norm=1.)
  torch.testing.assert_close(norm, torch.tensor(4.))
  torch.testing.assert_close(model.weight, torch.zeros_like(model.weight), atol=2e-6, rtol=0)


def _distributed_worker(worker_rank, rendezvous, result_directory):
  torch.set_num_threads(1)
  dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=worker_rank,
                          world_size=2, timeout=timedelta(seconds=45))
  try:
    assert enabled() and rank() == worker_rank and world_size() == 2
    gathered = all_gather_tensor(torch.tensor([[float(worker_rank)]]))
    torch.testing.assert_close(gathered, torch.tensor([[0.], [1.]]))
    torch.testing.assert_close(all_gather_tensor(torch.tensor(float(worker_rank))), torch.tensor([0., 1.]))
    stats = {"second": torch.tensor(float(worker_rank + 3)), "first": float(worker_rank + 1)}
    if worker_rank:
      stats = dict(reversed(list(stats.items())))
    averaged = mean_stats(stats)
    torch.testing.assert_close(averaged["first"], torch.tensor(1.5))
    torch.testing.assert_close(averaged["second"], torch.tensor(3.5))

    # Mean gradients are [4,0], then global norm clipping changes them to [1,0].
    # Clipping locally before averaging instead would produce a different step.
    parameter = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([parameter], lr=1.)
    coefficient = torch.tensor([8., 6.]) if worker_rank == 0 else torch.tensor([0., -6.])
    norm = _optimize_step([optimizer], (parameter * coefficient).sum(), iter([parameter]), max_norm=1.)
    torch.testing.assert_close(norm, torch.tensor(4.))
    torch.testing.assert_close(parameter, torch.tensor([-1., 0.]), atol=2e-6, rtol=0)

    # One local branch omits b, and c is unused globally. b gets half of rank
    # one's gradient on both workers; c keeps grad=None and optimizer momentum.
    a = torch.nn.Parameter(torch.tensor(0.))
    b = torch.nn.Parameter(torch.tensor(0.))
    c = torch.nn.Parameter(torch.tensor(5.))
    optimizer = torch.optim.SGD([a, b, c], lr=1., momentum=.9)
    optimizer.state[c]["momentum_buffer"] = torch.tensor(7.)
    loss = a * (worker_rank + 1)
    if worker_rank:
      loss = loss + 4 * b
    _optimize_step([optimizer], loss)
    torch.testing.assert_close(a, torch.tensor(-1.5))
    torch.testing.assert_close(b, torch.tensor(-2.))
    assert c.grad is None and float(c) == 5.
    torch.testing.assert_close(optimizer.state[c]["momentum_buffer"], torch.tensor(7.))

    # The distributed reset sampler must equal the unmodified estimator with
    # every worker's episodes concatenated, including resets inside a window.
    from omnik.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg

    sampler_cfg = ReturnSamplerCfg(horizon=3)
    reference = ReturnSampler(sampler_cfg, bin_count=3, frame_count=9,
                              num_envs=4, max_step_reward=1.)
    frames = torch.tensor([[0, 1, 2], [3, 4, 5], [1, 2, 3], [6, 7, 8]])
    rewards = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 12
    ended = torch.tensor([[0, 1, 0], [0, 0, 0], [0, 0, 1], [1, 0, 0]], dtype=torch.bool)
    reference._frames.copy_(frames)
    reference._rewards.copy_(rewards)
    reference._terminated.copy_(ended)
    reference._update()
    sampler = ReturnSampler(sampler_cfg, bin_count=3, frame_count=9,
                            num_envs=2, max_step_reward=1.)
    local_rows = slice(worker_rank * 2, worker_rank * 2 + 2)
    sampler._frames.copy_(frames[local_rows])
    sampler._rewards.copy_(rewards[local_rows])
    sampler._terminated.copy_(ended[local_rows])
    install_global_return_sampler()
    sampler._update()
    torch.testing.assert_close(sampler.count, reference.count)
    torch.testing.assert_close(sampler.value, reference.value)

    # Distributed eager must not consult CUDA graph state at all, including
    # during the usual warmup period.
    calls = []
    def state_is_not_needed():
      raise AssertionError("distributed update queried CUDA capture state")
    def update(batch):
      calls.append(1)
      return {"sum": batch["value"].sum()}
    captured = CapturedUpdate(update, state_is_not_needed, warmup=0)
    batch = TensorDict({"value": torch.tensor([float(worker_rank)])}, batch_size=[1])
    for _ in range(5):
      torch.testing.assert_close(captured(batch)["sum"], batch["value"].sum())
    assert len(calls) == 5 and captured._graph is None and captured._inputs is None
    torch.save({"parameter": parameter.detach(), "a": a.detach(), "b": b.detach()},
               Path(result_directory) / f"rank_{worker_rank}.pt")
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_rank_gradient_mean_precedes_clipping_and_updates_all_learners(tmp_path):
  mp.spawn(_distributed_worker, args=(str(tmp_path / "rendezvous"), str(tmp_path)),
           nprocs=2, join=True)
  first = torch.load(tmp_path / "rank_0.pt", weights_only=True)
  second = torch.load(tmp_path / "rank_1.pt", weights_only=True)
  for key in first:
    torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
