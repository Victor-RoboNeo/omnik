"""Two independent replay batches must train one synchronized FlashSAC policy."""

from datetime import timedelta
import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from omnik.omni_ik.fk_policy.distributed import DistributedContext
from omnik.omni_ik.fk_policy.flashsac import FlashSAC, FlashSACConfig, RewardNormalizer
from omnik.omni_ik.fk_policy.networks import UnitBatchNorm


def _assert_same_tensor(value):
  expected = value.detach().clone()
  dist.broadcast(expected, src=0)
  torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-7)


def _check_batchnorm(ctx, ensemble):
  # Shift the second rank's observations substantially: averaging independently
  # computed variances would omit the between-rank variance and fail this test.
  generator = torch.Generator().manual_seed(19 + ensemble)
  batch = torch.randn((2, 12, 5) if ensemble else (12, 5), generator=generator)
  if ensemble:
    batch[:, 6:] += 3.0
  else:
    batch[6:] += 3.0
  coefficient = torch.randn(batch.shape, generator=generator)
  axis = 1 if ensemble else 0
  local_slice = (slice(None), slice(ctx.rank * 6, (ctx.rank + 1) * 6)) if ensemble else slice(ctx.rank * 6, (ctx.rank + 1) * 6)
  reference_x = batch.to(ctx.device).requires_grad_()
  local_x = reference_x.detach()[local_slice].clone().requires_grad_()
  full_coefficient = coefficient.to(ctx.device)
  local_coefficient = full_coefficient[local_slice]
  reference = UnitBatchNorm(5, ensemble=ensemble).to(ctx.device)
  synchronized = UnitBatchNorm(5, ensemble=ensemble).to(ctx.device)
  with torch.no_grad():
    reference.weight.copy_(torch.linspace(.7, 1.2, 5, device=ctx.device).expand_as(reference.weight))
    reference.bias.copy_(torch.linspace(-.1, .2, 5, device=ctx.device).expand_as(reference.bias))
  synchronized.load_state_dict(reference.state_dict())
  synchronized.distributed = ctx
  expected = reference(reference_x, training=True)
  actual = synchronized(local_x, training=True)
  torch.testing.assert_close(actual, expected[local_slice], rtol=2e-4, atol=2e-5)
  (expected * full_coefficient).mean().backward()
  (actual * local_coefficient).mean().backward()
  ctx.average_gradients(synchronized.parameters())
  torch.testing.assert_close(synchronized.weight.grad, reference.weight.grad, rtol=3e-4, atol=3e-5)
  torch.testing.assert_close(synchronized.bias.grad, reference.bias.grad, rtol=3e-4, atol=3e-5)
  # Each rank differentiates its local mean loss. The shared-statistics backward
  # sums rank losses, so input grads are world_size times the joined-mean grads.
  torch.testing.assert_close(local_x.grad / ctx.world_size,
    reference_x.grad[local_slice], rtol=3e-4, atol=3e-5)
  torch.testing.assert_close(synchronized.running_mean, reference.running_mean, rtol=2e-5, atol=2e-6)
  torch.testing.assert_close(synchronized.running_var, reference.running_var, rtol=2e-5, atol=2e-6)
  assert local_x.shape[axis] == 6


def _check_reward_normalization(ctx):
  reference = RewardNormalizer(.995, 5.0, ctx.device)
  synchronized = RewardNormalizer(.995, 5.0, ctx.device, distributed=ctx)
  rewards = torch.tensor([
    [.1, .2, -.1, .3, .5, -.2, .4, .6],
    [50., .1, .2, -.1, .3, .2, .1, .4],
    [.2, .3, .1, .2, .4, 50., -.2, .5],
  ], device=ctx.device)
  terminations = torch.zeros(3, 8, dtype=torch.bool, device=ctx.device)
  terminations[1, 0] = True
  terminations[2, 5] = True
  truncations = torch.zeros_like(terminations)
  truncations[1, 6] = True
  local = slice(ctx.rank * 4, (ctx.rank + 1) * 4)
  for reward, terminated, truncated in zip(rewards, terminations, truncations, strict=True):
    reference.update(reward, terminated, truncated)
    synchronized.update(reward[local], terminated[local], truncated[local])
    for key in ("mean", "var", "count", "max_abs_return"):
      torch.testing.assert_close(getattr(synchronized, key), getattr(reference, key), rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(synchronized.returns, reference.returns[local])
    torch.testing.assert_close(synchronized.scale(), reference.scale(), rtol=2e-5, atol=2e-5)
  assert synchronized.max_abs_return > 50
  normalized = synchronized.normalize(torch.tensor([1., 50.], device=ctx.device))
  torch.testing.assert_close(normalized[1] / normalized[0], torch.tensor(50., device=ctx.device))


def _check_learner_replicas(ctx, fixed_temperature=None):
  # Deliberately different initialization seeds verify the startup broadcast.
  torch.manual_seed(100 + ctx.rank)
  cfg = FlashSACConfig(actor_hidden_dim=16, critic_hidden_dim=16,
    actor_num_blocks=1, critic_num_blocks=1, num_bins=11,
    use_amp=False, use_compile=False, fixed_temperature=fixed_temperature)
  learner = FlashSAC(7, 3, cfg, device=ctx.device, distributed=ctx)
  for value in learner.state_dict().values():
    _assert_same_tensor(value)
  actor_before = [p.detach().clone() for p in learner.actor.parameters()]
  critic_before = [p.detach().clone() for p in learner.critic.parameters()]
  for step in range(3):
    # Independent rank-local replay samples and exploration draws.
    batch = {
      "obs": torch.randn(8, 7, device=ctx.device) + ctx.rank,
      "next_obs": torch.randn(8, 7, device=ctx.device) - ctx.rank,
      "action": torch.randn(8, 3, device=ctx.device).tanh(),
      "reward": torch.rand(8, device=ctx.device) + ctx.rank * .5,
      "terminated": torch.arange(8, device=ctx.device) % 5 == step,
      "truncated": torch.zeros(8, device=ctx.device, dtype=torch.bool),
    }
    learner.observe_rewards(batch["reward"], batch["terminated"], batch["truncated"])
    metrics = learner.update(batch)
    assert all(torch.isfinite(value).all() for value in metrics.values())
    if fixed_temperature is not None:
      torch.testing.assert_close(metrics["temperature"],
        torch.tensor(fixed_temperature, device=ctx.device), rtol=0, atol=0)
      assert not learner.temperature_optimizer.state
    for value in learner.state_dict().values():
      _assert_same_tensor(value)
    # Optimizer states must agree as well, or models can silently diverge on
    # the following update despite having equal parameters right now.
    for optimizer in (learner.actor_optimizer, learner.critic_optimizer,
                      learner.temperature_optimizer):
      for state in optimizer.state.values():
        for value in state.values():
          if torch.is_tensor(value):
            # Unfused CUDA Adam can keep the scalar step counter on CPU;
            # NCCL collectives require a temporary on this rank's GPU.
            _assert_same_tensor(value.to(ctx.device))
  assert any(not torch.equal(before, after) for before, after in
    zip(actor_before, learner.actor.parameters(), strict=True))
  assert any(not torch.equal(before, after) for before, after in
    zip(critic_before, learner.critic.parameters(), strict=True))
  assert learner.updates == 3

  # Rank zero can load/use a standalone checkpoint while rank one waits. An
  # accidental inference-time collective would deadlock and fail the timeout.
  if ctx.rank == 0:
    standalone = FlashSAC(7, 3, cfg, device=ctx.device)
    standalone.load_checkpoint_state(learner.checkpoint_state(),
      load_optimizers=False, restore_rng=False)
    obs = torch.ones(2, 7, device=ctx.device)
    torch.testing.assert_close(standalone.act(obs, deterministic=True),
      learner.act(obs, deterministic=True), rtol=1e-5, atol=1e-6)
  dist.barrier()


def _check_nonfinite_gradient_fails_all(ctx):
  parameter = torch.nn.Parameter(torch.ones(2, device=ctx.device))
  parameter.grad = torch.full_like(parameter, float("nan") if ctx.rank else 1.0)
  failed = False
  try:
    ctx.average_gradients([parameter])
  except FloatingPointError:
    failed = True
  assert failed, "A nonfinite gradient on any rank must reject every rank's optimizer step"


def _worker(rank, backend, rendezvous, output):
  torch.set_num_threads(1)
  os.environ["LOCAL_RANK"] = str(rank)
  os.environ["RANK"] = str(rank)
  os.environ["WORLD_SIZE"] = "2"
  device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
  if device.type == "cuda":
    torch.cuda.set_device(device)
  dist.init_process_group(backend, init_method=f"file://{rendezvous}",
    rank=rank, world_size=2, timeout=timedelta(seconds=120))
  try:
    ctx = DistributedContext.from_environment(device)
    assert ctx.enabled and ctx.rank == rank and ctx.world_size == 2
    _check_batchnorm(ctx, ensemble=0)
    _check_batchnorm(ctx, ensemble=2)
    _check_reward_normalization(ctx)
    _check_learner_replicas(ctx)
    _check_learner_replicas(ctx, fixed_temperature=0.1)
    _check_nonfinite_gradient_fails_all(ctx)
    Path(output, f"{backend}_rank_{rank}.json").write_text(json.dumps({
      "rank": rank, "backend": backend, "device": str(device),
      "joined_batchnorm_forward_backward": True,
      "terminal_reward_global_normalization": True,
      "replicated_actor_critic_temperature_and_optimizers": True,
      "independent_checkpoint_inference": True,
      "nonfinite_gradient_rejected": True,
    }) + "\n")
  finally:
    dist.destroy_process_group()


def _run_two_ranks(tmp_path, backend):
  mp.spawn(_worker, args=(backend, str(tmp_path / "rendezvous"), str(tmp_path)),
    nprocs=2, join=True)
  for rank in range(2):
    result = json.loads((tmp_path / f"{backend}_rank_{rank}.json").read_text())
    assert result["rank"] == rank and result["backend"] == backend
    assert all(value is True for key, value in result.items()
      if key not in {"rank", "backend", "device"})


def test_actor_metrics_survive_a_later_critic_only_update():
  from omnik.omni_ik.fk_policy.runner import _accumulate_metrics, _mean_metrics

  values = {}
  _accumulate_metrics(values, {"actor_loss": torch.tensor(-2.), "critic_loss": torch.tensor(6.)})
  _accumulate_metrics(values, {"critic_loss": torch.tensor(4.)})
  _accumulate_metrics(values, {"actor_loss": torch.tensor(-4.), "critic_loss": torch.tensor(2.)})
  _accumulate_metrics(values, {"critic_loss": torch.tensor(0.)})
  averaged = _mean_metrics(values, DistributedContext(device="cpu"))
  assert averaged == {"actor_loss": -3., "critic_loss": 3.}
  assert values == {}, "Logging must reset each metric's sum and its own update count"


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_rank_cpu_normalization_gradients_and_real_learner_updates(tmp_path):
  _run_two_ranks(tmp_path, "gloo")


@pytest.mark.skipif(not dist.is_available() or not dist.is_nccl_available()
  or torch.cuda.device_count() < 2, reason="Two CUDA devices and NCCL required")
def test_two_gpu_nccl_normalization_gradients_and_real_learner_updates(tmp_path):
  _run_two_ranks(tmp_path, "nccl")
