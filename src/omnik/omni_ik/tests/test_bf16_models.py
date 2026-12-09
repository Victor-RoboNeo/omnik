"""All shared MLPs use CUDA BF16 without changing checkpoint or state precision."""

import pytest
import torch
from torch import nn

from omnik.models import build_mlp


def test_mlp_checkpoint_layout_and_cpu_double_are_unchanged():
  model = build_mlp(7, (16, 8), 5)
  reference = nn.Sequential(*list(model.children()))
  assert model.state_dict().keys() == reference.state_dict().keys()
  model.load_state_dict(reference.state_dict(), strict=True)
  value = torch.randn(3, 7, dtype=torch.float64, requires_grad=True)
  result = model.double()(value)
  assert result.dtype == torch.float64
  result.square().mean().backward()
  assert torch.isfinite(value.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("compiled", [False, True])
def test_cuda_mlp_uses_bf16_and_preserves_fp32_gradients(compiled):
  model = build_mlp(70, (256, 128), 54).cuda()
  value = torch.randn(16, 70, device="cuda", requires_grad=True)
  # The independent Sequential is the original FP32 network.
  reference = nn.Sequential(*list(model.children()))
  expected = reference(value).detach()
  if not compiled:
    seen = []
    hook = model[-1].register_forward_hook(lambda module, inputs, out: seen.append(out.dtype))
    actual = model(value)
    hook.remove()
    assert seen == [torch.bfloat16]
  else:
    actual = torch.compile(model, fullgraph=True)(value)
  assert actual.dtype == torch.float32
  torch.testing.assert_close(actual, expected, rtol=.05, atol=.01)
  optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
  actual.square().mean().backward()
  assert value.grad.dtype == torch.float32 and torch.isfinite(value.grad).all()
  for parameter in model.parameters():
    assert parameter.dtype == torch.float32
    assert parameter.grad.dtype == torch.float32 and torch.isfinite(parameter.grad).all()
  optimizer.step()
  assert all(torch.isfinite(p).all() for p in model.parameters())
