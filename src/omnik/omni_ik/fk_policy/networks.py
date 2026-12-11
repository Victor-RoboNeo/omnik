"""FlashSAC normalized residual networks, adapted from the official implementation.

Source: Holiday-Robot/FlashSAC, commit
87edc9061150ae9e962dd84e6544e27a1554b3ab, flash_rl/agents/flashSAC/{layer,network}.py.

MIT License
Copyright (c) 2026 Holiday Robotics

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .distributed import synchronized_moments


class UnitLinear(nn.Module):
  def __init__(self, in_dim: int, out_dim: int, ensemble: int = 0):
    super().__init__()
    shape = (ensemble, out_dim, in_dim) if ensemble else (out_dim, in_dim)
    self.weight = nn.Parameter(torch.empty(shape))
    self.ensemble = ensemble
    if ensemble:
      for weight in self.weight:
        nn.init.orthogonal_(weight)
    else:
      nn.init.orthogonal_(self.weight)

  def forward(self, x):
    if self.ensemble:
      return torch.bmm(x, self.weight.transpose(1, 2))
    return F.linear(x, self.weight)

  @torch.no_grad()
  def project_(self):
    self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class UnitBatchNorm(nn.Module):
  """Explicit mode avoids changing BN state during policy collection/evaluation."""

  def __init__(self, dim: int, ensemble: int = 0, momentum: float = 0.01):
    super().__init__()
    shape = (ensemble, dim) if ensemble else (dim,)
    self.weight = nn.Parameter(torch.ones(shape))
    self.bias = nn.Parameter(torch.zeros(shape))
    self.register_buffer("running_mean", torch.zeros(shape))
    self.register_buffer("running_var", torch.ones(shape))
    self.ensemble, self.momentum = ensemble, momentum
    self.distributed = None

  def forward(self, x, training: bool):
    # FP32 moments keep observation normalization stable under BF16 matrix math.
    x = x.float()
    if training and self.distributed is not None and self.distributed.enabled:
      batch_dim = 1 if self.ensemble else 0
      mean, var, count = synchronized_moments(x, batch_dim, self.distributed)
      with torch.no_grad():
        correction = count / (count - 1).clamp_min(1)
        self.running_mean.lerp_(mean.squeeze(batch_dim), self.momentum)
        self.running_var.lerp_(var.squeeze(batch_dim) * correction, self.momentum)
      weight = self.weight[:, None] if self.ensemble else self.weight
      bias = self.bias[:, None] if self.ensemble else self.bias
      return (x - mean) * torch.rsqrt(var + 1e-5) * weight + bias
    if not self.ensemble:
      return F.batch_norm(
        x, self.running_mean, self.running_var, self.weight, self.bias,
        training=training, momentum=self.momentum, eps=1e-5,
      )
    if training:
      mean = x.mean(dim=1, keepdim=True)
      var = x.var(dim=1, correction=0, keepdim=True)
      with torch.no_grad():
        self.running_mean.lerp_(mean[:, 0], self.momentum)
        correction = x.shape[1] / max(x.shape[1] - 1, 1)
        self.running_var.lerp_(var[:, 0] * correction, self.momentum)
    else:
      mean, var = self.running_mean[:, None], self.running_var[:, None]
    return ((x - mean) * torch.rsqrt(var + 1e-5) * self.weight[:, None]
            + self.bias[:, None])

  @torch.no_grad()
  def project_(self):
    norm = (self.weight.square() + self.bias.square()).sum(-1, keepdim=True)
    factor = math.sqrt(self.weight.shape[-1]) * torch.rsqrt(norm + 1e-8)
    self.weight.mul_(factor)
    self.bias.mul_(factor)


class UnitRMSNorm(nn.Module):
  def __init__(self, dim: int, ensemble: int = 0):
    super().__init__()
    self.weight = nn.Parameter(torch.ones((ensemble, dim) if ensemble else (dim,)))
    self.ensemble = ensemble

  def forward(self, x):
    x = x.float()
    weight = self.weight[:, None] if self.ensemble else self.weight
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight

  @torch.no_grad()
  def project_(self):
    norm = self.weight.square().sum(-1, keepdim=True)
    self.weight.mul_(math.sqrt(self.weight.shape[-1]) * torch.rsqrt(norm + 1e-8))


class FlashBlock(nn.Module):
  def __init__(self, width: int, ensemble: int = 0):
    super().__init__()
    self.w1 = UnitLinear(width, 4 * width, ensemble)
    self.norm1 = UnitBatchNorm(4 * width, ensemble)
    self.w2 = UnitLinear(4 * width, width, ensemble)
    self.norm2 = UnitBatchNorm(width, ensemble)

  def forward(self, x, training: bool):
    hidden = F.relu(self.norm1(self.w1(x), training))
    return x + F.relu(self.norm2(self.w2(hidden), training))


@torch.no_grad()
def normalize_weights(module: nn.Module):
  """Project linear rows and normalization gains after each optimizer step."""
  for layer in module.modules():
    if isinstance(layer, (UnitLinear, UnitBatchNorm, UnitRMSNorm)):
      layer.project_()


class FlashActor(nn.Module):
  def __init__(self, obs_dim: int, action_dim: int, width: int = 128, blocks: int = 2):
    super().__init__()
    self.input_norm = UnitBatchNorm(obs_dim)
    self.embedder = UnitLinear(obs_dim, width)
    self.blocks = nn.ModuleList([FlashBlock(width) for _ in range(blocks)])
    self.post_norm = UnitRMSNorm(width)
    self.mean = UnitLinear(width, action_dim)
    self.std = UnitLinear(width, action_dim)
    self.mean_bias = nn.Parameter(torch.zeros(action_dim))
    self.std_bias = nn.Parameter(torch.zeros(action_dim))

  def distribution_parameters(self, obs, training: bool = False):
    x = self.embedder(self.input_norm(obs, training))
    for block in self.blocks:
      x = block(x, training)
    x = self.post_norm(x)
    mean = self.mean(x).float() + self.mean_bias
    raw_std = self.std(x).float() + self.std_bias
    log_std = -10.0 + 6.0 * (1.0 + torch.tanh(raw_std))
    return mean, log_std

  def forward(self, obs, training: bool = False):
    mean, log_std = self.distribution_parameters(obs, training)
    raw = mean + log_std.exp() * torch.randn_like(mean)
    action = raw.tanh()
    gaussian = -0.5 * (((raw - mean) * (-log_std).exp()).square()
                       + 2.0 * log_std + math.log(2.0 * math.pi))
    # Stable log(1 - tanh(raw)^2), including nearly saturated actions.
    log_jacobian = 2.0 * (math.log(2.0) - raw - F.softplus(-2.0 * raw))
    log_prob = (gaussian - log_jacobian).sum(-1)
    return action, log_prob


class FlashCritic(nn.Module):
  """Fused twin categorical Q networks, layout [critic, batch, feature]."""

  def __init__(self, obs_dim: int, action_dim: int, width: int = 256,
               blocks: int = 2, num_bins: int = 101,
               value_min: float = -5.0, value_max: float = 5.0):
    super().__init__()
    self.input_norm = UnitBatchNorm(obs_dim + action_dim, ensemble=2)
    self.embedder = UnitLinear(obs_dim + action_dim, width, ensemble=2)
    self.blocks = nn.ModuleList([FlashBlock(width, ensemble=2) for _ in range(blocks)])
    self.post_norm = UnitRMSNorm(width, ensemble=2)
    self.predictor = UnitLinear(width, num_bins, ensemble=2)
    self.bias = nn.Parameter(torch.zeros(2, num_bins))
    self.register_buffer("support", torch.linspace(value_min, value_max, num_bins))

  def forward(self, obs, action, training: bool = False):
    x = torch.cat([obs, action], dim=-1).unsqueeze(0).expand(2, -1, -1)
    x = self.embedder(self.input_norm(x, training))
    for block in self.blocks:
      x = block(x, training)
    logits = self.predictor(self.post_norm(x)).float() + self.bias[:, None]
    log_probs = F.log_softmax(logits, dim=-1)
    values = (log_probs.exp() * self.support).sum(-1)
    return values, log_probs
