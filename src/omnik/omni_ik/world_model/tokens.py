"""Shared per-DOF temporal VQ tokens for IK-generated motion chunks.

Variable robot DOF counts change the number of tokens, not encoder weights.
Joint identity and units remain explicit in the accompanying robot schema.
This is a newly learned IK motion representation, not an imported PolicyIK
checkpoint. Existing PolicyIK features can condition it through a separate bridge.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from omnik.omni_ik.data.data import dof_schema, path_features
from omnik.omni_ik.data.io import json_array


class MotionTokenizer(nn.Module):
  def __init__(self, chunk_size=8, latent_dim=32, codebook_size=128, hidden_dim=128):
    super().__init__()
    if min(chunk_size, latent_dim, codebook_size, hidden_dim) < 1:
      raise ValueError("Tokenizer dimensions must be positive")
    self.spec = dict(
      chunk_size=chunk_size,
      latent_dim=latent_dim,
      codebook_size=codebook_size,
      hidden_dim=hidden_dim,
    )
    self.encoder = nn.Sequential(
      nn.Linear(chunk_size * 4, hidden_dim),
      nn.GELU(),
      nn.Linear(hidden_dim, latent_dim),
    )
    self.codebook = nn.Embedding(codebook_size, latent_dim)
    self.decoder = nn.Sequential(
      nn.Linear(latent_dim, hidden_dim),
      nn.GELU(),
      nn.Linear(hidden_dim, chunk_size * 3),
    )
    nn.init.uniform_(self.codebook.weight, -1 / codebook_size, 1 / codebook_size)
    self.register_buffer("feature_mean", torch.zeros(3))
    self.register_buffer("feature_scale", torch.ones(3))

  def forward(self, values, mask):
    # values[B,H,3], mask[B,H]. Padding is never included in reconstruction loss.
    normalized = (values - self.feature_mean) / self.feature_scale
    normalized = normalized * mask[..., None]
    encoded = self.encoder(torch.cat([normalized, mask[..., None]], dim=-1).flatten(1))
    code = self.codebook.weight
    distances = (
      encoded.square().sum(1, keepdim=True)
      + code.square().sum(1)[None]
      - 2 * encoded @ code.T
    )
    ids = distances.argmin(-1)
    quantized = self.codebook(ids)
    straight = encoded + (quantized - encoded).detach()
    reconstruction = self.decoder(straight).reshape(-1, self.spec["chunk_size"], 3)
    recon_loss = ((reconstruction - normalized).square() * mask[..., None]).sum() / (
      3 * mask.sum()
    ).clamp_min(1)
    vq_loss = (quantized - encoded.detach()).square().mean() + 0.25 * (
      encoded - quantized.detach()
    ).square().mean()
    return {
      "loss": recon_loss + vq_loss,
      "reconstruction_loss": recon_loss,
      "ids": ids,
      "vectors": quantized,
      "reconstruction": reconstruction * self.feature_scale + self.feature_mean,
    }


def chunk_features(features, chunk_size):
  features = np.asarray(features, dtype=np.float32)
  if features.ndim != 4 or features.shape[-1] != 3 or not np.isfinite(features).all():
    raise ValueError("Expected finite features[P,T,nv,3]")
  if chunk_size < 1:
    raise ValueError("chunk_size must be positive")
  p, t, nv, _ = features.shape
  chunks = (t + chunk_size - 1) // chunk_size
  padded = np.zeros((p, chunks * chunk_size, nv, 3), dtype=np.float32)
  padded[:, :t] = features
  mask = np.zeros((p, chunks * chunk_size, nv), dtype=np.float32)
  mask[:, :t] = 1
  values = (
    padded.reshape(p, chunks, chunk_size, nv, 3)
    .transpose(0, 1, 3, 2, 4)
    .reshape(-1, chunk_size, 3)
  )
  masks = (
    mask.reshape(p, chunks, chunk_size, nv)
    .transpose(0, 1, 3, 2)
    .reshape(-1, chunk_size)
  )
  return values, masks, (p, chunks, nv)


def _save_checkpoint(path, checkpoint, *, force=False):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.exists() and not force:
    raise FileExistsError(path)
  fd, name = tempfile.mkstemp(dir=path.parent, suffix=".pt")
  os.close(fd)
  try:
    torch.save(checkpoint, name)
    if force:
      os.replace(name, path)
    else:
      os.link(name, path)
      os.unlink(name)
  finally:
    if os.path.exists(name):
      os.unlink(name)


def _training_state(step, rng=None):
  """Capture replay sampling and Torch RNG alongside learner optimizer state."""
  return {
    "step": int(step),
    "torch_rng_state": torch.get_rng_state(),
    "cuda_rng_state_all": torch.cuda.get_rng_state_all()
    if torch.cuda.is_available()
    else [],
    "numpy_rng_state": None if rng is None else rng.bit_generator.state,
  }


def _restore_training_state(checkpoint, optimizers, rng=None):
  states = checkpoint["optimizer_state_dicts"]
  if len(states) != len(optimizers):
    raise ValueError("Resume optimizer count differs from the current learner")
  for optimizer, state in zip(optimizers, states, strict=True):
    optimizer.load_state_dict(state)
  saved = checkpoint["training_state"]
  torch.set_rng_state(saved["torch_rng_state"].cpu())
  if saved["cuda_rng_state_all"]:
    torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng_state_all"]])
  if rng is not None:
    rng.bit_generator.state = saved["numpy_rng_state"]
  return int(saved["step"])


def train_tokenizer(
  feature_sets,
  output,
  *,
  chunk_size=8,
  latent_dim=32,
  codebook_size=128,
  steps=1000,
  batch_size=256,
  lr=3e-4,
  device="cpu",
  seed=0,
  force=False,
):
  """Fit a shared codebook. Each feature set is a separately declared source.

  This function reports fitting loss only. Independent source trajectories
  must be used for downstream heldout evaluation; IK alternatives are not an
  independent validation set.
  """
  if not feature_sets or min(steps, batch_size) < 1 or not np.isfinite(lr) or lr <= 0:
    raise ValueError("Need feature sets, positive steps/batch_size/lr")
  if Path(output).exists() and not force:
    raise FileExistsError(output)
  torch.manual_seed(seed)
  chunks = [chunk_features(x, chunk_size) for x in feature_sets]
  values = np.concatenate([x[0] for x in chunks])
  masks = np.concatenate([x[1] for x in chunks])
  valid = np.concatenate([x.reshape(-1, 3) for x in feature_sets])
  model = MotionTokenizer(chunk_size, latent_dim, codebook_size).to(device)
  with torch.no_grad():
    model.feature_mean.copy_(torch.as_tensor(valid.mean(0), device=device))
    model.feature_scale.copy_(
      torch.as_tensor(np.maximum(valid.std(0), 1e-3), device=device)
    )
  x, m = torch.as_tensor(values, device=device), torch.as_tensor(masks, device=device)
  # Initialize code vectors from actual encoder outputs rather than empty bins.
  with torch.no_grad():
    normalized = (x - model.feature_mean) / model.feature_scale
    z = model.encoder(
      torch.cat([normalized * m[..., None], m[..., None]], -1).flatten(1)
    )
    selected = torch.arange(codebook_size, device=device) % len(z)
    model.codebook.weight.copy_(z[selected])
  optimizer = torch.optim.Adam(model.parameters(), lr=lr)
  initial = None
  for _step in range(steps):
    idx = torch.randint(len(x), (min(batch_size, len(x)),), device=device)
    out = model(x[idx], m[idx])
    if initial is None:
      initial = float(out["reconstruction_loss"].detach())
    optimizer.zero_grad(set_to_none=True)
    out["loss"].backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
  model.eval()
  total, denom, used = 0.0, 0.0, set()
  with torch.no_grad():
    for start in range(0, len(x), batch_size):
      out = model(x[start : start + batch_size], m[start : start + batch_size])
      weight = float(m[start : start + batch_size].sum())
      total += float(out["reconstruction_loss"]) * weight
      denom += weight
      used.update(out["ids"].cpu().tolist())
  model = model.cpu()
  # Stable identity includes the learned encoder, decoder, codebook and scaling.
  digest = hashlib.sha256()
  for name, value in sorted(model.state_dict().items()):
    digest.update(name.encode())
    digest.update(value.numpy().tobytes())
  metrics = {
    "initial_batch_reconstruction_mse": initial,
    "fit_reconstruction_mse": total / denom,
    "used_codes": len(used),
    "codebook_size": codebook_size,
    "steps": steps,
    "heldout_type": "none_training_fit_only",
    "training_chunks": len(x),
  }
  checkpoint = {
    "state_dict": model.state_dict(),
    "spec": model.spec,
    "metadata": {
      "format": "omniik-vq-tokenizer-v1",
      "tokenizer_id": digest.hexdigest(),
      "feature_layout": ["neutral_tangent", "qvel", "qacc"],
      "metrics": metrics,
    },
  }
  _save_checkpoint(output, checkpoint, force=force)
  return metrics


def load_tokenizer(path, *, device="cpu"):
  checkpoint = torch.load(path, map_location="cpu", weights_only=True)
  if checkpoint.get("metadata", {}).get("format") != "omniik-vq-tokenizer-v1":
    raise ValueError("Unsupported tokenizer checkpoint")
  model = MotionTokenizer(**checkpoint["spec"])
  model.load_state_dict(checkpoint["state_dict"], strict=True)
  return model.to(device).eval(), checkpoint["metadata"]


def encode_paths(robot, paths, checkpoint, *, fps=30.0, batch_size=1024, device="cpu"):
  features, _ = path_features(robot, paths, fps=fps)
  model, info = load_tokenizer(checkpoint, device=device)
  size = model.spec["chunk_size"]
  values, masks, shape = chunk_features(features, size)
  ids, vectors = [], []
  error, denominator = 0.0, 0.0
  with torch.no_grad():
    for start in range(0, len(values), batch_size):
      x = torch.as_tensor(values[start : start + batch_size], device=device)
      m = torch.as_tensor(masks[start : start + batch_size], device=device)
      out = model(x, m)
      ids.append(out["ids"].cpu().numpy())
      vectors.append(out["vectors"].cpu().numpy())
      error += float(out["reconstruction_loss"]) * float(m.sum())
      denominator += float(m.sum())
  output_info = {
    "format": "omniik-tokens-v1",
    "model_fingerprint": robot.fingerprint,
    "tokenizer_id": info["tokenizer_id"],
    "fps": float(fps),
    "dt": 1 / fps,
    "qpos_sha256": hashlib.sha256(
      np.asarray(paths["qpos"], dtype=np.float64).tobytes()
    ).hexdigest(),
    "features_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
    "layout": "[candidate,chunk,dof] with per-token latent vector",
    "dof_schema": dof_schema(robot),
    "chunk_size": size,
    "feature_layout": info["feature_layout"],
    "normalized_reconstruction_mse": error / denominator,
    "source": "new_vq_encoder_fitted_to_IK_generated_paths",
    "policyik_pretrained_weights_loaded": False,
  }
  return {
    "token_ids": np.concatenate(ids).reshape(shape),
    "token_vectors": np.concatenate(vectors).reshape(*shape, model.spec["latent_dim"]),
    "token_mask": np.ones(shape, dtype=bool),
    "chunk_valid_frames": np.minimum(
      size, features.shape[1] - np.arange(shape[1]) * size
    ),
    "chunk_size": np.asarray(size),
    "time_s": np.asarray(paths["time_s"]),
    "metadata_json": json_array(output_info),
  }
