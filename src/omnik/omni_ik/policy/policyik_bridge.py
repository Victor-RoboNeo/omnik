"""Explicit, robot-bound export of a trusted FlashSAC encoder.

No observations, sensor history, future targets or missing fields are invented.
The caller must supply the exact preprocessing/order used by its checkpoint.
This bridge does not make a T1 checkpoint transferable to another robot.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


def _sha256(path):
  digest = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def _manifest(value):
  raw = (
    json.loads(Path(value).read_text())
    if isinstance(value, (str, Path))
    else dict(value)
  )
  for name in ("obs_dim", "obs_fields", "robot_fingerprint", "control_hz", "stage"):
    if name not in raw:
      raise ValueError(f"PolicyIK manifest is missing {name!r}")
  if type(raw["obs_dim"]) is not int or raw["obs_dim"] < 1:
    raise ValueError("obs_dim must be a positive integer")
  if type(raw["stage"]) is not int or raw["stage"] < 1:
    raise ValueError("stage must be an explicit positive integer")
  if (
    not isinstance(raw["robot_fingerprint"], str)
    or not raw["robot_fingerprint"].strip()
  ):
    raise ValueError("robot_fingerprint must be a nonempty model identity")
  if not math.isfinite(float(raw["control_hz"])) or float(raw["control_hz"]) <= 0:
    raise ValueError("control_hz must be finite and positive")
  fields, names, width = raw["obs_fields"], set(), 0
  if not isinstance(fields, list) or not fields:
    raise ValueError(
      "obs_fields must be an ordered nonempty list of {name, shape} mappings"
    )
  for field in fields:
    if (
      not isinstance(field, dict)
      or not isinstance(field.get("name"), str)
      or not field["name"]
    ):
      raise ValueError("Every obs_fields entry needs a nonempty name")
    if field["name"] in names:
      raise ValueError(f"Duplicate observation field: {field['name']}")
    names.add(field["name"])
    shape = field.get("shape")
    if not isinstance(shape, list) or any(type(n) is not int or n < 1 for n in shape):
      raise ValueError(
        f"{field['name']}: shape must be a list of positive integers (or [] for scalar)"
      )
    width += math.prod(shape)
  if width != raw["obs_dim"]:
    raise ValueError(
      f"obs_fields flatten to {width} values, not declared obs_dim={raw['obs_dim']}"
    )
  return raw


def _actor_class(network_file):
  network = Path(network_file).expanduser().resolve()
  if not network.is_file():
    raise FileNotFoundError(network)
  package = next((p for p in network.parents if p.name == "flash_rl"), None)
  if (
    package is None
    or network.relative_to(package).as_posix() != "agents/flashSAC/network.py"
  ):
    raise ValueError(
      "network_file must be the trusted flash_rl/agents/flashSAC/network.py source"
    )
  # Do not quietly reuse another installed copy with a different implementation.
  for name, module in tuple(sys.modules.items()):
    if name == "flash_rl" or name.startswith("flash_rl."):
      filename = getattr(module, "__file__", None)
      if filename and not Path(filename).resolve().is_relative_to(package):
        raise ValueError(
          f"A different flash_rl implementation is already loaded: {filename}"
        )
  sys.path.insert(0, str(package.parent))
  try:
    module = importlib.import_module("flash_rl.agents.flashSAC.network")
  finally:
    sys.path.pop(0)
  if Path(module.__file__).resolve() != network:
    raise ValueError(
      f"Imported network does not match the requested source: {module.__file__}"
    )
  return module.FlashSACActor


class _FlashSACEncoder(nn.Module):
  """The real inference feature path and deterministic actor mean, no sampling."""

  def __init__(self, actor, obs_dim):
    super().__init__()
    self.obs_dim = int(obs_dim)
    self.embedder = actor.embedder
    self.encoder = actor.encoder
    self.post_norm = actor.post_norm
    # Exclude NormalTanhPolicy.forward's stochastic distributions from scripting.
    self.register_buffer(
      "mean_weight", actor.predictor.mean_w.w.weight.detach().clone()
    )
    self.register_buffer("mean_bias", actor.predictor.mean_bias.detach().clone())

  def forward(self, observation: torch.Tensor) -> torch.Tensor:
    torch._assert(observation.dim() == 2, "Expected batched observation [B, obs_dim]")
    torch._assert(
      observation.size(1) == self.obs_dim, "Observation width differs from manifest"
    )
    value = self.embedder(observation, False)
    for block in self.encoder:
      value = block(value, False)
    return self.post_norm(value)

  @torch.jit.export
  def actor_mean(self, observation: torch.Tensor) -> torch.Tensor:
    return torch.tanh(
      F.linear(self.forward(observation), self.mean_weight, self.mean_bias)
    )


def export_flashsac_encoder(
  network_file, checkpoint, manifest, output_dir, *, force=False
):
  """Export a trusted self-owned checkpoint's actor feature path to TorchScript.

  Checkpoint fields: ``stage``, ``actor_blocks``, ``actor_width`` and ``actor``
  state_dict, matching the project's ``policyik-timed-flashsac-v2`` exports.
  No checkpoint is copied, no training runs, and no synthetic input is evaluated.
  The supplied robot/observation binding is recorded as caller-declared unless
  the checkpoint itself contains matching ``robot_fingerprint`` metadata.
  """
  declared = _manifest(manifest)
  checkpoint = Path(checkpoint).expanduser().resolve()
  network = Path(network_file).expanduser().resolve()
  output = Path(output_dir).expanduser().resolve()
  names = ("encoder.pt", "manifest.json")
  for name in names:
    target = output / name
    if target in {checkpoint, network}:
      raise ValueError(f"Output would replace an input: {target}")
    if target.exists() and not force:
      raise FileExistsError(
        f"Refusing to overwrite {target}; set force=True explicitly"
      )
  state = torch.load(checkpoint, weights_only=True, map_location="cpu")
  if not isinstance(state, dict):
    raise ValueError("Expected an exported FlashSAC checkpoint mapping")
  for key in ("stage", "actor_blocks", "actor_width", "actor"):
    if key not in state:
      raise ValueError(
        f"Checkpoint is missing {key!r}; full training directories need an explicit export first"
      )
  if state["stage"] != declared["stage"]:
    raise ValueError("Checkpoint stage differs from the explicit manifest")
  for key in ("actor_blocks", "actor_width"):
    if type(state[key]) is not int or state[key] < 1:
      raise ValueError(f"Checkpoint {key} must be a positive integer")
  binding = state.get("robot_fingerprint")
  if binding is not None and binding != declared["robot_fingerprint"]:
    raise ValueError("Checkpoint robot_fingerprint differs from the explicit manifest")
  weights = state["actor"]
  key = "predictor.mean_w.w.weight"
  if not isinstance(weights, dict) or key not in weights:
    raise ValueError("Checkpoint actor does not match the audited FlashSACActor layout")
  shape = weights[key].shape
  if len(shape) != 2 or shape[1] != state["actor_width"]:
    raise ValueError("Checkpoint actor predictor shape differs from actor_width")
  action_dim = int(shape[0])
  actor = _actor_class(network)(
    state["actor_blocks"], declared["obs_dim"], state["actor_width"], action_dim
  )
  actor.load_state_dict(weights, strict=True)
  actor.eval().requires_grad_(False)
  exported = torch.jit.script(_FlashSACEncoder(actor, declared["obs_dim"]).eval())
  metadata = {
    **declared,
    "format": "omnik.omni_ik.flashsac_encoder.v1",
    "latent_dim": state["actor_width"],
    "action_dim": action_dim,
    "actor_blocks": state["actor_blocks"],
    "checkpoint_sha256": _sha256(checkpoint),
    "checkpoint_format": state.get("format"),
    "network_sha256": _sha256(network),
    "robot_binding": "checkpoint_metadata"
    if binding is not None
    else "caller_declared",
    "feature_path": "embedder(training=False), encoder blocks(training=False), post_norm",
    "actor_output": "tanh of pretrained Gaussian mean; no residual parent controller composed",
    "training_quality_verified": False,
  }
  output.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(prefix=".encoder-", dir=output) as temporary:
    staging = Path(temporary)
    torch.jit.save(exported, str(staging / "encoder.pt"))
    metadata["encoder_sha256"] = _sha256(staging / "encoder.pt")
    (staging / "manifest.json").write_text(
      json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    for name in names:
      if force:
        os.replace(staging / name, output / name)
      else:
        os.link(staging / name, output / name)
  return output / "manifest.json"


class PolicyIKEncoder:
  """Validated feature extractor for already preprocessed, explicitly named data."""

  def __init__(
    self,
    output_dir,
    *,
    robot_fingerprint,
    control_hz,
    obs_fields=None,
    stage=None,
    device="cpu",
  ):
    output = Path(output_dir).expanduser().resolve()
    self.manifest = _manifest(output / "manifest.json")
    if self.manifest.get("format") != "omnik.omni_ik.flashsac_encoder.v1":
      raise ValueError("Unsupported encoder artifact format")
    if robot_fingerprint != self.manifest["robot_fingerprint"]:
      raise ValueError("Encoder robot fingerprint differs from the requested model")
    if not math.isfinite(float(control_hz)) or not math.isclose(
      float(control_hz), float(self.manifest["control_hz"]), rel_tol=0.0, abs_tol=1e-9
    ):
      raise ValueError("Encoder control_hz differs from its observation contract")
    if stage is not None and stage != self.manifest["stage"]:
      raise ValueError("Encoder stage differs from the requested stage")
    if obs_fields is not None and obs_fields != self.manifest["obs_fields"]:
      raise ValueError(
        "Observation field order/schema differs from the encoder contract"
      )
    if _sha256(output / "encoder.pt") != self.manifest.get("encoder_sha256"):
      raise ValueError("Encoder artifact checksum differs from its manifest")
    self.device = torch.device(device)
    self.module = torch.jit.load(
      str(output / "encoder.pt"), map_location=self.device
    ).eval()
    self.obs_dim = self.manifest["obs_dim"]
    self.latent_dim = self.manifest["latent_dim"]

  def pack(self, observations):
    values, batch = [], None
    for field in self.manifest["obs_fields"]:
      name = field["name"]
      if name not in observations:
        raise ValueError(f"Missing real observation field: {name}")
      value = torch.as_tensor(
        observations[name], dtype=torch.float32, device=self.device
      )
      shape = tuple(field["shape"])
      if value.ndim != len(shape) + 1 or tuple(value.shape[1:]) != shape:
        raise ValueError(f"{name}: expected [B, {shape}], got {tuple(value.shape)}")
      if batch is None:
        batch = value.shape[0]
      if batch < 1 or value.shape[0] != batch:
        raise ValueError(f"{name}: inconsistent/empty batch")
      if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name}: observation contains NaN/Inf")
      values.append(value.reshape(batch, -1))
    return torch.cat(values, dim=1)

  @torch.no_grad()
  def encode(self, observations):
    packed = self.pack(observations)
    latent = self.module(packed)
    if latent.shape != (packed.shape[0], self.latent_dim) or not bool(
      torch.isfinite(latent).all()
    ):
      raise ValueError("Encoder returned an invalid latent")
    return latent

  @torch.no_grad()
  def actor_output(self, observations):
    packed = self.pack(observations)
    action = self.module.actor_mean(packed)
    if action.shape != (packed.shape[0], self.manifest["action_dim"]) or not bool(
      torch.isfinite(action).all()
    ):
      raise ValueError("Encoder returned an invalid actor output")
    return action

  __call__ = encode


def load_encoder(output_dir, **requirements):
  return PolicyIKEncoder(output_dir, **requirements)
