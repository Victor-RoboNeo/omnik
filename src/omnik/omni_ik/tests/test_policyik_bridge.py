"""Bridge parity and explicit observation-contract validation.

Weights here are test-created; these tests make no claim about trained quality.
"""

import json
import os
from pathlib import Path

import pytest
import torch

from omnik.omni_ik.policy.policyik_bridge import (
  _actor_class,
  export_flashsac_encoder,
  load_encoder,
)


@pytest.fixture
def exported(tmp_path):
  default = (
    next(
      parent
      for parent in Path(__file__).resolve().parents
      if (parent / "policyik_reference").is_dir()
    )
    / "policyik_reference"
    / "hardware"
    / "flash_rl"
    / "agents"
    / "flashSAC"
    / "network.py"
  )
  network = Path(os.environ.get("POLICYIK_REFERENCE_NETWORK", str(default)))
  assert network.is_file(), f"Audited PolicyIK source not found: {network}"
  torch.manual_seed(17)
  actor = _actor_class(network)(2, 7, 12, 4).eval()
  with torch.no_grad():
    for module in actor.modules():
      if hasattr(module, "running_mean"):
        module.running_mean.copy_(torch.randn_like(module.running_mean) * 0.2)
        module.running_var.copy_(torch.rand_like(module.running_var) + 0.5)
  checkpoint = tmp_path / "actor.pt"
  torch.save(
    {
      "format": "policyik-timed-flashsac-v2",
      "stage": 2,
      "actor_blocks": 2,
      "actor_width": 12,
      "actor": actor.state_dict(),
    },
    checkpoint,
  )
  manifest = {
    "obs_dim": 7,
    "obs_fields": [
      {"name": "q", "shape": [2]},
      {"name": "eef_error", "shape": [2, 2]},
      {"name": "phase", "shape": []},
    ],
    "robot_fingerprint": "synthetic-test-robot",
    "control_hz": 60,
    "stage": 2,
  }
  output = tmp_path / "exported"
  export_flashsac_encoder(network, checkpoint, manifest, output)
  loader = load_encoder(
    output,
    robot_fingerprint="synthetic-test-robot",
    control_hz=60,
    obs_fields=manifest["obs_fields"],
    stage=2,
  )
  observations = {
    "q": torch.randn(5, 2),
    "eef_error": torch.randn(5, 2, 2),
    "phase": torch.linspace(0, 1, 5),
  }
  return network, checkpoint, manifest, output, actor, loader, observations


def test_scripted_encoder_and_actor_mean_match_actual_flashsac(exported):
  _, _, _, output, actor, loader, observations = exported
  packed = torch.cat(
    [
      observations["q"],
      observations["eef_error"].flatten(1),
      observations["phase"][:, None],
    ],
    dim=1,
  )
  with torch.no_grad():
    expected = actor.embedder(packed, False)
    for block in actor.encoder:
      expected = block(expected, False)
    expected = actor.post_norm(expected)
    expected_action = actor.get_mean_and_std(packed, False)[0].tanh()
  torch.testing.assert_close(loader(observations), expected, atol=1e-6, rtol=1e-6)
  torch.testing.assert_close(
    loader.actor_output(observations), expected_action, atol=1e-6, rtol=1e-6
  )
  assert loader(observations).shape == (5, 12)
  metadata = json.loads((output / "manifest.json").read_text())
  assert metadata["robot_binding"] == "caller_declared"
  assert metadata["training_quality_verified"] is False
  assert actor.embedder.norm.running_mean.equal(
    loader.module.embedder.norm.running_mean
  )


@pytest.mark.parametrize(
  "changes,match",
  [
    ({"robot_fingerprint": "different-robot"}, "robot fingerprint"),
    ({"control_hz": 30}, "control_hz"),
    ({"stage": 1}, "stage"),
    ({"obs_fields": [{"name": "q", "shape": [7]}]}, "order/schema"),
  ],
)
def test_loader_rejects_incompatible_binding(exported, changes, match):
  _, _, _, output, _, _, _ = exported
  request = {"robot_fingerprint": "synthetic-test-robot", "control_hz": 60}
  request.update(changes)
  with pytest.raises(ValueError, match=match):
    load_encoder(output, **request)


@pytest.mark.parametrize(
  "failure,match",
  [
    ("missing", "Missing real observation"),
    ("shape", "expected"),
    ("batch", "inconsistent/empty batch"),
    ("nonfinite", "NaN/Inf"),
  ],
)
def test_no_missing_or_malformed_observations_are_fabricated(exported, failure, match):
  _, _, _, _, _, loader, observations = exported
  observations = dict(observations)
  if failure == "missing":
    observations.pop("q")
  elif failure == "shape":
    observations["eef_error"] = observations["eef_error"].flatten(1)
  elif failure == "batch":
    observations["phase"] = observations["phase"][:1]
  else:
    observations["q"][0, 0] = float("nan")
  with pytest.raises(ValueError, match=match):
    loader(observations)


def test_artifact_tamper_and_accidental_overwrite_are_detected(exported):
  network, checkpoint, manifest, output, _, _, _ = exported
  with pytest.raises(FileExistsError, match="Refusing to overwrite"):
    export_flashsac_encoder(network, checkpoint, manifest, output)
  artifact = output / "encoder.pt"
  artifact.write_bytes(artifact.read_bytes() + b"tamper")
  with pytest.raises(ValueError, match="checksum"):
    load_encoder(output, robot_fingerprint="synthetic-test-robot", control_hz=60)


def test_export_rejects_wrong_stage_and_field_dimension(exported, tmp_path):
  network, checkpoint, manifest, _, _, _, _ = exported
  with pytest.raises(ValueError, match="stage differs"):
    export_flashsac_encoder(
      network, checkpoint, {**manifest, "stage": 1}, tmp_path / "bad_stage"
    )
  with pytest.raises(ValueError, match="flatten to"):
    export_flashsac_encoder(
      network, checkpoint, {**manifest, "obs_dim": 8}, tmp_path / "bad_width"
    )
