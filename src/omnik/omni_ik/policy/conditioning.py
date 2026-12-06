"""Bind actual pretrained PolicyIK features to aligned transition rows."""

from __future__ import annotations

import numpy as np

from omnik.omni_ik.data.io import json_array, metadata, read_npz
from omnik.omni_ik.policy.policyik_bridge import _sha256, load_encoder


def condition_with_policyik(
  dataset_path, encoder_path, observations_path, *, device="cpu", batch_size=1024
):
  dataset = read_npz(dataset_path)
  info = metadata(dataset)
  observations = read_npz(observations_path)
  observed_info = metadata(observations)
  if info.get("policyik_encoder_sha256"):
    raise ValueError("Dataset already contains PolicyIK conditioning")
  if observed_info.get("dataset_sha256") != _sha256(dataset_path):
    raise ValueError("Observation file is not bound to this exact transition dataset")
  for key in ["clip_id", "candidate_id", "transition_index"]:
    if key not in observations or not np.array_equal(observations[key], dataset[key]):
      raise ValueError(f"PolicyIK observation row alignment mismatch: {key}")
  encoder = load_encoder(
    encoder_path,
    robot_fingerprint=info["model_fingerprint"],
    control_hz=1 / float(info["dt"]),
    device=device,
  )
  names = [item["name"] for item in encoder.manifest["obs_fields"]]
  n = len(dataset["state"])
  for name in names:
    if name not in observations or len(observations[name]) != n:
      raise ValueError(f"Missing or unaligned real PolicyIK observation field: {name}")
  latent = []
  for start in range(0, n, batch_size):
    latent.append(
      encoder.encode(
        {name: observations[name][start : start + batch_size] for name in names}
      )
      .cpu()
      .numpy()
    )
  base_dim = dataset["token_context"].shape[1]
  dataset["token_context"] = np.concatenate(
    [dataset["token_context"], np.concatenate(latent)], axis=1
  )
  info.update(
    policyik_encoder_sha256=encoder.manifest["encoder_sha256"],
    policyik_checkpoint_sha256=encoder.manifest["checkpoint_sha256"],
    policyik_robot_binding=encoder.manifest["robot_binding"],
    policyik_latent_dim=encoder.latent_dim,
    token_context_base_dim=base_dim,
    token_context_layout="dof_major_flatten_plus_policyik",
    policyik_observations_sha256=_sha256(observations_path),
    condition_semantics="new IK motion tokens followed by actual pretrained FlashSAC actor latent",
  )
  dataset["metadata_json"] = json_array(info)
  return dataset
