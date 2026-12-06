"""Token chunk layout, padding exclusion and checkpoint/encoding contracts."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from omnik.omni_ik.data.data import path_features
from omnik.omni_ik.data.io import metadata
from omnik.omni_ik.tests.test_data import _fixture
from omnik.omni_ik.world_model.tokens import (
  MotionTokenizer,
  chunk_features,
  encode_paths,
  load_tokenizer,
  train_tokenizer,
)


class TokenTests(unittest.TestCase):
  def test_chunks_preserve_path_chunk_dof_order_and_pad_only_end(self):
    features = np.arange(2 * 5 * 2 * 3, dtype=np.float32).reshape(2, 5, 2, 3)
    values, masks, shape = chunk_features(features, 3)
    self.assertEqual(shape, (2, 2, 2))
    for path in range(2):
      for chunk in range(2):
        for dof in range(2):
          row = (path * 2 + chunk) * 2 + dof
          valid = 3 if chunk == 0 else 2
          np.testing.assert_array_equal(
            values[row, :valid], features[path, chunk * 3 : chunk * 3 + valid, dof]
          )
          np.testing.assert_array_equal(masks[row], [1] * valid + [0] * (3 - valid))
          np.testing.assert_array_equal(values[row, valid:], 0)

  def test_finite_padded_values_do_not_affect_tokens_or_reconstruction_loss(self):
    torch.manual_seed(4)
    model = MotionTokenizer(
      chunk_size=3, latent_dim=4, codebook_size=8, hidden_dim=8
    ).eval()
    values = torch.randn(2, 3, 3)
    masks = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    altered = values.clone()
    altered[masks == 0] = 100000
    with torch.no_grad():
      first, second = model(values, masks), model(altered, masks)
    torch.testing.assert_close(first["ids"], second["ids"])
    torch.testing.assert_close(first["vectors"], second["vectors"])
    torch.testing.assert_close(
      first["reconstruction_loss"], second["reconstruction_loss"]
    )

  def test_train_load_encode_keeps_exact_identity_and_partial_chunk_frames(self):
    torch.set_num_threads(1)
    robot, paths = _fixture()
    features, _ = path_features(robot, paths)
    with tempfile.TemporaryDirectory() as directory:
      checkpoint = Path(directory) / "tokenizer.pt"
      metrics = train_tokenizer(
        [features],
        checkpoint,
        chunk_size=3,
        latent_dim=4,
        codebook_size=8,
        steps=3,
        batch_size=4,
        seed=3,
      )
      self.assertTrue(np.isfinite(metrics["fit_reconstruction_mse"]))
      self.assertEqual(metrics["heldout_type"], "none_training_fit_only")
      model, info = load_tokenizer(checkpoint)
      result = encode_paths(robot, paths, checkpoint, batch_size=3)
      self.assertEqual(result["token_ids"].shape, (2, 2, 2))
      self.assertEqual(result["token_vectors"].shape, (2, 2, 2, 4))
      np.testing.assert_array_equal(result["chunk_valid_frames"], [3, 2])
      self.assertTrue(result["token_mask"].all())
      np.testing.assert_array_equal(result["time_s"], paths["time_s"])
      encoded_meta = metadata(result)
      self.assertEqual(encoded_meta["tokenizer_id"], info["tokenizer_id"])
      self.assertEqual(
        encoded_meta["qpos_sha256"],
        hashlib.sha256(paths["qpos"].astype(np.float64).tobytes()).hexdigest(),
      )
      self.assertEqual(
        encoded_meta["features_sha256"], hashlib.sha256(features.tobytes()).hexdigest()
      )
      expected = (
        model.codebook(torch.as_tensor(result["token_ids"], dtype=torch.long))
        .detach()
        .numpy()
      )
      np.testing.assert_array_equal(result["token_vectors"], expected)
      with self.assertRaises(FileExistsError):
        train_tokenizer([features], checkpoint, steps=1)


if __name__ == "__main__":
  unittest.main()
