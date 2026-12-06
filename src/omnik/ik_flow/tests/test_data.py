"""Flow labels are future joints; conditioning remains current state and EEFs."""

import json

import numpy as np
import pytest

from omnik.ik_flow.data import build_rollout_index, load_training_data, rollout_batch
from omnik.omni_ik.data.data import ACTION_GOAL_LAYOUT, ACTION_GOAL_REFERENCE, KINEMATIC_ACTION_KIND
from omnik.omni_ik.data.io import json_array
from omnik.omni_ik.world_model.world_model import split_by_clip


def _write_fixture(tmp_path, frames=3):
  rows = [(str(source), candidate, frame) for source in range(4) for candidate in range(2) for frame in range(frames)]
  n = len(rows)
  q = np.asarray([[int(source) + .1 * candidate + .02 * frame, 0.25] for source, candidate, frame in rows], np.float32)
  goal = q + np.array([.02, 0], np.float32)
  data = {
    "state": np.concatenate([q, np.tile([.6, 0], (n, 1))], axis=1).astype(np.float32),
    "next_state": np.concatenate([goal, np.tile([.6, 0], (n, 1))], axis=1).astype(np.float32),
    "kinematic_action": goal,
    "eef_target": np.asarray([[int(source) * 100 + candidate * 10 + frame] * 11 for source, candidate, frame in rows], np.float32),
    "dt": np.full(n, 1 / 30),
    "clip_id": np.asarray([row[0] for row in rows]),
    "candidate_id": np.asarray([row[1] for row in rows]),
    "transition_index": np.asarray([row[2] for row in rows]),
    "metadata_json": json_array({
      "nv": 2, "dt": 1 / 30, "model_fingerprint": "flow-test-robot",
      "eef_names": ["tcp"], "eef_target_layout": "world_xyz,rotation6d,position_mask,orientation_mask_per_eef",
      "kinematics": {"end_effectors": [{"name": "tcp"}]},
      "action_input_kind": KINEMATIC_ACTION_KIND,
      "action_layout": ACTION_GOAL_LAYOUT, "action_reference": ACTION_GOAL_REFERENCE,
    }),
  }
  path = tmp_path / "transitions.npz"
  np.savez(path, **data)
  return path, data


def test_train_only_action_statistics_and_source_split(tmp_path):
  path, raw = _write_fixture(tmp_path)
  train, heldout, _ = split_by_clip(raw["clip_id"], seed=0)
  # A heldout target shift must not alter fitted training normalization.
  raw["next_state"][heldout, 0] += 100
  raw["kinematic_action"][heldout, 0] += 100
  np.savez(path, **raw)
  loaded = load_training_data(path, trajectory_length=5)
  np.testing.assert_allclose(loaded.action_offset[0], raw["kinematic_action"][train, 0].mean(), rtol=1e-6)
  np.testing.assert_allclose(loaded.action_scale[0], raw["kinematic_action"][train, 0].std(), rtol=1e-6)
  assert set(raw["clip_id"][loaded.train_indices]).isdisjoint(raw["clip_id"][loaded.heldout_indices])
  assert len(loaded.state) == len(raw["state"])
  assert len(loaded.train_indices) + len(loaded.heldout_indices) == len(raw["state"])


def test_labels_decode_exactly_and_fixed_joint_is_projected(tmp_path):
  path, raw = _write_fixture(tmp_path)
  loaded = load_training_data(path)
  decoded = loaded.target_action * loaded.action_scale + loaded.action_offset
  np.testing.assert_allclose(decoded[:, 0], raw["next_state"][:, :2], atol=1e-6)
  assert loaded.action_scale[1] == 0
  assert loaded.action_offset[1] == .25
  np.testing.assert_array_equal(loaded.target_action[:, :, 1], 0)


def test_preview_preserves_candidate_and_end_validity(tmp_path):
  path, raw = _write_fixture(tmp_path)
  loaded = load_training_data(path, trajectory_length=5)
  # Each source/candidate has exactly three frames; no future joint labels are
  # packed into the EEF trajectory, and the source's last row remains a sample.
  np.testing.assert_array_equal(loaded.trajectory[0, :, 0], [0, 1, 2, 2, 2])
  np.testing.assert_array_equal(loaded.trajectory_mask[0], [1, 1, 1, 0, 0])
  np.testing.assert_array_equal(loaded.trajectory[3, :, 0], [10, 11, 12, 12, 12])
  np.testing.assert_array_equal(loaded.trajectory_mask[2], [1, 0, 0, 0, 0])
  expected_state = raw["state"].copy()
  expected_state[raw["transition_index"] == 0, 2:] = 0
  np.testing.assert_array_equal(loaded.state, expected_state)
  np.testing.assert_array_equal(loaded.data["state"], expected_state)
  spec = loaded.model_spec()
  assert json.loads(json.dumps(spec))["history_length"] == 10
  assert spec["joint_answer_context"] is False
  assert spec["trajectory_length"] == 5
  assert spec["prediction_length"] == 5
  assert spec["action_reference"] == ACTION_GOAL_REFERENCE
  assert spec["state_initial_velocity_prior"] == "zero_at_source_candidate_start_or_temporal_gap"


def test_rejects_velocity_or_misaligned_joint_labels(tmp_path):
  path, raw = _write_fixture(tmp_path)
  raw["kinematic_action"] = raw["kinematic_action"].copy()
  raw["kinematic_action"][0, 0] += 1
  np.savez(path, **raw)
  with pytest.raises(ValueError, match="next_state"):
    load_training_data(path)


def test_heldout_frozen_joint_change_is_not_silently_discarded(tmp_path):
  path, raw = _write_fixture(tmp_path)
  _, heldout, _ = split_by_clip(raw["clip_id"], seed=0)
  raw["next_state"][heldout, 1] += .1
  raw["kinematic_action"][heldout, 1] += .1
  np.savez(path, **raw)
  with pytest.raises(ValueError, match="train-constant"):
    load_training_data(path)


def test_source_and_gap_initial_velocity_does_not_reveal_future_labels(tmp_path):
  path, raw = _write_fixture(tmp_path)
  # Remove source 0/candidate 0/frame 1: frame 2 starts a new independent
  # segment even though its index is nonzero.
  keep = ~((raw["clip_id"] == "0") & (raw["candidate_id"] == 0)
           & (raw["transition_index"] == 1))
  raw = {key: value[keep] if value.ndim else value for key, value in raw.items()}
  np.savez(path, **raw)
  before = load_training_data(path)
  boundary = (raw["transition_index"] == 0) | (
    (raw["clip_id"] == "0") & (raw["candidate_id"] == 0)
    & (raw["transition_index"] == 2)
  )
  np.testing.assert_array_equal(before.state[boundary, 2:], 0)
  np.testing.assert_array_equal(before.state[~boundary], raw["state"][~boundary])
  # Change all first labels and their leaked, copied interval velocities.
  # The model's boundary conditioning must remain identical nonetheless.
  raw["next_state"][boundary, 0] += 7
  raw["kinematic_action"][boundary, 0] += 7
  raw["next_state"][boundary, 2:] = 99
  raw["state"][boundary, 2:] = 99
  np.savez(path, **raw)
  after = load_training_data(path)
  np.testing.assert_array_equal(after.state[boundary], before.state[boundary])
  np.testing.assert_array_equal(after.state[~boundary], raw["state"][~boundary])
  np.testing.assert_array_equal(after.history, before.history)
  np.testing.assert_array_equal(after.data["next_state"], raw["next_state"])
  np.testing.assert_array_equal(after.data["kinematic_action"], raw["kinematic_action"])
  with np.load(path) as stored:
    np.testing.assert_array_equal(stored["state"], raw["state"])


def test_ten_frame_history_is_causal_and_candidate_gap_safe(tmp_path):
  path, raw = _write_fixture(tmp_path, frames=12)
  loaded = load_training_data(path)
  assert loaded.history.shape == (len(raw["state"]), 10, 4)
  np.testing.assert_array_equal(loaded.history[:, -1], loaded.state)
  np.testing.assert_array_equal(loaded.history[0], np.repeat(loaded.state[0, None], 10, axis=0))
  np.testing.assert_array_equal(loaded.history[2, :8], np.repeat(loaded.state[0, None], 8, axis=0))
  np.testing.assert_array_equal(loaded.history[2, -2:], loaded.state[1:3])
  # A different candidate begins with its own repeated state, not the prior
  # candidate's final frame; the same holds for a different source.
  np.testing.assert_array_equal(loaded.history[12], np.repeat(loaded.state[12, None], 10, axis=0))
  np.testing.assert_array_equal(loaded.history[24], np.repeat(loaded.state[24, None], 10, axis=0))
  np.testing.assert_array_equal(loaded.history[11], loaded.state[2:12])
  keep = np.arange(len(raw["state"])) != 1
  raw = {key: value[keep] if value.ndim else value for key, value in raw.items()}
  np.savez(path, **raw)
  gap_data = load_training_data(path)
  # Original frame 2 is now row 1 and cannot see original frame 0 through a gap.
  np.testing.assert_array_equal(gap_data.history[1], np.repeat(gap_data.state[1, None], 10, axis=0))


def test_five_joint_targets_align_with_eef_preview_and_tail_mask(tmp_path):
  path, raw = _write_fixture(tmp_path, frames=6)
  loaded = load_training_data(path, trajectory_length=5, history_length=10)
  assert loaded.target_action.shape == (len(raw["state"]), 5, 2)
  assert loaded.action_scale.shape == (2,)
  assert loaded.action_offset.shape == (2,)
  decoded = loaded.target_action * loaded.action_scale + loaded.action_offset
  np.testing.assert_allclose(decoded[0], raw["next_state"][0:5, :2], atol=1e-6)
  np.testing.assert_array_equal(loaded.trajectory[0, :, 0], [0, 1, 2, 3, 4])
  np.testing.assert_allclose(decoded[6], raw["next_state"][6:11, :2], atol=1e-6)
  np.testing.assert_array_equal(loaded.target_mask, loaded.trajectory_mask)
  np.testing.assert_array_equal(loaded.target_mask[3:6], [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]])
  # Every real label, including the final transition, remains supervised once
  # at slot 0; repeated padding has zero validity for the flow loss.
  np.testing.assert_array_equal(loaded.target_mask[:, 0], 1)
  np.testing.assert_allclose(decoded[:, 0], raw["next_state"][:, :2], atol=1e-6)


def test_rollout_index_contains_complete_train_only_eight_step_chains(tmp_path):
  path, raw = _write_fixture(tmp_path, frames=12)
  loaded = load_training_data(path)
  index = build_rollout_index(loaded, horizon=8)
  assert index.horizon == 8
  assert index.rows.shape == (len(loaded.train_indices) // 12 * 5, 8)
  assert index.acceleration_mask.shape == index.rows.shape
  assert set(index.rows.flat).issubset(set(loaded.train_indices))
  assert set(index.rows.flat).isdisjoint(loaded.heldout_indices)
  for chain in index.rows:
    assert len(set(raw["clip_id"][chain])) == 1
    assert len(set(raw["candidate_id"][chain])) == 1
    np.testing.assert_array_equal(np.diff(raw["transition_index"][chain]), 1)
  np.testing.assert_array_equal(index.acceleration_mask, loaded.predecessor_rows[index.rows] >= 0)
  sample = index.sample(np.random.default_rng(7), batch_size=4)
  assert sample.shape == (4, 8)
  assert all(any(np.array_equal(chain, expected) for expected in index.rows) for chain in sample)


def test_rollout_never_joins_windows_candidates_or_gaps_even_if_rows_shuffled(tmp_path):
  path, raw = _write_fixture(tmp_path, frames=12)
  # Reuse candidate and transition IDs in two explicit windows of one source.
  raw["window_id"] = (raw["transition_index"] // 6).astype(str)
  raw["transition_index"] %= 6
  keep = ~((raw["window_id"] == "0") & (raw["transition_index"] == 2))
  raw = {key: value[keep] if value.ndim else value for key, value in raw.items()}
  order = np.random.default_rng(19).permutation(len(raw["state"]))
  raw = {key: value[order] if value.ndim else value for key, value in raw.items()}
  np.savez(path, **raw)
  loaded = load_training_data(path)
  index = build_rollout_index(loaded, horizon=4)
  assert len(index.rows)
  for chain in index.rows:
    assert len(set(raw["clip_id"][chain])) == 1
    assert len(set(raw["candidate_id"][chain])) == 1
    assert set(raw["window_id"][chain]) == {"1"}
    np.testing.assert_array_equal(np.diff(raw["transition_index"][chain]), 1)
  for row in np.flatnonzero((raw["window_id"] == "0") & (raw["transition_index"] == 1)):
    np.testing.assert_array_equal(loaded.trajectory_mask[row], [1, 0, 0, 0, 0])
  for row in np.flatnonzero(raw["transition_index"] == 0):
    np.testing.assert_array_equal(loaded.history_indices[row], row)
    np.testing.assert_array_equal(loaded.state[row, 2:], 0)


def test_short_segments_have_no_complete_rollout_seeds(tmp_path):
  path, _ = _write_fixture(tmp_path, frames=7)
  loaded = load_training_data(path)
  index = build_rollout_index(loaded, horizon=8)
  assert index.rows.shape == (0, 8)
  assert index.acceleration_mask.shape == (0, 8)
  with pytest.raises(ValueError, match="No complete train-only"):
    index.sample(np.random.default_rng(0), batch_size=2)


def test_rollout_batch_aligns_preview_references_and_acceleration_without_history_expansion(tmp_path):
  path, raw = _write_fixture(tmp_path, frames=8)
  frame = raw["transition_index"].astype(np.float32)
  raw["state"][:, 2] = frame * .1
  raw["next_state"][:, 2] = (frame + 1) * .1
  np.savez(path, **raw)
  loaded = load_training_data(path)
  index = build_rollout_index(loaded, horizon=8)
  batch = rollout_batch(loaded, index.rows[:2])
  rows = index.rows[:2]
  assert batch["initial_history"].shape == (2, 10, 4)
  assert batch["trajectory"].shape == (2, 8, 5, 11)
  assert batch["target_action"].shape == (2, 8, 5, 2)
  assert batch["reference_state"].shape == (2, 8, 4)
  assert batch["reference_next_state"].shape == (2, 8, 4)
  assert batch["joint_goal"].shape == batch["velocity"].shape == batch["acceleration"].shape == (2, 8, 2)
  np.testing.assert_array_equal(batch["initial_history"], loaded.history[rows[:, 0]])
  np.testing.assert_array_equal(batch["reference_state"], loaded.state[rows])
  np.testing.assert_array_equal(batch["reference_next_state"], raw["next_state"][rows])
  np.testing.assert_array_equal(batch["joint_goal"], raw["next_state"][rows, :2])
  np.testing.assert_array_equal(batch["velocity"], raw["next_state"][rows, 2:])
  np.testing.assert_array_equal(batch["acceleration_mask"], [[0, 1, 1, 1, 1, 1, 1, 1]] * 2)
  np.testing.assert_array_equal(batch["acceleration"][:, 0], 0)
  np.testing.assert_allclose(batch["acceleration"][:, 1:, 0], 3, atol=2e-6)
  decoded = batch["target_action"][:, :, 0] * loaded.action_scale + loaded.action_offset
  np.testing.assert_allclose(decoded, batch["joint_goal"], atol=1e-6)
  np.testing.assert_array_equal(batch["trajectory_mask"][:, -1], [[1, 0, 0, 0, 0]] * 2)


def test_rollout_batch_rejects_heldout_or_nonconsecutive_supervision(tmp_path):
  path, _ = _write_fixture(tmp_path, frames=12)
  loaded = load_training_data(path)
  index = build_rollout_index(loaded)
  with pytest.raises(ValueError, match="train-only"):
    rollout_batch(loaded, loaded.heldout_indices[:8][None])
  jumped = index.rows[:1].copy()
  jumped[:, [3, 4]] = jumped[:, [4, 3]]
  with pytest.raises(ValueError, match="consecutive"):
    rollout_batch(loaded, jumped)


def test_rollout_index_checks_every_transition_not_only_train_seed(tmp_path):
  path, raw = _write_fixture(tmp_path, frames=12)
  loaded = load_training_data(path)
  seed = int(loaded.train_indices[0])
  source, candidate = raw["clip_id"][seed], raw["candidate_id"][seed]
  track = (raw["clip_id"] == source) & (raw["candidate_id"] == candidate)
  removed = np.flatnonzero(track & (raw["transition_index"] == 6))[0]
  # Exercise the index independently of the normal whole-source split: a
  # valid training seed must not pull a non-training transition later on.
  loaded.train_indices = loaded.train_indices[loaded.train_indices != removed]
  loaded.heldout_indices = np.r_[loaded.heldout_indices, removed]
  index = build_rollout_index(loaded, horizon=8)
  assert not np.any(track[index.seed_rows])
  assert removed not in index.rows


def test_explicit_source_split_keeps_different_windows_of_source_together(tmp_path):
  path, raw = _write_fixture(tmp_path, frames=10)
  raw["source_id"] = raw["clip_id"].copy()
  raw["window_id"] = (raw["transition_index"] // 5).astype(str)
  raw["clip_id"] = np.asarray([f"{source}/window-{window}" for source, window in zip(raw["source_id"], raw["window_id"], strict=True)])
  raw["transition_index"] %= 5
  np.savez(path, **raw)
  loaded = load_training_data(path)
  assert set(raw["source_id"][loaded.train_indices]).isdisjoint(raw["source_id"][loaded.heldout_indices])
  for chain in build_rollout_index(loaded, horizon=5).rows:
    assert len(set(raw["source_id"][chain])) == 1
    assert len(set(raw["window_id"][chain])) == 1
    np.testing.assert_array_equal(raw["transition_index"][chain], np.arange(5))
