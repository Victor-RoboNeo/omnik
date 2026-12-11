"""Dynamic-goal replay: continuity, real history, and ring-generation safety."""

from types import SimpleNamespace

import pytest
import torch

from omnik.omni_ik.env.fk_rewards import FKRewardConfig, quaternion_matrix
from omnik.omni_ik.fk_policy.dher import DHERReplayBuffer


def make_buffer(capacity=40, *, num_envs=1, lengths=(4, 6), probability=1.0):
  targets = torch.zeros(len(lengths), max(lengths), 2, 11)
  targets[..., 3:9] = torch.tensor([1., 0., 0., 1., 0., 0.])
  targets[..., 9:11] = 1
  for dataset in range(len(lengths)):
    targets[dataset, :, :, 0] = torch.arange(max(lengths))[:, None]
    targets[dataset, :, 1, 0] += .25
  # Source commands miss their own task but track the donor's moving task.
  targets[0, ..., 0] += 100
  env = SimpleNamespace(
    num_envs=num_envs, num_eefs=2, future_steps=3, targets=targets,
    lengths=torch.tensor(lengths), reward_config=FKRewardConfig(),
    dt=.1, position_scale_m=2.0,
  )
  obs_dim = 2 + 18 + 3 * 2 * 11 + 4
  return DHERReplayBuffer(capacity, obs_dim, 1, "cpu", env=env,
                          candidate_count=32, hindsight_probability=probability)


def eef_at(x):
  result = torch.zeros(2, 7)
  result[:, 0] = torch.tensor([x, x + .25])
  result[:, 3] = 1
  return result


def observation(buffer, eef, frame, length):
  obs = torch.zeros(buffer.obs_dim)
  obs[:2] = torch.tensor([.2, .3])
  current = torch.cat((eef[:, :3] / buffer.position_scale_m,
                       quaternion_matrix(eef[:, 3:7])[..., :2].reshape(2, 6)), -1)
  obs[2:20] = current.flatten()
  obs[-4:] = torch.tensor([(length - frame) / length, float(frame == 0), 1., float(frame == 0) / 3])
  return obs


def add_episode(buffer, dataset, *, offsets=None, certificates=None, success=False):
  assert buffer.num_envs == 1
  length = int(buffer.lengths[dataset])
  offsets = [0.] * length if offsets is None else offsets
  certificates = [True] * length if certificates is None else certificates
  previous = eef_at(-1.)
  written = []
  for frame in range(length):
    current = eef_at(frame + offsets[frame] + (1000 if dataset else 0))
    obs = observation(buffer, previous, frame, length)[None]
    next_obs = observation(buffer, current, frame + 1, length)[None]
    terminal = frame == length - 1
    bonus = 50. if success and terminal else 0.
    info = dict(
      episode_id=torch.tensor([dataset]), frame_index=torch.tensor([frame]),
      achieved_next_eef=current[None], frame_certificate=torch.tensor([certificates[frame]]),
      whole_path_success=torch.tensor([success and terminal]),
      complete_path_bonus=torch.tensor([bonus]),
      reward_position=torch.tensor([.03]), reward_orientation=torch.tensor([.05]),
    )
    written.append(buffer.position)
    buffer.add(obs, torch.tensor([[.4]]), torch.tensor([.78 + bonus]), next_obs,
               torch.tensor([terminal]), torch.tensor([False]), info)
    previous = current
  return written


def prepared_buffer(**kwargs):
  buffer = make_buffer(**kwargs)
  source = add_episode(buffer, 0)
  add_episode(buffer, 1)
  return buffer, source


def test_dynamic_donor_preview_and_next_preview_are_continuous():
  buffer, source = prepared_buffer()
  indices = torch.tensor([source[1], source[3]])
  raw_obs = buffer.storage["obs"][indices].clone()
  raw_next = buffer.storage["next_obs"][indices].clone()
  batch, valid = buffer._relabel_batch(indices, torch.tensor([1, 1]), torch.tensor([0, 0]))
  assert valid.all()
  preview = batch["obs"][:, 20:-4].reshape(2, 3, 2, 11)
  assert torch.allclose(preview[0, :, :, 0], torch.tensor([[.5, .5], [1., 1.], [1.5, 1.5]]))
  assert torch.equal(preview[1, :, :, 9], torch.tensor([[1., 1.], [0., 0.], [0., 0.]]))
  next_preview = batch["next_obs"][:, 20:-4].reshape(2, 3, 2, 11)
  assert torch.allclose(next_preview[0, :, :, 0], torch.tensor([[.5, .5], [1., 1.], [0., 0.]]))
  assert not next_preview[1].any()  # Source termination clears the entire preview.
  assert torch.equal(batch["obs"][:, :20], raw_obs[:, :20])
  assert torch.equal(batch["next_obs"][:, :20], raw_next[:, :20])
  assert torch.equal(batch["obs"][:, -4], raw_obs[:, -4])
  assert torch.equal(batch["action"], buffer.storage["action"][indices])
  assert batch["reward"][0].item() == pytest.approx(.9)
  assert batch["reward"][1].item() == pytest.approx(50.9)


@pytest.mark.parametrize("offsets,certificates,expected_tier,bonus", [
  ([.02, 0., .03, 0.], [True] * 4, 2, 5.),
  ([.08, 0., 0., 0.], [True] * 4, 3, 0.),
  ([.5, 0., 0., 0.], [True] * 4, 0, 0.),
  ([0., 0., 0., 0.], [False, True, True, True], 0, 0.),
])
def test_full_prefix_tier_and_terminal_bonus_not_invented_by_one_match(
    offsets, certificates, expected_tier, bonus):
  buffer = make_buffer()
  source = add_episode(buffer, 0, offsets=offsets, certificates=certificates)
  add_episode(buffer, 1)
  # The last achieved pose is an exact donor match in every case.
  batch, valid = buffer._relabel_batch(torch.tensor([source[-1]]), torch.tensor([1]), torch.tensor([0]))
  assert valid.item()
  assert batch["next_obs"][0, -1].item() == pytest.approx(expected_tier / 3)
  assert batch["next_obs"][0, -3].item() == float(expected_tier > 0)
  assert batch["reward"].item() == pytest.approx(.9 + bonus)


def test_empty_prefix_and_first_real_transition_have_different_certificates():
  buffer = make_buffer()
  source = add_episode(buffer, 0, offsets=[.5, 0., 0., 0.])
  add_episode(buffer, 1)
  batch, valid = buffer._relabel_batch(torch.tensor([source[0]]), torch.tensor([1]), torch.tensor([0]))
  assert valid.item()
  assert batch["obs"][0, -3].item() == 1
  assert batch["obs"][0, -1].item() == pytest.approx(1 / 3)
  assert batch["next_obs"][0, -3].item() == 0
  assert batch["next_obs"][0, -1].item() == 0


def test_overwritten_prefix_generation_rejects_old_source():
  buffer, source = prepared_buffer(capacity=17)
  end_index = torch.tensor([source[-1]])
  assert buffer._eligible_sources(end_index).item()
  add_episode(buffer, 0)
  add_episode(buffer, 1)
  # Original frame 3 remains, but original frame 0 has been overwritten.
  assert buffer.metadata["stamp"][end_index].item() == 3
  assert not buffer._eligible_sources(end_index).item()
  _, valid = buffer._relabel_batch(end_index, torch.tensor([1]), torch.tensor([0]))
  assert not valid.item()


def test_matching_checks_both_hands_and_rotation():
  torch.manual_seed(20)
  buffer, source = prepared_buffer()
  anchors = torch.full((64,), source[-1])
  _, offsets, matched = buffer._candidate_matches(anchors)
  assert matched.any()  # Candidate search is intentionally bounded/probabilistic.
  assert not offsets[matched].any()
  buffer.metadata["achieved_next_eef"][source[-1], 1, 3:7] = torch.tensor([0., 1., 0., 0.])
  assert not buffer._candidate_matches(anchors)[2].any()
  buffer.metadata["achieved_next_eef"][source[-1], 1, 3:7] = torch.tensor([1., 0., 0., 0.])
  buffer.metadata["achieved_next_eef"][source[-1], 1, 0] += 2
  assert not buffer._candidate_matches(anchors)[2].any()


def test_replay_capacity_unchanged_and_unmatched_samples_fall_back():
  buffer = make_buffer(capacity=17)
  add_episode(buffer, 0)
  # No completed failed donor was observed; source rollout alone is insufficient.
  batch = buffer.sample(64)
  assert set(batch) == {"obs", "action", "reward", "next_obs", "terminated", "truncated"}
  assert torch.allclose(batch["reward"], torch.full((64,), .78))
  assert not batch["obs"][:, 20:-4].any()
  assert buffer.stats()["dher_actual_fraction"].item() == 0
  assert buffer.capacity == 17
  assert all(value.shape[0] == 17 for value in buffer.storage.values())
  assert "obs" not in buffer.metadata and "action" not in buffer.metadata


def test_sample_relabels_without_mutating_stored_transitions():
  torch.manual_seed(99)
  buffer, _ = prepared_buffer()
  stored = {key: value[:len(buffer)].clone() for key, value in buffer.storage.items()}
  batch = buffer.sample(512)
  assert buffer.stats()["dher_actual_fraction"] > 0
  assert buffer.stats()["dher_relabeled_samples"] > 0
  assert (batch["reward"] != .78).any()
  for key in stored:
    assert torch.equal(buffer.storage[key][:len(buffer)], stored[key])
  assert len(buffer) == 10


def test_success_rate_uses_recent_whole_episodes_and_checkpoint_restores_metadata():
  buffer = make_buffer(capacity=32, lengths=(1, 1))
  for episode in range(105):
    add_episode(buffer, episode % 2, success=episode >= 5)
  assert buffer.stats()["dher_recent_success_rate"].item() == 1
  assert buffer.sample(32)["obs"].shape[0] == 32
  assert buffer.stats()["dher_requested_fraction"].item() == 0
  restored = make_buffer(capacity=32, lengths=(1, 1))
  restored.load_state_dict(buffer.state_dict())
  assert restored.total_inserted == 105
  assert torch.equal(restored.metadata["stamp"], buffer.metadata["stamp"])
  assert torch.equal(restored.failed_observations, buffer.failed_observations)
  assert restored.stats()["dher_recent_success_rate"].item() == 1


def test_rejects_donor_without_full_source_horizon_and_oversized_history_chunk():
  buffer, source = prepared_buffer()
  _, valid = buffer._relabel_batch(torch.tensor([source[0]]), torch.tensor([1]), torch.tensor([3]))
  assert not valid.item()  # Donor has only six frames, source needs four.
  with pytest.raises(ValueError, match="bounded row chunk"):
    buffer._relabel_batch(torch.zeros(257, dtype=torch.long), torch.ones(257, dtype=torch.long),
                          torch.zeros(257, dtype=torch.long))


def test_requires_reset_safe_metadata_and_four_status_columns():
  buffer = make_buffer()
  with pytest.raises(ValueError, match="transition info"):
    buffer.add(torch.zeros(1, buffer.obs_dim), torch.zeros(1, 1), torch.zeros(1),
               torch.zeros(1, buffer.obs_dim), torch.tensor([False]), torch.tensor([False]))
  with pytest.raises(ValueError, match="four certificate"):
    DHERReplayBuffer(40, buffer.obs_dim - 1, 1, "cpu", env=buffer.env)


@pytest.mark.parametrize("shape", ["inverse_quadratic", "tanh"])
@pytest.mark.parametrize("masks", [(0., 0.), (1., 0.), (0., 1.), (1., 1.)])
def test_dher_recomputed_pose_rewards_match_environment_for_large_errors(shape, masks):
  from dataclasses import replace
  from omnik.omni_ik.env.fk_rewards import compute_fk_reward

  buffer = make_buffer()
  buffer.cfg = replace(buffer.cfg, pose_reward_shape=shape,
    position_reward_tier3_weight=.5, orientation_reward_tier3_weight=.5,
    position_decay_tier3_m=.5, orientation_decay_tier3_deg=90.)
  achieved = torch.stack([eef_at(x) for x in (.02, .3, .5, 1.)])
  angles = torch.tensor([0., 40., 100., 180.]) * torch.pi / 180
  achieved[:, 1, 3] = torch.cos(angles / 2)
  achieved[:, 1, 5] = torch.sin(angles / 2)
  desired = buffer.env.targets[1, 0].expand(4, -1, -1).clone()
  desired[..., 9:11] = torch.tensor(masks)
  position, orientation, tier = buffer._pose_terms(achieved, desired)
  q = torch.zeros(4, 1)
  result = compute_fk_reward(achieved, desired, q, q, q,
    torch.ones(4, dtype=torch.bool), q, torch.ones(1), -torch.ones(1), torch.ones(1),
    torch.ones(4, dtype=torch.bool), True, .1, buffer.cfg)
  torch.testing.assert_close(position, result["position_reward"])
  torch.testing.assert_close(orientation, result["orientation_reward"])
  torch.testing.assert_close(tier, result["complete_tier"])


@pytest.mark.parametrize("tier3_bonus", [0., 1.])
def test_tier3_hindsight_completion_pays_configured_bonus_only_at_terminal(tier3_bonus):
  buffer = make_buffer()
  buffer.cfg.complete_tier3_path_bonus = tier3_bonus
  source = add_episode(buffer, 0, offsets=[.08, 0., 0., 0.])
  add_episode(buffer, 1)
  batch, valid = buffer._relabel_batch(torch.tensor([source[1], source[-1]]),
                                      torch.tensor([1, 1]), torch.tensor([0, 0]))
  assert valid.all()
  # The exact endpoint must not erase the earlier Tier 3 frame.
  torch.testing.assert_close(batch["next_obs"][:, -1], torch.ones(2))
  assert batch["reward"][0].item() == pytest.approx(.9)
  assert batch["reward"][1].item() == pytest.approx(.9 + tier3_bonus)


def test_configured_aligned_tiers_match_environment_and_full_path_relabeling():
  from omnik.omni_ik.fk_policy.config import load_config
  from omnik.omni_ik.env.fk_rewards import compute_fk_reward

  buffer = make_buffer()
  buffer.cfg = load_config().reward
  achieved = torch.stack([eef_at(x) for x in (.04, .08, .3, .55)])
  angles = torch.tensor([4., 8., 60., 100.]) * torch.pi / 180
  achieved[:, 1, 3] = torch.cos(angles / 2)
  achieved[:, 1, 5] = torch.sin(angles / 2)
  desired = buffer.targets[1, 0].expand(4, -1, -1)
  position, orientation, tier = buffer._pose_terms(achieved, desired)
  q = torch.zeros(4, 1)
  actual = compute_fk_reward(achieved, desired, q, q, q,
    torch.ones(4, dtype=torch.bool), q, torch.ones(1), -torch.ones(1), torch.ones(1),
    torch.ones(4, dtype=torch.bool), True, buffer.env.dt, buffer.cfg)
  assert tier.tolist() == [1, 2, 3, 0]
  torch.testing.assert_close(tier, actual["complete_tier"])
  torch.testing.assert_close(position, actual["position_reward"])
  torch.testing.assert_close(orientation, actual["orientation_reward"])
  # A .3 m earlier miss of the strict tiers now certifies a Tier 3 path,
  # including when the last frame alone would pass Tier 1.
  source = add_episode(buffer, 0, offsets=[.3, 0., 0., 0.])
  add_episode(buffer, 1)
  batch, valid = buffer._relabel_batch(torch.tensor([source[1], source[-1]]),
                                      torch.tensor([1, 1]), torch.tensor([0, 0]))
  assert valid.all()
  torch.testing.assert_close(batch["next_obs"][:, -1], torch.ones(2))
  expected_dense = .7 + buffer.dense_scale * 2
  assert batch["reward"][0].item() == pytest.approx(expected_dense)
  assert batch["reward"][1].item() == pytest.approx(expected_dense + 1.)
