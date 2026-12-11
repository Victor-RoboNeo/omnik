"""Capacity-preserving, sample-time dynamic hindsight replay.

This adapts DHER to bimanual pose trajectories and whole-path rewards. An
observed *whole-path failure* is eligible, even if some individual frames passed.
That is deliberately broader than the paper's two never-successful episodes.
The source is a completed, fully retained rollout; the donor is a different
dataset trajectory with an observed failed rollout. Bounded random candidates
approximate intersection search; they do not enumerate all intersections.

An intersection aligns source achieved[p] with donor desired[q]. Rewinding by
the same k keeps an entire, continuous donor trajectory, with offset q-p. We
require the donor to cover the source's full horizon and recompute every prefix
certificate. A single intersection can therefore never invent a path bonus.
Only metadata is additional storage: there is one obs/action replay of exactly
``capacity`` transitions and no inserted hindsight transitions.
"""

from __future__ import annotations

import math

import torch

from omnik.omni_ik.env.fk_rewards import (
  complete_bonus_for_tier,
  eef_pose_errors,
  plateau_reward,
  target_rotation,
)
from omnik.omni_ik.fk_policy.replay import ReplayBuffer


class DHERReplayBuffer(ReplayBuffer):
  """One GPU-local replay, with fixed vector-lane insertion order.

  ``info`` must describe the transition *before* autoreset and contain
  episode_id, frame_index, achieved_next_eef [N,E,7], frame_certificate,
  whole_path_success, complete_path_bonus and reward_position/reward_orientation
  (the last two are signed, dt-scaled transition contributions).
  Observations follow FK env's layout, ending in remaining, prefix, verified,
  and worst-prefix-tier/3. Reset's empty prefix has tier 1.
  """

  history_chunk_size = 256

  def __init__(self, capacity, obs_dim, action_dim, device="cuda", *, env,
               candidate_count=32, hindsight_probability=.8):
    super().__init__(capacity, obs_dim, action_dim, device)
    if isinstance(candidate_count, bool) or int(candidate_count) != candidate_count or candidate_count < 1:
      raise ValueError("candidate_count must be a positive integer")
    if not math.isfinite(hindsight_probability) or not 0 <= hindsight_probability <= 1:
      raise ValueError("hindsight_probability must be between zero and one")
    self.env = env
    self.num_envs = int(env.num_envs)
    self.num_eefs = int(env.num_eefs)
    self.future_steps = int(env.future_steps)
    self.candidate_count = int(candidate_count)
    self.hindsight_probability = float(hindsight_probability)
    self.targets = env.targets.to(self.device)
    self.lengths = env.lengths.to(self.device)
    self.num_trajectories, self.max_frames = self.targets.shape[:2]
    if capacity < self.num_envs:
      raise ValueError("DHER capacity must hold at least one complete vector step")
    expected = 2 * action_dim + 9 * self.num_eefs + 11 * self.future_steps * self.num_eefs + 4
    if obs_dim != expected:
      raise ValueError("DHER requires FK observations with four certificate/status columns")
    self.cfg = env.reward_config
    self.dense_scale = env.dt if self.cfg.scale_dense_by_dt else 1.0
    self.position_scale_m = float(env.position_scale_m)
    self.total_inserted = 0
    self.lane_instances = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
    self.metadata = {
      key: torch.full((capacity,), -1, dtype=torch.long, device=self.device)
      for key in ("stamp", "frame", "dataset_id", "episode_instance", "start_stamp")
    }
    self.metadata.update(
      achieved_next_eef=torch.empty(capacity, self.num_eefs, 7, device=self.device),
      independent_reward=torch.empty(capacity, device=self.device),
      frame_certificate=torch.zeros(capacity, dtype=torch.bool, device=self.device),
      whole_path_success=torch.zeros(capacity, dtype=torch.bool, device=self.device),
    )
    self.failed_observations = torch.zeros(self.num_trajectories, dtype=torch.long, device=self.device)
    # Index 100 is a write sink for lanes which did not finish this step.
    self.recent_success = torch.zeros(101, device=self.device)
    self.completed_count = torch.zeros((), dtype=torch.long, device=self.device)
    self._requested_fraction = torch.zeros((), device=self.device)
    self._actual_fraction = torch.zeros((), device=self.device)
    self._match_rate = torch.zeros((), device=self.device)
    self._relabeled_count = torch.zeros((), dtype=torch.long, device=self.device)
    self._frames = torch.arange(self.max_frames, device=self.device)
    self._preview_offsets = torch.arange(self.future_steps, device=self.device)

  @property
  def auxiliary_bytes(self):
    """Owned auxiliary tensor bytes; shared env targets/lengths are excluded."""
    tensors = list(self.metadata.values()) + [
      self.lane_instances, self.failed_observations, self.recent_success,
      self.completed_count, self._requested_fraction, self._actual_fraction,
      self._match_rate, self._relabeled_count, self._frames, self._preview_offsets,
    ]
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

  @torch.no_grad()
  def add(self, obs, action, reward, next_obs, terminated, truncated, info=None):
    if info is None:
      raise ValueError("DHER add requires reset-safe transition info")
    if obs.shape[0] != self.num_envs:
      raise ValueError("DHER requires one fixed, lane-ordered num_envs batch per add")
    required = ("episode_id", "frame_index", "achieved_next_eef", "frame_certificate",
                "whole_path_success", "complete_path_bonus", "reward_position", "reward_orientation")
    missing = [key for key in required if key not in info]
    if missing:
      raise ValueError(f"DHER transition info is missing {missing}")
    values = {key: torch.as_tensor(info[key], device=self.device).detach() for key in required}
    for key in required:
      expected = (self.num_envs, self.num_eefs, 7) if key == "achieved_next_eef" else (self.num_envs,)
      if tuple(values[key].shape) != expected:
        raise ValueError(f"DHER {key} must have shape {expected}")
    frame = values["frame_index"].long()
    dataset = values["episode_id"].long()
    count = self.num_envs
    stamps = torch.arange(count, device=self.device) + self.total_inserted
    indices = stamps.remainder(self.capacity)
    # Absolute writes identify overwritten generations, including when capacity
    # is not a multiple of num_envs. Start stamps also identify a lane's reset.
    self.lane_instances.add_((frame == 0).long())
    instance = self.lane_instances * self.num_envs + torch.arange(count, device=self.device)
    fields = dict(stamp=stamps, frame=frame, dataset_id=dataset,
                  episode_instance=instance, start_stamp=stamps - frame * count,
                  achieved_next_eef=values["achieved_next_eef"],
                  independent_reward=(reward - values["complete_path_bonus"]
                                      - values["reward_position"] - values["reward_orientation"]),
                  frame_certificate=values["frame_certificate"].bool(),
                  whole_path_success=values["whole_path_success"].bool())
    # Base shape validation happens before metadata mutation.
    super().add(obs, action, reward, next_obs, terminated, truncated)
    for key, value in fields.items():
      self.metadata[key].index_copy_(0, indices, value.to(self.metadata[key]))
    self.total_inserted += count
    done = terminated.to(self.device).bool()
    successful = values["whole_path_success"].bool()
    self.failed_observations.scatter_add_(0, dataset, (done & ~successful).long())
    ordinal = self.completed_count + done.long().cumsum(0)
    finished_count = done.long().sum()
    keep = done & (ordinal > self.completed_count + finished_count - 100)
    recent_indices = torch.where(keep, (ordinal - 1).remainder(100), 100)
    self.recent_success.scatter_(0, recent_indices, torch.where(keep, successful.float(), 0.0))
    self.completed_count.add_(finished_count)

  def _eligible_sources(self, indices):
    meta = self.metadata
    start = meta["start_stamp"][indices]
    dataset = meta["dataset_id"][indices].clamp_min(0)
    length = self.lengths[dataset]
    end = start + (length - 1) * self.num_envs
    first, last = start.remainder(self.capacity), end.remainder(self.capacity)
    instance = meta["episode_instance"][indices]
    return (
      (start >= 0) & (meta["stamp"][first] == start) & (meta["frame"][first] == 0)
      & (meta["stamp"][last] == end) & (meta["frame"][last] == length - 1)
      & (meta["episode_instance"][first] == instance)
      & (meta["episode_instance"][last] == instance)
      & (meta["dataset_id"][first] == dataset) & (meta["dataset_id"][last] == dataset)
      & self.storage["terminated"][last] & ~self.storage["truncated"][last]
      & ~meta["whole_path_success"][last]
    )

  def _pose_terms(self, achieved, target):
    """Target-dependent rates and strictest satisfied geometric tier."""
    position, orientation, pmask, rmask = eef_pose_errors(achieved, target)
    pos = torch.where(pmask, position, 0.0).amax(-1)
    rot = torch.where(rmask, orientation, 0.0).amax(-1)
    position_reward, orientation_reward = torch.zeros_like(pos), torch.zeros_like(rot)
    tier = torch.zeros_like(pos, dtype=torch.long)
    constrained = (pmask | rmask).any(-1)
    for level in (3, 2, 1):
      position_reward += getattr(self.cfg, f"position_reward_tier{level}_weight") * plateau_reward(
        pos, getattr(self.cfg, f"position_full_reward_tier{level}_m"),
        getattr(self.cfg, f"position_decay_tier{level}_m"),
        shape=self.cfg.pose_reward_shape)
      orientation_reward += getattr(self.cfg, f"orientation_reward_tier{level}_weight") * plateau_reward(
        rot, math.radians(getattr(self.cfg, f"orientation_full_reward_tier{level}_deg")),
        math.radians(getattr(self.cfg, f"orientation_decay_tier{level}_deg")),
        shape=self.cfg.pose_reward_shape)
      passed = constrained & ((~pmask) | (position <= getattr(self.cfg, f"position_success_tier{level}_m"))).all(-1)
      passed &= ((~rmask) | (orientation <= math.radians(getattr(self.cfg, f"orientation_success_tier{level}_deg")))).all(-1)
      tier = torch.where(passed, level, tier)
    return position_reward * pmask.any(-1), orientation_reward * rmask.any(-1), tier

  def _candidate_matches(self, anchors):
    """Bounded GPU matching, returning donor, offset and validity per anchor."""
    rows, candidates = anchors.numel(), self.candidate_count
    donors = torch.randint(self.num_trajectories, (rows, candidates), device=self.device)
    source_id = self.metadata["dataset_id"][anchors]
    p = self.metadata["frame"][anchors]
    source_length = self.lengths[source_id]
    offset_limit = self.lengths[donors] - source_length[:, None]
    # Half explore all fitting donor times; half favor the source anchor time.
    offset = (torch.rand(rows, candidates, device=self.device) * (offset_limit.clamp_min(0) + 1)).long()
    nearby = candidates // 2
    offset[:, :nearby] = (torch.rand(rows, nearby, device=self.device)
                         * (offset_limit[:, :nearby].clamp(0, 16) + 1)).long()
    q = (p[:, None] + offset).clamp_max(self.max_frames - 1)
    target = self.targets[donors, q]
    achieved = self.metadata["achieved_next_eef"][anchors][:, None]
    position, orientation, pmask, rmask = eef_pose_errors(achieved, target)
    matched = (offset_limit >= 0) & (donors != source_id[:, None]) & (self.failed_observations[donors] > 0)
    # Bimanual full-pose intersections: both constrained hands must match.
    matched &= (pmask & rmask).all(-1)
    matched &= (position <= self.cfg.position_success_tier3_m).all(-1)
    matched &= (orientation <= math.radians(self.cfg.orientation_success_tier3_deg)).all(-1)
    score = torch.rand(rows, candidates, device=self.device).masked_fill(~matched, -1)
    chosen = score.argmax(-1)
    row = torch.arange(rows, device=self.device)
    return donors[row, chosen], offset[row, chosen], matched.any(-1)

  def _rewrite_observation(self, observation, donors, offsets, frames, lengths, prefix_tier):
    rows = observation.shape[0]
    current_start = 2 * self.action_dim
    current = observation[:, current_start:current_start + 9 * self.num_eefs].reshape(rows, self.num_eefs, 9)
    columns = current[..., 3:9].reshape(rows, self.num_eefs, 3, 2)
    rotation = torch.cat((columns, torch.linalg.cross(columns[..., 0], columns[..., 1]).unsqueeze(-1)), -1)
    source_time = frames[:, None] + self._preview_offsets
    valid = source_time < lengths[:, None]
    donor_time = torch.minimum(offsets[:, None] + source_time, self.lengths[donors, None] - 1)
    target = self.targets[donors[:, None], donor_time]
    pmask = target[..., 9:10] * valid[:, :, None, None]
    rmask = target[..., 10:11] * valid[:, :, None, None]
    relative_position = target[..., :3] / self.position_scale_m - current[:, None, :, :3]
    relative_rotation = rotation[:, None].transpose(-1, -2) @ target_rotation(target)
    future = torch.cat((relative_position * pmask,
                        relative_rotation[..., :2].reshape(rows, self.future_steps, self.num_eefs, 6) * rmask,
                        pmask, rmask), -1).flatten(1)
    observation[:, current_start + 9 * self.num_eefs:-4] = future
    observation[:, -3] = (prefix_tier > 0).to(observation)
    observation[:, -1] = prefix_tier.to(observation) / 3.0
    return observation

  def _relabel_batch(self, source_indices, donors, offsets):
    """Recompute full history for at most history_chunk_size selected rows."""
    if source_indices.numel() > self.history_chunk_size:
      raise ValueError("DHER history recomputation exceeds the bounded row chunk")
    meta = self.metadata
    batch = {key: value.index_select(0, source_indices) for key, value in self.storage.items()}
    rows = source_indices.numel()
    frame = meta["frame"][source_indices]
    start = meta["start_stamp"][source_indices]
    dataset = meta["dataset_id"][source_indices]
    length = self.lengths[dataset]
    valid_frames = self._frames[None] < length[:, None]
    expected_stamp = start[:, None] + self._frames[None] * self.num_envs
    history_indices = expected_stamp.remainder(self.capacity)
    valid = ((meta["stamp"][history_indices] == expected_stamp)
             & (meta["frame"][history_indices] == self._frames[None])
             & (meta["episode_instance"][history_indices] == meta["episode_instance"][source_indices, None])
             & (meta["dataset_id"][history_indices] == dataset[:, None]))
    valid = (~valid_frames | valid).all(-1)
    valid &= self._eligible_sources(source_indices)
    valid &= (donors != dataset) & (offsets >= 0) & (offsets + length <= self.lengths[donors])
    valid &= self.failed_observations[donors] > 0
    donor_time = torch.minimum(offsets[:, None] + self._frames[None], self.lengths[donors, None] - 1)
    desired = self.targets[donors[:, None], donor_time]
    achieved = meta["achieved_next_eef"][history_indices]
    pos_reward, rot_reward, geometric_tier = self._pose_terms(achieved, desired)
    frame_tier = torch.where(meta["frame_certificate"][history_indices], geometric_tier, 0)
    # Code 4 makes any miss absorbing while 1<2<3 ranks the worst passing tier.
    code = torch.where(frame_tier > 0, frame_tier, 4)
    code = torch.where(valid_frames, code, 1).cummax(-1).values
    row = torch.arange(rows, device=self.device)
    after = code[row, frame]
    before = torch.where(frame == 0, 1, code[row, (frame - 1).clamp_min(0)])
    after = torch.where(after == 4, 0, after)
    before = torch.where(before == 4, 0, before)
    bonus = complete_bonus_for_tier(after, self.cfg) * batch["terminated"]
    batch["reward"] = (meta["independent_reward"][source_indices]
                       + self.dense_scale * (pos_reward[row, frame] + rot_reward[row, frame]) + bonus)
    self._rewrite_observation(batch["obs"], donors, offsets, frame, length, before)
    self._rewrite_observation(batch["next_obs"], donors, offsets, frame + 1, length, after)
    return batch, valid

  @torch.no_grad()
  def sample(self, batch_size):
    if self.size == 0 or batch_size < 1:
      raise ValueError("Cannot sample empty replay or a nonpositive batch")
    anchors = torch.randint(self.size, (batch_size,), device=self.device)
    output = {key: value.index_select(0, anchors) for key, value in self.storage.items()}
    success_rate = self.recent_success[:100].sum() / self.completed_count.clamp(1, 100)
    probability = self.hindsight_probability * (1 - success_rate)
    requested = torch.rand(batch_size, device=self.device) < probability
    eligible = self._eligible_sources(anchors) & requested
    donors, offsets, matched = self._candidate_matches(anchors)
    accepted = eligible & matched
    # Rewind source and donor by the same amount, preserving donor offset.
    frame = self.metadata["frame"][anchors]
    rewind = (torch.rand(batch_size, device=self.device) * (frame + 1)).long()
    source_stamp = self.metadata["stamp"][anchors] - rewind * self.num_envs
    source_indices = source_stamp.remainder(self.capacity)
    selected_rows = accepted.nonzero(as_tuple=False).flatten()
    used = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
    for start in range(0, selected_rows.numel(), self.history_chunk_size):
      rows = selected_rows[start:start + self.history_chunk_size]
      replacements, valid = self._relabel_batch(source_indices[rows], donors[rows], offsets[rows])
      for key in output:
        mask = valid.reshape(-1, *([1] * (output[key].ndim - 1)))
        output[key][rows] = torch.where(mask, replacements[key], output[key][rows])
      used[rows] = valid
    self._requested_fraction.copy_(requested.float().mean())
    self._actual_fraction.copy_(used.float().mean())
    self._match_rate.copy_(accepted.float().sum() / eligible.float().sum().clamp_min(1))
    self._relabeled_count.add_(used.long().sum())
    return output

  def stats(self):
    """GPU scalar tensors: the runner controls when to synchronize logging."""
    return dict(
      dher_requested_fraction=self._requested_fraction,
      dher_actual_fraction=self._actual_fraction,
      dher_match_rate=self._match_rate,
      dher_relabeled_samples=self._relabeled_count,
      dher_recent_success_rate=(self.recent_success[:100].sum() / self.completed_count.clamp(1, 100)),
    )

  def state_dict(self):
    state = super().state_dict()
    state["dher"] = dict(
      version=1, num_envs=self.num_envs, candidate_count=self.candidate_count,
      hindsight_probability=self.hindsight_probability, total_inserted=self.total_inserted,
      lane_instances=self.lane_instances.clone(), failed_observations=self.failed_observations.clone(),
      recent_success=self.recent_success.clone(), completed_count=self.completed_count.clone(),
      relabeled_count=self._relabeled_count.clone(),
      metadata={key: value[:self.size].clone() for key, value in self.metadata.items()},
    )
    return state

  @torch.no_grad()
  def load_state_dict(self, state):
    extra = state.get("dher")
    if extra is None or extra.get("version") != 1:
      raise ValueError("DHER replay requires its episode/generation metadata checkpoint")
    if (extra["num_envs"] != self.num_envs or extra["candidate_count"] != self.candidate_count
        or extra["hindsight_probability"] != self.hindsight_probability):
      raise ValueError("DHER checkpoint insertion or sampling configuration differs")
    super().load_state_dict(state)
    self.total_inserted = int(extra["total_inserted"])
    for key in ("lane_instances", "failed_observations", "recent_success", "completed_count"):
      getattr(self, key).copy_(extra[key].to(getattr(self, key)))
    self._relabeled_count.copy_(extra["relabeled_count"].to(self._relabeled_count))
    for key, value in extra["metadata"].items():
      self.metadata[key][:self.size].copy_(value.to(self.metadata[key]))


# Short import spelling for integrations which use the algorithm name.
DHERBuffer = DHERReplayBuffer
