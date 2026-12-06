"""One-control-step collection backed by SuperMimic's per-environment replay."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat
from tensordict import TensorDict

from omnik.replay_buffer import FieldSpec, ReplayBuffer
from omnik.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from omnik.utils.tracking_reward import tracking_reward

from omnik.omni_ik.data.trajectory import trajectory_goal

BODY_FIELDS = ("root", "pos", "quat", "linvel", "angvel")


class IKPolicyCollector:
  """Advance persistent motion/EEF training slots one frame at a time.

  Collection traverses each complete source/candidate trajectory. Actor starts
  require a valid unpadded future goal window, while world-model replay includes
  every collected frame, including the ends of trajectories.
  """

  def __init__(self, policy, executor, kinematics, tensors, histories, windows,
               reference_bodies, *, timeline, following, body_state, num_envs,
               buffer_size, dt, action_noise=.1, termination_softness=.05):
    self.policy, self.executor, self.kinematics = policy, executor, kinematics
    self.tensors, self.histories, self.windows = tensors, histories, windows
    self.timeline, self.following = timeline, following
    self.reference_bodies = reference_bodies
    self._body_state = body_state
    self.num_envs, self.dt = int(num_envs), float(dt)
    self.termination_softness = termination_softness
    self.action_noise = float(action_noise)
    self.device = tensors["state"].device
    nv = tensors["state"].shape[-1] // 2
    self.replay = ReplayBuffer({
      "state": FieldSpec(2 * nv), "action": FieldSpec(nv),
      "prev_action": FieldSpec(nv), "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool), "truncated": FieldSpec(dtype=torch.bool),
      "actor_eligible": FieldSpec(dtype=torch.bool),
    }, int(buffer_size), self.num_envs, device=self.device)
    row_to_window = torch.full((len(tensors["state"]),), -1, dtype=torch.long, device=self.device)
    row_to_window[windows[:, 0]] = torch.arange(len(windows), device=self.device)
    self.actor_window_by_frame = row_to_window[timeline]
    bins = int(len(timeline) // (.2 / self.dt)) + 1
    self.sampler = ReturnSampler(ReturnSamplerCfg(), bins, len(timeline), self.num_envs,
                                 max_step_reward=5.0 * self.dt, device=self.device)
    self.reset_distribution = torch.full((bins,), 1 / bins, device=self.device)
    self.motion_time = self._reset_frames()
    rows = self.timeline[self.motion_time]
    self.state = tensors["state"][rows].clone()
    self.history = histories[rows].clone()
    self.prev_action = self._state_action(self.state)

  def _state_action(self, state):
    nv = state.shape[-1] // 2
    scale, offset = self.executor.action_scale, self.executor.action_offset
    return torch.where(scale != 0, (state[..., :nv] - offset) / torch.where(
      scale != 0, scale, torch.ones_like(scale)), torch.zeros_like(state[..., :nv]))

  def set_reset_distribution(self, weights):
    self.reset_distribution = weights

  def _reset_frames(self):
    # Match mjlab MotionCommand's bin -> uniformly sampled frame conversion.
    bins = torch.multinomial(self.reset_distribution, self.num_envs, replacement=True)
    lo = bins * len(self.timeline) // self.sampler.bin_count
    span = (((bins + 1) * len(self.timeline) // self.sampler.bin_count) - lo).clamp(min=1)
    return (lo + (torch.rand(self.num_envs, device=self.device) * span).long()).clamp(max=len(self.timeline) - 1)

  @torch.no_grad()
  def step(self):
    frames = self.motion_time.clone()
    rows = self.timeline[frames]
    state, history, previous = self.state, self.history, self.prev_action
    observation = TensorDict({
      "history": history, "goal_motion": self.tensors["next_state"][rows],
      "goal_trajectory": trajectory_goal(self.tensors["trajectory"][rows],
        self.tensors["trajectory_mask"][rows], state),
    }, batch_size=[self.num_envs], device=self.device)
    # As in the original runner, collection and BPTT use the same task slots.
    # The privileged motion goal trains only its own encoder. The trajectory
    # encoder sees EEF targets and measured state, never reference joint goals.
    action = self.policy(observation).float()
    action = action + torch.randn_like(action) * self.action_noise
    reached = self.executor(state, action)
    actual = self._body_state(reached)
    target = tuple(self.reference_bodies["next_state"][key][rows] for key in BODY_FIELDS)
    root, pos, quat, linvel, angvel = actual
    target_root, target_pos, target_quat, target_linvel, target_angvel = target
    reward = tracking_reward(root, pos, matrix_from_quat(quat), linvel, angvel, reached,
      action, previous, target_pos, target_quat, target_linvel, target_angvel,
      self.kinematics.soft_joint_pos_limits, self.dt)
    height_error = (target_root[..., 2] - root[..., 2]).abs()
    target_gravity_z = 2 * target_root[..., 4:6].square().sum(-1) - 1
    gravity_z = 2 * root[..., 4:6].square().sum(-1) - 1
    normalized_error = torch.maximum(height_error / .25, (target_gravity_z - gravity_z).abs() / .8)
    terminated = normalized_error > 1
    following = self.following[frames]
    clip_end = following < 0
    done = terminated | clip_end
    self.replay.insert(TensorDict({
      "state": state, "action": action, "prev_action": previous,
      "motion_time": frames, "terminated": terminated & ~clip_end, "truncated": clip_end,
      "actor_eligible": self.actor_window_by_frame[frames] >= 0,
    }, batch_size=[self.num_envs], device=self.device))
    weights = self.sampler.record(frames, reward, terminated & ~clip_end, clip_end,
                                  torch.zeros_like(done))
    if weights is not None:
      self.set_reset_distribution(weights)
    reset_frames = self._reset_frames()
    next_frames = torch.where(done, reset_frames, following)
    reset_rows = self.timeline[next_frames]
    next_state = torch.where(done[:, None], self.tensors["state"][reset_rows], reached)
    next_history = torch.cat([history[:, 1:], reached[:, None]], dim=1)
    self.state = next_state
    self.history = torch.where(done[:, None, None], self.histories[reset_rows], next_history)
    self.prev_action = torch.where(done[:, None], self._state_action(next_state), action)
    self.motion_time = next_frames
    return {
      "state": state, "action": action, "history": history,
      "reference_state": self.tensors["next_state"][rows],
      "trajectory": self.tensors["trajectory"][rows],
      "trajectory_mask": self.tensors["trajectory_mask"][rows],
      "reward": reward, "actor_inputs": observation,
    }

  def wm_batch(self, batch_size, horizon):
    batch = self.replay.sample(horizon, batch_size).select("state", "action")
    batch["sim_ctx"] = batch["state"].new_empty((batch_size, horizon, 0))
    return batch

  def actor_frames(self, batch_size, history_length):
    history, _ = self.replay.sample_causal(history_length, batch_size, eligible_field="actor_eligible")
    return history[:, -1], history["state"]

  def sampler_state_dict(self):
    return {**{key: getattr(self.sampler, key).detach().cpu().clone()
               for key in ("value", "count", "effort")},
            "reset_distribution": self.reset_distribution.detach().cpu().clone()}

  def load_sampler_state_dict(self, state):
    for key in ("value", "count", "effort"):
      getattr(self.sampler, key).copy_(state[key].to(self.device))
    self.set_reset_distribution(state["reset_distribution"].to(self.device))
