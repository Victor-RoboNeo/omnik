"""Trajectory adapter for the original SuperMimic imagined-rollout learner."""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat
from tensordict import TensorDict

from omnik.utils.tracking_reward import tracking_reward

from omnik.omni_ik.runner.online_replay import eef_poses_from_bodies
from omnik.omni_ik.data.trajectory import trajectory_goal


class IKTrajectoryWorldModelEnv:
  """Read timed goals while the learned world model advances imagined states.

  Only reset reads recorded states. The forward rollout and its BPTT Jacobians
  both come from Dynamics, as in SuperMimic's WorldModelEnv. An optional joint
  goal executor measures model error without supplying the imagined state.
  """

  def __init__(
    self,
    dynamics,
    representation,
    kinematics,
    history_length=2,
    termination_softness=0.05,
    executor=None,
    joint_goal_dropout=False,
    task_rewards=False,
  ):
    self.dynamics = dynamics
    self.executor = executor
    self.representation = representation
    self.kinematics = kinematics
    self.joint_goal_dropout = bool(joint_goal_dropout)
    self.task_rewards = bool(task_rewards)
    if self.task_rewards:
      from omnik.omni_ik.env.task_rewards import compute_task_reward, maximum_step_reward

      if executor is None:
        raise ValueError("Task rewards require a joint-goal decoder")
      self._task_reward = compute_task_reward
      self._eef_body_indices = tuple(
        kinematics.body_order.index(body) for body in kinematics.eef_body_ids
      )
    # The robot topology is fixed for a run. Compile its body/joint traversal
    # once instead of interpreting it and launching every small tensor operation
    # again at each of the actor's imagined steps. CUDA uses a complete graph;
    # CPU callers retain the ordinary module implementation.
    self._body_state = kinematics.body_state
    if kinematics.soft_joint_pos_limits.is_cuda:
      self._body_state = torch.compile(self._body_state, fullgraph=True)
      # Match the original runner's individual WM-env compilation, retaining
      # an eager optimizer so distributed gradient synchronization stays out
      # of CUDA graph capture.
      self.step = torch.compile(self.step, fullgraph=True)
      self.reset = torch.compile(self.reset, fullgraph=True)
    self.history_length = history_length
    self.termination_softness = termination_softness
    self.max_step_reward = (maximum_step_reward(representation.dt) if self.task_rewards
                            else 5.0 * representation.dt)

  def reset(self, start):
    self.rep_state = start["state"].detach()
    self.history = start["history"].detach()
    self.reference_state = start["reference_state"].detach()
    self.trajectory = start["trajectory"].detach()
    self.trajectory_mask = start["trajectory_mask"].detach()
    self.last_action = start["prev_action"].detach()
    if self.task_rewards:
      self.transition_valid = start["transition_valid"].detach().bool()
      self.clip_end = start["clip_end"].detach().bool()
      self.prefix_all_pass = start["prefix_all_pass"].detach().bool()
      self.prefix_complete = start["prefix_complete"].detach().bool()
      self.prefix_first_failure = start["prefix_first_failure"].detach().long()
      self.prev_goal_positions = start["prev_goal_positions"].detach()
      self.goal_history_count = start["goal_history_count"].detach().long()
      self.episode_remaining_steps = start["episode_remaining_steps"].detach().long()
      self.episode_total_steps = start["episode_total_steps"].detach().long()
      self.episode_finished = torch.zeros_like(self.prefix_complete)
      self.task_valid_steps = self.rep_state.new_zeros(())
      self.task_constrained_steps = self.rep_state.new_zeros(())
      self.task_successful_steps = self.rep_state.new_zeros(())
      self.task_path_ends = self.rep_state.new_zeros(())
      self.task_eligible_path_ends = self.rep_state.new_zeros(())
      self.task_completed_paths = self.rep_state.new_zeros(())
      self.task_prefix_eligible_starts = (self.prefix_complete & self.prefix_all_pass).float().mean()
      self.task_reward_sums = {
        key: self.rep_state.new_zeros(())
        for key in ("base_tracking_reward", "tcp_reward", "jerk_reward", "frame_bonus",
                    "path_bonus", "dense_reward", "jerk_valid", "prefix_all_pass")
      }
    if self.joint_goal_dropout:
      # One availability decision for the complete imagined trajectory.
      self.joint_goal_mask = start["joint_goal_mask"].detach()
    self.aux_state = self.representation.extract_aux_state(self.rep_state)
    # A device index keeps the same compiled graph at every imagined frame.
    # A Python counter would specialize/recompile step for frames 0..31.
    self.frame = torch.zeros(1, dtype=torch.long, device=self.rep_state.device)
    self.wm_position_mse = self.rep_state.new_zeros(())
    self.wm_velocity_mse = self.rep_state.new_zeros(())
    self.horizon = self.trajectory.shape[1]
    # Motion-library body poses/twists are cached once when data is loaded,
    # matching the reference lookup in SuperMimic's WorldModelEnv. Imagined
    # states alone need differentiable FK at every rollout step.
    self.reference_bodies = tuple(
      start["reference_bodies"][key].detach()
      for key in ("root", "pos", "quat", "linvel", "angvel")
    )
    return self.get_observations()

  def get_observations(self):
    # Training starts contain one extra target beyond the action rollout, so
    # the terminal critic sees the following goal rather than the executed one.
    frame = self.frame
    goal_motion = self.reference_state.index_select(1, frame + 1).squeeze(1)
    critic_state = torch.cat([self.rep_state, goal_motion], dim=-1)
    if self.task_rewards:
      remaining_fraction = (self.episode_remaining_steps.float()
                            / self.episode_total_steps.clamp(min=1))
      critic_state = torch.cat([
        critic_state, self.prev_goal_positions.flatten(start_dim=1),
        self.prefix_all_pass[:, None].to(self.rep_state.dtype),
        self.prefix_complete[:, None].to(self.rep_state.dtype),
        remaining_fraction[:, None].to(self.rep_state.dtype),
        self.goal_history_count[:, None].to(self.rep_state.dtype) / 3.0,
      ], dim=-1)
    observations = TensorDict(
      {
        "history": self.history,
        # As in SuperMimic, the critic gets privileged state and motion goal.
        # There is no simulator context in this kinematic world model.
        "critic": critic_state,
        "goal_motion": goal_motion,
        "goal_trajectory": trajectory_goal(
          self.trajectory.index_select(1, frame).squeeze(1),
          self.trajectory_mask.index_select(1, frame).squeeze(1),
          self.rep_state,
        ),
      },
      batch_size=[self.rep_state.shape[0]],
      device=self.rep_state.device,
    )
    if self.joint_goal_dropout:
      observations["joint_goal_mask"] = self.joint_goal_mask
    return observations

  def step(self, actions):
    # Dynamics.proc turns these normalized policy outputs into position goals.
    # Its network predicts velocity increments and integrates the next state.
    frame = self.frame
    previous_state = self.rep_state
    predicted_aux, predicted_state = self.dynamics(
      previous_state,
      actions,
      self.aux_state,
      self.rep_state.new_empty((self.rep_state.shape[0], 0)),
    )
    if self.task_rewards:
      valid = self.transition_valid.index_select(1, frame).squeeze(1)
      active = valid & ~self.episode_finished
      predicted_aux = torch.where(active[:, None], predicted_aux, self.aux_state)
      predicted_state = torch.where(active[:, None], predicted_state, previous_state)
    self.aux_state, self.rep_state = predicted_aux, predicted_state
    if self.executor is not None:
      with torch.no_grad():
        executed_state = self.executor(previous_state, actions)
        nv = executed_state.shape[-1] // 2
        error = predicted_state - executed_state
        if self.task_rewards:
          self.wm_position_mse = self.wm_position_mse + torch.where(
            active, error[..., :nv].square().mean(-1), torch.zeros_like(active, dtype=error.dtype)).sum()
          self.wm_velocity_mse = self.wm_velocity_mse + torch.where(
            active, error[..., nv:].square().mean(-1), torch.zeros_like(active, dtype=error.dtype)).sum()
        else:
          self.wm_position_mse = self.wm_position_mse + error[..., :nv].square().mean()
          self.wm_velocity_mse = self.wm_velocity_mse + error[..., nv:].square().mean()
    body_state = self._body_state(self.rep_state)
    root, pos, quat, linvel, angvel = body_state
    target_root, target_pos, target_quat, target_linvel, target_angvel = (
      values.index_select(1, frame + 1).squeeze(1)
      for values in self.reference_bodies
    )
    reward = tracking_reward(
      root,
      pos,
      matrix_from_quat(quat),
      linvel,
      angvel,
      self.rep_state,
      actions,
      self.last_action,
      target_pos,
      target_quat,
      target_linvel,
      target_angvel,
      self.kinematics.soft_joint_pos_limits,
      self.representation.dt,
    )
    height_error = (target_root[..., 2] - root[..., 2]).abs()
    target_gravity_z = 2 * target_root[..., 4:6].square().sum(-1) - 1
    gravity_z = 2 * root[..., 4:6].square().sum(-1) - 1
    normalized_error = torch.maximum(
      height_error / 0.25, (target_gravity_z - gravity_z).abs() / 0.8
    )
    term_prob = torch.sigmoid((normalized_error - 1) / self.termination_softness)
    next_history = torch.cat([self.history[:, 1:], self.rep_state.unsqueeze(1)], dim=1)
    if self.task_rewards:
      goal_positions = self.executor.decode(actions)
      task = self._task_reward(
        eef_poses_from_bodies(self.kinematics, body_state, self._eef_body_indices),
        self.trajectory.index_select(1, frame).squeeze(1)[:, 0],
        goal_positions, self.prev_goal_positions, self.goal_history_count,
        self.representation.dt,
      )
      path_end = (self.clip_end.index_select(1, frame).squeeze(1)
                  & (self.episode_remaining_steps == 1) & active)
      path_all_pass = self.prefix_all_pass & task["exact_pass"]
      # Safety termination anywhere in the imagined suffix invalidates a
      # complete-path certificate, even if later EEF samples happen to pass.
      self.prefix_complete = self.prefix_complete & ~(active & (normalized_error > 1))
      completed = path_end & self.prefix_complete & path_all_pass
      path_bonus = completed.to(reward.dtype)
      values = {
        "base_tracking_reward": reward / self.representation.dt,
        "tcp_reward": task["tcp_reward"], "jerk_reward": task["jerk_reward"],
        "frame_bonus": task["frame_bonus"], "path_bonus": path_bonus,
        "dense_reward": task["dense_reward"],
        "jerk_valid": task["jerk_valid"].to(reward.dtype),
        "prefix_all_pass": path_all_pass.to(reward.dtype),
      }
      for key, value in values.items():
        self.task_reward_sums[key] = self.task_reward_sums[key] + torch.where(
          active, value, torch.zeros_like(value)).sum()
      self.task_valid_steps = self.task_valid_steps + active.sum()
      constrained = active & task["constrained"]
      self.task_constrained_steps = self.task_constrained_steps + constrained.sum()
      self.task_successful_steps = self.task_successful_steps + (constrained & task["exact_pass"]).sum()
      self.task_path_ends = self.task_path_ends + path_end.sum()
      self.task_eligible_path_ends = self.task_eligible_path_ends + (path_end & self.prefix_complete).sum()
      self.task_completed_paths = self.task_completed_paths + completed.sum()
      reward = torch.where(
        active, reward + task["dense_reward"] + path_bonus, torch.zeros_like(reward))
      self.prefix_first_failure = torch.where(
        active & (self.prefix_first_failure < 0) & ~task["exact_pass"],
        self.episode_total_steps - self.episode_remaining_steps,
        self.prefix_first_failure,
      )
      self.prefix_all_pass = torch.where(active, path_all_pass, self.prefix_all_pass)
      goal_history = torch.cat([self.prev_goal_positions[:, 1:], goal_positions[:, None]], dim=1)
      self.prev_goal_positions = torch.where(
        active[:, None, None], goal_history, self.prev_goal_positions)
      self.goal_history_count = torch.where(
        active, (self.goal_history_count + 1).clamp(max=3), self.goal_history_count)
      self.episode_remaining_steps = (self.episode_remaining_steps - active.long()).clamp(min=0)
      # A true path boundary is terminal even when its certificate was already
      # invalidated by a failed prefix. Invalid padding cannot earn a reward.
      ended = self.clip_end.index_select(1, frame).squeeze(1) & active
      self.episode_finished = self.episode_finished | ended | ~valid
      term_prob = torch.where(active & ~ended, term_prob, torch.ones_like(term_prob))
      self.last_action = torch.where(active[:, None], actions, self.last_action)
      self.history = torch.where(active[:, None, None], next_history, self.history)
    else:
      self.last_action = actions
      self.history = next_history
    # Previous indices remain live in index_select's backward graph.
    self.frame = frame + 1
    return self.get_observations(), reward, term_prob

  def auxiliary_stats(self):
    # Return tensors from inside the captured update. Reading rebound Python
    # attributes after graph replay can otherwise report stale diagnostics.
    steps = self.frame.squeeze(0)
    gap_denominator = self.task_valid_steps.clamp(min=1) if self.task_rewards else steps
    stats = {
      "wm_position_gap_rmse": (self.wm_position_mse / gap_denominator).sqrt().detach(),
      "wm_velocity_gap_rmse": (self.wm_velocity_mse / gap_denominator).sqrt().detach(),
    }
    if self.task_rewards:
      count = self.task_valid_steps.clamp(min=1)
      stats.update({f"task_{key}": (value / count).detach()
                    for key, value in self.task_reward_sums.items()})
      stats.update({
        "task_frame_pass_rate": (self.task_successful_steps / self.task_constrained_steps.clamp(min=1)).detach(),
        "task_valid_frame_fraction": (self.task_valid_steps / (steps * self.rep_state.shape[0])).detach(),
        "task_prefix_eligible_start_rate": self.task_prefix_eligible_starts.detach(),
        "task_path_end_count": self.task_path_ends.detach(),
        "task_completed_path_count": self.task_completed_paths.detach(),
        "task_whole_path_success_rate": (self.task_completed_paths / self.task_path_ends.clamp(min=1)).detach(),
        "task_eligible_whole_path_success_rate": (self.task_completed_paths / self.task_eligible_path_ends.clamp(min=1)).detach(),
        "task_first_failure_step": (torch.where(
          self.prefix_first_failure >= 0, self.prefix_first_failure.float(),
          torch.zeros_like(self.prefix_first_failure).float()).sum()
          / (self.prefix_first_failure >= 0).sum().clamp(min=1)).detach(),
      })
    return stats


class FKTrajectoryEnv:
  """Read timed goals while the learned world model advances imagined states.

  Only reset reads recorded states. The forward rollout and its BPTT Jacobians
  both come from Dynamics, as in SuperMimic's WorldModelEnv. An optional joint
  goal executor measures model error without supplying the imagined state.
  """

  def __init__(
    self,
    dynamics,
    representation,
    kinematics,
    history_length=2,
    termination_softness=0.05,
    executor=None,
    joint_goal_dropout=False,
    task_rewards=False,
  ):
    self.dynamics = dynamics
    self.executor = executor
    self.representation = representation
    self.kinematics = kinematics
    self.joint_goal_dropout = bool(joint_goal_dropout)
    self.task_rewards = bool(task_rewards)
    if self.task_rewards:
      from omnik.omni_ik.env.task_rewards import compute_task_reward, maximum_step_reward

      if executor is None:
        raise ValueError("Task rewards require a joint-goal decoder")
      self._task_reward = compute_task_reward
      self._eef_body_indices = tuple(
        kinematics.body_order.index(body) for body in kinematics.eef_body_ids
      )
    # The robot topology is fixed for a run. Compile its body/joint traversal
    # once instead of interpreting it and launching every small tensor operation
    # again at each of the actor's imagined steps. CUDA uses a complete graph;
    # CPU callers retain the ordinary module implementation.
    self._body_state = kinematics.body_state
    if kinematics.soft_joint_pos_limits.is_cuda:
      self._body_state = torch.compile(self._body_state, fullgraph=True)
      # Match the original runner's individual WM-env compilation, retaining
      # an eager optimizer so distributed gradient synchronization stays out
      # of CUDA graph capture.
      self.step = torch.compile(self.step, fullgraph=True)
      self.reset = torch.compile(self.reset, fullgraph=True)
    self.history_length = history_length
    self.termination_softness = termination_softness
    self.max_step_reward = (maximum_step_reward(representation.dt) if self.task_rewards
                            else 5.0 * representation.dt)

  def reset(self, start):
    self.rep_state = start["state"].detach()
    self.history = start["history"].detach()
    self.reference_state = start["reference_state"].detach()
    self.trajectory = start["trajectory"].detach()
    self.trajectory_mask = start["trajectory_mask"].detach()
    self.last_action = start["prev_action"].detach()
    if self.task_rewards:
      self.transition_valid = start["transition_valid"].detach().bool()
      self.clip_end = start["clip_end"].detach().bool()
      self.prefix_all_pass = start["prefix_all_pass"].detach().bool()
      self.prefix_complete = start["prefix_complete"].detach().bool()
      self.prefix_first_failure = start["prefix_first_failure"].detach().long()
      self.prev_goal_positions = start["prev_goal_positions"].detach()
      self.goal_history_count = start["goal_history_count"].detach().long()
      self.episode_remaining_steps = start["episode_remaining_steps"].detach().long()
      self.episode_total_steps = start["episode_total_steps"].detach().long()
      self.episode_finished = torch.zeros_like(self.prefix_complete)
      self.task_valid_steps = self.rep_state.new_zeros(())
      self.task_constrained_steps = self.rep_state.new_zeros(())
      self.task_successful_steps = self.rep_state.new_zeros(())
      self.task_path_ends = self.rep_state.new_zeros(())
      self.task_eligible_path_ends = self.rep_state.new_zeros(())
      self.task_completed_paths = self.rep_state.new_zeros(())
      self.task_prefix_eligible_starts = (self.prefix_complete & self.prefix_all_pass).float().mean()
      self.task_reward_sums = {
        key: self.rep_state.new_zeros(())
        for key in ("base_tracking_reward", "tcp_reward", "jerk_reward", "frame_bonus",
                    "path_bonus", "dense_reward", "jerk_valid", "prefix_all_pass")
      }
    if self.joint_goal_dropout:
      # One availability decision for the complete imagined trajectory.
      self.joint_goal_mask = start["joint_goal_mask"].detach()
    self.aux_state = self.representation.extract_aux_state(self.rep_state)
    # A device index keeps the same compiled graph at every imagined frame.
    # A Python counter would specialize/recompile step for frames 0..31.
    self.frame = torch.zeros(1, dtype=torch.long, device=self.rep_state.device)
    self.wm_position_mse = self.rep_state.new_zeros(())
    self.wm_velocity_mse = self.rep_state.new_zeros(())
    self.horizon = self.trajectory.shape[1]
    # Motion-library body poses/twists are cached once when data is loaded,
    # matching the reference lookup in SuperMimic's WorldModelEnv. Imagined
    # states alone need differentiable FK at every rollout step.
    self.reference_bodies = tuple(
      start["reference_bodies"][key].detach()
      for key in ("root", "pos", "quat", "linvel", "angvel")
    )
    return self.get_observations()

  def get_observations(self):
    # Training starts contain one extra target beyond the action rollout, so
    # the terminal critic sees the following goal rather than the executed one.
    frame = self.frame
    goal_motion = self.reference_state.index_select(1, frame + 1).squeeze(1)
    critic_state = torch.cat([self.rep_state, goal_motion], dim=-1)
    if self.task_rewards:
      remaining_fraction = (self.episode_remaining_steps.float()
                            / self.episode_total_steps.clamp(min=1))
      critic_state = torch.cat([
        critic_state, self.prev_goal_positions.flatten(start_dim=1),
        self.prefix_all_pass[:, None].to(self.rep_state.dtype),
        self.prefix_complete[:, None].to(self.rep_state.dtype),
        remaining_fraction[:, None].to(self.rep_state.dtype),
        self.goal_history_count[:, None].to(self.rep_state.dtype) / 3.0,
      ], dim=-1)
    observations = TensorDict(
      {
        "history": self.history,
        # As in SuperMimic, the critic gets privileged state and motion goal.
        # There is no simulator context in this kinematic world model.
        "critic": critic_state,
        "goal_motion": goal_motion,
        "goal_trajectory": trajectory_goal(
          self.trajectory.index_select(1, frame).squeeze(1),
          self.trajectory_mask.index_select(1, frame).squeeze(1),
          self.rep_state,
        ),
      },
      batch_size=[self.rep_state.shape[0]],
      device=self.rep_state.device,
    )
    if self.joint_goal_dropout:
      observations["joint_goal_mask"] = self.joint_goal_mask
    return observations

  def step(self, actions):
    # Dynamics.proc turns these normalized policy outputs into position goals.
    # Its network predicts velocity increments and integrates the next state.
    frame = self.frame
    previous_state = self.rep_state
    predicted_aux, predicted_state = self.dynamics(
      previous_state,
      actions,
      self.aux_state,
      self.rep_state.new_empty((self.rep_state.shape[0], 0)),
    )
    if self.task_rewards:
      valid = self.transition_valid.index_select(1, frame).squeeze(1)
      active = valid & ~self.episode_finished
      predicted_aux = torch.where(active[:, None], predicted_aux, self.aux_state)
      predicted_state = torch.where(active[:, None], predicted_state, previous_state)
    self.aux_state, self.rep_state = predicted_aux, predicted_state
    if self.executor is not None:
      with torch.no_grad():
        executed_state = self.executor(previous_state, actions)
        nv = executed_state.shape[-1] // 2
        error = predicted_state - executed_state
        if self.task_rewards:
          self.wm_position_mse = self.wm_position_mse + torch.where(
            active, error[..., :nv].square().mean(-1), torch.zeros_like(active, dtype=error.dtype)).sum()
          self.wm_velocity_mse = self.wm_velocity_mse + torch.where(
            active, error[..., nv:].square().mean(-1), torch.zeros_like(active, dtype=error.dtype)).sum()
        else:
          self.wm_position_mse = self.wm_position_mse + error[..., :nv].square().mean()
          self.wm_velocity_mse = self.wm_velocity_mse + error[..., nv:].square().mean()
    body_state = self._body_state(self.rep_state)
    root, pos, quat, linvel, angvel = body_state
    target_root, target_pos, target_quat, target_linvel, target_angvel = (
      values.index_select(1, frame + 1).squeeze(1)
      for values in self.reference_bodies
    )
    reward = tracking_reward(
      root,
      pos,
      matrix_from_quat(quat),
      linvel,
      angvel,
      self.rep_state,
      actions,
      self.last_action,
      target_pos,
      target_quat,
      target_linvel,
      target_angvel,
      self.kinematics.soft_joint_pos_limits,
      self.representation.dt,
    )
    height_error = (target_root[..., 2] - root[..., 2]).abs()
    target_gravity_z = 2 * target_root[..., 4:6].square().sum(-1) - 1
    gravity_z = 2 * root[..., 4:6].square().sum(-1) - 1
    normalized_error = torch.maximum(
      height_error / 0.25, (target_gravity_z - gravity_z).abs() / 0.8
    )
    term_prob = torch.sigmoid((normalized_error - 1) / self.termination_softness)
    next_history = torch.cat([self.history[:, 1:], self.rep_state.unsqueeze(1)], dim=1)
    if self.task_rewards:
      goal_positions = self.executor.decode(actions)
      task = self._task_reward(
        eef_poses_from_bodies(self.kinematics, body_state, self._eef_body_indices),
        self.trajectory.index_select(1, frame).squeeze(1)[:, 0],
        goal_positions, self.prev_goal_positions, self.goal_history_count,
        self.representation.dt,
      )
      path_end = (self.clip_end.index_select(1, frame).squeeze(1)
                  & (self.episode_remaining_steps == 1) & active)
      path_all_pass = self.prefix_all_pass & task["exact_pass"]
      # Safety termination anywhere in the imagined suffix invalidates a
      # complete-path certificate, even if later EEF samples happen to pass.
      self.prefix_complete = self.prefix_complete & ~(active & (normalized_error > 1))
      completed = path_end & self.prefix_complete & path_all_pass
      path_bonus = completed.to(reward.dtype)
      values = {
        "base_tracking_reward": reward / self.representation.dt,
        "tcp_reward": task["tcp_reward"], "jerk_reward": task["jerk_reward"],
        "frame_bonus": task["frame_bonus"], "path_bonus": path_bonus,
        "dense_reward": task["dense_reward"],
        "jerk_valid": task["jerk_valid"].to(reward.dtype),
        "prefix_all_pass": path_all_pass.to(reward.dtype),
      }
      for key, value in values.items():
        self.task_reward_sums[key] = self.task_reward_sums[key] + torch.where(
          active, value, torch.zeros_like(value)).sum()
      self.task_valid_steps = self.task_valid_steps + active.sum()
      constrained = active & task["constrained"]
      self.task_constrained_steps = self.task_constrained_steps + constrained.sum()
      self.task_successful_steps = self.task_successful_steps + (constrained & task["exact_pass"]).sum()
      self.task_path_ends = self.task_path_ends + path_end.sum()
      self.task_eligible_path_ends = self.task_eligible_path_ends + (path_end & self.prefix_complete).sum()
      self.task_completed_paths = self.task_completed_paths + completed.sum()
      reward = torch.where(
        active, reward + task["dense_reward"] + path_bonus, torch.zeros_like(reward))
      self.prefix_first_failure = torch.where(
        active & (self.prefix_first_failure < 0) & ~task["exact_pass"],
        self.episode_total_steps - self.episode_remaining_steps,
        self.prefix_first_failure,
      )
      self.prefix_all_pass = torch.where(active, path_all_pass, self.prefix_all_pass)
      goal_history = torch.cat([self.prev_goal_positions[:, 1:], goal_positions[:, None]], dim=1)
      self.prev_goal_positions = torch.where(
        active[:, None, None], goal_history, self.prev_goal_positions)
      self.goal_history_count = torch.where(
        active, (self.goal_history_count + 1).clamp(max=3), self.goal_history_count)
      self.episode_remaining_steps = (self.episode_remaining_steps - active.long()).clamp(min=0)
      # A true path boundary is terminal even when its certificate was already
      # invalidated by a failed prefix. Invalid padding cannot earn a reward.
      ended = self.clip_end.index_select(1, frame).squeeze(1) & active
      self.episode_finished = self.episode_finished | ended | ~valid
      term_prob = torch.where(active & ~ended, term_prob, torch.ones_like(term_prob))
      self.last_action = torch.where(active[:, None], actions, self.last_action)
      self.history = torch.where(active[:, None, None], next_history, self.history)
    else:
      self.last_action = actions
      self.history = next_history
    # Previous indices remain live in index_select's backward graph.
    self.frame = frame + 1
    return self.get_observations(), reward, term_prob

  def auxiliary_stats(self):
    # Return tensors from inside the captured update. Reading rebound Python
    # attributes after graph replay can otherwise report stale diagnostics.
    steps = self.frame.squeeze(0)
    gap_denominator = self.task_valid_steps.clamp(min=1) if self.task_rewards else steps
    stats = {
      "wm_position_gap_rmse": (self.wm_position_mse / gap_denominator).sqrt().detach(),
      "wm_velocity_gap_rmse": (self.wm_velocity_mse / gap_denominator).sqrt().detach(),
    }
    if self.task_rewards:
      count = self.task_valid_steps.clamp(min=1)
      stats.update({f"task_{key}": (value / count).detach()
                    for key, value in self.task_reward_sums.items()})
      stats.update({
        "task_frame_pass_rate": (self.task_successful_steps / self.task_constrained_steps.clamp(min=1)).detach(),
        "task_valid_frame_fraction": (self.task_valid_steps / (steps * self.rep_state.shape[0])).detach(),
        "task_prefix_eligible_start_rate": self.task_prefix_eligible_starts.detach(),
        "task_path_end_count": self.task_path_ends.detach(),
        "task_completed_path_count": self.task_completed_paths.detach(),
        "task_whole_path_success_rate": (self.task_completed_paths / self.task_path_ends.clamp(min=1)).detach(),
        "task_eligible_whole_path_success_rate": (self.task_completed_paths / self.task_eligible_path_ends.clamp(min=1)).detach(),
        "task_first_failure_step": (torch.where(
          self.prefix_first_failure >= 0, self.prefix_first_failure.float(),
          torch.zeros_like(self.prefix_first_failure).float()).sum()
          / (self.prefix_first_failure >= 0).sum().clamp(min=1)).detach(),
      })
    return stats