"""End-effector trajectories to joint commands, without online IK or answer tokens.

``TrajectoryJointController.step`` consumes measured robot feedback. The offline
``predict_joint_trajectory`` helper feeds joint-position goals back as ideally
executed states; its result is a kinematic prediction, not a physical or hardware
evaluation.

EEF dictionaries default to per-frame local pose offsets about each tool's
configured default pose: ``T_world = FK(robot.neutral)[eef] @ delta_T``. Offsets
are not accumulated over time. Explicit ``pose_mode="absolute"`` with
``coordinate_frame="world"`` supplies existing world-frame targets; legacy
explicit world-frame inputs remain absolute. Encoded arrays are internal
canonical world-frame features and are never transformed again.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import mujoco
import numpy as np
import torch

from omnik.ik_gen.kinematics import rotation, wxyz
from omnik.ik_gen.trajectory import _constraints, _names, _time, load_trajectory

from omnik.omni_ik.env.execution import JointGoalExecutor, rotation_blocks_from_kinematics
from omnik.omni_ik.data.data import action_dof_indices
from omnik.omni_ik.data.io import json_array
from omnik.omni_ik.data.trajectory import encode_eef_targets, trajectory_window


def _eef_input(trajectory):
  """Select EEF fields only, so joint labels can never condition inference."""
  if not isinstance(trajectory, Mapping) or "eef_poses" not in trajectory:
    raise ValueError("trajectory must provide named eef_poses [T,E,7]")
  allowed = (
    "eef_names", "eef_poses", "time_s", "fps", "coordinate_frame",
    "quaternion_order", "model_fingerprint", "pose_mode",
  )
  result = {name: trajectory[name] for name in allowed if name in trajectory}
  poses = np.asarray(result["eef_poses"], dtype=float).copy()
  if poses.ndim != 3 or poses.shape[-1] != 7 or not len(poses):
    raise ValueError("eef_poses must be nonempty [T,E,7]")
  for name, section in (
    ("position_constraint_mask", slice(0, 3)),
    ("orientation_constraint_mask", slice(3, 7)),
  ):
    if name in trajectory:
      mask = np.asarray(trajectory[name], dtype=bool)
      if mask.shape != poses.shape[:2]:
        raise ValueError(f"{name} must match [T,E]")
      block = poses[..., section]
      block[~mask] = np.nan
  result["eef_poses"] = poses
  return result


def _world_eef_input(robot, trajectory):
  """Convert independent default-tool offsets to absolute world poses once.

  The shared IK loader validates names, conventions and constrained blocks,
  but its relative path convention accumulates frame deltas. Controller inputs
  instead describe each frame about the same configured default tool pose.
  Replace the relative composition here before resampling or EEF encoding.
  """
  source = _eef_input(trajectory)
  frames = len(source["eef_poses"])
  target, position, orientation = _constraints(robot, source, frames)

  def convention(name, default):
    value = np.asarray(source.get(name, default)).item()
    return value.decode() if isinstance(value, bytes) else str(value)

  frame = convention("coordinate_frame", "default_eef")
  mode = convention("pose_mode", "absolute" if frame == "world" else "relative")
  if mode == "relative":
    default = robot.fk(robot.neutral)
    for column, name in enumerate(_names(source["eef_names"])):
      index = robot.eef_names.index(name)
      anchor = default[index]
      anchor_rotation = rotation(anchor[3:])
      local = source["eef_poses"][:, column]
      pmask, omask = position[:, index], orientation[:, index]
      if pmask.any():
        target[pmask, index, :3] = anchor[:3] + anchor_rotation.apply(local[pmask, :3])
      if omask.any():
        target[omask, index, 3:] = wxyz(anchor_rotation * rotation(local[omask, 3:]))
  return {
    **source,
    "eef_names": np.asarray(robot.eef_names, dtype=str),
    "eef_poses": target,
    "position_constraint_mask": position,
    "orientation_constraint_mask": orientation,
    "pose_mode": np.asarray("absolute"),
    "coordinate_frame": np.asarray("world"),
    "quaternion_order": np.asarray("wxyz"),
  }


class TrajectoryJointController:
  """One absolute joint-position goal from an EEF window and measured feedback.

  EEF dictionaries use ``xyz + wxyz``. By default each frame is a local offset
  about ``FK(robot.neutral)``; ``pose_mode="relative"`` and
  ``coordinate_frame="default_eef"`` make that convention explicit. Translation
  is rotated by the default tool orientation and rotation is composed on its
  right. Every frame uses the same default anchor, including live input after
  measured feedback changes. Explicit world-frame absolute inputs are accepted.
  Encoded arrays already represent canonical world-frame targets.
  ``start`` selects the first target to reach after this command's ``dt`` interval. A complete known
  trajectory supplies preview frames; a single available frame is padded with
  invalid preview slots. State history always comes from caller feedback.
  """

  def __init__(self, robot, policy_or_checkpoint, *, device="cpu"):
    if isinstance(policy_or_checkpoint, (str, Path)):
      from omnik.omni_ik.policy.policy import load_inverse_policy

      policy, _ = load_inverse_policy(policy_or_checkpoint, device=device)
    else:
      policy = policy_or_checkpoint.to(device).eval()
    self.robot = robot
    self.policy = policy
    self.spec = policy.spec
    if self.spec.get("command_semantics") != "joint_position_goal":
      raise ValueError("Policy command_semantics must be 'joint_position_goal'")
    if self.spec.get("action_layout") != "neutral_tangent_displacement":
      raise ValueError("Policy action_layout must be 'neutral_tangent_displacement'")
    self.device = torch.device(device)
    self.nv = int(robot.model.nv)
    if self.spec["model_fingerprint"] != robot.fingerprint:
      raise ValueError("Policy and robot model fingerprints differ")
    if int(self.spec["nv"]) != self.nv:
      raise ValueError("Policy joint-goal chart width differs from robot nv")
    if list(self.spec["eef_names"]) != list(robot.eef_names):
      raise ValueError("Policy EEF order differs from the configured robot")
    self.action_dof_indices = action_dof_indices(self.spec, self.nv)
    self.action_dim = len(self.action_dof_indices)
    self.action_chunk = self.spec.get("action_chunk", 1)
    if (isinstance(self.action_chunk, bool)
        or not isinstance(self.action_chunk, (int, np.integer)) or self.action_chunk < 1):
      raise ValueError("Policy action_chunk must be a positive integer")
    self.action_chunk = int(self.action_chunk)
    if self.action_dof_indices != robot.active_dofs.tolist():
      raise ValueError("Policy output DOFs differ from robot-config active DOFs")
    self.dt = float(self.spec["dt"])
    self.window_length = int(self.spec["trajectory_length"])
    self.history_length = int(self.spec["history_length"])
    self.goal_dim = int(self.spec["eef_goal_dim"])
    if (
      not np.isfinite(self.dt) or self.dt <= 0
      or min(self.window_length, self.history_length) < 1
      or self.goal_dim != 11 * len(robot.eef_names)
    ):
      raise ValueError("Invalid policy trajectory dimensions or period")
    self.action_scale = np.asarray(self.spec["action_scale"], dtype=float)
    self.action_offset = np.asarray(self.spec["action_offset"], dtype=float)
    if (
      self.action_scale.shape != (self.action_dim,)
      or self.action_offset.shape != (self.action_dim,)
      or not np.isfinite(self.action_scale).all()
      or not np.isfinite(self.action_offset).all()
    ):
      raise ValueError("Policy action scale/offset must be finite active-action vectors")
    self.executor = JointGoalExecutor(
      self.nv, self.dt, self.action_scale, self.action_offset,
      rotation_blocks_from_kinematics({
        "jnt_type": robot.model.jnt_type,
        "jnt_dofadr": robot.model.jnt_dofadr,
      }),
      self.action_dof_indices,
    ).to(self.device)
    self.reset()

  def reset(self):
    """Clear measured-state history before a new independent motion."""
    self._history = None

  def _targets(self, trajectory):
    if isinstance(trajectory, Mapping):
      source = _world_eef_input(self.robot, trajectory)
      frames = len(source["eef_poses"])
      if frames > 1:
        time_s = _time(source, frames)
        if not np.allclose(np.diff(time_s), self.dt, rtol=1e-5, atol=1e-8):
          raise ValueError(
            "step requires trajectory frames sampled at the policy dt; "
            "use resample_trajectory or the infer entry point first"
          )
      fingerprint = source.get("model_fingerprint")
      if fingerprint is not None and str(np.asarray(fingerprint).item()) != self.robot.fingerprint:
        raise ValueError("Trajectory and robot model fingerprints differ")
      targets = encode_eef_targets(
        source["eef_poses"], source["position_constraint_mask"],
        source["orientation_constraint_mask"],
      )
    else:
      targets = np.asarray(trajectory, dtype=np.float32)
    if (
      targets.ndim != 2 or targets.shape[1] != self.goal_dim
      or not len(targets) or not np.isfinite(targets).all()
    ):
      raise ValueError(f"Encoded trajectory must be finite [T,{self.goal_dim}]")
    return targets

  @torch.no_grad()
  def step(self, trajectory, qpos, qvel, *, start=0, trajectory_mask=None):
    """Return the first command and the complete predicted action chunk.

    ``qpos`` and ``qvel`` are measured at the beginning of this interval. This
    method does not advance a simulator, search IK, or read reference joints.
    Dictionary poses default to independent default-EEF-relative offsets;
    measured qpos never changes their default anchor. Explicit world/absolute
    dictionary poses and already encoded world-frame windows remain supported.
    Multi-frame EEF dictionaries must declare timestamps/fps at the policy dt;
    encoded windows likewise must already use dt. A single live target does
    not require future timestamps.
    Encoded windows may supply an explicit ``trajectory_mask[K]``; otherwise
    preview validity is derived from the available input trajectory length.
    The scaled action is an absolute neutral-relative goal chart, reconstructed
    from robot.neutral with unit-time manifold integration. Control dt is only
    used for the implied interval velocity; it does not scale the position goal.
    A chunk policy also returns ``raw_action_chunk[K,A]``,
    ``qpos_command_chunk[K,nq]`` and ``implied_qvel_chunk[K,nv]``. Only its
    first frame is the immediate command; the next call replans from feedback.
    """
    qpos = np.asarray(qpos, dtype=float)
    qvel = np.asarray(qvel, dtype=float)
    if qpos.shape != (self.robot.model.nq,) or not np.isfinite(qpos).all():
      raise ValueError("Measured qpos must be a finite nq-vector")
    if qvel.shape != (self.nv,) or not np.isfinite(qvel).all():
      raise ValueError("Measured qvel must be a finite nv-vector")
    targets = self._targets(trajectory)
    if trajectory_mask is None:
      window, valid = trajectory_window(targets, start, self.window_length)
    else:
      valid = np.asarray(trajectory_mask, dtype=np.float32)
      if start != 0 or targets.shape != (self.window_length, self.goal_dim):
        raise ValueError("Explicit trajectory_mask requires one complete window and start=0")
      if (
        valid.shape != (self.window_length,)
        or not np.isfinite(valid).all()
        or not np.isin(valid, [0, 1]).all()
        or valid[0] != 1
      ):
        raise ValueError("trajectory_mask must be a binary K-vector with a valid first target")
      window = targets
    feedback_state = np.concatenate([self.robot.difference(self.robot.neutral, qpos), qvel])
    state = torch.as_tensor(feedback_state, dtype=torch.float32, device=self.device)
    if self._history is None:
      self._history = state[None].repeat(self.history_length, 1)
    else:
      self._history = torch.cat([self._history[1:], state[None]], dim=0)
    action = self.policy(
      self._history[None],
      trajectory=torch.as_tensor(window[None], dtype=torch.float32, device=self.device),
      trajectory_mask=torch.as_tensor(valid[None], dtype=torch.float32, device=self.device),
    )
    raw = action.detach().float().cpu().numpy()
    expected = ((1, self.action_dim) if self.action_chunk == 1
                else (1, self.action_chunk, self.action_dim))
    if raw.shape != expected or not np.isfinite(raw).all():
      raise ValueError(f"Policy must return finite active joint-position-goal actions {expected}")
    raw_chunk = raw.reshape(self.action_chunk, self.action_dim).astype(float)
    # Collection, checkpoint evaluation and this controller all use the same
    # ideal-goal transition. Hardware still supplies the next measured state.
    self.executor.dt = self.dt
    reached_state = torch.as_tensor(feedback_state, dtype=torch.float64, device=self.device)
    chunk_actions = torch.as_tensor(raw_chunk, dtype=torch.float64, device=self.device)
    reached_states = []
    for chunk_action in chunk_actions:
      reached_state = self.executor(reached_state, chunk_action)
      reached_states.append(reached_state)
    reached_states = torch.stack(reached_states).cpu().numpy()
    goal_charts, implied_velocities = np.split(reached_states, 2, axis=-1)
    command_positions = np.repeat(self.robot.neutral[None], self.action_chunk, axis=0)
    for command_position, goal_chart in zip(command_positions, goal_charts, strict=True):
      mujoco.mj_integratePos(self.robot.model, command_position, goal_chart, 1.0)
    return {
      "qpos_command": command_positions[0].copy(),
      "implied_qvel": implied_velocities[0].copy(),
      "raw_action": raw_chunk[0].copy(),
      "raw_action_chunk": raw_chunk,
      "qpos_command_chunk": command_positions,
      "implied_qvel_chunk": implied_velocities,
    }


def predict_joint_trajectory(
  robot,
  policy_path,
  trajectory,
  initial_qpos,
  initial_qvel=None,
  *,
  device="cpu",
):
  """Predict absolute joint-position goals for a complete EEF trajectory.

  Input dictionary poses default to independent local offsets about each
  default EEF pose, not incremental steps. They are composed into world targets
  before resampling. Explicit world/absolute trajectories pass through without
  another anchor transform; output EEF poses always describe world targets.

  The initial measured state corresponds to target frame zero. Command ``t``
  reads targets starting at frame ``t+1``, matching the training transition
  alignment. Each goal is treated as ideally reached before the next command;
  interval velocities are derived from adjacent goals for feedback/diagnostics.
  No learned World Model or physical simulation is involved.
  """
  from omnik.omni_ik.data.search import _named_joint_output, resample_trajectory

  controller = TrajectoryJointController(robot, policy_path, device=device)
  source = load_trajectory(trajectory) if isinstance(trajectory, (str, Path)) else trajectory
  sampled = resample_trajectory(robot, _world_eef_input(robot, source), fps=1 / controller.dt)
  targets = controller._targets(sampled)
  frames = len(targets)
  qpos = np.asarray(initial_qpos, dtype=float).copy()
  qvel = (
    np.zeros(robot.model.nv, dtype=float)
    if initial_qvel is None else np.asarray(initial_qvel, dtype=float).copy()
  )
  if qpos.shape != (robot.model.nq,) or not np.isfinite(qpos).all():
    raise ValueError("initial_qpos must be a finite nq-vector")
  if qvel.shape != (robot.model.nv,) or not np.isfinite(qvel).all():
    raise ValueError("initial_qvel must be a finite nv-vector")
  positions, velocities, actions = [qpos.copy()], [qvel.copy()], []
  action_chunks, position_chunks, velocity_chunks = [], [], []
  for frame in range(frames - 1):
    command = controller.step(targets, qpos, qvel, start=frame + 1)
    qpos, qvel = command["qpos_command"], command["implied_qvel"]
    positions.append(qpos.copy())
    velocities.append(qvel.copy())
    actions.append(command["raw_action"])
    action_chunks.append(command["raw_action_chunk"])
    position_chunks.append(command["qpos_command_chunk"])
    velocity_chunks.append(command["implied_qvel_chunk"])
  positions, velocities = np.asarray(positions), np.asarray(velocities)
  result = {
    "time_s": sampled["time_s"],
    "fps": np.asarray(1 / controller.dt),
    "dt": np.asarray(controller.dt),
    "qpos": positions,
    "qvel": velocities,
    "qpos_command": positions[1:].copy(),
    "implied_qvel": velocities[1:].copy(),
    "raw_action": np.asarray(actions, dtype=float).reshape(frames - 1, controller.action_dim),
    "raw_action_chunk": np.asarray(action_chunks, dtype=float).reshape(
      frames - 1, controller.action_chunk, controller.action_dim),
    "qpos_command_chunk": np.asarray(position_chunks, dtype=float).reshape(
      frames - 1, controller.action_chunk, robot.model.nq),
    "implied_qvel_chunk": np.asarray(velocity_chunks, dtype=float).reshape(
      frames - 1, controller.action_chunk, robot.model.nv),
    "action_dof_indices": np.asarray(controller.action_dof_indices, dtype=np.int64),
    "eef_names": np.asarray(robot.eef_names, dtype=str),
    "eef_poses": sampled["eef_poses"],
    "coordinate_frame": np.asarray("world"),
    "pose_mode": np.asarray("absolute"),
    "quaternion_order": np.asarray("wxyz"),
    "model_fingerprint": np.asarray(robot.fingerprint),
    "metadata_json": json_array({
      "format": "omniik-joint-goal-prediction-v2",
      "prediction_kind": "ideal_joint_goal_rollout",
      "feedback": "joint position goals with ideal execution, not measured robot response",
      "command_semantics": "joint_position_goal",
      "action_layout": "neutral_tangent_displacement",
      "action_reference": "next_state_position",
      "action_dim": controller.action_dim,
      "action_chunk": controller.action_chunk,
      "action_chunk_execution": "execute_first_frame_and_replan_each_step",
      "action_dof_indices": controller.action_dof_indices,
      "coordinate_frame": "world",
      "pose_mode": "absolute",
      "implied_qvel_semantics": "adjacent position-goal difference/dt, diagnostic only",
      "target_alignment": "command[t] reaches toward EEF target[t+1]",
      "trajectory_length": controller.window_length,
      "dt": controller.dt,
      "model_fingerprint": robot.fingerprint,
    }),
  }
  result.update(_named_joint_output(robot, positions))
  return result
