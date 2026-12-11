"""Deterministic complete-path evaluation, separate from training rollouts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from omnik.omni_ik.data.gd.io import write_json
from omnik.omni_ik.env.fk_rewards import FKRewardConfig

from .config import TrainConfig
from .data import load_robot, load_trajectories, robot_spec
from .flashsac import FlashSACConfig
from .policy import FKPolicy
from .runner import _device, make_env


def _native_audit(robot, states, episode, config):
  """Independent FK and sampled geometric checks, including the first edge."""
  from omnik.ik_gen.kinematics import pose_error

  qpos = np.repeat(robot.neutral[None], len(states), axis=0)
  qpos[:, robot.active_qpos] += states[:, :robot.model.nv][:, robot.active_dofs]
  previous = robot.neutral.copy()
  for frame, q in enumerate(qpos):
    for alpha in np.linspace(0, 1, config.edge_substeps + 2):
      valid, reason = robot.valid(robot.interpolate(previous, q, float(alpha)))
      if not valid:
        return False, f"frame={frame}:native_edge:{reason}"
    p, r = pose_error(robot.fk(q), episode["eef_poses"][frame])
    pmask = episode["position_constraint_mask"][frame]
    rmask = episode["orientation_constraint_mask"][frame]
    if np.any(np.linalg.norm(p, axis=-1)[pmask] > config.reward.position_success_tier3_m + 1e-7):
      return False, f"frame={frame}:native_position_tolerance"
    if np.any(np.linalg.norm(r, axis=-1)[rmask] > math.radians(config.reward.orientation_success_tier3_deg) + 1e-7):
      return False, f"frame={frame}:native_orientation_tolerance"
    previous = q
  return True, "ok"


def evaluate(checkpoint, input_path, robot_config, *, device="cuda:0", output=None,
             num_envs=None, native_audit=False):
  device = _device(device)
  saved = torch.load(Path(checkpoint).expanduser(), map_location=device, weights_only=False)
  raw = saved["train_config"]
  config = TrainConfig(**{**raw, "reward": FKRewardConfig(**raw["reward"]),
    "flashsac": FlashSACConfig(**raw["flashsac"])}).validate()
  robot = load_robot(robot_config)
  dataset = load_trajectories(input_path, robot, fps=config.fps,
    input_basis=config.input_basis, device=device)
  spec = robot_spec(robot, dt=dataset.dt)
  if spec != saved["robot_spec"]:
    raise ValueError("Evaluation robot model/configuration differs from checkpoint")
  policy = FKPolicy.load(checkpoint, device=device)
  batch_size = min(dataset.num_episodes, config.num_envs if num_envs is None else num_envs)
  if batch_size < 1:
    raise ValueError("num_envs must be positive")
  env, checker = make_env(robot, dataset, spec, config, device=device,
    num_envs=batch_size, auto_reset=False)
  rows = []
  for start in range(0, dataset.num_episodes, batch_size):
    count = min(batch_size, dataset.num_episodes - start)
    ids = (start + torch.arange(batch_size, device=device)).clamp(max=dataset.num_episodes - 1)
    obs = env.reset(ids)
    frames = int(dataset.lengths[ids].max().item())
    maxima = torch.zeros(batch_size, 4, device=device)
    rewards = torch.zeros(batch_size, device=device)
    success = torch.zeros(batch_size, device=device, dtype=torch.bool)
    states = []
    for _ in range(frames):
      action = policy.learner.act(obs[:, :policy.learner.obs_dim], deterministic=True)
      obs, reward, _, _, info = env.step(action)
      errors = torch.stack([info[key] for key in (
        "position_error_m", "orientation_error_rad", "joint_velocity_rad_s",
        "joint_acceleration_rad_s2")], -1)
      maxima = torch.maximum(maxima, errors)
      rewards += reward
      success |= info["whole_path_success"]
      if native_audit:
        states.append(env.state.clone())
    values, passed = maxima.cpu().tolist(), success.cpu().tolist()
    returns = rewards.cpu().tolist()
    native_states = torch.stack(states).cpu().numpy() if states else None
    for slot in range(count):
      episode_id = start + slot
      audited, reason = None, "not_requested"
      if native_audit:
        length = int(dataset.lengths[episode_id].item())
        audited, reason = _native_audit(robot, native_states[:length, slot],
          dataset.episodes[episode_id], config)
      rows.append({
        "source": dataset.sources[episode_id], "frames": int(dataset.lengths[episode_id].item()),
        "whole_path_success": bool(passed[slot] and (audited is not False)),
        "gpu_or_env_path_success": bool(passed[slot]),
        "max_hand_position_error_m": values[slot][0],
        "max_hand_orientation_error_rad": values[slot][1],
        "max_joint_velocity_rad_s": values[slot][2],
        "max_joint_acceleration_rad_s2": values[slot][3],
        "episode_return": returns[slot], "native_audit_passed": audited,
        "native_audit_reason": reason,
      })
  report = {"checkpoint": str(Path(checkpoint).expanduser().resolve()),
    "trajectories": len(rows), "successful_paths": sum(row["whole_path_success"] for row in rows),
    "whole_path_success_rate": sum(row["whole_path_success"] for row in rows) / len(rows),
    "collision": checker.describe(), "native_audit": native_audit,
    "evaluation_uses_joint_references": False, "episodes": rows}
  if output is not None:
    write_json(output, report)
  return report
