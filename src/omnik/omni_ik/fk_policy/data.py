"""EEF-only data and the fixed-base robot contract for FK reinforcement learning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from omnik.omni_ik.data.data import kinematics_spec
from omnik.omni_ik.data.gd.config import GDConfig, make_robot
from omnik.omni_ik.data.gd.targets import prepare_episode
from omnik.omni_ik.data.io import read_npz
from omnik.omni_ik.data.trajectory import encode_eef_targets
from omnik.omni_ik.env.execution import JointGoalExecutor
from omnik.omni_ik.env.kinematics import DifferentiableKinematics


@dataclass
class TrajectoryDataset:
  targets: torch.Tensor
  lengths: torch.Tensor
  initial_state: torch.Tensor
  episodes: list[dict]
  sources: list[str]
  dt: float

  @property
  def num_episodes(self):
    return len(self.sources)


def input_files(path):
  """Prefer all smoothed EEF sources, including ones with no solved joint path."""
  path = Path(path).expanduser().resolve()
  if path.is_dir():
    for child in ("check/smooth", "smooth", "joints"):
      candidate = path / child
      if candidate.is_dir() and any(candidate.glob("*.npz")):
        path = candidate
        break
    files = sorted(path.glob("*.npz"))
  else:
    files = [path]
  if not files or any(not p.is_file() or p.suffix.lower() != ".npz" for p in files):
    raise ValueError(f"Expected a trajectory NPZ or a directory of NPZ files: {path}")
  return files


def load_trajectories(path, robot, *, fps=30.0, input_basis="robot", device="cpu",
                      max_episodes=None):
  """Load fixed targets without requiring or using an IK solution as feedback.

  Raw adjacent local increments follow the existing GD preprocessing exactly:
  integrate from default FK, include delta[0], then resample. Published build
  outputs already contain absolute target_eef_poses and are not integrated again.
  """
  config = GDConfig(fps=float(fps), input_basis=input_basis).validate()
  files = input_files(path)
  if max_episodes is not None:
    if isinstance(max_episodes, bool) or not isinstance(max_episodes, int) or max_episodes < 1:
      raise ValueError("max_episodes must be a positive integer or null")
    files = files[:max_episodes]
  episodes, encoded, sources = [], [], []
  for file in files:
    raw = read_npz(file)
    if "target_eef_poses" in raw:
      if "model_fingerprint" in raw and str(np.asarray(raw["model_fingerprint"]).item()) != robot.fingerprint:
        raise ValueError(f"Robot fingerprint mismatch: {file}")
      poses = np.asarray(raw["target_eef_poses"], dtype=float)
      names = [str(n) for n in np.asarray(raw.get("target_eef_names", raw.get("eef_names", []))).tolist()]
      if len(set(names)) != len(names) or set(names) != set(robot.eef_names):
        raise ValueError(f"Explicit EEF names must match the configured robot: {file}")
      order = [names.index(name) for name in robot.eef_names]
      pmask = np.asarray(raw.get("position_constraint_mask", np.isfinite(poses[..., :3]).all(-1)), bool)
      omask = np.asarray(raw.get("orientation_constraint_mask", np.isfinite(poses[..., 3:]).all(-1)), bool)
      if poses.ndim != 3 or poses.shape[1:] != (len(names), 7) or not len(poses):
        raise ValueError(f"Expected target_eef_poses[T,E,7]: {file}")
      if pmask.shape != poses.shape[:2] or omask.shape != poses.shape[:2]:
        raise ValueError(f"Invalid EEF constraint mask: {file}")
      # Resample even absolute inputs through the same configured clock.
      from omnik.omni_ik.data.search import resample_trajectory

      episode = resample_trajectory(robot, {
        "eef_poses": poses[:, order], "eef_names": np.asarray(robot.eef_names),
        "position_constraint_mask": pmask[:, order],
        "orientation_constraint_mask": omask[:, order],
        "time_s": np.asarray(raw["time_s"], dtype=float),
        "pose_mode": np.asarray("absolute"), "coordinate_frame": np.asarray("world"),
        "quaternion_order": np.asarray("wxyz"),
      }, fps=fps)
    else:
      episode = prepare_episode(robot, file, config)
    target = encode_eef_targets(episode["eef_poses"],
      episode["position_constraint_mask"], episode["orientation_constraint_mask"])
    if target.shape[1] != len(robot.eef_names) * 11:
      raise ValueError(f"EEF target width mismatch: {file}")
    mask = target.reshape(len(target), -1, 11)[..., 9:11]
    if len(robot.eef_names) != 2 or not np.all(mask == 1):
      raise ValueError("FK policy requires both hands' position and orientation at every frame")
    times = np.asarray(episode["time_s"], float)
    if len(times) > 1 and not np.allclose(np.diff(times), 1.0 / fps, rtol=1e-6, atol=1e-9):
      raise ValueError(f"Nonuniform episode clock after preprocessing: {file}")
    episodes.append(episode)
    encoded.append(target.reshape(len(target), len(robot.eef_names), 11))
    sources.append(str(file))
  lengths = np.asarray([len(target) for target in encoded], np.int64)
  padded = np.zeros((len(encoded), int(lengths.max()), len(robot.eef_names), 11), np.float32)
  for i, target in enumerate(encoded):
    padded[i, :len(target)] = target
    padded[i, len(target):] = target[-1]
  return TrajectoryDataset(
    torch.as_tensor(padded, device=device),
    torch.as_tensor(lengths, device=device),
    torch.zeros(2 * robot.model.nv, device=device),
    episodes, sources, 1.0 / fps,
  )


def robot_spec(robot, *, dt):
  """Bounded active scalar goals; all inactive coordinates remain at default."""
  indices = np.asarray(robot.active_dofs, np.int64)
  addresses = np.asarray(robot.active_qpos, np.int64)
  ranges = np.asarray(robot.ranges, dtype=float)
  if ranges.shape != (len(indices), 2) or not np.isfinite(ranges).all():
    raise ValueError("FlashSAC joint goals require finite configured active joint ranges")
  if np.any(ranges[:, 1] <= ranges[:, 0]):
    raise ValueError("Active joint ranges must have positive width")
  neutral = np.asarray(robot.neutral)[addresses]
  if np.any(neutral < ranges[:, 0]) or np.any(neutral > ranges[:, 1]):
    raise ValueError("Default pose must be inside every active command range")
  kin = kinematics_spec(robot)
  for index, (lo, hi), origin in zip(indices, ranges, neutral, strict=True):
    configured = [float(lo - origin), float(hi - origin)]
    native = kin["soft_joint_pos_limits"][int(index)]
    if native[0] is not None:
      configured[0] = max(configured[0], native[0])
    if native[1] is not None:
      configured[1] = min(configured[1], native[1])
    if configured[1] <= configured[0]:
      raise ValueError("Configured and native joint ranges have no overlap")
    kin["soft_joint_pos_limits"][int(index)] = configured
  # The action interval follows the intersection, so no hidden post-policy
  # clipping changes the sampled action distribution used by SAC.
  chart_ranges = np.asarray([kin["soft_joint_pos_limits"][int(i)] for i in indices])
  return {
    "nv": int(robot.model.nv), "nq": int(robot.model.nq), "dt": float(dt),
    "action_dim": len(indices), "action_dof_indices": indices.tolist(),
    "active_qpos_indices": addresses.tolist(), "active_joint_names": list(robot.active_names),
    "action_scale": ((chart_ranges[:, 1] - chart_ranges[:, 0]) / 2).tolist(),
    "action_offset": ((chart_ranges[:, 1] + chart_ranges[:, 0]) / 2).tolist(),
    "model_fingerprint": robot.fingerprint, "eef_names": list(robot.eef_names),
    "kinematics": kin, "command_semantics": "normalized_absolute_joint_position_goal",
    "transition_semantics": "ideal_joint_goal_reached_in_one_dt_no_actuator_dynamics",
  }


def make_components(spec, device):
  kinematics = DifferentiableKinematics(spec["kinematics"]).to(device)
  executor = JointGoalExecutor.from_policy_spec(spec).to(device)
  return kinematics, executor


def load_robot(path):
  return make_robot(path)
