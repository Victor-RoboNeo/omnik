"""EEF-only trajectory features shared by training and joint-command inference."""

from __future__ import annotations

import numpy as np


def trajectory_goal(trajectory, mask, state):
  """Pack tensor inputs; unavailable future targets contribute no information."""
  import torch

  return torch.cat(
    [(trajectory * mask.unsqueeze(-1)).flatten(start_dim=1), mask, state], dim=-1
  )


def encode_eef_targets(target, position_mask=None, orientation_mask=None):
  """Encode world-frame xyz+wxyz as xyz/rotation6d/constraint masks.

  Returns ``[T, E*11]``. No robot joint coordinates or IK answers are inputs.
  Rotation6d uses the first two matrix columns, flattened in row-major order,
  matching the transition dataset's original EEF encoding.
  """
  target = np.asarray(target, dtype=np.float64)
  if target.ndim != 3 or target.shape[-1] != 7 or min(target.shape[:2]) < 1:
    raise ValueError("EEF poses must have shape [T,E,7], xyz+wxyz")
  masks = []
  for given, block in [
    (position_mask, target[..., :3]),
    (orientation_mask, target[..., 3:]),
  ]:
    mask = np.isfinite(block).all(-1) if given is None else np.asarray(given, bool)
    if mask.shape != target.shape[:2] or not np.isfinite(block[mask]).all():
      raise ValueError("EEF masks must be [T,E] and constrained poses finite")
    masks.append(mask)
  pmask, omask = masks
  goal = np.zeros((*target.shape[:2], 11), dtype=np.float32)
  goal[..., :3][pmask] = target[..., :3][pmask]
  if omask.any():
    from omnik.ik_gen.kinematics import rotation

    quaternions = target[..., 3:][omask]
    if np.any(np.linalg.norm(quaternions, axis=-1) < 1e-12):
      raise ValueError("Constrained EEF quaternion must have nonzero norm")
    matrices = rotation(quaternions).as_matrix()
    goal[..., 3:9][omask] = matrices[..., :2].reshape(-1, 6)
  goal[..., 9], goal[..., 10] = pmask, omask
  return goal.reshape(len(target), -1)


def trajectory_window(targets, start, length):
  """Read an EEF preview, repeating the last known target with validity zero.

  ``start`` is the first target to execute, not the current robot pose. A live
  caller can supply just one known target: all future padding is then marked
  unavailable rather than being presented as measured future motion.
  """
  targets = np.asarray(targets, dtype=np.float32)
  if targets.ndim != 2 or not len(targets) or not np.isfinite(targets).all():
    raise ValueError("Encoded EEF targets must be finite [T,G]")
  if isinstance(length, bool) or int(length) != length or length < 1:
    raise ValueError("Trajectory length must be a positive integer")
  if isinstance(start, bool) or int(start) != start or not 0 <= start < len(targets):
    raise ValueError("Trajectory start is outside the supplied targets")
  indices = int(start) + np.arange(int(length))
  mask = (indices < len(targets)).astype(np.float32)
  return targets[np.minimum(indices, len(targets) - 1)].copy(), mask


def dataset_trajectory_windows(data, length):
  """Build previews without crossing a source, IK candidate, or temporal gap."""
  targets = np.asarray(data["eef_target"], dtype=np.float32)
  if targets.ndim != 2 or not len(targets) or not np.isfinite(targets).all():
    raise ValueError("eef_target must be finite [N,G]")
  if isinstance(length, bool) or int(length) != length or length < 1:
    raise ValueError("Trajectory length must be a positive integer")
  length = int(length)
  candidates = np.asarray(data.get("candidate_id", np.zeros(len(targets), int)))
  keys = [
    (str(source), int(candidate), int(index))
    for source, candidate, index in zip(
      data["clip_id"], candidates, data["transition_index"], strict=True
    )
  ]
  lookup = {key: row for row, key in enumerate(keys)}
  if len(lookup) != len(keys):
    raise ValueError("Duplicate source/candidate/transition index")
  windows = np.empty((len(targets), length, targets.shape[1]), np.float32)
  masks = np.zeros((len(targets), length), np.float32)
  for row, (source, candidate, index) in enumerate(keys):
    previous = row
    available = True
    for offset in range(length):
      following = lookup.get((source, candidate, index + offset))
      if following is None:
        available = False
      if available:
        previous = following
        masks[row, offset] = 1
      windows[row, offset] = targets[previous]
  return windows, masks
