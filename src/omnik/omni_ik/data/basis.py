"""Map recorded Pico-relative EEF increments to the robot input basis."""

from __future__ import annotations

import json

import numpy as np


PICO_TO_ROBOT = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
_MARKER = "input_basis_transform_json"
_FORMAT = "omnik-relative-input-basis-v1"


def _convention(trajectory, name, default=None):
  if name not in trajectory:
    return default
  value = np.asarray(trajectory[name])
  if value.ndim != 0:
    raise ValueError(f"{name} must be a scalar string")
  value = value.item()
  return value.decode() if isinstance(value, bytes) else str(value)


def map_relative_basis(trajectory, input_basis="pico"):
  """Copy and map relative targets once, before default-pose composition.

  The fixed proper rotation M swaps x/y, then negates x/y/z. Translation
  increments use M @ dp, and orientation increments use M @ dR @ M.T.
  Thus wxyz quaternions map as (w,x,y,z) -> (w,-y,-x,-z), retaining the
  original quaternion sign. Explicit absolute/world targets and inputs already
  expressed in the robot basis pass through. Untagged EEF input is relative,
  following ik_gen.normalize_eef_trajectory's convention.

  A scalar JSON marker records the applied transform. Reapplying this function
  to marked relative input does not transform it a second time.
  """
  if input_basis not in ("pico", "robot"):
    raise ValueError("input_basis must be 'pico' or 'robot'")
  result = {key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in trajectory.items()}
  if input_basis == "robot" or "eef_poses" not in trajectory:
    return result
  mode = _convention(trajectory, "pose_mode")
  frame = _convention(trajectory, "coordinate_frame")
  if mode == "absolute" or frame == "world":
    return result
  if mode not in (None, "relative"):
    raise ValueError("pose_mode must be 'relative' or 'absolute'")
  if _convention(trajectory, "quaternion_order", "wxyz") != "wxyz":
    raise ValueError("relative Pico input requires quaternion_order='wxyz'")
  if _MARKER in trajectory:
    marker = json.loads(_convention(trajectory, _MARKER))
    if (not isinstance(marker, dict)
        or marker.get("format") != _FORMAT
        or marker.get("input_basis") != "pico"
        or marker.get("output_basis") != "robot"
        or marker.get("matrix") != PICO_TO_ROBOT.tolist()):
      raise ValueError("input_basis_transform_json does not describe the supported Pico-to-robot transform")
    return result
  poses = np.asarray(trajectory["eef_poses"], dtype=float)
  if poses.ndim != 3 or poses.shape[-1] != 7:
    raise ValueError("eef_poses must have shape [T,E,7]")
  if np.isinf(poses).any():
    raise ValueError("Use NaN for missing EEF blocks; infinity is invalid")
  for width, block in ((3, poses[..., :3]), (4, poses[..., 3:])):
    count = np.isfinite(block).sum(-1)
    if np.any((count != 0) & (count != width)):
      raise ValueError("Each EEF xyz/quaternion block must be all finite or all NaN")
  transformed = poses.copy()
  transformed[..., :3] = -poses[..., [1, 0, 2]]
  transformed[..., 3] = poses[..., 3]
  transformed[..., 4:] = -poses[..., [5, 4, 6]]
  result["eef_poses"] = transformed
  result[_MARKER] = np.asarray(json.dumps({
    "format": _FORMAT,
    "input_basis": "pico",
    "output_basis": "robot",
    "matrix": PICO_TO_ROBOT.tolist(),
    "position": "delta_p_robot = M @ delta_p_pico",
    "orientation": "delta_R_robot = M @ delta_R_pico @ M.T",
    "quaternion_order": "wxyz",
    "quaternion": "(w,x,y,z) -> (w,-y,-x,-z)",
    "application": "relative EEF increments before default-pose anchoring",
  }, sort_keys=True, allow_nan=False))
  return result
