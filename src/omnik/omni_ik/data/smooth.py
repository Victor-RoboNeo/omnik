"""Fill long EEF sampling gaps without changing the original trajectory clock."""

from __future__ import annotations

import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def smooth_trajectory(trajectory):
  """Insert samples at long gaps in a complete, finite EEF trajectory.

  Estimate the native interval from the most populated 1 ms bin, using the
  median measured interval within that bin. Divide long intervals into the
  nearest integer number of native steps; ordinary timestamp jitter is kept.
  Original timestamps and endpoint poses are preserved. Positions interpolate
  linearly and orientations follow shortest-arc SLERP. Relative local SE(3)
  increments are integrated before interpolation and reconstructed afterwards.
  """
  result = {key: np.asarray(value).copy() for key, value in trajectory.items()}
  time_s = np.asarray(trajectory["time_s"], dtype=np.float64)
  poses = np.asarray(trajectory["eef_poses"], dtype=np.float64)
  if time_s.ndim != 1 or not len(time_s) or not np.isfinite(time_s).all():
    raise ValueError("smooth requires a finite, nonempty time_s[T]")
  if poses.ndim != 3 or poses.shape[0] != len(time_s) or poses.shape[2] != 7:
    raise ValueError("smooth requires eef_poses[T,E,7], xyz+wxyz")
  if not poses.shape[1] or not np.isfinite(poses).all():
    raise ValueError("smooth requires complete finite EEF poses, without missing constraints")
  if np.any(np.linalg.norm(poses[..., 3:], axis=-1) < 1e-12):
    raise ValueError("smooth requires nonzero EEF quaternions")
  if str(np.asarray(trajectory.get("quaternion_order", "wxyz")).item()) != "wxyz":
    raise ValueError("smooth requires quaternion_order='wxyz'")
  frame = str(np.asarray(trajectory.get("coordinate_frame", "default_eef")).item())
  mode = str(np.asarray(trajectory.get("pose_mode", "absolute" if frame == "world" else "relative")).item())
  if mode not in ("relative", "absolute"):
    raise ValueError("pose_mode must be 'relative' or 'absolute'")
  if "coordinate_frame" in trajectory and frame != ("default_eef" if mode == "relative" else "world"):
    raise ValueError("coordinate_frame must match pose_mode")
  masks = ("position_constraint_mask", "orientation_constraint_mask")
  for key in masks:
    if key in trajectory:
      mask = np.asarray(trajectory[key])
      if mask.shape != poses.shape[:2] or not mask.all():
        raise ValueError("smooth requires complete EEF constraint masks")
  known = {"time_s", "eef_poses", "eef_names", *masks}
  for key, value in result.items():
    if key not in known and value.ndim and value.shape[0] == len(time_s):
      raise ValueError(f"smooth does not interpolate the additional per-frame field: {key}")
  intervals = np.diff(time_s)
  if np.any(intervals <= 0):
    raise ValueError("time_s must be strictly increasing")
  if not len(intervals):
    return result
  bins = np.rint(intervals / 0.001).astype(np.int64)
  values, counts = np.unique(bins, return_counts=True)
  modal_bin = values[np.argmax(counts)]
  nominal = float(np.median(intervals[bins == modal_bin]))
  segments = np.maximum(1, np.floor(intervals / nominal + 0.5).astype(np.int64))
  new_time = np.concatenate([
    time_s[:1],
    *[np.linspace(a, b, int(n) + 1)[1:]
      for a, b, n in zip(time_s[:-1], time_s[1:], segments, strict=True)],
  ])
  result["smooth_metadata_json"] = np.asarray(json.dumps({
    "nominal_interval_s": nominal,
    "mode_bin_width_s": 0.001,
    "source_frames": len(time_s),
    "frames": len(new_time),
    "filled_gaps": int(np.count_nonzero(segments > 1)),
    "inserted_frames": len(new_time) - len(time_s),
    "position_interpolation": "linear in integrated pose space",
    "orientation_interpolation": "shortest-arc SLERP",
    "original_timestamps_preserved": True,
  }, allow_nan=False))
  if len(new_time) == len(time_s):
    return result

  absolute = poses.copy()
  if mode == "relative":
    position = np.zeros((poses.shape[1], 3))
    orientation = Rotation.identity(poses.shape[1])
    for index, delta in enumerate(poses):
      position = position + orientation.apply(delta[:, :3])
      orientation = orientation * Rotation.from_quat(delta[:, [4, 5, 6, 3]])
      absolute[index, :, :3] = position
      absolute[index, :, 3:] = orientation.as_quat()[:, [3, 0, 1, 2]]
  interpolated = np.empty((len(new_time), poses.shape[1], 7), dtype=np.float64)
  for hand in range(poses.shape[1]):
    for axis in range(3):
      interpolated[:, hand, axis] = np.interp(new_time, time_s, absolute[:, hand, axis])
    rotations = Rotation.from_quat(absolute[:, hand, 3:][:, [1, 2, 3, 0]])
    interpolated[:, hand, 3:] = Slerp(time_s - time_s[0], rotations)(
      new_time - time_s[0]
    ).as_quat()[:, [3, 0, 1, 2]]
  if mode == "relative":
    output = interpolated.copy()
    output[0] = poses[0]
    for hand in range(poses.shape[1]):
      rotations = Rotation.from_quat(interpolated[:, hand, 3:][:, [1, 2, 3, 0]])
      previous = rotations[:-1].inv()
      output[1:, hand, :3] = previous.apply(np.diff(interpolated[:, hand, :3], axis=0))
      output[1:, hand, 3:] = (previous * rotations[1:]).as_quat()[:, [3, 0, 1, 2]]
  else:
    output = interpolated
    output[np.searchsorted(new_time, time_s)] = poses
  result.update(time_s=new_time, eef_poses=output)
  for key in masks:
    if key in result:
      result[key] = np.ones(output.shape[:2], dtype=result[key].dtype)
  return result
