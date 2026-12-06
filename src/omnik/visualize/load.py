"""Read a configuration library and named joint trajectories for plotting.

Libraries store full model ``qpos``. Completed trajectories may store several
candidate paths as ``joint_pos[K, T, J]`` with ``joint_names[J]``. A single
path is ``[T, J]``. Pickle is never read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

LEFT_ARM = tuple(f"astribot_arm_left_joint_{i}" for i in range(1, 8))
RIGHT_ARM = tuple(f"astribot_arm_right_joint_{i}" for i in range(1, 8))
DUAL_ARM = LEFT_ARM + RIGHT_ARM
WRISTS = ("left_wrist", "right_wrist")


def names_of(value) -> list[str]:
  array = np.asarray(value)
  if array.ndim != 1:
    raise ValueError("A name array must be one-dimensional")
  names = [
    item.decode() if isinstance(item, bytes) else str(item) for item in array.tolist()
  ]
  if len(names) != len(set(names)):
    raise ValueError(f"Duplicate names: {names}")
  return names


def read_npz(path: Path) -> dict:
  path = Path(path)
  if not path.is_file() or path.suffix != ".npz":
    raise ValueError(f"Expected an .npz file: {path}")
  with np.load(path, allow_pickle=False) as archive:
    return {key: archive[key].copy() for key in archive.files}


def qpos_columns(robot) -> dict[str, int]:
  """Scalar joint name to its column in model qpos."""
  return {name: int(address) for name, (_, address, _) in robot.scalar.items()}


def chassis_xyyaw(robot, qpos):
  """Planar chassis coordinates stored in ``qpos``. Missing joints stay at zero."""
  qpos = np.asarray(qpos, dtype=np.float64)
  columns = qpos_columns(robot)

  def take(name):
    if name not in columns:
      return np.zeros(qpos.shape[:-1], dtype=np.float64)
    return qpos[..., columns[name]]

  return (
    take("astribot_chassis_x"),
    take("astribot_chassis_y"),
    take("astribot_chassis_zrot"),
  )


def to_body_frame(points, x, y, yaw):
  """Express world points in the home-pose body frame.

  Chassis x/y and yaw are removed with ``R_z(-yaw) @ (p - (x, y, 0))``.
  Torso and arm motion stay in the result, so positions can be drawn on the
  robot's home skeleton.
  """
  points = np.asarray(points, dtype=np.float64)
  yaw = np.asarray(yaw, dtype=np.float64)
  cosine = np.cos(yaw)
  sine = np.sin(yaw)
  dx = points[..., 0] - np.asarray(x, dtype=np.float64)
  dy = points[..., 1] - np.asarray(y, dtype=np.float64)
  return np.stack(
    (cosine * dx + sine * dy, -sine * dx + cosine * dy, points[..., 2]),
    axis=-1,
  )


@dataclass(frozen=True)
class LibrarySample:
  """Subsampled dual-arm slice of one configuration library."""

  path: str
  kept: int
  shown: int
  eef_names: tuple[str, ...]
  wrist_positions: dict[str, np.ndarray]
  joint_names: tuple[str, ...]
  joint_pos: np.ndarray


def sample_library(
  path, robot, *, points: int, seed: int, joints=DUAL_ARM
) -> LibrarySample:
  """Draw up to ``points`` rows.

  Wrist positions are returned in the home-pose body frame: chassis x/y and yaw
  are removed, and the remaining coordinates match a forward-kinematics draw of
  the robot neutral pose.
  """
  if isinstance(points, bool) or int(points) != points or points < 1:
    raise ValueError("points must be a positive integer")
  saved = read_npz(Path(path))
  for key in ("qpos", "eef_poses", "metadata_json"):
    if key not in saved:
      raise ValueError(f"{path} is missing {key}")
  qpos = np.asarray(saved["qpos"], dtype=np.float64)
  poses = np.asarray(saved["eef_poses"], dtype=np.float64)
  metadata = saved["metadata_json"]
  if metadata.shape != () or metadata.dtype.kind not in "US":
    raise ValueError("metadata_json must be a scalar string")
  import json

  document = json.loads(metadata.item())
  eef_names = tuple(document["eef_names"])
  if qpos.ndim != 2 or poses.shape != (len(qpos), len(eef_names), 7):
    raise ValueError("Library qpos/eef_poses shapes do not match eef_names")
  missing = [name for name in WRISTS if name not in eef_names]
  if missing:
    raise ValueError(f"Library has no dual-arm EEF {missing}; found {eef_names}")
  columns = qpos_columns(robot)
  unknown = [name for name in joints if name not in columns]
  if unknown:
    raise ValueError(f"Robot has no joints {unknown}")
  if qpos.shape[1] != robot.model.nq:
    raise ValueError(
      f"Library nq {qpos.shape[1]} does not match the robot nq {robot.model.nq}"
    )
  count = len(qpos)
  take = min(int(points), count)
  rng = np.random.default_rng(seed)
  chosen = np.sort(rng.choice(count, size=take, replace=False))
  origin_x, origin_y, yaw = chassis_xyyaw(robot, qpos[chosen])
  wrists = {
    name: to_body_frame(
      poses[chosen, eef_names.index(name), :3], origin_x, origin_y, yaw
    )
    for name in WRISTS
  }
  joint_index = [columns[name] for name in joints]
  return LibrarySample(
    path=str(Path(path)),
    kept=count,
    shown=take,
    eef_names=eef_names,
    wrist_positions=wrists,
    joint_names=tuple(joints),
    joint_pos=qpos[np.ix_(chosen, joint_index)].copy(),
  )


@dataclass(frozen=True)
class JointPath:
  label: str
  time_s: np.ndarray
  joint_names: tuple[str, ...]
  joint_pos: np.ndarray
  stored_names: tuple[str, ...]
  stored_pos: np.ndarray


def _time(saved: dict, frames: int, path_index: int | None) -> np.ndarray:
  if "time_s" in saved:
    time_s = np.asarray(saved["time_s"], dtype=np.float64)
    if time_s.shape == (frames,):
      return time_s
    if path_index is not None and time_s.shape == (time_s.shape[0], frames):
      return time_s[path_index]
  if "fps" in saved:
    fps = np.asarray(saved["fps"], dtype=np.float64).reshape(-1)
    if fps.size == 1 and np.isfinite(fps[0]) and fps[0] > 0:
      return np.arange(frames, dtype=np.float64) / float(fps[0])
  return np.arange(frames, dtype=np.float64)


def _paths(array: np.ndarray) -> np.ndarray:
  if array.ndim == 2:
    return array[None, ...]
  if array.ndim == 3:
    return array
  raise ValueError(
    f"Joint array must have shape [T, J] or [K, T, J], got {array.shape}"
  )


def parse_indices(text: str | None, count: int) -> list[int]:
  if text is None or text.strip() == "":
    return list(range(count))
  indices = []
  for piece in text.split(","):
    piece = piece.strip()
    if piece == "":
      continue
    index = int(piece)
    if index < 0 or index >= count:
      raise ValueError(f"Trajectory index {index} is outside 0..{count - 1}")
    indices.append(index)
  if not indices:
    raise ValueError("No trajectory indices were selected")
  return indices


def load_joint_paths(
  path, *, indices: str | None = None, joints=DUAL_ARM
) -> list[JointPath]:
  """Return the selected candidate paths and the requested actual joint columns."""
  saved = read_npz(Path(path))
  if "joint_pos" in saved and "joint_names" in saved:
    values = np.asarray(saved["joint_pos"], dtype=np.float64)
    stored_names = names_of(saved["joint_names"])
  elif "qpos" in saved and "joint_names" in saved:
    values = np.asarray(saved["qpos"], dtype=np.float64)
    stored_names = names_of(saved["joint_names"])
  else:
    raise ValueError(f"{path} needs joint_pos+joint_names, or qpos+joint_names")
  paths = _paths(values)
  if paths.shape[-1] != len(stored_names):
    raise ValueError(
      f"{path} has {paths.shape[-1]} joint columns but {len(stored_names)} names"
    )
  selected = parse_indices(indices, len(paths))
  wanted = [name for name in joints if name in stored_names]
  missing = [name for name in joints if name not in stored_names]
  if missing:
    raise ValueError(f"{path} is missing joints {missing}")
  columns = [stored_names.index(name) for name in wanted]
  stem = Path(path).stem
  result = []
  for index in selected:
    frames = paths.shape[1]
    label = stem if len(paths) == 1 else f"{stem}#{index}"
    result.append(
      JointPath(
        label=label,
        time_s=_time(saved, frames, None if paths.shape[0] == 1 else index),
        joint_names=tuple(wanted),
        joint_pos=paths[index][:, columns].copy(),
        stored_names=tuple(stored_names),
        stored_pos=paths[index].copy(),
      )
    )
  return result
