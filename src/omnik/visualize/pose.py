"""Home-pose skeleton and body-frame arm positions for the T1 figures."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from omnik.visualize.load import chassis_xyyaw, qpos_columns, to_body_frame


def _arm(side: str, site: str):
  return (
    (("body", "astribot_torso_link_4"),)
    + tuple(("body", f"astribot_arm_{side}_link_{index}") for index in range(1, 8))
    + (("site", site),)
  )


T1_CHAINS = {
  "torso": (
    ("body", "chassis_base"),
    ("body", "astribot_torso_link_1"),
    ("body", "astribot_torso_link_2"),
    ("body", "astribot_torso_link_3"),
    ("body", "astribot_torso_link_4"),
  ),
  "left_arm": _arm("left", "arm_left_tool"),
  "right_arm": _arm("right", "arm_right_tool"),
}


@dataclass(frozen=True)
class HomePose:
  """Neutral skeleton and joint values, both in the home-pose body frame."""

  chains: dict
  wrist_positions: dict
  joint_names: tuple[str, ...]
  joint_pos: np.ndarray


@dataclass(frozen=True)
class MotionPath:
  """One joint path posed against the home skeleton."""

  label: str
  time_s: np.ndarray
  wrists: dict
  chains: dict


def _resolve(model, kind: str, name: str) -> int:
  obj = mujoco.mjtObj.mjOBJ_BODY if kind == "body" else mujoco.mjtObj.mjOBJ_SITE
  index = mujoco.mj_name2id(model, obj, name)
  if index < 0:
    raise ValueError(f"Model has no {kind} {name!r}")
  return int(index)


def chain_positions(robot, qpos, chains=None):
  """Forward kinematics of named body/site chains, then the home body frame.

  ``qpos`` is ``[nq]`` or ``[T, nq]``. A single configuration returns ``[P, 3]``
  arrays; a batch returns ``[T, P, 3]``.
  """
  chains = T1_CHAINS if chains is None else chains
  qpos = np.asarray(qpos, dtype=np.float64)
  single = qpos.ndim == 1
  if single:
    qpos = qpos[None, :]
  if qpos.ndim != 2 or qpos.shape[1] != robot.model.nq:
    raise ValueError(f"Expected qpos shape [T, {robot.model.nq}], got {qpos.shape}")
  resolved = {
    name: tuple(_resolve(robot.model, kind, item) for kind, item in links)
    for name, links in chains.items()
  }
  kinds = {name: tuple(kind for kind, _item in links) for name, links in chains.items()}
  output = {
    name: np.empty((len(qpos), len(links), 3), dtype=np.float64)
    for name, links in chains.items()
  }
  for frame, row in enumerate(qpos):
    robot._set(row)
    for name, indices in resolved.items():
      for point, (kind, index) in enumerate(zip(kinds[name], indices, strict=True)):
        source = robot.data.xpos if kind == "body" else robot.data.site_xpos
        output[name][frame, point] = source[index]
  origin_x, origin_y, yaw = chassis_xyyaw(robot, qpos)
  for name, points in output.items():
    output[name] = to_body_frame(
      points, origin_x[:, None], origin_y[:, None], yaw[:, None]
    )
  if single:
    return {name: points[0] for name, points in output.items()}
  return output


def assemble_qpos(robot, path) -> np.ndarray:
  """Place a stored joint path on the robot neutral pose. Missing joints stay home."""
  frames = path.stored_pos.shape[0]
  qpos = np.repeat(np.asarray(robot.neutral, dtype=np.float64)[None], frames, axis=0)
  columns = qpos_columns(robot)
  missing = [name for name in path.stored_names if name not in columns]
  if missing:
    raise ValueError(f"Robot has no joints {missing}")
  if path.stored_pos.shape[1] != len(path.stored_names):
    raise ValueError("Stored joint columns do not match stored names")
  for column, name in enumerate(path.stored_names):
    qpos[:, columns[name]] = path.stored_pos[:, column]
  return qpos


def home_pose(robot, joints) -> HomePose:
  """Skeleton and requested joint values of ``robot.neutral``."""
  chains = chain_positions(robot, robot.neutral)
  columns = qpos_columns(robot)
  unknown = [name for name in joints if name not in columns]
  if unknown:
    raise ValueError(f"Robot has no joints {unknown}")
  return HomePose(
    chains={
      name: np.asarray(points, dtype=np.float64).copy()
      for name, points in chains.items()
    },
    wrist_positions={
      "left_wrist": np.asarray(chains["left_arm"][-1], dtype=np.float64).copy(),
      "right_wrist": np.asarray(chains["right_arm"][-1], dtype=np.float64).copy(),
    },
    joint_names=tuple(joints),
    joint_pos=np.array(
      [robot.neutral[columns[name]] for name in joints], dtype=np.float64
    ),
  )


def motion_paths(robot, paths) -> list[MotionPath]:
  """Pose every stored frame on the home skeleton."""
  motions = []
  for path in paths:
    chains = chain_positions(robot, assemble_qpos(robot, path))
    motions.append(
      MotionPath(
        label=path.label,
        time_s=np.asarray(path.time_s, dtype=np.float64),
        wrists={
          "left_wrist": chains["left_arm"][:, -1].copy(),
          "right_wrist": chains["right_arm"][:, -1].copy(),
        },
        chains=chains,
      )
    )
  return motions
