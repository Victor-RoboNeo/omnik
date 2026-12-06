"""Plot the T1 dual-arm library and play solved joint trajectories in mjlab."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from omnik.visualize.load import (
  DUAL_ARM,
  load_joint_paths,
  sample_library,
)
from omnik.visualize.plot import (
  plot_joint_histograms,
  plot_joint_paths,
  plot_trajectory_motion,
  plot_wrist_cloud,
  write_index,
)


def _joints(text: str | None):
  if text is None or text.strip() in {"", "dual", "arms", "dual-arm"}:
    return DUAL_ARM
  names = tuple(piece.strip() for piece in text.split(",") if piece.strip())
  if not names:
    raise SystemExit("--joints did not contain any joint name")
  return names


def _kinematics():
  os.environ.setdefault("MUJOCO_GL", "disable")
  from omnik.visualize.pose import home_pose, motion_paths

  return home_pose, motion_paths


def _rendering():
  current = os.environ.get("MUJOCO_GL", "")
  if current in {"", "disable"}:
    os.environ["MUJOCO_GL"] = "egl"
  from omnik.visualize.render import (
    SceneRenderer,
    floor_scene_xml,
    joint_addresses,
    library_configurations,
    load_scene,
    map_named_qpos,
    render_clip,
  )

  return (
    SceneRenderer,
    floor_scene_xml,
    joint_addresses,
    library_configurations,
    load_scene,
    map_named_qpos,
    render_clip,
  )


def _library(args) -> None:
  home_pose, _motion_paths = _kinematics()
  from omnik.ik_gen.kinematics import RobotModel

  robot = RobotModel(args.config)
  joints = _joints(args.joints)
  sample = sample_library(
    args.library,
    robot,
    points=args.points,
    seed=args.seed,
    joints=joints,
  )
  home = home_pose(robot, joints)
  output = Path(args.output)
  images = [
    plot_wrist_cloud(sample, output / "wrists.png", home=home),
    plot_joint_histograms(
      sample.joint_names,
      sample.joint_pos,
      output / "library_joints.png",
      title=f"Dual-arm joints in the library, dashed line is home  (n={sample.shown})",
      home=home.joint_pos,
    ),
  ]
  index = write_index(output, images, "T1 dual-arm library")
  print(f"library rows: {sample.kept}, plotted: {sample.shown}")
  print(f"wrote {index}")


def _trajectories(args) -> None:
  home_pose, motion_paths = _kinematics()
  from omnik.ik_gen.kinematics import RobotModel

  robot = RobotModel(args.config)
  joints = _joints(args.joints)
  home = home_pose(robot, joints)
  paths = []
  for trajectory in args.trajectory:
    paths.extend(load_joint_paths(trajectory, indices=args.indices, joints=joints))
  motions = motion_paths(robot, paths)
  output = Path(args.output)
  images = [
    plot_trajectory_motion(
      motions,
      output / "trajectory_motion.png",
      home=home,
      title="Black is the home pose. Arrows run from frame 0; the bottom row is the front view of each frame.",
    ),
    plot_joint_paths(
      paths,
      output / "trajectory_joints.png",
      title="Actual joint trajectories, dashed line is the home pose",
      home=home.joint_pos,
    ),
  ]
  index = write_index(output, images, "T1 joint trajectories")
  print(f"trajectories: {len(paths)}")
  for path in paths:
    print(f"  {path.label}: {len(path.time_s)} frames, {len(path.joint_names)} joints")
  print(f"wrote {index}")


def _safe_name(label: str) -> str:
  cleaned = "".join(
    character if character.isalnum() or character in "-_." else "_"
    for character in label
  )
  return cleaned.strip("._") or "trajectory"


def _render(args) -> None:
  (
    SceneRenderer,
    floor_scene_xml,
    joint_addresses,
    library_configurations,
    load_scene,
    map_named_qpos,
    render_clip,
  ) = _rendering()
  scene = floor_scene_xml() if args.scene is None else Path(args.scene)
  print(f"scene: {scene}")
  print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL')}")
  model = load_scene(scene)
  addresses = joint_addresses(model)
  output = Path(args.output)
  media = []
  renderer = SceneRenderer(model, args.width, args.height)
  try:
    if args.library is not None:
      names, rows, chosen = library_configurations(
        args.library, args.library_poses, args.seed
      )
      qpos = map_named_qpos(model.qpos0, addresses, names, rows)
      hold = 0.8
      print(f"rendering library poses: {len(rows)}", flush=True)
      written = render_clip(
        renderer,
        qpos,
        hold * np.arange(len(rows), dtype=np.float64),
        output / "library_poses.mp4",
        fps=args.fps,
        min_duration=hold * len(rows),
      )
      media.extend(written)
      print(f"library poses: {len(rows)} rows {chosen.tolist()}")
    paths = []
    for trajectory in args.trajectory or []:
      loaded = load_joint_paths(trajectory, indices=args.indices, joints=DUAL_ARM)
      if args.indices is None:
        loaded = loaded[: args.limit]
      paths.extend(loaded)
    for path in paths:
      qpos = map_named_qpos(
        model.qpos0, addresses, path.stored_names, path.stored_pos
      )
      print(
        f"rendering {path.label}: {len(path.time_s)} frames",
        flush=True,
      )
      written = render_clip(
        renderer,
        qpos,
        path.time_s,
        output / f"{_safe_name(path.label)}.mp4",
        fps=args.fps,
        min_duration=args.min_duration,
      )
      media.extend(written)
      print(
        f"rendered {path.label}: {len(path.time_s)} source frames, "
        f"{len(path.stored_names)} joints"
      )
  finally:
    renderer.close()
  if not media:
    raise SystemExit("nothing to render; pass --library or --trajectory")
  index = write_index(output, media, "T1 joint playback on the mjlab floor scene")
  print(f"wrote {index}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)

  library = commands.add_parser(
    "library", help="Plot dual-arm wrist coverage and library joint values"
  )
  library.add_argument(
    "--config",
    required=True,
    type=Path,
    help="Robot JSON, for example examples/t1.json",
  )
  library.add_argument("--library", required=True, type=Path)
  library.add_argument("--output", required=True, type=Path)
  library.add_argument(
    "--points", type=int, default=4000, help="Configurations drawn for the figures"
  )
  library.add_argument("--seed", type=int, default=0)
  library.add_argument(
    "--joints",
    default=None,
    help="Comma-separated joint names. Default: both 7-DoF arms",
  )
  library.set_defaults(func=_library)

  trajectories = commands.add_parser(
    "joints", help="Plot actual joints of one or more trajectories"
  )
  trajectories.add_argument(
    "--config", required=True, type=Path, help="Robot JSON used for the home pose"
  )
  trajectories.add_argument("--trajectory", required=True, type=Path, action="append")
  trajectories.add_argument("--output", required=True, type=Path)
  trajectories.add_argument(
    "--indices",
    default=None,
    help="Comma-separated candidate indices when a file stores several paths. Default: all",
  )
  trajectories.add_argument(
    "--joints", default=None, help="Comma-separated joint names. Default: both arms"
  )
  trajectories.set_defaults(func=_trajectories)

  playback = commands.add_parser(
    "render",
    help="Play solved joint angles on the mjlab T1 floor scene",
  )
  playback.add_argument("--library", type=Path, default=None)
  playback.add_argument("--trajectory", type=Path, action="append", default=None)
  playback.add_argument("--output", required=True, type=Path)
  playback.add_argument(
    "--scene",
    type=Path,
    default=None,
    help="MJCF to render. Default: mjlab T1 floor scene",
  )
  playback.add_argument("--indices", default=None, help="Candidate indices, for example 0,2")
  playback.add_argument(
    "--limit",
    type=int,
    default=3,
    help="Paths taken from each file when --indices is omitted",
  )
  playback.add_argument("--library-poses", type=int, default=8)
  playback.add_argument("--seed", type=int, default=0)
  playback.add_argument("--width", type=int, default=960)
  playback.add_argument("--height", type=int, default=720)
  playback.add_argument("--fps", type=float, default=30.0)
  playback.add_argument(
    "--min-duration",
    type=float,
    default=4.0,
    help="Stretch a short clip to at least this many seconds",
  )
  playback.set_defaults(func=_render)

  args = parser.parse_args()
  args.func(args)


if __name__ == "__main__":
  main()
