"""Play an inferred joint trajectory in the mjlab viser viewer.

The viewer copies each saved ``qpos`` into the robot MJCF and draws it with
mjlab's viser scene. It does not resimulate the policy. Wrist spheres mark the
world-frame targets stored beside that trajectory.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import viser

from mjlab.viewer.viser import ViserMujocoScene

_WRIST_COLORS = (
  (0.2, 0.45, 0.95, 0.9),
  (0.95, 0.45, 0.15, 0.9),
)


def model_xml(robot_config: Path) -> Path:
  """Resolve the MJCF path stored in an ik_gen robot configuration."""
  raw = json.loads(robot_config.read_text())
  path = raw.get("model_path")
  if not isinstance(path, str) or not path:
    raise ValueError(f"{robot_config} has no model_path")
  xml = (robot_config.parent / path).resolve()
  if not xml.is_file():
    raise ValueError(f"Robot MJCF does not exist: {xml}")
  return xml


def _write_state(model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray) -> None:
  data.qpos[:] = qpos
  data.qvel[:] = 0.0
  mujoco.mj_forward(model, data)


def _show_targets(scene: ViserMujocoScene, poses: np.ndarray | None, frame: int) -> None:
  scene.clear()
  if poses is None:
    return
  hands = poses[min(frame, len(poses) - 1)]
  for index, color in enumerate(_WRIST_COLORS[: hands.shape[0]]):
    center = hands[index, :3]
    if np.isfinite(center).all():
      scene.add_sphere(center, radius=0.02, color=color)


def play(robot_config: Path, command: Path) -> None:
  """Open a viser window and loop the saved joint positions."""
  xml = model_xml(robot_config)
  model = mujoco.MjModel.from_xml_path(str(xml))
  with np.load(command, allow_pickle=False) as data:
    qpos = np.asarray(data["qpos"], dtype=np.float64)
    fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data else 30.0
    poses = np.asarray(data["eef_poses"], dtype=np.float64) if "eef_poses" in data else None
  if qpos.ndim != 2 or qpos.shape[1] != model.nq or not np.isfinite(qpos).all():
    raise ValueError(f"qpos must be finite [T,{model.nq}], got {qpos.shape}")
  if not np.isfinite(fps) or fps <= 0:
    raise ValueError("fps must be finite and positive")
  if poses is not None and (
    poses.ndim != 3 or poses.shape[-1] != 7 or not len(poses)
  ):
    raise ValueError("eef_poses must be [T,E,7]")

  data = mujoco.MjData(model)
  server = viser.ViserServer(label="omnik infer")
  scene = ViserMujocoScene(server, model, num_envs=1)
  scene.debug_visualization_enabled = poses is not None
  scene.create_scene_gui(camera_distance=2.4, camera_azimuth=90.0, camera_elevation=12.0)
  frames = len(qpos)
  state = {"frame": 0, "paused": False, "writing": False}
  with server.gui.add_folder("Playback"):
    pause = server.gui.add_checkbox("Pause", initial_value=False)
    slider = server.gui.add_slider("Frame", min=0, max=frames - 1, step=1, initial_value=0)

    @pause.on_update
    def _pause(_) -> None:
      state["paused"] = bool(pause.value)

    @slider.on_update
    def _slider(_) -> None:
      # Autoplay writes the slider. A drag only seeks while playback is paused.
      if state["writing"] or not state["paused"]:
        return
      state["frame"] = int(slider.value)

  print(f"mjlab viewer: http://localhost:{server.get_port()}", flush=True)
  print(f"Playing {frames} frames at {fps:.3g} Hz from {command}", flush=True)
  print("Pause to drag the frame slider.", flush=True)
  period = 1.0 / fps
  try:
    while True:
      frame = int(state["frame"]) % frames
      _show_targets(scene, poses, frame)
      _write_state(model, data, qpos[frame])
      scene.update_from_mjdata(data)
      if not state["paused"]:
        frame = (frame + 1) % frames
        state["frame"] = frame
        state["writing"] = True
        slider.value = frame
        state["writing"] = False
      time.sleep(period)
  except KeyboardInterrupt:
    print("\nStopping mjlab viewer", flush=True)
  finally:
    server.stop()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robot", required=True, type=Path)
  parser.add_argument("--command", required=True, type=Path)
  args = parser.parse_args()
  play(args.robot.expanduser().resolve(), args.command.expanduser().resolve())


if __name__ == "__main__":
  main()
