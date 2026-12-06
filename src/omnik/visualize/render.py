"""Play solved joint angles on the T1 floor scene shipped with mjlab.

The clip is kinematic playback: each stored frame is written into MuJoCo qpos
and drawn with the offscreen renderer. It does not step contacts, actuators,
or an mjlab RL environment. The kinematic chassis x/y/yaw is placed on
``chassis_free``; z and every joint the trajectory does not name stay at the
scene's neutral pose.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from omnik.visualize.load import read_npz

CHASSIS = (
  "astribot_chassis_x",
  "astribot_chassis_y",
  "astribot_chassis_zrot",
)
FREE_JOINT = "chassis_free"


def floor_scene_xml() -> Path:
  """mjlab's T1 floor scene, resolved next to this checkout."""
  packaged = (
    Path(__file__).resolve().parents[4]
    / "mjlab_research"
    / "src"
    / "mjlab"
    / "asset_zoo"
    / "robots"
    / "astribot_t1"
    / "upstream"
    / "astribot_scenes"
    / "t1"
    / "floor"
    / "scene.xml"
  )
  if not packaged.is_file():
    raise FileNotFoundError(f"mjlab T1 floor scene is not at {packaged}")
  return packaged


def yaw_wxyz(yaw) -> np.ndarray:
  """Yaw about z as a wxyz quaternion. Roll and pitch stay zero."""
  yaw = np.asarray(yaw, dtype=np.float64)
  half = yaw * 0.5
  quaternion = np.zeros(yaw.shape + (4,), dtype=np.float64)
  quaternion[..., 0] = np.cos(half)
  quaternion[..., 3] = np.sin(half)
  return quaternion


def map_named_qpos(neutral, addresses, names, values) -> np.ndarray:
  """Write named joints into a neutral qpos of the render model.

  ``addresses`` maps a joint name to ``(qpos_address, width)``. Chassis
  x/y/yaw are copied onto ``chassis_free`` when the render model has that
  free joint instead of the three kinematic joints. Free-joint z is left at
  the scene neutral height.
  """
  neutral = np.asarray(neutral, dtype=np.float64)
  values = np.asarray(values, dtype=np.float64)
  if neutral.ndim != 1 or not np.isfinite(neutral).all():
    raise ValueError("neutral qpos must be a finite vector")
  if (
    values.ndim != 2
    or values.shape[1] != len(names)
    or len(values) < 1
    or not np.isfinite(values).all()
  ):
    raise ValueError("joint values must be a finite [T, J] array matching names")
  if len(names) != len(set(names)):
    raise ValueError(f"duplicate joint names: {names}")
  qpos = np.repeat(neutral[None], values.shape[0], axis=0)
  columns = {name: index for index, name in enumerate(names)}
  consumed: set[str] = set()
  if all(name in columns for name in CHASSIS) and not all(
    name in addresses for name in CHASSIS
  ):
    spec = addresses.get(FREE_JOINT)
    if spec is None or spec[1] != 7:
      raise ValueError(
        "chassis x/y/yaw need a 7-wide chassis_free joint on the render model"
      )
    address = int(spec[0])
    qpos[:, address] = values[:, columns[CHASSIS[0]]]
    qpos[:, address + 1] = values[:, columns[CHASSIS[1]]]
    qpos[:, address + 3 : address + 7] = yaw_wxyz(values[:, columns[CHASSIS[2]]])
    consumed.update(CHASSIS)
  for name, column in columns.items():
    if name in consumed:
      continue
    spec = addresses.get(name)
    if spec is None or spec[1] != 1:
      raise ValueError(f"render model has no scalar joint {name}")
    qpos[:, int(spec[0])] = values[:, column]
  return qpos


def playback_counts(time_s, *, output_fps: float, min_duration: float) -> np.ndarray:
  """How many times to repeat each source frame at ``output_fps``.

  Short clips are stretched to ``min_duration`` seconds so a handful of solved
  frames stays visible. The joint values themselves are not interpolated.
  """
  time_s = np.asarray(time_s, dtype=np.float64)
  if time_s.ndim != 1 or len(time_s) < 1 or not np.isfinite(time_s).all():
    raise ValueError("time_s must be a finite 1-D clock")
  if output_fps <= 0 or not np.isfinite(output_fps):
    raise ValueError("output_fps must be a positive finite number")
  if min_duration < 0 or not np.isfinite(min_duration):
    raise ValueError("min_duration must be finite and nonnegative")
  if len(time_s) == 1:
    spans = np.ones(1, dtype=np.float64)
  else:
    spans = np.diff(time_s)
    if np.any(spans <= 0):
      raise ValueError("time_s must be strictly increasing")
    spans = np.append(spans, spans[-1])
  duration = float(spans.sum())
  scale = max(float(min_duration), duration) / duration
  counts = np.rint(spans * scale * float(output_fps)).astype(np.int64)
  return np.maximum(counts, 1)


def library_configurations(path, count: int, seed: int):
  """Sample full kinematic configurations and the scalar joint names."""
  if isinstance(count, bool) or int(count) != count or count < 1:
    raise ValueError("library pose count must be a positive integer")
  saved = read_npz(Path(path))
  metadata = saved.get("metadata_json")
  if metadata is None or np.asarray(metadata).shape != ():
    raise ValueError(f"{path} has no scalar metadata_json")
  document = json.loads(np.asarray(metadata).item())
  names = tuple(document["robot"]["joint_names"])
  qpos = np.asarray(saved["qpos"], dtype=np.float64)
  if qpos.ndim != 2 or qpos.shape[1] != len(names):
    raise ValueError(
      f"{path} qpos {qpos.shape} does not match {len(names)} scalar joint names"
    )
  take = min(int(count), len(qpos))
  chosen = np.sort(
    np.random.default_rng(seed).choice(len(qpos), size=take, replace=False)
  )
  return names, qpos[chosen].copy(), chosen


def joint_addresses(model) -> dict[str, tuple[int, int]]:
  mujoco = _mujoco()
  addresses = {}
  for joint_id in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
    kind = int(model.jnt_type[joint_id])
    if kind == int(mujoco.mjtJoint.mjJNT_FREE):
      width = 7
    elif kind == int(mujoco.mjtJoint.mjJNT_BALL):
      width = 4
    else:
      width = 1
    addresses[name] = (int(model.jnt_qposadr[joint_id]), width)
  return addresses


def load_scene(path: Path):
  model = _mujoco().MjModel.from_xml_path(str(path))
  return model


class SceneRenderer:
  """One offscreen camera that follows the chassis."""

  def __init__(self, model, width: int, height: int):
    if width < 2 or height < 2 or width % 2 or height % 2:
      raise ValueError("width and height must be even and at least 2")
    mujoco = _mujoco()
    self.model = model
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
    model.vis.global_.fovy = 45
    self.data = mujoco.MjData(model)
    self.renderer = mujoco.Renderer(model, height=height, width=width)
    self.option = mujoco.MjvOption()
    self.option.geomgroup[:] = np.array((1, 1, 1, 0, 0, 0), dtype=np.uint8)
    self.camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, self.camera)
    self.camera.distance = 2.15
    self.camera.elevation = -12.0
    self.camera.azimuth = 145.0
    self.body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis_base")
    if self.body < 0:
      self.body = 1

  def frame(self, qpos) -> np.ndarray:
    row = np.asarray(qpos, dtype=np.float64)
    if row.shape != (self.model.nq,):
      raise ValueError(f"expected qpos ({self.model.nq},), got {row.shape}")
    self.data.qpos[:] = row
    _mujoco().mj_forward(self.model, self.data)
    look = np.array(self.data.xpos[self.body], dtype=np.float64, copy=True)
    look[2] += 0.72
    self.camera.lookat[:] = look
    self.renderer.update_scene(
      self.data, camera=self.camera, scene_option=self.option
    )
    return self.renderer.render().copy()

  def close(self) -> None:
    self.renderer.close()


def render_clip(
  renderer: SceneRenderer,
  qpos,
  time_s,
  output: Path,
  *,
  fps: float,
  min_duration: float,
) -> list[Path]:
  """Render source frames, stretch short clips, and write a video plus a strip."""
  frames = [renderer.frame(row) for row in np.asarray(qpos)]
  counts = playback_counts(time_s, output_fps=fps, min_duration=min_duration)
  played = np.repeat(np.stack(frames), counts, axis=0)
  video = write_video(Path(output), played, fps)
  strip = write_strip(frames, Path(output).with_name(Path(output).stem + "_frames.png"))
  return [video, strip]


def write_strip(frames, output: Path) -> Path:
  """Four source frames in one PNG, so the motion is visible without a player."""
  import matplotlib

  matplotlib.use("Agg", force=False)
  import matplotlib.pyplot as plt

  frames = list(frames)
  if not frames:
    raise ValueError("a strip needs at least one frame")
  if len(frames) == 1:
    picks = [0]
  else:
    picks = [int(round(i * (len(frames) - 1) / 3)) for i in range(4)]
  figure, axes = plt.subplots(
    1, len(picks), figsize=(4.2 * len(picks), 4.2), squeeze=False
  )
  for axis, number in zip(axes[0], picks, strict=True):
    image = frames[number]
    axis.imshow(image)
    axis.set_title(f"frame {number}", fontsize=10)
    axis.axis("off")
  figure.tight_layout()
  output = Path(output)
  output.parent.mkdir(parents=True, exist_ok=True)
  figure.savefig(output, dpi=120)
  plt.close(figure)
  return output


def write_video(path: Path, frames, fps: float) -> Path:
  """Write an mp4, or a gif when no mp4 encoder is installed."""
  frames = np.ascontiguousarray(frames)
  if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
    raise ValueError(
      f"frames must be uint8 [N, H, W, 3], got {frames.shape} {frames.dtype}"
    )
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  errors = []
  for writer in (_write_imageio, _write_ffmpeg, _write_cv2, _write_gif):
    try:
      return writer(path, frames, fps)
    except Exception as exc:
      errors.append(f"{writer.__name__}: {exc}")
  detail = "\n".join(errors)
  raise RuntimeError(f"Could not write {path}:\n{detail}")


def _write_imageio(path: Path, frames, fps: float) -> Path:
  import imageio.v2 as imageio

  destination = path.with_suffix(".mp4")
  imageio.mimwrite(
    destination, frames, fps=fps, codec="libx264", quality=8, macro_block_size=None
  )
  if destination.stat().st_size < 1000:
    raise RuntimeError("imageio wrote an empty video")
  return destination


def _write_ffmpeg(path: Path, frames, fps: float) -> Path:
  ffmpeg = shutil.which("ffmpeg")
  if ffmpeg is None:
    raise FileNotFoundError("ffmpeg is not on PATH")
  destination = path.with_suffix(".mp4")
  height, width = frames.shape[1:3]
  process = subprocess.run(
    [
      ffmpeg,
      "-y",
      "-f",
      "rawvideo",
      "-vcodec",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
      "-s",
      f"{width}x{height}",
      "-r",
      str(fps),
      "-i",
      "-",
      "-an",
      "-vcodec",
      "libx264",
      "-pix_fmt",
      "yuv420p",
      str(destination),
    ],
    input=frames.tobytes(),
    check=False,
    capture_output=True,
  )
  failed = process.returncode != 0 or not destination.is_file()
  if failed or destination.stat().st_size < 1000:
    error = process.stderr.decode("utf-8", errors="replace")[-500:]
    raise RuntimeError(error or f"ffmpeg exit {process.returncode}")
  return destination


def _write_cv2(path: Path, frames, fps: float) -> Path:
  import cv2

  destination = path.with_suffix(".mp4")
  height, width = frames.shape[1:3]
  writer = cv2.VideoWriter(
    str(destination),
    cv2.VideoWriter_fourcc(*"mp4v"),
    float(fps),
    (width, height),
  )
  if not writer.isOpened():
    raise RuntimeError("OpenCV video writer did not open")
  try:
    for frame in frames:
      writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
  finally:
    writer.release()
  if destination.stat().st_size < 1000:
    raise RuntimeError("OpenCV wrote an empty video")
  return destination


def _write_gif(path: Path, frames, fps: float) -> Path:
  from PIL import Image

  destination = path.with_suffix(".gif")
  images = [Image.fromarray(frame) for frame in frames]
  images[0].save(
    destination,
    save_all=True,
    append_images=images[1:],
    duration=max(1, int(round(1000 / fps))),
    loop=0,
  )
  return destination


def _mujoco():
  import mujoco

  return mujoco
