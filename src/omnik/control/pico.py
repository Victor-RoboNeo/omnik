"""Read Pico controllers and publish a 5-frame UMI preview for inference.

Run: python -m omnik.control.pico
"""

from __future__ import annotations

import math
import sys
import time

from .bus import (
  CONTROL_DT,
  CONTROL_HOME_STATUS,
  PICO_HZ,
  PREVIEW_FRAMES,
  PREVIEW_PATH,
  read_json,
  write_json,
)

_EEF_NAMES = ("left_wrist", "right_wrist")
_IDENTITY = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def _pose(values) -> str:
  numbers = [float(item) for item in values]
  if len(numbers) < 7:
    return "unavailable"
  position = " ".join(f"{item: .3f}" for item in numbers[:3])
  rotation = " ".join(f"{item: .3f}" for item in numbers[3:7])
  return f"pos[{position}] quat[{rotation}]"


def _axis(values) -> str:
  numbers = [float(item) for item in values]
  if len(numbers) < 2:
    return "unavailable"
  return f"{numbers[0]: .3f} {numbers[1]: .3f}"


def _flag(value) -> str:
  return "1" if value else "0"


def _frame(xrt) -> str:
  left = " ".join(
    [
      f"L {_pose(xrt.get_left_controller_pose())}",
      f"trig {float(xrt.get_left_trigger()):.3f}",
      f"grip {float(xrt.get_left_grip()):.3f}",
      f"stick {_axis(xrt.get_left_axis())}",
      f"X {_flag(xrt.get_X_button())}",
      f"Y {_flag(xrt.get_Y_button())}",
      f"menu {_flag(xrt.get_left_menu_button())}",
      f"click {_flag(xrt.get_left_axis_click())}",
    ]
  )
  right = " ".join(
    [
      f"R {_pose(xrt.get_right_controller_pose())}",
      f"trig {float(xrt.get_right_trigger()):.3f}",
      f"grip {float(xrt.get_right_grip()):.3f}",
      f"stick {_axis(xrt.get_right_axis())}",
      f"A {_flag(xrt.get_A_button())}",
      f"B {_flag(xrt.get_B_button())}",
      f"menu {_flag(xrt.get_right_menu_button())}",
      f"click {_flag(xrt.get_right_axis_click())}",
    ]
  )
  head = f"H {_pose(xrt.get_headset_pose())}"
  return "\n".join(
    [
      f"Pico controllers  python={sys.executable}",
      f"Pico {PICO_HZ} Hz; latest {PREVIEW_FRAMES}-frame preview -> {PREVIEW_PATH}",
      left,
      right,
      head,
    ]
  )


def _normalize(quaternion: list[float]) -> list[float]:
  norm = math.sqrt(sum(value * value for value in quaternion))
  if norm < 1e-12:
    return [1.0, 0.0, 0.0, 0.0]
  return [value / norm for value in quaternion]


def _multiply(left: list[float], right: list[float]) -> list[float]:
  w1, x1, y1, z1 = left
  w2, x2, y2, z2 = right
  return _normalize(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
  )


def _inverse(quaternion: list[float]) -> list[float]:
  w, x, y, z = quaternion
  return [w, -x, -y, -z]


def _rotate(quaternion: list[float], vector: list[float]) -> list[float]:
  w, x, y, z = quaternion
  rotation = [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ]
  return [
    sum(rotation[row][column] * vector[column] for column in range(3))
    for row in range(3)
  ]


def _wxyz(sdk_pose) -> list[float]:
  """SDK pose is xyz + qx,qy,qz,qw. The policy uses xyz + wxyz."""
  values = [float(item) for item in sdk_pose]
  if len(values) < 7:
    return list(_IDENTITY)
  x, y, z, qx, qy, qz, qw = values[:7]
  return [x, y, z, *_normalize([qw, qx, qy, qz])]


def _relative(reference: list[float], current: list[float]) -> list[float]:
  rotation = _multiply(_inverse(reference[3:]), current[3:])
  offset = [current[index] - reference[index] for index in range(3)]
  return [*_rotate(_inverse(reference[3:]), offset), *rotation]


def _yaw_origin(sdk_pose) -> list[float]:
  """Zero the headset's current yaw. Pico vertical is +Y, forward is -Z."""
  pose = _wxyz(sdk_pose)
  forward = _rotate(pose[3:], [0.0, 0.0, -1.0])
  yaw = math.atan2(forward[0], -forward[2])
  half = yaw * 0.5
  heading = [math.cos(half), 0.0, math.sin(half), 0.0]
  return [0.0, 0.0, 0.0, *_inverse(heading)]


class _Hand:
  """One wrist. Samples are stored at 30 Hz and executed only after five exist."""

  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.reference = None
    self.samples: list[list[float]] = []

  def update(self, pose: list[float], gripped: bool, sample_time: float | None = None) -> None:
    del sample_time
    if not gripped:
      self.reset()
      return
    if self.reference is None:
      self.reference = list(pose)
      self.samples = []
    # Keep translation in the yaw-aligned stage frame. Rotating it into the
    # controller body turns a tilted grip's forward motion into a vertical one.
    offset = [pose[index] - self.reference[index] for index in range(3)]
    rotation = _multiply(_inverse(self.reference[3:]), pose[3:])
    self.samples.append([*offset, *rotation])
    if len(self.samples) > PREVIEW_FRAMES:
      self.samples = self.samples[-PREVIEW_FRAMES:]

  def ready(self) -> bool:
    if self.reference is None:
      return True
    return len(self.samples) == PREVIEW_FRAMES

  def frames(self) -> list[list[float]]:
    if len(self.samples) < PREVIEW_FRAMES:
      return [list(_IDENTITY) for _frame in range(PREVIEW_FRAMES)]
    return [list(sample) for sample in self.samples]


class _Session:
  """A calibrates direction. B requests home and locks control until A again."""

  def __init__(self):
    self.left = _Hand()
    self.right = _Hand()
    self.origin = list(_IDENTITY)
    self.calibrated = False
    self.home_id = 0
    self.home_pending = False
    self._a = False
    self._b = False

  def frame(self, sdk_pose) -> list[float]:
    return _relative(self.origin, _wxyz(sdk_pose))

  def buttons(self, xrt) -> None:
    pressed_a = bool(xrt.get_A_button())
    pressed_b = bool(xrt.get_B_button())
    if pressed_b and not self._b:
      self._go_home()
    if self.home_pending and self._home_finished():
      self.home_pending = False
      print(f"home {self.home_id} finished; press A to calibrate", flush=True)
    if pressed_a and not self._a and not self.home_pending:
      self._calibrate(xrt.get_headset_pose())
    self._a = pressed_a
    self._b = pressed_b

  def _go_home(self) -> None:
    self.home_id += 1
    self.home_pending = True
    self.calibrated = False
    self.origin = list(_IDENTITY)
    self.left.reset()
    self.right.reset()
    write_json(CONTROL_HOME_STATUS, {"id": self.home_id, "state": "running", "time": time.time()})
    print(f"B: move_to_home {self.home_id}", flush=True)

  def _calibrate(self, headset_pose) -> None:
    self.origin = _yaw_origin(headset_pose)
    self.calibrated = True
    self.left.reference = None
    self.right.reference = None
    print("A: Pico yaw calibrated; grip moves that side", flush=True)

  def _home_finished(self) -> bool:
    status = read_json(CONTROL_HOME_STATUS)
    if status is None:
      return False
    try:
      done = int(status.get("id", -1)) == self.home_id
    except (TypeError, ValueError):
      return False
    return done and status.get("state") == "done"

  def status(self) -> str:
    if self.home_pending:
      return f"B move_to_home {self.home_id}; waiting before A"
    if not self.calibrated:
      return "press A to calibrate Pico direction"
    return "hold a grip to record that side; release discards the motion, B returns home"


def _publish(session: _Session) -> None:
  left_frames = session.left.frames()
  right_frames = session.right.frames()
  payload = {
    "time": time.time(),
    "eef_names": list(_EEF_NAMES),
    "eef_poses": [
      [left_frames[frame], right_frames[frame]] for frame in range(PREVIEW_FRAMES)
    ],
    "time_s": [frame * CONTROL_DT for frame in range(PREVIEW_FRAMES)],
    "fps": 1.0 / CONTROL_DT,
    "pose_mode": "relative",
    "coordinate_frame": "default_eef",
    "quaternion_order": "wxyz",
    "calibrated": session.calibrated,
    "home_id": session.home_id,
    "grip": {
      "left_wrist": session.left.reference is not None,
      "right_wrist": session.right.reference is not None,
    },
    "ready": session.left.ready() and session.right.ready(),
  }
  write_json(PREVIEW_PATH, payload)


def _wait_for_service(xrt) -> None:
  print(f"python: {sys.executable}", flush=True)
  print("waiting for XRoboToolkit service...", flush=True)
  while True:
    try:
      xrt.init()
      print("XRoboToolkit service connected", flush=True)
      return
    except Exception as error:
      print(f"waiting for XRoboToolkit service: {error}", flush=True)
      time.sleep(0.5)


def _wait_for_pico(xrt) -> None:
  print("waiting for Pico...", flush=True)
  previous = None
  while True:
    stamp = int(xrt.get_time_stamp_ns())
    if stamp > 0 and previous is not None and stamp != previous:
      print(f"Pico connected, timestamp {stamp}", flush=True)
      return
    previous = stamp
    time.sleep(CONTROL_DT)


def main() -> int:
  xrt = None
  try:
    import xrobotoolkit_sdk as xrt
  except ImportError as error:
    print(
      f"pico: could not import xrobotoolkit_sdk with {sys.executable}: {error}",
      file=sys.stderr,
    )
    return 1
  session = _Session()
  try:
    _wait_for_service(xrt)
    _wait_for_pico(xrt)
    next_tick = time.monotonic()
    next_display = next_tick
    last_stamp = None
    while True:
      stamp = int(xrt.get_time_stamp_ns())
      sample_time = time.monotonic()
      if stamp > 0 and stamp != last_stamp:
        last_stamp = stamp
        session.buttons(xrt)
        if session.calibrated:
          session.left.update(
            session.frame(xrt.get_left_controller_pose()),
            float(xrt.get_left_grip()) > 0.5, sample_time,
          )
          session.right.update(
            session.frame(xrt.get_right_controller_pose()),
            float(xrt.get_right_grip()) > 0.5, sample_time,
          )
        _publish(session)
      if sample_time >= next_display:
        sys.stdout.write("\033[H\033[J" + _frame(xrt) + "\n" + session.status() + "\n")
        sys.stdout.flush()
        next_display = sample_time + 0.2
      next_tick += CONTROL_DT
      delay = next_tick - time.monotonic()
      if delay <= 0:
        next_tick += (int(-delay / CONTROL_DT) + 1) * CONTROL_DT
        delay = max(0.0, next_tick - time.monotonic())
      time.sleep(delay)
  except KeyboardInterrupt:
    return 0
  except Exception as error:
    print(f"pico: {error}", file=sys.stderr)
    return 1
  finally:
    if xrt is not None:
      try:
        xrt.close()
      except Exception:
        pass


if __name__ == "__main__":
  sys.exit(main())
