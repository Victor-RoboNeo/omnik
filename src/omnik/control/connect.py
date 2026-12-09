"""Connect to the robot named in a control config."""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from .bus import CONNECT_HOME_REQUEST, CONNECT_HOME_STATUS, read_json, write_json
from .terminal import XR_ENV, open_terminal, pids, xr_python

ROS_SETUP = "/opt/ros/humble/setup.bash"
DRIVER_SERVICE = "/astribot/driver_service"
COMMAND_SUFFIX = "/joint_space_command"
STATE_SUFFIX = "/joint_space_states"

# Longer names first so gripper parts are not swallowed by a shorter prefix.
_PARTS = (
  "astribot_gripper_left",
  "astribot_gripper_right",
  "astribot_arm_left",
  "astribot_arm_right",
  "astribot_torso",
  "astribot_head",
  "astribot_chassis",
)

# move_to_home writes every body part. Priority 1 matches the live controller
# and outranks a background holder at the SDK default of 2.
_CONTROL_PARTS = (
  "astribot_chassis",
  "astribot_torso",
  "astribot_head",
  "astribot_arm_left",
  "astribot_arm_right",
  "astribot_gripper_left",
  "astribot_gripper_right",
)

_connection = None


class RobotConnection:
  """Official robot client. Astribot T1 does not add a second state receiver."""

  def __init__(self, name: str, robot):
    self.name = name
    self.robot = robot

  def close(self) -> None:
    self.robot.shutdown()


def connected_robot() -> RobotConnection | None:
  return _connection


def _request_id() -> int:
  payload = read_json(CONNECT_HOME_REQUEST)
  if payload is None:
    return 0
  try:
    return int(payload["id"])
  except (KeyError, TypeError, ValueError):
    return 0


def request_home() -> int:
  """Ask the connect process to run move_to_home and return the request id."""
  home_id = _request_id() + 1
  write_json(CONNECT_HOME_REQUEST, {"id": home_id})
  return home_id


def wait_for_home(home_id: int, timeout: float = 180.0) -> None:
  """Block until connect reports move_to_home finished for this request."""
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    status = read_json(CONNECT_HOME_STATUS)
    if status is not None and status.get("state") == "done":
      try:
        if int(status.get("id", -1)) == home_id:
          return
      except (TypeError, ValueError):
        pass
    time.sleep(0.05)
  raise TimeoutError(
    "move_to_home did not finish; restart the connect terminal and try again"
  )


def _finish_home(home_id: int) -> None:
  write_json(
    CONNECT_HOME_STATUS,
    {"id": home_id, "state": "done", "time": time.time()},
  )


def launch_connect(config: Path) -> None:
  """Open one terminal and connect there with the XR-Robotics conda env."""
  config = config.expanduser().resolve()
  if not config.is_file():
    raise FileNotFoundError(f"config not found: {config}")
  if pids("omnik.control.connect"):
    print("connect to Robot is already running")
    return
  src = Path(__file__).resolve().parents[2]
  command = "\n".join(
    [
      f"export PYTHONPATH={shlex.quote(str(src))}",
      f"{shlex.quote(str(xr_python()))} -m omnik.control.connect {shlex.quote(str(config))}",
    ]
  )
  open_terminal("connect to Robot", command)
  print(f"opened connect to Robot (conda {XR_ENV})")


def connect_robot(config: Path) -> RobotConnection:
  """Read the robot model, set the ROS domain, and connect."""
  global _connection
  robot = _robot_config(_load_config(config))
  name = robot["name"]
  _apply_ros_domain(robot)
  neutral = _neutral_joints(robot)
  if _connection is not None:
    _connection.close()
    _connection = None
  if name == "astribot_t1":
    connection = _connect_astribot_t1(neutral)
  else:
    raise ValueError(f"unsupported robot: {name}")
  _connection = connection
  print(f"connected: {name}")
  return connection


def _load_config(path: Path) -> dict:
  path = path.expanduser()
  if not path.is_file():
    raise FileNotFoundError(f"config not found: {path}")
  payload = json.loads(path.read_text())
  if not isinstance(payload, dict):
    raise ValueError(f"config must be a JSON object: {path}")
  return payload


def _robot_config(payload: dict) -> dict:
  robot = payload.get("robot")
  if not isinstance(robot, dict):
    raise ValueError("config robot must be an object")
  name = robot.get("name")
  if not isinstance(name, str) or not name:
    raise ValueError("config robot.name is required")
  return robot


def _apply_ros_domain(robot: dict) -> None:
  if "ros_domain" not in robot or robot["ros_domain"] is None:
    return
  domain = robot["ros_domain"]
  if isinstance(domain, bool) or not isinstance(domain, int) or not 0 <= domain <= 232:
    raise ValueError(f"ros_domain must be an integer from 0 to 232, got {domain!r}")
  # ROS 2 reads this when the first node starts. Set it before ros2 and the SDK.
  os.environ["ROS_DOMAIN_ID"] = str(domain)
  print(f"ROS_DOMAIN_ID={domain}")


def _neutral_joints(robot: dict) -> dict[str, float] | None:
  if "neutral_joints" not in robot or robot["neutral_joints"] is None:
    return None
  raw = robot["neutral_joints"]
  if not isinstance(raw, dict) or not raw:
    raise ValueError("neutral_joints must be a non-empty object")
  joints: dict[str, float] = {}
  for name, value in raw.items():
    if (
      not isinstance(name, str)
      or isinstance(value, bool)
      or not isinstance(value, (int, float))
    ):
      raise ValueError(f"invalid neutral joint: {name}")
    number = float(value)
    if not math.isfinite(number):
      raise ValueError(f"neutral joint is not finite: {name}")
    joints[name] = number
  return joints


def _parts(joints: dict[str, float]) -> list[str]:
  found: list[str] = []
  for name in joints:
    for part in _PARTS:
      if name == part or name.startswith(part + "_"):
        if part not in found:
          found.append(part)
        break
    else:
      raise ValueError(f"neutral joint does not belong to a known body part: {name}")
  return found


def _ros2(*args: str) -> str:
  command = "source " + shlex.quote(ROS_SETUP) + " && ros2 " + " ".join(
    shlex.quote(arg) for arg in args
  )
  try:
    completed = subprocess.run(
      ["bash", "-lc", command],
      check=False,
      capture_output=True,
      text=True,
      env=os.environ.copy(),
      timeout=20,
    )
  except subprocess.TimeoutExpired as error:
    raise RuntimeError(f"ros2 {' '.join(args)} timed out") from error
  if completed.returncode != 0:
    detail = (completed.stderr or completed.stdout).strip()
    raise RuntimeError(f"ros2 {' '.join(args)} failed: {detail}")
  return completed.stdout


def _topic_counts(info: str) -> tuple[int, int]:
  publishers = subscribers = None
  for line in info.splitlines():
    if line.startswith("Publisher count:"):
      publishers = int(line.split(":", 1)[1])
    elif line.startswith("Subscription count:"):
      subscribers = int(line.split(":", 1)[1])
  if publishers is None or subscribers is None:
    raise RuntimeError(f"unrecognized topic info:\n{info}")
  return publishers, subscribers


def _require_astribot_interfaces(parts: list[str]) -> None:
  services = {line.strip() for line in _ros2("service", "list").splitlines() if line.strip()}
  if DRIVER_SERVICE not in services:
    raise RuntimeError(f"missing driver service: {DRIVER_SERVICE}")
  print(f"driver service: {DRIVER_SERVICE}")
  for part in parts:
    command = f"/{part}{COMMAND_SUFFIX}"
    state = f"/{part}{STATE_SUFFIX}"
    _publishers, subscribers = _topic_counts(_ros2("topic", "info", command))
    if subscribers < 1:
      raise RuntimeError(f"set_joints_position topic has no subscriber: {command}")
    publishers, _subscribers = _topic_counts(_ros2("topic", "info", state))
    if publishers < 1:
      raise RuntimeError(f"get_current_joints_position topic has no publisher: {state}")
    print(f"set_joints_position topic: {command}")
    print(f"get_current_joints_position topic: {state}")


def _acquire_control(robot) -> None:
  """Hold the whole-body lease before a motion command."""
  result = robot.acquire_control(objects=list(_CONTROL_PARTS), priority=1)
  print(f"control: {result}", flush=True)
  if not isinstance(result, dict) or result.get("granted") is not True:
    raise RuntimeError(f"control was not granted: {result}")


def _read_joints(robot) -> None:
  names = list(robot.whole_body_names)
  values = robot.get_current_joints_position()
  if len(values) != len(names):
    raise RuntimeError(
      f"joint read length {len(values)} does not match {len(names)} body parts"
    )
  print("current joints:")
  for name, row in zip(names, values, strict=True):
    numbers = [float(item) for item in row]
    if not numbers or any(not math.isfinite(item) for item in numbers):
      raise RuntimeError(f"invalid joint sample for {name}: {row}")
    rendered = ", ".join(f"{item:.4f}" for item in numbers)
    print(f"  {name}: {rendered}")


def _connect_astribot_t1(neutral: dict[str, float] | None) -> RobotConnection:
  parts = _parts(neutral) if neutral is not None else [
    "astribot_torso",
    "astribot_head",
    "astribot_arm_left",
    "astribot_arm_right",
    "astribot_gripper_left",
    "astribot_gripper_right",
  ]
  _require_astribot_interfaces(parts)
  # The SDK reads ROBOT_TYPE when the client is constructed. T1 is not the default.
  os.environ["ROBOT_TYPE"] = "T1"
  try:
    from astribot_sdk import Astribot
  except ImportError as error:
    raise RuntimeError(
      f"could not import astribot_sdk with {sys.executable}: {error}"
    ) from error
  robot = Astribot(node_name="omnik_control")
  try:
    # The SDK client already subscribes to joint state. T1 needs no second receiver.
    _acquire_control(robot)
    _read_joints(robot)
    if neutral is not None:
      print("move_to_home")
      print(robot.move_to_home())
    _finish_home(_request_id())
  except Exception as error:
    robot.shutdown()
    if isinstance(error, (OSError, ValueError, RuntimeError)):
      raise
    raise RuntimeError(str(error)) from error
  return RobotConnection("astribot_t1", robot)


def main(argv: list[str] | None = None) -> int:
  args = list(sys.argv[1:] if argv is None else argv)
  if len(args) != 1:
    print("usage: python -m omnik.control.connect CONFIG", file=sys.stderr)
    return 2
  print(f"python: {sys.executable}", flush=True)
  connection = None
  try:
    connection = connect_robot(Path(args[0]))
    print("Robot session is running in this terminal. Ctrl-C to release.")
    done = _request_id()
    while True:
      current = _request_id()
      if current != done:
        _acquire_control(connection.robot)
        print("move_to_home")
        print(connection.robot.move_to_home())
        _finish_home(current)
        done = current
      time.sleep(0.05)
  except KeyboardInterrupt:
    print()
    return 0
  finally:
    if connection is not None:
      connection.close()


if __name__ == "__main__":
  sys.exit(main())
