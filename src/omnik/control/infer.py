"""Live omnik inference from UMI end-effector deltas and measured robot state.

Run with the omnik venv: python -m omnik.control.infer CONFIG
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")

import numpy as np
import torch

from omnik.ik_gen.kinematics import RobotModel, rotation, wxyz
from omnik.omni_ik.data.data import action_dof_indices
from omnik.omni_ik.data.trajectory import encode_eef_targets, trajectory_window
from omnik.omni_ik.policy.policy import load_inverse_policy

from .bus import (
  CONTROL_DT,
  CONTROL_HOME_STATUS,
  PREVIEW_FRAMES,
  PREVIEW_PATH,
  STATE_MAX_AGE_S,
  write_json,
)
from .terminal import omnik_python, open_terminal, pids, xr_python

_PART_JOINTS = {
  "astribot_chassis": [
    "astribot_chassis_x",
    "astribot_chassis_y",
    "astribot_chassis_zrot",
  ],
  "astribot_torso": [f"astribot_torso_joint_{index}" for index in range(1, 5)],
  "astribot_arm_left": [f"astribot_arm_left_joint_{index}" for index in range(1, 8)],
  "astribot_gripper_left": ["astribot_gripper_left_joint_L1"],
  "astribot_arm_right": [f"astribot_arm_right_joint_{index}" for index in range(1, 8)],
  "astribot_gripper_right": ["astribot_gripper_right_joint_L1"],
  "astribot_head": ["astribot_head_joint_1", "astribot_head_joint_2"],
}

_SEND_PARTS = {
  "astribot_torso": [f"astribot_torso_joint_{index}" for index in range(1, 5)],
  "astribot_arm_left": [f"astribot_arm_left_joint_{index}" for index in range(1, 8)],
  "astribot_arm_right": [f"astribot_arm_right_joint_{index}" for index in range(1, 8)],
}

_GRIP_ARM = {
  "left_wrist": "astribot_arm_left",
  "right_wrist": "astribot_arm_right",
}

_READER = """
import json, os, sys, threading, time
os.environ["ROBOT_TYPE"] = "T1"
from astribot_sdk import Astribot
bot = Astribot(node_name="omnik_infer_state")
parts = ["astribot_torso", "astribot_arm_left", "astribot_arm_right"]
home_parts = [
    "astribot_chassis",
    "astribot_torso",
    "astribot_arm_left",
    "astribot_gripper_left",
    "astribot_arm_right",
    "astribot_gripper_right",
    "astribot_head",
]
control = bot.acquire_control(objects=parts, priority=0)
print(json.dumps({"control": control}), flush=True)
if not isinstance(control, dict) or control.get("granted") is not True:
    sys.exit("control was not granted for torso and both arms")
period = 1 / 30
lock = threading.Lock()
wake = threading.Event()
closed = threading.Event()
latest_command = None
pending_home = None
blocked = False

def receive():
    global latest_command, pending_home, blocked
    try:
        for line in sys.stdin:
            command = json.loads(line)
            with lock:
                if command.get("op") == "home":
                    blocked = True
                    latest_command = None
                    pending_home = command
                    wake.set()
                elif not blocked:
                    latest_command = command
    finally:
        closed.set()
        wake.set()

threading.Thread(target=receive, daemon=True).start()
next_tick = time.monotonic()
send_ms = 0.0
send_count = 0
try:
    while not closed.is_set():
        wake.wait(max(0.0, next_tick - time.monotonic()))
        wake.clear()
        if closed.is_set():
            break
        with lock:
            home = pending_home
            pending_home = None
        if home is not None:
            print(json.dumps({"home": "running", "id": home["id"]}), flush=True)
            state = "done"
            try:
                lease = bot.acquire_control(objects=home_parts, priority=0)
                if not isinstance(lease, dict) or lease.get("granted") is not True:
                    raise RuntimeError("control was not granted for whole-body home")
                result = bot.move_to_home()
            except Exception as error:
                state, result = "error", str(error)
            with lock:
                latest_command = None
                blocked = state != "done" or pending_home is not None
            print(json.dumps({"home": state, "id": home["id"], "result": str(result)}), flush=True)
            next_tick = time.monotonic()
        now = time.monotonic()
        if now + 1e-4 < next_tick:
            continue
        with lock:
            command = None if blocked else latest_command
            latest_command = None
        if command is not None:
            started = time.perf_counter()
            try:
                bot.set_joints_position(
                    command["names"], command["position"],
                    control_way="direct", use_wbc=False, dt=period,
                )
                send_count += 1
            except Exception as error:
                print(json.dumps({"command_error": str(error)}), flush=True)
            send_ms = (time.perf_counter() - started) * 1000
        payload = {
            "time": time.time(),
            "names": list(bot.whole_body_names),
            "position": bot.get_current_joints_position(),
            "velocity": bot.get_current_joints_velocity(),
            "sdk_send_ms": send_ms,
            "sdk_send_count": send_count,
        }
        print(json.dumps(payload), flush=True)
        next_tick += period
        if next_tick < time.monotonic():
            next_tick = time.monotonic() + period
except KeyboardInterrupt:
    pass
finally:
    bot.shutdown()
"""


def launch_infer(config: Path) -> None:
  """Open one terminal and run inference with the omnik virtualenv."""
  config = config.expanduser().resolve()
  if not config.is_file():
    raise FileNotFoundError(f"config not found: {config}")
  if pids("omnik.control.infer"):
    print("omnik infer is already running")
    return
  src = Path(__file__).resolve().parents[2]
  command = "\n".join(
    [
      f"export PYTHONPATH={shlex.quote(str(src))}",
      f"{shlex.quote(str(omnik_python()))} -m omnik.control.infer {shlex.quote(str(config))}",
    ]
  )
  open_terminal("omnik infer", command, runtime="omnik")
  print(f"opened omnik infer ({omnik_python()})")


def _load_config(path: Path) -> dict:
  payload = json.loads(path.expanduser().read_text())
  if not isinstance(payload, dict) or not isinstance(payload.get("robot"), dict):
    raise ValueError("config robot must be an object")
  return payload


def _model_path(config_path: Path, raw: str, key: str = "model_path") -> Path:
  path = Path(raw).expanduser()
  if path.is_file():
    return path.resolve()
  repo = Path(__file__).resolve().parents[3]
  for base in (config_path.parent, repo, repo.parent):
    candidate = (base / raw).resolve()
    if candidate.is_file():
      return candidate
  raise FileNotFoundError(f"{key} not found: {raw}")


def _policy_path(config_path: Path, payload: dict) -> Path:
  raw = payload.get("policy_path")
  if not isinstance(raw, str) or not raw:
    raise ValueError("config policy_path must be the trained policy checkpoint")
  path = _model_path(config_path, raw, "policy_path")
  if path.suffix.lower() in {".xml", ".urdf"}:
    raise ValueError("policy_path must be the trained policy checkpoint, not the MJCF")
  return path


def _robot(config_path: Path, robot_config: dict) -> RobotModel:
  if "model_path" not in robot_config:
    raise ValueError("config robot.model_path is required")
  model = _model_path(config_path, robot_config["model_path"])
  active = robot_config.get("active_joints")
  if not isinstance(active, list) or not active or len(set(active)) != len(active):
    raise ValueError("config robot.active_joints must be distinct joint names")
  neutral = robot_config.get("neutral_joints") or {}
  if not isinstance(neutral, dict):
    raise ValueError("neutral_joints must be an object")
  missing = [name for name in active if name not in neutral]
  if missing:
    raise ValueError(f"active_joints missing neutral values: {missing}")
  return RobotModel(
    {
      "model_path": str(model),
      "neutral_joints": {name: float(neutral[name]) for name in active},
      "active_joints": list(active),
      "end_effectors": {
        "left_wrist": {"site": "arm_left_tool"},
        "right_wrist": {"site": "arm_right_tool"},
      },
      "collision_check": False,
    }
  )


class _RobotFeed:
  def __init__(self, domain: int | None):
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONPATH", None)
    env["PATH"] = f"{xr_python().parent}:{env.get('PATH', '')}"
    env["ROBOT_TYPE"] = "T1"
    if domain is not None:
      env["ROS_DOMAIN_ID"] = str(domain)
    self.proc = subprocess.Popen(
      [str(xr_python()), "-c", _READER],
      env=env,
      stdin=subprocess.PIPE,
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
    )
    self.latest = None
    self.control_error = None
    self.home_done_id = None
    self._home_pending = None
    self._home_error = None
    self._lock = threading.Lock()
    threading.Thread(target=self._read, daemon=True).start()

  def _read(self) -> None:
    assert self.proc.stdout is not None
    for line in self.proc.stdout:
      text = line.strip()
      if not text.startswith("{"):
        print(text, flush=True)
        continue
      try:
        payload = json.loads(text)
      except json.JSONDecodeError:
        print(text, flush=True)
        continue
      if payload.get("home") == "error":
        message = str(payload.get("result", "move_to_home failed"))
        with self._lock:
          self._home_error = message
        write_json(CONTROL_HOME_STATUS, {
          "id": payload.get("id"), "state": "error", "error": message, "time": time.time(),
        })
        print(f"move_to_home failed: {message}", flush=True)
        continue
      if payload.get("home") == "done":
        print(text, flush=True)
        try:
          home_id = int(payload["id"])
        except (KeyError, TypeError, ValueError):
          continue
        write_json(CONTROL_HOME_STATUS, {"id": home_id, "state": "done", "time": time.time()})
        with self._lock:
          self.home_done_id = home_id
          if self._home_pending == home_id:
            self._home_pending = None
        continue
      if "position" not in payload or "time" not in payload:
        print(text, flush=True)
        control = payload.get("control")
        if isinstance(control, dict) and control.get("granted") is not True:
          with self._lock:
            self.control_error = "robot control was not granted"
        continue
      with self._lock:
        self.latest = payload

  def _alive(self) -> None:
    with self._lock:
      control_error = self.control_error
    if control_error is not None:
      raise RuntimeError(control_error)
    if self.proc.poll() is not None:
      raise RuntimeError("real-robot reader exited")

  def wait(self, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    while True:
      self._alive()
      sample = self.fresh()
      if sample is not None:
        return sample
      if time.monotonic() >= deadline:
        raise TimeoutError("timed out waiting for a fresh real-robot state")
      time.sleep(0.001)

  def fresh(self) -> dict | None:
    """Return the newest sample, or None when it is missing or older than two ticks."""
    self._alive()
    with self._lock:
      payload = self.latest
    if payload is None:
      return None
    age = time.time() - float(payload["time"])
    if age > STATE_MAX_AGE_S:
      return None
    return payload

  def send(self, command: dict[str, float]) -> None:
    with self._lock:
      if self._home_pending is not None:
        return
    names, position = [], []
    for part, joints in _SEND_PARTS.items():
      if any(joint not in command for joint in joints):
        continue
      names.append(part)
      position.append([command[joint] for joint in joints])
    if not names:
      raise ValueError("command has none of the configured active arm and torso joints")
    self._alive()
    assert self.proc.stdin is not None
    self.proc.stdin.write(json.dumps({"names": names, "position": position}) + "\n")
    self.proc.stdin.flush()

  def request_home(self, home_id: int) -> None:
    self._alive()
    with self._lock:
      self._home_pending = home_id
      self._home_error = None
      self.home_done_id = None
    assert self.proc.stdin is not None
    self.proc.stdin.write(json.dumps({"op": "home", "id": home_id}) + "\n")
    self.proc.stdin.flush()

  def finished_home(self) -> int | None:
    with self._lock:
      if self._home_error is not None:
        raise RuntimeError(f"move_to_home failed: {self._home_error}")
      return self.home_done_id

  def close(self) -> None:
    if self.proc.poll() is None:
      self.proc.terminate()


def _measured(robot: RobotModel, sample: dict) -> tuple[np.ndarray, np.ndarray]:
  qpos = robot.neutral.copy()
  qvel = np.zeros(robot.model.nv, dtype=float)
  names = [str(name) for name in sample["names"]]
  positions = sample["position"]
  velocities = sample["velocity"]
  if len(names) != len(positions) or len(names) != len(velocities):
    raise RuntimeError("real-robot sample lengths do not match")
  for name, position, velocity in zip(names, positions, velocities, strict=True):
    joints = [joint for joint in _PART_JOINTS.get(name, []) if joint in robot.scalar]
    if len(joints) != len(position) or len(joints) != len(velocity):
      print(
        f"skip {name}: model has {len(joints)} joints, robot sent {len(position)}",
        flush=True,
      )
      continue
    for joint, pos, vel in zip(joints, position, velocity, strict=True):
      _, qadr, dadr = robot.scalar[joint]
      qpos[qadr] = float(pos)
      qvel[dadr] = float(vel)
  return qpos, qvel


def _delta(line: str | dict, eef_names: list[str]) -> dict:
  payload = json.loads(line) if isinstance(line, str) else line
  if not isinstance(payload, dict):
    raise ValueError("UMI delta must be a JSON object")
  if "eef_poses" in payload:
    names = [str(name) for name in payload.get("eef_names", eef_names)]
    poses = np.asarray(payload["eef_poses"], dtype=float)
    if poses.ndim == 2:
      poses = poses[None, :, :]
  else:
    names = list(eef_names)
    rows = []
    for name in names:
      if name not in payload:
        rows.append([np.nan] * 7)
      else:
        rows.append(payload[name])
    poses = np.asarray(rows, dtype=float)[None, :, :]
  if poses.ndim != 3 or poses.shape[1:] != (len(names), 7) or not len(poses):
    raise ValueError("eef_poses must be [T,E,7] or [E,7] xyz+wxyz")
  if "time_s" in payload:
    time_s = np.asarray(payload["time_s"], dtype=float)
  elif "fps" in payload:
    time_s = np.arange(len(poses), dtype=float) / float(payload["fps"])
  else:
    raise ValueError("UMI preview must include time_s or fps")
  if time_s.shape != (len(poses),) or not np.isfinite(time_s).all():
    raise ValueError("time_s must be a finite timestamp per preview frame")
  if len(poses) > 1 and not np.allclose(np.diff(time_s), CONTROL_DT, rtol=1e-4, atol=1e-6):
    raise ValueError("preview frames must be spaced by 1/30 s")
  result = {
    "eef_names": np.asarray(names, dtype=str),
    "eef_poses": poses,
    "time_s": time_s,
    "fps": np.asarray(payload.get("fps", 1.0 / CONTROL_DT)),
    "time": float(payload.get("time", time.time())),
  }
  for key in ("pose_mode", "coordinate_frame", "quaternion_order"):
    if key in payload:
      result[key] = np.asarray(payload[key])
  result["calibrated"] = bool(payload.get("calibrated", False))
  try:
    result["home_id"] = int(payload.get("home_id", 0))
  except (TypeError, ValueError) as error:
    raise ValueError("home_id must be an integer") from error
  grip = payload.get("grip") if isinstance(payload.get("grip"), dict) else {}
  result["grip"] = {name: bool(grip.get(name, False)) for name in eef_names}
  result["ready"] = bool(payload.get("ready", False))
  return result


def _convention(delta: dict, key: str) -> str | None:
  if key not in delta:
    return None
  value = np.asarray(delta[key])
  if value.ndim != 0:
    raise ValueError(f"{key} must be a scalar string")
  item = value.item()
  return item.decode() if isinstance(item, bytes) else str(item)


def _pose_convention(delta: dict) -> str:
  """Return relative or absolute. Relative is a default-tool offset; absolute is world."""
  order = _convention(delta, "quaternion_order") or "wxyz"
  if order != "wxyz":
    raise ValueError("quaternion_order must be 'wxyz'; convert the input explicitly")
  frame = _convention(delta, "coordinate_frame") or "default_eef"
  if frame not in ("world", "default_eef"):
    raise ValueError("coordinate_frame must be 'world' or 'default_eef'")
  mode = _convention(delta, "pose_mode")
  if mode is None:
    mode = "absolute" if frame == "world" else "relative"
  if mode not in ("relative", "absolute"):
    raise ValueError("pose_mode must be 'relative' or 'absolute'")
  expected = "default_eef" if mode == "relative" else "world"
  if frame != expected:
    raise ValueError(f"pose_mode={mode!r} requires coordinate_frame={expected!r}")
  return mode


def _world_frames(robot: RobotModel, delta: dict) -> np.ndarray:
  mode = _pose_convention(delta)
  names = [str(name) for name in delta["eef_names"]]
  poses = np.asarray(delta["eef_poses"], dtype=float)
  if mode == "absolute":
    world = np.full((len(poses), len(robot.eef_names), 7), np.nan)
    for column, name in enumerate(names):
      world[:, list(robot.eef_names).index(name)] = poses[:, column]
    return world
  return np.stack([
    _world_target(robot, names, poses[index]) for index in range(len(poses))
  ])


# Grip translation is in the yaw-aligned stage frame: +X right, +Y up, +Z back.
# Robot world is +X forward, +Y left, +Z up. Add that vector in world, not in
# the current tool frame, so a pitched arm cannot turn forward motion into lift.
_STAGE_TO_WORLD = np.array([
  [0.0, 0.0, -1.0],
  [-1.0, 0.0, 0.0],
  [0.0, 1.0, 0.0],
])
_CONTROLLER_TO_TOOL_QUAT = np.array([0.0, 0.0, 0.7071067811865476, 0.7071067811865476])


def _apply_tool_delta(anchor: np.ndarray, local: np.ndarray) -> np.ndarray:
  """Move the gripped end effector by the stage-frame controller delta."""
  local = np.asarray(local, dtype=float).copy()
  anchor_rotation = rotation(anchor[3:])
  target = np.array(anchor, dtype=float)
  if np.isfinite(local[:3]).all():
    target[:3] = anchor[:3] + _STAGE_TO_WORLD @ local[:3]
  if np.isfinite(local[3:]).all():
    change = rotation(_CONTROLLER_TO_TOOL_QUAT)
    # Conjugate so a still grip, whose relative rotation is identity, stays identity.
    local[3:] = wxyz(change * rotation(local[3:]) * change.inv())
    target[3:] = wxyz(anchor_rotation * rotation(local[3:]))
  return target


def _grip_world(
  robot: RobotModel,
  qpos: np.ndarray,
  names: list[str],
  poses: np.ndarray,
  grip: dict[str, bool],
  held: dict[str, np.ndarray],
) -> np.ndarray:
  """Apply a held grip's relative motion to the end effector captured at the press.

  A released side keeps the measured end effector and stores no offset.
  """
  measured = robot.fk(qpos)
  indexes = {name: list(robot.eef_names).index(name) for name in names}
  for name in list(held):
    if not grip.get(name, False):
      held.pop(name, None)
  for name, index in indexes.items():
    if grip.get(name, False) and name not in held:
      held[name] = measured[index].copy()
  world = np.repeat(measured[None, :, :], len(poses), axis=0)
  for column, name in enumerate(names):
    if not grip.get(name, False):
      continue
    index = indexes[name]
    for frame in range(len(poses)):
      world[frame, index] = _apply_tool_delta(held[name], poses[frame, column])
  return world


def _world_target(robot: RobotModel, names: list[str], poses: np.ndarray) -> np.ndarray:
  """UMI relative delta about FK(neutral): translation in the tool frame, rotation on the right."""
  default = robot.fk(robot.neutral)
  target = np.full((len(robot.eef_names), 7), np.nan)
  for column, name in enumerate(names):
    index = list(robot.eef_names).index(name)
    local = poses[column]
    anchor = default[index]
    anchor_rotation = rotation(anchor[3:])
    if np.isfinite(local[:3]).all():
      target[index, :3] = anchor[:3] + anchor_rotation.apply(local[:3])
    if np.isfinite(local[3:]).all():
      target[index, 3:] = wxyz(anchor_rotation * rotation(local[3:]))
  return target


class _ActivePolicy:
  """Predict only config-active goals from the complete measured robot state."""

  def __init__(self, robot: RobotModel, checkpoint: Path, device: str, neutral_joints: dict):
    self.robot = robot
    self.joints = list(robot.active_names)
    if not isinstance(neutral_joints, dict):
      raise ValueError("neutral_joints must be an object")
    unknown = [name for name in neutral_joints if name not in robot.scalar]
    if unknown:
      raise ValueError(f"neutral_joints references unknown joints: {unknown}")
    self._default_joints = {name: float(value) for name, value in neutral_joints.items()}
    policy, _saved = load_inverse_policy(checkpoint, device=device)
    spec = policy.spec
    nv = int(spec["nv"])
    if nv != robot.model.nv:
      raise ValueError("policy state width differs from the configured robot")
    configured_dofs = np.asarray(robot.active_dofs, dtype=int).tolist()
    if (action_dof_indices(spec, nv) != configured_dofs
        or int(spec.get("action_dim", nv)) != len(self.joints)
        or len(configured_dofs) != len(self.joints)):
      raise ValueError("policy output dimensions/order differ from config active_joints")
    if list(spec.get("eef_names", robot.eef_names)) != list(robot.eef_names):
      raise ValueError("policy EEF order differs from left_wrist, right_wrist")
    self.policy = policy
    self.action_chunk = int(spec.get("action_chunk", 1))
    self.device = torch.device(device)
    self.dt = CONTROL_DT
    self.window_length = int(spec["trajectory_length"])
    if self.window_length != PREVIEW_FRAMES:
      raise ValueError(
        f"policy preview is {self.window_length} frames; live control requires {PREVIEW_FRAMES}"
      )
    self.history_length = int(spec["history_length"])
    self.scale = np.asarray(spec["action_scale"], dtype=float)
    self.offset = np.asarray(spec["action_offset"], dtype=float)
    if self.scale.shape != (len(self.joints),) or self.offset.shape != (len(self.joints),):
      raise ValueError("policy action scale/offset must match the active joints")
    self._history = None
    self._grip_pose: dict[str, np.ndarray] = {}
    with torch.inference_mode():
      history = torch.zeros((1, self.history_length, 2 * nv), device=self.device)
      target = np.repeat(robot.fk(robot.neutral)[None], self.window_length, axis=0)
      trajectory = torch.as_tensor(encode_eef_targets(target)[None], device=self.device)
      mask = torch.ones((1, self.window_length), device=self.device)
      for _ in range(3):
        self.policy(history, trajectory=trajectory, trajectory_mask=mask)
      if self.device.type == "cuda":
        torch.cuda.synchronize(self.device)

  def reset(self) -> None:
    self._history = None
    self._grip_pose = {}

  def _state(self, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
    """Active joints use the measurement. Other joints use their default, or 0."""
    measured = np.asarray(qpos, dtype=float)
    speed = np.asarray(qvel, dtype=float)
    if measured.shape != (self.robot.model.nq,) or speed.shape != (self.robot.model.nv,):
      raise ValueError("measured full robot state is not finite or has the wrong width")
    pose = np.array(self.robot.neutral, dtype=float)
    active = set(self.joints)
    for name, (_joint, qadr, _dadr) in self.robot.scalar.items():
      if name in active:
        continue
      pose[qadr] = self._default_joints[name] if name in self._default_joints else 0.0
    pose[self.robot.active_qpos] = measured[self.robot.active_qpos]
    chart = self.robot.difference(self.robot.neutral, pose)
    velocity = np.zeros(self.robot.model.nv, dtype=float)
    velocity[self.robot.active_dofs] = speed[self.robot.active_dofs]
    if not np.isfinite(chart).all() or not np.isfinite(velocity).all():
      raise ValueError("measured full robot state is not finite or has the wrong width")
    return np.concatenate([chart, velocity])

  @torch.no_grad()
  def step(self, delta: dict, qpos: np.ndarray, qvel: np.ndarray) -> dict[str, float]:
    names = [str(name) for name in delta["eef_names"]]
    poses = np.asarray(delta["eef_poses"], dtype=float)
    time_s = np.asarray(delta["time_s"], dtype=float)
    if poses.shape[0] != self.window_length or time_s.shape != (self.window_length,):
      raise ValueError(f"live preview must contain {self.window_length} timed frames")
    if not np.allclose(np.diff(time_s), self.dt, rtol=1e-4, atol=1e-6):
      raise ValueError("preview time_s must advance by 1/30 s")
    for name in self.robot.eef_names:
      if name not in names:
        raise ValueError(f"UMI preview is missing {name}")
    if "grip" in delta:
      world = _grip_world(
        self.robot, qpos, names, poses, delta["grip"], self._grip_pose,
      )
    else:
      world = _world_frames(self.robot, delta)
    targets = encode_eef_targets(world)
    window, valid = trajectory_window(targets, 0, self.window_length)
    if not np.array_equal(valid, np.ones(self.window_length, dtype=np.float32)):
      raise ValueError("preview mask must be fully valid for every future frame")
    state = torch.as_tensor(self._state(qpos, qvel), dtype=torch.float32, device=self.device)
    if self._history is None:
      history = state[None].repeat(self.history_length, 1)
    else:
      history = torch.cat([self._history[1:], state[None]], dim=0)
    self._history = history
    goal = self._chart(self._raw(history, window, valid))
    held = np.repeat(self.robot.fk(qpos)[None], self.window_length, axis=0)
    held_window, held_valid = trajectory_window(
      encode_eef_targets(held), 0, self.window_length,
    )
    baseline = self._chart(self._raw(history, held_window, held_valid))
    command = {}
    for index, name in enumerate(self.joints):
      _, qadr, _dadr = self.robot.scalar[name]
      command[name] = float(qpos[qadr] + goal[index] - baseline[index])
    return command

  def _raw(self, history: torch.Tensor, window: np.ndarray, valid: np.ndarray) -> np.ndarray:
    action = self.policy(
      history[None],
      trajectory=torch.as_tensor(window[None], dtype=torch.float32, device=self.device),
      trajectory_mask=torch.as_tensor(valid[None], dtype=torch.float32, device=self.device),
    )
    raw = action.detach().float().cpu().numpy()
    expected = ((1, len(self.joints)) if self.action_chunk == 1
                else (1, self.action_chunk, len(self.joints)))
    if raw.shape != expected or not np.isfinite(raw).all():
      raise ValueError("policy must return a finite active-joint command")
    # Live teleop replans at every control tick and executes the nearest goal.
    return raw[0] if self.action_chunk == 1 else raw[0, 0]

  def _chart(self, raw: np.ndarray) -> np.ndarray:
    return raw.astype(float) * self.scale + self.offset


class _PreviewFeed:
  """Read the 5-frame Pico preview written by omnik.control.pico."""

  def __init__(self, eef_names: list[str]):
    self.eef_names = eef_names

  def latest(self) -> dict | None:
    if not PREVIEW_PATH.is_file():
      return None
    try:
      payload = json.loads(PREVIEW_PATH.read_text())
      delta = _delta(payload, self.eef_names)
    except (OSError, json.JSONDecodeError, ValueError):
      return None
    age = time.time() - float(delta["time"])
    if age > STATE_MAX_AGE_S:
      return None
    return delta


def _runtime_device(requested: object) -> str:
  """Use CUDA only when a kernel actually runs. Mismatched GPU images fall back to CPU."""
  if isinstance(requested, str) and requested:
    return requested
  if not torch.cuda.is_available():
    return "cpu"
  try:
    probe = torch.zeros(1, device="cuda") + 1
    torch.cuda.synchronize()
    if not torch.isfinite(probe).all():
      raise RuntimeError("cuda probe was not finite")
  except RuntimeError as error:
    print(f"cuda kernel is unavailable ({error}); using cpu", flush=True)
    return "cpu"
  return "cuda"


def _command_for_grips(
  command: dict[str, float],
  measured: dict[str, float],
  grip: dict[str, bool],
) -> dict[str, float] | None:
  """Keep a released arm at its measured joints. Send nothing when neither grip is held."""
  if not any(grip.values()):
    return None
  output = dict(command)
  for wrist, part in _GRIP_ARM.items():
    if grip.get(wrist):
      continue
    for joint in _PART_JOINTS[part]:
      if joint in measured:
        output[joint] = measured[joint]
  return output


def _print_output(command: dict[str, float]) -> None:
  text = " ".join(f"{name}={value:.4f}" for name, value in command.items())
  print("qpos_command " + text, flush=True)
  print(json.dumps({"active_joints": list(command), "qpos_command": command}), flush=True)


def main(argv: list[str] | None = None) -> int:
  args = list(sys.argv[1:] if argv is None else argv)
  if len(args) != 1:
    print("usage: python -m omnik.control.infer CONFIG", file=sys.stderr)
    return 2
  config_path = Path(args[0])
  payload = _load_config(config_path)
  robot_config = payload["robot"]
  policy = _policy_path(config_path, payload)
  robot = _robot(config_path, robot_config)
  torch.set_num_threads(int(payload.get("torch_threads", 1)))
  device = _runtime_device(payload.get("device"))
  controller = _ActivePolicy(robot, policy, device, robot_config.get("neutral_joints") or {})
  print(f"python: {sys.executable}", flush=True)
  print(f"policy: {policy}", flush=True)
  print(f"active joints: {len(controller.joints)}", flush=True)
  print(f"device: {device}", flush=True)
  print("inference rate: 30 Hz", flush=True)
  domain = robot_config.get("ros_domain")
  feed = _RobotFeed(domain if isinstance(domain, int) else None)
  previews = _PreviewFeed(list(robot.eef_names))
  try:
    print("waiting for the real robot...", flush=True)
    feed.wait()
    print("real robot state is available", flush=True)
    print(f"waiting for a fresh {PREVIEW_FRAMES}-frame Pico preview at {PREVIEW_PATH}", flush=True)
    print("control starts after move_to_home and Pico A calibration", flush=True)
    period = CONTROL_DT
    next_tick = time.monotonic()
    armed_home = 0
    sent_home = None
    phase = ""
    report_start = time.monotonic()
    report_actions = 0
    report_policy_ms = 0.0
    while True:
      delta = previews.latest()
      sample = feed.fresh()
      if delta is not None and int(delta["home_id"]) != armed_home:
        home_id = int(delta["home_id"])
        phase = "home"
        if sent_home != home_id:
          print(f"move_to_home {home_id}", flush=True)
          controller.reset()
          feed.request_home(home_id)
          sent_home = home_id
        if feed.finished_home() == home_id:
          armed_home = home_id
          phase = ""
          print(f"move_to_home {home_id} finished; waiting for A", flush=True)
      elif delta is not None and delta["calibrated"] and sample is not None and not delta["ready"]:
        if phase != "buffer":
          print(f"waiting for {PREVIEW_FRAMES} frames at 30 Hz", flush=True)
          phase = "buffer"
      elif delta is not None and delta["calibrated"] and sample is not None:
        qpos, qvel = _measured(robot, sample)
        grip = delta["grip"]
        if not any(grip.values()):
          if phase != "control-hold":
            print("no grip; not sending joints", flush=True)
            phase = "control-hold"
        else:
          if phase != "control":
            print("control enabled", flush=True)
            phase = "control"
            controller.reset()
          measured = {}
          for part in _GRIP_ARM.values():
            for joint in _PART_JOINTS[part]:
              _, qadr, _dadr = robot.scalar[joint]
              measured[joint] = float(qpos[qadr])
          started = time.perf_counter()
          command = controller.step(delta, qpos, qvel)
          report_policy_ms += (time.perf_counter() - started) * 1000
          command = _command_for_grips(command, measured, grip)
          if command is not None:
            feed.send(command)
            report_actions += 1
      elif phase != "hold" and not (delta is not None and delta["calibrated"]):
        print("holding: waiting for home and A calibration", flush=True)
        phase = "hold"
      now = time.monotonic()
      if now - report_start >= 1.0:
        elapsed = now - report_start
        policy_ms = report_policy_ms / max(report_actions, 1)
        sdk_ms = float(sample.get("sdk_send_ms", 0.0)) if sample is not None else 0.0
        sdk_count = int(sample.get("sdk_send_count", 0)) if sample is not None else 0
        input_ms = (time.time() - float(delta["time"])) * 1000 if delta is not None else float("nan")
        print(f"control={report_actions / elapsed:.1f}Hz policy+FK={policy_ms:.2f}ms "
              f"sdk_send={sdk_ms:.2f}ms sdk_count={sdk_count} Pico_age={input_ms:.1f}ms", flush=True)
        report_start, report_actions, report_policy_ms = now, 0, 0.0
      next_tick += period
      delay = next_tick - time.monotonic()
      if delay <= 0:
        next_tick += (int(-delay / period) + 1) * period
        delay = max(0.0, next_tick - time.monotonic())
      time.sleep(delay)
  except KeyboardInterrupt:
    print()
    return 0
  finally:
    feed.close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
