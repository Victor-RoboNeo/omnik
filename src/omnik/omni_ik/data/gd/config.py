"""Validated settings and scalar-joint layout for the independent GD builder."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GDConfig:
  devices: tuple[str, ...] = ("cuda:0",)
  cuda_graph: bool = True
  slots: int = 160
  iteration_chunk: int = 4
  reach_iterations: int = 48
  smooth_iterations: int = 4
  retry_iterations: int = 96
  retries: int = 2
  rollback_window: int = 4
  max_rollbacks: int = 2
  validation_workers: int = 4
  fps: float = 30.0
  input_basis: str = "robot"
  position_tolerance: float = 0.01
  orientation_tolerance: float = float(np.deg2rad(2.0))
  posture_weight: float = 0.1
  acceleration_weight: float = 0.1
  torso_weight: float = 4.0
  acceleration_scale: float | list[float] | None = None
  smooth_task_metric_weight: float = 1.0
  damping: float = 0.001
  damping_min: float = 1e-8
  damping_max: float = 1e8
  max_step_fraction: float = 0.02
  edge_substeps: int = 3
  max_velocity: float | list[float] | None = None
  max_acceleration: float | list[float] | None = None
  require_velocity_limits: bool = False
  require_dual_full_pose: bool = True
  startup: str = "solve_first_target"
  initial_qpos: str | None = None
  max_frames: int | None = None
  seed: int = 0

  def validate(self):
    positive_ints = ("slots", "iteration_chunk", "reach_iterations", "retry_iterations",
                     "validation_workers", "edge_substeps")
    nonnegative_ints = ("smooth_iterations", "retries", "rollback_window", "max_rollbacks", "seed")
    for name in positive_ints + nonnegative_ints:
      value = getattr(self, name)
      if isinstance(value, bool) or not isinstance(value, int) or value < (1 if name in positive_ints else 0):
        raise ValueError(f"{name} must be a {'positive' if name in positive_ints else 'nonnegative'} integer")
    if self.max_frames is not None and (isinstance(self.max_frames, bool)
        or not isinstance(self.max_frames, int) or self.max_frames < 1):
      raise ValueError("max_frames must be a positive integer or null")
    positive = ("fps", "position_tolerance", "orientation_tolerance", "torso_weight",
                "damping", "damping_min", "damping_max", "max_step_fraction")
    nonnegative = ("posture_weight", "acceleration_weight", "smooth_task_metric_weight")
    for name in positive + nonnegative:
      value = getattr(self, name)
      if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0 or (name in positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if name in positive else 'nonnegative'}")
    if not self.damping_min <= self.damping <= self.damping_max:
      raise ValueError("Need damping_min <= damping <= damping_max")
    if self.orientation_tolerance > np.pi or self.max_step_fraction > 1:
      raise ValueError("orientation_tolerance must be <= pi and max_step_fraction <= 1")
    if self.input_basis not in ("robot", "pico"):
      raise ValueError("input_basis must be robot or pico")
    if self.startup not in ("solve_first_target", "require_default_at_first_target"):
      raise ValueError("Unknown startup policy")
    if not isinstance(self.require_dual_full_pose, bool) or not isinstance(self.require_velocity_limits, bool):
      raise ValueError("require_dual_full_pose and require_velocity_limits must be boolean")
    if not isinstance(self.cuda_graph, bool):
      raise ValueError("cuda_graph must be boolean")
    if not self.devices or len(set(self.devices)) != len(self.devices):
      raise ValueError("devices must be nonempty and distinct")
    for device in self.devices:
      if not isinstance(device, str) or not device.startswith("cuda:") or not device[5:].isdigit():
        raise ValueError("Use explicit device names such as cuda:0 cuda:1 (relative to CUDA_VISIBLE_DEVICES)")
    for name in ("max_velocity", "max_acceleration", "acceleration_scale"):
      value = getattr(self, name)
      if value is not None:
        if any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat):
          raise ValueError(f"{name} must contain numbers, not booleans")
        array = np.asarray(value, dtype=float)
        if array.ndim > 1 or not array.size or not np.isfinite(array).all() or np.any(array <= 0):
          raise ValueError(f"{name} must be finite positive scalar/vector or null")
    if self.initial_qpos is not None and not isinstance(self.initial_qpos, str):
      raise ValueError("initial_qpos must be an NPY file path or null")
    return self

  def to_dict(self):
    return asdict(self)


def load_config(path=None, overrides=None):
  data = {}
  if path is not None:
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
      raise ValueError("GD config must contain a JSON object")
    if data.get("initial_qpos") is not None:
      data["initial_qpos"] = str((path.parent / data["initial_qpos"]).resolve())
  data.update({key: value for key, value in (overrides or {}).items() if value is not None})
  unknown = set(data) - {field.name for field in fields(GDConfig)}
  if unknown:
    raise ValueError(f"Unknown GD configuration keys: {sorted(unknown)}")
  if "devices" in data:
    if not isinstance(data["devices"], (list, tuple)):
      raise ValueError("devices must be a list of CUDA device names")
    data["devices"] = tuple(data["devices"])
  return GDConfig(**data).validate()


def _validate_frozen_couplings(robot):
  """Allow gripper-only fixed couplings that cannot depend on IK variables.

  The FK solver does not project arbitrary equality constraints. Frozen scalar
  joint equalities and fixed tendons are invariant under its active updates, so
  checking their configured default once is sufficient. Body constraints,
  spatial tendons and every dependency on an optimized joint need an adapter.
  """
  import mujoco

  model = robot.model
  active = {int(robot.scalar[name][0]) for name in robot.active_names}
  scalar_types = {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}
  allowed = dict(joint_equalities=[], tendon_equalities=[], fixed_tendons=[])

  def name(kind, index, prefix):
    return mujoco.mj_id2name(model, kind, int(index)) or f"{prefix}_{index}"

  def frozen_joint(joint_id, context):
    joint_id = int(joint_id)
    if joint_id < 0 or joint_id >= model.njnt or int(model.jnt_type[joint_id]) not in scalar_types:
      raise ValueError(f"{context} requires a frozen scalar joint; ball/free coupling is unsupported")
    joint_name = name(mujoco.mjtObj.mjOBJ_JOINT, joint_id, "joint")
    if joint_id in active:
      raise ValueError(f"{context} references active joint {joint_name!r}; constrained IK adapter required")

  for tendon_id in range(model.ntendon):
    tendon_name = name(mujoco.mjtObj.mjOBJ_TENDON, tendon_id, "tendon")
    start, count = int(model.tendon_adr[tendon_id]), int(model.tendon_num[tendon_id])
    elements = np.arange(start, start + count)
    if not count or np.any(np.asarray(model.wrap_type)[elements] != int(mujoco.mjtWrap.mjWRAP_JOINT)):
      raise ValueError(f"Tendon {tendon_name!r} is spatial or unsupported; only frozen-joint fixed tendons are supported")
    for element in elements:
      frozen_joint(model.wrap_objid[element], f"Fixed tendon {tendon_name!r}")
    allowed["fixed_tendons"].append(tendon_name)

  for equality_id in range(model.neq):
    equality_name = name(mujoco.mjtObj.mjOBJ_EQUALITY, equality_id, "equality")
    kind = int(model.eq_type[equality_id])
    first, second = int(model.eq_obj1id[equality_id]), int(model.eq_obj2id[equality_id])
    if kind == int(mujoco.mjtEq.mjEQ_JOINT):
      frozen_joint(first, f"Joint equality {equality_name!r}")
      if second >= 0:
        frozen_joint(second, f"Joint equality {equality_name!r}")
      allowed["joint_equalities"].append(equality_name)
    elif kind == int(mujoco.mjtEq.mjEQ_TENDON):
      # Every model tendon has already been proven fixed and frozen above.
      if first < 0 or first >= model.ntendon or second >= model.ntendon:
        raise ValueError(f"Invalid tendon references in equality {equality_name!r}")
      allowed["tendon_equalities"].append(equality_name)
    else:
      raise ValueError(f"Equality {equality_name!r} has unsupported body/spatial type {kind}; constrained IK adapter required")

  okay, reason = robot.valid(robot.neutral)
  if not okay:
    raise ValueError(f"Invalid configured default pose: {reason}")
  if model.neq or model.ntendon:
    native = mujoco.MjData(model)
    native.qpos[:] = robot.neutral
    mujoco.mj_forward(model, native)
    equalities = np.asarray(native.efc_type) == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    residuals = np.asarray(native.efc_pos)[equalities]
    bad = ~np.isfinite(residuals) | (np.abs(residuals) > 1e-7)
    if np.any(bad):
      ids = np.asarray(native.efc_id)[equalities]
      equality_id = int(ids[np.flatnonzero(bad)[0]])
      equality_name = name(mujoco.mjtObj.mjOBJ_EQUALITY, equality_id, "equality")
      raise ValueError(f"Frozen equality {equality_name!r} is not satisfied by the configured default pose")
    lengths = np.asarray(native.ten_length)
    for tendon_id in range(model.ntendon):
      if not np.isfinite(lengths[tendon_id]):
        raise ValueError("Configured default has a nonfinite fixed tendon length")
      lower, upper = model.tendon_range[tendon_id]
      if model.tendon_limited[tendon_id] and not lower - 1e-8 <= lengths[tendon_id] <= upper + 1e-8:
        tendon_name = name(mujoco.mjtObj.mjOBJ_TENDON, tendon_id, "tendon")
        raise ValueError(f"Frozen fixed tendon {tendon_name!r} exceeds its default length range")
  robot.gd_frozen_constraints = allowed
  return allowed


def validate_robot(robot):
  """Validate the same fixed-base scalar contract for file and object APIs."""
  if getattr(robot, "active_ball_names", []) or getattr(robot, "free_base", None) is not None:
    raise ValueError("build_gd optimizes scalar joints with a fixed base; active ball/free-base coordinates are unsupported")
  active = np.asarray(robot.active_qpos)
  dofs = np.asarray(robot.active_dofs)
  if active.ndim != 1 or dofs.ndim != 1 or not len(active) or len(active) != len(dofs):
    raise ValueError("build_gd needs nonempty scalar active joints")
  if len(set(robot.active_names)) != len(active) or any(name not in robot.scalar for name in robot.active_names):
    raise ValueError("Active names must identify distinct scalar joints")
  expected_qpos = np.asarray([robot.scalar[name][1] for name in robot.active_names])
  expected_dofs = np.asarray([robot.scalar[name][2] for name in robot.active_names])
  if not np.array_equal(active, expected_qpos) or not np.array_equal(dofs, expected_dofs):
    raise ValueError("Active scalar qpos and DOF mappings are inconsistent")
  ranges = np.asarray(robot.ranges, dtype=float)
  if ranges.shape != (len(active), 2) or not np.isfinite(ranges).all() or np.any(ranges[:, 1] <= ranges[:, 0]):
    raise ValueError("Active scalar joints need finite increasing unwrapped ranges")
  _validate_frozen_couplings(robot)
  return robot


def make_robot(config_path):
  from omnik.ik_gen import RobotModel

  path = Path(config_path).expanduser().resolve()
  raw = json.loads(path.read_text())
  # Preserve the source file and resolve its model relative to that file.
  raw["model_path"] = str((path.parent / raw["model_path"]).resolve())
  if raw.get("active_ball_joints") or raw.get("free_base") is not None:
    raise ValueError("build_gd optimizes scalar joints with a fixed base; disable active ball/free-base coordinates explicitly")
  raw["active_ball_joints"] = []
  robot = RobotModel(raw, base_dir=path.parent)
  validate_robot(robot)
  robot.gd_config_path = str(path)
  robot.gd_robot_path = str(path)
  return robot


@dataclass(frozen=True)
class Limits:
  velocity_full: np.ndarray
  acceleration_full: np.ndarray
  velocity_active: np.ndarray
  acceleration_active: np.ndarray


def _full_limit(value, robot, label):
  result = np.full(robot.model.nv, np.inf)
  if value is None:
    return result
  if any(isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat):
    raise ValueError(f"{label} must contain numbers, not booleans")
  array = np.asarray(value, dtype=float)
  if array.size == 1 and array.ndim <= 1:
    result[:] = float(array.reshape(-1)[0])
  elif array.shape == (robot.model.nv,):
    result[:] = array
  elif array.shape == (len(robot.active_dofs),):
    result[robot.active_dofs] = array
  else:
    raise ValueError(f"{label} must be scalar, model.nv-vector or active-joint-order vector")
  if np.isnan(result).any() or np.any(result <= 0):
    raise ValueError(f"{label} must be strictly positive without NaN")
  return result


def resolve_limits(robot, config):
  velocity = _full_limit(config.max_velocity if config.max_velocity is not None
                         else robot.config.get("velocity_limits"), robot, "max_velocity")
  acceleration = _full_limit(config.max_acceleration if config.max_acceleration is not None
                             else robot.config.get("acceleration_limits"), robot, "max_acceleration")
  if config.require_velocity_limits and not np.isfinite(velocity[robot.active_dofs]).all():
    raise ValueError("Finite active-joint velocity limits are required by this configuration")
  return Limits(velocity, acceleration, velocity[robot.active_dofs].copy(),
                acceleration[robot.active_dofs].copy())


def resolve_initial_qpos(robot, config):
  if config.initial_qpos is not None:
    q = np.load(Path(config.initial_qpos).expanduser(), allow_pickle=False)
    if q.shape != (robot.model.nq,) or not np.isfinite(q).all():
      raise ValueError("initial_qpos must contain one finite model.nq configuration")
    return np.asarray(q, float)
  if config.startup == "require_default_at_first_target":
    return robot.neutral.copy()
  return None


def config_for_worker(config, *, slots):
  return replace(config, slots=slots)
