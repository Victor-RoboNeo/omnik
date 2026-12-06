"""Prepare explicitly supported robot models for the offline IK pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco

from omnik.ik_gen.kinematics import RobotModel


def _asset_path(value, source_dir, package_map):
  parsed = urlsplit(value)
  if parsed.scheme == "package":
    package = parsed.netloc
    if package not in package_map:
      raise ValueError(f"Mesh URI {value!r} requires package_map[{package!r}]")
    package_root = Path(package_map[package]).expanduser().resolve()
    result = (package_root / unquote(parsed.path).lstrip("/")).resolve()
    if not result.is_relative_to(package_root):
      raise ValueError(f"Package mesh URI escapes its mapped package: {value}")
  elif parsed.scheme == "file":
    if parsed.netloc not in ("", "localhost"):
      raise ValueError(f"Only local file:// mesh URIs are supported: {value}")
    result = Path(unquote(parsed.path)).expanduser().resolve()
  elif parsed.scheme:
    raise ValueError(f"Unsupported mesh URI scheme {parsed.scheme!r}: {value}")
  else:
    result = (source_dir / value).expanduser().resolve()
  if not result.is_file():
    raise FileNotFoundError(f"Mesh does not exist: {result} (from {value!r})")
  return result


def _prepare_urdf(tree, source, destination, package_map):
  robot = tree.getroot()
  supported = {"fixed", "revolute", "continuous", "prismatic"}
  for joint in robot.findall("joint"):
    name, kind = joint.get("name"), joint.get("type")
    if joint.find("mimic") is not None:
      raise ValueError(
        f"URDF mimic joint {name!r} needs an explicit coupling implementation"
      )
    if kind not in supported:
      raise ValueError(
        f"URDF joint {name!r} has unsupported type {kind!r}; "
        "only fixed/revolute/continuous/prismatic are supported"
      )
  assets = []
  for mesh in robot.iter("mesh"):
    filename = mesh.get("filename")
    if not filename:
      raise ValueError("URDF mesh is missing filename")
    path = _asset_path(filename, source.parent, package_map)
    mesh.set("filename", str(path))
    assets.append(str(path))
  extension = robot.find("mujoco")
  if extension is None:
    extension = ET.SubElement(robot, "mujoco")
  compiler = extension.find("compiler")
  if compiler is None:
    compiler = ET.SubElement(extension, "compiler")
  # URDF defaults fuse static links and strip mesh directories. Override both.
  compiler.set("fusestatic", "false")
  compiler.set("strippath", "false")
  compiler.set("discardvisual", "false")
  compiler.set("meshdir", "")
  tree.write(destination, encoding="utf-8", xml_declaration=True)
  return sorted(set(assets)), [link.get("name") for link in robot.findall("link")]


def _scalar_joints(model):
  scalar = {}
  free = []
  for index in range(model.njnt):
    name = model.joint(index).name
    if not name:
      raise ValueError(f"Joint {index} is unnamed; name all joints explicitly")
    kind = int(model.jnt_type[index])
    if kind in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
      scalar[name] = index
    elif kind == int(mujoco.mjtJoint.mjJNT_FREE):
      body = int(model.jnt_bodyid[index])
      if int(model.body_parentid[body]) != 0:
        raise ValueError(f"Only a top-level free root is supported: {name}")
      free.append(name)
    elif kind == int(mujoco.mjtJoint.mjJNT_BALL):
      continue
    else:
      raise ValueError(f"Unsupported joint type for {name!r}")
  if len(free) > 1:
    raise ValueError("Only one free root is supported")
  return scalar


def _leaf_eefs(model):
  parents = set(int(value) for value in model.body_parentid[1:])
  leaves = [index for index in range(1, model.nbody) if index not in parents]
  result = {}
  for index in leaves:
    name = model.body(index).name
    if not name:
      raise ValueError(
        "Automatic EEF selection found an unnamed leaf body; supply end_effectors"
      )
    result[name] = {"body": name}
  if not result:
    raise ValueError("No leaf bodies found for automatic EEF selection")
  return result


def _manifest(robot, source, source_format, model_path, assets, packages, auto_eefs):
  model = robot.model
  joints = []
  bounds = {
    name: value.tolist()
    for name, value in zip(robot.active_names, robot.ranges, strict=True)
  }
  for name, (index, qpos_index, dof_index) in robot.scalar.items():
    body = int(model.jnt_bodyid[index])
    parent = int(model.body_parentid[body])
    hinge = int(model.jnt_type[index]) == int(mujoco.mjtJoint.mjJNT_HINGE)
    joints.append(
      {
        "name": name,
        "type": "hinge" if hinge else "slide",
        "unit": "rad" if hinge else "m",
        "body": model.body(body).name,
        "parent_body": model.body(parent).name,
        "axis_in_body": model.jnt_axis[index].tolist(),
        "anchor_in_body_m": model.jnt_pos[index].tolist(),
        "qpos_index": qpos_index,
        "dof_index": dof_index,
        "model_range": model.jnt_range[index].tolist()
        if model.jnt_limited[index]
        else None,
        "sampling_range": bounds.get(name),
        "neutral": float(robot.neutral[qpos_index]),
      }
    )
  neutral_valid, neutral_reason = robot.valid(robot.neutral)
  return {
    "schema": "omnik.omni_ik.model.v1",
    "source_format": source_format,
    "source_model": str(source),
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "model_path": model_path,
    "model_fingerprint": robot.fingerprint,
    "mujoco_version": mujoco.__version__,
    "nq": model.nq,
    "nv": model.nv,
    "native_joint_names": [model.joint(i).name for i in range(model.njnt)],
    "neutral_qpos": robot.neutral.tolist(),
    "free_root": None
    if robot.free_joint is None
    else {
      "name": model.joint(robot.free_joint).name,
      "qpos_index": int(model.jnt_qposadr[robot.free_joint]),
      "dof_index": int(model.jnt_dofadr[robot.free_joint]),
      "qpos_width": 7,
      "dof_width": 6,
      "sampling": robot.free_base,
    },
    "joint_names": list(robot.scalar),
    "ball_joints": {
      name: {
        "qpos_index": a,
        "dof_index": d,
        "qpos_width": 4,
        "dof_width": 3,
        "unit": "rad",
        "sampling_radius": robot.ball_ranges.get(name),
      }
      for name, (_, a, d) in robot.ball.items()
    },
    "active_joints": robot.active_names,
    "joints": joints,
    "end_effectors": robot.config["end_effectors"],
    "automatic_eef_selection": auto_eefs,
    "eef_selection_meaning": "Leaf body origins are geometric defaults, not inferred semantic tool frames",
    "coordinate_frame": "world",
    "quaternion_order": "wxyz",
    "position_unit": "m",
    "asset_paths": assets,
    "package_map": {
      key: str(Path(value).expanduser().resolve()) for key, value in packages.items()
    },
    "bodies": [
      {
        "name": model.body(i).name,
        "parent": model.body(int(model.body_parentid[i])).name if i else None,
        "pos_in_parent_m": model.body_pos[i].tolist(),
        "quat_in_parent_wxyz": model.body_quat[i].tolist(),
      }
      for i in range(model.nbody)
    ],
    "neutral_valid": bool(neutral_valid),
    "neutral_validity_reason": neutral_reason,
    "dynamic_balance_certified": False,
  }


def prepare_model(
  model_path,
  output_dir,
  end_effectors=None,
  joint_ranges=None,
  *,
  package_map=None,
  active_joints=None,
  active_ball_joints=None,
  ball_joint_ranges=None,
  neutral_joints=None,
  locked_joints=None,
  free_base=None,
  collision_check=True,
  penetration_tolerance=0.001,
  workspace_bounds=None,
  velocity_limits=None,
  acceleration_limits=None,
  force=False,
):
  """Return ``output_dir/config.json`` usable by :class:`ik_gen.RobotModel`.

  MJCF keeps the original absolute path (and its include/asset resolution).
  URDF is normalized and compiled to MJCF while retaining named fixed links.
  Hinge/slide, ball joints and an optional single MJCF free root are supported.
  URDF mimic/planar/floating joints require an explicit coupling adapter.
  Every active unlimited scalar joint requires finite ``joint_ranges``.
  Assets remain references to source files; this is not an asset bundler.
  """
  source = Path(model_path).expanduser().resolve()
  output = Path(output_dir).expanduser().resolve()
  if not source.is_file():
    raise FileNotFoundError(source)
  tree = ET.parse(source)
  tag = tree.getroot().tag
  if tag not in {"robot", "mujoco"}:
    raise ValueError(f"Expected URDF <robot> or MJCF <mujoco>, found <{tag}>")
  urdf = tag == "robot"
  names = ["config.json", "manifest.json"] + (
    ["model.xml", "prepared.urdf"] if urdf else []
  )
  for name in names:
    target = output / name
    if target == source:
      raise ValueError(f"Output artifact would replace its source: {source}")
    if target.exists() and not force:
      raise FileExistsError(
        f"Refusing to overwrite {target}; set force=True explicitly"
      )
  output.mkdir(parents=True, exist_ok=True)
  packages = dict(package_map or {})
  with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output) as temporary:
    staging = Path(temporary)
    assets, original_links = [], []
    if urdf:
      assets, original_links = _prepare_urdf(
        tree, source, staging / "prepared.urdf", packages
      )
      native = mujoco.MjModel.from_xml_path(str(staging / "prepared.urdf"))
      missing = [
        name
        for name in original_links
        if name is None or mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_BODY, name) < 0
      ]
      if missing:
        raise ValueError(f"URDF import did not preserve fixed link names: {missing}")
      mujoco.mj_saveLastXML(str(staging / "model.xml"), native)
      compiled = staging / "model.xml"
    else:
      compiled = source
      native = mujoco.MjModel.from_xml_path(str(source))
    scalar = _scalar_joints(native)
    if native.neq or native.ntendon:
      raise ValueError(
        "Equality/tendon couplings require an explicit constrained sampling adapter"
      )
    ball_names = [
      native.joint(j).name
      for j in range(native.njnt)
      if int(native.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_BALL)
    ]
    active = (
      list(active_joints)
      if active_joints is not None
      else [name for name in scalar if name not in (locked_joints or {})]
    )
    ranges = dict(joint_ranges or {})
    for name in active:
      if name in scalar and not native.jnt_limited[scalar[name]] and name not in ranges:
        raise ValueError(
          f"Active unlimited joint {name!r} requires finite joint_ranges"
        )
    eefs = _leaf_eefs(native) if end_effectors is None else dict(end_effectors)
    config = {
      "model_path": "model.xml" if urdf else str(source),
      "active_joints": active,
      "end_effectors": eefs,
      "joint_ranges": ranges,
      "active_ball_joints": ball_names
      if active_ball_joints is None
      else list(active_ball_joints),
      "ball_joint_ranges": dict(ball_joint_ranges or {}),
      "neutral_joints": dict(neutral_joints or {}),
      "locked_joints": dict(locked_joints or {}),
      "collision_check": bool(collision_check),
      "penetration_tolerance": penetration_tolerance,
    }
    for key, value in [
      ("free_base", free_base),
      ("workspace_bounds", workspace_bounds),
      ("velocity_limits", velocity_limits),
      ("acceleration_limits", acceleration_limits),
    ]:
      if value is not None:
        config[key] = value
    # Validate both the native compilation and the exact downstream config schema.
    robot = RobotModel({**config, "model_path": str(compiled)})
    # MuJoCo's binary model identity can depend on compilation paths. Publish the
    # converted model first, then derive the manifest from the path users load.
    if urdf:
      for name in ("model.xml", "prepared.urdf"):
        if force:
          os.replace(staging / name, output / name)
        else:
          os.link(staging / name, output / name)
      robot = RobotModel({**config, "model_path": str(output / "model.xml")})
    manifest = _manifest(
      robot,
      source,
      "urdf" if urdf else "mjcf",
      config["model_path"],
      assets,
      packages,
      end_effectors is None,
    )
    for name, value in [("config.json", config), ("manifest.json", manifest)]:
      (staging / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    # Publish config last, so a visible config never refers to an absent model.
    for name in ("manifest.json", "config.json"):
      if force:
        os.replace(staging / name, output / name)
      else:
        os.link(staging / name, output / name)
  return output / "config.json"
