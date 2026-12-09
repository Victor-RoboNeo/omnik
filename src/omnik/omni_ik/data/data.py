"""Turn finite IK path ensembles into timed, clip-safe training transitions."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import mujoco
import numpy as np

from omnik.omni_ik.data.io import json_array, metadata, read_npz
from omnik.omni_ik.data.trajectory import encode_eef_targets

TRANSITION_FORMAT = "omniik-joint-goal-transitions-v3"
KINEMATIC_ACTION_KIND = "planned_joint_position_goal"
ACTION_GOAL_LAYOUT = "neutral_tangent_displacement"
ACTION_GOAL_REFERENCE = "next_state_position"
KINEMATIC_ACTION_SEMANTICS = (
  "next joint position goal in neutral tangent chart "
  "[m for translation, rad for rotation]; no dt scaling; ideal kinematics only"
)


def action_dof_indices(spec, nv):
  """Ordered neutral-chart coordinates controlled by the robot configuration."""
  indices = spec.get("action_dof_indices", list(range(nv)))
  if (not isinstance(indices, (list, tuple)) or not indices
      or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
             or not 0 <= i < nv for i in indices)
      or len(set(indices)) != len(indices)):
    raise ValueError("action_dof_indices must contain distinct valid DOF indices")
  if int(spec.get("action_dim", len(indices))) != len(indices):
    raise ValueError("action_dim differs from action_dof_indices")
  return [int(i) for i in indices]


def action_spec(robot):
  indices = [int(i) for i in robot.active_dofs]
  schema = dof_schema(robot)
  return {"action_dim": len(indices), "action_dof_indices": indices,
          "action_joint_names": [schema[i]["joint"] for i in indices]}


def load_dataset(path, *, robot_config=None):
  """Read full IK trajectories and form reference rows only in memory.

  A directory contains one NPZ per complete source, optionally with multiple
  candidates. Training builds its own windows from these full timelines; no
  merged transition file is written. Existing transition NPZ inputs still work.
  """
  path = Path(path).expanduser()
  if not path.is_dir():
    data = read_npz(path)
    if robot_config is not None and "kinematic_action" in data:
      from omnik.ik_gen.kinematics import RobotModel

      robot = RobotModel(robot_config)
      info = metadata(data)
      configured = action_spec(robot)
      indices = action_dof_indices(info, robot.model.nv)
      if "action_dof_indices" in info:
        if indices != configured["action_dof_indices"]:
          raise ValueError("Dataset action DOFs differ from the robot configuration")
      else:
        # Legacy transition files stored all nv goals. Select active commands
        # in memory; the source data and full measured-state layout stay intact.
        data["kinematic_action"] = np.asarray(data["kinematic_action"])[:,
                                      configured["action_dof_indices"]]
      info.update(configured)
      data["metadata_json"] = json_array(info)
    return data
  files = sorted(path.rglob("*.npz"))
  if not files:
    raise ValueError(f"No trajectory NPZ files in {path}")
  if robot_config is None:
    raise ValueError("A trajectory directory requires --robot-config")
  from omnik.ik_gen.kinematics import RobotModel

  robot = RobotModel(robot_config)
  datasets, candidate_offsets, lengths, skipped = [], {}, [], []
  fps = None
  for file in files:
    paths = read_npz(file)
    # Native ik_gen complete returns [T,nq]; multi-solution search uses [P,T,nq].
    if np.asarray(paths["qpos"]).ndim == 2:
      for key in ("qpos", "qvel", "qacc"):
        paths[key] = np.asarray(paths[key])[None]
    times = np.asarray(paths["time_s"], dtype=float)
    info = metadata(paths)
    if times.shape == (1,):
      # A valid one-frame build2 result has no transition to train on.
      # Validate its joint arrays before skipping; malformed files still fail.
      qpos = np.asarray(paths["qpos"])
      expected = (len(qpos), 1, robot.model.nv)
      if (qpos.ndim != 3 or qpos.shape != (len(qpos), 1, robot.model.nq)
          or not len(qpos) or not np.isfinite(times).all()
          or not np.isfinite(qpos).all()
          or any(np.asarray(paths[key]).shape != expected
                 or not np.isfinite(paths[key]).all()
                 or not np.allclose(paths[key], 0.0, rtol=0, atol=1e-7)
                 for key in ("qvel", "qacc"))):
        raise ValueError(f"Invalid single-frame joint trajectory: {file}")
      target = np.asarray(paths["target_eef_poses"])
      if (target.shape != (1, len(robot.eef_names), 7)
          or list(np.asarray(paths["eef_names"]).astype(str)) != list(robot.eef_names)
          or ("target_eef_names" in paths and
              list(np.asarray(paths["target_eef_names"]).astype(str)) != list(robot.eef_names))):
        raise ValueError(f"Invalid single-frame EEF targets: {file}")
      encode_eef_targets(target, paths["position_constraint_mask"],
                         paths["orientation_constraint_mask"])
      skipped.append(str(file))
      warnings.warn(f"Skipping single-frame trajectory with no transitions: {file}",
                    RuntimeWarning, stacklevel=2)
      continue
    if times.ndim != 1 or len(times) < 2 or times[1] <= times[0]:
      raise ValueError(f"Trajectory needs at least two increasing timestamps: {file}")
    source = (info.get("pipeline_source_id") or info.get("source_id")
              or file.relative_to(path).with_suffix("").as_posix())
    if fps is None:
      fps = 1.0 / (times[1] - times[0])
    values = make_transitions(robot, paths, source_id=source, fps=fps)
    count = len(paths["qpos"])
    values["candidate_id"] += candidate_offsets.get(source, 0)
    candidate_offsets[source] = candidate_offsets.get(source, 0) + count
    datasets.append(values)
    lengths.append(len(times))
  if not datasets:
    raise ValueError(f"No trajectories with at least two frames in {path}")
  result = merge_transitions(datasets)
  info = metadata(result)
  if skipped:
    info["skipped_trajectories"] = skipped
  info["candidate_paths"] = sum(candidate_offsets.values())
  info["frames_per_path"] = lengths[0] if len(set(lengths)) == 1 else None
  result["metadata_json"] = json_array(info)
  return result


def dof_schema(robot):
  m = robot.model
  rows = []
  labels = {
    int(mujoco.mjtJoint.mjJNT_FREE): ("free", ["m"] * 3 + ["rad"] * 3),
    int(mujoco.mjtJoint.mjJNT_BALL): ("ball", ["rad"] * 3),
    int(mujoco.mjtJoint.mjJNT_SLIDE): ("slide", ["m"]),
    int(mujoco.mjtJoint.mjJNT_HINGE): ("hinge", ["rad"]),
  }
  for j in range(m.njnt):
    kind, units = labels[int(m.jnt_type[j])]
    for local, unit in enumerate(units):
      rows.append(
        {
          "joint": m.joint(j).name,
          "joint_type": kind,
          "local_dof": local,
          "dof_index": int(m.jnt_dofadr[j]) + local,
          "position_unit": unit,
          "velocity_unit": unit + "/s",
          "axis": (
            np.eye(3)[local % 3] if kind in {"free", "ball"} else m.jnt_axis[j]
          ).tolist(),
          "axis_frame": "MuJoCo joint tangent basis; free translations world, rotations local"
          if kind in {"free", "ball"}
          else "joint body",
          "body": m.body(int(m.jnt_bodyid[j])).name,
        }
      )
  return rows


def kinematics_spec(robot):
  """Compiled robot tree used by SuperMimic's differentiable tracking reward."""
  m = robot.model
  free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
  root = int(m.jnt_bodyid[free[0]]) if free else 1
  bodies = [root, *[i for i in range(1, m.nbody) if i != root]]
  limits = np.full((m.nv, 2), [-np.inf, np.inf])
  for j in range(m.njnt):
    kind = int(m.jnt_type[j])
    if (
      kind in {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)}
      and m.jnt_limited[j]
    ):
      q, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
      limits[v] = m.jnt_range[j] - robot.neutral[q]
  end_effectors = []
  for name, (kind, index, position, orientation) in zip(
    robot.eef_names, robot.eefs, strict=True
  ):
    if kind == "site":
      body = int(m.site_bodyid[index])
      position, quaternion = m.site_pos[index], m.site_quat[index]
    else:
      body = int(index)
      quaternion = orientation.as_quat()[[3, 0, 1, 2]]
    end_effectors.append(
      {
        "name": name,
        "body_id": body,
        "position": np.asarray(position).tolist(),
        "quaternion": np.asarray(quaternion).tolist(),
      }
    )
  # JSON has no infinity; None denotes an unlimited side of a joint's range.
  return {
    "nv": m.nv,
    "neutral": robot.neutral.tolist(),
    "qpos0": m.qpos0.tolist(),
    "body_parentid": m.body_parentid.tolist(),
    "body_pos": m.body_pos.tolist(),
    "body_quat": m.body_quat.tolist(),
    "body_jntadr": m.body_jntadr.tolist(),
    "body_jntnum": m.body_jntnum.tolist(),
    "jnt_type": m.jnt_type.tolist(),
    "jnt_qposadr": m.jnt_qposadr.tolist(),
    "jnt_dofadr": m.jnt_dofadr.tolist(),
    "jnt_pos": m.jnt_pos.tolist(),
    "jnt_axis": m.jnt_axis.tolist(),
    "body_order": bodies,
    "end_effectors": end_effectors,
    "soft_joint_pos_limits": [
      [float(lo) if np.isfinite(lo) else None, float(hi) if np.isfinite(hi) else None]
      for lo, hi in limits
    ],
  }


def path_features(robot, paths, *, fps=30.0):
  """Return [path,time,dof,3] channels: neutral chart, velocity, acceleration.

  qvel is the validated path file's backward finite difference (first copied).
  An additional forward interval velocity is retained separately for every
  transition. Quaternion coordinates never get subtracted componentwise.
  """
  qpos = np.asarray(paths["qpos"], dtype=float)
  qvel = np.asarray(paths["qvel"], dtype=float)
  qacc = np.asarray(paths["qacc"], dtype=float)
  times = np.asarray(paths["time_s"], dtype=float)
  if qpos.ndim != 3 or qpos.shape[2] != robot.model.nq:
    raise ValueError("Expected path ensemble qpos[P,T,nq]")
  p, t, _ = qpos.shape
  if p < 1 or t < 2 or times.shape != (t,):
    raise ValueError("Training needs at least one path and two timed frames")
  if not np.isfinite(fps) or fps <= 0:
    raise ValueError("fps must be positive and finite")
  if not np.isfinite(times).all() or not np.allclose(
    np.diff(times), 1 / fps, rtol=1e-8, atol=1e-10
  ):
    raise ValueError("Resample the path to the declared fixed frequency first")
  expected = (p, t, robot.model.nv)
  if qvel.shape != expected or qacc.shape != expected:
    raise ValueError("qvel/qacc must match [P,T,nv]")
  if not all(np.isfinite(x).all() for x in [qpos, qvel, qacc]):
    raise ValueError("Training paths must be finite")
  from omnik.ik_gen.trajectory import _rates

  for path, velocity, acceleration in zip(qpos, qvel, qacc, strict=True):
    expected_v, expected_a = _rates(robot, path, times)
    if not np.allclose(velocity, expected_v, rtol=1e-5, atol=1e-7) or not np.allclose(
      acceleration, expected_a, rtol=1e-5, atol=1e-6
    ):
      raise ValueError("Stored qvel/qacc disagree with qpos and time_s")
  chart = np.asarray(
    [[robot.difference(robot.neutral, q) for q in path] for path in qpos]
  )
  interval = np.asarray(
    [
      [robot.difference(a, b) * fps for a, b in zip(path[:-1], path[1:], strict=True)]
      for path in qpos
    ]
  )
  features = np.stack([chart, qvel, qacc], axis=-1).astype(np.float32)
  return features, interval


def make_transitions(robot, paths, *, source_id=None, fps=30.0):
  """Build joint-reference supervision and independently encoded EEF inputs.

  Solved joints supply training states, actions and teacher references only.
  No feature derived from the joint answer is supplied as policy/WM context.
  """
  features, interval = path_features(robot, paths, fps=fps)
  p, t, nv, _ = features.shape
  if source_id is None:
    source_id = metadata(paths).get("pipeline_source_id")
  digest = hashlib.sha256(
    np.asarray(paths["qpos"], dtype=np.float64).tobytes()
  ).hexdigest()
  state = np.concatenate([features[..., 0], features[..., 1]], axis=-1)
  if source_id is None:
    target_hash = hashlib.sha256(robot.fingerprint.encode())
    for key in [
      "time_s",
      "target_eef_poses",
      "position_constraint_mask",
      "orientation_constraint_mask",
    ]:
      value = np.asarray(paths[key])
      target_hash.update(np.nan_to_num(value, nan=0).tobytes())
    if not (
      np.asarray(paths["position_constraint_mask"]).any()
      or np.asarray(paths["orientation_constraint_mask"]).any()
    ):
      target_hash.update(digest.encode())
    source_id = target_hash.hexdigest()[:20]
  info = {
    "format": TRANSITION_FORMAT,
    "model_fingerprint": robot.fingerprint,
    "transition_source": "ik_kinematic_prior",
    "fps": float(fps),
    "dt": 1 / fps,
    "state_layout": "neutral_tangent_displacement,qvel",
    "nv": nv,
    **action_spec(robot),
    "eef_names": list(robot.eef_names),
    "eef_target_layout": "world_xyz,rotation6d,position_mask,orientation_mask_per_eef",
    "velocity_sampling": "backward difference; first frame copies first interval",
    "interval_velocity": "difference(qpos[t],qpos[t+1])/dt; no terminal transition",
    "position_chart": "MuJoCo tangent at neutral; SO(3) chart has a pi branch cut",
    "dof_schema": dof_schema(robot),
    "kinematics": kinematics_spec(robot),
    "token_context_layout": "none",
    "controller_input": "EEF trajectory samples and measured robot state/history",
    "joint_reference_use": "training teacher, tracking reward and action supervision only",
    "has_actuator_actions": False,
    "dynamic_balance_certified": False,
    "action_input_kind": KINEMATIC_ACTION_KIND,
    "action_layout": ACTION_GOAL_LAYOUT,
    "action_reference": ACTION_GOAL_REFERENCE,
    "action_semantics": KINEMATIC_ACTION_SEMANTICS,
    "kinematic_action_semantics": KINEMATIC_ACTION_SEMANTICS,
    "source_id": source_id,
    "candidate_paths": p,
    "frames_per_path": t,
    "split_group": "all IK candidates for one source trajectory share clip_id",
    "online_requirement": "EEF trajectory at declared fps and measured robot state/history; no solved joint trajectory or joint tokens",
  }
  target = np.asarray(paths["target_eef_poses"], dtype=float)
  pmask = np.asarray(paths["position_constraint_mask"], dtype=bool)
  omask = np.asarray(paths["orientation_constraint_mask"], dtype=bool)
  if (
    target.shape != (t, len(robot.eef_names), 7)
    or pmask.shape != target.shape[:2]
    or omask.shape != pmask.shape
  ):
    raise ValueError("Target/mask dimensions must match the robot EEFs and frames")
  if list(np.asarray(paths["eef_names"]).astype(str)) != list(robot.eef_names):
    raise ValueError("EEF order differs from the configured robot")
  if "target_eef_names" in paths and list(
    np.asarray(paths["target_eef_names"]).astype(str)
  ) != list(robot.eef_names):
    raise ValueError("Target EEF order differs from the configured robot")
  if (
    not np.isfinite(target[..., :3][pmask]).all()
    or not np.isfinite(target[..., 3:][omask]).all()
  ):
    raise ValueError("Constrained targets must be finite")
  goal = encode_eef_targets(target, pmask, omask)
  # Row t controls state_t -> state_(t+1), hence target_(t+1).
  goals = np.broadcast_to(goal[None, 1:], (p, t - 1, goal.shape[-1]))
  return {
    "state": state[:, :-1].reshape(-1, 2 * nv),
    "next_state": state[:, 1:].reshape(-1, 2 * nv),
    "token_context": np.empty((p * (t - 1), 0), dtype=np.float32),
    "interval_qvel": interval.reshape(-1, nv).astype(np.float32),
    "kinematic_action": features[:, 1:, :, 0].reshape(-1, nv)[:,
                           robot.active_dofs].copy(),
    "eef_target": goals.reshape(p * (t - 1), -1).copy(),
    "qpos": np.asarray(paths["qpos"])[:, :-1].reshape(-1, robot.model.nq),
    "next_qpos": np.asarray(paths["qpos"])[:, 1:].reshape(-1, robot.model.nq),
    "dt": np.full(p * (t - 1), 1 / fps),
    "clip_id": np.full(p * (t - 1), str(source_id)),
    "candidate_id": np.repeat(np.arange(p), t - 1),
    "transition_index": np.tile(np.arange(t - 1), p),
    "metadata_json": json_array(info),
  }


def merge_transitions(datasets):
  """Concatenate same-robot sources; preserve grouping and reject incompatibility."""
  if not datasets:
    raise ValueError("Need at least one dataset")
  base = metadata(datasets[0])
  keys = set(datasets[0]) - {"metadata_json"}
  for item in datasets[1:]:
    info = metadata(item)
    if keys != set(item) - {"metadata_json"}:
      raise ValueError("Transition schemas differ")
    for key in [
      "model_fingerprint",
      "dt",
      "transition_source",
      "token_context_layout",
      "controller_input",
      "eef_names",
      "eef_target_layout",
      "dof_schema",
      "state_layout",
      "format",
      "action_input_kind",
      "action_layout",
      "action_reference",
      "kinematic_action_semantics",
      "action_semantics",
      "action_scale",
      "action_offset",
      "action_dim",
      "action_dof_indices",
      "action_joint_names",
    ]:
      if info.get(key) != base.get(key):
        raise ValueError(f"Transition metadata differs: {key}")
  result = {key: np.concatenate([item[key] for item in datasets]) for key in keys}
  base["source_ids"] = sorted(set(result["clip_id"].tolist()))
  base["source_id"] = "merged"
  result["metadata_json"] = json_array(base)
  return result
