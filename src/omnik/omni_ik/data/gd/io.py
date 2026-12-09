"""Validated single-path output using the existing build_goal NPZ contract."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from omnik.ik_gen.trajectory import _limit, complete_trajectory
from omnik.omni_ik.data.io import json_array, metadata, read_npz, save_npz
from omnik.omni_ik.data.search import _clock_metadata, _input

_UNSET = object()
_PATH_FIELDS = {
  "qpos", "qvel", "qacc", "eef_poses", "position_error_m",
  "orientation_error_rad", "joint_pos", "root_pos_w", "root_quat_w",
}


def _get(config, key, default=None):
  return config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)


def json_safe(value):
  """Turn diagnostics/configuration into portable JSON, including unknown limits."""
  if dataclasses.is_dataclass(value):
    return json_safe(dataclasses.asdict(value))
  if isinstance(value, dict):
    return {str(key): json_safe(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [json_safe(item) for item in value]
  if isinstance(value, np.ndarray):
    return json_safe(value.tolist())
  if isinstance(value, np.generic):
    return json_safe(value.item())
  if isinstance(value, Path):
    return str(value)
  if isinstance(value, float) and not np.isfinite(value):
    return None
  return value


def file_sha256(path):
  digest = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def _same_file_bytes(first, second):
  if first.stat().st_size != second.stat().st_size:
    return False
  with first.open("rb") as left, second.open("rb") as right:
    while True:
      block = left.read(1024 * 1024)
      if block != right.read(1024 * 1024):
        return False
      if not block:
        return True


def configuration_fingerprint(config):
  encoded = json.dumps(json_safe(config), sort_keys=True, allow_nan=False).encode()
  return hashlib.sha256(encoded).hexdigest()


def resolve_initial_qpos(robot, config):
  initial = _get(config, "initial_qpos")
  if initial is None:
    initial = _get(config, "initial_qpos_file")
  if isinstance(initial, (str, Path)):
    initial = np.load(Path(initial).expanduser(), allow_pickle=False)
    if isinstance(initial, np.lib.npyio.NpzFile):
      initial.close()
      raise ValueError("initial_qpos must be a vector or a non-pickle NPY file")
  if initial is None and _get(config, "startup", "solve_first_target") in {
    "require_default", "require_default_at_first_target",
  }:
    initial = robot.neutral
  if initial is None:
    return None
  initial = np.asarray(initial, dtype=np.float64)
  if initial.shape != (robot.model.nq,) or not np.isfinite(initial).all():
    raise ValueError(f"initial_qpos must be finite [{robot.model.nq}]")
  return initial.copy()


def serialize_episode(
  robot, trajectory, qpos, config, diagnostics=None, *,
  velocity_limits=_UNSET, acceleration_limits=_UNSET,
):
  """Independently validate a complete path and return build_goal-shaped arrays.

  Explicit ``acceleration_limits=None`` disables that hard check. Omitted
  limits follow config, then robot.config, then infinity, like other builders.
  The scheduler normally passes its already resolved full-nv vectors.
  """
  trajectory = dict(trajectory)
  _, time_s, target, pmask, omask = _input(robot, trajectory)
  qpos = np.asarray(qpos, dtype=np.float64)
  if qpos.ndim == 3 and qpos.shape[0] == 1:
    qpos = qpos[0]
  if qpos.shape != (len(time_s), robot.model.nq) or not np.isfinite(qpos).all():
    raise ValueError("serialize_episode requires a finite complete [T,nq] path")
  if velocity_limits is _UNSET:
    velocity_limits = _get(config, "max_velocity")
    if velocity_limits is None:
      velocity_limits = robot.config.get("velocity_limits")
  if acceleration_limits is _UNSET:
    acceleration_limits = _get(config, "max_acceleration")
    if acceleration_limits is None:
      acceleration_limits = robot.config.get("acceleration_limits")
  vlimit = _limit(velocity_limits, robot.model.nv, "max_velocity")
  alimit = _limit(acceleration_limits, robot.model.nv, "max_acceleration")
  fixed = dict(
    trajectory, qpos=qpos, time_s=time_s, eef_poses=target,
    eef_names=np.asarray(robot.eef_names, dtype=str),
    position_constraint_mask=pmask, orientation_constraint_mask=omask,
    pose_mode=np.asarray("absolute"), coordinate_frame=np.asarray("world"),
    quaternion_order=np.asarray("wxyz"),
  )
  checked = complete_trajectory(
    robot, fixed,
    position_tolerance=_get(config, "position_tolerance", 0.01),
    orientation_tolerance=_get(config, "orientation_tolerance", np.deg2rad(2.0)),
    max_velocity=vlimit, max_acceleration=alimit,
    edge_substeps=_get(config, "edge_substeps", 3),
    initial_qpos=resolve_initial_qpos(robot, config),
  )
  result = {
    key: value[None].copy() if key in _PATH_FIELDS else value.copy()
    for key, value in checked.items() if key != "metadata_json"
  }
  interval = np.asarray([
    robot.difference(a, b) / dt
    for a, b, dt in zip(qpos[:-1], qpos[1:], np.diff(time_s), strict=True)
  ], dtype=np.float64).reshape(1, max(0, len(time_s) - 1), robot.model.nv)
  uniform, dt = _clock_metadata(trajectory, time_s)
  diagnostics = {} if diagnostics is None else dict(diagnostics)
  velocity_cost = float(np.sum(interval[0] ** 2 * np.diff(time_s)[:, None]))
  supplied_cost = diagnostics.get("path_cost", velocity_cost)
  path_cost = float(np.asarray(supplied_cost).reshape(-1)[0])
  if not np.isfinite(path_cost):
    raise ValueError("path_cost must be finite")
  result.update(
    interval_qvel=interval,
    path_cost=np.asarray([path_cost], dtype=np.float64),
    selected_candidate_indices=np.zeros((1, len(time_s)), dtype=np.int64),
    dt_s=np.diff(time_s), dt=np.asarray(dt),
    fps=np.asarray(1 / dt if uniform else np.nan),
    model_fingerprint=np.asarray(robot.fingerprint),
  )
  info = metadata(checked)
  info.update(
    format="omniik-build-gd-v1", mode="fixed_goal_projected_lm_single_path",
    solver="projected_lm_dual_eef", frames=len(time_s), returned_paths=1,
    requested_top_k=1, returned_fewer_than_requested=False,
    constraint_mode="fixed_absolute_eef_goal", absolute_drift_bounded=True,
    first_eef_pose_ignored=False,
    relative_goal_anchor="robot.fk(robot.neutral); includes first input delta",
    target_eef_poses_semantics="fixed absolute world goals, never recomposed from solved FK",
    initial_qpos_hard_anchor=resolve_initial_qpos(robot, config) is not None,
    startup_policy=_get(config, "startup", "solve_first_target"),
    endpoint_rest_conditions_assumed=False,
    selected_candidate_indices_semantics="zero identifies the single retained pose at each frame; no candidate graph",
    path_cost_semantics="diagnostic path_cost if supplied, otherwise integral squared interval velocity",
    finite_graph_global_optimum_certified=False,
    global_optimum_certified=False, continuous_global_optimum_certified=False,
    exhaustive_ik_solutions=False, uniform_sampling=uniform,
    fps=1 / dt if uniform else None,
    acceleration_time_convention="centered interior finite differences; endpoints copy nearest interior; T<3 zero",
    interval_velocity_convention="difference(q[t],q[t+1])/dt; no terminal next frame",
    velocity_limits=json_safe(vlimit), velocity_limits_finite=np.isfinite(vlimit).tolist(),
    acceleration_limits=json_safe(alimit), acceleration_limits_finite=np.isfinite(alimit).tolist(),
    final_validation_passed=True,
    final_validator="omnik.ik_gen.trajectory.complete_trajectory prescribed-path branch",
    resolved_config=json_safe(config), config_fingerprint=configuration_fingerprint(config),
    diagnostics=json_safe(diagnostics),
  )
  if "gd_input_metadata_json" in trajectory:
    prepared_info = metadata({"metadata_json": trajectory["gd_input_metadata_json"]})
    for key in (
      "source_trajectory", "input_basis", "source_resampled_frames", "selected_frames",
      "whole_episode", "first_delta_included", "targets_follow_actual_fk",
      "source_joint_fields_used_as_ik_answers",
    ):
      if key in prepared_info:
        info[key] = prepared_info[key]
    result["gd_input_metadata_json"] = np.asarray(trajectory["gd_input_metadata_json"]).copy()
  for key in (
    "resampling_metadata_json", "input_basis_transform_json",
    "preprocessing_metadata_json", "smooth_metadata_json",
  ):
    if key in trajectory:
      result[key] = np.asarray(trajectory[key]).copy()
      info[key.removesuffix("_json")] = metadata({"metadata_json": trajectory[key]})
  for key in (
    "source_trajectory", "input_basis", "whole_episode", "source_resampled_frames",
    "selected_frames", "explicit_max_frames", "source_sha256", "robot_config_sha256",
  ):
    if key in diagnostics:
      info[key] = json_safe(diagnostics[key])
  result["metadata_json"] = json_array(json_safe(info))
  return result


def write_result(path, result, *, overwrite=False):
  path = Path(path).expanduser().resolve()
  save_npz(path, result, force=overwrite)
  return path


def write_json(path, document):
  path = Path(path).expanduser().resolve()
  path.parent.mkdir(parents=True, exist_ok=True)
  fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".pending")
  try:
    with os.fdopen(fd, "w") as stream:
      json.dump(json_safe(document), stream, indent=2, sort_keys=True, allow_nan=False)
      stream.write("\n")
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary, path)
  finally:
    Path(temporary).unlink(missing_ok=True)
  return path


def write_summary(output, report):
  return write_json(Path(output) / "summary.json", report)


def preflight_outputs(
  episodes, output, *, robot_config, overwrite=False, resume=False,
  protected_inputs=(), config=None,
):
  """Resolve jobs and protect all dependencies before constructing any GPU state.

  Resume locates successful files using their summary paths, including files
  already published to DATASET_DIR/joints. It never trusts mere file existence.
  """
  if overwrite and resume:
    raise ValueError("overwrite and resume are mutually exclusive")
  output = Path(output).expanduser().resolve()
  if output.exists() and not output.is_dir():
    raise ValueError("build_gd output must be a directory")
  if isinstance(episodes, (str, Path)):
    source = Path(episodes).expanduser().resolve()
    episodes = [source] if source.is_file() else sorted(source.glob("*.npz"))
  episodes = [Path(path).expanduser().resolve() for path in episodes]
  if not episodes:
    raise ValueError("No NPZ trajectories found")
  if any(not path.is_file() or path.suffix.lower() != ".npz" for path in episodes):
    raise ValueError("build_gd requires existing NPZ episode files")
  if len({path.name for path in episodes}) != len(episodes):
    raise ValueError("Episode basenames must be unique within an output directory")
  robot_config = Path(robot_config).expanduser().resolve()
  protected = {*episodes, robot_config, *(Path(p).expanduser().resolve() for p in protected_inputs)}
  summary = output / "summary.json"
  destinations = [summary, output / "resolved_config.json", output / "robot_layout.json",
                  *(output / "joints" / path.name for path in episodes),
                  *(output / "diagnostics" / f"{index:06d}.json" for index in range(len(episodes)))]
  for destination in destinations:
    if destination.resolve() in protected:
      raise ValueError(f"Output must differ from input dependencies: {destination}")
    if destination.exists() and not (overwrite or resume):
      raise FileExistsError(f"Use --overwrite or --resume for {destination}")
  previous = {}
  if resume and summary.is_file():
    report = json.loads(summary.read_text())
    if report.get("command") != "build_gd":
      raise ValueError("Cannot resume a summary from another command")
    previous = {str(Path(row["input"]).resolve()): row for row in report.get("outputs", [])}
  robot_hash = file_sha256(robot_config)
  jobs = []
  for index, source in enumerate(episodes):
    job = dict(
      input=str(source), path=str(source),
      output=str(output / "joints" / source.name),
      source_sha256=file_sha256(source), robot_config_sha256=robot_hash,
      index=index, resume=False,
    )
    row = previous.get(str(source))
    if resume and row is not None:
      destination = Path(row["output"]).resolve()
      if not destination.is_file():
        raise ValueError(f"Resume output is missing: {destination}")
      saved = read_npz(destination)
      info = metadata(saved)
      if not info.get("final_validation_passed"):
        raise ValueError(f"Resume output lacks independent final validation: {destination}")
      for key in ("source_sha256", "robot_config_sha256"):
        if info.get(key) != job[key]:
          raise ValueError(f"Resume dependency changed ({key}): {source}")
      if config is not None and info.get("config_fingerprint") != configuration_fingerprint(config):
        raise ValueError(f"Resume configuration changed: {source}")
      job.update(output=str(destination), resume=True, previous_output=row)
    elif resume and Path(job["output"]).exists():
      raise ValueError(f"Existing output has no verified resume record: {job['output']}")
    jobs.append(job)
  return jobs


def publish_results(summary_path, joints_dir, *, overwrite=False):
  """Publish only complete successful NPZ files and rewrite their summary paths."""
  summary_path = Path(summary_path).expanduser().resolve()
  joints_dir = Path(joints_dir).expanduser().resolve()
  report = json.loads(summary_path.read_text())
  if report.get("status") not in {"completed", "completed_with_failures"}:
    raise ValueError("build_gd did not complete; refusing to publish partial outputs")
  planned = []
  seen = set()
  for row in report.get("outputs", []):
    source = Path(row["output"]).expanduser().resolve()
    target = joints_dir / source.name
    if target in seen:
      raise ValueError(f"Duplicate published output: {target}")
    seen.add(target)
    if not source.is_file():
      raise FileNotFoundError(source)
    already_copied = source != target and target.exists() and _same_file_bytes(source, target)
    if source != target and target.exists() and not overwrite and not already_copied:
      raise FileExistsError(target)
    # A malformed/partial file must never enter the common training directory.
    saved = read_npz(source)
    if not metadata(saved).get("final_validation_passed"):
      raise ValueError(f"Output is not independently validated: {source}")
    if np.asarray(saved["qpos"]).ndim != 3 or len(saved["qpos"]) != 1:
      raise ValueError(f"Expected a single complete path [1,T,nq]: {source}")
    planned.append((row, source, target, already_copied))
  joints_dir.mkdir(parents=True, exist_ok=True)
  for row, source, target, already_copied in planned:
    if source != target and not already_copied:
      # Preserve an existing published file until its replacement is copied.
      fd, temporary = tempfile.mkstemp(dir=joints_dir, prefix=f".{target.name}.", suffix=".pending")
      os.close(fd)
      try:
        shutil.copyfile(source, temporary)
        if overwrite:
          os.replace(temporary, target)
        else:
          os.link(temporary, target)
      finally:
        Path(temporary).unlink(missing_ok=True)
    row["output"] = str(target)
    # Keep the staging source until its new location is persisted. A crash or
    # failed summary write leaves both copies; equal-byte targets are safe to
    # reuse on the next publication attempt without enabling overwrite.
    write_json(summary_path, report)
    if source != target:
      source.unlink()
  write_json(summary_path, report)
  return report
