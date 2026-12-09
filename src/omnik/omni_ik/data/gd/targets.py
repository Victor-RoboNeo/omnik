"""Integrate all source deltas before resampling fixed absolute hand goals."""

from __future__ import annotations

from pathlib import Path

from omnik.ik_gen.trajectory import load_trajectory
from omnik.omni_ik.data.basis import map_relative_basis
from omnik.omni_ik.data.io import json_array
from omnik.omni_ik.data.search import resample_trajectory


def prepare_episode(robot, source, config):
  if isinstance(source, dict) and "eef_poses" in source:
    raw = dict(source)
    source_path = None
  else:
    source_path = Path(source["input"] if isinstance(source, dict) else source).expanduser().resolve()
    raw = load_trajectory(source_path)
  if "eef_poses" not in raw:
    raise ValueError("build_gd requires named EEF targets")
  # A recorded joint path is not a hidden answer or a target-construction anchor.
  raw = {key: value for key, value in raw.items()
         if key not in {"qpos", "joint_pos", "joint_names", "root_pos_w", "root_quat_w"}}
  mapped = map_relative_basis(raw, config.input_basis)
  prepared = resample_trajectory(robot, mapped, fps=config.fps)
  source_frames = len(prepared["time_s"])
  if config.max_frames is not None:
    for key in ("time_s", "eef_poses", "position_constraint_mask", "orientation_constraint_mask"):
      prepared[key] = prepared[key][:config.max_frames].copy()
  if config.require_dual_full_pose:
    if len(robot.eef_names) != 2:
      raise ValueError("build_gd dual full-pose mode requires exactly two configured EEFs")
    if not prepared["position_constraint_mask"].all() or not prepared["orientation_constraint_mask"].all():
      raise ValueError("Every frame must contain both hand positions and orientations")
  if not len(prepared["time_s"]):
    raise ValueError("No trajectory frames after preprocessing")
  for key in ("input_basis_transform_json", "preprocessing_metadata_json", "smooth_metadata_json"):
    if key in mapped:
      prepared[key] = mapped[key]
  prepared["gd_input_metadata_json"] = json_array({
    "source_trajectory": None if source_path is None else str(source_path),
    "input_basis": config.input_basis,
    "source_resampled_frames": source_frames,
    "selected_frames": len(prepared["time_s"]),
    "whole_episode": len(prepared["time_s"]) == source_frames,
    "first_delta_included": True,
    "targets_follow_actual_fk": False,
    "source_joint_fields_used_as_ik_answers": False,
  })
  return prepared
