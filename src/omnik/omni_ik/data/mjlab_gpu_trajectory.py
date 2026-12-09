"""Independent GPU-build preprocessing and adjacent EEF step limits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from omnik.ik_gen.kinematics import rotation
from omnik.ik_gen.trans import (
  TimestampError,
  _destination,
  _episode,
  _h5_files,
  parse_keys,
)
from omnik.omni_ik.data.io import json_array, save_npz


def frame_step_report(poses, position_mask, orientation_mask, *,
                      position_limit=0.04, orientation_limit=np.deg2rad(7),
                      eef_names=None):
  """Measure endpoint displacement, independently of absolute tracking error.

  Rotations use shortest SO(3) angles, including antipodal quaternions. Only
  adjacent shared constraints are compared; actual FK callers pass all-true
  masks to bound every configured EEF even when a target block is absent.
  """
  if not np.isfinite(position_limit) or position_limit <= 0:
    raise ValueError("max_frame_position_step must be finite and positive")
  if not np.isfinite(orientation_limit) or not 0 < orientation_limit <= np.pi:
    raise ValueError("max_frame_orientation_step must be finite and in (0, pi]")
  poses = np.asarray(poses, dtype=float)
  pmask = np.asarray(position_mask, dtype=bool)
  omask = np.asarray(orientation_mask, dtype=bool)
  if poses.ndim != 3 or poses.shape[-1] != 7 or poses.shape[0] < 1:
    raise ValueError("Frame-step poses must have shape [T, E, 7] with T >= 1")
  if pmask.shape != poses.shape[:2] or omask.shape != poses.shape[:2]:
    raise ValueError("Frame-step masks must have shape [T, E]")
  if (not np.isfinite(poses[..., :3][pmask]).all()
      or not np.isfinite(poses[..., 3:][omask]).all()):
    raise ValueError("Constrained frame-step poses must be finite")
  names = list(eef_names) if eef_names is not None else list(range(poses.shape[1]))
  if len(names) != poses.shape[1]:
    raise ValueError("Frame-step EEF names must match the pose EEF dimension")
  shared_p, shared_o = pmask[:-1] & pmask[1:], omask[:-1] & omask[1:]
  position = np.full(shared_p.shape, np.nan)
  orientation = np.full(shared_o.shape, np.nan)
  position[shared_p] = np.linalg.norm(
    poses[1:, :, :3][shared_p] - poses[:-1, :, :3][shared_p], axis=-1
  )
  if shared_o.any():
    orientation[shared_o] = (
      rotation(poses[:-1, :, 3:][shared_o]).inv()
      * rotation(poses[1:, :, 3:][shared_o])
    ).magnitude()
  bad = (position > position_limit + 1e-10) | (
    orientation > orientation_limit + 1e-10
  )
  violations = []
  for interval, eef in np.argwhere(bad):
    violations.append(dict(
      previous_frame=int(interval),
      frame=int(interval + 1),
      eef=str(names[eef]),
      position_step_m=float(position[interval, eef]) if shared_p[interval, eef] else None,
      orientation_step_rad=float(orientation[interval, eef]) if shared_o[interval, eef] else None,
    ))
  return dict(
    position_limit_m=float(position_limit),
    orientation_limit_rad=float(orientation_limit),
    max_position_step_m=float(position[shared_p].max()) if shared_p.any() else None,
    max_orientation_step_rad=float(orientation[shared_o].max()) if shared_o.any() else None,
    violating_frames=sorted({item["frame"] for item in violations}),
    violations=violations,
    checked_intervals=max(0, len(poses) - 1),
  )


def prepare_h5(source, output, *, threshold_cm=2.0, rotation_deg=3.0,
               source_fps=60.0):
  """Split with the existing trans algorithm and write an explicit 60 Hz clock.

  The shared converter keeps its existing 16 ms behavior. Only these newly
  created GPU-build inputs receive arange(T)/source_fps timestamps. No source
  H5, preexisting NPZ, or shared preprocessing code is modified.
  """
  for label, value in (("threshold_cm", threshold_cm), ("rotation_deg", rotation_deg),
                       ("source_fps", source_fps)):
    if not np.isfinite(value) or value <= 0:
      raise ValueError(f"{label} must be finite and positive")
  source = Path(source).expanduser().resolve()
  output = Path(output).expanduser().resolve()
  root, episodes = _h5_files(source)
  destinations = [_destination(root, episode, output) for episode in episodes]
  report_path = (output.parent if root.is_file() else output) / "preprocessing_report.json"
  for path in destinations + [report_path]:
    if path.exists():
      raise FileExistsError(f"Use a new GPU preprocessing output: {path}")
  pairs = parse_keys(["left_pose", "right_pose"])
  report = dict(
    command="build_mjlab_gpu_preprocess",
    input=str(source),
    threshold_cm=float(threshold_cm),
    rotation_deg=float(rotation_deg),
    source_fps=float(source_fps),
    output_dt_s=1.0 / source_fps,
    outputs=[],
    failures=[],
  )
  for episode, destination in zip(episodes, destinations, strict=True):
    try:
      arrays = _episode(episode, pairs, threshold_cm, rotation_deg)
    except TimestampError as error:
      report["failures"].append(dict(input=str(episode), error=str(error)))
      continue
    arrays["time_s"] = np.arange(len(arrays["eef_poses"]), dtype=float) / source_fps
    arrays["preprocessing_metadata_json"] = json_array(dict(
      source_h5=str(episode),
      threshold_cm=float(threshold_cm),
      rotation_deg=float(rotation_deg),
      source_fps=float(source_fps),
      output_dt_s=1.0 / source_fps,
      clock="explicit uniform split clock; source timestamps validated by trans",
      delta_splitting="existing omnik.ik_gen.trans; synchronized hands",
    ))
    save_npz(destination, arrays)
    report["outputs"].append(dict(
      input=str(episode), output=str(destination), frames=len(arrays["time_s"])
    ))
  report["status"] = "completed_with_failures" if report["failures"] else "completed"
  report_path.parent.mkdir(parents=True, exist_ok=True)
  report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
  return report


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--input", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--threshold-cm", type=float, default=2.0)
  parser.add_argument("--rotation-deg", type=float, default=3.0)
  parser.add_argument("--source-fps", type=float, default=60.0)
  args = parser.parse_args()
  report = prepare_h5(args.input, args.output, threshold_cm=args.threshold_cm,
                      rotation_deg=args.rotation_deg, source_fps=args.source_fps)
  print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
  return 2 if report["failures"] else 0


if __name__ == "__main__":
  raise SystemExit(main())
