"""Report native H5 pose jumps within one 30 Hz period. Never changes H5 files."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import h5py
import numpy as np


def _scan_file(path, threshold_cm, max_dt_ms, rotation_deg=None):
  with h5py.File(path, "r") as handle:
    stamps = np.asarray(handle["timestamp_ns"], dtype=np.int64)
    poses = {}
    for hand in ("left", "right"):
      dataset = handle[hand + "_pose"]
      transform = dataset.attrs.get("transform", "")
      if "".join(str(transform).split()) != "inverse(T_previous)@T_current":
        raise ValueError(f"{hand}_pose must contain relative SE(3) increments")
      if dataset.attrs.get("position_unit") != "m":
        raise ValueError(f"{hand}_pose position_unit must be m")
      if dataset.attrs.get("columns") != "x,y,z,qx,qy,qz,qw":
        raise ValueError(f"{hand}_pose columns must be x,y,z,qx,qy,qz,qw")
      poses[hand] = np.asarray(dataset, dtype=np.float64)
  if stamps.ndim != 1 or any(pose.shape != (len(stamps), 7) for pose in poses.values()):
    raise ValueError("Expected timestamp_ns[T] and left_pose/right_pose[T,7]")
  if any(
    not np.isfinite(pose).all() or np.any(np.linalg.norm(pose[:, 3:], axis=1) == 0)
    for pose in poses.values()
  ):
    raise ValueError("Pose contains nonfinite values or zero quaternions")

  dt_ms = np.diff(stamps).astype(np.float64) / 1e6
  positive = dt_ms[dt_ms > 0]
  nominal_ms = None
  if len(positive):
    bins = np.rint(positive).astype(np.int64)
    values, counts = np.unique(bins, return_counts=True)
    nominal_ms = float(np.median(positive[bins == values[np.argmax(counts)]]))
  nonincreasing = dt_ms <= 0
  long_gap = dt_ms >= 1.5 * nominal_ms if nominal_ms is not None else np.zeros(len(dt_ms), bool)
  valid = ~(nonincreasing | long_gap) & (dt_ms <= max_dt_ms + 1e-9)

  measured = {}
  flagged = np.zeros(len(dt_ms), dtype=bool)
  for hand, pose in poses.items():
    distance_m = np.linalg.norm(pose[1:, :3], axis=1)
    quat = pose[1:, 3:]
    angle = np.degrees(2 * np.arctan2(np.linalg.norm(quat[:, :3], axis=1), np.abs(quat[:, 3])))
    position_bad = distance_m > threshold_cm / 100
    rotation_bad = angle > rotation_deg if rotation_deg is not None else np.zeros(len(dt_ms), bool)
    flagged |= position_bad | rotation_bad
    measured[hand] = (distance_m, angle, position_bad, rotation_bad)

  jumps = []
  for raw_index in np.flatnonzero(valid & flagged):
    index = int(raw_index)
    item = {
      "from_frame": index + 1,
      "to_frame": index + 2,
      "from_index": index,
      "to_index": index + 1,
      "from_timestamp_ns": int(stamps[index]),
      "to_timestamp_ns": int(stamps[index + 1]),
      "dt_ms": float(dt_ms[index]),
      "triggered_hands": [],
    }
    for hand in ("left", "right"):
      distance, angle, position_bad, rotation_bad = measured[hand]
      item[hand] = {
        "displacement_cm": float(distance[index] * 100),
        "rotation_deg": float(angle[index]),
        "delta_xyz_cm": (poses[hand][index + 1, :3] * 100).tolist(),
        "translation_exceeds_threshold": bool(position_bad[index]),
        "rotation_exceeds_threshold": bool(rotation_bad[index]),
      }
      if position_bad[index] or rotation_bad[index]:
        item["triggered_hands"].append(hand)
    jumps.append(item)
  return {
    "source_frames": len(stamps),
    "nominal_dt_ms": nominal_ms,
    "valid_intervals": int(valid.sum()),
    "excluded_long_gap_intervals": int(long_gap.sum()),
    "excluded_nonincreasing_intervals": int(nonincreasing.sum()),
    "excluded_over_max_dt_intervals": int(
      (~(nonincreasing | long_gap) & (dt_ms > max_dt_ms + 1e-9)).sum()
    ),
    "jump_count": len(jumps),
    "jumps": jumps,
  }


def check_data(input_dir, output=None, threshold_cm=10.0, max_dt_ms=1000 / 30, rotation_deg=None):
  """Scan every ``*.h5`` under ``input_dir`` and write the JSON report.

  A jump is an adjacent step with ``0 < dt <= max_dt_ms`` whose translation,
  or optional rotation, exceeds the threshold. Returns the summary, including
  the report path. ``failed_files`` counts episodes that could not be read.
  """
  for name, value in (
    ("threshold_cm", threshold_cm),
    ("max_dt_ms", max_dt_ms),
    ("rotation_deg", rotation_deg),
  ):
    if value is not None and (not np.isfinite(value) or value <= 0):
      raise ValueError(f"{name} must be finite and positive")
  root = Path(input_dir).expanduser().resolve()
  if not root.is_dir():
    raise ValueError(f"Not a directory: {root}")
  paths = sorted(root.rglob("*.h5"))
  if not paths:
    raise ValueError(f"No H5 files under {root}")
  destination = Path(output).expanduser().resolve() if output else root / "filter_report.json"
  if destination in paths:
    raise ValueError("Output must not overwrite an input H5 file")
  summary = {
    "h5_files": len(paths),
    "scanned_files": 0,
    "flagged_files": 0,
    "source_frames": 0,
    "valid_intervals": 0,
    "jump_intervals": 0,
    "excluded_long_gap_intervals": 0,
    "excluded_nonincreasing_intervals": 0,
    "excluded_over_max_dt_intervals": 0,
  }
  report = {
    "input_dir": str(root),
    "threshold_cm": threshold_cm,
    "rotation_threshold_deg": rotation_deg,
    "max_dt_ms": max_dt_ms,
    "frame_numbers_are_1_based": True,
    "rule": (
      "Either hand exceeds translation threshold (or optional rotation threshold); "
      "0 < dt <= max_dt_ms; no resampling; repeated files counted separately"
    ),
    "timestamp_break_rule": (
      "dt <= 0 or dt >= 1.5 times per-file modal interval (1ms bin, median within winning bin)"
    ),
    "delta_xyz_frame": "previous handle frame; displacement magnitude is frame invariant",
    "summary": summary,
    "flagged_files": [],
    "errors": [],
  }
  for path in paths:
    try:
      result = _scan_file(path, threshold_cm, max_dt_ms, rotation_deg)
    except (OSError, KeyError, ValueError, TypeError) as error:
      report["errors"].append({"file": str(path.relative_to(root)), "error": str(error)})
      continue
    summary["scanned_files"] += 1
    for key in (
      "source_frames",
      "valid_intervals",
      "excluded_long_gap_intervals",
      "excluded_nonincreasing_intervals",
      "excluded_over_max_dt_intervals",
    ):
      summary[key] += result[key]
    if result["jumps"]:
      summary["flagged_files"] += 1
      summary["jump_intervals"] += result["jump_count"]
      report["flagged_files"].append({"file": str(path.relative_to(root)), **result})
  summary["failed_files"] = len(report["errors"])
  destination.parent.mkdir(parents=True, exist_ok=True)
  destination.write_text(
    json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    encoding="utf-8",
  )
  return {**summary, "output": str(destination)}


def _drop_indices(entry):
  drops = set()
  for jump in entry.get("jumps", []):
    index = jump.get("to_index")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
      raise ValueError(f"{entry.get('file')}: jump to_index must be a non-negative integer")
    drops.add(index)
  return drops


def _segments(length, drops):
  """Contiguous kept ranges, excluding the frame that stores each bad delta."""
  ranges = []
  start = None
  for index in range(length):
    if index in drops:
      if start is not None:
        ranges.append((start, index))
        start = None
      continue
    if start is None:
      start = index
  if start is not None:
    ranges.append((start, length))
  return [(begin, end) for begin, end in ranges if end - begin >= 2]


def _write_slice(source, destination, begin, end, frames):
  destination.parent.mkdir(parents=True, exist_ok=True)
  with h5py.File(source, "r") as src, h5py.File(destination, "w") as dst:
    for name, value in src.attrs.items():
      dst.attrs[name] = value
    for name, dataset in src.items():
      data = dataset[()]
      if getattr(data, "shape", ())[:1] == (frames,):
        data = data[begin:end]
      out = dst.create_dataset(name, data=data)
      for key, value in dataset.attrs.items():
        out.attrs[key] = value


def filter_data(input_dir, report, output_dir):
  """Copy episodes that the check report accepts, and cut listed jumps out of the rest.

  ``to_index`` is the row whose relative pose is the unqualified step. That row
  is dropped. Each contiguous remainder with at least two frames is written on
  its own, so a later delta is not applied after the wrong predecessor.
  Unlisted episodes are copied unchanged. Episodes in ``errors`` are left out.
  """
  root = Path(input_dir).expanduser().resolve()
  destination = Path(output_dir).expanduser().resolve()
  report_path = Path(report).expanduser().resolve()
  if not root.is_dir():
    raise ValueError(f"Not a directory: {root}")
  if not report_path.is_file():
    raise ValueError(f"Report does not exist: {report_path}")
  if destination == root or root in destination.parents:
    raise ValueError("Output directory must be outside the input directory")
  document = json.loads(report_path.read_text(encoding="utf-8"))
  if not isinstance(document, dict):
    raise ValueError("Report must be a JSON object")
  flagged = {}
  for entry in document.get("flagged_files", []):
    name = entry.get("file")
    if not isinstance(name, str) or not name:
      raise ValueError("Each flagged file needs a relative file path")
    flagged[Path(name).as_posix()] = _drop_indices(entry)
  failed = set()
  for entry in document.get("errors", []):
    name = entry.get("file")
    if isinstance(name, str) and name:
      failed.add(Path(name).as_posix())
  paths = sorted(path for path in root.rglob("*.h5") if path.is_file())
  if not paths:
    raise ValueError(f"No H5 files under {root}")
  copied = []
  written = []
  dropped_frames = 0
  skipped_errors = []
  empty = []
  for path in paths:
    relative = path.relative_to(root).as_posix()
    if relative in failed:
      skipped_errors.append(relative)
      continue
    if relative not in flagged:
      target = destination / relative
      target.parent.mkdir(parents=True, exist_ok=True)
      shutil.copy2(path, target)
      copied.append(relative)
      continue
    with h5py.File(path, "r") as handle:
      if "timestamp_ns" not in handle:
        raise ValueError(f"{relative} is missing timestamp_ns")
      frames = int(handle["timestamp_ns"].shape[0])
    drops = {index for index in flagged[relative] if index < frames}
    unknown = flagged[relative] - drops
    if unknown:
      raise ValueError(f"{relative}: jump index outside 0..{frames - 1}: {sorted(unknown)}")
    dropped_frames += len(drops)
    segments = _segments(frames, drops)
    if not segments:
      empty.append(relative)
      continue
    for number, (begin, end) in enumerate(segments):
      target = destination / relative if len(segments) == 1 and not drops else (
        destination / path.relative_to(root).parent / f"{path.stem}_{number:03d}{path.suffix}"
      )
      _write_slice(path, target, begin, end, frames)
      written.append({
        "source": relative,
        "output": target.relative_to(destination).as_posix(),
        "begin": begin,
        "end": end,
        "frames": end - begin,
      })
  return {
    "input_dir": str(root),
    "report": str(report_path),
    "output_dir": str(destination),
    "copied_files": len(copied),
    "written_segments": len(written),
    "dropped_frames": dropped_frames,
    "skipped_errors": skipped_errors,
    "skipped_empty": empty,
    "outputs": copied + [item["output"] for item in written],
  }
