"""Dataset-local raw check → conversion → gap filling → GPU build → publication."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import time

import numpy as np

from omnik.omni_ik.data.gd.io import file_sha256, publish_results, write_json
from omnik.omni_ik.data.io import read_npz, save_npz


def _positive(value, label):
  number = float(value)
  if not np.isfinite(number) or number <= 0:
    raise ValueError(f"{label} must be finite and positive")
  return number


def _enabled(value):
  if value is None:
    return False
  if str(value).lower() in {"1", "true", "yes", "on"}:
    return True
  if str(value).lower() in {"0", "false", "no", "off", ""}:
    return False
  raise ValueError(f"Expected a boolean environment value, got {value!r}")


def _words(value):
  return shlex.split(str(value).replace(",", " "))


def _build_overrides(environment, devices):
  args = []
  if devices:
    args.extend(("--devices", *devices))
  for variable, flag in (("SLOTS", "--slots"), ("FPS", "--fps"), ("SEED", "--seed")):
    if environment.get(variable):
      args.extend((flag, str(environment[variable])))
  if environment.get("POSITION_TOLERANCE") and environment.get("GOAL_CM"):
    raise ValueError("Set only one of POSITION_TOLERANCE and GOAL_CM")
  if environment.get("POSITION_TOLERANCE"):
    args.extend(("--position-tolerance", str(_positive(environment["POSITION_TOLERANCE"], "POSITION_TOLERANCE"))))
  elif environment.get("GOAL_CM"):
    args.extend(("--position-tolerance", str(_positive(environment["GOAL_CM"], "GOAL_CM") / 100)))
  if environment.get("GOAL_DEG"):
    args.extend(("--orientation-tolerance-deg", str(_positive(environment["GOAL_DEG"], "GOAL_DEG"))))
  for variable, flag in (("MAX_VELOCITY", "--max-velocity"), ("MAX_ACCELERATION", "--max-acceleration")):
    if environment.get(variable):
      args.extend((flag, *_words(environment[variable])))
  return args


def _run_builder(argv, log_path, *, cwd, environment):
  with Path(log_path).open("w") as stream:
    return subprocess.run(
      argv, cwd=cwd, env=environment, stdout=stream, stderr=subprocess.STDOUT,
      check=False,
    ).returncode


def _preprocess(raw_dir, sources, npz_dir, smooth_dir, check_dir, preprocessing):
  from omnik.ik_gen.trans import trans
  from omnik.omni_ik.data.check_data import check_data
  from omnik.omni_ik.data.smooth import smooth_trajectory

  failures, converted, smoothed = [], [], []
  if sources[0].suffix.lower() == ".h5":
    # Match existing processing scripts: only the selected top-level H5 files.
    with tempfile.TemporaryDirectory(prefix="omnik-process-gd-raw-") as name:
      staging = Path(name)
      for source in sources:
        (staging / source.name).symlink_to(source)
      checked = check_data(
        staging, check_dir / "check_report.json",
        threshold_cm=preprocessing["threshold_cm"],
        max_dt_ms=preprocessing["max_dt_ms"],
        rotation_deg=preprocessing["check_rotation_deg"],
      )
    report_path = check_dir / "check_report.json"
    report = json.loads(report_path.read_text())
    report["input_dir"] = str(raw_dir)
    write_json(report_path, report)
    write_json(check_dir / "check_summary.json", checked)
    for source in sources:
      destination = npz_dir / f"{source.stem}.npz"
      try:
        written, errors, skipped = trans(
          source, ["left_pose", "right_pose"], destination,
          force=True, threshold_cm=preprocessing["split_cm"],
          rotation_deg=preprocessing["split_deg"],
        )
        converted.extend(Path(path) for path in written)
        failures.extend(dict(input=str(source), stage="trans", error=str(item["error"])) for item in errors)
        if skipped:
          raise RuntimeError("Unexpected skipped conversion in isolated staging")
      except (ValueError, RuntimeError, OSError) as error:
        failures.append(dict(input=str(source), stage="trans", error=f"{type(error).__name__}: {error}"))
  else:
    write_json(check_dir / "check_report.json", {
      "input_dir": str(raw_dir), "status": "not_applicable_npz_input",
      "rule": "H5 raw jump check is unavailable for preconverted NPZ input",
    })
    for source in sources:
      destination = npz_dir / source.name
      shutil.copyfile(source, destination)
      converted.append(destination)
  write_json(check_dir / "trans_summary.json", {
    "written": [str(check_dir / "npz" / path.name) for path in converted], "failures": failures,
    "clock": preprocessing["conversion_clock"],
  })
  for source in converted:
    try:
      original = read_npz(source)
      smooth = smooth_trajectory(original)
      # Preserve provenance through resampling in build_gd.
      smooth["preprocessing_metadata_json"] = np.asarray(json.dumps({
        "pipeline": "process_gd", "source_npz": str(check_dir / "npz" / source.name),
        "smooth": json.loads(str(smooth.get("smooth_metadata_json", "{}"))),
        "conversion_clock": preprocessing["conversion_clock"],
      }, allow_nan=False))
      destination = smooth_dir / source.name
      save_npz(destination, smooth, force=True)
      smoothed.append(dict(
        input=str(check_dir / "npz" / source.name),
        output=str(check_dir / "smooth" / source.name),
        source_frames=len(original["time_s"]), frames=len(smooth["time_s"]),
        inserted_frames=len(smooth["time_s"]) - len(original["time_s"]),
      ))
    except (ValueError, RuntimeError, OSError) as error:
      failures.append(dict(input=str(check_dir / "npz" / source.name), stage="smooth", error=f"{type(error).__name__}: {error}"))
  write_json(check_dir / "smooth_summary.json", {"outputs": smoothed, "failures": failures})
  return failures, smoothed


def process_dataset(
  dataset_dir, robot_config=None, *, python_bin=None, devices=None,
  config_path=None, overwrite=False, resume=False, environment=None,
):
  """Process DATASET_DIR and publish successes at DATASET_DIR/joints/*.npz.

  The source clock is preserved by default. Explicit SPLIT_CM/SPLIT_DEG opt
  into trans's existing 16 ms retimed split behavior and record that choice.
  Algorithm defaults belong to build_gd's config/CLI, not to this wrapper.
  """
  env = dict(os.environ)
  if environment is not None:
    env.update({key: str(value) for key, value in environment.items()})
  overwrite = bool(overwrite or _enabled(env.get("OVERWRITE")))
  resume = bool(resume or _enabled(env.get("RESUME")))
  if overwrite and resume:
    raise ValueError("OVERWRITE and RESUME are mutually exclusive")
  project_dir = Path(__file__).resolve().parents[5]
  dataset_dir = Path(dataset_dir).expanduser().resolve(strict=True)
  if not dataset_dir.is_dir():
    raise ValueError("DATASET_DIR must be a directory")
  robot_config = Path(robot_config or project_dir / "src/omnik/ik_gen/examples/bi_home.json").expanduser().resolve(strict=True)
  raw_dir = dataset_dir / "data_h5" if (dataset_dir / "data_h5").is_dir() else dataset_dir
  sources = sorted(path.resolve() for path in raw_dir.glob("*.h5") if path.is_file())
  if not sources:
    npz_source = dataset_dir / "data_npz" if (dataset_dir / "data_npz").is_dir() else dataset_dir
    sources = sorted(path.resolve() for path in npz_source.glob("*.npz") if path.is_file())
    raw_dir = npz_source
  if not sources:
    raise ValueError(f"No top-level H5 or source NPZ episodes in {raw_dir}")
  check_dir = dataset_dir / "check"
  npz_dir, smooth_dir = check_dir / "npz", check_dir / "smooth"
  build_dir, joints_dir = check_dir / "build_gd", dataset_dir / "joints"
  manifest_path = check_dir / "process_gd_manifest.json"
  config_path = config_path or env.get("GD_CONFIG")
  if config_path:
    config_path = Path(config_path).expanduser().resolve(strict=True)
  if devices is None:
    devices = _words(env["DEVICES"]) if env.get("DEVICES") else None
  split_cm = _positive(env["SPLIT_CM"], "SPLIT_CM") if env.get("SPLIT_CM") else None
  split_deg = _positive(env["SPLIT_DEG"], "SPLIT_DEG") if env.get("SPLIT_DEG") else None
  if (split_cm is None) != (split_deg is None):
    raise ValueError("SPLIT_CM and SPLIT_DEG must be supplied together")
  preprocessing = {
    "threshold_cm": _positive(env.get("THRESHOLD_CM", 10), "THRESHOLD_CM"),
    "check_rotation_deg": _positive(env.get("CHECK_ROTATION_DEG", 6), "CHECK_ROTATION_DEG"),
    "max_dt_ms": _positive(env.get("CHECK_MAX_DT_MS", 1000 / 30), "CHECK_MAX_DT_MS"),
    "split_cm": split_cm, "split_deg": split_deg,
    "conversion_clock": "preserve_source_timestamps" if split_cm is None else "explicit_trans_split_retime_0.016s",
    "smoothing": "existing_smooth_trajectory_native_gap_fill",
  }
  dependencies = {str(path): file_sha256(path) for path in [*sources, robot_config]}
  if config_path:
    dependencies[str(config_path)] = file_sha256(config_path)
  if not resume and not overwrite:
    for folder in (npz_dir, smooth_dir, joints_dir, build_dir / "joints"):
      if folder.exists() and any(folder.glob("*.npz")):
        raise FileExistsError(f"Output contains NPZ files: {folder}; use OVERWRITE=1 or RESUME=1")
    for path in (manifest_path, build_dir / "summary.json"):
      if path.exists():
        raise FileExistsError(f"Output exists: {path}; use OVERWRITE=1 or RESUME=1")
  prior = None
  if resume:
    if not manifest_path.is_file():
      raise ValueError("RESUME requires process_gd_manifest.json from the same pipeline")
    prior = json.loads(manifest_path.read_text())
    if prior.get("dependencies") != dependencies or prior.get("preprocessing") != preprocessing:
      raise ValueError("Resume input, model, config or preprocessing settings changed")
    if not prior.get("artifacts"):
      raise ValueError("Preprocessing was incomplete; use OVERWRITE=1 to rebuild it")
    for path, digest in prior["artifacts"].items():
      if not Path(path).is_file() or file_sha256(path) != digest:
        raise ValueError(f"Resume preprocessing output changed or is missing: {path}")
  for path in [*sources, robot_config, *([config_path] if config_path else [])]:
    if path in {manifest_path, build_dir / "summary.json"} or path.parent in {npz_dir, smooth_dir, joints_dir}:
      raise ValueError(f"Pipeline output must differ from source dependencies: {path}")
  check_dir.mkdir(parents=True, exist_ok=True)
  overrides = _build_overrides(env, devices)
  manifest = dict(
    command="process_gd", status="running", dataset_dir=str(dataset_dir),
    robot_config=str(robot_config), dependencies=dependencies,
    preprocessing=preprocessing, build_overrides=overrides,
    started_unix_s=time(), source_episodes=len(sources),
  )
  write_json(manifest_path, manifest)
  if prior:
    failures = prior.get("preprocessing_failures", [])
    manifest["artifacts"] = prior["artifacts"]
  else:
    # Temporary stages prevent leftovers from a previous attempt joining this run.
    with tempfile.TemporaryDirectory(dir=check_dir, prefix=".gd-preprocess-") as name:
      temporary = Path(name)
      converted_stage, smooth_stage = temporary / "npz", temporary / "smooth"
      converted_stage.mkdir()
      smooth_stage.mkdir()
      failures, smoothed = _preprocess(raw_dir, sources, converted_stage, smooth_stage, check_dir, preprocessing)
      if not smoothed:
        manifest.update(status="failed_preprocessing", preprocessing_failures=failures)
        write_json(manifest_path, manifest)
        raise ValueError("No usable smoothed EEF trajectories; see check/smooth_summary.json")
      for stage, destination in ((converted_stage, npz_dir), (smooth_stage, smooth_dir)):
        destination.mkdir(parents=True, exist_ok=True)
        for stale in destination.glob("*.npz"):
          if not (stage / stale.name).exists():
            archive = check_dir / "build_gd" / "previous_preprocessing"
            archive.mkdir(parents=True, exist_ok=True)
            shutil.move(stale, archive / f"{destination.name}-{stale.name}-{time_ns_id()}")
        for source in stage.glob("*.npz"):
          os.replace(source, destination / source.name)
      manifest["artifacts"] = {
        str(path): file_sha256(path)
        for folder in (npz_dir, smooth_dir) for path in sorted(folder.glob("*.npz"))
      }
  manifest["preprocessing_failures"] = failures
  default_python = project_dir / ".venv/bin/python"
  python_bin = str(python_bin or env.get("PYTHON") or (default_python if default_python.exists() else sys.executable))
  argv = [
    python_bin, "-m", "omnik.omni_ik", "build_gd",
    "--robot", str(robot_config), "--input", str(smooth_dir),
    "--output", str(build_dir), "--input-basis", "robot",
  ]
  if config_path:
    argv.extend(("--config", str(config_path)))
  argv.extend(overrides)
  if overwrite:
    argv.append("--overwrite")
  elif resume:
    argv.append("--resume")
  manifest["build_argv"] = argv
  write_json(manifest_path, manifest)
  env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
  env.setdefault("OPENBLAS_NUM_THREADS", "1")
  status = _run_builder(argv, check_dir / "build_gd_run.json", cwd=project_dir, environment=env)
  summary_path = build_dir / "summary.json"
  if status not in (0, 2) or not summary_path.is_file():
    manifest.update(status="failed_build", build_exit_code=status)
    write_json(manifest_path, manifest)
    raise RuntimeError(f"build_gd failed (exit {status}); see {check_dir / 'build_gd_run.json'}")
  if overwrite and joints_dir.exists():
    archive = build_dir / "previous_joints" / time_ns_id()
    previous = list(joints_dir.glob("*.npz"))
    if previous:
      archive.mkdir(parents=True, exist_ok=True)
      for path in previous:
        shutil.move(path, archive / path.name)
  report = publish_results(summary_path, joints_dir, overwrite=overwrite)
  report["preprocessing_failures"] = failures
  report["source_total_episodes"] = len(sources)
  report["pipeline_manifest"] = str(manifest_path)
  if failures:
    report["status"] = "completed_with_failures"
  write_json(summary_path, report)
  manifest.update(status=report["status"], build_exit_code=status, finished_unix_s=time())
  write_json(manifest_path, manifest)
  return report


def time_ns_id():
  # A unique, filesystem-safe archive name without affecting the solver seed.
  import uuid

  return uuid.uuid4().hex


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("dataset_dir", help="Dataset containing H5 files or data_h5/")
  parser.add_argument("robot_json", nargs="?")
  args = parser.parse_args(argv)
  try:
    report = process_dataset(args.dataset_dir, args.robot_json)
  except (ValueError, RuntimeError, OSError) as error:
    print(f"process_gd: {type(error).__name__}: {error}", file=sys.stderr)
    return 1
  print(json.dumps(report, indent=2, allow_nan=False))
  return 2 if report.get("failures") or report.get("preprocessing_failures") else 0


if __name__ == "__main__":
  raise SystemExit(main())
