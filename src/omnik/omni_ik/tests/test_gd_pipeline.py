"""The process wrapper fills native gaps before build and publishes only success."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from omnik.omni_ik.data.gd import pipeline
from omnik.omni_ik.data.gd.io import write_summary
from omnik.omni_ik.data.io import json_array, read_npz, save_npz


def _h5(path):
  poses = np.zeros((4, 7))
  poses[:, 0] = 0.001
  poses[:, 3] = 1
  with h5py.File(path, "w") as handle:
    for name in ("left_pose", "right_pose"):
      dataset = handle.create_dataset(name, data=poses)
      dataset.attrs["columns"] = "x,y,z,qw,qx,qy,qz"
      dataset.attrs["position_unit"] = "m"
      dataset.attrs["transform"] = "inverse(T_previous)@T_current"
    handle.create_dataset("timestamp_ns", data=np.asarray([0, 16, 32, 80], dtype=np.int64) * 1_000_000)


def _builder(calls):
  def run(argv, log_path, *, cwd, environment):
    calls.append(argv)
    input_dir = Path(argv[argv.index("--input") + 1])
    output_dir = Path(argv[argv.index("--output") + 1])
    assert input_dir.name == "smooth"
    assert (input_dir.parent / "check_report.json").is_file()
    assert (input_dir.parent / "trans_summary.json").is_file()
    assert (input_dir.parent / "smooth_summary.json").is_file()
    log_path.write_text("mocked GPU builder\n")
    # This stub exercises only pipeline orchestration/publication. Native
    # validation is covered by test_gd_io and real GPU tests elsewhere.
    if "--resume" in argv and (output_dir / "summary.json").is_file():
      return 0
    outputs = []
    for source in sorted(input_dir.glob("*.npz")):
      data = read_npz(source)
      assert "smooth_metadata_json" in data
      count = len(data["time_s"])
      destination = output_dir / "joints" / source.name
      save_npz(destination, {
        "qpos": np.zeros((1, count, 3)), "qvel": np.zeros((1, count, 3)),
        "qacc": np.zeros((1, count, 3)), "time_s": data["time_s"],
        "metadata_json": json_array({"final_validation_passed": True}),
      }, force="--overwrite" in argv)
      outputs.append(dict(input=str(source), output=str(destination), frames=count, paths=1))
    write_summary(output_dir, dict(command="build_gd", status="completed", outputs=outputs, failures=[]))
    return 0
  return run


def test_process_preserves_clock_fills_gaps_before_build_and_publishes(tmp_path, monkeypatch):
  raw = tmp_path / "data_h5"
  raw.mkdir()
  recording = raw / "1.h5"
  _h5(recording)
  original = recording.read_bytes()
  robot = tmp_path / "robot.json"
  robot.write_text("{}")
  calls = []
  monkeypatch.setattr(pipeline, "_run_builder", _builder(calls))
  report = pipeline.process_dataset(tmp_path, robot, environment={
    "DEVICES": "cuda:0 cuda:1", "SLOTS": "160", "GOAL_CM": "0.5",
    "RESUME": "0", "OVERWRITE": "0",
  })
  assert report["status"] == "completed"
  assert recording.read_bytes() == original
  converted = read_npz(tmp_path / "check/npz/1.npz")
  smoothed = read_npz(tmp_path / "check/smooth/1.npz")
  np.testing.assert_allclose(converted["time_s"], [0, 0.016, 0.032, 0.080])
  np.testing.assert_allclose(smoothed["time_s"], np.arange(6) * 0.016)
  assert (tmp_path / "joints/1.npz").exists()
  assert not (tmp_path / "check/build_gd/joints/1.npz").exists()
  assert report["outputs"][0]["output"] == str(tmp_path / "joints/1.npz")
  assert "--devices" in calls[0] and "cuda:1" in calls[0]
  assert calls[0][calls[0].index("--position-tolerance") + 1] == "0.005"
  assert "--fps" not in calls[0]  # Algorithm defaults stay in the builder.
  manifest = json.loads((tmp_path / "check/process_gd_manifest.json").read_text())
  assert manifest["preprocessing"]["conversion_clock"] == "preserve_source_timestamps"
  assert manifest["build_argv"] == calls[0]


def test_pipeline_resume_checks_preprocessing_dependencies(tmp_path, monkeypatch):
  recording = tmp_path / "1.h5"
  _h5(recording)
  robot = tmp_path / "robot.json"
  robot.write_text("{}")
  calls = []
  monkeypatch.setattr(pipeline, "_run_builder", _builder(calls))
  env = {"RESUME": "0", "OVERWRITE": "0"}
  pipeline.process_dataset(tmp_path, robot, environment=env)
  with pytest.raises(FileExistsError):
    pipeline.process_dataset(tmp_path, robot, environment=env)
  resumed = pipeline.process_dataset(tmp_path, robot, resume=True, environment=env)
  assert Path(resumed["outputs"][0]["output"]).is_file()
  assert "--resume" in calls[-1]
  with h5py.File(recording, "a") as handle:
    handle["left_pose"][0, 0] = 0.002
  with pytest.raises(ValueError, match="Resume input"):
    pipeline.process_dataset(tmp_path, robot, resume=True, environment=env)


def test_explicit_split_records_retiming_and_requires_both_thresholds(tmp_path, monkeypatch):
  _h5(tmp_path / "1.h5")
  robot = tmp_path / "robot.json"
  robot.write_text("{}")
  calls = []
  monkeypatch.setattr(pipeline, "_run_builder", _builder(calls))
  env = {"SPLIT_CM": "2", "RESUME": "0", "OVERWRITE": "0"}
  with pytest.raises(ValueError, match="supplied together"):
    pipeline.process_dataset(tmp_path, robot, environment=env)
  pipeline.process_dataset(tmp_path, robot, environment=dict(env, SPLIT_DEG="3"))
  manifest = json.loads((tmp_path / "check/process_gd_manifest.json").read_text())
  assert manifest["preprocessing"]["conversion_clock"] == "explicit_trans_split_retime_0.016s"


def test_overwrite_archives_previous_training_outputs(tmp_path, monkeypatch):
  _h5(tmp_path / "1.h5")
  robot = tmp_path / "robot.json"
  robot.write_text("{}")
  monkeypatch.setattr(pipeline, "_run_builder", _builder([]))
  env = {"RESUME": "0", "OVERWRITE": "0"}
  pipeline.process_dataset(tmp_path, robot, environment=env)
  old = tmp_path / "joints/stale.npz"
  old.write_bytes(b"old trajectory")
  pipeline.process_dataset(tmp_path, robot, overwrite=True, environment=env)
  assert not old.exists()
  archived = list((tmp_path / "check/build_gd/previous_joints").rglob("stale.npz"))
  assert len(archived) == 1 and archived[0].read_bytes() == b"old trajectory"
  assert sorted(path.name for path in (tmp_path / "joints").glob("*.npz")) == ["1.npz"]
