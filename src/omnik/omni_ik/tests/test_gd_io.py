"""Native final validation, existing training schema, and safe publication."""

import json
from pathlib import Path

import numpy as np
import pytest

from omnik.ik_gen import RobotModel
from omnik.omni_ik.data.data import load_dataset, make_transitions
from omnik.omni_ik.data.gd.io import (
  file_sha256,
  preflight_outputs,
  publish_results,
  serialize_episode,
  write_result,
  write_summary,
)
from omnik.omni_ik.data.io import json_array, metadata


@pytest.fixture
def gd_io_robot(tmp_path):
  model = tmp_path / "robot.xml"
  model.write_text("""<mujoco><worldbody><body name="torso">
    <joint name="waist" type="slide" axis="1 0 0" range="-1 1"/>
    <geom type="sphere" size="0.01" mass="1"/>
    <body name="left" pos="0 0.1 0">
      <joint name="left_arm" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size="0.01" mass="1"/><site name="left_tcp"/>
    </body><body name="right" pos="0 -0.1 0">
      <joint name="right_arm" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size="0.01" mass="1"/><site name="right_tcp"/>
    </body></body></worldbody></mujoco>""")
  config = tmp_path / "robot.json"
  config.write_text(json.dumps({
    "model_path": str(model), "active_joints": ["waist", "left_arm", "right_arm"],
    "end_effectors": {"left_wrist": {"site": "left_tcp"}, "right_wrist": {"site": "right_tcp"}},
    "collision_check": False,
  }))
  return RobotModel(config), config


def _path(robot):
  qpos = np.repeat(robot.neutral[None], 4, axis=0)
  qpos[:, robot.active_qpos] += np.arange(4)[:, None] * [0.001, 0.002, -0.001]
  trajectory = dict(
    time_s=np.arange(4, dtype=float) / 30,
    eef_names=np.asarray(robot.eef_names, dtype=str),
    eef_poses=np.asarray([robot.fk(q) for q in qpos]),
    pose_mode=np.asarray("absolute"), coordinate_frame=np.asarray("world"),
    quaternion_order=np.asarray("wxyz"), fps=np.asarray(30.0),
  )
  config = dict(position_tolerance=0.0001, orientation_tolerance=0.001,
                edge_substeps=3, seed=0, startup="solve_first_target")
  return trajectory, qpos, config


def test_serialization_matches_build_goal_axes_and_trains(gd_io_robot, tmp_path):
  robot, robot_path = gd_io_robot
  trajectory, qpos, config = _path(robot)
  result = serialize_episode(robot, trajectory, qpos, config)
  for key in ("qpos", "qvel", "qacc", "joint_pos"):
    assert result[key].shape == (1, 4, 3)
    assert result[key].dtype == np.float64
  assert result["eef_poses"].shape == (1, 4, 2, 7)
  assert result["target_eef_poses"].shape == (4, 2, 7)
  assert result["position_error_m"].shape == result["orientation_error_rad"].shape == (1, 4, 2)
  assert result["position_constraint_mask"].dtype == np.bool_
  assert result["dt_s"].shape == (3,)
  assert result["dt"].shape == result["fps"].shape == ()
  assert result["interval_qvel"].shape == (1, 3, 3)
  assert result["selected_candidate_indices"].shape == (1, 4)
  assert result["selected_candidate_indices"].dtype == np.int64
  np.testing.assert_allclose(result["target_eef_poses"], trajectory["eef_poses"])
  assert metadata(result)["final_validation_passed"]
  assert not metadata(result)["finite_graph_global_optimum_certified"]
  assert metadata(result)["velocity_limits"] == [None, None, None]
  values = make_transitions(robot, result, fps=30)
  assert values["qpos"].shape == (3, 3)
  assert values["eef_target"].shape == (3, 22)
  folder = tmp_path / "joints"
  write_result(folder / "motion.npz", result)
  loaded = load_dataset(folder, robot_config=robot_path)
  np.testing.assert_allclose(loaded["qpos"], values["qpos"])


def test_prepared_source_and_prefix_metadata_survive_serialization(gd_io_robot):
  robot, _ = gd_io_robot
  trajectory, qpos, config = _path(robot)
  trajectory["gd_input_metadata_json"] = json_array(dict(
    source_trajectory="source.npz", input_basis="robot",
    source_resampled_frames=700, selected_frames=4, whole_episode=False,
    first_delta_included=True, targets_follow_actual_fk=False,
  ))
  result = serialize_episode(robot, trajectory, qpos, config)
  info = metadata(result)
  assert info["source_resampled_frames"] == 700
  assert info["selected_frames"] == 4 and info["whole_episode"] is False
  assert "gd_input_metadata_json" in result


def test_bad_path_and_hard_startup_fail_independent_validation(gd_io_robot):
  robot, _ = gd_io_robot
  trajectory, qpos, config = _path(robot)
  bad = qpos.copy()
  bad[2, robot.active_qpos[0]] += 0.2
  with pytest.raises(ValueError, match="EEF tolerance"):
    serialize_episode(robot, trajectory, bad, config)
  with pytest.raises(ValueError, match="frame 0 differs"):
    serialize_episode(robot, trajectory, qpos, dict(config, initial_qpos=qpos[-1]))


def test_robot_limits_fallback_and_explicit_disable(gd_io_robot):
  robot, _ = gd_io_robot
  trajectory, qpos, config = _path(robot)
  robot.config["velocity_limits"] = [0.001] * robot.model.nv
  with pytest.raises(ValueError, match="velocity"):
    serialize_episode(robot, trajectory, qpos, config)
  robot.config.pop("velocity_limits")
  qpos[2, robot.active_qpos[0]] += 0.001
  trajectory["eef_poses"] = np.asarray([robot.fk(q) for q in qpos])
  robot.config["acceleration_limits"] = [0.01] * robot.model.nv
  with pytest.raises(ValueError, match="Acceleration"):
    serialize_episode(robot, trajectory, qpos, config)
  result = serialize_episode(robot, trajectory, qpos, config, acceleration_limits=None)
  assert metadata(result)["acceleration_limits"] == [None] * robot.model.nv


def test_single_frame_has_empty_intervals_and_zero_rates(gd_io_robot):
  robot, _ = gd_io_robot
  trajectory, qpos, config = _path(robot)
  trajectory["time_s"] = trajectory["time_s"][:1]
  trajectory["eef_poses"] = trajectory["eef_poses"][:1]
  result = serialize_episode(robot, trajectory, qpos[:1], config)
  assert result["interval_qvel"].shape == (1, 0, 3)
  assert result["dt_s"].shape == (0,)
  assert not np.any(result["qvel"]) and not np.any(result["qacc"])


def test_preflight_protects_inputs_and_duplicate_names(gd_io_robot, tmp_path):
  _, robot_path = gd_io_robot
  output = tmp_path / "build"
  source = output / "joints" / "episode.npz"
  source.parent.mkdir(parents=True)
  np.savez_compressed(source, time_s=[0.0])
  before = source.read_bytes()
  with pytest.raises(ValueError, match="differ from input"):
    preflight_outputs([source], output, robot_config=robot_path, overwrite=True)
  assert source.read_bytes() == before
  other = tmp_path / "other" / source.name
  other.parent.mkdir()
  np.savez_compressed(other, time_s=[0.0])
  with pytest.raises(ValueError, match="basenames"):
    preflight_outputs([source, other], tmp_path / "new", robot_config=robot_path)


def test_publish_and_resume_use_published_paths(gd_io_robot, tmp_path):
  robot, robot_path = gd_io_robot
  trajectory, qpos, config = _path(robot)
  source = tmp_path / "source.npz"
  np.savez_compressed(source, **trajectory)
  output = tmp_path / "build"
  jobs = preflight_outputs([source], output, robot_config=robot_path)
  result = serialize_episode(robot, trajectory, qpos, config, diagnostics=jobs[0])
  result_path = write_result(jobs[0]["output"], result)
  write_summary(output, dict(
    command="build_gd", status="completed_with_failures",
    robot_config=str(robot_path), outputs=[dict(input=str(source), output=str(result_path), paths=1)],
    failures=[dict(input="failed.npz", error="unreachable")],
  ))
  published = publish_results(output / "summary.json", tmp_path / "joints")
  published_path = Path(published["outputs"][0]["output"])
  assert published_path == tmp_path / "joints" / source.name
  assert published_path.is_file() and not result_path.exists()
  resumed = preflight_outputs([source], output, robot_config=robot_path, config=config, resume=True)
  assert resumed[0]["resume"] and Path(resumed[0]["output"]) == published_path
  source.write_bytes(b"changed input")
  with pytest.raises(ValueError, match="source_sha256"):
    preflight_outputs([source], output, robot_config=robot_path, config=config, resume=True)


def test_directory_builder_resumes_after_process_publication(gd_io_robot, tmp_path, monkeypatch):
  from omnik.omni_ik.data.gd import build
  from omnik.omni_ik.data.gd.config import GDConfig

  robot, robot_path = gd_io_robot
  trajectory, qpos, _ = _path(robot)
  source = tmp_path / "motion.npz"
  np.savez_compressed(source, **trajectory)
  config = GDConfig(position_tolerance=0.0001, orientation_tolerance=0.001)
  claimed = []

  def run_workers(jobs, robot_path, config, *, overwrite, on_event):
    claimed.append(len(jobs))
    events = []
    for job in jobs:
      data = serialize_episode(robot, trajectory, qpos, config, diagnostics=job)
      info = metadata(data)
      info["gd_resume_key"] = job["resume_key"]
      data["metadata_json"] = json_array(info)
      write_result(job["output"], data, overwrite=overwrite)
      event = dict(
        event="finished", job_id=job["id"], success=True,
        outcome=dict(input=job["input"], output=job["output"], frames=4, paths=1),
      )
      events.append(event)
      on_event(event)
    return events, [], []

  monkeypatch.setattr(build, "_run_workers", run_workers)
  output = tmp_path / "check/build_gd"
  report = build.build_gd_directory(robot_path, source, output, config=config)
  assert report["status"] == "completed" and claimed == [1]
  published = publish_results(output / "summary.json", tmp_path / "joints")
  resumed = build.build_gd_directory(robot_path, source, output, config=config, resume=True)
  assert claimed == [1, 0]
  assert resumed["outputs"][0]["resumed"]
  assert resumed["outputs"][0]["output"] == published["outputs"][0]["output"]
  assert Path(resumed["outputs"][0]["output"]).is_file()


def test_publish_preflights_every_output_before_moving(gd_io_robot, tmp_path):
  robot, _ = gd_io_robot
  trajectory, qpos, config = _path(robot)
  result = serialize_episode(robot, trajectory, qpos, config)
  output = tmp_path / "build"
  first = write_result(output / "joints" / "first.npz", result)
  second = write_result(output / "joints" / "second.npz", result)
  target = tmp_path / "joints"
  target.mkdir()
  (target / "second.npz").write_text("existing")
  write_summary(output, dict(status="completed", outputs=[
    dict(input="first", output=str(first)), dict(input="second", output=str(second)),
  ]))
  with pytest.raises(FileExistsError):
    publish_results(output / "summary.json", target)
  assert first.exists() and second.exists() and not (target / "first.npz").exists()


def test_publication_summary_failure_keeps_source_and_retries_idempotently(
  gd_io_robot, tmp_path, monkeypatch,
):
  from omnik.omni_ik.data.gd import io

  robot, _ = gd_io_robot
  trajectory, qpos, config = _path(robot)
  output = tmp_path / "build"
  source = write_result(output / "joints" / "motion.npz",
                        serialize_episode(robot, trajectory, qpos, config))
  expected = source.read_bytes()
  summary = output / "summary.json"
  write_summary(output, dict(status="completed", outputs=[dict(input="x", output=str(source))]))
  target = tmp_path / "joints" / source.name
  original_write = io.write_json

  def fail_summary(path, report):
    assert source.exists() and target.read_bytes() == expected
    raise OSError("injected summary write failure")

  monkeypatch.setattr(io, "write_json", fail_summary)
  with pytest.raises(OSError, match="injected summary"):
    publish_results(summary, target.parent)
  assert source.read_bytes() == target.read_bytes() == expected
  assert json.loads(summary.read_text())["outputs"][0]["output"] == str(source)

  def persist_before_removal(path, report):
    if source.exists():
      assert report["outputs"][0]["output"] == str(target)
    return original_write(path, report)

  monkeypatch.setattr(io, "write_json", persist_before_removal)
  published = publish_results(summary, target.parent)
  assert not source.exists() and target.read_bytes() == expected
  assert published["outputs"][0]["output"] == str(target)
  assert json.loads(summary.read_text())["outputs"][0]["output"] == str(target)


def test_partial_output_is_never_published(tmp_path):
  output = tmp_path / "build"
  path = write_result(output / "joints" / "partial.npz", {
    "qpos": np.zeros((1, 2, 1)), "metadata_json": json_array({"final_validation_passed": False}),
  })
  write_summary(output, dict(status="completed", outputs=[dict(input="x", output=str(path))]))
  with pytest.raises(ValueError, match="not independently validated"):
    publish_results(output / "summary.json", tmp_path / "joints")
  assert path.exists()


def test_source_hash_streams_bytes(tmp_path):
  path = tmp_path / "source"
  path.write_bytes(b"abc")
  assert file_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_resume_key_tracks_hard_anchor_file_contents(gd_io_robot, tmp_path):
  from dataclasses import replace

  from omnik.omni_ik.data.gd.build import _resume_key
  from omnik.omni_ik.data.gd.config import GDConfig

  robot, _ = gd_io_robot
  source, anchor = tmp_path / "source.npz", tmp_path / "anchor.npy"
  source.write_bytes(b"fixed source bytes")
  np.save(anchor, robot.neutral)
  config = replace(GDConfig(), initial_qpos=str(anchor))
  before = _resume_key(dict(input=source), config, robot)
  np.save(anchor, robot.neutral + .001)
  assert _resume_key(dict(input=source), config, robot) != before


def test_layout_output_cannot_overwrite_robot_config(gd_io_robot, tmp_path):
  robot, original_config = gd_io_robot
  source = tmp_path / "source.npz"
  source.write_bytes(b"source")
  output = tmp_path / "build"
  output.mkdir()
  robot_config = output / "robot_layout.json"
  robot_config.write_bytes(original_config.read_bytes())
  with pytest.raises(ValueError, match="differ from input"):
    preflight_outputs([source], output, robot_config=robot_config, overwrite=True)
