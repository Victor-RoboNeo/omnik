"""Whole-trajectory directory input: preserve tails, branches, and window boundaries."""

import json

import numpy as np
import pytest

from omnik.ik_gen.kinematics import RobotModel
from omnik.ik_gen.trajectory import _rates
from omnik.omni_ik.data.data import load_dataset
from omnik.omni_ik.data.io import json_array
from omnik.omni_ik.runner.sequences import transition_windows
from omnik.omni_ik.data.trajectory import dataset_trajectory_windows


@pytest.fixture
def robot_config(tmp_path):
  model = tmp_path / "redundant_slides.xml"
  model.write_text("""<mujoco><compiler angle="radian"/>
    <worldbody><body name="tool" pos="0 0 1">
      <joint name="x_a" type="slide" axis="1 0 0" range="-2 2"/>
      <joint name="x_b" type="slide" axis="1 0 0" range="-2 2"/>
      <geom type="sphere" size="0.1" mass="1"/><site name="tcp"/>
    </body></worldbody></mujoco>""")
  config = tmp_path / "robot.json"
  config.write_text(json.dumps({
    "model_path": str(model),
    "end_effectors": {"hand": {"site": "tcp"}},
    "collision_check": False,
  }))
  return config


def write_paths(robot, path, *, frames, candidates=1, native=False, fps=30.0):
  """Make physically consistent alternative solutions of a redundant x slide."""
  time_s = np.arange(frames, dtype=float) / fps
  x = 0.05 + 0.02 * time_s + 0.003 * time_s ** 2
  qpos = np.stack([
    np.c_[x * fraction, x * (1 - fraction)]
    for fraction in np.linspace(0.2, 0.8, candidates)
  ])
  rates = [_rates(robot, q, time_s) for q in qpos]
  actual = np.asarray([[robot.fk(q) for q in candidate] for candidate in qpos])
  target = actual[0]
  values = {
    "qpos": qpos[0] if native else qpos,
    "qvel": rates[0][0] if native else np.stack([r[0] for r in rates]),
    "qacc": rates[0][1] if native else np.stack([r[1] for r in rates]),
    "time_s": time_s,
    "eef_poses": actual[0] if native else actual,
    "eef_names": np.array(robot.eef_names),
    "target_eef_names": np.array(robot.eef_names),
    "target_eef_poses": target,
    "position_constraint_mask": np.ones(target.shape[:2], bool),
    "orientation_constraint_mask": np.ones(target.shape[:2], bool),
    "pose_mode": np.asarray("absolute"),
    "coordinate_frame": np.asarray("world"),
    "quaternion_order": np.asarray("wxyz"),
    "metadata_json": json_array({
      "format": "supermimic-ik-trajectory-v1",
      "model_fingerprint": robot.fingerprint,
      "pipeline_source_id": path.stem,
      "whole_trajectory": True,
    }),
  }
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(path, **values)
  return qpos, target


@pytest.fixture
def full_directory(tmp_path, robot_config):
  robot = RobotModel(robot_config)
  directory = tmp_path / "paths"
  single, single_target = write_paths(
    robot, directory / "source-a.npz", frames=76, native=True,
  )
  multi, multi_target = write_paths(
    robot, directory / "nested" / "source-b.npz", frames=83, candidates=2,
  )
  return directory, robot_config, {"source-a": single, "source-b": multi}


def test_directory_preserves_full_tails_and_candidate_boundaries(full_directory):
  directory, config, expected = full_directory
  original_files = set(directory.rglob("*"))
  data = load_dataset(directory, robot_config=config)
  assert len(data["state"]) == 75 + 2 * 82
  for source, qpos in expected.items():
    for candidate, path in enumerate(qpos):
      rows = np.flatnonzero(
        (data["clip_id"] == source) & (data["candidate_id"] == candidate)
      )
      assert len(rows) == len(path) - 1
      np.testing.assert_array_equal(data["transition_index"][rows],
                                    np.arange(len(path) - 1))
      np.testing.assert_allclose(data["qpos"][rows], path[:-1])
      np.testing.assert_allclose(data["next_qpos"][rows], path[1:])
      np.testing.assert_allclose(data["next_qpos"][rows[-1]], path[-1])
      np.testing.assert_allclose(data["interval_qvel"][rows],
                                 np.diff(path, axis=0) * 30, rtol=1e-5, atol=1e-7)
  # Loading is read-only: no aggregate transitions.npz, and no cut clip files.
  assert set(directory.rglob("*")) == original_files
  assert not (directory / "transitions.npz").exists()


def test_training_windows_cross_old_cut_boundary_without_crossing_paths(full_directory):
  directory, config, _ = full_directory
  data = load_dataset(directory, robot_config=config)
  windows = transition_windows(data, np.arange(len(data["state"])), 12)
  assert any(
    59 in data["transition_index"][window] and
    60 in data["transition_index"][window]
    for window in windows
  )
  for window in windows:
    assert len(np.unique(data["clip_id"][window])) == 1
    assert len(np.unique(data["candidate_id"][window])) == 1
    np.testing.assert_array_equal(np.diff(data["transition_index"][window]), 1)
  targets, valid = dataset_trajectory_windows(data, 5)
  assert targets.shape == (len(data["state"]), 5, 11)
  for source in np.unique(data["clip_id"]):
    for candidate in np.unique(data["candidate_id"][data["clip_id"] == source]):
      rows = np.flatnonzero(
        (data["clip_id"] == source) & (data["candidate_id"] == candidate)
      )
      np.testing.assert_array_equal(valid[rows[-1]], [1, 0, 0, 0, 0])


def test_native_path_velocity_uses_stored_sampling_period(tmp_path, robot_config):
  robot = RobotModel(robot_config)
  directory = tmp_path / "60hz"
  paths, _ = write_paths(
    robot, directory / "fast-sampled.npz", frames=79, native=True, fps=60,
  )
  data = load_dataset(directory, robot_config=robot_config)
  np.testing.assert_allclose(data["dt"], 1 / 60)
  np.testing.assert_allclose(data["interval_qvel"], np.diff(paths[0], axis=0) * 60,
                             rtol=1e-5, atol=1e-7)
  np.testing.assert_allclose(data["next_qpos"][-1], paths[0, -1])


def test_empty_directory_and_irregular_sampling_are_rejected(tmp_path, robot_config):
  empty = tmp_path / "empty"
  empty.mkdir()
  with pytest.raises((ValueError, FileNotFoundError)):
    load_dataset(empty, robot_config=robot_config)

  robot = RobotModel(robot_config)
  directory = tmp_path / "irregular"
  path = directory / "source.npz"
  write_paths(robot, path, frames=76, native=True)
  with np.load(path, allow_pickle=False) as archive:
    values = {key: archive[key].copy() for key in archive.files}
  values["time_s"][9] += 0.001
  np.savez_compressed(path, **values)
  with pytest.raises(ValueError):
    load_dataset(directory, robot_config=robot_config)


def test_directory_accepts_same_rate_with_different_time_origins(tmp_path, robot_config):
  robot = RobotModel(robot_config)
  directory = tmp_path / "different-time-origins"
  first, _ = write_paths(robot, directory / "zero.npz", frames=76, native=True)
  shifted = directory / "shifted.npz"
  second, _ = write_paths(robot, shifted, frames=83, native=True)
  with np.load(shifted, allow_pickle=False) as archive:
    values = {key: archive[key].copy() for key in archive.files}
  values["time_s"] += 10.0
  np.savez_compressed(shifted, **values)
  data = load_dataset(directory, robot_config=robot_config)
  assert len(data["state"]) == 75 + 82
  np.testing.assert_allclose(data["dt"], 1 / 30)
  for source, paths in [("zero", first), ("shifted", second)]:
    rows = np.flatnonzero(data["clip_id"] == source)
    np.testing.assert_allclose(data["next_qpos"][rows[-1]], paths[0, -1])
