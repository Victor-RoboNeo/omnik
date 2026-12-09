"""CLI contracts for EEF-trajectory data, training and joint-command inference."""

import sys
from types import ModuleType

import numpy as np
import pytest

from omnik.omni_ik import __main__ as cli
from omnik.omni_ik.data.io import json_array, metadata, read_npz
from omnik.omni_ik.tests.test_data import _fixture
from omnik.omni_ik.data.trajectory import dataset_trajectory_windows


@pytest.mark.parametrize("extra,expected", [([], 1), (["--action-chunk", "5"], 5)])
def test_train_policy_parser_accepts_action_chunk(extra, expected):
  args = cli._parser().parse_args([
    "train-policy", "--dataset", "joints", "--world-model", "wm.pt",
    "--output", "policy.pt", *extra,
  ])
  assert args.action_chunk == expected


def test_dataset_preserves_source_episode_and_offsets_window_candidates(
  tmp_path, monkeypatch
):
  robot, paths = _fixture()
  info = metadata(paths)
  info["pipeline_source_id"] = "umi-source-episode"
  first = dict(paths, metadata_json=json_array(info))
  second_target = paths["target_eef_poses"].copy()
  second_target[..., :3] += 100
  second = dict(first, target_eef_poses=second_target)
  first_file, second_file = tmp_path / "first.npz", tmp_path / "second.npz"
  np.savez_compressed(first_file, **first)
  np.savez_compressed(second_file, **second)
  output = tmp_path / "transitions.npz"
  monkeypatch.setattr(cli, "RobotModel", lambda config: robot)

  result = cli.main(
    [
      "dataset",
      "--robot", "robot.json",
      "--paths", str(first_file), str(second_file),
      "--output", str(output),
    ]
  )

  assert result == 0
  saved = read_npz(output)
  assert set(saved["clip_id"]) == {"umi-source-episode"}
  assert metadata(saved)["source_ids"] == ["umi-source-episode"]
  # Each path file has two candidate branches. A new window gets fresh IDs,
  # while all windows retain the source episode's heldout-split identity.
  np.testing.assert_array_equal(saved["candidate_id"], np.repeat([0, 1, 2, 3], 4))
  np.testing.assert_array_equal(saved["transition_index"], np.tile(np.arange(4), 4))
  assert saved["token_context"].shape == (16, 0)
  windows, masks = dataset_trajectory_windows(saved, length=6)
  for last in [3, 7, 11, 15]:
    np.testing.assert_array_equal(masks[last], [1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(
      windows[last], np.repeat(saved["eef_target"][last : last + 1], 6, axis=0)
    )


@pytest.mark.parametrize("extra,expected", [([], 5), (["--trajectory-length", "9"], 9)])
def test_train_policy_parser_accepts_trajectory_length(extra, expected):
  args = cli._parser().parse_args(
    [
      "train-policy",
      "--dataset", "transitions.npz",
      "--world-model", "world_model.pt",
      "--output", "policy.pt",
      *extra,
    ]
  )
  assert args.trajectory_length == expected
  assert not hasattr(args, "tokens")
  assert not hasattr(args, "tokenizer")


_INFER_REQUIRED = {
  "--robot": "robot.json",
  "--policy": "policy.pt",
  "--input": "eef_trajectory.npz",
  "--output": "joint_trajectory.npz",
}


@pytest.mark.parametrize("missing", list(_INFER_REQUIRED))
def test_infer_parser_requires_trajectory_and_policy(
  missing, capsys
):
  arguments = ["infer"]
  for option, value in _INFER_REQUIRED.items():
    if option != missing:
      arguments.extend([option, value])
  with pytest.raises(SystemExit) as error:
    cli._parser().parse_args(arguments)
  assert error.value.code == 2
  assert missing in capsys.readouterr().err


def test_infer_parser_does_not_require_joint_reference_or_world_model():
  arguments = ["infer"]
  for option, value in _INFER_REQUIRED.items():
    arguments.extend([option, value])
  args = cli._parser().parse_args(arguments)
  assert args.initial_qvel is None
  assert args.device == "cpu"
  assert not hasattr(args, "world_model")
  assert not hasattr(args, "tokens")


def test_infer_saves_absolute_position_goals_and_diagnostic_velocities(
  tmp_path, monkeypatch
):
  from omnik.omni_ik.tests.test_inference import _Policy, _Robot, _trajectory

  robot = _Robot()
  policy = _Policy(robot)
  module = ModuleType("omnik.omni_ik.policy.policy")
  module.load_inverse_policy = lambda path, device="cpu": (policy, {})
  monkeypatch.setitem(sys.modules, "omnik.omni_ik.policy.policy", module)
  monkeypatch.setattr(cli, "RobotModel", lambda config: robot)
  source = tmp_path / "eef.npz"
  output = tmp_path / "joint_goals.npz"
  np.savez_compressed(source, **_trajectory([0.0, 1.0, 2.0]))

  result = cli.main([
    "infer", "--robot", "robot.json", "--policy", "joint-goal-policy.pt",
    "--input", str(source),
    "--output", str(output),
  ])

  assert result == 0
  saved = read_npz(output)
  np.testing.assert_allclose(saved["qpos_command"][:, 0], [1.0, 2.0])
  np.testing.assert_allclose(saved["implied_qvel"][:, 0], [30.0, 30.0])
  assert "qvel_command" not in saved
  assert metadata(saved)["command_semantics"] == "joint_position_goal"
  assert metadata(saved)["format"] == "omniik-joint-goal-prediction-v2"


def _capture_training(monkeypatch, module_name, function_name):
  # A dispatch test must neither import the heavy training backend nor train.
  calls = {}
  module = ModuleType(module_name)

  def capture(*args, **kwargs):
    calls.update(args=args, kwargs=kwargs)
    return {"status": "dispatch-only"}

  setattr(module, function_name, capture)
  monkeypatch.setitem(sys.modules, module_name, module)
  return calls


def test_world_model_dispatch_does_not_pass_policy_preview_or_token_arguments(
  monkeypatch
):
  calls = _capture_training(
    monkeypatch, "omnik.omni_ik.world_model.world_model", "train_world_model"
  )
  cli.main(
    [
      "train-world-model",
      "--dataset", "transitions.npz",
      "--output", "world_model.pt",
      "--steps", "7",
      "--batch-size", "8",
      "--horizon", "3",
      "--num-batches", "2",
      "--hidden-dims", "16", "8",
    ]
  )
  assert calls["args"] == ("transitions.npz", "world_model.pt")
  assert calls["kwargs"]["horizon"] == 3
  assert calls["kwargs"]["hidden_dims"] == (16, 8)
  for absent in ["trajectory_length", "token_checkpoint", "tokens", "token_context"]:
    assert absent not in calls["kwargs"]


def test_policy_dispatch_passes_trajectory_length_without_joint_tokens(monkeypatch):
  calls = _capture_training(
    monkeypatch, "omnik.omni_ik.policy.policy", "train_inverse_policy"
  )
  cli.main(
    [
      "train-policy",
      "--dataset", "transitions.npz",
      "--world-model", "world_model.pt",
      "--output", "policy.pt",
      "--trajectory-length", "7",
      "--horizon", "12",
    ]
  )
  assert calls["args"] == ("transitions.npz", "policy.pt")
  assert calls["kwargs"]["world_model"] == "world_model.pt"
  assert calls["kwargs"]["trajectory_length"] == 7
  assert calls["kwargs"]["horizon"] == 12
  for absent in ["tokens", "token_context", "token_checkpoint", "tokenizer"]:
    assert absent not in calls["kwargs"]


def test_build2_defaults_use_full_local_eef_proposal_budget():
  args = cli._parser().parse_args([
    "build2", "--robot", "robot.json", "--input", "trajectories",
    "--output", "local_paths",
  ])
  assert args.attempts_per_frame == 1000
  assert args.position_tolerance == 0.02
  assert args.orientation_tolerance_deg == 3.0
  assert args.position_radius == 0.01
  assert args.orientation_radius_deg == 1.5
  assert args.ik_iterations == 80
  assert args.candidates == 16
  assert not hasattr(args, "joint_noise")


def test_build2_dispatch_passes_local_eef_ik_options(monkeypatch):
  calls = {}
  module = ModuleType("omnik.omni_ik.data.build2")

  def capture(*args, **kwargs):
    calls.update(args=args, kwargs=kwargs)
    return {"failures": []}

  module.build2_directory = capture
  monkeypatch.setitem(sys.modules, module.__name__, module)
  result = cli.main([
    "build2", "--robot", "robot.json", "--input", "trajectories",
    "--output", "local_paths", "--candidates", "8", "--overwrite",
    "--position-radius", "0.007", "--orientation-radius-deg", "1.0",
    "--ik-iterations", "40",
  ])
  assert result == 0
  assert calls["args"] == ("robot.json", "trajectories", "local_paths")
  assert calls["kwargs"]["attempts_per_frame"] == 1000
  assert calls["kwargs"]["position_tolerance"] == 0.02
  assert calls["kwargs"]["orientation_tolerance"] == pytest.approx(np.deg2rad(3))
  assert calls["kwargs"]["position_radius"] == 0.007
  assert calls["kwargs"]["orientation_radius"] == pytest.approx(np.deg2rad(1.0))
  assert calls["kwargs"]["ik_iterations"] == 40
  assert calls["kwargs"]["overwrite"] is True
  assert calls["kwargs"]["candidates"] == 8
  for absent in ["joint_noise", "refine", "recovery"]:
    assert absent not in calls["kwargs"]
