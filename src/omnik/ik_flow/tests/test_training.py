"""Train/resume/inference exercise the actual flow IL and kinematic evaluator."""

import json
from types import MethodType

import numpy as np
import torch

from omnik.ik_flow.__main__ import main
from omnik.ik_flow.data import load_training_data
from omnik.ik_flow.model import FlowJointPolicy
from omnik.ik_flow.train import evaluate_flow, load_flow_policy, train_flow_policy
from omnik.ik_gen.kinematics import RobotModel
from omnik.ik_gen.trajectory import _rates
from omnik.omni_ik.data.data import make_transitions, merge_transitions
from omnik.omni_ik.data.io import json_array


def _dataset(tmp_path):
  source = tmp_path / "slide.xml"
  source.write_text('''<mujoco><compiler angle="radian"/>
    <worldbody><body name="tool" pos="0 0 1">
      <joint name="x" type="slide" axis="1 0 0" range="-2 2"/>
      <geom type="sphere" size=".1" mass="1"/>
      <site name="left" pos="-.1 0 0"/><site name="right" pos=".1 0 0"/>
    </body></worldbody></mujoco>''')
  robot = RobotModel({"model_path": str(source),
    "end_effectors": {"left": {"site": "left"}, "right": {"site": "right"}},
    "collision_check": False})
  clips = []
  for clip in range(4):
    qpos = (np.arange(7, dtype=float) * .01 + clip * .015)[None, :, None]
    times = np.arange(7) / 30
    velocity, acceleration = _rates(robot, qpos[0], times)
    target = np.asarray([robot.fk(q) for q in qpos[0]])
    paths = {
      "qpos": qpos, "qvel": velocity[None], "qacc": acceleration[None],
      "time_s": times, "target_eef_poses": target,
      "position_constraint_mask": np.ones(target.shape[:2], bool),
      "orientation_constraint_mask": np.ones(target.shape[:2], bool),
      "eef_names": np.asarray(robot.eef_names),
      "metadata_json": json_array({"model_fingerprint": robot.fingerprint}),
    }
    clips.append(make_transitions(robot, paths, source_id=f"source-{clip}"))
  data = merge_transitions(clips)
  path = tmp_path / "transitions.npz"
  np.savez(path, **data)
  return path


def _train(dataset, output, steps, **kwargs):
  kwargs.setdefault("rollout_horizon", 2)
  kwargs.setdefault("rollout_batch_size", 4)
  return train_flow_policy(dataset, output, steps=steps, batch_size=8,
    history_length=10, trajectory_length=5, hidden_dims=(16, 8), latent_dim=4, flow_steps=2,
    save_interval=2, log_interval=1, evaluation_batch_size=8,
    device="cpu", compile_model=False, seed=3, **kwargs)


def test_flow_train_saves_real_eef_evaluation_and_inference_cli(tmp_path):
  path = _dataset(tmp_path)
  output = tmp_path / "run" / "flow_policy.pt"
  result = _train(path, output, 2)
  model, saved = load_flow_policy(output)
  assert saved["step"] == 2
  assert saved["training_config"]["step_unit"] == "optimizer_update"
  assert not saved["training_config"]["world_model"]
  assert not saved["training_config"]["critic"]
  assert saved["training_config"]["rollout_horizon"] == 2
  assert np.isfinite(result["train_rollout_loss"])
  assert result["train_total_loss"] >= result["train_cfm_loss"]
  assert saved["spec"]["history_length"] == 10
  assert saved["spec"]["prediction_length"] == 5
  assert result["evaluation"]["reference_joint_inputs"] is False
  direct = result["evaluation"]["direct_eef_eval"]
  assert direct["reference_joint_inputs"] is False
  assert direct["transitions"] > 0
  assert direct["position_error_m"]["mean"] >= 0
  assert (output.parent / "evaluations/step_000000001.json").exists()
  assert np.isfinite(result["train_cfm_loss"])
  assert len(result["evaluation"]["teacher_forced_chunk"]["per_horizon"]) == 5
  assert result["evaluation"]["closed_loop_execution"] == "replan_each_frame_execute_first_of_chunk"
  loaded = load_training_data(path, history_length=10, trajectory_length=5, seed=3)
  input_path, output_path = tmp_path / "input.npz", tmp_path / "prediction.npz"
  np.savez(input_path, state=loaded.history[:2], trajectory=loaded.trajectory[:2],
            trajectory_mask=loaded.trajectory_mask[:2])
  main(["infer", "--checkpoint", str(output), "--input", str(input_path),
        "--output", str(output_path)])
  with np.load(output_path) as prediction:
    assert prediction["joint_goal"].shape == (2, 5, 1)
    assert prediction["history_length"].item() == 10
    assert prediction["prediction_length"].item() == 5
    np.testing.assert_array_equal(prediction["joint_goal_mask"], loaded.trajectory_mask[:2])
    np.testing.assert_allclose(prediction["target_time_offsets_s"], np.arange(1, 6) / 30)
    assert prediction["position_chart"].item() == "neutral_tangent_displacement"
    expected = model(torch.from_numpy(loaded.history[:2]),
      torch.from_numpy(loaded.trajectory[:2]), torch.from_numpy(loaded.trajectory_mask[:2]))
    np.testing.assert_allclose(prediction["joint_goal"], expected.numpy(), rtol=0, atol=0)
  evaluation_path = tmp_path / "evaluation.json"
  main(["eval", "--checkpoint", str(output), "--dataset", str(path),
        "--output", str(evaluation_path), "--device", "cpu"])
  standalone = json.loads(evaluation_path.read_text())
  assert standalone["history_length"] == 10
  assert standalone["prediction_length"] == 5
  assert standalone["teacher_forced_chunk"]["samples"] == int(loaded.target_mask[loaded.heldout_indices].sum())


def test_perfect_five_goal_chunk_matches_each_eef_horizon_and_closed_loop(tmp_path):
  dataset = load_training_data(_dataset(tmp_path), history_length=10, trajectory_length=5, seed=3)
  model = FlowJointPolicy(dataset.model_spec(hidden_dims=(16, 8), latent_dim=4, flow_steps=2))

  def analytical_goals(self, history, trajectory, mask):
    # The test robot's left EEF x is joint_x - .1. Read EEFs only.
    return (trajectory[..., :1] + .1 - self.action_offset) / self.action_scale

  model.sample_normalized = MethodType(analytical_goals, model)
  tensors = {key: torch.as_tensor(value, dtype=torch.float32) for key, value in {
    "state": dataset.history, "trajectory": dataset.trajectory,
    "mask": dataset.trajectory_mask, "target": dataset.target_action,
    "target_mask": dataset.target_mask,
  }.items()}
  result = evaluate_flow(model, dataset, tensors, batch_size=8, seed=3)
  chunk = result["teacher_forced_chunk"]
  assert chunk["chunk_success_rate"] == 1.0
  assert chunk["eef_position_mean_m"] < 1e-6
  assert chunk["samples"] == int(dataset.target_mask[dataset.heldout_indices].sum())
  assert all(h["step_success_rate"] == 1.0 for h in chunk["per_horizon"])
  assert result["direct_eef_eval"]["complete_path_success_rate"] == 1.0
  assert result["direct_eef_eval"]["position_error_m"]["mean"] < 1e-6


def test_resume_restores_optimizer_rng_and_frozen_input_statistics(tmp_path):
  path = _dataset(tmp_path)
  uninterrupted = tmp_path / "full" / "flow_policy.pt"
  resumed = tmp_path / "resume" / "flow_policy.pt"
  _train(path, uninterrupted, 4)
  _train(path, resumed, 2)
  _train(path, resumed, 4, resume=resumed)
  full_model, full = load_flow_policy(uninterrupted)
  resumed_model, partial = load_flow_policy(resumed)
  assert full["step"] == partial["step"] == 4
  for name, value in full_model.state_dict().items():
    torch.testing.assert_close(value, resumed_model.state_dict()[name], rtol=0, atol=0)
  assert len(partial["rank_rng_states"]) == 1
  assert full["metrics"]["train_cfm_loss"] == partial["metrics"]["train_cfm_loss"]
  assert full["metrics"]["train_rollout_loss"] == partial["metrics"]["train_rollout_loss"]


def test_initialize_closed_loop_training_from_completed_cfm_keeps_source_checkpoint(tmp_path):
  import hashlib

  path = _dataset(tmp_path)
  source = tmp_path / "cfm" / "policy.pt"
  _train(path, source, 2, rollout_horizon=0)
  original = hashlib.sha256(source.read_bytes()).hexdigest()
  target = tmp_path / "closed_loop" / "policy.pt"
  result = _train(path, target, 2, init_checkpoint=source)
  _, saved = load_flow_policy(target)
  assert saved["initialization"]["parent_step"] == 2
  assert saved["initialization"]["sha256"] == original
  assert saved["initialization"]["optimizer"] == "fresh_AdamW"
  assert saved["step"] == 2
  assert saved["training_config"]["rollout_horizon"] == 2
  assert result["train_rollout_loss"] > 0
  assert hashlib.sha256(source.read_bytes()).hexdigest() == original
