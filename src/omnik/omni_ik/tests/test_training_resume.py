"""Checkpoint recovery follows original learner and execution-rebuild semantics."""

import numpy as np
import pytest
import torch

from omnik.ik_gen.kinematics import RobotModel
from omnik.ik_gen.trajectory import _rates
from omnik.omni_ik.data.data import make_transitions
from omnik.omni_ik.data.io import json_array
from omnik.omni_ik.policy.policy import train_inverse_policy
from omnik.omni_ik.world_model.world_model import train_world_model


@pytest.fixture
def toy_dataset(tmp_path):
  source = tmp_path / "two_slides.xml"
  source.write_text("""<mujoco><compiler angle="radian"/>
    <worldbody><body name="tool" pos="0 0 1">
      <joint name="x" type="slide" axis="1 0 0" range="-2 2"/>
      <joint name="z" type="slide" axis="0 0 1" range="-2 2"/>
      <geom type="sphere" size="0.1" mass="1"/><site name="tcp"/>
    </body></worldbody></mujoco>""")
  robot = RobotModel(
    {
      "model_path": str(source),
      "end_effectors": {"hand": {"site": "tcp"}},
      "collision_check": False,
    }
  )
  times = np.arange(10, dtype=float) / 30
  x = 0.001 * np.arange(10, dtype=float) ** 2
  qpos = np.stack([np.c_[x, x / 2], np.c_[x, -x / 2]])
  rates = [_rates(robot, q, times) for q in qpos]
  target = np.asarray([robot.fk(q) for q in qpos[0]])
  paths = {
    "qpos": qpos,
    "qvel": np.stack([rate[0] for rate in rates]),
    "qacc": np.stack([rate[1] for rate in rates]),
    "time_s": times,
    "target_eef_poses": target,
    "position_constraint_mask": np.ones(target.shape[:2], bool),
    "orientation_constraint_mask": np.ones(target.shape[:2], bool),
    "eef_names": np.array(robot.eef_names),
    "metadata_json": json_array({"model_fingerprint": robot.fingerprint}),
  }
  output = tmp_path / "transitions.npz"
  np.savez_compressed(output, **make_transitions(robot, paths))
  return output


def _assert_same(expected, actual):
  if isinstance(expected, torch.Tensor):
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
  elif isinstance(expected, dict):
    assert expected.keys() == actual.keys()
    for key in expected:
      _assert_same(expected[key], actual[key])
  elif isinstance(expected, (list, tuple)):
    assert len(expected) == len(actual)
    for first, second in zip(expected, actual, strict=True):
      _assert_same(first, second)
  else:
    assert expected == actual


def test_interrupted_world_model_training_resumes_exactly(
  toy_dataset, tmp_path, monkeypatch
):
  from omnik.learners.wm_learner import WorldModelLearner

  monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
  previous_threads = torch.get_num_threads()
  torch.set_num_threads(1)
  try:
    options = dict(batch_size=4, hidden_dims=(8, 8), save_interval=1,
                   horizon=8, num_batches=10)
    continuous, interrupted = tmp_path / "continuous.pt", tmp_path / "interrupted.pt"
    train_world_model(toy_dataset, continuous, steps=3, **options)
    original_update, calls = WorldModelLearner.update, 0

    def interrupt(owned_learner, batches):
      nonlocal calls
      calls += 1
      if calls == 2:
        raise RuntimeError("test interruption")
      return original_update(owned_learner, batches)

    with monkeypatch.context() as patch:
      patch.setattr(WorldModelLearner, "update", interrupt)
      with pytest.raises(RuntimeError, match="test interruption"):
        train_world_model(toy_dataset, interrupted, steps=3, **options)
    saved = torch.load(interrupted, map_location="cpu", weights_only=True)
    assert saved["training_state"]["step"] == 1
    assert saved["metrics"]["status"] == "running"
    assert all(state["state"] for state in saved["optimizer_state_dicts"])
    metrics = train_world_model(toy_dataset, interrupted, steps=3,
                                resume=interrupted, **options)
    assert metrics["steps"] == 3
    assert metrics["resumed_from_step"] == 1
    assert metrics["steps_this_run"] == 2
    expected = torch.load(continuous, map_location="cpu", weights_only=True)
    actual = torch.load(interrupted, map_location="cpu", weights_only=True)
    for key in ["state_dict", "optimizer_state_dicts", "training_state"]:
      _assert_same(expected[key], actual[key])
  finally:
    torch.set_num_threads(previous_threads)


def test_policy_resume_restores_learners_and_rebuilds_execution_replay(
  toy_dataset, tmp_path, monkeypatch
):
  from omnik.learners.wm_learner import WorldModelLearner
  from omnik.omni_ik.runner.online_replay import IKPolicyCollector

  monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
  previous_threads = torch.get_num_threads()
  torch.set_num_threads(1)
  try:
    wm, output = tmp_path / "initial-wm.pt", tmp_path / "policy.pt"
    train_world_model(toy_dataset, wm, steps=1, batch_size=4,
                      hidden_dims=(8,), horizon=3, num_batches=1)
    options = dict(world_model=wm, batch_size=4, hidden_dims=(8, 8),
      horizon=3, num_batches=1, wm_horizon=3, replay_capacity=8,
      num_envs=8, wm_batch_size=4, wm_num_batches=1, replay_ratio=1.5,
      save_interval=1)
    train_inverse_policy(toy_dataset, output, steps=5, **options)
    saved = torch.load(output, map_location="cpu", weights_only=True)
    assert saved["training_state"]["step"] == 5
    assert saved["learner_updates"] > 0
    assert saved["wm_update_steps"] == saved["learner_updates"]
    assert "online_replay_state_dict" not in saved
    assert "rebuild_environment_replay" in saved["training_config"]["resume_semantics"]
    assert saved["critic_state_dict"] and saved["return_sampler_state_dict"]
    assert all(state["state"] for state in saved["optimizer_state_dicts"])
    initial_wm = torch.load(wm, map_location="cpu", weights_only=True)
    assert any(not torch.equal(value, saved["world_model_state_dict"][name])
               for name, value in initial_wm["state_dict"].items()
               if name.startswith("mlp."))

    collected, checked = 0, False
    original_step, original_update = IKPolicyCollector.step, WorldModelLearner.update

    def record_collection(collector):
      nonlocal collected
      if collected == 0:
        for name in ["value", "count"]:
          _assert_same(saved["return_sampler_state_dict"][name],
                       getattr(collector.sampler, name))
      collected += 1
      return original_step(collector)

    def record_first_update(learner, batches):
      nonlocal checked
      if not checked:
        assert collected >= 3  # The old execution ring is rebuilt before sampling.
        for name, parameter in learner.dynamics.named_parameters():
          _assert_same(saved["world_model_state_dict"][name], parameter.detach())
        first = saved["optimizer_groups"]["actor"] + saved["optimizer_groups"]["critic"]
        for expected, optimizer in zip(saved["optimizer_state_dicts"][first:],
                                       learner.optimizers, strict=True):
          _assert_same(expected, optimizer.state_dict())
        checked = True
      return original_update(learner, batches)

    monkeypatch.setattr(IKPolicyCollector, "step", record_collection)
    monkeypatch.setattr(WorldModelLearner, "update", record_first_update)
    metrics = train_inverse_policy(toy_dataset, output, steps=9, resume=output, **options)
    assert checked
    assert metrics["steps"] == 9 and metrics["resumed_from_step"] == 5
    assert metrics["steps_this_run"] == 4
    actual = torch.load(output, map_location="cpu", weights_only=True)
    assert actual["learner_updates"] > saved["learner_updates"]
    assert actual["wm_update_steps"] == actual["learner_updates"]
    assert "online_replay_state_dict" not in actual
  finally:
    torch.set_num_threads(previous_threads)


def test_checkpoint_evaluation_does_not_change_training_updates(
  toy_dataset, tmp_path, monkeypatch
):
  """More frequent direct-goal eval must not perturb sampling or task routing."""
  monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
  previous_threads = torch.get_num_threads()
  torch.set_num_threads(1)
  try:
    world_model = tmp_path / "initial-wm.pt"
    train_world_model(
      toy_dataset, world_model, steps=1, batch_size=4,
      hidden_dims=(8,), horizon=4, num_batches=1,
    )
    options = dict(
      world_model=world_model, steps=7, batch_size=4,
      hidden_dims=(8, 8), horizon=3, num_batches=1,
      wm_horizon=3, replay_capacity=8, num_envs=8,
      wm_batch_size=4, wm_num_batches=1, replay_ratio=1.5,
    )
    frequent, final_only = tmp_path / "frequent.pt", tmp_path / "final-only.pt"
    train_inverse_policy(toy_dataset, frequent, save_interval=1, **options)
    train_inverse_policy(toy_dataset, final_only, save_interval=99, **options)
    first = torch.load(frequent, map_location="cpu", weights_only=True)
    second = torch.load(final_only, map_location="cpu", weights_only=True)
    # best_state may legitimately differ because the evaluation schedules
    # consider different checkpoints. The actual learning state must not.
    for key in [
      "state_dict", "critic_state_dict", "world_model_state_dict",
      "optimizer_state_dicts", "return_sampler_state_dict", "training_state",
      "wm_update_steps",
    ]:
      _assert_same(first[key], second[key])
  finally:
    torch.set_num_threads(previous_threads)
