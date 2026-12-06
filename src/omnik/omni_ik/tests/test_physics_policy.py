"""Real simulator responses, command gradients, and condition identity checks."""

import mujoco
import numpy as np
import pytest
import torch

from omnik.ik_gen.kinematics import RobotModel
from omnik.ik_gen.trajectory import _rates
from omnik.omni_ik.data.data import make_transitions
from omnik.omni_ik.data.io import json_array, metadata
from omnik.omni_ik.env.physics import collect_dynamics
from omnik.omni_ik.policy.policy import (
  TrajectoryPolicy,
  load_inverse_policy,
  train_inverse_policy,
)
from omnik.omni_ik.world_model.world_model import (
  build_world_model,
  load_transition_dataset,
  train_world_model,
)


@pytest.fixture(autouse=True)
def _single_thread(monkeypatch):
  monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
  previous = torch.get_num_threads()
  torch.set_num_threads(1)
  yield
  torch.set_num_threads(previous)


def _paths(tmp_path, *, activation=False, frames=6):
  source = tmp_path / "two_slides.xml"
  actuator = (
    '<actuator><general name="filtered" joint="x" dyntype="filter" '
    'dynprm="0.05"/></actuator>'
    if activation
    else ""
  )
  source.write_text(f"""<mujoco model="physics_contract">
    <compiler angle="radian"/><option gravity="0 0 -9.81"/>
    <worldbody><body name="mass" pos="0 0 1">
      <joint name="x" type="slide" axis="1 0 0" range="-2 2"/>
      <joint name="z" type="slide" axis="0 0 1" range="-2 2"/>
      <geom type="sphere" size="0.1" mass="1"/><site name="tcp"/>
    </body></worldbody>{actuator}</mujoco>""")
  robot = RobotModel(
    {
      "model_path": str(source),
      "end_effectors": {"hand": {"site": "tcp"}},
      "collision_check": False,
    }
  )
  times = np.arange(frames, dtype=float) / 30
  x = 0.02 * np.arange(len(times), dtype=float) ** 2
  qpos = np.stack([np.c_[x, np.zeros_like(x)], np.c_[-x, np.zeros_like(x)]])
  rates = [_rates(robot, q, times) for q in qpos]
  target = np.asarray([robot.fk(q) for q in qpos[0]])
  paths = {
    "qpos": qpos,
    "qvel": np.stack([rate[0] for rate in rates]),
    "qacc": np.stack([rate[1] for rate in rates]),
    "time_s": times,
    "interval_qvel": np.diff(qpos, axis=1) * 30,
    "target_eef_poses": target,
    "position_constraint_mask": np.ones(target.shape[:2], bool),
    "orientation_constraint_mask": np.ones(target.shape[:2], bool),
    "eef_names": np.array(robot.eef_names),
    "target_eef_names": np.array(robot.eef_names),
    "metadata_json": json_array({"model_fingerprint": robot.fingerprint}),
  }
  return robot, paths


def test_physics_logs_real_gravity_response_and_replayable_force(tmp_path):
  robot, paths = _paths(tmp_path)
  result = collect_dynamics(
    robot, paths, actuated_joints=["x"], force_limit=0.5, substeps=5
  )
  assert result["state"].shape == (10, 4)
  assert np.max(np.abs(result["action"][:, 0])) == pytest.approx(0.5)
  np.testing.assert_array_equal(result["action"][:, 1], 0)
  # The passive vertical DOF falls despite a constant-height IK reference.
  assert result["next_qpos"][0, 1] < -0.001
  assert result["next_state"][0, 3] < -0.1
  assert not np.allclose(result["next_qpos"], paths["qpos"][:, 1:].reshape(-1, 2))
  np.testing.assert_allclose(result["dt"], 1 / 30, rtol=0, atol=1e-15)
  for first in [0, 5]:
    np.testing.assert_allclose(result["state"][first, :2], paths["qpos"][first // 5, 0])
    np.testing.assert_allclose(
      result["next_state"][first : first + 4], result["state"][first + 1 : first + 5]
    )
  # Replaying only the recorded initial state and applied forces reproduces
  # every logged state; reference qpos is never used during this replay.
  model = mujoco.MjModel.from_xml_path(str(robot.path))
  model.opt.timestep = 1 / (30 * 5)
  data = mujoco.MjData(model)
  for candidate in range(2):
    row0 = candidate * 5
    mujoco.mj_resetData(model, data)
    data.qpos[:] = result["qpos"][row0]
    data.qvel[:] = result["state"][row0, 2:]
    mujoco.mj_forward(model, data)
    for row in range(row0, row0 + 5):
      data.qfrc_applied[:] = result["action"][row]
      for _ in range(5):
        mujoco.mj_step(model, data)
      np.testing.assert_allclose(result["next_qpos"][row], data.qpos, atol=1e-12)
      np.testing.assert_allclose(result["next_state"][row, 2:], data.qvel, atol=1e-12)
    assert data.time == pytest.approx(5 / 30, abs=1e-12)
  info = metadata(result)
  assert info["transition_source"] == "simulation"
  assert info["has_applied_generalized_forces"] is True
  assert info["has_actuator_actions"] is False
  assert "kinematic_action" not in result
  output = tmp_path / "dynamics.npz"
  np.savez_compressed(output, **result)
  assert load_transition_dataset(output)["kind"] == "learned_dynamics"


def test_physics_rejects_omitted_activation_state(tmp_path):
  robot, paths = _paths(tmp_path, activation=True)
  assert robot.model.na == 1
  with pytest.raises(ValueError, match="activation|actuator|na"):
    collect_dynamics(robot, paths, actuated_joints=["x"])


@pytest.mark.parametrize("name", ["kp", "kd", "force_limit"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_physics_rejects_nonfinite_controller_settings(tmp_path, name, value):
  robot, paths = _paths(tmp_path)
  with pytest.raises(ValueError, match="finite|positive"):
    collect_dynamics(robot, paths, actuated_joints=["x"], **{name: value})


def test_inverse_actor_restores_slots_and_reaches_both_encoders():
  torch.manual_seed(3)
  policy = TrajectoryPolicy(
    dict(
      nv=2,
      eef_goal_dim=11,
      trajectory_length=3,
      history_length=2,
      latent_dim=4,
      hidden_dims=[16],
      latent_bc_weight=0.1,
    )
  )
  history = torch.randn(8, 2, 4)
  trajectory, motion = torch.randn(8, 3, 11), torch.randn(8, 4)
  mask = torch.ones(8, 3)
  policy.eval()
  assert policy(history, trajectory).shape == (8, 2)
  assert policy.actor.slot_ranges(8) == [(0, 0), (0, 8)]
  policy.train()
  predicted = policy(history, trajectory, mask, motion)
  assert policy.actor.slot_ranges(8) == [(0, 4), (4, 8)]
  (predicted.square().mean() + policy.actor.auxiliary_loss().mean()).backward()
  for name in ["motion", "trajectory"]:
    gradients = [p.grad for p in policy.actor.encoders[name].parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in gradients)
    assert sum(float(g.abs().sum()) for g in gradients) > 0


def test_student_action_ignores_teacher_answers_and_unavailable_future():
  from tensordict import TensorDict

  from omnik.omni_ik.data.trajectory import trajectory_goal

  torch.manual_seed(7)
  policy = TrajectoryPolicy(dict(
    nv=2, eef_goal_dim=11, trajectory_length=3, history_length=2,
    latent_dim=4, hidden_dims=[16], latent_bc_weight=0.1,
  )).eval()
  history, targets = torch.randn(4, 2, 4), torch.randn(4, 3, 11)
  mask = torch.tensor([[1., 0., 0.]]).repeat(4, 1)
  with torch.no_grad():
    expected = policy(history, targets, mask)
    changed = targets.clone()
    changed[:, 1:] += 1000
    torch.testing.assert_close(policy(history, changed, mask), expected, rtol=0, atol=0)
    observation = TensorDict({
      "history": history,
      "goal_trajectory": trajectory_goal(targets, mask, history[:, -1]),
      "goal_motion": torch.randn(4, 4),
    }, batch_size=[4])
    first = policy(observation)
    observation["goal_motion"] = torch.randn(4, 4) * 1000
    torch.testing.assert_close(policy(observation), first, rtol=0, atol=0)
    del observation["goal_motion"]
    torch.testing.assert_close(policy(observation), first, rtol=0, atol=0)


def test_frozen_world_model_keeps_command_gradient():
  model = build_world_model(dict(
    nv=2, dt=1 / 30, token_dim=0, action_dim=2,
    kind="kinematic_prior", action_input_kind="planned_joint_position_goal",
    hidden_dims=[16],
  )).eval().requires_grad_(False)
  state = torch.randn(4, 4)
  command = torch.randn(4, 2, requires_grad=True)
  _, following = model(state, command, state.new_empty((4, 0)), state.new_empty((4, 0)))
  following.square().mean().backward()
  assert command.grad is not None and torch.isfinite(command.grad).all()
  assert float(command.grad.abs().sum()) > 0
  assert all(p.grad is None for p in model.parameters())


def _dataset(tmp_path):
  # Leave enough contiguous frames for both an actor goal window and an
  # execution replay window before the source episode ends.
  robot, paths = _paths(tmp_path, frames=10)
  values = make_transitions(robot, paths)
  output = tmp_path / "trajectory-transitions.npz"
  np.savez_compressed(output, **values)
  return output, metadata(values)


def test_policy_checkpoint_records_trajectory_contract(tmp_path):
  dataset, info = _dataset(tmp_path)
  world_model = tmp_path / "wm.pt"
  train_world_model(dataset, world_model, steps=1, batch_size=8,
                    hidden_dims=(8,), horizon=4, num_batches=1)
  output = tmp_path / "inverse.pt"
  train_inverse_policy(dataset, output, steps=5, batch_size=8,
                       world_model=world_model, trajectory_length=3,
                       horizon=3, num_batches=1, hidden_dims=(16, 16),
                       num_envs=8, wm_batch_size=4, wm_num_batches=1,
                       wm_horizon=3, replay_capacity=8, replay_ratio=1.5)
  policy, saved = load_inverse_policy(output)
  assert saved["format"] == "omniik-trajectory-joint-goal-policy-v2"
  assert policy.spec["input_kind"] == "eef_trajectory_and_robot_history"
  assert policy.spec["trajectory_length"] == 3
  assert policy.spec["eef_names"] == info["eef_names"]
  world_model_spec = torch.load(world_model, weights_only=True)["model_spec"]
  assert policy.spec["command_semantics"] == "joint_position_goal"
  assert policy.spec["action_layout"] == "neutral_tangent_displacement"
  assert policy.spec["action_scale"] == world_model_spec["action_scale"]
  assert policy.spec["action_offset"] == world_model_spec["action_offset"]
  assert "token_dim" not in policy.spec
  assert "tokenizer_id" not in policy.spec
  assert saved["critic_spec"]["input_dim"] == 4 * policy.spec["nv"]
  assert saved["critic_spec"]["hidden_dims"] == [256, 128]
  assert saved["learner_cfg"]["gamma"] == 0.99
  assert saved["learner_cfg"]["lam"] == 0.95
  assert saved["critic_state_dict"]
  assert saved["optimizer_groups"]["world_model"] > 0
  assert sum(saved["optimizer_groups"].values()) == len(saved["optimizer_state_dicts"])
  assert saved["world_model_state_dict"]
  assert saved["world_model_spec"] == world_model_spec
  assert 0 < saved["wm_update_steps"] == saved["learner_updates"] <= 3
  assert "online_replay_state_dict" not in saved
  assert saved["training_config"]["step_unit"] == "physical_control_step"
  assert saved["training_config"]["collection_steps_per_iteration"] == 1
  assert saved["spec"]["history_length"] == 1
  assert saved["best_state"]["step"] in [3, 4, 5]
  assert saved["spec"]["training_execution"] == "learned_world_model_imagined_rollout"
  direct = saved["metrics"]["direct_eef_eval"]
  assert 0 <= direct["step_success_rate"] <= 1
  assert 0 <= direct["complete_path_success_rate"] <= 1
  assert np.isfinite(direct["position_error_m"]["max"])
  assert np.isfinite(direct["orientation_error_deg"]["max"])
  assert direct["joint_motion"]
  assert direct["per_path"]
  # Inference keeps the existing actor-only checkpoint contract.
  actor_only = tmp_path / "actor-only.pt"
  torch.save({key: saved[key] for key in ["format", "spec", "state_dict"]}, actor_only)
  actor_only_policy, _ = load_inverse_policy(actor_only)
  for key, value in policy.state_dict().items():
    torch.testing.assert_close(value, actor_only_policy.state_dict()[key])
  from omnik.omni_ik.policy.inference import (
    TrajectoryJointController,
    predict_joint_trajectory,
  )

  robot, paths = _paths(tmp_path)
  trajectory = {
    "eef_names": np.asarray(robot.eef_names),
    "eef_poses": paths["target_eef_poses"],
    "time_s": paths["time_s"],
  }
  controller = TrajectoryJointController(robot, output)
  command = controller.step(
    trajectory, paths["qpos"][0, 0], paths["qvel"][0, 0], start=1
  )
  assert command["qpos_command"].shape == (robot.model.nq,)
  assert np.isfinite(command["implied_qvel"]).all()
  assert "qvel_command" not in command
  predicted = predict_joint_trajectory(
    robot, output, trajectory, paths["qpos"][0, 0], paths["qvel"][0, 0]
  )
  assert predicted["qpos"].shape == (6, robot.model.nq)
  assert predicted["implied_qvel"].shape == (5, robot.model.nv)
  assert "qvel_command" not in predicted
  assert np.isfinite(predicted["qpos"]).all()


def test_inverse_training_uses_original_actor_critic_and_restores_policy(tmp_path, monkeypatch):
  from omnik.learners.policy_learner import ActorCriticPolicyLearner
  from omnik.learners.wm_learner import WorldModelLearner
  from omnik.omni_ik.data.trajectory import dataset_trajectory_windows

  original_update = ActorCriticPolicyLearner.update
  horizons = []
  events = []

  def record_update(learner, starts):
    for start in starts:
      assert start["trajectory"].shape[1] == learner.cfg.horizon + 1
      assert start["reference_state"].shape[1] == learner.cfg.horizon + 2
      # The previous action is a position target, not a velocity command.
      decoded_previous = learner.wm_env.dynamics.proc(start["prev_action"])
      nv = decoded_previous.shape[-1]
      torch.testing.assert_close(decoded_previous, start["state"][:, :nv], atol=1e-6, rtol=1e-5)
    before = [p.detach().clone() for p in learner.wm_env.dynamics.parameters()]
    critic_before = [p.detach().clone() for p in learner.critic.parameters()]
    result = original_update(learner, starts)
    horizons.append(learner.cfg.horizon)
    events.append("actor")
    for previous, parameter in zip(before, learner.wm_env.dynamics.parameters(), strict=True):
      torch.testing.assert_close(previous, parameter)
      assert not parameter.requires_grad
    # Actor reward follows the frozen learned model's imagined state. Exact
    # joint-goal execution is used only for collection and direct evaluation.
    assert torch.isfinite(learner.wm_env.rep_state).all()
    assert any(
      not torch.equal(previous, parameter)
      for previous, parameter in zip(critic_before, learner.critic.parameters(), strict=True)
    )
    assert torch.isfinite(result["Policy/value_function"])
    assert torch.isfinite(result["Policy/tracking_reward"])
    return result

  monkeypatch.setattr(ActorCriticPolicyLearner, "update", record_update)
  dataset, _ = _dataset(tmp_path)
  world_model = tmp_path / "velocity-delta-wm.pt"
  train_world_model(dataset, world_model, steps=2, batch_size=8,
                    hidden_dims=(8,), horizon=4, num_batches=1)
  original_wm_update = WorldModelLearner.update

  def record_wm_update(learner, batches):
    batches = list(batches)
    for batch in batches:
      nv = batch["state"].shape[-1] // 2
      # Both newly collected and reference transitions have absolute position
      # goals and interval-consistent velocity labels, with no episode splice.
      torch.testing.assert_close(
        learner.dynamics.proc(batch["action"][:, :-1]),
        batch["state"][:, 1:, :nv], atol=1e-6, rtol=1e-5,
      )
      torch.testing.assert_close(
        batch["state"][:, 1:, nv:],
        (batch["state"][:, 1:, :nv] - batch["state"][:, :-1, :nv])
        / learner.representation.dt,
        atol=1e-5, rtol=1e-5,
      )
    before = [p.detach().clone() for p in learner.dynamics.parameters()]
    result = original_wm_update(learner, batches)
    events.append("wm")
    assert any(
      not torch.equal(previous, parameter)
      for previous, parameter in zip(before, learner.dynamics.parameters(), strict=True)
    )
    assert all(torch.isfinite(value) for value in result.values())
    return result

  # Install after pretraining so only online updates are counted here.
  monkeypatch.setattr(WorldModelLearner, "update", record_wm_update)
  output = tmp_path / "inverse-with-wm.pt"
  metrics = train_inverse_policy(dataset, output, steps=5, batch_size=8,
                                world_model=world_model, trajectory_length=3,
                                horizon=3, num_batches=1, hidden_dims=(16, 16),
                                num_envs=8, wm_batch_size=4, wm_num_batches=1,
                                wm_horizon=3, replay_capacity=8, replay_ratio=1.5)
  assert horizons and horizons == [3] * len(horizons)
  assert events == ["wm", "actor"] * len(horizons)
  assert metrics["method"] == "original_actor_critic_online_world_model_imagination"
  assert metrics["joint_answer_context"] is False
  assert metrics["world_model_frozen"] is False
  assert metrics["world_model_frozen_during_actor_update"] is True
  assert metrics["wm_update_steps"] == metrics["learner_updates"] == len(horizons)
  assert np.isfinite(metrics["direct_eef_eval"]["position_error_m"]["mean"])
  policy, _ = load_inverse_policy(output)
  with np.load(dataset, allow_pickle=False) as saved:
    data = {k: saved[k] for k in saved.files}
  trajectory, mask = dataset_trajectory_windows(data, 3)
  state = torch.tensor(data["state"][:3])
  with torch.no_grad():
    command = policy(state[:, None].repeat(1, policy.spec["history_length"], 1),
                     torch.tensor(trajectory[:3]), torch.tensor(mask[:3]))
  assert command.shape == (3, 2)
  assert torch.isfinite(command).all()


def test_old_answer_token_checkpoint_is_not_loaded_as_trajectory_controller(tmp_path):
  path = tmp_path / "old.pt"
  torch.save({"format": "omniik-token-policy", "spec": {}}, path)
  with pytest.raises(ValueError, match="newly trained trajectory"):
    load_inverse_policy(path)


def test_previous_velocity_policy_cannot_be_used_as_position_goals(tmp_path):
  path = tmp_path / "velocity-policy.pt"
  torch.save({
    "format": "omniik-trajectory-policy-v1",
    "spec": {"command_semantics": "generalized_velocity_not_actuator_action"},
  }, path)
  with pytest.raises(ValueError, match="joint-position-goal"):
    load_inverse_policy(path)
