"""Contract, provenance, leakage and real-Dynamics integration checks."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from omnik.omni_ik.data.data import (
  ACTION_GOAL_LAYOUT,
  ACTION_GOAL_REFERENCE,
  KINEMATIC_ACTION_KIND,
  KINEMATIC_ACTION_SEMANTICS,
  TRANSITION_FORMAT,
)
from omnik.omni_ik.world_model.world_model import (
  STATE_LAYOUT,
  build_world_model,
  load_transition_dataset,
  load_world_model,
  predict_next_state,
  split_by_clip,
  train_world_model,
)

HAS_BACKEND = all(
  find_spec(name) is not None for name in ("torch", "rsl_rl", "tensordict")
)


class _DatasetFixture(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.root = Path(self.tmp.name)

  def tearDown(self):
    self.tmp.cleanup()

  def write_dataset(
    self, *, clip_count=3, action=False, kinematic=False, metadata=None, **overrides
  ):
    rng = np.random.default_rng(7)
    n, nv = 24 * clip_count, 2
    context = np.empty((n, 0), np.float32)
    commands = rng.normal(size=(n, nv)).astype(np.float32)
    applied_commands = commands * np.asarray(
      (metadata or {}).get("action_scale", [1.0] * nv)
    ) + np.asarray((metadata or {}).get("action_offset", [0.0] * nv))
    substeps = (metadata or {}).get("simulation_substeps", 1)
    coefficient = (substeps + 1) / (2 * substeps) if action else 1.0
    state = np.empty((n, 2 * nv), np.float32)
    next_state = np.empty_like(state)
    # Each source is a continuous trajectory, rather than independent pairs.
    # Multi-step supervision must consume its own previous predictions.
    for clip in range(clip_count):
      current = rng.normal(size=2 * nv).astype(np.float32)
      for row in range(clip * 24, (clip + 1) * 24):
        state[row] = current
        if kinematic:
          next_velocity = (commands[row] - current[:nv]) * 30
          current = np.r_[commands[row], next_velocity]
        else:
          next_velocity = 0.75 * current[nv:] + (
            0.12 * applied_commands[row] if action else 0.0
          )
          pose_velocity = current[nv:] + coefficient * (next_velocity - current[nv:])
          current = np.r_[current[:nv] + pose_velocity / 30, next_velocity]
        next_state[row] = current
    values = dict(
      state=state,
      next_state=next_state,
      token_context=context,
      clip_id=np.repeat(np.arange(clip_count), 24),
      transition_index=np.tile(np.arange(24), clip_count),
    )
    if action:
      values["action"] = commands
    if kinematic:
      values["kinematic_action"] = commands
    meta = dict(
      fps=30.0,
      nv=nv,
      state_layout=STATE_LAYOUT,
      transition_source="ik",
      token_context_layout="none",
    )
    if kinematic:
      meta.update(
        format=TRANSITION_FORMAT,
        action_input_kind=KINEMATIC_ACTION_KIND,
        action_layout=ACTION_GOAL_LAYOUT,
        action_reference=ACTION_GOAL_REFERENCE,
        action_semantics=KINEMATIC_ACTION_SEMANTICS,
        kinematic_action_semantics=KINEMATIC_ACTION_SEMANTICS,
      )
    meta.update(metadata or {})
    values["metadata_json"] = np.array(json.dumps(meta))
    values.update(overrides)
    path = self.root / "transitions.npz"
    np.savez_compressed(path, **values)
    return path, values


class TransitionContractTests(_DatasetFixture):
  def test_ik_data_is_explicitly_a_prior(self):
    path, _ = self.write_dataset()
    data = load_transition_dataset(path)
    self.assertEqual(data["kind"], "kinematic_prior")
    self.assertEqual(data["action_input_kind"], "constant_zero_placeholder")
    self.assertAlmostEqual(data["dt"], 1.0 / 30)

  def test_joint_position_goal_stays_kinematic(self):
    path, _ = self.write_dataset(kinematic=True)
    data = load_transition_dataset(path)
    self.assertEqual(data["kind"], "kinematic_prior")
    self.assertEqual(data["action_input_kind"], KINEMATIC_ACTION_KIND)
    self.assertEqual(data["kinematic_action"].shape[1], data["nv"])
    np.testing.assert_array_equal(data["kinematic_action"], data["next_state"][:, :2])

  def test_compact_joint_goals_match_only_configured_active_coordinates(self):
    _, values = self.write_dataset(kinematic=True)
    path, _ = self.write_dataset(
      kinematic=True,
      metadata={"action_dim": 1, "action_dof_indices": [1]},
      kinematic_action=values["kinematic_action"][:, [1]],
    )
    data = load_transition_dataset(path)
    self.assertEqual(data["state"].shape[1], 4)
    self.assertEqual(data["kinematic_action"].shape[1], 1)
    np.testing.assert_array_equal(data["kinematic_action"],
                                  data["next_state"][:, [1]])
    path, _ = self.write_dataset(
      kinematic=True,
      metadata={"action_dim": 1, "action_dof_indices": [2]},
      kinematic_action=values["kinematic_action"][:, [1]],
    )
    with self.assertRaisesRegex(ValueError, "DOF indices"):
      load_transition_dataset(path)

  def test_old_or_unspecified_velocity_action_semantics_are_rejected(self):
    for field, value in [
      ("format", "omniik-transitions-v2"),
      ("action_input_kind", "planned_generalized_velocity"),
      ("action_layout", "generalized_velocity"),
      ("action_reference", "interval_velocity"),
      ("action_semantics", "planned_generalized_velocity"),
      ("kinematic_action_semantics", None),
    ]:
      with self.subTest(field=field):
        path, _ = self.write_dataset(kinematic=True, metadata={field: value})
        with self.assertRaisesRegex(ValueError, "joint-position goal semantics"):
          load_transition_dataset(path)

  def test_velocity_or_dt_scaled_arrays_cannot_be_mislabeled_as_joint_goals(self):
    _, values = self.write_dataset(kinematic=True)
    for wrong in [values["next_state"][:, 2:], values["kinematic_action"] / 30]:
      path, _ = self.write_dataset(kinematic=True, kinematic_action=wrong)
      with self.assertRaisesRegex(ValueError, "without dt scaling"):
        load_transition_dataset(path)

  def test_pseudo_actions_do_not_create_dynamics(self):
    path, _ = self.write_dataset(action=True)
    with self.assertRaisesRegex(ValueError, "logged simulation/hardware"):
      load_transition_dataset(path)
    path, _ = self.write_dataset(
      action=True, metadata={"transition_source": "simulation"}
    )
    with self.assertRaisesRegex(ValueError, "action_semantics"):
      load_transition_dataset(path)
    path, _ = self.write_dataset(
      action=True,
      metadata={
        "transition_source": "simulation",
        "action_semantics": "logged_raw_joint_command",
      },
    )
    self.assertEqual(load_transition_dataset(path)["kind"], "learned_dynamics")

  def test_reject_nonfinite_and_inconsistent_frequency(self):
    bad = np.zeros((72, 4), np.float32)
    bad[1, 1] = np.nan
    path, _ = self.write_dataset(state=bad)
    with self.assertRaisesRegex(ValueError, "finite"):
      load_transition_dataset(path)
    path, _ = self.write_dataset(metadata={"dt": 0.02})
    with self.assertRaisesRegex(ValueError, "conflicts"):
      load_transition_dataset(path)

  def test_split_keeps_all_candidates_of_source_together(self):
    groups = np.tile(np.repeat(["source-a", "source-b", "source-c"], 8), 4)
    train, heldout, report = split_by_clip(groups, seed=4)
    self.assertFalse(set(groups[train]) & set(groups[heldout]))
    self.assertEqual(len(train) + len(heldout), len(groups))
    self.assertEqual(report["heldout_type"], "heldout_source_clips")
    train2, heldout2, _ = split_by_clip(groups, seed=4)
    np.testing.assert_array_equal(train, train2)
    np.testing.assert_array_equal(heldout, heldout2)

  def test_single_source_does_not_claim_heldout(self):
    train, heldout, report = split_by_clip(np.zeros(30, np.int64))
    self.assertEqual(len(train), 30)
    self.assertEqual(len(heldout), 0)
    self.assertEqual(report["heldout_type"], "none_single_clip")

  def test_declared_dof_major_context_preserves_complete_dof_blocks(self):
    path, _ = self.write_dataset(
      metadata={"token_context_layout": "dof_major_flatten"},
      token_context=np.zeros((72, 3), np.float32),
    )
    with self.assertRaisesRegex(ValueError, "divisible"):
      load_transition_dataset(path)
    path, _ = self.write_dataset(
      metadata={"token_context_layout": "dof_major_flatten"},
      token_context=np.zeros((72, 4), np.float32),
    )
    self.assertEqual(load_transition_dataset(path)["token_context"].shape, (72, 4))

  def test_empty_context_is_the_state_action_dataset_contract(self):
    path, _ = self.write_dataset(kinematic=True)
    data = load_transition_dataset(path)
    self.assertEqual(data["token_context"].shape, (72, 0))
    self.assertEqual(data["metadata"]["token_context_layout"], "none")


@unittest.skipUnless(HAS_BACKEND, "Requires the real SuperMimic Torch environment")
class RealDynamicsTests(_DatasetFixture):
  def setUp(self):
    super().setUp()
    import torch

    self.torch = torch
    self.previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)

  def tearDown(self):
    self.torch.set_num_threads(self.previous_threads)
    super().tearDown()

  def test_real_backend_training_and_checkpoint_roundtrip(self):
    from omnik.learners.wm_learner import WorldModelLearner

    path, values = self.write_dataset(kinematic=True)
    output = self.root / "prior.pt"
    updates = []
    original_update = WorldModelLearner.update

    def record_update(learner, batches):
      batches = list(batches)
      updates.append(tuple(batches[0]["state"].shape))
      return original_update(learner, batches)

    with patch.object(WorldModelLearner, "update", record_update):
      metrics = train_world_model(
        path,
        output,
        steps=120,
        batch_size=32,
        hidden_dims=(32, 32),
        lr=0.003,
        seed=6,
        num_batches=1,
      )
    self.assertEqual(updates, [(32, 8, 4)] * 120)
    self.assertEqual(metrics["kind"], "kinematic_prior")
    self.assertEqual(metrics["heldout_type"], "heldout_source_clips")
    self.assertLess(
      metrics["train"]["state_mse"], metrics["train"]["identity_baseline_state_mse"]
    )
    self.assertIsNotNone(metrics["heldout"])
    self.assertEqual(metrics["conditioning"], "state_action_only")
    model, checkpoint = load_world_model(output)
    self.assertEqual(model.__class__.__module__, "omnik.models")
    self.assertEqual(model.__class__.__name__, "Dynamics")
    self.assertEqual(checkpoint["model_spec"]["token_dim"], 0)
    self.assertEqual(checkpoint["model_spec"]["token_context_layout"], "none")
    self.assertEqual(set(checkpoint["provenance"]), {"dataset_sha256"})
    model_spec = checkpoint["model_spec"]
    raw_action = (
      values["kinematic_action"][:5] - np.asarray(model_spec["action_offset"])
    ) / np.asarray(model_spec["action_scale"])
    prediction = predict_next_state(model, values["state"][:5], action=raw_action)
    rebuilt = build_world_model(checkpoint["model_spec"])
    rebuilt.load_state_dict(checkpoint["state_dict"])
    np.testing.assert_allclose(
      prediction.numpy(),
      predict_next_state(
        rebuilt, values["state"][:5], values["token_context"][:5], action=raw_action
      ).numpy(),
      atol=1e-7,
    )
    train, _, _ = split_by_clip(values["clip_id"], seed=6)
    mean = checkpoint["normalizers"]["state"]["_mean"].numpy().reshape(-1)
    np.testing.assert_allclose(mean, values["state"][train].mean(axis=0), atol=1e-6)
    self.assertTrue(Path(str(output) + ".metrics.json").is_file())
    with self.assertRaises(FileExistsError):
      train_world_model(path, output, steps=1, num_batches=1)

  def test_single_clip_training_reports_no_generalization(self):
    path, _ = self.write_dataset(clip_count=1, kinematic=True)
    metrics = train_world_model(
      path, self.root / "single.pt", steps=2, hidden_dims=(8,), num_batches=1
    )
    self.assertEqual(metrics["heldout_type"], "none_single_clip")
    self.assertIsNone(metrics["heldout"])

  def test_observed_simulation_uses_original_ten_substep_coefficient(self):
    path, _ = self.write_dataset(
      action=True,
      metadata={
        "transition_source": "simulation",
        "action_semantics": "logged_applied_generalized_force",
        "simulation_substeps": 10,
      },
    )
    output = self.root / "ten-substep.pt"
    train_world_model(
      path, output, steps=1, batch_size=8, hidden_dims=(8,), num_batches=1
    )
    model, checkpoint = load_world_model(output)
    self.assertEqual(checkpoint["model_spec"]["kind"], "learned_dynamics")
    self.assertAlmostEqual(checkpoint["model_spec"]["substep_coeff"], 0.55)
    self.assertAlmostEqual(model.omniik_spec["substep_coeff"], 0.55)

  def test_active_action_model_holds_inactive_position_and_zeroes_velocity(self):
    torch = self.torch
    spec = dict(
      nv=3, dt=1 / 30, token_dim=0, action_dim=1,
      action_dof_indices=[1], kind="kinematic_prior",
      action_input_kind=KINEMATIC_ACTION_KIND, hidden_dims=(8,),
    )
    model = build_world_model(spec)
    state = torch.randn(4, 6)
    action = torch.randn(4, 1, requires_grad=True)
    _, predicted = model(state, action, state[:, :0], state[:, :0])
    torch.testing.assert_close(predicted[:, [0, 2]], state[:, [0, 2]])
    torch.testing.assert_close(predicted[:, [3, 5]], torch.zeros(4, 2))
    predicted[:, [1, 4]].square().sum().backward()
    self.assertTrue(torch.isfinite(action.grad).all())
    self.assertGreater(float(action.grad.abs().sum()), 0)
    self.assertEqual(model.mlp[0].in_features, 7)
    with self.assertRaisesRegex(ValueError, "action_dim"):
      build_world_model(dict(spec, action_dim=2))

  def test_planned_joint_goal_is_differentiable_and_not_observed_action(self):
    spec = dict(
      nv=2,
      dt=1 / 30,
      token_dim=0,
      action_dim=2,
      kind="kinematic_prior",
      action_input_kind=KINEMATIC_ACTION_KIND,
      hidden_dims=(16,),
    )
    model = build_world_model(spec)
    model.eval()
    state = self.torch.zeros(4, 4)
    context = self.torch.empty(4, 0)
    goal = self.torch.randn(4, 2, requires_grad=True)
    _, predicted = model(state, goal, state.new_empty(4, 0), context)
    predicted.square().mean().backward()
    self.assertIsNotNone(goal.grad)
    self.assertTrue(self.torch.isfinite(goal.grad).all())
    self.assertGreater(float(goal.grad.abs().sum()), 0)
    baseline = predict_next_state(model, state, action=goal.detach())
    changed = predict_next_state(model, state, action=goal.detach() + 1)
    self.assertGreater(float((changed - baseline).abs().sum()), 0)
    with self.assertRaisesRegex(ValueError, "requires"):
      predict_next_state(model, state, context)
    path, _ = self.write_dataset(kinematic=True)
    output = self.root / "joint-goal.pt"
    train_world_model(path, output, steps=2, hidden_dims=(8,), num_batches=1)
    _, checkpoint = load_world_model(output)
    self.assertEqual(checkpoint["model_spec"]["kind"], "kinematic_prior")
    self.assertEqual(
      checkpoint["model_spec"]["action_input_kind"], KINEMATIC_ACTION_KIND
    )

  def test_joint_goal_action_changes_displacement_while_head_predicts_velocity_delta(self):
    torch = self.torch
    model = build_world_model(
      dict(
        nv=2, dt=1 / 30, token_dim=0, action_dim=2,
        kind="kinematic_prior", action_input_kind=KINEMATIC_ACTION_KIND,
        hidden_dims=(8,),
      )
    )
    model.state_normalizer = torch.nn.Identity()
    model.action_normalizer = torch.nn.Identity()
    # A known exact velocity-delta predictor for an ideal position-goal servo:
    # dv = (goal - current_position)/dt - current_velocity.
    model.mlp = torch.nn.Linear(6, 2, bias=False)
    with torch.no_grad():
      model.mlp.weight.copy_(torch.tensor([
        [-30., 0., -1., 0., 30., 0.],
        [0., -30., 0., -1., 0., 30.],
      ]))
    state = torch.tensor([[0.1, -0.3, 0.4, 0.2], [0.25, 0.2, -0.1, 0.7]])
    goal = torch.tensor([[0.3, 0.4], [0.3, 0.4]])
    following = predict_next_state(model, state, action=goal)
    torch.testing.assert_close(model.proc(goal), goal)
    torch.testing.assert_close(following[:, :2], goal)
    torch.testing.assert_close(following[:, 2:], (goal - state[:, :2]) * 30)
    self.assertFalse(torch.allclose(following[0, 2:], following[1, 2:]))
    self.assertEqual(model.omniik_spec["prediction"], "generalized_velocity_delta")
    self.assertEqual(model.omniik_spec["prediction_dim"], 2)

  def test_legacy_velocity_world_model_is_not_relabelled_when_inspected(self):
    spec = dict(
      nv=2, dt=1 / 30, token_dim=0, action_dim=2,
      kind="kinematic_prior", action_input_kind="planned_generalized_velocity",
      hidden_dims=(8,),
    )
    model = build_world_model(spec)
    self.assertEqual(model.omniik_spec["action_input_kind"], "planned_generalized_velocity")
    self.assertNotIn("action_layout", model.omniik_spec)

  def test_new_training_requires_explicit_joint_goal_actions(self):
    path, _ = self.write_dataset()
    output = self.root / "placeholder.pt"
    with self.assertRaisesRegex(ValueError, "planned_joint_position_goal"):
      train_world_model(path, output, steps=1, hidden_dims=(8,), num_batches=1)
    self.assertFalse(output.exists())

  def test_observed_dynamics_requires_applied_action_at_prediction(self):
    spec = dict(
      nv=2,
      dt=1 / 30,
      token_dim=0,
      action_dim=2,
      kind="learned_dynamics",
      hidden_dims=(8,),
    )
    model = build_world_model(spec)
    with self.assertRaisesRegex(ValueError, "requires"):
      predict_next_state(model, np.zeros((1, 4)))
    prediction = predict_next_state(
      model, np.zeros((1, 4)), action=np.ones((1, 2))
    )
    self.assertEqual(tuple(prediction.shape), (1, 4))

  def test_new_training_rejects_legacy_joint_answer_context(self):
    path, _ = self.write_dataset(
      clip_count=1,
      metadata={
        "token_context_layout": "dof_major_flatten",
        "tokenizer_id": "fixture-tokenizer",
      },
      token_context=np.zeros((24, 4), np.float32),
    )
    output = self.root / "flatten.pt"
    with self.assertRaisesRegex(ValueError, "Joint-answer token_context"):
      train_world_model(
        path, output, steps=1, hidden_dims=(8,), num_batches=1
      )
    self.assertFalse(output.exists())

  def test_action_scaling_uses_training_joint_goal_statistics_and_roundtrips(self):
    path, values = self.write_dataset(kinematic=True)
    output = self.root / "scaled.pt"
    train_world_model(
      path, output, steps=1, batch_size=4, hidden_dims=(8,), num_batches=1
    )
    model, checkpoint = load_world_model(output)
    train, _, _ = split_by_clip(values["clip_id"], seed=0)
    training_goals = values["kinematic_action"][train].astype(np.float64)
    expected_scale = np.maximum(training_goals.std(axis=0), 1e-3).astype(np.float32)
    expected_offset = training_goals.mean(axis=0).astype(np.float32)
    command = self.torch.tensor([[0.3, 0.4]])
    self.torch.testing.assert_close(
      model.proc(command),
      command * self.torch.from_numpy(expected_scale) + self.torch.from_numpy(expected_offset),
    )
    np.testing.assert_array_equal(checkpoint["model_spec"]["action_scale"], expected_scale)
    np.testing.assert_array_equal(checkpoint["model_spec"]["action_offset"], expected_offset)
    normalizer_mean = checkpoint["normalizers"]["action"]["_mean"].numpy().reshape(-1)
    np.testing.assert_allclose(normalizer_mean, training_goals.mean(axis=0), atol=1e-6)
    self.assertEqual(checkpoint["model_spec"]["action_scale_source"], "training_joint_goal_mean_std")


if __name__ == "__main__":
  unittest.main()
