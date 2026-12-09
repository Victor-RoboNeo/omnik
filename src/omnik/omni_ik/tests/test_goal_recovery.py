"""Adaptive IK retries retain nodes and repair real rate-constrained graphs."""

import importlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

from omnik.ik_gen import RobotModel
from omnik.omni_ik.data.goal import _sample_frame, build_goal
from omnik.omni_ik.data.search import SearchBudgetExceeded, TrajectorySearchError

goal_module = importlib.import_module("omnik.omni_ik.data.goal")


class GoalRecoveryTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.directory = tempfile.TemporaryDirectory()
    cls.root = Path(cls.directory.name)
    model = cls.root / "redundant_slider.xml"
    model.write_text("""<mujoco><worldbody><body name="first">
      <joint name="a" type="slide" axis="1 0 0" range="-2 2"/>
      <geom type="sphere" size="0.01" mass="1"/>
      <body name="second">
        <joint name="b" type="slide" axis="1 0 0" range="-2 2"/>
        <geom type="sphere" size="0.01" mass="1"/>
        <site name="tcp"/>
      </body>
    </body></worldbody></mujoco>""")
    cls.robot = RobotModel(
      dict(
        model_path=str(model),
        active_joints=["a", "b"],
        end_effectors={"hand": {"site": "tcp"}},
        collision_check=False,
      )
    )

  @classmethod
  def tearDownClass(cls):
    cls.directory.cleanup()

  def setUp(self):
    self.options = dict(
      candidates=1,
      top_k=1,
      attempts_per_frame=8,
      passes=1,
      retry_rounds=3,
      retry_window=0,
      position_radius=0,
      orientation_radius=0,
      position_tolerance=1e-5,
      orientation_tolerance=1e-5,
      seed=29,
    )
    self.calls = []

  def q(self, frame, branch=0.0):
    """Redundant branches have the same EEF x=0.01*frame."""
    qpos = self.robot.neutral.copy()
    qpos[self.robot.scalar["a"][1]] = 0.01 * frame + branch
    qpos[self.robot.scalar["b"][1]] = -branch
    return qpos

  def trajectory(self, frames=5):
    return dict(
      time_s=np.arange(frames, dtype=float),
      eef_names=np.asarray(self.robot.eef_names),
      eef_poses=np.asarray([self.robot.fk(self.q(t)) for t in range(frames)]),
      pose_mode=np.asarray("absolute"),
      coordinate_frame=np.asarray("world"),
      quaternion_order=np.asarray("wxyz"),
    )

  def sampler(self, produce):
    def sample(
      robot,
      target,
      pmask,
      omask,
      old,
      neighbors,
      hint,
      library,
      rng,
      *,
      attempts,
      **kwargs,
    ):
      frame = int(round(float(target[0, 0]) / 0.01))
      call = dict(
        frame=frame,
        attempts=attempts,
        old=[q.copy() for q in old],
        target=target.copy(),
        masks=(pmask.copy(), omask.copy()),
      )
      self.calls.append(call)
      choices = [q.copy() for q in old]
      for q in produce(frame, attempts, old, rng):
        if not any(np.allclose(q, prior, atol=1e-12) for prior in choices):
          choices.append(q.copy())
      return choices, dict(
        attempts=attempts,
        ik_calls=0,
        ik_converged=0,
        ik_iterations=0,
        accepted=len(choices),
        unique=len(choices) - len(old),
        retained=len(choices),
        failures={},
      )

    return sample

  def metadata(self, result):
    return json.loads(str(result["metadata_json"].item()))

  def test_missing_frame_gets_doubled_budget_without_recomputing_other_frames(self):
    def produce(frame, attempts, old, rng):
      return [] if frame == 2 and attempts < 32 else [self.q(frame)]

    trajectory = self.trajectory()
    with mock.patch.object(goal_module, "_sample_frame", self.sampler(produce)):
      result, atlas = build_goal(self.robot, trajectory, **self.options)
    self.assertEqual(
      [call["attempts"] for call in self.calls if call["frame"] == 2],
      [8, 16, 32],
    )
    self.assertEqual(
      {call["frame"] for call in self.calls if call["attempts"] > 8}, {2}
    )
    for frame in (0, 1, 3, 4):
      self.assertEqual(sum(call["frame"] == frame for call in self.calls), 1)
    for call in self.calls:
      np.testing.assert_array_equal(
        call["target"], trajectory["eef_poses"][call["frame"]]
      )
    np.testing.assert_array_equal(atlas["candidate_counts"], np.ones(5, dtype=int))
    self.assertEqual(self.metadata(result)["recovery_rounds_used"], 2)
    self.assertTrue(self.metadata(result)["finite_graph_global_optimum_certified"])

  def test_underfilled_frame_gets_additional_candidates_only_at_that_frame(self):
    def produce(frame, attempts, old, rng):
      if frame == 2 and attempts == 8:
        return [self.q(frame)]
      return [self.q(frame), self.q(frame, 0.1)]

    options = dict(self.options, candidates=2, retry_min_candidates=2)
    with mock.patch.object(goal_module, "_sample_frame", self.sampler(produce)):
      result, atlas = build_goal(self.robot, self.trajectory(), **options)
    self.assertEqual(
      {call["frame"] for call in self.calls if call["attempts"] > 8}, {2}
    )
    np.testing.assert_array_equal(atlas["candidate_counts"], [2] * 5)
    self.assertEqual(self.metadata(result)["recovery_rounds_used"], 1)
    self.assertTrue(np.isfinite(result["path_cost"]).all())

  def disconnected_sampler(self):
    def produce(frame, attempts, old, rng):
      if attempts == 8:
        return [self.q(frame, 0 if frame < 5 else 1)]
      return [self.q(frame, 0.5)] if frame == 5 else []

    return self.sampler(produce)

  def test_disconnected_edge_repairs_a_local_window_and_preserves_old_nodes(self):
    options = dict(self.options, max_velocity=0.6, retry_window=1)
    with mock.patch.object(goal_module, "_sample_frame", self.disconnected_sampler()):
      result, atlas = build_goal(self.robot, self.trajectory(9), **options)
    retried = {call["frame"] for call in self.calls if call["attempts"] > 8}
    self.assertIn(5, retried)
    self.assertTrue(retried <= set(range(2, 7)), retried)
    self.assertTrue(retried.isdisjoint({0, 1, 7, 8}))
    self.assertEqual(self.metadata(result)["recovery_rounds_used"], 1)
    for frame in range(9):
      candidates = atlas["qpos"][atlas["frame_index"] == frame]
      old = self.q(frame, 0 if frame < 5 else 1)
      self.assertTrue(any(np.array_equal(q, old) for q in candidates))
    self.assertGreater(atlas["candidate_counts"][5], options["candidates"])
    self.assertLessEqual(np.max(np.abs(result["interval_qvel"])), 0.6 + 1e-10)

  def acceleration_sampler(self):
    def produce(frame, attempts, old, rng):
      if attempts == 8:
        return [self.q(frame, 0 if frame == 0 else 1)]
      return [self.q(frame, 0.5)] if frame == 1 else []

    return self.sampler(produce)

  def test_acceleration_only_disconnection_resamples_the_triple_window(self):
    options = dict(self.options, max_acceleration=0.5)
    with mock.patch.object(goal_module, "_sample_frame", self.acceleration_sampler()):
      result, atlas = build_goal(self.robot, self.trajectory(3), **options)
    retried = {call["frame"] for call in self.calls if call["attempts"] > 8}
    self.assertEqual(retried, {0, 1, 2})
    self.assertEqual(self.metadata(result)["recovery_rounds_used"], 1)
    self.assertEqual(atlas["candidate_counts"][1], 2)
    self.assertLessEqual(np.max(np.abs(result["qacc"])), 0.5 + 1e-10)

  def test_hard_initial_anchor_is_exempt_from_filling_and_never_resampled(self):
    for needs_retry in (False, True):
      with self.subTest(needs_retry=needs_retry):
        self.calls.clear()

        def produce(frame, attempts, old, rng, needs_retry=needs_retry):
          if needs_retry and frame == 2 and attempts == 8:
            return [self.q(frame)]
          return [self.q(frame), self.q(frame, 0.1)]

        options = dict(
          self.options,
          candidates=2,
          retry_min_candidates=2,
          initial_qpos=self.robot.neutral.copy(),
        )
        with mock.patch.object(goal_module, "_sample_frame", self.sampler(produce)):
          result, atlas = build_goal(self.robot, self.trajectory(), **options)
        self.assertTrue(all(call["frame"] != 0 for call in self.calls))
        self.assertEqual(
          self.metadata(result)["recovery_rounds_used"], int(needs_retry)
        )
        self.assertEqual(atlas["candidate_counts"][0], 1)
        np.testing.assert_array_equal(result["qpos"][0, 0], self.robot.neutral)
        if needs_retry:
          self.assertEqual(
            {call["frame"] for call in self.calls if call["attempts"] > 8}, {2}
          )

  def test_multiple_empty_edges_repair_the_union_in_one_round(self):
    branches = [0, 1, 1, -1, -1]
    supplements = {1: 0.5, 2: 0.0, 3: -0.5}

    def produce(frame, attempts, old, rng):
      if attempts == 8:
        return [self.q(frame, branches[frame])]
      return [self.q(frame, supplements[frame])] if frame in supplements else []

    options = dict(self.options, max_velocity=0.6, retry_window=0)
    with mock.patch.object(goal_module, "_sample_frame", self.sampler(produce)):
      result, atlas = build_goal(self.robot, self.trajectory(), **options)
    self.assertEqual(
      {call["frame"] for call in self.calls if call["attempts"] > 8}, {0, 1, 2, 3}
    )
    self.assertEqual(self.metadata(result)["recovery_rounds_used"], 1)
    rounds = self.metadata(result)["diagnostics"]["recovery"]["rounds"]
    self.assertEqual(rounds[0]["failure_frames"], [1, 3])
    self.assertEqual(rounds[1]["frames"], [0, 1, 2, 3])
    self.assertEqual(max(call["attempts"] for call in self.calls), 16)
    self.assertLessEqual(np.max(np.abs(result["interval_qvel"])), 0.6 + 1e-10)
    for frame, branch in enumerate(branches):
      old = self.q(frame, branch)
      candidates = atlas["qpos"][atlas["frame_index"] == frame]
      self.assertTrue(any(np.array_equal(q, old) for q in candidates))

  def test_checked_edges_are_cached_across_recovery_rounds(self):
    checked = []
    real_edge = goal_module._edge

    def edge(robot, first, second, *args, **kwargs):
      checked.append((first.tobytes(), second.tobytes()))
      return real_edge(robot, first, second, *args, **kwargs)

    options = dict(self.options, max_velocity=0.6, retry_window=1)
    with (
      mock.patch.object(goal_module, "_sample_frame", self.disconnected_sampler()),
      mock.patch.object(goal_module, "_edge", side_effect=edge),
    ):
      result, _ = build_goal(self.robot, self.trajectory(9), **options)
    self.assertTrue(checked)
    self.assertTrue(all(count == 1 for count in Counter(checked).values()))
    self.assertEqual(
      self.metadata(result)["diagnostics"]["edge_evaluations"], len(checked)
    )

  def test_edge_budget_is_cumulative_and_exhaustion_is_not_retried(self):
    options = dict(
      self.options, max_velocity=0.6, retry_window=1, max_edge_evaluations=9
    )
    with (
      mock.patch.object(goal_module, "_sample_frame", self.disconnected_sampler()),
      self.assertRaises(SearchBudgetExceeded) as context,
    ):
      build_goal(self.robot, self.trajectory(9), **options)
    self.assertEqual(context.exception.diagnostics["edge_evaluations"], 9)
    self.assertEqual(max(call["attempts"] for call in self.calls), 16)

  def test_transition_budget_is_cumulative_and_exhaustion_is_not_retried(self):
    options = dict(self.options, max_acceleration=0.5, max_transitions=3)
    with (
      mock.patch.object(goal_module, "_sample_frame", self.acceleration_sampler()),
      self.assertRaises(SearchBudgetExceeded),
    ):
      build_goal(self.robot, self.trajectory(3), **options)
    self.assertEqual(max(call["attempts"] for call in self.calls), 16)

  def test_retry_rounds_zero_preserves_the_original_failure_contract(self):
    def produce(frame, attempts, old, rng):
      return [] if frame == 2 else [self.q(frame)]

    with (
      mock.patch.object(goal_module, "_sample_frame", self.sampler(produce)),
      self.assertRaises(TrajectorySearchError),
    ):
      build_goal(self.robot, self.trajectory(), **dict(self.options, retry_rounds=0))
    self.assertEqual(len(self.calls), 5)
    self.assertEqual({call["attempts"] for call in self.calls}, {8})

  def test_exhausted_retries_raise_instead_of_returning_a_partial_path(self):
    def produce(frame, attempts, old, rng):
      return [] if frame == 2 else [self.q(frame)]

    with (
      mock.patch.object(goal_module, "_sample_frame", self.sampler(produce)),
      self.assertRaises(TrajectorySearchError),
    ):
      build_goal(self.robot, self.trajectory(), **dict(self.options, retry_rounds=2))
    self.assertEqual(
      [call["attempts"] for call in self.calls if call["frame"] == 2], [8, 16, 32]
    )

  def test_retries_are_deterministic_for_the_same_seed(self):
    def produce(frame, attempts, old, rng):
      if frame == 2 and attempts == 8:
        return []
      return [self.q(frame, float(rng.uniform(0, 0.1)))]

    with mock.patch.object(goal_module, "_sample_frame", self.sampler(produce)):
      first, first_atlas = build_goal(self.robot, self.trajectory(), **self.options)
    self.calls.clear()
    with mock.patch.object(goal_module, "_sample_frame", self.sampler(produce)):
      second, second_atlas = build_goal(self.robot, self.trajectory(), **self.options)
    np.testing.assert_array_equal(first["qpos"], second["qpos"])
    np.testing.assert_array_equal(first["path_cost"], second["path_cost"])
    np.testing.assert_array_equal(first_atlas["qpos"], second_atlas["qpos"])

  def test_nonempty_underfilled_graph_can_succeed_at_retry_limit(self):
    def produce(frame, attempts, old, rng):
      return [self.q(frame)]

    options = dict(self.options, candidates=2, retry_rounds=1)
    with mock.patch.object(goal_module, "_sample_frame", self.sampler(produce)):
      result, atlas = build_goal(self.robot, self.trajectory(), **options)
    self.assertEqual(self.metadata(result)["recovery_rounds_used"], 1)
    np.testing.assert_array_equal(atlas["candidate_counts"], [1] * 5)
    self.assertTrue(self.metadata(result)["finite_graph_global_optimum_certified"])

  def test_append_only_recovery_cannot_increase_the_graph_optimum(self):
    def produce(frame, attempts, old, rng):
      return [self.q(frame, 0.5 if attempts == 8 else 0.0)]

    options = dict(self.options, candidates=2, retry_rounds=1)
    with mock.patch.object(goal_module, "_sample_frame", self.sampler(produce)):
      result, atlas = build_goal(self.robot, self.trajectory(), **options)
    info = self.metadata(result)
    rounds = info["diagnostics"]["recovery"]["rounds"]
    self.assertEqual([row["status"] for row in rounds], ["path_found"] * 2)
    self.assertLessEqual(rounds[1]["best_cost"], rounds[0]["best_cost"] + 1e-12)
    self.assertAlmostEqual(float(result["path_cost"][0]), rounds[1]["best_cost"])
    np.testing.assert_array_equal(atlas["candidate_counts"], [2] * 5)

  def test_sampler_preserves_every_old_candidate_when_supplementing(self):
    old, neighbor = self.q(0), self.q(0, 0.5)
    choices, _ = _sample_frame(
      self.robot,
      self.robot.fk(old),
      np.ones(1, dtype=bool),
      np.ones(1, dtype=bool),
      [old],
      [neighbor],
      None,
      None,
      np.random.default_rng(0),
      count=1,
      attempts=1,
      retrieval_count=1,
      ik_iterations=4,
      ptol=1e-5,
      otol=1e-5,
      pradius=0,
      oradius=0,
      preserve_old=True,
    )
    self.assertTrue(any(np.array_equal(q, old) for q in choices))
    self.assertTrue(any(np.array_equal(q, neighbor) for q in choices))
    self.assertEqual(len(choices), 2)

  def test_invalid_retry_options_fail_before_sampling(self):
    cases = [
      dict(retry_rounds=-1),
      dict(retry_rounds=True),
      dict(retry_rounds=1.5),
      dict(retry_window=-1),
      dict(retry_window=True),
      dict(retry_min_candidates=0),
      dict(retry_min_candidates=2),
    ]
    for update in cases:
      with (
        self.subTest(update=update),
        mock.patch.object(goal_module, "_sample_frame") as sample,
        self.assertRaises(ValueError),
      ):
        build_goal(self.robot, self.trajectory(), **dict(self.options, **update))
      sample.assert_not_called()


if __name__ == "__main__":
  unittest.main()
