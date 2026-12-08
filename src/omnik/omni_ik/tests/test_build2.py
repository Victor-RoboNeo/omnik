"""Trajectory-local candidate sampling, original-target and edge contracts."""

import json
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from omnik.ik_gen import RobotModel
from omnik.omni_ik.data.build2 import build2, _delta_edge, _target_deltas
from omnik.omni_ik.data.search import TrajectorySearchError


class Build2Tests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.directory = tempfile.TemporaryDirectory()
    cls.root = Path(cls.directory.name)
    model = cls.root / "redundant_hands.xml"
    model.write_text('''<mujoco><compiler angle="radian"/><worldbody>
      <body name="left" pos="0 0.4 0">
        <joint name="left_a" type="slide" axis="1 0 0" range="-1 1"/>
        <geom type="sphere" size="0.02" mass="1"/>
        <body name="left_second">
          <joint name="left_b" type="slide" axis="1 0 0" range="-1 1"/>
          <geom type="sphere" size="0.02" mass="1"/>
          <site name="left_tcp"/>
        </body>
      </body>
      <body name="right" pos="0 -0.4 0">
        <joint name="right_a" type="slide" axis="1 0 0" range="-1 1"/>
        <geom type="sphere" size="0.02" mass="1"/>
        <body name="right_second">
          <joint name="right_b" type="slide" axis="1 0 0" range="-1 1"/>
          <geom type="sphere" size="0.02" mass="1"/>
          <site name="right_tcp"/>
        </body>
      </body>
      <body name="auxiliary" pos="0 0 1">
        <joint name="aux" type="slide" axis="0 0 1" range="-0.5 0.5"/>
        <geom type="sphere" size="0.02" mass="1"/>
      </body>
    </worldbody></mujoco>''')
    cls.config = {
      "model_path": str(model),
      "active_joints": ["left_a", "left_b", "right_a", "right_b"],
      "locked_joints": {"aux": 0.17},
      "end_effectors": {"left": {"site": "left_tcp"}, "right": {"site": "right_tcp"}},
      "collision_check": False,
    }
    cls.robot = RobotModel(cls.config)
    q = np.repeat(cls.robot.neutral[None], 4, axis=0)
    q[:, cls.robot.scalar["left_a"][1]] = np.linspace(0.0, 0.012, len(q))
    q[:, cls.robot.scalar["right_a"][1]] = np.linspace(0.0, -0.009, len(q))
    cls.target = np.asarray([cls.robot.fk(row) for row in q])
    cls.deltas, cls.dpm, cls.dom = _target_deltas(
      cls.robot, cls.target, np.ones((4, 2), dtype=bool), np.ones((4, 2), dtype=bool))
    cls.identity_delta = np.zeros((2, 7))
    cls.identity_delta[:, 3] = 1.0
    cls.trajectory = {
      "time_s": np.arange(len(q)) / 30,
      "eef_names": np.asarray(cls.robot.eef_names),
      "eef_poses": cls.target,
      "pose_mode": np.asarray("absolute"),
      "coordinate_frame": np.asarray("world"),
      "quaternion_order": np.asarray("wxyz"),
    }
    cls.options = dict(
      candidates=8, top_k=3, beam_width=16, attempts_per_frame=32,
      position_radius=0.01, orientation_radius=np.deg2rad(1.5), ik_iterations=80,
      position_tolerance=0.02,
      orientation_tolerance=np.deg2rad(3), seed=31, input_basis="robot",
    )
    cls.result, cls.atlas = build2(cls.robot, cls.trajectory, **cls.options)

  @classmethod
  def tearDownClass(cls):
    cls.directory.cleanup()

  def test_multiple_complete_paths_track_original_targets_and_keep_inactive_joint(self):
    result = self.result
    self.assertEqual(result["qpos"].shape[1:], (4, self.robot.model.nq))
    self.assertGreaterEqual(len(result["qpos"]), 1)
    self.assertLessEqual(len(result["qpos"]), 3)
    np.testing.assert_allclose(result["target_eef_poses"], self.target)
    np.testing.assert_allclose(result["target_eef_deltas"], self.deltas)
    np.testing.assert_array_equal(result["delta_position_constraint_mask"][0], False)
    np.testing.assert_array_equal(result["delta_orientation_constraint_mask"][0], False)
    self.assertEqual(result["step_target_eef_poses"].shape, (len(result["qpos"]), 4, 2, 7))
    self.assertLessEqual(np.nanmax(result["delta_position_error_m"]), 0.02 + 1e-10)
    self.assertLessEqual(np.nanmax(result["delta_orientation_error_rad"]), np.deg2rad(3) + 1e-10)
    address = self.robot.scalar["aux"][1]
    np.testing.assert_allclose(result["qpos"][..., address], 0.17)
    np.testing.assert_allclose(self.atlas["qpos"][..., address], 0.17)
    self.assertEqual(result["qvel"].shape, (len(result["qpos"]), 4, self.robot.model.nv))
    self.assertEqual(result["interval_qvel"].shape, (len(result["qpos"]), 3, self.robot.model.nv))

  def test_frame_candidates_and_saved_edges_have_real_parent_links(self):
    atlas = self.atlas
    counts = atlas["candidate_counts"]
    np.testing.assert_array_equal(counts, np.asarray([1, 8, 8, 8]))
    self.assertEqual(len(atlas["qpos"]), int(np.sum(counts)))
    np.testing.assert_array_equal(np.bincount(atlas["frame_index"], minlength=4), counts)
    parents, children = atlas["edge_parent"], atlas["edge_child"]
    self.assertGreater(len(parents), 0)
    self.assertEqual(len(parents), len(children))
    for parent, child in zip(parents, children, strict=True):
      t = int(atlas["frame_index"][child])
      self.assertEqual(int(atlas["frame_index"][parent]), t - 1)
      okay, reason, _ = _delta_edge(
        self.robot, atlas["qpos"][parent], atlas["qpos"][child], 1 / 30,
        np.full(self.robot.model.nv, np.inf), self.deltas[t],
        self.dpm[t], self.dom[t], 0.02, np.deg2rad(3),
      )
      self.assertTrue(okay, reason)
    for frame in range(1, 4):
      frame_children = np.flatnonzero(atlas["frame_index"] == frame)
      self.assertTrue(set(frame_children).issubset(set(children.tolist())))

  def test_seed_is_deterministic_and_npz_is_pickle_free(self):
    result, atlas = build2(self.robot, self.trajectory, **self.options)
    for key in ("qpos", "qvel", "path_cost"):
      np.testing.assert_allclose(result[key], self.result[key])
    for key in ("qpos", "frame_index", "edge_parent", "edge_child"):
      np.testing.assert_array_equal(atlas[key], self.atlas[key])
    for label, data in (("paths", result), ("atlas", atlas)):
      file = self.root / f"{label}.npz"
      np.savez_compressed(file, **data)
      with np.load(file, allow_pickle=False) as saved:
        for key in saved.files:
          self.assertNotEqual(saved[key].dtype.kind, "O")
        json.loads(str(saved["metadata_json"].item()))

  def test_unreachable_target_does_not_return_a_partial_success(self):
    poses = self.target.copy()
    poses[1:, 0, 0] += 10.0
    options = dict(self.options, attempts_per_frame=8, candidates=2, top_k=1)
    with self.assertRaises(TrajectorySearchError):
      build2(self.robot, dict(self.trajectory, eef_poses=poses), **options)

  def test_velocity_limits_reject_an_individually_reachable_jump(self):
    robot = RobotModel(dict(self.config, velocity_limits=[0.01] * self.robot.model.nv))
    poses = self.target[:2].copy()
    poses[1, 0, 0] = 0.06
    trajectory = dict(self.trajectory, time_s=np.arange(2) / 30, eef_poses=poses)
    options = dict(self.options, attempts_per_frame=16, candidates=4, top_k=1, position_radius=0.003, orientation_radius=0.0, position_tolerance=0.01)
    with self.assertRaises(TrajectorySearchError) as error:
      build2(robot, trajectory, **options)
    self.assertGreater(error.exception.diagnostics["rejected_edges"].get("velocity_limit", 0), 0)

  def test_sampler_spends_full_1000_ik_proposals_without_global_joint_sampling(self):
    module = importlib.import_module("omnik.omni_ik.data.build2")
    statistics = {}
    with mock.patch.object(self.robot, "refine", wraps=self.robot.refine) as refine, \
         mock.patch.object(self.robot, "sample", side_effect=AssertionError("global joint sampling is forbidden")):
      choices, _, used = module._candidates_at_frame(
        self.robot, [self.robot.neutral.copy()], self.identity_delta,
        np.ones(2, dtype=bool), np.ones(2, dtype=bool), np.random.default_rng(4),
        count=8, attempts=1000, position_radius=0.01,
        orientation_radius=np.deg2rad(1.5), ik_iterations=80,
        ptol=0.02, otol=np.deg2rad(3), statistics=statistics,
      )
    self.assertEqual(used, 1000)
    self.assertEqual(refine.call_count, 1000)
    self.assertEqual(statistics["drawn"], 1000)
    self.assertEqual(statistics["ik_calls"], 1000)
    self.assertEqual(statistics["parent_checks"], 1)
    self.assertEqual(statistics["valid"], 1000)
    self.assertEqual(statistics["eef_accepted"], 1000)
    self.assertGreater(statistics["ik_converged"], 0)
    self.assertEqual(sum(statistics["ik_nonconvergence"].values()),
                     1000 - statistics["ik_converged"])
    self.assertEqual(statistics["ik_nonconverged_edge_accepted"],
                     1000 - statistics["ik_converged"])
    self.assertGreater(statistics["unique_accepted"], 8)
    self.assertEqual(statistics["retained"], 8)
    self.assertEqual(len(choices), 8)

  def test_target_perturbations_stay_in_translation_and_so3_balls(self):
    from scipy.spatial.transform import Rotation

    module = importlib.import_module("omnik.omni_ik.data.build2")
    goal = self.robot.fk(self.robot.neutral)
    goal[1, 3:] = Rotation.from_euler("xyz", [25, -15, 40], degrees=True).as_quat()[[3, 0, 1, 2]]
    original = goal.copy()
    rng = np.random.default_rng(5)
    position_mask, orientation_mask = np.array([True, False]), np.array([False, True])
    for _ in range(24):
      proposal = module._perturb_target(goal, position_mask, orientation_mask,
                                        rng, 0.01, np.deg2rad(1.5))
      self.assertLessEqual(np.linalg.norm(proposal[0, :3] - goal[0, :3]), 0.01 + 1e-12)
      old = Rotation.from_quat(goal[1, [4, 5, 6, 3]])
      new = Rotation.from_quat(proposal[1, [4, 5, 6, 3]])
      self.assertLessEqual((old.inv() * new).magnitude(), np.deg2rad(1.5) + 1e-12)
      np.testing.assert_array_equal(proposal[1, :3], goal[1, :3])
      np.testing.assert_array_equal(proposal[0, 3:], goal[0, 3:])
    np.testing.assert_array_equal(goal, original)

  def test_each_proposal_uses_its_parent_seed_and_keeps_joint_limits(self):
    module = importlib.import_module("omnik.omni_ik.data.build2")
    first, second = self.robot.neutral.copy(), self.robot.neutral.copy()
    first[self.robot.scalar["left_a"][1]] = 1.0
    first[self.robot.scalar["left_b"][1]] = -1.0
    second[self.robot.scalar["right_a"][1]] = -0.3
    second[self.robot.scalar["right_b"][1]] = 0.3
    parents = [first, second]
    originals = [q.copy() for q in parents]
    delta = self.deltas[1]
    goals = [module._delta_goal(self.robot.fk(q), delta,
                               np.ones(2, dtype=bool), np.ones(2, dtype=bool)) for q in parents]
    observed = []
    refine = self.robot.refine

    def capture(seed, target, pmask, omask, **options):
      observed.append((seed.copy(), target.copy()))
      return refine(seed, target, pmask, omask, **options)

    with mock.patch.object(self.robot, "refine", side_effect=capture), \
         mock.patch.object(self.robot, "sample", side_effect=AssertionError("random joint seeds are forbidden")):
      choices, _, used = module._candidates_at_frame(
        self.robot, parents, delta, np.ones(2, dtype=bool), np.ones(2, dtype=bool),
        np.random.default_rng(6), count=8, attempts=16,
        position_radius=0.005, orientation_radius=0.0, ik_iterations=80,
        ptol=0.02, otol=np.deg2rad(3),
      )
    self.assertEqual(used, 16)
    self.assertEqual(len(observed), 16)
    for index, (seed, proposal) in enumerate(observed):
      np.testing.assert_array_equal(seed, parents[index % len(parents)])
      goal = goals[index % len(parents)]
      self.assertTrue(np.all(np.linalg.norm(proposal[:, :3] - goal[:, :3], axis=1) <= 0.005 + 1e-12))
      if index < len(parents):
        np.testing.assert_array_equal(proposal, goal)
    for original, parent in zip(originals, parents, strict=True):
      np.testing.assert_array_equal(original, parent)
    self.assertTrue(choices)
    for q in choices:
      self.assertTrue(self.robot.valid(q)[0])
      self.assertTrue(np.all(q[self.robot.active_qpos] >= self.robot.ranges[:, 0]))
      self.assertTrue(np.all(q[self.robot.active_qpos] <= self.robot.ranges[:, 1]))
      self.assertEqual(q[self.robot.scalar["aux"][1]], 0.17)

  def test_proposal_radius_does_not_expand_original_delta_acceptance(self):
    module = importlib.import_module("omnik.omni_ik.data.build2")
    outside = self.robot.neutral.copy()
    outside[self.robot.scalar["left_a"][1]] = 0.03
    statistics = {}
    with mock.patch.object(self.robot, "refine", return_value=(outside, {
        "success": True, "reason": "ok", "iterations": 1})):
      choices, _, _ = module._candidates_at_frame(
        self.robot, [self.robot.neutral.copy()], self.identity_delta,
        np.ones(2, dtype=bool), np.ones(2, dtype=bool), np.random.default_rng(7),
        count=8, attempts=8, position_radius=0.02, orientation_radius=0.0,
        ik_iterations=80, ptol=0.02, otol=np.deg2rad(3), statistics=statistics,
      )
    # This pose is within tolerance+radius, but exceeds the original 2cm tube.
    self.assertEqual(statistics["ik_calls"], 8)
    self.assertEqual(statistics["valid"], 8)
    self.assertEqual(statistics["eef_accepted"], 0)
    self.assertEqual(len(choices), 1)
    np.testing.assert_array_equal(choices[0], self.robot.neutral)

  def test_static_parent_is_preserved_without_fake_duplicate_candidates(self):
    module = importlib.import_module("omnik.omni_ik.data.build2")
    choices, _, used = module._candidates_at_frame(
      self.robot, [self.robot.neutral.copy()], self.identity_delta,
      np.ones(2, dtype=bool), np.ones(2, dtype=bool), np.random.default_rng(8),
      count=8, attempts=8, position_radius=0.0, orientation_radius=0.0,
      ik_iterations=80, ptol=0.02, otol=np.deg2rad(3),
    )
    self.assertEqual(used, 8)
    self.assertEqual(len(choices), 1)
    np.testing.assert_array_equal(choices[0], self.robot.neutral)

  def test_input_first_qpos_is_fixed_without_ik_or_first_frame_sampling(self):
    initial = self.robot.neutral.copy()
    initial[self.robot.scalar["left_a"][1]] = 0.3
    initial[self.robot.scalar["left_b"][1]] = -0.3
    reference = initial[None]
    options = dict(self.options, position_radius=0.0, orientation_radius=0.0, attempts_per_frame=8)
    with mock.patch.object(self.robot, "refine", side_effect=AssertionError("IK is forbidden")):
      result, atlas = build2(self.robot, dict(self.trajectory, time_s=np.asarray([0.0]), eef_poses=self.target[:1], qpos=reference), **options)
    np.testing.assert_allclose(result["qpos"][:, 0], np.repeat(initial[None], len(result["qpos"]), axis=0))
    np.testing.assert_array_equal(atlas["candidate_counts"], [1])
    diagnostics = json.loads(str(result["metadata_json"].item()))["diagnostics"]
    self.assertEqual(diagnostics["sampling_attempts"], [0])
    self.assertEqual(diagnostics["sampling_counts"][0]["ik_calls"], 0)

  def test_absolute_start_translation_and_rotation_do_not_change_delta_only_output(self):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_euler("xyz", [25, -35, 110], degrees=True)
    poses = self.target.copy()
    poses[..., :3] = rotation.apply(poses[..., :3].reshape(-1, 3)).reshape(4, 2, 3) + [10, -5, 3]
    for frame in range(len(poses)):
      for hand in range(2):
        original = Rotation.from_quat(poses[frame, hand, [4, 5, 6, 3]])
        poses[frame, hand, 3:] = (rotation * original).as_quat()[[3, 0, 1, 2]]
    options = dict(self.options, position_radius=0.0, orientation_radius=0.0, attempts_per_frame=8)
    with mock.patch.object(self.robot, "sample", side_effect=AssertionError("global restarts are forbidden")):
      baseline, baseline_atlas = build2(self.robot, self.trajectory, **options)
      result, atlas = build2(self.robot, dict(self.trajectory, eef_poses=poses), **options)
    # Source-frame changes introduce roundoff into equal-cost secondary path
    # rankings. Compare the best path and each layer's candidate set rather
    # than requiring the returned secondary paths to have identical ordering.
    np.testing.assert_allclose(result["qpos"][0], baseline["qpos"][0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(atlas["candidate_counts"], baseline_atlas["candidate_counts"])
    for frame in range(len(self.target)):
      actual = atlas["qpos"][atlas["frame_index"] == frame]
      expected = baseline_atlas["qpos"][baseline_atlas["frame_index"] == frame]
      distances = np.max(np.abs(actual[:, None] - expected[None, :]), axis=-1)
      rows, columns = linear_sum_assignment(distances)
      np.testing.assert_allclose(actual[rows], expected[columns], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["target_eef_deltas"], self.deltas, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(result["delta_position_constraint_mask"], baseline["delta_position_constraint_mask"])
    np.testing.assert_array_equal(result["delta_orientation_constraint_mask"], baseline["delta_orientation_constraint_mask"])
    np.testing.assert_allclose(result["qpos"][:, 0], np.repeat(self.robot.neutral[None], len(result["qpos"]), axis=0))

  def test_single_eef_input_survives_expanded_final_path_validation(self):
    trajectory = dict(self.trajectory,
                      eef_names=np.asarray(self.robot.eef_names[:1]),
                      eef_poses=self.target[:, :1].copy())
    options = dict(self.options, position_radius=0.0, orientation_radius=0.0, attempts_per_frame=8)
    result, atlas = build2(self.robot, trajectory, **options)
    self.assertEqual(result["qpos"].shape[1:], (4, self.robot.model.nq))
    np.testing.assert_array_equal(result["eef_names"], self.robot.eef_names)
    np.testing.assert_array_equal(atlas["eef_names"], self.robot.eef_names)
    self.assertEqual(result["target_eef_deltas"].shape, (4, 2, 7))
    self.assertEqual(result["step_target_eef_poses"].shape, (len(result["qpos"]), 4, 2, 7))
    self.assertTrue(result["delta_position_constraint_mask"][1:, 0].all())
    self.assertTrue(result["delta_orientation_constraint_mask"][1:, 0].all())
    self.assertFalse(result["delta_position_constraint_mask"][:, 1].any())
    self.assertFalse(result["delta_orientation_constraint_mask"][:, 1].any())
    self.assertLessEqual(np.nanmax(result["delta_position_error_m"][..., 0]), 0.02 + 1e-10)

  def test_complete_build_records_ik_counts_without_global_restarts(self):
    with mock.patch.object(self.robot, "refine", wraps=self.robot.refine) as refine, \
         mock.patch.object(self.robot, "sample", side_effect=AssertionError("global sampling is forbidden")):
      result, _ = build2(self.robot, self.trajectory, **self.options)
    self.assertEqual(refine.call_count, 32 * (len(self.target) - 1))
    info = json.loads(str(result["metadata_json"].item()))
    diagnostics = info["diagnostics"]
    self.assertEqual(diagnostics["sampling_attempts"], [0] + [32] * (len(self.target) - 1))
    self.assertEqual(diagnostics["sampling_counts"][0]["ik_calls"], 0)
    self.assertTrue(all(row["drawn"] == row["ik_calls"] == 32
                        for row in diagnostics["sampling_counts"][1:]))
    self.assertFalse(diagnostics.get("recovery_events", []))


if __name__ == "__main__":
  unittest.main()
