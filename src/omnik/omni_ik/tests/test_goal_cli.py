"""Episode CLI contracts: absolute goals, output protection and honest failures."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from omnik.ik_gen import RobotModel
from omnik.omni_ik.__main__ import _parser, main
from omnik.omni_ik.data import goal_cli
from omnik.omni_ik.data.goal_cli import build_goal_directory
from omnik.omni_ik.data.io import metadata, read_npz


class GoalCliTests(unittest.TestCase):
  def setUp(self):
    self.directory = tempfile.TemporaryDirectory()
    self.root = Path(self.directory.name)
    model = self.root / "slider.xml"
    model.write_text("""<mujoco><worldbody><body name="hand">
      <joint name="x" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size="0.01" mass="1"/>
      <site name="tcp"/>
    </body></worldbody></mujoco>""")
    self.config_path = self.root / "robot.json"
    self.config_path.write_text(
      json.dumps(
        {
          "model_path": str(model),
          "active_joints": ["x"],
          "end_effectors": {"hand": {"site": "tcp"}},
          "collision_check": False,
        }
      )
    )
    self.robot = RobotModel(self.config_path)
    self.source = self.root / "episode.npz"
    # First delta is deliberately nonidentity: it must not be discarded or
    # treated as an absolute zero/neutral first-frame target by the CLI.
    delta = np.zeros((4, 1, 7))
    delta[..., 0] = 0.02
    delta[..., 3] = 1.0
    self.trajectory = dict(
      eef_names=np.asarray(["hand"]),
      eef_poses=delta,
      time_s=np.arange(4) / 30,
      pose_mode=np.asarray("relative"),
      coordinate_frame=np.asarray("default_eef"),
      quaternion_order=np.asarray("wxyz"),
    )
    np.savez_compressed(self.source, **self.trajectory)
    self.options = dict(
      fps=30,
      input_basis="robot",
      candidates=2,
      top_k=1,
      attempts_per_frame=4,
      retry_rounds=0,
      passes=2,
      ik_iterations=30,
      position_radius=0,
      orientation_radius=0,
      position_tolerance=0.001,
      orientation_tolerance=np.deg2rad(1),
      seed=12,
    )

  def tearDown(self):
    self.directory.cleanup()

  def test_file_input_writes_fixed_goal_paths_atlas_and_summary(self):
    output = self.root / "goal"
    report = build_goal_directory(self.config_path, self.source, output, **self.options)
    self.assertEqual(report["status"], "completed")
    self.assertEqual(report["failures"], [])
    self.assertEqual(len(report["outputs"]), 1)
    paths = read_npz(output / "joints" / self.source.name)
    atlas = read_npz(output / "libraries" / self.source.name)
    np.testing.assert_allclose(
      paths["target_eef_poses"][:, 0, 0], [0.02, 0.04, 0.06, 0.08]
    )
    np.testing.assert_allclose(atlas["target_eef_poses"], paths["target_eef_poses"])
    self.assertTrue(report["outputs"][0]["finite_graph_global_optimum_certified"])
    self.assertLessEqual(report["outputs"][0]["max_position_error_m"], 0.001)
    self.assertEqual(json.loads((output / "summary.json").read_text()), report)
    self.assertEqual(metadata(paths)["source_trajectory"], str(self.source))
    self.assertEqual(
      report["outputs"][0]["recovery"],
      metadata(paths).get("diagnostics", {}).get("recovery", {}),
    )
    original = (output / "joints" / self.source.name).read_bytes()
    with self.assertRaises(FileExistsError):
      build_goal_directory(self.config_path, self.source, output, **self.options)
    self.assertEqual((output / "joints" / self.source.name).read_bytes(), original)

  def test_prefix_selection_is_explicit_and_keeps_first_nonzero_delta(self):
    output = self.root / "prefix"
    report = build_goal_directory(
      self.config_path,
      self.source,
      output,
      max_frames=2,
      **self.options,
    )
    self.assertEqual(report["outputs"][0]["frames"], 2)
    self.assertFalse(report["outputs"][0]["whole_episode"])
    paths = read_npz(output / "joints" / self.source.name)
    np.testing.assert_allclose(paths["target_eef_poses"][:, 0, 0], [0.02, 0.04])
    info = metadata(paths)
    self.assertEqual(info["source_resampled_frames"], 4)
    self.assertEqual(info["explicit_max_frames"], 2)
    self.assertFalse(info["whole_episode"])

  def test_directory_seeds_are_independent_of_worker_count(self):
    inputs = self.root / "inputs"
    inputs.mkdir()
    for name in ("a.npz", "b.npz"):
      np.savez_compressed(inputs / name, **self.trajectory)
    serial = build_goal_directory(
      self.config_path,
      inputs,
      self.root / "serial",
      nodes=1,
      **self.options,
    )
    parallel = build_goal_directory(
      self.config_path,
      inputs,
      self.root / "parallel",
      nodes=2,
      **self.options,
    )
    self.assertFalse(serial["failures"])
    self.assertFalse(parallel["failures"])
    self.assertEqual([row["seed"] for row in parallel["outputs"]], [12, 13])
    for name in ("a.npz", "b.npz"):
      first = read_npz(self.root / "serial" / "joints" / name)
      second = read_npz(self.root / "parallel" / "joints" / name)
      np.testing.assert_array_equal(first["qpos"], second["qpos"])
      np.testing.assert_array_equal(first["path_cost"], second["path_cost"])

  def test_output_cannot_replace_source_even_with_overwrite(self):
    output = self.root / "nested"
    source = output / "joints" / "input.npz"
    source.parent.mkdir(parents=True)
    np.savez_compressed(source, **self.trajectory)
    original = source.read_bytes()
    with self.assertRaisesRegex(ValueError, "differ from input"):
      build_goal_directory(
        self.config_path, source, output, overwrite=True, **self.options
      )
    self.assertEqual(source.read_bytes(), original)

  def test_anchor_file_is_protected(self):
    output = self.root / "protected"
    anchor = output / "summary.json"
    anchor.parent.mkdir()
    anchor.write_text("anchor contents")
    with self.assertRaisesRegex(ValueError, "differ from input"):
      build_goal_directory(
        self.config_path,
        self.source,
        output,
        overwrite=True,
        protected_inputs=(anchor,),
        **self.options,
      )
    self.assertEqual(anchor.read_text(), "anchor contents")

  def test_infeasible_episode_reports_failure_without_fake_npz(self):
    trajectory = dict(self.trajectory)
    trajectory["eef_poses"] = self.trajectory["eef_poses"].copy()
    trajectory["eef_poses"][..., 0] = 3.0
    np.savez_compressed(self.source, **trajectory)
    output = self.root / "failed"
    report = build_goal_directory(self.config_path, self.source, output, **self.options)
    self.assertEqual(report["status"], "completed_with_failures")
    self.assertEqual(report["outputs"], [])
    self.assertEqual(len(report["failures"]), 1)
    self.assertIn("diagnostics", report["failures"][0])
    self.assertFalse((output / "joints" / self.source.name).exists())
    self.assertFalse((output / "libraries" / self.source.name).exists())

  def test_command_alias_dispatch_and_nonoverwrite_exit_code(self):
    args = [
      "build-goal",
      "--robot",
      str(self.config_path),
      "--input",
      str(self.source),
      "--output",
      str(self.root / "command"),
      "--input-basis",
      "robot",
      "--candidates",
      "2",
      "--attempts-per-frame",
      "4",
      "--passes",
      "1",
      "--retry-rounds",
      "0",
      "--position-radius",
      "0",
      "--orientation-radius-deg",
      "0",
    ]
    with (
      contextlib.redirect_stdout(io.StringIO()),
      contextlib.redirect_stderr(io.StringIO()),
    ):
      self.assertEqual(main(args), 0)
      self.assertEqual(main(args), 2)

  def test_recovery_options_have_bounded_defaults_and_explicit_overrides(self):
    required = [
      "build_goal",
      "--robot",
      str(self.config_path),
      "--input",
      str(self.source),
      "--output",
      str(self.root / "options"),
    ]
    defaults = _parser().parse_args(required)
    self.assertEqual(defaults.retry_rounds, 3)
    self.assertIsNone(defaults.retry_min_candidates)
    self.assertEqual(defaults.retry_window, 2)
    explicit = _parser().parse_args(
      required
      + [
        "--retry-rounds",
        "5",
        "--retry-min-candidates",
        "4",
        "--retry-window",
        "3",
      ]
    )
    self.assertEqual(explicit.retry_rounds, 5)
    self.assertEqual(explicit.retry_min_candidates, 4)
    self.assertEqual(explicit.retry_window, 3)

  def test_run_forwards_recovery_options_without_changing_source_or_limits(self):
    args = _parser().parse_args(
      [
        "build_goal",
        "--robot",
        str(self.config_path),
        "--input",
        str(self.source),
        "--output",
        str(self.root / "forwarded"),
        "--retry-rounds",
        "2",
        "--retry-min-candidates",
        "3",
        "--retry-window",
        "1",
        "--attempts-per-frame",
        "32",
        "--candidates",
        "8",
        "--position-tolerance",
        "0.004",
        "--orientation-tolerance-deg",
        "1.2",
      ]
    )
    with (
      mock.patch.object(
        goal_cli, "build_goal_directory", return_value={"failures": []}
      ) as solve,
      contextlib.redirect_stdout(io.StringIO()),
    ):
      self.assertEqual(goal_cli.run(args), 0)
    self.assertEqual(
      solve.call_args.args,
      (str(self.config_path), str(self.source), str(self.root / "forwarded")),
    )
    options = solve.call_args.kwargs
    self.assertEqual(options["retry_rounds"], 2)
    self.assertEqual(options["retry_min_candidates"], 3)
    self.assertEqual(options["retry_window"], 1)
    self.assertEqual(options["attempts_per_frame"], 32)
    self.assertEqual(options["candidates"], 8)
    self.assertEqual(options["position_tolerance"], 0.004)
    self.assertAlmostEqual(options["orientation_tolerance"], np.deg2rad(1.2))


if __name__ == "__main__":
  unittest.main()
