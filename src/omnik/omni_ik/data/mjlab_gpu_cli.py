"""Standalone build_mjlab_gpu CLI; one persistent GPU backend per invocation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from tqdm import tqdm

from omnik.ik_gen import ConfigurationLibrary, RobotModel
from omnik.ik_gen.trajectory import load_trajectory
from omnik.omni_ik.data.basis import map_relative_basis
from omnik.omni_ik.data.goal_cli import _prefix, _write_report
from omnik.omni_ik.data.io import json_array, metadata, save_npz
from omnik.omni_ik.data.search import _positive_integer, resample_trajectory


def _make_robot(config_path, active_joints=None):
  path = Path(config_path).expanduser().resolve()
  if active_joints is None:
    return RobotModel(path)
  config = json.loads(path.read_text())
  config["active_joints"] = list(active_joints)
  config["locked_joints"] = {k: v for k, v in config.get("locked_joints", {}).items() if k not in active_joints}
  # Preserve the neutral values of explicitly unlocked joints.
  config["neutral_joints"] = dict(config.get("neutral_joints", {}), **json.loads(path.read_text()).get("locked_joints", {}))
  return RobotModel(config, base_dir=path.parent)


def add_parser(commands):
  parser = commands.add_parser(
    "build_mjlab_gpu",
    aliases=["build-mjlab-gpu"],
    help="GPU batched multi-EEF IK with fixed absolute goals and exact finite-graph trajectory search",
  )
  parser.add_argument("--robot", required=True)
  parser.add_argument(
    "--input", required=True, help="EEF trajectory NPZ or directory of NPZ episodes"
  )
  parser.add_argument(
    "--output", required=True, help="Directory for joints/, libraries/ and summary.json"
  )
  parser.add_argument("--input-basis", choices=("pico", "robot"), default="pico")
  parser.add_argument(
    "--library", help="Optional existing IK library for additional candidate seeds"
  )
  parser.add_argument(
    "--initial-qpos",
    help="NPY model.nq hard first-frame anchor; must satisfy the first fixed goal",
  )
  parser.add_argument("--fps", type=float, default=30.0)
  parser.add_argument(
    "--candidates",
    type=int,
    default=16,
    help="Initial retained candidates per frame; each supplemental round may append up to this many",
  )
  parser.add_argument("--top-k", type=int, default=1)
  parser.add_argument(
    "--attempts-per-frame",
    type=int,
    default=64,
    help="Initial IK attempts per frame per pass; supplemental rounds double this budget",
  )
  parser.add_argument(
    "--retry-rounds",
    type=int,
    default=3,
    help="Maximum supplemental rounds after initial sampling; each doubles the per-frame attempt budget; 0 disables retries",
  )
  parser.add_argument(
    "--retry-min-candidates",
    type=int,
    help="Refill frames below this count (1..candidates); defaults to --candidates",
  )
  parser.add_argument(
    "--retry-window",
    type=int,
    default=2,
    help="Extra frame radius around a disconnected edge or acceleration triple during supplemental sampling",
  )
  parser.add_argument(
    "--passes",
    type=int,
    default=2,
    help="Candidate-generation sweeps, alternating forward/backward",
  )
  parser.add_argument("--ik-iterations", type=int, default=80)
  parser.add_argument("--retrieval-count", type=int, default=16)
  parser.add_argument("--position-radius", type=float, default=0.003)
  parser.add_argument("--orientation-radius-deg", type=float, default=0.5)
  parser.add_argument(
    "--position-tolerance",
    type=float,
    default=0.015,
    help="Hard per-frame absolute xyz tracking tolerance in metres; independent of adjacent EEF step limits",
  )
  parser.add_argument(
    "--orientation-tolerance-deg",
    type=float,
    default=1.0,
    help="Hard per-frame absolute SO(3) tracking tolerance in degrees",
  )
  parser.add_argument(
    "--max-frame-position-step", type=float, default=0.04,
    help="Hard adjacent EEF target and actual FK displacement limit in metres",
  )
  parser.add_argument(
    "--max-frame-orientation-step-deg", type=float, default=7.0,
    help="Hard adjacent EEF target and actual FK shortest rotation limit in degrees",
  )
  parser.add_argument(
    "--max-velocity",
    type=float,
    nargs="+",
    help="Scalar or model.nv limits; defaults to robot config",
  )
  parser.add_argument(
    "--max-acceleration",
    type=float,
    nargs="+",
    help="Scalar or model.nv limits; defaults to robot config",
  )
  parser.add_argument("--edge-substeps", type=int, default=3)
  parser.add_argument(
    "--max-edge-evaluations",
    type=int,
    default=2000000,
    help="Episode-wide edge-check budget shared by all supplemental rounds",
  )
  parser.add_argument(
    "--max-transitions",
    type=int,
    default=2000000,
    help="Episode-wide exact DP transition budget shared by all supplemental rounds; exhaustion fails without an optimality claim",
  )
  parser.add_argument("--velocity-weight", type=float, default=1.0)
  parser.add_argument("--acceleration-weight", type=float, default=0.05)
  parser.add_argument("--tracking-weight", type=float, default=1.0)
  parser.add_argument("--posture-weight", type=float, default=0.0001)
  parser.add_argument(
    "--max-frames",
    type=int,
    help="Explicit resampled prefix limit for bounded experiments; omitted means the whole episode",
  )
  parser.add_argument("--device", default="cuda:0", help="CUDA device inside the current allocation")
  parser.add_argument("--gpu-batch-size", type=int, default=256, help="Maximum simultaneous IK seeds; oversized frame budgets are chunked")
  parser.add_argument("--damping", type=float, default=float(np.sqrt(.05)), help="DLS damping on tolerance-normalized residuals; default adds 0.05 to the normal diagonal, matching CPU refine")
  parser.add_argument("--temporal-weight", type=float, default=0., help="Optional previous-frame penalty on normalized residuals; default 0 matches CPU refine")
  parser.add_argument("--temporal-joint-weights", type=float, nargs="+", help="Nonnegative scalar or vector in active-joint order; increase waist entries to penalize waist motion")
  parser.add_argument("--ik-max-dq", type=float, default=0.12, help="Maximum coordinate step through proportional whole-vector scaling; full-frame velocity bounds are separate")
  parser.add_argument("--ik-position-weight", type=float, default=1.0, help="Position diagonal entry of W after tolerance normalization")
  parser.add_argument("--ik-orientation-weight", type=float, default=1.0, help="Orientation diagonal entry of W after tolerance normalization")
  parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True, help="Capture fixed IK iterations and replay; disable for debugging")
  parser.add_argument("--active-joints", nargs="+", help="Explicit replacement scalar active-joint list for this command only; requested locked joints are unlocked in memory, config file is unchanged")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--overwrite", "--force", dest="overwrite", action="store_true")
  return parser


def _solve_job(robot, library, backend, job, progress=None):
  from omnik.omni_ik.data.mjlab_gpu import build_mjlab_gpu

  started = perf_counter()
  try:
    destination, atlas_path = Path(job["output"]), Path(job["library_output"])
    if not job["overwrite"]:
      for path in (destination, atlas_path):
        if path.exists():
          raise FileExistsError(f"Use --overwrite to replace {path}")
    original = map_relative_basis(load_trajectory(job["input"]), job["input_basis"])
    # Resolving relative goals on the complete source precedes interpolation,
    # optional prefix selection and all candidate generation.
    trajectory = resample_trajectory(robot, original, fps=job["fps"])
    resampled_frames = len(trajectory["time_s"])
    trajectory = _prefix(trajectory, job["max_frames"])
    for key in ("input_basis_transform_json", "preprocessing_metadata_json"):
      if key in original:
        trajectory[key] = original[key]
    result, atlas = build_mjlab_gpu(
      robot,
      trajectory,
      library=library,
      backend=backend,
      input_basis="robot",
      progress=progress,
      **job["options"],
    )
    for data in (result, atlas):
      info = metadata(data)
      info.update(
        source_trajectory=job["input"],
        input_basis=job["input_basis"],
        whole_episode=job["max_frames"] is None
        or resampled_frames <= job["max_frames"],
        source_resampled_frames=resampled_frames,
        selected_frames=len(trajectory["time_s"]),
        explicit_max_frames=job["max_frames"],
      )
      data["metadata_json"] = json_array(info)
    save_npz(atlas_path, atlas, force=job["overwrite"])
    save_npz(destination, result, force=job["overwrite"])
    pe = np.asarray(result["position_error_m"])
    oe = np.asarray(result["orientation_error_rad"])
    pe, oe = pe[np.isfinite(pe)], oe[np.isfinite(oe)]
    info = metadata(result)
    return dict(
      input=job["input"],
      output=str(destination),
      library=str(atlas_path),
      frames=len(trajectory["time_s"]),
      paths=len(result["qpos"]),
      finite_graph_global_optimum_certified=info.get(
        "finite_graph_global_optimum_certified", False
      ),
      min_candidates=int(np.min(atlas["candidate_counts"])),
      max_candidates=int(np.max(atlas["candidate_counts"])),
      max_position_error_m=float(pe.max()) if pe.size else None,
      max_orientation_error_deg=float(np.rad2deg(oe.max())) if oe.size else None,
      target_frame_steps=info.get("diagnostics", {}).get("target_frame_steps", {}),
      whole_episode=info["whole_episode"],
      seed=job["options"]["seed"],
      recovery=info.get("diagnostics", {}).get("recovery", {}),
      timings=dict(info.get("timings", {}), episode_wall_s=perf_counter() - started),
    )
  except (ValueError, RuntimeError, OSError) as error:
    outcome = dict(input=job["input"], error=f"{type(error).__name__}: {error}")
    if hasattr(error, "diagnostics"):
      outcome["diagnostics"] = error.diagnostics
    return outcome


def build_mjlab_gpu_directory(
  robot_config,
  input_path,
  output_path,
  *,
  fps=30.0,
  gpu_options=None,
  active_joints=None,
  overwrite=False,
  input_basis="pico",
  library_path=None,
  max_frames=None,
  protected_inputs=(),
  **options,
):
  """Write complete paths and frame atlases with independent deterministic seeds."""
  if max_frames is not None:
    max_frames = _positive_integer(max_frames, "max_frames")
  if input_basis not in ("pico", "robot"):
    raise ValueError("input_basis must be 'pico' or 'robot'")
  source = Path(input_path).expanduser().resolve()
  output = Path(output_path).expanduser().resolve()
  robot_config = Path(robot_config).expanduser().resolve()
  library_path = (
    None if library_path is None else Path(library_path).expanduser().resolve()
  )
  if source.is_file():
    if source.suffix.lower() != ".npz":
      raise ValueError("build_mjlab_gpu requires an NPZ input or directory of NPZ episodes")
    episodes = [source]
  elif source.is_dir():
    episodes = sorted(path.resolve() for path in source.glob("*.npz") if path.is_file())
  else:
    raise FileNotFoundError(source)
  if not episodes:
    raise ValueError(f"No NPZ trajectories found in {source}")
  if output.exists() and not output.is_dir():
    raise ValueError("build_mjlab_gpu --output must be a directory")
  protected = set(episodes) | {robot_config}
  protected.update(Path(path).expanduser().resolve() for path in protected_inputs)
  if library_path is not None:
    protected.add(library_path)
  options = dict(options)
  seed = options.pop("seed", 0)
  if (
    isinstance(seed, (bool, np.bool_))
    or not isinstance(seed, (int, np.integer))
    or seed < 0
  ):
    raise ValueError("seed must be a nonnegative integer")
  jobs = [
    dict(
      input=str(episode),
      output=str(output / "joints" / episode.name),
      library_output=str(output / "libraries" / episode.name),
      fps=fps,
      input_basis=input_basis,
      overwrite=overwrite,
      max_frames=max_frames,
      options=dict(options, seed=int(seed) + i),
    )
    for i, episode in enumerate(episodes)
  ]
  summary = output / "summary.json"
  destinations = [summary]
  for job in jobs:
    destinations.extend((Path(job["output"]), Path(job["library_output"])))
  for destination in destinations:
    destination = destination.resolve()
    if destination in protected:
      raise ValueError(f"Output must differ from input dependencies: {destination}")
    if destination.exists() and not overwrite:
      raise FileExistsError(f"Use --overwrite to replace {destination}")
  report = dict(
    command="build_mjlab_gpu",
    status="running",
    input=str(source),
    robot_config=str(robot_config),
    fps=fps,
    gpu_options=gpu_options or {},
    total_episodes=len(jobs),
    outputs=[],
    failures=[],
    global_optimum_scope="retained finite candidate graph and checked edges only",
  )
  output.mkdir(parents=True, exist_ok=True)

  def record(outcome):
    report["failures" if "error" in outcome else "outputs"].append(outcome)
    _write_report(output, report)

  robot = _make_robot(robot_config, active_joints)
  library = None if library_path is None else ConfigurationLibrary.load(library_path, robot)
  from omnik.omni_ik.data.mjlab_gpu_backend import MjlabGPUBackend
  initialized = perf_counter()
  backend = MjlabGPUBackend(robot, **(gpu_options or {}))
  report["gpu_initialization_s"] = perf_counter() - initialized
  report["gpu"] = backend.describe()
  _write_report(output, report)
  for job in tqdm(jobs, desc="build_mjlab_gpu", unit="episode", disable=len(jobs) == 1):
    with tqdm(desc=Path(job["input"]).name, unit="frame", leave=False) as bar:
      outcome = _solve_job(robot, library, backend, job, progress=bar.update)
    record(outcome)
    if "error" in outcome:
      tqdm.write(f"failed {Path(job['input']).name}: {outcome['error']}", file=sys.stderr)
  report["gpu_statistics"] = dict(backend.statistics)
  report["outputs"].sort(key=lambda row: row["input"])
  report["failures"].sort(key=lambda row: row["input"])
  report["status"] = "completed_with_failures" if report["failures"] else "completed"
  _write_report(output, report)
  return report


def run(args):
  initial = None
  protected_inputs = ()
  if args.initial_qpos is not None:
    anchor = Path(args.initial_qpos).expanduser().resolve()
    initial = np.load(anchor, allow_pickle=False)
    protected_inputs = (anchor,)
  report = build_mjlab_gpu_directory(
    args.robot,
    args.input,
    args.output,
    fps=args.fps,
    active_joints=args.active_joints,
    gpu_options=dict(
      device=args.device, batch_size=args.gpu_batch_size, damping=args.damping,
      temporal_weight=args.temporal_weight, temporal_joint_weights=args.temporal_joint_weights,
      max_dq=args.ik_max_dq, position_weight=args.ik_position_weight,
      orientation_weight=args.ik_orientation_weight, cuda_graph=args.cuda_graph,
    ),
    overwrite=args.overwrite,
    input_basis=args.input_basis,
    library_path=args.library,
    max_frames=args.max_frames,
    protected_inputs=protected_inputs,
    candidates=args.candidates,
    top_k=args.top_k,
    attempts_per_frame=args.attempts_per_frame,
    retry_rounds=args.retry_rounds,
    retry_min_candidates=args.retry_min_candidates,
    retry_window=args.retry_window,
    passes=args.passes,
    ik_iterations=args.ik_iterations,
    retrieval_count=args.retrieval_count,
    position_radius=args.position_radius,
    orientation_radius=np.deg2rad(args.orientation_radius_deg),
    position_tolerance=args.position_tolerance,
    orientation_tolerance=np.deg2rad(args.orientation_tolerance_deg),
    max_frame_position_step=args.max_frame_position_step,
    max_frame_orientation_step=np.deg2rad(args.max_frame_orientation_step_deg),
    max_velocity=args.max_velocity,
    max_acceleration=args.max_acceleration,
    edge_substeps=args.edge_substeps,
    max_edge_evaluations=args.max_edge_evaluations,
    max_transitions=args.max_transitions,
    velocity_weight=args.velocity_weight,
    acceleration_weight=args.acceleration_weight,
    tracking_weight=args.tracking_weight,
    posture_weight=args.posture_weight,
    initial_qpos=initial,
    seed=args.seed,
  )
  print(json.dumps(report, indent=2, allow_nan=False), flush=True)
  return 2 if report["failures"] else 0
