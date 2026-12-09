"""CLI and independent episode workers for absolute-goal trajectory IK."""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

from omnik.ik_gen import ConfigurationLibrary, RobotModel
from omnik.ik_gen.trajectory import load_trajectory
from omnik.omni_ik.data.basis import map_relative_basis
from omnik.omni_ik.data.io import json_array, metadata, save_npz
from omnik.omni_ik.data.search import _positive_integer, resample_trajectory

_WORKER = {}


def add_parser(commands):
  parser = commands.add_parser(
    "build_goal",
    aliases=["build-goal"],
    help="Integrate fixed absolute EEF goals, build a finite candidate graph and solve it exactly",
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
    default=0.01,
    help="Hard absolute xyz tolerance in metres",
  )
  parser.add_argument(
    "--orientation-tolerance-deg",
    type=float,
    default=2.0,
    help="Hard absolute SO(3) angle tolerance in degrees",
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
  parser.add_argument(
    "--nodes", type=int, default=1, help="Independent episode worker processes"
  )
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--overwrite", "--force", dest="overwrite", action="store_true")
  return parser


def _initialize(robot_path, library_path):
  robot = RobotModel(robot_path)
  _WORKER["robot"] = robot
  _WORKER["library"] = (
    None if library_path is None else ConfigurationLibrary.load(library_path, robot)
  )


def _prefix(trajectory, frames):
  if frames is None or len(trajectory["time_s"]) <= frames:
    return trajectory
  # Only time-indexed fields created by resample_trajectory are sliced. A
  # similarly sized eef_names/joint_names array must never become a time axis.
  fields = {
    "time_s",
    "qpos",
    "joint_pos",
    "root_pos_w",
    "root_quat_w",
    "eef_poses",
    "position_constraint_mask",
    "orientation_constraint_mask",
  }
  result = dict(trajectory)
  for key in fields & result.keys():
    result[key] = result[key][:frames].copy()
  return result


def _solve_job(robot, library, job, progress=None):
  from omnik.omni_ik.data.goal import build_goal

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
    if "input_basis_transform_json" in original:
      trajectory["input_basis_transform_json"] = original["input_basis_transform_json"]
    result, atlas = build_goal(
      robot,
      trajectory,
      library=library,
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
      whole_episode=info["whole_episode"],
      seed=job["options"]["seed"],
      recovery=info.get("diagnostics", {}).get("recovery", {}),
    )
  except (ValueError, RuntimeError, OSError) as error:
    outcome = dict(input=job["input"], error=f"{type(error).__name__}: {error}")
    if hasattr(error, "diagnostics"):
      outcome["diagnostics"] = error.diagnostics
    return outcome


def _worker_job(job):
  return _solve_job(_WORKER["robot"], _WORKER["library"], job)


def _write_report(output, report):
  """Atomically replace only this command's summary after output preflight."""
  fd, temporary = tempfile.mkstemp(dir=output, prefix=".goal-summary-", suffix=".json")
  try:
    with os.fdopen(fd, "w") as stream:
      stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    Path(temporary).replace(output / "summary.json")
  finally:
    Path(temporary).unlink(missing_ok=True)


def build_goal_directory(
  robot_config,
  input_path,
  output_path,
  *,
  fps=30.0,
  nodes=1,
  overwrite=False,
  input_basis="pico",
  library_path=None,
  max_frames=None,
  protected_inputs=(),
  **options,
):
  """Write complete paths and frame atlases with independent deterministic seeds."""
  nodes = _positive_integer(nodes, "nodes")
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
      raise ValueError("build_goal requires an NPZ input or directory of NPZ episodes")
    episodes = [source]
  elif source.is_dir():
    episodes = sorted(path.resolve() for path in source.glob("*.npz") if path.is_file())
  else:
    raise FileNotFoundError(source)
  if not episodes:
    raise ValueError(f"No NPZ trajectories found in {source}")
  if output.exists() and not output.is_dir():
    raise ValueError("build_goal --output must be a directory")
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
    command="build_goal",
    status="running",
    input=str(source),
    robot_config=str(robot_config),
    fps=fps,
    nodes=min(nodes, len(jobs)),
    total_episodes=len(jobs),
    outputs=[],
    failures=[],
    global_optimum_scope="retained finite candidate graph and checked edges only",
  )
  output.mkdir(parents=True, exist_ok=True)

  def record(outcome):
    report["failures" if "error" in outcome else "outputs"].append(outcome)
    _write_report(output, report)

  if nodes == 1:
    robot = RobotModel(robot_config)
    library = (
      None if library_path is None else ConfigurationLibrary.load(library_path, robot)
    )
    for job in tqdm(jobs, desc="build_goal", unit="episode", disable=len(jobs) == 1):
      with tqdm(desc=Path(job["input"]).name, unit="frame", leave=False) as bar:
        outcome = _solve_job(robot, library, job, progress=bar.update)
      record(outcome)
      if "error" in outcome:
        tqdm.write(
          f"failed {Path(job['input']).name}: {outcome['error']}", file=sys.stderr
        )
  else:
    with ProcessPoolExecutor(
      max_workers=min(nodes, len(jobs)),
      mp_context=multiprocessing.get_context("spawn"),
      initializer=_initialize,
      initargs=(str(robot_config), None if library_path is None else str(library_path)),
    ) as pool:
      futures = {pool.submit(_worker_job, job): job for job in jobs}
      for future in tqdm(
        as_completed(futures), total=len(futures), desc="build_goal", unit="episode"
      ):
        try:
          outcome = future.result()
        except (ValueError, RuntimeError, OSError) as error:
          outcome = dict(
            input=futures[future]["input"], error=f"{type(error).__name__}: {error}"
          )
        record(outcome)
        if "error" in outcome:
          tqdm.write(
            f"failed {Path(outcome['input']).name}: {outcome['error']}", file=sys.stderr
          )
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
  report = build_goal_directory(
    args.robot,
    args.input,
    args.output,
    fps=args.fps,
    nodes=args.nodes,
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
