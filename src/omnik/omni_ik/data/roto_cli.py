"""CLI and episode workers for independently validated ROTO-style IK."""

from __future__ import annotations

import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

from omnik.ik_gen import ConfigurationLibrary, RobotModel
from omnik.ik_gen.trajectory import load_trajectory
from omnik.omni_ik.data.io import save_npz
from omnik.omni_ik.data.search import resample_trajectory

_WORKER = {}


def add_parser(commands):
  parser = commands.add_parser(
    "build_roto",
    aliases=["build-roto"],
    help="Solve complete EEF trajectories with hard pose constraints and whole-path optimization",
  )
  parser.add_argument("--robot", required=True)
  parser.add_argument("--input", required=True)
  parser.add_argument(
    "--input-basis",
    choices=("robot", "pico"),
    default="robot",
    help="Basis of relative EEF increments; map Pico inputs before default-pose composition",
  )
  parser.add_argument(
    "--output",
    help="One NPZ or a directory; defaults to a separate *_roto_joint.npz or joints_roto/ directory",
  )
  parser.add_argument(
    "--library", help="Optional existing IK library for diverse initializations"
  )
  parser.add_argument("--clip", type=int)
  parser.add_argument("--fps", type=float, default=30.0)
  parser.add_argument("--top-k", type=int, default=4)
  parser.add_argument("--starts", type=int, default=8)
  parser.add_argument("--retrieval-count", type=int, default=32)
  parser.add_argument("--max-iterations", type=int, default=60)
  parser.add_argument(
    "--max-seconds",
    type=float,
    default=0.0,
    help="Cooperative episode optimization budget, including initialization; final validation completes; 0 disables the budget",
  )
  parser.add_argument(
    "--position-tolerance",
    type=float,
    default=0.01,
    help="Hard Euclidean xyz tolerance, meters",
  )
  parser.add_argument(
    "--orientation-tolerance-deg",
    type=float,
    default=2.0,
    help="Hard SO(3) angle tolerance, degrees",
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
  parser.add_argument("--trust-radius", type=float, default=0.15)
  parser.add_argument("--velocity-weight", type=float, default=1.0)
  parser.add_argument("--acceleration-weight", type=float, default=0.05)
  parser.add_argument("--posture-weight", type=float, default=1e-4)
  parser.add_argument(
    "--diversity-tolerance",
    type=float,
    default=1e-3,
    help="Minimum RMS full-path tangent distance between returned solutions",
  )
  parser.add_argument("--initial-qpos", help="NPY model.nq hard first-frame anchor")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument(
    "--nodes",
    type=int,
    default=1,
    help="Episode worker processes; single-episode optimization uses one worker",
  )
  parser.add_argument(
    "--report",
    help="Optional JSON report, including failures; existing report requires --force",
  )
  parser.add_argument("--force", action="store_true")
  return parser


def _initialize(robot_path, library_path):
  robot = RobotModel(robot_path)
  _WORKER["robot"] = robot
  _WORKER["library"] = (
    None if library_path is None else ConfigurationLibrary.load(library_path, robot)
  )


def _solve_job(robot, library, job, progress=None):
  from omnik.omni_ik.data.basis import map_relative_basis
  from omnik.omni_ik.data.roto import build_roto

  try:
    destination = Path(job["destination"])
    if destination.exists() and not job["force"]:
      raise FileExistsError(f"Output exists; use --force to replace: {destination}")
    mapped = map_relative_basis(
      load_trajectory(job["episode"], clip=job["clip"]), job["input_basis"]
    )
    trajectory = resample_trajectory(robot, mapped, fps=job["fps"])
    result = build_roto(robot, trajectory, library, progress=progress, **job["options"])
    info = json.loads(str(result["metadata_json"].item()))
    info["input_basis"] = job["input_basis"]
    if "input_basis_transform_json" in mapped:
      marker = mapped["input_basis_transform_json"]
      result["input_basis_transform_json"] = marker
      info["input_basis_transform"] = json.loads(str(np.asarray(marker).item()))
    result["metadata_json"] = np.asarray(json.dumps(info, allow_nan=False))
    save_npz(destination, result, force=job["force"])
    position_errors = result["position_error_m"]
    rotation_errors = result["orientation_error_rad"]
    finite_position = position_errors[np.isfinite(position_errors)]
    finite_rotation = rotation_errors[np.isfinite(rotation_errors)]
    return dict(
      ok=True,
      input=job["episode"],
      output=str(destination),
      returned_paths=info["returned_paths"],
      frames=info["frames"],
      input_basis=job["input_basis"],
      max_position_error_m=float(finite_position.max())
      if finite_position.size
      else None,
      max_orientation_error_deg=(
        float(np.rad2deg(finite_rotation.max())) if finite_rotation.size else None
      ),
      elapsed_s=info["diagnostics"]["elapsed_s"],
      budget_exhausted=info["diagnostics"]["budget_exhausted"],
    )
  except (ValueError, RuntimeError, OSError) as error:
    outcome = dict(
      ok=False, input=job["episode"], error=f"{type(error).__name__}: {error}"
    )
    if hasattr(error, "diagnostics"):
      outcome["diagnostics"] = error.diagnostics
    return outcome


def _worker_job(job):
  return _solve_job(_WORKER["robot"], _WORKER["library"], job)


def run(args, robot, input_sources, destination_path):
  """Reuse search's source/destination conventions without changing search."""
  from omnik.omni_ik.data.roto import _clarabel
  from omnik.omni_ik.data.search import _positive_integer

  _clarabel()
  _positive_integer(args.nodes, "nodes")
  source = Path(args.input).expanduser().resolve()
  episodes = input_sources(source)
  motion_directory = (
    source.is_dir()
    and (source / "joint_pos.npy").is_file()
    and (source / "joint_names.json").is_file()
  )
  many = len(episodes) > 1 or (source.is_dir() and not motion_directory)
  if many and args.clip is not None:
    raise ValueError("--clip applies only to one named-joint motion directory")
  report_path = (
    None if args.report is None else Path(args.report).expanduser().resolve()
  )
  protected = {episode.resolve() for episode in episodes}
  protected.add(Path(args.robot).expanduser().resolve())
  for value in (args.library, args.initial_qpos):
    if value is not None:
      protected.add(Path(value).expanduser().resolve())
  if report_path in protected:
    raise ValueError("--report must differ from inputs, robot config and library")
  if report_path is not None and report_path.exists() and not args.force:
    raise FileExistsError(f"Report exists; use --force to replace: {report_path}")
  output = args.output
  if output is None:
    name = source.stem if source.is_file() else source.name
    output = (
      source / "joints_roto" if many else source.with_name(f"{name}_roto_joint.npz")
    )
  initial = (
    None
    if args.initial_qpos is None
    else np.load(args.initial_qpos, allow_pickle=False)
  )
  options = dict(
    top_k=args.top_k,
    starts=args.starts,
    retrieval_count=args.retrieval_count,
    position_tolerance=args.position_tolerance,
    orientation_tolerance=np.deg2rad(args.orientation_tolerance_deg),
    max_velocity=args.max_velocity,
    max_acceleration=args.max_acceleration,
    edge_substeps=args.edge_substeps,
    max_iterations=args.max_iterations,
    max_seconds=args.max_seconds,
    trust_radius=args.trust_radius,
    velocity_weight=args.velocity_weight,
    acceleration_weight=args.acceleration_weight,
    posture_weight=args.posture_weight,
    diversity_tolerance=args.diversity_tolerance,
    initial_qpos=initial,
    seed=args.seed,
  )
  jobs = []
  for episode in episodes:
    destination = destination_path(source, episode, output, many=many).resolve()
    if destination in protected:
      raise ValueError(f"--output must differ from input dependencies: {destination}")
    if destination.suffix.lower() != ".npz":
      raise ValueError("Single trajectory outputs must end in .npz")
    if report_path in {destination, episode.resolve()}:
      raise ValueError("--report must differ from trajectory inputs and outputs")
    jobs.append(
      dict(
        episode=str(episode),
        destination=str(destination),
        fps=args.fps,
        input_basis=args.input_basis,
        clip=None if many else args.clip,
        force=args.force,
        options=options,
      )
    )
  library_path = (
    None if args.library is None else str(Path(args.library).expanduser().resolve())
  )
  outcomes = []
  if many and args.nodes > 1:
    with ProcessPoolExecutor(
      max_workers=min(args.nodes, len(jobs)),
      mp_context=multiprocessing.get_context("spawn"),
      initializer=_initialize,
      initargs=(str(args.robot), library_path),
    ) as pool:
      futures = {pool.submit(_worker_job, job): job for job in jobs}
      for future in tqdm(
        as_completed(futures),
        total=len(futures),
        desc="build_roto",
        unit="episode",
        dynamic_ncols=True,
      ):
        try:
          outcome = future.result()
        except (ValueError, RuntimeError, OSError) as error:
          outcome = dict(
            ok=False,
            input=futures[future]["episode"],
            error=f"{type(error).__name__}: {error}",
          )
        outcomes.append(outcome)
        if not outcome["ok"]:
          tqdm.write(
            f"failed {Path(outcome['input']).name}: {outcome['error']}", file=sys.stderr
          )
  else:
    library = (
      None if library_path is None else ConfigurationLibrary.load(library_path, robot)
    )
    for job in tqdm(
      jobs,
      desc="build_roto",
      unit="episode",
      disable=len(jobs) == 1,
      dynamic_ncols=True,
    ):
      with tqdm(
        desc=Path(job["episode"]).name,
        unit="iteration",
        leave=False,
        dynamic_ncols=True,
      ) as bar:
        outcome = _solve_job(robot, library, job, progress=bar.update)
      outcomes.append(outcome)
      if not outcome["ok"]:
        tqdm.write(
          f"failed {Path(outcome['input']).name}: {outcome['error']}", file=sys.stderr
        )
  outcomes.sort(key=lambda value: value["input"])
  report = dict(
    command="build_roto",
    nodes=args.nodes,
    outputs=[outcome for outcome in outcomes if outcome["ok"]],
    failures=[outcome for outcome in outcomes if not outcome["ok"]],
  )
  if report_path is not None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w" if args.force else "x") as stream:
      stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(json.dumps(report, indent=2, allow_nan=False), flush=True)
  return 2 if report["failures"] else 0
