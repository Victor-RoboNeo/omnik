"""Offline IK supervision → SuperMimic EEF-trajectory to joint controller."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")

import numpy as np
from tqdm import tqdm

from omnik.ik_gen import ConfigurationLibrary, RobotModel, build_library
from omnik.ik_gen.trajectory import load_trajectory
from omnik.omni_ik.data.io import metadata, read_npz, save_npz
from omnik.omni_ik.data.search import resample_trajectory, search_trajectories
from omnik.omni_ik.data.search_workers import init_search_worker, search_episode, search_one_episode


def _report(value):
  print(json.dumps(value, indent=2, allow_nan=False), flush=True)


def _parser():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  from omnik.omni_ik.data.gd.cli import add_parser as add_gd_parser
  from omnik.omni_ik.data.goal_cli import add_parser as add_goal_parser
  from omnik.omni_ik.data.mjlab_gpu_cli import add_parser as add_mjlab_gpu_parser
  from omnik.omni_ik.data.roto_cli import add_parser as add_roto_parser

  add_gd_parser(commands)
  add_roto_parser(commands)
  add_goal_parser(commands)
  add_mjlab_gpu_parser(commands)
  smooth = commands.add_parser(
    "smooth", help="Fill long EEF sampling gaps using the native modal time interval"
  )
  smooth.add_argument("--input", required=True, help="EEF trajectory NPZ file or directory")
  smooth.add_argument("--output", required=True, help="Output NPZ file or directory, matching the input type")
  smooth.add_argument("--overwrite", action="store_true")
  prepare = commands.add_parser(
    "prepare", help="Compile URDF/MJCF and create explicit robot config"
  )
  prepare.add_argument("--model", required=True)
  prepare.add_argument("--output", required=True)
  prepare.add_argument(
    "--options",
    help="JSON object: end_effectors, active_joints, joint_ranges, package_map, etc.",
  )
  build = commands.add_parser(
    "build", help="Build a finite multi-configuration workspace library"
  )
  build.add_argument("--samples", type=int, default=200000)
  build.add_argument("--seed", type=int, default=0)
  build2 = commands.add_parser(
    "build2", help="Match local EEF deltas with perturbed EEF targets and numerical IK; ignore the first-frame target"
  )
  build2.add_argument("--input", required=True, help="Trajectory NPZ or directory of trajectory NPZ files")
  build2.add_argument("--input-basis", choices=("pico", "robot"), default="pico", help="Relative EEF increment basis; map Pico inputs before resampling and local-delta extraction")
  build2.add_argument("--output", required=True, help="Directory for joints/, libraries/, and summary.json")
  build2.add_argument("--candidates", type=int, default=16, help="Maximum distinct candidates per frame; e.g. 8 or 16")
  build2.add_argument("--top-k", type=int, default=8)
  build2.add_argument("--beam-width", type=int, default=64)
  build2.add_argument("--position-radius", type=float, default=0.01, help="EEF proposal translation perturbation radius in metres")
  build2.add_argument("--orientation-radius-deg", type=float, default=1.5, help="EEF proposal rotation perturbation radius in degrees")
  build2.add_argument("--ik-iterations", type=int, default=80, help="Maximum numerical IK iterations per EEF proposal")
  build2.add_argument("--attempts-per-frame", type=int, default=1000, help="Full number of EEF target proposals per continuation frame, including each parent's exact center")
  build2.add_argument("--position-tolerance", type=float, default=0.02, help="Maximum local EEF delta translation error in metres; first-frame target ignored")
  build2.add_argument("--orientation-tolerance-deg", type=float, default=3.0, help="Maximum local EEF delta rotation error in degrees; first-frame target ignored")
  build2.add_argument("--max-edge-evaluations", type=int, default=2000000)
  build2.add_argument("--nodes", type=int, default=1, help="Number of trajectory worker processes")
  build2.add_argument("--seed", type=int, default=0)
  build2.add_argument("--overwrite", "--force", dest="overwrite", action="store_true")
  generate = commands.add_parser(
    "generate", help="Generate individually validated smooth synthetic motion clips"
  )
  generate.add_argument("--library", required=True)
  generate.add_argument("--clips", type=int, default=8)
  generate.add_argument("--frames", type=int, default=61)
  generate.add_argument("--motion-scale", type=float, default=0.08)
  generate.add_argument("--seed", type=int, default=0)
  search = commands.add_parser(
    "search", help="Resample and search a finite set of verified candidate paths"
  )
  search.add_argument("--input", required=True)
  search.add_argument("--library", required=True)
  search.add_argument("--clip", action="store_true", help="Split into independent 2-second windows before IK; omit for a whole-trajectory search")
  search.add_argument("--top-k", type=int, default=8)
  search.add_argument("--candidates", type=int, default=12)
  search.add_argument("--retrieval-count", type=int, default=48)
  search.add_argument("--beam-width", type=int, default=64)
  search.add_argument("--max-edge-evaluations", type=int, default=200000)
  search.add_argument(
    "--nodes",
    type=int,
    default=1,
    help="Process count for a folder of trajectories. 1 keeps the per-frame progress bar.",
  )
  search.add_argument("--position-tolerance", type=float, default=0.03)
  search.add_argument("--orientation-tolerance-deg", type=float, default=5.0)
  search.add_argument(
    "--output",
    help=(
      "NPZ for one trajectory, or a directory for a folder of trajectories. "
      "Defaults to <name>_joint.npz beside a single trajectory, or <folder>/joints/ for a directory."
    ),
  )
  search.add_argument(
    "--initial-qpos", help="Explicit finite qpos[nq] NPY hard anchor for first frame"
  )
  tokenizer = commands.add_parser(
    "train-tokenizer", help="Fit a new temporal VQ codebook from IK paths"
  )
  tokenizer.add_argument("--paths", nargs="+", required=True)
  tokenizer.add_argument("--chunk-size", type=int, default=8)
  tokenizer.add_argument("--latent-dim", type=int, default=32)
  tokenizer.add_argument("--codebook-size", type=int, default=128)
  encode = commands.add_parser(
    "encode", help="Encode candidate paths into per-DOF discrete tokens"
  )
  encode.add_argument("--paths", required=True)
  encode.add_argument("--tokenizer", required=True)
  dataset = commands.add_parser(
    "dataset", help="Build clip-safe fixed-rate kinematic-prior transitions"
  )
  dataset.add_argument("--paths", nargs="+", required=True)
  physics = commands.add_parser(
    "collect-dynamics",
    help="Collect actual MuJoCo PD-force responses without teleporting",
  )
  physics.add_argument("--paths", required=True)
  physics.add_argument("--actuated-joints", nargs="+", required=True)
  physics.add_argument("--kp", type=float, default=50.0)
  physics.add_argument("--kd", type=float, default=5.0)
  physics.add_argument("--force-limit", type=float, default=40.0)
  physics.add_argument("--substeps", type=int, default=10)
  merge = commands.add_parser(
    "merge", help="Merge compatible transition files by source clip"
  )
  merge.add_argument("--input", nargs="+", required=True)
  wm = commands.add_parser(
    "train-world-model", help="Train SuperMimic Dynamics on a full-trajectory directory or transition NPZ"
  )
  wm.add_argument("--dataset", required=True, help="Directory of complete IK trajectory NPZ files, or a transition NPZ")
  wm.add_argument("--robot-config", help="Robot JSON required for a trajectory directory")
  wm.add_argument("--horizon", type=int, default=8)
  wm.add_argument("--num-batches", type=int, default=10)
  wm.add_argument("--hidden-dims", type=int, nargs="+", default=[2048, 2048, 2048])
  policy = commands.add_parser(
    "train-policy", help="Train MultiEncoderAE with SuperMimic actor-critic imagined rollouts"
  )
  policy.add_argument("--dataset", required=True, help="Directory of complete IK trajectory NPZ files, or a transition NPZ")
  policy.add_argument("--world-model", required=True)
  policy.add_argument("--robot-config", help="Robot JSON supplying exact TCP kinematics for existing datasets")
  policy.add_argument("--wm-horizon", type=int, default=None)
  policy.add_argument("--replay-capacity", type=int, default=1000, help="Replay time frames per environment")
  policy.add_argument("--num-envs", type=int, default=2048, help="Persistent collection environments per rank")
  policy.add_argument("--wm-batch-size", type=int, default=1024, help="WM minibatch per rank")
  policy.add_argument("--wm-num-batches", type=int, default=10)
  policy.add_argument("--replay-ratio", type=float, default=16.0)
  policy.add_argument("--joint-goal-dropout", action="store_true",
                      help="Keep EEF inputs and gradually remove the entire privileged joint goal")
  policy.add_argument("--joint-goal-dropout-warmup-steps", type=int, default=20000)
  policy.add_argument("--joint-goal-dropout-ramp-steps", type=int, default=80000)
  policy.add_argument("--joint-goal-dropout-max", type=float, default=0.8)
  policy.add_argument("--task-rewards", action="store_true",
                      help="Add exact TCP/frame/path bonuses and decoded-goal smoothness reward")
  policy.add_argument("--history-length", type=int, default=1)
  policy.add_argument("--horizon", type=int, default=32)
  policy.add_argument("--num-batches", type=int, default=1)
  policy.add_argument("--trajectory-length", type=int, default=5)
  policy.add_argument("--action-chunk", type=int, default=1,
                      help="Future active-joint goals output per prediction (default: 1)")
  policy.add_argument(
    "--hidden-dims", type=int, nargs="+", default=[2048, 1024, 512, 256]
  )
  demo = commands.add_parser("demo", help="Run the complete small dual-arm pipeline")
  demo.add_argument("--samples", type=int, default=2000)
  demo.add_argument("--clips", type=int, default=4)
  demo.add_argument("--frames", type=int, default=65)
  demo.add_argument("--trajectory-length", type=int, default=5)
  infer = commands.add_parser(
    "infer", help="Predict joint commands from an EEF trajectory"
  )
  infer.add_argument("--policy", required=True)
  infer.add_argument("--input", required=True)
  infer.add_argument("--clip", type=int)
  infer.add_argument("--initial-qvel", help="Measured initial qvel[nv] NPY; defaults to zero")
  export = commands.add_parser(
    "export-policyik", help="Export a robot-bound real FlashSAC encoder"
  )
  export.add_argument("--network", required=True)
  export.add_argument("--checkpoint", required=True)
  export.add_argument("--manifest", required=True)
  condition = commands.add_parser(
    "condition-policyik", help="Append real PolicyIK latents from aligned observations"
  )
  condition.add_argument("--dataset", required=True)
  condition.add_argument("--encoder", required=True)
  condition.add_argument("--observations", required=True)
  for command in [build, build2, generate, search, tokenizer, encode, dataset, physics, infer]:
    command.add_argument(
      "--robot", required=True, help="ik_gen-compatible robot configuration JSON"
    )
  for command in [build2, generate, search, tokenizer, encode, dataset, physics]:
    command.add_argument("--fps", type=float, default=30.0)
  for command in [tokenizer, encode, wm, policy, demo, condition, infer]:
    command.add_argument("--device", default="cpu")
  for command in [tokenizer, wm, policy, demo]:
    command.add_argument("--steps", type=int, default=1000)
    command.add_argument(
      "--batch-size",
      type=int,
      default=2048 if command is wm or command is policy else 256,
    )
  for command in [wm, policy]:
    command.add_argument(
      "--resume", help="Restore model, optimizer and RNG; --steps is the total target"
    )
    command.add_argument("--save-interval", type=int, default=1000)
  for command in [
    prepare,
    build,
    generate,
    tokenizer,
    encode,
    dataset,
    physics,
    merge,
    wm,
    policy,
    demo,
    export,
    condition,
    infer,
  ]:
    if command is not prepare:
      command.add_argument("--output", required=True)
    command.add_argument("--force", action="store_true")
  search.add_argument("--overwrite", "--force", dest="force", action="store_true", help="Replace existing search outputs")
  check = commands.add_parser(
    "check-data",
    help="Report H5 pose jumps within one 30 Hz period",
  )
  check.add_argument("--input", required=True, type=Path, help="Directory of .h5 episodes")
  check.add_argument("--output", type=Path, help="JSON path; default: INPUT/filter_report.json")
  check.add_argument("--threshold-cm", type=float, default=10.0)
  check.add_argument("--max-dt-ms", type=float, default=1000 / 30)
  check.add_argument("--rotation-deg", type=float)
  filter_command = commands.add_parser(
    "filter-data",
    help="Write H5 episodes with the check report's unqualified frames removed",
  )
  filter_command.add_argument("--input", required=True, type=Path, help="Directory of .h5 episodes")
  filter_command.add_argument("--report", required=True, type=Path, help="JSON written by check-data")
  filter_command.add_argument("--output", required=True, type=Path, help="Directory for the qualified episodes")
  return parser


def run_demo(args):
  from omnik.omni_ik.data.data import make_transitions, merge_transitions
  from omnik.omni_ik.data.generate import generate_clips
  from omnik.omni_ik.data.search import resample_trajectory, search_trajectories
  from omnik.omni_ik.policy.policy import train_inverse_policy
  from omnik.omni_ik.world_model.world_model import train_world_model

  out = Path(args.output).resolve()
  if out.exists() and any(out.iterdir()):
    raise FileExistsError("Use a new demo output directory")
  out.mkdir(parents=True, exist_ok=True)
  config = Path(__file__).parents[1] / "ik_gen/examples/dual_arm.json"
  robot = RobotModel(config)
  build_library(robot, out / "library.npz", samples=args.samples, seed=0)
  library = ConfigurationLibrary.load(out / "library.npz", robot)
  paths = [
    path
    for _, path in generate_clips(
      robot, library, count=args.clips, frames=args.frames, motion_scale=0.04
    )
  ]
  for i, path in enumerate(paths):
    save_npz(out / f"paths_{i:03d}.npz", path)
  # Ask for only wrist xyz here to deliberately retain multiple IK branches.
  first = paths[0]
  target = dict(
    time_s=first["time_s"],
    eef_names=first["eef_names"][:2],
    eef_poses=first["eef_poses"][0, :, :2].copy(),
    pose_mode=np.asarray("absolute"),
    coordinate_frame=np.asarray("world"),
    quaternion_order=np.asarray("wxyz"),
  )
  target["eef_poses"][..., 3:] = np.nan
  save_npz(out / "eef_input.npz", target)
  ensemble = search_trajectories(
    robot,
    resample_trajectory(robot, target),
    library,
    top_k=4,
    candidates=6,
    retrieval_count=12,
    beam_width=32,
  )
  save_npz(out / "searched_paths.npz", ensemble)
  datasets = []
  for i, path in enumerate(paths):
    datasets.append(make_transitions(robot, path, source_id=f"demo-source-{i}"))
  save_npz(out / "transitions.npz", merge_transitions(datasets))
  wm = train_world_model(
    out / "transitions.npz",
    out / "world_model.pt",
    steps=args.steps,
    batch_size=args.batch_size,
    device=args.device,
  )
  policy = train_inverse_policy(
    out / "transitions.npz",
    out / "inverse_policy.pt",
    steps=args.steps,
    batch_size=args.batch_size,
    device=args.device,
    world_model=out / "world_model.pt",
    hidden_dims=(256, 256),
    trajectory_length=args.trajectory_length,
  )
  report = {
    "status": "completed",
    "robot": str(config),
    "fps": 30.0,
    "dt": 1 / 30,
    "library_configurations": len(library.qpos),
    "source_clips": len(paths),
    "searched_candidate_paths": len(ensemble["qpos"]),
    "world_model": wm,
    "inverse_policy": policy,
    "controller_input": "EEF trajectory and robot state history",
    "joint_answer_context": False,
  }
  (out / "verification.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
  )
  return report


def _motion_directory(path):
  return (
    path.is_dir()
    and (path / "joint_pos.npy").is_file()
    and (path / "joint_names.json").is_file()
  )


def _search_inputs(source):
  """One NPZ or motion directory, or every top-level episode NPZ in a folder."""
  if source.is_file() or _motion_directory(source):
    return [source]
  if not source.is_dir():
    raise ValueError(f"Trajectory does not exist: {source}")
  episodes = sorted(
    path
    for path in source.glob("*.npz")
    if path.is_file() and not path.stem.endswith("_joint")
  )
  if not episodes:
    raise ValueError(f"No NPZ trajectories found in: {source}")
  return episodes


def _search_destination(source, episode, output, *, many, clipped=False):
  if clipped:
    if output is None:
      directory = source / "joints" if many else episode.parent / f"{episode.stem}_clips"
    else:
      directory = Path(output).expanduser()
      if directory.suffix.lower() == ".npz":
        raise ValueError("--output must be a directory when --clip is enabled")
    name = episode.name if episode.is_file() else f"{episode.name}.npz"
    return directory / name
  if output is None:
    if many:
      return source / "joints" / episode.name
    if episode.is_file():
      return episode.with_name(f"{episode.stem}_joint.npz")
    return episode.parent / f"{episode.name}_joint.npz"
  output = Path(output).expanduser()
  if many:
    if output.suffix.lower() == ".npz":
      raise ValueError("--output must be a directory when --input is a folder of trajectories")
    return output / episode.name
  return output


def _search_job(args, source, episode, many, initial):
  destination = _search_destination(
    source, episode, args.output, many=many, clipped=args.clip,
  ).resolve()
  if destination == episode.resolve():
    raise ValueError(f"--output must differ from the input trajectory: {episode}")
  return {
    "episode": str(episode),
    "destination": str(destination),
    "clip": args.clip,
    "fps": args.fps,
    "top_k": args.top_k,
    "candidates": args.candidates,
    "retrieval_count": args.retrieval_count,
    "beam_width": args.beam_width,
    "position_tolerance": args.position_tolerance,
    "orientation_tolerance": np.deg2rad(args.orientation_tolerance_deg),
    "initial_qpos": initial,
    "max_edge_evaluations": args.max_edge_evaluations,
    "force": args.force,
  }


def _run_search_parallel(args, jobs):
  context = multiprocessing.get_context("spawn")
  saved, failures = [], []
  with ProcessPoolExecutor(
    max_workers=min(args.nodes, len(jobs)),
    mp_context=context,
    initializer=init_search_worker,
    initargs=(str(args.robot), str(Path(args.library).expanduser())),
  ) as pool:
    futures = [pool.submit(search_one_episode, job) for job in jobs]
    for future in tqdm(
      as_completed(futures),
      total=len(futures),
      desc="search",
      unit="episode",
      dynamic_ncols=True,
    ):
      outcome = future.result()
      saved.extend(outcome["outputs"])
      failures.extend(outcome["failures"])
      for failure in outcome["failures"]:
        tqdm.write(f"failed {Path(failure['input']).name}: {failure['error']}", file=sys.stderr)
  return saved, failures


def _run_search(args, robot):
  if isinstance(args.nodes, bool) or args.nodes < 1:
    raise ValueError("--nodes must be a positive integer")
  source = Path(args.input).expanduser().resolve()
  episodes = _search_inputs(source)
  many = len(episodes) > 1 or (source.is_dir() and not _motion_directory(source))
  initial = None if args.initial_qpos is None else np.load(args.initial_qpos, allow_pickle=False)
  jobs = [_search_job(args, source, episode, many, initial) for episode in episodes]
  if many and args.nodes > 1:
    saved, failures = _run_search_parallel(args, jobs)
    saved.sort()
    failures.sort(key=lambda item: item["input"])
  else:
    library = ConfigurationLibrary.load(args.library, robot)
    saved, failures = [], []
    with tqdm(episodes, desc="search", unit="episode", dynamic_ncols=True,
              disable=len(episodes) == 1) as episode_bar:
      for index, (episode, job) in enumerate(zip(episode_bar, jobs, strict=True), start=1):
        episode_bar.set_postfix_str(episode.name, refresh=False)
        with tqdm(desc=episode.name, unit="frame", leave=False, dynamic_ncols=True) as frame_bar:
          outcome = search_episode(job, robot, library, progress=frame_bar)
        saved.extend(outcome["outputs"])
        failures.extend(outcome["failures"])
        for failure in outcome["failures"]:
          tqdm.write(f"[{index}/{len(episodes)}] failed {episode.name}: {failure['error']}", file=sys.stderr)
          if "diagnostics" in failure and not many:
            tqdm.write(json.dumps(failure["diagnostics"], allow_nan=False), file=sys.stderr)
  if many or args.clip:
    report = {
      "output_directory": str(Path(jobs[0]["destination"]).parent),
      "outputs": saved,
      "failures": failures,
    }
    if args.nodes > 1:
      report["nodes"] = args.nodes
  elif saved:
    report = {"output": saved[0], "metadata": metadata(read_npz(saved[0]))}
  else:
    report = {"output": None, "failures": failures}
  _report(report)
  return 2 if failures else 0


def _run_build2(args):
  from omnik.omni_ik.data.build2 import build2_directory

  result = build2_directory(
    args.robot, args.input, args.output,
    input_basis=args.input_basis,
    candidates=args.candidates,
    top_k=args.top_k,
    beam_width=args.beam_width,
    fps=args.fps,
    position_radius=args.position_radius,
    orientation_radius=np.deg2rad(args.orientation_radius_deg),
    ik_iterations=args.ik_iterations,
    attempts_per_frame=args.attempts_per_frame,
    position_tolerance=args.position_tolerance,
    orientation_tolerance=np.deg2rad(args.orientation_tolerance_deg),
    seed=args.seed,
    max_edge_evaluations=args.max_edge_evaluations,
    nodes=args.nodes,
    overwrite=args.overwrite,
  )
  _report(result)
  return 2 if result["failures"] else 0


def main(argv=None):
  args = _parser().parse_args(argv)
  try:
    if args.command == "smooth":
      from omnik.omni_ik.data.smooth import smooth_trajectory

      source = Path(args.input).expanduser().resolve()
      output = Path(args.output).expanduser().resolve()
      many = source.is_dir()
      if many and output.suffix.lower() == ".npz":
        raise ValueError("smooth --output must be a directory for a directory input")
      if not many and (source.suffix.lower() != ".npz" or output.suffix.lower() != ".npz"):
        raise ValueError("smooth file input and output must end in .npz")
      episodes = sorted(source.glob("*.npz")) if many else [source]
      if not episodes:
        raise ValueError(f"No NPZ trajectories found in: {source}")
      saved = []
      for episode in episodes:
        data = read_npz(episode)
        result = smooth_trajectory(data)
        destination = output / episode.name if many else output
        save_npz(destination, result, force=args.overwrite)
        saved.append({
          "output": str(destination), "source_frames": len(data["time_s"]),
          "frames": len(result["time_s"]),
          "inserted_frames": len(result["time_s"]) - len(data["time_s"]),
        })
      _report({"outputs": saved})
      return 0
    if args.command == "build2":
      return _run_build2(args)
    if args.command in {"build_gd", "build-gd"}:
      from omnik.omni_ik.data.gd.cli import run as run_gd

      return run_gd(args)
    if args.command in {"build_mjlab_gpu", "build-mjlab-gpu"}:
      from omnik.omni_ik.data.mjlab_gpu_cli import run as run_mjlab_gpu

      return run_mjlab_gpu(args)
    if args.command in {"build_goal", "build-goal"}:
      from omnik.omni_ik.data.goal_cli import run as run_goal

      return run_goal(args)
    if args.command == "check-data":
      from omnik.omni_ik.data.check_data import check_data

      summary = check_data(
        args.input,
        args.output,
        threshold_cm=args.threshold_cm,
        max_dt_ms=args.max_dt_ms,
        rotation_deg=args.rotation_deg,
      )
      _report(summary)
      return 1 if summary["failed_files"] else 0
    if args.command == "filter-data":
      from omnik.omni_ik.data.check_data import filter_data

      _report(filter_data(args.input, args.report, args.output))
      return 0
    robot = RobotModel(args.robot) if hasattr(args, "robot") else None
    command = args.command
    if command == "prepare":
      from omnik.omni_ik.data.model import prepare_model

      options = json.loads(Path(args.options).read_text()) if args.options else {}
      return _report(
        {
          "robot": str(
            prepare_model(args.model, args.output, force=args.force, **options)
          )
        }
      )
    if command == "build":
      result = build_library(
        robot, args.output, samples=args.samples, seed=args.seed, force=args.force
      )
      _report(result)
      return 0 if result["target_reached"] else 3
    if command == "generate":
      from omnik.omni_ik.data.generate import generate_clips

      out = Path(args.output)
      if out.exists() and any(out.iterdir()):
        raise FileExistsError("Generate needs a new/empty directory")
      out.mkdir(parents=True, exist_ok=True)
      library = ConfigurationLibrary.load(args.library, robot)
      status = {"status": "running", "requested_clips": args.clips, "saved_clips": 0}
      (out / "generation.json").write_text(json.dumps(status))
      for i, path in generate_clips(
        robot,
        library,
        count=args.clips,
        frames=args.frames,
        fps=args.fps,
        motion_scale=args.motion_scale,
        seed=args.seed,
      ):
        save_npz(out / f"paths_{i:06d}.npz", path)
        status["saved_clips"] = i + 1
        (out / "generation.json").write_text(json.dumps(status))
      status["status"] = "completed"
      (out / "generation.json").write_text(json.dumps(status, indent=2) + "\n")
      return _report(status)
    if command == "search":
      return _run_search(args, robot)
    if command in {"build_roto", "build-roto"}:
      from omnik.omni_ik.data.roto_cli import run as run_roto

      return run_roto(args, robot, _search_inputs, _search_destination)
    if command == "train-tokenizer":
      from omnik.omni_ik.data.data import path_features
      from omnik.omni_ik.world_model.tokens import train_tokenizer

      features = [
        path_features(robot, read_npz(path), fps=args.fps)[0] for path in args.paths
      ]
      return _report(
        train_tokenizer(
          features,
          args.output,
          chunk_size=args.chunk_size,
          latent_dim=args.latent_dim,
          codebook_size=args.codebook_size,
          steps=args.steps,
          batch_size=args.batch_size,
          device=args.device,
          force=args.force,
        )
      )
    elif command == "encode":
      from omnik.omni_ik.world_model.tokens import encode_paths

      result = encode_paths(
        robot, read_npz(args.paths), args.tokenizer, fps=args.fps, device=args.device
      )
    elif command == "dataset":
      from omnik.omni_ik.data.data import make_transitions, merge_transitions

      datasets, candidate_offsets = [], {}
      for path in args.paths:
        values = make_transitions(robot, read_npz(path), fps=args.fps)
        source = metadata(values)["source_id"]
        offset = candidate_offsets.get(source, 0)
        candidate_count = int(values["candidate_id"].max()) + 1
        values["candidate_id"] += offset
        candidate_offsets[source] = offset + candidate_count
        datasets.append(values)
      result = merge_transitions(datasets)
    elif command == "collect-dynamics":
      from omnik.omni_ik.env.physics import collect_dynamics

      result = collect_dynamics(
        robot,
        read_npz(args.paths),
        fps=args.fps,
        actuated_joints=args.actuated_joints,
        kp=args.kp,
        kd=args.kd,
        force_limit=args.force_limit,
        substeps=args.substeps,
      )
    elif command == "merge":
      from omnik.omni_ik.data.data import merge_transitions

      result = merge_transitions([read_npz(path) for path in args.input])
    elif command == "train-world-model":
      from omnik.omni_ik.world_model.world_model import train_world_model

      return _report(
        train_world_model(
          args.dataset,
          args.output,
          steps=args.steps,
          batch_size=args.batch_size,
          device=args.device,
          horizon=args.horizon,
          num_batches=args.num_batches,
          hidden_dims=tuple(args.hidden_dims),
          force=args.force,
          resume=args.resume,
          save_interval=args.save_interval,
          robot_config=args.robot_config,
        )
      )
    elif command == "infer":
      from omnik.omni_ik.policy.inference import predict_joint_trajectory

      result = predict_joint_trajectory(
        robot,
        args.policy,
        load_trajectory(args.input, clip=args.clip),
        robot.neutral,
        None if args.initial_qvel is None else np.load(args.initial_qvel, allow_pickle=False),
        device=args.device,
      )
    elif command == "train-policy":
      from omnik.omni_ik.policy.policy import train_inverse_policy

      return _report(
        train_inverse_policy(
          args.dataset,
          args.output,
          steps=args.steps,
          batch_size=args.batch_size,
          device=args.device,
          world_model=args.world_model,
          robot_config=args.robot_config,
          wm_horizon=args.wm_horizon,
          replay_capacity=args.replay_capacity,
          num_envs=args.num_envs,
          wm_batch_size=args.wm_batch_size,
          wm_num_batches=args.wm_num_batches,
          replay_ratio=args.replay_ratio,
          joint_goal_dropout=args.joint_goal_dropout,
          joint_goal_dropout_warmup_steps=args.joint_goal_dropout_warmup_steps,
          joint_goal_dropout_ramp_steps=args.joint_goal_dropout_ramp_steps,
          joint_goal_dropout_max=args.joint_goal_dropout_max,
          task_rewards=args.task_rewards,
          history_length=args.history_length,
          trajectory_length=args.trajectory_length,
          action_chunk=args.action_chunk,
          horizon=args.horizon,
          num_batches=args.num_batches,
          hidden_dims=tuple(args.hidden_dims),
          force=args.force,
          resume=args.resume,
          save_interval=args.save_interval,
        )
      )
    elif command == "demo":
      return _report(run_demo(args))
    elif command == "export-policyik":
      from omnik.omni_ik.policy.policyik_bridge import export_flashsac_encoder

      return _report(
        {
          "manifest": str(
            export_flashsac_encoder(
              args.network,
              args.checkpoint,
              args.manifest,
              args.output,
              force=args.force,
            )
          )
        }
      )
    elif command == "condition-policyik":
      from omnik.omni_ik.policy.conditioning import condition_with_policyik

      result = condition_with_policyik(
        args.dataset, args.encoder, args.observations, device=args.device
      )
    else:
      raise ValueError(f"Unknown command {command}")
    save_npz(args.output, result, force=args.force)
    _report({"output": str(Path(args.output).resolve()), "metadata": metadata(result)})
    return 0
  except (ValueError, RuntimeError, OSError) as error:
    if os.environ.get("OMNIK_DEBUG_TRACEBACK") == "1":
      raise
    print(f"{type(error).__name__}: {error}", file=sys.stderr)
    diagnostics = getattr(error, "diagnostics", None)
    if diagnostics is not None:
      print(json.dumps(diagnostics, allow_nan=False), file=sys.stderr)
    return 2


if __name__ == "__main__":
  sys.exit(main())
