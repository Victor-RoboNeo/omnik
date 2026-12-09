"""Bounded native-CPU/GPU IK and complete-build benchmark; never edits inputs.

Run in a GPU allocation: python -m omnik.omni_ik.data.mjlab_gpu_benchmark --help
"""

from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path
from time import perf_counter

import numpy as np

from omnik.ik_gen import RobotModel
from omnik.ik_gen.kinematics import rotation
from omnik.ik_gen.trajectory import _errors, _within, load_trajectory
from omnik.omni_ik.data.basis import map_relative_basis
from omnik.omni_ik.data.goal import build_goal
from omnik.omni_ik.data.goal_cli import _prefix
from omnik.omni_ik.data.io import metadata, save_npz
from omnik.omni_ik.data.mjlab_gpu import build_mjlab_gpu
from omnik.omni_ik.data.mjlab_gpu_backend import MjlabGPUBackend
from omnik.omni_ik.data.search import _input, resample_trajectory


def _summary(robot, rows, target, pmask, omask, ptol, otol):
  accepted, position, orientation = 0, [], []
  for q in rows:
    pe, oe = _errors(robot.fk(q), target, pmask, omask)
    okay, _ = robot.valid(q)
    accepted += int(okay and _within((pe, oe), ptol, otol))
    position.extend(pe[np.isfinite(pe)].tolist())
    orientation.extend(oe[np.isfinite(oe)].tolist())
  return dict(accepted=accepted,
              max_position_error_m=max(position, default=None),
              max_orientation_error_deg=float(np.rad2deg(max(orientation))) if orientation else None)


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robot", required=True)
  parser.add_argument("--input", help="Optional real EEF NPZ; otherwise a small FK-generated trajectory")
  parser.add_argument("--input-basis", choices=("robot", "pico"), default="robot")
  parser.add_argument("--output", required=True, help="New directory for report and validated CPU/GPU paths")
  parser.add_argument("--frames", type=int, default=8)
  parser.add_argument("--attempts", type=int, default=32)
  parser.add_argument("--candidates", type=int, default=4)
  parser.add_argument("--ik-iterations", type=int, default=80)
  parser.add_argument("--repeats", type=int, default=2)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=17)
  parser.add_argument("--skip-build", action="store_true")
  args = parser.parse_args(argv)
  if min(args.frames, args.attempts, args.candidates, args.ik_iterations, args.repeats) < 1:
    parser.error("frames, attempts, candidates, iterations and repeats must be positive")
  output = Path(args.output).expanduser().resolve()
  if output.exists():
    raise FileExistsError(f"Use a new benchmark output directory: {output}")
  robot = RobotModel(args.robot)
  if args.input:
    data = map_relative_basis(load_trajectory(args.input), args.input_basis)
    data = _prefix(resample_trajectory(robot, data, fps=30.), args.frames)
  else:
    q = np.repeat(robot.neutral[None], args.frames, axis=0)
    phase = np.linspace(0., 1., args.frames)
    q[:, robot.active_qpos] += .015 * phase[:, None] * np.sin(np.arange(len(robot.active_qpos)) + 1.)
    q = np.asarray([robot.project(row) for row in q])
    data = dict(time_s=np.arange(args.frames) / 30., eef_names=np.asarray(robot.eef_names),
                eef_poses=np.asarray([robot.fk(row) for row in q]), pose_mode=np.asarray("absolute"),
                coordinate_frame=np.asarray("world"))
  _, _, targets, pmasks, omasks = _input(robot, data)
  target, pmask, omask = targets[-1], pmasks[-1], omasks[-1]
  rng = np.random.default_rng(args.seed)
  seeds = robot.sample(rng.random((args.attempts, robot.sample_dimension)))
  seeds[:max(1, args.attempts // 4)] = robot.neutral
  report = dict(host=socket.gethostname(), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                robot=str(Path(args.robot).resolve()), input=args.input,
                frames=len(targets), seeds=args.attempts, ik_iterations=args.ik_iterations,
                repeats=args.repeats, seed=args.seed,
                comparison="same inputs/budgets/tolerances; different IK algorithms and retained graphs; cold GPU setup is reported separately")
  start = perf_counter()
  backend = MjlabGPUBackend(robot, device=args.device, batch_size=max(64, args.attempts))
  report["gpu_model_initialization_s"] = perf_counter() - start
  report["gpu"] = backend.describe()
  # Compare the exact same MuJoCo model, offsets and qpos/DOF indexing first.
  test_q = seeds[:min(8, len(seeds))]
  poses, jacobians = backend.fk_jacobian(test_q)
  max_position, max_angle, max_jacobian = 0., 0., 0.
  for i, q in enumerate(test_q):
    native = robot.fk(q)
    max_position = max(max_position, float(np.max(np.abs(poses[i, :, :3] - native[:, :3]))))
    max_angle = max(max_angle, float(np.max((rotation(poses[i, :, 3:]).inv() * rotation(native[:, 3:])).magnitude())))
    max_jacobian = max(max_jacobian, float(np.max(np.abs(jacobians[i] - robot.jacobian(q)))))
  report["fk_jacobian_parity"] = dict(max_xyz_component_m=max_position,
    max_orientation_error_rad=max_angle, max_jacobian_component=max_jacobian)
  if max_position > 1e-4 or max_angle > 1e-4 or max_jacobian > 1e-4:
    raise RuntimeError(f"Native/GPU kinematics mismatch: {report['fk_jacobian_parity']}")
  refine_options = dict(max_iterations=args.ik_iterations, position_tolerance=.001,
                        orientation_tolerance=np.deg2rad(.2))
  start = perf_counter()
  backend.refine(seeds, target, pmask, omask, **refine_options)
  report["gpu_first_solve_including_capture_s"] = perf_counter() - start
  cpu_times, gpu_times = [], []
  cpu_info = gpu_info = None
  for _ in range(args.repeats):
    start = perf_counter()
    cpu_rows = [robot.refine(seed, target, pmask, omask, **refine_options)[0] for seed in seeds]
    cpu_info = _summary(robot, cpu_rows, target, pmask, omask, .01, np.deg2rad(2.))
    cpu_times.append(perf_counter() - start)
    start = perf_counter()
    batch = backend.refine(seeds, target, pmask, omask, **refine_options)
    gpu_info = _summary(robot, batch.qpos, target, pmask, omask, .01, np.deg2rad(2.))
    gpu_times.append(perf_counter() - start)
  report["ik_with_final_cpu_acceptance"] = dict(
    cpu_s=cpu_times, gpu_s=gpu_times,
    median_speedup=float(np.median(cpu_times) / np.median(gpu_times)),
    cpu=cpu_info, gpu=gpu_info,
  )
  output.mkdir(parents=True)
  save_npz(output / "input.npz", data)
  if not args.skip_build:
    options = dict(candidates=args.candidates, attempts_per_frame=args.attempts, top_k=1,
      passes=1, retry_rounds=0, ik_iterations=args.ik_iterations,
      position_tolerance=.01, orientation_tolerance=np.deg2rad(2.), seed=args.seed)
    report["complete_build"] = {}
    for name, solve in (("cpu_build_goal", build_goal), ("gpu_build_mjlab_gpu", build_mjlab_gpu)):
      start = perf_counter()
      try:
        result, atlas = solve(robot, data, **options, **({"backend": backend} if name.startswith("gpu") else {}))
        wall = perf_counter() - start
        save_npz(output / f"{name}_paths.npz", result)
        save_npz(output / f"{name}_atlas.npz", atlas)
        report["complete_build"][name] = dict(wall_s=wall, frames=len(targets),
          candidate_counts=atlas["candidate_counts"].tolist(),
          max_position_error_m=float(np.nanmax(result["position_error_m"])),
          max_orientation_error_deg=float(np.rad2deg(np.nanmax(result["orientation_error_rad"]))),
          timings=metadata(result).get("timings"),
          finite_graph_global_optimum_certified=metadata(result)["finite_graph_global_optimum_certified"])
      except (ValueError, RuntimeError) as error:
        report["complete_build"][name] = dict(wall_s=perf_counter()-start, error=str(error),
          diagnostics=getattr(error, "diagnostics", None))
    cpu = report["complete_build"]["cpu_build_goal"]
    gpu = report["complete_build"]["gpu_build_mjlab_gpu"]
    if "error" not in cpu and "error" not in gpu:
      report["complete_build"]["warm_speedup"] = cpu["wall_s"] / gpu["wall_s"]
  report["gpu_statistics"] = dict(backend.statistics)
  text = json.dumps(report, indent=2, allow_nan=False) + "\n"
  (output / "benchmark.json").write_text(text)
  print(text, flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
