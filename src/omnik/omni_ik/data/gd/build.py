"""Public builders and one spawned solver process per GPU, sharing episode jobs."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import queue
import traceback
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from omnik.omni_ik.data.io import json_array, metadata, read_npz

from .config import GDConfig, load_config, make_robot, resolve_limits, validate_robot
from .targets import prepare_episode


def _sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resume_key(job, config, robot):
  identity = dict(input_sha256=_sha256(job["input"]), model_fingerprint=robot.fingerprint,
                  config=config.to_dict(),
                  initial_qpos_sha256=None if config.initial_qpos is None
                    else _sha256(config.initial_qpos))
  return hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _safe_json(value):
  if isinstance(value, dict):
    return {str(k): _safe_json(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_safe_json(v) for v in value]
  if isinstance(value, np.ndarray):
    return _safe_json(value.tolist())
  if isinstance(value, np.generic):
    return _safe_json(value.item())
  if isinstance(value, float) and not math.isfinite(value):
    return None
  if isinstance(value, Path):
    return str(value)
  return value


def _worker_main(robot_path, config, device, jobs, results, stop_event, overwrite):
  """No CUDA context is inherited: this function only runs in a spawn child."""
  started = perf_counter()
  try:
    import torch

    from .io import write_result
    from .scheduler import run_slot_scheduler

    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    robot = make_robot(robot_path)

    def job_source():
      while not stop_event.is_set():
        item = jobs.get()
        if item is None:
          return
        results.put(dict(event="claimed", device=device, job_id=item["id"]))
        yield item

    def on_result(outcome):
      job = outcome["job"]
      report = dict(input=job["input"], output=job["output"], device=device)
      try:
        if outcome.get("success"):
          data = outcome["result"]
          info = metadata(data)
          info.update(gd_resume_key=job["resume_key"], input_sha256=job["input_sha256"],
                      source_sha256=job["source_sha256"],
                      robot_config_sha256=job["robot_config_sha256"],
                      robot_config=str(robot_path), source_trajectory=job["input"],
                      device=device, shared_queue=True)
          data["metadata_json"] = json_array(_safe_json(info))
          write_result(job["output"], data, overwrite=overwrite)
          pe, oe = np.asarray(data["position_error_m"]), np.asarray(data["orientation_error_rad"])
          report.update(frames=len(data["time_s"]), paths=1,
                        max_position_error_m=float(np.nanmax(pe)),
                        max_orientation_error_deg=float(np.rad2deg(np.nanmax(oe))),
                        whole_episode=info.get("whole_episode", True),
                        diagnostics=outcome.get("diagnostics", {}),
                        timings=info.get("timings", {}), resumed=False)
          results.put(dict(event="finished", job_id=job["id"], success=True,
                           outcome=_safe_json(report)))
        else:
          report.update(error=outcome.get("failure", outcome.get("error", "No validated path")),
                        diagnostics=outcome.get("diagnostics", {}))
          results.put(dict(event="finished", job_id=job["id"], success=False,
                           outcome=_safe_json(report)))
      except Exception as error:
        report.update(error=f"{type(error).__name__}: {error}",
                      diagnostics=outcome.get("diagnostics", {}))
        results.put(dict(event="finished", job_id=job["id"], success=False,
                         outcome=_safe_json(report)))

    statistics = run_slot_scheduler(robot, config, device, job_source(), on_result,
                                     stop_event=stop_event)
    results.put(dict(event="worker_done", device=device, statistics=_safe_json(statistics),
                     wall_s=perf_counter() - started))
  except BaseException as error:
    results.put(dict(event="worker_error", device=device,
                     error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()))


def _run_workers(jobs, robot_path, config, *, overwrite, on_event=None, worker_target=None):
  """Dynamic shared queue; returns one terminal outcome per requested episode."""
  devices = config.devices[:min(len(config.devices), len(jobs))]
  if not devices:
    return [], [], []
  # Prevent a fast-initializing GPU from draining a small dataset before peers
  # begin. With a larger backlog, free slots dynamically fetch from one queue.
  capacity = min(config.slots, max(1, math.ceil(len(jobs) / len(devices))))
  worker_config = replace(config, slots=capacity)
  context = multiprocessing.get_context("spawn")
  job_queue, result_queue = context.Queue(), context.Queue()
  stop = context.Event()
  for job in jobs:
    job_queue.put(job)
  for _ in devices:
    job_queue.put(None)
  processes = [context.Process(
    target=worker_target or _worker_main,
    args=(str(robot_path), worker_config, device, job_queue, result_queue, stop, overwrite),
    name=f"build-gd-{device.replace(':', '-')}" ,
  ) for device in devices]
  completed, worker_reports, worker_errors = {}, [], []
  try:
    for process in processes:
      process.start()
    while True:
      try:
        event = result_queue.get(timeout=0.25)
      except queue.Empty:
        if not any(process.is_alive() for process in processes):
          break
        continue
      if event["event"] == "finished":
        if event["job_id"] in completed:
          raise RuntimeError(f"Duplicate terminal result for {event['job_id']}")
        completed[event["job_id"]] = event
      elif event["event"] == "worker_done":
        worker_reports.append(event)
      elif event["event"] == "worker_error":
        worker_errors.append(event)
      if on_event is not None:
        on_event(event)
  finally:
    stop.set()
    for process in processes:
      if process.pid is not None:
        process.join(timeout=5)
        if process.is_alive():
          process.terminate()
          process.join(timeout=5)
    # On interruption or child failure an unconsumed input queue must not hang
    # the parent while its feeder attempts to flush into an abandoned pipe.
    job_queue.cancel_join_thread()
    result_queue.cancel_join_thread()
    job_queue.close()
    result_queue.close()
  for process in processes:
    if process.exitcode not in (0, None):
      worker_errors.append(dict(event="worker_error", device=process.name,
                                error=f"Worker exited with code {process.exitcode}"))
  for job in jobs:
    if job["id"] not in completed:
      completed[job["id"]] = dict(
        event="finished", job_id=job["id"], success=False,
        outcome=dict(input=job["input"], output=job["output"],
                     error="WORKER_ABORTED: no terminal result; see worker_errors"),
      )
  return [completed[job["id"]] for job in jobs], worker_reports, worker_errors


def _episode_paths(input_path):
  source = Path(input_path).expanduser().resolve()
  if source.is_file():
    if source.suffix.lower() != ".npz":
      raise ValueError("build_gd accepts NPZ trajectories; use process_gd.sh for H5")
    return [source]
  if source.is_dir():
    episodes = sorted(p.resolve() for p in source.glob("*.npz") if p.is_file())
    if episodes:
      return episodes
    raise ValueError(f"No top-level NPZ episodes in {source}")
  raise FileNotFoundError(source)


def build_gd_directory(robot_config, input_path, output_path, *, config=None,
                       overwrite=False, resume=False, progress=None, dry_run=False):
  """Write the same joints/ and summary layout as the other directory builders."""
  from .io import preflight_outputs, write_json, write_summary

  started = perf_counter()
  config = config or GDConfig()
  if isinstance(config, dict):
    config = load_config(overrides=config)
  config.validate()
  if overwrite and resume:
    raise ValueError("overwrite and resume are mutually exclusive")
  robot_config = Path(robot_config).expanduser().resolve()
  output = Path(output_path).expanduser().resolve()
  episodes = _episode_paths(input_path)
  jobs = preflight_outputs(episodes, output, robot_config=robot_config,
                           overwrite=overwrite, resume=resume,
                           protected_inputs=(() if config.initial_qpos is None else (config.initial_qpos,)))
  robot = make_robot(robot_config)
  limits = resolve_limits(robot, config)
  report = dict(command="build_gd", format="omniik-build-gd-summary-v1", status="running",
                input=str(Path(input_path).expanduser().resolve()), robot_config=str(robot_config),
                fps=config.fps, devices=list(config.devices), shared_queue=True,
                slots_per_gpu=config.slots, total_episodes=len(episodes), config=config.to_dict(),
                outputs=[], failures=[], worker_errors=[], workers=[])
  pending = []
  for index, job in enumerate(jobs):
    job = dict(job, id=index)
    job["input"] = str(Path(job["input"]).resolve())
    job["output"] = str(Path(job["output"]).resolve())
    job["input_sha256"] = _sha256(job["input"])
    job["resume_key"] = _resume_key(job, config, robot)
    destination = Path(job["output"])
    if resume and destination.is_file():
      old = read_npz(destination)
      if metadata(old).get("gd_resume_key") != job["resume_key"]:
        raise ValueError(f"Cannot resume incompatible input/model/config: {destination}")
      report["outputs"].append(dict(input=job["input"], output=str(destination),
                                     frames=len(old["time_s"]), paths=len(old["qpos"]), resumed=True))
    else:
      pending.append(job)
  if dry_run:
    checks = []
    for job in pending:
      prepared = prepare_episode(robot, job, config)
      checks.append(dict(input=job["input"], frames=len(prepared["time_s"])))
    report.update(status="dry_run", prepared_episodes=checks,
                  active_joints=list(robot.active_names), model_fingerprint=robot.fingerprint,
                  finite_velocity_limits=bool(np.isfinite(limits.velocity_active).all()),
                  finite_acceleration_limits=bool(np.isfinite(limits.acceleration_active).all()),
                  gpu_initialized=False)
    return _safe_json(report)
  output.mkdir(parents=True, exist_ok=True)
  (output / "resolved_config.json").write_text(json.dumps(config.to_dict(), indent=2, allow_nan=False) + "\n")
  layout = dict(active_joints=list(robot.active_names), active_qpos=robot.active_qpos,
                 active_dofs=robot.active_dofs, neutral=robot.neutral, ranges=robot.ranges,
                 model_fingerprint=robot.fingerprint, velocity_limits=limits.velocity_full,
                 acceleration_limits=limits.acceleration_full,
                 limit_null_semantics="unbounded; never a zero limit")
  (output / "robot_layout.json").write_text(json.dumps(_safe_json(layout), indent=2, allow_nan=False) + "\n")
  write_summary(output, report)

  def record_event(event):
    if event["event"] == "finished":
      target = "outputs" if event["success"] else "failures"
      outcome = dict(event["outcome"])
      # Keep large per-frame details out of the live summary. Each episode has
      # its own inspectable diagnostic, including failed or rolled-back work.
      detail = outcome.pop("diagnostics", {})
      if detail or not event["success"]:
        diagnostic_path = output / "diagnostics" / f"{event['job_id']:06d}.json"
        write_json(diagnostic_path, dict(outcome, success=event["success"], diagnostics=detail))
        outcome["diagnostics_path"] = str(diagnostic_path)
      report[target].append(outcome)
      write_summary(output, _safe_json(report))
      if progress is not None:
        progress(event)

  try:
    _, workers, worker_errors = _run_workers(pending, robot_config, config,
                                             overwrite=overwrite, on_event=record_event)
    report["workers"], report["worker_errors"] = workers, worker_errors
    recorded = {entry["input"] for entry in report["outputs"] + report["failures"]}
    for job in pending:
      if job["input"] not in recorded:
        report["failures"].append(dict(input=job["input"], output=job["output"],
                                        error="WORKER_ABORTED: no terminal result"))
    report.update(status="completed_with_failures" if report["failures"] or worker_errors else "completed",
                  successful_episodes=len(report["outputs"]), failed_episodes=len(report["failures"]),
                  timings=dict(total_wall_s=perf_counter() - started))
    report["outputs"].sort(key=lambda row: row["input"])
    report["failures"].sort(key=lambda row: row["input"])
    write_summary(output, _safe_json(report))
    return _safe_json(report)
  except BaseException:
    report.update(status="interrupted", timings=dict(total_wall_s=perf_counter() - started))
    write_summary(output, _safe_json(report))
    raise


def build_gd(robot, trajectory, *, config=None, backend_factory=None):
  """Solve one path with exactly the same scheduler and final audit as a batch."""
  from .scheduler import run_slot_scheduler

  config = config or GDConfig()
  if isinstance(config, dict):
    config = load_config(overrides=config)
  config.validate()
  outcomes = []
  if isinstance(robot, (str, Path)):
    robot = make_robot(robot)
  else:
    validate_robot(robot)
  run_slot_scheduler(robot, replace(config, slots=1), config.devices[0],
                     iter([trajectory]), outcomes.append, backend_factory=backend_factory)
  if not outcomes or not outcomes[0].get("success"):
    detail = outcomes[0].get("failure", outcomes[0].get("error")) if outcomes else "no result"
    raise ValueError(f"build_gd failed to produce a complete validated path: {detail}")
  return outcomes[0]["result"]
