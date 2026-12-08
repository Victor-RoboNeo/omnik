"""Episode-parallel search workers.

Environment limits are set before NumPy and MuJoCo so each process stays on
one BLAS thread.
"""

# ruff: noqa: E402, I001

import os
import json

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path

import numpy as np

from omnik.ik_gen import ConfigurationLibrary, RobotModel
from omnik.ik_gen.trajectory import load_trajectory
from omnik.omni_ik.data.io import metadata, save_npz
from omnik.omni_ik.data.search import clip_trajectory, resample_trajectory, search_trajectories

_WORKER = {}


def init_search_worker(robot_config, library_path):
  """Load one robot and library inside a spawned search process."""
  robot = RobotModel(robot_config)
  _WORKER["robot"] = robot
  _WORKER["library"] = ConfigurationLibrary.load(library_path, robot)


def search_episode(job, robot, library, *, progress=None):
  """Run the same whole-path or independent-clip search in serial and workers."""
  episode = Path(job["episode"])
  destination = Path(job["destination"])
  outputs, failures = [], []

  def failed(error, clip_index=None):
    message = f"{type(error).__name__}: {error}"
    if clip_index is not None:
      message = f"clip {clip_index}: {message}"
    failure = {"input": str(episode), "error": message}
    if getattr(error, "diagnostics", None) is not None:
      failure["diagnostics"] = error.diagnostics
    failures.append(failure)

  try:
    trajectory = resample_trajectory(robot, load_trajectory(episode), fps=job["fps"])
    segments = list(clip_trajectory(trajectory)) if job["clip"] else [trajectory]
    if progress is not None:
      progress.total = sum(len(segment["time_s"]) for segment in segments)
      progress.refresh()
    for clip_index, segment in enumerate(segments):
      output = destination
      if job["clip"]:
        output = destination.with_name(f"{destination.stem}_clip_{clip_index:06d}.npz")
      try:
        result = search_trajectories(
          robot, segment, library,
          top_k=job["top_k"], candidates=job["candidates"],
          retrieval_count=job["retrieval_count"], beam_width=job["beam_width"],
          position_tolerance=job["position_tolerance"],
          orientation_tolerance=job["orientation_tolerance"],
          initial_qpos=job["initial_qpos"] if clip_index == 0 else None,
          max_edge_evaluations=job["max_edge_evaluations"],
          progress=None if progress is None else progress.update,
        )
        if job["clip"]:
          info = metadata(result)
          info.update(
            clip=json.loads(str(segment["clip_metadata_json"].item())),
            source_trajectory=str(episode),
          )
          result["metadata_json"] = np.asarray(json.dumps(info, allow_nan=False))
        save_npz(output, result, force=job["force"])
        outputs.append(str(output))
      except (ValueError, RuntimeError, OSError) as error:
        failed(error, clip_index if job["clip"] else None)
  except (ValueError, RuntimeError, OSError) as error:
    failed(error)
  return {"ok": not failures, "outputs": outputs, "failures": failures}


def search_one_episode(job):
  """Search one episode in an initialized process worker."""
  return search_episode(job, _WORKER["robot"], _WORKER["library"])
