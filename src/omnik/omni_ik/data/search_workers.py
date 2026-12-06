"""Episode-parallel search workers.

Environment limits are set before NumPy and MuJoCo so each process stays on
one BLAS thread.
"""

# ruff: noqa: E402, I001

import os

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path

import numpy as np

from omnik.ik_gen import ConfigurationLibrary, RobotModel
from omnik.ik_gen.trajectory import load_trajectory
from omnik.omni_ik.data.io import save_npz
from omnik.omni_ik.data.search import resample_trajectory, search_trajectories

_WORKER = {}


def init_search_worker(robot_config, library_path):
  """Load one robot and library inside a spawned search process."""
  robot = RobotModel(robot_config)
  _WORKER["robot"] = robot
  _WORKER["library"] = ConfigurationLibrary.load(library_path, robot)


def search_one_episode(job):
  """Search one episode. IK failure returns a status dict instead of raising."""
  robot = _WORKER["robot"]
  episode = Path(job["episode"])
  destination = Path(job["destination"])
  initial = job["initial_qpos"]
  try:
    trajectory = resample_trajectory(
      robot,
      load_trajectory(episode, clip=job["clip"]),
      fps=job["fps"],
    )
    result = search_trajectories(
      robot,
      trajectory,
      _WORKER["library"],
      top_k=job["top_k"],
      candidates=job["candidates"],
      retrieval_count=job["retrieval_count"],
      beam_width=job["beam_width"],
      position_tolerance=job["position_tolerance"],
      orientation_tolerance=job["orientation_tolerance"],
      initial_qpos=None if initial is None else np.asarray(initial),
      max_edge_evaluations=job["max_edge_evaluations"],
    )
    save_npz(destination, result, force=job["force"])
  except (ValueError, RuntimeError, OSError) as error:
    return {
      "ok": False,
      "input": str(episode),
      "error": f"{type(error).__name__}: {error}",
    }
  return {"ok": True, "output": str(destination)}
