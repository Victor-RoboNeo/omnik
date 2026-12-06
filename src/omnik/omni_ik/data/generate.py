"""Produce diverse local smooth joint-space clips, each individually validated."""

from __future__ import annotations

import json

import mujoco
import numpy as np

from omnik.ik_gen.trajectory import complete_trajectory

from omnik.omni_ik.data.io import json_array


def generate_clips(
  robot,
  library,
  *,
  count=8,
  frames=61,
  fps=30.0,
  motion_scale=0.08,
  seed=0,
  max_attempts=None,
):
  if count < 1 or frames < 2 or fps <= 0 or motion_scale <= 0:
    raise ValueError("Need count>=1,frames>=2 and positive fps/motion_scale")
  rng = np.random.default_rng(seed)
  max_attempts = max_attempts or count * 40
  times = np.arange(frames) / fps
  produced, failures = 0, {}
  for attempt in range(max_attempts):
    base = library.qpos[int(rng.integers(len(library.qpos)))].copy()
    amp = np.zeros(robot.model.nv)
    amp[robot.active_dofs] = rng.uniform(
      -motion_scale, motion_scale, len(robot.active_dofs)
    )
    phase = rng.uniform(0, 2 * np.pi, robot.model.nv)
    frequency = rng.uniform(0.15, 0.5, robot.model.nv)
    qpos = []
    for time in times:
      displacement = amp * (
        np.sin(2 * np.pi * frequency * time + phase) - np.sin(phase)
      )
      q = base.copy()
      mujoco.mj_integratePos(robot.model, q, displacement, 1.0)
      qpos.append(robot.project(q))
    qpos = np.asarray(qpos)
    # Make FK constraints explicit so the inverse-policy examples have goals.
    eef = np.asarray([robot.fk(q) for q in qpos])
    source = dict(
      qpos=qpos,
      eef_names=np.asarray(robot.eef_names),
      eef_poses=eef,
      time_s=times,
      pose_mode=np.asarray("absolute"),
      coordinate_frame=np.asarray("world"),
      quaternion_order=np.asarray("wxyz"),
    )
    try:
      checked = complete_trajectory(robot, source)
    except ValueError as error:
      key = str(error).split(":")[0]
      failures[key] = failures.get(key, 0) + 1
      continue
    ensemble = {}
    per_path = {
      "qpos",
      "qvel",
      "qacc",
      "eef_poses",
      "joint_pos",
      "root_pos_w",
      "root_quat_w",
      "position_error_m",
      "orientation_error_rad",
    }
    for key, value in checked.items():
      ensemble[key] = np.asarray(value)[None] if key in per_path else value
    info = json.loads(str(checked["metadata_json"].item()))
    info.update(
      source="validated_smooth_joint_synthesis",
      finite_search=True,
      source_id=f"synth-{seed}-{produced:06d}",
      generation_attempt=attempt,
      fps=float(fps),
      dt=1 / fps,
      generation_rejections=failures,
      dynamic_balance_certified=False,
    )
    ensemble["metadata_json"] = json_array(info)
    ensemble["interval_qvel"] = np.asarray(
      [[robot.difference(a, b) * fps for a, b in zip(qpos[:-1], qpos[1:], strict=True)]]
    )
    ensemble["path_cost"] = np.asarray(
      [float(np.sum(ensemble["interval_qvel"] ** 2) / fps)]
    )
    yield produced, ensemble
    produced += 1
    if produced == count:
      return
  raise ValueError(
    f"Only generated {produced}/{count} valid clips within {max_attempts} attempts; rejections={failures}"
  )
