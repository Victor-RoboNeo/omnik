"""Small real two-GPU build, publication, and verified resume."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from omnik.omni_ik.data.gd.build import build_gd_directory
from omnik.omni_ik.data.gd.config import GDConfig, make_robot
from omnik.omni_ik.data.gd.io import publish_results
from omnik.omni_ik.data.io import metadata, read_npz, save_npz


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two CUDA devices required")
def test_two_gpu_complete_paths_publish_and_resume(tmp_path):
  model = tmp_path / "dual.xml"
  model.write_text('''<mujoco><compiler angle="radian"/><worldbody><body>
    <joint name="waist" type="slide" axis="1 0 0" range="-1 1"/>
    <geom type="sphere" size=".01" mass="1"/>
    <body pos="0 .2 0"><joint name="left" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size=".01" mass="1"/><site name="left_tcp"/>
    </body><body pos="0 -.2 0"><joint name="right" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size=".01" mass="1"/><site name="right_tcp"/>
    </body></body></worldbody></mujoco>''')
  robot_path = tmp_path / "robot.json"
  robot_path.write_text(json.dumps(dict(model_path=str(model), collision_check=False,
    active_joints=["waist", "left", "right"], end_effectors={
      "left": {"site": "left_tcp"}, "right": {"site": "right_tcp"}})))
  robot = make_robot(robot_path)
  source, output = tmp_path / "source", tmp_path / "check/build_gd"
  for episode in range(6):
    qpos = np.repeat(robot.neutral[None], 8, axis=0)
    qpos[:, robot.active_qpos] += np.arange(8)[:, None] * [.001, .0002, -.0002]
    qpos *= 1 + episode / 20
    save_npz(source / f"{episode}.npz", dict(
      time_s=np.arange(8) / 30, eef_poses=np.asarray([robot.fk(q) for q in qpos]),
      eef_names=np.asarray(robot.eef_names), pose_mode=np.asarray("absolute"),
      coordinate_frame=np.asarray("world"), quaternion_order=np.asarray("wxyz")))
  config = replace(GDConfig(), devices=("cuda:0", "cuda:1"), slots=3,
    validation_workers=1, position_tolerance=.0001, orientation_tolerance=.001,
    max_velocity=.5, max_acceleration=5., acceleration_weight=.01)
  report = build_gd_directory(robot_path, source, output, config=config)
  assert report["status"] == "completed", report
  assert len(report["outputs"]) == 6 and not report["worker_errors"]
  assert {worker["device"] for worker in report["workers"]} == {"cuda:0", "cuda:1"}
  # Every spawned GPU must actually receive work, not merely initialize.
  assert {row["device"] for row in report["outputs"]} == {"cuda:0", "cuda:1"}
  published = publish_results(output / "summary.json", tmp_path / "joints")
  assert len(published["outputs"]) == 6
  for row in published["outputs"]:
    assert Path(row["output"]).parent == tmp_path / "joints"
    data = read_npz(row["output"])
    assert data["qpos"].shape == (1, 8, robot.model.nq)
    assert data["qvel"].shape == data["qacc"].shape == (1, 8, robot.model.nv)
    assert metadata(data)["final_validation_passed"]
    assert metadata(data)["shared_queue"]
  resumed = build_gd_directory(robot_path, source, output, config=config, resume=True)
  assert resumed["status"] == "completed" and len(resumed["outputs"]) == 6
  assert not resumed["workers"] and all(row["resumed"] for row in resumed["outputs"])
