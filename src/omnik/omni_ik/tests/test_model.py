"""Native MuJoCo checks for URDF normalization and model identity."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from omnik.ik_gen.kinematics import RobotModel
from omnik.omni_ik.data.model import prepare_model


def _urdf(path, *, kind="revolute", mesh=None, mimic=False):
  limit = (
    ""
    if kind == "continuous"
    else '<limit lower="-0.7" upper="0.7" effort="10" velocity="2"/>'
  )
  geometry = f'<mesh filename="{mesh}"/>' if mesh else '<box size="0.1 0.1 0.1"/>'
  path.write_text(f'''<robot name="test_robot">
  <link name="base">
    <inertial><mass value="1"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
    <visual><geometry>{geometry}</geometry></visual>
  </link>
  <link name="arm">
    <inertial><mass value="1"/><inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <joint name="shoulder" type="{kind}">
    <parent link="base"/><child link="arm"/><origin xyz="0.2 0 0"/>
    <axis xyz="0 0 1"/>{limit}
    {'<mimic joint="other"/>' if mimic else ""}
  </joint>
  <link name="tool"/>
  <joint name="tool_fixed" type="fixed"><parent link="arm"/><child link="tool"/><origin xyz="0.4 0 0"/></joint>
</robot>''')
  return path


def _mjcf(path, *, limited=True, ball=False):
  attributes = (
    'type="ball"'
    if ball
    else ('range="-0.7 0.7" limited="true"' if limited else 'limited="false"')
  )
  path.write_text(f"""<mujoco model="test">
  <compiler angle="radian"/>
  <worldbody><body name="arm" pos="0 0 1">
    <joint name="shoulder" {attributes}/><geom type="box" size="0.1 0.1 0.1"/>
    <body name="tool" pos="0.4 0 0"><site name="tcp"/></body>
  </body></worldbody>
</mujoco>""")
  return path


def _obj(path):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(
    "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
  )
  return path


def test_urdf_keeps_fixed_link_names_and_fk(tmp_path):
  source = _urdf(tmp_path / "robot.urdf")
  before = source.read_bytes()
  config = prepare_model(source, tmp_path / "prepared", collision_check=False)
  robot = RobotModel(config)
  assert source.read_bytes() == before
  assert robot.eef_names == ["tool"]
  assert mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, "tool") >= 0
  q = robot.neutral.copy()
  q[robot.scalar["shoulder"][1]] = 0.5
  np.testing.assert_allclose(
    robot.fk(q)[0, :3], [0.2 + 0.4 * np.cos(0.5), 0.4 * np.sin(0.5), 0], atol=1e-7
  )
  manifest = json.loads(config.with_name("manifest.json").read_text())
  assert manifest["model_fingerprint"] == robot.fingerprint
  assert manifest["nq"] == manifest["nv"] == 1
  assert manifest["joints"][0]["unit"] == "rad"
  assert manifest["joints"][0]["parent_body"] == "base"


@pytest.mark.parametrize("uri", ["meshes/tetra.obj", "package://demo/meshes/tetra.obj"])
def test_urdf_mesh_resolves_from_source_or_explicit_package(tmp_path, monkeypatch, uri):
  source_dir = tmp_path / "source"
  source_dir.mkdir()
  mesh = _obj(source_dir / "meshes" / "tetra.obj")
  source = _urdf(source_dir / "robot.urdf", mesh=uri)
  elsewhere = tmp_path / "elsewhere"
  elsewhere.mkdir()
  monkeypatch.chdir(elsewhere)
  config = prepare_model(
    source,
    tmp_path / "prepared",
    package_map={"demo": source_dir},
    collision_check=False,
  )
  assert RobotModel(config).model.nmesh == 1
  manifest = json.loads(config.with_name("manifest.json").read_text())
  assert manifest["asset_paths"] == [str(mesh)]


def test_unmapped_package_uri_is_an_explicit_error(tmp_path):
  source = _urdf(tmp_path / "robot.urdf", mesh="package://unknown/mesh.obj")
  with pytest.raises(ValueError, match="requires package_map"):
    prepare_model(source, tmp_path / "prepared")
  assert not (tmp_path / "prepared" / "config.json").exists()


@pytest.mark.parametrize("kind", ["floating", "planar"])
def test_urdf_unsupported_joint_is_not_silently_removed(tmp_path, kind):
  source = _urdf(tmp_path / "robot.urdf", kind=kind)
  with pytest.raises(ValueError, match="unsupported type"):
    prepare_model(source, tmp_path / "prepared")


def test_urdf_mimic_rejected(tmp_path):
  source = _urdf(tmp_path / "robot.urdf", mimic=True)
  with pytest.raises(ValueError, match="mimic joint"):
    prepare_model(source, tmp_path / "prepared")


def test_unlimited_joint_requires_finite_bounds(tmp_path):
  source = _urdf(tmp_path / "robot.urdf", kind="continuous")
  with pytest.raises(ValueError, match="requires finite joint_ranges"):
    prepare_model(source, tmp_path / "without_bounds")
  config = prepare_model(
    source,
    tmp_path / "with_bounds",
    joint_ranges={"shoulder": [-1.0, 1.0]},
    collision_check=False,
  )
  np.testing.assert_allclose(RobotModel(config).ranges, [[-1.0, 1.0]])


def test_prismatic_joint_units(tmp_path):
  source = _urdf(tmp_path / "robot.urdf", kind="prismatic")
  config = prepare_model(source, tmp_path / "prepared", collision_check=False)
  manifest = json.loads(config.with_name("manifest.json").read_text())
  assert manifest["joints"][0]["type"] == "slide"
  assert manifest["joints"][0]["unit"] == "m"


def test_mjcf_keeps_original_path_and_explicit_eef(tmp_path):
  source = _mjcf(tmp_path / "robot.xml")
  config = prepare_model(
    source,
    tmp_path / "prepared",
    end_effectors={"wrist": {"site": "tcp"}},
    collision_check=False,
  )
  assert Path(json.loads(config.read_text())["model_path"]) == source
  assert not config.with_name("model.xml").exists()
  assert RobotModel(config).eef_names == ["wrist"]


def test_mjcf_ball_joint_prepared_with_explicit_bounds(tmp_path):
  source = _mjcf(tmp_path / "robot.xml", ball=True)
  config = prepare_model(
    source, tmp_path / "prepared", ball_joint_ranges={"shoulder": 0.8}
  )
  robot = RobotModel(config)
  assert robot.active_ball_names == ["shoulder"]
  assert robot.model.nq == 4 and robot.model.nv == 3


def test_output_refuses_overwrite_and_leaves_source_intact(tmp_path):
  source = _mjcf(tmp_path / "robot.xml")
  before = source.read_bytes()
  config = prepare_model(source, tmp_path / "prepared", collision_check=False)
  with pytest.raises(FileExistsError, match="Refusing to overwrite"):
    prepare_model(source, tmp_path / "prepared", collision_check=False)
  assert (
    prepare_model(source, tmp_path / "prepared", collision_check=False, force=True)
    == config
  )
  assert source.read_bytes() == before
