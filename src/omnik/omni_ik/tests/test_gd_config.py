"""Fixed gripper couplings are compatible with unconstrained active-arm FK."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from omnik.omni_ik.data.gd.config import (
  GDConfig,
  load_config,
  make_robot,
  resolve_limits,
  validate_robot,
)


def model_config(tmp_path, *, equality="", tendon="", locked=None, neutral=None):
  bodies = []
  for index, name in enumerate(("left", "right", "finger1", "finger2")):
    bodies.append(f'''<body name="{name}_body" pos="0 {index * .3} 0">
      <joint name="{name}" type="slide" axis="1 0 0" range="-1 1"/>
      <geom type="sphere" size=".01" mass="1"/>
      <site name="{name}_site"/></body>''')
  model = tmp_path / "coupled.xml"
  model.write_text('<mujoco><compiler angle="radian"/><worldbody>'
                   + ''.join(bodies) + '</worldbody>'
                   + (f'<tendon>{tendon}</tendon>' if tendon else '')
                   + (f'<equality>{equality}</equality>' if equality else '')
                   + '</mujoco>')
  path = tmp_path / "robot.json"
  path.write_text(json.dumps(dict(
    model_path=model.name, active_joints=["left", "right"],
    end_effectors={"left": {"site": "left_site"}, "right": {"site": "right_site"}},
    collision_check=False,
    locked_joints=locked or {}, neutral_joints=neutral or {},
  )))
  return path


PAIR = '<joint name="finger_pair" joint1="finger1" joint2="finger2" polycoef="0 1 0 0 0"/>'
FIXED = '''<fixed name="gripper_drive" limited="true" range="-1 1">
  <joint joint="finger1" coef="1"/><joint joint="finger2" coef="1"/></fixed>'''


def test_frozen_gripper_joint_equalities_and_fixed_tendons_are_allowed(tmp_path):
  robot = make_robot(model_config(tmp_path, equality=PAIR, tendon=FIXED,
                                  locked={"finger1": .2, "finger2": .2}))
  assert robot.active_names == ["left", "right"]
  assert robot.gd_frozen_constraints == dict(joint_equalities=["finger_pair"],
                                            tendon_equalities=[], fixed_tendons=["gripper_drive"])
  np.testing.assert_allclose(robot.neutral[[robot.scalar["finger1"][1], robot.scalar["finger2"][1]]], [.2, .2])
  assert robot.valid(robot.neutral)[0]


@pytest.mark.parametrize("joint1,joint2", [("left", "finger1"), ("finger1", "right")])
def test_joint_equality_referencing_either_active_joint_is_rejected(tmp_path, joint1, joint2):
  eq = f'<joint name="unsafe_pair" joint1="{joint1}" joint2="{joint2}"/>'
  with pytest.raises(ValueError, match="active joint"):
    make_robot(model_config(tmp_path, equality=eq))


def test_fixed_tendon_referencing_active_joint_is_rejected(tmp_path):
  tendon = '<fixed name="unsafe_drive"><joint joint="left" coef="1"/></fixed>'
  with pytest.raises(ValueError, match="active joint"):
    make_robot(model_config(tmp_path, tendon=tendon))


def test_spatial_tendon_is_rejected_even_when_sites_belong_to_frozen_joints(tmp_path):
  tendon = '<spatial name="spatial_drive"><site site="finger1_site"/><site site="finger2_site"/></spatial>'
  with pytest.raises(ValueError, match="spatial or unsupported"):
    make_robot(model_config(tmp_path, tendon=tendon))


def test_body_equality_is_conservatively_rejected(tmp_path):
  equality = '<weld name="body_weld" body1="finger1_body" body2="finger2_body"/>'
  with pytest.raises(ValueError, match="unsupported body/spatial"):
    make_robot(model_config(tmp_path, equality=equality))


def test_unsatisfied_frozen_joint_equality_is_rejected_at_default(tmp_path):
  with pytest.raises(ValueError, match="not satisfied.*default"):
    make_robot(model_config(tmp_path, equality=PAIR,
                            locked={"finger1": .2, "finger2": 0.0}))


def test_frozen_fixed_tendon_default_range_is_validated(tmp_path):
  tendon = '''<fixed name="limited_drive" limited="true" range="-.1 .1">
    <joint joint="finger1" coef="1"/><joint joint="finger2" coef="1"/></fixed>'''
  with pytest.raises(ValueError, match="exceeds its default length range"):
    make_robot(model_config(tmp_path, tendon=tendon,
                            locked={"finger1": .2, "finger2": .2}))


def test_frozen_tendon_equality_between_fixed_tendons_is_allowed(tmp_path):
  tendon = '''<fixed name="drive1"><joint joint="finger1" coef="1"/></fixed>
    <fixed name="drive2"><joint joint="finger2" coef="1"/></fixed>'''
  equality = '<tendon name="fixed_pair" tendon1="drive1" tendon2="drive2"/>'
  robot = make_robot(model_config(tmp_path, tendon=tendon, equality=equality))
  assert robot.gd_frozen_constraints["tendon_equalities"] == ["fixed_pair"]


def test_default_joint_validity_is_preserved(tmp_path):
  with pytest.raises(ValueError, match="Invalid configured default pose"):
    make_robot(model_config(tmp_path, neutral={"left": 2.0}))


def test_cuda_graph_defaults_true_and_can_be_disabled_in_config(tmp_path):
  assert GDConfig().validate().cuda_graph is True
  config = tmp_path / "gd.json"
  config.write_text(json.dumps(dict(cuda_graph=False)))
  assert load_config(config).cuda_graph is False


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_cuda_graph_requires_an_actual_boolean(value):
  with pytest.raises(ValueError, match="cuda_graph must be boolean"):
    GDConfig(cuda_graph=value).validate()


def test_validate_robot_public_helper_preserves_existing_robot(tmp_path):
  robot = make_robot(model_config(tmp_path, equality=PAIR, tendon=FIXED))
  assert validate_robot(robot) is robot


@pytest.mark.parametrize("attribute,value,match", [
  ("active_ball_names", ["ball"], "scalar joints"),
  ("free_base", {}, "fixed base"),
  ("ranges", [[0, 0], [-1, 1]], "finite increasing"),
  ("active_dofs", [1, 0], "mappings are inconsistent"),
])
def test_validate_robot_rechecks_object_api_layout(tmp_path, attribute, value, match):
  robot = make_robot(model_config(tmp_path))
  setattr(robot, attribute, value)
  with pytest.raises(ValueError, match=match):
    validate_robot(robot)


@pytest.mark.parametrize("name", ["max_velocity", "max_acceleration", "acceleration_scale"])
@pytest.mark.parametrize("value", [True, [1, True]])
def test_boolean_values_are_not_physical_numeric_scales(name, value):
  with pytest.raises(ValueError, match="not booleans"):
    GDConfig(**{name: value}).validate()


def test_robot_config_boolean_rate_limit_is_rejected():
  robot = SimpleNamespace(model=SimpleNamespace(nv=2), active_dofs=np.array([0, 1]),
                          config=dict(velocity_limits=[1, True]))
  with pytest.raises(ValueError, match="not booleans"):
    resolve_limits(robot, GDConfig())
