"""Tracking-reward kinematics must match independent MuJoCo poses and twists."""

import mujoco
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from omnik.ik_gen.kinematics import RobotModel, rotation
from omnik.omni_ik.data.data import kinematics_spec
from omnik.omni_ik.env.kinematics import DifferentiableKinematics


def _robot(tmp_path):
  model_path = tmp_path / "mixed.xml"
  model_path.write_text("""<mujoco><compiler angle="radian"/>
    <worldbody><body name="base" pos=".2 -.1 .8" euler=".1 -.2 .3">
      <freejoint name="root"/><geom type="sphere" size=".1" mass="1"/>
      <body name="shoulder" pos=".3 .1 .2" euler="-.2 .1 .3">
        <joint name="ball" type="ball" pos=".04 -.03 .02"/>
        <geom type="sphere" size=".1" mass="1"/>
        <body name="arm" pos=".2 .1 .3" euler=".1 -.2 -.1">
          <joint name="hinge" axis="1 2 3" pos=".03 .04 -.02" range="-2 2"/>
          <joint name="slide" type="slide" axis="2 -1 1" range="-.5 .5"/>
          <geom type="sphere" size=".1" mass="1"/>
          <body name="hand" pos=".2 -.1 .15" euler=".2 .3 -.1">
            <geom type="sphere" size=".05" mass=".1"/><site name="tcp"/>
          </body>
        </body>
      </body>
    </body></worldbody></mujoco>""")
  robot = RobotModel(
    {
      "model_path": str(model_path),
      "end_effectors": {"hand": {"site": "tcp"}},
      "collision_check": False,
    }
  )
  # Include rotations already present at the chart origin, not just rotations
  # from the chart itself. They do not commute with the sampled displacement.
  mujoco.mj_integratePos(
    robot.model, robot.neutral, np.linspace(-0.17, 0.23, robot.model.nv), 1
  )
  return robot


def _pose(robot, qpos, body_order):
  data = mujoco.MjData(robot.model)
  data.qpos[:] = qpos
  mujoco.mj_forward(robot.model, data)
  return data.xpos[list(body_order)].copy(), data.xquat[list(body_order)].copy()


def test_differentiable_body_poses_and_twists_match_mujoco(tmp_path):
  robot = _robot(tmp_path)
  fk = DifferentiableKinematics(kinematics_spec(robot)).double()
  rng = np.random.default_rng(14)
  for _ in range(4):
    chart = rng.uniform(-0.2, 0.2, robot.model.nv)
    velocity = rng.uniform(-0.5, 0.5, robot.model.nv)
    state = torch.tensor(np.r_[chart, velocity][None], dtype=torch.float64)
    aux, position, quaternion, linear, angular = fk.body_state(state)
    qpos = robot.neutral.copy()
    mujoco.mj_integratePos(robot.model, qpos, chart, 1)
    expected_position, expected_quaternion = _pose(robot, qpos, fk.body_order)
    np.testing.assert_allclose(position[0].numpy(), expected_position, atol=3e-7)
    np.testing.assert_allclose(
      rotation(quaternion[0].numpy()).as_matrix(),
      rotation(expected_quaternion).as_matrix(),
      atol=3e-7,
    )
    torch.testing.assert_close(aux, torch.cat([position[:, 0], quaternion[:, 0]], -1))

    # Differentiate body origins independently. mj_objectVelocity can report
    # COM-based velocity, which would not test the origin used by this reward.
    epsilon = 1e-6
    q_minus, q_plus = qpos.copy(), qpos.copy()
    mujoco.mj_integratePos(robot.model, q_minus, velocity, -epsilon)
    mujoco.mj_integratePos(robot.model, q_plus, velocity, epsilon)
    p_minus, quat_minus = _pose(robot, q_minus, fk.body_order)
    p_plus, quat_plus = _pose(robot, q_plus, fk.body_order)
    expected_linear = (p_plus - p_minus) / (2 * epsilon)
    expected_angular = (
      rotation(quat_plus) * rotation(quat_minus).inv()
    ).as_rotvec() / (2 * epsilon)
    np.testing.assert_allclose(linear[0].numpy(), expected_linear, atol=5e-7)
    np.testing.assert_allclose(angular[0].numpy(), expected_angular, atol=5e-7)


def test_body_pose_gradients_match_mujoco_finite_difference(tmp_path):
  robot = _robot(tmp_path)
  fk = DifferentiableKinematics(kinematics_spec(robot)).double()
  nv = robot.model.nv
  chart = np.linspace(-0.13, 0.21, nv)
  state = torch.tensor(np.r_[chart, np.zeros(nv)][None], requires_grad=True)
  _, positions, quaternions, _, _ = fk.body_state(state)
  axis = torch.tensor([0.3, -0.4, 0.5], dtype=torch.float64)
  # Point fixed in the final body tests both position and rotation gradients.
  quat = quaternions[:, -1]
  rotated = axis + 2 * (
    quat[..., :1] * torch.linalg.cross(quat[..., 1:], axis.expand(1, 3))
    + torch.linalg.cross(
      quat[..., 1:], torch.linalg.cross(quat[..., 1:], axis.expand(1, 3))
    )
  )
  (positions[:, -1] + rotated).sum().backward()

  def point_sum(displacement):
    qpos = robot.neutral.copy()
    mujoco.mj_integratePos(robot.model, qpos, displacement, 1)
    position, quaternion = _pose(robot, qpos, fk.body_order)
    turn = Rotation.from_quat(quaternion[-1, [1, 2, 3, 0]])
    return (position[-1] + turn.apply(axis.numpy())).sum()

  epsilon = 1e-6
  expected = np.empty(nv)
  for index in range(nv):
    offset = np.eye(nv)[index] * epsilon
    expected[index] = (point_sum(chart + offset) - point_sum(chart - offset)) / (
      2 * epsilon
    )
  assert torch.isfinite(state.grad).all()
  np.testing.assert_allclose(state.grad[0, :nv].numpy(), expected, atol=1e-6)
  torch.testing.assert_close(state.grad[0, nv:], torch.zeros(nv, dtype=torch.float64))


def test_configured_eef_sites_and_body_offsets_match_mujoco(tmp_path):
  source = tmp_path / "offset_tcp.xml"
  source.write_text("""<mujoco><compiler angle="radian"/>
    <worldbody><body name="arm" pos=".2 -.1 1" euler=".2 -.1 .3">
      <joint name="hinge" axis="1 2 3" pos=".02 -.03 .04" range="-2 2"/>
      <geom type="sphere" size=".1" mass="1"/>
      <site name="tcp" pos=".17 -.04 .08" euler="-.2 .1 .4"/>
    </body></worldbody></mujoco>""")
  robot = RobotModel({
    "model_path": str(source),
    "end_effectors": {
      "site_tool": {"site": "tcp"},
      "body_tool": {
        "body": "arm", "position": [-.03, .12, .07],
        "quaternion": [0.9238795325, 0., 0., 0.3826834324],
      },
    },
    "collision_check": False,
  })
  robot.neutral[:] = .23
  spec = kinematics_spec(robot)
  assert [item["name"] for item in spec["end_effectors"]] == robot.eef_names
  fk = DifferentiableKinematics(spec).double()
  for angle in [-.4, .0, .37]:
    state = torch.tensor([[angle, .1]], dtype=torch.float64, requires_grad=True)
    actual = fk.eef_poses(state)
    qpos = robot.neutral.copy()
    mujoco.mj_integratePos(robot.model, qpos, np.array([angle]), 1)
    expected = robot.fk(qpos)
    np.testing.assert_allclose(actual[0, :, :3].detach(), expected[:, :3], atol=1e-7)
    np.testing.assert_allclose(
      rotation(actual[0, :, 3:].detach().numpy()).as_matrix(),
      rotation(expected[:, 3:]).as_matrix(), atol=2e-7,
    )
    actual[..., :3].sum().backward()
    assert torch.isfinite(state.grad).all() and state.grad[0, 0].abs() > 1e-4


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_compiled_body_state_preserves_values_and_state_gradients(tmp_path, device):
  if device == "cuda" and not torch.cuda.is_available():
    pytest.skip("CUDA is required for the Inductor FK check")
  robot = _robot(tmp_path)
  fk = DifferentiableKinematics(kinematics_spec(robot)).to(device)
  # AOTAutograd on CPU checks complete graph capture and derivatives without
  # requiring a local C++ toolchain. CUDA exercises the production backend.
  compiled = torch.compile(
    fk.body_state, fullgraph=True,
    backend="inductor" if device == "cuda" else "aot_eager",
  )
  generator = torch.Generator(device=device).manual_seed(31)
  for leading_shape in [(3,), (2, 4)]:
    source = .2 * torch.randn(
      *leading_shape, 2 * robot.model.nv, generator=generator, device=device,
    )
    eager_input = source.detach().requires_grad_()
    compiled_input = source.detach().clone().requires_grad_()
    eager_outputs = fk.body_state(eager_input)
    compiled_outputs = compiled(compiled_input)
    for expected, actual in zip(eager_outputs, compiled_outputs):
      torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
    eager_loss = sum(value.square().sum() for value in eager_outputs)
    compiled_loss = sum(value.square().sum() for value in compiled_outputs)
    eager_loss.backward()
    compiled_loss.backward()
    assert torch.isfinite(compiled_input.grad).all()
    torch.testing.assert_close(
      compiled_input.grad, eager_input.grad, rtol=5e-5, atol=5e-6,
    )


def test_depth_batches_preserve_sibling_body_order_and_twists(tmp_path):
  source = tmp_path / "branches.xml"
  source.write_text('''<mujoco><compiler angle="radian"/>
    <worldbody><body name="base" pos=".2 -.1 .8">
      <freejoint name="root"/><geom type="sphere" size=".1" mass="1"/>
      <body name="left" pos=".3 .1 .2">
        <joint name="left_joint" type="hinge" axis="1 2 3" pos=".02 -.03 .04" range="-2 2"/>
        <geom type="sphere" size=".1" mass="1"/>
        <body name="tip" pos=".1 .2 .3"><site name="tcp"/></body>
      </body>
      <body name="fixed" pos=".2 .3 .1"><geom type="sphere" size=".1"/></body>
      <body name="right" pos="-.3 -.1 .2">
        <joint name="right_joint" type="slide" axis="2 -1 1" range="-.5 .5"/>
        <geom type="sphere" size=".1" mass="1"/>
      </body>
    </body></worldbody></mujoco>''')
  robot = RobotModel({"model_path": str(source),
    "end_effectors": {"hand": {"site": "tcp"}}, "collision_check": False})
  fk = DifferentiableKinematics(kinematics_spec(robot)).double()
  rng = np.random.default_rng(103)
  samples = rng.uniform(-.2, .2, size=(4, 2 * robot.model.nv))
  state = torch.tensor(samples, requires_grad=True)
  outputs = fk.body_state(state)
  for row, sample in enumerate(samples):
    chart, velocity = np.split(sample, 2)
    qpos = robot.neutral.copy()
    mujoco.mj_integratePos(robot.model, qpos, chart, 1)
    expected_position, expected_quat = _pose(robot, qpos, fk.body_order)
    np.testing.assert_allclose(outputs[1][row].detach(), expected_position, atol=3e-7)
    np.testing.assert_allclose(rotation(outputs[2][row].detach().numpy()).as_matrix(),
                               rotation(expected_quat).as_matrix(), atol=3e-7)
    epsilon = 1e-6
    minus, plus = qpos.copy(), qpos.copy()
    mujoco.mj_integratePos(robot.model, minus, velocity, -epsilon)
    mujoco.mj_integratePos(robot.model, plus, velocity, epsilon)
    p0, q0 = _pose(robot, minus, fk.body_order)
    p1, q1 = _pose(robot, plus, fk.body_order)
    np.testing.assert_allclose(outputs[3][row].detach(), (p1-p0)/(2*epsilon), atol=5e-7)
    angular = (rotation(q1)*rotation(q0).inv()).as_rotvec()/(2*epsilon)
    np.testing.assert_allclose(outputs[4][row].detach(), angular, atol=5e-7)
  sum(value.square().sum() for value in outputs).backward()
  assert torch.isfinite(state.grad).all()
