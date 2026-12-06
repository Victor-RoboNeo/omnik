"""Velocity-delta integration must preserve manifolds and action gradients."""

import mujoco
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from omnik.omni_ik.world_model.world_model import (
  VelocityDeltaRepresentation,
  build_world_model,
)


def test_scalar_velocity_delta_integrates_with_original_substep_coefficient():
  representation = VelocityDeltaRepresentation(2, 1 / 30, substep_coeff=0.6)
  state = torch.tensor([[0.3, -0.2, 0.4, -0.7]], dtype=torch.float64)
  delta = torch.tensor([[0.12, -0.18]], dtype=torch.float64)
  aux = state.new_empty((1, 0))
  following_aux, following = representation.apply_prediction(aux, state, delta, 1 / 30)
  assert following_aux is aux
  assert representation.rep_state_dim == 4
  assert representation.prediction_dim == 2
  torch.testing.assert_close(following[:, 2:], state[:, 2:] + delta)
  torch.testing.assert_close(
    following[:, :2], state[:, :2] + (state[:, 2:] + 0.6 * delta) / 30
  )


def _mixed_model():
  return mujoco.MjModel.from_xml_string("""<mujoco><compiler angle="radian"/>
    <worldbody><body><freejoint name="root"/>
      <geom type="sphere" size=".1" mass="1"/>
      <body pos="0 0 .3"><joint name="shoulder" type="ball"/>
        <geom type="sphere" size=".1" mass="1"/>
        <body pos="0 0 .3"><joint name="wrist" type="hinge"/>
          <geom type="sphere" size=".1" mass="1"/>
        </body>
      </body>
    </body></worldbody></mujoco>""")


def test_free_and_ball_chart_integration_matches_mujoco_noncommuting_rotations():
  model = _mixed_model()
  nv = model.nv
  neutral = model.qpos0.copy()
  # Use a nonidentity neutral so this also checks chart, rather than absolute,
  # rotations. MuJoCo integrates angular velocity in the local joint frame.
  neutral_delta = np.array([0.3, -0.2, 0.4, 0.2, -0.1, 0.3, -0.2, 0.1, 0.25, 0.1])
  mujoco.mj_integratePos(model, neutral, neutral_delta, 1)
  chart = np.array([0.1, 0.2, -0.3, 0.4, 0.2, -0.1, -0.2, 0.3, 0.4, -0.2])
  velocity = np.array([0.4, -0.1, 0.2, -0.3, 0.7, 0.2, 0.6, -0.1, 0.3, 0.8])
  delta = np.array([-0.1, 0.2, 0.3, 0.2, -0.1, 0.4, -0.2, 0.5, -0.1, 0.2])
  dt, coefficient = 1 / 30, 0.6
  current_qpos = neutral.copy()
  mujoco.mj_integratePos(model, current_qpos, chart, 1)
  next_qpos = current_qpos.copy()
  mujoco.mj_integratePos(model, next_qpos, velocity + coefficient * delta, dt)
  expected_chart = np.zeros(nv)
  mujoco.mj_differentiatePos(model, expected_chart, 1, neutral, next_qpos)
  representation = VelocityDeltaRepresentation(
    nv, dt, substep_coeff=coefficient, rotation_blocks=(3, 6)
  )
  state = torch.tensor(np.r_[chart, velocity][None], dtype=torch.float64)
  _, following = representation.apply_prediction(
    state.new_empty((1, 0)), state, torch.tensor(delta[None]), dt
  )
  np.testing.assert_allclose(following[0, :nv].numpy(), expected_chart, atol=1e-10)
  expected_velocity = velocity + delta
  pose_step = (velocity + coefficient * delta) * dt
  for first in (3, 6):
    block = slice(first, first + 3)
    expected_velocity[block] = (
      Rotation.from_rotvec(pose_step[block]).inv().apply(expected_velocity[block])
    )
  np.testing.assert_allclose(following[0, nv:].numpy(), expected_velocity, atol=1e-12)
  # A plain sum of rotation vectors gives a different orientation.
  naive_chart = chart + (velocity + coefficient * delta) * dt
  assert np.linalg.norm(expected_chart[3:9] - naive_chart[3:9]) > 1e-4


@pytest.mark.parametrize("zero", [False, True])
def test_rotation_integration_has_correct_gradients_at_zero_and_nonzero(zero):
  representation = VelocityDeltaRepresentation(3, 1 / 30, rotation_blocks=(0,))
  if zero:
    state = torch.zeros(1, 6, dtype=torch.float64, requires_grad=True)
    delta = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
  else:
    state = torch.tensor(
      [[0.4, -0.2, 0.3, 0.1, 0.4, -0.2]], dtype=torch.float64, requires_grad=True
    )
    delta = torch.tensor([[0.3, -0.1, 0.2]], dtype=torch.float64, requires_grad=True)

  def integrate(current, dv):
    return representation.apply_prediction(
      current.new_empty((1, 0)), current, dv, 1 / 30
    )[1]

  assert torch.autograd.gradcheck(integrate, (state, delta), eps=1e-6, atol=1e-5)


def test_dynamics_network_predicts_only_nv_velocity_deltas():
  model = build_world_model(
    dict(
      nv=3,
      dt=1 / 30,
      token_dim=0,
      action_dim=3,
      kind="kinematic_prior",
      action_input_kind="planned_joint_position_goal",
      hidden_dims=[8],
      dof_schema=[
        {"joint": "shoulder", "joint_type": "ball", "local_dof": i, "dof_index": i}
        for i in range(3)
      ],
    )
  )
  assert model.mlp[-1].out_features == 3
  assert model.mlp[0].in_features == 9  # six state + three action channels
  assert model.omniik_spec["prediction"] == "generalized_velocity_delta"
  assert model.omniik_spec["prediction_dim"] == 3
