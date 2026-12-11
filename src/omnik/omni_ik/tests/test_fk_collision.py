"""Collision adapter reference semantics and optional actual CUDA narrowphase."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from omnik.omni_ik.env.fk_collision import (
  _validate_collision_pair_coverage,
  make_collision_checker,
)


class _Robot:
  def __init__(self, enabled=True):
    self.model = SimpleNamespace(nv=2)
    self.neutral = np.array([0.4, 0.7])
    self.active_dofs = np.array([1])
    self.active_qpos = np.array([0])
    self.collision_check = enabled
    self.collision_clearance = 0.0
    self.penetration_tolerance = 0.0
    self.collision_pairs = np.array([[0, 1]])

  def valid(self, qpos):
    return bool(abs(qpos[0]) >= 0.1 and qpos[1] == 0.7), "geometry"

  def collision_distances(self, qpos, **kwargs):
    return np.array([abs(qpos[0]) - 0.1])


def _state(chart):
  # Chart index zero deliberately does not map to an active joint.
  values = torch.zeros((len(chart), 4))
  values[:, 0] = 99
  values[:, 1] = torch.as_tensor(chart)
  return values


def test_native_maps_chart_and_detects_endpoint_collision():
  checker = make_collision_checker(_Robot(), num_envs=2, device="cpu", edge_substeps=0)
  assert checker(_state([0.0, -0.4]), _state([0.0, 0.0])).tolist() == [True, False]
  assert checker.checked and not checker.continuous_certified


def test_native_interior_edge_sampling_detects_crossing():
  robot = _Robot()
  first, last = _state([0.0]), _state([-0.8])
  endpoints = make_collision_checker(robot, num_envs=1, device="cpu", edge_substeps=0)
  interior = make_collision_checker(robot, num_envs=1, device="cpu", edge_substeps=1)
  assert endpoints(last, first).item()
  assert not interior(last, first).item()


def test_native_positive_clearance_override():
  checker = make_collision_checker(_Robot(), num_envs=1, device="cpu", edge_substeps=0, margin=0.1)
  assert not checker(_state([-0.25]), _state([0.0])).item()


def test_disabled_checker_cannot_claim_checked_certificate():
  with pytest.raises(ValueError, match="collision_check=true"):
    make_collision_checker(_Robot(False), num_envs=1, device="cpu")


def test_nonfinite_state_fails_closed():
  checker = make_collision_checker(_Robot(), num_envs=1, device="cpu")
  bad = _state([float("nan")])
  assert not checker(bad, _state([0.0])).item()


def test_invalid_shape_and_sampling_budget_rejected():
  checker = make_collision_checker(_Robot(), num_envs=1, device="cpu")
  with pytest.raises(ValueError, match="shape"):
    checker(torch.zeros(1, 3), torch.zeros(1, 3))
  with pytest.raises(ValueError, match="edge_substeps"):
    make_collision_checker(_Robot(), num_envs=1, device="cpu", edge_substeps=-1)
  with pytest.raises(ValueError, match="requires device=cpu"):
    make_collision_checker(_Robot(), num_envs=1, device="cuda:0", backend="native")
  with pytest.raises(ValueError, match="requires a CUDA device"):
    make_collision_checker(_Robot(), num_envs=1, device="cpu", backend="gpu")


def test_gpu_workspace_rejected_before_any_device_allocation():
  robot = _Robot()
  robot.workspace = {"tool": [[-1, -1, -1], [1, 1, 1]]}
  with pytest.raises(ValueError, match="does not implement workspace_bounds"):
    make_collision_checker(robot, num_envs=1, device="cuda:0", backend="gpu")


def test_static_pair_coverage_accepts_dynamic_and_explicit_pairs():
  _validate_collision_pair_coverage(
    [[0, 1], [3, 2]], [[1, 0], [2, 3], [4, 5]],
    [[-1, -1], [7, -1], [-2, 0]])


def test_static_pair_coverage_rejects_omitted_and_sensor_only_pairs():
  with pytest.raises(ValueError, match="omits required collision pairs"):
    _validate_collision_pair_coverage([[0, 1]], [], [])
  with pytest.raises(ValueError, match="omits required collision pairs"):
    _validate_collision_pair_coverage([[0, 1]], [[0, 1]], [[-2, 0]])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="actual MuJoCo-Warp CUDA test")
def test_cuda_contacts_and_edge_check_match_native_geometry(tmp_path):
  from omnik.ik_gen import RobotModel

  xml = tmp_path / "collision.xml"
  xml.write_text('''<mujoco>
  <worldbody>
    <geom name="fixed" type="sphere" size="0.1"/>
    <body name="moving" pos="1 0 0">
      <joint name="slide" type="slide" axis="1 0 0" range="-2 1"/>
      <geom name="tool" type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>''')
  robot = RobotModel(dict(model_path=str(xml), active_joints=["slide"],
                         end_effectors={"tool": {"body": "moving"}},
                         collision_check=True))
  cuda = make_collision_checker(robot, num_envs=2, device="cuda:0", edge_substeps=1)
  native = make_collision_checker(robot, num_envs=2, device="cpu", edge_substeps=1)
  first = torch.zeros(2, 2)
  last = torch.tensor([[0.0, 0.0], [-2.0, 0.0]])
  expected = native(last, first)
  actual = cuda(last.cuda(), first.cuda())
  assert expected.tolist() == [True, False]
  assert torch.equal(actual.cpu(), expected)
