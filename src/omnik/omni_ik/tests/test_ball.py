"""Real-MuJoCo ball-joint sampling, cone limits, Jacobian and IK contracts."""

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from omnik.ik_gen.kinematics import RobotModel, rotation, wxyz
from omnik.omni_ik.data.search import resample_trajectory, search_trajectories


class BallTests(unittest.TestCase):
  def setUp(self):
    self.directory = tempfile.TemporaryDirectory()
    self.addCleanup(self.directory.cleanup)

  def robot(self, *, radius=0.6, native=0.9, neutral=None, active=True, extra=None):
    limit = (
      f'limited="true" range="0 {native}"' if native is not None else 'limited="false"'
    )
    keyframe = ""
    if neutral is not None:
      quaternion = wxyz(Rotation.from_rotvec(neutral))
      keyframe = (
        '<keyframe><key name="neutral" qpos="'
        + " ".join(map(str, quaternion))
        + '"/></keyframe>'
      )
    xml = f"""<mujoco><compiler angle="radian"/><worldbody>
      <body name="upper"><joint name="shoulder" type="ball" {limit}/>
      <geom type="capsule" fromto="0 0 0 0 0 .3" size=".04" mass="1"/>
      <site name="hand" pos="0 0 .4"/></body></worldbody>{keyframe}</mujoco>"""
    path = Path(self.directory.name) / "ball.xml"
    path.write_text(xml)
    config = dict(
      model_path=str(path),
      end_effectors={"hand": "hand"},
      collision_check=False,
      active_ball_joints=["shoulder"] if active else [],
    )
    if radius is not None:
      config["ball_joint_ranges"] = {"shoulder": radius}
    if neutral is not None:
      config["keyframe"] = "neutral"
    if extra:
      config.update(extra)
    return RobotModel(config)

  def test_pure_ball_model_samples_three_rotvec_coordinates_not_four_scalars(self):
    robot = self.robot()
    self.assertEqual((robot.model.nq, robot.model.nv), (4, 3))
    self.assertEqual(robot.sample_dimension, 3)
    self.assertEqual(robot.scalar, {})
    np.testing.assert_array_equal(robot.active_dofs, [0, 1, 2])
    unit = np.array([[0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    sampled = robot.sample(unit)
    np.testing.assert_allclose(sampled[0], robot.neutral)
    np.testing.assert_allclose(np.linalg.norm(sampled, axis=-1), 1)
    np.testing.assert_allclose(rotation(sampled[1:]).magnitude(), 0.6)
    expected = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]) * (0.6 / np.sqrt(3))
    np.testing.assert_allclose(rotation(sampled[1:]).as_rotvec(), expected)
    for q in sampled:
      self.assertTrue(robot.valid(q)[0])

  def test_projection_respects_relative_cone_and_quaternion_sign(self):
    robot = self.robot(radius=0.4, native=1.2)
    proposal = wxyz(Rotation.from_rotvec([0.8, 0.2, -0.1]))
    self.assertFalse(robot.valid(proposal)[0])
    projected = robot.project(proposal)
    self.assertTrue(robot.valid(projected)[0])
    self.assertAlmostEqual(rotation(projected).magnitude(), 0.4)
    np.testing.assert_allclose(
      robot.difference(projected, robot.project(-proposal)), 0, atol=1e-12
    )
    np.testing.assert_allclose(
      robot.difference(projected, robot.project(projected)), 0, atol=1e-12
    )
    self.assertEqual(robot.valid(projected * 2)[1], "invalid_joint_quaternion")

  def test_native_absolute_cone_is_checked_and_projected_about_nonidentity_neutral(
    self,
  ):
    robot = self.robot(radius=0.6, native=0.8, neutral=[0.5, 0.0, 0.0])
    proposal = wxyz(Rotation.from_rotvec([1.1, 0.0, 0.0]))
    self.assertEqual(robot.valid(proposal)[1], "native_ball_joint_limit")
    projected = robot.project(proposal)
    self.assertTrue(robot.valid(projected)[0])
    self.assertAlmostEqual(rotation(projected).magnitude(), 0.8, places=9)
    self.assertLessEqual(
      (rotation(robot.neutral).inv() * rotation(projected)).magnitude(), 0.6 + 1e-10
    )
    sampled = robot.sample(np.random.default_rng(4).random((100, 3)))
    self.assertTrue(np.all(rotation(sampled).magnitude() <= 0.8 + 1e-9))
    for q in sampled:
      self.assertTrue(robot.valid(q)[0])

  def test_random_nonidentity_neutral_local_rotvec_radius_is_respected(self):
    robot = self.robot(radius=0.3, native=1.5, neutral=[0.3, -0.2, 0.1])
    sampled = robot.sample(np.random.default_rng(9).random((120, 3)))
    relative = rotation(robot.neutral).inv() * rotation(sampled)
    self.assertTrue(np.all(relative.magnitude() <= 0.3 + 1e-12))
    for q in sampled:
      np.testing.assert_allclose(robot.difference(q, robot.project(q)), 0, atol=1e-10)

  def test_ball_jacobian_matches_manifold_finite_differences(self):
    robot = self.robot()
    q = wxyz(Rotation.from_rotvec([0.15, -0.1, 0.08]))
    jacobian = robot.jacobian(q)[0]
    eps = 1e-6
    numerical = np.empty((6, robot.model.nv))
    for dof in range(robot.model.nv):
      velocity = np.zeros(robot.model.nv)
      velocity[dof] = eps
      plus, minus = q.copy(), q.copy()
      mujoco.mj_integratePos(robot.model, plus, velocity, 1.0)
      mujoco.mj_integratePos(robot.model, minus, velocity, -1.0)
      pose_plus, pose_minus = robot.fk(plus)[0], robot.fk(minus)[0]
      numerical[:3, dof] = (pose_plus[:3] - pose_minus[:3]) / (2 * eps)
      numerical[3:, dof] = (
        rotation(pose_plus[3:]) * rotation(pose_minus[3:]).inv()
      ).as_rotvec() / (2 * eps)
    np.testing.assert_allclose(jacobian, numerical, rtol=1e-5, atol=1e-7)

  def test_local_ik_moves_ball_joint_to_target_pose(self):
    robot = self.robot()
    desired = wxyz(Rotation.from_rotvec([0.22, -0.18, 0.1]))
    target = robot.fk(desired)
    solved, info = robot.refine(
      robot.neutral,
      target,
      np.array([True]),
      np.array([True]),
      position_tolerance=1e-5,
      orientation_tolerance=1e-5,
    )
    self.assertTrue(info["success"], info)
    self.assertTrue(robot.valid(solved)[0])
    np.testing.assert_allclose(robot.fk(solved)[:, :3], target[:, :3], atol=1e-5)
    self.assertLess((rotation(solved) * rotation(desired).inv()).magnitude(), 1e-5)

  def test_resampling_and_rates_use_three_angular_dofs_for_four_quaternion_values(self):
    robot = self.robot()
    q = np.stack([robot.neutral, wxyz(Rotation.from_rotvec([0.0, 0.0, 0.2]))])
    sampled = resample_trajectory(robot, dict(qpos=q, time_s=[0.0, 2 / 30]))
    result = search_trajectories(robot, sampled, top_k=1)
    self.assertEqual(result["qpos"].shape, (1, 3, 4))
    self.assertEqual(result["qvel"].shape, (1, 3, 3))
    np.testing.assert_allclose(
      result["interval_qvel"][0], [[0, 0, 3.0]] * 2, atol=1e-10
    )
    np.testing.assert_allclose(result["qacc"], 0, atol=1e-10)

  def test_active_unlimited_ball_requires_explicit_radius_and_validates_limits(self):
    with self.assertRaisesRegex(ValueError, "explicit ball_joint_ranges"):
      self.robot(radius=None, native=None)
    self.assertTrue(self.robot(radius=0.5, native=None).valid([1.0, 0.0, 0.0, 0.0])[0])
    for radius in [0.0, -0.1, np.nan, 1.0, np.pi + 0.1, [0.0, 0.5]]:
      with self.subTest(radius=radius), self.assertRaises(ValueError):
        self.robot(radius=radius, native=0.9)
    with self.assertRaisesRegex(ValueError, "native cone"):
      self.robot(radius=0.4, native=0.5, neutral=[0.6, 0.0, 0.0])

  def test_ball_is_inactive_by_default_and_can_coexist_with_scalar_joint(self):
    path = Path(self.directory.name) / "mixed.xml"
    path.write_text("""<mujoco><compiler angle="radian"/><worldbody><body>
      <joint name="slide" type="slide" range="-1 1"/>
      <geom type="sphere" size=".1" mass="1"/><body><joint name="ball" type="ball" range="0 1"/>
      <geom type="sphere" size=".05" mass="1"/><site name="eef" pos="0 0 .2"/>
      </body></body></worldbody></mujoco>""")
    config = dict(
      model_path=str(path), end_effectors={"eef": "eef"}, collision_check=False
    )
    fixed = RobotModel(config)
    self.assertEqual(fixed.sample_dimension, 1)
    np.testing.assert_allclose(
      fixed.sample(np.array([[0.1], [0.9]]))[:, 1:], [[1, 0, 0, 0]] * 2
    )
    active = RobotModel(
      dict(config, active_ball_joints=["ball"], ball_joint_ranges={"ball": 0.5})
    )
    self.assertEqual(active.sample_dimension, 4)
    np.testing.assert_array_equal(active.active_dofs, [0, 1, 2, 3])
    self.assertTrue(active.valid(active.sample(np.array([[0.6, 0.2, 0.7, 0.8]]))[0])[0])

  def test_ball_and_planar_free_root_use_separate_sampling_and_velocity_coordinates(
    self,
  ):
    path = Path(self.directory.name) / "root_ball.xml"
    path.write_text("""<mujoco><compiler angle="radian"/><worldbody><body>
      <freejoint name="root"/><geom type="sphere" size=".1" mass="1"/>
      <body pos="0 0 .2"><joint name="ball" type="ball" range="0 1"/>
      <geom type="sphere" size=".05" mass=".1"/><site name="eef" pos="0 0 .2"/>
      </body></body></worldbody></mujoco>""")
    robot = RobotModel(
      dict(
        model_path=str(path),
        end_effectors={"eef": "eef"},
        active_ball_joints=["ball"],
        ball_joint_ranges={"ball": 0.5},
        collision_check=False,
        free_base=dict(
          joint="root",
          position_lower=[-0.2, -0.3, 0.0],
          position_upper=[0.2, 0.3, 0.0],
          yaw_range=[-0.3, 0.3],
        ),
      )
    )
    self.assertEqual(
      (robot.model.nq, robot.model.nv, robot.sample_dimension), (11, 9, 6)
    )
    np.testing.assert_array_equal(robot.active_dofs, [6, 7, 8, 0, 1, 5])
    sampled = robot.sample(np.random.default_rng(3).random((30, 6)))
    for q in sampled:
      self.assertTrue(robot.valid(q)[0])
      np.testing.assert_allclose(robot.difference(q, robot.project(q)), 0, atol=1e-10)


if __name__ == "__main__":
  unittest.main()
