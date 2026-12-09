"""Canonical command execution, on-policy collection and replay contracts."""

import mujoco
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from omnik.omni_ik.env.execution import JointGoalExecutor
from omnik.omni_ik.runner.online_replay import BODY_FIELDS, IKPolicyCollector
from omnik.utils.ratio import Ratio
from omnik.omni_ik.policy.policy import TrajectoryPolicy
from omnik.omni_ik.world_model.world_model import VelocityDeltaRepresentation


def test_scalar_goal_execution_is_absolute_and_has_interval_velocity():
  execute = JointGoalExecutor(2, 1 / 30, [2, .5], [-1, .2])
  state = torch.tensor([[.3, -.7, 4., -5.]])
  action = torch.tensor([[2., -1.]], requires_grad=True)
  result = execute(state, action)
  torch.testing.assert_close(result[:, :2], torch.tensor([[3., -.3]]))
  torch.testing.assert_close(result[:, 2:], torch.tensor([[81., 12.]]))
  result[:, :2].sum().backward()
  torch.testing.assert_close(action.grad, torch.tensor([[2., .5]]))
  # Neither measured velocity nor a different dt changes the position goal.
  execute.dt *= 2
  other = execute(torch.tensor([[.3, -.7, -400., 900.]]), action)
  torch.testing.assert_close(other[:, :2], result[:, :2])
  torch.testing.assert_close(other[:, 2:], result[:, 2:] / 2)


@pytest.mark.parametrize("kind", ["ball", "free"])
def test_rotation_goals_match_mujoco_and_gencoord_velocity_transport(kind):
  joint = '<freejoint/>' if kind == 'free' else '<joint type="ball"/>'
  model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body>' + joint
    + '<geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
  )
  neutral = model.qpos0.copy()
  rotation_start = 3 if kind == "free" else 0
  neutral[-4:] = [np.cos(.3), 0., 0., np.sin(.3)]
  if kind == "free":
    neutral[:3] = [.4, -.2, .9]
  current_chart = np.linspace(-.3, .4, model.nv)
  goal_chart = np.linspace(.2, -.5, model.nv)
  # The two orientations use noncommuting axes, not just a scalar yaw.
  current_chart[rotation_start:] = [2.8, .3, -.1]
  goal_chart[rotation_start:] = [-2.9, -.2, .2]
  current, goal = neutral.copy(), neutral.copy()
  mujoco.mj_integratePos(model, current, current_chart, 1.)
  mujoco.mj_integratePos(model, goal, goal_chart, 1.)
  expected_chart, expected_velocity = np.empty(model.nv), np.empty(model.nv)
  mujoco.mj_differentiatePos(model, expected_chart, 1., neutral, goal)
  dt = 1 / 30
  mujoco.mj_differentiatePos(model, expected_velocity, dt, current, goal)
  old_velocity = np.linspace(.7, -1., model.nv)
  state = torch.tensor(np.r_[current_chart, old_velocity], dtype=torch.float64)[None]
  action = torch.tensor(goal_chart, dtype=torch.float64)[None]
  execute = JointGoalExecutor(model.nv, dt, [1.] * model.nv, [0.] * model.nv, [rotation_start])
  actual = execute(state, action)
  np.testing.assert_allclose(actual[0, :model.nv], expected_chart, atol=1e-12)
  np.testing.assert_allclose(actual[0, model.nv:], expected_velocity, atol=1e-11)
  representation = VelocityDeltaRepresentation(model.nv, dt, rotation_blocks=[rotation_start])
  prediction = torch.tensor(expected_velocity - old_velocity, dtype=torch.float64)[None]
  _, integrated = representation.apply_prediction(state[:, :0], state, prediction, dt)
  torch.testing.assert_close(integrated, actual, rtol=1e-11, atol=1e-11)



class _Actor(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self._task_names = ["motion", "trajectory"]
    self._slot_fractions = [.5, .5]

  def set_slot_mix(self, mixture):
    self._slot_fractions = [mixture[key] for key in self._task_names]


class _EEFTargetPolicy(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.actor = _Actor()

  def forward(self, observation):
    # Match original task slots, with EEF inputs independent of goal_motion.
    middle = len(observation) // 2
    return torch.cat([observation["goal_motion"][:middle, :1],
                      observation["goal_trajectory"][middle:, :1]], dim=0)


class _SlideKinematics:
  soft_joint_pos_limits = torch.tensor([[-torch.inf, torch.inf]])

  def body_state(self, state):
    zero = state[..., :1] * 0
    pos = torch.cat([state[..., :1], zero, zero + 1], -1)
    quat = torch.cat([zero + 1, zero, zero, zero], -1)
    vel = torch.cat([state[..., 1:], zero, zero], -1)
    root = torch.cat([pos, quat], -1)
    return root, pos[..., None, :], quat[..., None, :], vel[..., None, :], vel[..., None, :] * 0


def _collector(*, noise=0., policy=None):
  positions = torch.cat([torch.arange(12) * .001, 1 + torch.arange(12) * .001])
  states = torch.stack([positions, positions * 0 + .03], -1)
  next_states = states.clone()
  next_states[:, 0] += .001
  tensors = {"state": states, "next_state": next_states,
             "trajectory": next_states[:, None, :1],
             "trajectory_mask": torch.ones(24, 1)}
  windows = torch.tensor([list(range(offset + first, offset + first + 5))
                          for offset in (0, 12) for first in range(8)])
  kinematics = _SlideKinematics()
  cached = {name: TensorDict(dict(zip(BODY_FIELDS, kinematics.body_state(value), strict=True)),
                             batch_size=[len(states)])
            for name, value in tensors.items() if name in ("state", "next_state")}
  policy = _EEFTargetPolicy() if policy is None else policy
  return IKPolicyCollector(policy, JointGoalExecutor(1, 1 / 30, [1.], [0.]),
    kinematics, tensors, states[:, None], windows, cached,
    timeline=torch.arange(24),
    following=torch.tensor([*range(1, 12), -1, *range(13, 24), -1]),
    body_state=kinematics.body_state, num_envs=8, buffer_size=32, dt=1 / 30, action_noise=noise)


def test_one_control_frame_per_collection_and_causal_actor_replay():
  torch.manual_seed(4)
  collector = _collector()
  initial_state = collector.state.clone()
  fresh = collector.step()
  assert collector.replay.num_transitions == 1
  torch.testing.assert_close(fresh["state"], initial_state)
  torch.testing.assert_close(fresh["action"], fresh["trajectory"][:, 0])
  frames, history = collector.actor_frames(19, 1)
  assert history.shape == (19, 1, 2)
  torch.testing.assert_close(frames["state"], history[:, -1])
  assert set(frames.keys()) == {"state", "action", "prev_action", "motion_time", "terminated", "truncated", "actor_eligible"}


class _ChunkEEFTargetPolicy(_EEFTargetPolicy):
  action_chunk = 3

  def __init__(self):
    super().__init__()
    self.calls = 0

  def forward(self, observation):
    self.calls += 1
    first = observation["goal_motion"][:, :1]
    return first[:, None] + torch.arange(3, device=first.device)[None, :, None] * .001


def test_chunk_collection_consumes_future_goals_and_replay_stays_single_frame():
  policy = _ChunkEEFTargetPolicy()
  collector = _collector(policy=policy)
  collector.motion_time.zero_()
  collector.state = collector.tensors["state"][:1].repeat(8, 1)
  collector.history = collector.state[:, None].clone()
  collector.prev_action = collector._state_action(collector.state)
  for index in range(4):
    fresh = collector.step()
    torch.testing.assert_close(fresh["action"], fresh["reference_state"][:, :1])
    assert fresh["action"].shape == (8, 1)
    assert policy.calls == index // 3 + 1
  batch = collector.wm_batch(4, 2)
  assert batch["action"].shape == (4, 2, 1)


def test_chunk_collection_discards_queued_goals_when_an_episode_resets():
  policy = _ChunkEEFTargetPolicy()
  collector = _collector(policy=policy)
  collector.motion_time.zero_()
  collector.motion_time[0] = 11
  collector.state = collector.tensors["state"][collector.motion_time].clone()
  collector.history = collector.state[:, None].clone()
  collector.prev_action = collector._state_action(collector.state)
  collector.step()
  assert collector._chunk_position[0] == 3
  assert torch.equal(collector._chunk_position[1:], torch.ones(7, dtype=torch.long))
  fresh = collector.step()
  torch.testing.assert_close(fresh["action"], fresh["reference_state"][:, :1])
  assert policy.calls == 2


def test_original_ring_wm_samples_do_not_cross_resets_and_align_actions():
  torch.manual_seed(9)
  collector = _collector()
  for _ in range(24):
    collector.step()
  batch = collector.wm_batch(128, 4)
  assert batch.batch_size == torch.Size([128, 4])
  assert batch["sim_ctx"].shape == (128, 4, 0)
  # The WM must include the trajectory tails, which are ineligible actor starts.
  assert bool((batch["state"][..., 0].remainder(1.) > .008).any())
  frames, _ = collector.actor_frames(128, 1)
  assert bool(frames["actor_eligible"].all())
  assert bool((collector.actor_window_by_frame[frames["motion_time"]] >= 0).all())
  torch.testing.assert_close(batch["action"][:, :-1, 0], batch["state"][:, 1:, 0])
  torch.testing.assert_close(batch["state"][:, 1:, 1],
    (batch["state"][:, 1:, 0] - batch["state"][:, :-1, 0]) * 30,
    atol=1e-6, rtol=1e-5)


def test_original_return_sampler_bins_and_checkpoint_do_not_serialize_replay():
  collector = _collector()
  assert collector.sampler.bin_count == int(len(collector.timeline) // (.2 / collector.dt)) + 1
  for _ in range(20):
    collector.step()
  saved = collector.sampler_state_dict()
  assert set(saved) == {"value", "count", "effort", "reset_distribution"}
  restored = _collector()
  restored.load_sampler_state_dict(saved)
  assert restored.replay.num_transitions == 0
  for key in ("value", "count", "effort"):
    torch.testing.assert_close(getattr(restored.sampler, key), getattr(collector.sampler, key))
  torch.testing.assert_close(restored.reset_distribution, collector.reset_distribution)


def test_original_ratio_preserves_two_card_bones_update_to_collection_frequency():
  ratio = Ratio(2048 / 10 / 1024 / 8 * 16)
  events = [ratio(step) for step in range(1000)]
  assert sum(events) == 400
  assert all(value in (0, 1) for value in events)
