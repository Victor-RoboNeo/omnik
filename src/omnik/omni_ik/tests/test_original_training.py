"""Exercise the actual SuperMimic learners and their temporal gradients."""

from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict
from torch import nn

from omnik.learners.policy_learner import BpttPolicyLearner, BpttPolicyLearnerCfg
from omnik.learners.wm_learner import WorldModelLearner
from omnik.omni_ik.env.rollout_env import IKTrajectoryWorldModelEnv
from omnik.omni_ik.runner.sequences import transition_windows
from omnik.omni_ik.world_model.world_model import VelocityDeltaRepresentation


def _branches():
  source, candidates, indices, states, following = [], [], [], [], []
  for clip in range(2):
    for candidate in range(2):
      for frame in range(5):
        offset = clip * 100 + candidate * 10
        source.append(f"source-{clip}")
        candidates.append(candidate)
        indices.append(frame)
        states.append([offset + frame, 0.0])
        following.append([offset + frame + 1, 0.0])
  return dict(
    clip_id=np.asarray(source),
    candidate_id=np.asarray(candidates),
    transition_index=np.asarray(indices),
    state=np.asarray(states, np.float32),
    next_state=np.asarray(following, np.float32),
  )


def test_sequence_windows_preserve_source_candidate_and_missing_frame_boundaries():
  data = _branches()
  # The input row order is deliberately unrelated to trajectory order.
  rows = np.random.default_rng(5).permutation(len(data["state"]))
  windows = transition_windows(data, rows, 3)
  assert windows.shape == (12, 3)
  for window in windows:
    assert len(set(data["clip_id"][window])) == 1
    assert len(set(data["candidate_id"][window])) == 1
    np.testing.assert_array_equal(np.diff(data["transition_index"][window]), [1, 1])
    np.testing.assert_array_equal(
      data["next_state"][window[:-1]], data["state"][window[1:]]
    )
  # Removing a transition may split a trajectory; it must not be bridged.
  windows = transition_windows(data, np.setdiff1d(rows, [2]), 2)
  assert not any(1 in window and 3 in window for window in windows)
  assert all(2 not in window for window in windows)


class _KnownDynamics(nn.Module):
  def __init__(self):
    super().__init__()
    self.contexts = []

  def forward(self, state, action, aux, context):
    self.contexts.append(context.detach().clone())
    velocity = state[..., 1:] + action
    if context.shape[-1]:
      velocity = velocity + context
    return aux, torch.cat([state[..., :1] + velocity, velocity], dim=-1)


def test_original_wm_rollout_is_autoregressive_uses_fixed_context_and_keeps_early_gradient():
  learner = WorldModelLearner.__new__(WorldModelLearner)
  learner.dynamics = _KnownDynamics()
  actions = torch.ones(1, 4, 1, requires_grad=True)
  contexts = torch.tensor([[1.0]])
  states, _ = learner._rollout(torch.zeros(1, 2), actions, torch.empty(1, 0), contexts)
  torch.testing.assert_close(
    states, torch.tensor([[[2.0, 2.0], [6.0, 4.0], [12.0, 6.0]]])
  )
  torch.testing.assert_close(
    torch.stack(learner.dynamics.contexts, 1), contexts[:, None].expand(-1, 3, -1)
  )
  states[:, -1, :1].sum().backward()
  torch.testing.assert_close(actions.grad[0, :, 0], torch.tensor([3.0, 2.0, 1.0, 0.0]))


class _StepActions(nn.Module):
  def __init__(self):
    super().__init__()
    self.commands = nn.Parameter(torch.zeros(3))

  def forward(self, observation):
    return self.commands[observation["step"][:, 0].long(), None]


class _SlideKinematics(nn.Module):
  """One body moving along x, isolating rollout sequencing from robot FK."""

  def __init__(self):
    super().__init__()
    self.register_buffer(
      "soft_joint_pos_limits", torch.tensor([[-torch.inf, torch.inf]])
    )

  def body_state(self, state):
    zero = state[..., :1] * 0
    position = torch.cat([state[..., :1], zero, zero + 1], -1)
    quaternion = torch.cat([zero + 1, zero, zero, zero], -1)
    linear = torch.cat([state[..., 1:], zero, zero], -1)
    angular = torch.cat([zero, zero, zero], -1)
    root = torch.cat([position, quaternion], -1)
    return root, *(
      value.unsqueeze(-2) for value in [position, quaternion, linear, angular]
    )


def test_trajectory_env_advances_eef_previews_without_answers_and_keeps_gradients():
  dynamics = _KnownDynamics()
  environment = IKTrajectoryWorldModelEnv(
    dynamics, VelocityDeltaRepresentation(1, 1.0), _SlideKinematics()
  )
  trajectories = torch.tensor(
    [[[[11.0], [22.0]], [[22.0], [44.0]], [[44.0], [999.0]], [[88.0], [999.0]]]]
  )
  trajectory_masks = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [1.0, 0.0]]])
  reference_state = torch.tensor(
    [[[0.0, 0.0], [10.0, 1.0], [20.0, 2.0], [30.0, 3.0], [40.0, 4.0]]]
  )
  reference_bodies = TensorDict(dict(zip(
    ("root", "pos", "quat", "linvel", "angvel"),
    environment.kinematics.body_state(reference_state),
  )), batch_size=[1, 5])
  observation = environment.reset(
    TensorDict(
      {
        "state": torch.zeros(1, 2),
        "history": torch.zeros(1, 2, 2),
        "reference_state": reference_state,
        "reference_bodies": reference_bodies,
        "trajectory": trajectories,
        "trajectory_mask": trajectory_masks,
        "prev_action": torch.zeros(1, 1),
      },
      batch_size=[1],
    )
  )
  torch.testing.assert_close(
    observation["goal_trajectory"],
    torch.tensor([[11.0, 22.0, 1.0, 1.0, 0.0, 0.0]]),
  )
  torch.testing.assert_close(observation["critic"], torch.tensor([[0.0, 0.0, 10.0, 1.0]]))
  assert not hasattr(environment, "token_context")
  actions = torch.ones(1, 3, 1, requires_grad=True)
  expected_states = [
    torch.tensor([[1.0, 1.0]]),
    torch.tensor([[3.0, 2.0]]),
    torch.tensor([[6.0, 3.0]]),
  ]
  for frame in range(3):
    observation, reward, done = environment.step(actions[:, frame])
    assert torch.isfinite(reward).all() and torch.isfinite(done).all()
    torch.testing.assert_close(environment.rep_state, expected_states[frame])
    if frame < 2:
      torch.testing.assert_close(
        observation["goal_motion"], environment.reference_state[:, frame + 2]
      )
      torch.testing.assert_close(
        observation["goal_trajectory"][:, :2],
        (
          trajectories[:, frame + 1]
          * trajectory_masks[:, frame + 1, :, None]
        ).flatten(start_dim=1),
      )
    torch.testing.assert_close(observation["goal_trajectory"][:, -2:], expected_states[frame])
  torch.testing.assert_close(
    observation["history"], torch.stack(expected_states[1:], dim=1)
  )
  assert torch.stack(dynamics.contexts, 1).shape == (1, 3, 0)
  # The extra terminal target is not executed. It conditions the critic's
  # continuation value, and the unavailable 999 preview entry stays masked.
  torch.testing.assert_close(
    observation["goal_trajectory"],
    torch.tensor([[88.0, 0.0, 1.0, 0.0, 6.0, 3.0]]),
  )
  torch.testing.assert_close(observation["goal_motion"], torch.tensor([[40.0, 4.0]]))
  torch.testing.assert_close(observation["critic"], torch.tensor([[6.0, 3.0, 40.0, 4.0]]))
  assert observation["goal_trajectory"].requires_grad
  observation["history"][:, -1, :1].sum().backward()
  torch.testing.assert_close(actions.grad[0, :, 0], torch.tensor([3.0, 2.0, 1.0]))


class _TerminalRewardEnv:
  """Only the final state earns reward, so the first action needs BPTT."""

  def __init__(self):
    self.dynamics = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
      self.dynamics.weight.fill_(1)
    self.representation = nn.Module()
    self.representation.dt = 1.0

  def _observation(self):
    return TensorDict(
      {
        "critic": self.state,
        "history": self.state[:, None],
        "step": torch.full((len(self.state), 1), self.time),
      },
      batch_size=[len(self.state)],
    )

  def reset(self, start):
    self.state, self.time = start["state"].detach(), 0
    return self._observation()

  def step(self, action):
    self.state = self.state + self.dynamics(action)
    self.time += 1
    reward = (
      -(self.state[:, 0] - 1).square() if self.time == 3 else self.state[:, 0] * 0
    )
    return self._observation(), reward, torch.zeros_like(reward)


def test_original_bptt_updates_first_action_from_final_reward_and_freezes_world_model():
  actor, environment = _StepActions(), _TerminalRewardEnv()
  previous = environment.dynamics.weight.detach().clone()
  learner = BpttPolicyLearner(
    actor,
    environment,
    BpttPolicyLearnerCfg(horizon=3, lr=0.05, batch_size=4),
    device="cpu",
  )
  learner.update([TensorDict({"state": torch.zeros(4, 1)}, batch_size=[4])])
  assert actor.commands[0].item() > 0
  assert actor.commands.grad is not None and actor.commands.grad[0].abs().item() > 0
  torch.testing.assert_close(previous, environment.dynamics.weight)
  assert not environment.dynamics.weight.requires_grad
  assert environment.dynamics.weight.grad is None


def test_original_world_model_uses_named_bryson_losses():
  learner = WorldModelLearner.__new__(WorldModelLearner)
  learner.representation = SimpleNamespace(
    loss_blocks=lambda state, aux: {
      "joint_pos": state[..., :1],
      "joint_vel": state[..., 1:],
    }
  )
  learner.loss_group_weights = {"joint_pos": 100.0, "joint_vel": 0.25}
  prediction = torch.tensor([[[0.1, 2.0], [0.2, 4.0]]], requires_grad=True)
  target = torch.zeros_like(prediction)
  loss, groups = learner._compute_losses(
    prediction, torch.empty(1, 2, 0), target, torch.empty(1, 2, 0)
  )
  expected = (
    100 * prediction[..., :1].square().mean()
    + 0.25 * prediction[..., 1:].square().mean()
  ) / 2
  torch.testing.assert_close(loss, expected)
  torch.testing.assert_close(groups, torch.tensor([0.025, 10.0]))
  loss.backward()
  assert torch.isfinite(prediction.grad).all()
