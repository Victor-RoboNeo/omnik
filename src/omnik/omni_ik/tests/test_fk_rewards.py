"""Reward semantics, real-path certificates, and reset-safe replay successors."""

import math

import pytest
import torch
from torch import nn

from omnik.omni_ik.env.fk_env import FKTrajectoryEnv, REWARD_COMPONENT_NAMES, build_fk_observation
from omnik.omni_ik.env.fk_rewards import FKRewardConfig, compute_fk_reward


def targets(lengths, value=0.0):
  result = torch.zeros(len(lengths), max(lengths), 2, 11)
  result[..., 0] = value
  result[..., 3:9] = torch.tensor([1., 0., 0., 1., 0., 0.])
  result[..., 9:11] = 1
  return result


class Executor(nn.Module):
  nv, action_dim, dt, rotation_blocks = 3, 2, 0.1, ()

  def __init__(self):
    super().__init__()
    self.register_buffer("action_scale", torch.ones(2))
    self.register_buffer("action_offset", torch.zeros(2))
    self.register_buffer("action_dof_indices", torch.tensor([0, 2]))

  def forward(self, state, action):
    q = state[..., :3].clone()
    q[..., self.action_dof_indices] = action
    velocity = (q - state[..., :3]) / self.dt
    return torch.cat([q, velocity], -1)


class Kinematics:
  eef_names = ("left", "right")
  soft_joint_pos_limits = torch.tensor([[-1., 1.], [-1., 1.], [-1., 1.]])

  def eef_poses(self, state):
    result = state.new_zeros(len(state), 2, 7)
    result[..., 0] = state[..., [0, 2]]
    result[..., 3] = 1
    return result


def environment(lengths=(3,), *, checker=True, auto_reset=False, value=0.0):
  initial = torch.tensor([0., .7, 0., 0., 0., 0.])
  collision = (lambda state, previous: torch.ones(len(state), dtype=torch.bool)) if checker is True else checker
  return FKTrajectoryEnv(
    Kinematics(), Executor(), targets(lengths, value), torch.tensor(lengths), initial,
    num_envs=len(lengths), future_steps=2, collision_checker=collision, auto_reset=auto_reset,
  )


def reward(q, previous=None, older=None, *, valid=True, quaternion=None, config=None,
           position_error=0.0, masks=None):
  q = torch.as_tensor(q, dtype=torch.float32)
  batch, joints = q.shape
  previous = torch.zeros_like(q) if previous is None else torch.as_tensor(previous, dtype=q.dtype)
  older = torch.zeros_like(q) if older is None else torch.as_tensor(older, dtype=q.dtype)
  eef = torch.zeros(batch, 2, 7)
  eef[..., 0] = torch.as_tensor(position_error).reshape(-1, 1)
  eef[..., 3] = 1
  if quaternion is not None:
    eef[..., 3:7] = torch.tensor(quaternion)
  goal = targets([1] * batch)[:, 0]
  if masks is not None:
    goal[..., 9:11] = torch.as_tensor(masks)
  return compute_fk_reward(
    eef, goal, q, previous, older,
    torch.full((batch,), valid), torch.zeros_like(q), torch.ones(joints),
    torch.full((joints,), -1000.), torch.full((joints,), 1000.),
    torch.ones(batch, dtype=torch.bool), True, .1, config or FKRewardConfig(),
  )


def test_reward_plateaus_orientation_and_config_validation():
  result = reward([[0., 0.]], valid=False)
  cfg = FKRewardConfig()
  assert result["velocity_reward"].item() == pytest.approx(.1)
  assert result["acceleration_reward"].item() == 0
  assert result["position_reward"].item() == pytest.approx(
    cfg.position_reward_tier1_weight + cfg.position_reward_tier2_weight + cfg.position_reward_tier3_weight)
  assert result["orientation_reward"].item() == pytest.approx(
    cfg.orientation_reward_tier1_weight + cfg.orientation_reward_tier2_weight + cfg.orientation_reward_tier3_weight)
  opposite = reward([[0., 0.]], quaternion=[0., 1., 0., 0.])
  assert opposite["orientation_error_rad"].item() == pytest.approx(math.pi)
  assert not opposite["pose_pass"].item()
  assert all(torch.isfinite(value).all() for value in opposite.values())
  with pytest.raises(ValueError, match="velocity_decay"):
    FKRewardConfig(velocity_decay_rad_s=0)


def test_velocity_two_poses_acceleration_three_poses_and_optional_limits():
  result = reward([[.2, .2]], [[.1, .1]], [[0., 0.]])
  assert result["joint_velocity_rad_s"].item() == pytest.approx(1)
  assert result["joint_acceleration_rad_s2"].item() == pytest.approx(0)
  assert result["acceleration_reward"].item() == pytest.approx(.1)
  limited = reward(
    [[.2, .2]], [[.1, .1]], [[0., 0.]],
    config=FKRewardConfig(velocity_success_limit_rad_s=.5),
  )
  assert not limited["motion_pass"].item()
  assert limited["velocity_reward"].item() > 0


def test_default_pose_penalty_saturates_per_joint_and_stays_small():
  result = reward([[100., 0.], [100., 100.], [0., 0.]])
  torch.testing.assert_close(result["default_pose_penalty"], torch.tensor([.0025, .005, 0.]))


def test_complete_path_bonus_once_no_padding_and_inactive_joint_frozen():
  env = environment((1, 3))
  env.reset(torch.tensor([0, 1]))
  zero = torch.zeros(2, 2, requires_grad=True)
  obs, first, done, truncated, info = env.step(zero)
  assert not obs.requires_grad and not first.requires_grad
  assert done.tolist() == [True, False]
  assert not truncated.any()
  assert info["complete_path_bonus"].tolist() == [50., 0.]
  assert info["acceleration_valid"].tolist() == [False, False]
  _, second, _, _, info = env.step(zero)
  assert second[0].item() == 0
  assert info["acceleration_valid"].tolist() == [False, True]
  _, _, done, _, info = env.step(zero)
  assert done.tolist() == [False, True]
  assert info["complete_path_bonus"].tolist() == [0., 50.]
  _, padded, done, _, info = env.step(zero)
  assert not padded.any() and not done.any() and not info["whole_path_success"].any()
  torch.testing.assert_close(env.state[:, 1], torch.full((2,), .7))


def test_collision_anywhere_or_missing_checker_disables_path_certificate():
  calls = 0

  def checker(state, previous):
    nonlocal calls
    calls += 1
    return torch.full((len(state),), calls != 2, dtype=torch.bool)

  env = environment(checker=checker)
  env.step(torch.zeros(1, 2))
  env.step(torch.zeros(1, 2))
  _, _, done, _, info = env.step(torch.zeros(1, 2))
  assert done.item() and info["episode_pose_pass"].item()
  assert not info["whole_path_success"].item() and not info["episode_collision_free"].item()
  assert info["complete_path_bonus"].item() == 0
  unchecked = environment((1,), checker=None)
  _, _, _, _, info = unchecked.step(torch.zeros(1, 2))
  assert not info["whole_path_success"].item() and not info["collision_checked"].item()
  assert info["collision_penalty"].item() == 0


def test_auto_reset_replay_next_obs_and_acceleration_history_are_separate():
  env = environment((1,), value=.2, auto_reset=True)
  obs, _, done, _, info = env.step(torch.full((1, 2), .2))
  assert done.item()
  replay_next = info["transition_next_obs"].clone()
  torch.testing.assert_close(replay_next[:, :2], torch.full((1, 2), .2))
  torch.testing.assert_close(obs[:, :2], torch.zeros(1, 2))
  assert replay_next[0, -4].item() == 0
  assert obs[0, -4].item() == 1
  direct = env.observation_from(
    env.state, env.targets[:, [0, 0]], torch.tensor([[1., 0.]]),
    prefix_all_pass=torch.ones(1, dtype=torch.bool), remaining_fraction=torch.ones(1),
  )
  torch.testing.assert_close(direct, obs)
  _, _, _, _, second = env.step(torch.full((1, 2), .2))
  assert not second["acceleration_valid"].item()
  torch.testing.assert_close(info["transition_next_obs"], replay_next)


@pytest.mark.parametrize("scale_by_dt", [True, False])
def test_reward_components_reconstruct_real_reward_with_bonus_invalid_action_and_padding(scale_by_dt):
  def checker(state, previous):
    return torch.tensor([True, False])

  env = environment((1, 3), checker=checker)
  env.reward_config.scale_dense_by_dt = scale_by_dt
  env.reset(torch.tensor([0, 1]))
  scale = env.dt if scale_by_dt else 1.0
  _, result, _, _, info = env.step(torch.tensor([[0., 0.], [float("nan"), 0.]]))
  assert info["reward_components"].shape == (2, len(REWARD_COMPONENT_NAMES))
  torch.testing.assert_close(info["reward_components"].sum(-1), result)
  assert info["reward_complete_path_bonus"].tolist() == [50., 0.]
  position_weight = (env.reward_config.position_reward_tier1_weight
                     + env.reward_config.position_reward_tier2_weight
                     + env.reward_config.position_reward_tier3_weight)
  orientation_weight = (env.reward_config.orientation_reward_tier1_weight
                        + env.reward_config.orientation_reward_tier2_weight
                        + env.reward_config.orientation_reward_tier3_weight)
  assert info["reward_position"][0].item() == pytest.approx(scale * position_weight)
  assert info["reward_orientation"][0].item() == pytest.approx(scale * orientation_weight)
  assert info["reward_collision"][1].item() == pytest.approx(-scale)
  assert info["reward_invalid_action"][1].item() == pytest.approx(-0.1 * scale)
  assert not info["reward_acceleration"].any()
  for index, name in enumerate(REWARD_COMPONENT_NAMES):
    torch.testing.assert_close(info[f"reward_{name}"], info["reward_components"][:, index])

  env.joint_upper.fill_(.1)
  for _ in range(3):
    _, result, _, _, info = env.step(torch.full((2, 2), .2))
    torch.testing.assert_close(info["reward_components"].sum(-1), result)
    assert not info["reward_components"][0].any(), "Finished slots cannot accrue padded rewards"
    if info["active"][1]:
      assert info["reward_joint_limit"][1] < 0
      assert info["reward_default_pose"][1] < 0


def test_reward_breakdown_logging_matches_weighted_global_transition_means():
  from omnik.omni_ik.fk_policy.runner import _reward_breakdown_metrics

  # Unequal path lengths exercise inactive padding, a sparse success bonus,
  # and a reset boundary rather than averaging per-episode/learner means.
  env = environment((1, 3), auto_reset=True)
  env.reset(torch.tensor([0, 1]))
  totals = torch.zeros(len(REWARD_COMPONENT_NAMES))
  reward_sum = 0.0
  for action in [torch.zeros(2, 2), torch.full((2, 2), .2), torch.zeros(2, 2)]:
    _, result, _, _, info = env.step(action)
    totals += info["reward_components"].sum(0)
    reward_sum += result.sum().item()
  means = _reward_breakdown_metrics(totals.tolist(), 6, reward_sum / 6)
  contribution_sum = sum(means[f"mean_reward_{name}"] for name in REWARD_COMPONENT_NAMES)
  assert contribution_sum == pytest.approx(reward_sum / 6, abs=1e-5)
  assert means["mean_reward_reconstruction_error"] == pytest.approx(0., abs=1e-5)
  assert means["mean_reward_dense"] + means["mean_reward_complete_path_bonus"] == pytest.approx(reward_sum / 6, abs=1e-5)


def test_three_environment_tiers_check_each_eef_and_preserve_worst_prefix():
  env = environment((2, 2, 2))
  env.reset(torch.tensor([0, 1, 2]))
  obs, first, done, _, info = env.step(torch.tensor([[0., 0.], [0., .03], [.07, 0.]]))
  assert not done.any()
  assert info["complete_tier"].tolist() == [1, 2, 3]
  torch.testing.assert_close(obs[:, -1], torch.tensor([1 / 3, 2 / 3, 1.]))
  assert info["frame_certificate"].all()
  torch.testing.assert_close(info["achieved_next_eef"], env.eef_poses)
  _, result, done, _, info = env.step(torch.zeros(3, 2))
  assert done.all()
  assert info["complete_tier"].tolist() == [1, 1, 1]
  assert info["episode_complete_tier"].tolist() == [1, 2, 3]
  assert info["complete_path_bonus"].tolist() == [50., 5., 0.]
  for tier in (1, 2, 3):
    assert info[f"whole_path_success_tier{tier}"].tolist() == [index == tier - 1 for index in range(3)]
  torch.testing.assert_close(info["reward_components"].sum(-1), result)


def test_three_environment_rotation_tiers_and_all_six_reward_components():
  angles = torch.tensor([3., 15., 40.]) * math.pi / 180
  quaternions = torch.zeros(3, 2, 4)
  quaternions[:, :, 0] = 1
  quaternions[:, 1, 0] = torch.cos(angles / 2)
  quaternions[:, 1, 2] = torch.sin(angles / 2)
  result = reward(torch.zeros(3, 2), quaternion=quaternions)
  assert result["complete_tier"].tolist() == [2, 3, 0]
  for kind in ("position", "orientation"):
    torch.testing.assert_close(result[f"{kind}_reward"], sum(
      result[f"{kind}_reward_tier{tier}"] for tier in (1, 2, 3)))
  env = environment((1, 1, 1))
  _, actual, _, _, info = env.step(torch.zeros(3, 2))
  assert len(REWARD_COMPONENT_NAMES) == 13
  assert info["reward_components"].shape == (3, 13)
  torch.testing.assert_close(info["reward_components"].sum(-1), actual)
  torch.testing.assert_close(info["reward_position"], info["reward_components"][:, :3].sum(-1))
  torch.testing.assert_close(info["reward_orientation"], info["reward_components"][:, 3:6].sum(-1))


def test_new_prefix_tier_observation_and_legacy_layout():
  env = environment((3, 3, 3))
  future = env.targets[:, :2]
  valid = torch.ones(3, 2)
  prefix = torch.tensor([True, True, False])
  legacy = build_fk_observation(env.state, env.eef_poses, future, valid, env.executor,
    prefix_all_pass=prefix, collision_verified=True)
  modern = env.observation_from(env.state, future, valid, prefix_all_pass=prefix,
    prefix_complete_tier=torch.tensor([1, 2, 0]))
  assert modern.shape[-1] == env.observation_dim == legacy.shape[-1] + 1
  torch.testing.assert_close(modern[:, :-1], legacy)
  torch.testing.assert_close(modern[:, -1], torch.tensor([1 / 3, 2 / 3, 0.]))
  inferred = env.observation_from(env.state, future, valid, prefix_all_pass=prefix)
  torch.testing.assert_close(inferred[:, -1], torch.tensor([1 / 3, 1 / 3, 0.]))
  torch.testing.assert_close(env.reset()[:, -1], torch.full((3,), 1 / 3))


@pytest.mark.parametrize("legacy", [True, False])
def test_policy_selects_checkpoint_status_layout(monkeypatch, legacy):
  from omnik.omni_ik.fk_policy import policy as module

  class Learner:
    device = torch.device("cpu")
    obs_dim = 2 * 2 + 9 * 2 + 11 * 2 * 2 + (3 if legacy else 4)

    def act(self, obs, deterministic=True):
      assert obs.shape[-1] == self.obs_dim
      self.last_obs = obs
      return obs.new_zeros((len(obs), 2))

  monkeypatch.setattr(module, "make_components", lambda spec, device: (Kinematics(), Executor()))
  spec = {"eef_names": ["left", "right"], "nv": 3,
    "kinematics": {"neutral": [0., .7, 0.]}, "active_qpos_indices": [0, 2]}
  learner = Learner()
  policy = module.FKPolicy(learner, spec, future_steps=2)
  state = torch.zeros(3, 6)
  policy.act(state, targets((2, 2, 2)), prefix_complete_tier=torch.tensor([1, 2, 0]))
  if not legacy:
    torch.testing.assert_close(learner.last_obs[:, -1], torch.tensor([1 / 3, 2 / 3, 0.]))
  policy.act(state, targets((2, 2, 2)), prefix_all_pass=torch.tensor([True, False, True]))
  if not legacy:
    torch.testing.assert_close(learner.last_obs[:, -1], torch.tensor([1 / 3, 0., 1 / 3]))


def test_tanh_plateau_is_bounded_monotone_and_has_stable_far_tail():
  from omnik.omni_ik.env.fk_rewards import plateau_reward

  errors = torch.tensor([0., .01, .02, .05, .2, .51])
  shaped = plateau_reward(errors, .01, .05, shape="tanh")
  assert shaped[:2].tolist() == [1., 1.]
  assert (shaped[1:-1] > shaped[2:]).all()
  assert ((shaped > 0) & (shaped <= 1)).all()
  assert shaped[-1].item() == pytest.approx(1 - math.tanh(10), rel=1e-6)
  # Historical checkpoint configs and motion shaping keep their old meaning.
  assert FKRewardConfig().pose_reward_shape == "inverse_quadratic"
  assert plateau_reward(torch.tensor([.11]), .01, .05).item() == pytest.approx(.2)
  with pytest.raises(ValueError, match="pose_reward_shape"):
    FKRewardConfig(pose_reward_shape="unknown")


def test_editable_tanh_config_gives_large_error_improvements_visible_reward():
  from omnik.omni_ik.fk_policy.config import load_config

  cfg = load_config().reward
  assert cfg.pose_reward_shape == "tanh"
  assert cfg.position_reward_tier3_weight > 0
  assert cfg.orientation_reward_tier3_weight > 0
  angles = torch.tensor([180., 140., 100., 60.]) * math.pi / 180
  quaternions = torch.zeros(4, 2, 4)
  quaternions[..., 0] = torch.cos(angles[:, None] / 2)
  quaternions[..., 2] = torch.sin(angles[:, None] / 2)
  result = reward(torch.zeros(4, 2), quaternion=quaternions, config=cfg,
                  position_error=[1.3, .9, .7, .5])
  for kind in ("position", "orientation"):
    assert (result[f"{kind}_reward"][1:] > result[f"{kind}_reward"][:-1]).all()
    assert (result[f"{kind}_reward_tier3"] > 0).all()
  # Outside the newly widened plateaus, a 140 -> 100 degree improvement
  # and a .9 -> .7 metre improvement remain visible at the 30 Hz log scale.
  orientation_gain = (result["orientation_reward"][2] - result["orientation_reward"][1]) / 30
  assert orientation_gain.item() > .002
  position_gain = (result["position_reward"][2] - result["position_reward"][1]) / 30
  assert position_gain.item() > .002


@pytest.mark.parametrize("masks", [(0., 0.), (1., 0.), (0., 1.), (1., 1.)])
def test_tanh_pose_shaping_preserves_masks_motion_and_success_semantics(masks):
  from dataclasses import replace

  cfg = FKRewardConfig(pose_reward_shape="tanh")
  options = dict(position_error=.08, masks=masks, quaternion=[.70710678, 0., .70710678, 0.])
  current = reward([[.02, .01]], [[.01, .01]], [[0., .01]], config=cfg, **options)
  historical = reward([[.02, .01]], [[.01, .01]], [[0., .01]],
                      config=replace(cfg, pose_reward_shape="inverse_quadratic"), **options)
  for key in ("velocity_reward", "acceleration_reward", "complete_tier", "pose_pass",
              "within_joint_limits", "collision_penalty", "default_pose_penalty"):
    torch.testing.assert_close(current[key], historical[key])
  for kind, active in zip(("position", "orientation"), masks):
    assert (current[f"{kind}_reward"].item() > 0) == bool(active)
    torch.testing.assert_close(current[f"{kind}_reward"], sum(
      current[f"{kind}_reward_tier{tier}"] for tier in (1, 2, 3)))


def test_configured_path_bonuses_follow_worst_tier_and_pay_only_once():
  from omnik.omni_ik.fk_policy.config import load_config

  env = environment((2, 2, 2, 2))
  env.reward_config = load_config().reward
  assert env.reward_config.complete_tier3_path_bonus == 1.
  env.reset(torch.arange(4))
  _, _, done, _, info = env.step(torch.tensor([[0., 0.], [.07, 0.], [.2, 0.], [.6, 0.]]))
  assert not done.any()
  assert not info["complete_path_bonus"].any()
  # Even if every last frame is exact, a worse earlier frame controls the bonus.
  _, actual, done, _, info = env.step(torch.zeros(4, 2))
  assert done.all()
  assert info["episode_complete_tier"].tolist() == [1, 2, 3, 0]
  assert info["complete_path_bonus"].tolist() == [50., 5., 1., 0.]
  torch.testing.assert_close(info["reward_components"].sum(-1), actual)
  _, padded, _, _, info = env.step(torch.zeros(4, 2))
  assert not padded.any() and not info["complete_path_bonus"].any()
  assert FKRewardConfig().complete_tier3_path_bonus == 0.  # Historical configs.


@pytest.mark.parametrize("checker", [None, lambda state, previous: torch.zeros(len(state), dtype=torch.bool)])
def test_tier3_completion_bonus_requires_collision_certificate(checker):
  from omnik.omni_ik.fk_policy.config import load_config

  env = environment((1,), checker=checker)
  env.reward_config = load_config().reward
  _, _, done, _, info = env.step(torch.tensor([[.07, 0.]]))
  assert done.item() and info["pose_pass_tier3"].item()
  assert info["episode_complete_tier"].item() == 0
  assert info["complete_path_bonus"].item() == 0


@pytest.mark.parametrize("tier,position_m,orientation_deg,weight", [
  (1, .05, 5., .2), (2, .1, 10., .3), (3, .5, 90., .5),
])
def test_configured_full_reward_and_completion_share_geometric_boundaries(
    tier, position_m, orientation_deg, weight):
  from omnik.omni_ik.fk_policy.config import load_config

  cfg = load_config().reward
  assert getattr(cfg, f"position_full_reward_tier{tier}_m") == position_m
  assert getattr(cfg, f"position_success_tier{tier}_m") == position_m
  assert getattr(cfg, f"orientation_full_reward_tier{tier}_deg") == orientation_deg
  assert getattr(cfg, f"orientation_success_tier{tier}_deg") == orientation_deg
  assert getattr(cfg, f"position_reward_tier{tier}_weight") == weight
  assert getattr(cfg, f"orientation_reward_tier{tier}_weight") == weight
  # Check both sides of each physical threshold, independently for position
  # and SO(3) angle. A small margin avoids quaternion rounding at the boundary.
  position = reward(torch.zeros(2, 2), config=cfg, masks=(1., 0.),
                    position_error=[position_m - 1e-4, position_m + 1e-4])
  assert position[f"pose_pass_tier{tier}"].tolist() == [True, False]
  assert position[f"position_reward_tier{tier}"][0].item() == pytest.approx(weight)
  assert position[f"position_reward_tier{tier}"][1].item() < weight
  angles = torch.tensor([orientation_deg - .01, orientation_deg + .01]) * math.pi / 180
  quaternion = torch.zeros(2, 2, 4)
  quaternion[..., 0] = torch.cos(angles[:, None] / 2)
  quaternion[..., 2] = torch.sin(angles[:, None] / 2)
  orientation = reward(torch.zeros(2, 2), config=cfg, masks=(0., 1.), quaternion=quaternion)
  assert orientation[f"pose_pass_tier{tier}"].tolist() == [True, False]
  assert orientation[f"orientation_reward_tier{tier}"][0].item() == pytest.approx(weight)
  assert orientation[f"orientation_reward_tier{tier}"][1].item() < weight
