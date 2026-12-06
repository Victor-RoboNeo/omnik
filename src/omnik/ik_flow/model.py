"""Conditional rectified flow from robot state and EEF targets to joint goals.

The encoder, normalizers, tanh latent and MLP blocks are SuperMimic's
``MultiEncoderAE``. The velocity decoder has the same hidden layers; its input
additionally contains the interpolated joint goal ``x_t`` and flow time ``t``.
These two inputs are required to represent a flow rather than a direct policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tensordict import TensorDict
from torch import nn
from torch.utils.checkpoint import checkpoint

from omnik.models import MultiEncoderAE, build_mlp
from omnik.omni_ik.data.trajectory import trajectory_goal


@dataclass(frozen=True)
class _TrajectoryTask:
  name: str
  goal_dim: int


class FlowJointPolicy(nn.Module):
  """Ten state frames + EEF preview -> a matching joint-goal sequence.

  Positions use the dataset's neutral-tangent chart (rad for hinge coordinates,
  m for slide coordinates). The public ``forward`` decodes physical positions;
  ``sample_normalized`` supplies actions to the existing ``JointGoalExecutor``.
  A zero initial flow state is the deterministic default. Explicit Gaussian
  ``initial_noise`` enables conditional sampling, without resampling every
  control frame implicitly.
  """

  def __init__(self, spec):
    super().__init__()
    self.spec = dict(spec)
    self.spec.setdefault("history_length", 10)
    self.spec.setdefault("prediction_length", self.spec["trajectory_length"])
    self.spec.setdefault("hidden_dims", [2048, 1024, 512, 256])
    self.spec.setdefault("latent_dim", 32)
    self.spec.setdefault("flow_steps", 16)
    if self.spec["history_length"] < 1:
      raise ValueError("history_length must be positive")
    if self.spec["prediction_length"] != self.spec["trajectory_length"]:
      raise ValueError("prediction_length must equal trajectory_length")
    nv = self.spec["nv"]
    goal_dim = self.spec["trajectory_length"] * (self.spec["eef_goal_dim"] + 1) + 2 * nv
    hidden_dims = tuple(self.spec["hidden_dims"])
    self.actor = MultiEncoderAE(
      obs_dim=2 * nv,
      action_dim=self.spec["prediction_length"] * nv,
      task_specs=[_TrajectoryTask("trajectory", goal_dim)],
      slot_mix={"trajectory": 1.0},
      latent_dim=self.spec["latent_dim"],
      hidden_dims=hidden_dims,
      latent_bc_weight=0.0,
      history_length=self.spec["history_length"],
    )
    self.actor.decoder = build_mlp(
      self.spec["latent_dim"] + self.spec["history_length"] * 2 * nv
      + self.spec["prediction_length"] * nv + 1,
      hidden_dims, output_dim=self.spec["prediction_length"] * nv,
    )
    scale = torch.as_tensor(self.spec["action_scale"], dtype=torch.float32)
    offset = torch.as_tensor(self.spec["action_offset"], dtype=torch.float32)
    if scale.shape != (nv,) or offset.shape != (nv,):
      raise ValueError("action_scale and action_offset must have nv entries")
    self.register_buffer("action_scale", scale.clone())
    self.register_buffer("action_offset", offset.clone())
    self.register_buffer("active_action_mask", scale != 0)

  def _inputs(self, state, trajectory, trajectory_mask):
    if state.ndim != 3 or state.shape[1:] != (
      self.spec["history_length"], 2 * self.spec["nv"]
    ):
      raise ValueError("state must have shape [B,history_length,2nv], newest frame last")
    if trajectory.shape != (
      state.shape[0], self.spec["trajectory_length"], self.spec["eef_goal_dim"]
    ):
      raise ValueError("trajectory must have shape [B,trajectory_length,eef_goal_dim]")
    if trajectory_mask is None:
      trajectory_mask = trajectory.new_ones(trajectory.shape[:2])
    if trajectory_mask.shape != trajectory.shape[:2]:
      raise ValueError("trajectory_mask must have shape [B,trajectory_length]")
    return state, trajectory_mask

  def _condition(self, state, trajectory, trajectory_mask):
    state, trajectory_mask = self._inputs(state, trajectory, trajectory_mask)
    goal = trajectory_goal(trajectory, trajectory_mask, state[:, -1])
    goal_n = self.actor.goal_normalizers["trajectory"](goal)
    latent = torch.tanh(self.actor.encoders["trajectory"](goal_n))
    state_n = self.actor.obs_normalizer(state)
    return torch.cat([latent, state_n.flatten(start_dim=1)], dim=-1)

  def _velocity(self, condition, x_t, t):
    if x_t.shape != (
      condition.shape[0], self.spec["prediction_length"], self.spec["nv"]
    ):
      raise ValueError("x_t must have shape [B,prediction_length,nv]")
    if t.ndim == 1:
      t = t[:, None]
    if t.shape != (condition.shape[0], 1):
      raise ValueError("flow time must have shape [B] or [B,1]")
    velocity = self.actor.decoder(torch.cat([condition, x_t.flatten(start_dim=1), t], dim=-1))
    return velocity.reshape_as(x_t) * self.active_action_mask

  def flow_velocity(self, state, trajectory, trajectory_mask, x_t, t):
    """Predict transport velocity for the full future joint-goal sequence."""
    state, trajectory_mask = self._inputs(state, trajectory, trajectory_mask)
    valid = trajectory_mask.unsqueeze(-1)
    return self._velocity(
      self._condition(state, trajectory, trajectory_mask), x_t * valid, t
    ) * valid

  @torch.no_grad()
  def update_normalization(self, state, trajectory, trajectory_mask=None):
    """Fit original SuperMimic normalizers using training split inputs only."""
    state, trajectory_mask = self._inputs(state, trajectory, trajectory_mask)
    self.actor.update_normalization(TensorDict({
      "history": state,
      "goal_trajectory": trajectory_goal(trajectory, trajectory_mask, state[:, -1]),
    }, batch_size=[state.shape[0]], device=state.device))

  @torch.no_grad()
  def sample_normalized(
    self, state, trajectory, trajectory_mask=None, *, initial_noise=None,
    num_flow_steps=None,
  ):
    """Run deterministic Euler inference without retaining a training graph."""
    return self.sample_normalized_differentiable(
      state, trajectory, trajectory_mask, initial_noise=initial_noise,
      num_flow_steps=num_flow_steps,
    )

  def sample_normalized_differentiable(
    self, state, trajectory, trajectory_mask=None, *, initial_noise=None,
    num_flow_steps=None, checkpoint_flow=False,
  ):
    """Integrate the inference flow while retaining its complete gradient path.

    Defaults match ``sample_normalized``: zero initial state and the configured
    Euler steps. Gradients pass through the condition and every integration
    step, including an explicit ``initial_noise`` when it requires gradients.
    ``checkpoint_flow`` recomputes the condition and velocity activations during
    backward to reduce memory for repeated closed-loop calls; it does not
    truncate either the flow integration or the outer robot-state history.
    """
    state, trajectory_mask = self._inputs(state, trajectory, trajectory_mask)
    steps = self.spec["flow_steps"] if num_flow_steps is None else num_flow_steps
    if isinstance(steps, bool) or int(steps) != steps or steps < 1:
      raise ValueError("num_flow_steps must be a positive integer")
    steps = int(steps)
    if initial_noise is None:
      x = state.new_zeros((state.shape[0], self.spec["prediction_length"], self.spec["nv"]))
    else:
      if initial_noise.shape != (
        state.shape[0], self.spec["prediction_length"], self.spec["nv"]
      ):
        raise ValueError("initial_noise must have shape [B,prediction_length,nv]")
      x = initial_noise.to(device=state.device, dtype=state.dtype)
    valid = trajectory_mask.unsqueeze(-1) * self.active_action_mask
    x = x * valid
    # The condition is unchanged along the flow. Encode it once per command.
    rematerialize = checkpoint_flow and torch.is_grad_enabled()
    if rematerialize:
      condition = checkpoint(
        self._condition, state, trajectory, trajectory_mask, use_reentrant=False,
      )
    else:
      condition = self._condition(state, trajectory, trajectory_mask)
    for step in range(steps):
      t = x.new_full((x.shape[0], 1), step / steps)
      if rematerialize:
        velocity = checkpoint(
          self._velocity, condition, x, t, use_reentrant=False,
        )
      else:
        velocity = self._velocity(condition, x, t)
      x = (x + velocity / steps) * valid
    return x

  def forward(
    self, state, trajectory, trajectory_mask=None, *, initial_noise=None,
    num_flow_steps=None,
  ):
    action = self.sample_normalized(
      state, trajectory, trajectory_mask, initial_noise=initial_noise,
      num_flow_steps=num_flow_steps,
    )
    return action * self.action_scale + self.action_offset


def conditional_flow_matching_loss(
  model, state, trajectory, trajectory_mask, target_action, *, noise=None,
  time=None, target_mask=None,
):
  """Pure conditional flow matching: E[||v(x_t,t|condition)-(a-z)||²].

  The target action is the recorded future joint-goal sequence in normalized action
  coordinates. It is supervision only, never a conditioning feature. Frozen
  joints are excluded from both the stochastic path and the loss reduction.
  """
  if target_action.ndim != 3 or target_action.shape[1:] != (
    model.spec["prediction_length"], model.spec["nv"]
  ):
    raise ValueError("target_action must have shape [B,prediction_length,nv]")
  if target_mask is None:
    target_mask = trajectory_mask
  if target_mask is None:
    target_mask = target_action.new_ones(target_action.shape[:2])
  if target_mask.shape != target_action.shape[:2]:
    raise ValueError("target_mask must have shape [B,prediction_length]")
  if noise is None:
    noise = torch.randn_like(target_action)
  if noise.shape != target_action.shape:
    raise ValueError("noise must have the same shape as target_action")
  if time is None:
    time = torch.rand((target_action.shape[0], 1), device=target_action.device)
  if time.ndim == 1:
    time = time[:, None]
  if time.shape != (target_action.shape[0], 1):
    raise ValueError("time must have shape [B] or [B,1]")
  active = target_mask.unsqueeze(-1) * model.active_action_mask
  noise = noise * active
  target = target_action * active
  x_t = (1 - time.unsqueeze(-1)) * noise + time.unsqueeze(-1) * target
  desired = target - noise
  prediction = model.flow_velocity(state, trajectory, trajectory_mask, x_t, time)
  return ((prediction - desired).square() * active).sum() / active.sum().clamp_min(1)
