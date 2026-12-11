"""Load a trained policy and map EEF previews plus measured joints to goals."""

from __future__ import annotations

from pathlib import Path

import torch

from omnik.omni_ik.env.fk_env import build_fk_observation
from omnik.omni_ik.env.fk_rewards import quaternion_matrix

from . import FORMAT
from .data import make_components
from .flashsac import FlashSAC, FlashSACConfig


class FKPolicy:
  """Inference without a world model, IK answers, replay or an environment.

  Native qpos is accepted by ``joint_goals``; ``act`` accepts the existing
  [neutral-chart position, qvel] state. EEF order is ``spec['eef_names']`` and
  quaternions are wxyz. All inactive joints are fixed at configured default.
  """

  def __init__(self, learner, spec, *, future_steps=4, collision_verified=True):
    self.learner, self.spec = learner, spec
    self.device = learner.device
    self.future_steps = int(future_steps)
    self.collision_verified = bool(collision_verified)
    self.kinematics, self.executor = make_components(spec, self.device)
    base_obs_dim = (2 * self.executor.action_dim + 9 * len(spec["eef_names"])
      + 11 * self.future_steps * len(spec["eef_names"]))
    if learner.obs_dim not in (base_obs_dim + 3, base_obs_dim + 4):
      raise ValueError("Checkpoint observation dimension is incompatible with robot and preview")
    self.has_prefix_complete_tier = learner.obs_dim == base_obs_dim + 4
    self.neutral = torch.as_tensor(spec["kinematics"]["neutral"], device=self.device)
    self.qpos_indices = torch.as_tensor(spec["active_qpos_indices"], device=self.device)

  @classmethod
  def load(cls, path, *, device="cuda:0"):
    checkpoint = torch.load(Path(path).expanduser(), map_location=device, weights_only=False)
    if checkpoint.get("format") != FORMAT:
      raise ValueError("Not an FK FlashSAC checkpoint")
    saved = checkpoint["learner"]
    cfg = FlashSACConfig(**saved["config"])
    cfg.use_compile = False
    learner = FlashSAC(saved["obs_dim"], saved["action_dim"], cfg, device)
    learner.load_checkpoint_state(saved, load_optimizers=False, restore_rng=False)
    return cls(learner, checkpoint["robot_spec"],
      future_steps=checkpoint["train_config"]["future_steps"],
      collision_verified=checkpoint["collision"]["checked"])

  @torch.no_grad()
  def _preview(self, targets, batch_size, target_mask=None):
    targets = torch.as_tensor(targets, device=self.device, dtype=torch.float32)
    if targets.ndim == 3:
      targets = targets[:, None]
    eefs = len(self.spec["eef_names"])
    if (targets.ndim != 4 or targets.shape[0] != batch_size
        or targets.shape[2] != eefs or targets.shape[3] not in (7, 11)
        or not 1 <= targets.shape[1] <= self.future_steps):
      raise ValueError("targets must be [B,E,7/11] or [B,H,E,7/11], H<=future_steps")
    if not torch.isfinite(targets).all():
      raise ValueError("EEF targets must be finite")
    if targets.shape[-1] == 7:
      quaternion = targets[..., 3:7]
      if (quaternion.norm(dim=-1) < 1e-8).any():
        raise ValueError("EEF quaternions must be nonzero wxyz")
      matrix = quaternion_matrix(quaternion)
      targets = torch.cat((targets[..., :3], matrix[..., :2].flatten(-2),
        torch.ones_like(targets[..., :2])), dim=-1)
    length = targets.shape[1]
    valid = (torch.ones((batch_size, length), device=self.device) if target_mask is None
             else torch.as_tensor(target_mask, device=self.device, dtype=torch.float32))
    if valid.shape != (batch_size, length) or not ((valid == 0) | (valid == 1)).all():
      raise ValueError("target_mask must be binary [B,H]")
    if length < self.future_steps:
      targets = torch.cat((targets, targets[:, -1:].expand(-1, self.future_steps - length, -1, -1)), 1)
      valid = torch.cat((valid, valid.new_zeros((batch_size, self.future_steps - length))), 1)
    return targets, valid

  @torch.no_grad()
  def act(self, state, targets, *, target_mask=None, prefix_all_pass=None,
          remaining_fraction=None, prefix_complete_tier=None, deterministic=True):
    """Return normalized active joint-position goals [B,A]."""
    state = torch.as_tensor(state, device=self.device, dtype=torch.float32)
    if state.ndim != 2 or state.shape[-1] != 2 * self.spec["nv"]:
      raise ValueError("state must be [B,2nv], neutral-chart positions followed by qvel")
    if not torch.isfinite(state).all():
      raise ValueError("Robot state must be finite")
    if prefix_all_pass is not None:
      prefix_all_pass = torch.as_tensor(prefix_all_pass, device=self.device, dtype=torch.bool)
    if remaining_fraction is not None:
      remaining_fraction = torch.as_tensor(remaining_fraction, device=self.device, dtype=torch.float32)
    if self.has_prefix_complete_tier:
      if prefix_complete_tier is None:
        prefix_complete_tier = (torch.ones(len(state), device=self.device, dtype=torch.long)
          if prefix_all_pass is None else prefix_all_pass.long())
      else:
        prefix_complete_tier = torch.as_tensor(prefix_complete_tier, device=self.device, dtype=torch.long)
    else:
      # Legacy checkpoints consume the original three status columns.
      prefix_complete_tier = None
    targets, valid = self._preview(targets, len(state), target_mask)
    obs = build_fk_observation(state, self.kinematics.eef_poses(state), targets,
      valid, self.executor, prefix_all_pass=prefix_all_pass,
      prefix_complete_tier=prefix_complete_tier,
      remaining_fraction=remaining_fraction, collision_verified=self.collision_verified)
    return self.learner.act(obs, deterministic=deterministic)

  @torch.no_grad()
  def joint_goals(self, qpos, qvel, targets, **kwargs):
    """Return full native qpos[B,nq]; scalar active goals and frozen defaults."""
    qpos = torch.as_tensor(qpos, device=self.device, dtype=torch.float32)
    qvel = torch.as_tensor(qvel, device=self.device, dtype=torch.float32)
    if qpos.ndim != 2 or qpos.shape[1] != self.spec["nq"] or qvel.shape != (len(qpos), self.spec["nv"]):
      raise ValueError("Expected native qpos[B,nq] and qvel[B,nv]")
    if not torch.isfinite(qpos).all() or not torch.isfinite(qvel).all():
      raise ValueError("Robot joints and velocities must be finite")
    inactive = torch.ones(self.spec["nq"], device=self.device, dtype=torch.bool)
    inactive[self.qpos_indices] = False
    if ((qpos - self.neutral).abs()[:, inactive] > 1e-5).any():
      raise ValueError("This fixed-base policy requires inactive joints at their configured default")
    chart = qpos.new_zeros((len(qpos), self.spec["nv"]))
    chart[:, self.executor.action_dof_indices] = (
      qpos.index_select(-1, self.qpos_indices) - self.neutral[self.qpos_indices])
    state = torch.cat((chart, qvel), -1)
    action = self.act(state, targets, **kwargs)
    next_state = self.executor(state, action)
    result = self.neutral.expand(len(qpos), -1).clone()
    result[:, self.qpos_indices] += next_state[:, :self.spec["nv"]].index_select(
      -1, self.executor.action_dof_indices)
    return result
