"""Shared fixtures for the multi-encoder actor tests."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tensordict import TensorDict

OBS_DIM = 68
MOTION_GOAL_DIM = 84
VELOCITY_GOAL_DIM = 3
ACTION_DIM = 29
LATENT_DIM = 32


@dataclass(frozen=True)
class TaskSpec:
  name: str
  goal_dim: int
  extract_training_goal: object


def make_actor_specs(velocity: bool = True) -> list[TaskSpec]:
  """Motion and optional velocity specs. Actor tests never extract goals."""

  def stub(*args, **kwargs):
    raise AssertionError("extract_training_goal called in actor test")

  specs = [TaskSpec("motion", MOTION_GOAL_DIM, stub)]
  if velocity:
    specs.append(TaskSpec("velocity", VELOCITY_GOAL_DIM, stub))
  return specs


def make_actor_obs(batch: int, history_length: int = 1) -> TensorDict:
  """History repeats the current frame, matching reset padding."""
  obs = torch.randn(batch, OBS_DIM)
  return TensorDict(
    {
      "history": obs.unsqueeze(1).repeat(1, history_length, 1),
      "goal_motion": torch.randn(batch, MOTION_GOAL_DIM),
      "goal_velocity": torch.randn(batch, VELOCITY_GOAL_DIM),
    },
    batch_size=[batch],
  )
