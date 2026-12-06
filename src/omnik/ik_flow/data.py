"""Clip-safe EEF/state inputs and recorded joint-goal labels for flow IL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from omnik.omni_ik.data.data import (
  ACTION_GOAL_LAYOUT,
  ACTION_GOAL_REFERENCE,
  KINEMATIC_ACTION_KIND,
  kinematics_spec,
)
from omnik.omni_ik.data.io import metadata as read_metadata, read_npz
from omnik.omni_ik.world_model.world_model import split_by_clip


@dataclass
class FlowData:
  data: dict
  metadata: dict
  train_indices: np.ndarray
  heldout_indices: np.ndarray
  state: np.ndarray
  history: np.ndarray
  trajectory: np.ndarray
  trajectory_mask: np.ndarray
  target_action: np.ndarray
  target_mask: np.ndarray
  action_scale: np.ndarray
  action_offset: np.ndarray
  split: dict
  history_indices: np.ndarray | None = None
  sequence_ids: np.ndarray | None = None
  transition_indices: np.ndarray | None = None
  predecessor_rows: np.ndarray | None = None

  def model_spec(self, hidden_dims=(2048, 1024, 512, 256), latent_dim=32, flow_steps=16):
    """JSON-native model/executor contract; normalization uses train rows only."""
    info = self.metadata
    return {
      "input_kind": "eef_trajectory_and_robot_history",
      "nv": int(self.target_action.shape[-1]),
      "eef_goal_dim": int(self.trajectory.shape[-1]),
      "eef_names": info["eef_names"],
      "eef_target_layout": info["eef_target_layout"],
      "history_length": int(self.history.shape[1]),
      "trajectory_length": int(self.trajectory.shape[1]),
      "prediction_length": int(self.target_action.shape[1]),
      "trajectory_layout": "next_eef_targets,valid_mask,current_robot_state",
      "history_padding": "repeat_first_contiguous_state",
      "latent_dim": int(latent_dim),
      "hidden_dims": [int(width) for width in hidden_dims],
      "latent_bc_weight": 0.0,
      "flow_steps": int(flow_steps),
      "flow_type": "conditional_rectified_flow",
      "dt": float(info["dt"]),
      "model_fingerprint": info["model_fingerprint"],
      "command_semantics": "joint_position_goal",
      "action_input_kind": KINEMATIC_ACTION_KIND,
      "action_layout": ACTION_GOAL_LAYOUT,
      "action_reference": ACTION_GOAL_REFERENCE,
      "action_scale": self.action_scale.tolist(),
      "action_offset": self.action_offset.tolist(),
      "action_normalization": "training_joint_goal_mean_std_min_1e-3_constants_projected",
      "kinematics": info["kinematics"],
      "joint_answer_context": False,
      "state_initial_velocity_prior": info["state_initial_velocity_prior"],
      "supervision": "recorded_future_joint_positions_aligned_to_eef_preview",
    }


def _row_vector(data, name, count, default):
  if name not in data and default is None:
    raise ValueError(f"Missing transition identity field: {name}")
  values = np.asarray(data[name] if name in data else default)
  if values.ndim == 0:
    values = np.repeat(values[None], count)
  if values.shape != (count,):
    raise ValueError(f"{name} must identify each of the {count} transitions")
  return values


def _temporal_keys(data, count):
  """Use explicit window IDs when available, even if candidates are reused."""
  clips = _row_vector(data, "clip_id", count, None).astype(str)
  sources = _row_vector(data, "source_id", count, clips).astype(str)
  windows = _row_vector(data, "window_id", count, np.zeros(count, dtype=int)).astype(str)
  candidates = _row_vector(data, "candidate_id", count, np.zeros(count, dtype=int))
  indices = _row_vector(data, "transition_index", count, None)
  if (not np.issubdtype(indices.dtype, np.integer)
      or not np.issubdtype(candidates.dtype, np.integer)):
    raise ValueError("candidate_id and transition_index must be integer vectors")
  keys = [
    (source, clip, window, int(candidate), int(index))
    for source, clip, window, candidate, index in zip(sources, clips, windows, candidates, indices, strict=True)
  ]
  lookup = {key: row for row, key in enumerate(keys)}
  if len(lookup) != count:
    raise ValueError("Duplicate source/window/candidate/transition index")
  return keys, lookup, sources


def _future_indices(keys, lookup, length):
  if isinstance(length, bool) or int(length) != length or length < 1:
    raise ValueError("Trajectory length must be a positive integer")
  future = np.empty((len(keys), int(length)), dtype=np.int64)
  mask = np.zeros(future.shape, dtype=np.float32)
  for row, key in enumerate(keys):
    previous = row
    available = True
    for offset in range(int(length)):
      following = lookup.get((*key[:-1], key[-1] + offset))
      if following is None:
        available = False
      if available:
        previous = following
        mask[row, offset] = 1.0
      future[row, offset] = previous
  return future, mask


def _sequence_ids(keys):
  groups = {}
  return np.asarray([groups.setdefault(key[:-1], len(groups)) for key in keys], dtype=np.int64)


@dataclass(frozen=True)
class FlowRolloutIndex:
  """Compact complete train-only transition chains, with no copied histories."""

  rows: np.ndarray
  acceleration_mask: np.ndarray

  @property
  def horizon(self):
    return int(self.rows.shape[1])

  @property
  def seed_rows(self):
    return self.rows[:, 0]

  def sample(self, rng, batch_size):
    """Sample complete chains with replacement using a NumPy Generator."""
    if isinstance(batch_size, bool) or int(batch_size) != batch_size or batch_size < 1:
      raise ValueError("Rollout batch size must be a positive integer")
    if not len(self.rows):
      raise ValueError(f"No complete train-only rollouts of horizon {self.horizon}")
    return self.rows[rng.integers(len(self.rows), size=int(batch_size))]


def build_rollout_index(dataset, horizon=8):
  """Index complete H-transition chains without crossing any data boundary.

  Eight steps require eight consecutive *transitions*, hence nine robot
  states. EEF previews on the final steps may have masked tail slots. Every
  transition used by a chain must belong to train, including its last row.
  An empty index explicitly means that no complete training seeds exist.
  """
  if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
    raise ValueError("Rollout horizon must be a positive integer")
  horizon = int(horizon)
  keys, lookup, _ = _temporal_keys(dataset.data, len(dataset.state))
  train = np.zeros(len(keys), dtype=bool)
  train[dataset.train_indices] = True
  if np.any(train[dataset.heldout_indices]):
    raise ValueError("Train and heldout transitions overlap")
  rows = []
  for row in dataset.train_indices:
    key = keys[int(row)]
    chain = [lookup.get((*key[:-1], key[-1] + offset), -1) for offset in range(horizon)]
    if all(index >= 0 and train[index] for index in chain):
      rows.append(chain)
  rows = np.asarray(rows, dtype=np.int64).reshape(-1, horizon)
  predecessors = np.asarray([lookup.get((*key[:-1], key[-1] - 1), -1) for key in keys], dtype=np.int64)
  return FlowRolloutIndex(rows, (predecessors[rows] >= 0).astype(np.float32))


def rollout_batch(dataset, rows):
  """Gather one closed-loop batch; future joints are supervision only.

  ``initial_history`` is the only history copied. Subsequent histories must
  append the policy's generated states during closed-loop rollout. References
  and EEF previews share row/time indices. Acceleration supervision uses
  (next velocity - current velocity)/dt and is masked where no previous
  transition exists: the boundary's zero velocity is an input prior.
  """
  rows = np.asarray(rows)
  count = len(dataset.state)
  if (rows.ndim != 2 or not rows.shape[0] or not rows.shape[1]
      or not np.issubdtype(rows.dtype, np.integer)
      or np.any(rows < 0) or np.any(rows >= count)):
    raise ValueError("Rollout rows must be a nonempty [B,H] integer index array")
  train = np.zeros(count, dtype=bool)
  train[dataset.train_indices] = True
  train[dataset.heldout_indices] = False
  if not np.all(train[rows]):
    raise ValueError("Closed-loop training batches must contain train-only rows")
  if dataset.sequence_ids is None:
    keys, lookup, _ = _temporal_keys(dataset.data, count)
    dataset.sequence_ids = _sequence_ids(keys)
    dataset.transition_indices = np.asarray([key[-1] for key in keys], dtype=np.int64)
    dataset.predecessor_rows = np.asarray([lookup.get((*key[:-1], key[-1] - 1), -1) for key in keys], dtype=np.int64)
  sequence = dataset.sequence_ids[rows]
  times = dataset.transition_indices[rows]
  if np.any(sequence != sequence[:, :1]) or np.any(np.diff(times, axis=1) != 1):
    raise ValueError("Rollout rows must be consecutive within one source/window/candidate")
  reference_state = dataset.state[rows]
  following = np.asarray(dataset.data["next_state"], dtype=np.float32)[rows]
  nv = dataset.state.shape[-1] // 2
  velocity = following[..., nv:]
  acceleration = (velocity - reference_state[..., nv:]) / float(dataset.metadata["dt"])
  acceleration_mask = (dataset.predecessor_rows[rows] >= 0).astype(np.float32)
  # Masked acceleration values carry no fabricated boundary impulse.
  acceleration *= acceleration_mask[..., None]
  return {
    "rows": rows,
    "initial_state": dataset.state[rows[:, 0]],
    "initial_history": dataset.history[rows[:, 0]],
    "trajectory": dataset.trajectory[rows],
    "trajectory_mask": dataset.trajectory_mask[rows],
    "reference_state": reference_state,
    "reference_next_state": following,
    "joint_goal": following[..., :nv],
    "velocity": velocity,
    "acceleration": acceleration,
    "acceleration_mask": acceleration_mask,
    "target_action": dataset.target_action[rows],
    "target_mask": dataset.target_mask[rows],
  }


def load_training_data(dataset_path, *, trajectory_length=5, history_length=10, seed=0, robot_config=None):
  """Read all timed transitions, split by source, and fit action scale on train.

  Recorded future joint positions are IL labels only. Network inputs contain
  current/past measured states and separately encoded EEF targets. History ends
  at the current frame and repeats its earliest continuous state at a boundary.
  Every transition can train IL, including a clip's final rows; unavailable
  future targets share the EEF preview's validity mask.
  """
  data = read_npz(dataset_path)
  info = read_metadata(data)
  state = np.asarray(data["state"], dtype=np.float32).copy()
  following = np.asarray(data["next_state"], dtype=np.float32)
  if state.ndim != 2 or not len(state) or state.shape[1] % 2 or following.shape != state.shape:
    raise ValueError("state and next_state must be nonempty [N,2*nv] arrays")
  if not np.isfinite(state).all() or not np.isfinite(following).all():
    raise ValueError("Recorded robot states must be finite")
  nv = state.shape[1] // 2
  if isinstance(history_length, bool) or int(history_length) != history_length or history_length < 1:
    raise ValueError("History length must be a positive integer")
  history_length = int(history_length)
  # Legacy path construction copies the first forward-interval velocity into
  # state_0. That reveals the first action label. At each independent source,
  # candidate, or temporal gap there is no measured predecessor, so use a zero
  # velocity prior instead. Later backward-difference velocities stay intact.
  keys, lookup, sources = _temporal_keys(data, len(state))
  predecessor_rows = np.asarray([
    lookup.get((*key[:-1], key[-1] - 1), -1) for key in keys
  ], dtype=np.int64)
  boundary = predecessor_rows < 0
  state[boundary, nv:] = 0.0
  # Direct evaluation initializes episodes from this same corrected state.
  # This changes the in-memory view only; source NPZ and labels stay untouched.
  data["state"] = state
  info["state_initial_velocity_prior"] = "zero_at_source_candidate_start_or_temporal_gap"
  history_rows = np.empty((len(state), history_length), dtype=np.int64)
  for row in range(len(state)):
    previous = row
    for slot in range(history_length - 1, -1, -1):
      history_rows[row, slot] = previous
      if predecessor_rows[previous] >= 0:
        previous = int(predecessor_rows[previous])
  history = state[history_rows]
  if int(info.get("nv", nv)) != nv:
    raise ValueError("Dataset nv differs from the state width")
  if (info.get("action_input_kind") != KINEMATIC_ACTION_KIND
      or info.get("action_layout") != ACTION_GOAL_LAYOUT
      or info.get("action_reference") != ACTION_GOAL_REFERENCE):
    raise ValueError("Flow IL requires recorded next-state joint-position goals")
  dt = float(info["dt"])
  if not np.isfinite(dt) or dt <= 0 or not np.allclose(data["dt"], dt):
    raise ValueError("Dataset transitions must have the declared positive fixed dt")
  goals = following[:, :nv]
  command = data.get("action", data.get("kinematic_action"))
  if command is None or np.shape(command) != goals.shape or not np.allclose(command, goals, rtol=1e-5, atol=1e-7):
    raise ValueError("Recorded joint-goal actions must equal next_state joint positions")
  if robot_config is not None:
    from omnik.ik_gen.kinematics import RobotModel

    robot = RobotModel(robot_config)
    if robot.fingerprint != info["model_fingerprint"] or list(robot.eef_names) != info["eef_names"]:
      raise ValueError("Robot configuration differs from the dataset robot/EEFs")
    info["kinematics"] = kinematics_spec(robot)
  if "end_effectors" not in info.get("kinematics", {}):
    raise ValueError("EEF evaluation requires complete kinematics; supply robot_config")
  train, heldout, split = split_by_clip(sources, seed=seed)
  training_goals = goals[train].astype(np.float64)
  # Match the original joint-goal action chart: train mean and std >= 1e-3.
  # Fixed coordinates are explicitly projected to their recorded value so a
  # flow sample cannot move the T1 waist/base or other locked joints.
  action_offset = training_goals.mean(axis=0).astype(np.float32)
  action_scale = np.maximum(training_goals.std(axis=0), 1e-3).astype(np.float32)
  constant = np.ptp(training_goals, axis=0) <= 1e-8
  action_scale[constant] = 0.0
  if not np.allclose(goals[:, constant], action_offset[constant], rtol=1e-5, atol=1e-7):
    raise ValueError("A train-constant joint changes in heldout data; choose a representative training split")
  normalized_goal = np.divide(
    goals - action_offset, action_scale,
    out=np.zeros_like(goals), where=action_scale != 0,
  ).astype(np.float32)
  targets = np.asarray(data["eef_target"], dtype=np.float32)
  if targets.ndim != 2 or len(targets) != len(state) or not np.isfinite(targets).all():
    raise ValueError("eef_target must be finite [N,G] aligned with state")
  future_rows, mask = _future_indices(keys, lookup, trajectory_length)
  trajectory = targets[future_rows]
  target_action = normalized_goal[future_rows]
  return FlowData(
    data=data, metadata=info, train_indices=train, heldout_indices=heldout,
    state=state, history=history, trajectory=trajectory, trajectory_mask=mask,
    target_action=target_action, target_mask=mask.copy(), action_scale=action_scale,
    action_offset=action_offset, split=split, history_indices=history_rows,
    sequence_ids=_sequence_ids(keys),
    transition_indices=np.asarray([key[-1] for key in keys], dtype=np.int64),
    predecessor_rows=predecessor_rows,
  )
