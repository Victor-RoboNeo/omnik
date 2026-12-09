"""State/action transition models using the real SuperMimic Dynamics.

Pure IK transitions train a *kinematic prior*, not an actuator dynamics model.
An observed dynamics dataset must additionally identify its simulator/hardware
source and contain the actual command applied during each transition.

The generic robot chart is ``[neutral_tangent_displacement(nv), qvel(nv)]``.
As in SuperMimic's GenCoordRepresentation, the network predicts only velocity
deltas. Positions are integrated analytically, including SO(3) composition for
ball/free joints. Decoding and feasibility checks remain the robot adapter's
responsibility; this representation does not certify dynamic feasibility.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from omnik.omni_ik.data.data import (
  ACTION_GOAL_LAYOUT,
  ACTION_GOAL_REFERENCE,
  KINEMATIC_ACTION_KIND,
  KINEMATIC_ACTION_SEMANTICS,
  TRANSITION_FORMAT,
  action_dof_indices,
  load_dataset,
)
from omnik.omni_ik.world_model.tokens import _restore_training_state, _training_state

FORMAT = "omniik-world-model"
STATE_LAYOUT = "neutral_tangent_displacement,qvel"
PREDICTION = "generalized_velocity_delta"


def _rotation_blocks(schema, nv):
  """Locate quaternion joints in a complete, ordered MuJoCo DOF schema."""
  if schema is None:
    # Dimension-only callers describe scalar coordinates. Generated robot
    # datasets always supply their complete schema, including quaternion DOFs.
    return ()
  if not isinstance(schema, list) or len(schema) != nv:
    raise ValueError("dof_schema must describe every DOF in index order")
  blocks = []
  sizes = {"hinge": 1, "slide": 1, "ball": 3, "free": 6}
  index = 0
  while index < nv:
    first = schema[index]
    if not isinstance(first, dict):
      raise ValueError("dof_schema rows must be joint descriptors")
    kind = first.get("joint_type")
    size = sizes.get(kind)
    if size is None or index + size > nv:
      raise ValueError("Invalid joint type/width in dof_schema")
    for local in range(size):
      row = schema[index + local]
      if (
        not isinstance(row, dict)
        or row.get("dof_index") != index + local
        or row.get("local_dof") != local
        or row.get("joint_type") != kind
        or row.get("joint") != first.get("joint")
      ):
        raise ValueError("dof_schema joints must have contiguous ordered DOFs")
    if kind in {"ball", "free"}:
      blocks.append(index + (3 if kind == "free" else 0))
    index += size
  return tuple(blocks)


def _quat_product(left, right):
  import torch

  lw, lv = left[..., :1], left[..., 1:]
  rw, rv = right[..., :1], right[..., 1:]
  return torch.cat(
    [
      lw * rw - (lv * rv).sum(-1, keepdim=True),
      lw * rv + rw * lv + torch.linalg.cross(lv, rv),
    ],
    dim=-1,
  )


def _rotation_quat(vector):
  import torch

  angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
  # torch.sinc supplies the analytic zero-angle limit and its gradient.
  return torch.cat(
    [torch.cos(angle / 2), 0.5 * torch.sinc(angle / (2 * math.pi)) * vector], -1
  )


def _rotation_vector(quaternion):
  import torch

  quaternion = quaternion / torch.linalg.vector_norm(
    quaternion, dim=-1, keepdim=True
  ).clamp_min(torch.finfo(quaternion.dtype).tiny)
  quaternion = torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)
  scalar, vector = quaternion[..., :1], quaternion[..., 1:]
  sine = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
  factor = torch.where(
    sine > 1e-7,
    2 * torch.atan2(sine, scalar) / sine.clamp_min(1e-7),
    2 + sine.square() / 3,
  )
  return factor * vector


def _inverse_rotate(quaternion, vector):
  import torch

  imaginary = -quaternion[..., 1:]
  cross = torch.linalg.cross(imaginary, vector)
  return vector + 2 * (
    quaternion[..., :1] * cross + torch.linalg.cross(imaginary, cross)
  )


class VelocityDeltaRepresentation(nn.Module):
  """Implement the representation protocol consumed by ``models.Dynamics``.

  The network predicts ``nv`` velocity increments in the current tangent frame.
  Pose uses ``(v + substep_coeff * delta_v) * dt``; velocity advances by the full
  increment. This is the original GenCoord integration rule adapted to arbitrary
  MuJoCo scalar/ball/free DOFs instead of the original fixed root/joint layout.
  Quaternion velocities are transported into the next local frame, as in
  GenCoord. Aux remains empty because root pose is retained in the chart.
  Uncommanded coordinates keep their measured position and have zero velocity.
  """

  LOSS_WEIGHT_CONFIG = {
    "joint_pos": "nominal_error_joint_pos",
    "joint_vel": "nominal_error_joint_vel",
  }

  def __init__(self, nv, dt, substep_coeff=1.0, rotation_blocks=(),
               controlled_dofs=None):
    super().__init__()
    self.nv = int(nv)
    self.dt = float(dt)
    self.substep_coeff = float(substep_coeff)
    self.rotation_blocks = tuple(rotation_blocks)
    if self.nv < 1 or not np.isfinite(self.dt) or self.dt <= 0:
      raise ValueError("Invalid velocity-delta representation dimensions/dt")
    if not np.isfinite(self.substep_coeff) or not 0.5 <= self.substep_coeff <= 1:
      raise ValueError("substep_coeff must be between 0.5 and 1")
    previous_end = 0
    for start in self.rotation_blocks:
      if (
        isinstance(start, bool)
        or int(start) != start
        or start < previous_end
        or start + 3 > self.nv
      ):
        raise ValueError("rotation_blocks must be ordered nonoverlapping 3-DOF blocks")
      previous_end = start + 3
    self.controlled_dofs = action_dof_indices(
      {} if controlled_dofs is None else {"action_dof_indices": controlled_dofs}, self.nv)
    active = set(self.controlled_dofs)
    groups, start = [], 0
    for end in range(1, self.nv + 1):
      if end == self.nv or (end in active) != (start in active):
        groups.append((start, end, start in active))
        start = end
    self.coordinate_groups = tuple(groups)
    self.has_inactive_dofs = len(active) != self.nv

  def represent(self, full_state):
    return full_state

  def extract_aux_state(self, full_state):
    return full_state[..., :0]

  def loss_blocks(self, rep_state, aux_state):
    del aux_state
    position, velocity = rep_state.split(self.nv, dim=-1)
    return {"joint_pos": position[..., self.controlled_dofs],
            "joint_vel": velocity[..., self.controlled_dofs]}

  @property
  def rep_state_dim(self):
    return 2 * self.nv

  @property
  def prediction_dim(self):
    return self.nv

  def apply_prediction(self, aux_state, curr_rep_state, prediction, dt):
    import torch

    expected_shape = curr_rep_state.shape[:-1] + (self.nv,)
    if curr_rep_state.shape[-1] != 2 * self.nv or prediction.shape != expected_shape:
      raise ValueError("Expected state [...,2*nv] and velocity delta [...,nv]")
    position, velocity = curr_rep_state.split(self.nv, dim=-1)
    step = (velocity + self.substep_coeff * prediction) * dt
    next_velocity = velocity + prediction
    positions, velocities, cursor = [], [], 0
    for start in self.rotation_blocks:
      positions.append(position[..., cursor:start] + step[..., cursor:start])
      velocities.append(next_velocity[..., cursor:start])
      delta_quat = _rotation_quat(step[..., start : start + 3])
      orientation = _quat_product(
        _rotation_quat(position[..., start : start + 3]), delta_quat
      )
      positions.append(_rotation_vector(orientation))
      velocities.append(
        _inverse_rotate(delta_quat, next_velocity[..., start : start + 3])
      )
      cursor = start + 3
    positions.append(position[..., cursor:] + step[..., cursor:])
    velocities.append(next_velocity[..., cursor:])
    next_position, next_velocity = torch.cat(positions, -1), torch.cat(velocities, -1)
    if self.has_inactive_dofs:
      # Keep uncommanded measured coordinates fixed. Static slice groups avoid
      # constructing/copying a CPU mask inside every imagined control step.
      next_position = torch.cat([
        next_position[..., start:end] if active else position[..., start:end]
        for start, end, active in self.coordinate_groups
      ], -1)
      next_velocity = torch.cat([
        next_velocity[..., start:end] if active else torch.zeros_like(velocity[..., start:end])
        for start, end, active in self.coordinate_groups
      ], -1)
    return aux_state, torch.cat([next_position, next_velocity], dim=-1)


def _metadata(array):
  if array.shape != () or array.dtype.kind not in "US":
    raise ValueError("metadata_json must be a scalar JSON string")
  value = array.item()
  if isinstance(value, bytes):
    value = value.decode("utf-8")
  value = json.loads(value)
  if not isinstance(value, dict):
    raise ValueError("metadata_json must contain a JSON object")
  return value


def _period(metadata):
  for name in ("dt_s", "dt"):
    if name in metadata:
      dt = float(metadata[name])
      break
  else:
    rates = ("fps", "control_hz", "sample_rate_hz")
    rate = next((metadata[name] for name in rates if name in metadata), None)
    if rate is None:
      raise ValueError(
        "Dataset metadata needs dt_s/dt or fps/control_hz/sample_rate_hz"
      )
    rate = float(rate)
    if not np.isfinite(rate) or rate <= 0:
      raise ValueError("Dataset sampling frequency must be finite and positive")
    dt = 1.0 / rate
  if not np.isfinite(dt) or dt <= 0:
    raise ValueError("Dataset dt must be finite and positive")
  for name in ("fps", "control_hz", "sample_rate_hz"):
    if name in metadata and not np.isclose(float(metadata[name]) * dt, 1.0, rtol=1e-5):
      raise ValueError(f"Dataset {name} conflicts with dt")
  return dt


def load_transition_dataset(path, *, robot_config=None):
  """Read the timed transition arrays used to build original learner windows.

  Required arrays are state/next_state ``[N,2nv]``, token_context ``[N,D]``,
  clip_id/transition_index ``[N]``, and scalar metadata_json. clip_id groups
  *all* IK candidates from the same source target trajectory together.
  Optional action ``[N,A]`` must be a logged applied command, with provenance.
  Optional kinematic_action ``[N,A]`` is instead the active next joint-position goal
  in the neutral tangent chart, without dt scaling. Its metadata and agreement
  with the next reference position are checked before use; old velocity-action
  transitions must be rebuilt rather than reinterpreted. New training uses an
  empty ``token_context[N,0]``. Nonempty legacy contexts can still be inspected
  with this loader, but are rejected by ``train_world_model``.
  """
  required = {
    "state",
    "next_state",
    "token_context",
    "clip_id",
    "transition_index",
    "metadata_json",
  }
  saved = load_dataset(path, robot_config=robot_config)
  if not required.issubset(saved):
    raise ValueError(
      f"Missing transition fields: {sorted(required - set(saved))}"
    )
  metadata = _metadata(saved["metadata_json"])
  data = {
    name: np.array(saved[name], copy=True) for name in required - {"metadata_json"}
  }
  for name in ("action", "kinematic_action", "candidate_id"):
    if name in saved:
      data[name] = np.array(saved[name], copy=True)
  for name in ("state", "next_state", "token_context", "action", "kinematic_action"):
    if name not in data:
      continue
    try:
      data[name] = np.asarray(data[name], dtype=np.float32)
    except (ValueError, TypeError) as exc:
      raise ValueError(f"{name} must be numeric") from exc
    if not np.isfinite(data[name]).all():
      raise ValueError(f"{name} must be finite")
  state = data["state"]
  if state.ndim != 2 or not len(state) or state.shape[1] < 2 or state.shape[1] % 2:
    raise ValueError("state must be nonempty [N,2*nv]")
  n, width = state.shape
  if data["next_state"].shape != state.shape:
    raise ValueError("next_state must match state shape")
  context = data["token_context"]
  if context.ndim != 2 or context.shape[0] != n:
    raise ValueError("token_context must have shape [N,D], D >= 0")
  groups, index = data["clip_id"], data["transition_index"]
  if groups.shape != (n,) or groups.dtype.kind not in "iuUS":
    raise ValueError("clip_id must be an integer/string vector of length N")
  if index.shape != (n,) or index.dtype.kind not in "iu" or (index < 0).any():
    raise ValueError(
      "transition_index must be a nonnegative integer vector of length N"
    )
  nv = width // 2
  if (
    metadata.get("token_context_layout") == "dof_major_flatten"
    and context.shape[1] % nv
  ):
    raise ValueError("DOF-major flattened token_context width must be divisible by nv")
  if metadata.get("token_context_layout") == "dof_major_flatten_plus_policyik":
    base_dim = int(metadata.get("token_context_base_dim", 0))
    pretrained_dim = int(metadata.get("policyik_latent_dim", 0))
    if (
      base_dim < 1
      or base_dim % nv
      or pretrained_dim < 1
      or context.shape[1] != base_dim + pretrained_dim
    ):
      raise ValueError(
        "Flattened motion tokens and pretrained PolicyIK latent widths disagree"
      )
  if "nv" in metadata and int(metadata["nv"]) != nv:
    raise ValueError("Dataset nv does not match state width")
  if "state_layout" in metadata and metadata["state_layout"] != STATE_LAYOUT:
    raise ValueError(f"Unsupported state_layout; expected {STATE_LAYOUT!r}")
  dt = _period(metadata)
  kind = "kinematic_prior"
  action_input_kind = "constant_zero_placeholder"
  if "kinematic_action" in data:
    indices = action_dof_indices(metadata, nv)
    if data["kinematic_action"].shape != (n, len(indices)):
      raise ValueError(
        "kinematic_action must have shape [N,action_dim] (active next joint-position goal)"
      )
    expected = {
      "format": TRANSITION_FORMAT,
      "action_input_kind": KINEMATIC_ACTION_KIND,
      "action_layout": ACTION_GOAL_LAYOUT,
      "action_reference": ACTION_GOAL_REFERENCE,
      "kinematic_action_semantics": KINEMATIC_ACTION_SEMANTICS,
      "action_semantics": KINEMATIC_ACTION_SEMANTICS,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
      raise ValueError(
        "Kinematic actions require explicit next joint-position goal semantics "
        "and the current transition format; rebuild old velocity-action transitions"
      )
    if not np.allclose(
      data["kinematic_action"], data["next_state"][:, indices], rtol=1e-5, atol=1e-7
    ):
      raise ValueError(
        "kinematic_action must equal the active next reference joint position in the "
        "neutral chart, without dt scaling"
      )
    action_input_kind = KINEMATIC_ACTION_KIND
  if "action" in data:
    action = data["action"]
    if action.ndim != 2 or action.shape[0] != n or action.shape[1] < 1:
      raise ValueError("action must have shape [N,A], A > 0")
    if metadata.get("transition_source") not in ("simulation", "hardware"):
      raise ValueError(
        "Dynamics needs logged simulation/hardware transitions, not IK pseudo-actions"
      )
    if (
      not isinstance(metadata.get("action_semantics"), str)
      or not metadata["action_semantics"].strip()
    ):
      raise ValueError("Observed dynamics needs explicit applied action_semantics")
    kind = "learned_dynamics"
    action_input_kind = "observed_applied_command"
  elif metadata.get("transition_source") in ("simulation", "hardware"):
    raise ValueError("Observed transitions need their actual applied action array")
  return dict(
    **data,
    metadata=metadata,
    nv=nv,
    dt=dt,
    kind=kind,
    action_input_kind=action_input_kind,
  )


def split_by_clip(clip_id, *, heldout_fraction=0.2, seed=0):
  """Split complete source trajectories; never randomly split their frames."""
  groups = np.asarray(clip_id)
  if groups.ndim != 1 or not len(groups):
    raise ValueError("clip_id must be a nonempty vector")
  if not np.isfinite(heldout_fraction) or not 0 < heldout_fraction < 1:
    raise ValueError("heldout_fraction must be in (0,1)")
  unique = np.unique(groups)
  if len(unique) == 1:
    train, heldout = np.arange(len(groups)), np.empty(0, dtype=np.int64)
    heldout_groups = unique[:0]
    heldout_type = "none_single_clip"
  else:
    shuffled = np.random.default_rng(seed).permutation(len(unique))
    count = min(len(unique) - 1, max(1, math.ceil(len(unique) * heldout_fraction)))
    heldout_groups = unique[shuffled[:count]]
    mask = np.isin(groups, heldout_groups)
    train, heldout = np.flatnonzero(~mask), np.flatnonzero(mask)
    heldout_type = "heldout_source_clips"

  def labels(values):
    return [x.decode("utf-8") if isinstance(x, bytes) else x for x in values.tolist()]

  report = dict(
    heldout_type=heldout_type,
    total_clips=len(unique),
    train_transitions=len(train),
    heldout_transitions=len(heldout),
    train_clip_ids=labels(np.unique(groups[train])),
    heldout_clip_ids=labels(heldout_groups),
    split_unit="source target trajectory; every IK candidate shares clip_id",
  )
  return train, heldout, report


def _torch_backend():
  try:
    import torch

    from omnik.models import Dynamics
  except ImportError as exc:
    raise RuntimeError(
      "World model training needs the SuperMimic environment (torch, rsl_rl, tensordict)"
    ) from exc
  return torch, Dynamics


def build_world_model(model_spec, *, device="cpu"):
  """Build the actual ``omnik.models.Dynamics`` from a saved model spec."""
  torch, dynamics_cls = _torch_backend()
  spec = dict(model_spec)
  nv, action_dim, token_dim = (
    int(spec[name]) for name in ("nv", "action_dim", "token_dim")
  )
  dt = float(spec["dt"])
  if (
    nv < 1
    or action_dim < 1
    or token_dim < 0
    or not np.isfinite(dt)
    or dt <= 0
  ):
    raise ValueError("Invalid world-model dimensions/dt")
  if spec["kind"] not in ("kinematic_prior", "learned_dynamics"):
    raise ValueError("Unsupported world-model kind")
  spec.setdefault(
    "action_input_kind",
    "observed_applied_command"
    if spec["kind"] == "learned_dynamics"
    else "constant_zero_placeholder",
  )
  if spec["action_input_kind"] not in (
    "constant_zero_placeholder",
    "planned_generalized_velocity",
    KINEMATIC_ACTION_KIND,
    "observed_applied_command",
  ):
    raise ValueError("Unsupported action_input_kind")
  if (spec["kind"] == "learned_dynamics") != (
    spec["action_input_kind"] == "observed_applied_command"
  ):
    raise ValueError(
      "Observed commands and kinematic-prior commands cannot be interchanged"
    )
  if spec["action_input_kind"] == "planned_generalized_velocity" and action_dim != nv:
    raise ValueError("Planned joint velocities must have nv channels")
  controlled_dofs = None
  if spec["action_input_kind"] == KINEMATIC_ACTION_KIND:
    controlled_dofs = action_dof_indices(spec, nv)
    if action_dim != len(controlled_dofs):
      raise ValueError("Joint-goal action_dim must match the configured active DOFs")
    if "action_dof_indices" in spec:
      spec["action_dof_indices"] = controlled_dofs
    spec.setdefault("action_layout", ACTION_GOAL_LAYOUT)
    spec.setdefault("action_reference", ACTION_GOAL_REFERENCE)
    spec.setdefault("action_semantics", KINEMATIC_ACTION_SEMANTICS)
    if (
      spec["action_layout"] != ACTION_GOAL_LAYOUT
      or spec["action_reference"] != ACTION_GOAL_REFERENCE
      or spec["action_semantics"] != KINEMATIC_ACTION_SEMANTICS
    ):
      raise ValueError("Joint goal actions must use the next neutral-chart joint position")
  spec.update(nv=nv, action_dim=action_dim, token_dim=token_dim, dt=dt)
  if spec.get("state_layout", STATE_LAYOUT) != STATE_LAYOUT:
    raise ValueError("Unsupported model state layout")
  coefficient = float(spec.get("substep_coeff", 1.0))
  rotation_blocks = _rotation_blocks(spec.get("dof_schema"), nv)
  spec.update(
    representation="VelocityDeltaRepresentation",
    prediction=PREDICTION,
    prediction_dim=nv,
    substep_coeff=coefficient,
  )
  hidden = tuple(int(x) for x in spec["hidden_dims"])
  if not hidden or min(hidden) < 1:
    raise ValueError("hidden_dims must contain positive widths")
  scale = np.asarray(spec.get("action_scale", [1.0] * action_dim), dtype=np.float32)
  offset = np.asarray(spec.get("action_offset", [0.0] * action_dim), dtype=np.float32)
  if (
    scale.shape != (action_dim,)
    or offset.shape != (action_dim,)
    or not np.isfinite(scale).all()
    or not np.isfinite(offset).all()
  ):
    raise ValueError("action_scale/action_offset must match the applied action width")
  model = dynamics_cls(
    VelocityDeltaRepresentation(nv, dt, coefficient, rotation_blocks, controlled_dofs),
    action_dim,
    token_dim,
    torch.from_numpy(scale),
    torch.from_numpy(offset),
    hidden,
  ).to(device)
  model.omniik_spec = spec
  model.representation = model._apply_prediction.__self__
  return model


def _tensor_inputs(model, state, token_context=None, action=None):
  torch, _ = _torch_backend()
  spec = model.omniik_spec
  device = next(model.parameters()).device
  state = torch.as_tensor(state, dtype=torch.float32, device=device)
  if state.ndim != 2 or state.shape[1] != 2 * spec["nv"]:
    raise ValueError("state must have shape [B,2*nv]")
  context = (
    state.new_empty((len(state), 0))
    if token_context is None
    else torch.as_tensor(token_context, dtype=torch.float32, device=device)
  )
  if context.shape != (len(state), spec["token_dim"]):
    raise ValueError("token_context must have shape [B,token_dim]")
  if action is None:
    if (
      spec["kind"] == "learned_dynamics"
      or spec.get("action_input_kind") in (
        "planned_generalized_velocity", KINEMATIC_ACTION_KIND
      )
    ):
      raise ValueError(
        "This model requires its applied action or planned joint-goal command"
      )
    action = state.new_zeros((len(state), spec["action_dim"]))
  else:
    action = torch.as_tensor(action, dtype=torch.float32, device=device)
  if action.shape != (len(state), spec["action_dim"]):
    raise ValueError("action shape does not match model")
  if (
    spec.get("action_input_kind", "constant_zero_placeholder")
    == "constant_zero_placeholder"
    and torch.any(action != 0).item()
  ):
    raise ValueError(
      "Kinematic prior uses only a constant zero placeholder, not actuator actions"
    )
  if not all(torch.isfinite(x).all().item() for x in (state, context, action)):
    raise ValueError("World-model inputs must be finite")
  return state, action, state.new_empty((len(state), 0)), context


def predict_next_state(model, state, token_context=None, action=None):
  """Predict ``[B,2nv]`` from state/action; empty context is implicit by default.

  ``action`` is the raw normalized policy output, exactly as in Dynamics.
  For a joint-goal model, pass ``(goal - action_offset) / action_scale``;
  ``model.proc(action)`` reconstructs the physical neutral-chart goal.
  The optional positional context is retained for inspecting saved models. A
  newly trained state/action model never needs a trajectory's joint answers.
  This helper does not execute a robot.
  """
  torch, _ = _torch_backend()
  model.eval()
  with torch.no_grad():
    _, prediction = model(*_tensor_inputs(model, state, token_context, action))
  return prediction


def load_world_model(path, *, device="cpu"):
  """Return ``(Dynamics, checkpoint)`` with normalizers restored exactly."""
  torch, _ = _torch_backend()
  checkpoint = torch.load(
    Path(path).expanduser(), map_location=device, weights_only=True
  )
  spec = checkpoint["model_spec"]
  model = build_world_model(spec, device=device)
  model.load_state_dict(checkpoint["state_dict"], strict=True)
  model.eval()
  return model, checkpoint


def _sha256(path):
  path = Path(path).expanduser()
  digest = hashlib.sha256()
  if path.is_dir():
    for file in sorted(path.rglob("*.npz")):
      digest.update(file.relative_to(path).as_posix().encode() + b"\0")
      digest.update(bytes.fromhex(_sha256(file)))
    return digest.hexdigest()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


def _atomic_write(path, writer):
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = None
  try:
    with tempfile.NamedTemporaryFile(
      "wb", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
      temporary = Path(stream.name)
      writer(stream)
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(temporary, path)
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)


def train_world_model(
  dataset_path,
  output_path,
  *,
  steps=1000,
  batch_size=2048,
  device="cpu",
  hidden_dims=(2048, 2048, 2048),
  lr=2e-4,
  heldout_fraction=0.2,
  seed=0,
  force=False,
  horizon=8,
  num_batches=10,
  resume=None,
  save_interval=1000,
  robot_config=None,
):
  """Train with SuperMimic's WorldModelLearner and its autoregressive loss.

  Each horizon contains H states and H-1 contiguous transitions. Predictions
  feed the next step, while every step is scored by the original learner's
  Bryson-weighted position and velocity losses. The model observes state and
  commanded joint-position goal only, without privileged joint-token context.
  """
  from tensordict import TensorDict

  from omnik.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg

  from omnik.omni_ik.runner.distributed import configure_compilation
  from omnik.omni_ik.runner.sequences import transition_windows

  compilation = None
  if torch.device(device).type == "cuda":
    compilation = configure_compilation()

  output = Path(output_path).expanduser()
  metrics_path = Path(str(output) + ".metrics.json")
  same_resume = (
    resume is not None and Path(resume).expanduser().resolve() == output.resolve()
  )
  if not force and not same_resume and (output.exists() or metrics_path.exists()):
    raise FileExistsError(output)
  cfg = WorldModelLearnerCfg(
    lr=lr, batch_size=batch_size, horizon=horizon, num_batches=num_batches
  )
  if min(steps, batch_size, num_batches, save_interval) < 1 or horizon < 2:
    raise ValueError("Training needs positive steps/batches and at least two states")
  data = load_transition_dataset(dataset_path, robot_config=robot_config)
  if data["token_context"].shape[1] != 0:
    raise ValueError(
      "Joint-answer token_context is not a world-model input. Rebuild the "
      "trajectory-only transitions with empty token_context[N,0] before training."
    )
  if (
    data["kind"] == "kinematic_prior"
    and data["action_input_kind"] != KINEMATIC_ACTION_KIND
  ):
    raise ValueError(
      "Kinematic world-model training requires planned_joint_position_goal "
      "actions. Rebuild transitions from the offline joint-reference paths."
    )
  train, heldout, split = split_by_clip(
    data["clip_id"], heldout_fraction=heldout_fraction, seed=seed
  )
  train_windows = transition_windows(data, train, horizon - 1)
  heldout_windows = (
    transition_windows(data, heldout, horizon - 1)
    if len(heldout)
    else np.empty((0, horizon - 1), dtype=np.int64)
  )
  provenance = {"dataset_sha256": _sha256(dataset_path)}
  torch.manual_seed(int(seed))
  rng = np.random.default_rng(seed)
  command = data.get("action", data.get("kinematic_action"))
  action_dim = 1 if command is None else command.shape[1]
  metadata = data["metadata"]
  if data["action_input_kind"] == KINEMATIC_ACTION_KIND:
    training_goals = command[train].astype(np.float64)
    action_scale = np.maximum(training_goals.std(axis=0), 1e-3).astype(np.float32)
    action_offset = training_goals.mean(axis=0).astype(np.float32)
    # The shared policy outputs normalized position goals. Dynamics.proc maps
    # them back to the physical neutral chart before action normalization.
    actions = (command - action_offset) / action_scale
  else:
    action_scale = metadata.get("action_scale", [1.0] * action_dim)
    action_offset = metadata.get("action_offset", [0.0] * action_dim)
    actions = command
  substeps = int(metadata.get("simulation_substeps", 1))
  coefficient = (
    1.0 if data["kind"] == "kinematic_prior" else (substeps + 1) / (2 * substeps)
  )
  spec = dict(
    backend="omnik.models.Dynamics",
    representation="VelocityDeltaRepresentation",
    state_layout=STATE_LAYOUT,
    prediction=PREDICTION,
    prediction_dim=data["nv"],
    substep_coeff=coefficient,
    dof_schema=metadata.get("dof_schema"),
    nv=data["nv"],
    state_dim=2 * data["nv"],
    token_dim=0,
    action_dim=action_dim,
    dt=data["dt"],
    kind=data["kind"],
    hidden_dims=list(hidden_dims),
    token_context_layout="none",
    action_input_kind=data["action_input_kind"],
    action_semantics=(
      metadata["action_semantics"]
      if data["kind"] == "learned_dynamics"
      else KINEMATIC_ACTION_SEMANTICS
      if command is not None
      else "constant_zero_placeholder"
    ),
    action_scale=np.asarray(action_scale).tolist(),
    action_offset=np.asarray(action_offset).tolist(),
  )
  if data["action_input_kind"] == KINEMATIC_ACTION_KIND:
    spec.update(
      action_layout=ACTION_GOAL_LAYOUT,
      action_reference=ACTION_GOAL_REFERENCE,
      action_scale_source="training_joint_goal_mean_std",
      action_dof_indices=action_dof_indices(metadata, data["nv"]),
      action_joint_names=metadata.get("action_joint_names"),
    )
  model = build_world_model(spec, device=device)
  learner = WorldModelLearner(model, model.representation, cfg, device=device)
  if compilation is not None:
    # Match the audited BONES training adapter even during single-GPU WM
    # initialization: compile individual kernels, keep optimizer updates eager.
    learner._captured_update = learner._update_from
  training_config = {
    "learner": asdict(cfg),
    "seed": seed,
    "heldout_fraction": heldout_fraction,
    "compilation": compilation,
  }
  start_step = 0
  if resume is not None:
    saved = torch.load(
      Path(resume).expanduser(), map_location=device, weights_only=True
    )
    if saved["model_spec"] != spec or saved["provenance"] != provenance:
      raise ValueError("Resume checkpoint model or dataset identity differs")
    if saved["training_config"] != training_config:
      raise ValueError("Resume training configuration differs")
    model.load_state_dict(saved["state_dict"], strict=True)
    start_step = _restore_training_state(saved, learner.optimizers, rng)
    if steps < start_step:
      raise ValueError("--steps is the total target and is below the resumed step")
  actions = (
    np.zeros((len(data["state"]), 1), np.float32) if actions is None else actions
  )
  states = torch.as_tensor(data["state"], device=device)
  next_states = torch.as_tensor(data["next_state"], device=device)
  actions = torch.as_tensor(actions, device=device)
  contexts = torch.as_tensor(data["token_context"], device=device)
  # The original learner owns normalization, rollout, loss, optimizers and BPTT.
  # Statistics use each observed training frame once, not overlapping windows.
  if resume is None:
    learner.update_normalization(states[train], actions[train])

  def batch(windows):
    rows = torch.as_tensor(windows, dtype=torch.long, device=device)
    full_states = torch.cat([states[rows[:, :1]], next_states[rows]], dim=1)
    selected_actions = actions[rows]
    selected_contexts = contexts[rows]
    return TensorDict(
      {
        "state": full_states,
        # The original learner ignores the final action in an H-state window.
        "action": torch.cat([selected_actions, selected_actions[:, -1:]], 1),
        "sim_ctx": torch.cat([selected_contexts, selected_contexts[:, -1:]], 1),
      },
      batch_size=full_states.shape[:2],
    )

  started = time.monotonic()
  last_stats = {} if resume is None else saved["metrics"].get("final_losses", {})
  loss_scale_np = np.maximum(
    np.std(data["state"][train].astype(np.float64), axis=0), 1e-3
  ).astype(np.float32)

  def cpu_state(module):
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}

  def save_checkpoint(completed_step, metrics, training_state=None):
    checkpoint = dict(
      format=FORMAT,
      model_spec=spec,
      state_dict=cpu_state(model),
      optimizer_state_dicts=[
        optimizer.state_dict() for optimizer in learner.optimizers
      ],
      learner_config=asdict(cfg),
      normalizers={
        "state": cpu_state(model.state_normalizer),
        "action": cpu_state(model.action_normalizer),
      },
      loss_scale=torch.from_numpy(loss_scale_np),
      metrics=metrics,
      dataset_metadata=metadata,
      provenance=provenance,
      training_config=training_config,
      training_state=_training_state(completed_step, rng)
      if training_state is None
      else training_state,
    )
    _atomic_write(output, lambda stream: torch.save(checkpoint, stream))
    _atomic_write(
      metrics_path,
      lambda stream: stream.write(json.dumps(metrics, indent=2).encode("utf-8")),
    )

  for step in range(start_step, int(steps)):
    batches = [
      batch(train_windows[rng.integers(len(train_windows), size=batch_size)])
      for _ in range(num_batches)
    ]
    last_stats = {name: float(value) for name, value in learner.update(batches).items()}
    if (step + 1) % save_interval == 0 or step + 1 == steps:
      progress = dict(
        steps=step + 1, target_steps=steps, status="running", final_losses=last_stats
      )
      save_checkpoint(step + 1, progress)
      print(json.dumps({"stage": "world_model", **progress}), flush=True)

  final_training_state = _training_state(steps, rng)

  def evaluate(windows):
    if not len(windows):
      return None
    squared = np.zeros(spec["state_dim"], np.float64)
    baseline = np.zeros_like(squared)
    final_squared = np.zeros_like(squared)
    total_loss, count = 0.0, 0
    model.eval()
    with torch.no_grad():
      for selected in np.array_split(windows, max(1, math.ceil(len(windows) / 512))):
        td = batch(selected)
        prediction, predicted_aux = learner._rollout(
          td["state"][:, 0], td["action"], td["state"][:, 0, :0], td["sim_ctx"][:, 0]
        )
        target = td["state"][:, 1:]
        loss, _ = learner._compute_losses(
          prediction, predicted_aux, target, target[..., :0]
        )
        errors = (prediction - target).double().cpu().numpy()
        squared += np.square(errors).sum(axis=(0, 1))
        final_squared += np.square(errors[:, -1]).sum(axis=0)
        baseline += np.square((td["state"][:, :1] - target).double().cpu().numpy()).sum(
          axis=(0, 1)
        )
        total_loss += float(loss) * len(selected)
        count += len(selected) * (horizon - 1)
    mse = squared / count
    nv = spec["nv"]
    return dict(
      windows=len(windows),
      scored_transitions=count,
      state_loss=total_loss / len(windows),
      normalized_mse=float(np.mean(mse / loss_scale_np.astype(np.float64) ** 2)),
      state_mse=float(mse.mean()),
      tangent_rmse=float(np.sqrt(mse[:nv].mean())),
      qvel_rmse=float(np.sqrt(mse[nv:].mean())),
      final_step_state_rmse=float(np.sqrt(final_squared.mean() / len(windows))),
      identity_baseline_state_mse=float(baseline.mean() / count),
    )

  metrics = dict(
    kind=spec["kind"],
    backend=spec["backend"],
    learner="omnik.learners.wm_learner.WorldModelLearner",
    method="autoregressive_multistep_supervision",
    learner_config=asdict(cfg),
    horizon=horizon,
    scored_transitions_per_window=horizon - 1,
    num_batches=num_batches,
    optimizer_updates=int(steps) * num_batches,
    prediction=spec["prediction"],
    prediction_dim=spec["prediction_dim"],
    action_dim=spec["action_dim"],
    action_dof_indices=spec.get("action_dof_indices"),
    state_dim=spec["state_dim"],
    action_input_kind=spec["action_input_kind"],
    action_semantics=spec["action_semantics"],
    substep_coeff=spec["substep_coeff"],
    steps=int(steps),
    resumed_from_step=start_step,
    steps_this_run=int(steps) - start_step,
    status="completed",
    batch_size=int(batch_size),
    dt_s=spec["dt"],
    sample_rate_hz=1.0 / spec["dt"],
    seed=int(seed),
    split=split,
    heldout_type=split["heldout_type"],
    train=evaluate(train_windows),
    heldout=evaluate(heldout_windows),
    conditioning="state_action_only",
    final_losses=last_stats,
    elapsed_s=time.monotonic() - started,
    provenance=provenance,
  )

  save_checkpoint(steps, metrics, final_training_state)
  return metrics
