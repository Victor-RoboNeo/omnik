"""Native-geometry collision checks for the kinematic policy environment.

CUDA checks use MuJoCo-Warp's actual narrowphase, including convex mesh
collision geometry, and keep contact reduction on device.  Edge checks sample
the configured interior points; they are not continuous-collision certificates.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch


def _validate_collision_pair_coverage(required_pairs, warp_pairs, warp_pair_ids):
  """Reject static-filter omissions before trusting a GPU no-contact result.

  A filtered entry can exist solely for a collision sensor. Its first pair id
  is -2 in that case; only -1 (dynamic contact) or an explicit id covers the
  native robot's collision requirement. This check runs once at construction.
  """
  required = np.asarray(required_pairs, dtype=int).reshape(-1, 2)
  actual = np.asarray(warp_pairs, dtype=int).reshape(-1, 2)
  pair_ids = np.asarray(warp_pair_ids, dtype=int).reshape(-1, 2)
  if len(actual) != len(pair_ids):
    raise ValueError("Warp collision pair metadata has inconsistent lengths")
  required_set = {tuple(sorted(map(int, pair))) for pair in required}
  actual_set = {tuple(sorted(map(int, pair))) for pair, ids in zip(actual, pair_ids, strict=True)
                if ids[0] >= -1}
  missing = sorted(required_set - actual_set)
  if missing:
    raise ValueError(
      "Warp static filtering omits required collision pairs: "
      f"{missing[:8]} ({len(missing)} total); native CPU validation is required")


class _CollisionBase:
  def __init__(self, robot, *, num_envs, device, edge_substeps, margin):
    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
      raise ValueError("num_envs must be a positive integer")
    if (isinstance(edge_substeps, bool) or not isinstance(edge_substeps, int)
        or edge_substeps < 0):
      raise ValueError("edge_substeps must be a nonnegative integer")
    clearance = float(getattr(robot, "collision_clearance", 0.0) if margin is None else margin)
    if not math.isfinite(clearance) or clearance < 0:
      raise ValueError("collision margin must be finite and nonnegative")
    tolerance = float(getattr(robot, "penetration_tolerance", 0.0))
    if not math.isfinite(tolerance) or tolerance < 0:
      raise ValueError("penetration_tolerance must be finite and nonnegative")
    self.robot, self.num_envs, self.device = robot, num_envs, torch.device(device)
    self.edge_substeps, self.clearance = edge_substeps, clearance
    self.threshold = clearance if clearance > 0 else -tolerance
    self.checked = bool(getattr(robot, "collision_check", False))
    if not self.checked:
      raise ValueError("FK policy requires collision_check=true in the robot configuration")
    self.continuous_certified = False
    self._alphas = tuple(i / (edge_substeps + 1) for i in range(edge_substeps + 2))

  def _validate(self, next_state, previous_state):
    shape = (self.num_envs, 2 * self.robot.model.nv)
    if next_state.shape != shape or previous_state.shape != shape:
      raise ValueError(f"collision states must have shape {shape}")
    if next_state.device != self.device or previous_state.device != self.device:
      raise ValueError("collision states must stay on the configured device")

  def describe(self):
    return dict(backend=self.backend, checked=self.checked,
                edge_interior_samples=self.edge_substeps,
                continuous_collision_certified=False,
                clearance_m=self.clearance, penetration_threshold_m=self.threshold)


class NativeCollisionChecker(_CollisionBase):
  """CPU reference implementation; deliberately never an implicit CUDA fallback."""

  backend = "mujoco_native_cpu"

  @torch.no_grad()
  def __call__(self, next_state, previous_state):
    self._validate(next_state, previous_state)
    first = previous_state.detach().numpy()
    last = next_state.detach().numpy()
    result = np.isfinite(first).all(-1) & np.isfinite(last).all(-1)
    if not self.checked:
      return torch.as_tensor(result, device=self.device)
    nv = self.robot.model.nv
    indices = np.asarray(self.robot.active_dofs, dtype=int)
    qindices = np.asarray(self.robot.active_qpos, dtype=int)
    for row in range(self.num_envs):
      if not result[row]:
        continue
      for alpha in self._alphas:
        chart = (1 - alpha) * first[row, :nv] + alpha * last[row, :nv]
        qpos = np.asarray(self.robot.neutral).copy()
        qpos[qindices] += chart[indices]
        okay, _ = self.robot.valid(qpos)
        if okay and self.clearance > 0:
          distances = self.robot.collision_distances(
            qpos, max_distance=max(1.0, self.clearance + 1e-6))
          okay = bool(np.isfinite(distances).all()
                      and np.all(distances >= self.clearance))
        if not okay:
          result[row] = False
          break
    return torch.as_tensor(result, device=self.device)


class WarpCollisionChecker(_CollisionBase):
  """Fixed-capacity, zero-copy CUDA contact checks with fail-closed overflow."""

  backend = "mujoco_warp_cuda"

  def __init__(self, robot, **kwargs):
    super().__init__(robot, **kwargs)
    if getattr(robot, "workspace", {}) or getattr(robot, "config", {}).get("workspace_bounds"):
      raise ValueError(
        "GPU collision checker does not implement workspace_bounds; "
        "use the native collision backend with device=cpu")
    import mujoco
    import mujoco_warp as mjwarp
    import warp as wp

    if self.device.index is None:
      self.device = torch.device("cuda", torch.cuda.current_device())
    if getattr(robot.model, "nflex", 0):
      raise ValueError("FK policy collision adapter supports rigid geometry only")
    self.wp, self.mjwarp = wp, mjwarp
    self.neutral = torch.as_tensor(robot.neutral.copy(), device=self.device, dtype=torch.float32)
    self.active_qpos = torch.as_tensor(robot.active_qpos, device=self.device, dtype=torch.long)
    self.active_dofs = torch.as_tensor(robot.active_dofs, device=self.device, dtype=torch.long)
    self._counts = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
    self.empty_pairs = not len(robot.collision_pairs)
    if not self.checked or self.empty_pairs:
      return
    # Editing this private clone cannot change the training FK or native robot.
    model = copy.copy(robot.model)
    model.opt.disableflags = int(model.opt.disableflags) & ~int(
      mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    model.opt.enableflags = int(model.opt.enableflags) & ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
    detection_margin = max(0.0, self.clearance) + 1e-6
    model.geom_margin[:] = np.maximum(model.geom_margin, detection_margin)
    model.geom_gap[:] = 0
    model.pair_margin[:] = np.maximum(model.pair_margin, detection_margin)
    model.pair_gap[:] = 0
    native_data = mujoco.MjData(model)
    native_data.qpos[:] = robot.neutral
    mujoco.mj_kinematics(model, native_data)
    # These are shared capacity pools, not a success assumption. Any overflow
    # rejects the affected step; increasing num_envs never silently drops checks.
    per_world_contacts = max(64, min(256, 4 * max(1, len(robot.collision_pairs))))
    wp.init()
    with torch.cuda.device(self.device), wp.ScopedDevice(str(self.device)), \
         wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device))):
      self.model = mjwarp.put_model(model)
      _validate_collision_pair_coverage(
        robot.collision_pairs, self.model.nxn_geom_pair_filtered.numpy(),
        self.model.nxn_pairid_filtered.numpy())
      self.data = mjwarp.put_data(
        model, native_data, nworld=self.num_envs,
        nconmax=per_world_contacts, nccdmax=per_world_contacts,
        naconmax=self.num_envs * per_world_contacts,
        naccdmax=self.num_envs * per_world_contacts, njmax=0, njmax_nnz=0)
      self.qpos = wp.to_torch(self.data.qpos)
      self.nacon = wp.to_torch(self.data.nacon)
      self.ncollision = wp.to_torch(self.data.ncollision)
      self.overflow = wp.to_torch(self.data.overflow)
      self.distance = wp.to_torch(self.data.contact.dist)
      self.worldid = wp.to_torch(self.data.contact.worldid)
      self.geoms = wp.to_torch(self.data.contact.geom)
    self.indices = torch.arange(self.data.naconmax, device=self.device)
    allowed = np.zeros((model.ngeom, model.ngeom), dtype=bool)
    pairs = np.asarray(robot.collision_pairs, dtype=int)
    if len(pairs):
      allowed[pairs[:, 0], pairs[:, 1]] = True
      allowed[pairs[:, 1], pairs[:, 0]] = True
    self.allowed_pairs = torch.as_tensor(allowed, device=self.device)
    self.ngeom = model.ngeom

  def _check_chart(self, chart):
    self.qpos.copy_(self.neutral.expand(self.num_envs, -1))
    self.qpos[:, self.active_qpos] += chart.index_select(-1, self.active_dofs)
    self.data.overflow.zero_()
    self.mjwarp.kinematics(self.model, self.data)
    self.mjwarp.collision(self.model, self.data)
    live = self.indices < self.nacon[0]
    world = self.worldid.long()
    invalid_world = (world < 0) | (world >= self.num_envs)
    valid_geoms = ((self.geoms >= 0) & (self.geoms < self.ngeom)).all(-1)
    g1 = self.geoms[:, 0].long().clamp(0, max(0, self.ngeom - 1))
    g2 = self.geoms[:, 1].long().clamp(0, max(0, self.ngeom - 1))
    allowed = self.allowed_pairs[g1, g2] & valid_geoms
    bad = live & allowed & ((self.distance < self.threshold) | ~torch.isfinite(self.distance))
    self._counts.zero_()
    self._counts.scatter_add_(0, world.clamp(0, self.num_envs - 1), bad.to(torch.int32))
    # Global-pool counters can exceed capacity before a world-specific bit is
    # set. Fail all worlds closed in that case rather than trust partial data.
    global_overflow = ((self.nacon[0] > self.data.naconmax)
                       | (self.ncollision[0] > self.data.naconmax)
                       | (live & (invalid_world | ~valid_geoms)).any())
    return (self._counts == 0) & (self.overflow == 0) & ~global_overflow

  @torch.no_grad()
  def __call__(self, next_state, previous_state):
    self._validate(next_state, previous_state)
    okay = torch.isfinite(next_state).all(-1) & torch.isfinite(previous_state).all(-1)
    if not self.checked or self.empty_pairs:
      return okay
    nv = self.robot.model.nv
    # Sanitize invalid rows before passing them to the geometric narrowphase;
    # they remain failed in okay, without poisoning another world's contacts.
    first = torch.nan_to_num(previous_state[:, :nv], nan=0.0, posinf=0.0, neginf=0.0)
    last = torch.nan_to_num(next_state[:, :nv], nan=0.0, posinf=0.0, neginf=0.0)
    with torch.cuda.device(self.device), self.wp.ScopedDevice(str(self.device)), \
         self.wp.ScopedStream(self.wp.stream_from_torch(torch.cuda.current_stream(self.device))):
      for alpha in self._alphas:
        okay = okay & self._check_chart(torch.lerp(first, last, alpha))
    return okay


def make_collision_checker(robot, *, num_envs, device, edge_substeps=3, margin=None,
                           backend="auto"):
  """Build an explicit CPU or GPU checker; unsupported CUDA geometry raises.

  Disabled robot collision configurations are rejected, so every returned
  checker has ``checked=True``. ``edge_substeps`` counts interior samples.
  ``native`` is deliberately CPU-only; unsupported CUDA geometry never falls
  back to a per-step host round trip without the caller's knowledge.
  """
  device = torch.device(device)
  if device.type not in ("cpu", "cuda"):
    raise ValueError("FK collision checker supports CPU and CUDA devices")
  if backend not in ("auto", "native", "gpu"):
    raise ValueError("collision backend must be auto, native, or gpu")
  selected = ("gpu" if device.type == "cuda" else "native") if backend == "auto" else backend
  if selected == "native" and device.type != "cpu":
    raise ValueError("native collision backend requires device=cpu; use gpu or auto for CUDA")
  if selected == "gpu" and device.type != "cuda":
    raise ValueError("gpu collision backend requires a CUDA device")
  cls = WarpCollisionChecker if selected == "gpu" else NativeCollisionChecker
  return cls(robot, num_envs=num_envs, device=device,
             edge_substeps=edge_substeps, margin=margin)
