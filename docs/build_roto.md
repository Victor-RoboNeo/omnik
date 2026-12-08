# Whole-trajectory constrained IK: build_roto

`build_roto` converts an end-effector trajectory into up to K verified complete
joint trajectories. It is an independent implementation inspired by ROTO's
whole-trajectory optimization and warm-start strategy. It uses sparse
sequential second-order cone programming with Clarabel. It does not import
ROTO, train an RL policy, or command hardware.

## Optional backend

Use the intended existing interpreter when installing the optional CPU solver:

```bash
uv pip install --python /path/to/environment/bin/python \
  -r src/omnik/omni_ik/requirements_roto.txt
```

The optional requirements are separate from the training environment's lockfile.
The command's parser and `--help` do not require Clarabel. Actual optimization
reports a clear missing-backend error if it is unavailable.

## Example

Run from the omnik repository using that interpreter:

```bash
python -m omnik.omni_ik build_roto \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --library outputs/ik_gen/bi_home_library_200k.npz \
  --input datasets/data_npz \
  --input-basis pico \
  --output outputs/build_roto/joints \
  --fps 30 \
  --starts 8 --top-k 4 --retrieval-count 32 \
  --position-tolerance 0.01 --orientation-tolerance-deg 2 \
  --max-velocity 3 --max-acceleration 30 \
  --max-iterations 60 --nodes 4 \
  --report outputs/build_roto/report.json
```

`build-roto` is an alias. `--input` accepts a single NPZ, one supported
named-joint motion directory, or a directory of top-level episode NPZs.
For a single trajectory, `--output` is an NPZ filename. A directory input
produces one NPZ per successful episode; failures do not produce partial paths.
Existing outputs and reports require `--force` to replace.

The library is optional. When supplied, existing library configurations seed
different postures; the library is not enlarged. Without it, deterministic
random samples from the robot's configured sampling bounds supplement neutral.
Forward and backward framewise IK produce rough initial trajectories. A failed
warm-start frame can still be repaired by the whole-path feasibility phase.

## Hard conditions and objective

Every constrained end effector at every knot and configured edge-interior
sample must meet both conditions:

- Euclidean xyz error <= `--position-tolerance`, in meters.
- Full SO(3) relative-rotation angle <= `--orientation-tolerance-deg`.

Positions are world xyz; quaternions are scalar-first wxyz. The existing input
normalizer also accepts explicitly tagged relative/default_eef increments and
resolves them before optimization. Complete NaN xyz/quaternion blocks express
missing constraints. Shared adjacent constraints are interpolated using linear
xyz and shortest-arc quaternion SLERP.

`--input-basis robot` is the default. For the recorded Pico files under
`../datasets/data_npz`, explicitly use `--input-basis pico`. This reuses the
existing `map_relative_basis`: translation maps as `M @ dp`, and rotation as
`M @ dR @ M.T`, before default-pose composition. Explicit absolute/world input
passes through. Previously mapped relative input is recognized by its marker;
it is not transformed twice. The applied mapping is preserved in output metadata.
Choose the basis from the data's recording convention; UMI data already in the
robot basis uses `--input-basis robot`.

The objective contains integrated squared interval velocity, integrated squared
centered acceleration, and a weak neutral-posture preference. Tracking precision
is constrained, not traded for a lower smoothness cost. The conic subproblem
uses Euclidean norm balls for linearized xyz and SO(3) errors, rather than three
independent component bounds. Real nonlinear FK decides step acceptance, and a
small internal tolerance margin leaves room for final independent verification.

Joint bounds, velocity and acceleration limits, configured workspace bounds,
and active signed-distance collision constraints enter the optimization. The
feasibility phase temporarily permits internal elastic slack; final validation
never accepts that slack. Newly encountered contacts become distance constraints
for later subproblems.

Velocity/acceleration default to `velocity_limits` / `acceleration_limits` in the
robot JSON. An omitted limit remains unbounded; pass the CLI options when it
must be enforced. `--max-velocity` and `--max-acceleration` accept either one
scalar or a model.nv vector, in the existing model's DOF order. Collision checks
follow `collision_check` and `penetration_tolerance` in the robot configuration;
a model with collision checking disabled has no collision certificate.

The active optimization coordinates currently support scalar hinge/slide
joints, including a scalar-joint torso. Active ball joints and active floating
base coordinates are rejected explicitly. All inactive coordinates remain at
the configured neutral, including any locked floating root.

`--initial-qpos` supplies a hard frame-zero anchor. It must already be valid and
satisfy the first target. Endpoint rest conditions and an incoming velocity are
not assumed. This command solves complete offline trajectories; sequential
execution needs its own boundary-state handling.

If qpos/joint_pos is supplied, it is an initialization that optimization may
change. If no EEF targets are present, its FK defines the targets. This differs
from `search`, which preserves an explicitly supplied joint trajectory.

## Results and limits

Successful paths pass `omnik.ik_gen.trajectory.complete_trajectory`, including
true FK, model validity, sampled edge tracking/collision, interval velocity,
centered acceleration, and the optional initial anchor. Distinct full paths
are retained using RMS tangent-space distance over the complete trajectory.
Optimization is local and uses finitely many starts; returning fewer than K
paths is valid. Failure means no verified solution was found within this run's
budget, and does not establish mathematical infeasibility.

Output follows the existing search dataset contract:

- `qpos`, `qvel`, `qacc`: `[K,T,nq/nv]` as appropriate.
- `eef_poses`, `position_error_m`, `orientation_error_rad`: per-path actual FK
  and target errors; target poses and masks are preserved separately.
- `interval_qvel`: `[K,T-1,nv]`; `time_s`, `dt_s`, `fps` preserve the clock.
- Named joint fields, model fingerprint, path costs, and JSON diagnostics.

Each successful NPZ is compatible with the existing `dataset` command. The JSON
report includes successful files and failure diagnostics. Exit status is 0 when
all episodes succeed, or 2 if any fail. Failed solves never write a fake or
partial successful trajectory.

`--max-seconds` is a cooperative per-episode optimization budget, including warm
starts. An individual IK/conic operation returns before the budget is checked;
final nonlinear verification still completes. A last accepted path can be
saved after timeout only if it passes that verification. `--max-iterations`
bounds each restart. `--nodes` distributes independent episodes.

The original timing is kept; the solver does not retime to evade rate limits.
Frame and edge sampling do not prove continuous collision freedom or dynamic
balance. Metadata records these limits explicitly.

## References

- ROTO: https://github.com/qiayuanl/roto
- Clarabel's quadratic conic interface: https://clarabel.org/stable/python/getting_started_py/
