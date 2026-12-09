# omnik

## OverView

Based on [PolicyIK]() and [Supermimic](), we build a general omni IK method for many kinds of robot, based on UMI data, we call it `omnik`.

In this work, we want anyone can train their controller for any robot with any UMI-only data easily.

## Installation
### Install UV (if not installed)
``` bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
```

### Install OmnIK
``` bash
mkdir ~/omnik_ws
git clone --recurse-submodules https://github.com/Victor-RoboNeo/omnik.git
git clone https://github.com/HybridRobotics/mjlab_research.git
cd omnik
uv sync
```

## Example Pipeline

In this example pipeline, we use data in the [Universal Manipulation Interface]() Work, and select a unfold subset fot test.

### Active Environment
```bash
cd ~/omnik_ws/omnik
source .venv/bin/activate
```

### Data Construction

`ik_gen complete` reads a directory recursively and solves each `.npz` once, keeping every frame and the original time axis. One dataset is one folder; one file is one continuous trajectory.

```text
datasets/
└── dataset_name/
    ├── episode_000.npz
    │   ├── eef_names           [K]          config names, e.g. left_wrist, right_wrist
    │   ├── eef_poses           [T, K, 7]    x, y, z, qw, qx, qy, qz
    │   ├── time_s              [T]          seconds, strictly increasing
    │   ├── pose_mode           scalar       absolute | relative
    │   ├── coordinate_frame    scalar       world | default_eef
    │   └── quaternion_order    scalar       wxyz
    ├── episode_001.npz
    │   └── same arrays
    └── episode_002.npz
        └── same arrays
```

Positions are meters. `time_s` can be replaced by a positive scalar `fps`. An xyz block and a quaternion block are each entirely finite or entirely NaN.

- UMI frame-to-frame increments: `pose_mode=relative`, `coordinate_frame=default_eef`. Frame 0 starts at `FK(robot.neutral)`, then `T_t = T_{t-1} @ delta_t`.
- Recorded world poses: `pose_mode=absolute`, `coordinate_frame=world`. A missing `pose_mode` with `coordinate_frame=world` is also read as absolute.

Names must match the robot config. Wrist-only input is valid; unspecified end effectors stay unconstrained and are filled by the solved whole-body pose.

### Data Download & Process
``` bash
cd ~/omnik_ws/omnik
python tests/test_data_download.py --root datasets/umi_cloth_fold_test
python tests/test_data_process.py --input datasets/umi_cloth_fold_test --eef-names left_wrist right_wrist
```
`--eef-names` is the left name, then the right name. Those strings are not read from the UMI archive. The archive only has `robot0_*` and `robot1_*` arrays; UMI's own convention maps `robot1` to the left gripper and `robot0` to the right, and the process script keeps that column order. The labels written into each episode's `eef_names` come from this flag.

They must be the keys of `end_effectors` in the robot JSON used to build the library and run search. In `src/omnik/ik_gen/examples/bi_home.json` those keys are `left_wrist` and `right_wrist`, bound to the MuJoCo sites `arm_left_tool` and `arm_right_tool`. A different robot uses whatever keys are in its own `end_effectors` object.

The script default, used when `--eef-names` is omitted, is `left_tcp` `right_tcp`. Change that permanent default in `tests/test_data_process.py`:

```python
parser.add_argument("--eef-names", nargs=2, default=["left_tcp", "right_tcp"], ...)
```

Replace the two default strings, still left then right. One command can override them without editing the file, as the example above does for `bi_home.json`. Search matches names exactly and does not rename `left_tcp` to `left_wrist`.

### IK Generation with IK_Gen

IK Gen is our own offline inverse-kinematics library, inspired by PolicyIK: an end-effector trajectory is turned into whole-body joint supervision instead of one analytic IK solution. We first sample a finite library of valid configurations. Search retrieves and refines library seeds at frame zero, then continues from reachable preceding poses. If continuation fails, it retrieves fresh solutions and re-searches the preceding 0.5–1 second window. The beam retains both low-cost histories and distinct whole-body poses. Its cost is squared joint velocity plus squared acceleration, so the surviving paths stay smooth, and it returns up to `--top-k` complete paths. The beam only sees the retained seeds, so this is not every IK solution and not a continuous-space global optimum.

#### Build the library

Run this once. `--samples 200000` is the number of configurations to keep, not the number of random draws. Sampling stops at that count or at the attempt budget, which defaults to 20 attempts per requested sample. A library only loads with the config that built it.

```bash
cd ~/omnik_ws/omnik
source .venv/bin/activate
python -m omnik.ik_gen build \
  --config src/omnik/ik_gen/examples/bi_home.json \
  --output outputs/ik_gen/bi_home_library_200k.npz \
  --samples 200000 \
  --voxel-size 0.05 --max-per-cell 8 --min-joint-distance 0.05 \
  --seed 0
```

#### Search episodes

`search` reads one NPZ or every top-level `.npz` in a folder, resamples each trajectory, and writes one NPZ containing up to `--top-k` complete paths. The default `--fps 30` rebuilds each episode on `t = 0, 1/30, 2/30, ...` and drops a short leftover tail; it does not keep the source 60000/1001 Hz grid. Pass another positive `--fps` to change that grid.

`--output` can be omitted. A single trajectory is written beside itself as `episode_000000_joint.npz`. A folder is written to a new `joints/` directory inside that folder, keeping each original file name. Pass `--output` to choose another NPZ or another directory. Files already named `*_joint.npz` are not searched again.

```bash
python -m omnik.omni_ik search \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --library outputs/ik_gen/bi_home_library_200k.npz \
  --input datasets/umi_cloth_fold_test/episode_000000.npz \
  --fps 30 \
  --top-k 8 --candidates 12 --retrieval-count 48 --beam-width 64 \
  --position-tolerance 0.02 --orientation-tolerance-deg 5 \
  --max-edge-evaluations 200000
```

That writes `../datasets/umi_cloth_fold_test/episode_000000_joint.npz`. To search the whole dataset:

```bash
python -m omnik.omni_ik search \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --library outputs/ik_gen/bi_home_library_200k.npz \
  --input datasets/umi_cloth_fold_test \
  --fps 30 \
  --top-k 8 --candidates 32 --retrieval-count 32 --beam-width 64 \
  --nodes 16 \
  --position-tolerance 0.02 --orientation-tolerance-deg 5 \
  --max-edge-evaluations 200000

python -m omnik.omni_ik search \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --library outputs/ik_gen/bi_home_library_200k.npz \
  --input datasets/umi_cloth_fold_test_few \
  --fps 30 \
  --top-k 2 --candidates 4 --retrieval-count 4 --beam-width 8 \
  --nodes 4 \
  --position-tolerance 0.03 --orientation-tolerance-deg 5 \
  --max-edge-evaluations 200000
```

`--nodes` is the number of trajectory worker processes, capped by the number of input episodes. `1` keeps the frame progress bar. With no `--clip`, each episode is searched as one complete trajectory. Add `--clip` (a boolean flag, with no numeric argument) to resolve relative poses and resample the whole input first, then independently search 2-second windows. Adjacent windows share one boundary frame; the final shorter window is retained. Clip outputs are named `episode_000000_clip_000000.npz`, etc. For a single input, `--clip --output` takes a directory; without `--output`, it uses `<episode>_clips/`. Folder inputs use `joints/` by default. Independently solved clips do not guarantee joint continuity across their boundary. Use `--overwrite` to replace existing search outputs (`--force` remains an alias). One failed episode or clip does not remove successful outputs. `--input` also accepts a named-joint motion directory containing one motion.

What the flags do:

- `--top-k` is how many full paths to keep. The saved `qpos` has shape `[P, T, nq]`, with `P <= top-k`.
- `--candidates` is how many refined joint solutions to keep at one frame. `--retrieval-count` is how many library rows are retrieved as seeds for that frame. It must be at least `--candidates`.
- `--beam-width` is how many partial paths survive from one frame to the next. It must be at least `--top-k`. A feasible path can be pruned here, so the result is not every IK solution and not a continuous-space global optimum.
- A frame is accepted only when every constrained end effector is inside 3 cm and 5°, the configuration is inside joint limits, and penetration stays within the config tolerance. NaN position or quaternion blocks are unconstrained.
- An edge is rejected when it exceeds an optional configured velocity or acceleration limit, an interior pose is invalid, or the interpolated end effector leaves its tolerance. EEF checks use discrete samples with linear positions and shortest-arc quaternion slerp. When collision checks are enabled, a separate adaptive distance/motion-bound check verifies the entire joint interpolation; collisions and intervals that cannot be verified within its budget are rejected. This covers the model's filtered MuJoCo collision pairs.

For T1 `bi_home.json`, all 48 geometries participate in collision filtering, with a 5 mm minimum surface clearance and zero allowed penetration. The model retains 20 gripper assembly exclusions and adds 8 explicitly documented compound-joint assembly exclusions in `t1_kinematic.xml`; those excluded pairs are outside the checks. Mesh dimensions and transforms are unchanged. Existing libraries/joint datasets must be regenerated or revalidated with this model; the model fingerprint changes.
- The path cost is a weighted integral of squared interval velocity and squared interior acceleration. Returned paths are ordered by that cost.
- Every kept path is checked again with `ik_gen` completion. If none pass, the command fails and does not write a partial trajectory. `--max-edge-evaluations` is the budget for those edge checks.

`--initial-qpos initial.npy` pins frame 0 to a finite `qpos` vector of length `nq`. That pose must already meet the first-frame target. These relative episodes start at the home end-effector pose, so the library neutral pose already satisfies frame 0 and the flag can be omitted.

The output NPZ stacks one entry per path for `qpos`, `qvel`, `qacc`, `joint_pos`, `eef_poses`, `position_error_m`, and `orientation_error_rad`. `path_cost[P]` is the search cost. `time_s[T]` is the resampled clock. `metadata_json` records `returned_paths`, `requested_top_k`, and the tolerances.

`ik_gen complete` is the single-path variant. It keeps the original timestamps, does not resample, and writes `qpos` with shape `[T, nq]`. Its `--candidates` flag is still only the per-frame seed count. Use `search` when one end-effector trajectory should produce several joint solutions.

#### Build candidates along the input trajectory

`build2` takes a trajectory directory and matches the local EEF motion between adjacent frames. It creates EEF target proposals around the requested motion from each preceding reachable joint pose, solves them with local numerical IK, and connects accepted joint poses into complete paths. Absolute EEF targets and the first frame's EEF pose are not constraints. It does not require a workspace library or a preceding `build` command. Each episode is normalized and resampled as a whole at 30 Hz; frames from different episodes are never connected.

```bash
python -m omnik.omni_ik build2 \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --input datasets/umi_cloth_fold_test \
  --input-basis pico \
  --output outputs/ik_gen/bi_home_build2 \
  --fps 30 --candidates 16 --top-k 8 --beam-width 64 \
  --position-radius 0.01 --orientation-radius-deg 1.5 \
  --ik-iterations 80 --attempts-per-frame 1000 \
  --position-tolerance 0.02 --orientation-tolerance-deg 3 \
  --max-edge-evaluations 2000000 \
  --nodes 1 --seed 0
```

The first joint pose is fixed to input `qpos[0]` when provided, otherwise to the configured neutral pose. Only `robot.valid` is checked there: the first input EEF pose and the frame-zero delta are ignored, and no IK or refinement initializes the robot. Use `--candidates 8` to retain at most eight distinct joint poses at subsequent frames, or `16` for at most sixteen. Each continuation frame uses the full `--attempts-per-frame` proposal budget (1000 by default), even after enough candidates have been found. For each reachable parent, the exact unperturbed EEF target is tried first; the remaining proposals perturb EEF translation within `--position-radius 0.01` metres and orientation within `--orientation-radius-deg 1.5` degrees. Every proposal is solved by `robot.refine`, initialized from its corresponding parent's joint pose, with at most `--ik-iterations 80` iterations. IK uses 1 mm / 0.2° precision, or tighter values if the acceptance tolerances require them. It respects active-joint limits and keeps locked joints fixed. Proposal radii must not exceed their corresponding acceptance tolerances. This replaces random perturbation and rejection sampling in the full joint space.

For each hand and continuation frame `t`, the input local increment is `delta_target[t] = inverse(T_input[t-1]) @ T_input[t]`. Its unperturbed target for a parent is `T_FK(q_prev) @ delta_target[t]`. A solved proposal `q` produces `delta_actual = inverse(T_FK(q_prev)) @ T_FK(q)`. Final FK translation and shortest-arc rotation errors are measured against the original, unperturbed requested increment and must stay within `--position-tolerance 0.02` metres and `--orientation-tolerance-deg 3` degrees. The perturbed EEF target guides IK and does not replace this acceptance target. Collision and connection checks still apply. Candidates and beam paths prioritize delta tracking error, then joint smoothness, so a small requested movement is not treated as equivalent to standing still merely because both fall inside the acceptance tolerance. Later frames use their actual reachable parents, without a global fresh seed or restart from neutral.

Relative EEF inputs default to `--input-basis pico`. Before normalization and resampling, `build2` applies the fixed basis change `M = [[0,-1,0],[-1,0,0],[0,0,-1]]`: `delta_p_robot = M @ delta_p_pico` and `delta_R_robot = M @ delta_R_pico @ M.T`. This swaps x/y and negates all three axes. For wxyz quaternions the same rotation mapping is `(w,x,y,z) -> (w,-y,-x,-z)`. Local deltas are then extracted from adjacent resampled poses. Relative input already in the robot basis must use `--input-basis robot`. Explicit absolute/world inputs bypass this basis mapping and supply local deltas from adjacent poses directly; their absolute placement does not constrain the robot. Relative inputs require wxyz quaternion order, and the `input_basis_transform_json` marker prevents applying this mapping twice.

The beam checks frame connections and keeps paths with small delta errors and distinct postures. There is no window recovery: if no reachable candidate survives at a frame, the episode is reported as failed. Successful episodes are written to `joints/<episode>.npz`, retaining fields such as `qpos`, `qvel` and `qacc`; trajectory-local candidates are written separately to `libraries/<episode>.npz`. The new `target_eef_deltas`, `delta_position_error_m`, and `delta_orientation_error_rad` fields describe the local tracking task. `step_target_eef_poses` records the per-candidate target for each step, obtained by applying the requested delta to that candidate's actual parent EEF pose. The existing `target_eef_poses` field is only a nominal trajectory integrated from the initial joint pose; its absolute error is not constrained, and drift can accumulate. `summary.json` records outputs and failures. `--nodes` processes independent episodes in parallel, and `--overwrite` replaces existing outputs (`--force` is an alias).

The existing training loader still treats EEF references as absolute tracking targets. This change only implements delta-based data generation; it does not change training or automatically align the loader and reward with these new delta fields.

`--candidates` is an upper bound: IK can find fewer distinct poses. This is finite local numerical IK followed by discrete kinematic path checks; it does not enumerate all IK branches, certify a global motion plan, or check dynamic stability. The finite proposal and edge budgets do not guarantee a solution for every reachable target, and target jumps, joint limits or collisions can still prevent a continuous path. Failed episodes are reported rather than saved as successful partial trajectories. A budget of 1000 numerical IK solves per continuation frame costs substantially more than 1000 FK evaluations; use the progress and summary to assess runtime on the chosen robot and trajectories.

### Train

Search writes the joint supervision. Training fits a controller that, at run time, reads an end-effector trajectory and the measured robot state and returns the next joint-position goal. The solved joints are the teacher, the tracking target, and the world-model action. They are not a network input, and this loop does not fit or consume a motion tokenizer.

`--dataset` is the `joints/` directory from a folder search, passed with the same robot JSON. One NPZ is one source episode. `qpos` shaped `[P, T, nq]` is P candidate paths; `[T, nq]` is one path. Training cuts windows inside a single source and a single candidate, in memory, and does not write a `transitions.npz`. Point it at `joints/`, not at the raw UMI folder and not at one searched NPZ: a lone search file does not yet contain transition rows.

Every file in that directory is a searched path for this robot on one fixed rate. The search above writes 30 Hz, and the rate is taken from each file's `time_s`. A path shorter than the requested window contributes no samples. If none are long enough, the command stops. The default world-model horizon of 8 needs 8 states on a path. A policy horizon of 32 needs 33 consecutive transitions. Twenty percent of source episodes are held out as whole episodes, seed 0. Every IK candidate of one episode stays in the same split. A directory with a single episode has no held-out split.

#### World model

The world model is a kinematic prior, not an actuator model. Each step it sees the current joint position in the neutral tangent chart, the current joint velocity, and the commanded next joint position. It predicts the velocity change. Position is integrated from that change, including ball and free joints.

```bash
python -m omnik.omni_ik train-world-model \
  --dataset datasets/umi_cloth_fold_test/joints \
  --robot-config src/omnik/ik_gen/examples/bi_home.json \
  --output outputs/omni_ik/bi_home_cloth/world_model.pt \
  --steps 1000 --batch-size 2048 --horizon 8 --num-batches 10 \
  --hidden-dims 2048 2048 2048 \
  --device cuda
```

- `--robot-config` is required for a trajectory directory and must be the JSON that searched these files. Names, kinematics, and the model fingerprint are checked against that JSON.
- `--horizon` is the number of states in one autoregressive window. The loss scores the `horizon - 1` transitions in it, and each prediction is fed into the next step.
- `--steps` is the number of learner updates. Each update draws `--num-batches` minibatches of `--batch-size`. The defaults are 1000, 10, and 2048.
- `--hidden-dims` is the Dynamics MLP. The default is `2048 2048 2048`.
- `--device` defaults to `cpu`.

The command writes `world_model.pt` and `world_model.pt.metrics.json`. The metrics file has train and held-out tangent RMSE and joint-velocity RMSE over the full window. An existing output is left in place unless you pass `--force`.

To continue a run, repeat the same command with `--resume outputs/omni_ik/bi_home_cloth/world_model.pt`. `--steps` is the new total, so a checkpoint saved at 1000 continues under `--steps 5000`. The dataset bytes, hidden size, horizon, batch size, num batches, and seed must match the checkpoint. Adding or rewriting a file under `joints/` changes the dataset hash and breaks resume.

#### Policy

The actor reads a short end-effector preview and the measured robot state, and it outputs the next joint-position goal in the same neutral tangent chart. Training rolls that goal out inside the world model. Held-out scoring executes the goal directly and compares the resulting wrists with the recorded targets.

The robot JSON controls the output width and order through its active DOFs
(`active_joints`, plus any configured active ball/free-base coordinates).
For `bi_home.json`, the policy and world-model action input have 18 channels,
while the complete 35-DOF robot state remains 70 channels for FK and feedback.
Checkpoints store `action_dim` and `action_dof_indices`; a different active
selection or order is rejected when loading or resuming. Execution changes
only active coordinates, preserves inactive joint positions, and sets their
commanded velocity to zero. A previous 35-action checkpoint must be retrained
with its world model for the new 18-action configuration. Existing joint NPZ
files can be loaded directly; no IK regeneration is needed for this width change.

Keep this checkpoint in its own directory. Policy training also writes a refreshed `world_model.pt` beside the policy file. That file is the online copy. The `--world-model` path above has to remain the checkpoint whose dataset hash matches `joints/`.

```bash
python -m omnik.omni_ik train-policy \
  --dataset datasets/umi_cloth_fold_test/joints \
  --robot-config src/omnik/ik_gen/examples/bi_home.json \
  --world-model outputs/omni_ik/bi_home_cloth/world_model.pt \
  --output outputs/omni_ik/bi_home_cloth/policy/policy.pt \
  --steps 1000 --batch-size 256 \
  --num-envs 64 --wm-batch-size 128 \
  --replay-ratio 16 --history-length 1 --trajectory-length 5 --horizon 32 \
  --hidden-dims 2048 1024 512 256 \
  --device cuda
```

- `--dataset` and `--robot-config` are the same pair used for the world model. The world-model checkpoint stores a hash of that dataset, so a policy trained on a different directory or on a later copy of `joints/` is rejected.
- `--steps` counts control frames, not optimizer steps. Each frame advances `--num-envs` kinematic executions once. World-model and actor-critic updates are then taken from the replay. The log field `learner_updates` is the actor-update count.
- `--trajectory-length` is the number of upcoming end-effector targets in one observation. The default is 5, which is 5/30 s after the search above. Frames past the end of an episode are masked.
- `--action-chunk K` controls how many future active-joint goals one prediction returns (default: `1`). For `bi_home.json`, `K=1` returns `[B,18]`; `K=5` returns `[B,5,18]` (90 output scalars). Collection, imagined rollouts and held-out evaluation execute these goals one per control frame, replanning after K frames. Every chunk head therefore receives the corresponding future reward gradient. `--steps`, `--horizon` and discounting still count physical control frames; K must not exceed `--horizon`. The world model continues to receive one 18-channel action per frame. Changing K requires a newly trained policy output head; its value is stored in the checkpoint. The inference step returns the complete predicted chunk alongside its first command; live teleop replans each tick and executes that first command.
- `--history-length` is the number of robot states ending at the current frame. The default is 1.
- `--horizon` is the imagined rollout length. The default is 32, so a training path needs 33 consecutive transitions. `--wm-horizon` defaults to 8 and must stay between 2 and `horizon + 1`.
- `--num-envs`, `--batch-size`, and `--wm-batch-size` are per process. The defaults are 2048, 2048, and 1024. The command above lowers the first three so this cloth-fold subset can run on one GPU. A full run puts those three back to the defaults and raises `--steps`.
- `--hidden-dims` is the actor MLP. The default is `2048 1024 512 256`.
- `--replay-ratio` defaults to 16 and sets how many learner passes are drawn per collected control frame.

On two GPUs, launch that same command under `torchrun`. `--batch-size`, `--wm-batch-size`, and `--num-envs` stay per rank:

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m omnik.omni_ik train-policy \
  --dataset datasets/umi_cloth_fold_test/joints \
  --robot-config src/omnik/ik_gen/examples/bi_home.json \
  --world-model outputs/omni_ik/bi_home_cloth/world_model.pt \
  --output outputs/omni_ik/bi_home_cloth/policy/policy.pt \
  --steps 1000 --batch-size 256 \
  --num-envs 64 --wm-batch-size 128 \
  --replay-ratio 16 --history-length 1 --trajectory-length 5 --horizon 32 \
  --hidden-dims 2048 1024 512 256 \
  --device cuda
```

Writes, next to the policy checkpoint:

- `policy.pt`, including the actor, critic, and the world model used to resume
- `policy_best.pt`, replaced when held-out wrist tracking improves
- `world_model.pt`, the world model after the online updates
- `policy.pt.metrics.json`
- `evaluations/step_XXXXXXXXX.json`

A held-out wrist counts as reached inside 2 cm and 3°. Resume uses `--resume` on `policy.pt`, with `--steps` as the total control-frame count. Pass the original `--world-model` path again, not the refreshed `policy/world_model.pt` written beside the policy. The dataset bytes, that world-model file, the reward code, and the training flags stored in the checkpoint have to match.

#### Infer

Inference takes the end-effector trajectory and starts from the `neutral_joints` in the robot configuration. It does not read the searched joint file or the world-model path.

```bash
python -m omnik.omni_ik infer \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --policy outputs/omni_ik/bi_home_cloth/policy/policy.pt \
  --input datasets/umi_cloth_fold_test/episode_000000.npz \
  --output outputs/omni_ik/bi_home_cloth/episode_000000_command.npz \
  --device cuda
```

The input is resampled to the policy `dt` (1/30 s for this search). Command `t` is the joint position that should be reached at frame `t + 1`. `qpos_command` is that absolute MuJoCo `qpos`. `implied_qvel` is the velocity implied by ideally reaching the previous goal; it is a diagnostic, and the offline helper feeds each goal back as if it were reached. A hardware loop replaces that feedback with the measured state. Pass `--initial-qvel` when the measured velocity is known; otherwise it starts at zero.

The same `joints/` directory can instead be exported and trained with the flow-matching controller in `src/omnik/ik_flow/README.md`. That trainer reads one transition NPZ, so build it first:

```bash
python -m omnik.omni_ik dataset \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --paths datasets/umi_cloth_fold_test/joints/*.npz \
  --fps 30 \
  --output outputs/omni_ik/bi_home_cloth/transitions.npz
```

For `bi_home.json` that file is 18 DOF: state history `[B, 10, 36]` and a 5-frame joint goal `[B, 5, 18]`. The flow README has the train, eval, and infer commands.

## Teleop

Details in [README_TELEOP.md](./teleop/README_TELEOP.md)

Whole-trajectory IK with hard pose tolerances: see [build_roto](docs/build_roto.md).
