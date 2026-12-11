# FK trajectory policy with FlashSAC

This is a model-free training path. The policy sees the next EEF targets,
current joint positions and velocities, samples bounded joint-position goals,
and receives an exact-FK reward. Environment transitions, FK, collision checks
and rewards run under `torch.no_grad()`. The actor learns through the SAC
critic objective. There is no learned world model or privileged IK answer.

## Run on BASAL

```bash
cd /data/home/zhangwenjie/victor/omnik_ws/omnik
bash script/train_fk_policy.sh /absolute/path/to/dataset
```

The script defaults to `src/omnik/ik_gen/examples/bi_home.json`. An explicit robot
JSON is the optional second positional argument. `FK_DEVICE=cuda:0`,
`FK_RUN_DIR=/absolute/path/to/run` and `FK_PYTHON=/absolute/path/to/python` override
the defaults. Additional CLI arguments follow the robot JSON. Existing nonempty
checkpoints are protected; use a new run directory or an explicit `--resume`.

Use `FK_GPUS` to train one policy jointly on multiple local GPUs:

```bash
# Two GPUs: 2048 environments per GPU, 4096 environments in total.
FK_GPUS=0,1 FK_RUN_DIR=/absolute/path/to/run_2gpu \
  bash script/train_fk_policy.sh /absolute/path/to/dataset --num-envs 2048

# Four GPUs: 2048 environments per GPU, 8192 environments in total.
FK_GPUS=0,1,2,3 FK_RUN_DIR=/absolute/path/to/run_4gpu \
  bash script/train_fk_policy.sh /absolute/path/to/dataset --num-envs 2048
```

`FK_GPUS` is a nonempty list of unique CUDA indices and sets
`CUDA_VISIBLE_DEVICES`. The launcher starts one process per selected GPU with
`torch.distributed.run`; local rank selects each process's CUDA device. Leave
`FK_GPUS` unset to retain the original single-process `FK_DEVICE` behavior.
An explicitly empty GPU list, duplicate indices, or a conflicting CPU device
is rejected. `FK_GPUS=0` also works.

Each GPU has independent environments, exploration noise and a local replay
buffer. Gradients of the actor, twin critic and entropy temperature are averaged
before optimization, while batch-normalization moments and reward-normalization
statistics are synchronized across ranks. All ranks train the same policy.
Only rank zero writes shared metrics and checkpoints. Inference can load that
common checkpoint on one GPU without launching distributed training.

The configuration and CLI keep `num_envs`, `batch_size` and `replay_capacity`
**per GPU**. `total_steps`, `warmup_steps`, logging intervals and checkpoint
intervals count **global transitions across all GPUs**. For example,
`num_envs=1024` on four GPUs collects 4096 transitions per vector step, and
`batch_size=2048` uses 8192 transitions across all ranks per gradient update.
Replay capacity and most environment buffers consume their configured memory
on every GPU. Increasing GPU count changes the global batch and sampling rate;
the speedup depends on collision work, model size and communication overhead.

Equivalent direct entry point:

```bash
.venv/bin/python -m omnik.omni_ik.fk_policy train \
  --input /absolute/path/to/dataset \
  --robot-config src/omnik/ik_gen/examples/bi_home.json \
  --run-dir /absolute/path/to/run \
  --config src/omnik/omni_ik/fk_policy/flashsac.json \
  --device cuda:0
```

`--dry-run` validates inputs on CPU without allocating replay or starting GPU
training. `print-config` prints every editable field. `total_steps` counts
transitions across all environments, not vector-environment calls. The final
batch may exceed that budget by less than `num_envs * world_size`.

## Inputs and state

Dataset roots prefer `check/smooth/*.npz`, then `smooth/*.npz`, then
`joints/*.npz`; a direct NPZ directory/file also works. Smoothed sources need no
IK labels. Adjacent local deltas follow the existing GD preparation: integrate
from default FK, include delta[0], then resample at `fps`. Targets remain fixed
for the whole rollout. Published joint files use `target_eef_poses`, never the
solved path's actual `eef_poses`. All real frames require two EEF positions and
orientations, and each episode starts at the configured default pose.

The observation consists of normalized active joints, active joint velocity,
current EEF xyz/rotation6d, a masked future EEF preview relative to current EEFs,
remaining fraction and path-status flags. Its dimension is
`2*A + 9*E + 11*future_steps*E + 3` (145 for A=18, E=2, preview=4).

The controlled joints are configured in
`src/omnik/ik_gen/examples/bi_home.json` under `active_joints`. This list also
sets action order. It currently contains four torso joints and seven joints
per arm. `neutral_joints` sets the default pose, not the controlled-joint list.
Changing active joints changes the policy/action specification; train a new
policy for that specification instead of resuming an incompatible checkpoint.

Actions are tanh-bounded normalized **absolute active-joint goals**. Their
scale/offset is the intersection of configured and native joint ranges, in the
existing neutral chart. The ideal executor reaches each goal in one dt; all
inactive coordinates remain at default. This models kinematic trajectory
mapping, not actuator lag or contact dynamics.

## Rewards to edit

Edit `flashsac.json` or provide another JSON. Weights are independent from
success tolerances. Dense rewards are rates multiplied by dt; the terminal
event reward is not multiplied by dt.

* EEF xyz and SO(3) angle use a unit plateau then an inverse-quadratic tail.
  The worse hand determines each metric, so an accurate hand cannot hide an
  inaccurate hand. Default full-reward thresholds: 5 mm and 3 degrees.
* Velocity is `(q_next-q_current)/dt`. Edit
  `velocity_full_reward_rad_s` (placeholder 0.05), the largest speed still
  receiving maximum smoothness reward, and `velocity_decay_rad_s`.
* Acceleration is `(q_next-2*q_current+q_previous)/dt**2`. Edit
  `acceleration_full_reward_rad_s2` (placeholder 0.1) and
  `acceleration_decay_rad_s2`. The first action has no three-frame acceleration
  reward; reset histories never cross episodes. Each smoothness weight is 0.1.
* Default-pose penalty is `0.01 * mean(clamp(((q-q_default)/joint_scale)**2,0,1))`.
  Each joint saturates independently, and the total penalty is bounded by 0.01.
* A complete path receives **50 / 5 / 1 once** for its worst passing tier
  (Tier 1 / 2 / 3), at its last real target, only when every
  real frame passed both hands' tolerances, active joint bounds, optional hard
  motion limits and all configured geometric collision checks. Earlier failure
  permanently invalidates this episode's event reward. Padding earns nothing.
  Configure `complete_tier1_path_bonus`, `complete_tier2_path_bonus`, and
  `complete_tier3_path_bonus` in the training JSON; the bonuses do not stack.

`velocity_success_limit_rad_s` and `acceleration_success_limit_rad_s2` default to
null: the corresponding terms are smoothness rewards, not hard limits. Set
these fields when motion limits must also gate the whole-path bonus. The
default xyz success threshold is 2 cm, orientation 3 degrees.

CUDA collision checking uses MuJoCo-Warp narrowphase over the robot's configured
native collision geometry and filters, plus three interior samples on each
commanded edge. Contact/broadphase buffer overflow fails closed. Collision
configuration must be enabled; no unchecked path can earn the event bonus.
These are sampled checks, not a continuous collision certificate. CPU checking
is an explicit reference path; CUDA never silently falls back to per-step CPU
checks. All targets, replay and training histories remain on the chosen GPU.

## Algorithm and performance

The learner is adapted from MIT-licensed Holiday-Robot/FlashSAC, commit
`87edc9061150ae9e962dd84e6544e27a1554b3ab`:
https://github.com/Holiday-Robot/FlashSAC

It retains unit-normalized residual networks, UnitBatchNorm/RMS normalization,
twin categorical Q, clipped-distribution Bellman targets, joint current/next
batch normalization, learned entropy temperature and temporally repeated
power-law exploration noise. The full upstream notice is in `networks.py`.
SAC contributes entropy regularization; robot-task rewards are defined here.

This integration uses one-step replay, per-environment noise reset, BF16 mixed
precision, gradient guards and optional compilation. Compact default networks
are actor width 128 and critic width 256, two residual blocks each. These are
task-specific choices, not a claim to reproduce published locomotion results.
The supplied configuration uses gamma=0.995 for long clips. Raw rewards enter
replay and are scaled together at sampling time; the sparse bonus is not clipped
away. Distributional value-support saturation is logged as `target_edge_mass`.

The launcher uses `flashsac.json`, configured for **2048 environments per GPU**,
batch 2048, 8 critic updates per vector step, replay capacity 1280000 per GPU,
and `flashsac.bc_alpha=0.12`. These three learning settings align the old
PolicyIK run's replay-action BC coefficient, sampled replay transitions per new
transition, and replay history measured in control steps:

| Per-GPU setting | 1024-env PolicyIK reference | Supplied 2048-env configuration |
|---|---:|---:|
| Batch | 2048 | 2048 |
| Updates per vector step | 4 | 8 |
| Replay capacity | 640000 | 1280000 |
| Replay samples / new transition | 8 | 8 |
| Replay history in control steps | 625 | 625 |
| Replay-action BC coefficient | 0.12 | 0.12 |

For another environment count `N`, maintain these ratios with
`updates_per_batch * batch_size / N = 8` and `replay_capacity = 625 * N`.
Changing only `--num-envs` does not automatically adjust the JSON's updates or
capacity. The server JSON already specifies `future_steps=5`; this alignment
preserves it. With 167-D observations and 18-D actions, the supplied replay uses
about 1726 MiB (1.69 GiB) per GPU, excluding networks and collision buffers.
BC regularizes the actor toward replay actions, rather than expert IK labels.
At the current 30 Hz, 625 steps span about 20.83 seconds; the old 60 Hz setup
covered 10.42 seconds. This alignment is in control steps, not elapsed time.

Only these sampling/BC settings and the launcher's environment default were
changed in this alignment. The action definition, critic architecture, rewards,
learning rate, preview and control frequency retain this FK implementation's
settings. Configuration is read at process startup; an existing training process
keeps its loaded settings. To use the changed settings, start a new run directory.
Strict `--resume` rejects a checkpoint whose training settings differ.

The default eager execution avoids compiler startup cost. `compile_fk` can be
enabled for long jobs. `flashsac.use_compile` currently supports single-GPU
learning; leave it false for distributed learning. Throughput and quality depend
on the actual robot and trajectory.

`metrics.jsonl` aggregates environment statistics across GPUs. Actor and critic
losses are averaged over their actual updates in each logging interval, so
the actor's lower update frequency does not discard its loss record.

## Checkpoints, evaluation and inference

A run writes `resolved_config.json`, `metrics.jsonl`, `checkpoint.pt` and
`summary.json`. Checkpoints include robot/action/observation semantics, model
weights, optimizers, reward statistics, random states and noise state. `--resume`
is an optimizer warm restart with matching robot, data and training settings
(except the extendable global step budget): replay and episode histories are
recollected, so it is not bit-for-bit continuation.
Distributed restarts also recollect each rank's exploration noise and local
episode-return accumulator; shared model, optimizer and reward-statistic state
is restored from the common checkpoint. The global `total_steps` budget may be
increased, and a warm restart can use another GPU count while retaining the
remaining per-GPU configuration, robot and data. Changing GPU count changes the
global batch and sampling rate.

```bash
.venv/bin/python -m omnik.omni_ik.fk_policy evaluate \
  --checkpoint /absolute/path/to/run/checkpoint.pt \
  --input /absolute/path/to/heldout_dataset \
  --robot-config src/omnik/ik_gen/examples/bi_home.json \
  --device cuda:0 --native-audit \
  --output /absolute/path/to/run/evaluation.json
```

Evaluation runs complete paths from default, without joint references. It
reports whole-path success, maximum position/orientation/velocity/acceleration
and sampled collision status. `--native-audit` independently checks native FK
and every sampled incoming edge, including default-to-first-action.

```python
from omnik.omni_ik.fk_policy.policy import FKPolicy

policy = FKPolicy.load("/absolute/path/to/checkpoint.pt", device="cuda:0")
# qpos [B,nq], qvel [B,nv], eef_preview [B,H,2,7], xyz+wxyz in spec eef order.
q_goal = policy.joint_goals(qpos, qvel, eef_preview,
                          remaining_fraction=remaining_fraction,
                          prefix_all_pass=prefix_all_pass)
```

Only available preview frames are marked valid; H may be 1..future_steps.
`act(state, targets)` instead returns normalized active goals, using full
neutral-chart state `[q_chart,qvel]`. Inference is deterministic by default.
