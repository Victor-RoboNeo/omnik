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

IK Gen is our own offline inverse-kinematics library, inspired by PolicyIK: an end-effector trajectory is turned into whole-body joint supervision instead of one analytic IK solution. We first sample a finite library of valid configurations. For each frame, search retrieves a few nearby library seeds, refines them onto the recorded wrists, and keeps several of those poses. A finite beam search then links the poses across time. Its cost is squared joint velocity plus squared acceleration, so the surviving paths stay smooth, and it returns up to `--top-k` complete paths. The beam only sees the retained seeds, so this is not every IK solution and not a continuous-space global optimum.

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
  --position-tolerance 0.01 --orientation-tolerance-deg 2 \
  --max-edge-evaluations 200000
```

That writes `../datasets/umi_cloth_fold_test/episode_000000_joint.npz`. To search the whole dataset:

```bash
python -m omnik.omni_ik search \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --library outputs/ik_gen/bi_home_library_200k.npz \
  --input datasets/umi_cloth_fold_test \
  --fps 30 \
  --top-k 8 --candidates 16 --retrieval-count 16 --beam-width 64 \
  --nodes 16 \
  --position-tolerance 0.01 --orientation-tolerance-deg 2 \
  --max-edge-evaluations 200000

python -m omnik.omni_ik search \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --library outputs/ik_gen/bi_home_library_200k.npz \
  --input datasets/umi_cloth_fold_test_few \
  --fps 30 \
  --top-k 2 --candidates 4 --retrieval-count 4 --beam-width 8 \
  --nodes 4 \
  --position-tolerance 0.01 --orientation-tolerance-deg 2 \
  --max-edge-evaluations 200000
```

`--nodes` is how many trajectories to search at once. `1` searches one episode at a time and keeps the frame progress bar. That writes `datasets/umi_cloth_fold_test/joints/episode_000000.npz` and one file per remaining episode. One failed episode does not remove results that already succeeded. `--input` can also be a named-joint motion directory; `--clip` selects one clip there and does not apply to these NPZ files or to a folder.

What the flags do:

- `--top-k` is how many full paths to keep. The saved `qpos` has shape `[P, T, nq]`, with `P <= top-k`.
- `--candidates` is how many refined joint solutions to keep at one frame. `--retrieval-count` is how many library rows are retrieved as seeds for that frame. It must be at least `--candidates`.
- `--beam-width` is how many partial paths survive from one frame to the next. It must be at least `--top-k`. A feasible path can be pruned here, so the result is not every IK solution and not a continuous-space global optimum.
- A frame is accepted only when every constrained end effector is inside 1 cm and 2°, the configuration is inside joint limits, and penetration stays within the config tolerance. NaN position or quaternion blocks are unconstrained.
- An edge between two frames is rejected when it exceeds the config velocity limit (3 rad/s) or acceleration limit (30 rad/s²), when an interior sample is invalid, or when the interpolated end effector leaves the same tolerance. Interior samples use linear positions and shortest-arc quaternion slerp. This does not certify continuous collision freedom.
- The path cost is a weighted integral of squared interval velocity and squared interior acceleration. Returned paths are ordered by that cost.
- Every kept path is checked again with `ik_gen` completion. If none pass, the command fails and does not write a partial trajectory. `--max-edge-evaluations` is the budget for those edge checks.

`--initial-qpos initial.npy` pins frame 0 to a finite `qpos` vector of length `nq`. That pose must already meet the first-frame target. These relative episodes start at the home end-effector pose, so the library neutral pose already satisfies frame 0 and the flag can be omitted.

The output NPZ stacks one entry per path for `qpos`, `qvel`, `qacc`, `joint_pos`, `eef_poses`, `position_error_m`, and `orientation_error_rad`. `path_cost[P]` is the search cost. `time_s[T]` is the resampled clock. `metadata_json` records `returned_paths`, `requested_top_k`, and the tolerances.

`ik_gen complete` is the single-path variant. It keeps the original timestamps, does not resample, and writes `qpos` with shape `[T, nq]`. Its `--candidates` flag is still only the per-frame seed count. Use `search` when one end-effector trajectory should produce several joint solutions.

