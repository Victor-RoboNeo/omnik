# omnik

```text
src/omnik/omni_ik/
├── __main__.py          # 命令行
├── data/                # 机器人配置、轨迹编码、IK 搜索、transition
├── env/                 # 想象展开、关节执行、可微运动学、物理采集
├── policy/              # 策略训练、推理、评估、PolicyIK 导出
├── runner/              # 在线采集、序列窗口、分布式训练
└── world_model/         # 速度增量 world model，以及可选的关节 token
```

## 运行前

在 `omnik_ws` 下执行。`omnik/.venv` 没有装完，不要往里面补包。使用已经装好依赖的解释器：

```bash
cd /data/home/zhangwenjie/victor/omnik_ws
export PYTHONPATH="$PWD/omnik/src:$PWD/mjlab_research/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=disable
PY=/data/home/zhangwenjie/victor/omniik/supermimic/.venv/bin/python

"$PY" -m omnik.omni_ik --help
"$PY" -m omnik.omni_ik <子命令> --help
```

下面的命令都把 `python` 写成 `"$PY"`。训练命令加上 `TORCH_COMPILE_DISABLE=1` 可以跳过编译。已有输出文件时加 `--force` 才会覆盖；`generate` 和 `demo` 需要空目录。

## 共用参数

| 参数 | 默认 | 用在 |
| --- | --- | --- |
| `--output` | 必填 | 除 `prepare` 在自己的参数里要求外，其余子命令都要 |
| `--force` | 关 | 全部子命令，允许覆盖已有输出 |
| `--robot` | 必填 | `build` `generate` `search` `train-tokenizer` `encode` `dataset` `collect-dynamics` `infer` |
| `--robot-config` | 无 | `train-world-model` `train-policy`；轨迹目录对应的机器人 JSON |
| `--fps` | `30` | `generate` `search` `train-tokenizer` `encode` `dataset` `collect-dynamics` |
| `--device` | `cpu` | `train-tokenizer` `encode` `train-world-model` `train-policy` `demo` `condition-policyik` `infer` |
| `--steps` | `1000` | `train-tokenizer` `train-world-model` `train-policy` `demo`。恢复训练时这是累计目标步数 |
| `--batch-size` | world model 和 policy 为 `2048`，其余为 `256` | 同上四个训练命令 |
| `--resume` | 无 | `train-world-model` `train-policy` |
| `--save-interval` | `1000` | `train-world-model` `train-policy` |

## 子命令

检查整条链路。100 步只验证能跑通：

```bash
TORCH_COMPILE_DISABLE=1 "$PY" -m omnik.omni_ik demo \
  --output outputs/demo_goal_30hz --samples 2000 \
  --clips 4 --frames 65 --steps 100 --batch-size 128 \
  --trajectory-length 5 --device cpu
```

| 子命令 | 作用 | 参数 |
| --- | --- | --- |
| `prepare` | 由 URDF/MJCF 写出机器人配置 | `--model` `--output` `--options` JSON |
| `build` | 采样配置库 | `--samples` `200000` `--seed` `0` |
| `generate` | 生成平滑关节片段 | `--library` `--clips` `8` `--frames` `61` `--motion-scale` `0.08` `--seed` `0` |
| `search` | 按末端轨迹搜索连续关节路径 | `--input` `--library` `--clip` `--top-k` `8` `--candidates` `12` `--retrieval-count` `48` `--beam-width` `64` `--max-edge-evaluations` `200000` `--position-tolerance` `0.01` `--orientation-tolerance-deg` `2` `--initial-qpos` |
| `dataset` | 把关节路径做成 transition | `--paths` 一个或多个 npz |
| `merge` | 合并 transition | `--input` 一个或多个 npz |
| `collect-dynamics` | 采集 MuJoCo PD 响应 | `--paths` `--actuated-joints` `--kp` `50` `--kd` `5` `--force-limit` `40` `--substeps` `10` |
| `train-world-model` | 训练速度增量模型 | `--dataset` `--robot-config` `--horizon` `8` `--num-batches` `10` `--hidden-dims` `2048 2048 2048` |
| `train-policy` | 训练末端轨迹到关节目标的策略 | 见下一节 |
| `infer` | 由末端轨迹和实测状态输出关节位置目标 | `--policy` `--input` `--clip` `--initial-qpos` `--initial-qvel` |
| `train-tokenizer` | 可选，拟合关节 token | `--paths` `--chunk-size` `8` `--latent-dim` `32` `--codebook-size` `128` |
| `encode` | 可选，把路径编成 token | `--paths` `--tokenizer` |
| `export-policyik` | 导出 FlashSAC encoder | `--network` `--checkpoint` `--manifest` |
| `condition-policyik` | 给数据集补 PolicyIK latent | `--dataset` `--encoder` `--observations` |

当前位置目标训练不需要 `train-tokenizer` 和 `encode`。旧的速度 action checkpoint 不能直接 `--resume`。

训练的 `--dataset` 可以直接读取完整轨迹 NPZ 文件夹：每个文件保存一条完整路径 `qpos[T,nq]`，或同一源轨迹的多个候选 `qpos[P,T,nq]`。传入生成这些路径时使用的 `--robot-config`；下面示例使用 `outputs/my_robot/robot.json`。Dataset 载入后才按 source/candidate 切训练窗口，不跨源轨迹或候选拼接，不需要先合并为 `transitions.npz`。旧的单文件 `transitions.npz` 输入仍兼容。

### 训练 world model

```bash
"$PY" -m omnik.omni_ik train-world-model \
  --dataset outputs/my_robot/paths \
  --robot-config outputs/my_robot/robot.json \
  --output outputs/my_robot/world_model.pt \
  --steps 10000 --horizon 8 --num-batches 10 --batch-size 2048 \
  --hidden-dims 2048 2048 2048 --save-interval 100 --device cuda:0
```

### 训练策略

```bash
"$PY" -m omnik.omni_ik train-policy \
  --dataset outputs/my_robot/paths \
  --robot-config outputs/my_robot/robot.json \
  --world-model outputs/my_robot/world_model.pt \
  --output outputs/my_robot/inverse_policy.pt \
  --steps 10000 --horizon 32 --num-batches 1 --batch-size 4096 \
  --trajectory-length 5 --history-length 1 \
  --num-envs 2048 --replay-capacity 1000 --replay-ratio 16 \
  --wm-batch-size 1024 --wm-num-batches 10 \
  --hidden-dims 2048 1024 512 256 \
  --save-interval 100 --device cuda:0
```

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--dataset` `--world-model` `--output` | 必填 | 完整轨迹 NPZ 目录（兼容旧 transition 文件）、已训练 world model、策略 checkpoint |
| `--robot-config` | 无 | 目录输入提供配套机器人 JSON，用于构造状态、速度和 TCP；旧数据缺少运动学时也可补全 |
| `--trajectory-length` | `5` | 每个控制周期看到的末端目标个数 |
| `--history-length` | `1` | 策略使用的状态历史长度 |
| `--horizon` | `32` | 想象展开步数 |
| `--num-batches` | `1` | 每次策略更新的 batch 数 |
| `--num-envs` | `2048` | 每个 rank 的采集环境数 |
| `--replay-capacity` | `1000` | 每个环境保留的时间帧数 |
| `--replay-ratio` | `16` | 采集步和 learner 更新的比例 |
| `--wm-horizon` | 空 | 覆盖 world model 更新窗口；默认沿用 checkpoint |
| `--wm-batch-size` | `1024` | world model 的 minibatch |
| `--wm-num-batches` | `10` | 每次采集后的 world model 更新次数 |
| `--hidden-dims` | `2048 1024 512 256` | 策略 MLP 宽度 |

### 推理

```bash
"$PY" -m omnik.omni_ik infer \
  --robot outputs/my_robot/config.json \
  --policy outputs/my_robot/inverse_policy.pt \
  --input target.npz \
  --initial-qpos initial_qpos.npy --initial-qvel initial_qvel.npy \
  --device cpu --output outputs/my_robot/predicted_joints.npz
```

`--initial-qpos` 是长度为 `nq` 的 npy。省略 `--initial-qvel` 时初速为零。输出里的 `qpos_command` 交给位置控制器；`implied_qvel` 只用于检查位置跨度。

在线调用：

```python
from omnik.ik_gen import RobotModel
from omnik.omni_ik.policy.inference import TrajectoryJointController

robot = RobotModel("outputs/my_robot/config.json")
controller = TrajectoryJointController(robot, "outputs/my_robot/inverse_policy.pt")
command = controller.step(trajectory, measured_qpos, measured_qvel)
qpos_command = command["qpos_command"]
```

新的目标序列开始前调用 `controller.reset()`。

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
