# ik_flow：10 帧 state history + 5 帧 EEF trajectory → 5 帧 joint goals

这是独立的 Flow Matching 模仿学习模块。标签来自已有 IK library 反解出的关节轨迹。训练同时优化 conditional flow matching（CFM）和短窗口的可微闭环跟踪 loss：让模型把自己生成的状态反馈到下一次求解，并对实际走出的 EEF 路径求导。训练步数按 optimizer update 计数。

网络复用 SuperMimic 的 `MultiEncoderAE`：trajectory encoder、32 维 tanh latent，以及 encoder/decoder 的 `2048 → 1024 → 512 → 256`、LayerNorm、GELU 均保持。使用一个 trajectory 分支；decoder 读取归一化并展平的 10 帧 history、带噪关节序列 `x_t` 和 flow time `t`，输出 5 帧关节空间的 flow velocity。积分后的结果是未来 5 个控制周期的关节位置目标，T1 共 70 个数。

## 输入和监督

当前 T1 双臂数据为 30 Hz，每条 transition 的输入是：

- `state[B,10,28]`：每帧 14 维关节位置 chart + 14 维关节速度，按 `s[t-9], …, s[t]` 从旧到新排列。
- `trajectory[B,5,22]`：5 个 EEF 目标采样，双手各为 xyz、rotation6d、位置/姿态约束 mask。
- `trajectory_mask[B,5]`：可用预瞄帧；末端 padding 不提供信息。

输出 `joint_goal[B,5,14]`，依次是 `q[t+1], …, q[t+5]`，与 `trajectory` 的 5 个时间点逐帧对应。未来关节只作为监督标签。训练标签的 `target_mask[B,5]` 与 `trajectory_mask` 一致，尾部不存在的帧不参与 loss 或五帧精度统计。

上面的 14 关节是双臂数据示例；一般形状为 `state[B,H,2*nv]`、`trajectory[B,P,11*EEF数]`、`joint_goal[B,P,nv]`。18 DOF 的 `bi_home` 对应 `state[B,10,36]` 和 `joint_goal[B,5,18]`，必须使用它自己的 transitions 和 robot 配置。

使用与 `omni_ik` 相同的已对齐世界坐标 EEF 编码。原始示教按 source 切分，同一 source 的不同窗口和 IK candidates 留在同一个 split；所有统计只使用训练集。history、EEF 预瞄和闭环采样不跨 source、window、candidate 或时间断点，缺少的过去帧重复最早连续 state。没有可用过去速度的首帧输入速度采用零初值，避免复制未来差分速度造成标签泄漏。obs normalizer 只统计每条训练行的当前帧，再对 history 每帧使用同一统计，避免重复填充改变权重。每个关节的目标均值/标准差在 5 个预测时间点间共享。

采样 `z ~ N(0,I)`、`t ~ U(0,1)`，构造 `x_t = (1-t)z + t*a`，网络拟合速度 `a-z`。`a` 和 `z` 均为 `[B,5,14]`，loss 对有效未来帧和开放关节取平均。默认推理用 16 步 Euler 从 t=0 积分到 t=1。默认初始值为零，保证同一输入得到同一输出；传入 Gaussian `initial_noise[B,5,14]` 可采不同解。确定性初值本身不保证闭环轨迹平滑或多解最优。mask 为零的输出槽位没有预测意义，调用方应忽略。

## H10、P5 和 R8 分别是什么

| 参数 | 含义 | 30 Hz 下的时间 |
| --- | --- | --- |
| `H=10` / `--history-length 10` | 一次求解读取过去 9 帧加当前 state | 最旧一帧距当前 300 ms |
| `P=5` / `--trajectory-length 5` | 一次求解读取 5 帧 EEF 预瞄，输出对应的 5 帧 joint goals | 未来 33.3–166.7 ms |
| `R=8` / `--rollout-horizon 8` | 训练中连续执行 8 次反馈、重新规划的控制步骤 | 一共前进约 266.7 ms |
| `--flow-steps 16` | 每一次求解内部的 Euler 积分步数 | 属于 flow time，不推进机器人时间 |

一次闭环训练样本先取真实的 H10 history，然后重复 R8 次：读取当前 P5 EEF 预瞄，经过 16 步 flow 积分得到 P5 关节目标，只执行第一个目标；执行器得到新的关节状态和速度，把生成的 state 加入 history，再读取下一时刻的预瞄重新求解。因此，R8 会调用模型 8 次、走过 8 个机器人控制周期；一次输出的后 4 帧用于表达未来计划，随后会重新计算。

闭环分支使用 `sample_normalized_differentiable()`。梯度穿过每次求解的全部 16 个 Euler 步、关节目标执行、生成状态反馈和最终 FK，8 次重新规划之间没有 `detach`。默认 activation checkpointing 在反向时重算 flow 激活以节省显存，保留完整梯度。初始 history 是记录状态；之后的 history 由模型生成，记录的未来关节只用于 CFM 标签和速度、加速度监督。

显存充足时使用 `--no-rollout-checkpoint-flow`，直接保存激活以加快训练；反传范围和 loss 定义完全相同。当前启动的双臂和 `bi_home` R8 实验使用此选项。

训练索引只选择训练集内完整连续的 8 条 transitions，也就是 9 个相邻状态。每一步仍有各自的 P5 预瞄；缺失的预瞄尾部带 mask。**当前优化的是有限的 8 步窗口，不会把一整条原始 UMI 示教的全部帧展开反传。** 闭环执行采用理想运动学关节目标执行器和可微 FK；这里没有学习 actuator dynamics、world model 或 critic。

## 当前 loss

默认总目标为：

```text
L_total = L_CFM + 0.1 * L_rollout
L_rollout = L_pos + L_rot + 0.1*L_vel + 0.01*L_acc + 0.1*L_limit

L_pos   = mean(|| (EEF_position - target_position) / 0.02 m ||²)
L_rot   = mean((EEF_orientation_error / 3 degrees)²)
L_vel   = mean(((joint_velocity - reference_velocity) / 3 rad/s)²)
L_acc   = mean(((joint_acceleration - reference_acceleration) / 30 rad/s²)²)
L_limit = mean((soft_joint_limit_violation / max(abs(action_scale), 1e-3))²)
```

位置、姿态 loss 对每次实际执行后的 EEF 与该步的第一个目标计算，在有效 EEF 约束上平均。速度、加速度和 soft limit 对有效开放关节平均。加速度用相邻速度差除以数据的 `dt`；没有已知前驱速度的 source、window、candidate 或 gap 首行，其加速度监督被 mask 掉。速度和加速度项拟合示教中的非零运动导数，保留任务要求的运动速度。

soft limit 使用机器人配置给出的软关节范围，超出量按对应的关节 action scale 归一化。它是训练惩罚；闭环执行器没有额外的关节速度裁剪。日志分别记录 `train_total_loss`、`train_cfm_loss`、`train_rollout_loss` 和 `rollout_position/orientation/velocity/acceleration/joint_limits`，便于判断哪一项占主导。

## 直接训练

在包含 `supermimic/`、`mjlab_research/` 和 `dataset/` 的 fusion 根目录、已有 PyTorch/MuJoCo/mjlab/rsl-rl 环境中执行。沿用现有环境即可：

```bash
export PYTHONPATH="$PWD/supermimic/src:$PWD/mjlab_research/src"
export MUJOCO_GL=disable

python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m omnik.ik_flow train \
  --dataset dataset/umi_bimanual_cloth_folding/runs/t1_cloth_joint_goal_30hz/transitions.npz \
  --robot-config dataset/umi_bimanual_cloth_folding/robot/robot.json \
  --output dataset/umi_bimanual_cloth_folding/runs/t1_arms_ik_flow_h10_p5_r8_il/checkpoints/policy.pt \
  --steps 200000 --batch-size 2048 \
  --history-length 10 --trajectory-length 5 --flow-steps 16 \
  --rollout-horizon 8 --rollout-batch-size 32 --rollout-weight 0.1 \
  --rollout-position-weight 1 --rollout-orientation-weight 1 \
  --rollout-velocity-weight 0.1 --rollout-acceleration-weight 0.01 \
  --rollout-joint-limit-weight 0.1 --rollout-checkpoint-flow \
  --hidden-dims 2048 1024 512 256 --latent-dim 32 \
  --lr 0.0002 --save-interval 1000 --log-interval 100 --device cuda
```

`--batch-size` 是每卡 CFM 大小，双卡总 batch 为 4096。`--rollout-batch-size 32` 独立指定每卡 32 个闭环起点，双卡一共 64 个 R8 窗口，避免把大 CFM batch 全部展开 8×16 次求解。CUDA 默认开启 torch.compile 和 TF32，使用 FP32、AdamW。训练报告 heldout CFM loss、给定真实历史时的首帧和完整 5 帧误差，以及生成状态反馈的 EEF 闭环误差。五帧报告包含逐 horizon 精度和五帧整体通过率。评估中的闭环逐帧重新规划，长度由被评估的有效数据片段决定，和训练时 R8 的梯度窗口分开设置。追加 `--rollout-horizon 0` 可关闭闭环辅助分支，恢复纯 CFM。

checkpoint 首步和每 1000 步保存，包含模型、归一化统计、optimizer、split、数据指纹和各 rank RNG。两种 checkpoint 用法如下，二者不能同时使用：

- **用旧 CFM 权重开始新的闭环 run**：在上面命令追加 `--init-checkpoint dataset/umi_bimanual_cloth_folding/runs/t1_arms_ik_flow_h10_p5_il/checkpoints/policy.pt`。只载入模型权重及其归一化 buffers，使用新的 AdamW、步数从 0 开始，输出写到上面的新目录。源 checkpoint 必须是相同 H10/P5 网络、相同数据和 source split；该选项不会迁移不同机器人或不同输入输出维度的权重。
- **中断后接着同一个 run 训练**：在完全相同的训练命令追加 `--resume dataset/umi_bimanual_cloth_folding/runs/t1_arms_ik_flow_h10_p5_r8_il/checkpoints/policy.pt`，恢复权重、optimizer、步数和各 rank RNG。数据和训练配置必须匹配，`--steps` 仍是累计的总目标更新数。修改闭环 loss 或 rollout 配置时，应使用新输出目录和 `--init-checkpoint`。

不传这两个参数就从头训练。旧单帧 checkpoint 与 H10/P5 的参数维度不同，不能直接载入。

Slurm 集群可在上述 Python 命令前加资源申请：

```bash
srun --partition=train --qos=a --gres=gpu:2 --ntasks=1 \
  --cpus-per-task=16 --mem=64G --time=23:50:00 \
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m omnik.ik_flow train \
  --dataset dataset/umi_bimanual_cloth_folding/runs/t1_cloth_joint_goal_30hz/transitions.npz \
  --robot-config dataset/umi_bimanual_cloth_folding/robot/robot.json \
  --output dataset/umi_bimanual_cloth_folding/runs/t1_arms_ik_flow_h10_p5_r8_il/checkpoints/policy.pt \
  --steps 200000 --batch-size 2048 --history-length 10 --trajectory-length 5 \
  --flow-steps 16 --rollout-horizon 8 --rollout-batch-size 32 --device cuda
```

## 评估和推理

```bash
python -m omnik.ik_flow eval \
  --checkpoint dataset/umi_bimanual_cloth_folding/runs/t1_arms_ik_flow_h10_p5_r8_il/checkpoints/policy.pt \
  --dataset dataset/umi_bimanual_cloth_folding/runs/t1_cloth_joint_goal_30hz/transitions.npz \
  --robot-config dataset/umi_bimanual_cloth_folding/robot/robot.json \
  --output flow_eval.json --device cuda

python -m omnik.ik_flow infer \
  --checkpoint dataset/umi_bimanual_cloth_folding/runs/t1_arms_ik_flow_h10_p5_r8_il/checkpoints/policy.pt \
  --input inputs.npz --output joint_goals.npz --device cuda
```

`inputs.npz` 包含前述 `state[B,10,28]`、`trajectory[B,5,22]` 和可选 `trajectory_mask[B,5]`。输出 `joint_goal[B,5,14]` 是物理单位的 **neutral-tangent joint position chart**，转动单位 rad；`normalized_action` 供现有 `JointGoalExecutor` 使用，`target_time_offsets_s` 为未来 5 帧时间偏移。输出 `joint_goal_mask[B,5]` 标明有效预测帧，零值槽位应忽略。T1 的标量铰链关节原生 qpos 等于 neutral qpos 加上 chart。一般 MuJoCo 关节可用下面的方法还原第一批样本的第一个预测目标：

```python
import mujoco
import numpy as np
from omnik.ik_gen.kinematics import RobotModel

robot = RobotModel("dataset/umi_bimanual_cloth_folding/robot/robot.json")
with np.load("joint_goals.npz", allow_pickle=False) as result:
    joint_goal = result["joint_goal"][0, 0].astype(np.float64)
qpos_goal = robot.neutral.copy()
mujoco.mj_integratePos(robot.model, qpos_goal, joint_goal, 1.0)
```

Python 接口：

```python
from omnik.ik_flow.train import load_flow_policy

model, checkpoint = load_flow_policy("policy.pt", device="cuda")
joint_goals = model(state, trajectory, trajectory_mask)  # [B, 5, 14]
next_joint_goal = joint_goals[:, 0]
```

每次求解输出 5 帧关节目标，控制 dt 来自数据，当前为 1/30 秒。history 最旧帧距当前 300 ms，5 帧预瞄及对应输出为未来 33.3–166.7 ms；需要上游提供这些 EEF 轨迹采样。FM 的 16 个积分步骤属于一次网络求解。上述 `mj_integratePos(..., 1.0)` 用于坐标重构，实际控制周期仍为 1/30 秒。
