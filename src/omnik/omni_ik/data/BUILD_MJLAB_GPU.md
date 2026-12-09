# build_mjlab_gpu

独立入口：`python -m omnik.omni_ik build_mjlab_gpu`（别名 `build-mjlab-gpu`）。
原有 `build`、`build2`、`build_goal`、机器人配置与训练代码均不需要修改。

从原始 H5 开始处理，可使用独立脚本。默认参数分为三个阶段：

|阶段|位置|旋转|含义|
|---|---|---|---|
|60 Hz 插帧|2 cm|3°|每手的单步 EEF delta 上限，双手同步拆分|
|30 Hz 帧间检查|4 cm|7°|相邻 EEF 目标及实际 FK 端点的位姿差上限|
|帧内候选验收|15 mm|1°|每手 FK 相对本帧固定绝对目标的最大误差|

采样扰动半径单独设为 **1 mm / 0.2°**，最终始终对原始固定目标验收。
先完整积分所有 60 Hz delta，再每隔一帧取 30 Hz 目标，不能直接丢弃 delta。
符合帧间位姿差上限只表示目标步幅合格，不保证每帧存在满足关节和碰撞约束的 IK 解。

```sh
srun --partition=train --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 \
  bash script/process_mjlab_gpu.sh /path/to/1.h5 /path/to/new_gpu_build \
  src/omnik/ik_gen/examples/bi_home.json
```

输入也可为包含 H5 的目录或包含 `data_h5/` 的数据集目录。
输出目录必须全新；插帧结果保存在 `npz/`，GPU build 输出在 `solve/`，
实际插帧参数和完整求解命令保存在 `manifest.json`。
`SPLIT_CM` / `SPLIT_DEG` 可覆盖 2 / 3；`SOURCE_FPS` / `FPS` 可覆盖 60 / 30。
`FRAME_CM` / `FRAME_DEG` 可覆盖 4 / 7，`NODE_MM` / `NODE_DEG` 可覆盖 15 / 1，
`SAMPLE_MM` / `SAMPLE_DEG` 可覆盖 1 / 0.2。
独立预处理模块复用现有 `trans` 的拆分和坐标变换，对新生成的 NPZ 显式写入
`arange(T)/60` 时间轴。共享 `trans` 自身的 16 ms 行为不变。
相邻目标超限会在候选采样前报错；图上每条实际 FK 转移也要满足独立的帧间上限。
直接运行下面的 NPZ 入口时，预处理阈值由生成该 NPZ 的命令决定。

在仓库根目录、独立 GPU allocation 中运行，例如：

```sh
srun --partition=train --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00 \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=disable \
  .venv/bin/python -m omnik.omni_ik build_mjlab_gpu \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --input /path/to/eef_npz \
  --input-basis robot \
  --output /path/to/new_build_mjlab_gpu \
  --fps 30 --candidates 8 --top-k 2 \
  --attempts-per-frame 64 --passes 2 --retry-rounds 3 \
  --gpu-batch-size 256
```

`ik_gen trans` 已变换坐标基的结果使用 `--input-basis robot`；尚未变换的
Pico 相对增量使用 `--input-basis pico`。相对轨迹从 default pose 的 FK 开始，
包含第 0 帧增量，先完整积分，再重采样；IK 误差不会逐帧积累到目标上。

`bi_home.json` 当前包括腰部 4 关节和双臂 14 关节；
`t1_bimanual_home.json` 仅开放双臂。新命令尊重传入配置。
也可以用 `--active-joints JOINT ...` 明确替换本次命令的活动关节列表；
指定的 locked scalar joints 只在内存中的配置副本解锁，原始 JSON 不变。
活动球关节和活动浮动基座暂不支持；固定的球关节/浮动根保留完整 qpos，
qpos 索引和 DOF 索引分别处理。

## 求解和校验

- 每个 GPU world 对应一个初值；一帧的多个分支同时计算 FK、世界系双手
  axis-angle 误差与 Jacobian。共享腰部列参加同一次联合线性求解。
- 目标函数为 `||J dq-e||_W² + damping² ||dq||² + mu ||q+dq-q_ref||_D²`。
  `--ik-position-weight` / `--ik-orientation-weight` 是 W 的对角元素；
  `--damping` 的平方加入正规方程对角线。
- `--temporal-weight` 默认 `1e-5`。
  `--temporal-joint-weights` 接收非负标量或按 active-joint 顺序排列的向量；
  可提高腰部项以减少腰部偏移。参考是本轮扫描方向的相邻帧候选，整个
  内迭代保持固定。连续分支的硬速度窗口也始终相对该固定参考计算。
  一部分初值用于不受参考窗口限制的全关节空间分支发现。
- `--ik-max-dq` 是单次迭代步长上限，不替代整帧速度限制。
  最终图上的每条边均按实际前驱检查速度、碰撞与插值 EEF；
  二阶 DP 按真实相邻边检查加速度，最后再调用原生 MuJoCo 完整路径校验。
- 默认硬容差为每只手位置 15 mm、旋转 1°。GPU 数值求解使用更小的内部
  容差；候选必须通过 CPU 对原始固定目标的独立检查后才会入库。
- `--max-frame-position-step 0.04` / `--max-frame-orientation-step-deg 7`
  限制相邻 EEF 位姿差，分别作用于重采样后的目标和实际 FK 端点。
  `--position-tolerance 0.015` / `--orientation-tolerance-deg 1` 限制帧内跟踪误差；
  `--position-radius 0.001` / `--orientation-radius-deg 0.2` 控制较小的采样扰动。
  这三组参数独立，帧间上限不会放宽帧内或段内跟踪验收。
- `--max-velocity` / `--max-acceleration` 是标量或 **model.nv** 顺序向量；
  `--temporal-joint-weights` 是 **active-joint** 顺序向量，二者顺序不同。

候选图使用精确 K-best 二阶 DP。最优性仅针对保留的有限候选图，
不保证覆盖连续 IK 空间的全局最优。GPU 并行候选种子；有时序参考的帧
按顺序推进。目录中的 episode 顺序处理，复用同一 GPU 模型和 CUDA Graph。
碰撞、边检查和 DP 保留在 CPU；这些阶段占主导时，完整 build 加速会受限。

## 预算与性能

`--attempts-per-frame 64 --retry-rounds 3` 的追加预算为 128、256、512。
仅补充候选不足的帧；有候选但图不连通时，在断点及 `--retry-window`
邻域补采样。追加轮次不删除/重排旧候选，已检查的边会复用。
`--max-edge-evaluations` 和 `--max-transitions` 是整 episode 累积预算。
预算耗尽或无完整路径时返回失败，不写入部分轨迹。

`--gpu-batch-size` 控制一次并行的初值数，超出的预算分批执行。
默认开启 CUDA Graph；固定批大小/迭代数的首轮包含捕获开销，后续帧和
episode 复用。`--no-cuda-graph` 用于调试。使用 FP32，不使用 BF16。

输出：

- `joints/*.npz`：`[K,T,nq]` 路径、实际 FK、固定目标、逐手误差和时间信息。
- `libraries/*.npz`：逐帧候选库、已验证边、节点代价及选择信息。
- `summary.json`：每 episode 成功/失败、误差、采样/搜索/校验耗时，
  以及 GPU 型号、活动关节、CUDA Graph 捕获次数和累计耗时。

默认拒绝覆盖；`--overwrite` 仍会保护输入轨迹、机器人 JSON、初始姿态和输入库。
`--max-frames N` 只用于明确的有界实验，报告会标记是否处理完整 episode。

独立测速入口（输出目录必须全新）：

```sh
.venv/bin/python -m omnik.omni_ik.data.mjlab_gpu_benchmark \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --input /path/to/episode.npz --input-basis robot \
  --frames 8 --attempts 32 --candidates 4 --repeats 2 \
  --output /path/to/new_benchmark
```

它先核对原生/GPU FK 与 Jacobian，再测相同种子、目标、预算、容差下的
IK（含最终 CPU 候选验收），以及完整 `build_goal`/`build_mjlab_gpu`。
两种算法保留的候选图可能不同；报告同时给出误差和候选数。
首次模型初始化和 Graph 捕获单独报告。
