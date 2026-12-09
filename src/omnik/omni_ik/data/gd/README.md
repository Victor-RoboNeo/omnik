# build_gd

`build_gd` 将双手的完整末端位姿轨迹转换成一条连续关节路径。机器人底座固定，变量为机器人 JSON 的 `active_joints`，例如 T1 的四个腰部关节和两条七自由度手臂。它使用项目现有 mjlab 环境中的 MuJoCo-Warp 做批量 GPU 正运动学和 Jacobian，用 Torch 做投影 LM 更新，再用原生 MuJoCo 独立验收。

每条轨迹保留一条路径。多条轨迹可以并行，同一条轨迹的时间顺序保持不变。有限重试和短回退用于处理局部收敛困难，不构建多解候选图，也不保证任意给定目标都可达。

## 运行入口

完整的数据集处理入口只有一个必选位置参数，不需要指定输出目录：

```bash
bash script/process_gd.sh DATASET_DIR [ROBOT_JSON]
```

例如：

```bash
DEVICES='cuda:0 cuda:1' SLOTS=160 \
  bash script/process_gd.sh /data/recordings/session \
  src/omnik/ik_gen/examples/bi_home.json
```

省略机器人 JSON 时使用 `src/omnik/ik_gen/examples/bi_home.json`。项目 `.venv/bin/python` 是脚本默认解释器，可以通过 `PYTHON` 指定已有环境。默认从 `DATASET_DIR/data_h5/` 或数据集顶层读取 H5；没有 H5 时读取 `data_npz/*.npz` 或顶层 NPZ。

只运行 IK、跳过 H5 转换和间隙填补时，直接调用 CLI：

```bash
.venv/bin/python -m omnik.omni_ik build_gd \
  --robot src/omnik/ik_gen/examples/bi_home.json \
  --input /data/recordings/session/check/smooth \
  --output /data/recordings/session/check/build_gd \
  --devices cuda:0 cuda:1 \
  --slots 160
```

该 CLI 的 `--input` 接受一个 NPZ 或一个含顶层 NPZ 的目录，生成 `OUTPUT/joints/*.npz` 和 `OUTPUT/summary.json`。`process_gd.sh` 随后把成功结果发布到 `DATASET_DIR/joints/*.npz`，并更新 summary 中的结果路径。

增加 `--dry-run` 可以检查路径、机器人配置、限制和目标轨迹，不初始化 CUDA。`--overwrite` 与 `--resume` 互斥；默认拒绝覆盖已有结果。`build-gd` 是 `build_gd` 的命令别名。

## 文件职责与接口

```text
script/
  process_gd.sh             shell 入口，定位项目和 Python
  process_gd.md             数据集脚本的参数和输出说明
src/omnik/omni_ik/
  __main__.py              注册 build_gd / build-gd 子命令
  data/gd/
    __init__.py            延迟导出的 Python API
    config.py              参数、模型支持范围、初始姿态和运动限制
    cli.py                 命令行解析和覆盖配置
    targets.py             坐标变换、增量累积和固定目标重采样
    math.py                SO(3) 残差、Jacobian 修正、投影方向和边界数学
    kinematics.py          常驻 GPU 的 FK/Jacobian 适配层
    backend.py             固定 slot 的 GPU 投影 LM 迭代
    scheduler.py           帧状态、前两帧历史、重试、回退和 slot 复用
    validation.py          原生 MuJoCo 的帧、边和整段验收线程池
    io.py                  完整路径序列化、原子写出、恢复检查和发布
    build.py               单轨迹 API、目录构建和多 GPU 进程队列
    pipeline.py            H5/NPZ 数据集预处理、构建、发布和 provenance
```

| 模块 | 主要接口 | 输入与输出约定 |
|---|---|---|
| `config.py` | `GDConfig`、`load_config(path=None, overrides=None)` | JSON 是扁平对象；未知键报错；返回验证后的不可变配置 |
| `config.py` | `make_robot(config_path)` | 用现有 `RobotModel` 加载 JSON/MJCF；校验活动关节与固定耦合 |
| `config.py` | `resolve_limits(robot, config)` | 返回 full-nv 和 active 顺序的速度/加速度向量 |
| `targets.py` | `prepare_episode(robot, source, config)` | `source` 可为 NPZ 路径、包含 `input` 的 job 或轨迹字典；返回固定绝对目标和时间 |
| `kinematics.py` | `MjlabKinematics(robot, device=..., capacity=B)` | 一次分配 `B` 个运动学状态；不调用仿真 step |
| `kinematics.py` | `evaluate(active_qpos, with_jacobian=True)` | 输入 `[B,n]`；输出 CUDA poses `[B,E,7]` 和 Jacobian `[B,E,6,n]` |
| `backend.py` | `GDBackend.begin_frame(...)` | 按 slot 写入目标、固定历史、当前帧边界和种子 |
| `backend.py` | `iterate_chunk()`、`proposal(slot_id)`、`release(slot_ids)` | 每个 chunk 批量迭代并返回 ready/failed slot；proposal 尚未被验收 |
| `scheduler.py` | `run_slot_scheduler(robot, config, device, job_source, on_result, ...)` | 消费独立 episode；回调包含 `job/success/result/failure/diagnostics` |
| `validation.py` | `CPUValidationPool.submit_frame(request)` | 异步检查某帧及其进入边；每个线程有私有原生模型 |
| `validation.py` | `submit_episode(token, trajectory, qpos, diagnostics)` | 完整路径交给 `serialize_episode` 做最终原生验收 |
| `io.py` | `serialize_episode(...)` | 输入完整 `[T,nq]`；返回兼容现有训练数据的单路径结果 |
| `io.py` | `write_result(...)`、`publish_results(...)` | 原子写 NPZ；只有整段验收通过的完整路径才能发布 |
| `build.py` | `build_gd(robot, trajectory, config=...)` | 单轨迹接口，返回一个结果字典；不完整或失败时抛错 |
| `build.py` | `build_gd_directory(robot_config, input_path, output_path, ...)` | 多轨迹、多 GPU；返回 summary report |
| `pipeline.py` | `process_dataset(dataset_dir, robot_config=None, ...)` | 完整脚本流程；返回发布后的 summary report |

`__init__.py` 只导入配置和延迟包装函数。解析 CLI、使用 `--help` 或 `--dry-run` 不需要先构造 GPU backend。生产脚本从模块文件向上定位项目根目录：`pipeline.py` 的 `Path(__file__).resolve().parents[5]` 对应包含 `src/`、`script/`、`.venv/` 的仓库根目录。

## 与现有构建器的关系

`build_gd` 保留现有 `build2`、`build_mjlab_gpu`、`build_goal` 的机器人配置、轨迹读取、输出字段和训练入口约定，但求解路径独立，不调用旧构建器的候选搜索作为隐藏回退。

直接复用的接口包括：

- `omnik.ik_gen.RobotModel`：默认姿态、活动关节索引、原生 FK、关节差分、碰撞和节点有效性。
- `ik_gen.trans.trans`：H5 到相对末端 NPZ 的转换和已有坐标规则。
- `data.basis.map_relative_basis`：`robot` / `pico` 增量坐标变换。
- `data.smooth.smooth_trajectory`：按原生采样间隔填补时间间隙。
- `data.search.resample_trajectory`：先完成相对增量归一化，再在绝对位姿轨迹上重采样。
- `ik_gen.trajectory.complete_trajectory` 的 prescribed-qpos 分支：独立审核已有完整关节路径，统一最终误差、速度和加速度定义。
- `data.io` 的 NPZ/metadata 工具，以及现有训练所用的 `make_transitions` / `load_dataset`。

GPU 适配层直接使用 mjlab 环境中的 `mujoco_warp` API。它只执行 `kinematics`、`com_pos`、`jac`，不建立训练环境、不运行动力学、不生成 GPU contact。碰撞及间隙由原生验证器按机器人配置检查。

## 机器人 JSON

现有 `bi_home.json` 已配置 T1 的 18 个活动标量关节和 `left_wrist`、`right_wrist` 两个 EEF，无需复制另一份机器人配置。必要字段如下：

| 字段 | 含义 |
|---|---|
| `model_path` | 相对该 JSON 所在目录解析的 MJCF 路径 |
| `active_joints` | 腰部和双臂的标量关节名；数组顺序就是 active 参数向量顺序 |
| `neutral_joints` | 机器人 default pose，作为 FK 累积锚点与初始求解种子 |
| `end_effectors` | 两个具名末端；可用 `site`，或 body 加局部位置/姿态偏移 |
| `collision_check`、`collision_clearance`、`penetration_tolerance` | 沿用现有原生碰撞验收约定 |
| `velocity_limits`、`acceleration_limits` | 可选的现有模型运动限制；没有设置时遵循下述限制优先级 |

`build_gd` 优化固定底座下的 hinge/slide 关节，活动关节必须有有限、递增的非环绕范围。活动 free/ball、作用于活动变量的 equality/tendon、body equality 和 spatial tendon 需要专门适配，当前配置检查会明确拒绝。只依赖冻结标量关节的固定 tendon/关节 equality 可以接受，但 default 必须已满足它们。其余未活动的 qpos 始终固定为 default。

## 输入、delta 与第一帧

准备阶段输出：

```text
time_s                       [T]          严格递增、重采样后等间隔
eef_poses                    [T,2,7]      xyz + wxyz，绝对 world 目标
eef_names                    [2]          与机器人末端名字匹配
position_constraint_mask     [T,2]        当前要求全部为真
orientation_constraint_mask  [T,2]        当前要求全部为真
```

原始增量输入应明确携带现有轨迹格式要求的 `pose_mode`、`coordinate_frame` 和 `quaternion_order`；不要依赖调用者猜测。这里讨论的录制数据是相邻帧的局部 SE(3) 增量。每只手独立从 `FK(robot.neutral)` 开始，按下式累积：

```text
T_target[-1] = FK(robot.neutral)
T_target[t]  = T_target[t-1] @ delta_T[t]
```

因此第一项 `delta_T[0]` 也参与累积；只有它为单位增量时，首目标才等于 default FK。平移使用上一目标姿态旋转，旋转按 SE(3) 右乘规则累积。目标在求 IK 前全部确定，绝不改成 `FK(q_solved[t-1]) @ delta_T[t]`，避免求解误差反复累积成轨迹漂移。

所有原始增量先累积，再重采样绝对位置与朝向，不能先丢弃部分 delta。输入携带的 `qpos` / `joint_pos` 等关节字段不作为 IK 答案，也不改变 default 累积锚点。

默认 `startup="solve_first_target"`：首帧从 default warm start，但首目标可以不是 default。首帧没有已执行的上一时间区间，不人为施加速度或零初速度；第 1 帧启用速度约束，第 2 帧启用三帧加速度约束。

`startup="require_default_at_first_target"` 把 default 作为硬首帧锚点；若首目标不匹配，轨迹失败。`initial_qpos` 是一个 full-nq 的 NPY 文件，也作为硬首帧锚点。它们均参与最后整段原生验收。

## 每帧求解

当前帧迭代期间 `q_prev`、`q_prev2` 固定。双手共享腰部自由度，两个 6 维任务堆成一个 12 行系统，一次解出腰部和两臂的联合更新。

1. 用上一验收帧 warm start；首帧用 default。把初始种子投影进当前帧关节盒子。
2. REACH 阶段只最小化双手任务误差。位置除以位置容差，SO(3) 最短旋转向量除以朝向容差。旋转残差采用 world 约定，并用 SO(3) 右 Jacobian 逆修正几何角速度 Jacobian。
3. 批量求解 `(J.T @ J + damping * I) dq = J.T @ e`。小线性系统使用 float64；MuJoCo-Warp FK/Jacobian 使用 float32。
4. 依据关节范围成比例限制迭代步，投影进整帧硬边界，依次检查步长 `1, 1/2, 1/4, 1/8, 1/16` 的真实 FK 误差。只有实际下降与预测下降一致的试探才接受；阻尼随下降质量调整。投影破坏下降方向时，使用保守的投影梯度方向。
5. 双手进入容差后转到 SMOOTH：降低相对上一帧的位移及真实三帧加速度代价；任务 Jacobian 只为平滑更新提供度量。任何让双手离开容差的平滑试探都会拒绝，保留原可行解。
6. 把候选交给原生验证器；通过后才提交到轨迹历史。

平滑代价中的姿态项按关节范围归一化，腰部对角权重由 `torso_weight` 增大。加速度项按 `dt^4` 和 `acceleration_scale^2` 缩放，`acceleration_scale` 默认取关节范围。`posture_weight` 和 `acceleration_weight` 是代价权重，不替代硬运动限制。

均匀时间步长 `h` 下，当前帧边界是三个盒子的交集：

```text
joint:         q_min <= q <= q_max
velocity:      q_prev - v_max*h <= q <= q_prev + v_max*h
acceleration:  2*q_prev-q_prev2-a_max*h² <= q
               q <= 2*q_prev-q_prev2+a_max*h²
```

这是相对于固定历史的整帧约束。`max_step_fraction` 只限制某次数值迭代，不能作为速度限制。空交集直接报告失败。原生验证器另按真实相邻时间间隔审核速度和中心差分加速度。

## 并行、重试与验收

每个 GPU 由 `spawn` 创建一个进程，进程共用 episode 任务队列；每个进程各有 `slots` 个固定容量的 GPU slot。一个 slot 持有一条轨迹，独立处于某个帧号、迭代次数与状态。容易的轨迹可以前进，困难轨迹继续迭代；不要求整批等待最慢样本的同一帧。

GPU 每次做 `iteration_chunk` 轮固定形状计算，然后批量返回一次终态事件。默认尝试 CUDA Graph 捕获；不支持捕获时记录原因并继续 eager CUDA，不切换为 CPU IK。GPU 模型只创建一次，slot 回收后领取下一条 episode。CPU 验收使用每进程独立线程池，验证等待中的 slot 不进入下一帧。

```text
EMPTY -> START -> GPU -> WAIT_FRAME -> START(next frame)
                                    -> FINAL_AUDIT -> EMPTY
               failure -> retry -> rollback -> episode failure
```

帧通过原生验收之后，唯一的历史提交为：保存 `q[t]`、推进帧号，下一帧使用新保存的 `q[t]` 与原 `q[t-1]`。失败试探不会覆盖历史。验证请求带 slot generation、episode、frame、attempt token，过期的异步结果不会提交到已复用的 slot。

当前帧收敛或原生验收失败时，先做有限次数的预测/扰动种子重试，所有种子先投影到同一个硬盒子。预算用尽后允许有限次短回退，删除回退点之后的已保存帧再重新推进。仍失败则整条 episode 记入 failures，不复制上一帧补满，也不把不完整前缀放入训练目录。

原生验收检查 full-qpos 合法性、真实双手 FK 误差、节点碰撞/间隙、相邻边插值的碰撞与 EEF 走廊、速度和三帧加速度。整段结束后再次调用现有 `complete_trajectory` prescribed-path 分支独立审核。有限 edge 子采样是离散检查，不是连续碰撞证明；该流程也不证明扭矩、接触力或动态平衡可执行。

对 150 条轨迹，单 GPU 的有效独立轨迹并行量最多就是 150。`slots=160` 只是初始配置，不是任何模型/GPU 的容量承诺。增加 GPU 后调度的是不同 episode，不能把同一条链的 700 帧拆到多卡上同时求。

## 算法配置

优先级是：`GDConfig` 默认值 → `--config` JSON → 显式 CLI 参数。数据集脚本把显式环境设置转换成 CLI 参数；未提供的环境项不覆盖 JSON。`input-basis` 在完整管道中固定为 `robot`，因为转换阶段已经完成基底变换。

限制优先级为：算法配置中的 `max_velocity/max_acceleration` → 机器人 JSON 的 `velocity_limits/acceleration_limits` → 无穷。省略限制时不自行编造硬件参数。需要强制所有活动关节存在有限速度限制时设 `require_velocity_limits=true`。

以下是可直接保存为 JSON 的主要默认设置；朝向容差在 JSON 中用弧度，CLI 的 `--orientation-tolerance-deg` 用度：

```json
{
  "devices": ["cuda:0"],
  "cuda_graph": true,
  "slots": 160,
  "iteration_chunk": 4,
  "reach_iterations": 48,
  "smooth_iterations": 4,
  "retry_iterations": 96,
  "retries": 2,
  "rollback_window": 4,
  "max_rollbacks": 2,
  "validation_workers": 4,
  "fps": 30.0,
  "input_basis": "robot",
  "position_tolerance": 0.01,
  "orientation_tolerance": 0.03490658503988659,
  "posture_weight": 0.1,
  "acceleration_weight": 0.1,
  "torso_weight": 4.0,
  "acceleration_scale": null,
  "smooth_task_metric_weight": 1.0,
  "damping": 0.001,
  "damping_min": 1e-8,
  "damping_max": 1e8,
  "max_step_fraction": 0.02,
  "edge_substeps": 3,
  "max_velocity": null,
  "max_acceleration": null,
  "require_velocity_limits": false,
  "require_dual_full_pose": true,
  "startup": "solve_first_target",
  "initial_qpos": null,
  "max_frames": null,
  "seed": 0
}
```

速度单位为 hinge 的 rad/s、slide 的 m/s；加速度相应为 rad/s²、m/s²。CLI 的 `--max-velocity`、`--max-acceleration`、`--acceleration-scale` 接受一个正标量、full-nv 顺序数组或 active 关节顺序数组；JSON 使用数值或数组。`initial_qpos` 在 JSON 中相对配置文件解析。`max_frames` 只用于显式截取调试，metadata 会标明是否为完整 episode。

使用自定义配置：

```bash
GD_CONFIG=/data/config/build_gd.json DEVICES='cuda:0 cuda:1' \
  bash script/process_gd.sh /data/recordings/session
```

数据集脚本的全部环境变量在 `script/process_gd.md` 中列出。常用的有 `DEVICES`、`SLOTS`、`FPS`、`GD_CONFIG`、`POSITION_TOLERANCE` 或 `GOAL_CM`、`GOAL_DEG`、`MAX_VELOCITY`、`MAX_ACCELERATION`、`OVERWRITE=1` 和 `RESUME=1`。

## 预处理时钟与输出

完整管道是：原始 H5 跳变检查 → `trans` → `smooth_trajectory` → 固定绝对目标重采样 → `build_gd` → 验收成功结果发布。

默认 `trans` 不拆分增量，保留源时间戳。现有 `smooth_trajectory` 是间隙填补：在累积的绝对位姿上插值，然后还原增量，不是低通滤波。只有显式同时提供 `SPLIT_CM` 和 `SPLIT_DEG` 才启用现有 `trans` 的拆分行为；该行为会把拆后时钟重定时为 16 ms，manifest 明确记录这一点。

```text
DATASET_DIR/
  joints/*.npz                      最终完整成功路径
  check/
    check_report.json               原始异常记录
    check_summary.json
    trans_summary.json
    npz/*.npz                       转换后的相对轨迹
    smooth_summary.json
    smooth/*.npz                    填补间隙后的相对轨迹
    process_gd_manifest.json         输入/配置/产物哈希及实际命令
    build_gd_run.json                子进程 stdout/stderr 日志
    build_gd/
      summary.json                  成功、失败、GPU worker 和耗时
      joints/*.npz                  发布前临时结果，发布后移出
      diagnostics/                  若生成的失败诊断
      previous_joints/               显式 overwrite 的旧训练结果归档
```

最终 NPZ 与现有单路径训练接口保持一致：

| 字段 | 形状/约定 |
|---|---|
| `qpos`、`qvel`、`qacc`、`joint_pos` | `[1,T,*]`，float64；qpos 是完整模型 nq |
| `eef_poses` | `[1,T,E,7]`，真实原生 FK |
| `target_eef_poses` | `[T,E,7]`，固定目标 |
| `position_error`、`orientation_error` | `[1,T,E]`，真实每只手误差 |
| 约束 masks | `[T,E]`，bool |
| `interval_qvel` | `[1,T-1,nv]`，相邻真实差分除以时间 |
| `selected_candidate_indices` | `[1,T]` 全零，仅表示每帧保留一个解的兼容字段 |
| `path_cost` | `[1]`，诊断代价；不是最优性证明 |
| `time_s`、`dt_s`、`dt`、`fps` | 沿用现有时钟约定 |
| `metadata_json` | 配置、哈希、限制、收敛诊断与最终验收标志 |

`qvel/qacc` 沿用现有 `_rates`，保证训练端重算一致：首个 qvel 复制首个区间速度，内部 qacc 用中心差分，端点复制最近内部值，少于三帧时 qacc 为零。求帧 t 时的三帧加速度对应导出中心帧 `qacc[t-1]`，不人为追加停止帧。

发布和恢复均检查完整成功结果。`--resume` 核对输入内容、机器人模型指纹、有效求解配置与结果 metadata；管道另外核对预处理依赖及中间文件哈希。已发布的 `joints/` 路径可以继续恢复。`OVERWRITE=1` 会归档旧 joints，再发布本次成功结果，避免本次失败轨迹仍以旧文件留在训练目录。

退出码：0 表示全部完成且成功；2 表示处理结束但存在 episode/预处理失败；1 表示配置、环境或构建级错误。H5 跳变检查报告原始异常，不自动删除源记录。

## Python 接口

```python
from omnik.omni_ik.data.gd import GDConfig, build_gd, build_gd_directory

config = GDConfig(devices=("cuda:0", "cuda:1"), slots=160)
report = build_gd_directory(
    "src/omnik/ik_gen/examples/bi_home.json",
    "/data/recordings/session/check/smooth",
    "/data/recordings/session/check/build_gd",
    config=config,
)

# 单轨迹使用相同调度器和整段验收，但只有一个 slot。
result = build_gd(
    "src/omnik/ik_gen/examples/bi_home.json",
    "/data/recordings/session/check/smooth/episode.npz",
    config=GDConfig(devices=("cuda:0",)),
)
```

从多 GPU 脚本调用目录接口时，外层入口应置于 `if __name__ == "__main__":` 中，遵守 Python spawn 的要求。CLI 已提供可直接执行的入口。

## 验证与性能评估

测试位于 `src/omnik/omni_ik/tests/test_gd_*.py`，分别覆盖配置、目标累积、SO(3)/Jacobian 数学、调度与回退、原生验收、IO/训练兼容、数据集管道、共享多进程队列，以及真实单/多 GPU 接口。GPU 测试在所需 CUDA 设备不可用时跳过；跳过不代表 GPU 路径已验证。

```bash
.venv/bin/python -m pytest src/omnik/omni_ik/tests/test_gd_*.py -q
```

用实际 MJCF 先预热，再记录成功率、失败原因、有效完成帧数/秒、峰值显存、原生验收时间和端到端时间。150×700 帧共 105000 帧，总耗时必须由实际吞吐外推，不能仅凭 4090/A800 型号承诺。`slots=150/160` 可作为当前工作量的起点；更大的 slot 探测仅在有更多独立 episode 时带来额外有效并行。

当前方法是局部数值 IK 加有限恢复。人类 delta 即使看起来幅度不大，也可能因双手共享腰部、朝向、限位、碰撞或时间限制而整体不可行。验收失败应保留诊断以区分不可行目标与求解预算不足，不能通过悄悄放宽容差或修改固定目标来计为成功。
