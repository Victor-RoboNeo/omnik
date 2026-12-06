# T1 双臂库与关节轨迹可视化

只读已有的配置库和轨迹 NPZ，用 Matplotlib 写成 PNG，并放进同一个 `index.html`。不启动仿真，也不改库里的数据。

在 `supermimic` 项目根目录执行：

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=disable

python -m omnik.visualize library \
  --config src/omnik/ik_gen/examples/t1.json \
  --library outputs/ik_gen/t1_library_200k.npz \
  --output outputs/visualize/t1_library \
  --points 4000 --seed 0

python -m omnik.visualize joints \
  --config src/omnik/ik_gen/examples/t1.json \
  --trajectory outputs/ik_gen/t1_ik_completed.npz \
  --trajectory outputs/ik_gen/t1_fk_completed.npz \
  --output outputs/visualize/t1_joints
```

一条文件里如果存了多条候选（`joint_pos` 或 `qpos` 的形状是 `[K, T, J]`），用 `--indices` 指定要画的几条，编号从 0 开始：

```bash
python -m omnik.visualize joints \
  --config src/omnik/ik_gen/examples/t1.json \
  --trajectory outputs/t1_validation/t1_wrists_8frames_unanchored_paths.npz \
  --indices 0,2 \
  --output outputs/visualize/t1_candidates
```

空间位置都画在本体 home pose 上。home pose 是模型的 neutral 配置（`qpos0`，没有另外指定 keyframe 时）。底盘的 x、y 和 yaw 会先去掉，手腕和手臂再叠到这具 home 骨架上，这样能看出点相对躯干在哪里，而不是被底盘在世界坐标里的移动拉开。

库图有两张。第一张是左右腕在 home 本体坐标里的位置，黑线是 home 时的躯干和双臂，星号是 home 时的两只手腕。第二张是抽到的配置里 14 个手臂关节的直方图，虚线是 home 关节角。

轨迹图也有两张。`trajectory_motion.png` 上面四格是整段运动：颜色区分候选，实线是左腕、虚线是右腕，箭头和帧号从起点指向后面的帧，黑线仍是 home pose。下面一排是正面（y-z）逐帧，同一坐标范围，用来看这一帧手臂相对 home 走到了哪里。`trajectory_joints.png` 把每条路径的实际关节角叠在同一组子图上，横轴是 `time_s`，没有时间戳时用 `fps`，两者都没有则用帧号，虚线同样是 home 关节角。

默认关节是左右臂各 7 个。要改关节，传逗号分隔的模型关节名，例如 `--joints astribot_torso_joint_1,astribot_arm_left_joint_1`。轨迹必须带 `joint_pos` 和 `joint_names`，或者带 `qpos` 和与列数一致的 `joint_names`。只有末端位姿、没有关节的输入画不了关节。

## 在 mjlab 的 T1 场景里播放关节轨迹

`render` 把已经求出的关节角写进 mjlab 自带的 T1 地面场景，用 MuJoCo 离屏渲染导出视频。这是运动学回放，不步进物理、不跑策略。底盘的 x、y、yaw 会写到场景里的 `chassis_free`，高度和轨迹里没有的关节保持场景中性位姿。短轨迹会按时间比例拉长到至少 `--min-duration` 秒，关节角本身不插值。

每个片段写一个视频和一张四帧拼图，并放进同一个 `index.html`。`--limit` 是每个文件在未指定 `--indices` 时最多播放的条数。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python -m omnik.visualize render \
  --library outputs/ik_gen/t1_library_200k.npz \
  --library-poses 8 \
  --trajectory outputs/ik_gen/t1_ik_completed.npz \
  --trajectory outputs/t1_validation/t1_wrists_8frames_paths.npz \
  --limit 2 \
  --output outputs/visualize/t1_mjlab
```

无显示器时使用 `MUJOCO_GL=egl`。命令在发现当前值是空或 `disable` 时会改成 `egl`。显式设置成 `osmesa` 时保持不变。
