# process_gd

```bash
bash script/process_gd.sh DATASET_DIR [ROBOT_JSON]
```

输出路径由数据集目录确定，不需要传 output。省略机器人配置时使用 `src/omnik/ik_gen/examples/bi_home.json`，优化腰部和双臂。

顺序为原始 H5 跳变检查、`ik_gen.trans`、现有 `smooth_trajectory`、`build_gd`、发布成功路径。H5 位于 `DATASET_DIR/data_h5/` 或数据集顶层。也可输入已有 `data_npz/*.npz` 或顶层 NPZ；此时跳过 H5 检查与转换，增量必须已在机器人基底中。

默认转换保留源时间戳。smooth 填补原生采样时间中的长间隙：先累积相对 SE(3)，在绝对轨迹上插值，再还原相对增量。它不做低通滤波，也不压缩原始时间。build_gd 最后从 default FK 累积完整增量并按配置帧率重采样；默认 30 Hz。

所有算法默认值由 build_gd 的 CLI/配置提供，本脚本不维护另一套算法参数。可通过 `GD_CONFIG=/path/config.json` 加载算法配置。显式环境覆盖会连同最终执行 argv 写入 `check/process_gd_manifest.json`。

| 环境变量 | 含义 |
|---|---|
| `PYTHON` | 项目 Python；默认 `.venv/bin/python` |
| `DEVICES='cuda:0 cuda:1'` | GPU 列表；由 build_gd 使用共享任务队列调度 |
| `SLOTS` | 每个 GPU 的轨迹槽位容量 |
| `FPS`、`SEED` | 显式覆盖输出帧率或随机种子 |
| `POSITION_TOLERANCE` | 位置容差，米 |
| `GOAL_CM` | 位置容差，厘米；不能与 POSITION_TOLERANCE 同时设置 |
| `GOAL_DEG` | 朝向容差，度 |
| `MAX_VELOCITY`、`MAX_ACCELERATION` | 标量或 full-nv 数组，用空格分隔；省略时遵循机器人配置与其他 build 的默认行为 |
| `THRESHOLD_CM`、`CHECK_ROTATION_DEG`、`CHECK_MAX_DT_MS` | 原始跳变检查参数；默认 10 cm、6°、1000/30 ms |
| `SPLIT_CM`、`SPLIT_DEG` | 必须一起提供；显式启用现有 trans 的拆增量行为，它会把拆后时钟改为 16 ms，并在 manifest 记录重新定时 |
| `OVERWRITE=1` | 明确替换当前管道输出；旧 joints 保留在 `check/build_gd/previous_joints/` |
| `RESUME=1` | 复用源文件/机器人/配置/预处理哈希匹配的中间结果，并让 build_gd 恢复成功 episode；与 OVERWRITE 互斥 |

```text
DATASET_DIR/
  joints/*.npz                  完整成功路径，格式与其他 build 一致
  check/
    check_report.json
    check_summary.json
    trans_summary.json
    npz/*.npz                   保留源时钟的已转换增量
    smooth_summary.json
    smooth/*.npz                填补时间长间隙后的增量
    process_gd_manifest.json
    build_gd_run.json            构建命令的 stdout/stderr
    build_gd/
      summary.json               outputs[*].output 指向已发布 joints
      diagnostics/               构建失败诊断（若生成）
```

成功 NPZ 保留 `[1,T,nq]` 的 full qpos，以及现有训练需要的 qvel/qacc、具名关节、固定目标与 masks。只有独立整段原生验收成功的路径会进入 `joints/`。失败不会复制上一帧补满，也不会生成候选 atlas。

```bash
DEVICES='cuda:0 cuda:1' SLOTS=160 \
  bash script/process_gd.sh /data/recordings/session
```

默认拒绝已有输出，避免训练目录混入上次结果。退出 0 表示全部转换/构建成功；2 表示处理结束但存在失败；1 表示配置或运行错误。H5 跳变检查负责记录原始异常，不自动删除记录。
