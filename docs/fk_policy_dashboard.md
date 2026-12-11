# FK policy 实时训练看板

看板读取训练已有的指标、配置和 checkpoint 记录，展示多个实验的 reward、末端误差、loss、temperature 和 DHER 统计。后端只使用 Python 标准库，默认每 **2 秒**发送 SSE 心跳，指标变化后推送快照；浏览器断线后会重新连接。更新频率也受训练写日志的频率限制，训练尚未写出的数据不会提前出现。

## BASAL 上的服务

以下命令在仓库目录执行，使用该环境的 Python；启动器会把仓库 `src` 加入子进程 `PYTHONPATH`。

```bash
cd /data/home/zhangwenjie/victor/omnik_ws/omnik
python3 script/fk_dashboard.py start
python3 script/fk_dashboard.py status
python3 script/fk_dashboard.py stop
```

默认配置：

| 配置 | 默认值 |
| --- | --- |
| 实验根目录 | `/data/home/zhangwenjie/victor/omnik_ws/datasets/data/fk_policy` |
| 监听地址 | `127.0.0.1:18766` |
| 服务状态目录 | `/data/home/zhangwenjie/victor/omnik_ws/.fk_policy_dashboard` |
| 服务日志 | 状态目录中的 `server.log` |

路径实际按 `repo.parent` 推导，支持 `--repo`、`--root`、`--host`、`--port`、`--state-dir` 覆盖。使用自定义参数时，`status` 和 `stop` 应传入相同参数。

`start` 在后台启动服务；相同应用、根目录和端口的健康实例会直接复用。`status` 输出 JSON，其中 `running` 表示健康检查通过；`managed` 表示启动器能够确认该实例归自己管理。`stop` 核对已记录的 PID、启动身份和命令后才终止服务，端口冲突不会触发对其他进程的终止。

需要前台查看服务输出时运行：

```bash
python3 script/fk_dashboard.py serve
```

健康检查为 `GET /healthz`，返回应用名 `omnik-fk-dashboard`、PID、实验根目录和端口。看板仅监听远端 loopback，通过 SSH 转发访问。

## Mac 连接与自动打开

本机入口为 `~/.local/bin/basal-fk-monitor.py`，使用已有的 SSH 别名 `BASAL`：

```bash
python3 ~/.local/bin/basal-fk-monitor.py
python3 ~/.local/bin/basal-fk-monitor.py --no-open
python3 ~/.local/bin/basal-fk-monitor.py --status
python3 ~/.local/bin/basal-fk-monitor.py --stop
python3 ~/.local/bin/basal-fk-monitor.py --auto
```

| 参数 | 行为 |
| --- | --- |
| 无参数 | 确认远端服务、建立或复用本地 SSH 转发，并打开浏览器 |
| `--no-open` | 建立或复用连接，不打开浏览器 |
| `--status` | 查看本地连接状态和保存的 URL |
| `--stop` | 关闭该连接器管理的 SSH 隧道；远端看板服务继续运行 |
| `--auto` | 将连接工作放入后台，供交互式 SSH 登录的 `LocalCommand` 调用 |

本地优先使用 `127.0.0.1:18780`（转发到远端 `18766`）；端口已被占用时可以选择其他本地端口，以连接器返回的 URL 为准。连接器状态和日志位于 `~/Library/Caches/omnik-fk-dashboard/`。

SSH 配置的自动打开入口仅用于**交互式 `ssh BASAL` 登录**，通过专用 `LocalCommand` 调用连接器的 `--auto`。非交互 SSH、批处理以及连接器内部的 SSH 应禁用该入口，避免弹出浏览器或递归连接；手工运行远程命令时可明确关闭：

```bash
ssh -o PermitLocalCommand=no BASAL hostname
```

`--auto` 表示后台执行，不代表自动识别交互会话；交互判断应由 SSH 入口负责。仅检查标准输入是否为终端，不能可靠区分交互登录与从终端执行的远程命令。

## 指标含义与历史兼容

reward 分项展示日志实际记录的位置、姿态、速度、加速度、default pose、碰撞、关节限位、无效动作和整轨奖励；包含三档数据的新实验还可查看各档位置与姿态奖励。惩罚项按记录的负贡献展示，整轨奖励是事件奖励。各项按训练日志的统计口径读取，不根据平均误差反推 reward。

旧实验支持常见指标别名、弧度到角度的转换，以及已完整记录三档时的线性加和。旧日志没有记录的 reward 分项不会补成零，也不会凭空恢复；实验之间比较时应同时查看 reward 配置、控制频率、环境数和训练步数口径。

DHER 实验应同时查看请求比例、匹配率和**实际重标记比例**。实际比例为 `0` 时，只能说明配置了 DHER 路径，不能据此声称 DHER 已产生训练效果。无交会候选、未观察到合格失败轨迹，或完整 source 历史已被 replay 覆盖，均可能使样本回退普通 replay。看板不修改 replay，也不改变训练采样。

## 数据与显示范围

看板只读实验文件，不修改训练、reward、checkpoint 或 Slurm 任务；服务自己的 PID、状态和日志写入独立状态目录。本机连接器只管理其 SSH 隧道。停止或关闭看板不会停止训练。

每个实验的指标读取器只保留最新 **20,000 条有效记录**；曲线响应最多下采样为 **1,000 个真实采样点**，按时间顺序保留首尾。显示的历史范围和短时峰值因此可能不完整，完整审计应读取原始日志。上述限制不会截断或删除训练文件。

图表不再更新时，依次检查训练日志是否仍增长、远端 `status` / `server.log`、本机 `--status` 和 SSH 连接日志。服务健康只能证明看板可访问，不能单独证明训练仍在运行或已经收敛。
