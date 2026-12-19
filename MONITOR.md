# Toy 多服务器训练监测

在能登录训练服务器的 Linux 工作站上运行。网页和规则摘要均在本机运行。已有训练无需重启或切换分支。

需要在多台机器部署时，把 [Agent 多卡配置指南](MONITOR_AGENT.md) 交给工作站上的 Agent。按本轮排卡单配置，示例卡号与路径只用于说明格式。

## 快速使用

运行发布包时直接用 Python 打开 ZIP，无需解压。使用仓库源码时，在本分支根目录把命令中的 `python3 ToyMonitor_v2.zip` 换成 `python3 -m toy_monitor`。监测端建议 Python 3.10 及以上，实测 Python 3.12。基础功能只用标准库和 OpenSSH。

```bash
python3 ToyMonitor_v2.zip --demo
```

打开 <http://127.0.0.1:8765>。演示使用五个模拟任务，不连接训练机。按 Ctrl+C 退出。只看本机日志可用 `python3 ToyMonitor_v2.zip --local ~/toy/runs`。

## 多机多卡

下例中 `box-a` 和 `box-b` 是工作站的 SSH 别名，路径换成各机的任务输出根目录。先确认能非交互登录、主机密钥已验证且可运行 Python。远端读 Toy JSONL 只需系统 Python 3.8+。用单引号保留远端 `~` 和 `*`。

```bash
python3 ToyMonitor_v2.zip \
  --ssh 'box-a:/data/toy-*/runs' \
  --ssh 'box-b:~/toy/runs' \
  --local ~/toy/runs
```

- `--ssh` 与 `--local` 均可重复。每个来源独立轮询，同一来源内多个任务只发起一次 SSH。采集器通过标准输入运行，不会往训练目录安装软件或读取模型权重。
- 同卡多任务分行展示，单个任务占用多卡时一行显示多个卡号。展开设备栏可查看整卡利用率、显存和温度。整卡占用不能归因于某一个进程。
- 通过 NVIDIA 物理卡 UUID 和进程 PID 关联当前用户的训练进程，核对输出目录与进程工作目录。`cuda:0` 可能经过映射，不用它推断物理卡号。无 `nvidia-smi`、容器 PID 不同、未使用 `--out` 或 `--log-dir` 时，任务仍可显示。已结束任务可能没有卡号。
- 每个来源有唯一名字，同一台机器的多个根目录优先用通配路径。符号链接会跳过，请填实际路径。共享存储中避免重复配置同一批任务，否则吞吐会重复统计。

将 [配置示例](monitor.example.json) 中的卡号、路径和别名替换成真实值。可以复制 [monitor.example.json](monitor.example.json) 到仓库外，用 `python3 ToyMonitor_v2.zip --config ~/toy-monitor.json` 启动。`host` 省略时读本机，`python` 可选远程虚拟环境的绝对解释器路径，`port` 是可选 SSH 端口。`gpu_map` 用完整目录路径或目录名的 shell 匹配规则指定物理卡，自动检测到的进程优先。`gpu: false` 关闭设备查询。请勿在配置文件里写密码、私钥或令牌。

## 卡号核验

`task_names` 的键使用 `--once` 输出的完整目录，值为页面上显示的任务名称。显示名称不参与 GPU 匹配。`gpu_map` 表示独立的部署计划，每个键对应一个活跃目录。值可以是单个卡号或同一任务的卡号数组。推荐使用精确路径，含通配字符的路径先用 Python `glob.escape` 转义。

```bash
python3 ToyMonitor_v2.zip --config ~/toy-monitor.json --once
python3 ToyMonitor_v2.zip --config ~/toy-monitor.json --check
python3 ToyMonitor_v2.zip --config ~/toy-monitor.json --check --require-plan
```

- `--check` 只读采集一次，输出 JSON 和 `checks`。未发现活跃任务的来源、错卡、映射歧义、指定目录缺失或无进程证据会返回 1。无独立计划但有进程时允许通过。命令行和配置错误返回 2。
- `--check --require-plan` 还要求所有受监测活跃任务都有匹配的计划，互不共用 GPU。通过返回 0。用 GPU UUID 摘要识别同一张卡的不同 SSH 别名。只能核对监测范围内的任务，不能保证整张卡没有其他程序。无法比较容器和宿主机编号时请在宿主机再次核验。
- `runs[].allocation.expected` 是计划卡号，`observed` 是从进程取到的卡号，`sharing` 在任务层列出同卡任务。旧字段 `gpu` 可能回退到计划值，不可作实测依据。`verified` 只表示卡号一致，日志是否推进要比较两次快照的轮次。`--demo` 和 `--tb-dir` 不能与 `--check` 同用。

在“卡片”看轮次、到达率、整卡显存和吞吐，在“列表”看存档和阶段，切换到“卡号核验”可核对 PID、实测卡和目录。状态筛选中的“卡号待核验”包含没有计划的活跃任务。点击卡片标题可查看训练诊断，勾选“对比”即可叠加对应曲线。

## TensorBoard 与当前训练的关系

`qyro_t1/registry.py` 设有 `logger="tensorboard"`，依赖也包含 TensorBoard。五组实验使用的 `tools.strict_timed` 和自定义 `TgiRunner` 实际写入 `metrics.jsonl`。计时训练另有 `progress.json`。单独运行 TensorBoard 不能直接显示这两种文件。

**读取已有事件。** 指向含 `events.out.tfevents.*` 的目录或父目录。采集端 Python 需要安装 TensorBoard，远端可选已有的 Toy 虚拟环境。支持传统 scalar 和单值 tensor，保留原始标签，并识别常见 `Train/mean_reward`、`Perf/total_fps` 等。若同目录也有 `metrics.jsonl`，优先使用 Toy 日志，防止重复显示。

**把 JSONL 转为 TensorBoard。** 仅监测端需要安装 TensorBoard。已有 Toy 虚拟环境可直接使用其中的 Python。`--tb-dir` 把首次载入的最近若干轮和之后新增的指标写入独立的本机事件目录，每个任务分开。需要原生 TensorBoard 界面时，在另一终端执行最后一行。

```bash
python3 -m pip install 'tensorboard>=2.16,<3'
python3 ToyMonitor_v2.zip --ssh 'box-a:/data/toy-*/runs' --tb-dir ~/.cache/toy-events
tensorboard --logdir ~/.cache/toy-events --host 127.0.0.1 --port 6006
```

标签分为 `Toy/Train`、`Toy/Course`、`Toy/Perf`、`Toy/Model`、`Toy/Gait` 和 `Toy/Wheel`。可单独查看四足触地数、两只轮子的碰撞分区和力。状态枚举在 `ToyState` 下，映射见 `toy_monitor/tb.py`。日志无逐行绝对时间时，以导入时间写入 wall time，历史曲线请选择 Step 横轴。原生事件目录不会再镜像一次。

## 解读监测结果

1. 表格的轮次和保存轮分别来自最后一条有效指标和最后一个已发布分片。只把显式的 `finished` 和 `error` 当作结束状态。近期更新说明文件近期写入。默认同时超过 180 秒和五倍同阶段轮耗时中位数才提示滞后，编译、存档或挂载延迟也可能导致滞后。SSH 断开时保留上次快照并标为离线，断线期间不计入总吞吐。
2. 勾选任务叠加曲线。默认按最后一轮对齐，也可以使用实际轮次。每行的小图与对比图使用相同指标。缺失的值留空，图上不跨缺失轮次连线。
3. 严格课程看 `strict_success_rate`。碰后继续的课程分开看 `block_goal_rate`、`block_clean_goal_rate` 和 `block_gentle_goal_rate`。零完整回合时不报 0% 到达率。展开摘要可查上个有样本窗口、最近分段计时、后肢宽度和落点误差。
4. 相邻轮次在同一布局、阶段和捕获批次中都处于 `replay`，且 `graph_replays` 增长，才显示连续回放。`capture_failed` 触发告警。相同配置和布局的最近 25 条吞吐中位数比前 25 条低 30% 以上时提示回落。
5. 简报由本机规则生成，不调用云端模型。点击“导出简报”获取全部任务的纯文本摘要。单次采集加 `--once`，标准输出为 JSON。还可读取本机 `/api/state?metric=reward` 与 `/summary.txt`。浏览器暂停刷新仅冻结页面，后台采集继续。

## 运行边界

- 默认 `--interval 10 --stale 180 --timeout 40 --limit 30 --depth 3 --tail 500 --port 8765`。每台机首轮发现最近 30 个任务，首次最多载入每个任务最后 500 行，之后追加。可用 `--tail 2000` 增加回看范围。JSONL 单次读取上限 32 MiB。正在写入的半行等换行后再消费。
- 原生事件每个文件至多从末尾检查 16 MiB，忽略超过 1 MiB 的记录和非标量插件。假设同一事件文件内步数递增。训练重启或切换实验请用新输出目录。镜像按记录过的最大步数去重，一个镜像目录只用一个监测进程写入。工具不解包检查点 ZIP。
- 网页只监听工作站回环地址。请在自己的工作站使用，避免在不可信多人机器上开放无认证页面或暴露到公网。远端仅使用现有 SSH 配置和已知主机密钥。请勿将训练日志、个人配置、权重或主机地址提交到仓库。

## 离线验证和打包

```bash
python3 -m unittest discover -s tests -p 'test_monitor*.py'
python3 -m toy_monitor.pack dist/ToyMonitor_v2.zip
python3 dist/ToyMonitor_v2.zip --demo --once
```

安装 TensorBoard 后可运行完整事件读写测试。测试使用临时目录和合成数据，不加载仿真或启动训练。
