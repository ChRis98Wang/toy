# Toy Monitor v5 · Agent 多卡配置指南

你是负责部署本地训练看板的 Agent。在有权限访问训练机的工作站运行，先从操作者的排卡单取得每项任务的标识、预期服务器、物理卡和课程。示例中的地址、卡号与路径均为虚构值。只启动只读监测，不运行、结束、迁移或重新配置训练，不切换训练分支，不操作真机。缺少独立计划时照常显示检测结果，禁止把观测值抄成计划再宣告核验成功。

## 1　准备独立的工作目录

在有授权的 Linux 工作站用普通用户执行。需要 Python 3.10+ 和已有的 OpenSSH 配置。使用同一 Bash 会话，先进入发布包所在目录。源码方式可把 `MON` 数组改成 `MON=(python3 -m toy_monitor)` 并留在监测工具仓库根目录。无需在训练目录安装或更新软件。

```bash
umask 077
MON=(python3 "$PWD/ToyMonitor_v5.zip")
"${MON[@]}" --help
BASE="$HOME/.config/toy-monitor"
mkdir -p "$BASE"
WORK=$(mktemp -d "$BASE/session-XXXXXXXX")
printf '本次监测目录 %s\n' "$WORK"
```

确认帮助中包含 `--check` 和 `--require-plan`。只用已核验主机密钥的 SSH 连接。不要使用 sudo、关闭主机验证或把私钥、Token、完整命令行与环境变量放入配置、简报或仓库。配置与采集快照保存在本机私有目录，和训练日志分开。

## 2　先发现真实任务

1. 在本机及授权训练机上核对当前 GPU 编号。若物理卡计划来自宿主机，需在相同编号空间内比对，容器里须先按 UUID 与宿主机对照。看到 `cuda:0`、显存占用或设备名都不能直接断定卡号。
2. 在各机运行下列只读命令。用 UUID 将进程 PID 关联到 GPU index。只检查当前用户自己的训练 PID。对每个 PID 取 `/proc/<PID>/cwd`，只提取 `cmdline` 中训练入口及 `--out`、`--log-dir`、`--gait`、`--toy-risk`、`--continue-on-contact` 等所需参数。相对路径按进程工作目录解析。工具会对已有目录自动执行上述 GPU 与路径匹配。
3. 没有权限、进程已经退出、容器 PID 不同、MIG 无法对应或命令有多个冲突的输出路径时，记录原因并保留待核验状态。严禁按卡号顺序、回放序号、文件修改时间或最空闲的卡猜测归属。

```bash
nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader
```

在 `$WORK/discovery.json` 写入实际确认的 `sources`。先不填 `gpu_map`。下例仅示意格式，必须先替换别名和路径。`host` 省略表示本机。配置中 `name` 唯一，`root` 可为任务目录、父目录或只包含单层通配符的路径。优先用真实绝对路径，跳过软链接。不要重复扫描共享挂载的相同任务。

```json
{
  "sources": [
    {"name":"训练机 A","host":"box-a","root":"/data/toy-*/runs"},
    {"name":"训练机 B","host":"box-b","root":"/data/toy/runs"},
    {"name":"本机","root":"/data/toy/runs"}
  ]
}
```

```bash
"${MON[@]}" --config "$WORK/discovery.json" --once --tail 50 > "$WORK/discovery-result.json"
```

检查 `hosts[].online`、`warnings`、`runs[].host/path/pids` 和 `allocation.observed`。若根目录有超过 30 个历史实验，缩小根目录或用 `--limit 100`，后续命令保持一致。`--once` 成功只说明采集完成。先看能访问的来源，单机离线时单独报告。

## 3　区分长得相像的实验

- 在训练进程对应的工作目录只读查看 `git branch --show-current`、`git rev-parse --short HEAD`。记录启动时的版本证据，训练后切换过分支时仅用当前 HEAD 作线索。用实际启动参数和最新日志交叉验证。`source` 与 `runner` 的长哈希不当作 Git 提交号。
- 无教师 Trot Risk 和 Strict 可能都叫 `direct-trot-wheel-*`。严格课程核对 `strict-*`、`strict_episodes`、`strict_success_rate`。碰撞后继续训练核对 `continue-*`、`continue_on_contact`、`block_episodes`。同一分支的 `contact_course.sh` 可能开启继续接触，不能仅按分支标为 Strict。
- Trot Risk 核对 `toy_risk` 实际模式，区分 `expected`、`shadow`、`off`。Waypoint Cat 的 ContactRisk 核对 `cat-smooth`、接触课程及 `contact_risk_cost` 等风险头记录。轮端 WM 核对 `wheel_wm_version` 和相应轮端指标。预热阶段缺字段记“待验证”。指标与排卡单不一致时保留原始目录名并报告，不替换实验身份。
- Toy 计时任务优先读 `metrics.jsonl` 与 `progress.json`。已有原生 TensorBoard 事件可直接读，若仅有事件文件则该机采集解释器需有 TensorBoard，可配置 `python` 为已有解释器的绝对路径。不要因缺少事件文件重启训练。不要把监测端生成的镜像再次作为来源。

## 4　写正式配置

将确认结果写到 `$WORK/monitor.json`，保留完整来源清单。`task_names` 只设置显示名称，键使用采集输出的原样绝对目录路径。`gpu_map` 只记录有独立依据的计划，值为非负整数，多卡同一任务用数组，例如 `[1,3]`。下面给出一个来源的格式，第二个任务有名称、尚无排卡计划。

```json
{
  "sources": [{
    "name": "训练机 A",
    "host": "box-a",
    "root": "/data/toy-*/runs",
    "task_names": {
      "/data/toy-risk/runs/direct-trot-wheel-A": "① Trot · Risk",
      "/data/toy-cat/runs/cat-contact-E": "⑤ Waypoint Cat"
    },
    "gpu_map": {"/data/toy-risk/runs/direct-trot-wheel-A": 1}
  }]
}
```

计划必须使用实际采集返回的完整目录键。`gpu_map` 支持 shell 模式，路径含 `*`、`?`、`[` 时对键使用 Python `glob.escape(path)`。不可用一个宽泛的 `*trot*` 规则覆盖多项实验。不同主机可各用 GPU 0。为明确要求独占的任务，核对物理设备标识没有跨 SSH 别名重复。多进程同目录时须辨认是同一分布式作业还是多个写入者。

## 5　双次核验

```bash
CFG="$WORK/monitor.json"
verify_toy_monitor() {
  local snapshot="$1" rc=0
  "${MON[@]}" --config "$CFG" --check --require-plan --tail 50 > "$snapshot" || rc=$?
  printf '核验退出码 %s\n' "$rc"
  if [ "$rc" -gt 1 ]; then return "$rc"; fi
  python3 - "$snapshot" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fp:
    s = json.load(fp)
for h in s["hosts"]:
    print(h["name"], "在线" if h["online"] else "离线", *h["warnings"])
for r in s["runs"]:
    a = r["allocation"]
    if r["state"] == "finished" and not a["expected"]:
        continue
    print(r["host"], r["name"], r["state"], r["latest"].get("iteration"),
          "计划", a["expected"], "实测", a["observed"], "PID", r["pids"],
          a["status"], r["course"], r["path"])
for issue in s["checks"]:
    print("待处理", issue)
PY
  return "$rc"
}
first=0
verify_toy_monitor "$WORK/check-1.json" || first=$?
if [ "$first" -le 1 ]; then
  sleep 30
  second=0
  verify_toy_monitor "$WORK/check-2.json" || second=$?
fi
```

退出码 0 表示所配置来源和受监测活跃任务通过所选检查。1 表示需核对 `checks`，2 表示配置或参数错误。普通 `--check` 允许无计划但检测到进程，允许共享卡。`--require-plan` 还要求所有被监测的活跃任务独占卡且与计划一致。检查无法证明没有其他账号或监测范围外的进程使用同一卡。

| 结果 | Agent 处理 |
| --- | --- |
| `verified` | 计划和进程的卡号集合吻合。仍需确认任务身份、`state=live`、`sharing` 为空和两次轮次增长 |
| `detected` | 进程可识别，缺独立计划。报告实测卡，保留待核验 |
| `manual` / `unknown` | 无有效进程证据。核查账号、包含日志的目录、参数与容器 PID |
| `mismatch` | 保留计划与实测两列。报告差异，不挪卡、不改计划 |
| `ambiguous` | 改成逐任务精确目录后复核。相互冲突的计划需单列 |
| 来源断开、日志滞后、课程与目标不符 | 分别标注原因。保留最后可用轮次，不能宣告正在训练 |

把两次结果逐项对照原始排卡单，包括未被发现的目标。必须检查任务总数和身份，不能用多出来的任务抵消缺失项。轮耗较久时等至少两个正常轮次再核对。预热结束后的 CUDA 编译或存档可能暂时延缓写入，只有观察到轮次增加才报告“在推进”。`capture_failed` 单列为性能告警，和 GPU 分配问题分开处理。

## 6　部署看板并交付

检查 `127.0.0.1:8765` 是否已有服务，不杀进程。已有同配置服务可复用，否则选一个空闲端口并报告实际地址。在工作站持久终端中启动下列命令。未核验项仍可只读显示。

```bash
"${MON[@]}" --config "$CFG" --interval 10 --port 8765 --report-dir "$BASE/reports"
```

在同机读取 <http://127.0.0.1:8765/api/state>，确认 `demo=false` 且来源与配置一致。打开 <http://127.0.0.1:8765> 的“设备核对”页，并检查“正在训练”页的轮次、吞吐和关键曲线。历史或离线任务从“历史实验”页核实，不能算作正在训练。检查单卡“导出”和曲线选点的任务名、轮次和数值。按需要用“＋ 历史对比”临时加入指定基线。顶部“导出勾选结果”只针对当前选中项。“批量导出筛选结果”按当前过滤条件一次导出所有匹配项。下载 CSV 对照表和 TXT 详细反馈，核对两者任务数与末轮一致。只在本机核对，不自动发送。仅绑定回环地址。不要公开端口。只有操作者需要原生 TensorBoard 时，才在独立的监测端目录使用 `--tb-dir`，避免并行写入同一镜像。

在终端运行 `"${MON[@]}" --config "$CFG" --brief` 或读取现有服务的 `/summary.txt`，确认只列在训任务。抽查一个严格窗口和一个碰后继续窗口（若有），对齐任务名、样本数、课程判断、实测与预测、最近结算和逐回合覆盖量。历史对比只按操作者指定加入。沿用旧配置升级时只更新监控进程，先确认原配置和端口。请勿停止训练进程。

交付实际看板地址、配置绝对路径、监测进程标识和这张表，每个目标单列一行。没有证据的单元格写“待确认”，禁止输出凭证和完整训练命令行。

| 编号与任务 | 来源 | 计划 GPU | 实测 GPU | PID | 两次轮次 | 课程与到达率 | 核验结果与待办 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 逐项填写 |  |  |  |  |  |  |  |

严格到达率与碰后继续的到达率分列解释，后者同时报无碰到达率。窗口无完整回合时写“待样本”。最后写明核验通过数、日志推进数、缺失或冲突项以及训练进程是否保持原状。
