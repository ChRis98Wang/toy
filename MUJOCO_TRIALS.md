# MuJoCo / mjlab 五组实验

三条分支共用同一份操作说明。每个命令在对应工作树根目录的独立终端运行。卡号是示例。训练不经过 Isaac Lab，BPTT 保持 32 步，WM 监督展开 8 步。不要把权重、私有模型或实验日志提交到 Git。

| 组 | 分支 | 起点 | 唯一要检验的变化 |
|---|---|---|---|
| A | `experiment/mj-waypoint-cat-risk` | 从零 | Waypoint Cat，原始 ContactRisk 对照 |
| B | 同 A | 从零 | 保留风险头训练和真实接触计分，把风险头对想象回报的贡献置零 |
| C | 同 A | 旧版同构型 32 玩具存档 | 保留风险头，新碰撞事件系数从 2.5 提到 3.75 |
| D | `experiment/mj-trot-ab` | 从零 | Waypoint Trot + expected Risk，模型预热后从起点重置的概率由 35% 提到 75% |
| E | `experiment/mj-cat-ab` | 从零 | 无教师直出关节 Cat，新碰撞事件系数从 2.5 提到 3.75 |

A/B 用相同代码、初始化和训练设置，分别观察预测风险参与策略优化的效果。B 保留原有的几何、碰撞与轮端惩罚。C 是接着旧策略做定向微调，用同一批留出场景对比原存档。D 和 E 是探索组，不能用不同构型的成绩差值归因于一个超参数。

## 准备工作树

在已有 `.venv` 和授权 `assets/t1.xml` 的干净 Toy 仓库中，每条分支只准备一次。用下面的命令替换分支名即可。单机同分支可共用工作树，输出目录必须分开。C 校验旧版源码与当前私有 XML，浅克隆需要先获取旧提交。

```bash
root=$(pwd -P)
branch=experiment/mj-waypoint-cat-risk
dest="$root/../toy-${branch##*/}"
git fetch origin "$branch" &&
git worktree add --detach "$dest" FETCH_HEAD &&
ln -s "$root/.venv" "$dest/.venv" &&
ln -s "$root/assets/t1.xml" "$dest/assets/t1.xml"
```

每个终端先进入相应工作树，再设置相同的训练规模。每次从零训练的前 300 轮只更新模型，固定足端扫描持续到第 1500 轮。CUDA Graph 在策略更新阶段启用，检查 `graph_replays` 是否增长。选择单卡后进程内都用 `cuda:0`。

```bash
export TOY_CUDA_GRAPH=1 TOY_COMPILE=1 WM_BATCH=1024 IMAGINATION_BATCH=4096 IMAGINATION_MICROBATCH=4096
common=(--device cuda:0 --seconds 86400 --budget 86400 --num-envs 2048 --rollout 40 --dr-profile deploy --waypoint-mode fan --limit-n 0.5)
cat_mode=(--continue-on-contact --contact-course progressive)
wp=(--gait cat-smooth --reward-profile stable-progress "${cat_mode[@]}")
```

## A、B、C 在 Waypoint Cat 工作树

A 和 B 只切换 `--risk-feedback`，其余配置一致。

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m tools.strict_timed "${common[@]}" "${wp[@]}" --risk-feedback on --event-weight 2.5 --snapshot-at 10000 --out runs/A-risk
```

```bash
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -m tools.strict_timed "${common[@]}" "${wp[@]}" --risk-feedback shadow --event-weight 2.5 --snapshot-at 10000 --out runs/B-shadow
```

C 只接收 `07dbf27` 的完整 Waypoint Cat 渐进课程存档，保存的下一场必须为 32 个玩具。替换本地路径。以下假定原存档使用上面的配置及第 21626 轮。如原并行数、随机域、航点或 rollout 不同，C 要与存档匹配。预算和计时重新计算，保留迭代号、优化器、Actor、Critic、WM、FPM、ContactRisk、原学习率和随机数状态。重建仿真，换新布局，清空不完整窗口及投票。新碰撞事件权重同时进入实测代价和可微想象代价，持续接触时间、严重程度、冲量和绊轮项的系数保持原值。

```bash
PT05=/absolute/path/to/05/latest.pt
git cat-file -e 07dbf27a00f9ad1ca86ea27030eafefaa1cf7cff^{commit} || git fetch origin 07dbf27a00f9ad1ca86ea27030eafefaa1cf7cff
test -s "$PT05" && CUDA_VISIBLE_DEVICES=5 .venv/bin/python -m tools.strict_timed "${common[@]}" "${wp[@]}" --extend-from "$PT05" --risk-feedback on --event-weight 3.75 --snapshot-at 31626 --out runs/C-events32
```

C 缺原始存档时，可去掉 `--extend-from "$PT05"`，将 `--snapshot-at` 改为 10000，使用全新目录。这样 C 从 16 个玩具起步，与 A 比较事件权重。不要把两种 C 的结果混在一起。原来的 `--init-from` 仅迁移部分网络，`--resume` 用于同一版本同一预算下的中断恢复。

## D 在 Trot 工作树

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m tools.strict_timed "${common[@]}" --reward-profile trot-clearance --toy-risk expected --start-line-probability 0.75 --snapshot-at 10000 --out runs/D-trot
```

保留 25% 的场内重置。只有起点出发且已结束的回合计入严格课程，接触超过 0.5 N 即终止。完整窗口连续两次达到 65% 才升级。只看短回合的即时比率可能低估整窗成功率。

## E 在无教师 Cat 工作树

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m tools.strict_timed "${common[@]}" "${cat_mode[@]}" --reward-profile trot-clearance --event-weight 3.75 --snapshot-at 10000 --out runs/E-direct-cat
```

E 保留原渐进代价日程。预热后检查 `effective_event_weight`，随全局接触代价由 0.35 倍爬升到 1 倍。没有更改课程投票、接触判定或动作定义。

## 对比

1. 在各自工作树执行 `.venv/bin/python -m tools.course_report runs/A-risk/metrics.jsonl --last 5`，按任务更换目录。加 `--through 10000` 可截断到指定轮次，`--toys 32` 可筛选密度。报告把完整窗口和当前采集中窗口分开，严格课程也给出最终比率的上下界。勿累加累计计数。
2. 同一分支内同批次配对评估，使用未用于训练的 32 个种子、两个起始相位，按 4、8、16、32 个玩具分组。请把父权重和子权重保存在不同路径。用 `checkpoint_index` 区分策略，排除 reference。新训四组各存一份第 10000 轮快照，C 存一份追加 10000 轮后的快照。课程和学习率有时间条件，轮次相同仍需记录实际采样量与耗时。
3. 首轮统一首碰终止，主指标为 16、32 玩具下无碰撞到达率，同时看超时、摔倒、位移和首次碰撞部位。Cat 另用 `--continue-on-contact`、不同输出名复测，检查到达率、轻碰达标率、每米事件、峰值力。C 必须与原 32 玩具权重同场比较，不能把停步或降级造成的少碰撞当作改善。A/B 的差距需用更多独立训练随机种子复核。

```bash
eval_args=(--device cuda:0 --dr-profile deploy --waypoint-mode fan --limit-n 0.5 --toys 4 8 16 32 --seeds {50101..50132} --steps 900 --no-trace)
.venv/bin/python -m tools.strict eval "${eval_args[@]}" --reward-profile stable-progress --checkpoint runs/A-risk/iteration-10000.pt runs/B-shadow/iteration-10000.pt --output runs/AB-strict.jsonl
.venv/bin/python -m tools.strict eval "${eval_args[@]}" --reward-profile stable-progress --continue-on-contact --checkpoint "$PT05" runs/C-events32/iteration-31626.pt --output runs/C-contact.jsonl
```

D、E 在对应分支中用 `--reward-profile trot-clearance`，替换权重及输出名。跨分支比较用相同评估条件并核对实际场地、航点和 DR 清单。未核对前只作描述性对比。
