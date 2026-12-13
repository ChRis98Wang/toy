# QYRO T1 精准落足实验交接

在 Linux x86_64 上进入此仓库。先按[资产说明](assets/README.md)安装本地仿真资产。使用 Bash、Git、uv 和可联网的 Python 安装环境。无需相邻的 mjlab 工程、Isaac Lab 或原作者账号。大体积第三方依赖由锁定清单安装。回放使用 CPU，窗口需要本地图形桌面。

## 1　安装与检查

```bash
bash install.sh cpu
.venv/bin/list-envs | grep QYRO
bash tools/local.sh test
```

本机使用 NVIDIA GPU 训练时，将安装命令换为 `bash install.sh cu128`。脚本通过 uv 创建 Python 3.12 环境并可编辑安装项目。CPU 模式仅替换 Torch 和 torchvision 的构建，移除 GPU 专用依赖。首次编译 Warp 内核需要时间。

| mjlab 任务 ID | 用途 |
| --- | --- |
| `Mjlab-QYRO-T1-Foothold-TGI-Strict` | 推荐实验。任一机器人部位与玩具在单个接触点的三维合力模长严格大于 0.5 N 即判失败 |
| `Mjlab-QYRO-T1-Foothold-TGI` | 复现早期目标，记录碰玩具但不因此终止 |

注册来自 `pyproject.toml` 的 `mjlab.tasks` 入口及 `qyro_t1/registry.py`。两者均使用自定义 TGI 训练器，训练默认 64 个并行环境，回放 1 个。每个控制周期检查 5 个 4 ms 子步。任一子步超限就记录首个部位、力值和子步，控制周期末以真正的终止信号结束该环境，清除同周期成功奖励并阻断价值回传。其他环境继续。地面支撑、自碰撞及恰好 0.5 N 均不会触发此项。世界模型使用的力标签仍是 5 子步均值。预测轨迹使用地形风险和事件截断，真实超限来自求解器。

## 2　选择权重及回放

如有单独提供的 strict 基线，可用 `./play.sh --checkpoint runs/strict-current/latest.pt --training-scene --once`。在原命令后加 `--dr-profile dynamics` 即可用动力学扰动测试旧策略。

```bash
./play.sh --checkpoint runs/current/latest.pt --limit-n 0.5 --seed 101 --paused --body FL-shank
./play.sh --checkpoint runs/latest.pt --limit-n 0.5 --seed 101 --once
./play.sh --reference --limit-n 0.5 --seed 101 --once
./play.sh --headless --steps 100 --commands 5 --diagnostics 5
```

`runs/latest.pt` 是原第 40 轮，`runs/current/latest.pt` 是原第 1168 轮。较新的训练属于另一个实验，本源码仓库不包括任何历史存档。迭代号仅在同一实验内可比。默认回放使用 112 个玩具，`--training-scene` 按存档的地形回放。空格暂停，右箭头单步，1 和 2 开关 FPM 点和四足 5×5 扫描，3 和 4 开关接触几何和力对照，方括号切换部位，O 显示 54 维本体观测。完整键位见 [README](README.md)。

## 3　从头训练与评测

[逐回合动力学随机化](DOMAIN_RANDOMIZATION.md)在 strict 训练、评估和回放时都使用 `--dr-profile dynamics`。省略则保持名义物理参数。先用下面命令在 CPU 上检查流程。每次使用新的输出目录，避免覆盖存档。没有传入 `--resume` 就从随机初始化开始。

```bash
.venv/bin/python -m tools.strict train --device cpu --toys 16 --num-envs 4 --rollout 8 --iters 1 --out runs/check-cpu
.venv/bin/python -m tools.strict eval --checkpoint runs/latest.pt runs/current/latest.pt --toys 112 --seeds 101 102 103 --output runs/strict-eval.jsonl
.venv/bin/python -m tools.strict eval --guidance --toys 112 --seeds 101 102 103
```

mjlab 自带命令行也能直接训练。该入口固定使用 112 个玩具。下例只验证一个 CPU 更新。

```bash
.venv/bin/train Mjlab-QYRO-T1-Foothold-TGI-Strict --env.scene.num-envs 2 --agent.num-steps-per-env 5 --agent.max-iterations 1 --gpu-ids None
```

以下两种 GPU 训练可独立运行。第一条固定密度。第二条使用与新 T4 实验相同的渐进课程，按 16、32、64、96、112 个玩具和混合密度切换，每 10 分钟更换种子。课程额外使用地形引导的摆腿和落点作为策略训练的辅助监督，推理仍只需 54 维本体状态和 100 个高度值。只在控制器消融试验 `--guidance` 中单独使用引导器。

```bash
.venv/bin/python -m tools.strict train --device cuda:0 --toys 32 --iters 200 --out runs/fixed32
.venv/bin/python -m tools.strict_timed --device cuda:0 --seconds 86400 --budget 86400 --out runs/curriculum24
```

固定场地训练可加 `--resume <权重路径>`，场地由本次命令指定。计时课程只接受同一版本、相同阈值和总预算的课程存档，接续时设置原 `--budget`、剩余 `--seconds` 和新目录。恢复网络与优化器，重新创建并行仿真。历史 `python -m t1.train` 和 `tools.timed_train` 保留早期奖励和终止规则。

## 4　可选的 Git 与 Colab 工作流

公司 GPU 使用 [AGENTS.md](AGENTS.md) 中的本地命令，不需要 Colab。若另外获批使用 Colab，仍不要提交 `runs/`、本地资产、授权文件或虚拟环境。

下列命令会分配计费 T4，需要 Linux 用户级 systemd。`--include-mjcf` 显式将训练必需的本地 `assets/t1.xml` 附加到临时 Colab 传输包。请先确认该模型可用于个人 Colab。只在确认资源预算后运行。首个终端运行训练和下载管理器，第二个终端在会话创建后挂载自己的 Drive。首次在发行包内启动前，如有随包的严格快照，请先按下方命令保留。

```bash
if [ -d runs/strict-current ] && [ ! -L runs/strict-current ]; then mv -n runs/strict-current runs/strict-snapshot; fi
python3 -m tools.long_job --strict --hours 24 --drive-backup --include-mjcf --dr-profile dynamics
```

```bash
colab --config "$(git rev-parse --absolute-git-dir)/colab/sessions.json" drivemount -s t1-foothold /content/drive
```

每次运行生成独立目录。运行中不要再次推送。检查 `git colab status`、`colab usage` 和云盘的 `QYRO_T1/<run-id>/progress.json`。本机离线时本地下载和续接暂停，远端仍受平台回收影响。需要提前停机时先确认本地或 Drive 的权重，再执行 `git colab stop`。管理器的小时数是含安装和收尾的资源上限，不能保证平台连续运行 24 小时。

训练依赖本地放置、未随仓库发布的 `assets/t1.xml`。ETH 模块的对应关系和许可见 [PROVENANCE](t1/eth/PROVENANCE.md) 与 [LICENSE](t1/eth/LICENSE)。原始机器人样机资料不随仓库发布。仿真研究权重未经真机验证。
