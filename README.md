# QYRO T1 在密集玩具间精准落足

> **experiment/planc-ppo 分支**　新实验使用 Isaac Lab 3.0 和 RSL-RL。请先看 [PLANC PPO 安装、五个任务 ID 和训练命令](PLANC_PPO.md)，用 `bash planc_ppo.sh list` 查看注册表。物理 500 Hz，策略 50 Hz。下方保留旧实验说明。

## 旧版 mjlab 与 TGI 对照

> **planc 分支**　[服务器训练和双相位评估](PLANC.md) · 用已有的 `assets/t1.xml` 和 `.venv` 运行 `bash planc.sh smoke`，再用 `bash planc.sh train`。脚本默认 B，保留 A、A1 对照。B 权重需要计划状态，请使用 `bash planc.sh eval --checkpoint 路径/latest.pt` 评估。

[碰撞后继续行走课程](CONTACT_COURSE.md) 可从已有 main 小跑权重启动。用完整回合的到达率、碰撞次数和峰值力逐级增加玩具。下文的 strict 命令默认保留首碰终止。

本地编辑和评测，Colab GPU 训练。仿真使用 mjlab 的 Simulation 与 MuJoCo Warp，学习器从 [ETH TGI 的 ANYmal 四足版本](https://github.com/leggedrobotics/terrain-grounded-imagination/tree/ac75a3233f4fcdffb9d677be9d7284fb801a7619/tgi_anymal) 移植。Git 仓库只含代码和说明。先按[本地资产说明](assets/README.md)放好模型，再按[安装指南](START_HERE.md)检查环境。

逐回合动力学随机化使用 `--dr-profile dynamics`，覆盖训练、配对评估和本地回放。默认关闭。[参数范围与完整命令](DOMAIN_RANDOMIZATION.md)包括质量、惯量、质心、关节增益、地面接触和机身扰动。

## 本机交互仿真

```bash
bash install.sh cpu
./play.sh --paused --body FL-foot
```

优先使用 `runs/strict-current/latest.pt`，再依次检查 `runs/current/latest.pt` 和 `runs/latest.pt`。可用 `--checkpoint` 明确选择。严格存档自动启用玩具接触力终止。旧存档可加 `--limit-n 0.5`。窗口左上角显示实际加载的迭代号。启动时固定模型，想换到更新的权重请重开窗口。默认强制使用布局 7 和 112 个固定玩具，所以训练处于平地阶段也可以检查密集场地。

```bash
./play.sh --training-scene                     # 使用存档当时的玩具数量和布局
./play.sh --checkpoint runs/latest.pt --seed 7  # 指定最初的短训权重
./play.sh --reference --seed 7                 # 只使用对角时钟与逆运动学
./play.sh --body RL-wheel --solo --speed 0.5   # 半速观察左后轮
./play.sh --camera top --seed 101 --toys 64    # 俯视另一个布局
./play.sh --headless --steps 50 --commands 5 --diagnostics 5
./tools/local.sh test
```

`./tools/local.sh play --viewer` 也会进入新窗口。旧的无界面 `./tools/local.sh play` 和 `compare` 仍默认读取 `runs/latest.pt`，可传 `--checkpoint`。脚本使用 CPU 物理仿真，Warp 初始化时可能提示找不到 CUDA 设备。窗口只负责显示，诊断图形不参与物理碰撞或策略计算。

| 快捷键 | 操作 |
| --- | --- |
| 空格、→、R | 暂停或继续、单步 20 ms、重新开始。默认循环，`--once` 只运行一次 |
| V | 跟随、俯视、全景之间切换 |
| 1、2 | 开关粉色 FPM 落足预测点、四足扫描点。深蓝代表低平地面，黄色代表凸起 |
| 3、4 | 开关浅绿色接触模型、世界坐标系下的接触力箭头 |
| [ 和 ] | 轮换 13 组接触部位，面板显示当前选中部位的间隙、预测载荷概率、三轴力和最近 2 秒竖直力曲线 |
| 5 | 只看当前接触组及对应腿的扫描点。选机身时保留四足扫描 |
| O、P、I | 切换 54 维观测页和力学页、隐藏右侧面板、隐藏全部文字和面板 |
| M | 显示白色安全参考点与最近一次实际落地。绿色为精准落地，红色为碰玩具，橙色为其他偏差 |

### 如何读图

- 左侧显示 12 个关节的实际目标角，单位为弧度。S 为时钟要求支撑，C 为实际竖直力超过 2 N。每腿依次为髋外展、髋屈伸、膝。两后轮没有指令，只有被动阻尼。
- FPM 预测下一次落足相对当前足端的水平位移。世界坐标中的点先经过机身偏航角旋转，Z 值查自高度图。每个预测点周围沿偏航方向取 5×5 个点，覆盖 20×20 cm，间距 5 cm。右侧小图朝上为前，左侧为机器人左方。M 键显示的白色点由奖励函数计算，不能当作 FPM 预测结果。
- 四个末端、四条小腿、四条大腿与机身组成 13 个接触组。绿色轮廓表示世界模型使用的代理几何。青色箭头为模型用上一步状态和当前动作预测的接触力。橙色为 mjlab 求解器同一控制周期的 5 个物理子步平均接触力。实际力箭头锚点按子步接触力模长加权。为区分重叠箭头，绘制时左右偏移 9 mm。箭头默认每牛顿 2 mm，最大 45 cm，低于 0.5 N 隐藏，面板保留实际数值。
- 右侧 Error 为选中部位的三维力差的模长，Mean/13 为全部 13 组的平均误差。Next-state error 依次为机身位置、线速度、角速度的单步向量误差。初始暂停时尚无仿真测量，按 → 后才开始对比。力曲线覆盖最近 100 个控制周期。
- `--diagnostics N` 每隔 N 步打印一次原始数值。包含实际送入策略的观测与扫描、FPM 世界坐标、各组预测力与仿真力、接触位置、预测载荷概率和机身误差。`--commands N` 按相同间隔输出各关节的目标值。

### 策略实际输入

O 页按策略网络运行均值和方差归一化之前的顺序显示。索引从 0 开始。

| 索引 | 维数 | 物理量或计算 |
| --- | ---: | --- |
| 0–2 | 3 | 机身坐标系线速度 |
| 3–5 | 3 | 机身坐标系角速度乘 0.2 |
| 6–8 | 3 | 重力单位向量投影到机身坐标系 |
| 9–22 | 14 | 所有关节相对零位的 sin(q − q_home)，含后轮 |
| 23–36 | 14 | 关节速度乘 0.05，含后轮 |
| 37–48 | 12 | 上一控制周期裁剪到 ±1 的腿部残差动作 |
| 49–50 | 2 | 全局步态相位的正弦和余弦 |
| 51–53 | 3 | 目标前向速度减世界系 x 速度、负的世界系 y 位置、负的旋转矩阵 R[1,0] |

FPM 使用以上 54 维。策略另接收 100 个相对高度，数值为机身高度减地形高度再减 0.4 m，裁剪到 ±1，并加入机身航向坐标系的预测落足 XY（8 维）和安全候选相对预测点的偏移（8 维），合计 170 维。实际接触力用于监督与评测，没有直接输入策略。价值网络使用上述 170 维、50 个大范围高度点、4 个接触标志以及前足、前小腿、其他部位三组最小净空，共 227 维。世界模型输入为 40 维机体和关节状态、122 维地形特征、当前与上一步各 12 维动作、2 维时钟，共 188 维。训练使用仿真真值和已知地形。

## 训练输出

运行产物保存在本地 `runs/`，不随源码发放。每次使用独立输出目录。匹配任务和版本后才恢复权重；详细续训约束见 [Agent 交接](AGENTS.md)。

## 修改后上传和训练（原始模式）

严格任务请使用 [交接与运行说明](START_HERE.md) 中的命令。

先用 `git diff` 和 `git colab pack --include-mjcf` 在本机检查改动和上传文件。只有在允许将简化训练模型传给个人 Colab 时才使用 `--include-mjcf`。这个选项仅附加本地 `assets/t1.xml`，Git 忽略规则保持不变。默认上传当前工作区，包括允许目录下尚未提交的新文件。工作区含敏感信息时先移走它们。项目用 [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 直接同步，本地 Git 独立管理版本，不需要公开代码或在 notebook 中保存 GitHub 令牌。使用 GitHub 私有仓库时仍然不要上传训练产物或授权文件。

**下列启动命令会消耗账号算力。** 在本机保留终端运行。已有权重时，下面一条命令会申请独立 T4、上传工作区、安装依赖、从本机恢复并追加 32 轮、取回权重与日志、释放 T4。删除 `--resume` 可从头训练。

```bash
./tools/t4.sh --resume --include-mjcf --num-envs 64 --rollout 40 --iters 32 --save-every 8
```

希望固定到某个 Git 版本，或在同一台 T4 上多次修改时，可以改用分步方式。两个流程选一个即可。

```bash
git colab start --gpu T4
git colab push HEAD --include-mjcf
git colab setup
git colab train --num-envs 64 --iters 32 --rollout 40 --save-every 8
git colab pull --metrics
git colab resume --num-envs 64 --iters 8 --rollout 40 --save-every 4
git colab eval --device cuda:0 --seed 101 --steps 300
git colab pull --metrics
git colab stop
colab usage
```

- `git colab push HEAD` 只上传当前提交，使用前先提交希望训练的改动。`git colab push` 直接传工作区。每次推送会验证 SHA-256 并切换源码目录，训练进行中不要推送。新会话和依赖变更后需要 `setup`。
- 训练输出在云端 `/content/t1-runs`，与代码目录分开。每次 `pull --metrics` 校验下载，在本机 `runs/` 中按 SHA-256 保留被替换的旧文件。远端临时盘随会话消失，长训建议分段并经常拉取。
- `resume` 总是上传本机 `runs/latest.pt`，在同一会话追加前也要先拉取。恢复四组网络、优化器和归一化统计，重新初始化仿真。轮数为**追加量**。布局种子、玩具数、步态参数、网络宽度与轮阻尼沿用存档。更改这些参数请从头训练。新会话的指标文件仅含本次训练，旧文件保留在本地。
- 一键脚本在下载连续失败两次时会保留 T4 以便取回结果，仍会计费。中断、断网或异常退出后立即用 `git colab status` 和 `colab sessions` 核实状态。必要时运行 `git colab pull --metrics`，随后 `git colab stop`。脚本没有自动计时上限。
- 会话状态位于本仓库的 `.git/colab`，名称为 `t1-foothold`。上传清单限定在 `assets/`、`t1/`、`qyro_t1/`、`tests/`、`tools/` 及少量顶层文件，排除隐藏文件、常见密钥、虚拟环境、日志和权重。

## 从哪里改实验

| 文件 | 内容 |
| --- | --- |
| [资产说明](assets/README.md) 与 [robot.py](t1/robot.py) | T1-V2 原始型号，12 个腿部动作，两个无驱动后轮，默认被动阻尼 0.5 |
| [gait.py](t1/gait.py) | 左前与右后同相，右前与左后同相，两对相差半周期。频率 1.65 Hz、支撑占比 60%、目标速度 0.20 m/s、抬脚 79 mm |
| [course.py](t1/course.py) | 默认种子 7，2.6 m × 1.1 m 平地区域放 112 个固定方块、圆柱和球。相同几何产生碰撞体、1.5 cm 高度网格与三维距离查询 |
| [task.py](t1/task.py) 与 [sim.py](t1/sim.py) | 时钟进入观测、参考动作和奖励。腿部策略输出逆运动学参考的残差。物理步长 4 ms，每 5 步控制一次。用求解器接触力提取落足 |
| [ETH 模块对应关系](t1/eth/PROVENANCE.md) 与 [learner.py](t1/learner.py) | 复用 ANYmal 地形查询，适配接触冲量世界模型、四足落点预测、策略、价值网络及事件截断回报。预测落足点周围每足查询 5×5 网格 |

这是可训练的最小移植。训练从当前采样批次学习，世界模型默认展开 3 步，策略在模型内预测 4 步。未复现完整经验回放。固定场地训练使用单个布局，历史入口 `tools.timed_train` 按时间分段切换场地。[首碰终止课程](START_HERE.md#首碰终止课程如何升降级)按起跑线回合的无碰撞到达率升降级，约 65% 的重置从无初始玩具碰撞的场内位置出发。可用 `--start-line-only` 强制从起点出发。玩具不滚动，地形来自仿真真值，轮缘与地形法向接触为近似。权重仅供仿真实验。

## 怎样判断是否进步

评测从起点出发。以足端纵向位置在 0.30 到 2.90 m 内且由离地转为接触的事件计数。接触按该控制周期平均竖直力大于 2 N 判定。`field_toy_rate` 为落地周期内该足与玩具产生大于 0.5 N 接触的比例。`field_precise_rate` 还要求该足没有上述接触、足底采样最高点不超过 6 mm、距当时根据机身姿态选取的邻近安全参考位置不超过 5 cm。无有效落地时显示 null。训练中从场内起步达到终点不能证明从起点走完全程。

请使用固定的留出种子、起点和两种对角相位，分别报告首碰、前进距离、跌倒和无碰撞到达。相同后端和场地上进行配对评估；本仓库不含历史评估记录。

## 换电脑

安装、环境注册、训练和 Colab 配置见 [START_HERE.md](START_HERE.md)。
