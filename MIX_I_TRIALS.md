# Toy 七组学生的短测与续训

[六卡实验与电脑端启动命令 · E、I 续训，H 同权重落足、摆动、后轮对照](IMPACT_EXPERIMENTS.md)

先比较同一份 H 权重在 H 和 I 的结果，判断加入多时域风险和空间风险评分的整体收益。其他组保留不同的学习历史，主要用于筛选续训起点。七组都用 [Mix I 联合训练](MIX_I.md)，原目录的 resume 会继续旧机制。

|代号|分支 experiment/toy-distill- 后缀|原学生目录前缀|用途|
|---|---|---|---|
|H|mix-h|mix-h-gpu5-|H 对照|
|I|mix-i|与 H 共用快照|H 加入多时域预测和 Risk Field|
|HW|mix-h-warmup|mix-h-warmup-gpu1-|已预热的 H，保留其起点|
|M|memory-m|memory-m-|小记忆库，M 网络|
|F|mix-f|risk-wide-gpu3-|从 Wide 升级到 Field|
|RF|mix-f-risk-field|risk-field-gpu7-|保留已学 Field|
|E|mix-e|risk-field-gpu4-|Field 加锁定计划头|

F、RF、I 使用相同的目标网络。三者的区别是初始化。所有学生从原同步 Trot 自适应 v2 的完整 latest.pt 迁移，冻结教师均为 22408 轮、80 玩具，重建优化器与调度。候选落点需有 ToF 支持才能参与类别采样。更低的预测损失不保证减少重碰。

## 启动前

在 4004 和本机分别激活原 Isaac Lab 3.1 的 Python 3.12 环境。以下命令使用 Bash，在已有 Toy 仓库中执行一次。保留正在运行的目录。确认所选 GPU 空闲后由操作者启动。

```bash
git fetch origin 'refs/heads/experiment/toy-distill-*:refs/remotes/origin/experiment/toy-distill-*' &&
git worktree add --detach ../toy-i-trials origin/experiment/toy-distill-mix-i &&
cd ../toy-i-trials
```

为每台机器指定存有旧实验子目录的 RUNS、私有模型 XML 和原机器人 STL 所在的 MESH。路径均用绝对路径。若旧实验没有启用机器人遮挡模型，可以去掉 --mesh。每台机器自选一个新 OUT，保留至实验结束。

```bash
RUNS=/path/to/old/runs
XML=/path/to/assets/t1.xml
MESH=/path/to/robot_mesh_dir
OUT="$PWD/runs/mix-i-trials-01"
JOBS=1:HW,3:F,4:E,5:H,7:I,7:RF   # 4004，GPU 7 顺序跑两组
# JOBS=0:M                         # 本机改用这一行
opts=(--out "$OUT" --jobs "$JOBS" --runs "$RUNS" --xml "$XML" --mesh "$MESH")
python tools/mix_i_batch.py plan "${opts[@]}"
```

plan 仅读取元数据和校验文件。若找到多份或缺少历史目录，按组指定文件后重跑 plan。例如 `opts+=(--source F=/path/to/risk-wide/latest.pt)`。H 和 I 同批时指定 H 即可。若冻结教师不在各组 latest.pt 旁的 frozen_teacher.pt，加入 `opts+=(--teacher /path/to/teacher.pt)`。核对教师摘要、起始轮次和分支版本。plan 不分配显存，无法验证 4004 的 CUDA、Warp 或物理运行状态。

## 每次只启动一个阶段

```bash
python tools/mix_i_batch.py pilot "${opts[@]}"
```

每组固定代码和旧权重，1024 环境、128 步、微批 32、种子 31517。使用 50000 轮的完整调度，到第 300 轮停训并评估。每 25 轮在同一进程换布局，12 张图覆盖全部 9 档。教师实控前 500 轮 30%，之后 1000 轮 10%，第 1501 轮起 0%，全程保留动作标签。普通布局全物理和强视觉比例分别是 75% 和 70%，每隔 12 张图换为全强度一组。确定性学生、PPO 探索、示范分开计数。评估在独立进程中进行，进程之间释放显存是预期行为。

检查各组 OUT/代号/report-300.json 与 train-300.log。若训练已完成且仅评估中断，先检查日志，把未写出 evaluation.json 的残缺评估目录移到别处，再运行 `python tools/mix_i_batch.py audit --out "$OUT" --jobs 5:H`。audit 只补第 300 轮的评估。程序不驱逐其他进程，不自动重启失败的训练，不覆盖旧实验。GPU 编号使用 nvidia-smi 的物理编号。

仅对通过的组执行下一条，按需缩减 JOBS。同一组保留原 OUT。示例只选 H、I。

```bash
python tools/mix_i_batch.py handoff --out "$OUT" --jobs 5:H,7:I
```

第 1800 轮包含 300 轮完全自主采样。查看各组 report-1800.json 后再决定是否长训。以下命令只选择经过人工复核的组。五万轮是计划总数。

```bash
python tools/mix_i_batch.py train --out "$OUT" --jobs 7:I
```

## 怎么判断是否值得继续

每档以种子 890001–890003、每图 128 个环境，比较原学生和当前确定性学生的首次穿越。16、24、48、80 玩具都开全物理和强视觉，包括 Mix I 的附加传感器扰动。评估仅使用学生，报告保存在各组 eval-阶段-玩具数/evaluation.json，阶段 0 为原学生。delta 是当前减原学生，率用小数，带 _reduction 的字段是相对降低比例，正数表示下降。

- 全程核对调度、PPO 样本、有效选点、随机域和数值有效性。显存采样最小余量低于 1536 MiB 或缺失需复核，采样间峰值仍可能更高。
- 任一档到达率或轻碰达标率下降超过 5 个百分点，跌倒率增加超过 2 个百分点，或首次穿越平均 X 前速下降超过 0.05 m/s，需复核。300 轮只排查明显退化。
- 从 1800 轮起，24、48、80 中至少两档需同时满足事件降低至少 10%、平均峰力降低至少 5%、后轮重碰回合率不升，且该档至少两张图上事件与平均峰力同时下降。
- 每组独立判定。review 会拦截下一阶段，pass 只表示通过本次筛选。三张图不足以确认泛化。长训前复核各档绝对轻碰率，特别留意 80 玩具仍为零的情况。用未参与筛选的地图和多个训练种子复测。

真机接口保留 ToF、IMU、关节、UWB 航点和内部历史。地形真值、接触、特权状态、教师动作不进入部署输入。实机还需另做录制回放、时延和失联检查、硬件在环及保护架验证。
