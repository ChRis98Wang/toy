# K 系列 · 提前重碰预警

[逐组技术说明与网络输入图](docs/K_Early_Warning.html) · [监控器分支](https://github.com/ChRis98Wang/toy/tree/tools/training-monitor)

## 续训正在使用的 K

训练机使用与原任务相同的 Isaac Lab Python、私有模型和网格。先让指定组完成保存并退出，确认对应 GPU 空闲。其他组可以保持运行。在新检出的 `experiment/toy-distill-k-warning` 仓库根目录执行。每次只指定一组，`TRAIN` 用绝对路径指向原训练目录，内含 `latest.pt` 和 `frozen_teacher.pt`。

```bash
: "${TRAIN:?请设置原训练目录}" "${GPU:?请设置空闲卡号}"
(
  set -euo pipefail
  test -s "$TRAIN/latest.pt" && test -s "$TRAIN/frozen_teacher.pt" || exit 1
  backup=$(mktemp -d "$TRAIN/before-warning.XXXXXXXX")
  cp "$TRAIN/latest.pt" "$TRAIN/frozen_teacher.pt" "$backup/"
  opts=()
  if [[ -n "${MESH:-}" ]]; then opts+=(--robot-mesh-dir "$MESH"); fi
  CUDA_VISIBLE_DEVICES="$GPU" bash distill.sh resume --resume "$TRAIN/latest.pt" \
    --preset trot-precision-sync --fast-distill --num-envs 1024 --steps 128 \
    --seed "${SEED:-31517}" --teacher-iteration 24361 --early-warning "${opts[@]}"
)
```

这条命令对应 1024 环境的六组 K。若原始种子或网格目录不同，设置 `SEED`、`MESH` 为原值。布局种子会随训练轮次改变。需要沿用启动时的种子。保留存档中的教师、优化器、轮次、随机域与总预算。恢复时只允许显式新增本版预警目标。写入新存档后，后续 resume 自动继承。保留原存档的备份可用于回退。

## 新开六卡

已有任务选择上面的续训命令。下面的命令创建全新学生，GPU 顺序对应 Full、Lite、Memory、Space、Lead、Lead-Space。先运行 CPU 预检，确认任务对应关系后执行带 `--run` 的命令。可同步缩短两个列表仅开部分卡。

```bash
: "${TEACHER:?请设置冻结教师 24361 的完整路径}"
opts=(--teacher "$TEACHER" --teacher-iteration 24361 --seed 31517
      --out "runs/k-warning-$(date +%Y%m%d-%H%M%S)" --until 50000
      --gpus 1,3,4,5,6,7 --variants full,lite,memory,space,lead,lead-space --early-warning)
if [[ -n "${MESH:-}" ]]; then opts+=(--robot-mesh-dir "$MESH"); fi
python tools/mix_k_six.py "${opts[@]}"
python tools/mix_k_six.py "${opts[@]}" --run
```

新开与续训都沿用原保存节奏，没有额外的评估停顿。日志应出现 `early_warning=first_hard_80_120_200_v1` 和 `lead80_weight=0.01`。仅拉取代码不会改变在跑的进程。原版存档不带开关恢复时仍使用原目标，并能记录新的对照指标。

## 判断收益

优先从同一个未升级的 K-Lead 保存点做对照。分开复制完整存档与冻结教师到两个新目录，使用相同的种子、随机域、更新次数和评估布局。一组使用预警开关，另一组省略该开关。已升级的存档不能充当原版对照。训练日志用来诊断，固定布局的确定性学生评估用来比较效果。

```bash
opts=()
if [[ -n "${MESH:-}" ]]; then opts+=(--robot-mesh-dir "$MESH"); fi
CUDA_VISIBLE_DEVICES="$GPU" bash distill.sh eval "$TRAIN/student.pt" \
  --eval-full-dr --eval-mix-i-dr --num-envs 128 --layouts 5 --seed 890001 \
  --toys 24 --out "$TRAIN/check-24-$(date +%s)" "${opts[@]}"
```

1. 先看 `future_hard_bss`。它比较 120 ms 重碰预测与同批恒定发生率基准，正值表示均方误差有所下降。该训练指标包含自主探索。
2. 再看确定性学生的 `lead80_recall`、`lead80_precision`、`lead80_fpr`、`lead80_ap` 和 `lead80_bss`。保留四腿明细。AP 为 256 个分箱近似值。没有分母的指标留空。评估 JSON 在每个布局的 `lead80` 下记录。
3. 复核轻碰达标率、后腿重碰率、峰力、到达率、跌倒和出界。预警分数上升只证明预测有进步。先比较 24 玩具，再按相同样本量检查 48 和 80 玩具。
