> 当前训练请看[按落足质量交接的蒸馏机制](STUDENT_ADAPTIVE.md)。下文保留旧版对照说明。双卡 pair 新任务采用新版训练。

# Mix D · 学生记住 ToF 看过的落脚位置

**要验证的问题**　前置相机看到一处平地后，机器人继续前进，落脚区逐渐移出视野。等后轮经过时，先前看到的位置还能否帮助学生减少踩玩具和重碰？

D 在 [C 的全程自主蒸馏](STUDENT_C.md) 上增加一份稀疏空间记忆。FMN 的时序记忆、控制频率、原动作头、冻结教师、混合难度和随机域保持一致。学生用自己的 ToF、IMU、关节反馈、历史命令、内部相位和 UWB 航点。教师高程、仿真位置、碰撞真值均不进入学生记忆。仿真位移只监督独立的里程计。

## 从深度到动作

1. **辨认支撑区域**　10 Hz 的 V25 光轴深度经现有预处理，从 288×190 变为 72×42。只在新帧到达时，按标称镜头参数反投影下方中央区域，结合曝光时的重力方向拟合地面，再剔除凸起重拟合。候选周围须有连续有效回波，残差小于 12 mm。超过 12 mm 且邻域有佐证的凸起记作风险点。空洞、稀疏回波或拟合失败均不新增支撑证据。
2. **保存和对齐**　每次有效观测最多 12 个支撑点及 4 个风险点。每点存前向米数、左向米数、带符号置信度、距曝光秒数。正数代表支撑，负数代表风险，零代表未知。24 组共 384 个槽位。IMU 历史和 FMN 里程计补偿曝光延迟，50 Hz 每步用估计平移、偏航将历史点变换至当前机身航向系。新凸起会移除周围 55 mm 内的支撑点。无有效观测时旧点继续移动与老化，2.4 秒过期。回合结束逐环境清空，换图全部清空。
3. **读出和控制**　前后左右共 4×4 个区域，各自取一个支撑点和一个风险点。优先保留置信度高、年龄小的点，前方远点降低优先级。保留选中点的连续坐标，最多 32 点共 128 个数。本体和航点控制特征门，学习一个 12 关节残差。末层零初始化，每关节修正幅度最多 0.08 rad，空记忆严格零修正。该修正作用于关节指令，航点保持原样。
4. **蒸馏和回放**　从第 1 轮由学生实控，冻结教师只标注同状态动作。用有效步等权关节 MSE 学习 FMN 和读出层。坐标变换、候选筛选和里程计增量在此路径上停止梯度。按采样时刻保存 128 维读出供批量反传，避免保存每一步的完整点库。2048 环境 × 128 步时这份 FP32 读出张量约 128 MiB，堆叠时仍有临时开销。

## 启动与断点续训

进入本分支根目录，准备私有 assets/t1.xml 和已装好 Isaac Lab 3.1 的环境。用同一份冻结的第 22408 轮、80 玩具 Trot Precision 教师。选择一张空卡。若基线另有机器人遮挡网格，训练、续训、回放和评估均带相同 --robot-mesh-dir。以下先跑 26 轮跨过首次换图，去掉 --stop-after 26 可直接长训。显存紧张时两组统一改为 1024 环境。

```bash
export PY="${PY:?请指定 Lab 环境的 Python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?请选择一张空卡}"
OUT="runs/mix-d-$(date +%Y%m%d-%H%M%S)"
bash distill.sh legacy --variant D --teacher "${TEACHER:?请指定冻结教师}" \
  --teacher-iteration 22408 --teacher-toys 80 --num-envs 2048 --steps 128 \
  --batch-envs 64 --seed 31517 --until 10000 --out "$OUT" --stop-after 26
```

检查日志中 mixed_variant 为 D、teacher_fraction 为零、同一 PID 的 physics_ticks 持续增加。随后从同一目录续训，优化器和混合计划会恢复。新回合从空记忆开始。

```bash
bash distill.sh resume --resume "$OUT/latest.pt" --preset trot-precision-sync \
  --fast-distill --num-envs 2048 --steps 128 --batch-envs 64 --seed 31517 --until 10000
```

## 查看学生记住了什么

```bash
bash distill.sh play --checkpoint "$OUT/student.pt" --camera top --toys 80
bash distill.sh play --checkpoint "$OUT/student.pt" --headless --toys 80 --dump-tof "$OUT/foot.npz"
```

- 青色为最近一次有效写入，金色为更早的记录，红心为凸起。M 切换全部、最近、历史、隐藏，X 切换风险标记，T 切换深度画面。显示使用仿真位姿将点投影到场景，投影结果不回传。NPZ 按控制时间保存 foot_bank[T,384,4] 和实际用于动作的 foot_read[T,32,4]。
- 日志 foot_read_support_cells 和 foot_read_veto_cells 是每个有效控制步读出的支撑和风险格数均值。foot_support_share 是读到支撑的步占比。foot_history_share 统计读到超过 150 ms 的支撑证据的步占比，含相机丢帧时保留的最近帧。foot_rear_history_share 进一步要求点在机身后方。foot_correction_abs_rad 记录修正绝对值均值。覆盖率只能说明信息可用。
- 该几何筛选针对平地玩具场。标称相机外参、传感器延迟、低矮或密集玩具、里程计漂移都可能造成误判。22 mm 的局部支撑检查按前足设计，无法保证后轮的完整扫掠空间安全。实机使用前仍需相机标定、时间对齐和受控验证。

## 验证历史记忆的收益

对同一份固定存档，使用相同留出种子、全强度物理和视觉扰动。all 读取完整记忆，latest 只读最近一组有效观测，off 关闭空间修正。三者均保留原 FMN。另跑独立 C 对照，按累计环境步匹配。不要在多次评估之间覆盖待测存档。

```bash
EVAL="$OUT/paired-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$EVAL"
cp "$OUT/student.pt" "$EVAL/fixed.pt"
for mode in all latest off; do
  bash distill.sh resume --eval-student "$EVAL/fixed.pt" --foot-read "$mode" --eval-full-dr \
    --toys 80 --layouts 10 --num-envs 128 --seed 890001 --out "$EVAL/$mode" || break
done
```

比较每个布局的无碰撞到达、轻碰达标、事件数和峰力，同时看总到达率、跌倒和出界。另在 4、16、64 玩具重复。只有 all 相对 latest 在相同条件下持续改善，才支持更早的观测有帮助。关闭显示图层不会关闭策略的记忆读取。
