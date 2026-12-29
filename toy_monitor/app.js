;(() => {
  'use strict'
  const $ = (id) => document.getElementById(id),
    esc = (v) =>
      String(v ?? '—').replace(
        /[<>&"']/g,
        (c) => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;', '"': '&quot;', "'": '&#39;' })[c],
      )
  const num = Number.isFinite,
    fmt = (v, k = 0) => (num(v) ? v.toLocaleString('zh-CN', { maximumFractionDigits: k }) : '—')
  const pct = (v) => (num(v) ? fmt(v * 100, 1) + '%' : '—'),
    unit = (v, u, k = 1) => (num(v) ? fmt(v, k) + u : '—')
  const labels = {
    live: '近期更新',
    waiting: '待数据',
    stale: '滞后',
    error: '异常',
    offline: '离线',
    finished: '完成',
  }
  const joint = (x) => x.student_phase === 'joint'
  const adaptiveV2 = (x) => !joint(x) && (x.adaptive_distill === 'adaptive_v2' || num(x.mix_v2_global_stage))
  const adaptive = (x) => adaptiveV2(x) || x.adaptive_distill === 'adaptive_v1' || num(x.mix_g_stage)
  const toyCounts = [4, 8, 12, 16, 24, 32, 48, 64, 80]
  const startModes = { mixed: '混合起步', standard: '标准起步', approach: '预留接近段' }
  const v2Labels = {
    mix_g_stage: '本档阶段',
    mix_g_next_stage: '结算后本档阶段',
    mix_g_streak: '结算后同档连续达标布局',
    mix_g_assist: '本档额外接管',
    landing_observed_count: '本轮自主承重触地样本',
    landing_observed_error_cm: '本轮自主承重触地对计划 XY 偏差 / cm',
  }
  const v2Flags = {
    mix_v2_full_exam: '满 DR 考核',
    mix_v2_dr_verified: '满 DR 采样强度已核验',
    mix_v2_landing_pass: '训练中复核 · 本图触地项通过',
    mix_v2_demoted: '本档回退',
    mix_v2_ppo_ready: '已满足 PPO 条件',
  }
  const studentMetrics = {
    mix_g_stage: '自适应阶段',
    mix_g_next_stage: '下一轮阶段',
    mix_g_streak: '结算后连续达标窗',
    mix_g_base_beta: '基础接管概率',
    mix_g_assist: '困难档额外接管',
    mix_g_extra_demo_episodes: '失败后额外示范回合',
    mix_v2_global_stage: '九档最低阶段',
    mix_v2_graduated: '全自主档数',
    mix_v2_verified: '自主满 DR 复核通过档数',
    mix_v2_landing_count: '本图累计自主承重触地次数',
    mix_v2_landing_error_cm: '本图按次加权触地误差 / cm',
    mix_v2_failures: '本档连续未达标次数',
    mix_v2_dr_stage: '常规随机域阶段',
    mix_v2_next_dr_stage: '结算后常规随机域阶段',
    mix_v2_reference_gentle_gap: '轻碰差（教师基准−学生）',
    mix_v2_reference_event_ratio: '相对教师基准事件比',
    mix_v2_reference_peak_gap_n: '峰力差（学生−教师基准）/ N',
    ...v2Flags,
    landing_observed_count: '接触记录样本（分版本）',
    landing_observed_error_cm: '接触记录对计划 XY 偏差（分版本）/ cm',
    landing_plan_loss: '落地计划损失',
    candidate_count: '落足候选有效样本',
    candidate_bce: '候选安全 BCE',
    candidate_rank_loss: '候选排序损失',
    candidate_plan_count: '候选计划样本',
    candidate_top1_safe_rate: '首选候选安全率',
    candidate_plan_error_cm: '候选计划误差 / cm',
    liftoff_count: '起摆计划样本',
    liftoff_plan_error_cm: '起摆计划误差 / cm',
    foot_query_coverage: '分足历史证据覆盖率',
    mix_g_student_episodes: '本布局学生回合',
    mix_g_teacher_episodes: '本布局教师回合',
    mix_g_goal_rate: '本布局学生到达率',
    mix_g_gentle_rate: '本布局学生轻碰达标率',
    mix_g_teacher_goal_rate: '本布局教师到达率',
    mix_g_teacher_gentle_rate: '本布局教师轻碰达标率',
    mix_g_gentle_gap: '轻碰差（教师−学生）',
    mix_g_event_ratio: '事件比（学生与教师各加 1 次）',
    mix_g_peak_gap_n: '峰力差（学生−教师）/ N',
    fk_swing_xyz_error_cm: '指令摆腿 XYZ 误差 / cm',
    fk_touchdown_count: '计划触地样本',
    fk_touchdown_xy_error_cm: '计划触地指令 XY 误差 / cm',
    fk_touchdown_vz_mae_mps: '计划触地垂速 MAE / m/s',
    fk_measured_count: '自主实测关节 FK 样本',
    fk_measured_xy_error_cm: '自主实测关节 FK 对教师指令 XY 误差 / cm',
    fk_touchdown_loss: '计划触地损失',
    fk_swing_loss: '摆腿轨迹损失',
    precontact_steps: '接触前步数',
    prehard_steps: '重碰前步数',
    precontact_joint_mae_rad: '接触前关节 MAE / rad',
    fk_pre_xy_error_cm: '接触前指令 XY 误差 / cm',
    support_weight: '落足支持权重',
    support_bce: '落足支持 BCE',
    learning_rate: '实际学习率',
    ppo_samples: 'PPO 自主样本',
    ppo_epochs: 'PPO 更新轮数',
    ppo_reward: 'PPO 奖励',
    ppo_weighted_reward: 'PPO 加权奖励',
    ppo_value_total_loss: '合计回报价值损失',
    ppo_exact_kl_before: '更新前精确 KL',
    ppo_exact_kl_after: '更新后精确 KL',
    ppo_guard_kl_after: '验收 KL',
    ppo_kl_proposed: '提议 KL',
    ppo_backtracks: '回退次数',
    ppo_step_scale: '策略更新比例',
    risk_lr_effective: '风险学习率',
    actor_lr_effective: 'Actor 学习率',
    risk_head_grad_norm: '风险头梯度范数',
    action_risk_samples: '动作风险拟合样本',
    action_risk_guided_samples: '动作风险直接引导样本',
    action_risk_brier: '动作条件风险 Brier',
    action_risk_pred: '动作条件预测风险',
    action_risk_rate: '动作条件实测率',
    action_risk_base_gain: '相对零偏移的 Brier 改善',
    action_risk_mirror_gain: '相对镜像的 Brier 改善',
    multi_base_gain: '多步零偏移 Brier 改善',
    multi_mirror_gain: '多步镜像 Brier 改善',
    sole_field_brier: '实落足底 Brier',
    sole_field_pred: '足底碰玩具预测率',
    sole_field_actual: '足底碰玩具实测率',
    fork_sole_concordance: '分叉足底排序一致率',
    fork_leg_concordance: '分叉整腿排序一致率',
    global_steps_per_second: '全局吞吐 / 步每秒',
    max_sync_fraction: '最大同步占比',
    ppo_value_navigation_loss: '导航价值损失',
    ppo_value_fall_loss: '跌倒价值损失',
    ppo_value_toy_loss: '玩具价值损失',
    ppo_approx_kl: 'PPO 近似 KL',
    ppo_clip_fraction: 'PPO 裁剪比例',
    ppo_policy_loss: 'PPO 策略损失',
    ppo_value_loss: 'PPO 价值损失',
    mix_i_ppo_fraction: '探索实控占比',
    mix_i_ppo_goal_rate: '探索到达率',
    mix_i_ppo_gentle_goal_rate: '探索轻碰达标率',
    mix_i_point_draws: '起摆采样数',
    dr_tof_age_ms_mean: '平均帧龄 / ms',
    dr_tof_stress_share: 'ToF 额外扰动占比',
    teacher_probability: '教师接管概率',
    teacher_fraction: '教师实控占比',
    demo_fraction: '固定示范比例',
    teacher_demo_lanes: '固定示范环境数',
    joint_mae_rad: '关节角 MAE / rad',
    joint_rmse_rad: '关节角 RMSE / rad',
    swing_mae_rad: '摆动 MAE / rad',
    stance_mae_rad: '支撑 MAE / rad',
    copy_mae_rad: '复制上帧 MAE / rad',
    student_mae_rad: '学生控制 MAE / rad',
    teacher_mae_rad: '教师控制 MAE / rad',
    student_forward_mps: '学生实控 X 前速 / m/s',
    teacher_forward_mps: '教师实控 X 前速 / m/s',
    delta_mae_rad: '动作增量 MAE / rad',
    delta_loss: '动作增量损失',
    delta_weight: '动作增量权重',
    foothold_plan_error_cm: '摆腿计划偏移误差 / cm',
    foothold_labels: '摆腿计划标签数',
    foothold_loss: '摆腿计划损失',
    foothold_weight: '摆腿计划权重',
    plan_residual_abs_rad: '摆腿平均绝对修正 / rad',
    plan_joint_mae_gain_rad: '修正后关节 MAE 改善 / rad',
    plan_locked_error_cm: '锁定计划误差 / cm',
    plan_locked_labels: '锁定计划标签数',
    foot_read_support_cells: '每步可落足格',
    foot_read_veto_cells: '每步禁落格',
    foot_support_share: '有可落点占比',
    foot_history_share: '历史可落点占比（>150 ms）',
    foot_rear_history_share: '后方历史可落点占比',
    foot_correction_abs_rad: '落足记忆修正 / rad',
    future_contact_rate: '120 ms 接触实测率',
    future_contact_pred: '120 ms 接触预测率',
    future_contact_brier: '120 ms 接触 Brier',
    risk_field_loss: 'Risk Field 损失',
    risk_field_brier: 'Risk Field Brier',
    wide_risk_loss: '多时域 Risk 损失',
    future_hard_rate: '120 ms 重碰实测率',
    future_hard_pred: '120 ms 重碰预测率',
    future_hard_brier: '120 ms 重碰 Brier',
    future_hard_bss: '120 ms 重碰 BSS',
    lead80_loss: '分窗重碰训练损失',
    future_risk_samples: '120 ms 有效腿时刻',
    future_risk_loss: '120 ms 风险损失',
    future_risk_weight: '前瞻风险权重',
    lead80_weight: '分窗重碰预警权重',
    future_risk_steps: '风险预测步数',
    risk_correction_abs_rad: '风险修正 / rad',
    joint_loss: '关节模仿损失',
    odometer_loss: '里程计损失',
    terrain_mae_cm: '地形预测 MAE / cm',
    terrain_raised_mae_cm: '凸起区域 MAE / cm',
    terrain_loss: '地形辅助损失',
    risk_bce: '风险交叉熵',
    risk_brier: '风险 Brier 分数',
    risk_predicted_rate: '学生接触预测率',
    risk_contact_rate: '接触实测率',
    risk_teacher_fraction: '风险软标签权重',
    loss: '总损失',
    grad_norm: '梯度范数',
    valid_samples: '有效样本数',
    student_updates: '学生更新次数',
    physics_replays_this_iter: '本轮物理图回放',
    sample_s: '采样耗时 / s',
    update_s: '更新耗时 / s',
  }
  const leadRates = ['lead80_recall', 'lead80_precision', 'lead80_fpr', 'lead80_ap']
  for (const [key, label] of Object.entries({
    threshold: '阈值', samples: '有效腿窗', positives: '正例', tp: '命中', fp: '误报',
    recall: '召回率', precision: '精确率', fpr: '误报率', ap: '分箱近似 AP',
    brier: 'Brier', bss: 'BSS',
  })) studentMetrics['lead80_' + key] = '[80,120) ms 首次重碰 · ' + label
  const warningRates = []
  for (const ms of [120, 200]) {
    const stem = 'warn80_' + ms + '_'
    warningRates.push(stem + 'recall', stem + 'fpr')
    for (const [key, name] of Object.entries({
      recall: '召回率', fpr: '误报率', onsets: '突发重碰', detected: '命中',
      quiet: '无重碰腿窗', false: '误报',
    })) studentMetrics[stem + key] = '+80 ms 单点 · ' + ms + ' ms 窗 ≥10% · ' + name
  }
  for (const ms of [40, 80, 200]) {
    for (const [key, label] of Object.entries({ rate: '实测率', pred: '预测率', brier: 'Brier' }))
      studentMetrics['future_' + ms + 'ms_hard_' + key] = ms + ' ms 重碰' + label
  }
  for (const [k, name] of Object.entries({
    time: '时间风险', hard: '时间重碰', field: '风险场', history: '逐腿记忆', history_hard: '记忆重碰',
    map: '风险图', map_history: '旧图', map_sole: '足底图', map_limb: '整腿图', map_shuffle: '地图乱序',
    wheel: '后轮总成', writes: '本段风险写入',
  })) studentMetrics['action_' + k + '_mae_rad'] = '屏蔽' + name + ' · 动作 MAE / rad'
  for (const n of toyCounts) studentMetrics['mix_v2_stage_' + n] = n + ' 玩具档阶段'
  for (const leg of ['FL', 'FR', 'RL', 'RR']) {
    for (const [key, label] of Object.entries({ recall: '召回率', precision: '精确率', fpr: '误报率' }))
      studentMetrics['lead80_' + leg.toLowerCase() + '_' + key] = leg + ' · [80,120) ms 重碰' + label
    studentMetrics['future_contact_rate_' + leg] = leg + ' · 120 ms 接触实测率'
    studentMetrics['future_contact_pred_' + leg] = leg + ' · 120 ms 接触概率'
    studentMetrics['future_hard_rate_' + leg] = leg + ' · 120 ms 重碰实测率'
    studentMetrics['future_hard_pred_' + leg] = leg + ' · 120 ms 重碰概率'
  }
  const domainSnapshot = {
    dr_physics_full_share: '物理全强度占比',
    dr_floor_mu_min: '地面摩擦系数最小值',
    dr_floor_mu_max: '地面摩擦系数最大值',
    dr_command_ms_mean: '平均指令延迟 / ms',
    dr_feedback_ms_mean: '平均反馈延迟 / ms',
    dr_vision_heavy_share: '视觉强档占比',
    dr_vision_strength_mean: '视觉平均强度',
    dr_vision_delay_ms_mean: '相机平均基础延迟 / ms',
    dr_vision_ramp: '新重置回合视觉强度上限',
  }
  const metrics = {
    reach_rate: '到达率',
    reward: '仿真奖励',
    success_rate: '成功率',
    mean_episode_length: '平均回合长度',
    entropy: '策略熵',
    steps_per_s: '仿真步 / 秒',
    elapsed_s: '秒 / 轮',
    toys: '玩具数',
    strict_success_rate: '严格到达率',
    block_goal_rate: '到达率',
    block_clean_goal_rate: '无碰到达率',
    block_gentle_goal_rate: '轻碰达标率',
    block_mean_peak_force_n: '平均峰值力 / N',
    block_mean_toy_events: '平均碰撞事件',
    block_events_per_net_m: '每米碰撞事件',
    window_goal_rate: '学生本窗到达率',
    window_gentle_rate: '学生本窗轻碰达标率',
    window_episodes: '学生本窗回合数',
    window_faults: '学生本窗故障数',
    rolling_goal_rate: '学生同档滚动到达率',
    rolling_gentle_goal_rate: '学生同档滚动轻碰达标率',
    rolling_clean_goal_rate: '学生同档滚动无碰到达率',
    rolling_timeout_rate: '学生同档滚动超时率',
    rolling_episodes: '学生同档滚动回合数',
    student_goal_rate: '学生本轮到达率',
    student_gentle_goal_rate: '学生本轮轻碰达标率',
    student_clean_goal_rate: '学生本轮无碰到达率',
    student_episodes: '学生本轮回合数',
    teacher_iteration: '教师权重轮次',
    teacher_toys: '教师存档玩具数',
    course_max_toys: '学生课程上限',
    swing_weight: '摆动权重',
    terrain_weight: '地形监督权重',
    risk_weight: '单步风险监督权重',
    ...studentMetrics,
    ...domainSnapshot,
    dr_full_episodes: '物理全强度 · 学生回合数',
    dr_full_goals: '物理全强度 · 学生到达数',
    dr_full_gentle_goals: '物理全强度 · 学生轻碰达标数',
    dr_weak_episodes: '物理弱随机 · 学生回合数',
    dr_weak_goals: '物理弱随机 · 学生到达数',
    dr_weak_gentle_goals: '物理弱随机 · 学生轻碰达标数',
    field_target_error_cm: '落点误差 / cm',
    field_precise_rate: '精准落足率',
    net_forward_mps: '净前进速度 / m/s',
    teacher_speed: '速度课程 · 当前档 / m/s',
    teacher_speed_cap: '速度课程 · 上限 / m/s',
    next_teacher_speed: '下窗切换速度 / m/s',
    pace_mps: '平均速度指令 / m/s',
    pace_cruise_share: '巡航指令占比',
    forward_mps: '实测 X 前速 / m/s',
    route_along_mps: '沿航向实速 / m/s',
    route_progress_mps: '航点接近速度 / m/s',
    gait_hz: '步频 / Hz',
    stance_duty: '支撑相占比',
    precision_reward: '精准落足奖励',
    imagined_precision_reward: '想象精准落足奖励',
    route_deadline_lag_m: '落后距离 / m',
    route_deadline_late_share: '进度落后比例',
    route_deadline_reward: '时限奖励',
    imagined_deadline_reward: '想象时限奖励',
    hard_hit_rate: '重碰步占比',
    predicted_hard_hit_rate: '预测重碰率',
    hard_hit_cost: '重碰代价',
    imagined_hard_hit_cost: '想象重碰代价',
    stance_slip_mps: '支撑滑移 / m/s',
    front_width_p95_cm: '前肢宽度 P95 / cm',
    rear_width_p95_cm: '后肢宽度 P95 / cm',
    wm_loss: '世界模型损失',
    wm_dyn: 'WM 动力学损失',
    fpm_xy_error_m: '落脚预测误差 / m',
    wheel_force_error_n: '轮端力误差 / N',
    wheel_speed_mae_rad_s: '轮速误差 / rad·s⁻¹',
    actor_ms: 'Actor 耗时 / ms',
    collect_ms: '采样耗时 / ms',
    wm_ms: 'WM 耗时 / ms',
    policy_loss: '策略损失',
    critic_loss: '价值损失',
    policy_grad: '策略梯度范数',
    graph_replays: 'CUDA 图回放次数',
    torch_peak_allocated_mib: '峰值分配 / MiB',
  }
  const colors = ['#295ae1', '#009881', '#da6b1c', '#8252cb', '#c24076', '#457987', '#607500', '#766657']
  const demoData = window.toyPreview
  const colorMap = new Map()
  let data,
    visible = [],
    selected = [],
    chosen = '',
    scope = 'active',
    timer,
    serial = 0,
    paused = false,
    layout = 'split',
    expanded = '',
    custom = ''
  // Keep an explicit inclusion list so new runs never join an ongoing comparison.
  let pinned = new Set()
  const prefs = { active: null, student: null, history: null }
  const prefKey = (s) => 'toy-monitor.v3.' + (demoData ? 'preview.' : data?.demo ? 'demo.' : 'real.') + s
  function restore() {
    try {
      const ids = JSON.parse(localStorage.getItem(prefKey(scope)))
      if (Array.isArray(ids) && ids.every((id) => typeof id === 'string')) return new Set(ids)
    } catch {}
    return null
  }
  function pick(ids) {
    onlyPicks = true
    prefs[scope] = new Set(ids)
    if (scope === 'active') for (const id of pinned) if (!prefs.active.has(id)) pinned.delete(id)
    try {
      localStorage.setItem(
        prefKey(scope),
        JSON.stringify([...prefs[scope]].filter((id) => scope !== 'active' || !pinned.has(id))),
      )
    } catch {}
    render()
  }
  function solo(id) {
    chosen = id
    layout = 'split'
    pick([id])
    if (matchMedia('(max-width: 760px)').matches) $('focus').scrollIntoView({ block: 'start' })
  }
  function toggle(id, on) {
    const ids = new Set(selected.map((r) => r.id))
    if (on) ids.add(id)
    else ids.delete(id)
    pick(ids)
  }
  function hasProcess(r) {
    return Boolean(r.pids.length && r.allocation.observed.length)
  }
  const metricTitle = (m) => (Object.hasOwn(metrics, m) ? metrics[m] : m)
  const curve = (r, k) => (Object.hasOwn(r.curves, k) ? r.curves[k] : [])
  const futureRate = (k) => warningRates.includes(k) || leadRates.includes(k) || k === 'lead80_threshold' ||
    /^lead80_(fl|fr|rl|rr)_(recall|precision|fpr)$/.test(k) ||
    /^future_(?:(?:40|80|200)ms_)?(contact|hard)_(rate|pred)(_(FL|FR|RL|RR))?$/.test(k)
  const isRate = (k) =>
    futureRate(k) ||
    (k !== 'learning_rate' && /_rate$|_share$|gait_agreement$|teacher_probability$|(?:teacher|demo|mix_i_ppo)_fraction$/.test(k)) ||
    ['action_risk_pred', 'sole_field_pred', 'sole_field_actual', 'fork_sole_concordance', 'fork_leg_concordance', 'max_sync_fraction', 'mix_g_base_beta', 'mix_g_assist', 'ppo_clip_fraction', 'foot_query_coverage'].includes(k) ||
    k === 'stance_duty' ||
    k === 'dr_vision_ramp' ||
    k === 'dr_vision_strength_mean'
  function value(k, y) {
    if (!num(y)) return '—'
    if (
      futureRate(k) ||
      [
        'real_toy_rate',
        'predicted_toy_rate',
        'risk_predicted_rate',
        'risk_contact_rate',
        'hard_hit_rate',
        'predicted_hard_hit_rate',
      ].includes(k)
    )
      return fmt(y * 100, 3) + '%'
    if (k === 'mix_g_gentle_gap' || k === 'mix_v2_reference_gentle_gap') return unit(y * 100, ' 个百分点', 2)
    if (isRate(k)) return pct(y)
    if (Math.abs(y) < 0.001 && y !== 0) return y.toExponential(2)
    return fmt(y, k === 'steps_per_s' || k === 'toys' ? 0 : Math.abs(y) > 10 ? 2 : 3)
  }
  const liveLabel = (r) => (r.state === 'live' ? (hasProcess(r) ? '进程在线' : '日志更新') : labels[r.state])
  const updated = (r) => age(r.updated ? Math.max(0, data.now - r.updated) : null)
  function caution(r) {
    if (r.state !== 'live') return liveLabel(r)
    if (r.sharing.length) return '共卡'
    if (['mismatch', 'ambiguous'].includes(grade(r))) return statusNames[grade(r)]
    if (r.graph === '已回退') return '图回退'
    if (r.alerts.length) return '需关注'
    if (!hasProcess(r)) return '仅日志'
    return ''
  }
  // The card, comparison delta and inspector share one metric and denominator.
  function studentScore(x) {
    // Never substitute per-rollout outcomes for an empty student course window.
    const windowed = x.curriculum === 'progressive' || 'window_episodes' in x || 'course_goal_min' in x
    const k = windowed ? 'window_goal_rate' : 'student_goal_rate'
    const gentleKey = windowed ? 'window_gentle_rate' : 'student_gentle_goal_rate'
    const n = windowed ? x.window_episodes : x.student_episodes
    return {
      k,
      n,
      gentleKey,
      windowed,
      label: joint(x) ? '确定性学生到达率' : metricTitle(k),
      v: n > 0 ? x[k] : null,
      gentle: n > 0 ? x[gentleKey] : null,
    }
  }
  function score(r) {
    if (r.distill) {
      const current = studentScore(r.latest)
      const s = r.diagnosis.student
      if (!current.windowed && !(current.n > 0) && s?.episodes > 0)
        return {
          k: 'rolling_goal_rate',
          label: joint(r.latest) ? '同档确定性到达率' : '学生同档到达率',
          v: s.goal_rate,
          n: s.episodes,
          gentle: s.gentle_goal_rate,
          rolling: true,
        }
      return current
    }
    const x = r.latest,
      strict = r.course === '严格',
      contact = !strict && r.course !== '—'
    const n = strict ? x.strict_episodes : x.block_episodes
    const k = strict
      ? 'strict_success_rate'
      : contact
        ? 'block_gentle_goal_rate'
        : num(x.success_rate)
          ? 'success_rate'
          : 'reward'
    const v = n === 0 ? null : x[k]
    const prev = r.diagnosis.previous
    const delta = num(v) && num(prev) ? (v - prev) * 100 : null
    return { k, n, v, delta, label: strict ? '严格到达率' : contact ? '轻碰达标率' : metricTitle(k) }
  }
  function miniChart(r, k) {
    const a = curve(r, k).slice(-90)
    const v = a.filter((p) => num(p[1]))
    if (!v.length) return ''
    const min = Math.min(...v.map((p) => p[1])),
      max = Math.max(...v.map((p) => p[1]))
    const X = (x) => 2 + (106 * (x - a[0][0])) / (a.at(-1)[0] - a[0][0] || 1)
    const Y = (y) => (max === min ? 22 : 38 - (32 * (y - min)) / (max - min))
    const id = 'fog-' + r.id
    const last = v.at(-1)
    let d = '',
      area = '',
      first,
      prev
    for (const [x, y] of v) {
      const cx = X(x).toFixed(1),
        cy = Y(y).toFixed(1)
      if (prev == null || prev + 1 !== x) {
        if (prev != null) area += 'L' + X(prev) + ',47H' + first + 'Z'
        first = cx
      }
      const p = (prev != null && prev + 1 === x ? 'L' : 'M') + cx + ',' + cy
      area += p
      d += p
      prev = x
    }
    area += 'L' + X(prev) + ',47H' + first + 'Z'
    return `<svg viewBox="0 0 112 48" class="tiny" aria-hidden="true">
      <defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop stop-color="${col(r)}" stop-opacity=".24"/><stop offset="1" stop-color="${col(r)}" stop-opacity=".01"/></linearGradient></defs>
      <path fill="url(#${id})" d="${area}"/><path stroke="${col(r)}" fill="none" stroke-width="1.85" stroke-linejoin="round" d="${d}"/>
      <circle cx="${X(last[0])}" cy="${Y(last[1])}" fill="${col(r)}" stroke="white" stroke-width="1.6" r="3.2"/></svg>`
  }
  const progressBar = (p) =>
    `<span class="barTrack"><i style="width:${num(p) ? 100 * Math.min(1, Math.max(0, p)) : 0}%"></i></span>`
  const deviceIcon =
    '<svg viewBox="0 0 24 24"><rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 9h6v6H9zM8 2v3m4-3v3m4-3v3M8 19v3m4-3v3m4-3v3M2 8h3m-3 4h3m-3 4h3m14-8h3m-3 4h3m-3 4h3"/></svg>'
  const mps = (v) => (num(v) ? v.toFixed(2) : '—')
  const paceTitle = (p) => mps(p.current) + ' / ' + mps(p.cap) + ' m/s'
  function paceCard(r) {
    if (r.distill && num(r.latest.teacher_speed)) {
      const v = r.latest.student_forward_mps
      return '<span class="paceRow"><b>冻结教师档 ' + mps(r.latest.teacher_speed) + ' m/s</b>' +
        (num(v) ? '<span>学生 X ' + fmt(v, 3) + ' m/s</span>' : '') + '</span>'
    }
    if (!r.pace?.note || r.distill) return ''
    const p = r.pace, x = r.latest
    const measured = num(x.route_along_mps) ? '沿航 ' + fmt(x.route_along_mps, 3) :
      num(x.forward_mps) ? 'X 前速 ' + fmt(x.forward_mps, 3) : ''
    return '<span class="paceRow" title="' + esc([p.mode, p.note, '当前档 / 上限'].filter(Boolean).join(' · ')) +
      '"><b>速度 ' + paceTitle(p) + '</b><span>' + measured + '</span></span>'
  }
  function paceBox(r) {
    if (!r.pace?.note || r.distill) return ''
    const p = r.pace, x = r.latest
    const levels = p.stages.length > 1
      ? '<div class="paceLevels">' + p.stages.map((v) =>
        '<span class="' + (v === p.current ? 'now' : v < p.current ? 'passed' : '') + '">' +
        fmt(v, 2) + '</span>').join('') + '</div>' : ''
    const readings = [['平均指令', unit(x.pace_mps, ' m/s', 3)],
                      ['沿航向实速', unit(x.route_along_mps, ' m/s', 3)],
                      ['X 前速', unit(x.forward_mps, ' m/s', 3)]].filter(([,v]) => v !== '—')
    return '<div class="courseBox paceBox"><div class="bar"><b>速度课程 · ' + paceTitle(p) +
      '</b><small>' + esc(p.mode) + '</small></div>' + levels +
      '<small>当前档 / 上限 · ' + esc(p.note) + '</small>' +
      (readings.length ? stats(readings) : '') + '</div>'
  }
  function card(r) {
    const checked = selected.includes(r),
      x = r.latest,
      d = r.diagnosis
    const { k, v, n, label, delta, gentle } = score(r)
    const flag = caution(r)
    const change = r.distill
      ? n > 0
        ? '轻碰 ' + pct(gentle)
        : esc(r.phase)
      : num(delta)
        ? `<b class="${delta >= 0 ? 'good' : 'warn'}" title="较同档上次结算，百分点">${delta >= 0 ? '↑' : '↓'} ${fmt(Math.abs(delta), 2)} pp</b>`
        : ''
    return `<article class="job ${checked ? 'current' : ''} ${r.id === chosen ? 'focused' : ''}" style="--accent:${col(r)}" data-id="${r.id}">
      <button class="only" data-solo="${r.id}" title="只看 ${esc(title(r))} · ${esc(r.path)}" aria-label="只看 ${esc(title(r))}" aria-pressed="${checked && selected.length === 1}">
        <span class="gpurow"><b class="gpuTag">${deviceIcon}${gpu(r)}</b><span class="fresh"><i class="light ${r.state}"></i>${r.state === 'live' ? '有更新' : liveLabel(r)} <time>${updated(r)}</time></span></span>
        <span class="idrow"><strong>${esc(r.name)}</strong><small>${esc(r.host)}</small></span>
        <span class="score"><span><small>${!r.distill && isRate(k) ? '本窗' : ''}${label}</small>
          <b>${value(k, v)}</b><span class="deltarow">${change}<span>${num(n) ? fmt(n) + ' 回合' : r.distill ? '' : esc(r.phase)}</span></span></span>
          ${miniChart(r, k)}</span>
        ${x.rl_finetune ? `<span class="studentAction"><span>奖励 ${fmt(x.ppo_reward, 4)}</span><span>精确 KL ${fmt(x.ppo_exact_kl_after, 4)}</span></span>` : r.distill ? `<span class="studentAction"><span>教师实控 ${pct(x.teacher_fraction)}</span><span>关节 MAE ${unit(x.joint_mae_rad, ' rad', 3)}</span></span>` : ''}
        ${paceCard(r)}
        <span class="windowReadout"><span><b>${fmt(x.iteration)}</b> 轮</span><strong>${num(d.progress) ? '窗口 ' + pct(d.progress) : esc(r.phase)}</strong></span>
        ${r.distill && !num(d.progress) ? '' : progressBar(d.progress)}
        <span class="footrow"><b>${num(x.toys) ? fmt(x.toys) + ' 个玩具' : esc(r.input)}</b><span>${unit(r.sps, ' 步/s', 0)}</span><span class="${flag ? 'warn' : ''}">${esc(flag || d.remaining || r.graph)}</span></span>
      </button>
      <button class="oneReport" data-report="${r.id}" aria-label="导出 ${esc(title(r))}" title="查看进度与导出"><svg viewBox="0 0 24 24"><path d="M4 15v5h16v-5M12 3v12m-5-5 5 5 5-5"/></svg></button>
      <label class="compare" title="勾选曲线对比"><input type="checkbox" aria-label="对比 ${esc(title(r))}" ${checked ? 'checked' : ''}></label>
    </article>`
  }
  function hero() {
    if (selected.length === 1) {
      const r = selected[0]
      $('hero').innerHTML = key(r) + esc(title(r))
      return
    }
    $('hero').innerHTML = !selected.length
      ? '<small>请选择任务查看曲线。</small>'
      : '<div class="chips">' +
        selected
          .map(
            (r) =>
              `<span class="pick"><button data-solo="${r.id}">${key(r)}${r.active ? '' : '历史 · '}${esc(r.name)}<small>${esc(r.host)} / ${gpu(r)}</small></button><button data-drop="${r.id}" aria-label="移除 ${esc(title(r))}">×</button></span>`,
          )
          .join('') +
        '</div>'
  }
  let trendMetric = 'reach_rate',
    onlyPicks = false
  function trendKey(r, metric) {
    if (r.distill) {
      const { k, gentleKey } = studentScore(r.latest)
      const rolling = (key, fallback) => (curve(r, key).some(([, v]) => num(v)) ? key : fallback)
      if (metric === 'reach_rate') return rolling('rolling_goal_rate', k)
      if (metric === 'block_gentle_goal_rate') return rolling('rolling_gentle_goal_rate', gentleKey)
      if (metric === 'block_clean_goal_rate')
        return rolling('rolling_clean_goal_rate', 'student_clean_goal_rate')
      if (metric === 'reward') return null
    }
    if (metric !== 'reach_rate') return metric
    if (r.course === '严格') return 'strict_success_rate'
    return r.course === '—' ? 'success_rate' : 'block_goal_rate'
  }
  function trend() {
    const root = $('trend')
    const group = onlyPicks || scope === 'history' || visible.length > 6 ? selected : visible
    const list = []
    const hasStudents = group.some((r) => r.distill)
    const studentsOnly = hasStudents && group.every((r) => r.distill)
    for (const tab of $('trendTabs').children) {
      const key = tab.dataset.trend
      tab.hidden =
        ['ppo_reward', 'ppo_exact_kl_after', 'action_risk_brier'].includes(key)
          ? !group.some((r) => r.distill && curve(r, key).some(([, v]) => num(v)))
          : key === 'joint_mae_rad' || key === 'rolling_timeout_rate'
          ? !hasStudents
          : ['teacher_speed', 'pace_mps', 'route_along_mps'].includes(key)
            ? !group.some((r) => !r.distill && curve(r, key).some(([, v]) => num(v)))
            : studentsOnly && key === 'reward'
      if (tab.hidden && key === trendMetric) trendMetric = 'reach_rate'
    }
    for (const tab of $('trendTabs').children)
      tab.setAttribute('aria-pressed', String(tab.dataset.trend === trendMetric))
    const metric = trendMetric
    const relative = group.length > 1
    for (const r of group) {
      const k = trendKey(r, metric)
      if (!k) continue
      const last = r.latest.iteration
      if (!num(last)) continue
      const points = curve(r, k)
        .slice(-150)
        .filter(([s]) => s > last - 150)
        .map(([s, v]) => [relative ? s - last : s, v])
      if (points.some((p) => num(p[1]))) list.push({ r, points, last, relative, k })
    }
    let caption = ''
    if (['teacher_speed', 'pace_mps', 'route_along_mps'].includes(metric)) caption += ' · ' + metricTitle(metric)
    if (list.some((s) => s.k === 'strict_success_rate')) caption += ' · 虚线为严格到达'
    if (isRate(metric) && hasStudents)
      caption += list.some((s) => s.k.startsWith('rolling_'))
        ? ' · 学生仅计自主回合，同档近 100 轮按回合汇总'
        : ' · 只计学生自主回合'
    else if (metric.startsWith('block_')) caption += ' · 仅碰后继续'
    $('trendNote').textContent =
      (relative ? '末轮对齐' : '实际轮次') + ' · 近 150 轮' + caption + ' · 点曲线看该轮'
    $('trendScope').hidden = scope === 'history' || visible.length > 6
    $('trendScope').textContent = onlyPicks ? '查看全部' : '只看勾选'
    $('trendLegend').innerHTML = list
      .map(
        ({ r, k }) =>
          `<button data-solo="${r.id}" title="${esc(title(r))} · ${esc(metricTitle(k))}">${key(r)}${esc(r.name)}${r.distill && isRate(k) ? (k.startsWith('window_') ? ' · 学生窗' : k.startsWith('rolling_') ? ' · 学生滚动' : ' · 学生单轮') : ''}</button>`,
      )
      .join('')
    root.replaceChildren()
    root.onpointermove = root.onpointerleave = root.onclick = null
    if (!list.length) {
      const note =
        studentsOnly && isRate(metric)
          ? '等待学生自主完成回合，可先查看关节误差'
          : '当前任务没有此指标的有效样本'
      root.innerHTML = `<div class="empty">${note}</div>`
      return
    }
    const scale = limits(list, metric)
    if (isRate(metric)) Object.assign(scale, { ymin: 0, ymax: 1 })
    figure(root, list, scale, metric, false, false)
  }

  function results(r) {
    const { n, v, gentle, windowed, rolling } = score(r),
      x = r.latest,
      strict = r.course === '严格'
    const goal = r.distill ? v : strict ? x.strict_success_rate : x.block_goal_rate
    const clean = x.block_clean_goal_rate
    const period = r.distill ? (windowed ? '学生本窗' : rolling ? '学生同档' : '学生本轮') : '本窗'
    if (!num(n) || n <= 0 || !num(goal) || goal < 0 || goal > 1)
      return r.distill ? '<small>等待学生自主回合统计</small>' : '<small>等待有效回合统计</small>'
    const slices = []
    if (r.distill && num(gentle) && gentle >= 0 && gentle <= goal)
      slices.push(['轻碰达标', gentle, '#06a286'], ['到达未达标', goal - gentle, '#e2ac41'])
    else if (!strict && num(clean) && clean >= 0 && clean <= goal)
      slices.push(['无碰到达', clean, '#06a286'], ['碰后到达', goal - clean, '#e2ac41'])
    else slices.push([strict ? '严格到达' : '到达', goal, '#06a286'])
    slices.push(['未到达', 1 - goal, '#db6977'])
    return `<div class="bar"><b>回合结果</b><small>${period} · ${fmt(n)} 回合</small></div>
      <div class="stack">${slices.map(([, v, c]) => `<i style="background:${c};width:${v * 100}%"></i>`).join('')}</div>
      <div class="breakdown">${slices.map(([l, v, c]) => `<span><i style="background:${c}"></i>${l} <b>${pct(v)}</b></span>`).join('')}</div>`
  }
  const recordLabel = (x, k) => {
    if (adaptiveV2(x) && Object.hasOwn(v2Labels, k)) return v2Labels[k]
    if (k === 'landing_observed_count') return '旧版接触记录样本'
    if (k === 'landing_observed_error_cm') return '旧版接触记录对计划 XY 偏差 / cm'
    return metricTitle(k)
  }
  const readings = (x, keys) => keys.flatMap((k) => {
    if (Object.hasOwn(v2Flags, k)) {
      if (k === 'mix_v2_dr_verified' && !x.mix_v2_full_exam) return []
      if (k === 'mix_v2_ppo_ready' && x.student_phase === 'ppo') return []
      return [0, 1, false, true].includes(x[k]) ? [[v2Flags[k], x[k] ? '是' : '否']] : []
    }
    return num(x[k]) ? [[recordLabel(x, k), value(k, x[k])]] : []
  })
  function courseReadings(r) {
    const x = r.latest,
      d = r.diagnosis
    const { v, k, gentle, windowed, rolling } = score(r)
    if (r.distill)
      return windowed
        ? [
            ['到达 / 门槛', pct(v) + ' / ' + pct(x.course_goal_min)],
            ['轻碰 / 门槛', pct(gentle) + ' / ' + pct(x.course_gentle_min)],
            ['连续达标', fmt(x.course_streak) + ' / ' + fmt(x.course_required_streak)],
          ]
        : [
            [rolling ? '同档到达' : '本轮到达', pct(v)],
            ['轻碰达标', pct(gentle)],
            x.rl_finetune ? ['精确 KL', fmt(x.ppo_exact_kl_after, 4)] : ['教师实控', pct(x.teacher_fraction)],
          ]
    return r.course === '—'
      ? [
          ['当前轮次', fmt(x.iteration)],
          ['保存轮次', fmt(r.saved)],
          ['策略轮次', fmt(x.policy_iteration)],
        ]
      : [
          ['同档上次结算', pct(d.previous)],
          ['本窗口', value(k, v)],
          ['单项门槛', pct(d.threshold)],
        ]
  }
  function studentFocus(r) {
    const panel = $('studentFocus')
    panel.hidden = !r?.distill
    if (panel.hidden) return
    const x = r.latest,
      s = r.diagnosis.student || {},
      n = s.episodes
    const counts = [
      [joint(x) ? '确定性到达' : '自主到达', s.goal_rate, s.goals],
      ['轻碰达标', s.gentle_goal_rate, s.gentle_goals],
      ['无碰到达', s.clean_goal_rate, s.clean_goals],
      ['超时', num(s.timeouts) && n > 0 ? s.timeouts / n : null, s.timeouts],
    ]
    const improvement =
      num(x.joint_mae_rad) && x.copy_mae_rad > 0 ? (x.copy_mae_rad - x.joint_mae_rad) / x.copy_mae_rad : null
    const levels = [
      x.curriculum === 'mixed' ? esc(r.course) : '',
      num(x.mix_g_stage) ? (adaptiveV2(x) ? '本档阶段 ' : '阶段 ') + fmt(x.mix_g_stage) + '/4' : '',
      Object.hasOwn(startModes, x.start_mode) ? startModes[x.start_mode] : '',
      x.mix_v2_full_exam ? '满 DR 考核' : '',
      num(x.toys)
        ? '学生 ' + fmt(x.toys) + (num(x.course_max_toys) ? ' / ' + fmt(x.course_max_toys) : '') + ' 玩具'
        : '',
      num(x.teacher_speed) ? '冻结教师档 ' + mps(x.teacher_speed) + ' m/s' : '',
      num(x.gait_hz) ? unit(x.gait_hz, ' Hz', 2) : '',
      !x.rl_finetune && num(x.teacher_toys) ? '教师存档 ' + fmt(x.teacher_toys) + ' 玩具' : '',
    ].filter(Boolean)
    const period =
      n > 0
        ? '同档近 ' + fmt(s.iterations) + ' 轮 · ' + fmt(n) + ' 个自主回合'
        : n === 0
          ? '同档暂未完成学生自主回合'
          : '日志缺少自主回合分项'
    const outcome = counts
      .map(
        ([label, rate, count]) =>
          `<div><dt>${label}</dt><dd>${n > 0 ? pct(rate) : '—'}${n > 0 && num(count) ? ` <small>${fmt(count)} 回合</small>` : ''}</dd></div>`,
      )
      .join('')
    const supervision = [
      ...(x.rl_finetune ? readings(x, ['ppo_reward', 'ppo_exact_kl_after', 'ppo_clip_fraction']) : [['教师实控', pct(x.teacher_fraction)]]),
      ...readings(x, ['learning_rate']),
      ...(joint(x) ? readings(x, ['mix_i_ppo_fraction', 'mix_i_ppo_goal_rate', 'mix_i_ppo_gentle_goal_rate',
        'mix_i_point_draws', 'candidate_top1_safe_rate', 'landing_observed_error_cm', 'dr_tof_stress_share',
        'dr_tof_age_ms_mean']) : []),
      ...(adaptiveV2(x) ? readings(x, ['mix_v2_global_stage', 'mix_v2_graduated', 'mix_v2_verified',
        'mix_v2_ppo_ready', 'mix_v2_dr_verified', 'mix_v2_landing_count', 'mix_v2_landing_error_cm',
        'mix_v2_landing_pass', 'foot_query_coverage', 'candidate_top1_safe_rate',
        'candidate_plan_error_cm', 'liftoff_plan_error_cm']) : []),
      ...(adaptiveV2(x) && x.mix_g_stage === 4 ? readings(x, ['mix_v2_reference_gentle_gap',
        'mix_v2_reference_event_ratio', 'mix_v2_reference_peak_gap_n']) : []),
      ...(adaptive(x) ? readings(x, ['teacher_probability', 'mix_g_assist', 'mix_g_gentle_gap',
        'mix_g_event_ratio', 'mix_g_peak_gap_n', 'mix_g_extra_demo_episodes',
        'landing_observed_error_cm', 'fk_touchdown_xy_error_cm', 'fk_measured_xy_error_cm']) : []),
      ...(x.rl_finetune ? [] : [
        ['关节 MAE', unit(x.joint_mae_rad, ' rad', 4)],
        ['复制上帧 MAE', unit(x.copy_mae_rad, ' rad', 4)],
        ['较复制误差降低', pct(improvement)],
      ]),
      ...readings(x, ['lead80_threshold', ...leadRates, 'lead80_bss']),
      ...readings(x, warningRates),
      ...readings(x, ['future_contact_rate', 'future_contact_pred', 'future_hard_rate', 'future_hard_pred',
        'future_hard_bss']),
    ]
    const dr = [
      num(x.dr_physics_full_share) ? '物理全强度 ' + pct(x.dr_physics_full_share) : '',
      num(x.dr_vision_strength_mean) ? '视觉平均强度 ' + pct(x.dr_vision_strength_mean) : '',
      num(x.dr_vision_delay_ms_mean) ? '相机基础延迟 ' + unit(x.dr_vision_delay_ms_mean, ' ms') : '',
    ].filter(Boolean)
    panel.style.setProperty('--accent', col(r))
    panel.innerHTML = `<div class="bar"><h2>学生自主表现 · ${esc(r.name)}</h2><b>${levels.join(' · ')}</b></div>
      <div class="studentStats">
        <div><small>${period}</small><dl>${outcome}</dl></div>
        <div><small>最新一轮 · ${esc(r.phase)}${dr.length ? ' · ' + dr.join(' · ') : ''}</small>${stats(supervision)}</div>
      </div>
      <div class="riskReview">${(r.diagnosis.review?.panels || []).map(({title, lines}) =>
        `<section><h3>${esc(title)}</h3>${lines.map(line => `<p>${esc(line)}</p>`).join('')}</section>`
      ).join('')}</div>`
  }
  function spotlight(r) {
    $('spot').style.setProperty('--accent', col(r))
    const d = r.diagnosis,
      x = r.latest,
      g = device(r)
    const { label, n } = score(r)
    const strict = r.course === '严格'
    const numerator = r.distill
      ? fmt(n) + ' / ' + fmt(x.course_window) + ' 学生回合'
      : strict
        ? fmt(n) + ' / ' + fmt(x.strict_window) + ' 回合'
        : fmt(x.block_elapsed_s) + ' / ' + fmt(x.block_min_seconds) + ' 秒'
    const titleText = r.distill
      ? (x.rl_finetune ? '学生强化学习 · ' : '学生蒸馏 · ') + esc(r.phase)
      : r.course === '—'
        ? '训练进度'
        : '课程窗口 · ' + label
    $('spot').innerHTML =
      `<div class="bar"><h2><span>${gpu(r)}</span> · ${esc(r.name)}</h2><small>${esc(r.input)}</small></div>
      <p class="verdict">${esc(d.gate || r.summary)}</p>
      ${results(r)}
      ${paceBox(r)}
      <div class="courseBox"><div class="bar"><b>${titleText}</b>
      <small>${esc(r.course)} · ${num(x.toys) ? fmt(x.toys) + ' 个玩具' : esc(r.phase)}</small></div>
      ${stats(courseReadings(r))}
      ${num(d.progress) ? progressBar(d.progress) + '<div class="bar windowFoot"><small>' + numerator + '</small><small>' + esc(d.remaining) + '</small></div>' : ''}</div>`
    const common = [
      ['当前轮次', fmt(x.iteration)],
      ['已保存', fmt(r.saved)],
      ['单轮耗时', unit(r.seconds, ' s', 2)],
      ['训练吞吐', unit(r.sps, ' 步/s', 0)],
      ['GPU 利用率', unit(g?.util, '%')],
      ['整卡显存', num(g?.memory_used) ? unit(g.memory_used / 1024, ' GiB', 2) : '—'],
      ['CUDA 图', r.graph],
    ]
    const values = r.distill
      ? readings(x, [...Object.keys(studentMetrics), ...Object.keys(domainSnapshot)])
      : trainingReadings(x, strict)
    const pairs = [...common, ...values].filter(([, v]) => v !== '—' && v != null)
    $('measurements').innerHTML =
      `<div class="bar"><h2>${x.rl_finetune ? '强化学习指标' : r.distill ? '蒸馏指标' : '运行指标'}</h2><small>${esc(title(r))} · ${r.distill ? '最新记录' : '最新日志与课程窗'}</small></div>${stats(pairs)}`
  }
  function trainingReadings(x, strict) {
    const preciseRate = (v) => (num(v) ? fmt(v * 100, 3) + '%' : '—')
    return [
      ['平均峰值力', unit(x.block_mean_peak_force_n, ' N')],
      ['场均碰撞', unit(x.block_mean_toy_events, ' 次', 2)],
      ['到达率', pct(x.block_goal_rate)],
      ['轻碰达标', pct(x.block_gentle_goal_rate)],
      ['无碰到达', pct(x.block_clean_goal_rate)],
      ['严格到达', pct(x.strict_success_rate)],
      ['净前进速度', unit(x.net_forward_mps, ' m/s', 3)],
      ['速度档位', unit(x.teacher_speed, ' m/s', 2)],
      ['速度上限', unit(x.teacher_speed_cap, ' m/s', 2)],
      ['平均指令', unit(x.pace_mps, ' m/s', 3)],
      ['巡航指令占比', pct(x.pace_cruise_share)],
      ['沿航向实速', unit(x.route_along_mps, ' m/s', 3)],
      ['X 前速', unit(x.forward_mps, ' m/s', 3)],
      ['航点接近速度', unit(x.route_progress_mps, ' m/s', 3)],
      ['步频', unit(x.gait_hz, ' Hz', 2)],
      ['支撑相占比', pct(x.stance_duty)],
      ['精准落足奖励', fmt(x.precision_reward, 4)],
      ['步长', unit(x.step_length_cm, ' cm')],
      ['横向偏差', num(x.route_cross_track_m) ? unit(x.route_cross_track_m * 100, ' cm', 2) : '—'],
      ['停滞率', pct(x.stall_rate)],
      ['倒退率', pct(x.reverse_rate)],
      ['支撑滑移', unit(x.stance_slip_mps, ' m/s', 3)],
      ['步态一致', pct(x.gait_agreement)],
      ['落点误差', unit(x.field_target_error_cm, ' cm', 2)],
      ['精准落足', pct(x.field_precise_rate)],
      ['踩玩具率', pct(x.field_toy_rate)],
      [strict ? '碰撞终止实测' : '单步接触实测', preciseRate(x.real_toy_rate)],
      [strict ? '碰撞终止预测' : '单步接触预测', preciseRate(x.predicted_toy_rate)],
      ['仿真奖励', fmt(x.reward, 3)],
      ['加权辅助代价', fmt(x.weighted_aux_cost, 3)],
      ['WM 损失', fmt(x.wm_loss, 4)],
      ['FPM 误差', num(x.fpm_xy_error_m) ? unit(x.fpm_xy_error_m * 100, ' cm', 2) : '—'],
      ['轮力误差', unit(x.wheel_force_error_n, ' N', 2)],
      ['策略梯度', fmt(x.policy_grad, 2)],
      ['Critic 损失', fmt(x.critic_loss, 2)],
    ]
  }
  function summaries() {
    const rows = visible.filter((r) => scope !== 'active' || r.active)
    if (!$('manualCopy').hidden && $('manualCopy').dataset.scope !== scope) $('manualCopy').hidden = true
    $('brief').hidden = !rows.length
    const opened = new Set([...$('notes').querySelectorAll('details[open]')].map((el) => el.dataset.id))
    $('notes').innerHTML = rows
      .map((r) => {
        const d = r.diagnosis,
          { label, k, v, gentle } = score(r)
        const check = d.episodes.split(' · 优先')[1]
        const prefix = [
          num(r.latest.toys) ? fmt(r.latest.toys) + ' 个玩具' : '',
          !r.distill && r.pace?.note ? '速度档 ' + paceTitle(r.pace) : '',
          num(r.latest.block_goal_rate) ? '到达 ' + pct(r.latest.block_goal_rate) : '',
          label + ' ' + value(k, v),
          num(gentle) ? '轻碰 ' + pct(gentle) : '',
          r.distill && num(r.latest.joint_mae_rad)
            ? '关节 MAE ' + unit(r.latest.joint_mae_rad, ' rad', 4)
            : '',
        ]
          .filter(Boolean)
          .join(' · ')
        return `<details data-id="${r.id}" ${opened.has(r.id) ? 'open' : ''}><summary>
        <b>${key(r)}${esc(r.name)}</b><span>${prefix}。 ${esc(d.gate || r.summary)}${check ? '。优先' + esc(check) : ''}</span>
        </summary><pre>${esc(d.brief)}</pre></details>`
      })
      .join('')
    $('copyBrief').onclick = async () => {
      const stamp = new Date(data.now * 1000).toLocaleString('zh-CN', {
        timeZone: 'Asia/Shanghai',
        hour12: false,
      })
      const text = [
        'Toy 多卡训练简报' + (data.demo ? '（模拟数据）' : '') + ' · ' + stamp + ' 北京时间',
        '当前筛选 · ' +
          rows.length +
          ' 项 · 各自训练窗，非统一评估。轻碰达标含无碰撞到达。' +
          (rows.some((r) => r.distill) ? '学生报告按控制通道分别统计。' : '') +
          (rows.some((r) => r.course === '严格') ? '严格只计起点回合。' : ''),
        ...data.hosts.filter((h) => h.online === false).map((h) => h.name + ' 离线'),
        ...rows.map((r) => r.diagnosis.brief),
      ].join('\n\n')
      $('manualCopy').hidden = true
      try {
        await navigator.clipboard.writeText(text)
        $('copyStatus').textContent = '已复制 ' + rows.length + ' 项'
      } catch {
        $('manualCopy').dataset.scope = scope
        $('manualCopy').hidden = false
        $('manualCopy').value = text
        $('manualCopy').select()
        $('copyStatus').textContent = '已选中，请手动复制'
      }
      setTimeout(() => {
        $('copyStatus').textContent = ''
      }, 3500)
    }
  }
  const col = (r) => colorMap.get(r.id) || 'var(--blue)',
    attention = (r) =>
      ['stale', 'error', 'offline'].includes(r.state) ||
      r.alerts.length > 0 ||
      (r.state === 'live' && ['unknown', 'manual', 'mismatch', 'ambiguous'].includes(r.allocation.status))
  const statusNames = {
    shared: '共卡',
    verified: '已核验',
    mismatch: '卡号不符',
    manual: '仅计划',
    detected: '无计划',
    unknown: '未识别',
    ambiguous: '计划冲突',
  }
  const unresolved = (r) =>
    r.state !== 'finished' &&
    (r.state !== 'live' || r.allocation.status !== 'verified' || r.sharing.length > 0)
  const ids = (a) => (a.length ? 'GPU ' + a.join(' + ') : '—')
  const gpu = (r) =>
    r.allocation.observed.length
      ? (r.active ? '' : '上次 ') + ids(r.allocation.observed)
      : r.allocation.expected.length
        ? '计划 ' + ids(r.allocation.expected)
        : '未识别'
  const grade = (r) => (r.state === 'live' ? (r.sharing.length ? 'shared' : r.allocation.status) : 'history')
  const chip = (r) =>
    `<span title="${esc(r.state === 'live' ? r.allocation.message : labels[r.state])}" class="grade ${grade(r)}">${grade(r) === 'history' ? labels[r.state] : statusNames[grade(r)]}</span>`
  function device(r) {
    const obs = r.allocation.observed,
      h = data.hosts.find((x) => x.name === r.host)
    return r.active && h?.online && obs.length === 1 ? h.gpus.find((g) => g.id === obs[0]) : null
  }
  function verification(r) {
    const a = r.allocation,
      latest = r.state === 'live'
    return `<div class="proof">
      <span><small>${esc(r.host)} · ${labels[r.state]}</small><button class="task" data-open="${r.id}">${key(r)}${esc(r.name)}</button></span>
      <span><small>计划卡号</small>${ids(a.expected)}</span>
      <span><small>${latest ? '实测卡号' : '快照卡号'}</small><b>${ids(a.observed)}</b></span>
      <span><small>${latest ? 'PID' : '快照 PID'}</small>${esc(r.pids.join(', ') || '—')}</span>
      <span>${chip(r)}<small>${latest ? esc([a.message, ...r.sharing.map((w) => '与 ' + w)].join(' · ')) : '当前无法核验，请查看任务状态。'}</small></span>
      <code>${esc(r.path)}</code>
    </div>`
  }
  const title = (r) => r.host + ' · ' + gpu(r) + ' · ' + r.name
  const time = (v) => (v ? new Date(v * 1000).toLocaleTimeString('zh-CN', { hour12: false }) : '—')
  const age = (v) =>
    !num(v)
      ? '—'
      : v < 60
        ? Math.floor(v) + ' 秒前'
        : v < 3600
          ? Math.floor(v / 60) + ' 分钟前'
          : v < 86400
            ? Math.floor(v / 3600) + ' 小时前'
            : Math.floor(v / 86400) + ' 天前'
  function options(id, pairs, selected) {
    const el = $(id),
      list = pairs.map(([v, k]) => '<option value="' + esc(v) + '">' + esc(k) + '</option>').join('')
    if (el.dataset.list !== list) {
      el.innerHTML = list
      el.dataset.list = list
    }
    if (pairs.some(([v]) => v === selected)) el.value = selected
  }
  function key(r) {
    return '<i class="runkey" style="background:' + col(r) + '"></i>'
  }
  function badge(r) {
    return '<span class="badge ' + r.state + '"><i class="dot"></i>' + liveLabel(r) + '</span>'
  }
  function hosts() {
    const issues = [],
      devices = []
    for (const h of data.hosts) {
      if (h.online === null) issues.push(esc(h.name) + ' · 正在首次采集')
      for (const w of [...h.warnings, ...(h.checks || [])])
        issues.push(esc(h.name) + (h.online === false ? ' · 连接异常 · ' : ' · ') + esc(w))
      const list = h.gpus.map(
        (g) =>
          '<span title="' +
          esc(g.name) +
          '"><b>GPU ' +
          fmt(g.id) +
          '</b> · ' +
          unit(g.util, '%') +
          ' · ' +
          (num(g.memory_used) ? unit(g.memory_used / 1024, ' GiB') : '—') +
          ' · ' +
          unit(g.temperature, '°C') +
          '</span>',
      )
      devices.push(
        '<div><b>' +
          esc(h.name) +
          '</b>' +
          (h.online === false ? '上次快照 · ' : '') +
          (list.join('') || '没有整卡数据') +
          '</div>',
      )
    }
    const open = $('problems').querySelector('details[open]') ? ' open' : ''
    const offline = data.hosts
      .filter((h) => h.online === false)
      .map((h) => esc(h.name))
      .join('、')
    $('problems').innerHTML = issues.length
      ? '<details' +
        open +
        '><summary>' +
        (offline ? offline + ' 离线 · ' : '') +
        '采集与卡号提示 · ' +
        issues.length +
        ' 项，展开查看</summary>' +
        issues.map((v) => '<div>' + v + '</div>').join('') +
        '</details>'
      : ''
    $('hosts').innerHTML = devices.join('')
  }
  function table() {
    $('runs').innerHTML = visible
      .map((r) => {
        const x = r.latest,
          strict = r.course === '严格'
        const { n, v, gentle } = score(r)
        const rate = r.distill ? v : strict ? x.strict_success_rate : x.block_goal_rate
        const g = device(r)
        let load = '—'
        if (g)
          load =
            unit(g.util, '%') +
            (num(g.util)
              ? '<span class="meter"><i style="width:' + Math.min(100, Math.max(g.util, 0)) + '%"></i></span>'
              : '') +
            '<small>' +
            (num(g.memory_used) ? unit(g.memory_used / 1024, ' GiB') : '—') +
            '</small>'
        if (r.allocation.observed.length > 1 && r.state === 'live') load = '多卡<small>见下方设备</small>'
        const completion = n === 0 ? '待回合' : pct(rate) + (num(gentle) ? ' · 轻碰 ' + pct(gentle) : '')
        return (
          '<tr data-run="' +
          r.id +
          '" class="' +
          (r.id === chosen ? 'selected' : '') +
          '">' +
          '<td><input type="checkbox" aria-label="对比 ' +
          esc(title(r)) +
          '" ' +
          (selected.includes(r) ? 'checked' : '') +
          '></td>' +
          '<td><b>' +
          esc(r.host) +
          '</b><small><span class="gpu" title="' +
          esc(r.allocation.message) +
          '">' +
          gpu(r) +
          '</span> ' +
          chip(r) +
          '</small></td>' +
          '<td><button class="task" title="' +
          esc(r.path) +
          '">' +
          key(r) +
          esc(r.name) +
          '</button><small>' +
          esc(r.input) +
          (r.mirror ? ' → TB' : '') +
          '</small></td>' +
          '<td>' +
          badge(r) +
          '<small>' +
          age(r.updated ? Math.max(0, data.now - r.updated) : null) +
          '</small></td>' +
          '<td><b>' +
          fmt(x.iteration) +
          '</b><small>' +
          fmt(r.saved) +
          '</small></td>' +
          '<td>' +
          esc(r.phase) +
          '<small class="' +
          (r.graph === '连续回放' ? 'good' : r.graph === '已回退' ? 'bad' : '') +
          '">' +
          esc(r.graph) +
          '</small></td>' +
          '<td><b>' +
          fmt(x.toys) +
          '</b> ' +
          esc(r.course) +
          (!r.distill && r.pace?.note ? '<small>速度档 ' + paceTitle(r.pace) + '</small>' : '') +
          '<small>' +
          completion +
          (!strict && n > 0 && num(x.block_clean_goal_rate)
            ? ' · 无碰 ' + pct(x.block_clean_goal_rate)
            : '') +
          '</small></td>' +
          '<td><b>' +
          fmt(r.sps) +
          '</b><small>' +
          unit(r.seconds, ' s', 2) +
          '</small></td>' +
          '<td>' +
          load +
          '</td><td>' +
          spark(r) +
          '</td></tr>'
        )
      })
      .join('')

    $('selectAll').indeterminate = selected.length > 0 && selected.length < visible.length
    $('selectAll').checked = visible.length > 0 && selected.length === visible.length
  }
  function line(points, X, Y, color, mini = false) {
    let d = '',
      dots = '',
      prev = null
    const len = points.length
    points.forEach(([x, y], i) => {
      if (!num(y)) {
        prev = null
        return
      }
      const a = X(x).toFixed(2),
        b = Y(y).toFixed(2),
        connected = prev !== null && x === prev + 1
      d += (connected ? 'L' : 'M') + a + ',' + b
      if (!connected || i === len - 1 || !num(points[i + 1]?.[1]) || len < 16)
        dots += '<circle cx="' + a + '" cy="' + b + '" r="' + (mini ? 1.35 : 2.6) + '"/>'
      prev = x
    })
    return (
      '<g fill="' +
      color +
      '"><path fill="none" stroke="' +
      color +
      '" stroke-width="' +
      (mini ? 1.7 : 2.1) +
      '" stroke-linejoin="round" d="' +
      d +
      '"/>' +
      dots +
      '</g>'
    )
  }
  function spark(r) {
    const k = r.distill ? score(r).k : 'reward'
    const a = curve(r, k).slice(-64),
      v = a.map((p) => p[1]).filter(num)
    if (!v.length) return '—'
    const min = Math.min(...v),
      max = Math.max(...v)
    return (
      `<svg class="spark" viewBox="0 0 90 33" aria-label="${metricTitle(k)}走势"><title>${metricTitle(k)}走势</title>` +
      line(
        a,
        (x) => 3 + (84 * (x - a[0][0])) / (a.at(-1)[0] - a[0][0] || 1),
        (y) => (min === max ? 16 : 29 - (25 * (y - min)) / (max - min)),
        col(r),
        true,
      ) +
      '</svg>'
    )
  }
  const priorityMetrics = [
    'rolling_goal_rate',
    'rolling_gentle_goal_rate',
    'rolling_clean_goal_rate',
    'rolling_timeout_rate',
    'mix_g_stage',
    'mix_v2_global_stage',
    'mix_v2_graduated',
    'mix_v2_verified',
    'mix_v2_landing_error_cm',
    'foot_query_coverage',
    'candidate_top1_safe_rate',
    'candidate_plan_error_cm',
    'liftoff_plan_error_cm',
    'mix_g_gentle_gap',
    'mix_g_event_ratio',
    'mix_g_peak_gap_n',
    'fk_touchdown_xy_error_cm',
    'fk_measured_xy_error_cm',
    'fk_touchdown_vz_mae_mps',
    'window_goal_rate',
    'window_gentle_rate',
    'student_goal_rate',
    'student_gentle_goal_rate',
    'student_clean_goal_rate',
    'joint_mae_rad',
    'student_mae_rad',
    'student_forward_mps',
    'teacher_forward_mps',
    'foothold_plan_error_cm',
    'future_contact_pred',
    'future_contact_rate',
    'future_hard_pred',
    'future_hard_rate',
    'future_contact_brier',
    'future_hard_brier',
    'future_hard_bss',
    ...leadRates,
    'lead80_bss',
    ...warningRates,
    'risk_correction_abs_rad',
    'plan_joint_mae_gain_rad',
    'plan_locked_error_cm',
    'foot_history_share',
    'foot_rear_history_share',
    'delta_mae_rad',
    'terrain_raised_mae_cm',
    'teacher_fraction',
    'swing_mae_rad',
    'stance_mae_rad',
    'copy_mae_rad',
    'joint_loss',
    'odometer_loss',
    'terrain_mae_cm',
    'risk_brier',
    'strict_success_rate',
    'block_goal_rate',
    'block_clean_goal_rate',
    'toys',
    'teacher_speed',
    'pace_mps',
    'route_along_mps',
    'forward_mps',
    'reward',
    'steps_per_s',
    'wm_loss',
    'net_forward_mps',
    'field_target_error_cm',
    'elapsed_s',
    'block_gentle_goal_rate',
    'fpm_xy_error_m',
    'block_mean_toy_events',
    'block_mean_peak_force_n',
    'field_precise_rate',
    'wheel_force_error_n',
    'success_rate',
    'mean_episode_length',
    'policy_loss',
    'critic_loss',
    'entropy',
  ]
  const names = {
    ...metrics,
    block_goal_rate: '到达率 · 碰后继续',
    steps_per_s: '吞吐量 · 步 / 秒',
    toys: '课程 · 玩具数',
    net_forward_mps: '净前进速度 · m/s',
    field_target_error_cm: '落点误差 · cm',
    elapsed_s: '轮耗时 · s',
    fpm_xy_error_m: 'FPM 落点误差 · m',
  }
  const heading = (k) => (Object.hasOwn(names, k) ? names[k] : k)
  let plotSeq = 0
  function windowsFor(k) {
    const relative = selected.length > 1 && $('align').value === 'last'
    const n = +$('range').value
    const series = selected.map((r) => {
      const last = r.latest.iteration ?? r.series.at(-1)?.[0] ?? 0
      const points = curve(r, k)
        .slice(-n)
        .filter(([step]) => !n || step > last - n)
        .map(([step, v]) => [relative ? step - last : step, v])
      return { r, points, last, relative }
    })
    return series.filter((s) => s.points.some((p) => num(p[1])))
  }
  function limits(series, k) {
    let xmin = Infinity,
      xmax = -Infinity,
      ymin = Infinity,
      ymax = -Infinity
    for (const s of series)
      for (const [x, y] of s.points) {
        xmin = Math.min(x, xmin)
        xmax = Math.max(x, xmax)
        if (num(y)) {
          ymin = Math.min(ymin, y)
          ymax = Math.max(ymax, y)
        }
      }
    const pad = (ymax - ymin || Math.abs(ymin) || 1) * 0.12
    if (k === 'toys') {
      const margin = Math.max(1, Math.ceil(pad))
      ymin = Math.max(0, Math.floor(ymin) - margin)
      ymax = Math.ceil(ymax) + margin
    } else {
      const clamp = isRate(k) && ymin >= 0 && ymax <= 1
      ymin = clamp ? Math.max(0, ymin - pad) : ymin - pad
      ymax = clamp ? Math.min(1, ymax + pad) : ymax + pad
    }
    return { xmin, xmax, ymin, ymax }
  }
  function figure(el, items, range, k, large, split) {
    const { xmin, xmax, ymin, ymax } = range
    const w = Math.max(198, Math.floor(el.clientWidth)),
      h =
        el.id === 'trend'
          ? 195
          : large
            ? split
              ? 195
              : Math.min(550, Math.max(240, innerHeight * 0.52))
            : split
              ? 122
              : 162
    const l = w < 290 ? 44 : 52,
      right = w - 22,
      bottom = h - 25,
      top = 10
    const X = (x) => (xmin === xmax ? (right + l) / 2 : l + ((right - l) * (x - xmin)) / (xmax - xmin))
    const Y = (y) => bottom - ((bottom - top) * (y - ymin)) / (ymax - ymin)
    const ticks = el.id === 'trend' ? 4 : split ? 2 : large ? 5 : 3
    const decimals = Math.min(6, Math.max(0, Math.ceil(-Math.log10((ymax - ymin) / ticks)) + 1))
    const axis = (y) =>
      isRate(k)
        ? value(k, y)
        : k === 'toys'
          ? fmt(y)
          : Math.abs(y) > 1e5 || (Math.abs(y) > 0 && Math.abs(y) < 0.001)
            ? y.toExponential(1)
            : fmt(y, decimals)
    const axisValues = new Set(
      Array.from({ length: ticks + 1 }, (_, i) => {
        const y = ymin + ((ymax - ymin) * i) / ticks
        return k === 'toys' ? Math.round(y) : y
      }),
    )
    const vertical = Array.from(
      axisValues,
      (y) =>
        `<path d="M${l} ${Y(y)}H${right}" stroke="#e4eaf3" stroke-dasharray="3 3"/><text x="${l - 7}" y="${Y(y) + 3.5}" text-anchor="end">${axis(y)}</text>`,
    )
    const count = Math.min(8, Math.max(2, Math.floor((right - l) / 78)))
    const xticks = new Set(
      Array.from({ length: count + 1 }, (_, i) => Math.round(xmin + ((xmax - xmin) * i) / count)),
    )
    const horizontal = Array.from(
      xticks,
      (x) => `<text x="${X(x)}" y="${h - 6}" text-anchor="middle">${x}</text>`,
    )
    if (
      k === 'reach_rate' &&
      items.every((s) => !s.r.distill && s.k !== 'success_rate' && s.r.diagnosis.threshold != null)
    ) {
      vertical.push(
        `<path d="M${l} ${Y(0.65)}H${right}" stroke="#a6b2bf" stroke-dasharray="2 5"/><text x="${l - 7}" y="${Y(0.65) + 3.5}" text-anchor="end">65%</text>`,
      )
    }
    const paths = items.map(({ r, points, k: actual }) => {
      const color = col(r),
        id = 'fill' + ++plotSeq
      let prev,
        first,
        end,
        d = '',
        fill = '',
        dots = '',
        size = 0
      const finish = () => {
        if (size === 1) dots += `<circle cx="${end[0]}" cy="${end[1]}" r="2"/>`
        if (size > 1) fill += `L${end[0]},${bottom}H${first}Z`
        prev = null
        size = 0
      }
      for (const [step, v] of points) {
        if (!num(v)) {
          finish()
          continue
        }
        const x = X(step).toFixed(2),
          y = Y(v).toFixed(2)
        if (prev == null || step !== prev + 1) finish()
        if (!size) first = x
        const path = !size ? `M${x},${y}` : k === 'toys' ? `H${x}V${y}` : `L${x},${y}`
        d += path
        fill += path
        size++
        prev = step
        end = [x, y]
      }
      finish()
      if (end) dots += `<circle cx="${end[0]}" cy="${end[1]}" r="3.4" stroke="white" stroke-width="1.3"/>`
      const shade =
        items.length === 1
          ? `<defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop stop-color="${color}" stop-opacity=".19"/><stop offset="100%" stop-color="${color}" stop-opacity=".018"/></linearGradient></defs><path fill="url(#${id})" d="${fill}"/>`
          : ''
      return `<g class="trace" ${k === 'reach_rate' && actual === 'strict_success_rate' ? 'stroke-dasharray="6 3"' : ''} data-id="${r.id}"  fill="${color}">${shade}<path fill="none" stroke="${color}" stroke-width="${large ? 2.15 : 1.85}" stroke-linecap="round" stroke-linejoin="round" d="${d}"/>${dots}</g>`
    })
    el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(heading(k))} · ${esc(items.map((s) => s.r.name).join(' / '))}">${vertical.join('')}${horizontal.join('')}${paths.join('')}<g class="marker"></g></svg><div class="tip" hidden></div>`
    const tip = el.querySelector('.tip'),
      guide = el.querySelector('.marker')
    const maps = items.map((s) => new Map(s.points))
    el.onpointermove = (e) => {
      const pos = e.clientX - el.getBoundingClientRect().left
      const x = Math.round(xmin + Math.min(1, Math.max(0, (pos - l) / (right - l))) * (xmax - xmin))
      const rows = []
      let guideSvg = `<path d="M${X(x)},${top}V${bottom}" stroke="#8091aa" stroke-dasharray="3 3"/>`
      items.forEach(({ r, relative, last }, i) => {
        if (!maps[i].has(x)) return
        const y = maps[i].get(x)
        rows.push(
          `<div>${key(r)}${esc(r.name)} · ${fmt(relative ? x + last : x)} 轮 <b>${value(k, y)}</b></div>`,
        )
        if (num(y))
          guideSvg += `<circle cx="${X(x)}" cy="${Y(y)}" r="4" fill="${col(r)}" stroke="#fff" stroke-width="1.5"/>`
      })
      tip.hidden = !rows.length
      tip.innerHTML = rows.join('')
      tip.style.left =
        Math.max(0, Math.min(w - tip.offsetWidth, pos > w / 2 ? pos - tip.offsetWidth - 9 : pos + 9)) + 'px'
      guide.innerHTML = guideSvg
    }
    el.title = '点击曲线，查看并导出该轮训练数据'
    el.onclick = (e) => {
      const box = el.querySelector('svg').getBoundingClientRect()
      const px = ((e.clientX - box.left) * w) / box.width,
        py = ((e.clientY - box.top) * h) / box.height
      // Compare visible points at the nearest x first, then disambiguate overlapping series by y.
      let best,
        dx = Infinity,
        dy = Infinity
      for (const s of items)
        for (const [step, v] of s.points) {
          if (!num(v)) continue
          const a = Math.abs(px - X(step)),
            b = Math.abs(py - Y(v))
          if (a < dx - 1e-6 || (Math.abs(a - dx) < 1e-6 && b < dy)) {
            best = [s.r, step + (s.relative ? s.last : 0), s.k || k]
            dx = a
            dy = b
          }
        }
      if (best && dx <= Math.max(12, (right - l) / Math.max(1, xmax - xmin) / 2))
        openReport([best[0]], best[1], best[2])
    }
    el.onpointerleave = () => {
      tip.hidden = true
      guide.innerHTML = ''
    }
  }
  const expandSvg = '<svg viewBox="0 0 24 24"><path d="M14 4h6v6M10 20H4v-6M20 4l-6 6M4 20l6-6"/></svg>'
  function chart(panel, k, large = false) {
    const series = windowsFor(k)
    const split = layout === 'split' && series.length > 1
    const head = `<div class="bar charthead"><h3 title="${esc(k)}">${esc(heading(k))}</h3>${large ? '' : `<button data-zoom="${esc(k)}" title="放大曲线" aria-label="放大 ${esc(heading(k))}">${expandSvg}</button>`}</div>`
    if (!series.length) {
      panel.innerHTML = head + '<div class="empty">当前范围没有有效样本</div>'
      return
    }
    const scale = limits(series, k)
    const latest = (s) => value(k, s.points.at(-1)?.[1])
    const lineLabel = (s) =>
      `<div class="legendline" title="${esc(title(s.r))}">${key(s.r)}<span>${s.r.active ? '' : '历史 · '}${esc(s.r.name)} · ${esc(s.r.host)} ${gpu(s.r)}</span><b>${latest(s)}</b></div>`
    const data = series[0].points
    const v = data.at(-1)[1],
      change = v - data[0][1]
    const delta =
      data.length > 1 && num(v) && num(data[0][1])
        ? isRate(k)
          ? fmt(100 * change, 1) + ' 个百分点'
          : value(k, change)
        : ''
    const number = `<div class="reading"><strong>${latest(series[0])}</strong>${delta ? `<small title="相对本图首轮">${change > 0 ? '+' : ''}${delta}</small>` : ''}</div>`
    const note =
      selected.length === 1 || series.length === selected.length
        ? ''
        : `<small class="coverage">${series.length} / ${selected.length} 个实验有数据</small>`
    const chartArea = '<div class="plot"></div>'
    panel.innerHTML =
      head +
      (selected.length === 1
        ? number + chartArea
        : split
          ? series.map((s) => lineLabel(s) + chartArea).join('')
          : series.map(lineLabel).join('') + chartArea) +
      note
    panel
      .querySelectorAll('.plot')
      .forEach((el, i) => figure(el, split ? [series[i]] : series, scale, k, large, split))
  }
  function draw() {
    if (visible.length) trend()
    // Keep volatile single-rollout rates opt-in when the student already has a course window.
    const keys = priorityMetrics.filter((k) =>
      selected.some((r) => {
        if (k.startsWith('student_') && isRate(k) && studentScore(r.latest).windowed) return false
        return curve(r, k).some((p) => num(p[1]))
      }),
    )
    if (!keys.length && selected.some((r) => curve(r, data.metric).some((p) => num(p[1]))))
      keys.push(data.metric)
    if (custom && selected.some((r) => curve(r, custom).some((p) => num(p[1])))) {
      if (keys.includes(custom)) keys.splice(keys.indexOf(custom), 1)
      keys.unshift(custom)
    }
    $('charts').replaceChildren()
    if (!selected.length) {
      if (expanded && $('pop').open) $('pop').close()
      return
    }
    if (!keys.length) {
      $('charts').innerHTML = '<div class="panel empty">等待首批训练指标</div>'
      if (expanded && $('pop').open) $('pop').close()
      return
    }
    const panels = keys.map((k) => {
      const panel = document.createElement('section')
      panel.className = 'chart panel'
      panel.dataset.key = k
      $('charts').append(panel)
      return panel
    })
    panels.forEach((p, i) => chart(p, keys[i]))
    if ($('pop').open && expanded) chart($('zoom'), expanded, true)
  }
  function stats(pairs) {
    return (
      '<dl>' +
      pairs.map(([k, v]) => '<div><dt>' + esc(k) + '</dt><dd>' + esc(v) + '</dd></div>').join('') +
      '</dl>'
    )
  }
  function studentInsight(r) {
    const s = r.diagnosis.student || {}
    const t = r.diagnosis.teacher
    const pairs = [
      ['学生当前玩具数', fmt(r.latest.toys)],
      ...readings(r.latest, ['course_max_toys', 'teacher_toys']),
      ['同档轮数', fmt(s.iterations)],
      ['学生自主回合', fmt(s.episodes)],
      ['到达率', pct(s.goal_rate)],
      ['无碰到达率', pct(s.clean_goal_rate)],
      ['轻碰达标率', pct(s.gentle_goal_rate)],
      ['每回合事件', fmt(s.events_per_episode, 2)],
      ['平均峰值力', unit(s.mean_peak_n, ' N')],
      ['摔倒', fmt(s.falls)],
      ['超时', fmt(s.timeouts)],
      ['出界', fmt(s.outside)],
      ['故障', fmt(s.faults)],
    ]
    if (t?.episodes > 0)
      pairs.push(
        ['教师控制回合', fmt(t.episodes)],
        ['教师到达率', pct(t.goal_rate)],
        ['教师轻碰达标', pct(t.gentle_goal_rate)],
      )
    return {
      pairs: pairs.filter(([, v]) => v !== '—'),
      history: r.diagnosis.trail ? '<p>' + esc(r.diagnosis.trail) + '</p>' : '',
      times: [
        ['学生配置', r.latest.profile],
        ['视觉随机域', r.latest.vision_dr],
        ['物理随机域', r.latest.dr_profile],
        ...readings(r.latest, Object.keys(domainSnapshot)),
        ...readings(r.latest, [
          'teacher_iteration',
          'swing_weight',
          'terrain_weight',
          'risk_weight',
          'future_risk_weight',
          'future_risk_steps',
          'sample_s',
          'update_s',
          'physics_replays_this_iter',
          'student_updates',
        ]),
      ].filter(([, v]) => v != null),
    }
  }
  function trainingInsight(r) {
    const x = r.latest,
      w = r.window,
      t = r.timings,
      strict = r.course === '严格'
    const a = x.block_episodes || x.strict_episodes
    let pairs = [
      ['当前轮次 / 保存轮次', fmt(x.iteration) + ' / ' + fmt(r.saved)],
      ['策略更新 / 图回放', fmt(x.policy_iteration) + ' / ' + fmt(x.graph_replays)],
    ]
    if (strict)
      pairs.push(
        ['严格到达', a ? pct(x.strict_success_rate) : '—'],
        ['回合 / 窗口', fmt(x.strict_episodes) + ' / ' + fmt(x.strict_window)],
      )
    else if (r.course !== '—')
      pairs.push(
        ['无碰 / 轻碰达标', a ? pct(x.block_clean_goal_rate) + ' / ' + pct(x.block_gentle_goal_rate) : '—'],
        ['完整回合', fmt(x.block_episodes)],
      )
    pairs.push(['仿真奖励', fmt(x.reward, 4)], ['WM 损失', fmt(x.wm_loss, 5)])
    const times = [
      ['实际阶段 / 步态', [x.stage, x.gait].filter(Boolean).join(' / ') || '—'],
      [
        '风险模式 / 轮端 WM 版本',
        (x.toy_risk || (num(x.contact_risk_cost) ? 'ContactRisk' : '—')) + ' / ' + fmt(x.wheel_wm_version),
      ],
      ['分段采样轮次', fmt(t.iteration)],
      ['采样', unit(t.collect_ms, ' ms')],
      ['WM', unit(t.wm_ms, ' ms')],
      ['Actor', unit(t.actor_ms, ' ms')],
      ['FPM 与风险头', unit(t.fpm_risk_ms, ' ms')],
      ['Critic', unit(t.critic_ms, ' ms')],
      ['环境数 / 采样步数', fmt(x.num_envs) + ' / ' + fmt(x.rollout)],
      ['想象批量 / 微批', fmt(x.imagination_batch) + ' / ' + fmt(x.imagination_microbatch)],
      ['后肢宽度 P95', unit(x.rear_width_p95_cm, ' cm')],
      ['支撑滑移', unit(x.stance_slip_mps, ' m/s', 3)],
      ['安全目标误差', unit(x.field_target_error_cm, ' cm')],
      ['FPM 水平误差', num(x.fpm_xy_error_m) ? unit(100 * x.fpm_xy_error_m, ' cm', 2) : '—'],
    ]
    let history =
      w.iteration !== undefined && w.iteration !== x.iteration
        ? '<p>上个有样本的记录 · 第 ' +
          fmt(w.iteration) +
          ' 轮，' +
          fmt(w.toys) +
          ' 个玩具，' +
          (strict ? '严格到达 ' + pct(w.strict_success_rate) : '到达 ' + pct(w.block_goal_rate)) +
          '。</p>'
        : ''
    return { pairs, times, history }
  }
  function insight() {
    const r = selected.find((r) => r.id === chosen)
    const open = $('detail').querySelector('details[open]') && $('detail').dataset.id === chosen
    $('detail').dataset.id = chosen
    if (!r) {
      $('detail').innerHTML = '<p>暂无可选任务。</p>'
      return
    }
    const stale = r.state !== 'live' && r.state !== 'finished'
    const { pairs, times, history } = r.distill ? studentInsight(r) : trainingInsight(r)
    $('detail').innerHTML =
      '<p>' +
      key(r) +
      '<b>' +
      esc(title(r)) +
      '</b> ' +
      chip(r) +
      '</p><p class="proofline">' +
      esc(r.state === 'live' ? r.allocation.message : '当前无有效的进程核验结果') +
      (r.state === 'live' && r.pids.length ? ' · PID ' + esc(r.pids.join(', ')) : '') +
      '</p><p>' +
      (stale ? '上次记录 · ' : '') +
      esc(r.summary) +
      '</p>' +
      r.alerts.map((v) => '<div class="alert">' + esc(v) + '</div>').join('') +
      stats(pairs) +
      '<details ' +
      (open ? 'open' : '') +
      '><summary>' +
      (r.distill ? '课程记录、训练耗时与数据来源' : '分段耗时、步态与数据来源') +
      '</summary>' +
      history +
      stats(times) +
      '<p>' +
      esc(r.path) +
      '</p><p>数据源 ' +
      esc(r.input) +
      ' · ' +
      (r.via ? esc(r.allocation.message) : '未匹配物理卡') +
      (r.pids.length ? ' · PID ' + r.pids.map((p) => esc(p)).join(' / ') : '') +
      '</p>' +
      (r.mirror ? '<p>TensorBoard · ' + esc(r.mirror) + '</p>' : '') +
      '</details>'
  }
  function render() {
    if (!data) return
    const filter = $('status').value,
      query = $('search').value.trim().toLowerCase(),
      host = $('machine').value
    visible = data.runs.filter(
      (r) =>
        (scope !== 'active' || r.active || pinned.has(r.id)) &&
        (!host || r.host === host) &&
        (!filter ||
          (filter === 'attention'
            ? attention(r)
            : filter === 'binding'
              ? unresolved(r)
              : filter === 'observed'
                ? hasProcess(r)
                : r.state === filter)) &&
        [title(r), r.path, r.course, r.latest?.action_risk && 'Action-Risk', ...r.pids.map((p) => 'PID ' + p), ids(r.allocation.expected)]
          .join(' ')
          .toLowerCase()
          .includes(query),
    )
    $('filterBtn').classList.toggle('applied', Boolean(filter || query || host))
    const choices = prefs[scope]
    selected = visible.filter((r) => choices?.has(r.id))
    if (!selected.length && visible.length && (!choices || (choices.size > 0 && (filter || query || host)))) {
      // A filter may remove every chosen job. Focus on one result, never auto-overlay.
      selected = [visible.find((r) => r.state === 'live' && hasProcess(r)) || visible[0]]
    }
    if (!selected.some((r) => r.id === chosen)) chosen = selected[0]?.id || ''
    const focus = document.activeElement,
      held = focus.closest('.job')?.dataset.id
    const preserveFocus =
      held && (focus.tagName === 'INPUT' ? 'input' : focus.matches('.oneReport') ? '.oneReport' : '.only')
    const scroll = $('deck').scrollTop,
      offset = $('deck').scrollLeft
    $('deck').style.setProperty('--cols', Math.min(5, Math.max(1, visible.length)))
    $('deck').innerHTML = visible.map(card).join('')
    $('deck').scrollTop = scroll
    $('deck').scrollLeft = offset
    if (held) $('deck').querySelector(`[data-id="${held}"] ${preserveFocus}`)?.focus({ preventScroll: true })
    const pending = visible.filter(unresolved).length
    $('unverified').hidden = !pending
    $('unverified').textContent = pending
    $('compareAll').disabled = !visible.length || selected.length === visible.length
    $('exportFeedback').disabled = !selected.length
    $('exportAll').disabled = !!exportRequest
    const students = visible.filter(r => r.short_feedback)
    $('copyWindow').hidden = $('copyWindow').disabled = !students.length
    $('copyWindow').textContent = '复制近 100 轮 · ' + students.length
    $('exportBatch').disabled = !visible.length
    $('exportBatch').textContent = '批量导出筛选结果 · ' + visible.length
    $('addHistory').hidden = scope !== 'active'
    $('addHistory').disabled = !data.history_count && !pinned.size
    $('clear').disabled = !selected.length
    $('empty').hidden = !!visible.length
    $('empty').textContent = data.runs.length
      ? '没有匹配项，请调整筛选。'
      : scope === 'active'
        ? '暂无在训任务'
        : scope === 'student'
          ? '暂无学生训练记录。请核对采集目录是否包含学生任务的 metrics.jsonl。'
          : '暂无历史实验'
    if (!visible.length && !data.runs.length && scope === 'active' && data.student_count > 0) {
      const jump = document.createElement('button')
      jump.textContent = '查看学生蒸馏与 RL · ' + fmt(data.student_count)
      jump.onclick = () => document.querySelector('[data-scope="student"]').click()
      $('empty').append(jump)
    }
    $('runTitle').textContent =
      (scope === 'active'
        ? visible.some((r) => !r.active)
          ? '对比任务'
          : '训练任务'
        : scope === 'student'
          ? '学生蒸馏与 RL · 含历史'
          : '历史任务') +
      ' · ' +
      visible.length
    $('verify').innerHTML = visible.length
      ? `<div class="proofnote">物理卡按 GPU UUID 与进程核对。<b>${visible.filter((r) => grade(r) === 'verified').length} 个任务已核验</b></div>` +
        visible.map(verification).join('')
      : '当前没有任务'
    table()
    hero()
    $('layout').hidden = $('align').hidden = selected.length < 2
    for (const el of $('layout').children)
      el.setAttribute('aria-pressed', String(el.dataset.layout === layout))
    $('overview').hidden = !visible.length
    const focused = selected.find((r) => r.id === chosen) || visible[0]
    studentFocus(focused)
    if (focused) spotlight(focused)
    $('measurements').hidden = !focused
    document.querySelector('.chartbar').hidden = $('inspector').hidden = !selected.length
    $('chipsCount').textContent = selected.length ? '已选 ' + selected.length + ' · 点曲线查看该轮' : ''
    options(
      'choose',
      selected.map((r) => [r.id, title(r)]),
      chosen,
    )
    draw()
    insight()
    summaries()
  }
  function update(s) {
    data = s
    const hostOrder = new Map(s.hosts.map((h, i) => [h.name, i]))
    const order = { live: 0, waiting: 1, stale: 2, offline: 3, error: 4, finished: 5 }
    s.runs.sort((a, b) =>
      scope !== 'active'
        ? Number(b.active) - Number(a.active) || b.updated - a.updated
        : Number(b.active) - Number(a.active) ||
          order[a.state] - order[b.state] ||
          hostOrder.get(a.host) - hostOrder.get(b.host) ||
          (a.allocation.observed[0] ?? 999) - (b.allocation.observed[0] ?? 999) ||
          a.name.localeCompare(b.name, 'zh'),
    )
    for (const r of s.runs) if (!colorMap.has(r.id)) colorMap.set(r.id, colors[colorMap.size % colors.length])
    if (prefs[scope] === null && s.runs.length && !s.hosts.some((h) => h.online === null)) {
      const prev = restore()
      if (s.runs.some((r) => prev?.has(r.id))) prefs[scope] = prev
      else if (scope === 'active')
        prefs[scope] = new Set([(s.runs.find((r) => r.state === 'live' && hasProcess(r)) || s.runs[0]).id])
      else prefs[scope] = new Set([s.runs[0].id])
    }
    $('demo').hidden = !s.demo
    $('activeCount').textContent = s.active_count
    $('studentCount').textContent = fmt(s.student_count)
    $('historyCount').textContent = s.history_count
    $('stamp').textContent =
      (s.demo
        ? '仅供预览 · 未连接训练机'
        : (s.mirror ? '本机已启用 TensorBoard 镜像' : '只读采集') + ' · 每 ' + s.interval + ' 秒轮询') +
      ' · 每任务最近 ' +
      s.tail +
      ' 条'
    $('connection').className = s.demo ? '' : 'ok'
    $('connection').textContent = paused ? '刷新已暂停' : s.demo ? '未连接训练机' : time(s.now) + ' 更新'
    $('download').href = '/summary.txt?scope=' + scope
    const kind = { active: '在训', student: '学生', history: '历史' }[scope]
    $('download').textContent = '下载' + kind + '简报'
    $('download').title = '导出全部' + kind + '任务'
    options('machine', [['', '全部服务器'], ...s.hosts.map((h) => [h.name, h.name])], $('machine').value)
    const available = [
      ...new Set([...Object.keys(metrics).filter((k) => s.metrics.includes(k)), ...s.metrics]),
    ]
    if (!available.includes(custom)) custom = ''
    options('metric', [['', '＋ 更多指标'], ...available.map((k) => [k, metricTitle(k)])], custom)
    hosts()
    render()
  }
  async function reload() {
    const req = ++serial
    clearTimeout(timer)
    try {
      if (demoData) {
        const students = [...demoData.active.runs, ...demoData.history.runs].filter((r) => r.distill)
        const s =
          scope === 'student'
            ? {
                ...demoData.active,
                scope,
                runs: students,
                metrics: [...new Set(students.flatMap((r) => Object.keys(r.curves)))],
              }
            : demoData[scope]
        const added = scope === 'active' ? demoData.history.runs.filter((r) => pinned.has(r.id)) : []
        update({
          ...s,
          student_count: students.length,
          runs: [...s.runs, ...added],
          metrics: [...new Set([...s.metrics, ...added.flatMap((r) => Object.keys(r.curves))])],
        })
        return
      }
      const params = new URLSearchParams({ scope, metric: custom || 'reward' })
      if (scope === 'active') for (const id of pinned) params.append('include', id)
      const res = await fetch('/api/state?' + params, {
        cache: 'no-store',
        signal: AbortSignal.timeout(15000),
      })
      if (!res.ok) throw Error('HTTP ' + res.status)
      const s = await res.json()
      if (req === serial) {
        if (s.scope !== scope || s.runs.some((r) => !r.diagnosis)) throw Error('请使用 V4 监测服务')
        update(s)
      }
    } catch (e) {
      if (req !== serial) return
      $('connection').textContent = '连接中断'
      $('connection').className = 'bad'
      $('problems').innerHTML =
        '<div>无法刷新监测数据。' +
        (data ? '当前显示上次快照。' : '请检查本机监测进程。') +
        esc(e.message) +
        '</div>'
    } finally {
      if (!paused && !demoData && req === serial)
        timer = setTimeout(
          reload,
          data?.hosts.some((h) => h.online === null) ? 1500 : (data?.interval || 10) * 1000,
        )
    }
  }
  // Archived runs are explicit, session-only additions to the live board.
  const pickedArchive = () => [...$('historyChoices').querySelectorAll('input:checked')].map((el) => el.value)
  function updatePicker() {
    const n = pickedArchive().length
    $('pickStatus').textContent = n > 20 ? '最多选择 20 项' : '已选 ' + n + ' 项历史实验'
    $('applyHistory').disabled = n > 20 || (!n && !pinned.size)
    $('applyHistory').textContent = n ? '加入对比' : '只看在训'
    $('removeHistory').disabled = !n
  }
  $('historyChoices').onchange = updatePicker
  $('removeHistory').onclick = () => {
    for (const input of $('historyChoices').querySelectorAll('input')) input.checked = false
    updatePicker()
  }
  $('historySearch').oninput = () => {
    const query = $('historySearch').value.trim().toLowerCase()
    for (const row of $('historyChoices').children)
      row.hidden = !(row.textContent + ' ' + row.title).toLowerCase().includes(query)
    if (!$('historyChoices').querySelector('label:not([hidden])')) $('pickStatus').textContent = '没有匹配项'
    else updatePicker()
  }
  let catalogRequest = 0
  $('addHistory').onclick = async () => {
    const id = ++catalogRequest
    $('historyPicker').showModal()
    $('historySearch').value = ''
    $('historySearch').disabled = true
    $('historyChoices').textContent = '正在读取历史实验…'
    $('applyHistory').disabled = $('removeHistory').disabled = true
    $('pickStatus').textContent = ''
    try {
      const res = demoData
        ? null
        : await fetch('/api/state?scope=catalog', { cache: 'no-store', signal: AbortSignal.timeout(15000) })
      if (res && !res.ok) throw Error('HTTP ' + res.status)
      const items = demoData ? demoData.history : await res.json()
      if (id !== catalogRequest || !$('historyPicker').open) return
      $('historyChoices').innerHTML =
        [...items.runs]
          .sort((a, b) => b.updated - a.updated)
          .map(
            (r) =>
              `<label title="${esc(r.path)}"><input type="checkbox" value="${r.id}" ${pinned.has(r.id) ? 'checked' : ''}>
        <span><strong>${esc(r.name)}</strong><small>${esc(r.host)} · ${liveLabel(r)} · ${updated(r)}</small></span>
        <span><b>${fmt(r.latest.iteration)} 轮</b><small>${num(r.latest.toys) ? fmt(r.latest.toys) + ' 玩具 · ' : ''}${esc(r.course)}</small></span></label>`,
          )
          .join('') || '采集范围内暂无历史任务'
      $('historySearch').disabled = false
      $('historySearch').focus()
      updatePicker()
    } catch (e) {
      if (id === catalogRequest)
        $('historyChoices').textContent = '历史实验读取失败，请关闭后重试。' + e.message
    }
  }
  $('applyHistory').onclick = () => {
    const archives = pickedArchive()
    if (archives.length > 20) return
    pinned = new Set(archives)
    const keep = selected.filter((r) => r.active).map((r) => r.id)
    if (!archives.length && !keep.length && data.runs.some((r) => r.active))
      keep.push(data.runs.find((r) => r.active).id)
    $('historyPicker').close()
    clearFilters()
    layout = 'split'
    pick([...keep, ...archives])
    reload()
  }

  // Freeze the chosen snapshot while the board continues to poll.
  let reportRuns = [],
    reportRows = [],
    reportVersion = 0,
    reportTimer,
    reportMetric = '',
    reportStamp = '',
    exportRequest = null,
    exportSummary = '',
    exportWarnings = []
  function exportNotice(text, warning = false) {
    $('exportNotice').hidden = !text
    $('exportNotice').textContent = text
    $('exportNotice').classList.toggle('caution', warning)
  }
  async function exportAll() {
    if (exportRequest) return
    const request = new AbortController()
    exportRequest = request
    $('exportAll').disabled = true
    $('feedbackTitle').textContent = '全部 Toy 实验'
    $('reportControls').hidden = true
    $('feedbackHint').textContent = ''
    $('scoreboard').replaceChildren()
    $('windowReport').hidden = true
    $('feedbackText').value = ''
    reportRows = []
    statusReport('正在汇总…')
    exportNotice('正在读取全部来源的在训和历史记录。可关闭窗口返回看板。')
    $('feedbackDialog').showModal()
    const timer = setTimeout(() => request.abort(), 120000)
    try {
      let snapshot
      if (demoData) {
        snapshot = { ...demoData.active, runs: [...demoData.active.runs, ...demoData.history.runs] }
      } else {
        const res = await fetch('/api/export-all', { cache: 'no-store', signal: request.signal })
        if (!res.ok) throw Error('HTTP ' + res.status)
        snapshot = await res.json()
      }
      if (request !== exportRequest || !$('feedbackDialog').open) return
      const runs = [...new Map(snapshot.runs.map((r) => [r.id, r])).values()]
      const hosts = snapshot.hosts || []
      const active = runs.filter((r) => r.active).length
      exportWarnings = hosts.flatMap((host) => {
        const notes = [...(host.warnings || [])]
        if (host.online === false) notes.unshift('来源离线，仅能使用已有缓存')
        return notes.length ? [host.name + ' · ' + notes.join('，')] : []
      })
      exportSummary = hosts.length + ' 个来源 · 在训 ' + active + ' · 历史 ' + (runs.length - active) +
        ' · 共 ' + runs.length + ' 项'
      const warning = exportWarnings.length > 0
      exportNotice([exportSummary, ...exportWarnings].join('\n'), warning)
      if (!runs.length) {
        statusReport('没有可导出的记录，请检查采集根目录或来源状态')
        return
      }
      openReport(runs, undefined, '', '全部 Toy 实验')
    } catch (err) {
      if (request !== exportRequest) return
      exportNotice(request.signal.aborted ? '读取超时，请稍后重试。' : '读取全部实验失败 · ' + err.message, true)
      statusReport('本次未导出')
    } finally {
      clearTimeout(timer)
      if (request === exportRequest) {
        exportRequest = null
        $('exportAll').disabled = false
      }
    }
  }
  const reportTarget = () => reportRuns.find((r) => r.id === $('reportRun').value)
  function openReport(runs, step, metric = '', scopeLabel = '全部已选实验') {
    if (!runs.length) return
    reportRuns = runs.slice()
    reportMetric = metric
    reportStamp = new Date().toLocaleString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false })
    const choices = runs.map((r) => [
      r.id,
      (r.active ? '' : '历史 · ') + r.name + ' / ' + r.host + ' · ' + gpu(r),
    ])
    if (runs.length > 1) choices.unshift(['', scopeLabel + ' · ' + runs.length + ' 项'])
    options('reportRun', choices, choices[0][0])
    $('reportRun').disabled = runs.length === 1
    $('reportControls').hidden = false
    if (!$('feedbackDialog').open) $('feedbackDialog').showModal()
    setTarget(step)
  }
  function setTarget(step) {
    const r = reportTarget()
    $('stepControls').hidden = !r || !r.series.length
    $('reportStep').value = step ?? r?.latest.iteration ?? ''
    $('feedbackHint').textContent = exportSummary
      ? '按各实验最新记录汇总，含已停止的任务。可切换查看单项，或直接下载全部 CSV / TXT。'
      : r
      ? r.series.length
        ? '可选第 ' +
          fmt(r.series[0][0]) +
          '–' +
          fmt(r.series.at(-1)[0]) +
          ' 轮的缓存记录。只统计截至选中轮次的数据。'
        : '暂无已记录轮次。'
      : '按各任务打开时的最新记录导出，可在上方切换到单项并指定轮次。'
    loadReport()
  }
  function statusReport(message) {
    $('feedbackStatus').textContent = message
    $('copyReport').disabled = $('saveReport').disabled = !$('feedbackText').value
    $('saveCsv').disabled = !reportRows.length || !reportRows.every(Boolean)
  }
  let reportFull = '', reportWindow = ''
  function setReportFormat(short) {
    const button = $('windowReport')
    button.setAttribute('aria-pressed', String(short))
    button.textContent = short ? '返回完整汇报' : '近 100 轮汇报'
    $('feedbackText').value = short ? reportWindow : reportFull
    $('feedbackText').scrollTop = 0
  }
  $('windowReport').onclick = () => setReportFormat($('windowReport').getAttribute('aria-pressed') !== 'true')
  function showReport(records) {
    reportRows = records.map((record) => record.result_row)
    const parts = [
      'Toy 训练进度和效果' + (data.demo ? '（模拟数据，未连接训练机）' : ''),
      '生成时间 ' + reportStamp + ' 北京时间 · ' + records.length + ' 个任务',
    ]
    if (exportSummary && !reportTarget()) parts.push(exportSummary)
    if (exportWarnings.length) parts.push('采集提示', ...exportWarnings)
    const hasStudents = records.some(({ r, latest }) => r.distill && latest.curriculum !== 'mixed')
    const hasJoint = records.some(({ r, latest }) => r.distill && joint(latest))
    const hasMixed = records.some(({ r, latest }) => r.distill && latest.curriculum === 'mixed' && !adaptive(latest) && !joint(latest))
    const hasAdaptive = records.some(({ r, latest }) => r.distill && adaptive(latest) && !adaptiveV2(latest))
    const hasAdaptiveV2 = records.some(({ r, latest }) => r.distill && adaptiveV2(latest))
    const hasTraining = records.some(({ r }) => !r.distill)
    if (records.length > 1 && hasTraining)
      parts.push('按实验分别记录。严格与碰后继续的到达率口径不同，需结合玩具数、布局和训练阶段比较。')
    if (hasJoint) parts.push('分通道训练的主指标仅统计确定性学生，PPO 探索另计。')
    if (hasStudents)
      parts.push(
        '蒸馏升档只统计学生自主完成的回合。请结合教师接管比例、关节模仿误差和课程门槛，分析学生瓶颈并建议下一轮验证。',
      )
    if (hasAdaptive)
      parts.push('自适应混合按配对布局表现调整接管。教师与学生回合分开统计，阶段变化不等于玩具数升降。')
    if (hasAdaptiveV2)
      parts.push('V2 按玩具档逐图考核，同档连过两个布局才晋级。请分开看九档最低阶段、全自主档数和自主满 DR 复核通过档数。')
    if (hasMixed)
      parts.push('混合难度按进度抽样。请在相同玩具数和随机域下比较自主回合、碰撞预测与落足表现。')
    if (hasTraining)
      parts.push(
        '请根据强化学习记录分析训练瓶颈和奖励分项，区分步态、课程和模型误差，给出下一轮奖励调整及验证建议。',
      )
    const head = parts.slice()
    if (records.some(item => item.short_feedback))
      head.push('各取连续最近 100 轮，缺轮或版本切换处截断。无窗口数据的任务保留原文。')
    $('scoreboard').innerHTML = records
      .map(({ r, feedback, latest: x }) => {
        const rateKey = num(x.strict_success_rate)
          ? 'strict_success_rate'
          : num(x.block_goal_rate)
            ? 'block_goal_rate'
            : 'success_rate'
        const main = ['iteration', 'toys']
        if (r.distill) {
          const { k, gentleKey, n } = studentScore(x)
          if (n > 0) main.push(k, gentleKey)
          else if (x.rolling_episodes > 0) main.push('rolling_goal_rate', 'rolling_gentle_goal_rate')
          main.push('joint_mae_rad', 'student_forward_mps', 'teacher_forward_mps', 'foothold_plan_error_cm')
          if (adaptive(x)) main.push('mix_g_stage', 'mix_g_gentle_gap', 'fk_touchdown_xy_error_cm', 'fk_measured_xy_error_cm')
          if (adaptiveV2(x)) main.push('mix_v2_global_stage', 'mix_v2_graduated', 'mix_v2_verified',
            'foot_query_coverage', 'candidate_top1_safe_rate', 'candidate_plan_error_cm', 'liftoff_plan_error_cm',
            'landing_observed_error_cm', 'mix_v2_landing_count', 'mix_v2_landing_error_cm')
          main.push(...leadRates, 'lead80_bss', ...warningRates,
            'future_contact_pred', 'future_hard_pred', 'plan_joint_mae_gain_rad', 'foot_history_share')
        } else main.push(rateKey, 'reward', 'wm_loss', 'teacher_speed', 'teacher_speed_cap',
                         'pace_mps', 'route_along_mps', 'forward_mps')
        const extra =
          num(x[reportMetric]) && !main.includes(reportMetric)
            ? reportMetric
            : r.distill
              ? 'teacher_fraction'
              : 'net_forward_mps'
        const raw = [...main, extra].filter((k) => num(x[k]))
        const friendly = (k) => (k === 'iteration' ? '轮次' : r.distill ? recordLabel(x, k) : heading(k))
        const perRun = [feedback]
        if (reportMetric && num(x[reportMetric]))
          perRun.push(
            '选中曲线 · ' +
              friendly(reportMetric) +
              ' ' +
              value(reportMetric, x[reportMetric]) +
              '（原值 ' +
              x[reportMetric] +
              '）',
          )
        parts.push('\n' + perRun.join('\n'))
        return `<section><h3>${key(r)}${esc(r.name)} <small>${esc(r.host)} · ${r.active ? '在训任务' : '历史任务'}</small></h3>
      <div class="readouts">${raw.map((k) => `<div><small>${esc(friendly(k))}</small><b>${value(k, x[k])}</b></div>`).join('') || '没有有效记录'}</div></section>`
      })
      .join('')
    reportFull = parts.join('\n')
    reportWindow = [...head, ...records.map(item => '\n' + (item.short_feedback || item.feedback))].join('\n')
    $('windowReport').hidden = !records.some(item => item.short_feedback)
    setReportFormat(false)
    statusReport(data.demo ? '模拟数据 · 仅供预览' : '快照已固定，刷新不影响本次导出')
  }
  async function loadReport(debounce = false) {
    clearTimeout(reportTimer)
    const id = ++reportVersion
    reportRows = []
    $('windowReport').hidden = true
    $('feedbackText').value = ''
    $('scoreboard').replaceChildren()
    statusReport('正在生成…')
    const r = reportTarget()
    const current = (r) => {
      const latest = { ...r.latest }
      for (const [k, points] of Object.entries(r.curves)) {
        const end = points.at(-1)
        if (end && end[0] === latest.iteration) latest[k] = end[1]
      }
      return { r, feedback: r.feedback, short_feedback: r.short_feedback, result_row: r.result_row, latest }
    }
    if (!r || !r.series.length) return showReport((r ? [r] : reportRuns).map(current))
    const step = $('reportStep').valueAsNumber
    $('prevStep').disabled = !(step > r.series[0][0])
    $('nextStep').disabled = !(step < r.series.at(-1)[0])
    if (!r.series.some(([s]) => s === step)) return statusReport('该轮没有缓存记录，请选其他轮次')
    if (step === r.latest.iteration) return showReport([current(r)])
    if (debounce) {
      reportTimer = setTimeout(loadReport, 240)
      return
    }
    try {
      let item
      if (demoData) {
        const latest = { iteration: step }
        for (const [k, points] of Object.entries(r.curves)) latest[k] = points.find((p) => p[0] === step)?.[1]
        item = { iteration: step, latest, feedback: (await demoData.reports)[r.id][step] }
      } else {
        const res = await fetch('/api/feedback?' + new URLSearchParams({ id: r.id, step }), {
          cache: 'no-store',
          signal: AbortSignal.timeout(12000),
        })
        if (!res.ok)
          throw Error(
            res.status === 404 ? '该轮已不在缓存，请重新打开导出窗口' : '读取失败 · HTTP ' + res.status,
          )
        item = await res.json()
      }
      if (id !== reportVersion) return
      if (item.iteration !== step || !item.feedback) throw Error('未找到该轮数据')
      showReport([{ r, ...item }])
    } catch (e) {
      if (id === reportVersion) statusReport(e.message)
    }
  }
  function moveStep(dir) {
    const r = reportTarget(),
      n = $('reportStep').valueAsNumber
    const step = dir < 0 ? r.series.findLast(([s]) => s < n) : r.series.find(([s]) => s > n)
    if (step) setTarget(step[0])
  }
  $('prevStep').onclick = () => moveStep(-1)
  $('nextStep').onclick = () => moveStep(1)
  $('lastStep').onclick = () => setTarget()
  $('reportRun').onchange = () => setTarget()
  $('reportStep').oninput = () => loadReport(true)
  $('feedbackDialog').onclose = () => {
    exportRequest?.abort()
    exportRequest = null
    exportSummary = ''
    exportWarnings = []
    exportNotice('')
    $('exportAll').disabled = false
    $('feedbackTitle').textContent = '训练进度和效果'
    clearTimeout(reportTimer)
    reportVersion++
    reportRuns = []
    reportRows = []
  }
  $('exportAll').onclick = exportAll
  $('exportBatch').onclick = () => openReport(visible, undefined, '', '全部筛选结果')
  $('copyWindow').onclick = () => {
    const students = visible.filter(r => r.short_feedback)
    if (!students.length) return
    openReport(students, undefined, '', '筛选中的学生')
    setReportFormat(true)
    $('copyReport').click()
  }
  $('exportFeedback').onclick = () => openReport(selected)
  $('copyReport').onclick = async () => {
    const field = $('feedbackText'),
      id = reportVersion
    try {
      await navigator.clipboard.writeText(field.value)
      if (id === reportVersion) statusReport('已复制，可直接粘贴')
    } catch {
      if (id !== reportVersion) return
      field.focus()
      field.select()
      let ok = false
      try {
        ok = document.execCommand('copy')
      } catch {}
      statusReport(ok ? '已复制，可直接粘贴' : '已选中文本，请手动复制')
    }
  }
  function downloadReport(text, mime, filename) {
    const blob = new Blob(['\ufeff', text], { type: mime + ';charset=utf-8' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = filename
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 30000)
  }
  $('saveReport').onclick = () => {
    const suffix = reportTarget() ? reportTarget().id + '-' + $('reportStep').value : 'compare-' + reportRuns.length
    downloadReport($('feedbackText').value, 'text/plain', 'Toy-feedback-' + suffix + '.txt')
  }
  function csvCell(value) {
    if (num(value)) return String(value)
    if (typeof value !== 'string') return ''
    // Quoting alone does not prevent formulas in spreadsheet applications.
    const text = /^[\s\u0000-\u001f]*[=+@\-＝＋＠－]/u.test(value) ? "'" + value : value
    return '"' + text.replaceAll('"', '""') + '"'
  }
  $('saveCsv').onclick = () => {
    const keys = [...new Set(reportRows.flatMap((row) => Object.keys(row)))]
    if (exportWarnings.length) keys.push('采集提示')
    const rows = [
      ['导出时间(北京)', '数据来源', ...keys],
      ...reportRows.map((row) => [reportStamp, data.demo ? '模拟' : '训练日志', ...keys.map((k) => k === '采集提示' ? exportWarnings.join(' / ') : row[k])]),
    ]
    const csv = rows.map((values) => values.map(csvCell).join(',')).join('\r\n') + '\r\n'
    const name = 'Toy-results-' + reportStamp.replace(/\D/g, '') + '-' + reportRows.length + '.csv'
    downloadReport(csv, 'text/csv', name)
  }
  for (const button of document.querySelectorAll('[data-close]'))
    button.onclick = () => button.closest('dialog').close()

  function clearFilters() {
    $('machine').value = $('status').value = $('search').value = ''
  }
  $('scopes').onclick = (e) => {
    const next = e.target.closest('[data-scope]')?.dataset.scope
    if (!next || next === scope) return
    scope = next
    onlyPicks = false
    custom = ''
    layout = 'split'
    clearFilters()
    for (const el of $('scopes').children) el.setAttribute('aria-pressed', String(el.dataset.scope === scope))
    if (data) {
      data = { ...data, runs: [] }
      render()
      $('empty').textContent = '正在读取…'
    }
    reload()
  }
  $('trendTabs').onclick = (e) => {
    const key = e.target.dataset.trend
    if (!key) return
    trendMetric = key
    trend()
  }
  $('trendScope').onclick = () => {
    onlyPicks = !onlyPicks
    trend()
  }
  $('filterBtn').onclick = () => {
    $('filters').hidden = !$('filters').hidden
    $('filterBtn').setAttribute('aria-expanded', String(!$('filters').hidden))
  }
  $('reset').onclick = () => {
    clearFilters()
    render()
  }
  $('compareAll').onclick = () => pick(visible.map((r) => r.id))
  $('clear').onclick = () => pick([])
  $('layout').onclick = (e) => {
    if (e.target.dataset.layout) {
      layout = e.target.dataset.layout
      render()
    }
  }
  $('deck').onchange = (e) => toggle(e.target.closest('.job').dataset.id, e.target.checked)
  $('viewSwitch').onclick = (e) => {
    const mode = e.target.closest('button')?.dataset.view
    if (!mode) return
    for (const b of $('viewSwitch').children) b.setAttribute('aria-pressed', String(b.dataset.view === mode))
    $('deck').hidden = mode !== 'cards'
    $('list').hidden = mode !== 'list'
  }
  $('selectAll').onchange = (e) => pick(e.target.checked ? visible.map((r) => r.id) : [])
  $('runs').onclick = (e) => {
    const id = e.target.closest('tr')?.dataset.run
    if (!id) return
    if (e.target.matches('input')) toggle(id, e.target.checked)
    else {
      solo(id)
    }
  }
  $('choose').onchange = (e) => {
    chosen = e.target.value
    render()
  }
  $('pause').onclick = () => {
    paused = !paused
    $('pause').setAttribute('aria-pressed', String(paused))
    clearTimeout(timer)
    if (paused) serial++
    $('pause').textContent = paused ? '继续刷新' : '暂停刷新'
    $('connection').textContent = paused ? '刷新已暂停' : '正在刷新'
    if (!paused) reload()
  }
  $('reload').onclick = () => reload()
  $('metric').onchange = (e) => {
    custom = e.target.value
    reload()
  }
  $('machine').onchange = $('status').onchange = $('search').oninput = render
  $('range').onchange = $('align').onchange = draw
  function panel(id, k) {
    for (const v of ['verify', 'devices', 'zoom']) $(v).hidden = id !== v
    $('panelTitle').textContent = {
      verify: '卡号核验',
      devices: '全部设备',
      zoom: '曲线详情',
    }[id]
    expanded = k || ''
    $('pop').showModal()
    if (expanded) chart($('zoom'), expanded, true)
  }
  $('dismiss').onclick = () => $('pop').close()
  $('pop').onclose = () => {
    expanded = ''
    $('zoom').replaceChildren()
  }
  document.addEventListener('click', (e) => {
    const b = e.target.closest('button')
    if (!b) return
    const d = b.dataset
    if (d.report) {
      const r = visible.find((item) => item.id === d.report)
      if (r) openReport([r])
    }
    if (d.solo) solo(d.solo)
    if (d.drop) toggle(d.drop, false)
    if (d.open) {
      $('pop').close()
      solo(d.open)
    }
    if (d.panel) panel(d.panel)
    if (d.zoom) panel('zoom', d.zoom)
    if (b.id === 'diagnose') $('inspector').scrollIntoView({ block: 'center' })
  })
  let resize
  window.addEventListener('resize', () => {
    if (data) {
      cancelAnimationFrame(resize)
      resize = requestAnimationFrame(draw)
    }
  })
  if (demoData) for (const k of ['pause', 'reload', 'download']) $(k).hidden = true
  reload()
})()
