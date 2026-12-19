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
  const metrics = {
    reward: '仿真奖励',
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
    field_target_error_cm: '落点误差 / cm',
    field_precise_rate: '精准落足率',
    net_forward_mps: '净前进速度 / m/s',
    stance_slip_mps: '支撑滑移 / m/s',
    front_width_p95_cm: '前肢宽度 P95 / cm',
    rear_width_p95_cm: '后肢宽度 P95 / cm',
    wm_loss: '世界模型损失',
    wm_dyn: 'WM 动力学损失',
    fpm_xy_error_m: '落脚预测误差 / m',
    wheel_force_error_n: '轮端力误差 / N',
    wheel_speed_mae_rad_s: '轮速误差 / rad·s⁻¹',
    risk_brier: '风险 Brier 分数',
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
  const selection = new Set(),
    colorMap = new Map()
  let data,
    visible = [],
    chosen = '',
    paused = false,
    timer,
    serial = 0
  const demoData = window.toyPreview
  const col = (r) => colorMap.get(r.id),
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
      ? (r.state === 'live' ? '' : '上次 ') + ids(r.allocation.observed)
      : r.allocation.expected.length
        ? '计划 ' + ids(r.allocation.expected)
        : '未识别'
  const grade = (r) => (r.state === 'live' ? (r.sharing.length ? 'shared' : r.allocation.status) : 'history')
  const chip = (r) =>
    `<span title="${esc(r.state === 'live' ? r.allocation.message : labels[r.state])}" class="grade ${grade(r)}">${grade(r) === 'history' ? labels[r.state] : statusNames[grade(r)]}</span>`
  function device(r) {
    const obs = r.allocation.observed,
      h = data.hosts.find((x) => x.name === r.host)
    return r.state === 'live' && h?.online && obs.length === 1 ? h.gpus.find((g) => g.id === obs[0]) : null
  }
  function reading(label, value, share) {
    return `<span class="readout">${label} <b>${value}</b><span class="loadbar"><i style="width:${num(share) ? Math.max(0, Math.min(100, share)) : 0}%"></i></span></span>`
  }
  function card(r) {
    const a = r.allocation,
      x = r.latest,
      g = device(r),
      strict = r.course === '严格'
    const n = strict ? x.strict_episodes : x.block_episodes
    const reach = n === 0 ? '待回合' : pct(strict ? x.strict_success_rate : x.block_goal_rate)
    const clean =
      !strict && n > 0 && num(x.block_clean_goal_rate) ? ' · 无碰 ' + pct(x.block_clean_goal_rate) : ''
    const mem = num(g?.memory_used)
      ? fmt(g.memory_used / 1024, 1) +
        (num(g.memory_total) ? ' / ' + fmt(g.memory_total / 1024, 1) : '') +
        ' GiB'
      : '—'
    const line1 = r.sharing.length
      ? '同卡存在其他监测任务'
      : a.status === 'mismatch'
        ? '计划 ' + ids(a.expected) + ' · 实测 ' + ids(a.observed)
        : a.status === 'ambiguous'
          ? '请检查重叠的目录规则'
          : a.status === 'manual'
            ? '尚无进程证据'
            : a.status === 'unknown'
              ? '尚未匹配到物理卡'
              : r.graph === '已回退'
                ? 'CUDA 图已回退'
                : (num(g?.temperature) ? fmt(g.temperature) + '°C · ' : '') +
                  (a.observed.length > 1 ? '多卡任务' : r.graph === '连续回放' ? 'CUDA 图回放' : r.phase)
    const trouble =
      r.state === 'live' &&
      (r.sharing.length ||
        ['mismatch', 'ambiguous', 'manual', 'unknown'].includes(a.status) ||
        r.graph === '已回退')
    const metric = metrics[data.metric] || data.metric
    const raw = r.series.at(-1)?.[1]
    const metricVal = /_rate$|_share$|gait_agreement$/.test(data.metric)
      ? pct(raw)
      : fmt(raw, data.metric === 'steps_per_s' ? 0 : 3)
    return `<article class="job${r.id === chosen ? ' current' : ''}" style="--accent:${col(r)}" data-id="${r.id}">
      <div class="rack"><span title="${esc(r.host)}">${esc(r.host)}</span> <b>${gpu(r)}</b>${chip(r)}</div>
      <button class="jobtitle" title="${esc(r.path)}" data-open="${r.id}">${key(r)}<span>${esc(r.name)}</span><span aria-hidden="true">↗</span></button>
      <div class="measure"><span><strong>${fmt(x.iteration)}</strong> 轮<small>${fmt(r.sps)} 步/秒</small></span>
        <span class="trace" title="${esc(metric)} · ${metricVal}">${spark(r)}<small>${esc(metric)} ${metricVal}</small></span>
      </div>
      <div class="course"><span>${r.course === '—' ? esc(r.input) : esc(r.course) + ' · ' + fmt(x.toys) + ' 玩具'}</span><b>${r.course === '—' ? esc(r.phase) : '到达 ' + reach + clean}</b></div>
      <div class="hardware" title="${esc(g?.name || '暂无单卡实测值')} · 整卡占用">
      ${reading('GPU', unit(g?.util, '%'), g?.util)}
      ${reading('显存', mem, num(g?.memory_used) && g.memory_total > 0 ? (100 * g.memory_used) / g.memory_total : null)}
      </div>
      <div class="checkrow"><span class="${trouble ? 'bad' : ''}" title="${esc(a.message)}">${esc(r.state === 'live' ? line1 : labels[r.state] + ' · ' + age(r.updated ? Math.max(0, data.now - r.updated) : null))}</span>
      <label><input type="checkbox" aria-label="对比 ${esc(title(r))}" ${!selection.has(r.id) ? 'checked' : ''}> 对比</label></div>
    </article>`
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
  function tiles() {
    const pending = visible.filter(unresolved).length
    $('unverified').hidden = !pending
    $('unverified').textContent = pending
    $('deck').innerHTML = visible.map(card).join('')
    $('verify').innerHTML = visible.length
      ? `<div class="proofnote">卡号按服务器区分。匹配进程 PID 和输出目录后，才会将实际卡号与计划比较。<b>${visible.filter((r) => grade(r) === 'verified').length} 个任务已核验</b></div>` +
        visible.map(verification).join('')
      : ''
    const quick = ['reward', 'steps_per_s', 'toys', 'wm_loss'].filter((k) => data.metrics.includes(k))
    $('quick').innerHTML = quick
      .map(
        (k) =>
          `<button data-metric="${k}" aria-pressed="${data.metric === k}">${esc({ reward: '奖励', steps_per_s: '吞吐', toys: '课程', wm_loss: 'WM 损失' }[k])}</button>`,
      )
      .join('')
    $('compareAll').textContent = visible.some((r) => selection.has(r.id)) ? '全选对比' : '取消全选'
    $('compareAll').disabled = !visible.length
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
    return '<span class="badge ' + r.state + '"><i class="dot"></i>' + labels[r.state] + '</span>'
  }
  const statIcon = [
    'M4 6h16v6H4zM4 15h16v6H4zM7 9h1m-1 9h1',
    'M5 5h14v14H5zM9 9h6v6H9zM9 5V2m6 3V2M9 22v-3m6 3v-3M5 9H2m3 6H2m20-6h-3m3 6h-3',
    'M2 13h5l3-9 4 16 3-9 2 2h3',
    'M12 3 2 20h20zM12 9v5m0 2v1',
  ]
  function kpi(i, label, value, hint, bad = false) {
    return (
      '<div><svg viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="1.75" stroke-linejoin="round"><path d="' +
      statIcon[i] +
      '"/></svg><b>' +
      label +
      '</b><strong class="' +
      (bad ? 'bad' : '') +
      '">' +
      value +
      '</strong><small>' +
      hint +
      '</small></div>'
    )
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
    $('problems').innerHTML = issues.map((t) => '<div>' + t + '</div>').join('')
    $('hosts').innerHTML = devices.join('')
  }
  function table() {
    const active = visible.filter((r) => r.state === 'live'),
      speeds = active.filter((r) => num(r.sps))
    const cards = new Set(
      active.flatMap((r) =>
        r.allocation.observed.map(
          (g) =>
            data.hosts.find((h) => h.name === r.host)?.gpus.find((x) => x.id === g)?.device_id ||
            r.machine_id + '\0' + g,
        ),
      ),
    )
    const alarms = visible.filter(attention).length
    const h = data.hosts.filter((h) => !$('machine').value || h.name === $('machine').value)
    const offline = h.filter((v) => v.online === false).length
    $('totals').innerHTML =
      kpi(
        0,
        '近期更新任务',
        active.length + ' <i>/ ' + visible.length + '</i>',
        data.demo
          ? '模拟 ' + h.length + ' 台机器'
          : h.filter((x) => x.online).length + ' / ' + h.length + ' 个来源连接正常',
      ) +
      kpi(
        1,
        '实测物理卡',
        cards.size + ' <i>张</i>',
        '计划相符 ' +
          active.filter((r) => grade(r) === 'verified').length +
          ' / ' +
          active.length +
          ' 个任务',
      ) +
      kpi(
        2,
        '总吞吐 · 步/秒',
        speeds.length ? fmt(speeds.reduce((s, r) => s + r.sps, 0)) : '—',
        '汇总 ' + speeds.length + ' 个近期任务的中位数',
      ) +
      kpi(
        3,
        '需关注任务',
        alarms + ' <i>个</i>',
        offline ? '另有 ' + offline + ' 个来源离线' : '含卡号冲突、图回退和日志滞后',
        alarms > 0 || offline > 0,
      )
    $('count').textContent = visible.length
    $('runs').innerHTML = visible
      .map((r) => {
        const x = r.latest,
          strict = r.course === '严格',
          n = strict ? x.strict_episodes : x.block_episodes
        const rate = strict ? x.strict_success_rate : x.block_goal_rate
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
        const completion = n === 0 ? '待回合' : pct(rate)
        return (
          '<tr data-run="' +
          r.id +
          '" class="' +
          (r.id === chosen ? 'selected' : '') +
          '">' +
          '<td><input type="checkbox" aria-label="对比 ' +
          esc(title(r)) +
          '" ' +
          (!selection.has(r.id) ? 'checked' : '') +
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
    $('selectAll').indeterminate =
      visible.some((r) => selection.has(r.id)) && visible.some((r) => !selection.has(r.id))
    $('selectAll').checked = visible.length > 0 && visible.every((r) => !selection.has(r.id))
    $('empty').hidden = visible.length > 0
    $('empty').textContent = data.runs.length
      ? '没有匹配的任务，请调整筛选条件。'
      : '没有读到任务。请检查训练根目录，或确认 metrics.jsonl 和 events.out.tfevents.* 文件已生成。'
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
    const a = r.series.slice(-64),
      v = a.map((p) => p[1]).filter(num)
    if (!v.length) return '—'
    const min = Math.min(...v),
      max = Math.max(...v)
    return (
      '<svg class="spark" viewBox="0 0 90 33" aria-label="所选指标走势">' +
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
  function draw() {
    const plot = $('plot'),
      align = $('align').checked,
      n = +$('range').value,
      active = visible.filter((r) => !selection.has(r.id))
    const metric = data.metric,
      percent = /_rate$|_share$|gait_agreement$/.test(metric)
    const unitName = metrics[metric] || metric
    $('trend').textContent = '走势'
    $('trend').title = unitName
    $('units').textContent = unitName + ' · ' + (align ? '相对末轮' : '训练轮次')
    $('legend').innerHTML = active
      .map(
        (r) =>
          '<button class="key" data-id="' +
          r.id +
          '" title="' +
          esc(title(r)) +
          '">' +
          key(r) +
          esc(r.host) +
          ' / ' +
          (r.gpu.length
            ? gpu(r) +
              (active.some((o) => o.id !== r.id && o.host === r.host && gpu(o) === gpu(r))
                ? ' · ' + esc(r.name)
                : '')
            : esc(r.name)) +
          '</button>',
      )
      .join('')
    let low = Infinity,
      high = -Infinity,
      x0 = Infinity,
      x1 = -Infinity
    const curves = active.map((r) => {
      const last = r.series.at(-1)?.[0] || 0
      const a = r.series.slice(-n).map(([x, y]) => [align ? x - last : x, y])
      for (const [x, y] of a)
        if (num(y)) {
          low = Math.min(low, y)
          high = Math.max(high, y)
          x0 = Math.min(x0, x)
          x1 = Math.max(x1, x)
        }
      return { r, a, last }
    })
    plot.onpointermove = plot.onpointerleave = null
    if (!Number.isFinite(low)) {
      plot.innerHTML =
        '<div class="empty">' + (active.length ? '所选任务暂无这个指标。' : '勾选任务即可对比。') + '</div>'
      return
    }
    const W = Math.max(290, plot.clientWidth),
      H = W < 460 ? 204 : 233,
      L = W < 460 ? 55 : 72,
      R = W - 26
    const pad = (high - low || Math.abs(low) || 1) * 0.12
    low -= pad
    high += pad
    const X = (x) => (x1 === x0 ? (L + R) / 2 : L + ((x - x0) / (x1 - x0)) * (R - L)),
      Y = (y) => 10 + ((high - y) / (high - low)) * (H - 43)
    const tick = (y) =>
      percent
        ? pct(y)
        : Math.abs(y) > 1e6 || (Math.abs(y) < 1e-3 && y !== 0)
          ? y.toExponential(1)
          : fmt(y, Math.abs(y) > 100 ? 0 : 3)
    let svg =
      '<svg viewBox="0 0 ' +
      W +
      ' ' +
      H +
      '" font-size="11" fill="#687a94" role="img" aria-label="各轮指标走势">'
    for (let i = 0; i <= 4; i++) {
      const y = low + ((high - low) * i) / 4,
        t = Y(y)
      svg +=
        '<path d="M' +
        L +
        ' ' +
        t +
        'H' +
        R +
        '" stroke="#e6ebf3"/><text x="' +
        (L - 9) +
        '" y="' +
        (t + 4) +
        '" text-anchor="end">' +
        tick(y) +
        '</text>'
    }
    const ticks = W < 460 ? 3 : 5
    for (const x of new Set(
      Array.from({ length: ticks + 1 }, (_, i) => Math.round(x0 + ((x1 - x0) * i) / ticks)),
    ))
      svg += '<text x="' + X(x) + '" y="' + (H - 8) + '" text-anchor="middle">' + x + '</text>'
    for (const { r, a } of curves) svg += line(a, X, Y, col(r))
    plot.innerHTML =
      svg + '<path id="marker" stroke="#94a3c2" stroke-dasharray="4 3"/></svg><div id="tip" hidden></div>'
    const tip = $('tip'),
      marker = $('marker')
    plot.onpointermove = (e) => {
      const pos = e.clientX - plot.getBoundingClientRect().left
      const x = Math.round(x0 + Math.min(1, Math.max(0, (pos - L) / (R - L))) * (x1 - x0))
      const rows = []
      for (const { r, a, last } of curves) {
        const p = a.find((p) => p[0] === x)
        if (p && num(p[1]))
          rows.push(key(r) + esc(r.name) + ' · ' + (align ? last + x : x) + ' 轮 · ' + tick(p[1]))
      }
      tip.hidden = !rows.length
      tip.innerHTML = rows.join('<br>')
      tip.style.left =
        Math.max(0, Math.min(W - tip.offsetWidth, pos > W / 2 ? pos - tip.offsetWidth - 10 : pos + 10)) + 'px'
      marker.setAttribute('d', 'M' + X(x) + ' 10V' + (H - 32))
    }
    plot.onpointerleave = () => {
      tip.hidden = true
      marker.removeAttribute('d')
    }
  }
  function stats(pairs) {
    return (
      '<dl>' +
      pairs.map(([k, v]) => '<div><dt>' + esc(k) + '</dt><dd>' + esc(v) + '</dd></div>').join('') +
      '</dl>'
    )
  }
  function insight() {
    const r = visible.find((r) => r.id === chosen)
    const open = $('detail').querySelector('details[open]') && $('detail').dataset.id === chosen
    $('detail').dataset.id = chosen
    if (!r) {
      $('detail').innerHTML = '<p>暂无可选任务。</p>'
      return
    }
    const x = r.latest,
      w = r.window,
      t = r.timings,
      strict = r.course === '严格'
    const a = x.block_episodes || x.strict_episodes,
      stale = r.state !== 'live' && r.state !== 'finished'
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
      '><summary>分段耗时、步态与数据来源</summary>' +
      history +
      stats(times) +
      '<p>' +
      esc(r.path) +
      '</p><p>数据源 ' +
      esc(r.input) +
      ' · ' +
      (r.via ? esc(r.allocation.message) + '映射' : '未匹配物理卡') +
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
        (!host || r.host === host) &&
        (!filter ||
          (filter === 'attention'
            ? attention(r)
            : filter === 'binding'
              ? unresolved(r)
              : r.state === filter)) &&
        (
          title(r) +
          ' ' +
          r.path +
          ' ' +
          r.pids.map((p) => 'PID ' + p).join(' ') +
          ' ' +
          ids(r.allocation.expected)
        )
          .toLowerCase()
          .includes(query),
    )
    if (!visible.some((r) => r.id === chosen)) chosen = visible[0]?.id || ''
    options(
      'choose',
      visible.map((r) => [r.id, title(r)]),
      chosen,
    )
    tiles()
    table()
    draw()
    insight()
    $('notes').innerHTML = visible
      .map(
        (r) =>
          '<div><b>' +
          key(r) +
          esc(r.name) +
          '<small>' +
          esc(r.host) +
          ' · ' +
          gpu(r) +
          ' · ' +
          labels[r.state] +
          '</small></b><p>' +
          esc(r.summary) +
          (r.alerts.length ? '<small class="bad">' + esc(r.alerts.join(' · ')) + '</small>' : '') +
          '</p></div>',
      )
      .join('')
  }
  function update(s) {
    data = s
    for (const r of s.runs) if (!colorMap.has(r.id)) colorMap.set(r.id, colors[colorMap.size % colors.length])
    const hostOrder = new Map(s.hosts.map((h, i) => [h.name, i]))
    const priority = { live: 0, waiting: 1, error: 2, stale: 3, offline: 4, finished: 5 }
    s.runs.sort(
      (a, b) =>
        priority[a.state] - priority[b.state] ||
        hostOrder.get(a.host) - hostOrder.get(b.host) ||
        (a.gpu[0] ?? 999) - (b.gpu[0] ?? 999) ||
        b.updated - a.updated,
    )
    $('demo').hidden = !s.demo
    $('stamp').textContent =
      (s.demo
        ? '仅供预览 · 未连接训练机'
        : (s.mirror ? '本机已启用 TensorBoard 镜像' : '只读采集') + ' · 每 ' + s.interval + ' 秒轮询') +
      ' · ' +
      time(s.now) +
      ' · 每任务最近 ' +
      s.tail +
      ' 条'
    $('connection').className = 'ok'
    $('connection').textContent = paused ? '页面已暂停' : s.demo ? '演示模式' : '监测页已连接'
    options('machine', [['', '全部服务器'], ...s.hosts.map((h) => [h.name, h.name])], $('machine').value)
    const m = [
      ...new Set([...Object.keys(metrics).filter((k) => s.metrics.includes(k)), s.metric, ...s.metrics]),
    ]
    options(
      'metric',
      m.map((k) => [k, Object.hasOwn(metrics, k) ? metrics[k] : k]),
      s.metric,
    )
    hosts()
    render()
  }
  async function reload(metric = $('metric').value) {
    const req = ++serial
    clearTimeout(timer)
    try {
      if (demoData) {
        const state = JSON.parse(JSON.stringify(demoData.base))
        if (demoData.series[metric]) {
          state.metric = metric
          state.runs.forEach((r, i) => (r.series = demoData.series[metric][i]))
        }
        update(state)
        return
      }
      const res = await fetch('/api/state?metric=' + encodeURIComponent(metric), {
        cache: 'no-store',
        signal: AbortSignal.timeout(15000),
      })
      if (!res.ok) throw Error('HTTP ' + res.status)
      const s = await res.json()
      if (req === serial) update(s)
    } catch (e) {
      if (req !== serial) return
      $('connection').textContent = '连接中断'
      $('connection').className = 'bad'
      $('problems').innerHTML =
        '<div>暂时无法连接监测服务。以下为上一次快照，请检查本机监测进程。' + esc(e.message) + '</div>'
    } finally {
      if (!paused && !demoData && req === serial)
        timer = setTimeout(
          () => reload(),
          data?.hosts.some((h) => h.online === null) ? 1500 : (data?.interval || 10) * 1000,
        )
    }
  }
  $('mode').onclick = (e) => {
    const btn = e.target.closest('[data-view]')
    if (!btn) return
    for (const b of $('mode').querySelectorAll('button')) {
      b.setAttribute('aria-pressed', String(b === btn))
      $(b.dataset.view).hidden = b !== btn
    }
  }
  $('taskarea').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-open]'),
      job = e.target.closest('.job')
    if (!btn && (!job || e.target.closest('label'))) return
    chosen = btn?.dataset.open || job.dataset.id
    render()
    if (btn) $('detail').closest('.panel').scrollIntoView({ block: 'nearest' })
  })
  $('deck').onchange = (e) => {
    const id = e.target.closest('.job').dataset.id
    if (e.target.checked) selection.delete(id)
    else selection.add(id)
    render()
  }
  $('quick').onclick = (e) => {
    if (e.target.dataset.metric) reload(e.target.dataset.metric)
  }
  $('compareAll').onclick = () => {
    const all = visible.some((r) => selection.has(r.id))
    for (const r of visible) all ? selection.delete(r.id) : selection.add(r.id)
    render()
  }
  $('runs').onclick = (e) => {
    const tr = e.target.closest('tr')
    if (!tr) return
    const id = tr.dataset.run
    if (e.target.matches('input')) {
      if (e.target.checked) selection.delete(id)
      else selection.add(id)
    } else chosen = id
    render()
  }
  $('selectAll').onchange = (e) => {
    for (const r of visible) e.target.checked ? selection.delete(r.id) : selection.add(r.id)
    render()
  }
  $('legend').onclick = (e) => {
    const btn = e.target.closest('button')
    if (btn) {
      chosen = btn.dataset.id
      render()
    }
  }
  $('choose').onchange = (e) => {
    chosen = e.target.value
    render()
  }
  $('pause').onclick = () => {
    paused = !paused
    clearTimeout(timer)
    $('pause').textContent = paused ? '继续刷新' : '暂停刷新'
    $('connection').textContent = paused ? '页面已暂停' : '正在刷新'
    if (!paused) reload()
  }
  $('reload').onclick = () => reload()
  $('metric').onchange = () => reload()
  $('machine').onchange = $('status').onchange = $('search').oninput = render
  $('range').onchange = $('align').onchange = draw
  window.addEventListener('resize', () => {
    if (data) draw()
  })
  if (demoData) {
    for (const k of ['pause', 'reload', 'download']) $(k).style.display = 'none'
  }
  reload()
})()
