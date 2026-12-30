"""Read-only K training health check. Run on metrics.jsonl files or run directories."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .iteration_profile import _backwards
else:  # python tools/k_training_check.py ...
    from iteration_profile import _backwards


def read(path, last=100):
    """Keep the latest lineage after checkpoint rewinds. The last gate may be older."""
    rows, gate, previous = [], None, None
    with path.open("rb") as f:
        for index, line in enumerate(_backwards(f)):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if index == 0:  # unfinished tail
                    continue
                raise ValueError(f"{path}: malformed JSONL record") from None
            if not row.get("k_inputs") and row.get("mixed_variant") != "K":
                break
            step = row["iteration"]
            if previous is not None and step >= previous:
                continue  # obsolete suffix from before the restart
            previous = step
            if len(rows) < last:
                if "lead80_base_rate" not in row and row.get("lead80_samples") and "lead80_positives" in row:
                    row["lead80_base_rate"] = row["lead80_positives"] / row["lead80_samples"]
                rows.append(row)
            if gate is None and row.get("motion_decision") not in (None, "collect"):
                gate = row
            if step <= 1 or (len(rows) == last and (gate or "motion_decision" not in row)):
                break
    return rows[::-1], gate


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def ratio(a, b):
    return pct(a / b if b else None)


def warnings(rows):
    # Recompute from matching cohorts. Older logs may lack the lower cutoffs.
    counts = {}
    for r in rows:
        n, pos = r.get("lead80_samples"), r.get("lead80_positives")
        if n is None or pos is None:
            continue
        for prefix, threshold in (("lead80_", r.get("lead80_threshold")),
                                  ("lead80_p01_", .01), ("lead80_p02_", .02)):
            tp, fp = r.get(prefix + "tp"), r.get(prefix + "fp")
            if tp is None or fp is None:
                continue
            if not (0 <= tp <= pos and 0 <= fp <= n - pos):
                raise ValueError(f"Invalid {prefix}counts at #{r['iteration']}")
            key = (prefix, threshold)
            totals = counts.get(key, (0, 0, 0, 0, 0))
            counts[key] = tuple(a + b for a, b in zip(totals, (1, tp, pos, fp, n - pos)))
    return counts


FOOT_RANK = "foot_toy_200ms_v1"


def foot_rank_report(rows, title):
    """Count paired outcomes and deterministic foot-ticks on their own reported rows."""
    def coverage(n):
        return f"（记录 {n}/{len(rows)} 轮）" if n < len(rows) else ""

    def fraction(prefix, num, den):
        good, total, n = 0., 0., 0
        for row in rows:
            a, b = row.get(prefix + num), row.get(prefix + den)
            if a is None or b is None:
                continue
            if not (math.isfinite(b) and 0 <= a <= b):
                raise ValueError(f"Invalid {prefix}{num}/{den} counts at #{row['iteration']}")
            good, total, n = good + a, total + b, n + 1
        if not n:
            return "—"
        # An equal-logit pair earns half credit. Keep it when summing across iterations.
        return f"{good:.15g}/{total:.15g} {ratio(good, total)}{coverage(n)}"

    veto = [r["v5_veto_pairs"] for r in rows if r.get("v5_veto_pairs") is not None]
    if not all(math.isfinite(n) and n >= 0 for n in veto):
        raise ValueError("Invalid V5 veto counts")
    filtered = f"{sum(veto):.15g}{coverage(len(veto))}" if veto else "—"
    print(f"      V5 {title}  {len(rows)} 轮  足端排序过滤对数 {filtered}")
    replay = [(r["action_v5_foot_mae_rad"], r["action_probe_steps"]) for r in rows
              if r.get("action_v5_foot_mae_rad") is not None and r.get("action_probe_steps")]
    steps = sum(n for _, n in replay)
    sensitivity = "—"
    if steps:
        mae = sum(value * n for value, n in replay) / steps
        sensitivity = f"{mae:.5g}（{steps:.15g} 步）{coverage(len(replay))}"
    print(f"        同状态回放  仅置中轨迹足端概率  关节 MAE rad {sensitivity}  只反映动作变化")
    for leg in ("fl", "fr", "rl", "rr"):
        key = f"v5_{leg}_"
        print(f"        {leg.upper()}  足端排序正确/有效对 {fraction(key, 'correct', 'pairs')}  "
              f"确定性学生碰玩具步/有效步 {fraction(key, 'hit_steps', 'steps')}  "
              f"重碰步/有效步 {fraction(key, 'hard_steps', 'steps')}")


def foot_gate_report(last):
    """The prior window is shared across curriculum bands. Never add successive snapshots."""
    def score(leg):
        n = last.get(f"v5_{leg}_prior_groups")
        order = last.get(f"v5_{leg}_prior_order") if n else None
        return f"{leg.upper()} {n if n is not None else '—'}/{pct(order)}"

    ready = {True: "通过", False: "未通过", None: "—"}[last.get("v4_ready")]
    print(f"      V5 最新门控 #{last['iteration']}  {ready}  前窗各足有效起点/排序命中率  "
          + "  ".join(score(leg) for leg in ("fl", "fr", "rl", "rr")))


def multistep_report(rows):
    if any("multi_pretrain" in r for r in rows):
        print(f"  多步头累计更新  确定性预热 {rows[-1].get('multi_pretrain_updates', '—')}  "
              f"动作探索 {rows[-1].get('action_risk_updates', '—')}")
    groups = {}
    for r in rows:
        path = r.get("landing_memory") in ("candidate_transformer_v2", "trajectory_transformer_v3", "trajectory_transformer_v4")
        if path or "multi_pretrain" in r:
            key = tuple(r.get(k) for k in ("toys", "dr_physics_full_target", "dr_vision_heavy_target",
                                            "multi_pretrain", "action_risk_guided", "landing_memory", "v5_foot_rank"))
            groups.setdefault(key, []).append(r)
    v5 = [r for r in rows if r.get("v5_foot_rank") == FOOT_RANK]
    if v5:
        foot_gate_report(v5[-1])
    if v5 and sum(k[-1] == FOOT_RANK for k in groups) > 1:
        foot_rank_report(v5, "跨档合计")
    for (toys, physics, vision, warm, guided, memory, rank), group in groups.items():
        trajectory = memory in ("trajectory_transformer_v3", "trajectory_transformer_v4")
        path = trajectory or memory == "candidate_transformer_v2"
        name = "配对轨迹" if path else ("预热" if warm else ("探索与引导" if guided else "探索"))
        fit = "fork_groups" if path else ("multi_pretrain_samples" if warm else "action_risk_samples")

        def mean(key, weight=fit):
            pairs = [(r[key], r[weight]) for r in group if r.get(weight) and r.get(key) is not None]
            n = sum(w for _, w in pairs)
            return f"{sum(v*w for v,w in pairs)/n:.5g}" if n else "—"

        print(f"    {name}  {toys} 玩具  物理/视觉目标 {pct(physics)}/{pct(vision)}  "
              f"有效起点 {sum(r.get(fit, 0) for r in group)}")
        if not path:
            print(f"      命令/跟踪误差/合成关节 MAE rad  {mean('multi_plan_mae_rad')} / "
                  f"{mean('multi_error_mae_rad')} / {mean('multi_measured_mae_rad')}")
        visits = "sole_field_count"
        print(f"      落足安全图  有效落点 {sum(r.get(visits, 0) for r in group)}  "
              f"踩玩具实测/预测/Brier  {mean('sole_field_actual', visits)} / "
              f"{mean('sole_field_pred', visits)} / {mean('sole_field_brier', visits)}")
        if not path:
            print(f"      200 ms 足底压玩具 >60 N 分腿平均实测/预测/Brier  {mean('multi_sole_hard_rate')} / "
                  f"{mean('multi_sole_hard_pred')} / {mean('multi_sole_hard_brier')}")
            print("      200 ms 足底压玩具 >0.5 N 各腿 实测/预测/Brier  " + "  ".join(
                leg.upper() + " " + "/".join(mean("multi_200ms_" + leg + "_" + m) for m in ("rate", "pred", "brier"))
                for leg in ("fl", "fr", "rl", "rr")))
        probe = "action_probe_steps"
        if any(r.get(probe) and "action_map_mae_rad" in r for r in group):
            print(f"      动作变化 MAE rad  安全概率置中 {mean('action_map_mae_rad', probe)}  "
                  f"仅保留最新图 {mean('action_map_history_mae_rad', probe)}")
        if path or any("parallel_footholds" in r for r in group):
            def count(key):
                return int(sum(r.get("fork_" + key, 0) for r in group))
            print(f"      并行落点  采样 {count('sampled')}  合格原轨迹 {count('eligible')}  "
                  f"保留组 {count('groups')}  多实落格组 {count('multi_cell_groups')}  "
                  f"A/A 不符 {count('aa_mismatch')}  主轨迹不符 {count('live_mismatch')}  "
                  f"IK 拒绝 {count('ik_reject')}  仿真异常臂 {count('fault_arms')}")
            print(f"      足底结果分歧组 {count('mixed_sole_groups')}  整腿结果分歧组 {count('mixed_leg_groups')}  "
                  f"仅腿碰玩具 {count('leg_only')}  未落地 {count('no_landing')}")
            for plane, title in (("sole", "足底实落格"), ("leg", "整腿路径" if path else "整腿目标格")):
                if trajectory and plane == "leg":
                    continue
                key = "fork_" + plane + "_"
                values = " / ".join(mean(key + k, key + "count") for k in ("actual", "pred", "brier"))
                print(f"      {title}  样本 {count(plane + '_count')}  玩具接触实测/预测/Brier  {values}  "
                      f"同状态可区分正负对 {count(plane + '_pairs')}  "
                      f"排序正确率 {mean(key + 'concordance', key + 'pairs')}")
            channels = "轨迹三通道" if trajectory else "整腿"
            print(f"      同状态回放  分别置中后动作 MAE rad  足底图 {mean('action_map_sole_mae_rad', probe)}  "
                  f"{channels} {mean('action_map_limb_mae_rad', probe)}")
            if not count("groups") or not count("multi_cell_groups"):
                print("      本组尚无多实落格证据，检查可用学生数、起摆、复现与求解器")
        if trajectory:
            version = "V5" if rank == FOOT_RANK else memory[-2:].upper()
            if version == "V5":
                foot_rank_report(group, "本档合计")
            if version in ("V4", "V5"):
                last = group[-1]
                betas = [r["v4_beta"] for r in group if r.get("v4_beta") is not None]
                active = f"{sum(b > 0 for b in betas)}/{len(betas)}" if betas else "—"
                print(f"      {version} {last.get('v4_bias', '—')}  #{last['iteration']}  "
                      f"β {last.get('v4_beta', '—')}  β>0 {active}  "
                      f"前窗有效布局 {last.get('v4_prior_layouts', '—')}  "
                      f"有效起点 {last.get('v4_prior_groups', '—')}  "
                      f"顺序命中 {pct(last.get('v4_prior_order'))}")
                print(f"      同状态动作 MAE rad  关闭偏置 {mean('action_v4_off_mae_rad', probe)}  "
                      f"只用首帧 {mean('action_v4_first_mae_rad', probe)}  "
                      f"打乱风险 {mean('action_v4_shuffle_mae_rad', probe)}  "
                      f"重碰前关闭偏置 {mean('action_v4_off_prehard_rad', 'action_probe_prehard_legs')}")
            foot = "200 ms 足端碰玩具" if version == "V5" else "落地踩玩具"
            for head, name in (("sole", foot), ("leg", "整腿碰玩具"), ("hard", "玩具重碰")):
                key = "traj_" + head + "_"
                values = " / ".join(mean(key + k, key + "count") for k in ("actual", "pred", "brier"))
                pairs = sum(r.get(key + "height_pairs", 0) for r in group)
                print(f"      {version} {name} 实测/预测/Brier  {values}  排序 "
                      f"{mean(key + 'concordance', key + 'pairs')}  同点不同高度 "
                      f"{mean(key + 'height_concordance', key + 'height_pairs')}（{pairs} 对）")
            direct = sum(r.get("trajectory_global_guided_samples", r.get("trajectory_guided_samples", 0))
                         for r in group)
            if version == "V3":
                print(f"      轨迹偏好引导 {direct} 条  模式 {group[-1].get('trajectory_mode', '蒸馏')}")
        if path:
            print(f"      同点双轨迹 {count('path_pairs')} 对  改变结果 {count('path_changed')}  "
                  f"抬高后避开/新增 {count('path_better')}/{count('path_worse')}  "
                  f"支撑后首次碰 {count('late_only')}  截短组 {count('censored_groups')}")
            print(f"      对原动作 {count('nominal_pairs')} 对  干预后避开/新增 "
                  f"{count('nominal_better')}/{count('nominal_worse')}  "
                  f"任一槽可读 {count('query_known')}/{count('query_total')}  "
                  f"打乱位置动作 MAE rad {mean('action_map_shuffle_mae_rad', probe)}")
            for leg in ("fl", "fr", "rl", "rr"):
                k = "read_" + leg + "_"
                print(f"      {leg.upper()} 最新槽目标命中 {count(k+'intent_hits')}/{count(k+'intent_count')}  "
                      f"实际落点被中心/邻域覆盖 {count(k+'actual_hits')}/{count(k+'patch_hits')} "
                      f"共 {count(k+'actual_count')} 次")
            continue
        if warm:
            print("      多步动作头仅学原动作轨迹，尚不能检验动作方向")
            continue
        count = "multi_contrast_samples"
        print(f"      预测对照 {sum(r.get(count, 0) for r in group)} 起点  "
              f"Brier 改善（正值更好）  零扰动 {mean('multi_base_gain', count)}  "
              f"反向 {mean('multi_mirror_gain', count)}  分腿反向 {mean('multi_leg_mirror_gain', count)}  "
              f"分腿概率绝对变化 {mean('multi_response_abs', count)}")


def report(rows, gate):
    r = rows[-1]
    if r.get("world_size", 1) > 1:
        sync = [x for x in rows if x.get("world_size") == r["world_size"] and
                x.get("gpu_ids") == r.get("gpu_ids")]

        def middle(key, fmt):
            values = [x[key] for x in sync if x.get(key) is not None]
            return format(median(values), fmt) if values else "—"

        print(f"  {r['world_size']} 卡同步  GPU {r.get('gpu_ids', '—')}  全局环境 {r.get('global_envs', '—')}  "
              f"末轮全局有效/PPO 样本 {r.get('global_valid_samples', '—')}/{r.get('global_ppo_samples', '—')}")
        print(f"  全局采样与更新步/s 中位 {middle('global_steps_per_second', '.0f')}  "
              f"从开训累计步/s {r.get('wall_steps_per_second', '—')}  "
              f"各轮最高同步耗时占比中位 {middle('max_sync_fraction', '.2%')}")
        print(f"  末轮各卡步/s {r.get('gpu_steps_per_second', '—')}  "
              f"各卡峰值显存 MiB {r.get('gpu_peak_mib', '—')}")
        if r.get("diagnostic_scope") == "local":
            print(f"  回合汇总跨卡，更新后 KL 取最差卡。风险与轨迹诊断仅来自 rank {r.get('rank', '—')}。")
    multistep_report(rows)
    end = r.get("motion_warmup_end")
    handoff = "—" if end is None else ("未交接" if not end else f"#{end}")
    if end == 500:
        handoff += "（旧版）"
    print(f"  {r.get('k_inputs', 'K')}  #{rows[0]['iteration']}–{r['iteration']} 共 {len(rows)} 轮"
          f"  当前 {r.get('mixed_phase', '—')}  教师目标/实控 {pct(r.get('teacher_probability'))}/"
          f"{pct(r.get('teacher_fraction'))}  预热结束 {handoff}  连窗 {r.get('motion_streak', '—')}")
    if gate:
        print(f"  最近整窗 #{gate['iteration']} {gate['motion_decision']}  "
              f"阶段 {gate.get('motion_stage', '—')} → {gate.get('motion_next_stage', '—')}")
        for band in ("low", "mid"):
            key = "motion_" + band + "_"
            if any(k.startswith(key) for k in gate):
                rates = "/".join(pct(gate.get(key + metric + "_rate")) for metric in ("goal", "fall", "outside"))
                print(f"    {band} 到达/跌倒/出界 {rates}  最少回合 {gate.get(key+'min_episodes', '—')}"
                      f"  故障 {gate.get(key+'faults', '—')}")
    else:
        print("  无整窗记录")
    ppo = [x for x in rows if (x.get("ppo_samples") or 0) > 0]
    print(f"  PPO 有探索样本 {len(ppo)}/{len(rows)} 轮")
    if ppo:
        def mid(key):
            values = [x[key] for x in ppo if x.get(key) is not None]
            return f"{median(values):.4g}" if values else "—"

        stops = [x["ppo_kl_stop"] for x in ppo if isinstance(x.get("ppo_kl_stop"), bool)]
        backs = [x["ppo_backtracks"] for x in ppo if x.get("ppo_backtracks") is not None]
        kl = [x.get("ppo_guard_kl_after", x.get("ppo_exact_kl_after")) for x in ppo]
        kl = [v for v in kl if v is not None]
        print(f"  Actor 学习率中位 实际/提议 {mid('learning_rate')}/{mid('actor_lr_proposed')}  "
              f"回退轮占比 {ratio(sum(v > 0 for v in backs), len(backs))}  近似 KL 中位 {mid('ppo_approx_kl')}")
        print(f"  提议 KL 中位 {mid('ppo_kl_proposed')}  KL 早停占比 {ratio(sum(stops), len(stops))}")
        if any("ppo_update_rejected" in x for x in ppo):
            rejected = [x for x in ppo if x.get("ppo_update_rejected")]
            escalated = sum(bool(x.get("ppo_history_full_width")) for x in ppo)
            print(f"  KL 整步撤销 {len(rejected)} 轮  原批宽复核 {escalated} 轮")
            if rejected:
                last = rejected[-1]
                print(f"  最近撤销 #{last['iteration']}  {last['ppo_reject_reason']}  "
                      f"KL {last['ppo_rejected_kl']:.6g}  连续 {last.get('ppo_reject_streak', 1)} 轮")
        probes = [x for x in ppo if x.get("ppo_actor_probe_restored") is not None]
        if probes:
            print(f"  恢复提议步长的轮数  Actor {sum(x['ppo_actor_probe_restored'] for x in probes)}  "
                  f"里程计 {sum(x.get('ppo_odo_probe_restored', False) for x in probes)}  共记录 {len(probes)} 轮")
        if kl:
            print(f"  更新后 KL 中位/最大 {median(kl):.4g}/{max(kl):.4g}  有记录 {len(kl)} 轮")
    if any("action_risk_samples" in x for x in rows):
        print(f"  动作风险训练样本 {sum(x.get('action_risk_samples', 0) for x in rows)}  "
              f"引导样本 {sum(x.get('action_risk_guided_samples', 0) for x in rows)}  "
              f"累计更新 {r.get('action_risk_updates', '—')}")
    groups = {}
    for x in rows:
        if any(k.startswith("lead80_") for k in x):
            key = tuple(x.get(k) for k in ("toys", "dr_physics_full_target", "dr_vision_heavy_target",
                                           "lead80_rank_version"))
            groups.setdefault(key, []).append(x)
    if not groups:
        print("  无确定性学生分窗预警记录")
    for (toys, physics, vision, version), group in groups.items():
        tag = f"  排序版本 {version}" if version is not None else ""
        print(f"  确定性 [80,120) ms  玩具 {toys if toys is not None else '—'}  "
              f"物理/视觉目标 {pct(physics)}/{pct(vision)}  {len(group)} 轮{tag}")
        warning_report(group)


def warning_report(rows):
    def middle(key, fmt=pct):
        values = [x[key] for x in rows if x.get(key) is not None]
        return fmt(median(values)) if values else "—"

    print(f"    逐轮中位 AP/基率 {middle('lead80_ap')}/{middle('lead80_base_rate')}  "
          f"BSS {middle('lead80_bss', lambda x: f'{x:.4g}')}  "
          f"误报≤1% 召回 {middle('lead80_recall_at_fpr01')}（逐轮选阈值，仅诊断，不作部署指标）")
    scores = []
    for label, name in (("positive", "正例"), ("negative", "负例")):
        key = f"lead80_{label}_mean_pred"
        pairs = [(x[key], x[f"lead80_{label}s"]) for x in rows
                 if x.get(key) is not None and x.get(f"lead80_{label}s")]
        if pairs:
            scores.append(name + "均值 " + ratio(sum(v * n for v, n in pairs), sum(n for v, n in pairs)))
    peak = [x["lead80_max_pred"] for x in rows if x.get("lead80_max_pred") is not None]
    if peak:
        scores.append("最大值 " + pct(max(peak)))
    if scores:
        print("    预测概率  " + "  ".join(scores))
    cross = [x for x in rows if "lead80_cross01_samples" in x]
    if cross:
        n, pos, tp, fp = (sum(x["lead80_cross01_" + key] for x in cross)
                          for key in ("samples", "positives", "tp", "fp"))
        print(f"    分环境交叉验证（校准误报预算 1%）  {len(cross)} 轮  召回 {tp}/{pos} {ratio(tp, pos)}"
              f"  实测误报 {fp}/{n - pos} {ratio(fp, n - pos)}  精确率 {ratio(tp, tp + fp)}")
    for (_, threshold), (n, tp, pos, fp, neg) in warnings(rows).items():
        print(f"    阈值 {pct(threshold)}  {n} 轮  召回 {tp}/{pos} {ratio(tp, pos)}"
              f"  误报 {fp}/{neg} {ratio(fp, neg)}  精确率 {ratio(tp, tp + fp)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--last", type=int, default=100)
    args = parser.parse_args(argv)
    if args.last < 1:
        parser.error("--last must be positive")
    seen = set()
    for path in args.logs:
        for log in sorted(path.rglob("metrics.jsonl")) if path.is_dir() else [path]:
            if log.resolve() in seen:
                continue
            rows, gate = read(log, args.last)
            if rows:
                seen.add(log.resolve())
                print(log)
                report(rows, gate)
    if not seen:
        parser.error("未找到可读的 K 训练记录")


if __name__ == "__main__":
    main()
