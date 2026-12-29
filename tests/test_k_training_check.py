"""Exercise the live K readout without Isaac Lab, model weights or training data."""
import json

import pytest

from tools.k_training_check import main, read, warnings


def write(path, rows):
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"".join((json.dumps(dict(k_inputs="full", **row)) + "\n").encode()
                              for row in rows) + b'{"iteration":')


def test_gate_outside_tail_and_checkpoint_rewind(tmp_path):
    path = tmp_path / "metrics.jsonl"
    write(path, [dict(iteration=600, motion_decision="handoff"),
                 dict(iteration=601, motion_decision="collect"),
                 dict(iteration=602, motion_decision="collect"),
                 dict(iteration=603, motion_decision="hold"),
                 dict(iteration=602, motion_decision="collect", pid=2)])
    rows, gate = read(path, 2)
    assert [r["iteration"] for r in rows] == [601, 602]
    assert rows[-1]["pid"] == 2
    assert gate["iteration"] == 600


def test_denominators_track_only_reported_cutoffs():
    rows = [dict(lead80_samples=11, lead80_positives=1, lead80_tp=1, lead80_fp=2, lead80_threshold=.05),
            dict(lead80_samples=109, lead80_positives=9, lead80_tp=0, lead80_fp=0, lead80_threshold=.05,
                 lead80_p01_tp=3, lead80_p01_fp=20),
            dict(lead80_samples=90, lead80_positives=60)]
    assert warnings(rows) == {("lead80_", .05): (2, 1, 10, 2, 110),
                              ("lead80_p01_", .01): (1, 3, 9, 20, 100)}


def test_legacy_and_motion_cli_excludes_warmup_from_ppo(tmp_path, capsys):
    a, b = (tmp_path / name / "metrics.jsonl" for name in ("legacy", "motion"))
    write(a, [dict(iteration=500, mixed_phase="warmup")])
    write(b, [dict(iteration=600, motion_decision="handoff", ppo_samples=0, learning_rate=.02),
              dict(iteration=601, motion_decision="collect", motion_warmup_end=600, ppo_samples=100,
                   learning_rate=4e-7, actor_lr_proposed=3e-6, ppo_backtracks=2, ppo_exact_kl_after=.01,
                   ppo_guard_kl_after=.02, ppo_actor_probe_restored=True, ppo_odo_probe_restored=False,
                   action_risk_samples=72, lead80_samples=10, lead80_positives=0,
                   lead80_tp=0, lead80_fp=1, teacher_probability=.30, teacher_fraction=.299)])
    main([str(a), str(tmp_path)])
    out = capsys.readouterr().out
    assert out.count(str(a)) == out.count(str(b)) == 1
    for text in ("预热结束 —", "预热结束 #600", "30.00%/29.90%", "PPO 有探索样本 1/2",
                 "4e-07/3e-06", "回退轮占比 100.00%", "0.02/0.02", "训练样本 72", "Actor 1  里程计 0",
                 "召回 0/0 —", "误报 1/10 10.00%"):
        assert text in out


def test_completed_corrupt_line_is_not_an_unfinished_tail(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(b'{bad json}\n')
    with pytest.raises(ValueError, match="malformed JSONL"):
        read(path)


def test_summary_splits_by_targets_toys_and_rank_version(tmp_path, capsys):
    path = tmp_path / "metrics.jsonl"
    base = dict(toys=12, dr_physics_full_target=1., dr_vision_heavy_target=1.,
                lead80_rank_version=2, lead80_samples=100, lead80_positives=1, lead80_negatives=99,
                lead80_ap=.01, lead80_bss=-.01, lead80_recall_at_fpr01=.1)
    rows = [dict(base, iteration=10, lead80_positive_mean_pred=.08,
                 lead80_negative_mean_pred=.02, lead80_max_pred=.14),
            dict(base, iteration=11, lead80_positives=3, lead80_negatives=97, lead80_ap=.05,
                 lead80_bss=.03, lead80_recall_at_fpr01=.5, lead80_positive_mean_pred=.04,
                 lead80_negative_mean_pred=.03, lead80_max_pred=.08),
            dict(base, iteration=12, dr_physics_full_target=.75),
            dict(base, iteration=13, dr_vision_heavy_target=.70),
            dict(base, iteration=14, toys=4), dict(base, iteration=15)]
    del rows[-1]["lead80_rank_version"]
    write(path, rows)
    main([str(path)])
    out = capsys.readouterr().out
    assert out.count("物理/视觉目标") == 5 and out.count("排序版本 2") == 4
    assert "AP/基率 3.00%/2.00%  BSS 0.01  误报≤1% 召回 30.00%" in out
    assert "仅诊断" in out
    assert out.count("预测概率") == 1
    assert "正例均值 5.00%  负例均值 2.49%  最大值 14.00%" in out


def test_report_cross_lane_does_not_assume_achieved_budget(capsys):
    from tools.k_training_check import warning_report
    warning_report([dict(lead80_cross01_samples=110, lead80_cross01_positives=10,
                         lead80_cross01_tp=2, lead80_cross01_fp=2),
                    dict(lead80_cross01_samples=330, lead80_cross01_positives=30,
                         lead80_cross01_tp=2, lead80_cross01_fp=6)])
    out = capsys.readouterr().out
    assert "召回 4/40 10.00%" in out and "实测误报 8/400 2.00%" in out


def test_multistep_uses_landing_counts_and_separates_hard_hits(capsys):
    from tools.k_training_check import multistep_report
    rows = [dict(multi_pretrain=True, toys=8, multi_pretrain_samples=256, sole_field_count=n,
                 sole_field_actual=p, sole_field_pred=.2, sole_field_brier=.15, multi_sole_hard_rate=.01)
            for n, p in [(1, 1.), (9, 0.)]]
    for r, steps, error in zip(rows, (2, 6), (.4, 0.)):
        r.update(action_probe_steps=steps, action_map_mae_rad=error, action_map_history_mae_rad=error/2)
    multistep_report(rows)
    text = capsys.readouterr().out
    assert "有效落点 10" in text and "0.1 / 0.2 / 0.15" in text
    assert ">60 N" in text and ">0.5 N" in text and "仅学原动作轨迹" in text
    assert "安全概率置中 0.1  仅保留最新图 0.05" in text


def test_v4_report_distinguishes_strength_and_effect(capsys):
    from tools.k_training_check import multistep_report
    rows = [dict(iteration=i, landing_memory="trajectory_transformer_v4", v4_bias="normal",
                 v4_beta=i-1, action_probe_steps=i, action_v4_off_mae_rad=.003*(i-1),
                 v4_prior_groups=84, v4_prior_order=.7) for i in (1, 2)]
    multistep_report(rows)
    report = capsys.readouterr().out
    assert "V4 normal" in report and "β>0 1/2" in report and "顺序命中 70.00%" in report
    assert "关闭偏置 0.002" in report and "V4 玩具重碰" in report and "V3" not in report


def test_v5_counts_last_n_separately_from_v4_and_by_density(tmp_path, capsys):
    path = tmp_path / "metrics.jsonl"
    old = dict(landing_memory="trajectory_transformer_v4", v4_bias="normal", toys=24)
    v5 = dict(old, v5_foot_rank="foot_toy_200ms_v1")
    write(path, [dict(v5, iteration=1, v5_fl_pairs=400, v5_fl_correct=400, v5_veto_pairs=400),
                 dict(old, iteration=2, v5_fl_pairs=700, v5_fl_correct=700, v5_veto_pairs=700),
                 dict(v5, iteration=3, v5_fl_correct=1.5, v5_fl_pairs=2, v5_veto_pairs=1,
                      v5_fl_hit_steps=1, v5_fl_hard_steps=0, v5_fl_steps=10),
                 dict(v5, iteration=4, toys=48, v5_fl_correct=0, v5_fl_pairs=8, v5_veto_pairs=6,
                      v5_fl_hit_steps=4, v5_fl_hard_steps=1, v5_fl_steps=90)])
    main([str(path), "--last", "3"])
    text = capsys.readouterr().out
    assert text.count("V4 normal") == 1 and text.count("V5 normal") == 2
    assert text.count("V5 本档合计") == 2 and "V5 跨档合计  2 轮" in text
    assert "V5 200 ms 足端碰玩具" in text and "V4 落地踩玩具" in text
    assert "过滤对数 7\n" in text and "过滤对数 1\n" in text and "过滤对数 6\n" in text
    assert "1.5/10 15.00%" in text and "5/100 5.00%" in text
    assert "重碰步/有效步 1/100 1.00%" in text
    assert "1.5/2 75.00%" in text and "0/8 0.00%" in text


def test_v5_never_treats_missing_components_as_zero(capsys):
    from tools.k_training_check import multistep_report
    base = dict(landing_memory="trajectory_transformer_v4", v5_foot_rank="foot_toy_200ms_v1")
    rows = [dict(base, iteration=1, v5_fr_pairs=10, v5_fr_correct=4,
                 v5_rl_pairs=0, v5_rl_correct=0, v5_rr_hit_steps=0, v5_rr_steps=2),
            dict(base, iteration=2, v5_fr_pairs=100, v5_rr_hit_steps=10, v5_rr_steps=None)]
    multistep_report(rows)
    text = capsys.readouterr().out
    assert "过滤对数 —" in text and "β>0 —" in text
    assert "仅置中轨迹足端概率  关节 MAE rad —" in text
    assert "最新门控 #2  —" in text and "FL —/—" in text
    assert "FL  足端排序正确/有效对 —" in text
    assert "4/10 40.00%（记录 1/2 轮）" in text
    assert "0/0 —（记录 1/2 轮）" in text and "0/2 0.00%（记录 1/2 轮）" in text
    rows[1].update(v5_rl_pairs=2, v5_rl_correct=3)
    with pytest.raises(ValueError, match="v5_rl"):
        multistep_report(rows)


def test_v5_fixed_replay_weighted_by_steps_and_latest_gate_only(capsys):
    from tools.k_training_check import multistep_report
    base = dict(landing_memory="trajectory_transformer_v4", v5_foot_rank="foot_toy_200ms_v1")
    rows = [dict(base, iteration=88, toys=4, action_v5_foot_mae_rad=.002, action_probe_steps=8,
                 v5_fl_prior_groups=14, v5_fl_prior_order=.75, v5_rr_prior_groups=10, v5_rr_prior_order=.6),
            dict(base, iteration=89, toys=24, action_v5_foot_mae_rad=.006, action_probe_steps=2,
                 action_map_limb_mae_rad=.009, v4_ready=True),
            dict(base, iteration=90, toys=24, action_probe_steps=1000, v4_ready=False,
                 v5_fl_prior_groups=12, v5_fl_prior_order=.625, v5_fr_prior_groups=0,
                 v5_rl_prior_groups=11, v5_rl_prior_order=0.)]
    multistep_report(rows)
    text = capsys.readouterr().out
    assert "关节 MAE rad 0.0028（10 步）（记录 2/3 轮）" in text
    assert "轨迹三通道 0.009" in text and "整腿 0.009" not in text
    assert text.count("最新门控") == 1 and "最新门控 #90  未通过" in text
    assert "FL 12/62.50%  FR 0/—  RL 11/0.00%  RR —/—" in text
    assert "FL 14/" not in text and "RR 10/" not in text
