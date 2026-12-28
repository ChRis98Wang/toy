import json

import pytest

from tools import toy_efficiency as eff


def write(folder, rows):
    folder.mkdir(exist_ok=True)
    file = folder / "metrics.jsonl"
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return file


def row(i=1, **overrides):
    data = dict(iteration=i, experiment="K-RL", layout=1, seed=10, toys=4, rollout=128,
                world_size=2, global_envs=16, num_envs=8, profile="paper",
                gpu_sample_s=[4., 1.], gpu_update_s=[.5, 2.], gpu_peak_mib=[510., 990.],
                max_sync_fraction=.1, wall_steps_per_second=17)
    return {**data, **overrides}


def test_bounded_tail_and_partial_records(tmp_path, monkeypatch):
    file = write(tmp_path, [dict(padding="x"*200000), row(), row(2), row(3), {}, None])
    with file.open("ab") as f:
        f.write(b'{"iteration":4,"comment":"\xe6')
    original = eff._backwards
    def bounded(stream):
        for line in original(stream):
            assert stream.tell() > 0
            yield line
    monkeypatch.setattr(eff, "_backwards", bounded)
    assert [r["iteration"] for r in eff.recent(file, 2)] == [2, 3]


def test_measured_window_and_scope(tmp_path):
    write(tmp_path, [row(), row(2, gpu_sample_s=[1., 1.], gpu_update_s=[.5, .5],
                                max_sync_fraction=.3, gpu_peak_mib=[610., 920.], wall_steps_per_second=58)])
    summary = eff.summary(tmp_path, eff.recent(tmp_path, 100))
    assert summary["global_steps_per_second"] == round(4096/(4.5+1.5), 2)
    assert summary["run_wall_steps_per_second"] == 58
    assert summary["gpu_peak_mib"] == [610., 990.]
    assert summary["max_sync_median"] == .2 and summary["max_sync_p95"] == .29
    assert summary["slowest_sample_rank"] == 0 and summary["slow_fast_sample_ratio"] == 2.5


def test_legacy_wall_counts_previous_iteration_only(tmp_path):
    r = dict(num_envs=8, rollout=100, sample_s=1., update_s=1., wall_elapsed_s=2.1, torch_peak_mib=2800)
    file = write(tmp_path, [dict(r, iteration=5, pid=4), dict(r, iteration=6, pid=4, previous_iteration_s=4.),
                            dict(r, iteration=7, pid=7, previous_iteration_s=8.)])
    summary = eff.summary(file, eff.recent(file, 10))
    assert summary["global_steps_per_second"] == 400
    assert summary["full_wall_steps_per_second"] == 200 and summary["full_wall_rows"] == 1
    assert summary["gpu_peak_mib"] == [2800]
    assert not {"max_sync_median", "run_wall_steps_per_second", "observed_speedup"} & summary.keys()


def test_global_rate_without_timings_and_legacy_teacher(tmp_path):
    r = dict(num_envs=5, rollout=10, world_size=2, elapsed_s=.01)
    file = write(tmp_path, [dict(r, iteration=1, global_steps_per_second=50),
                            dict(r, iteration=2, global_steps_per_second=100)])
    assert eff.summary(file, eff.recent(file, 2))["global_steps_per_second"] == 66.67
    file = write(tmp_path, [dict(iteration=1, num_envs=5, rollout=8, steps=50, steps_per_s=10, elapsed_s=5)])
    assert eff.summary(file, eff.recent(file, 2))["global_steps_per_second"] == 10


def test_cli_compare(tmp_path, capsys):
    single = row(world_size=1, num_envs=16, sample_s=7., update_s=2.)
    a = write(tmp_path / "baseline", [single])
    b = write(tmp_path / "multi", [row()])
    eff.main([str(b), "--baseline", str(a.parent), "--json"])
    data, = json.loads(capsys.readouterr().out)
    assert data["observed_speedup"] == 2 and data["observed_efficiency"] == 1
    for path in (a, b):
        (path.parent / "rl.json").write_text(json.dumps({"source_sha256":path.parent.name}))
    eff.main([str(b), "--baseline", str(a)])
    assert "comparison_skipped" in capsys.readouterr().out


@pytest.mark.parametrize("change", [dict(experiment="Lite"), dict(rollout=64), dict(global_envs=8),
                                    dict(layout=2), dict(seed=29), dict(toys=8), dict(iteration=2),
                                    dict(profile="large"), dict(world_size=2), dict(gait_stage=2),
                                    dict(source_sha256="different")])
def test_comparison_rejected(tmp_path, change):
    base = [dict(row(world_size=1), **change)]
    path = write(tmp_path, [row()])
    report = eff.summary(path, eff.recent(path, 1), base)
    assert "observed_speedup" not in report and "comparison_skipped" in report


def test_matched_wall_requires_all_intervals(tmp_path):
    base = [row(i, world_size=1, num_envs=16, sample_s=7., update_s=2., previous_iteration_s=10.)
            for i in (1, 2, 3)]
    multi = [row(i, previous_iteration_s=8., gpu_ids=["5", "7"]) for i in (1, 2, 3)]
    single = eff.recent(write(tmp_path / "single", base), 100)
    path = write(tmp_path / "multi", multi)
    rows = eff.recent(path, 100)
    report = eff.summary(path, rows, single)
    assert report["gpu_ids"] == ["5", "7"] and report["observed_wall_speedup"] == 1.25
    assert report["observed_wall_efficiency"] == .625 and report["observed_speedup"] == 2.
    del rows[1]["previous_iteration_s"]
    assert "observed_wall_speedup" not in eff.summary(path, rows, single)
