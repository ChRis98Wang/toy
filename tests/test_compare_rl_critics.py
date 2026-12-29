import json

import pytest

from tools.compare_rl_critics import WINDOWS, compare


def _fixture(root, heads, source="test", seed=100):
    root.mkdir()
    spec = {
        "critic": "privileged" if heads == 1 else "privileged-split",
        "value_heads": heads,
        "source_sha256": source,
        "world_size": 4,
        "anticipate_toys": True,
    }
    (root / "rl.json").write_text(json.dumps(spec))
    with (root / "metrics.jsonl").open("w") as log:
        for i, n in enumerate((1, 9, 10), 1):
            ep = {
                "episodes": n,
                "goals": 1,
                "gentle_goals": 0,
                "falls": 0,
                "outside": n - 1,
                "faults": 0,
                "mean_peak_n": i * 100,
                "events_per_episode": i,
            }
            row = dict(
                **spec,
                iteration=i,
                toys=64 if i < 3 else 80,
                seed=seed,
                global_envs=2560,
                rollout=128,
                rank=0,
                episode_scope="global",
                anticipation_scope="global",
                layout=i,
                teacher_fraction=0,
                dr_physics_full_target=1,
                dr_vision_heavy_target=1,
                dr_profile="deploy",
                vision_dr="v25",
                student_only=ep,
            )
            for w in WINDOWS:
                row.update({w + "samples": 500, w + "positives": n, w + "brier": 0.02})
                if i < 3:
                    for key, val in {
                        "samples": 500,
                        "positives": n,
                        "tp": 1,
                        "fp": 2,
                    }.items():
                        row[w + "cross01_" + key] = val
            print(json.dumps(row), file=log)
        log.write('{"iteration"')
    return root


def test_pooled_counts_separate_density_and_undefined(tmp_path):
    a, b = _fixture(tmp_path / "single", 1), _fixture(tmp_path / "split", 3)
    rows = compare(a, b)["by_toys"]
    assert rows[64]["single"]["goal_rate"] == 0.2
    assert rows[64]["single"]["mean_peak_n"] == 190
    assert rows[64]["single"]["events_per_episode"] == 1.9
    w = WINDOWS[0].rstrip("_")
    assert rows[64]["split"][w]["recall"] == 0.2
    assert rows[64]["split"][w]["fpr"] == 4 / 990
    assert rows[80]["split"][w]["recall"] is None
    assert compare(a, b, 1)["iterations"] == [3, 3]


def test_refuse_mixed_source_and_seed(tmp_path):
    a = _fixture(tmp_path / "a", 1)
    with pytest.raises(ValueError, match="source_sha256"):
        compare(a, _fixture(tmp_path / "b", 3, source="other"))
    with pytest.raises(ValueError, match="Unpaired"):
        compare(a, _fixture(tmp_path / "c", 3, seed=7))


def test_migration_excludes_old_episodes(tmp_path):
    a, b = _fixture(tmp_path / "single", 1), _fixture(tmp_path / "split", 3)
    for root in a, b:
        spec = root / "rl.json"
        spec.write_text(json.dumps(dict(json.loads(spec.read_text()), front_square=True, front_square_from=3)))
    with pytest.raises(ValueError, match="geometry"):
        compare(a, b)
    for root in a, b:
        log = root / "metrics.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()[:3]]
        rows[-1]["front_square"] = True
        log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert compare(a, b)["iterations"] == [3, 3]


def test_matched_weighted_objective(tmp_path):
    a, b = _fixture(tmp_path / "a", 1), _fixture(tmp_path / "b", 3)
    coefficients = [1., 1., 1.25]
    for root in (a, b):
        spec = root / "rl.json"
        spec.write_text(json.dumps(dict(json.loads(spec.read_text()), adv_weights=coefficients)))
        if root == a:
            with pytest.raises(ValueError, match="Different RL settings.*adv_weights"):
                compare(a, b)
    with pytest.raises(ValueError, match="Unexpected adv_weights"):
        compare(a, b)
    for root in (a, b):
        log = root / "metrics.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()[:3]]
        for row in rows:
            row.update(adv_navigation_weight=1., adv_fall_weight=1., adv_toy_weight=1.25)
        log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert compare(a, b)["adv_weights"] == coefficients
    log = b / "metrics.jsonl"
    log.write_text(log.read_text().replace('"adv_toy_weight": 1.25', '"adv_toy_weight": 1', 1))
    with pytest.raises(ValueError, match="Unexpected adv_weights"):
        compare(a, b)
