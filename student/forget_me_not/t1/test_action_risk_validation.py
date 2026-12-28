"""Unit fixtures exercise report arithmetic only, never physical evidence."""
import hashlib
import json

import pytest

from .action_risk_validation import PROTOCOL, GateRejected, anchor_tick, main, validate_pairs


@pytest.fixture
def records(tmp_path):
    ck = tmp_path / "student.pt"
    ck.write_bytes(b"test fixture")
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    pairs = tmp_path / "pairs.jsonl"

    def write(rows):
        pairs.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return pairs, ck

    # Eight independent layout votes. 64 changes, all in the expected direction.
    rows = [dict(protocol=PROTOCOL, checkpoint_sha256=sha, layout=890000 + layout,
                 lane=lane, tick=anchor_tick(890000 + layout), toys=80, layouts=8, layout_pairs=128, unusable=0,
                 horizon_ticks=6, dt_s=.02, mismatches=0, faults=0, matched=True, full_dr=True,
                 tracking_gap_rad=lane / 100.,
                 minus_peak=60., plus_peak=61. if lane % 16 == 0 else 10., minus_prob=.1, plus_prob=.15,
                 half_minus_peak=60., half_plus_peak=61. if lane % 16 == 0 else 10.,
                 half_minus_prob=.11, half_plus_prob=.135, half_minus_failed=False, half_plus_failed=False,
                 half_minus_progress=.05, half_plus_progress=.05,
                 minus_failed=False, plus_failed=False, minus_progress=.05, plus_progress=.05)
            for layout in range(8) for lane in range(128)]
    return rows, write


def test_paired_difference_skill_includes_tied_outcomes_and_uses_one_vote_per_layout(records, capsys):
    rows, write = records
    pairs, ck = write(rows)
    s = validate_pairs(pairs, ck)
    assert s["pairs_sha256"] == hashlib.sha256(pairs.read_bytes()).hexdigest()
    assert s["checkpoint_sha256"] == rows[0]["checkpoint_sha256"]
    assert s["layouts"] == 8 and s["pairs"] == 1024 and s["toys"] == 80
    assert s["first_seed"] == 890000 and s["last_seed"] == 890007 and s["unusable"] == 0
    assert s["minus_mean_peak_n"] == 60. and s["plus_mean_probability"] == .15
    assert s["tracking_p99_rad"] == 1.26
    assert s["half"]["delta_bss"] == pytest.approx(1. - (.975**2 + 15 * .025**2))
    for prefix in ("", "half_"):
        assert s[prefix + "high_gap"]["pairs"] == 256
        assert s[prefix + "high_gap"]["discordant"] == 16
        assert s[prefix + "low_gap"]["discordant"] == 48
    assert s["layout_wins"] == 8 and s["layout_sign_p"] == 1 / 256
    assert s["discordant"] == s["correct"] == 64 and s["concordance"] == 1.
    assert s["minus_hard_rate"] == 0. and s["plus_hard_rate"] == 1 / 16
    assert s["delta_bss"] == pytest.approx(1. - (.95**2 + 15 * .05**2))
    main(["--pairs", str(pairs), "--checkpoint", str(ck)])
    assert json.loads(capsys.readouterr().out) == s
    # Even a successful report cannot be substituted for the input observations.
    pairs.write_text(json.dumps(s))
    with pytest.raises(ValueError):
        validate_pairs(pairs, ck)
    write(rows)
    ck.write_bytes(b"later student")
    with pytest.raises(ValueError, match="checkpoint"):
        validate_pairs(pairs, ck)


@pytest.mark.parametrize("patch", [
    {"tick": 21}, {"lane": 1}, {"lane": 128}, {"unusable": 1}, {"tick": 0}, {"tick": 701}, {"toys": 48},
    {"layouts": 7}, {"layout_pairs": 129}, {"horizon_ticks": 5}, {"dt_s": .05},
    {"full_dr": False}, {"protocol": "v2"}, {"matched": 1}, {"matched": False}, {"mismatches": 1}, {"faults": 1},
    {"plus_prob": .1}, {"minus_prob": -.2}, {"plus_prob": 1.1}, {"lane": True}, {"plus_failed": 0},
    {"tracking_gap_rad": True}, {"tracking_gap_rad": -1.}, {"tracking_gap_rad": float("nan")},
    {"half_minus_peak": -1}, {"half_plus_progress": float("inf")}, {"half_minus_failed": 0},
    {"half_plus_prob": .1}, {"half_minus_prob": -1.}, {"protocol": "k-action-pairs-v1"},
    {"minus_peak": -1}, {"plus_peak": float("inf")}, {"minus_progress": float("nan")},
])
def test_invalid_rows_cannot_be_skipped(records, patch):
    rows, write = records
    rows[0].update(patch)
    with pytest.raises(ValueError):
        validate_pairs(*write(rows))


def test_missing_and_duplicate_data(records):
    rows, write = records
    pairs, ck = write(rows)
    with pytest.raises(ValueError, match="cannot verify"):
        validate_pairs(pairs, ck.with_suffix(".absent"))
    partial = pairs.with_suffix(".partial")
    partial.write_bytes(pairs.read_bytes())
    with pytest.raises(ValueError, match="unfinished"):
        validate_pairs(partial, ck)
    for data in ([], rows[:-1], rows[:-128], rows + [dict(rows[0], tick=21)]):
        with pytest.raises(ValueError):
            validate_pairs(*write(data))
    pairs, ck = write(rows)
    text = pairs.read_text()
    pairs.write_text(text.replace('{"protocol"', '{"lane":42,"protocol"', 1))
    with pytest.raises(ValueError, match="duplicate JSON"):
        validate_pairs(pairs, ck)
    pairs.write_text(text + '{"unclosed"')
    with pytest.raises(ValueError, match="line 1025"):
        validate_pairs(pairs, ck)


@pytest.mark.parametrize("patch,reason", [
    ({"minus_peak": 80., "plus_peak": 20.}, "concordance"),
    ({"plus_peak": 60.}, "discordant"),
    ({"half_plus_peak": 60.}, "half needs at least 32 discordant"),
    ({"half_plus_prob": .99}, "half no positive skill"),
    ({"plus_prob": .9}, "positive skill"),
    ({"minus_failed": True}, "more failed episodes"),
    ({"minus_progress": .047}, "insufficient progress"),
    ({"minus_progress": 0., "plus_progress": 0.}, "insufficient progress"),
])
def test_rejects_unsupported_or_harmful_directions_even_with_pass_flag(records, patch, reason):
    rows, write = records
    with pytest.raises(ValueError, match=reason):
        validate_pairs(*write([dict(r, **patch, passed=True) for r in rows]))


def test_layout_and_tick_cannot_be_resampled(records):
    rows, write = records
    with pytest.raises(ValueError, match="anchor tick"):
        validate_pairs(*write([dict(r, tick=r["tick"] + 1) for r in rows]))
    with pytest.raises(ValueError, match="consecutive"):
        validate_pairs(*write([dict(r, layout=2 * r["layout"]) for r in rows]))


def test_many_lanes_are_not_many_independent_layouts(records, capsys):
    rows, write = records
    for i, row in enumerate(rows):
        row["plus_peak"] = 80. if i < 128 else 0.
    pairs, ck = write(rows)
    with pytest.raises(SystemExit) as exc:
        main(["--pairs", str(pairs), "--checkpoint", str(ck)])
    message = capsys.readouterr().err
    assert exc.value.code == 2 and "layout sign test" in message and '"discordant": 128' in message


def test_no_credit_for_avoiding_hits_only_in_failed_episodes(records):
    rows, write = records
    for r in rows:
        r["minus_failed"] = r["plus_failed"] = r["plus_peak"] > 60.
    with pytest.raises(ValueError, match="failure combined"):
        validate_pairs(*write(rows))


@pytest.mark.parametrize("missing", ["tracking_gap_rad", "half_plus_prob", "half_minus_peak",
                                     "half_minus_failed", "half_plus_progress"])
def test_incomplete_execution_data_fails_closed(records, missing):
    rows, write = records
    del rows[0][missing]
    with pytest.raises(ValueError) as exc:
        validate_pairs(*write(rows))
    assert not isinstance(exc.value, GateRejected)


@pytest.mark.parametrize("prefix", ["", "half_"])
def test_overall_direction_cannot_hide_reversed_high_gap_response(records, prefix):
    rows, write = records
    # 48 correct vs 16 reversed, good pooled skill and every layout still wins.
    for row in rows:
        if row["lane"] >= 96 and row["lane"] % 16 == 0:
            row[prefix + "minus_peak"] = 61.
            row[prefix + "plus_peak"] = 60.
    with pytest.raises(GateRejected) as exc:
        validate_pairs(*write(rows))
    failure = exc.value.report
    assert failure == json.loads(str(exc.value).split("rejected ", 1)[1])
    pooled = failure["half"] if prefix else failure
    assert pooled["concordance"] == .75 and pooled["delta_bss"] > 0 and pooled["layout_sign_p"] < .05
    assert all(reason.startswith(prefix + "high_gap") for reason in failure["failures"])


@pytest.mark.parametrize("prefix", ["", "half_"])
def test_small_gap_group_may_tie_but_not_reverse(records, prefix):
    rows, write = records
    for row in rows:
        row[prefix + "plus_peak"] = 70. if row["lane"] >= 96 else 0.
    assert validate_pairs(*write(rows))[prefix + "low_gap"]["discordant"] == 0
    rows[0][prefix + "minus_peak"] = 70.
    with pytest.raises(ValueError, match=prefix + "low_gap reversed direction"):
        validate_pairs(*write(rows))


@pytest.mark.parametrize("prefix", ["", "half_"])
def test_high_gap_support_and_progress_are_checked_separately(records, prefix):
    rows, write = records
    for row in rows:
        if row["lane"] >= 96:
            row[prefix + "minus_progress"] = .044
    with pytest.raises(ValueError, match=prefix + "high_gap insufficient progress"):
        validate_pairs(*write(rows))
    for row in rows:
        row[prefix + "minus_progress"] = .05
        row[prefix + "plus_peak"] = 61. if row["lane"] < 12 else 5.
    with pytest.raises(ValueError, match=prefix + "high_gap needs at least 16"):
        validate_pairs(*write(rows))


def test_quartile_ties_use_lane_id_within_each_layout(records):
    rows, write = records
    for row in rows:
        row["tracking_gap_rad"] = float(row["layout"] % 8)
        row["plus_peak"] = 61. if row["lane"] < 8 else 10.
    for data in (rows, rows[::-1]):
        s = validate_pairs(*write(data))
        assert s["high_gap"]["discordant"] == 64 and s["low_gap"]["discordant"] == 0


@pytest.mark.parametrize("prefix", ["", "half_"])
def test_high_gap_failures_cannot_be_offset_by_low_gap_improvements(records, prefix):
    rows, write = records
    for row in rows:
        # Same total failure rate, concentrated on the high-gap minus arm.
        row[prefix + "minus_failed"] = 97 <= row["lane"] <= 99
        row[prefix + "plus_failed"] = 1 <= row["lane"] <= 3
    with pytest.raises(GateRejected) as exc:
        validate_pairs(*write(rows))
    assert set(exc.value.report["failures"]) == {
        prefix + "high_gap more adverse outcomes", prefix + "high_gap more failed episodes"}
