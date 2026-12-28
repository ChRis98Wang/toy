"""Unit fixtures exercise report arithmetic only, never physical evidence."""
import hashlib
import json

import pytest

from .action_risk_validation import PROTOCOL, anchor_tick, main, validate_pairs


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
                 minus_peak=60., plus_peak=61. if lane < 8 else 10., minus_prob=.1, plus_prob=.15,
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
