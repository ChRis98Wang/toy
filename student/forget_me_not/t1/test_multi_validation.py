"""Synthetic gate arithmetic only. No simulated trajectory results."""
import hashlib
import json

import pytest

from . import action_risk_validation as legacy
from . import multi_validation as gate


def _force(row, arm, n, leg=0):
    row[arm + "_peak"] = row[arm + "_limb_peak"] = n
    row[arm + "_landed"] = [True, False, False, True]
    row[arm + "_landed_toy"] = [n > .5 and i == leg for i in range(4)]
    row[arm + "_leg_peak"] = [n if i == leg else 0. for i in range(4)]


def _row(sha, layout, lane):
    row = dict(protocol=gate.PROTOCOL, horizon_ticks=10, dt_s=.02, checkpoint_sha256=sha,
               layout=layout, lane=lane, tick=gate.anchor_tick(layout), layouts=8,
               layout_pairs=128, unusable=0, matched=True, full_dr=True, toys=80,
               mismatches=0, faults=0, tracking_gap_rad=lane / 100.)
    for arm, p in (("minus", .06), ("half_minus", .08), ("nominal", .10),
                   ("half_plus", .12), ("plus", .14)):
        row[arm + "_prob"] = p
        row[arm + "_leg_prob"] = [p / 2] * 4
        row[arm + "_progress"] = .1
        row[arm + "_failed"] = False
        hit = (lane % 4 == 0 if arm.endswith("plus") else arm == "nominal" and lane % 8 == 0)
        _force(row, arm, 60. if hit else .5)
    return row


@pytest.fixture
def records(tmp_path):
    ck = tmp_path / "latest.pt"
    ck.write_bytes(b"fixture")
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    rows = [_row(sha, seed, lane) for seed in range(800000, 800008) for lane in range(128)]
    path = tmp_path / "pairs.jsonl"

    def write():
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path, ck

    return rows, write


def test_nominal_full_half_and_legs_are_independent_contrasts(records, capsys):
    rows, write = records
    path, ck = write()
    s = gate.validate_pairs(path, ck)
    assert s["protocol"] == gate.PROTOCOL == "k-action-sole-v1" and s["horizon_ticks"] == 10
    assert s["checkpoint_sha256"] == rows[0]["checkpoint_sha256"]
    assert s["pairs_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert s["pairs"] == 1024 and s["layouts"] == 8
    for metrics in (s, s["half"]):
        assert metrics["minus_sole_rate"] == 0.
        assert metrics["plus_sole_rate"] == .25 and metrics["nominal_sole_rate"] == .125
        assert metrics["discordant"] == 256 and metrics["vs_nominal"]["discordant"] == 128
        assert metrics["vs_nominal"]["layout_sign_p"] == 1 / 256
        assert metrics["minus_mean_peak_n"] == .5
        assert metrics["nominal_mean_peak_n"] == pytest.approx((60. + 7 * .5) / 8)
    assert s["legs"]["FL"]["nominal"]["sole_rate"] == .125
    assert s["legs"]["FL"]["nominal"]["hard_rate"] == 0.
    assert s["safety"]["nominal"] == dict(landings=2048, toy_landings=128, first_toy_rate=.0625,
                                         limb_contact_rate=.125, limb_hard_rate=0., sole_hard_rate=0.)
    assert s["legs"]["RR"]["nominal"]["brier"] == pytest.approx(.05**2)
    assert s["half_high_gap"]["vs_nominal"]["discordant"] == 32
    gate.main(["--checkpoint", str(ck), "--pairs", str(path)])
    assert json.loads(capsys.readouterr().out) == s
    with pytest.raises(ValueError, match="protocol"):
        legacy.validate_pairs(path, ck)
    ck.write_bytes(b"new")
    with pytest.raises(ValueError, match="checkpoint"):
        gate.validate_pairs(path, ck)


@pytest.mark.parametrize("patch", [
    {"protocol": "k-action-multi-v1"}, {"nominal_limb_peak": 59.}, {"plus_limb_peak": float("inf")},
    {"minus_limb_peak": True}, {"half_plus_landed": [True]}, {"minus_landed_toy": [0] * 4},
    {"nominal_landed": [False] * 4}, {"minus_landed_toy": [True, False, False, False]},
    {"protocol": legacy.PROTOCOL}, {"horizon_ticks": 6}, {"matched": False}, {"full_dr": False},
    {"nominal_prob": .12}, {"nominal_prob": .08}, {"nominal_progress": float("inf")},
    {"nominal_leg_peak": [61., 0., 0.]}, {"minus_leg_peak": [59., 0., 0., 0.]},
    {"nominal_leg_prob": [.2] * 4}, {"minus_leg_prob": [.01] * 4},
    {"half_plus_leg_prob": [0., 1., 0., float("nan")]}, {"plus_leg_peak": [61., -1., 0., 0.]},
    {"half_minus_leg_peak": [60., True, 0., 0.]}, {"nominal_failed": 1},
])
def test_rejects_malformed_or_incoherent_arms(patch):
    row = _row("sha", 800000, 0)
    with pytest.raises(ValueError):
        gate._check(dict(row, **patch), "sha")


def test_direction_can_beat_plus_but_not_nominal(records):
    rows, write = records
    for row in rows:
        _force(row, "nominal", .5)
    with pytest.raises(gate.GateRejected) as rejected:
        gate.validate_pairs(*write())
    s = rejected.value.report
    assert s["discordant"] == 256 and s["vs_nominal"]["discordant"] == 0
    assert all(f.startswith("vs nominal") for f in s["failures"])


@pytest.mark.parametrize("prefix", ("", "half_"))
def test_gaining_on_one_leg_cannot_hide_transfer_to_another(records, prefix):
    rows, write = records
    for row in rows:
        if row["lane"] % 32 == 0:
            _force(row, prefix + "minus", .501, leg=3)
    with pytest.raises(gate.GateRejected) as rejected:
        gate.validate_pairs(*write())
    failures = rejected.value.report["failures"]
    assert len(failures) == 1 and failures[0].startswith(f"RR {prefix}minus")


@pytest.mark.parametrize("prefix", ("", "half_"))
def test_high_gap_direction_checked_against_nominal(records, prefix):
    rows, write = records
    for row in rows:
        if row["lane"] >= 96 and row["lane"] % 8 == 0:
            _force(row, prefix + "minus", 70.)
    with pytest.raises(gate.GateRejected) as rejected:
        gate.validate_pairs(*write())
    assert f"vs nominal: {prefix}high_gap no positive direction" in rejected.value.report["failures"]


@pytest.mark.parametrize("key,value,reason", [
    ("failed", True, "more failed episodes"), ("progress", .097, "insufficient progress")
])
def test_nominal_failure_and_progress_are_retained(records, key, value, reason):
    rows, write = records
    for row in rows:
        for arm in ("half_minus", "half_plus"):
            row[f"{arm}_{key}"] = value
    with pytest.raises(gate.GateRejected) as rejected:
        gate.validate_pairs(*write())
    assert f"vs nominal: half {reason}" in rejected.value.report["failures"]


def test_layout_sign_test_uses_independent_layouts(records):
    rows, write = records
    for row in rows:
        _force(row, "nominal", 2. if row["layout"] == rows[0]["layout"] else .5)
    with pytest.raises(gate.GateRejected) as rejected:
        gate.validate_pairs(*write())
    s = rejected.value.report
    assert s["vs_nominal"]["discordant"] == 128
    assert s["vs_nominal"]["layout_sign_p"] == .5
    assert "vs nominal: half layout sign test" in s["failures"]


@pytest.mark.parametrize("arm", ("minus", "half_minus"))
def test_less_stepping_cannot_mask_harder_impacts(records, arm):
    rows, write = records
    _force(rows[0], arm, 60.01)
    with pytest.raises(gate.GateRejected) as rejected:
        gate.validate_pairs(*write())
    s = rejected.value.report
    assert f"{arm} sole_hard_rate increased vs nominal" in s["failures"]
    assert s["safety"][arm]["sole_hard_rate"] == 1 / 1024


def test_side_impacts_are_not_steps_but_hard_side_impacts_still_veto(records):
    rows, write = records
    for row in rows:
        row["nominal_limb_peak"] = row["minus_limb_peak"] = 60.
    s = gate.validate_pairs(*write())
    assert s["minus_sole_rate"] == 0. and s["minus_mean_peak_n"] == .5
    assert s["safety"]["minus"]["limb_contact_rate"] == 1.
    rows[0]["minus_limb_peak"] = 60.01
    with pytest.raises(gate.GateRejected) as rejected:
        gate.validate_pairs(*write())
    assert rejected.value.report["failures"] == ["minus limb_hard_rate increased vs nominal"]


def test_equal_total_hard_hits_cannot_hide_transfer_between_legs(records):
    rows, write = records
    _force(rows[0], "nominal", 65.)
    _force(rows[0], "half_minus", 65., leg=3)
    with pytest.raises(gate.GateRejected) as rejected:
        gate.validate_pairs(*write())
    assert rejected.value.report["failures"] == ["RR half_minus sole hard-hit rate increased vs nominal"]


@pytest.mark.parametrize("scenario", ("fewer", "none", "first_toy"))
def test_check_new_landings_not_continued_contact(records, scenario):
    rows, write = records
    if scenario == "fewer":
        rows[0]["minus_landed"][-1] = False
    elif scenario == "none":
        for row in rows:
            row["nominal_landed"] = row["nominal_landed_toy"] = [False] * 4
    else:
        # Nominal contacts are all later in the window, after a clean landing.
        for row in rows:
            row["nominal_landed_toy"] = [False] * 4
        _force(rows[0], "minus", 1.)
    with pytest.raises(gate.GateRejected) as rejected:
        gate.validate_pairs(*write())
    reason = "first toy landing rate increased" if scenario == "first_toy" else "fewer landings"
    assert any(reason in f for f in rejected.value.report["failures"])


@pytest.mark.parametrize("arm", ("minus", "half_minus"))
def test_increasing_leg_contact_rate_alone_vetoes(records, arm):
    rows, write = records
    for row in rows:
        row[arm + "_limb_peak"] = .5001
    with pytest.raises(gate.GateRejected) as rejected:
        gate.validate_pairs(*write())
    s = rejected.value.report
    assert s["safety"][arm]["limb_contact_rate"] == 1.
    assert s["safety"][arm]["limb_hard_rate"] == 0.
    assert s["failures"] == [f"{arm} limb_contact_rate increased vs nominal"]
