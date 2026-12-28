"""Recompute the 200 ms toy-underfoot gate from a held-out simulation.

Peak labels come from sole or wheel-bottom contact with a toy, excluding
ground and side contacts. Limb peaks include side impacts against toys for
separate contact and hard-hit guards. Landing flags count only the first new bottom
contact per leg in this window. Existing support does not count as a landing.

Compare each predicted safer action sequence both to the opposite direction
and to unmodified student feedback. Full and half amplitudes share anchors.
No trajectory or layout is counted twice within a comparison.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from . import action_risk_validation as paired
from .action_risk_validation import DT_S, GateRejected, anchor_tick

PROTOCOL = "k-action-sole-v1"
SOLE_N, HARD_N = .5, 60.
HORIZON_TICKS = 10
ARMS = ("nominal", "minus", "plus", "half_minus", "half_plus")
LEGS = ("FL", "FR", "RL", "RR")
MAX_LEG_INCREASE = .01  # absolute 1 percentage point vs nominal, pooled across lanes


def _check(row, sha):
    paired._check(row, sha, protocol=PROTOCOL, horizon=HORIZON_TICKS, arms=ARMS)
    for arm in ARMS:
        for metric, ceiling in (("prob", 1.), ("peak", math.inf)):
            key = f"{arm}_leg_{metric}"
            values = row.get(key)
            if (not isinstance(values, list) or len(values) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v)
                           or not 0 <= v <= ceiling for v in values)):
                raise ValueError(f"expected four finite nonnegative values for {key}")
        if max(row[arm + "_leg_peak"]) != row[arm + "_peak"]:
            raise ValueError(f"inconsistent leg peaks for {arm}")
        limb = row.get(arm + "_limb_peak")
        if type(limb) not in (int, float) or not math.isfinite(limb) or limb < row[arm + "_peak"]:
            raise ValueError(f"missing or inconsistent limb peak for {arm}")
        landed = row.get(arm + "_landed")
        on_toy = row.get(arm + "_landed_toy")
        for flags in (landed, on_toy):
            if not isinstance(flags, list) or len(flags) != 4 or any(type(v) is not bool for v in flags):
                raise ValueError(f"expected four boolean landing flags for {arm}")
        for new, toy, peak in zip(landed, on_toy, row[arm + "_leg_peak"], strict=True):
            if toy and (not new or peak <= SOLE_N):
                raise ValueError(f"inconsistent first toy landing for {arm}")
        p = row[arm + "_leg_prob"]
        if not max(p) - 1.e-6 <= row[arm + "_prob"] <= math.fsum(p) + 1.e-6:
            raise ValueError(f"inconsistent leg probabilities for {arm}")
    for prefix in ("", "half_"):
        if not row[prefix + "minus_prob"] < row["nominal_prob"] < row[prefix + "plus_prob"]:
            raise ValueError("nominal risk must lie strictly between the two predicted risks")


def _contrast(groups, sha, fingerprint, *, nominal):
    def project(row):
        out = {k: row[k] for k in ("lane", "unusable", "tracking_gap_rad", "toys")}
        for arm in ARMS[1:]:
            src = "nominal" if nominal and arm.endswith("plus") else arm
            for key in ("prob", "failed", "progress"):
                out[f"{arm}_{key}"] = row[f"{src}_{key}"]
            peak = row[src + "_peak"]
            if not math.isfinite(peak):
                raise ValueError("invalid sole peak")
            out[arm + "_peak"] = peak
        return out

    projected = {k: {i: project(r) for i, r in lanes.items()} for k, lanes in groups.items()}
    scores = paired._summarize(projected, sha, fingerprint, threshold_n=SOLE_N)
    checks = paired._checks(scores)
    checks["half layout sign test"] = scores["half"]["layout_sign_p"] <= paired.MAX_SIGN_P
    for part in (scores, scores["half"], scores["high_gap"], scores["low_gap"],
                 scores["half_high_gap"], scores["half_low_gap"]):
        for arm in ("minus", "plus"):
            part[arm + "_sole_rate"] = part.pop(arm + "_hard_rate")
    return scores, [k.replace("hard hits", "toy steps") for k, passed in checks.items() if not passed]


def _safety(groups):
    rows = [r for lanes in groups.values() for r in lanes.values()]
    n = len(rows)
    legs = {leg: {} for leg in LEGS}
    arms = {}
    for arm in ARMS:
        landed = sum(sum(r[arm + "_landed"]) for r in rows)
        toys = sum(sum(r[arm + "_landed_toy"]) for r in rows)
        arms[arm] = dict(landings=landed, toy_landings=toys, first_toy_rate=toys / landed if landed else None,
                         sole_hard_rate=sum(r[arm + "_peak"] > HARD_N for r in rows) / n,
                         limb_contact_rate=sum(r[arm + "_limb_peak"] > SOLE_N for r in rows) / n,
                         limb_hard_rate=sum(r[arm + "_limb_peak"] > HARD_N for r in rows) / n)
        for i, leg in enumerate(LEGS):
            peaks = [r[arm + "_leg_peak"][i] for r in rows]
            hits = [v > SOLE_N for v in peaks]
            prob = [r[arm + "_leg_prob"][i] for r in rows]
            legs[leg][arm] = dict(sole_rate=sum(hits) / n, hard_rate=sum(v > HARD_N for v in peaks) / n,
                                   mean_probability=math.fsum(prob) / n,
                                   brier=math.fsum((p - y)**2 for p, y in zip(prob, hits, strict=True)) / n)
    failures = []
    baseline = arms["nominal"]
    for arm in ("minus", "half_minus"):
        result = arms[arm]
        for metric in ("sole_hard_rate", "limb_contact_rate", "limb_hard_rate"):
            if result[metric] > baseline[metric]:
                failures.append(f"{arm} {metric} increased vs nominal")
        if not baseline["landings"] or result["landings"] < baseline["landings"]:
            failures.append(f"{arm} missing baseline landings or fewer landings vs nominal")
        elif result["first_toy_rate"] > baseline["first_toy_rate"]:
            failures.append(f"{arm} first toy landing rate increased vs nominal")
        for leg, metrics in legs.items():
            if metrics[arm]["hard_rate"] > metrics["nominal"]["hard_rate"]:
                failures.append(f"{leg} {arm} sole hard-hit rate increased vs nominal")
            if metrics[arm]["sole_rate"] > metrics["nominal"]["sole_rate"] + MAX_LEG_INCREASE:
                failures.append(f"{leg} {arm} toy step rate increased by over {MAX_LEG_INCREASE:g} vs nominal")
    return arms, legs, failures


def validate_pairs(path, checkpoint_path):
    """Revalidate the original rows even when a summary already exists."""
    try:
        with Path(checkpoint_path).open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        groups, fingerprint = paired._read(path, sha, check=_check)
        scores, versus_plus = _contrast(groups, sha, fingerprint, nominal=False)
        reference, versus_nominal = _contrast(groups, sha, fingerprint, nominal=True)
        arms, legs, failures = _safety(groups)
    except (OSError, OverflowError) as exc:
        raise ValueError(f"cannot verify paired observations ({exc})") from exc

    failures.extend(f"vs plus: {reason}" for reason in versus_plus)
    failures.extend(f"vs nominal: {reason}" for reason in versus_nominal)
    # Keep the original result keys for summaries. Within each amplitude and
    # tracking stratum, include nominal rates plus the matched contrast.
    for name in ("primary", "half", "high_gap", "low_gap", "half_high_gap", "half_low_gap"):
        dst, src = (scores, reference) if name == "primary" else (scores[name], reference[name])
        dst.update({"nominal_" + key[5:]: val for key, val in src.items() if key.startswith("plus_")})
        dst["vs_nominal"] = {key: src[key] for key in ("discordant", "correct", "concordance",
                            "delta_bss", "layout_wins", "layout_losses", "layout_sign_p")}
    scores.update(protocol=PROTOCOL, horizon_ticks=HORIZON_TICKS, dt_s=DT_S,
                  sole_threshold_n=SOLE_N, hard_threshold_n=HARD_N, legs=legs, safety=arms)
    if failures:
        raise GateRejected(scores, failures)
    return scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        scores = validate_pairs(args.pairs, args.checkpoint)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(scores, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
