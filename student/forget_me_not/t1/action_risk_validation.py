"""Recompute the optional training gate from a trusted paired simulation export.

The hashes bind a report to its input bytes, not to their origin. Only use
unedited output from the physical intervention runner on held-out layouts.
This is a local direction check at one density, not a safety certificate.
"""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from random import Random

PROTOCOL = "k-action-pairs-v1"
HORIZON_TICKS, DT_S = 6, .02
MIN_LAYOUTS, MIN_PER_LAYOUT, MIN_PAIRS = 8, 32, 1024
MIN_DISCORDANT, MIN_CONCORDANCE, MAX_SIGN_P = 64, .55, .05
MAX_PROGRESS_LOSS_M = .002


def anchor_tick(seed):
    """Preselect one tick per layout without consulting the policy or outcomes."""
    return Random(seed ^ 0x544F59).randint(50, 250)


def _unique(items):
    row = dict(items)
    if len(items) != len(row):
        raise ValueError("duplicate JSON key")
    return row


def _check(row, sha):
    if not isinstance(row, dict) or row.get("protocol") != PROTOCOL or row.get("checkpoint_sha256") != sha:
        raise ValueError("expected paired protocol and matching checkpoint SHA-256")
    for key in ("layout", "lane", "tick", "layouts", "layout_pairs", "toys",
                "horizon_ticks", "mismatches", "faults", "unusable"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError(f"missing or invalid integer {key}")
    if (row["horizon_ticks"] != HORIZON_TICKS or row.get("dt_s") != DT_S
            or row["lane"] >= row["layout_pairs"] + row["unusable"] or row["toys"] not in (24, 48, 64, 80)):
        raise ValueError("unexpected density, lane or forecast horizon")
    if row.get("full_dr") is not True:
        raise ValueError("full physics and strong visual DR required")
    if row.get("matched") is not True or row["mismatches"] or row["faults"]:
        raise ValueError("unmatched state or physical fault in paired layout")
    for arm in ("minus", "plus"):
        if type(row.get(arm + "_failed")) is not bool:
            raise ValueError("missing or invalid failure flag")
        for name in ("peak", "prob", "progress"):
            key = f"{arm}_{name}"
            value = row.get(key)
            if type(value) not in (float, int) or not math.isfinite(value) or (name == "peak" and value < 0):
                raise ValueError(f"missing or invalid {key}")
    if not 0 <= row["minus_prob"] < row["plus_prob"] <= 1:
        raise ValueError("expected strictly ordered hard-hit probabilities")


def _read(path, sha):
    digest = hashlib.sha256()
    groups = defaultdict(dict)
    meta = {}
    if Path(path).suffix == ".partial":
        raise ValueError("unfinished paired export")
    with Path(path).open("rb") as stream:
        for line, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                row = json.loads(raw, object_pairs_hook=_unique)
                _check(row, sha)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"invalid pair on line {line} ({exc})") from exc
            layout, lane = row["layout"], row["lane"]
            spec = row["tick"], row["layout_pairs"], row["unusable"]
            if meta.setdefault(layout, spec) != spec or lane in groups[layout]:
                raise ValueError(f"inconsistent anchor or repeated lane in layout {layout}")
            groups[layout][lane] = row
    if not groups:
        raise ValueError("empty paired export")
    if max(groups) - min(groups) + 1 != len(groups) or len({n + k for _, n, k in meta.values()}) != 1:
        raise ValueError("expected consecutive seeds and constant environment count")
    for layout, lanes in groups.items():
        if meta[layout][0] != anchor_tick(layout):
            raise ValueError("unexpected anchor tick")
        if len(lanes) != meta[layout][1] or any(row["layouts"] != len(groups) for row in lanes.values()):
            raise ValueError("incomplete paired export, rerun collection")
    return groups, digest.hexdigest()


def _summarize(groups, sha, fingerprint):
    rows = [row for lanes in groups.values() for row in lanes.values()]
    toys = rows[0]["toys"]
    if any(row["toys"] != toys for row in rows):
        raise ValueError("cannot pool toy densities")
    n = len(rows)
    scores = dict(protocol=PROTOCOL, checkpoint_sha256=sha, pairs_sha256=fingerprint,
                  toys=toys, layouts=len(groups), first_seed=min(groups), last_seed=max(groups),
                  pairs=n, min_layout_pairs=min(map(len, groups.values())),
                  unusable=sum(next(iter(lanes.values()))["unusable"] for lanes in groups.values()))
    for arm in ("minus", "plus"):
        hits = [r[arm + "_peak"] > 60. for r in rows]
        failed = [r[arm + "_failed"] for r in rows]
        scores[arm + "_hard_rate"] = sum(hits) / n
        scores[arm + "_mean_probability"] = math.fsum(r[arm + "_prob"] for r in rows) / n
        scores[arm + "_mean_peak_n"] = math.fsum(r[arm + "_peak"] for r in rows) / n
        scores[arm + "_failure_rate"] = sum(failed) / n
        scores[arm + "_adverse_rate"] = sum(h or f for h, f in zip(hits, failed, strict=True)) / n
        scores[arm + "_progress_m"] = math.fsum(r[arm + "_progress"] for r in rows) / n

    # A positive label means only the higher-ranked arm had a hard hit.
    # Tied labels still penalize overconfident risk differences.
    correct = discordant = wins = losses = 0
    error = 0.
    for lanes in groups.values():
        vote = 0
        for row in lanes.values():
            direction = (row["plus_peak"] > 60.) - (row["minus_peak"] > 60.)
            vote += direction
            correct += direction > 0
            discordant += abs(direction)
            delta = row["plus_prob"] - row["minus_prob"]
            error += (delta - direction) ** 2
        wins += vote > 0
        losses += vote < 0

    # One vote per non-tied layout. Lanes in a layout are not independent.
    count = wins + losses
    sign_p = sum(math.comb(count, i) for i in range(wins, count + 1)) / (1 << count)
    scores.update(discordant=discordant, correct=correct, concordance=correct / discordant if discordant else 0.,
                  delta_bss=1. - error / discordant if discordant else None,
                  layout_wins=wins, layout_losses=losses, layout_sign_p=sign_p)
    return scores


def _checks(s):
    """Fixed experiment thresholds, with no CLI override."""
    return {
        f"need at least {MIN_LAYOUTS} layouts": s["layouts"] >= MIN_LAYOUTS,
        f"need at least {MIN_PER_LAYOUT} pairs per layout": s["min_layout_pairs"] >= MIN_PER_LAYOUT,
        f"need at least {MIN_PAIRS} pairs": s["pairs"] >= MIN_PAIRS,
        f"need at least {MIN_DISCORDANT} discordant pairs": s["discordant"] >= MIN_DISCORDANT,
        f"concordance below {MIN_CONCORDANCE}": s["concordance"] >= MIN_CONCORDANCE,
        "no positive skill over a zero risk difference": s["delta_bss"] is not None and s["delta_bss"] > 0.,
        f"layout sign test above {MAX_SIGN_P}": s["layout_sign_p"] <= MAX_SIGN_P,
        "more failed episodes": s["minus_failure_rate"] <= s["plus_failure_rate"],
        "no reduction in hard hits or failure combined": s["minus_adverse_rate"] < s["plus_adverse_rate"],
        "insufficient progress": (s["minus_progress_m"] > 0.
                                  and s["minus_progress_m"] + MAX_PROGRESS_LOSS_M >= s["plus_progress_m"]),
    }


def validate_pairs(path, checkpoint_path):
    """Read original rows on every invocation. Never accept a saved pass flag."""
    try:
        with Path(checkpoint_path).open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        groups, fingerprint = _read(path, sha)
        scores = _summarize(groups, sha, fingerprint)
    except (OSError, OverflowError) as exc:
        raise ValueError(f"cannot verify paired observations ({exc})") from exc
    failures = [reason for reason, passed in _checks(scores).items() if not passed]
    if failures:
        raise ValueError("paired direction gate rejected " + json.dumps(dict(**scores, failures=failures)))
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
