"""Summarize completed episodes per Toy mixed run, actual toy count and controller."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


COUNTS = ("goals", "clean_goals", "gentle_goals", "timeouts")
MEANS = ("events_per_episode", "mean_peak_n")


def read_rows(lines):
    """A restart can append replacement iterations after the last checkpoint."""
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if not line.endswith("\n"):
                print(f"Ignoring unfinished line {number}", file=sys.stderr)
                break
            raise
        if row.get("curriculum") != "mixed":
            continue
        groups = {"student": row["student_only"], "teacher": row["teacher_only"]}
        # Only student episodes have per-domain counters. Do not estimate
        # subgroup clean goals or forces using the pooled mean.
        for domain in ("full", "weak"):
            prefix = f"dr_{domain}_"
            if prefix + "episodes" in row:
                groups[f"student/{domain}"] = {key: row.get(prefix + key)
                                               for key in ("episodes", *COUNTS, *MEANS)}
        while rows and rows[-1][0] >= row["iteration"]:
            rows.pop()
        rows.append((row["iteration"], row["mixed_variant"], row["toys"], groups))
    return rows


def summarize(rows):
    """Use the number of finished episodes as weight, including for force means."""
    totals = defaultdict(lambda: dict.fromkeys(("episodes", *COUNTS, *MEANS), 0))
    for _, variant, toys, groups in rows:
        for controller, sample in groups.items():
            n = sample["episodes"]
            if not n:
                continue
            bucket = totals[variant, toys, controller]
            bucket["episodes"] += n
            for key in (*COUNTS, *MEANS):
                if sample.get(key) is None or bucket[key] is None:
                    bucket[key] = None
                else:
                    bucket[key] += sample[key] * (n if key in MEANS else 1)
    for bucket in totals.values():
        for key in (*COUNTS, *MEANS):
            if bucket[key] is not None:
                bucket[key] /= bucket["episodes"]
    return totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Run directory or metrics.jsonl")
    parser.add_argument("--last", type=int, help="Use only the last N mixed iterations of each run")
    args = parser.parse_args(argv)
    if args.last is not None and args.last < 1:
        parser.error("--last must be positive")
    for path in args.runs:
        if path.is_dir():
            path = path / "metrics.jsonl"
        with path.open(encoding="utf-8") as src:
            rows = read_rows(src)
        if not rows:
            parser.error(f"{path}: no mixed curriculum records")
        if args.last:
            rows = rows[-args.last:]
        print(f"{path}  #{rows[0][0]}..#{rows[-1][0]}")
        totals = summarize(rows)
        if not totals:
            print("No completed episodes yet.")
            continue
        print("Mix Toys Controller          N     Goal    Clean   Gentle  Timeout  Events/ep  PeakAvg(N)")
        for (variant, toys, role), data in sorted(totals.items()):
            rates = " ".join(f"{data[k]:8.2%}" if data[k] is not None else "       -" for k in COUNTS)
            means = " ".join(f"{data[k]:10.3f}" if data[k] is not None else "         -" for k in MEANS)
            print(f"{variant:>3} {toys:4} {role:12} {data['episodes']:8} {rates} {means}")


if __name__ == "__main__":
    main()
