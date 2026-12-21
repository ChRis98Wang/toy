"""Read cumulative strict or contact windows from metrics.jsonl without loading a model."""

import argparse
import json
from collections import deque
from pathlib import Path


def describe(row):
    result = {key: row[key] for key in ("iteration", "seed", "toys")}
    if "strict_episodes" in row:
        n, g, w = (row["strict_" + key] for key in ("episodes", "successes", "window"))
        if not 0 <= g <= n <= w or w < 1:
            raise ValueError(f"Invalid strict counts at iteration {row['iteration']}")
        return dict(result, decision=row["strict_decision"], episodes=n, successes=g, window=w,
                    strict_rate=g / n if n else None, final_min=g / w, final_max=(g + w - n) / w,
                    more_successes_needed=max(0, (65 * w + 99) // 100 - g), remaining=w - n,
                    streak=row.get("strict_streak"), next_toys=row.get("strict_next_toys"))
    if "block_episodes" in row:
        result["decision"] = row["block_decision"]
        result.update((k, v) for k, v in row.items() if k.startswith("block_"))
        return result


def windows(lines, through=None, toys=None, last=5):
    # Every rollout repeats running totals. Only a decision closes a window.
    closed = deque(maxlen=last)
    current = None
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        if through is not None and row["iteration"] > through:
            continue
        if toys is not None and row["toys"] != toys:
            current = None
            continue
        current = describe(row)
        if current and current["decision"] in ("hold", "promote", "demote"):
            closed.append(current)
            current = None
    return dict(completed_windows=list(closed), open_window=current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--through", type=int, help="Last iteration included, normally the checkpoint iteration")
    parser.add_argument("--toys", type=int)
    parser.add_argument("--last", type=int, default=5)
    args = parser.parse_args()
    if args.last < 1:
        parser.error("--last must be positive")
    with args.metrics.open(encoding="utf-8") as f:
        print(json.dumps(windows(f, args.through, args.toys, args.last), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
