"""Read-only training diagnostics for synchronized 4+4 Toy critic runs."""

import argparse
import json
import math
from collections import Counter, deque
from pathlib import Path

WINDOWS = ("toy_80_120_rear_hard_", "toy_120_200_rear_hard_")


def _plan(root, heads):
    spec = json.loads((root / "rl.json").read_text())
    expected = "privileged" if heads == 1 else "privileged-split"
    if (
        spec.pop("critic", None) != expected
        or spec.pop("value_heads", None) != heads
        or not spec.get("anticipate_toys")
        or spec.get("world_size") != 4
        or not spec.get("source_sha256")
    ):
        raise ValueError(f"Expected 4-GPU {expected} with toy anticipation at {root}")
    weights = spec.setdefault("adv_weights", [1., 1., 1.])
    if (not isinstance(weights, list) or len(weights) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in weights)):
        raise ValueError("Invalid adv_weights")
    return spec


def _rows(root, plan, critic):
    previous = 0
    with (root / "metrics.jsonl").open() as stream:
        for line in stream:
            if not line.endswith("\n"):  # writer still appending
                break
            row = json.loads(line)
            i = row["iteration"]
            weights = [row.get(f"adv_{name}_weight") for name in ("navigation", "fall", "toy")]
            if weights == [None] * 3:
                weights = [1., 1., 1.]  # legacy runs
            if weights != plan["adv_weights"]:
                raise ValueError(f"Unexpected adv_weights at {i} in {root}")
            if (
                i != previous + 1
                or row["critic"] != critic
                or row["source_sha256"] != plan["source_sha256"]
                or row["world_size"] != 4
                or row["rank"] != 0
                or row["episode_scope"] != "global"
                or row["anticipation_scope"] != "global"
                or row["teacher_fraction"] != 0
                or row["dr_physics_full_target"] != 1
                or row["dr_vision_heavy_target"] != 1
                or row["vision_dr"] != "v25"
                or row["dr_profile"] != "deploy"
            ):
                raise ValueError(
                    f"Unexpected run or non-contiguous training log in {root} at {i}"
                )
            yield row
            previous = i


def _counts(row):
    ep = row["student_only"]
    c = Counter(
        {
            k: ep[k]
            for k in ("episodes", "goals", "gentle_goals", "falls", "outside", "faults")
        }
    )
    if ep["episodes"]:
        for k in ("events_per_episode", "mean_peak_n"):
            c[k] = ep[k] * ep["episodes"]
    for w in WINDOWS:
        for k in ("samples", "positives"):
            c[w + k] = row[w + k]
        if row[w + "samples"]:
            c[w + "sse"] = row[w + "brier"] * row[w + "samples"]
    return c


def _ratio(num, denom):
    return num / denom if denom else None


def _report(c):
    n = c["episodes"]
    out = {"episodes": n, "faults": c["faults"]}
    for k in ("goal", "gentle_goal", "fall", "outside"):
        out[k + "_rate"] = _ratio(c[k if k == "outside" else k + "s"], n)
    for k in ("events_per_episode", "mean_peak_n"):
        out[k] = _ratio(c[k], n)
    for w in WINDOWS:
        p = w + "cross01_"
        out[w.rstrip("_")] = {
            "windows": c[w + "samples"],
            "positives": c[w + "positives"],
            "brier": _ratio(c[w + "sse"], c[w + "samples"]),
            "paired_budget_iters": c[p + "iters"],
            "paired_positives": c[p + "positives"],
            "recall": _ratio(c[p + "tp"], c[p + "positives"]),
            "fpr": _ratio(c[p + "fp"], c[p + "samples"] - c[p + "positives"]),
            "precision": _ratio(c[p + "tp"], c[p + "tp"] + c[p + "fp"]),
        }
    return out


def compare(a, b, last=600):
    plan = _plan(a, 1)
    other = _plan(b, 3)
    if plan != other:
        keys = [
            k for k in sorted(plan.keys() | other.keys()) if plan.get(k) != other.get(k)
        ]
        raise ValueError(f"Different RL settings: {keys}")
    if last <= 0:
        raise ValueError("Expected --last > 0")
    history = deque(maxlen=last)
    for x, y in zip(_rows(a, plan, "privileged"), _rows(b, plan, "privileged-split")):
        if any(
            x[k] != y[k]
            for k in ("iteration", "seed", "layout", "toys", "global_envs", "rollout")
        ):
            raise ValueError(
                f"Unpaired layouts or budget at iteration {x['iteration']}"
            )
        if x["iteration"] < plan.get("front_square_from", 1):
            continue
        if any(row.get("front_square", False) != plan.get("front_square", False) for row in (x, y)):
            raise ValueError(f"Unpaired Toy geometry at iteration {x['iteration']}")
        counts = [_counts(x), _counts(y)]
        for w in WINDOWS:
            p = w + "cross01_"
            # Compare cutoffs on the same iterations. No positives can make
            # cross-fit diagnostics unavailable, which must not read as 0%.
            if p + "samples" in x and p + "samples" in y:
                for c, row in zip(counts, (x, y)):
                    c[p + "iters"] = 1
                    for k in ("samples", "positives", "tp", "fp"):
                        c[p + k] = row[p + k]
        history.append((x["iteration"], x["toys"], counts))
    if not history:
        raise ValueError("No complete common iterations yet")
    rows = {}
    for toys in sorted({item[1] for item in history}):
        totals = [Counter(), Counter()]
        steps = 0
        for _, level, counts in history:
            if toys == level:
                steps += 1
                for total, c in zip(totals, counts):
                    total.update(c)
        rows[toys] = {
            "iterations": steps,
            "single": _report(totals[0]),
            "split": _report(totals[1]),
        }
    return {
        "scope": "training_only",
        "adv_weights": plan["adv_weights"],
        "source_sha256": plan["source_sha256"],
        "iterations": [history[0][0], history[-1][0]],
        "by_toys": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("single", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--last", type=int, default=600)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.single, args.split, args.last), indent=2, allow_nan=False
        )
    )
