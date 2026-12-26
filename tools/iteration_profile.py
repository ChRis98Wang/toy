"""Summarize recent, contiguous student iterations from a live or archived log."""
import argparse
import json
import statistics
from pathlib import Path


def _backwards(src):
    """Read only the tail, keeping partial lines as bytes across block boundaries."""
    pos = src.seek(0, 2)
    carry = b""
    while pos:
        size = min(pos, 65536)
        pos -= size
        src.seek(pos)
        lines = (src.read(size) + carry).split(b"\n")
        carry = lines[0]
        yield from reversed(lines[1:])
    yield carry


def recent(path, last):
    rows = []
    with (path / "metrics.jsonl" if path.is_dir() else path).open("rb") as src:
        for index, line in enumerate(_backwards(src)):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if index == 0:  # Writer may not have finished the last line.
                    continue
                raise
            if rows and (row.get("pid") != rows[-1].get("pid")
                         or row["iteration"] + 1 != rows[-1]["iteration"]):
                break
            rows.append(row)
            if len(rows) == last:
                break
    if not rows:
        raise ValueError("No complete iterations")
    return rows[::-1]


def report(rows):
    # A save occurs after logging. The *next* row records its full duration.
    wall, post_update = [], []
    for i, row in enumerate(rows):
        duration = rows[i + 1].get("previous_iteration_s") if i + 1 < len(rows) else None
        if duration is not None:
            post_update.append(max(0., duration - row["wall_elapsed_s"]))
        wall.append(duration if duration is not None else row["wall_elapsed_s"])
    steps = sum(r["num_envs"] * r["rollout"] for r in rows)
    split = sorted({k for r in rows for k in r if k.startswith("sample_") and k.endswith("_s")
                    and k != "sample_s"})
    profiled = sum(any(k in r for k in split) for r in rows)
    print(f"PID {rows[-1].get('pid', '?')}  #{rows[0]['iteration']}..#{rows[-1]['iteration']}"
          f"  {steps / sum(wall):,.0f} steps/s  profiled {profiled}/{len(rows)}")
    print(f"Wall: {len(post_update)} full, {len(rows) - len(post_update)} through update only")
    if "odometry_replay" in rows[-1]:
        last = rows[-1]
        print("Odometry", last["odometry_replay"], "probe dense/packed (ms)",
              last.get("odometry_dense_ms", "-"), last.get("odometry_packed_ms", "-"))
    if any("torch_cache_trim" in r for r in rows):
        print("Cache trims", sum(bool(r.get("torch_cache_trim")) for r in rows))
    # The KL value can belong to a rejected replay. Count actual stops and
    # committed epochs independently, excluding iterations without PPO samples.
    ppo = [r for r in rows if r.get("ppo_samples", 0) > 0]
    stops = [r["ppo_kl_stop"] for r in ppo if isinstance(r.get("ppo_kl_stop"), bool)]
    if stops:
        print(f"PPO KL stops {sum(stops)}/{len(stops)} ({statistics.mean(stops):.1%})")
    for field, label in (("ppo_epochs", "applied epochs"), ("ppo_approx_kl", "last replay KL")):
        values = [r[field] for r in ppo if r.get(field) is not None]
        if values:
            print(f"PPO {label} median {statistics.median(values):.5g} (n={len(values)})")
    print(f"{'seconds':<25} {'n':>5} {'median':>9} {'p95':>9} {'mean':>9}")
    derived = {"wall": wall, "post_update_s": post_update,
               "without_layout_s": [dt for dt, row in zip(wall, rows) if row.get("layout_build_s") == 0.]}
    for key in (*derived, "sample_s", "update_s", "layout_build_s", *split):
        values = derived[key] if key in derived else [r[key] for r in rows if key in r]
        if values:
            p95 = statistics.quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
            print(f"{key:<25} {len(values):5} {statistics.median(values):9.4f} {p95:9.4f}"
                  f" {statistics.mean(values):9.4f}")
    for label, keys in (("Device sampled", ("device_sample_used_mib", "device_update_used_mib")),
                        ("Torch allocated", ("torch_peak_mib",)), ("Torch reserved", ("torch_reserved_peak_mib",))):
        peak = max((r[k] for r in rows for k in keys if k in r), default=None)
        if peak is not None:
            print(f"{label} peak {peak:.1f} MiB")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Training directory or metrics.jsonl")
    parser.add_argument("--last", type=int, default=100)
    args = parser.parse_args(argv)
    if args.last < 1:
        parser.error("--last must be positive")
    try:
        report(recent(args.path, args.last))
    except (OSError, ValueError, KeyError, ZeroDivisionError) as error:
        parser.error(f"{args.path}: {error}")


if __name__ == "__main__":
    main()
