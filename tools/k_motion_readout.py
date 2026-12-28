"""Inspect existing K metrics without loading a model or touching the simulator."""
import argparse
from collections import defaultdict, deque
import json
import math
from pathlib import Path
from statistics import median

ROUTES = ("time", "hard", "field", "history", "history_hard", "map", "wheel", "writes")


def number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def summary(rows):
    """Per-iteration medians, never impute a missing or undefined indicator."""
    def middle(key, scale=1.):
        values = [r[key] for r in rows if number(r.get(key))]
        unit = "%" if scale == 100 else ""
        return f"{median(values) * scale:.4g}{unit}" if values else "—"

    print(f"  #{rows[0]['iteration']}–{rows[-1]['iteration']}  "
          f"预警 AP {middle('lead80_ap', 100)}  基准 {middle('lead80_base_rate', 100)}  "
          f"BSS {middle('lead80_bss')}  误报≤1% 召回 {middle('lead80_recall_at_fpr01', 100)}")
    print(f"  预警阈值 5%    召回 {middle('lead80_recall', 100)}  误报 {middle('lead80_fpr', 100)}  "
          f"精确率 {middle('lead80_precision', 100)}")
    print(f"  120 ms 重碰 BSS {middle('future_hard_bss')}  "
          f"通用图得分 {middle('probe_map_skill')}  后轮总成图得分 {middle('probe_wheel_skill')}")
    probes = [r for r in rows if r.get("action_probe_steps", 0)]
    if not probes:
        print("  这段日志没有动作遮挡记录，无法判断控制依赖。")
        return
    count = sum(int(r.get("action_probe_prehard_legs", 0)) for r in probes)
    print(f"  {len(probes)} 次抽查，重碰前正例 {count} 腿窗，回放最大误差中位数 "
          f"{middle('action_probe_replay_max_rad', 1000)} mrad")
    print("  遮挡后的关节变化（mrad）    全部 / 重碰前 / 同腿负例")
    for channel in ROUTES:
        key = "action_" + channel
        if any(key + "_mae_rad" in r for r in probes):
            print(f"    {channel:15}  " + " / ".join(middle(f"{key}_{suffix}_rad", 1000)
                                                   for suffix in ("mae", "prehard", "negative")))
    print(f"  相对控制梯度的投影    逐腿 {middle('temporal_control_projection')}  "
          f"地图 {middle('field_control_projection')}")


def read(path, last):
    rows = deque(maxlen=last)
    with path.open("rb") as f:
        for n, line in enumerate(f, 1):
            try:
                data = json.loads(line)
            except (ValueError, UnicodeError):
                if not line.endswith(b"\n"):  # a live writer may still be appending
                    break
                raise ValueError(f"{path} line {n} is malformed") from None
            if data.get("k_inputs") and "iteration" in data:
                if "lead80_base_rate" not in data and data.get("lead80_samples") and "lead80_positives" in data:
                    data["lead80_base_rate"] = data["lead80_positives"] / data["lead80_samples"]
                rows.append(data)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["k_inputs"], r.get("risk_grad_mode", "shared"), r.get("toys"),
                r.get("dr_physics_full_target"), r.get("dr_vision_heavy_target"))].append(r)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="metrics.jsonl or a run directory")
    parser.add_argument("--last", type=int, default=1000, help="Trailing K iterations per file")
    args = parser.parse_args()
    if args.last < 1:
        parser.error("--last must be positive")
    print("各项取逐轮中位数，— 表示缺数据。动作变化只表示输入影响。")
    found = False
    for path in args.logs:
        for log in sorted(path.rglob("metrics.jsonl")) if path.is_dir() else [path]:
            groups = read(log, args.last)
            for (mode, grad, toys, full, heavy), rows in groups.items():
                if mode == "pure":
                    continue  # no direct risk input
                found = True
                print(f"\n{log}  {mode}/{grad}  玩具 {toys}  物理/视觉目标 {full}/{heavy}")
                summary(rows)
    if not found:
        print("未找到含 k_inputs 的非 Pure 日志。")


if __name__ == "__main__":
    main()
