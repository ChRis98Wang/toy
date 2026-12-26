"""Pair C0/P/S/W evaluation JSONs offline. CSV rates and rate differences are fractions."""
import argparse
import csv
import json
import math
from pathlib import Path
from unicodedata import east_asian_width

if __package__:
    from .mix_i_quality import IMPACT_ARMS, LEVELS, _evaluation, compare
else:
    from mix_i_quality import IMPACT_ARMS, LEVELS, _evaluation, compare

SEEDS = [890001, 890002, 890003]
PANELS = (
    {"goal_rate": "到达%", "gentle_goal_rate": "轻碰达标%", "fall_rate": "跌倒%",
     "events_per_episode": "碰/局", "events_per_net_m": "碰/净米", "mean_peak_n": "峰力N",
     "first_forward_mps": "前速m/s"},
    {"landing_observed_error_cm": "教师点误差cm", "landing_coverage": "落足覆盖%",
     "candidate_touchdown_error_cm": "自选点误差cm", "candidate_touchdown_coverage": "自选覆盖%",
     "swing_hit_leg_tick_rate": "摆动触碰%",
     "swing_hard_leg_tick_rate": "摆动重碰%", "wheel_hard_rate": "轮重碰%"},
)
FIELDS = tuple(k for panel in PANELS for k in panel) + (
    "clean_goal_rate", "arrival_events_only_rate", "arrival_peak_only_rate", "arrival_both_rate",
    "candidate_safe_available_rate", "candidate_supported_safe_rate", "candidate_selected_rate",
    "candidate_safe_selected_rate", "swing_hit_rate", "swing_hard_rate", "wheel_hit_rate",
    "front_hit_rate", "front_hard_rate", "rear_hit_rate", "rear_hard_rate",
)


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _trial(path, through, reference):
    manifest = _read(path / "manifest.json")
    if manifest.get("impact_terms") != IMPACT_ARMS[path.name]:
        raise ValueError(f"{path}: unexpected impact_terms")
    for key in ("source", "ref", "teacher", "robot"):
        if not manifest.get(key) or manifest[key] != reference.get(key):
            raise ValueError(f"{path}: missing or mismatched {key} vs C0")
    report = _read(path / f"report-{through}.json")
    if report["health"]["through"] != through or not report.get("student") or not report.get("verdict"):
        raise ValueError(f"{path}: incomplete or stale report for {through}")
    return report


def _level(folder, through, toys, student, control):
    data = _read(folder / f"eval-{through}-{toys}" / "evaluation.json")
    seeds, core = _evaluation(data)
    result, = data["results"]
    if (data["toys"] != toys or data["num_envs"] != 128 or seeds != SEEDS
            or data.get("start_mode") != "standard"):
        raise ValueError(f"{folder}/{toys}: expected standard start and seeds {SEEDS} × 128")
    if result.get("iteration") != through or result.get("sha256") != student:
        raise ValueError(f"{folder}/{toys}: wrong student or iteration")
    for key in ("ablate_candidate", "ablate_plan", "ablate_risk", "profile", "mixed_variant",
                "depth_probe", "memory_probe", "foot_read", "student_navigation_dr"):
        if control is not None and data.get(key) != control.get(key):
            raise ValueError(f"{folder}/{toys}: different {key} vs C0")
    # Reuse the trial gates for DR, geometry, faults, speed and layout matching.
    wins = compare(control, data)["paired_wins"] if control is not None else None
    summary = result["summary"]
    values = {key: core.get(key, summary.get(key)) for key in FIELDS}
    for key, value in values.items():
        if value is None:
            continue
        rate = key.endswith(("_rate", "_coverage"))
        if (type(value) not in (float, int) or not math.isfinite(value)
                or (rate and not 0 <= value <= 1) or (key != "first_forward_mps" and value < 0)):
            raise ValueError(f"{folder}/{toys}: invalid {key}")
    return data, values, wins


def collect(out, through=300, groups=tuple(IMPACT_ARMS)):
    """Always load the control, even if only the treatment groups are listed."""
    if not set(groups) <= IMPACT_ARMS.keys() or len(set(groups)) != len(groups):
        raise ValueError("Expected unique groups from C0,P,S,W")
    reference = _read(out / "C0/manifest.json")
    order = ["C0", *(g for g in IMPACT_ARMS if g != "C0" and g in groups)]
    trials = {g: _trial(out / g, through, reference) for g in order}
    rows = []
    for toys in LEVELS:
        control = None
        for group, report in trials.items():
            data, values, wins = _level(out / group, through, toys, report["student"], control)
            if control is None:
                control, base = data, values
            row = dict(toys=toys, group=group, through=through, verdict=report["verdict"], paired_wins=wins,
                       student=report["student"], source=reference["source"], ref=reference["ref"],
                       teacher=reference["teacher"], robot=reference["robot"])
            for key, value in values.items():
                row[key] = value
                row["delta_" + key] = value - base[key] if value is not None and base[key] is not None else None
            rows.append(row)
    return rows


def _cell(row, key):
    value, delta = row[key], row["delta_" + key]
    if value is None:
        return "—"
    scale = 100 if key.endswith(("_rate", "_coverage")) else 1
    digits = 3 if key.endswith(("_mps", "_tick_rate", "_net_m")) else 2
    number = f"{value * scale:.{digits}f}"
    if row["group"] == "C0":
        return number
    difference = f"{delta * scale:+.{digits}f}" if delta is not None else "—"
    return f"{number}({difference})"


def display(rows):
    print(f"第 {rows[0]['through']} 轮，种子 890001–890003，每档 3 × 128 局。审核结论相对迁移前。")
    for row in rows:
        if row["toys"] == LEVELS[0]:
            print(f"  {row['group']}  {row['verdict']}")
    print("括号内为该组减 C0，率差用百分点，— 表示无数据。同降图为碰撞次数和峰力均下降的布局数。")
    print("落足误差按首次承重统计，摆动按腿和控制步统计，轮重碰按回合统计。")

    def width(text):
        return sum(2 if east_asian_width(c) in ("F", "W") else 1 for c in text)

    for i, panel in enumerate(PANELS):
        print()
        table = [["玩具", "组", *panel.values()]]
        if not i:
            table[0].append("同降图")
        for row in rows:
            cells = [str(row["toys"]), row["group"], *(_cell(row, key) for key in panel)]
            if not i:
                cells.append("—" if row["paired_wins"] is None else f"{row['paired_wins']}/3")
            table.append(cells)
        widths = [max(map(width, column)) for column in zip(*table)]
        for line in table:
            print("  ".join(" " * (w - width(cell)) + cell for w, cell in zip(widths, line)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--through", choices=(300, 1800), type=int, default=300)
    parser.add_argument("--groups", default=",".join(IMPACT_ARMS), help="Comma-separated subset. C0 is always included.")
    parser.add_argument("--csv", type=Path, help="New CSV file. Missing metrics are left blank.")
    args = parser.parse_args(argv)
    try:
        rows = collect(args.out, args.through, args.groups.split(","))
        if args.csv:
            with args.csv.open("x", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        display(rows)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
