"""Read progress and complete metric records for a single V5-Direct run."""
import argparse
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import time

CODE = Path(__file__).resolve().parents[1]
WORK = CODE.parent
RUNS = WORK / "runs"
OUTPUT = WORK / "evidence/play"
LEGS = ("fl", "fr", "rl", "rr")
OUTCOMES = ("goals", "clean_goals", "gentle_goals", "falls", "outside", "timeouts", "faults")


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_dir(name):
    path = Path(os.path.abspath(Path(name).expanduser()))
    if path.parent != RUNS or path.resolve() != path:
        raise argparse.ArgumentTypeError(f"Use an unlinked direct child of {RUNS}")
    return path


def source(run, name):
    path = run / name
    if path.is_symlink():
        raise ValueError(f"Refusing symlink {path}")
    return path


def read(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


def store(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(value, output, allow_nan=False, indent=2)
            output.write("\n")
            output.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def option(args, flag):
    for i, item in enumerate(args):
        if item == flag:
            return args[i + 1]
        if item.startswith(flag + "="):
            return item[len(flag) + 1:]
    raise ValueError(flag)


def matches(pid, run):
    try:
        proc = Path(f"/proc/{int(pid)}")
        if proc.stat().st_uid != os.getuid():
            return False
        args = [os.fsdecode(x) for x in (proc / "cmdline").read_bytes().split(b"\0")]
        cwd = (proc / "cwd").readlink()
        return ("--v5-direct" in args and option(args, "-m") == "forget_me_not.t1.rl_finetune"
                and (cwd / option(args, "--toy-root")).resolve() == CODE
                and (cwd / option(args, "--out")).resolve() == run)
    except (ValueError, TypeError, IndexError, OSError):
        return False


def lastrows(path, count=25):
    try:
        with path.open("rb") as stream:
            end = stream.seek(0, os.SEEK_END)
            chunks = deque()
            newlines = 0
            while end and newlines <= count:
                size = min(end, 64 * 1024)
                end -= size
                stream.seek(end)
                chunk = stream.read(size)
                newlines += chunk.count(b"\n")
                chunks.appendleft(chunk)
    except FileNotFoundError:
        return []
    lines = b"".join(chunks).split(b"\n")[:-1]
    if end:
        lines = lines[1:]
    return [json.loads(line) for line in lines[-count:] if line.strip()]


def outcomes(rows, key):
    counts = [row[key] for row in rows if key in row]
    episodes = sum(row["episodes"] for row in counts)
    result = {name: sum(row[name] for row in counts if name in row)
              for name in OUTCOMES if any(name in row for row in counts)}
    return dict(episodes=episodes, counts=result,
                rates={name: value / episodes if episodes else None for name, value in result.items()})


def risk_evidence(rows):
    toy = [row for row in rows if row.get("toys", 0) > 0]
    result = {}
    for leg in LEGS:
        pairs = sum(row.get(f"v5_{leg}_pairs", 0) for row in toy)
        correct = sum(row.get(f"v5_{leg}_correct", 0) for row in toy)
        result[leg] = dict(pairs=pairs, correct=correct, accuracy=correct / pairs if pairs else None)
    assessments = sum(foot["pairs"] for foot in result.values())
    status = "paired_evidence" if assessments else "unassessed_no_pairs" if toy else "unassessed_empty_course"
    return dict(status=status, toy_iterations=len(toy), per_foot=result)


def snapshot(run):
    progress = read(source(run, "progress.json")) or {}
    card = dict(updated=stamp(), run=str(run), code=str(CODE), status="waiting", **{
        "training_progress": progress, "manifest": read(source(run, "rl.json")),
        "fixture_only": source(run, "FIXTURE_ONLY.txt").is_file(),
    })
    card["status"] = progress.get("status", "waiting")
    if card["status"] == "running" and not matches(progress.get("pid"), run):
        card["status"] = "process_missing_or_mismatched"
    for label in ("replay", "offline"):
        card[f"latest_{label}"] = read(OUTPUT / run.name / f"{label}_latest.json")
    rows = lastrows(source(run, "metrics.jsonl"))
    if rows:
        last = rows[-1]
        card["latest_iteration"] = last["iteration"]
        card["latest_metrics"] = {key: value for key, value in last.items() if key in {
            "steps", "layout", "toys", "teacher_fraction", "ik_alpha", "ik_next_alpha", "risk_beta", "v4_beta",
            "device", "control_hz", "physics_hz", "assisted", "risk_supervision", "next_toys",
            "deterministic_lanes", "sampled_lanes", "deterministic_forward_mps", "sampled_forward_mps",
            "ppo_samples", "student_updates", "gpu_peak_mib", "steps_per_second", "wall_steps_per_second",
            "global_envs", "rollout", "student_only", "student_all", "dr_physics_full_target",
            "dr_vision_heavy_target",
        } or key.startswith(("gait_", "fork_", "traj_", "ik_", "v5_", "v4_"))}
        card["recent"] = dict(first_iteration=rows[0]["iteration"], last_iteration=last["iteration"],
                              deterministic=outcomes(rows, "student_only"), all_lanes=outcomes(rows, "student_all"),
                              risk=risk_evidence(rows))
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=run_dir)
    parser.add_argument("--watch", action="store_true", help="Print every 15 seconds in the foreground")
    parser.add_argument("--save", action="store_true", help="Publish evidence/play/<run>/monitor.json")
    args = parser.parse_args()
    while True:
        card = snapshot(args.run)
        if args.save:
            out = OUTPUT / args.run.name
            out.mkdir(parents=True, exist_ok=True)
            store(out / "monitor.json", card)
        print(json.dumps(card, indent=None if args.watch else 2, allow_nan=False), flush=True)
        if not args.watch or card["status"] not in ("running", "waiting"):
            return
        time.sleep(15)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
