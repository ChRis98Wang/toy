"""Bounded, validation-gated curriculum. Does not touch the held-out test split."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

from .tasks import TASKS

LEVELS = (0, 4, 8, 16, 32, 64, 96)


def advance(level, streak, report):
    """Two consecutive clean paired passes. Require both phases at empty start."""
    if report["protocol"] != "strict" or report["episodes"] != 40 or report["toys"] != level:
        raise ValueError("Expected the complete 20-layout strict paired validation set")
    phases = [report["phases"][str(p)] for p in (0., .5)]
    if any(p["episodes"] != 20 for p in phases):
        raise ValueError("Imbalanced phase coverage")
    passed = (min(p["clean_goal_rate"] for p in phases) >= .98 if level == 0
              else report["clean_goal_rate"] >= .65)
    streak = streak + 1 if passed else 0
    if streak < 2:
        return level, streak
    idx = LEVELS.index(level) + 1
    return (LEVELS[idx] if idx < len(LEVELS) else None), 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=tuple(TASKS), default=next(iter(TASKS)))
    p.add_argument("--asset", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--blocks", type=int, required=True, help="maximum training + validation rounds")
    p.add_argument("--iters", type=int, required=True, help="updates per training round")
    p.add_argument("--level", type=int, choices=LEVELS, default=0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--first-layout", type=int, default=2000)
    init = p.add_mutually_exclusive_group()
    for key in ("teacher", "init-from", "resume"):
        init.add_argument("--" + key, type=Path)
    a = p.parse_args()
    if min(a.blocks, a.iters, a.num_envs) < 1 or a.first_layout <= 450:
        p.error("Counts must be positive and training layouts must begin above 450")
    stage = TASKS[a.task][0]
    if not a.resume and (bool(a.teacher) != (stage == "distill") or bool(a.init_from) != (stage == "finetune")):
        p.error("Use --teacher for new distillation or --init-from for new fine-tuning")
    start = monotonic()
    a.out.mkdir(parents=True, exist_ok=False)
    level, streak, resume = a.level, 0, a.resume
    common = ["--device", a.device, "--asset", str(a.asset)]
    for i in range(a.blocks):
        dest = a.out / f"block-{i:04d}-{level:02d}"
        call = [sys.executable, "-m", "planc_ppo.train", *common, "--task", a.task,
                "--num-envs", str(a.num_envs), "--iters", str(a.iters), "--out", str(dest),
                "--seed", str(a.seed+i), "--layout-seed", str(a.first_layout+i), "--toys", str(level)]
        if resume:
            call += ["--resume", str(resume)]
        elif a.teacher:
            call += ["--teacher", str(a.teacher)]
        elif a.init_from:
            call += ["--init-from", str(a.init_from)]
        subprocess.run(call, check=True)
        resume = dest / "latest.pt"
        output = dest / "validation.jsonl"
        subprocess.run([sys.executable, "-m", "planc_ppo.evaluate", *common, "--checkpoint", str(resume),
                        "--toys", str(level), "--output", str(output)], check=True)
        result, = json.loads(output.with_suffix(".summary.json").read_text())
        next_level, streak = advance(level, streak, result)
        train = json.loads((dest / "metrics.jsonl").read_text().splitlines()[-1])
        row = dict(task=a.task, block=i, checkpoint=str(resume), toys=level, streak=streak,
                   clean_goal_rate=result["clean_goal_rate"], next_level=next_level,
                   iteration=train["iteration"], chain_train_s=train["chain_wall_s"],
                   course_wall_s=monotonic()-start, validation_s=result["elapsed_s"])
        with (a.out / "course.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        level = next_level
        if level is None:
            break


if __name__ == "__main__":
    main()
