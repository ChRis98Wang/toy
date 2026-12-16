"""One real optimizer update per registered task, including both transfer paths."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from time import monotonic


def main():
    from .tasks import TASKS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--toys", type=int, default=0)
    a = p.parse_args()
    start = monotonic()
    a.out.mkdir(parents=True, exist_ok=False)
    done = {}
    for stage, student in [("teacher", "A"), ("distill", "A"), ("distill", "B"),
                           ("finetune", "A"), ("finetune", "B")]:
        task = next(k for k, v in TASKS.items() if v == (stage, student))
        out = a.out / task
        args = [sys.executable, "-m", "planc_ppo.train", "--task", task, "--asset", str(a.asset),
                "--num-envs", str(a.num_envs), "--device", a.device, "--toys", str(a.toys),
                "--iters", "1", "--profile", "--out", str(out)]
        if stage == "distill":
            args.extend(["--teacher", str(done["teacher", "A"])])
        if stage == "finetune":
            args.extend(["--init-from", str(done["distill", student])])
        then = monotonic()
        subprocess.run(args, check=True)
        row = json.loads((out / "metrics.jsonl").read_text())
        if not (math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0):
            raise RuntimeError(f"No finite policy gradient for {task}")
        for name in ("policy.pt", "latest.pt"):
            if not (out / name).stat().st_size:
                raise RuntimeError(f"Missing artifact for {task}: {name}")
        done[stage, student] = out / "latest.pt"
        with (a.out / "smoke.jsonl").open("a") as log:
            print(json.dumps(dict(task=task, wall_s=monotonic()-then, total_s=monotonic()-start, **row),
                             allow_nan=False), file=log)
    if len(done) != len(TASKS):
        raise RuntimeError("Unverified task in registry")
    print("Verified all five updates. See", a.out / "smoke.jsonl")


if __name__ == "__main__":
    main()
