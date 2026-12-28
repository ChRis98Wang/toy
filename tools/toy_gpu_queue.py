"""Run trusted independent Toy argv arrays, one worker per idle physical GPU."""
import argparse
from collections import deque
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import mix_i_batch as batch
else:
    import mix_i_batch as batch


def gpu_list(value):
    parts = [s.strip() for s in value.split(",")]
    if not all(re.fullmatch(r"0|[1-9][0-9]*", s) for s in parts) or len(set(parts)) != len(parts):
        raise ValueError("Choose distinct physical GPU indices, e.g. --gpus 1,3,4")
    mask = os.getenv("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        visible = {s.strip() for s in mask.split(",")}
        if (not all(re.fullmatch(r"[0-9]+|GPU-[a-zA-Z0-9-]+", s) for s in visible)
                or (not any(s.startswith("GPU-") for s in visible) and not set(parts) <= visible)):
            raise ValueError("Requested GPUs must be a subset of CUDA_VISIBLE_DEVICES")
    return list(map(int, parts))


def fresh(path):
    path = Path(path).expanduser()
    if path.is_symlink() or path.resolve().exists():
        raise ValueError(f"Choose a new output directory: {path}")
    return path.resolve()


def plan(items, out):
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a non-empty JSON list of argv arrays")
    jobs, paths = [], set()
    for i, argv in enumerate(items, 1):
        if not (isinstance(argv, list) and argv and all(
                isinstance(s, str) and s.strip() and "\0" not in s for s in argv)):
            raise ValueError(f"Job {i}: expected a non-empty argv array of strings")
        executable = Path(argv[0]).name
        if (executable in {"torchrun", "mpirun", "mpiexec", "srun"}
                or (executable in {"sh", "bash", "zsh", "dash"} and any(
                    re.fullmatch(r"-[a-zA-Z]*c[a-zA-Z]*", s) for s in argv[1:]))):
            raise ValueError(f"Job {i}: supply a single-GPU argv, no shell command strings")
        args, targets = argv.copy(), []
        for n, token in enumerate(argv):
            flag, eq, tail = token.partition("=")
            value = tail if eq else (argv[n+1] if n+1 < len(argv) else "")
            if (flag in {"--g", "--gp", "--gpu", "--gpus", "--devices", "--gpu-ids", "--world-size",
                         "--nproc-per-node", "--nproc_per_node", "CUDA_VISIBLE_DEVICES",
                         "torch.distributed.run", "torch.distributed.launch"}
                    or (flag in {"--d", "--de", "--dev", "--devi", "--devic", "--device"} and value != "cuda:0")):
                raise ValueError(f"Job {i}: queue selects one GPU, use only --device cuda:0")
            if flag == "--out":
                if not value or value.startswith("-"):
                    raise ValueError(f"Job {i}: missing --out path")
                dest = fresh(value)
                targets.append(dest)
                args[n if eq else n+1] = ("--out=" if eq else "") + str(dest)
        if len(targets) != 1:
            raise ValueError(f"Job {i}: provide exactly one fresh --out")
        dest = targets[0]
        if (out.is_relative_to(dest)
                or any(dest.is_relative_to(out / key) for key in ("summary.json", "summary.tmp", "logs"))
                or any(dest.is_relative_to(p) or p.is_relative_to(dest) for p in paths)):
            raise ValueError(f"Job {i}: duplicate or overlapping output {dest}")
        paths.add(dest)
        jobs.append(dict(id=i, argv=args, out=str(dest), log=str(out / "logs" / f"{i:03}.log"),
                         status="queued"))
    return jobs


def _lock(stack, name):
    # Same lock namespace as mix_k_six. Children keep their own locks on queue exit.
    folder = Path(tempfile.gettempdir()) / f"toy-mix-i-{os.getuid()}"
    folder.mkdir(mode=0o700, exist_ok=True)
    file = stack.enter_context((folder / name).open("a"))
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ValueError(f"Already reserved by another Toy run: {name}") from exc
    return file


def run(jobs, gpus, out, threads):
    start = time.monotonic()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PY=os.environ.get("PY", sys.executable))
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(threads)

    def report():
        batch.write(out / "summary.json", dict(queue_pid=os.getpid(), threads=threads, gpus=gpus,
                    elapsed_s=round(time.monotonic() - start, 3), jobs=jobs))

    with ExitStack() as stack:
        devices, outputs = {}, {}
        for gpu in gpus:
            uid = batch.gpu_uuid(gpu)  # checks mask, active compute PIDs and free memory
            if not re.fullmatch(r"GPU-[a-zA-Z0-9-]+", uid) or uid in devices.values():
                raise ValueError("Invalid or duplicate GPU UUID")
            devices[gpu] = uid
        locks = {gpu: _lock(stack, uid) for gpu, uid in devices.items()}
        for job in jobs:
            name = hashlib.sha256(os.fsencode(job["out"])).hexdigest()
            outputs[job["id"]] = _lock(stack, f"out-{name}")
            fresh(job["out"])
        out.mkdir(parents=True, exist_ok=False)
        (out / "logs").mkdir()
        report()
        pending, active = deque(jobs), {}
        while devices:
            for gpu, uid in list(devices.items()):
                if gpu in active:
                    job, process, t0 = active[gpu]
                    code = process.poll()
                    if code is None:
                        continue
                    del active[gpu]
                    job.update(exit_code=code, status="failed" if code else "finished",
                               elapsed_s=round(time.monotonic() - t0, 3))
                    outputs[job["id"]].close()
                    print(f"GPU {gpu} job {job['id']} exited {code} in {job['elapsed_s']} s", flush=True)
                    report()
                # A non-Toy process can acquire a GPU between jobs. Retire
                # that lane without consuming the next job or evicting anyone.
                if not pending:
                    locks[gpu].close()
                    del devices[gpu]
                    continue
                try:
                    if batch.gpu_uuid(gpu) != uid:
                        raise ValueError(f"GPU {gpu} changed")
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    print(f"GPU {gpu} withdrawn: {exc}", file=sys.stderr, flush=True)
                    locks[gpu].close()
                    del devices[gpu]
                    continue
                job = pending.popleft()
                t0 = time.monotonic()
                job.update(gpu=gpu, gpu_uuid=uid)
                try:
                    fresh(job["out"])
                    with Path(job["log"]).open("x") as log:
                        proc = subprocess.Popen(job["argv"], env=dict(env, CUDA_VISIBLE_DEVICES=uid),
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            pass_fds=(locks[gpu].fileno(), outputs[job["id"]].fileno()))
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    job.update(status="failed", error=str(exc), exit_code=None,
                               elapsed_s=round(time.monotonic() - t0, 3))
                    print(f"GPU {gpu} job {job['id']} refused: {exc}", file=sys.stderr, flush=True)
                else:
                    job.update(status="running", pid=proc.pid)
                    active[gpu] = job, proc, t0
                    print(f"GPU {gpu} job {job['id']} PID {proc.pid} -> {job['log']}", flush=True)
                report()
            if devices:
                time.sleep(.2)
        for job in pending:
            job.update(status="skipped", error="No eligible GPU left", exit_code=None)
        report()
    return all(job["status"] == "finished" for job in jobs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--gpus", type=gpu_list, required=True, help="Physical nvidia-smi indices, e.g. 1,3,4")
    parser.add_argument("--jobs", type=Path, required=True, help="JSON array of argv arrays, each with a fresh --out")
    parser.add_argument("--out", type=Path, required=True, help="New queue directory for logs and summary.json")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per worker")
    parser.add_argument("--run", action="store_true", help="Check GPUs, launch and wait. Default validates only")
    args = parser.parse_args(argv)
    try:
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        out = fresh(args.out)
        jobs = plan(json.loads(args.jobs.read_text()), out)
        print(json.dumps(dict(gpus=args.gpus, threads=args.threads, jobs=jobs), indent=2), flush=True)
        if args.run and not run(jobs, args.gpus, out, args.threads):
            parser.exit(1, f"Some jobs failed. See {out / 'summary.json'}\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
