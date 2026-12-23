"""Start mixed students once per GPU. Run isolated sizing trials only with --autotune."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from .distill import digest


# These held-out seeds draw 80 toys twice under mixed_v1. Check the actual logs.
PROBE = ["--seed", "900497", "--layout-iters", "3", "--teacher-only-iters", "3",
         "--anneal-iters", "3", "--until", "10000", "--stop-after", "6", "--no-tensorboard"]
OOM = ("out of memory", "cuda_error_out_of_memory", "failed to allocate",
       "cudaerrormemoryallocation", "outofmemoryerror")


def options(argv=None):
    recover = "--recover" in (sys.argv[1:] if argv is None else argv)
    name = "recover" if recover else "pair"
    p = argparse.ArgumentParser(prog="bash distill.sh " + name, description=__doc__, allow_abbrev=False)
    p.add_argument("--recover", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--batch-envs", type=int, help="Backward chunk size (default 64, capped at the original size on recovery)")
    if recover:
        p.add_argument("--only", choices=("A", "B"), help="Resume just the chosen member of the pair")
        p.add_argument("--num-envs", type=int, help="Lower parallel environments or keep each saved count by default")
    else:
        p.add_argument("--autotune", action="store_true", help="Run short sizing processes before training")
        p.add_argument("--num-envs", type=int, help="Fixed environment count (default 2048)")
        p.add_argument("--teacher", required=True, type=Path)
        p.add_argument("--teacher-iteration", type=int, required=True)
        p.add_argument("--teacher-toys", type=int, default=80)
        p.add_argument("--robot-mesh-dir", type=Path)
        p.add_argument("--seed", type=int, default=31517)
        p.add_argument("--until", type=int, default=10000)
    p.add_argument("--toy-root", required=True, type=Path)
    p.add_argument("--gpus", nargs=2, type=int, required=True, metavar=("GPU_A", "GPU_B"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--target-gib", type=float, default=20., help="Free memory preflight and optional sizing budget")
    p.add_argument("--start", action="store_true", help="Run the selected commands, otherwise print them")
    args = p.parse_args(argv)
    if (len(set(args.gpus)) != 2 or min(args.gpus) < 0
            or not math.isfinite(args.target_gib) or args.target_gib < 1
            or (args.batch_envs is not None and args.batch_envs < 1)):
        p.error("Choose distinct GPU indices and a positive budget and batch size")
    if args.num_envs is not None and args.num_envs < 1:
        p.error("Choose a positive environment count")
    if args.recover:
        args.out = args.out.resolve(strict=True)
        return args
    if args.seed < 0 or args.until < 2:
        p.error("Choose a nonnegative seed and at least two iterations")
    if args.autotune and (args.num_envs is not None or args.batch_envs is not None):
        p.error("Choose either fixed sizes or --autotune")
    if args.out.exists() or args.out.is_symlink():
        p.error("Use a new --out. No previous run will be modified")
    args.out = args.out.absolute()
    args.teacher = args.teacher.resolve(strict=True)
    args.sha = digest(args.teacher)
    args.tensorboard = importlib.util.find_spec("tensorboard") is not None
    return args


def gpu_info(gpu):
    result = subprocess.check_output(["nvidia-smi", "-i", str(gpu),
        "--query-gpu=uuid,memory.total,memory.free", "--format=csv,noheader,nounits"], text=True)
    uuid, total, free = result.strip().split(",")
    pids = subprocess.check_output(["nvidia-smi", "-i", uuid.strip(),
        "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
    if pids.strip():
        raise RuntimeError(f"GPU {gpu} already has compute processes {pids.split()}. No jobs were started")
    return dict(index=gpu, uuid=uuid.strip(), total_mib=int(total), free_mib=int(free))


def training(args, variant, folder, lanes, batch, *, probe):
    opts = ["--variant", variant, "--teacher", str(args.teacher), "--teacher-sha256", args.sha,
            "--teacher-iteration", str(args.teacher_iteration), "--teacher-toys", str(args.teacher_toys),
            "--preset", "trot-precision-sync", "--profile", "paper", "--steps", "128",
            "--num-envs", str(lanes), "--batch-envs", str(batch), "--out", str(folder)]
    if args.robot_mesh_dir:
        opts += ["--robot-mesh-dir", str(args.robot_mesh_dir.resolve())]
    opts += PROBE if probe else ["--seed", str(args.seed), "--until", str(args.until), "--profile-every", "25"]
    if not probe and not args.tensorboard:
        opts.append("--no-tensorboard")
    return ["bash", str(args.toy_root / "distill.sh"), "fresh", *opts]


@contextmanager
def child(command, output, **kwargs):
    with output.open("x") as log:
        job = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, **kwargs)
        try:
            yield job
        finally:
            if job.poll() is None:
                job.terminate()
                try:
                    job.wait(10)
                except subprocess.TimeoutExpired:
                    job.kill()
                    job.wait()


def summarize(rows, variant, lanes, batch, sha, device_peak):
    if len(rows) != 6:
        raise RuntimeError("Expected two complete three-iteration probe layouts")
    for i, r in enumerate(rows):
        if (r["iteration"] != i + 1 or r["seed"] != 900497 + i // 3 or r["toys"] != 80
                or r["mixed_variant"] != variant or r["plan_action"] != (variant == "B")
                or r["curriculum"] != "mixed" or r["teacher_sha256"] != sha
                or r["num_envs"] != lanes or r["batch_envs"] != batch or r["rollout"] != 128
                or r["valid_samples"] != 128 * lanes or r["student_updates"] != 1
                or r["teacher_only"]["faults"] or r["student_only"]["faults"]
                or not r["sync_read"] or not r["fused_tof"] or not r["teacher_graph"]
                or min(r["physics_replays_this_iter"], r["teacher_graph_replays_this_iter"],
                       r["label_graph_replays_this_iter"]) < 1):
            raise RuntimeError(f"Invalid rollout, checkpoint or graph at {variant} probe iteration {i+1}")
    # Include graph construction and the second map in memory, exclude first ticks
    # of each map from steady-state throughput. Both processes run concurrently.
    steady = [rows[i] for i in (1, 2, 4, 5)]
    used = max(device_peak, *(r[key] for r in rows for key in
                            ("device_sample_used_mib", "device_update_used_mib", "torch_reserved_peak_mib")))
    return dict(peak_mib=used, **{key: statistics.median(r[key] for r in steady)
                                  for key in ("steps_per_second", "sample_s", "update_s")})


def run_probe(args, variant, gpu, trial, lanes, batch):
    log = trial / f"{variant}.log"
    usage = trial / f"{variant}.memory"
    watch = ["nvidia-smi", "-i", gpu["uuid"], "--query-gpu=memory.used",
             "--format=csv,noheader,nounits", "--loop-ms=100"]
    if shutil.which("stdbuf"):
        watch = ["stdbuf", "-oL", *watch]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"], PY=sys.executable)
    with tempfile.TemporaryDirectory(dir=trial) as scratch:
        folder = Path(scratch)
        cmd = training(args, variant, folder, lanes, batch, probe=True)
        with child(watch, usage) as monitor, child(cmd, log, env=env) as job:
            status = job.wait()
            if monitor.poll() is not None:
                raise RuntimeError(f"GPU memory sampling failed, see {usage}")
        if status:
            tail = log.read_text(errors="replace")[-5000:]
            if any(token in tail.lower() for token in OOM):
                return dict(failed="oom")
            raise RuntimeError(f"Probe failed, see {log}\n{tail}")
        peaks = [int(s) for s in usage.read_text().splitlines() if s.strip().isdigit()]
        if not peaks:
            raise RuntimeError(f"Missing device memory samples, see {usage}")
        rows = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
        return summarize(rows, variant, lanes, batch, args.sha, max(peaks))


def tune(budget, probe):
    """Use a common sample budget. Choose the fastest slower card, with a
    preference for more free memory within a 3% throughput tie."""
    trials, good = [], []

    def measure(lanes, batch):
        pair = probe(len(trials), lanes, batch)
        row = dict(num_envs=lanes, batch_envs=batch, results=pair)
        trials.append(row)
        print(json.dumps(row), flush=True)
        if any("failed" in result for result in pair):
            return None
        row["peak_mib"] = max(result["peak_mib"] for result in pair)
        if row["peak_mib"] > budget:
            return None
        row["steps_per_second"] = min(result["steps_per_second"] for result in pair)
        good.append(row)
        return row

    # Always measure the previous production size first. On OOM the next
    # candidate runs in a fresh process, with no retained CUDA capture state.
    for lanes, batch in ((2048, 64), (1536, 64), (1024, 32), (512, 32)):
        first = measure(lanes, batch)
        if first:
            break
    else:
        raise RuntimeError("No paired configuration fits the budget. Inspect the probe logs")
    best = first
    if lanes == 2048:
        for _ in range(2):
            if best["peak_mib"] >= .95 * budget or lanes >= 4096:
                break
            larger = min(4096, max(lanes + 128, int(lanes * budget / best["peak_mib"] / 128) * 128))
            result = measure(larger, batch)
            if not result:
                if larger - lanes > 128:
                    measure(((larger + lanes) // 256) * 128, batch)
                break
            best, lanes = result, larger
    leader = max(good, key=lambda r: r["steps_per_second"])
    measure(leader["num_envs"], 2 * leader["batch_envs"])
    speed = max(r["steps_per_second"] for r in good)
    near = (r for r in good if r["steps_per_second"] >= .97 * speed)
    return min(near, key=lambda r: (r["peak_mib"], -r["steps_per_second"])), trials


def _prepare(args, devices, budget):
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"A/B on {args.gpus}, memory preflight {budget/1024:.2f} GiB. Logs: {args.out}", flush=True)
    if not args.tensorboard:
        print("TensorBoard not installed. Keeping metrics.jsonl and checkpoints.", flush=True)

    def probe(index, lanes, batch):
        trial = args.out / f"probe-{index}-{lanes}x{batch}"
        trial.mkdir()
        print(f"Testing {lanes} environments, backward batch {batch}, logs in {trial}", flush=True)
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(run_probe, args, v, g, trial, lanes, batch)
                    for v, g in zip("AB", devices)]
            return [job.result() for job in jobs]

    if args.autotune:
        chosen, trials = tune(budget, probe)
    else:
        chosen = dict(num_envs=args.num_envs or 2048, batch_envs=args.batch_envs or 64)
        trials = []
    commands = {v: training(args, v, args.out / v, chosen["num_envs"], chosen["batch_envs"], probe=False)
                for v in "AB"}
    lines, resumes = {}, {}
    for v, gpu in zip("AB", devices):
        prefix = ["env", "PY=" + sys.executable, "CUDA_VISIBLE_DEVICES=" + gpu["uuid"]]
        lines[v] = shlex.join(prefix + commands[v])
        # The checkpoint supplies variant, teacher and objectives. Keep the
        # same hardware parameters, schedule, mesh assets and training budget.
        cmd = commands[v]
        resumes[v] = shlex.join(prefix + cmd[:2] + ["resume", "--resume", str(args.out / v / "latest.pt"),
                                "--fast-distill"] + cmd[cmd.index("--preset"):])
    record = dict(devices=devices, budget_mib=budget, teacher_sha256=args.sha, chosen=chosen,
                  trials=trials, commands=lines, resume=resumes)
    (args.out / "sizing.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    if args.autotune:
        print(f"Slower GPU {chosen['steps_per_second']:,.0f} steps/s, larger sampled peak "
              f"{chosen['peak_mib']/1024:.2f} GiB.", flush=True)
    else:
        print("Fixed sizes, skipping sizing trials.", flush=True)
    print(f"Selected {chosen['num_envs']} x 128, backward batch {chosen['batch_envs']}.", flush=True)
    return commands


def _progress(folder, pid):
    try:
        row = json.loads((folder / "progress.json").read_text())
    except (OSError, ValueError):
        return None
    if row.get("pid") != pid:  # stale report left by the previous owner
        return None
    return (f"phase={row.get('phase')} completed={row.get('live_iteration')} "
            f"active={row.get('active_iteration')} saved={row.get('through')} "
            f"layout={row.get('layout')} toys={row.get('toys')}")


def _launch(args, commands, cards, leases):
    jobs, seen, failures = {}, {}, []
    with ExitStack() as stack:
        for v, cmd in commands.items():
            gpu = cards[v]
            name = f"{v}.resume-{time.time_ns()}.log" if args.recover else f"{v}.log"
            log = args.out / name
            try:
                job = stack.enter_context(child(cmd, log, env=dict(
                    os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"], PY=sys.executable)))
            except OSError as exc:
                leases[v].close()
                failures.append(f"{v} launch error: {exc}")
                print(failures[-1], file=sys.stderr, flush=True)
                continue
            jobs[v] = (job, log)
            print(f"{v} GPU {gpu['index']} PID {job.pid} log={log}", flush=True)
        while jobs:
            for v, (job, log) in list(jobs.items()):
                status = job.poll()
                state = _progress(args.out / v, job.pid)
                if state and state != seen.get(v):
                    print(f"{v} PID {job.pid} {state}", flush=True)
                    seen[v] = state
                if status is not None:
                    message = f"{v} PID {job.pid} exit={status} log={log}"
                    if status:
                        failures.append(message)
                    print(message, file=sys.stderr if status else sys.stdout, flush=True)
                    del jobs[v]
                    leases[v].close()
            if jobs:
                time.sleep(2)
    if failures:
        raise RuntimeError("No automatic restarts. " + " | ".join(failures))


def main(argv=None):
    args = options(argv)
    if args.recover:
        from .distill_recover import recover_commands
        variants = [args.only] if args.only else ["A", "B"]
        commands = recover_commands(args.toy_root, args.out, variants, args.batch_envs, num_envs=args.num_envs)
        if not commands:
            print("All selected students have reached their original iteration budget.")
            return
        variants = list(commands)
    else:
        variants = ["A", "B"]
    cards = {v: gpu_info(index) for v, index in zip("AB", args.gpus) if v in variants}
    devices = list(cards.values())
    if len({g["uuid"] for g in devices}) != len(devices):
        raise RuntimeError("Distinct physical GPUs are required")
    budget = min(args.target_gib * 1024, *(g["total_mib"] - 1536 for g in devices))
    if budget < 1024 or any(g["free_mib"] < budget for g in devices):
        raise RuntimeError(f"Insufficient free GPU memory: {devices}")
    with ExitStack() as stack:
        leases = {}
        if args.start or (not args.recover and args.autotune):
            # Serialize local pair launches until the last CUDA process exits.
            # Never unlink these files while another opener may hold the inode.
            for v, gpu in cards.items():
                path = Path(tempfile.gettempdir()) / f"toy-fmn-pair-{gpu['uuid']}.lock"
                try:
                    fd = os.open(path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o644)
                    lease = stack.enter_context(os.fdopen(fd, "rb"))
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    raise RuntimeError(f"Cannot reserve GPU {gpu['index']}: {exc}") from exc
                leases[v] = lease
        if not args.recover:
            commands = _prepare(args, devices, budget)
        for v, cmd in commands.items():
            prefix = ["env", "PY=" + sys.executable, "CUDA_VISIBLE_DEVICES=" + cards[v]["uuid"]]
            print(f"{v}  {shlex.join(prefix + cmd)}", flush=True)
        if args.start:
            _launch(args, commands, cards, leases)


if __name__ == "__main__":
    main()
