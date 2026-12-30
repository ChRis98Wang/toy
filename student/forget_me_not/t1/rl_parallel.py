"""One resident Lab per process. Communicate updates, never camera frames or memory banks."""
from contextlib import contextmanager, ExitStack
from datetime import timedelta
import math
import os
import signal
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist


def devices(text):
    if text is None:
        return ()
    ids = tuple(i.strip() for i in text.split(","))
    if not all(i.isascii() and i.isdecimal() and str(int(i)) == i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Use different numeric GPU IDs, for example --gpus 1,3")
    return ids


def _worker(rank, ids, url, fn, args, parent):
    # torch.spawn arms Linux parent-death SIGINT. Do not let a worker swallow
    # that signal as a successful update, including during process startup.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    if os.getppid() != parent:
        raise RuntimeError("RL launcher exited during spawn")
    if ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ids[rank]
        torch.cuda.set_device(0)
        backend, size = "nccl", len(ids)
    else:
        torch.set_num_threads(1)
        backend, size = "gloo", args.cpu_workers
    dist.init_process_group(backend, init_method=url, rank=rank, world_size=size,
                            timeout=timedelta(minutes=10))
    try:
        fn(args, Team(args.device))
    finally:
        dist.destroy_process_group()


def _spawn(fn, args, ids):
    # Use one file store per job. Only terminate processes created here.
    with tempfile.TemporaryDirectory(prefix="toy-rl-") as tmp:
        url = (Path(tmp).resolve() / "store").as_uri()
        size = len(ids) or args.cpu_workers
        ctx = torch.multiprocessing.spawn(_worker, args=(ids, url, fn, args, os.getpid()),
                                          nprocs=size, join=False)

        def terminate(signum, frame):
            raise SystemExit(128 + signum)

        old = signal.signal(signal.SIGTERM, terminate)
        try:
            while not ctx.join(timeout=1):
                pass
        finally:
            signal.signal(signal.SIGTERM, old)
            for child in ctx.processes:
                if child.is_alive():
                    child.terminate()
            deadline = time.monotonic() + 5
            for child in ctx.processes:
                child.join(max(0., deadline - time.monotonic()))
                if child.is_alive():
                    child.kill()
                    child.join()


def launch(fn, args):
    if not args.plan and getattr(args, "cpu_workers", 1) > 1:
        if args.device != "cpu" or args.gpus or not dist.is_gloo_available():
            raise ValueError("CPU validation requires Gloo without GPUs")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["NVIDIA_VISIBLE_DEVICES"] = "void"
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
        return _spawn(fn, args, ())
    if args.plan or not args.gpus:
        return fn(args, None)
    # Share reservations with the independent experiment queue. Pass UUIDs to
    # CUDA, so nvidia-smi indices remain correct when enumeration order differs.
    from tools.toy_gpu_queue import _lock, batch
    with ExitStack() as stack:
        ids = tuple(batch.gpu_uuid(int(i)) for i in args.gpus)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate GPU UUID")
        for uid in ids:
            if not uid.startswith("GPU-") or "/" in uid:
                raise ValueError("Invalid GPU UUID")
            _lock(stack, uid)
        return _launch(fn, args, ids)


def _launch(fn, args, ids):
    if args.device != "cuda:0":
        raise ValueError("--gpus requires CUDA")
    if len(ids) <= 1:
        if ids:
            os.environ["CUDA_VISIBLE_DEVICES"] = ids[0]
        return fn(args, None)
    if not dist.is_nccl_available():
        raise RuntimeError("Multi-GPU training requires a CUDA PyTorch build with NCCL")
    return _spawn(fn, args, ids)


class Team:
    def __init__(self, device):
        self.device = torch.device(device)
        self.rank, self.size = dist.get_rank(), dist.get_world_size()
        self.start()

    def barrier(self):
        dist.barrier()

    def start(self):
        self.events = []
        self.wait_s = 0.

    @contextmanager
    def _timed(self):
        if self.device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self.events.append((start, end))
        else:
            t = time.monotonic()
            yield
            self.wait_s += time.monotonic() - t

    def _reduce(self, tensor, op=dist.ReduceOp.SUM):
        with self._timed():
            dist.all_reduce(tensor, op=op)
        return tensor

    def summed(self, tensor):
        """Non-differentiable sufficient statistics, with identical shape on every worker."""
        return self._reduce(tensor.detach().clone())

    def maximum(self, *values):
        # Use the worst shard for every decision, including every trial of
        # the KL line search. A local rejection must never fork Adam states.
        values = [float(v) if math.isfinite(v) else math.inf for v in values]
        v = torch.tensor(values, device=self.device, dtype=torch.float64)
        return self._reduce(v, dist.ReduceOp.MAX).tolist()

    def verify(self, signature):
        # All workers must have read the SAME source, including optimizer and
        # curriculum state if the caller points at a changing checkpoint.
        import hashlib
        local = list(hashlib.sha256(signature.encode()).digest())
        if any(row != local for row in self.gather(local)):
            raise RuntimeError("RL workers disagree on checkpoint or configuration")

    @torch.no_grad()
    def initialize(self, *optimizers):
        # Even with identical RNG seeds, kernels can initialize weights slightly
        # differently on heterogeneous GPUs. Resume moments are covered by the
        # checkpoint digest. Use one broadcast per parameter dtype, once.
        buckets = {}
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                for p in group["params"]:
                    buckets.setdefault(p.dtype, []).append(p)
        for group in buckets.values():
            buf = torch.cat([p.reshape(-1) for p in group])
            dist.broadcast(buf, src=0)
            if self.rank:
                _unpack(group, buf)

    @torch.no_grad()
    def gradients(self, optimizer):
        # Each worker already accumulated all recurrent microbatches. Explicit
        # presence bits make rank-local unused branches safe and preserve None
        # on globally unused tensors, including their Adam clocks.
        params = [p for g in optimizer.param_groups for p in g["params"] if p.requires_grad]
        if not params:
            return
        flags = torch.tensor([p.grad is not None for p in params], device=self.device, dtype=torch.int32)
        used = self._reduce(flags, dist.ReduceOp.MAX).tolist()
        buckets = {}
        for p, active in zip(params, used):
            if active:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                buckets.setdefault(p.dtype, []).append(p.grad)
        for gradients in buckets.values():
            buf = torch.cat([g.reshape(-1) for g in gradients])
            self._reduce(buf).div_(self.size)
            _unpack(gradients, buf)

    def advantages(self, adv, mask, count):
        x = torch.where(mask, adv, 0.)
        moments = self._reduce(torch.stack((x.sum(dtype=torch.float64), x.square().sum(dtype=torch.float64),
                                            x.new_tensor(count, dtype=torch.float64))))
        # Gradient buckets are averaged over workers, but the PPO objective
        # is a mean over valid exploration samples even after lane quarantine.
        self.ppo_factor = (self.size * count / moments[2].clamp_min(1.)).to(adv)
        mean, second = moments[:2] / moments[2].clamp_min(1.)
        std = (second - mean.square()).clamp_min(1.e-12).sqrt()
        return torch.where(mask, (adv - mean.to(adv)) / std.to(adv), 0.)

    def gather(self, row):
        v = torch.tensor(row, dtype=torch.float64, device=self.device)
        data = [torch.empty_like(v) for _ in range(self.size)]
        dist.all_gather(data, v)
        return torch.stack(data).cpu().tolist()

    def seconds(self):
        # train() synchronizes the collector stream before querying CUDA times.
        return self.wait_s + .001 * sum(a.elapsed_time(b) for a, b in self.events)


def _unpack(tensors, buf):
    chunks = buf.split([v.numel() for v in tensors])
    torch._foreach_copy_(tensors, [chunk.view_as(v) for chunk, v in zip(chunks, tensors)])


_COUNTS = ("episodes", "goals", "clean_goals", "gentle_goals", "falls", "outside", "timeouts", "faults",
           "arrival_events_only", "arrival_peak_only", "arrival_both")


def _episode_values(data):
    n = data["episodes"]
    return [data.get(key, 0) for key in _COUNTS] + [n*(data.get(k) or 0.) for k in ("events_per_episode", "mean_peak_n")]


def _episodes(row):
    d = dict(zip(_COUNTS, map(int, row)))
    n = d["episodes"]
    for key in ("goal", "clean_goal", "gentle_goal"):
        d[key + "_rate"] = d[key+"s"]/n if n else None
    d["events_per_episode"] = row[len(_COUNTS)] / n if n else None
    d["mean_peak_n"] = row[len(_COUNTS)+1] / n if n else None
    return d


def performance(team, args, metrics, scores, greedy, sample, update, domain=None):
    """Gather a small, fixed packet. Raw diagnostic heads remain rank-local."""
    ticks = scores.get("gait_leg_ticks", 0)
    peak = torch.cuda.max_memory_allocated() / 2**20 if args.lab_graph else 0.
    domain = domain if domain is not None else {}
    ppo = {k.removeprefix("mix_i_ppo_"): v for k, v in domain.items() if k.startswith("mix_i_ppo_")}
    counters = [f"dr_{dr}_{key}" for dr in ("full", "weak")
                for key in ("episodes", "goals", "gentle_goals", "timeouts")]
    row = [sample, update, team.seconds() if team else 0., peak, metrics["ppo_samples"],
           metrics["valid_samples"], ticks, ticks * scores.get("gait_consistency", 0.),
           *_episode_values(greedy), *_episode_values(scores),
           *_episode_values({"episodes": 0, **ppo}), *(domain.get(k, 0) for k in counters)]
    rows = team.gather(row) if team else [row]
    total = [sum(col) for col in zip(*rows)]
    width = len(_COUNTS) + 2
    if team:
        greedy.update(_episodes(total[8:8+width]))
        scores.update(_episodes(total[8+width:8+2*width]))
        if "episodes" in ppo:
            domain.update({"mix_i_ppo_" + k: v for k, v in _episodes(total[8+2*width:8+3*width]).items()})
        domain.update({k: int(v) for k, v in zip(counters, total[8+3*width:]) if k in domain})
        if ticks or "gait_leg_ticks" in scores:
            scores.update(gait_consistency=total[7] / max(total[6], 1.), gait_leg_ticks=int(total[6]))
    local_steps = args.num_envs * 128
    timings = [a + b for a, b, *_ in rows]
    return dict(world_size=len(rows), global_envs=args.num_envs * len(rows),
                global_ppo_samples=int(total[4]), global_valid_samples=int(total[5]),
                gpu_sample_s=[r[0] for r in rows], gpu_update_s=[r[1] for r in rows],
                gpu_sync_s=[r[2] for r in rows], gpu_peak_mib=[round(r[3], 1) for r in rows],
                gpu_steps_per_second=[round(local_steps / max(s, 1.e-9)) for s in timings],
                max_sync_fraction=max(r[2] / max(t, 1.e-9) for r, t in zip(rows, timings)),
                global_steps_per_second=round(local_steps * len(rows) / max(max(timings), 1.e-9)))
