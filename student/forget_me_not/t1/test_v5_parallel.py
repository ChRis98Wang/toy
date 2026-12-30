"""Two real CPU processes. Gloo on a normal host, FileStore-only fixture for offline CI."""
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
import hashlib
import json
import os
import time
from pathlib import Path
import socket
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from . import distill, rl_clock, rl_finetune as rl, rl_parallel, v5_course, v5_parallel
from .test_foot_rank import _packed
from .trajectory_guard import Guard, WINDOW

ROOT = Path(__file__).resolve().parents[3]


def _args(*args):
    return rl.options(["--toy-root", str(ROOT), "--v5-direct", *args])


@pytest.mark.parametrize("size", [1, 2, 4, 8])
def test_global_plan(size):
    ids = ",".join(map(str, range(size)))
    args = _args("--plan", "--gpus", ids, "--num-envs", "1024")
    explicit = _args("--plan", "--gpus", ids, "--envs-per-gpu", str(1024 // size))
    spec = v5_parallel.plan(args, 128)
    assert spec == v5_parallel.plan(explicit, 128)
    assert spec["global_batch"] == 131072 and spec["envs_per_rank"] == 1024 // size
    assert spec["global_sampled_lanes"] == 614 and spec["max_ppo_samples"] == 78592


@pytest.mark.parametrize("flags", [
    ["--gpus", "1,1"], ["--gpus", "1,02"], ["--gpus", "-1,2"], ["--gpus", "1,2,3"],
    ["--gpus", "0,1", "--num-envs", "999"], ["--gpus", "0,1", "--num-envs", "4"],
    ["--gpus", "1,2", "--envs-per-gpu", "512", "--num-envs", "1024"],
    ["--gpus", "0,1", "--device", "cpu"], ["--cpu-workers", "2"],
    ["--gpus", "0,1", "--resume", "--out", "unused"], ["--gpus", "0,1", "old.pt"],
    ["--gpus", "0,1", "--teacher", "old.pt"], ["--gpus", "0,1", "--init-student", "old.pt"],
])
def test_reject(flags):
    with pytest.raises(SystemExit):
        _args("--plan", *flags)


def _gates(team):
    # 13/20 promotes. Averaging local rates 0/4 and 13/16 would block it.
    rank = team.rank
    greedy = dict(episodes=16 if rank else 4, goals=13 if rank else 0, gentle_goals=12 if rank else 0)
    scores = dict(episodes=greedy["episodes"], gait_leg_ticks=80 if rank else 20, gait_consistency=float(rank))
    rl_parallel.performance(team, SimpleNamespace(num_envs=6, lab_graph=False),
                            dict(ppo_samples=1, valid_samples=2), scores, greedy, 1., 1.)
    assert greedy["goal_rate"] == .65 and scores["gait_consistency"] == .8
    course, fade = v5_course.Course(42), rl_clock.Fade()
    for i in range(1, 202):
        fade.advance(i, course.fading)
        vote = course.advance(i, greedy, scores["gait_leg_ticks"], scores["gait_consistency"])
        if i == 200:
            assert vote["gait_decision"] == "promote" and vote["gait_window_episodes"] == [500] * 4
    assert course.layout().toys == 1 and fade.alpha == .9998
    # A high local success rate on a small shard must not rescue 12/20.
    low = dict(episodes=19 if rank else 1, goals=11 if rank else 1, gentle_goals=11 if rank else 1)
    rl_parallel.performance(team, SimpleNamespace(num_envs=6, lab_graph=False),
                            dict(ppo_samples=1, valid_samples=2), dict(episodes=0), low, 1., 1.)
    assert low["goal_rate"] == .6
    for i in range(202, 401):
        fade.advance(i, course.fading)
        vote = course.advance(i, low, 100, .8)
    assert vote["gait_decision"] == "demote" and not course.fading
    # Each worker has evidence on only two legs. Only the combined window can pass.
    reader = SimpleNamespace(v4_beta=torch.tensor(0.))
    guard = Guard("normal")
    batch = _packed([2, 3, 3] if rank else [0, 1, 1])
    for _ in range(WINDOW):
        guard.observe(batch, True, team, sync_pending=True)
    guard.activate(reader, False)
    assert guard.stats["v4_prior_groups"] == 72 and guard.beta == pytest.approx(2 / WINDOW)
    team.verify(json.dumps([course.dump(), fade.dump(), guard.dump()], sort_keys=True))
    guard.activate(reader, True)
    assert guard.beta == 0.
    deadline = rl_clock.Fade(44999, 4999)
    for i in range(45000, 50001):
        deadline.advance(i, False)
        assert deadline.alpha == 0.
    assert deadline.pure_updates == 5000
    team.verify(json.dumps(deadline.dump()))


def _unequal_shards(team):
    from .k_guard import guarded_step
    from .trajectory_risk import trajectory_sums

    # Rank 0 owns no labels. Check gradients against one unsplit reference.
    batch = _packed([0, 1, 2, 3])
    batch["traj_weight"][:, :2] = 0
    batch["traj_complete"][:, :2] = False
    for key in ("fork_sole_weight", "sole_field_weight", "lead80_clean", "lead80_rank"):
        batch[key] = torch.tensor([[0., 0., 1., 1.]])
    part = slice(2 * team.rank, 2 * team.rank + 2)
    local = {k: v[:, part] for k, v in batch.items()}
    local.update(v5_parallel.risk_weights(local, 3.5, team))
    assert local["lead80_rank"].sum() == team.rank * 14. / 32
    local_logits = torch.nn.Parameter(torch.zeros(1, 1, 4, 10, 3))
    opt = torch.optim.Adam([local_logits])
    (trajectory_sums(local_logits.expand(1, 2, 4, 10, 3), local)[0] / 3.5).backward()
    team.gradients(opt)
    from .foot_rank import rank_scales
    batch["traj_weight"][:, 2:] = 7. / 20
    batch["traj_rank_scale"] = rank_scales(batch, 7.)
    ref = torch.zeros_like(local_logits, requires_grad=True)
    (trajectory_sums(ref.expand(1, 4, 4, 10, 3), batch)[0] / 7.).backward()
    torch.testing.assert_close(local_logits.grad, ref.grad)
    # Only rank 1 rejects the first proposal. Both must backtrack together.
    params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
    opt = torch.optim.Adam([{"params": [p]} for p in params], lr=.01)
    params[0].grad = torch.tensor([1. + 2 * team.rank])
    team.gradients(opt)
    assert params[0].grad.item() == 2.
    guard = guarded_step(opt, lambda: team.maximum(params[0].item() ** 2 * (400 if team.rank else 10), 0., 0.), .02)
    assert guard["ppo_backtracks"] == 1 and guard["ppo_exact_kl_after"] == pytest.approx(.01)
    team.verify(json.dumps(guard, sort_keys=True))


def _digest(optimizer):
    digest = hashlib.sha256()
    for group in optimizer.param_groups:
        for p in group["params"]:
            digest.update(p.detach().numpy().tobytes())
            if p.grad is not None:
                digest.update(p.grad.numpy().tobytes())
            for value in optimizer.state.get(p, {}).values():
                digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _exercise(args, team):
    from . import distill_loss
    _gates(team)
    _unequal_shards(team)
    update = distill_loss.update_student
    digests = []

    def checked(model, optimizer, initial, batch, *a, **kw):
        assert kw["rl_only"] and not kw["imitation_scale"] and "teacher" not in batch
        assert not batch["takeover"].any() and model.risk_field.v5_foot_rank
        before = _digest(optimizer)
        team.verify(before)
        result = update(model, optimizer, initial, batch, *a, **kw)
        after = _digest(optimizer)
        team.verify(after)
        assert after != before
        digests.append(after)
        return result

    with ExitStack() as scope:
        scope.enter_context(patch.object(distill, "read_student", side_effect=AssertionError("loaded a policy")))
        scope.enter_context(patch.object(distill_loss, "update_student", checked))
        if args.pins:
            # Force nonempty supervision without claiming a real promotion.
            from qyro_t1 import lab_env
            from t1 import course, task
            from tools.v5_fork_probe import pins
            from .fork_supervision import Collector
            layout, schedule = v5_course.Course.layout, Collector.schedule

            def anchored(self, *a, **kw):
                schedule(self, *a, **kw)
                self.start = (6, 14)[len(digests)]

            for namespace in (course, task, lab_env):
                scope.enter_context(patch.object(namespace, "layout", lambda *a, **kw: pins()))
            scope.enter_context(patch.object(v5_course.Course, "layout",
                                             lambda self: replace(layout(self), toys=len(pins()))))
            scope.enter_context(patch.object(Collector, "schedule", anchored))
        rl._execute(args, team)
    assert len(digests) == args.iters
    (args.out / "verified.sha256").write_text("\n".join(digests))


class _FileCollectives:
    """Test double for the four collective operations only. No network or GPU."""
    ReduceOp = dist.ReduceOp

    def __init__(self, rank, path):
        self.store = dist.FileStore(str(path), 2)
        self.store.set_timeout(timedelta(seconds=120))
        self.rank, self.sequence = rank, 0

    def get_rank(self):
        return self.rank

    def get_world_size(self):
        return 2

    def exchange(self, x):
        self.sequence += 1
        key = str(self.sequence) + "/"
        self.store.set(key + str(self.rank), x.detach().contiguous().numpy().tobytes())
        data = self.store.get(key + str(1 - self.rank))
        return torch.frombuffer(bytearray(data), dtype=x.dtype).reshape_as(x)

    def barrier(self):
        self.exchange(torch.zeros(1))

    def all_gather(self, outputs, x):
        outputs[self.rank].copy_(x)
        outputs[1 - self.rank].copy_(self.exchange(x))

    def all_reduce(self, x, op):
        other = self.exchange(x)
        assert op in (dist.ReduceOp.SUM, dist.ReduceOp.MAX)
        x.copy_(torch.maximum(x, other) if op == dist.ReduceOp.MAX else x + other)

    def broadcast(self, x, src):
        other = self.exchange(x)
        if self.rank != src:
            x.copy_(other)


def _offline_worker(rank, args):
    torch.set_num_threads(1)
    with patch.object(rl_parallel, "dist", _FileCollectives(rank, args.out.parent / "store")):
        _exercise(args, rl_parallel.Team("cpu"))


def _assert_run(args):
    out = args.out
    from .distill_policy import JointController

    def rows(path):
        return list(map(json.loads, path.read_text().splitlines()))

    a, b = (rows(out / f"rank-{r:02d}/worker.jsonl") for r in range(2))
    global_rows = rows(out / "metrics.jsonl")
    assert len(global_rows) == 2 and (out / "verified.sha256").read_bytes() == (
        out / "rank-01/verified.sha256").read_bytes()
    for row, first, second in zip(global_rows, a, b, strict=True):
        assert first["seed"] != second["seed"] and first["pid"] != second["pid"]
        n = 2 * args.num_envs
        assert row["global_envs"] == n and row["global_batch"] == n * 128
        assert row["global_ppo_samples"] == round(n * .6) * 128 == first["ppo_samples"] + second["ppo_samples"]
        if args.pins:
            assert row["traj_sole_count"] > 0 and row["future_risk_samples"] > 0
            for key in ("fork_valid_sources", "traj_sole_count", "v5_veto_pairs", "future_risk_samples",
                        "v5_fl_pairs", "v5_fr_pairs", "v5_rl_pairs", "v5_rr_pairs"):
                assert row[key] == first[key] + second[key]
            for head in ("sole", "leg", "hard"):
                count, rate = f"traj_{head}_count", f"traj_{head}_actual"
                expected = sum(r[count] * r.get(rate, 0.) for r in (first, second))
                assert row[rate] * row[count] == pytest.approx(expected, abs=1.e-5)
        else:
            assert row["future_risk_samples"] == row["traj_sole_count"] == 0
        assert row["teacher_fraction"] == 0 and row["source_sha256"] is None
        assert row["student_updates"] == 1 and row["rl_finetune"]
        assert row["student_only"]["episodes"] == sum(r["student_only"]["episodes"] for r in (first, second))
        assert row["ppo_exact_kl_after"] == max(row["gpu_ppo_exact_kl"]) <= .02
        for key in ("learning_rate", "ik_next_alpha", "risk_beta", "gait_next_stage", "ppo_backtracks"):
            assert first[key] == second[key] == row[key]
    if args.pins:
        assert any(row["rl_delta_path_risk_l2"] > 0 for row in global_rows if "rl_delta_path_risk_l2" in row)
        assert all(sum(r[f"v5_{foot}_pairs"] for r in global_rows) > 0 for foot in ("fl", "fr", "rl", "rr"))
    assert not list(out.glob("rank-*/*.pt")) and not list(out.rglob("*.tmp"))
    assert len(list(out.rglob("metrics.jsonl"))) == 1
    model = JointController.from_checkpoint(out / "student.pt").policy
    assert model.risk_field.v5_foot_rank and model.ik_alpha == 1.
    _, ck = distill.read_student(out / "latest.pt")
    assert ck["steps_collected"] == 2 * n * 128 and ck["optimizer"]["state"]
    if args.pins:
        assert len(ck["risk_guard"]["pending"]) == 10


def _failing_worker(rank, ids, url, fn, args, parent):
    if rank == 1:
        (args.out / "sibling").write_text(str(os.getpid()))
        time.sleep(90)
    else:
        deadline = time.monotonic() + 15
        while not (args.out / "sibling").exists() and time.monotonic() < deadline:
            time.sleep(.02)
        raise RuntimeError("injected worker failure")


def test_fail_fast(tmp_path, monkeypatch):
    monkeypatch.setattr(rl_parallel, "_worker", _failing_worker)
    with pytest.raises(torch.multiprocessing.ProcessRaisedException, match="injected worker failure"):
        rl_parallel._spawn(None, SimpleNamespace(cpu_workers=2, out=tmp_path), ())
    sibling = int((tmp_path / "sibling").read_text())
    with pytest.raises(ChildProcessError):
        os.waitpid(sibling, os.WNOHANG)


@pytest.mark.parametrize("backend", ["gloo", "file", "file-pins"])
def test_two_process_physics(backend, tmp_path, monkeypatch):
    if backend == "gloo":
        if not dist.is_gloo_available():
            pytest.skip("PyTorch lacks Gloo")
        try:
            socket.if_nameindex()
        except PermissionError:
            pytest.skip("Local Gloo sockets disabled")
    pytest.importorskip("isaaclab")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "void")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    out = tmp_path / "run"
    out.mkdir()
    args = _args("--device", "cpu", "--cpu-workers", "2", "--num-envs", "48" if backend == "file-pins" else "12",
                 "--batch-envs", "3", "--iters", "2", "--out", str(out))
    args.pins = backend == "file-pins"
    if backend == "gloo":
        rl_parallel.launch(_exercise, args)
    else:
        torch.multiprocessing.spawn(_offline_worker, args=(args,), nprocs=2)
    _assert_run(args)
