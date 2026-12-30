"""One rank can demand a wider replay or reject the entire Adam transaction."""
from datetime import timedelta
import socket
import time
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from . import k_motion_replay
from .k_guard import guarded_step
from .kl_recovery import KLRejected, history_probe
from .rl_parallel import Team


def _worker(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=20))
    try:
        team = Team("cpu")
        params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
        opt = torch.optim.Adam([dict(params=[p]) for p in params], lr=.01)
        for p in params:
            p.grad = torch.ones_like(p)

        def update(step):
            calls, diagnostics = [], {}
            before = params[0].item()

            def prepare(*args, full_width):
                def probe():
                    calls.append(full_width)
                    if params[0].item() == before:
                        return .4 if step == 1 and rank == 1 and not full_width else 0.
                    return .3 if step == 2 and rank == 0 else .003
                return probe

            with patch.object(k_motion_replay, "prepare_audit", prepare):
                audit = history_probe(None, None, {}, .02, None, team, .02, diagnostics)
                guarded_step(opt, lambda: team.maximum(.002, 0., 0.), .02, motion_k=True, audit=audit)
            assert calls == ([False, True, True] if step == 1 else [False, False])

        update(1)
        snapshot = [(p.clone(), {k: v.clone() for k, v in opt.state[p].items()}) for p in params]
        with pytest.raises(KLRejected) as exc:
            update(2)
        assert exc.value.reason == "post_update" and exc.value.details["ppo_rejected_kl"] == .3
        for p, (old, state) in zip(params, snapshot, strict=True):
            assert torch.equal(p, old) and all(torch.equal(opt.state[p][k], v) for k, v in state.items())
        update(3)
        assert all(opt.state[p]["step"] == 2 and p.item() < -.01 for p in params)
        team.verify(str([p.item() for p in params]))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_two_workers_retry_rollback_and_resume(tmp_path, monkeypatch):
    try:
        interfaces = socket.if_nameindex()
    except PermissionError:
        pytest.skip("Gloo needs permission to enumerate network interfaces")
    if any(name == "lo" for _, name in interfaces):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    group = torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2, join=False)
    deadline = time.monotonic() + 60
    while not group.join(timeout=1):
        if time.monotonic() >= deadline:
            for worker in group.processes:
                if worker.is_alive():
                    worker.kill()
                worker.join(timeout=2)
            pytest.fail("Distributed KL workers timed out")
