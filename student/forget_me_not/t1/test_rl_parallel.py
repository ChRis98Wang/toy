"""Two independent CPU workers exercise the same reductions as NCCL."""
from datetime import timedelta
from types import SimpleNamespace
import socket
import pytest
import torch
import torch.distributed as dist
from . import rl_parallel as parallel
from .k_guard import guarded_step


def _run(rank, store):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store,
                            timeout=timedelta(seconds=30))
    try:
        g = parallel.Team("cpu")
        g.verify("same")
        with pytest.raises(RuntimeError, match="disagree"):
            g.verify(str(rank))
        p, q, unused = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
        opt = torch.optim.Adam([dict(params=[v]) for v in (p, q, unused)], lr=.01)
        p.data.fill_(rank)
        g.initialize(opt)
        assert p.item() == 0.
        p.grad = torch.tensor([1. + 2 * rank])
        if rank:
            q.grad = torch.tensor([6.])
        g.gradients(opt)
        assert p.grad.item() == 2 and q.grad.item() == 3 and unused.grad is None
        adv = torch.tensor([1., float("nan")]) if rank == 0 else torch.tensor([2., 3.])
        mask = adv.isfinite()
        norm = g.advantages(adv, mask, rank+1)
        assert g.ppo_factor.item() == pytest.approx(2*(rank+1)/3.)
        expected = torch.tensor([-1., 0.]) if rank == 0 else torch.tensor([0., 1.])
        torch.testing.assert_close(norm, expected / (2/3)**.5)
        def replay():
            return g.maximum(p.item()**2 * (400 if rank else 10), 0., 0.)
        guard = guarded_step(opt, replay, .02)
        assert guard["ppo_backtracks"] == 1 and guard["ppo_exact_kl_after"] == pytest.approx(.01)
        g.verify(str([p.item(),q.item(),guard]))
        assert g.maximum(float("nan") if rank == 1 else 0.) == [float("inf")]
        scores = dict(episodes=3, gait_leg_ticks=10+rank*20, gait_consistency=rank)
        greedy = dict(episodes=1+rank, goals=1, gentle_goals=rank, mean_peak_n=10+rank*15)
        domain = dict(mix_i_ppo_episodes=2-rank, mix_i_ppo_goals=1, dr_full_episodes=3)
        perf = parallel.performance(g, SimpleNamespace(lab_graph=False, num_envs=12),
            dict(ppo_samples=rank+1, valid_samples=20), scores, greedy, 1., 1.+rank, domain)
        assert scores["episodes"] == 6 and scores["gait_consistency"] == .75
        assert greedy["goal_rate"] == 2/3 and greedy["gentle_goal_rate"] == 1/3 and greedy["mean_peak_n"] == 20
        assert domain["mix_i_ppo_goal_rate"] == 2/3 and domain["dr_full_episodes"] == 6
        assert perf["global_steps_per_second"] == 1024 and perf["global_ppo_samples"] == 3
        assert perf["global_envs"] == 24 and perf["global_valid_samples"] == 40
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_gloo(tmp_path, monkeypatch):
    try:
        interfaces = socket.if_nameindex()
    except PermissionError:
        pytest.skip("Gloo needs permission to enumerate network interfaces")
    if any(name == "lo" for _, name in interfaces):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    torch.multiprocessing.spawn(_run, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_plan_and_reservation(monkeypatch, tmp_path):
    from tools import toy_gpu_queue as queue
    monkeypatch.setattr(queue.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(queue.batch, "gpu_uuid", lambda i: "GPU-abc" + str(i))
    args = SimpleNamespace(gpus=parallel.devices("1, 3"), device="cuda:0", plan=True)
    assert parallel.launch(lambda a, t: t, args) is None
    assert not list(tmp_path.iterdir())
    args.plan = False
    def probe(fn, a, ids):
        assert ids == ("GPU-abc1", "GPU-abc3")
        with pytest.raises(ValueError, match="reserved"):
            parallel.launch(None, a)
        return True
    monkeypatch.setattr(parallel, "_launch", probe)
    assert parallel.launch(None, args) and parallel.launch(None, args)
