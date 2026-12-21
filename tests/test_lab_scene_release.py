"""Exercise scene ownership and pool teardown without a desktop GPU."""

from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch
import warp as wp

pytest.importorskip("isaaclab")
from qyro_t1 import lab_env
from t1.actor_graph import ActorGraph


@pytest.mark.parametrize("fail", [False, True])
def test_release_restores_warp_pool_threshold(monkeypatch, fail):
    from warp._src import context

    wp.init()
    dev = SimpleNamespace(is_mempool_supported=True, ordinal=3)
    events = []
    monkeypatch.setattr(wp, "get_device", lambda _: dev)
    monkeypatch.setattr(wp, "get_mempool_release_threshold", lambda d: 123456)
    monkeypatch.setattr(wp, "set_mempool_release_threshold", lambda d, n: events.append(n))
    monkeypatch.setattr(wp, "synchronize_device", lambda d: events.append("sync"))
    monkeypatch.setattr(context.runtime.core, "wp_cuda_device_graph_mem_trim",
                        lambda ordinal: events.append(("trim", ordinal)))

    def empty():
        events.append("empty")
        if fail:
            raise RuntimeError("test")

    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    if fail:
        with pytest.raises(RuntimeError, match="test"):
            lab_env._release_cuda_pools(torch.device("cuda:3"))
        assert events == [0, "sync", "empty", 123456]
    else:
        lab_env._release_cuda_pools(torch.device("cuda:3"))
        assert events == [0, "sync", "empty", "sync", ("trim", 3), 123456]


@pytest.mark.skipif(not (Path(__file__).parents[1] / "assets/t1.xml").is_file(), reason="needs T1 fixture")
def test_rebuild_drops_old_solver_and_keeps_optimizer(tmp_path):
    args = SimpleNamespace(device="cpu", num_envs=2, gait="cat-smooth", dr_profile="deploy",
                           continue_on_contact=True, limit_n=.5, waypoint_mode="fan",
                           lab_graph=False, physics_wm="timed", out=tmp_path)
    p = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.Adam([p])
    p.sum().backward()
    opt.step()
    actor = ActorGraph(p.device)
    actor.grads = (p.grad,)
    actor.warmed = 3
    phases = SimpleNamespace(replay=torch.ones(10))
    env = lab_env.LabEnv(args, 2000, 16, False)
    env.reset()
    env.step(torch.zeros(2, 12))
    agent = SimpleNamespace(device=p.device, task=env.legs.task, actor_graph=actor, optimizers={"policy": opt})
    env.legs.agent = agent
    old = [weakref.ref(x) for x in (env.legs, env.sim, env.sim.wp_data, phases.replay, p.grad)]
    assert lab_env.release_scene(env, agent, phases) == {}
    assert all(ref() is None for ref in old)
    assert agent.task is None and actor.warmed == 0 and actor.grads is None
    assert opt.state[p]["step"] == 1 and p.grad is None
    assert lab_env.SimulationContext.instance() is None
    other = lab_env.LabEnv(args, 2001, 16, False)
    try:
        env.close()  # A second close must not clear the new singleton.
        assert lab_env.SimulationContext.instance() is other.ctx
        other.reset()
        other.step(torch.zeros(2, 12))
        assert other.sim.ticks == 5
    finally:
        other.close()
