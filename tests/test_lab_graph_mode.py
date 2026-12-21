"""The two Lab CUDA hosts share a strict default, independent of private assets."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from t1 import actor_graph


def test_lab_defaults(monkeypatch):
    for var in ("TOY_CUDA_GRAPH", "IMAGINATION_BATCH", "IMAGINATION_MICROBATCH"):
        monkeypatch.delenv(var, raising=False)
    resolve = actor_graph.resolve_lab_graph
    assert resolve("isaaclab", True, None)
    assert resolve("isaaclab", True, True)
    assert not resolve("isaaclab", False, None)
    assert not resolve("mjlab", True, None)
    with pytest.raises(ValueError, match="requires"):
        resolve("isaaclab", False, True)
    assert actor_graph.lab_microbatch(4096) == 2048
    assert actor_graph.lab_microbatch(512) == 512
    monkeypatch.setenv("IMAGINATION_MICROBATCH", "1500")
    with pytest.raises(ValueError, match="MICROBATCH"):
        resolve("isaaclab", True, None)
    monkeypatch.setenv("IMAGINATION_MICROBATCH", "512")
    assert resolve("isaaclab", True, None)
    monkeypatch.setenv("IMAGINATION_BATCH", "512")
    assert resolve("isaaclab", True, None)
    monkeypatch.setenv("TOY_CUDA_GRAPH", "0")
    with pytest.raises(ValueError, match="TOY_CUDA_GRAPH"):
        resolve("isaaclab", True, None)
    assert not resolve("isaaclab", True, False)


def test_required_graph_never_retries_failed_capture(monkeypatch):
    @contextmanager
    def invalid(*args):
        raise RuntimeError("invalid capture")
        yield

    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(actor_graph, "_capture", invalid)
    policy = torch.nn.Linear(1, 1)
    agent = SimpleNamespace(policy=policy, optimizers={"policy": policy})
    graph = actor_graph.ActorGraph(torch.device("cpu"))
    graph.enabled = graph.required = True
    with pytest.raises(RuntimeError, match="invalid capture"):
        graph._replay(agent, {}, torch.arange(1))
    assert graph.status == "capture_failed" and graph.replays == 0
    with pytest.raises(RuntimeError, match="disabled"):
        graph.run(agent, {}, torch.arange(1))
