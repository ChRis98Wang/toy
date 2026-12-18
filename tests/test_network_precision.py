"""Precision controls stay inside MLP linear layers and never enter exports."""

import pytest
import torch
from torch import nn

from t1 import precision_mode as pm
from t1.eth.foothold import FootholdPredictor
from t1.eth.networks import RunningNorm, mlp


def test_precision_opt_in_keeps_float_master_parameters_and_frozen_gradients(monkeypatch):
    old = torch.get_float32_matmul_precision()
    net = mlp(19, (32,), 9, layer_norm=True)
    fpm = FootholdPredictor(19, (32, 16))
    untouched = pm.MLPLinear(2, 3)
    models = {"wm": net, "fpm": fpm, "toy_risk": untouched}
    x = torch.randn(4, 3, 19, requires_grad=True)
    before = net(x)
    keys = tuple(net.state_dict())
    monkeypatch.setenv("TOY_NET_PRECISION", "bf16")
    assert pm.configure(models, "cpu") == "bf16"
    assert all(m.precision == "bf16" for m in fpm.modules() if isinstance(m, nn.Linear))
    assert untouched.precision == "fp32"
    assert old == torch.get_float32_matmul_precision()
    h = net[0]
    expected = nn.functional.linear(x.bfloat16(), h.weight.bfloat16(), h.bias.bfloat16()).float()
    torch.testing.assert_close(h(x), expected, rtol=0, atol=0)
    y = net(x)
    assert y.dtype == torch.float32 and tuple(net.state_dict()) == keys
    y.square().sum().backward()
    assert all(p.dtype == p.grad.dtype == torch.float32 for p in net.parameters())
    net.requires_grad_(False)
    dx, = torch.autograd.grad(net(x).square().sum(), x)
    assert torch.isfinite(dx).all() and dx.abs().sum() > 0.
    torch.testing.assert_close(net.eval()(x), before, rtol=0, atol=0)
    torch.testing.assert_close(torch.jit.script(net.train())(x), before, rtol=0, atol=0)
    monkeypatch.delenv("TOY_NET_PRECISION")
    assert pm.configure(models, "cpu") == "fp32"
    torch.testing.assert_close(net(x), before, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["bad", "tf32"])
def test_invalid_or_unavailable_precision_fails_early(mode, monkeypatch):
    monkeypatch.setenv("TOY_NET_PRECISION", mode)
    with pytest.raises(ValueError, match="TOY_NET_PRECISION"):
        pm.configure({}, "cpu")


def test_tf32_backward_layout_and_frozen_weights(monkeypatch):
    def gemm(a, b, bias=None):
        return a @ b if bias is None else (a @ b + bias)

    monkeypatch.setattr(pm, "_tf32_mm", gemm)
    x, weight, bias = [torch.randn(*shape, requires_grad=True) for shape in [(17, 8), (13, 8), (13,)]]
    y = pm._TF32Linear.apply(x, weight, bias)
    dy = torch.randn_like(y)
    dx, dw, db = torch.autograd.grad(y, (x, weight, bias), dy)
    torch.testing.assert_close(dx, dy @ weight)
    torch.testing.assert_close(dw, dy.t() @ x)
    torch.testing.assert_close(db, dy.sum(0))
    frozen = pm._TF32Linear.apply(x, weight.detach(), bias.detach())
    torch.testing.assert_close(torch.autograd.grad(frozen, x, dy)[0], dx)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_norm_update_preserves_buffers_and_freezes_after_crossing_limit(device):
    norm = RunningNorm(3, max_count=5).to(device)
    ids = [x.data_ptr() for x in norm.buffers()]
    x = torch.randn(7, 3, device=device)
    norm.update(x[:4])
    norm.update(x[4:])
    norm.update(torch.full_like(x, float("nan")))
    norm.update(x[:0])
    assert norm.count == 7
    torch.testing.assert_close(norm.mean, x.mean(0))
    torch.testing.assert_close(norm.var, x.var(0, unbiased=False))
    assert [x.data_ptr() for x in norm.buffers()] == ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["tf32", "bf16"])
def test_low_precision_device_graph_capture(mode, monkeypatch):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires Ampere or newer")
    old = torch.get_float32_matmul_precision()
    monkeypatch.setenv("TOY_NET_PRECISION", mode)
    with torch.cuda.stream(torch.cuda.Stream()):
        layer = pm.MLPLinear(132, 15).cuda()
        x = torch.randn(23, 132, device="cuda", requires_grad=True)
        norm = RunningNorm(132, max_count=60).cuda()
        pm.configure({"policy": layer}, "cuda")
        def step():
            norm.update(x)
            y = layer(x)
            return y, torch.autograd.grad(y.sum(), (x, layer.weight, layer.bias))

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y, grad = step()
        x.detach().normal_()
        graph.replay()
        ref = nn.functional.linear(x, layer.weight, layer.bias)
        torch.testing.assert_close(y, ref, atol=.012, rtol=.02)
        expected = torch.autograd.grad(ref.sum(), (x, layer.weight, layer.bias))
        torch.testing.assert_close(grad, expected, atol=.06, rtol=.02)
        assert old == torch.get_float32_matmul_precision()
