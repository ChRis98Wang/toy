"""Fused detached nearest-cell search must leave distance gradients unchanged."""

import pytest
import torch

from t1.eth.field import GeometryField


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("window", [3, 5])
def test_column_fusion_preserves_distances_normals_and_vjp(device, window):
    gen = torch.Generator().manual_seed(281)
    h = torch.randint(0, 6, (41, 37), generator=gen).float() * .018
    h[8:17, 9:18] = .0
    field = GeometryField(h.to(device), (-.24, -.24), .015, window)
    pts = torch.rand((4, 301, 6), generator=gen)[..., ::2]
    pts.mul_(torch.tensor([.80, .82, .23])).sub_(torch.tensor([.35, .38, .07]))
    pts[0, :5] = torch.tensor([[0., 0., .10], [.0075, .0075, 0.], [0., .015, -.01],
                               [-.24, -.24, .03], [.50, .53, .98]])
    x = pts.to(device).requires_grad_()
    def evaluate(enabled):
        field.fused = enabled
        d, n = field.query(x, normal=True)
        grad, = torch.autograd.grad(d.sum(), x)
        return d.detach(), n, grad
    slow, fast = evaluate(False), evaluate(True)
    for a, b in zip(slow, fast):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=2.e-6)
    assert field.query(x[0, 0]).ndim == 0
    assert field.query(x[:0]).numel() == 0
