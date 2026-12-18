"""The accelerated root must preserve the implicit derivative of a passive axle."""

from contextlib import nullcontext

import pytest
import torch

from t1 import wheel_dynamics as wd
from t1.spin_kernel import bisect


@pytest.mark.parametrize("with_rolling", [False, True])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_fused_bisection_and_implicit_gradients(with_rolling, device, monkeypatch):
    generator = torch.Generator(device="cpu").manual_seed(903)

    def draw(*tail):
        return torch.randn((2, 97, 2, *tail), generator=generator, device="cpu").to(device)

    # CUDA callers may use a non-default stream for the learner.
    with torch.cuda.stream(torch.cuda.Stream()) if device == "cuda" else nullcontext():
        speed = draw() * 5.
        inertia = draw().abs() * .002 + .0004
        normal = draw() * .4
        arm = draw(5).sigmoid() * .07
        slip = draw(5, 2) * .2
        slope = 1. + draw(5, 2).sigmoid() * 19.
        cap = draw(5).abs() * 25.
        cap[0, ::3] = 0.  # unloaded, including a collapsed search bracket
        cap[1, ::3, :, 1:] = 0.  # ground only
        extras = ()
        if with_rolling:
            extras = (torch.nn.functional.normalize(draw(2), dim=-1), draw(2), cap[..., 0] * .001)
        inputs = (speed, inertia, normal, arm, slip, slope, cap, *extras)
        for t in inputs:
            t.requires_grad_()

        def run():
            delta, angle = wd._implicit_spin(speed, inertia, .5, .020, normal, arm, slip, slope,
                                             cap, extras or None)
            grads = torch.autograd.grad((delta + angle).sum(), inputs)
            return delta, angle, grads

        monkeypatch.setenv("TOY_FUSED_WM", "0")
        reference = run()
        monkeypatch.setenv("TOY_FUSED_WM", "1")
        if device == "cpu":
            # Exercise the very same kernel through Warp's native CPU backend.
            monkeypatch.setattr(wd, "_can_fuse_spin", lambda *args: True)
        actual = run()
        torch.testing.assert_close(actual[:2], reference[:2], atol=3e-5, rtol=2e-5)
        torch.testing.assert_close(actual[2], reference[2], atol=2e-4, rtol=3e-4)


def test_kernel_rejects_mismatched_descriptors():
    free = torch.zeros(3)
    row = torch.ones(3, 5)
    with pytest.raises(ValueError, match="friction disks"):
        bisect(free, row, row[:2], row, row)
