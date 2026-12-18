"""Kinematic constants can be warmed by inference before the first actor update."""

import pytest
import torch

from t1 import robot


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_kinematics_inference_then_backward(device):
    robot._geometry.cache_clear()
    for dtype in (torch.float32, torch.float64):
        q = torch.zeros(2, 4, 14, device=device, dtype=dtype, requires_grad=True)
        p = torch.zeros_like(q[..., :3])
        rotation = torch.eye(3, device=device, dtype=dtype)
        with torch.inference_mode():
            frame = robot.toy_probes(p, rotation, q, whole_body=True)
        misses = robot._geometry.cache_info().misses
        feet, probes, radii = robot.toy_probes(p, rotation, q, whole_body=True)
        torch.testing.assert_close((feet, probes, radii), frame)
        torch.testing.assert_close(feet, robot.feet(p, rotation, q))
        torch.testing.assert_close(radii[:18], robot.toy_probes(p, rotation, q)[2])
        assert robot._geometry.cache_info().misses == misses
        assert radii.dtype == dtype and radii.device == q.device
        ((probes.square().sum(-1) * radii).sum() + feet.square().sum()).backward()
        assert torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
        assert (q.grad[..., list(robot.WHEEL_INDICES)] == 0).all()
