"""Compare tiled, no-grad candidate masks to full world-frame IK."""
import pytest
import torch

from t1 import leg_ik, robot, world_reference
from t1.eth.rotations import so3_exp


def _full_mask(candidates, p, R):
    xy = candidates.transpose(-3, -2)
    xyz = torch.cat((xy, torch.zeros_like(xy[..., :1])), -1)
    return leg_ik.solve(p.unsqueeze(-2), R.unsqueeze(-3), xyz)[1].transpose(-1, -2)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_grid_matches_joint_solver_including_rejected_candidates(monkeypatch, dtype):
    rng = torch.Generator().manual_seed(32)
    p = .03 * torch.randn(2, 3, 3, dtype=dtype, generator=rng)
    p[..., 2] += .38
    R = so3_exp(.12 * torch.randn(2, 3, 3, dtype=dtype, generator=rng))
    nominal = robot.feet(p, R, p.new_tensor(robot.QPOS0[7:]))[..., :2]
    xy = nominal.unsqueeze(-2) + .08 * torch.randn(2, 3, 4, 49, 2, dtype=dtype, generator=rng)
    xy[..., 0, 0, 0] = torch.nan
    xy[..., 1, 1, 1] = torch.inf
    xy[..., 2, -1, 0] += 2.
    expected = _full_mask(xy, p, R)
    assert expected.any() and not expected[..., 0, 0].any() and not expected[..., 2, -1].any()

    widths = []
    original = leg_ik._ground_tile

    def record(tile, *args):
        assert not torch.is_grad_enabled()
        widths.append(tile.shape[-3])
        return original(tile, *args)

    monkeypatch.setattr(leg_ik, "_ground_tile", record)
    monkeypatch.setattr(leg_ik, "_MAX_TILE_VALUES", 2 * 3 * 4 * 25 * 2)
    actual = world_reference.reachable(xy.requires_grad_(), p.requires_grad_(), R.requires_grad_())
    assert widths == [25, 24]
    assert torch.equal(actual, expected)


def test_ground_mask_preserves_joint_limit_rounding():
    # A different grouping of the rotation matmul can flip a marginal candidate.
    rng = torch.Generator().manual_seed(12)
    p = .03 * torch.randn(32, 3, generator=rng)
    p[:, 2] = 0.
    R = so3_exp(.15 * torch.randn(32, 3, generator=rng))
    q = p.new_tensor(robot.QPOS0[7:]).repeat(32, 1)
    q[:, 0] = leg_ik.limits(p)[1][0, 0] + torch.linspace(-2e-5, 2e-5, 32)
    p[:, 2] = -robot.feet(p, R, q)[:, 0, 2]
    xy = robot.feet(p, R, q)[..., :2].unsqueeze(-2)
    xy = xy + 1e-6 * torch.randn(32, 4, 49, 2, generator=rng)
    assert torch.equal(world_reference.reachable(xy, p, R), _full_mask(xy, p, R))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs a CUDA device")
def test_ground_grid_peak_and_cuda_graph_replay():
    p = torch.tensor([[0., 0., .38]], device="cuda").repeat(4096, 1)
    R = torch.eye(3, device="cuda").repeat(len(p), 1, 1)
    xy = robot.feet(p, R, p.new_tensor(robot.QPOS0[7:]))[..., :2].unsqueeze(-2).repeat(1, 1, 49, 1)

    def measure(fn):
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        result = fn(xy, p, R)
        return result, torch.cuda.max_memory_allocated() - before

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            world_reference.reachable(xy, p, R)
        expected, full = measure(_full_mask)
        actual, tiled = measure(world_reference.reachable)
        assert torch.equal(expected, actual) and actual.any()
        assert tiled < full
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            valid = world_reference.reachable(xy, p, R)
        graph.replay()
        assert torch.equal(valid, expected)
        xy.add_(2.)
        graph.replay()
        assert not valid.any()
    torch.cuda.current_stream().wait_stream(stream)
