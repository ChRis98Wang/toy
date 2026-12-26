"""One V25 fit per active batch; comparing against independent projections."""
import pytest
import torch

from .foot_memory import BANK_SIZE, GRAVITY_TICKS, FootMemory
from .footprint_tof import ToFFootprints
from .risk_field import RiskFieldHead
from .test_footprint_tof import _scene


@pytest.mark.parametrize("mode", ["anchored", "legacy"])
def test_shared_exposure_matches_separate_sensor_paths(monkeypatch, mode):
    memory = FootMemory()
    memory.stationary_bootstrap = True
    head = RiskFieldHead(8)
    head.map_mode = mode
    depth, gravity, _ = _scene(block=(.82, -.14, .05))
    depth = depth.repeat(5, 1, 1)
    gravity = gravity.expand(5, 3)
    bank = torch.zeros(5, BANK_SIZE)
    state = torch.zeros(5, head.state_size)
    window = torch.zeros(5, GRAVITY_TICKS, 3)
    window[..., 0] = .01
    window[..., 2] = -.025
    age = torch.tensor([.04, float("nan"), .17, -.02, .075])
    calls = []
    original = ToFFootprints._project

    def count(self, depth, gravity):
        calls.append(len(depth))
        return original(self, depth, gravity)

    monkeypatch.setattr(ToFFootprints, "_project", count)
    for ids in (torch.arange(5), torch.tensor([0, 2, 4]), torch.arange(0), torch.tensor([4])):
        args = (bank, gravity, window, depth, age, ids)
        previous = memory.gravity_history(bank, gravity)
        expected = memory.update(*args)
        reference = head.update_grid(state, window[:, -1], depth, previous, window, age, ids)

        calls.clear()
        bank, history, projection = memory.observe(*args, with_dense=True)
        actual = head.update_grid(state, window[:, -1], depth, history, window, age, ids,
                                  projection=projection)
        assert calls == ([len(ids)] if len(ids) else [])
        torch.testing.assert_close(bank, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        view, anchor = actual
        state = head.pack_state(view[:, 0], view, anchor)
        # One independent lane resets and the next packet sees different returns.
        bank[0].zero_()
        state[0].zero_()
        depth[:, 30:37, 34:39] = float("nan")


def test_local_selection_retains_full_scale_and_tie_breaks():
    memory = FootMemory()
    memory.local_read = True
    centres = torch.tensor([[[.22, .16], [.22, -.16], [-.14, .13], [-.14, -.13]]])
    points = memory.points(torch.zeros(1, BANK_SIZE))
    points[0, :2, :2] = centres[0, 0]
    points[0, :2, 2] = 1.0
    points[0, 2, :2] = centres[0, 2]
    points[0, 2, 2] = -1.0
    best = memory._local_best(points, centres)
    assert best.dtype == torch.int32
    assert best[0, 3] == 65536 * points.shape[1]
    assert best[0, 27] == 65536 * points.shape[1] - 2
    slots = memory.read(points, centres=centres).view(1, 32, 4)
    torch.testing.assert_close(slots[0, [3, 27]], points[0, [0, 2]], atol=0, rtol=0)
