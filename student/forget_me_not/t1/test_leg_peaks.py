"""CPU regressions for the control-step labels used by the collision predictor."""
import torch

from qyro_t1.contacts import LegToyPeaks, ToyContacts


def test_leg_peaks_track_every_substep_and_own_the_snapshot():
    collector = LegToyPeaks()
    # Match the Warp decoder's buffer layout and overwrite storage each tick.
    scratch = torch.zeros(2, 13)
    for step in range(5):
        scratch.zero_()
        scratch[:, 12] = 500.  # A base impact must not label any of the legs.
        scratch[0, (0, 4, 8, 4, 0)[step]] = (12., 6., 61., 7., 2.)[step]
        scratch[0, 1] = .5
        scratch[1, 11] = 60.
        if step == 0:
            scratch[0, 6] = 32.
        if step == 4:
            scratch[1, 2] = 81.
        collector.observe_peaks(scratch)
    peaks = collector.finish_step()
    scratch.zero_()
    for _ in range(5):
        collector.observe_peaks(scratch)
    assert not collector.finish_step().any()
    torch.testing.assert_close(peaks, torch.tensor([[61., .5, 32., 0.], [0., 0., 81., 60.]]))


def test_leg_peaks_match_reference_toy_wrenches():
    # Tap the same per-body maxima produced by the reference contact reducer.
    collector = LegToyPeaks()

    class Reference(ToyContacts):
        def observe_peaks(self, substep, by_body, *, record_feet):
            super().observe_peaks(substep, by_body, record_feet=record_feet)
            collector.observe_peaks(by_body)

    guard = Reference(2, "cpu", .5)
    pairs = torch.tensor([[-2, 0], [0, -2], [-2, 5], [2, -1], [10, -2],
                          [11, -2], [-2, 12], [-2, 6]])
    worlds = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    valid = torch.tensor([True] * 7 + [False])
    force = torch.zeros(8, 3)
    force[0] = torch.tensor([3., 4., 0.])
    # A second FL contact, FR shank, floor, RL and RR thighs, base and padding.
    force[1:, 2] = torch.tensor([-4., 6., 150., 7., 8., 200., 250.])
    guard.sample(1, pairs, worlds, valid, force)
    torch.testing.assert_close(guard.peak, torch.tensor([6., 200.]))
    torch.testing.assert_close(collector.finish_step(), torch.tensor([[5., 6., 0., 0.], [0., 0., 7., 8.]]))
