"""Reproduce the training layout in CPU playback without loading Lab or a viewer."""
from dataclasses import asdict

import pytest

from .distill_play import configuration, options
from .mix_i import MixI, VERSION


def _play(ck, *overrides, filename="student.pt"):
    args = options(["--toy-root", ".", "--checkpoint", filename, "--device", "cpu",
                    "--headless", *overrides])
    return configuration(args, ck)


@pytest.mark.parametrize("iteration,shares", [
    (1, (.75, .70)), (300, (.75, .70)), (301, (1., 1.)),
    (1500, (.75, .70)), (1501, (1., 1.)),
])
@pytest.mark.parametrize("scratch", [False, True])
def test_mix_i_playback_keeps_saved_layout_and_dr(iteration, shares, scratch):
    course = MixI(31517, 25, 50_000, k_scratch=scratch)
    for i in range(1, iteration):
        course.advance(i, {}, {})
    active = course.current(iteration)
    course.advance(iteration, {}, {})
    expected_seed = course.seed + active.layout
    cfg = dict(mix_i=VERSION, adaptive_distill="adaptive_v2", seed=course.seed,
               layout_iters=course.layout_iters, mixed_schedule=dict(end=course.until, adaptive=VERSION),
               sync_read=True, vision_geometry=dict(renderer="warp_toy_mesh"),
               gait="trot-precision", vision_dr="v25", progressive_dr=True)
    if scratch:
        cfg.update(k_scratch=True, k_inputs="wheel-risk")
        shares = active.full, active.heavy
    ck = dict(config=cfg, iteration=iteration, mix_g=course.state_dict())
    default = _play(ck)
    assert default.mix_i and (default.toys, default.seed) == (active.toys, expected_seed)
    assert (default.full_share, default.heavy_probability) == shares
    assert default.vision_dr == "v25" and default.sync_read
    custom = _play(ck, "--toys", "4", "--seed", "7", filename="latest.pt")
    assert custom.mix_i and (custom.toys, custom.seed) == (4, 7)
    assert (custom.full_share, custom.heavy_probability) == shares
    assert _play(ck, "--toys", "8").seed == expected_seed
    assert ck["mix_g"] == course.state_dict()
    with pytest.raises(ValueError, match="playback schedule"):
        _play(dict(ck, iteration=iteration + 1))


def test_previous_adaptive_student_still_uses_saved_layout():
    active = MixI(10, 25, 500).current(1)
    cfg = dict(seed=10, adaptive_distill="adaptive_v2", mixed_schedule={})
    args = _play(dict(config=cfg, mix_g=dict(last=asdict(active))))
    assert not args.mix_i
    assert (args.toys, args.seed) == (active.toys, 10)
    assert (args.full_share, args.heavy_probability) == (active.full, active.heavy)
