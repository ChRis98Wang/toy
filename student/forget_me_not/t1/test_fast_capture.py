"""Packed collection keeps every fresh exposure and the original DR schedule."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from .distill_frames import DepthFrames
from .distill_rollout import Stream


@pytest.mark.parametrize("fused", [True, False])
def test_mixed_resets_preserve_v25_calibration_and_held_frames(fused):
    pytest.importorskip("warp")
    from .distill_camera import ToyCamera
    from .mix_i_dr import OpticalStress
    from .vision_dr import V25_RAMP_STEPS

    n = 5
    ref, fast = [ToyCamera([], n, "cpu", 123, fused_tof=fused) for _ in range(2)]
    fast.reuse_image = True
    for cam in (ref, fast):
        cam.visual.episodes.light_probability = .3
        cam.stress = OpticalStress(n, "cpu", 123)
        cam.track_exposure = cam.stationary_history = True
    p = torch.zeros(n, 3)
    p[:, 2] = .38
    rotation = torch.eye(3).expand(n, 3, 3)
    frames = [DepthFrames(), DepthFrames()]
    start = fast.image.data_ptr()
    for t in range(17):
        p[:, 0] += .009
        reset = np.full(n, t in (0, 12))
        if t in (3, 6, 7, 14):
            reset[[t % n, 2]] = True
        for cam, replay in zip((ref, fast), frames):
            image, _ = cam.capture(p, rotation, p, reset if cam is fast else torch.from_numpy(reset),
                                   V25_RAMP_STEPS + t)
            replay.append(image, cam.fresh_device_ids, cam.fresh_ids)
        assert ref.fresh_ids == fast.fresh_ids
        assert start == fast.image.data_ptr()
        for key in ("image", "offset", "optical", "depth_age_s"):
            torch.testing.assert_close(getattr(fast, key), getattr(ref, key), rtol=0, atol=0)
    torch.testing.assert_close(frames[0].pack(), frames[1].pack(), rtol=0, atol=0)


def test_sparse_field_snapshots_before_inplace_reset():
    source = torch.randn(4, 4, 32, 24)
    ref, selected = DepthFrames(), DepthFrames()
    for fresh in ([], [0, 2], [2, 3], [3], [], [0, 1, 2, 3]):
        ids = torch.tensor(fresh, dtype=torch.long)
        ref.append(source.half(), ids, fresh)
        selected.append_selected(source.index_select(0, ids).half(), len(source), fresh)
        source.normal_()
    torch.testing.assert_close(selected.pack(), ref.pack(), rtol=0, atol=0)


def test_host_reset_is_tied_to_its_transition():
    # Stop at the renderer boundary, before any action is issued.
    class Captured(Exception):
        pass

    def capture(p, R, v, reset, *args, **kwargs):
        raise Captured(reset)

    flags = torch.tensor([False, True])
    cached = flags.numpy().copy()
    stream = SimpleNamespace(fast=True, reset=flags, no_reset=np.zeros(2, bool),
                             env=SimpleNamespace(last_auto_reset=(flags, cached)),
                             _sensors=lambda *_: {}, robot_mesh=None,
                             clock=None, camera=SimpleNamespace(capture=capture))
    for mask, did_reset, expected in ((flags, True, cached), (flags, False, stream.no_reset),
                                      (flags.clone(), True, None)):
        stream.reset = mask
        with pytest.raises(Captured) as caught:
            Stream._student(stream, SimpleNamespace(did_reset=did_reset), None, 0, state=(None,) * 3)
        assert caught.value.args[0] is (expected if expected is not None else mask)
