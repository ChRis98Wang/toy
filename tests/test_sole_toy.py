"""The sole target must use force, normal and surface from one solver record."""
from types import SimpleNamespace

import mujoco_warp as mjw
import pytest
import torch
import warp as wp

from qyro_t1.lab_contacts import FastContacts


def _check(device, monkeypatch):
    # Geometries: floor, toy, four feet, two housings, chassis.
    groups = torch.tensor([-1, -2, 0, 1, 2, 3, 6, 7, 12], device=device)
    up, down, side = (0., 0., 1.), (0., 0., -1.), (1., 0., 0.)
    records = [
        (0, (0, 2), up, (0., 0., 500.)),      # floor plus toy under same FL
        (0, (1, 2), up, (3., 0., 4.)),        # norm, not vertical component
        (0, (1, 2), up, (0., 0., 4.)),        # max, not sum
        (0, (3, 1), down, (0., 0., -61.)),    # reversed FR
        (0, (4, 0), down, (0., 0., -90.)),    # ground-only RL
        (0, (1, 4), side, (5., 0., 120.)),    # simultaneous side friction
        (0, (1, 5), down, (0., 0., -210.)),   # top
        (0, (1, 6), up, (0., 0., 170.)),      # RL housing
        (0, (7, 1), down, (0., 0., -180.)),   # RR housing
        (0, (1, 8), up, (0., 0., 190.)),
        (0, (2, 4), up, (0., 0., 900.)),      # self contact
        (1, (1, 4), (.7071, 0., .7071), (0., 0., 60.)),   # inclusive bottom cone
        (1, (5, 1), down, (0., 0., -80.)),
        (1, (1, 2), up, (0., 0., .5)),
        (1, (1, 2), up, (0., 0., .5)),        # two weak points never pool
        (1, (1, 3), (.6, 0., .8), (-9., 0., 1.)),         # negative normal force
        (1, (1, 3), (.6, 0., .8), (9., 0., -1.)),         # downward resultant
        (1, (1, 3), (.8, 0., .6), (0., 0., 98.)),         # outside bottom cone
        (1, (-1, 2), up, (0., 0., 500.)),
        (2, (1, 2), up, (0., 0., 500.)),     # invalid world
        (1, (1, 2), up, (0., 0., 999.)),     # stale past active prefix
    ]
    n = len(records)
    worlds, pairs, normals, xyz = zip(*records)

    def ints(data):
        return torch.tensor(data, device=device, dtype=torch.int32)

    count = ints([n - 1])
    frame = torch.zeros(n, 3, 3, device=device)
    frame[:, 0] = torch.tensor(normals, device=device)
    raw = torch.full((n, 6), 5000., device=device)  # high torques never count
    raw[:, :3] = torch.tensor(xyz, device=device)
    contact = SimpleNamespace(geom=wp.from_torch(ints(pairs), dtype=wp.vec2i),
                              worldid=wp.from_torch(ints(worlds)), frame=wp.from_torch(frame, dtype=wp.mat33))
    data = SimpleNamespace(nacon=wp.from_torch(count), contact=contact)
    legs = SimpleNamespace(n=2, groups=groups, toy_indices=torch.tensor([-1, 0] + [-1] * 7, device=device),
                           sim=SimpleNamespace(wp_data=data, wp_model=None),
                           cfg=SimpleNamespace(limit_n=.5), episodes=SimpleNamespace(num_toys=1),
                           wp_ids=None, raw=wp.from_torch(raw, dtype=wp.spatial_vector),
                           wheel_labels=SimpleNamespace(sample=lambda *args: None))
    monkeypatch.setattr(mjw, "contact_force", lambda *args: None)
    collector = FastContacts(legs)
    collector.sample()
    legacy = collector.buffer
    original = wp.to_torch(legacy).clone()
    assert collector.sole_peaks is None
    peaks = collector.enable_sole_peaks()
    assert peaks.data_ptr() == collector.enable_sole_peaks().data_ptr()
    collector.sample()
    torch.testing.assert_close(wp.to_torch(legacy), original)
    if device == "cpu":
        replay = collector.sample
    else:
        with wp.ScopedCapture(stream=wp.get_stream(), capture_mode=wp.CaptureMode.THREAD_LOCAL) as cap:
            collector.sample()
        def replay():
            wp.capture_launch(cap.graph)
    peaks.zero_()
    replay()
    count.zero_()
    for _ in range(3):
        replay()
    count.fill_(2)
    raw[1, :3] = torch.tensor([0., 0., 7.], device=device)
    replay()
    toy, surface = peaks.clone().unbind(1)
    assert toy.tolist() == [[7., 61., 0., 0.], [0., 0., 60., 80.]]
    assert surface.tolist() == [[500., 61., 90., 0.], [0., 0., 60., 80.]]
    peaks.zero_()
    count.zero_()
    replay()
    assert not peaks.any() and toy[0, 0] == 7.


def test_sole_single_solver_point_and_step_lifetime(monkeypatch):
    wp.init()
    with wp.ScopedDevice("cpu"):
        _check("cpu", monkeypatch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an NVIDIA GPU")
def test_sole_graph_replay(monkeypatch):
    wp.init()
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.device(0), torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        _check("cuda:0", monkeypatch)
        stream.synchronize()
