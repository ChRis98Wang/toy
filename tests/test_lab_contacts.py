"""Check per-tick Lab reduction without needing a T1 asset or training weights."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
import pytest
import torch
import warp as wp

from qyro_t1.contacts import ToyContacts, ToyEpisodes
from qyro_t1.lab_contacts import FastContacts
from t1.wheel_labels import WheelLabels


def _collector(sim, groups, toy_ids, n, limit):
    data = sim.wp_data
    device = groups.device
    ids = torch.arange(data.contact.geom.size, device=device, dtype=torch.int32)
    return SimpleNamespace(
        n=n, device=device, cfg=SimpleNamespace(limit_n=limit), sim=sim, groups=groups, toy_indices=toy_ids,
        episodes=ToyEpisodes(n, device, 2, .004), wheel_labels=WheelLabels(groups, 1, n),
        wp_ids=wp.from_torch(ids), raw=wp.zeros(ids.numel(), dtype=wp.spatial_vector, device=str(device)),
    )


def _reference(legs, guard, substep):
    """Torch reference from Simulator.forces and LegControl.sample_forces."""
    d = legs.sim.wp_data
    pairs = wp.to_torch(d.contact.geom).long().clamp(0, len(legs.groups) - 1)
    world = wp.to_torch(d.contact.worldid)
    valid = wp.to_torch(legs.wp_ids) < wp.to_torch(d.nacon)[0]
    force = wp.to_torch(legs.raw)[:, :3]
    groups = legs.groups[pairs]
    guard.sample(substep, groups, world, valid, force, episodes=legs.episodes,
                 toy_ids=legs.toy_indices[pairs].amax(-1))
    a, b = groups.unbind(-1)
    keep = valid & ((a < 0) ^ (b < 0))
    index = world.long().clamp(0, legs.n - 1) * 13 + torch.maximum(a, b).clamp_min(0)
    signed = torch.where((b >= 0)[:, None], force, -force)
    f = torch.where(keep[:, None], signed, 0.)
    toy = ((a == -2) | (b == -2)) & keep & (f.square().sum(-1) > .25)
    result = force.new_zeros(legs.n * 13, 4)
    result.index_add_(0, index, torch.cat((f, toy.float()[:, None]), -1))
    return result.view(legs.n, 13, 4)


def test_flipped_pairs_debounce_multicontact_and_no_alias(monkeypatch):
    wp.init()
    # Geometry groups are ground, two toys, two feet and a shank.
    groups = torch.tensor([-1, -2, -2, 0, 1, 5])
    toy_ids = torch.tensor([-1, 0, 1, -1, -1, -1])
    pairs = torch.tensor([[1, 3], [3, 1], [1, 4], [5, 2], [0, 3], [4, 3],
                          [0, 1], [1, 3], [3, 2], [2, 5], [1, 4]], dtype=torch.int32)
    worlds = torch.tensor([0] * 7 + [1] * 4, dtype=torch.int32)
    count = torch.tensor([10], dtype=torch.int32)
    data = SimpleNamespace(nacon=wp.from_torch(count), contact=SimpleNamespace(
        geom=wp.from_torch(pairs, dtype=wp.vec2i), worldid=wp.from_torch(worlds)))
    legs = _collector(SimpleNamespace(wp_data=data, wp_model=None), groups, toy_ids, 2, 2.)
    monkeypatch.setattr(mjw, "contact_force", lambda *_: None)
    monkeypatch.setattr(legs.wheel_labels, "sample", lambda *_: None)
    raw = wp.to_torch(legs.raw)
    raw[:, 0] = torch.tensor([3., 5., 4., 12., 800., 60., 70., 2., 1., 1., 999.])
    raw[:, 3:] = 100.  # Torque is not part of a threshold force.
    reference = SimpleNamespace(**vars(legs))
    reference.episodes = ref = ToyEpisodes(2, "cpu", 2, .004)
    actual = legs.episodes
    fast = FastContacts(legs)
    first = None
    for block in range(2):
        ref_guard, guard = (ToyContacts(2, "cpu", 2.) for _ in range(2))
        ref.begin_step()
        actual.begin_step()
        for tick in range(1, 6):
            count.fill_(10 if (block, tick) in ((0, 1), (1, 2)) else 0)
            fast.sample()
            result = fast.consume(tick, guard, actual)
            expected = _reference(reference, ref_guard, tick)
            torch.testing.assert_close(result, expected)
            if first is None:
                first = result
        for name in ("peak", "body", "first", "first_force", "foot_hits"):
            torch.testing.assert_close(getattr(guard, name), getattr(ref_guard, name))
        assert guard.first.tolist() == [block + 1, 0]
        # Neither the 800 N ground contact nor torque contributes to toy peaks.
        assert guard.peak.tolist() == [12., 2.]
        output = actual.finish_step(torch.zeros(2))
        torch.testing.assert_close(output, ref.finish_step(torch.zeros(2)))
        assert output["toy_events"].tolist() == [2, 0]
    # The first replay's force survives later zeroes. Reversing a geom pair
    # reverses its force, but its peak and hit count remain positive.
    assert first[0, 0].tolist() == [798., 0., 0., 2.]
    assert first[1, 0, 3] == 2


def _sample_reference(legs, guard, tick):
    d = legs.sim.wp_data
    if (Path(__file__).parents[1] / "assets/t1.xml").is_file():
        # Exercise the unchanged adapter when its XML-dependent imports exist.
        from qyro_t1.leg_control import LegControl
        control = LegControl()
        control.__dict__.update(vars(legs))
        control.geom = wp.to_torch(d.contact.geom)
        control.world = wp.to_torch(d.contact.worldid)
        control.count = wp.to_torch(d.nacon)
        control.ids = wp.to_torch(legs.wp_ids)
        control.wrench = wp.to_torch(legs.raw)
        control.toy_contacts, control.substep = guard, tick
        return control.sample_forces()
    mjw.contact_force(legs.sim.wp_model, d, legs.wp_ids, True, legs.raw)
    legs.wheel_labels.sample(d, legs.raw, guard.limit_n)
    return _reference(legs, guard, tick)


def _compare_two_risers(device, cone):
    hinges = "".join(
        f'<body pos="{i} 0 1"><joint/><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/></body>'
        for i in range(14)
    )
    xml = f"""<mujoco><worldbody><geom type="plane" size="2 2 .1"/>
      <geom type="box" pos=".116 0 .09" size=".05 .1 .09"/>
      <geom type="box" pos="-.116 0 .09" size=".05 .1 .09"/>
      <body pos="0 0 .066"><freejoint/><geom type="cylinder" size=".07 .015" quat="1 1 0 0"/></body>
      {hinges}</worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.timestep = .004
    m.opt.cone = cone
    with wp.ScopedDevice(device):
        model = mjw.put_model(m)
        data = mjw.make_data(m, nworld=2, nconmax=64, njmax=256)
        sim = SimpleNamespace(wp_model=model, wp_data=data)
        groups = torch.tensor([-1, -2, -2, 2], device=device)
        toys = torch.tensor([-1, 0, 1, -1], device=device)
        a, b = (_collector(sim, groups, toys, 2, .5) for _ in range(2))
        fast = FastContacts(a)
        guard, ref_guard = (ToyContacts(2, device, .5) for _ in range(2))
        wp.to_torch(data.qpos)[1, 0] = -.5
        total = 0.
        graph = None
        for tick in range(1, 6):
            if device == "cpu" or tick == 1:
                mjw.step(model, data)
                fast.sample()
            else:
                if graph is None:
                    with wp.ScopedCapture(stream=wp.get_stream(), capture_mode=wp.CaptureMode.THREAD_LOCAL) as cap:
                        mjw.step(model, data)
                        fast.sample()
                    graph = cap.graph
                wp.capture_launch(graph)
            value = fast.consume(tick, guard, a.episodes)
            torch.testing.assert_close(value, _sample_reference(b, ref_guard, tick), atol=1e-5, rtol=1e-5)
            total = total + value
        actual, expected = [leg.wheel_labels.finish_step(total[..., :3] / 5, 5) for leg in (a, b)]
        torch.testing.assert_close(actual, expected)
        assert actual[1]["wheel_toy_hit"][0, 0, 2:].all()
        assert not actual[1]["wheel_toy_hit"][1].any()
        for name in ("peak", "body", "first", "first_force", "foot_hits"):
            torch.testing.assert_close(getattr(guard, name), getattr(ref_guard, name))
        dx = torch.zeros(2, device=device)
        outputs = a.episodes.finish_step(dx)
        torch.testing.assert_close(outputs, b.episodes.finish_step(dx))
        assert outputs["episode_unique_toys"].tolist() == [2, 0]


@pytest.mark.parametrize("cone", [mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC])
def test_solver_wheel_ground_and_two_risers(cone):
    wp.init()
    _compare_two_risers("cpu", cone)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an NVIDIA GPU")
@pytest.mark.parametrize("cone", [mujoco.mjtCone.mjCONE_PYRAMIDAL, mujoco.mjtCone.mjCONE_ELLIPTIC])
def test_cuda_graph_contact_parity(cone):
    wp.init()
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.device(0), torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        _compare_two_risers("cuda:0", cone)
        stream.synchronize()
