"""V2 direct PPO opts into an independent 96-toy resident solver topology."""

from types import SimpleNamespace

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import torch
import warp as wp

from qyro_t1.contacts import ToyEpisodes
from qyro_t1.lab_contacts import FastContacts
from qyro_t1.lab_layout import install_layout, pool_layout
from t1.course import FAN_HALF_WIDTH, Toy, layout, scene_xml


def _layout(seed, count):
    return layout(seed, count, "deploy", FAN_HALF_WIDTH, "rich")


def test_extended_pool_is_opt_in():
    empty = pool_layout([], "rich", capacity=96)
    assert len(empty) == 99
    for count in range(97):
        toys = _layout(31517 + count, count)
        slots = pool_layout(toys, "rich", capacity=96)
        assert [s.kind for s in slots] == [s.kind for s in empty]
        assert {s for s in slots if s.x >= 0} == set(toys)
    with pytest.raises(ValueError, match="80"):
        pool_layout(_layout(2, 96), "rich")
    with pytest.raises(ValueError, match="96"):
        pool_layout(_layout(2, 97), "rich", capacity=96)
    with pytest.raises(ValueError, match="rich"):
        pool_layout([], "classic", capacity=96)


def test_resident_96_switch_and_last_contact_id():
    # No asset or training weights needed. A probe touches only the last
    # logical toy. The other world must not inherit that lane's peak.
    xml = """<mujoco><worldbody><body pos="-1 0 .065"><freejoint/>
        <geom type="sphere" size=".03"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(scene_xml(xml, pool_layout([], "rich", capacity=96)))
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    with wp.ScopedDevice("cpu"):
        sim = SimpleNamespace(mj_model=m, wp_model=mjw.put_model(m),
                              wp_data=mjw.make_data(m, nworld=2, nconmax=32, njmax=128))
        ids = torch.full((m.ngeom,), -1, dtype=torch.int64)
        groups = torch.full_like(ids, -2)
        groups[0], groups[-1] = -1, 0
        indices = torch.arange(sim.wp_data.naconmax, dtype=torch.int32)
        legs = SimpleNamespace(n=2, sim=sim, cfg=SimpleNamespace(limit_n=.5),
                               wheel_labels=SimpleNamespace(sample=lambda *_: None),
                               groups=groups, toy_indices=ids, episodes=ToyEpisodes(2, "cpu", 96, .004),
                               wp_ids=wp.from_torch(indices),
                               raw=wp.zeros(indices.numel(), dtype=wp.spatial_vector))
        contacts = FastContacts(legs)
        soles = contacts.enable_sole_peaks()
        positions = sim.wp_model.geom_pos.ptr
        for seed, count in enumerate((4, 96, 4, 0)):
            toys = _layout(seed, count)
            if count:
                # Move a box to the final logical ID without changing deck counts.
                idx = next((i for i, t in enumerate(toys) if t.kind == "box"), -1)
                toys[idx] = toys[-1]
                toys[-1] = Toy("box", -1., 0., .04, .04, .04, "1 1 1 1")
            active = install_layout(sim, toys, "rich", capacity=96)
            assert len(set(active)) == count and sim.wp_model.geom_pos.ptr == positions
            ids.fill_(-1)
            ids[active] = torch.arange(count)
            fresh = mujoco.MjModel.from_xml_string(scene_xml(xml, toys))
            for name in ("geom_size", "geom_pos", "geom_quat", "geom_type"):
                np.testing.assert_allclose(getattr(m, name)[active], getattr(fresh, name)[1:-1])
            mjw.reset_data(sim.wp_model, sim.wp_data)
            wp.to_torch(sim.wp_data.qpos)[1, 0] = -2.
            soles.zero_()
            mjw.step(sim.wp_model, sim.wp_data)
            contacts.sample()
            expected = [[0, count - 1]] if count else []
            assert (contacts.toy_peaks > .5).nonzero().tolist() == expected
            assert (soles[:, 0] > .5).nonzero().tolist() == ([[0, 0]] if count else [])
