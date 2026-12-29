"""Drive the real Warp contact reduction and student step with synthetic solver records."""
import sys
from types import SimpleNamespace

import pytest
import torch

from qyro_t1.contacts import ToyEpisodes
from .test_distill_starts import reset_controller  # noqa: F401

wp = pytest.importorskip("warp")
mjw = pytest.importorskip("mujoco_warp")


@pytest.mark.parametrize("enabled", [False, True])
def test_rear_assembly_peaks(reset_controller, monkeypatch, enabled):
    # The CPU reset fixture stubs Warp during import of the Lab controller.
    monkeypatch.setitem(sys.modules, "warp", wp)
    from qyro_t1.lab_contacts import FastContacts

    wp.init()
    legs = reset_controller
    legs.collect_body_peaks = True
    legs.labels = legs.foothold_labels = legs.terrain_labels = legs.contact_labels = False
    legs.lo, legs.hi = -1., 1.
    legs.task.advance = lambda phase: phase
    legs.task.half_width, legs.task.finish_lead_m, legs.task.fan_fov_deg = 1., .15, 112
    legs._env = SimpleNamespace(episode_length_buf=torch.zeros(legs.n), max_episode_length=10)
    legs.dynamics.apply = lambda rotation: None
    legs.episodes = ToyEpisodes(legs.n, "cpu", 1, .004)
    legs.wheel_labels = SimpleNamespace(begin_step=lambda: None, sample=lambda *_: None)
    legs.cfg = SimpleNamespace(limit_n=.5)
    # Ground, toy, tires, RR housing, shins, RL housing, hip. A housing
    # shares a shank body group, so per-body peaks cannot distinguish them.
    legs.groups = torch.tensor([-1, -2, 2, 3, 7, 6, 7, 6, 11])
    legs.toy_indices = torch.tensor([-1, 0, -1, -1, -1, -1, -1, -1, -1])
    model = SimpleNamespace(geom=lambda name: SimpleNamespace(id={"RL_knee_1": 7, "RR_knee_1": 4}[name]))
    pairs = torch.tensor([[1, 7], [7, 1], [2, 1], [1, 3], [4, 1], [7, 1], [1, 2],
                          [1, 4], [5, 1], [1, 6], [1, 8], [7, 0], [4, 3], [1, 7]], dtype=torch.int32)
    worlds = torch.tensor([0] * 5 + [1] * 3 + [2] * 6, dtype=torch.int32)
    count = torch.tensor([len(pairs) - 1], dtype=torch.int32)  # Last record is padding.
    contact = SimpleNamespace(geom=wp.from_torch(pairs, dtype=wp.vec2i), worldid=wp.from_torch(worlds))
    legs.sim = SimpleNamespace(wp_model=None, wp_data=SimpleNamespace(nacon=wp.from_torch(count), contact=contact))
    legs.wp_ids = wp.from_torch(torch.arange(len(pairs), dtype=torch.int32))
    legs.raw = wp.zeros(len(pairs), dtype=wp.spatial_vector, device="cpu")
    monkeypatch.setattr(mjw, "contact_force", lambda *_: None)
    legs.fast_contacts = fast = FastContacts(legs)
    if enabled:
        legs._housing_peaks = fast.enable_wheel_assembly(model)

    ticks = torch.zeros(5, len(pairs), 6)
    ticks[..., 3:] = 999.  # Torques never count toward a force peak.
    ticks[0, 0, :2] = torch.tensor([60., 80.])
    ticks[0, 1:4, 2] = torch.tensor([80., 60., 30.])
    ticks[4, 4, 0] = 61.  # Last substep after several quieter ticks.
    ticks[1, 5:8, 0] = torch.tensor([70., 71., .5])
    ticks[2, 8:, 0] = torch.tensor([180., 170., 190., 900., 800., 999.])
    legs.reset()

    def step():
        legs.process_actions(torch.zeros(legs.n, 12))
        for wrench in ticks:
            legs.apply_actions()
            wp.to_torch(legs.raw).copy_(wrench)
            fast.sample()
        legs.finish_step()
        legs.reset(torch.tensor([0]))

    step()
    assert legs.wheel_peak_n[:3].tolist() == [[60., 30.], [71., 0.], [0., 0.]]
    assert legs.info["leg_toy_peak_n"][:3, 2:].tolist() == [[100., 61.], [71., .5], [180., 190.]]
    assert legs.info["foot_toy_peak_n"][:3].tolist() == [[0., 0., 60., 30.], [0., 0., 71., 0.], [0.]*4]
    assert legs.body_peak_n[:3].tolist() == [100., 71., 190.]
    if not enabled:
        assert fast.housing_peaks is None and not hasattr(legs, "wheel_assembly_peak_n")
        return
    first = legs.wheel_assembly_peak_n
    ticks.zero_()
    step()
    assert not legs.wheel_assembly_peak_n.any()
    assert first[:3].tolist() == [[100., 61.], [71., .5], [0., 0.]]
