"""Measured rear assembly impacts in native Lab first-episode teacher evaluation."""

import sys
from types import SimpleNamespace

import mujoco_warp as mjw
import pytest
import torch
import warp as wp

from qyro_t1.lab_contacts import FastContacts
from tools.eval_teacher import summarize
from tools.teacher_rollout import _collect


def test_rear_assembly_uses_exact_geoms_and_captures_five_solver_ticks(monkeypatch):
    wp.init()
    # Ground, toy, tyres, housings, rear shanks. A shank has the same
    # body group as its own housing but must not count as a wheel impact.
    groups = torch.tensor([-1, -2, 2, 3, 6, 7, 6, 7])
    pairs = torch.tensor([[1, 4], [5, 1], [1, 2], [3, 1], [6, 1], [1, 7], [4, 0],
                          [5, 2], [1, 3]], dtype=torch.int32)
    worlds = torch.tensor([0, 1, 2, 3, 4, 4, 4, 4, 4], dtype=torch.int32)
    count = torch.tensor([len(pairs) - 1], dtype=torch.int32)
    contact = SimpleNamespace(geom=wp.from_torch(pairs, dtype=wp.vec2i), worldid=wp.from_torch(worlds))
    data = SimpleNamespace(nacon=wp.from_torch(count), contact=contact)
    legs = SimpleNamespace(n=5, cfg=SimpleNamespace(limit_n=.5), groups=groups,
                           toy_indices=torch.tensor([-1, 0, -1, -1, -1, -1, -1, -1]),
                           sim=SimpleNamespace(wp_model=None, wp_data=data), episodes=SimpleNamespace(num_toys=1),
                           wheel_labels=SimpleNamespace(sample=lambda *_: None),
                           wp_ids=wp.from_torch(torch.arange(len(pairs), dtype=torch.int32)),
                           raw=wp.zeros(len(pairs), dtype=wp.spatial_vector, device="cpu"))
    monkeypatch.setattr(mjw, "contact_force", lambda *_: None)
    fast = FastContacts(legs)
    ids = {"foot_RL": 2, "foot_RR": 3}
    model = SimpleNamespace(geom=lambda name: SimpleNamespace(id=ids[name]))
    assert fast.begin_assembly_eval(model) is None
    ids.update(RL_knee_1=4, RR_knee_1=5)
    peak = fast.begin_assembly_eval(model)
    raw = wp.to_torch(legs.raw)
    for tick in range(5):
        raw.zero_()
        raw[:, 3:] = 999.  # Torques do not affect the threshold.
        raw[4:, 1] = 900.  # Shanks, floor, self, padding.
        if tick == 0:
            raw[0, :2] = torch.tensor([60., 80.])
        if tick == 2:
            raw[2:4, 2] = torch.tensor([60., 61.])
        if tick == 4:
            raw[1, 0] = 77.
        fast.sample()
    assert peak.tolist() == [100., 77., 60., 61., 0.]
    assert not fast.begin_assembly_eval(model).any()


def test_only_first_episode_and_no_false_zero_for_unsupported_sources(monkeypatch):
    monkeypatch.setitem(sys.modules, "t1.sim", SimpleNamespace(DT=.02, SUBSTEPS=5))
    monkeypatch.setitem(sys.modules, "t1.course", SimpleNamespace(FINISH=2.90))
    from test_teacher_rollout import _Scene

    class Scene(_Scene):
        def step(self, action):
            super().step(action)
            measurement.copy_(torch.tensor([0. if self.tick == 1 else 180., 60., 61.]))

    args = SimpleNamespace(backend="isaaclab", continue_on_contact=True)
    env = Scene(True)
    measurement = torch.zeros(3)
    env.fast_contacts = SimpleNamespace(begin_assembly_eval=lambda _: measurement)
    env.model = None
    rows = _collect(env, lambda: None, args, 3)
    assert [r["wheel_assembly_peak_n"] for r in rows] == [0., 60., 61.]
    summary = summarize(rows)
    assert summary["wheel_assembly_hard_episodes"] == 1
    assert summary["wheel_assembly_hard_rate"] == pytest.approx(1/3)
    assert summary["mean_wheel_assembly_peak_n"] == pytest.approx(121/3)
    rows[0]["reason"] = "truncated"
    assert summarize(rows)["wheel_assembly_hard_rate"] is None
    rows[0].pop("wheel_assembly_peak_n")
    assert "wheel_assembly_hard_rate" not in summarize(rows)
