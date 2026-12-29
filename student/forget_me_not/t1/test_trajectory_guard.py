"""Use only previous complete layouts and forecasts made before the trial."""
from types import SimpleNamespace

import pytest
import torch

from .trajectory_guard import Guard, WINDOW, scores


def trial(n=6):
    p = torch.zeros(10, n, 4, requires_grad=True)
    with torch.no_grad():
        p[:, :, 3] = 1
        p[0, :, 2] = .5
    y = torch.zeros(10, n, 3, dtype=torch.bool)
    y[0, :, 2] = True
    return dict(traj_forecast=p, traj_target=y, traj_complete=torch.ones(10, n, dtype=torch.bool))


def test_no_censored_or_invisible_or_collapsed_votes():
    b = trial()
    assert scores(b).tolist() == [6., 6.]
    assert not scores(b).requires_grad
    b["traj_complete"][0, :2] = False
    with torch.no_grad():
        b["traj_forecast"][0, 2, 3] = 0
        b["traj_forecast"][0, 3, 2] = float('nan')
        b["traj_forecast"][0, 4, 2] = .039
        b["traj_forecast"][:, 5, 2] = .45
    assert scores(b).tolist() == [0., 0.]


@pytest.mark.parametrize("mode", ["normal", "off"])
def test_strength_uses_prior_layouts_and_warmup(mode):
    g = Guard(mode)
    r = SimpleNamespace(v4_beta=torch.tensor(0.))
    for _ in range(WINDOW):
        g.activate(r, False)
        assert r.v4_beta.item() == 0
        g.observe(trial(4), False)
        g.observe(trial(2), True)
    g.activate(r, True)
    assert not g.stats["v4_ready"] and r.v4_beta.item() == 0
    g.activate(r, False)
    assert g.stats["v4_ready"] and g.stats["v4_prior_groups"] == 72
    assert r.v4_beta.item() == pytest.approx(2/WINDOW if mode == "normal" else 0.)
    for _ in range(WINDOW):
        g.observe(trial(), True)
        g.activate(r, False)
    assert r.v4_beta.item() == (2 if mode == "normal" else 0)
    bad = trial()
    bad["traj_forecast"] = 1 - bad["traj_forecast"]
    bad["traj_forecast"][:, :, 3] = 1
    assert scores(bad).tolist() == [6., 0.]
    for _ in range(4):
        g.observe(bad, True)
        g.activate(r, False)
    assert not g.stats["v4_ready"] and r.v4_beta.item() == 0


def test_pooled_rank_totals_only_at_layout_end():
    calls = []
    def summed(t):
        calls.append(t.tolist())
        return t*2
    group = SimpleNamespace(summed=summed)
    g = Guard("normal")
    for _ in range(WINDOW):
        g.observe(trial(2), False, group)
        g.observe(trial(1), True, group)
    assert calls == [[3., 3.]]*WINDOW
    g.activate(SimpleNamespace(v4_beta=torch.tensor(0.)), False)
    assert g.stats["v4_ready"] and g.stats["v4_prior_groups"] == 72
    g.observe(trial(1), True)
    g.observe(trial(1), True)
    g.activate(SimpleNamespace(v4_beta=torch.tensor(0.)), False)
    assert not g.stats["v4_ready"] and g.stats["v4_prior_groups"] == 62
