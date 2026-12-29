"""V5 contact semantics, four-foot weighting, gating, and policy isolation."""
from types import SimpleNamespace

import pytest
import torch

from . import foot_rank as fr, fork_supervision as fs, trajectory_risk as tr
from .path_risk import mask_tokens
from .test_trajectory_risk import _data
from .trajectory_guard import Guard, WINDOW


def _case():
    d = _data()
    t, b = d["trial"], d["batch"]
    d["foot_rank"] = True
    t["foot_toy_peak_n"] = t["sole_toy_peak_n"].clone()
    b["foot_toy_peak_n"] = torch.zeros_like(b["leg_toy_peak_n"])
    for key in ("sole_toy_peak_n", "foot_toy_peak_n", "leg_toy_peak_n"):
        b[key][d["start"]:, d["lane"]] = t[key][:, :, 0]
    return d


def test_side_contact_after_touchdown_and_cross_foot_veto():
    d = _case()
    t = d["trial"]
    leg, lane = d["leg"][0], d["lane"][0]
    t["foot_toy_peak_n"][8, 0, 4, leg] = .51
    t["foot_toy_peak_n"][4, 0, 3, 1] = 2.  # Would move the hit to FR.
    t["foot_toy_peak_n"].requires_grad_()
    b, _ = fs.pack(**d)
    assert not any(x.requires_grad for x in b.values())
    assert b["traj_target"][:5, lane].int().tolist() == [
        [1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 1], [0, 0, 0]]
    assert not b["fork_sole_target"][4, lane]
    assert not b["v5_allowed"][0, lane, 1]  # new contact on another foot
    assert not b["v5_allowed"][0, lane, 3]  # new hard hit on this shank
    assert b["v5_allowed"][0, lane, 4]
    assert fr.pair_mask(b)[0, 4, lane, 0]
    assert not fr.pair_mask(b)[0, 1, lane, 0]


@pytest.mark.parametrize("reference", ["live", "duplicate"])
def test_bad_control_on_other_foot_rejects_group(reference):
    d = _case()
    lane = d["lane"][0]
    if reference == "live":
        d["batch"]["foot_toy_peak_n"][d["start"], lane, 1] = 1.
    else:
        d["trial"]["foot_toy_peak_n"][0, 0, 1, 1] = 1.
    b, _ = fs.pack(**d)
    assert not b["traj_weight"][:, lane].any()
    assert not b["v5_allowed"][:, lane].any()
    assert b["traj_weight"][:, d["lane"][1]].any()


def test_balancing_uses_unique_worlds_and_pads_without_false_trials():
    valid = torch.eye(4, dtype=torch.bool).repeat(40, 1)
    for sparse in (False, True):
        if sparse:
            valid[10:] = False
        idx, foot, active = fr.balanced_sources(valid, torch.Generator().manual_seed(8), 64)
        assert idx.unique().numel() == 64
        assert active.sum() == (10 if sparse else 64)
        assert valid[idx[active], foot[active]].all()
        if not sparse:
            assert foot.bincount().tolist() == [16] * 4


def _packed(legs):
    legs = torch.tensor(legs)
    n = len(legs)
    full = torch.ones(n, 12, dtype=torch.bool)
    events = torch.zeros(n, 12, 3, dtype=torch.bool)
    events[:, 2, :] = True
    forecast = torch.ones(n, 10, 4)
    forecast[:, :, :3] = .1
    forecast[:, 0, :3] = .9
    b = tr.pack_trials(torch.tensor(n), n, 0, torch.arange(n), legs, full, full,
                       events, forecast, torch.zeros(n, 12, 12))
    b["v5_allowed"] = torch.ones(10, n, 10, dtype=torch.bool)
    b["traj_rank_scale"] = fr.rank_scales(b, torch.tensor(float(n)))
    return b


def test_rank_gradient_is_balanced_across_legs_and_chunking(monkeypatch):
    b = _packed([0, 0, 1, 2, 3])
    z = torch.zeros(1, 5, 4, 10, 3, requires_grad=True)
    cost, report = tr.trajectory_sums(z, b)
    g = torch.autograd.grad(cost, z)[0]
    assert report["v5_fl_pairs"] == 18 and report["v5_rr_pairs"] == 9
    assert report["v5_fl_correct"] == 9
    split = sum(tr.trajectory_sums(z[:, s], {k: v[:, s] for k, v in b.items()})[0]
                for s in (slice(0, 1), slice(1, 5)))
    torch.testing.assert_close(cost, split)
    torch.testing.assert_close(g, torch.autograd.grad(split, z)[0])
    monkeypatch.setattr(tr, "RANK_WEIGHT", 0.)
    bce = tr.trajectory_sums(z, b)[0]
    rank = g - torch.autograd.grad(bce, z)[0]
    mass = rank.abs().sum((0, 1, 3))
    assert (mass > 0).all()
    torch.testing.assert_close(mass, mass[:1].expand_as(mass))
    torch.testing.assert_close(mass / mass[:, 1:2], torch.tensor(fr.RANK_COST).expand_as(mass))
    assert (rank[..., 0, :].sum((0, 1)) < 0).all()
    assert (rank[..., 1:, :].sum((0, 1)) > 0).all()


@pytest.mark.parametrize("scenario", ["all", "tied", "missing", "warmup"])
def test_attention_requires_each_foot_to_beat_chance(scenario):
    b = _packed(([0, 1, 2, 2] if scenario == "missing" else [0, 1, 2, 3]) * 2)
    if scenario == "tied":
        b["traj_forecast"][:, 3::4, 0] = .5
    guard = Guard("normal")
    reader = SimpleNamespace(v4_beta=torch.tensor(0.))
    for _ in range(WINDOW):
        guard.observe(b, True)
    guard.activate(reader, scenario == "warmup")
    assert guard.stats["v4_prior_order"] == 1.
    assert bool(reader.v4_beta > 0) == (scenario == "all")


def test_live_metrics_and_foot_only_ablation():
    b = _case()["batch"]
    force = b["foot_toy_peak_n"]
    force[0, :4, 2] = torch.tensor([.5, .51, 60., 60.01])
    b["takeover"][0, 3] = True
    b["ppo_lane"][0, 1] = True
    stats = fr.live_metrics(b)
    assert stats["v5_rl_hit_steps"] == 1 and not stats["v5_rl_hard_steps"]
    t = torch.rand(2, 4, 10, 16)
    t[..., 15] = 1.
    t[0, :, :, 15] = 0.
    expected = t.clone()
    expected[1, ..., 12] = .5
    torch.testing.assert_close(mask_tokens(t, "v5-foot"), expected)
    assert not torch.equal(t, expected)


def test_holdout_uses_directed_guard_and_reports_missed_foot():
    from .trajectory_guide import evidence, decide
    b = _packed([0, 1, 2, 3])
    b["v5_allowed"][0, 2, :] = False
    b["v5_allowed"][0, 1, 1] = False
    row = evidence(b)
    assert row["sole_n"] == 26 and row["combined_n"] == 26
    assert row["raised_safer_n"] == 2
    assert row["rl_groups"] == 0 and row["rr_groups"] == 1
    result = decide([dict(seed=i, **row) for i in range(8)])
    assert "foot_rl" in result["failed"] and "foot_rr" not in result["failed"]
    assert result["summary"]["rl"]["order"] is None
