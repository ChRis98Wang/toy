"""Matched trial, truncation and sparse-gradient checks for the path-aware reader."""
import math

import pytest
import torch

from . import fork_supervision as fs
from .landing_bank import FINE_H, FINE_W
from .test_fork_supervision import _case


def _trials():
    d = _case()
    # The four groups have different active leg, frame, and lane indices. In
    # their 90-degree source frames, world Y points forward, -X points left.
    pair = torch.arange(6).repeat_interleave(2)
    d["intended"] = d["intended"][:, pair] + torch.tensor([-.007, .007])
    d["intended"][:, 2:4, 0] += .02
    d["feasible"] = d["feasible"][:, pair]
    for key, x in d["trial"].items():
        d["trial"][key] = x[:, :, pair]
    t = d["trial"]
    t["sole_toy_peak_n"].zero_()
    t["leg_toy_peak_n"].zero_()
    for g, leg in enumerate(d["leg"]):
        xy = d["intended"][g].clone()
        xy[3, 1] += .02  # The taller arc lands one fine cell further than requested.
        t["sole_xy"][:, g, :, leg] = xy
        t["sole_toy_peak_n"][5, g, 2, leg] = 2.
        t["leg_toy_peak_n"][7, g, 5, leg] = 100.  # Support, after contact.
        t["leg_toy_peak_n"][:, g, :, (leg+1)%4] = 400.
        d["batch"]["sole_xy"][d["start"]:, d["lane"][g], leg] = xy[0]
    d["stop"] = torch.zeros_like(t["fault"])
    d["read_address"] = torch.tensor([21 * FINE_W + c for c in (18, 21, 23, 25, 27)]).repeat(4, 1)
    return d


def test_pre_action_addresses_exact_joint_query_and_post_load_impact():
    d = _trials()
    d["read_address"][0, -1] = -1
    d["patch_address"] = torch.full((4, 5, 25), -1)
    d["patch_address"][:, :, 12] = d["read_address"]
    d["patch_address"][:, 0, 17] = d["read_address"][:, 0] + FINE_W
    labels, stats = fs.pack(**d)
    for frame, (lane, leg) in enumerate(zip(d["lane"], d["leg"])):
        assert labels["fork_sole_target"][:, lane].nonzero().flatten().tolist() == [2]
        assert labels["fork_leg_target"][:, lane].nonzero().flatten().tolist() == [2, 5]
        for task in ("sole", "leg"):
            assert labels[f"fork_{task}_weight"][:, lane].nonzero().flatten().tolist() == list(range(2, 12))
        base = frame * FINE_H * FINE_W + 21 * FINE_W + 18
        assert labels["fork_sole_index"][2, lane] == base
        assert labels["fork_sole_index"][3, lane] == base + FINE_W
        assert torch.equal(labels["fork_leg_index"][2:, lane], (d["start"]*4+leg)*5 + torch.arange(10) // 2)
    assert stats["fork_late_only"] == 4 and stats["fork_path_pairs"] == 20
    assert stats["fork_path_changed"] == 8
    assert stats["fork_path_better"] == stats["fork_path_worse"] == 4
    assert stats["fork_nominal_pairs"] == 40 and stats["fork_nominal_worse"] == 8
    assert stats["fork_nominal_better"] == 0
    for leg in ("fl", "fr", "rl", "rr"):
        expected = 8 if leg == "rr" else 10
        assert stats[f"fork_read_{leg}_intent_hits"] == expected
        assert stats[f"fork_read_{leg}_actual_hits"] == expected-1
        assert stats[f"fork_read_{leg}_patch_hits"] == expected
        assert stats[f"fork_read_{leg}_actual_count"] == stats[f"fork_read_{leg}_intent_count"] == 10


@pytest.mark.parametrize("cut", ["done", "takeover", "ppo_lane", "valid"])
def test_accept_trustworthy_prefix_and_do_not_learn_false_safe_on_censoring(cut):
    d = _trials()
    lane, leg = d["lane"][0], d["leg"][0]
    first_excluded = d["start"] + 6
    d["batch"][cut][first_excluded-int(cut == "done"), lane] = cut != "valid"
    # A reset/teacher suffix may be arbitrarily bad. Ignore both the suffix
    # parity and all outcomes there, even a plausible supported toy contact.
    d["batch"]["sole_xy"][first_excluded:, lane] = torch.nan
    d["trial"]["fault"][6:, 0, 1] = True
    d["trial"]["leg_toy_peak_n"][6:, 0, 4, leg] = 90.
    labels, stats = fs.pack(**d)
    assert stats["fork_aa_mismatch"] == stats["fork_live_mismatch"] == stats["fork_fault_arms"] == 0
    assert stats["fork_censored_groups"] == 1
    assert labels["fork_leg_weight"][:, lane].nonzero().flatten().tolist() == [2]
    assert labels["fork_leg_target"][2, lane]
    assert labels["fork_sole_weight"][:, lane].count_nonzero() == 10
    d["trial"]["fault"][5, 0, 1] = True
    labels, stats = fs.pack(**d)
    assert stats["fork_aa_mismatch"] == 1 and not labels["fork_sole_weight"][:, lane].any()


def test_arm_termination_faults_and_unlanded_are_not_negative_labels():
    d = _trials()
    lane, foot = d["lane"][0], d["leg"][0]
    d["stop"][5, 0, 2:5] = True  # Landing itself is still meaningful.
    d["trial"]["fault"][7, 0, 5] = True  # A contact on a fault is not evidence.
    d["trial"]["leg_toy_peak_n"][6, 0, 6, foot] = 100.
    d["trial"]["fault"][7, 0, 6] = True  # An earlier positive is retained.
    d["trial"]["sole_surface_peak_n"][:, 0, 7:9, foot] = 0.
    d["trial"]["leg_toy_peak_n"][1, 0, 8, foot] = 8.
    d["stop"][-1, 0, 9] = True  # Full 200 ms observed.
    labels, _ = fs.pack(**d)
    assert labels["fork_leg_weight"][:, lane].nonzero().flatten().tolist() == [2, 6, 8, 9, 10, 11]
    assert labels["fork_leg_target"][:, lane].nonzero().flatten().tolist() == [2, 6, 8]
    assert labels["fork_sole_weight"][:, lane].count_nonzero() == 8


def test_nominal_rank_only_and_trainable_scores_are_separate():
    d = _trials()
    d["pose"].requires_grad_()
    d["trial"]["leg_toy_peak_n"].requires_grad_()
    labels, stats = fs.pack(**d)
    assert not any(v.requires_grad for v in (*labels.values(), *stats.values()))
    sole = torch.zeros(4, 7, FINE_H, FINE_W, requires_grad=True)
    path = torch.zeros(22, 7, 4, 5, requires_grad=True)
    loss, scores = fs.fork_sums(sole, labels, path)
    assert loss.item() == pytest.approx(fs.FORK_WEIGHT * 2 * math.log(2) * d["batch"]["valid"].sum().item())
    assert scores["fork_sole_count"] == scores["fork_leg_count"] == 40
    assert scores["fork_sole_pairs"] == 40  # A's 4 additional pairs, never A/A.
    assert scores["fork_leg_pairs"] == 56  # Exclude two same-XY pairs per group.
    assert stats["fork_path_changed"] == 8
    assert not any(v.requires_grad for v in scores.values())
    loss.backward()
    assert path.grad.count_nonzero() == 12
    for g, (lane, leg) in enumerate(zip(d["lane"], d["leg"])):
        assert sole.grad[g, lane, 21, 19] == 0  # Nominal.
        assert sole.grad[g, lane, 21, 18] < 0 and sole.grad[g, lane, 22, 18] > 0
        # One hit and one miss at each of the first two XYs. The optimum
        # shared logit is zero. Only the other three XYs see a gradient.
        grad = path.grad[d["start"], lane, leg]
        assert grad[:2].eq(0.).all() and (grad[2:] > 0.).all()
    split = sum(fs.fork_sums(sole[:, s], {k: v[:, s] for k, v in labels.items()}, path[:, s])[0]
                for s in (slice(0, 3), slice(3, None)))
    torch.testing.assert_close(loss, split)
    with pytest.raises(ValueError):
        fs.fork_sums(sole, labels, path[..., 0])


def test_aliased_landings_have_no_sole_ordering_and_empty_masks_are_finite():
    d = _trials()
    xy = d["trial"]["sole_xy"]
    xy[:, :, 2:] = xy[:, :, :1].clone()
    labels, stats = fs.pack(**d)
    assert stats["fork_mixed_sole_groups"] == 0 and stats["fork_mixed_leg_groups"] == 4
    d["active"].zero_()
    labels, _ = fs.pack(**d)
    loss, scores = fs.fork_sums(torch.full((4, 7, FINE_H, FINE_W), torch.nan), labels,
                               torch.full((22, 7, 4, 5), torch.nan))
    assert loss == 0 and all(v == 0. for v in scores.values())


def test_any_slot_counts_only_the_requested_leg_of_active_groups(monkeypatch):
    from types import SimpleNamespace
    from . import fork_physics

    monkeypatch.setattr(fork_physics, "ParallelPhysics", lambda env, groups, arms: (groups, arms))
    collector = fs.Collector(SimpleNamespace(num_envs=2048), path=True)
    assert collector.physics == (64, 12)
    d = _trials()
    collector.lane, collector.leg, collector.active = d["lane"], d["leg"], d["active"]
    collector.active[-1] = False
    tokens = torch.full((7, 4, 5, 8), -1.)
    tokens[5, 3, :3, 0] = 0.
    tokens[5, 3, 2:4, 0] = 1.
    tokens[2, 0, 2, 0] = .5
    tokens[2, 1] = tokens[4, 1] = 1.  # Wrong leg or inactive.
    field = SimpleNamespace(_last_centres=torch.ones(7, 4, 2, requires_grad=True),
                            _last_addresses=torch.full((7, 4, 5), -1), _last_map_read=tokens.flatten(1),
                            _last_patch_addresses=torch.full((7, 4, 5, 25), -1))
    collector._capture_queries(field)
    assert collector.query_known == 5 and collector.query_total == 15
    with torch.no_grad():
        field._last_centres.zero_()
        field._last_addresses.zero_()
        field._last_patch_addresses.zero_()
    assert collector.centres.eq(1.).all() and not collector.centres.requires_grad
    assert collector.read_address.eq(-1).all() and collector.patch_address.eq(-1).all()
