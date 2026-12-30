"""Synthetic same-state trials with explicit frame, lane, arm, and leg indices."""

import math

import pytest
import torch

from . import fork_supervision as fs
from .risk_field import grid_centres


def _case():
    # Four sources from seven live lanes, out of order, one per monitored leg.
    start, lanes = 12, 7
    lane, leg = torch.tensor([5, 2, 1, 4]), torch.tensor([3, 0, 2, 1])
    live, sim = (start + fs.TICKS, lanes), (fs.TICKS, 4, len(fs.ARMS))
    b = {k: torch.zeros(live, dtype=torch.bool) for k in ("fresh", "done", "takeover", "ppo_lane")}
    b["valid"] = torch.ones_like(b["fresh"])
    pose = torch.full((*live, 4), torch.nan)
    b["fresh"][start+1:] = True  # A later ToF frame must never be used.
    for g, frame_tick in enumerate((5, 7, 9, start)):
        # 0..3 preceding fresh frames. Use a 90 degree yaw and translation.
        b["fresh"][:g, lane[g]] = True
        b["fresh"][frame_tick, lane[g]] = True
        pose[frame_tick, lane[g]] = torch.tensor([3., -2., 0., 1.])

    # Each landing is one row forward of its intended target. Two control
    # arms are duplicates, the remaining four select distinct cells.
    local = grid_centres("cpu")[10, [9, 9, 10, 11, 12, 13]]
    intended = torch.stack((3. - local[:, 1], -2. + local[:, 0]), -1).repeat(4, 1, 1)
    achieved = intended + torch.tensor([0., .04])
    trial = dict(fault=torch.zeros(sim, dtype=torch.bool), sole_xy=torch.zeros(*sim, 4, 2))
    b["sole_xy"] = torch.zeros(*live, 4, 2)
    keys = ("sole_surface_peak_n", "sole_toy_peak_n", "leg_toy_peak_n")
    for key in keys:
        trial[key] = torch.zeros(*sim, 4)
        b[key] = torch.zeros(*live, 4)
    for g, foot in enumerate(leg):
        trial["sole_xy"][:, g, :, foot] = achieved[g]
        trial["sole_surface_peak_n"][5:, g, :, foot] = 2000.  # Large ground force alone is safe.
        trial["sole_toy_peak_n"][5, g, 2, foot] = .501
        trial["leg_toy_peak_n"][2, g, 3, foot] = 83.  # Shank before a safe sole landing.
        trial["leg_toy_peak_n"][6, g, 4, foot] = 90.  # Outside this swing.
        trial["sole_toy_peak_n"][5, g, 5, foot] = .5
        trial["leg_toy_peak_n"][:, g, :, (foot+1) % 4] = 400.  # A different leg.
        for key in (*keys, "sole_xy"):
            b[key][start:, lane[g], foot] = trial[key][:, g, 0, foot]
    return dict(batch=b, pose=pose, start=start, lane=lane, leg=leg, active=torch.ones(4, dtype=torch.bool),
                feasible=torch.ones(4, len(fs.ARMS), dtype=torch.bool), intended=intended, trial=trial,
                stop=torch.zeros_like(trial["fault"]))


def test_measured_sole_cell_and_intended_leg_cell_at_source_frame():
    data = _case()
    labels, stats = fs.pack(**data)
    assert all(x.shape == (6, 7) for x in labels.values())
    for g, (lane, leg) in enumerate(zip(data["lane"], data["leg"])):
        assert labels["fork_sole_target"][:, lane].nonzero().flatten().tolist() == [2]
        assert labels["fork_leg_target"][:, lane].nonzero().flatten().tolist() == [2, 3]
        assert labels["fork_sole_weight"][:, lane].nonzero().flatten().tolist() == [2, 3, 4, 5]
        assert labels["fork_leg_weight"][:, lane].nonzero().flatten().tolist() == [0, 2, 3, 4, 5]
        for arm, col in enumerate([9, 9, 10, 11, 12, 13]):
            sole = g*fs.PIXELS + 11*fs.W + col
            limb = g*fs.PIXELS + (1+leg)*fs.CELLS + 10*fs.W + col
            assert labels["fork_sole_index"][arm, lane] == (sole if arm >= 2 else 0)
            assert labels["fork_leg_index"][arm, lane] == (limb if arm != 1 else 0)
    assert all(not v[:, [0, 3, 6]].any() for v in labels.values())
    assert stats["fork_unique_landings"] == 20 and stats["fork_multi_cell_groups"] == 4
    assert stats["fork_mixed_sole_groups"] == stats["fork_mixed_leg_groups"] == 4
    assert stats["fork_leg_only"] == 4
    assert stats["fork_tracking_sum_m"] == pytest.approx(20 * .04, abs=1e-5)


def test_censoring_preserves_inclusive_contacts_but_never_calls_a_miss_safe():
    data = _case()
    # 2: abort just before impact, 3: abort on a shank hit, 4: abort on a
    # landing, 5: stay airborne. Never count simulator continuation past stop.
    stop = data["stop"]
    stop[4, 0, 2] = stop[2, 0, 3] = stop[5, 0, 4] = True
    data["trial"]["sole_surface_peak_n"][:, 0, 5, 3] = 0.
    labels, stats = fs.pack(**data)
    assert stats["fork_no_landing"] == 3
    assert labels["fork_leg_target"][:, 5].nonzero().flatten().tolist() == [3]
    assert labels["fork_leg_weight"][:, 5].nonzero().flatten().tolist() == [0, 3, 4]
    assert labels["fork_sole_weight"][:, 5].nonzero().flatten().tolist() == [4]


def test_faults_ik_and_out_of_map_masks_are_local_to_arm_and_outcome():
    data = _case()
    data["trial"]["fault"][1, 0, 2] = True
    data["trial"]["sole_toy_peak_n"][2, 0, 3, 3] = torch.nan
    data["trial"]["sole_xy"][:, 0, 4, 3] = 100.
    data["intended"][0, 5] = 100.
    data["feasible"][1, 2:] = False  # No alternate command for this source.
    data["active"][2] = False
    labels, stats = fs.pack(**data)
    assert stats["fork_groups"] == 2 and stats["fork_ik_reject"] == 4
    assert stats["fork_fault_arms"] == 2
    assert labels["fork_leg_weight"][:, 5].nonzero().flatten().tolist() == [0, 4]
    assert labels["fork_sole_weight"][:, 5].nonzero().flatten().tolist() == [5]
    assert all(not v[:, [1, 2]].any() for v in labels.values())


def test_aa_and_live_parity_reject_whole_groups_independently():
    data = _case()
    data["trial"]["sole_xy"][3, 0, 1, 3, 0] += .001
    data["trial"]["leg_toy_peak_n"][0, 1, 1, 0] = .51
    data["batch"]["sole_xy"][15, 1, 2, 0] += .003
    data["batch"]["sole_toy_peak_n"][17, 4, 1] = 1.
    labels, stats = fs.pack(**data)
    assert stats["fork_aa_mismatch"] == 2
    assert stats["fork_live_mismatch"] == 2
    assert stats["fork_groups"] == 0 and all(not x.any() for x in labels.values())
    logits = torch.full((4, 7, fs.CHANNELS, fs.H, fs.W), torch.nan, requires_grad=True)
    loss, scores = fs.fork_sums(logits, labels)
    assert loss == 0. and all(x == 0. for x in scores.values())
    loss.backward()
    assert not logits.grad.any()


@pytest.mark.parametrize("key,tick,value", [
    ("done", 6, True), ("takeover", 8, True), ("ppo_lane", 10, True),
    ("done", 11, True), ("valid", 11, False), ("done", 12, True),
    ("valid", 17, False), ("takeover", 16, True), ("ppo_lane", 21, True),
])
def test_no_teacher_exploration_reset_or_invalid_transition_across_anchor(key, tick, value):
    data = _case()
    data["batch"][key][tick, 5] = value
    labels, stats = fs.pack(**data)
    assert stats["fork_eligible"] == 3 and stats["fork_groups"] == 3
    assert all(not v[:, 5].any() for v in labels.values())


def test_no_fresh_frame_and_expired_source_fail_closed_but_a_new_episode_can_contribute():
    data = _case()
    b = data["batch"]
    b["fresh"][:13, 5] = False
    b["fresh"][:13, 2] = False
    b["fresh"][2, 2] = True  # Exactly ten ticks old.
    b["done"][7, 1] = True  # Before the last pre-fork depth sample.
    labels, stats = fs.pack(**data)
    assert stats["fork_groups"] == 2
    assert all(not v[:, [2, 5]].any() for v in labels.values())
    assert labels["fork_sole_weight"][2, 1] > 0.


def test_sparse_likelihood_gradients_and_global_normalization_survive_minibatching():
    data = _case()
    for value in (data["pose"], data["intended"], data["trial"]["sole_xy"], data["trial"]["leg_toy_peak_n"]):
        value.requires_grad_()
    labels, stats = fs.pack(**data)
    assert not any(x.requires_grad for x in (*labels.values(), *stats.values()))
    labels["fork_sole_weight"].requires_grad_()
    total = data["batch"]["valid"].sum()
    logits = torch.zeros(4, 7, fs.CHANNELS, fs.H, fs.W, requires_grad=True)
    loss, scores = fs.fork_sums(logits, labels)
    assert loss.item() == pytest.approx(fs.FORK_WEIGHT * 2 * math.log(2) * total.item())
    assert scores["fork_sole_count"] == 16 and scores["fork_leg_count"] == 20
    assert not any(v.requires_grad for v in scores.values())
    loss.backward()
    assert labels["fork_sole_weight"].grad is None
    grad = logits.grad
    assert grad.count_nonzero() == 36
    for g, (lane, leg) in enumerate(zip(data["lane"], data["leg"])):
        assert grad[g, lane, 0, 11, 10] < 0 and grad[g, lane, 0, 11, 11] > 0
        assert grad[g, lane, leg+1, 10, 11] < 0 and grad[g, lane, leg+1, 10, 12] > 0
    slices = (slice(0, 2), slice(2, 7))
    split = sum(fs.fork_sums(logits[:, s], {k: v[:, s] for k, v in labels.items()})[0] for s in slices)
    torch.testing.assert_close(split, loss)
    with pytest.raises(ValueError):
        fs.fork_sums(logits[:, :, 0], labels)


def test_invalid_live_force_or_early_abort_fails_even_when_duplicate_agrees():
    data = _case()
    data["stop"][1, 0, :2] = True
    data["batch"]["sole_toy_peak_n"][13, 2, 0] = torch.nan
    data["batch"]["leg_toy_peak_n"][13, 1, 2] = -1.
    data["batch"]["done"][-1, 4] = True
    data["stop"][-1, 3, :2] = True  # A matching last-tick terminal is legal.
    labels, stats = fs.pack(**data)
    assert stats["fork_live_mismatch"] == 3 and stats["fork_aa_mismatch"] == 0
    assert stats["fork_groups"] == 1
    assert labels["fork_sole_weight"][2, 4] > 0.


def test_multiple_interventions_reaching_same_cell_keep_distinct_bernoulli_trials():
    data = _case()
    xy = data["trial"]["sole_xy"]
    xy[:, 0, 3:, 3] = xy[:, 0, 2:3, 3].clone()
    labels, stats = fs.pack(**data)
    assert stats["fork_unique_landings"] == 17
    idx = labels["fork_sole_index"][2:, 5]
    assert idx.unique().numel() == 1
    assert labels["fork_sole_target"][2:, 5].sum() == 1
    logits = torch.zeros(4, 7, fs.CHANNELS, fs.H, fs.W, requires_grad=True)
    fs.fork_sums(logits, labels)[0].backward()
    # Three ground-only landings and one toy landing produce a net downward
    # pressure on risk from logit 0. The achieved and intended maps differ.
    assert logits.grad[0, 5, 0, 11, 10] > 0
    assert logits.grad[0, 5, 4, 10, 10] < 0


def test_ordering_within_same_leg_ignores_unknown_and_identical_cells():
    labels, _ = fs.pack(**_case())
    z = torch.zeros(4, 7, 5, fs.H, fs.W)
    _, scores = fs.fork_sums(z, labels)
    for prefix in ("fork_sole_", "fork_leg_"):
        assert scores[prefix+"pairs"] > 0
        assert scores[prefix+"correct"] == .5 * scores[prefix+"pairs"]
        # All negative labels collapsed into the positive address. These
        # repeated realizations still affect BCE, but cannot be ranked.
        labels[prefix+"index"].zero_()
        _, after = fs.fork_sums(z, labels)
        assert after[prefix+"pairs"] == 0 and after[prefix+"count"] > 0


def test_direct_reference_parity_checks_unperturbed_feet():
    from .test_foot_rank import _case as four_feet

    data = four_feet()
    lane0, lane1 = data["lane"][:2]
    other0, other1 = (data["leg"][:2] + 1) % 4
    data["batch"]["sole_xy"][data["start"], lane0, other0, 0] += .003
    data["trial"]["sole_xy"][0, 1, 1, other1, 0] += .0005
    labels, stats = fs.pack(**data, direct=True)
    assert stats["fork_aa_mismatch"] == 1
    assert stats["fork_live_mismatch"] == 1
    assert stats["fork_valid_sources"] == 2
    assert not labels["traj_weight"][:, [lane0, lane1]].any()
