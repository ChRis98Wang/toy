"""Regression checks for shared limb risk and deterministic onset ranking."""
import torch

from .future_risk import future_labels
from .k_motion_forecast import LegForecast, rank_sum, rank_weights
from .lead_warning import clean_weights
from .risk_windows import STEPS, RiskWindows


def test_per_leg_decoder_preserves_order_and_nested_probabilities():
    torch.manual_seed(9)
    net = LegForecast()
    sensors = torch.randn(2, 3, 49)
    x = torch.randn(2, 3, 96)
    field = torch.randn(2, 3, 12, requires_grad=True)
    slots = torch.randn(2, 3, 128, requires_grad=True)
    original = net(x, sensors, slots, field)
    assert all((p == 0.).all() for p in original)
    with torch.no_grad():
        net.out[-1].weight.normal_(0., .04)
    logits, split = net(x, sensors, slots, field)
    other = sensors.clone()
    other[..., 12:15] += 2.  # RL position changes, other legs held fixed
    second = net(x, other, slots, field)[0]
    assert not torch.equal(logits[..., 2, :], second[..., 2, :])
    torch.testing.assert_close(logits[..., [0, 1, 3], :], second[..., [0, 1, 3], :])
    from .future_risk import probabilities
    p, cmd = RiskWindows(96)(x, x, probabilities(logits), react=False, timing_delta=split)
    assert cmd is None and (p[..., 1] <= p[..., 0]).all()
    assert (p.diff(dim=2) >= 0).all() and p.min() >= 0 and p.max() <= 1
    p.sum().backward()
    assert net.local.weight.grad.abs().sum() > 0 and field.grad is None and slots.grad is None


def test_rank_shares_negative_gradient_without_supervising_other_legs():
    peaks = torch.zeros(18, 3, 4)
    peaks[7, :, 2] = 81.
    deterministic = torch.ones(18, 3, dtype=torch.bool)
    deterministic[:, 1] = False
    done = torch.zeros_like(deterministic)
    done[6, 2] = True
    y, _ = future_labels(peaks, deterministic, done, steps=STEPS)
    clean = clean_weights(peaks, deterministic, done, 54)
    weight = rank_weights(y, clean, 54, done)
    assert torch.nonzero(weight).tolist() == [[2, 0, 2], [3, 0, 2]]
    prob = torch.full(y.shape, .01)
    prob[:, :, 2] += .01
    prob[9, 0, 2, 2, 1] = .09
    prob[7, 0, 2, 2, 1] = .99  # already touching, excluded
    prob.requires_grad_()
    loss = rank_sum(prob, y, clean, weight, done)
    parts = sum(rank_sum(*(v[:, i:i+1] for v in (prob, y, clean, weight, done))) for i in range(3))
    torch.testing.assert_close(parts, loss)
    loss.backward()
    grad = prob.grad[:, :, 2, :, 1]
    assert grad[9, 0, 2] > 0 and grad[2, 0, 2] < 0 and grad[3, 0, 2] < 0
    assert (grad[clean == 0] == 0.).all()
    # Even weaker negatives participate. No cross-limb or cross-lane gradient.
    assert grad[0, 0, 2] > 0 and grad[9, 0, 2] > grad[0, 0, 2]
    assert not grad[:, 1:].any() and not grad[:, 0, [0, 1, 3]].any()


def test_ranking_with_missing_class_or_no_valid_windows():
    y = torch.zeros(3, 2, 4, 4, 2, dtype=torch.bool)
    y[:, 0, 2, :, 1] = True
    clean = torch.ones(3, 2, 4)
    clean[:, 1, 2] = 0
    done = torch.zeros(3, 2, dtype=torch.bool)
    w = rank_weights(y, clean, 6, done)
    assert not w.any()
    p = torch.zeros_like(y, dtype=torch.float32, requires_grad=True)
    loss = rank_sum(p, y, clean, w, done)
    loss.backward()
    assert loss.item() == 0. and not p.grad.any()


def test_ranking_cannot_borrow_a_negative_across_reset():
    peaks = torch.zeros(12, 1, 4)
    peaks[10, 0, 0] = 90.
    deterministic = torch.ones(12, 1, dtype=torch.bool)
    done = torch.zeros_like(deterministic)
    done[5] = done[11] = True
    y, _ = future_labels(peaks, deterministic, done, steps=STEPS)
    clean = clean_weights(peaks, deterministic, done, 12)
    # Both windows are valid. Before reset there are only negatives, after
    # reset there are only positives on the affected leg.
    assert clean[0, 0, 0] and clean[6, 0, 0] and y[6, 0, 2, 0, 1]
    w = rank_weights(y, clean, 12, done)
    assert not w.any()
    p = torch.zeros_like(y, dtype=torch.float32)
    p[:, :, 2:] = .03
    p[0, 0, 2:, 0] = .04
    p.requires_grad_()
    loss = rank_sum(p, y, clean, w, done)
    loss.backward()
    assert loss.item() == 0. and not p.grad.any()


def test_ranking_matches_independent_episodes_and_gradients_after_chunking():
    torch.manual_seed(432)
    steps, lanes = 47, 5
    done = torch.rand(steps, lanes) < .21
    done[:, 0] = True  # one tick per episode
    done[:, 1] = False  # open tail
    clean = (torch.rand(steps, lanes, 4) > .2).float()
    y = torch.zeros(steps, lanes, 4, 4, 2, dtype=torch.bool)
    positive = torch.rand(steps, lanes, 4) < .32
    y[:, :, 2:, :, 1] = positive.unsqueeze(2)
    p = torch.zeros_like(y, dtype=torch.float32)
    p[:, :, 2:, :, 1] = torch.rand(steps, lanes, 1, 4).clamp(.01, .99)
    p.requires_grad_()
    # Reference loop deliberately includes the terminal tick in each slice.
    expected = torch.zeros_like(clean)
    scores = torch.logit(p[:, :, 2, :, 1] - p[:, :, 1, :, 1], eps=1.e-7)
    terms = []
    for lane in range(lanes):
        start = 0
        for t in range(steps):
            if not done[t, lane] and t < steps - 1:
                continue
            for leg in range(4):
                idx = (slice(start, t + 1), lane, leg)
                pos = clean[idx].bool() & positive[idx]
                neg = clean[idx].bool() & ~positive[idx]
                if pos.any() and neg.any():
                    expected[idx] = pos.float()
                    reference = scores[idx][neg].exp().mean().log()
                    terms.append(torch.nn.functional.softplus(reference - scores[idx][pos]).sum())
            start = t + 1
    assert expected.sum() > 32
    scale = steps * lanes / expected.sum()
    weight = rank_weights(y, clean, steps * lanes, done)
    torch.testing.assert_close(weight, expected * scale)
    reference = torch.stack(terms).sum() * scale
    parts = sum(rank_sum(*(v[:, i:i+2] for v in (p, y, clean, weight, done))) for i in range(0, lanes, 2))
    torch.testing.assert_close(parts, reference)
    torch.testing.assert_close(torch.autograd.grad(parts, p)[0], torch.autograd.grad(reference, p)[0])


def test_informative_but_noisy_cue_is_not_suppressed_by_one_negative_per_episode():
    # On one leg a binary cue fires for 60% of positives and 5% of negatives.
    # Every episode has a false alarm, so max mining would suppress this cue.
    n, lanes = 101, 10
    done = torch.zeros(n, lanes, dtype=torch.bool)
    clean = torch.zeros(n, lanes, 4)
    clean[:, :, 2] = 1.
    y = torch.zeros(n, lanes, 4, 4, 2, dtype=torch.bool)
    y[0, :, 2:, 2, 1] = True
    cue = torch.zeros(n, lanes)
    cue[0, :6] = 1.
    cue[1:6] = 1.
    alpha = torch.tensor(.1, requires_grad=True)
    scores = -5. + alpha * cue
    old = torch.nn.functional.softplus(scores[1:].amax(0) - scores[0]).mean()
    prob = torch.zeros_like(y, dtype=torch.float)
    prob[:, :, 2:, 2, 1] = scores.sigmoid().unsqueeze(-1)
    w = rank_weights(y, clean, n * lanes, done)
    new = rank_sum(prob, y, clean, w, done) / w.sum()
    assert torch.autograd.grad(old, alpha, retain_graph=True)[0] > 0
    assert torch.autograd.grad(new, alpha)[0] < 0


def test_rank_extreme_odds_and_empty_episodes_are_finite():
    p = torch.zeros(12, 2, 4, 4, 2)
    p[1, :, 2:, :, 1] = 1.
    y = torch.zeros_like(p, dtype=torch.bool)
    y[0, :, 2:, :, 1] = True
    done = torch.zeros(12, 2, dtype=torch.bool)
    done[:, 1] = True
    clean = torch.ones(12, 2, 4)
    w = rank_weights(y, clean, 24, done)
    loss = rank_sum(p.requires_grad_(), y, clean, w, done)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(p.grad).all()
    assert not p.grad[:, 1].any()
