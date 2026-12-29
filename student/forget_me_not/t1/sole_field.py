"""Offline-only touchdown targets for P(sole hits a toy | landing in this cell)."""

import torch
from torch.nn import functional as F

from .landing_bank import FINE_H, FINE_W, fine_cell, fine_seen
from .risk_field import CELLS, H, RES, W, X_MAX, X_MIN, Y_MAX, Y_MIN


CONTACT_N = .5
MAX_FRAME_TICKS = 10


def _landing_cell(xy, source, *, fine=False):
    """Apply the exact same world-to-crop transform in training and evaluation."""
    heading = source[..., 2:]
    usable = torch.isfinite(source).all(-1) & (heading.norm(dim=-1) > 1e-6)
    c, s = F.normalize(heading, dim=-1).unsqueeze(-2).unbind(-1)
    dx, dy = (xy.float() - source[..., None, :2]).unbind(-1)
    x, y = c * dx + s * dy, c * dy - s * dx
    if fine:
        index, inside, _, _ = fine_cell(x, y)
        return index, usable[..., None] & inside
    keep = usable[..., None] & (x >= X_MIN) & (x < X_MAX) & (y >= Y_MIN) & (y < Y_MAX)
    # Index the containing 4 cm cell, not a dilated or interpolated patch.
    row = ((x - X_MIN) / RES).floor().long().clamp(0, H - 1)
    col = ((y - Y_MIN) / RES).floor().long().clamp(0, W - 1)
    return row * W + col, keep


@torch.no_grad()
def _align(batch, pose, *, fine=False):
    """Align post-step first contacts to the latest *pre-action* map in each lane.

    The delivered map at t precedes action t, its force measurements and its
    terminal reset. Only allow timestamps t-9 ... t. The heading tag is the
    crop pose at delivery (the sensor projection already accounts for age).
    Keep four event slots per transition rather than marking unvisited cells.
    Pack once before minibatch splitting, as for the other replay labels.
    """
    valid, fresh, takeover, done = (batch[k] for k in ("valid", "fresh", "takeover", "done"))
    surface, toy, xy = (batch[k] for k in ("sole_surface_peak_n", "sole_toy_peak_n", "sole_xy"))
    shape = valid.shape
    if len(shape) != 2 or not shape[0] or any(
        x.shape != shape or x.dtype != torch.bool for x in (valid, fresh, takeover, done)
    ):
        raise ValueError("Expected boolean valid, fresh, takeover and done [T,B]")
    if pose.ndim != 3 or pose.shape[:2] != shape or pose.shape[-1] < 4:
        raise ValueError("Expected map pose [T,B,>=4] with world (x,y,hx,hy)")
    if surface.shape != (*shape, 4) or toy.shape != surface.shape or xy.shape != (*shape, 4, 2):
        raise ValueError("Expected sole peaks [T,B,4] and world XY [T,B,4,2]")

    # The first sample lacks evidence for a rising edge. done[t] closes
    # the episode AFTER this transition, so a terminal landing is retained.
    student = valid & ~takeover
    edge = torch.zeros_like(surface, dtype=torch.bool)
    linked = student[1:] & student[:-1] & ~done[:-1]
    edge[1:] = (linked[..., None] & (surface[:-1] >= 0.) & (surface[:-1] <= CONTACT_N)
                & (surface[1:] > CONTACT_N) & torch.isfinite(surface[1:]))
    edge &= (toy >= 0.) & torch.isfinite(toy)

    # Count ALL arrivals just like DepthFrames.pack, including arrivals on
    # discarded transitions. Never bridge a reset, teacher or invalid gap.
    tick = torch.arange(len(valid), device=valid.device)[:, None]
    last = torch.where(fresh, tick, -1).cummax(0).values
    barrier = torch.where(~student | done, tick, -1).cummax(0).values
    prior = F.pad(barrier[:-1], (0, 0, 1, 0), value=-1)
    usable = (last > prior) & (tick - last < MAX_FRAME_TICKS)
    lane = torch.arange(shape[1], device=valid.device)
    source = pose[last.clamp_min(0), lane, :4].float()
    cell, inside = _landing_cell(xy, source, fine=fine)
    keep = edge & usable[..., None] & inside
    frame = fresh.long().cumsum(0) - 1
    index = frame[..., None] * (FINE_H * FINE_W if fine else CELLS) + cell
    # Distillation divides all accumulated sums by valid.sum() after replay.
    scale = valid.sum().float() / keep.sum().clamp_min(1)
    labels = dict(sole_field_index=torch.where(keep, index, 0),
                  sole_field_target=keep & (toy > CONTACT_N),
                  sole_field_weight=keep.float() * scale)
    return labels, last


def pack_sole_labels(batch, pose, *, fine=False):
    """Use packed pre-action maps for sparse training supervision."""
    return _align(batch, pose, fine=fine)[0]


def sole_sums(logits, batch):
    """Sparse Bernoulli loss and rollout-normalized scores, with raw sample count.

    Each actual landing votes once, including repeated visits to the same
    cell. No positive class weighting: the output models a probability.
    Report scores only if the total sole_field_count across chunks is nonzero.
    """
    index = batch["sole_field_index"]
    if (logits.ndim != 4 or logits.shape[1] != index.shape[1] or not len(logits)
            or logits.shape[-2:] not in ((H, W), (FINE_H, FINE_W))):
        raise ValueError("Expected packed sole logits [frames,B,32,24] or [frames,B,64,48]")
    lane = torch.arange(index.shape[1], device=logits.device)[:, None]
    flat = logits.flatten(2)
    gather = flat[index // flat.size(-1), lane, index % flat.size(-1)]
    weight = batch["sole_field_weight"].detach()
    keep = weight > 0.
    z = torch.where(keep, gather.float(), 0.)
    y = batch["sole_field_target"].detach().float()
    loss = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * weight).sum()
    p = z.detach().sigmoid()
    return loss, dict(sole_field_loss=loss.detach(), sole_field_count=keep.sum(),
                      sole_field_brier=((p - y).square() * weight).sum(),
                      sole_field_actual=(y * weight).sum(), sole_field_pred=(p * weight).sum())


def _scored(aligned, observed, prob):
    return aligned & observed & torch.isfinite(prob) & (prob >= 0.) & (prob <= 1.)


def _scores(aligned, observed, prob, target):
    """Unknown cells are counted for coverage only, never for skill."""
    keep = _scored(aligned, observed, prob)
    p = torch.where(keep, prob, 0.).double()
    y = (target & keep).double()
    return torch.stack((aligned, keep, y, p, (p - y).square())).reshape(5, -1, 4).sum(1)


def _report(by_leg, fine):
    result = _summary(by_leg.sum(-1))
    if fine:
        # The shared raster has to serve both feet and wheels. Show the
        # actual denominator even when a particular leg saw no usable cells.
        for leg, totals in zip(("fl", "fr", "rl", "rr"), by_leg.unbind(-1), strict=True):
            for key, value in _summary(totals).items():
                result[key.replace("sole_field_", f"sole_field_{leg}_")] = value
    return result


def _summary(totals):
    aligned, count, positives, predicted, error = totals.tolist()
    report = dict(sole_field_aligned_count=int(aligned), sole_field_count=int(count))
    if aligned:
        report["sole_field_observed_coverage"] = count / aligned
    if count:
        rate, brier = positives / count, error / count
        report.update(sole_field_actual=rate, sole_field_pred=predicted / count, sole_field_brier=brier)
        if 0 < positives < count:
            report["sole_field_bss"] = 1. - brier / (rate * (1. - rate))
    return report


class SoleEvaluator:
    """One pre-action frame per lane and five device totals per leg, independent of episode length."""

    def __init__(self, lanes):
        n = len(lanes)
        self.prob = self.seen = None
        self.pose = torch.zeros(n, 4, device=lanes.device)
        self.air = torch.zeros(n, 4, dtype=torch.bool, device=lanes.device)
        self.remaining = torch.zeros(n, dtype=torch.long, device=lanes.device)
        self.totals = torch.zeros(5, 4, dtype=torch.float64, device=lanes.device)

    @torch.no_grad()
    def record(self, row, info, valid, done, *, inspect=False):
        """Consume the measured outcome only after issuing this student command."""
        fresh = row["fresh"]
        if "takeover" in row:
            valid = valid & ~row["takeover"]
        # The held prediction may change on odometry ticks. Keep the actual
        # fresh prediction, its evidence mask and its matching heading together.
        prob = row["issued_field_prob"]
        fine = prob.shape[-2:] == (FINE_H, FINE_W)
        seen = fine_seen(row["issued_field_obs"]) if fine else row["issued_field_obs"]
        if self.prob is None:
            self.prob = torch.zeros_like(prob, dtype=torch.float32)
            self.seen = torch.zeros_like(prob, dtype=torch.bool)
        if (prob.shape != self.prob.shape or seen.shape != prob.shape
                or prob.shape[:-2] != fresh.shape or (not fine and prob.shape[-2:] != (H, W))):
            raise ValueError("Inconsistent sole map resolution")
        update = fresh[:, None, None]
        self.prob = torch.where(update, prob, self.prob)
        self.seen = torch.where(update, seen > .5, self.seen)
        self.pose = torch.where(fresh[:, None], row["issued_field_pose"][:, :4].float(), self.pose)
        ttl = torch.where(fresh, MAX_FRAME_TICKS, self.remaining)

        surface, toy = info["sole_surface_peak_n"], info["sole_toy_peak_n"]
        cell, inside = _landing_cell(info["sole_xy"], self.pose, fine=fine)
        touch = self.air & (surface > CONTACT_N) & torch.isfinite(surface)
        aligned = (touch & inside & (valid & (ttl > 0))[:, None]
                   & (toy >= 0.) & torch.isfinite(toy))
        prob = self.prob.flatten(1).gather(1, cell)
        seen = self.seen.flatten(1).gather(1, cell)
        self.totals.add_(_scores(aligned, seen, prob, toy > CONTACT_N))

        # Expire only after recording terminal impacts. A new lane cannot
        # borrow an earlier episode's airborne state, crop or map.
        live = valid & ~done
        self.remaining = torch.where(live, (ttl - 1).clamp_min(0), 0)
        self.air = live[:, None] & (surface >= 0.) & (surface <= CONTACT_N)
        if inspect:
            # Play can inspect the exact event scored by eval, including a
            # terminal touchdown, even if the live network has already reset.
            return cell, _scored(aligned, seen, prob), prob, toy > CONTACT_N

    def report(self):
        return _report(self.totals, self.prob is not None and self.prob.shape[-2:] == (FINE_H, FINE_W))


@torch.no_grad()
def sole_eval(probs, batch, pose, observed):
    """Vectorized reference for short traces. Production uses SoleEvaluator."""
    fine = probs.shape[-2:] == (FINE_H, FINE_W)
    if fine:
        observed = fine_seen(observed)
    if (probs.shape[:-2] != batch["valid"].shape or observed.shape != probs.shape
            or (not fine and probs.shape[-2:] != (H, W))):
        raise ValueError("Expected pre-action probabilities and observations [T,B,H,W]")
    labels, last = _align(batch, pose, fine=fine)
    lane = torch.arange(probs.shape[1], device=probs.device)[:, None]
    idx = (last.clamp_min(0)[..., None], lane, labels["sole_field_index"] % probs.flatten(2).size(-1))
    return _report(_scores(labels["sole_field_weight"] > 0., observed.flatten(2)[idx] > .5,
                           probs.flatten(2)[idx], labels["sole_field_target"]), fine)
