"""Nested impact forecasts. The 120 ms head remains the reference for old clients."""
import torch
from torch import nn

STEPS = (2, 4, 6, 10)
MS = tuple(20 * h for h in STEPS)
VERSION = "nested_40_80_120_200_v1"
AUX_WEIGHT = .01


class RiskWindows(nn.Module):
    """Split short and long risk around the existing 120 ms predictor."""

    def __init__(self, width):
        super().__init__()
        self.timing = nn.Linear(96, 4 * 6)
        self.reaction = nn.Linear(width, 4 * 3)
        nn.init.zeros_(self.reaction.weight)
        nn.init.zeros_(self.reaction.bias)
        with torch.no_grad():
            self.timing.bias.copy_(torch.tensor([0., 0., .69, .69, -3., -1.5] * 4))

    def forward(self, x, hidden, reference, *, react=True, timing_delta=None):
        # Both nested events must be monotone, and hard must imply contact.
        timing = self.timing(hidden).float().unflatten(-1, (4, 6))
        if timing_delta is not None:
            timing = timing + timing_delta.float()
        a, b, c, d, e, f = timing.sigmoid().unbind(-1)
        hit, hard = reference.unbind(-1)
        hard80 = hard * c
        hit80 = hard80 + (hit - hard80) * d
        hard40 = hard80 * a
        hit40 = hard40 + (hit80 - hard40) * b
        hit200 = hit + (1. - hit) * e
        hard200 = hard + (hit200 - hard) * f
        windows = torch.stack((hit40, hard40, hit80, hard80, hit, hard, hit200, hard200), -1)
        windows = windows.unflatten(-1, (4, 2)).transpose(-3, -2)
        if not react:
            return windows, None
        # Earlier danger receives more authority. Only imitation learns the
        # direction. A transferred student issues exactly its old action at transfer.
        gate = (.4 * hard40 + .3 * hard80 + .3 * hard200).detach()
        adjustment = self.reaction(x).tanh().unflatten(-1, (4, 3))
        return windows, (.02 * gate.unsqueeze(-1) * adjustment).flatten(-2)


def window_sums(prob, target, valid, scale):
    """Extra 40/80/200 ms supervision. Legacy NLL already trains 120 ms."""
    mask = valid[..., None, None]
    p = torch.where(mask, prob, 0.).float()
    y = torch.where(mask, target, False).float()
    safe = p.clamp(1.e-7, 1. - 1.e-7)
    bce = -(y * safe.log() + (1. - y) * torch.log1p(-safe))
    per_window = (bce * mask).mean((-1, -2)).sum((0, 1)) * scale
    loss = (per_window[0] + per_window[1] + per_window[3]) / 3.
    with torch.no_grad():
        sums = torch.stack((y, p, (p - y).square())).mean(-2).sum((1, 2)) * scale[None, :, None]
        metrics = {"wide_risk_loss": loss.detach()}
        for i, ms in enumerate(MS):
            if ms == 120:
                continue
            for j, event in enumerate(("contact", "hard")):
                for k, name in enumerate(("rate", "pred", "brier")):
                    metrics[f"future_{ms}ms_{event}_{name}"] = sums[k, i, j]
    return loss, metrics


@torch.no_grad()
def warning_counts(alarms, peaks, valid, done, targets, complete):
    """[2 horizons, 4 counts, 4 legs]. Exclude teacher, reset and short leads."""
    clean = valid & torch.isfinite(peaks).all(-1) & (peaks >= 0).all(-1)
    clear = ~targets[:-4, :, 1, :, 0] & complete[:-4, :, 1, None]
    if len(peaks) > 4:
        clear &= (clean & ~done)[:-1].unfold(0, 4, 1).all(-1).unsqueeze(-1)
    clear &= clean[4:, :, None]
    onset = clear & (peaks[4:] > 60.)
    counts = []
    for i in (2, 3):
        alarm = alarms[:-4, :, i-2]
        quiet = clear & complete[:-4, :, i, None] & ~targets[:-4, :, i, :, 1]
        counts.append(torch.stack((onset, onset & alarm, quiet, quiet & alarm)).sum((1, 2)))
    return torch.stack(counts)


@torch.no_grad()
def warning_report(prob, peaks, pending, done, fault, threshold=.1):
    """Recall at an exact 80 ms lead, false alarms per quiet leg-window."""
    from .future_risk import future_labels
    valid = pending & ~fault
    targets, complete = future_labels(peaks, valid, done, steps=STEPS)
    alarms = prob[:, :, 2:, :, 1] >= threshold
    totals = warning_counts(alarms, peaks, valid, done, targets, complete).cpu()
    report = {}
    for ms, counts in zip(MS[2:], totals.transpose(1, 2)):
        result = {}
        for name, (n, hits, quiet, false) in zip(("FL", "FR", "RL", "RR", "all"),
                                                counts.tolist() + [counts.sum(0).tolist()]):
            result[name] = dict(onsets=n, detected=hits, recall=hits / n if n else None,
                                negatives=quiet, false_alarms=false,
                                false_rate=false / quiet if quiet else None)
        report[str(ms)] = result
    return dict(lead_ms=80, threshold=threshold, by_horizon_ms=report)
