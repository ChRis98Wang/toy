"""V4. Short-lived, leg-local advice from detached trajectory probabilities.

Keep the V3 read intact. Only the first two heads receive a bounded additive
difference before mixing. No selected foothold, command or outcome is cached.
"""
import math

import torch
from torch.nn import functional as F

from .gait import DT

CACHE = 18  # 2 x 8 feature differences, 1 + swing phase, decay scale
BETA_MAX = 2.


def _phase(sensors, frequency):
    # Match PathRisk.features: the command is for phase t+1, not phase t.
    pair = sensors[..., 42:44].detach().float()
    cycle = torch.atan2(pair[..., 0], pair[..., 1]) / math.tau
    front = cycle + frequency * DT - .05
    rear = cycle + frequency * DT + .45
    phase = torch.stack((front, rear, rear, front), -1).remainder(1.)
    valid = (pair.square().sum(-1, keepdim=True) - 1.).abs() < .01
    return phase, valid & (phase < .40)


def _gate(features, seen):
    sole, limb, hard = features[..., 12:15].unbind(-1)
    cost = .25 * (sole + limb + 2. * hard)
    # Comparisons reject non-finite scores too. Do not reclassify a broken
    # query as a lower cost, or feed it to the biased softmax.
    risk = features[..., 12:15]
    ok = (risk >= 0.).all(-1) & (risk <= 1.).all(-1) & (features[..., 15] > .5)
    cost = cost.masked_fill(~(seen & ok), 0.)
    best = cost.masked_fill(~seen, 1.).amin(-1)
    spread = cost.amax(-1) - best
    g = ((spread - .02) / .08).clamp(0., 1.) * ((.85 - best) / .15).clamp(0., 1.)
    return cost, g.masked_fill((seen & ~ok).any(-1), 0.)


def _latch(delta, gate, phase, swing, eligible, initial, done, frequency, first):
    """Write once during early swing. Store the feature difference, not an action.

    Field 16 holds 1 + last phase, zero outside swing. Field 17 holds
    g_write / (0.4 - phase_write), zero before writing, -1 after a clock fault.
    Packed replay gathers the original write without truncating within a segment.
    """
    # A terminal tick may use advice. Its *next* observation cannot inherit it.
    keep = swing & ~done[..., None]
    next_phase = torch.where(keep, phase + 1., 0.)
    old, previous, scale = initial[..., :16], initial[..., 16], initial[..., 17]
    prev_phase = previous[None] if phase.size(0) == 1 else torch.cat((previous[None], next_phase[:-1]))
    jump = (prev_phase > 0.) & swing & ((phase + 1. - prev_phase - frequency * DT).abs() > .001)
    remaining = (.40 - phase).clamp_min(0.)
    # A discontinuous clock invalidates this swing, even before the first write.
    if phase.size(0) == 1:
        # Single control tick. No cumulative ops or dynamic indexing in the export.
        write = eligible & ~jump & (scale[None] == 0.)
        saved = torch.where(write[..., None], delta, old[None])
        gain = torch.where(write, gate / remaining.clamp_min(.20), scale[None])
        gain = torch.where(jump, -1., gain)
    else:
        # For every leg, find the most recent reset, clock fault and first
        # successful write after that reset. Row 0 denotes the incoming cache.
        tick = torch.arange(1, len(phase)+1, device=phase.device)[:, None, None]
        reset = torch.cat((torch.zeros_like(keep[:1]), ~keep[:-1]))
        last_reset = (tick * reset).cummax(0).values
        last_fault = (tick * jump).cummax(0).values
        fault = ((last_fault > 0) & (last_fault >= last_reset)) | ((last_reset == 0) & (scale < 0))
        attempt = eligible & ~fault
        latest = (tick * attempt).cummax(0).values
        prior = torch.cat((torch.zeros_like(latest[:1]), latest[:-1]))
        occupied = ((prior > 0) & (prior >= last_reset)) | ((last_reset == 0) & (scale > 0))
        write = attempt & ~occupied
        source = (tick * write).cummax(0).values
        saved = torch.cat((old[None], delta)).gather(0, source[..., None].expand_as(delta))
        gain = torch.cat((scale[None], gate / remaining.clamp_min(.20))).gather(0, source)
        gain = torch.where(fault, -1., gain.masked_fill(source < last_reset, 0.))
    # Visual dropout and the early-swing decoder's natural expiry do not
    # overwrite a valid write. Support, reset and a broken clock end its use.
    active = swing & (gain > 0.)
    if first:
        active = active & write
    factor = (gain * remaining).clamp(0., 1.).masked_fill(~active, 0.)
    result = saved * factor[..., None]
    last = saved[-1].masked_fill((gain[-1] <= 0.)[..., None], 0.)
    state = torch.cat((last, next_phase[-1, ..., None], gain[-1, ..., None]), -1)
    return result, state.masked_fill(~keep[-1, ..., None], 0.)


def biased_read(logits, values, features, valid, weights, sensors, initial, done, beta, *,
                mode="normal", frequency=3.2):
    """Return additive [T*B*4,32] context and [B,4,CACHE] FP32 rollout state.

    The incoming state is a truncation boundary. Within packed replay, gradients
    from later actions can reach the captured query and values. Scores, gating,
    timing, and the old segment are always detached. done[t] resets *after* t.
    """
    if mode not in ("off", "normal", "first", "shuffle"):
        raise ValueError("Unknown trajectory advice mode")
    batch = sensors.size(-2)
    zero = values.new_zeros((batch, 4, CACHE), dtype=torch.float32)
    if mode == "off":
        return values.new_zeros((values.size(0), 32)), zero
    if initial is None:
        initial = zero
    if not isinstance(beta, torch.Tensor):
        beta = zero.new_tensor(beta)
    beta = beta.detach().float().clamp(0., BETA_MAX)
    phase, swing = _phase(sensors.reshape(-1, batch, 49), frequency)
    if done is None:
        done = torch.zeros_like(phase[..., 0], dtype=torch.bool)
    else:
        done = done.reshape(-1, batch).bool()
    seen = valid[..., 0]
    details = features.detach().float()
    cost, gate = _gate(details, seen)
    if mode == "shuffle":
        # Deterministic cyclic permutation among valid trajectories ONLY. All
        # keys, values, visibility bits, confidence and V3 reads stay identical.
        index = torch.arange(cost.size(1), device=cost.device)
        order = (index + cost.size(1) * ~seen).argsort(-1)
        rank = seen.long().cumsum(-1) % seen.sum(-1, keepdim=True).clamp_min(1)
        cost = cost.gather(-1, order.gather(-1, rank))
    shifted = logits[..., :2].float() - beta * cost[..., None]
    guided = F.softmax(shifted.masked_fill(~valid, -1.e9), dim=1).masked_fill(~valid, 0.)
    diff = guided - weights[..., :2].float()
    delta = (diff[..., None] * values[:, :, :2].float()).sum(1).flatten(1)
    delta = delta.reshape(*phase.shape, 16)
    observed = seen & (details[..., 3] >= 0.) & (details[..., 3] < 1.)
    evidence = ((observed.sum(-1) >= 2) & ~(seen & ~observed).any(-1)).view_as(phase)
    eligible = evidence & swing & (phase <= .20) & (gate.view_as(phase) > 0.)
    extra, final = _latch(delta, gate.view_as(phase), phase, swing, eligible, initial.detach().float(),
                          done, frequency, mode == "first")
    # Even when called on an already active state, beta=0 exactly restores V3.
    extra = extra.reshape(-1, 16).masked_fill(beta <= 0., 0.).to(values)
    return torch.cat((extra, torch.zeros_like(extra)), -1), final.masked_fill(beta <= 0., 0.)
