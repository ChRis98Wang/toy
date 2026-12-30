"""Fixed-recording action sensitivity. No changes to rollout, reward or RNG."""
import torch

from . import map_history
from .distill_protocol import K_MODES
from .lead_warning import _eligible
from .packed import packed_replay
from .sync_read import RECENT


def _without_hard(probs):
    masked = probs.clone()
    masked[..., 1] = 0.
    return masked


def _counterfactuals(model, initial, inputs, trace):
    """Hide one input at a time. Other actor inputs stay at their recorded values."""
    spec = K_MODES[model.spatial_actor.inputs]

    def motor(**changes):
        return model._forecast_motor(**{**trace, **changes})

    if spec.temporal != "off":
        yield "time", motor(windows=torch.zeros_like(trace["windows"]))
        yield "hard", motor(windows=_without_hard(trace["windows"]))
    if getattr(model.risk_field, "path_footholds", False):
        if hasattr(model.spatial_actor.landing_reader, "bias_mode"):
            if getattr(model.risk_field, "v5_foot_rank", False):
                yield "v5_foot", motor(mask="v5-foot")
            yield "v4_off", motor(bias_mode="off")
            yield "v4_first", motor(bias_mode="first")
            yield "v4_shuffle", motor(bias_mode="shuffle")
        for name, mask in (("map", "neutral"), ("map_sole", "sole"), ("map_limb", "limb"),
                           ("map_history", "latest"), ("map_shuffle", "shuffle")):
            yield name, motor(mask=mask)
    elif model.spatial_actor.landing_bank:
        read = trace["risk_read"]
        # Hold coverage, timing, phase and the separate temporal forecast fixed.
        reader = model.spatial_actor.landing_reader
        patches = read.unflatten(-1, (4, RECENT, reader.token_width))

        def neutralize(start, stop):
            masked = patches.clone()
            p = masked[..., start:stop]
            p.masked_fill_(p >= 0., .5)
            return motor(risk_read=masked.flatten(-3))

        yield "map", neutralize(0, reader.points)
        if model.risk_field.parallel_footholds:
            yield "map_sole", neutralize(0, 9)
            yield "map_limb", neutralize(9, 18)
        old = patches.clone()
        old[..., :-1, :] = -1.
        yield "map_history", motor(risk_read=old.flatten(-3))
    elif spec.spatial:
        # The projection also sees positive/negative foothold evidence. Keep
        # it and any concurrent temporal forecast, hide only p, dx and dy.
        yield "field", motor(field=torch.zeros_like(trace["field"]))
    read = trace["risk_read"]
    if spec.side_history:
        yield "history", motor(risk_read=torch.zeros_like(read))
        yield "history_hard", motor(risk_read=_without_hard(read.unflatten(-1, (16, 2))).flatten(-2))
    if spec.map_history:
        cells = map_history.H * map_history.W
        # Never erase coverage: not seeing a cell is different from seeing no risk.
        generic = read.clone()
        generic[..., :cells] = 0.
        yield "map", motor(risk_read=generic)
        if spec.wheel_risk:
            assembly = read.clone()
            assembly[..., cells:3*cells] = 0.
            yield "wheel", motor(risk_read=assembly)
    if spec.write_risk:
        # Prior-to-rollout tokens are fixed. Remove this rollout's risk writes
        # and replay the entire recorded sequence with the same slot choices.
        masked = dict(inputs, risk_write_frames=torch.zeros_like(inputs["risk_write_frames"]))
        yield "writes", packed_replay(model, initial, masked, action_only=True)["mean"]


def _map_scores(logits, labels, observed):
    """MSE skill vs the same cells' mean label. Soft geometry is not a hit event."""
    if logits.ndim == 5:
        channels = (("map", logits[:, :, 0], labels[:, :, 0], observed),
                    ("wheel", logits[:, :, 1:], labels[:, :, 1:], observed.unsqueeze(2).expand_as(labels[:, :, 1:])))
    else:
        channels = (("map", logits, labels, observed),)
    scores = {}
    for name, z, y, obs in channels:
        truth = torch.where(obs, y.float(), 0.)
        pred = torch.where(obs, z.float().sigmoid(), 0.)
        n = obs.sum()
        mean = truth.sum() / n.clamp_min(1)
        ref = (truth - mean).square().masked_fill(~obs, 0.).sum()
        mse = (pred - truth).square().sum()
        count, baseline, error = torch.stack((n, ref, mse)).tolist()
        scores[f"probe_{name}_cells"] = int(count)
        if baseline > 0.:
            scores[f"probe_{name}_skill"] = 1. - error / baseline
    return scores


@torch.no_grad()
def action_effects(model, initial, inputs, deterministic, peaks, issued, *, lanes=16, field_targets=None):
    """Measure decoded joint changes, never assign a closed-loop benefit.

    Score deterministic students only. Outcome labels are read after the
    model pass and used solely to stratify the same-leg joint differences.
    """
    if model.spatial_actor.inputs == "pure":
        return {}  # no forecast path; a missing measurement is not a measured zero
    ids = deterministic.any(0).nonzero(as_tuple=True)[0]
    if not len(ids):
        return {}
    rows = ids[torch.linspace(0, len(ids)-1, min(len(ids), lanes), device=ids.device).round().long()]
    initial = initial.index_select(0, rows)
    inputs = {k: v.index_select(1, rows) for k, v in inputs.items()}
    trace = {}
    # Sparse physical fork labels have their own masks and are scored by the
    # fork loss. Never treat missing outcomes or dense geometry as negatives.
    score_maps = (field_targets is not None and not model.spatial_actor.landing_bank
                  and (model.spatial_actor.map_history or K_MODES[model.spatial_actor.inputs].spatial))
    out = packed_replay(model, initial, inputs, action_only=not score_maps, motor_trace=trace)
    def decode(action):
        if getattr(model, "ik_alpha", 0.):
            return model.decode(action, proprio=inputs["proprio"], command=inputs["command"])
        return model.decode(action)

    base = decode(out["mean"])
    valid = deterministic.index_select(1, rows)
    error = (base - decode(issued.index_select(1, rows))).abs()
    stats = {"action_probe_steps": valid.sum(),
             "action_probe_replay_max_rad": error.masked_fill(~valid[..., None], 0.).max()}
    groups = {}
    if len(valid) >= 5:
        eligible, positive = _eligible(peaks.index_select(1, rows), valid, inputs["done"])
        groups = {"prehard": eligible & positive, "negative": eligible & ~positive}
    for key, mask in groups.items():
        stats[f"action_probe_{key}_legs"] = mask.sum()
    for name, mean in _counterfactuals(model, initial, inputs, trace):
        delta = (decode(mean) - base).abs().unflatten(-1, (4, 3)).mean(-1)
        stats[f"action_{name}_mae_rad"] = delta.mean(-1).masked_fill(~valid, 0.).sum() / valid.sum()
        for key, mask in groups.items():
            total = delta[:-4].masked_fill(~mask, 0.).sum()
            stats[f"action_{name}_{key}_rad"] = total / mask.sum().clamp_min(1)
    result = dict(zip(stats, torch.stack(list(stats.values())).tolist(), strict=True))
    for key in groups:
        if not result[f"action_probe_{key}_legs"]:
            result = {k: v for k, v in result.items() if not k.endswith(f"_{key}_rad")}
    if score_maps:
        # Frame buffers are packed by arrival order independently for each lane.
        z = out["field_logits"]
        ticks = torch.arange(len(valid), device=valid.device)[:, None]
        order = torch.where(inputs["fresh"], ticks, len(valid)).sort(0).values[:len(z)]
        selected = (order < len(valid)) & valid.gather(0, order.clamp_max(len(valid) - 1))
        observed = (inputs["field_grid_frames"][:len(z), :, 3] > .5) & selected[..., None, None]
        result.update(_map_scores(z, field_targets[:len(z)].index_select(1, rows), observed))
    return result
