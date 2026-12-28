"""Periodic live-policy KL on a small slice of a K-Motion rollout.

Replay fixed sensor histories, not a new physics trajectory. Only the state
before tick zero is inherited. Rebuild every in-rollout memory write, slot
selection, terrain map, risk prediction and odometry increment online.
"""
import torch

from .k_guard import exact_sum


def _ids_per_tick(flags, device):
    # Discover the asynchronous camera arrivals and resets on CPU once, not
    # with a synchronizing CUDA nonzero for every tick of every backtrack.
    ids = flags.nonzero(as_tuple=True)[1].contiguous().to(device)
    return ids.split(flags.sum(1).tolist())


@torch.no_grad()
def prepare_audit(model, initial, data, std, *, lanes=8):
    """Return a zero-argument exact KL probe reusable across Adam proposals.

    Select evenly spaced eligible lanes, then replay their entire histories
    (including non-exploration ticks) and score only the valid PPO actions.
    No rollout-time choices, field reads or stored forecasts are inputs.
    """
    mask = data["ppo_mask"]
    if lanes < 1 or mask.dtype != torch.bool or mask.ndim != 2 or mask.size(1) != len(initial):
        raise ValueError("Expected a positive lane budget and [ticks, lanes] PPO mask")
    eligible = mask.any(0).cpu().nonzero(as_tuple=True)[0]
    if not len(eligible):
        raise ValueError("K-Motion audit requires at least one valid PPO action")
    device = initial.device
    positions = torch.linspace(0, len(eligible) - 1, min(lanes, len(eligible)), device="cpu").round().long()
    rows = eligible[positions].to(device)
    start = initial.index_select(0, rows)
    flags = torch.stack([data[key].index_select(1, rows) for key in ("fresh", "done", "ppo_mask")]).cpu()
    fresh, done, active = flags.unbind()
    arrivals, resets = (_ids_per_tick(f, device) for f in (fresh, done))
    n = int(active.sum())
    active = active.to(device)
    issued = data["issued_mean"].index_select(1, rows)
    sensors = {k: data[k].index_select(1, rows) for k in ("proprio", "command", "fresh", "depth_age_s")}
    if "depth_frames" in data:
        # DepthFrames packs arrivals separately per lane. Counters advance
        # through resets. Keep delivered pixels in their original precision.
        frames = data["depth_frames"]
        slots = fresh.long().cumsum(0)
        if int(slots.max()) > len(frames):
            raise ValueError("Missing ToF arrivals for K-Motion audit")
        depth = frames[(slots - 1).clamp_min_(0).to(device), rows[None]]
        sensors["depth"] = depth.masked_fill_(~sensors["fresh"][..., None, None], 0.)
    else:
        sensors["depth"] = data["depth"].index_select(1, rows)
    ticks = [({k: v[t] for k, v in sensors.items()}, ids, resets[t]) for t, ids in enumerate(arrivals)]

    @torch.no_grad()
    def measure():
        # Online collection uses eval mode and updates transient diagnostics.
        # Do not leave either the tiny probe state or its telemetry in training.
        training = [(module, module.training) for module in model.modules()]
        fields = ((model.actor, "_pose_step"), (model.risk_field, "_last_features"),
                  (model.risk_field, "_last_map_read"), (model.risk_field, "_last_centres"),
                  (model.risk_field, "_last_addresses"), (model.risk_field, "_last_patch_addresses"))
        missing = object()
        previous = [(obj, name, getattr(obj, name, missing)) for obj, name in fields]
        try:
            model.eval()
            state = start.clone()
            means = []
            for obs, ids, ended in ticks:
                mean, state, _ = model.sample_inplace(obs, state, ids)
                means.append(mean)
                if len(ended):
                    state.index_fill_(0, ended, 0.)
            return float(exact_sum(torch.stack(means), issued, active, std) / n)
        finally:
            for module, mode in training:
                module.training = mode
            for obj, name, value in previous:
                if value is not missing:
                    setattr(obj, name, value)
                elif hasattr(obj, name):
                    delattr(obj, name)

    return measure
