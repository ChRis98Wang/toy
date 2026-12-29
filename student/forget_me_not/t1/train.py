"""FMN eac8f39 helpers selected for Toy Trot distillation only."""
import numpy as np
import torch


def _act(model, obs, state, choice=None, fresh_ids=None):
    timing = {"depth_age_s": obs["depth_age_s"]} if "depth_age_s" in obs else {}
    return model.act(obs["proprio"], obs["command"], obs["depth"], obs["fresh"],
                     state, replay_choice=choice, fresh_ids=fresh_ids, **timing)


def _sample_action(model, obs, state, fresh_ids, width=128):
    """Bound temporary copies of the full 200-token state at large env counts."""
    if len(state) <= width:
        mean, updated, aux = _act(model, obs, state, fresh_ids=fresh_ids)
        return mean, updated, aux["choice"]
    updated = torch.empty_like(state)
    means, choices = [], []
    for start in range(0, len(state), width):
        part = slice(start, start + width)
        ids = [i - start for i in fresh_ids if start <= i < start + width]
        partial = {k: v[part] for k, v in obs.items()}
        mean, next_state, aux = _act(model, partial, state[part], fresh_ids=ids)
        updated[part] = next_state
        del next_state
        means.append(mean)
        choices.append(aux["choice"])
    return torch.cat(means), updated, torch.cat(choices)


def _local_step(old, new):
    """SE(2) displacement from the previous measurement, in its yaw frame."""
    dx, dy, _, angle = (new - old).unbind(-1)
    c, s = old[..., 3].cos(), old[..., 3].sin()
    return torch.stack((c * dx + s * dy, c * dy - s * dx,
                        torch.atan2(angle.sin(), angle.cos())), -1)


def make_optimizer(model, lr, *, exclude=()):
    excluded = set(exclude)
    groups = {"actor": [], "critic": [], "odo": []}
    for name, param in model.named_parameters():
        if param in excluded:
            continue
        key = "critic" if name.startswith(("critic.", "training_value.")) else "odo" if name.startswith("actor.odo_") else "actor"
        groups[key].append(param)
    return torch.optim.Adam([{"params": params} for params in groups.values()], lr=lr)


def replay(model, initial, batch):
    """Unroll each environment in order. Keep pre-rollout history as constant keys."""
    state = initial.detach()
    records = []
    arrivals, resets = torch.stack((batch["fresh"], batch["done"])).cpu().numpy()
    for i, done in enumerate(batch["done"]):
        obs = {key: batch[key][i] for key in ("proprio", "command", "depth", "fresh")}
        if "depth_age_s" in batch:
            obs["depth_age_s"] = batch["depth_age_s"][i]
        mean, state, aux = _act(model, obs, state, batch["choice"][i],
                                 np.flatnonzero(arrivals[i]).tolist())
        records.append(dict(mean=mean, **aux))
        if resets[i].any():
            state = state.masked_fill(done[:, None], 0.)
    return {k: torch.stack([r[k] for r in records]) for k in records[0]}
