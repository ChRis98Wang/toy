"""ETH TGI's differentiable event-cut return and its critic targets."""

import torch


def _discount(done, gamma, hazard):
    discount = gamma * (~done)
    if hazard is None:
        return discount
    if hazard.shape != done.shape:
        raise ValueError("One hazard is required per transition")
    return discount * (1.0 - hazard)


def event_return(reward, done, event, next_value, gamma: float, *, hazard=None):
    """At a bad touchdown use V(s_next) in place of the future imagined rewards."""
    discount = _discount(done, gamma, hazard)
    value = next_value[-1]
    for t in range(reward.shape[0] - 1, -1, -1):
        continuation = torch.where(event[t], next_value[t], value)
        value = reward[t] + discount[t] * continuation
    return value


@torch.no_grad()
def lambda_returns(reward, done, next_value, gamma: float, lam: float, *, hazard=None):
    """Per-transition critic targets, with continuation blocked at episode boundaries."""
    discount = _discount(done, gamma, hazard)
    value = next_value[-1]
    targets = torch.empty_like(reward)
    for t in range(reward.shape[0] - 1, -1, -1):
        value = reward[t] + discount[t] * ((1.0 - lam) * next_value[t] + lam * value)
        targets[t] = value
    return targets
