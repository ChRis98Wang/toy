"""ETH TGI's differentiable event-cut return and its critic targets."""

import torch


def event_return(reward, done, event, next_value, gamma: float):
    """At a bad touchdown use V(s_next) in place of the future imagined rewards."""
    value = next_value[-1]
    for t in range(reward.shape[0] - 1, -1, -1):
        continuation = torch.where(event[t], next_value[t], value)
        value = reward[t] + gamma * (~done[t]) * continuation
    return value


@torch.no_grad()
def lambda_returns(reward, done, next_value, gamma: float, lam: float):
    """Per-transition critic targets, with continuation blocked at episode boundaries."""
    value = next_value[-1]
    targets = torch.empty_like(reward)
    for t in range(reward.shape[0] - 1, -1, -1):
        value = reward[t] + gamma * (~done[t]) * ((1.0 - lam) * next_value[t] + lam * value)
        targets[t] = value
    return targets
