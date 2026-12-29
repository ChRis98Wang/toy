"""Optional asymmetric value estimation. Simulator state never enters policy replay."""

from functools import cache
import math

import torch
from torch import nn

from .wheel_geometry import HUB_OFFSET, TIRE_RADIUS

MODES = ("standard", "privileged", "privileged-split")
HEADS = ("navigation", "fall", "toy")
EQUAL = (1., 1., 1.)
VERSION = "pre_action_t1_v1"
# Body-heading offsets in metres. Read the static layout once per rollout,
# relative to each pre-action point, including the blind area at the rear.
OFFSETS = (
    (-0.04, 0.0),
    (0.0, 0.0),
    (0.04, 0.0),
    (0.08, 0.0),
    (0.12, 0.0),
    (0.0, -0.04),
    (0.0, 0.04),
    (0.08, -0.04),
    (0.08, 0.04),
)
POINTS = 10  # four soles, two inboard housings, four shanks
WIDTH = 10 + 26 + 10 + POINTS * (1 + 2 * len(OFFSETS))


@torch.no_grad()
def snapshot(legs, state):
    """Own the current tick, including mutable DR and episode counters BEFORE step()."""
    p, rotation, v, omega, q, qd = state
    dyn, fb, episodes = legs.dynamics, legs.feedback, legs.episodes
    y = p[:, 1]
    edge = legs.task.half_width - 0.14
    context = torch.stack(
        (
            edge - y,
            edge + y,
            p[:, 0] - legs.rear_limit,
            legs.remaining / 20.0,
            dyn.sim.model.geom_friction[:, dyn.floor, 0] / 4.5,
            fb.cmd_ticks / 5.0,
            fb.obs_ticks.float(),
            episodes.events.clamp_max(3) / 3.0,
            (episodes.peak / 60.0).clamp_max(3.0),
            (episodes.events <= 2) & (episodes.peak <= 60.0),
        ),
        -1,
    )
    return torch.cat((p, rotation.flatten(1), v, omega, q, qd, context), -1)


@cache
@torch.inference_mode(False)
def _constants(device, dtype):
    def tensor(x):
        return torch.tensor(x, dtype=dtype, device=device)

    return tensor([0.0, 0.0, TIRE_RADIUS]), tensor([-HUB_OFFSET, HUB_OFFSET]), tensor(OFFSETS)


def _geometry(p, rotation, q, hm):
    from t1 import robot

    feet, centers, _, axes = robot.kinematics(p, rotation, q)
    axis = axes[:, robot.WHEEL_INDICES, :]
    # The two axle directions are expressed in world coordinates, including roll.
    up, lateral, stencil = _constants(p.device, p.dtype)
    hubs = feet[:, 2:] + up + axis * lateral[None, :, None]
    points = torch.cat((feet, hubs, centers[:, :4]), 1)
    forward = nn.functional.normalize(rotation[:, :2, 0], dim=-1)
    left = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    offsets = stencil @ torch.stack((forward, left), dim=1)
    xy = points[:, :, None, :2] + offsets[:, None]
    # The height and distance grids share indices. No depth or memory replay here.
    i = ((xy[..., 0] - hm.ox) / hm.res).round().long().clamp_(0, hm.nx - 1)
    j = ((xy[..., 1] - hm.oy) / hm.res).round().long().clamp_(0, hm.ny - 1)
    return torch.cat(
        (
            points[..., 2] * 4.0,
            hm.h[i, j].flatten(1) * 15.0,
            hm.toy_margin[i, j].flatten(1).clamp_max(0.2) * 5.0,
        ),
        -1,
    )


@torch.no_grad()
def encode(raw, hm):
    """Pack truth for value learning in bounded chunks. The map is fixed per layout."""
    from t1 import robot

    x = raw.flatten(0, -2)
    p, r, v, omega, q, qd, context = x.split((3, 9, 3, 3, 14, 14, 10), dim=-1)
    r = r.reshape(-1, 3, 3)
    speed = (torch.stack((v, omega * 0.25), 1) @ r).flatten(1)
    geometry = torch.cat(
        [_geometry(px, rx, qx, hm) for px, rx, qx in zip(p.split(8192), r.split(8192), q.split(8192))]
    )
    features = torch.cat(
        (p[:, 2:] * 4.0, r[:, 2], speed, q[:, robot.ACTUATED_INDICES], qd * 0.05, context, geometry), -1
    )
    return features.reshape(*raw.shape[:-1], WIDTH)


def weights(values):
    if (not isinstance(values, (list, tuple)) or len(values) != len(HEADS)
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values)):
        raise ValueError("Expected three finite positive advantage weights: navigation, fall, toy")
    return tuple(map(float, values))


def combine(parts, coefficients):
    """Same objective for the scalar critic, split policy gradient and total-value diagnostic."""
    if parts.shape[-1] != len(HEADS):
        raise ValueError("Expected navigation, fall and toy components")
    if coefficients == EQUAL:
        return parts.sum(-1)
    # Scalar multipliers avoid constructing a CUDA tensor in each minibatch.
    nav, fall, toy = parts.unbind(-1)
    a, b, c = coefficients
    return a * nav + b * fall + c * toy


@torch.no_grad()
def attach(model, mode, saved=None, *, adv_weights=EQUAL):
    """Start both arms with the same summed value and preserve the deploy state dict."""
    if mode not in MODES[1:] or hasattr(model, "training_value"):
        raise ValueError("Expected one privileged value network per RL run")
    coefficients = weights(adv_weights)
    base = model.critic
    count = len(HEADS) if mode == MODES[2] else 1
    shared = model.scale.numel() + model.command_dim
    # Do not change the policy RNG stream when changing the number of heads.
    with torch.random.fork_rng(devices=[]):
        net = nn.Sequential(
            nn.Linear(shared + WIDTH, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, count)
        ).to(model.scale)
    if saved is None:
        net[0].weight[:, :shared].copy_(base[0].weight[:, :shared])
        net[0].weight[:, shared:].zero_()
        net[0].bias.copy_(base[0].bias)
        net[2].load_state_dict(base[2].state_dict())
        # Navigation inherits the old scalar estimate. The other two start at zero.
        for new, old in zip(net[-1].parameters(), base[-1].parameters()):
            new.zero_()
            new[:1].copy_(old)
            if count == 1 and coefficients[0] != 1.:
                # Match the initial weighted sum of the three value estimates.
                new[:1].mul_(coefficients[0])
    else:
        net.load_state_dict(saved, strict=True)
    model.critic.requires_grad_(False)
    net.adv_weights = coefficients  # training metadata, never a policy input
    model.training_value = net


@torch.no_grad()
def reward_parts(info):
    """Only navigation and fall. The residual after all physical costs is Toy."""
    progress = 0.8 * info["step_closing_m"] + 0.2 * info["step_dx_m"]
    navigation = 5.0 * progress - 0.005 + 4.0 * info["goal"] - 3.0 * info["outside"] - 2.0 * info["timeout"]
    return torch.stack((navigation, -4.0 * info["fall"]), -1)


def split_reward(reward, parts):
    return torch.cat((parts, (reward - parts.sum(-1)).unsqueeze(-1)), -1)
