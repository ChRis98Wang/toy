"""mjlab event for effective Toy contact material variation."""

import random

import torch
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields

from t1.domain import PROFILES, sub_seed


@requires_model_fields("geom_friction")
def tangential_contact(env, env_ids, *, profile, seed, paired):
    dev = env.device
    ids = torch.arange(env.num_envs, device=dev) if env_ids is None else env_ids
    if not len(ids):
        return
    lo, hi = PROFILES[profile].tangential_scale
    if paired:
        scale = random.Random(sub_seed(seed, "paired-material")).uniform(lo, hi)
    else:
        key = (profile, seed)
        if getattr(env, "_toy_dr_key", None) != key:
            env._toy_dr_key = key
            env._toy_dr_rng = torch.Generator(device=dev).manual_seed(sub_seed(seed, "train-material"))
        scale = lo + (hi - lo) * torch.rand((len(ids), 1), generator=env._toy_dr_rng, device=dev)
    # Scale every collision side together so MuJoCo's friction mixing cannot
    # hide variation when only the toy or only the floor is changed.
    default = env.sim.get_default_field("geom_friction")[:, 0]
    env.sim.model.geom_friction[ids, :, 0] = default * scale


def events(profile, seed, play):
    if profile == "off":
        return {}
    return {
        "toy_tangential_contact": EventTermCfg(
            func=tangential_contact,
            mode="startup" if play else "reset",
            params={"profile": profile, "seed": seed, "paired": play},
        )
    }
