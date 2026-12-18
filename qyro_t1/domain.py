"""mjlab reset events for the T1 dynamics and toy contact profiles."""

import random

import torch
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields

from t1.domain import PROFILES, sub_seed
from t1.dynamics import DEPLOY_FIELDS, MODEL_FIELDS, DeployDynamics, EpisodeDynamics
from t1.feedback import Feedback
from t1.robot import ACTUATED_INDICES


@requires_model_fields(*DEPLOY_FIELDS, recompute=RecomputeLevel.set_const)
def deploy_dynamics(env, env_ids, *, seed, paired):
    legs = env.action_manager.get_term("legs")
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    if legs.dynamics is None:
        legs.dynamics = DeployDynamics(
            env.sim, seed=seed, paired=paired, episode_ticks=env.max_episode_length * env.cfg.decimation
        )
        home = legs.initial[7:][list(ACTUATED_INDICES)]
        legs.feedback = Feedback(home, env.num_envs, env.device, seed, paired)
    legs.dynamics.reset(ids)
    legs.feedback.reset(ids, legs.dynamics.intensity)


@requires_model_fields(*MODEL_FIELDS, recompute=RecomputeLevel.set_const)
def episode_dynamics(env, env_ids, *, seed, paired):
    legs = env.action_manager.get_term("legs")
    if legs.dynamics is None:
        legs.dynamics = EpisodeDynamics(
            env.sim, seed=seed, paired=paired, episode_ticks=env.max_episode_length * env.cfg.decimation
        )
    legs.dynamics.reset(env_ids)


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
    if profile in ("dynamics", "deploy"):
        return {
            "t1_dynamics": EventTermCfg(
                func=deploy_dynamics if profile == "deploy" else episode_dynamics,
                mode="reset", params={"seed": seed, "paired": play}
            )
        }
    return {
        "toy_tangential_contact": EventTermCfg(
            func=tangential_contact,
            mode="startup" if play else "reset",
            params={"profile": profile, "seed": seed, "paired": play},
        )
    }
