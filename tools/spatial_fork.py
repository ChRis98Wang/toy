"""One-way, CPU-only migration from the Mix I reference to Mix K."""
from types import SimpleNamespace

import torch

from forget_me_not.t1 import distill, distill_fade, risk_field, spatial_actor
from forget_me_not.t1.distill_policy import JointStudent
from forget_me_not.t1.distill_protocol import SPATIAL_ACTOR, check_conditioned_mix_i


def _moments(name, param, previous, state):
    """Reuse Adam's clock and only the trained input columns of the motor MLP."""
    result = {}
    for key, tensor in state.items():
        if key == "step":
            result[key] = tensor
            continue
        if tensor.shape != previous:
            raise ValueError(f"Bad source Adam tensor for {name} ({key})")
        if tensor.shape == param.shape:
            result[key] = tensor
            continue
        shared = param.shape[-1] - spatial_actor.NEW_COLUMNS
        if (name != "actor.module.0.weight" or shared <= 0 or tensor.ndim != 2
                or tensor.shape[0] != param.shape[0] or tensor.shape[1] < shared):
            raise ValueError(f"Unexpected Adam tensor for {name} ({key})")
        expanded = tensor.new_zeros(param.shape)
        expanded[:, :shared] = tensor[:, :shared]
        result[key] = expanded
    return result


def _optimizer(model, cfg, saved=None):
    opts = SimpleNamespace(device="cpu", lr=cfg["lr"], terrain_weight=cfg["terrain_weight"],
                           risk_weight=cfg.get("risk_weight", 0.), foothold_weight=cfg["foothold_weight"])
    optimizer, heads = distill._training_modules(model, opts, SimpleNamespace(risk_mix=0.), saved)
    names = {param: name for name, param in model.named_parameters()}
    names.update({param: "auxiliary." + name for name, param in heads.named_parameters()})
    return optimizer, names


def migrate(ck, source):
    """Convert the model once. Never load a positional Adam state across different graphs."""
    cfg = ck["config"]
    check_conditioned_mix_i(cfg)
    if (cfg.get("action_profile") != "conditioned" or "fade_distill" in cfg
            or ck["iteration"] != 1800 or cfg.get("layout_iters") != 25
            or cfg["mixed_schedule"]["end"] != 50000):
        raise ValueError("Mix K expects the original conditioned I at #1800 with 25-iteration layouts")
    old, names = _optimizer(source, cfg, dict(ck))
    by_name = {names[p]: (p.shape, state) for p, state in old.state.items()}
    new_cfg = {k: v for k, v in cfg.items() if k not in (
        "candidate_lock", "candidate_use_risk", "candidate_bce_weight", "candidate_rank_weight")}
    new_cfg.update(mixed_variant="K", action_profile=SPATIAL_ACTOR, fade_distill=distill_fade.SPATIAL_VERSION,
                   risk_field=risk_field.VERSION, risk_map_mode="anchored", field_rank="off")
    distill_fade.validate(new_cfg)
    # Initializers must not depend on other prior loads or the verification process.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["seed"])
        spatial_actor.install(source, ck["frequency"])
    ck.update(config=new_cfg, student=source.state_dict())

    # Use the exact parameter order of a fresh resume, including the auxiliary group.
    new, keys = _optimizer(JointStudent.from_payload(ck), new_cfg)
    for previous, current in zip(old.param_groups, new.param_groups, strict=True):
        current.update({k: v for k, v in previous.items() if k != "params"})
        for param in current["params"]:
            name = keys[param]
            if name in by_name:
                new.state[param] = _moments(name, param, *by_name[name])
    ck["optimizer"] = new.state_dict()
