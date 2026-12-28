"""Reproduce the K KL guard on a synthetic CPU scene with the production updater.

Run from the repository root with pytest and the student dependencies installed.
Five lanes, 128 ticks, three PPO lanes. The model uses paper widths, initialized
risk columns and a simulated sensor/teacher fixture, with repeated 180 N peaks.
This isolates the update, not navigation quality or deployed sensor behavior.
"""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "student"), str(root)]

from forget_me_not.t1 import distill, distill_loss, distill_ppo, test_k_rollout
from forget_me_not.t1.distill_fade import teacher_scale
from forget_me_not.t1.packed import packed_replay
from forget_me_not.t1.distill_protocol import K_INPUTS


def collect(mode, *, motion=False):
    cfg = distill_ppo.PPOConfig(std=.02, epochs=2)
    factory = test_k_rollout.JointStudent
    stream = test_k_rollout.distill_rollout.Stream
    original = stream.collect

    def model(**kwargs):
        torch.manual_seed(27)
        return factory(profile="paper", **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(test_k_rollout, "JointStudent", model)
        patch.setattr(distill_ppo, "PPOConfig", lambda **kwargs: cfg)
        patch.setattr(stream, "stable_k", True, raising=False)
        patch.setattr(stream, "collect", lambda self, n, *args: original(self, 128, *args))
        sensors = test_k_rollout.geometry.__wrapped__(patch)
        request = SimpleNamespace(param=mode, motion_k=motion)
        net, _, init, batch, _ = test_k_rollout.collected.__wrapped__(sensors, patch, request)
    batch["adaptive_distill"] = batch["valid"]
    net.train()
    net.critic.requires_grad_(True)
    return net, init, batch, cfg


def compare(mode, *, motion=False):
    from tools.mix_k_six import GRADIENT_ARMS
    inputs = "full" if mode in GRADIENT_ARMS else mode
    source, init, batch, cfg = collect(inputs, motion=motion)
    if motion and mode in GRADIENT_ARMS:
        source.spatial_actor.motion.risk_grad_mode = mode
    issued = batch.pop("issued_mean")
    mask = distill_ppo.policy_mask(batch)
    assert int(mask.sum()) == 384
    for lr in ((3.e-5,) if motion else (1.e-5, 5.e-5)):
        for stable in ((True,) if motion else (False, True)):
            net = deepcopy(source)
            torch.manual_seed(278)
            opts = SimpleNamespace(device="cpu", lr=lr, terrain_weight=.02, risk_weight=0., foothold_weight=.01)
            optimizer, heads = distill._training_modules(net, opts, SimpleNamespace(risk_mix=0.))
            metrics = distill_loss.update_student(
                net, optimizer, init, dict(batch, issued_mean=issued) if stable else batch, 5, heads=heads,
                swing_weight=2., delta_weight=.3, ppo=replace(cfg, epochs=1) if stable else cfg,
                precision_distill=True, imitation_scale=.6 if motion else teacher_scale(2000),
                early_warning=True, stable_k=stable, motion_k=motion, audit_history=motion)
            with torch.no_grad():
                # Recheck with the full replay path, including the field decoder.
                mean = packed_replay(net, init, batch)["mean"]
                exact = float(.5 * ((mean - issued)[mask] / cfg.std).square().sum(-1).mean())
            if stable:
                assert abs(exact - metrics["ppo_exact_kl_after"]) < 1.e-6 and exact <= cfg.target_kl
            keys = ("ppo_epochs", "ppo_kl_stop", "ppo_approx_kl", "ppo_exact_kl_before",
                    "ppo_exact_kl_after", "ppo_kl_proposed", "ppo_backtracks", "ppo_step_scale")
            if motion:
                assert metrics["ppo_rebuilt_kl_after"] <= cfg.target_kl
                keys += tuple(k for k in metrics if k.startswith(("action_probe_", "probe_")) or
                              (k.startswith("action_") and k.endswith("_mae_rad")))
                keys += ("temporal_control_projection", "field_control_projection", "risk_control_projection",
                         "risk_control_norm_ratio", "risk_control_cosine")
                keys += ("actor_lr_effective", "odo_lr_effective", "ppo_odo_step_scale",
                         "risk_lr_effective", "ppo_rebuilt_kl_before", "ppo_rebuilt_kl_after")
            yield dict(mode=mode, lr=lr, stable=stable, verified_exact_kl=exact,
                       **({"motion_k": True} if motion else {}),
                       **{key: metrics[key] for key in keys if key in metrics})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-k", action="store_true", help="Audit K-Motion and the two gradient controls")
    motion = parser.parse_args().motion_k
    torch.set_num_threads(1)
    modes = ((*K_INPUTS, "isolated", "partial")
             if motion else ("wheel-risk", "map-concat", "full"))
    for name in modes:
        for record in compare(name, motion=motion):
            print(json.dumps(record, allow_nan=False), flush=True)
