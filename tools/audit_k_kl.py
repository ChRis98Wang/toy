"""Reproduce the K KL guard on a synthetic CPU scene with the production updater.

Run from the repository root with pytest and the student dependencies installed.
Five lanes, 128 ticks, three PPO lanes. The model uses paper widths, initialized
risk columns and a simulated sensor/teacher fixture, with repeated 180 N peaks.
This isolates the update, not navigation quality or deployed sensor behavior.
"""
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


def collect(mode):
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
        net, _, init, batch, _ = test_k_rollout.collected.__wrapped__(sensors, patch, SimpleNamespace(param=mode))
    batch["adaptive_distill"] = batch["valid"]
    net.train()
    net.critic.requires_grad_(True)
    return net, init, batch, cfg


def compare(mode):
    source, init, batch, cfg = collect(mode)
    issued = batch.pop("issued_mean")
    mask = distill_ppo.policy_mask(batch)
    assert int(mask.sum()) == 384
    for lr in (1.e-5, 5.e-5):
        for stable in (False, True):
            net = deepcopy(source)
            torch.manual_seed(278)
            opts = SimpleNamespace(device="cpu", lr=lr, terrain_weight=.02, risk_weight=0., foothold_weight=.01)
            optimizer, heads = distill._training_modules(net, opts, SimpleNamespace(risk_mix=0.))
            metrics = distill_loss.update_student(
                net, optimizer, init, dict(batch, issued_mean=issued) if stable else batch, 5, heads=heads,
                swing_weight=2., delta_weight=.3, ppo=replace(cfg, epochs=1) if stable else cfg,
                precision_distill=True, imitation_scale=teacher_scale(2000), early_warning=True, stable_k=stable)
            with torch.no_grad():
                # Recheck with the full replay path, including the field decoder.
                mean = packed_replay(net, init, batch)["mean"]
                exact = float(.5 * ((mean - issued)[mask] / cfg.std).square().sum(-1).mean())
            if stable:
                assert abs(exact - metrics["ppo_exact_kl_after"]) < 1.e-6 and exact <= cfg.target_kl
            keys = ("ppo_epochs", "ppo_kl_stop", "ppo_approx_kl", "ppo_exact_kl_before",
                    "ppo_exact_kl_after", "ppo_kl_proposed", "ppo_backtracks", "ppo_step_scale")
            yield dict(mode=mode, lr=lr, stable=stable, verified_exact_kl=exact,
                       **{key: metrics[key] for key in keys if key in metrics})


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in ("wheel-risk", "map-concat", "full"):
        for record in compare(name):
            print(json.dumps(record, allow_nan=False), flush=True)
