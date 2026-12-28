"""The standalone H/Memory M format from 7adde67 can run a teacher-free PPO update."""
from pathlib import Path

import pytest
import torch

from . import distill, distill_navigation, distill_ppo, legacy_m, rl_finetune, test_distill_d_replay
from .distill_loss import update_student
from .distill_policy import FORMAT, JointController, JointStudent
from .distill_protocol import prepare_actions, protocol_config
from .future_risk import probabilities
from .mix_i import PointPolicy
from .packed import packed_replay


def _source(root):
    model = JointStudent("m", sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
    cfg = dict(gait="trot-precision", teacher_speed=1., contact_cone="elliptic", sync_read=True,
               vision_dr="v25", dr_profile="deploy", vision_geometry={"renderer": "warp_toy_mesh"},
               task=distill.TASK, robot_sha256=distill.digest(root / "assets/t1.xml"), num_envs=3,
               student_navigation_dr=distill_navigation.describe(True), initial_depth_history="stationary_timestamped",
               terrain_weight=.02, risk_weight=0., foothold_weight=.01,
               preset="trot-precision-sync", profile="m", mixed_variant="H", adaptive_distill="adaptive_v2",
               foot_memory="tof_support_v1", future_risk="sole_peak_2_6_v1", sole_reader="sole_read_16_16_v1",
               near_risk_steps=2, future_risk_steps=6, **protocol_config("H", {}, False))
    prepare_actions(model, cfg, 3.2)
    with torch.no_grad():
        model.future_risk.correct[-1].weight.normal_(0., .3)
        model.candidates.mapper[-1].weight.normal_(0., .1)
    return dict(format=FORMAT, config=cfg, profile="m", frequency=3.2, iteration=1000, student=model.state_dict())


def test_m_checkpoint_replay_and_ppo(tmp_path):
    torch.manual_seed(124)
    root = Path(__file__).resolve().parents[3]
    ck = _source(root)
    path = tmp_path / "student.pt"
    torch.save(ck, path)
    model, saved = distill.read_student(path)
    assert JointController.from_checkpoint(path).policy.profile == "m"
    assert (model.actor.num_layers, model.actor.layers[0].num_heads, model.actor.d_model) == (4, 6, 192)
    assert (model.actor.recent_length, model.actor.long_term_length) == (16, 16)
    assert model.actor.module_config_dict.txl_retention_half_life == 8
    with pytest.raises(ValueError, match="M sole"):
        JointStudent.from_payload(dict(ck, config=dict(ck["config"], near_risk_steps=3)))

    fixture = test_distill_d_replay.FootMemoryReplayTest()
    fixture.setUp()
    n = 45
    b = {k: v[torch.arange(n) % len(v)].clone() for k, v in fixture.batch.items()}
    b["fresh"][:] = True
    b["fresh"][1::3, 1] = False
    b["fresh"][::2, 2] = False
    b["depth_age_s"].fill_(.06)
    b["done"].zero_()
    b["done"][39, 2] = True
    b["depth"] += torch.rand_like(b["depth"]) * .02
    args = rl_finetune.options([str(path), "--toy-root", str(root), "--device", "cpu",
                                "--out", str(tmp_path / "rl"), "--lr", "1e-6"])
    spec, ppo = rl_finetune.configure(args, model, saved)
    assert spec["experiment"] == "Memory-M" and args.packet_dr
    optimizer, heads, risk = rl_finetune.modules(model, saved, args)
    assert risk is None and heads.support is not None
    lanes = torch.tensor([True, True, False])
    initial = model.initial(3)
    state = initial.clone()
    rng = torch.Generator().manual_seed(17)
    rows, near, far = [], [], []
    with torch.no_grad():
        for t, end in enumerate(b["done"]):
            obs = {k: v[t] for k, v in b.items() if k != "done"}
            selection = PointPolicy(lanes=lanes, rng=rng, record_distribution=True)
            mean, state, choice = model.sample_inplace(obs, state, obs["fresh"].nonzero().flatten(),
                                                       selection=selection)
            action, logp = distill_ppo.sample_action(mean, ppo.std, rng)
            row = dict(choice=choice, issued_mean=mean, action=torch.where(lanes[:, None], action, mean),
                       logp=logp + selection.logp, foot_read=model.foot_memory.cached(state).clone())
            selection.record(row)
            rows.append(row)
            near.append(model.sole_near_probabilities(state).clone())
            far.append(model.risk_probabilities(state).clone())
            state[end] = 0.
    b.update({k: torch.stack([row[k] for row in rows]) for k in rows[0]})
    assert b["choice"][:, 0].sum() > 16
    out = packed_replay(model, initial, b)
    torch.testing.assert_close(out["mean"], b["issued_mean"], atol=1.e-5, rtol=1.e-4)
    torch.testing.assert_close(probabilities(out["future_logits"]), torch.stack(far))
    torch.testing.assert_close(legacy_m.near_probabilities(out["timing_logits"]), torch.stack(near))
    assert torch.autograd.grad(out["mean"].sum(), model.future_risk.predict[-1].weight, allow_unused=True)[0] is None

    b.update(terrain_target=torch.zeros(n, 3, 324), leg_toy_peak_n=torch.zeros(n, 3, 4),
             candidate_clear=torch.ones(n, 3, 4, 49, dtype=torch.bool),
             motion=torch.zeros(n, 3, 3), reward=torch.rand(n, 3), bootstrap=torch.zeros(3),
             valid=torch.ones_like(b["done"]), takeover=torch.zeros_like(b["done"]))
    b["leg_toy_peak_n"][10, 0, 3] = 75.
    metrics = update_student(model, optimizer, initial, b, batch_envs=2, heads=heads,
                             ppo=ppo, imitation_scale=0., rl_only=True)
    assert metrics["ppo_samples"] == 2 * n and metrics["student_updates"] == 1
    assert metrics["ppo_exact_kl_after"] <= ppo.target_kl
    assert metrics["timing_risk_loss"] > 0. and metrics["near_hard_rate"] > 0.
    assert model.future_risk.predict[-1].weight.grad[2:].abs().sum() > 0.
    assert model.sync_reader.local.weight.grad.abs().sum() > 0.
    assert heads.support.weight.grad.abs().sum() > 0.
    assert not any(p.requires_grad or p.grad is not None for p in heads.foothold.parameters())
    args.out.mkdir()
    rl_finetune.checkpoint(args.out, model, saved, spec, 1, optimizer, heads, risk)
    assert JointController.from_checkpoint(args.out / "student.pt").policy.profile == "m"
