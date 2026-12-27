"""Stable Mix I schedule, sampled joint KL and optimizer persistence on CPU."""
from copy import deepcopy
import json

import pytest
import torch

from . import distill, distill_ppo, joint_guard, mix_i
from .test_mix_i import _joint_source


def test_stable_schedule_preserves_density_and_dr():
    assert distill.TB_STATES["mixed_phase"] == ("early", "middle", "late", "warmup")
    args = (31517, 25, 50000)
    normal, stable = mix_i.MixI(*args), mix_i.MixI(*args, stable_joint=True)
    for i in range(1, 3002):
        a, b = normal.current(i), stable.current(i)
        assert (a.layout, a.toys, a.heavy, a.full) == (b.layout, b.toys, b.heavy, b.full)
        expected = ("warmup" if i <= 500 else "early" if i <= 1500 else "middle" if i <= 3000 else "late")
        assert b.phase == expected
        if not b.layout_steps:
            teacher, ppo = mix_i.roles(100, b.phase, 42, "cpu")
            assert not (teacher & ppo).any()
            assert (teacher.sum().item(), ppo.sum().item()) == {
                "warmup": (80, 0), "early": (30, 20), "middle": (10, 40), "late": (0, 60)
            }[expected]
        normal.advance(i, {}, {})
        stable.advance(i, {}, {})
    with pytest.raises(ValueError):
        mix_i.MixI(*args, stable.state_dict())
    with pytest.raises(ValueError):
        mix_i.MixI(*args, normal.state_dict(), stable_joint=True)


def test_joint_kl_includes_lift_decision_and_excludes_non_ppo():
    mask = torch.tensor([[False, True, False]])
    mean = torch.zeros(1, 3, 12)
    cfg = distill_ppo.PPOConfig(epochs=1)
    data = dict(action=mean, ppo_mask=mask, ppo_lane=mask, logp=distill_ppo._log_prob(mean, mean, cfg.std) - 1.)

    def replay(*args):
        return dict(mean=mean, point_logp=torch.tensor([[float("nan"), -.5, float("nan")]]))

    kl, clip = joint_guard.measure(None, torch.zeros(3), data, [(slice(None), 1, [])], 1, cfg, replay)
    assert kl == pytest.approx(.14872127)
    assert clip == 1.


def test_backtrack_includes_e_heads_and_restores_adam():
    params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(5)]
    opt = torch.optim.Adam([dict(params=[p]) for p in params], lr=.1)
    for p in params:
        p.grad = torch.ones_like(p)
    metrics = joint_guard.guarded_step(opt, lambda: (float(params[-1].square() * 30.), 0.), .02)
    assert metrics["ppo_backtracks"] > 0 and metrics["ppo_approx_kl_after"] <= .02
    assert all(torch.equal(params[i], params[0]) for i in (2, 3, 4))
    assert params[1].item() == pytest.approx(-.1)
    state = deepcopy(opt.state_dict())
    before = [p.detach().clone() for p in params]
    with pytest.raises(RuntimeError):
        joint_guard.guarded_step(opt, lambda: (1., 0.), .02)
    torch.testing.assert_close(opt.state_dict(), state, rtol=0., atol=0.)
    torch.testing.assert_close(params, before, rtol=0., atol=0.)


@pytest.mark.parametrize("variant", ["E", "F"])
def test_joint_training_resumes_with_guard_and_saved_rate(monkeypatch, tmp_path, variant):
    from . import distill_variant
    monkeypatch.setattr(distill_variant, "VARIANT", variant)
    _, old, out, base, _, _, flags = _joint_source(monkeypatch, tmp_path)
    launch = base + flags + ["--adaptive-mix", "--mix-i", "--init-student", str(old / "latest.pt"),
                             "--stable-joint", "--out", str(out), "--until", "502", "--stop-after", "1"]
    with pytest.raises(SystemExit):
        distill.options(launch + ["--ppo-epochs", "2"])
    distill.train(distill.options(launch), tmp_path)
    latest = out / "latest.pt"
    ck = torch.load(latest, weights_only=True)
    cfg = ck["config"]
    assert cfg["ppo"]["epochs"] == 1 and cfg["stable_joint"] == mix_i.STABLE_JOINT
    ck["iteration"] = ck["mix_g"]["iteration"] = 500
    ck["steps_collected"] = 500 * cfg["num_envs"] * cfg["steps"]
    torch.save(ck, latest)
    resume = base + ["--resume", str(latest), "--preset", distill.SYNC_PRESET]
    with pytest.raises(SystemExit):
        distill.options(resume + ["--stable-joint"])
    distill.train(distill.options(resume + ["--stop-after", "501"]), tmp_path)
    distill.train(distill.options(resume), tmp_path)
    warm, first, last = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert warm["ppo_samples"] == 0 and warm["teacher_probability"] == .8
    for row in (first, last):
        assert row["ppo_samples"] == 9 and row["ppo_epochs"] == 1
        assert row["ppo_approx_kl_before"] < 1.e-4
        assert 0. <= row["ppo_approx_kl_after"] <= cfg["ppo"]["target_kl"]
    assert last["learning_rate"] == pytest.approx(first["joint_lr_factor_next"] * cfg["lr"])
    assert torch.load(latest, weights_only=True)["config"] == cfg


def test_delayed_teacher_targets_if_fading_is_enabled():
    from .distill_fade import teacher_scale
    assert teacher_scale(3000, stable_joint=True) == .5
    assert teacher_scale(6000, stable_joint=True) == .1
    assert teacher_scale(12000, stable_joint=True) == teacher_scale(6000) == 0.
