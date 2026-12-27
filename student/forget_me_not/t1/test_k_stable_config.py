"""CPU checks for opt-in K training and the six-card command contract."""
import json

import pytest
import torch

from tools import mix_k_six as six

from . import distill, distill_fade, distill_ppo, lead_warning, mix_i
from .test_k_six import study as study
from .test_mix_i import JointRollout, _joint_fixture


def test_stable_k_changes_control_shares_without_resampling_layouts_or_dr():
    params = (31517, 25, 50000)
    with pytest.raises(ValueError):
        mix_i.MixI(*params, stable_k=True)
    legacy = mix_i.MixI(*params, k_scratch=True)
    stable = mix_i.MixI(*params, k_scratch=True, stable_k=True)
    for i in range(1, 3002):
        a, b = legacy.current(i), stable.current(i)
        assert (a.layout, a.layout_steps, a.toys, a.full, a.heavy) == (
            b.layout, b.layout_steps, b.toys, b.full, b.heavy)
        assert (b.full, b.heavy) in ((.75, .70), (1., 1.))
        phase = "warmup" if i <= 500 else "early" if i <= 1500 else "middle" if i <= 3000 else "late"
        assert b.phase == phase
        legacy.advance(i, {}, {})
        result = stable.advance(i, {}, {})
        assert (b.beta, result["mix_i_greedy_target"], result["mix_i_ppo_target"]) == mix_i.SHARES[phase]
        if i in (500, 1500, 3000):
            stable = mix_i.MixI(*params, stable.state_dict(), k_scratch=True, stable_k=True)
            with pytest.raises(ValueError):
                mix_i.MixI(*params, stable.state_dict(), k_scratch=True)
            with pytest.raises(ValueError):
                mix_i.MixI(*params, legacy.state_dict(), k_scratch=True, stable_k=True)


@pytest.mark.parametrize("flags", [
    ["--teacher", "t.pt", "--fresh-mix"],
    ["--resume", "old-k.pt"],
    ["--teacher", "t.pt", "--fresh-k", "full", "--ppo-epochs", "2"],
])
def test_stable_k_rejects_other_training_modes_and_epoch_overrides(flags):
    with pytest.raises(SystemExit):
        distill.options(["--toy-root", ".", "--stable-k", *flags])


def test_stable_six_card_launch_is_opt_in(study):
    argv, out, calls = study
    modes = ("wheel-risk", "map-concat", "concat", "memory", "pure", "full")
    flags = [*argv, "--variants", ",".join(modes), "--stable-k"]
    six.main(flags)
    assert not calls and not out.exists()
    six.main([*flags, "--run"])
    for mode, (command, _) in zip(modes, calls, strict=True):
        opts = distill.options(command[3:])
        assert opts.fresh_k == mode and opts.stable_k and opts.early_warning
        assert opts.vision_dr == "v25" and opts.progressive_dr
        assert not (opts.resume or opts.init_student or opts.ppo_from)
        assert distill._objectives(opts, {})[1].epochs == 1


def _record_issued_means(monkeypatch):
    # The legacy CPU fixture omits Stream's pre-noise means. Capture the
    # actual issued policy of the synthetic rollout, never its PPO replay.
    sample, collect = distill_ppo.sample_action, JointRollout.collect
    means = []

    def record(mean, *args):
        means.append(mean.detach().clone())
        return sample(mean, *args)

    def with_means(self, *args):
        assert self.stable_k
        means.clear()
        initial, batch, scores = collect(self, *args)
        batch["issued_mean"] = torch.stack(means)
        return initial, batch, scores

    monkeypatch.setattr(distill_ppo, "sample_action", record)
    monkeypatch.setattr(JointRollout, "collect", with_means)


@pytest.mark.parametrize("stable", [False, True])
def test_stable_k_resume_inherits_schedule_and_objective(tmp_path, monkeypatch, stable):
    teacher = _joint_fixture(monkeypatch, tmp_path)
    if stable:
        _record_issued_means(monkeypatch)
    out = tmp_path / "student"
    out.mkdir()
    latest = out / "latest.pt"
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard",
            "--profile", "small", "--num-envs", "3", "--batch-envs", "2"]
    flag = "--stable-k" if stable else "--early-warning"
    boundary = 500 if stable else 250
    args = distill.options([*base, "--teacher", str(teacher), "--fresh-k", "lead", flag,
                            "--out", str(out), "--until", str(boundary + 1), "--stop-after", "1"])
    assert args.early_warning and args.stable_k is stable
    distill.train(args, tmp_path)
    ck = torch.load(latest, weights_only=True)
    cfg = ck["config"]
    assert cfg["early_warning"] == lead_warning.VERSION
    assert cfg["ppo"]["epochs"] == (1 if stable else 2)
    if stable:
        assert cfg["stable_k"] == mix_i.STABLE_K
        assert cfg["k_clean_warning"] == lead_warning.CLEAN_VERSION
        for changes in ({"stable_k": "unknown"}, {"k_clean_warning": "unknown"}, {"early_warning": None},
                        {"ppo": dict(cfg["ppo"], epochs=2)}, {"ppo": dict(cfg["ppo"], target_kl=0.)}):
            with pytest.raises(ValueError, match="Stable K"):
                distill_fade.validate(dict(cfg, **changes))
    else:
        assert "stable_k" not in cfg and "k_clean_warning" not in cfg

    # Skip the middle of warm-up, keeping the real model and optimizer.
    ck["iteration"] = ck["mix_g"]["iteration"] = boundary - 1
    ck["steps_collected"] = (boundary - 1) * cfg["num_envs"] * cfg["steps"]
    torch.save(ck, latest)
    resume = [*base, "--preset", distill.SYNC_PRESET, "--fast-distill", "--resume", str(latest)]
    distill.train(distill.options([*resume, "--stop-after", str(boundary)]), tmp_path)
    distill.train(distill.options(resume), tmp_path)
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [(r["iteration"], r["mixed_phase"], r["ppo_samples"]) for r in rows] == [
        (1, "warmup", 0), (boundary, "warmup", 0), (boundary + 1, "early", 9)]
    assert all(r["lead80_loss"] > 0 for r in rows)
    resumed = torch.load(latest, weights_only=True)
    assert resumed["config"] == cfg
    if stable:
        assert all(r["stable_k"] == mix_i.STABLE_K and r["k_clean_warning"] == lead_warning.CLEAN_VERSION
                   for r in rows)
        first = rows[-1]
        assert first["ppo_epochs"] == 1 and not first["ppo_kl_stop"]
        assert 0. <= first["ppo_exact_kl_before"] <= 1.e-4
        assert 0. <= first["ppo_exact_kl_after"] <= cfg["ppo"]["target_kl"]
        groups = resumed["optimizer"]["param_groups"]
        assert groups[0]["k_lr_factor"] == groups[2]["k_lr_factor"] == first["k_lr_factor_next"]
    else:
        assert all("stable_k" not in r and "k_clean_warning" not in r for r in rows)
        assert "ppo_exact_kl_after" not in rows[-1]


def test_stable_teacher_keeps_labeling_after_demonstrations_end():
    for step, expected in [(1, 1.), (1000, 1.), (2000, .75), (3000, .5),
                           (4500, .3), (6000, .1), (12000, 0.), (50000, 0.)]:
        assert distill_fade.teacher_scale(step, stable_k=True) == pytest.approx(expected)
    assert 0 < distill_fade.teacher_scale(3001, stable_k=True) < .5
    assert distill_fade.teacher_scale(6000) == 0.
