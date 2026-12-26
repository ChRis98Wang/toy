"""Regression tests for the two opt-in arms and their controls."""
import json
from types import SimpleNamespace

import pytest
import torch

from tools import fork_risk_map as fork
from . import distill, distill_fade, distill_loss, distill_ppo
from .distill_policy import JointController
from .mix_i import MixI
from .test_fork_risk_map import _source
from .test_mix_i import JointRollout


def test_fade_is_absolute_not_a_new_control_curriculum():
    scale = distill_fade.teacher_scale
    assert [scale(i) for i in [1, 500, 1500, 1800, 2400, 3000, 6000, 50000]] == pytest.approx(
        [1., 1., .5, .42, .26, .1, 0., 0.])
    prior = float("inf")
    for t in range(50001):
        assert 0. <= scale(t) <= prior
        prior = scale(t)
    for t in [-1, 1.5, True]:
        with pytest.raises(ValueError):
            scale(t)
    schedule = MixI(31517, 25, 50000)
    for i in range(1, 6001):
        active = schedule.current(i)
        assert active.beta == (.30 if i <= 500 else .10 if i <= 1500 else 0.)
        assert (active.full, active.heavy) == ((1., 1.) if (i - 1) // 300 % 2 else (.75, .70))
        schedule.advance(i, {}, {})


@pytest.mark.parametrize("single", [True, False])
def test_same_start_and_pinned_fade_continuation(tmp_path, monkeypatch, single):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    src = _source(tmp_path, "F")
    old = distill.digest(src)
    kwargs = dict(map_mode="legacy" if single else "anchored", single_lock=single)
    ref, new = tmp_path / "reference", tmp_path / "treatment"
    fork.fork(src, ref, **kwargs)
    cmd = fork.fork(src, new, **kwargs, fade_distill=True, extra_iters=600)
    assert distill.digest(src) == old
    path = new / "latest.pt"
    provenance = json.loads((new / "provenance.json").read_text())
    assert provenance["fade_distill"] == distill_fade.VERSION
    assert provenance["source_sha256"] == old
    before, after = [torch.load(d / "latest.pt", weights_only=True) for d in (ref, new)]
    assert after["config"].pop("fade_distill") == distill_fade.VERSION
    for key in ("student", "auxiliary", "optimizer"):
        torch.testing.assert_close(after.pop(key), before.pop(key), rtol=0., atol=0.)
    assert after == before
    args = distill.options(["--toy-root", str(tmp_path), *cmd[3:]])
    assert args.profile_every == 53 and not args.dense_odometry
    manual = distill.options(["--toy-root", str(tmp_path), *cmd[3:], "--dense-odometry", "--profile-every", "0"])
    assert manual.profile_every == 0 and manual.dense_odometry
    actor, ck = distill.read_student(path)
    distill._adaptive_schedule(args, ck, actor)
    objective, ppo = distill._objectives(args, ck["config"])
    assert objective["fade_distill"] == distill_fade.VERSION and ppo.weight > 0.
    assert args.vision_dr == "v25" and args.progressive_dr
    policy = JointController.from_checkpoint(path).policy
    assert policy.action_profile == ("single_lock" if single else "conditioned")
    assert policy.risk_field.map_mode == kwargs["map_mode"]
    digest = distill.digest(path)
    fork.fork(path, tmp_path / "next", **kwargs, fade_distill=True, source_sha256=digest)
    assert digest == distill.digest(tmp_path / "next/latest.pt")
    with pytest.raises(ValueError, match="Preserve the fade"):
        fork.fork(path, tmp_path / "bad", **kwargs, source_sha256=digest)
    for key, value in [("vision_dr", "none"), ("progressive_dr", False), ("dr_profile", "weak"),
                       ("fade_distill", "old"), ("field_rank", "off"), ("mixed_variant", "E")]:
        with pytest.raises(ValueError):
            distill_fade.validate(dict(ck["config"], **{key: value}))


@pytest.mark.parametrize("mode", ["legacy", "anchored-no-rank"])
def test_invalid_migration_creates_no_run(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    src = _source(tmp_path, "F")
    with pytest.raises(ValueError):
        fork.fork(src, tmp_path / "bad", map_mode=mode, fade_distill=True)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("single", [True, False])
def test_full_ppo_update_after_exit_is_independent_of_teacher_targets(tmp_path, monkeypatch, single):
    """Same observations, PPO draws and physics. Move only teacher commands and plan."""
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    torch.manual_seed(128)
    src = _source(tmp_path, "F")
    fork.fork(src, tmp_path / "t", single_lock=single, fade_distill=True)
    path = tmp_path / "t/latest.pt"
    model, ck = distill.read_student(path)
    cfg = ck["config"]
    ppo = distill_ppo.PPOConfig(epochs=1)
    stream = JointRollout(None, None, model.eval(), 7, "v25", ppo=ppo)
    stream.set_mix_i(SimpleNamespace(phase="late"), 7)
    initial, b, _ = stream.collect(9, 0, 0., False)
    b.update(adaptive_distill=b["valid"], student_landing_valid=torch.ones_like(b["swing"]),
             student_landing_error_world=torch.full_like(b["landing_error_world"], .03),
             candidate_visible=torch.ones_like(b["candidate_clear"], dtype=torch.int8),
             candidate_near_goal=torch.ones_like(b["swing"]))
    # Force different candidate-rank targets in addition to the angle perturbation.
    other = dict(b, teacher=b["teacher"] + .12, foothold_delta=b["foothold_delta"] + .05,
                 candidate_goal=b["candidate_goal"] + .02, landing_error_world=b["landing_error_world"] - .1)

    def update(batch, scale):
        student, saved = distill.read_student(path)
        opts = SimpleNamespace(device="cpu", lr=cfg["lr"], terrain_weight=.02, risk_weight=0., foothold_weight=.01)
        optimizer, heads = distill._training_modules(student, opts, SimpleNamespace(risk_mix=0.), saved)
        result = distill_loss.update_student(
            student, optimizer, initial, batch, 2, heads=heads, swing_weight=2., delta_weight=.3,
            ppo=ppo, precision_distill=True, imitation_scale=scale)
        assert result["student_updates"] == 1 and result["ppo_samples"] > 0
        assert result["risk_field_loss"] > 0 and result["landing_plan_loss"] > 0
        return student.state_dict(), result, heads.foothold[0].weight.grad

    ended, stats, plan_grad = update(b, 0.)
    moved, different, _ = update(other, 0.)
    assert stats["joint_loss"] != different["joint_loss"] and stats["loss"] == different["loss"]
    torch.testing.assert_close(ended, moved, rtol=0., atol=0.)
    assert plan_grad is None
    _, partial, grad = update(b, .42)
    _, full, _ = update(b, 1.)
    assert grad is not None and grad.norm() > 0.
    assert partial["loss"] == pytest.approx(.42 * full["loss"] + .58 * stats["loss"], rel=2.e-5)
    assert partial["landing_plan_loss"] == stats["landing_plan_loss"]
    assert full["loss"] > partial["loss"] > stats["loss"]


def test_reject_fade_without_self_labels():
    batch = {"valid": torch.ones(3, 1, dtype=torch.bool)}
    for scale in [0., .4, -1., 1.1, float("nan")]:
        with pytest.raises(ValueError, match="imitation"):
            distill_loss.update_student(None, None, None, batch, imitation_scale=scale)
