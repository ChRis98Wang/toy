"""Verify native map training forks on the CPU, including a bounded PPO update."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tools import fork_risk_map as fork
from . import distill, distill_teacher, distill_variant, gait, risk_field
from .distill_policy import JointController, JointStudent, student_observation
from .test_footprint_tof import _scene
from .test_fork_risk_map import _source
from .test_mix_i import JointRollout


@pytest.mark.parametrize("variant", ["E", "F"])
def test_same_start_and_pinned_continuations(tmp_path, monkeypatch, variant):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    src = _source(tmp_path, variant)
    start = distill.digest(src)
    original = torch.load(src, weights_only=True)
    depth, gravity, _ = _scene(block=(.84, .16, .05))
    for mode in ("legacy", "anchored", "anchored-no-rank"):
        folder = tmp_path / mode
        fork.fork(src, folder, map_mode=mode, extra_iters=25, source_sha256=start)
        latest = folder / "latest.pt"
        pinned = distill.digest(latest)
        info = json.loads((folder / "provenance.json").read_text())
        assert info["source_sha256"] == start and info["fork_sha256"] == pinned
        assert info["source_mode"] == "legacy" and info["risk_map_mode"] == mode
        ck = torch.load(latest, weights_only=True)
        ranked = mode != "anchored-no-rank"
        assert info["field_rank"] == ck["config"]["field_rank"] == ("swept_v1" if ranked else "off")
        policy = JointStudent.from_payload(ck)
        assert policy.risk_field.map_mode == ("legacy" if mode == "legacy" else "anchored")
        assert (policy.risk_field.sweep is not None) == ranked
        assert policy.risk_field.control_mode == "future" and policy.future_risk.field_predict is not None
        assert policy.future_risk.enabled and policy.candidates.use_risk and not policy.candidates.ablate
        assert (policy.plan_action is not None) == (variant == "E")
        for k in ("optimizer", "auxiliary"):
            torch.testing.assert_close(ck[k], original[k], rtol=0, atol=0)
        for k in ("mix_g", "steps_collected"):
            assert ck[k] == original[k]
        expected = original["student"].copy()
        if not ranked:
            expected.pop("risk_field.sweep.offsets")
        torch.testing.assert_close(ck["student"], expected, rtol=0, atol=0)

        # The checkpoint alone must implement the same first action as the
        # independent evaluation intervention. Do not pass overrides to policy.
        reference = JointStudent.from_payload(original).eval()
        distill._eval_risk_map(reference, mode)
        obs = student_observation(torch.zeros(1, 3), gravity[None], policy.home[None],
                                  torch.zeros(1, 12), policy.home[None], torch.zeros(1))
        args = (obs, torch.zeros(1, 5), depth[None], torch.ones(1, dtype=torch.bool))
        with torch.no_grad():
            actual, state, aux = policy.eval().act(*args, policy.initial(1), depth_age_s=torch.zeros(1))
            wanted, ref_state, _ = reference.act(*args, reference.initial(1), depth_age_s=torch.zeros(1))
        assert ("field_cost" in aux) == ranked and "field_features" in aux and "risk_windows" in aux
        torch.testing.assert_close((actual, state), (wanted, ref_state), rtol=0, atol=0)

        second = tmp_path / (mode + "-next")
        fork.fork(latest, second, map_mode=mode, extra_iters=50, source_sha256=pinned)
        assert distill.digest(second / "latest.pt") == pinned
        assert json.loads((second / "provenance.json").read_text())["source_mode"] == mode
        if mode != "legacy":
            with pytest.raises(ValueError, match="legacy"):
                fork.fork(latest, tmp_path / "unpinned", map_mode=mode)
            for other in set(fork.MODES) - {mode}:
                with pytest.raises(ValueError, match="legacy"):
                    fork.fork(latest, tmp_path / "switched", map_mode=other, source_sha256=pinned)
            with pytest.raises(ValueError, match="Source SHA256"):
                fork.fork(latest, tmp_path / "wrong", map_mode=mode, source_sha256=start)
    assert distill.digest(src) == start


class _SyntheticRollout(JointRollout):
    """Adapt the original synthetic sampler, which indexes swept costs unconditionally."""

    def collect(self, *args):
        field = self.model.risk_field
        if field is None or field.sweep is not None:
            return super().collect(*args)
        act = self.model.act
        unused = torch.zeros(3, 4, 49, dtype=torch.uint8)

        def sample(*a, **kw):
            mean, state, aux = act(*a, **kw)
            assert "field_cost" not in aux and "field_features" in aux
            return mean, state, dict(aux, field_cost=unused)

        with patch.object(self.model, "act", sample), patch.object(field, "_last_cost", unused, create=True):
            initial, batch, stats = super().collect(*args)
        # No placeholder reaches packed replay, PPO or the actor.
        del batch["field_cost"]
        return initial, batch, stats


@pytest.mark.parametrize("variant", ["E", "F"])
def test_unranked_resume_keeps_training_field_and_exports_native_policy(tmp_path, monkeypatch, variant):
    monkeypatch.setattr(fork, "ROOT", tmp_path)
    monkeypatch.setattr(distill_variant, "VARIANT", variant)
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/t1.xml").write_bytes(b"robot")
    source = tmp_path / "teacher.pt"
    source.write_bytes(b"teacher")
    teacher = SimpleNamespace(sha256=distill.digest(source), settings=dict(gait="trot-precision", duty=.6, speed=1.),
                              teacher_speed=1., frequency=3.2, risk_mix=0., toys=80, adaptive_speed=True,
                              iteration=22408, fan_fov_deg=112, finish_lead_m=.15, toy_shapes="rich")
    lo, hi = torch.tensor(gait.LIMITS.T).float()
    env = SimpleNamespace(legs=SimpleNamespace(lo=lo.flatten(), hi=hi.flatten()),
                          sim=SimpleNamespace(ticks=0, replays=0), step_dt=.02, max_episode_length=900,
                          resident_mix=True, begin_rollout=lambda _: None, fault_stats=dict)
    monkeypatch.setitem(sys.modules, __package__ + ".distill_env", SimpleNamespace(scene=lambda *a, **k: env))
    monkeypatch.setitem(sys.modules, __package__ + ".distill_rollout", SimpleNamespace(Stream=_SyntheticRollout))
    monkeypatch.setattr(distill_teacher, "load_teacher", lambda *a, **kw: teacher)
    monkeypatch.setattr(distill, "_close", lambda _: None)
    base, joint = tmp_path / "base", tmp_path / "joint"
    base.mkdir()
    joint.mkdir()
    options = ["--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard"]
    common = [*options, "--layout-iters", "1", "--fast-distill", "--num-envs", "3", "--batch-envs", "2"]
    distill.train(distill.options([*common, "--fresh-mix", "--profile", "small", "--variant", variant,
                                   "--out", str(base), "--teacher", str(source), "--until", "1"]), tmp_path)
    distill.train(distill.options([*common, "--risk-field", "--wide-risk", "--adaptive-mix", "--mix-i",
                                   "--init-student", str(base / "latest.pt"), "--out", str(joint),
                                   "--until", "4", "--stop-after", "2"]), tmp_path)
    latest = joint / "latest.pt"
    ck = torch.load(latest, weights_only=True)
    del ck["config"]["risk_map_mode"]
    ck["config"]["risk_field"] = risk_field.LEGACY_VERSION
    torch.save(ck, latest)
    for step in (3, 4):
        out = tmp_path / f"stage-{step}"
        cmd = fork.fork(latest, out, batch_envs=2, map_mode="anchored-no-rank", extra_iters=1,
                        source_sha256=distill.digest(latest))
        before = torch.load(out / "latest.pt", weights_only=True)
        distill.train(distill.options([*options, *cmd[3:]]), tmp_path)
        latest = out / "latest.pt"
        row = json.loads((out / "metrics.jsonl").read_text())
        assert row["iteration"] == step and row["student_updates"] > 0 and row["ppo_samples"] > 0
        assert row["field_rank"] == "off" and row["risk_map_mode"] == "anchored"
        assert row["risk_field_loss"] > 0
        model = JointController.from_checkpoint(out / "student.pt").policy
        assert (model.plan_action is not None) == (variant == "E")
        assert model.risk_field.sweep is None and model.risk_field.map_mode == "anchored"
        assert not torch.equal(before["student"]["risk_field.out.bias"], model.risk_field.out.bias)
        assert model.future_risk.field_correct is not None and model.future_risk.enabled
