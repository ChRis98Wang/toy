"""K-Motion rollout, replay and optimizers on CPU. Physics and receipts are synthetic."""
import json
from shutil import copyfile

import pytest
import torch

from tools import mix_k_six as six
from . import action_risk as ar, distill
from .distill_policy import JointController
from .k_motion_course import MotionCourse, _pack
from .multi_action import SequenceRisk
from .test_k_six import study as study
from .test_k_stable_config import _record_issued_means
from .test_mix_i import JointRollout, _joint_fixture
from .test_multi_validation import _row


def test_multistep_launch_preserves_k_motion_and_dr(study):
    argv, out, calls = study
    flags = [*argv[:-1], "3", "--variants", "full", "--action-risk-multistep", "--run"]
    with pytest.raises(SystemExit):
        six.main(flags)
    with pytest.raises(SystemExit):
        six.main([*flags, "--motion-k", "--action-risk"])
    six.main([*flags, "--motion-k"])
    assert len(calls) == 1
    opt = distill.options(calls[0][0][3:])
    assert opt.action_risk_multistep and opt.action_risk and opt.motion_k and opt.stable_k
    assert opt.fresh_k == "full" and opt.progressive_dr and opt.vision_dr == "v25"
    assert six.batch.read(out / "full/manifest.json")["action_risk_multistep"]


def test_multistep_observer_parity_and_frozen_guide_resume(tmp_path, monkeypatch):
    teacher = _joint_fixture(monkeypatch, tmp_path)
    _record_issued_means(monkeypatch)
    collect = JointRollout.collect

    def terminal(self, *args):
        # The fixture has nine ticks. Close the last window at a known RL hit.
        initial, batch, stats = collect(self, *args)
        # JointRollout draws noise for all lanes. Keep only the PPO draws.
        batch["action"] = torch.where(batch["ppo_lane"][..., None], batch["action"], batch["issued_mean"])
        batch["done"][-1] = True
        batch["leg_toy_peak_n"][-1, :, 2] = 75.
        if self.model.risk_field.sole:
            from .sole_field import pack_sole_labels
            batch["sole_toy_peak_n"] = torch.zeros_like(batch["leg_toy_peak_n"])
            batch["sole_toy_peak_n"][-1, :, 2] = 5.
            batch["sole_surface_peak_n"] = batch["sole_toy_peak_n"].clone()
            batch["sole_surface_peak_n"][-1, :, 0] = 300.
            batch["sole_xy"] = torch.zeros(*batch["sole_toy_peak_n"].shape, 2)
            pose = torch.zeros_like(batch["sole_surface_peak_n"])
            pose[..., 2] = 1.
            batch.update(pack_sole_labels(batch, pose))
            batch.pop("field_target_frames")
            batch.pop("field_valid_frames")
        return initial, batch, stats

    monkeypatch.setattr(JointRollout, "collect", terminal)
    seed = next(i for i in range(31517, 32517) if _pack(i, 5, 1)[1:3] == [24, 24])
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard", "--profile", "small",
            "--num-envs", "3", "--batch-envs", "2", "--seed", str(seed)]

    def resume(out, stop, *extra):
        latest = out / "latest.pt"
        distill.train(distill.options([*base, "--preset", distill.SYNC_PRESET, "--fast-distill",
                                       "--resume", str(latest), "--stop-after", str(stop), *extra]), tmp_path)
        row = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
        return torch.load(latest, weights_only=True), row

    # Advance only the test scheduler to a full-DR layout with exploration.
    course = MotionCourse(seed, 25, 1551)
    stable = dict(episodes=20, goals=18, falls=1, outside=1, faults=0)
    for i in range(1, 1525):
        course.advance(i, {"domain": {"mix_i_greedy_" + k: v for k, v in stable.items()}}, {})
    assert course.current(1525).full == 1.

    def cold_start(out, *flags):
        out.mkdir()
        args = distill.options([*base, "--teacher", str(teacher), "--fresh-k", "full", "--motion-k",
                                "--out", str(out), "--until", "1551", "--stop-after", "1", *flags])
        distill.train(args, tmp_path)
        latest = out / "latest.pt"
        ck = torch.load(latest, weights_only=True)
        if flags:
            assert ck["config"]["action_risk"] == ar.MULTI
            warm = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
            assert warm["multi_pretrain_samples"] > 0 and warm["action_risk_samples"] == 0
            assert ck["action_risk"]["pretrain_updates"] == 1
            assert ck["action_risk"]["updates"] == 0
            with pytest.raises(ValueError, match="fitted"):
                ar.load_head(ck, "cpu")
        else:
            assert "action_risk" not in ck
        ck.update(iteration=1524, mix_g=course.state_dict(), steps_collected=1524*3*128)
        torch.save(ck, latest)
        return resume(out, 1525)

    # Same landing map in both arms. Sever the training-only head in
    # the control to isolate whether its gradients leak into the student.
    with monkeypatch.context() as patch:
        original = ar.ActionRiskTrainer.loss_sums
        def detached(self, *args):
            loss, stats = original(self, *args)
            return loss.detach() + loss * 0., stats
        patch.setattr(ar.ActionRiskTrainer, "loss_sums", detached)
        baseline, _ = cold_start(tmp_path / "baseline", "--action-risk-multistep")
    observer = tmp_path / "observer"
    ck, row = cold_start(observer, "--action-risk-multistep")
    assert JointController.from_checkpoint(observer / "student.pt").policy.risk_field.sole
    assert row["sole_field_count"] > 0
    assert ck["student"].keys() == baseline["student"].keys()
    for key, value in ck["student"].items():
        assert torch.equal(value, baseline["student"][key]), key
    assert isinstance(ar.load_head(ck, "cpu"), SequenceRisk) and ck["action_risk"]["updates"] == 1
    assert row["action_risk_samples"] > 0 and row["action_risk_guided_samples"] == 0
    assert row["multi_pretrain_samples"] == 0 and row["multi_pretrain_updates"] == 1
    assert row["action_risk_grad_norm"] > 0 and row["multi_plan_mae_rad"] > 0
    assert row["multi_error_mae_rad"] > 0 and row["multi_measured_mae_rad"] > 0
    assert row["multi_200ms_rl_rate"] > 0 and row["multi_200ms_fl_rate"] == 0

    # Skip to the last tick of this test layout. Both guide updates use 24 toys.
    for i in range(1525, 1550):
        course.advance(i, {"domain": {"mix_i_greedy_" + k: v for k, v in stable.items()}}, {})
    ck.update(iteration=1549, mix_g=course.state_dict(), steps_collected=1549*3*128)
    torch.save(ck, observer / "latest.pt")
    # Fork the exact same trained observer. Only the second arm has a receipt.
    sha = distill.digest(observer / "latest.pt")
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text("".join(json.dumps(dict(_row(sha, seed, lane), toys=24)) + "\n"
                             for seed in range(800000, 800008) for lane in range(128)))
    guided = tmp_path / "guided"
    guided.mkdir()
    for name in ("latest.pt", "frozen_teacher.pt"):
        copyfile(observer / name, guided / name)
    control, _ = resume(observer, 1550)
    saved, row = resume(guided, 1550, "--action-risk-pairs", str(pairs))
    assert any(not torch.equal(control["student"][k], v) for k, v in saved["student"].items()
               if k.startswith("spatial_actor."))
    # The guide changes the student, never the concurrent observer update.
    for key, value in saved["action_risk"]["head"].items():
        assert torch.equal(value, control["action_risk"]["head"][key]), key
    assert row["action_risk_greedy_kl_before"] < 1.e-4
    assert 0. < row["action_risk_actor_probability"] < 1.
    assert max(row["action_risk_greedy_kl_after"], row["ppo_exact_kl_after"],
               row["ppo_rebuilt_kl_after"]) == row["ppo_guard_kl_after"] <= .02
    restored, after = resume(guided, 1551)
    for n, result, stats in ((2, saved, row), (3, restored, after)):
        state = result["action_risk"]
        assert stats["action_risk_guided_samples"] > 0 and stats["action_risk_samples"] > 0
        assert state["evidence"]["checkpoint_sha256"] == sha and state["updates"] == n
        for key, value in ck["action_risk"]["head"].items():
            assert torch.equal(state["guide"][key], value), key
    assert "action_risk" not in torch.load(guided / "student.pt", weights_only=True)
    assert JointController.from_checkpoint(guided / "student.pt").policy.profile == "small"
