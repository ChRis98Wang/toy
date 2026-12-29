"""Standalone RL handoff with real networks, mocked simulation and no teacher file."""
import json
from types import SimpleNamespace

import pytest
import torch

from . import distill, distill_play, rl_finetune as rl
from .distill_policy import JointController
from .sole_field import pack_sole_labels
from .test_k_stable_config import _record_issued_means
from .test_mix_i import JointRollout, _joint_fixture


def test_balanced_rl_no_promotion_or_dr_ramp():
    for seed in (0, 31723):
        for offset in (1, 301, 601):
            block = [rl.layout(offset + 25*i, seed) for i in range(12)]
            assert sorted(x.toys for x in block) == sorted([*rl.LEVELS, 48, 64, 80])
            for x in block:
                assert x.full == x.heavy == 1. and x.beta == x.layout_steps == 0
                assert rl.layout(x.layout*25+25, seed).toys == x.toys


@pytest.mark.parametrize("mode,extra,name", [
    ("full", [], "K-Motion-Full"), ("pure", [], "K-Motion-Pure"),
    ("full", [], "privileged"), ("full", [], "privileged-split"),
    ("full", ["--action-risk"], "privileged"), ("full", ["--action-risk"], "privileged-split"),
    ("concat", [], "K-Motion-Concat"), ("full", ["--action-risk"], "Action-Risk-Full"),
    ("full", ["--action-risk-multistep"], "Action-Risk-Multistep-Full"),
    ("full", ["--action-risk-multistep", "--parallel-footholds"], "K-Footholds-V2"),
    ("full", ["--trajectory-risk"], "K-Trajectory-Risk"),
])
def test_handoff_without_teacher(tmp_path, monkeypatch, capsys, mode, extra, name):
    critic_mode = name if name.startswith("privileged") else None
    if critic_mode:
        name = "Action-Risk-Full" if extra else "K-Motion-Full"
        weighted = bool(extra) or critic_mode == "privileged-split"
    teacher = _joint_fixture(monkeypatch, tmp_path)
    _record_issued_means(monkeypatch)
    collect = JointRollout.collect

    def sample(self, steps, control, beta, profile=False):
        initial, b, scores = collect(self, steps, control, beta, profile)
        b["action"] = torch.where(b["ppo_lane"][..., None], b["action"], b["issued_mean"])
        b["done"][-1] = True
        b["leg_toy_peak_n"][-1, :, 2] = 75.
        field = self.model.risk_field
        if field.sole:
            sole = torch.zeros_like(b["leg_toy_peak_n"])
            sole[-1, :, 2] = 5.
            b.update(sole_toy_peak_n=sole, sole_surface_peak_n=sole.clone(), sole_xy=torch.zeros(*sole.shape, 2))
            pose = torch.zeros_like(sole)
            pose[..., 2] = 1.
            b.update(pack_sole_labels(b, pose, fine=field.path_footholds))
            b.pop("field_target_frames")
            b.pop("field_valid_frames")
        if field.parallel_footholds:
            for part, cell in (("sole", 92), ("leg", 60)):
                idx = torch.zeros(12, 3, dtype=torch.long)
                idx[2] = cell
                b[f"fork_{part}_index"] = idx
                b[f"fork_{part}_target"] = idx > 0
                b[f"fork_{part}_weight"] = (idx > 0).float() * b["valid"].sum() / 3
            b["fork_sole_rank"] = b["fork_sole_weight"] > 0
        if field.trajectory_footholds:
            from .trajectory_risk import pack_trials
            events = torch.zeros(3, 12, 3, dtype=torch.bool)
            events[:, 2] = True
            events[:, 5, 1:] = True
            issued = torch.ones(3, 10, 4)
            issued[..., :3] = .05 + .9 * events[:, 2:]
            complete = torch.ones(3, 12, dtype=torch.bool)
            commands = self.model.decode(b["issued_mean"][2]).detach()[:, None].expand(-1, 12, -1).clone()
            commands[:, 2, 0] += .04
            commands[:, 3, 0] -= .04
            b.update(pack_trials(b["valid"].sum(), 3, 2, torch.arange(3), torch.zeros(3, dtype=torch.long),
                                 complete, complete, events, issued, commands),
                     traj_other_peak=torch.zeros(10, 3, 4))
            for key in ("index", "target", "weight"):
                b.pop("fork_leg_" + key)
        if not teacher.exists():
            assert beta == 0. and control >= rl.V25_RAMP_STEPS
            if critic_mode:
                assert self.anticipate_toys
                dims = b["done"].shape
                b.update(privileged=torch.rand(*dims, rl.rl_critic.WIDTH),
                         issued_onsets=torch.zeros(*dims, 2, 4, 2))
                if weighted:
                    b["critic_parts"] = torch.randn(*dims, 2)
                if critic_mode == "privileged-split":
                    b["bootstrap"] = torch.zeros(dims[1], 3)
            b["measured_q"] = self.model.decode(b["action"]).detach() + .01
            for key in ("teacher", "swing", "foothold_delta", "foothold_valid", "landing_error_world",
                        "foot_contact", "landing_rotation"):
                b.pop(key)
            scores.update(teacher_only={"episodes": 0}, domain={"mix_i_greedy_episodes": 123})
        return initial, b, scores

    monkeypatch.setattr(JointRollout, "collect", sample)
    original, out = tmp_path/"distilled", tmp_path/"rl"
    original.mkdir()
    common = ["--toy-root", str(tmp_path), "--device", "cpu", "--batch-envs", "2"]
    profile = "compact" if "--trajectory-risk" in extra else "small"
    distill.train(distill.options([*common, "--no-tensorboard", "--profile", profile, "--num-envs", "3",
                                  "--teacher", str(teacher), "--fresh-k", mode, "--motion-k", *extra,
                                  "--out", str(original), "--until", "1551", "--stop-after", "1"]), tmp_path)
    teacher.unlink()
    source = original/"latest.pt"
    saved = torch.load(source, map_location="cpu", weights_only=True)
    assert saved["config"].pop("front_square") is True
    if mode == "concat":  # legacy source must migrate on a new RL handoff
        torch.save(saved, source)
    del saved
    digest = distill.digest(source)
    capsys.readouterr()
    if critic_mode:
        with pytest.raises(ValueError, match="sha256"):
            rl.main([*common, str(source), "--source-sha256", "mismatch", "--plan"])
        flags = ["--critic", critic_mode, "--anticipate-toys", "--source-sha256", digest]
        if weighted:
            flags += ["--adv-weights", "1", "1", "1.25"]
        rl.main(["--toy-root", str(tmp_path), *flags, str(source), "--plan", "--gpus", "1,3,4,5", "--num-envs", "640"])
        plan = json.loads(capsys.readouterr().out)
        assert plan["global_envs"] == 2560 and plan["critic"] == critic_mode and plan["anticipate_toys"]
        assert plan["adv_weights"] == ([1., 1., 1.25] if weighted else [1., 1., 1.])
        assert plan["value_heads"] == (1 if critic_mode == "privileged" else 3)
    rl.main([*common, str(source), "--plan"])
    assert json.loads(capsys.readouterr().out)["experiment"] == name and not out.exists()

    def student_roles(self, seed):
        self.stable_k = True
        self.set_mix_i(SimpleNamespace(phase="late"), seed)
        self.ppo_lanes = self.explore
    monkeypatch.setattr(JointRollout, "set_rl_roles", student_roles, raising=False)
    monkeypatch.setattr(distill, "resolve_toy", lambda root: root)
    monkeypatch.setattr(distill, "_launch", lambda args, root, runner: runner())
    if "--trajectory-risk" in extra:
        from . import trajectory_guide
        from tools.k_training_check import multistep_report
        record = json.loads((original / "metrics.jsonl").read_text().splitlines()[-1])
        assert record["traj_leg_height_pairs"] > 0 and record["traj_sole_rank_loss"] >= 0.
        assert record["risk_to_memory_scale"] == 0.
        multistep_report([record])
        assert "同点不同高度" in capsys.readouterr().out
        # Real training, gradient, replay, guard and handoff, synthetic labels.
        # Keep enough independent synthetic pairs for the existing gate.
        common += ["--trajectory-mode", "guided", "--trajectory-toys", str(rl.layout(1, 82517).toys)]
        blocked = tmp_path / "blocked"
        with monkeypatch.context() as guard:
            guard.setattr(trajectory_guide, "ROLLOUTS", 1)
            with pytest.raises(RuntimeError, match="failed before any RL update"):
                rl.main([*common, "--out", str(blocked), str(source), "--iters", "1"])
        assert not json.loads((blocked/"trajectory-validation-0.json").read_text())["passed"]
        assert not (blocked/"latest.pt").exists()
        monkeypatch.setattr(trajectory_guide, "ROLLOUTS", 3)
    common += ["--out", str(out)]
    rl.main([*common, *(flags if critic_mode else []), str(source), "--iters", "1"])
    latest = str(out/"latest.pt")
    if "--trajectory-risk" in extra:
        assert json.loads((out/"trajectory-validation-0.json").read_text())["passed"]
        result = json.loads((out/"metrics.jsonl").read_text().splitlines()[-1])
        assert result["trajectory_guided_samples"] == 1 and result["trajectory_preference_loss"] > 0.
        assert result["rl_delta_path_risk_l2"] == result["rl_delta_risk_field_l2"] == 0.
        assert result["action_risk_greedy_kl_after"] <= .02
        assert result["rl_delta_actor_l2"] > 0.

    if critic_mode:
        assert "training_value" in torch.load(latest, map_location="cpu", weights_only=True)
        student = torch.load(out/"student.pt", map_location="cpu", weights_only=True)
        assert "training_value" not in student
        assert not any(k.startswith("training_value.") for k in student["student"])
        with pytest.raises(ValueError, match="configuration"):
            rl.main([*common, latest, "--resume", "--critic", "standard", "--iters", "2"])
        with pytest.raises(ValueError, match="configuration"):
            rl.main([*common, latest, "--resume", "--adv-weights", "1", "1", "2", "--iters", "2"])
    with pytest.raises(ValueError, match="resume"):
        rl.main([*common, latest, "--iters", "2"])
    with pytest.raises(ValueError, match="configuration"):
        rl.main([*common, latest, "--resume", "--lr", "1e-4", "--iters", "2"])
    migrate = mode == "concat"
    if migrate:
        # Simulate updating a running legacy RL job in its original directory.
        old = torch.load(latest, map_location="cpu", weights_only=True)
        old["config"].pop("front_square")
        old["config"]["rl_finetune"].pop("front_square")
        (out/"rl.json").write_text(json.dumps(old["config"]["rl_finetune"]))
        torch.save(old, latest)
        del old
    rl.main([*common, latest, "--resume", "--iters", "2", *(["--front-square"] if migrate else [])])
    if migrate:
        assert json.loads((out/"rl.json").read_text())["front_square_from"] == 2
        rl.main([*common, latest, "--resume", "--iters", "3", "--plan"])
    assert distill.digest(source) == digest
    assert JointController.from_checkpoint(out/"student.pt").policy.spatial_actor is not None
    for path in (out/"student.pt", out/"latest.pt"):
        opts = distill_play.options(["--checkpoint", str(path), "--toy-root", str(tmp_path)])
        play = distill_play.configuration(opts, distill.read_student(path)[1])
        assert play.front_square is True
        assert play.seed == 82517 and play.toys == rl.layout(2, play.seed).toys
        assert play.full_share == play.heavy_probability == 1.
    rows = [json.loads(row) for row in (out/"metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == [1, 2]
    for row in rows:
        assert row["teacher_fraction"] == row["imitation_scale"] == 0.
        assert row["student_only"]["episodes"] == 123
        assert row["rl_delta_actor_l2"] > 0. and row["rl_delta_critic_l2"] > 0.
        assert row["rl_delta_odometry_l2"] > 0. and row["rl_delta_future_risk_l2"] > 0.
        assert row["rl_delta_depth_l2"] > 0. and row["rl_delta_transformer_l2"] > 0.
        assert row["rl_delta_aux_foothold_l2"] == 0.
        if "--trajectory-risk" in extra:
            assert row["rl_delta_risk_field_l2"] == row["rl_delta_path_risk_l2"] == 0.
        else:
            assert row["rl_delta_risk_field_l2"] > 0.
        assert row["rl_delta_motion_l2"] > 0.
        assert row["ppo_exact_kl_after"] <= .02
        assert "joint_loss" not in row
        if critic_mode:
            assert row["critic"] == critic_mode and row["anticipate_toys"]
            assert row["adv_toy_weight"] == (1.25 if weighted else 1.)
            assert "ppo_weighted_reward" in row and "ppo_reward" in row
            if extra:
                assert row["action_risk_guided_samples"] == 0
            assert row["toy_anticipation_loss"] > 0. and "toy_80_120_hard_samples" in row
