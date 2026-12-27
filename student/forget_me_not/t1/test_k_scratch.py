"""Direct-actor initialization, warm-up, continuation and standalone controls."""
import json

import pytest
import torch

from . import distill, distill_fade, gait
from .deploy_check import check
from .distill_policy import JointController, JointStudent
from .distill_protocol import K_INPUTS
from .mix_i import MixI, roles, scratch_lr
from .test_mix_i import _joint_fixture


def test_schedule_matches_long_run_and_rejects_transferred_state():
    long = MixI(31517, 25, 50000, k_scratch=True)
    short = MixI(31517, 25, 1600, k_scratch=True)
    for i in range(1, 1601):
        a, b = long.current(i), short.current(i)
        assert (a.phase, a.toys, a.full, a.heavy) == (b.phase, b.toys, b.full, b.heavy)
        assert (a.full, a.heavy) in ((.75, .7), (1., 1.))
        result = long.advance(i, {}, {})
        short.advance(i, {}, {})
        if i in (1, 250, 251, 500, 501, 1500, 1501):
            teacher, explore = roles(100, a.phase, 3, "cpu")
            expected = (80, 0) if i <= 250 else (30, 20) if i <= 500 else (10, 40) if i <= 1500 else (0, 60)
            assert not (teacher & explore).any()
            assert (teacher.sum(), explore.sum()) == expected
            assert a.beta == expected[0] / 100 and result["mix_i_ppo_target"] == expected[1] / 100
            long = MixI(31517, 25, 50000, long.state_dict(), k_scratch=True)
    with pytest.raises(ValueError):
        MixI(31517, 25, 50000, long.state_dict())
    assert scratch_lr(1, 1e-5) == pytest.approx(1e-4)
    assert scratch_lr(250, 1e-5) == scratch_lr(251, 1e-5) == 1e-5


@pytest.mark.parametrize("bad", ["--init-student bad.pt", "--resume latest.pt", "--ppo-from bad.pt",
                                 "--variant F", "--fresh-mix", "--vision-dr off", "--layout-iters 1",
                                 "--progressive-timeout"])
def test_new_student_rejects_transfer_and_incompatible_options(bad):
    with pytest.raises(SystemExit):
        distill.options(["--toy-root", ".", "--teacher", "t.pt", "--fresh-k", "full", *bad.split()])


@pytest.mark.parametrize("mode", ["memory", "concat", "map-concat", "wheel-risk"])
def test_separate_risk_modes_reject_non_scratch_contracts(mode):
    with pytest.raises(ValueError, match="requires a scratch K run"):
        distill_fade.validate({"action_profile": "spatial_actor", "k_inputs": mode})


@pytest.mark.parametrize("mode", K_INPUTS)
def test_new_student_update_resume_and_export(tmp_path, monkeypatch, mode):
    teacher = _joint_fixture(monkeypatch, tmp_path)
    out = tmp_path / mode
    out.mkdir()
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard",
            "--profile", "small", "--num-envs", "3", "--batch-envs", "2"]
    args = distill.options([*base, "--teacher", str(teacher), "--fresh-k", mode, "--out", str(out),
                            "--stop-after", "1"])
    assert args.fast_distill and args.progressive_dr and args.until == 50000
    distill.train(args, tmp_path)
    row = json.loads((out/"metrics.jsonl").read_text())
    assert row["iteration"] == 1 and row["k_inputs"] == mode and row["k_scratch"]
    assert row["student_updates"] == 1 and row["ppo_samples"] == 0
    if mode == "memory":
        assert row["risk_write_count"] == 8 and row["risk_write_rms"] == 0.
    assert row["mixed_phase"] == "warmup" and row["learning_rate"] == pytest.approx(1e-4)
    latest = out/"latest.pt"
    ck = torch.load(latest, weights_only=True)
    cfg = ck["config"]
    assert "initial_student" not in cfg and cfg["k_inputs"] == mode and cfg["k_scratch"]
    assert cfg["field_rank"] == "off" and cfg["risk_map_mode"] == "anchored"
    assert cfg["vision_dr"] == "v25" and cfg["dr_profile"] == "deploy"
    assert cfg["progressive_timeout"] is False
    assert cfg["initial_depth_history"] == "stationary_timestamped"
    assert ck["optimizer"]["state"]
    # Move only the fixture's clocks to the first PPO update. The network
    # and optimizer are the actual scratch learner from the first iteration.
    ck["iteration"] = ck["mix_g"]["iteration"] = 250
    ck["steps_collected"] = 250 * cfg["num_envs"] * cfg["steps"]
    torch.save(ck, latest)
    distill.train(distill.options([*base, "--preset", distill.SYNC_PRESET, "--fast-distill",
                                   "--resume", str(latest), "--stop-after", "275"]), tmp_path)
    row = json.loads((out/"metrics.jsonl").read_text().splitlines()[-1])
    assert row["iteration"] == 275 and row["k_inputs"] == mode and row["k_scratch"]
    assert row["teacher_probability"] == .3 and row["ppo_samples"] == 9
    assert row["learning_rate"] == 1e-5 and row["ppo_action"] == "joint_only"
    ck = torch.load(latest, weights_only=True)
    assert ck["config"] == cfg
    critic = ck["optimizer"]["param_groups"][1]["params"]
    assert any(i in ck["optimizer"]["state"] for i in critic)
    robot = JointController.from_checkpoint(out/"student.pt")
    assert robot.policy.spatial_actor.inputs == mode
    assert (robot.policy.future_risk is None) == (mode == "pure")
    assert check(robot, 10)["outputs"] == 12
    variants = {"lite", "concat", "map-concat", "wheel-risk"}
    if mode in variants:
        # Equal input widths, different data contracts. Never guess from shape.
        for other in variants - {mode}:
            with pytest.raises(ValueError, match="Invalid spatial actor checkpoint marker"):
                JointStudent.from_payload(dict(ck, config=dict(cfg, k_inputs=other)))
    if mode == "memory":
        assert robot.policy.risk_writer.weight.abs().sum() > 0
        assert row["risk_write_rms"] > 0
        with pytest.raises(RuntimeError, match="risk_writer"):
            JointStudent.from_payload(dict(ck, config=dict(cfg, k_inputs="pure")))
    if mode == "pure":
        _compare_pure_to_unpruned(robot, ck)


def _compare_pure_to_unpruned(robot, ck):
    from .test_footprint_tof import _scene

    robot.reset()
    diagnostic = JointController(JointStudent.from_payload(ck), frequency=ck["frequency"])
    depth, gravity, _ = _scene(raw=True, block=(.84, .1, .05))
    for i in range(10):
        obs = dict(time_s=1. + .02*i, omega=[.1, .2, 0], gravity=gravity,
                   q=gait.HOME, qd=[0.]*12, command=[1, 0, 0, 1, 12])
        if i % 5 == 0:
            obs.update(depth_m=depth, depth_time_s=obs["time_s"]-.04)
        torch.testing.assert_close(robot.step(**obs), diagnostic.step(**obs))
    assert robot.risk_probabilities() is None and diagnostic.risk_probabilities() is not None
