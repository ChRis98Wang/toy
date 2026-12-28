"""K-Motion deployment parity and guarded cold-start integration (no GPU/teacher file)."""
import json
import pytest
import torch

from tools import mix_k_six as six
from . import distill, k_motion, spatial_actor
from .distill_policy import JointStudent, JointController
from .distill_protocol import K_INPUTS
from .k_motion_course import MotionCourse
from .packed import packed_replay
from .test_k_six import study as study
from .test_k_stable_config import _record_issued_means
from .test_k_scratch import _compare_pure_to_unpruned
from .test_mix_i import _joint_fixture
from .test_mix_i_play import _play
from .test_k_actor import _collect
from .test_foot_action_ablation import student


def test_fresh_only_and_proposal_schedule():
    for invalid in (["--resume", "old.pt"], ["--teacher", "t.pt", "--fresh-mix"],
                    ["--teacher", "t.pt", "--fresh-k", "pure", "--ppo-epochs", "2"]):
        with pytest.raises(SystemExit):
            distill.options(["--toy-root", ".", "--motion-k", *invalid])
    assert k_motion.proposal_lr(1, k_motion.BASE_LR) == pytest.approx(1.e-4)
    assert k_motion.proposal_lr(250, k_motion.BASE_LR) > 3.e-5
    assert k_motion.proposal_lr(500, k_motion.BASE_LR) == 3.e-5
    assert k_motion.proposal_lr(12000, k_motion.BASE_LR) == 3.e-5


def test_motion_launch_keeps_dr_and_never_loads_a_student(study):
    argv, out, calls = study
    variants = ("pure", "full", "wheel-risk", "map-concat", "concat", "lead")
    teacher = torch.load(argv[1], weights_only=True)
    teacher["iteration"], teacher["task"]["toys"] = 24361, 96
    torch.save(teacher, argv[1])
    flags = [*argv, "--variants", ",".join(variants), "--num-envs", "2560", "--motion-k",
             "--teacher-iteration", "24361", "--teacher-toys", "96"]
    with pytest.raises(SystemExit):
        six.main([*flags[:-1], "80", "--run"])
    six.main(flags)
    assert not out.exists() and not calls
    six.main([*flags, "--run"])
    for variant, (command, _) in zip(variants, calls, strict=True):
        opt = distill.options(command[3:])
        assert opt.fresh_k == variant and opt.motion_k and opt.stable_k and opt.early_warning
        assert opt.teacher_toys == 96 and opt.teacher_iteration == 24361
        assert opt.num_envs == 2560 and opt.lr == k_motion.BASE_LR and opt.ppo_epochs == 1
        assert opt.vision_dr == "v25" and opt.progressive_dr
        assert not (opt.resume or opt.init_student or opt.ppo_from or opt.stop_after)


def test_no_simulator_velocity_or_policy_gradient_into_odometer():
    layer = k_motion.MotionFusion(320)
    proprio = torch.randn(5, 49)
    step = torch.zeros(5, 3, requires_grad=True)
    scene = torch.randn(5, 320, requires_grad=True)
    a = layer(proprio, step, scene)
    b = layer(proprio, step + .01, scene)
    c = layer(proprio, step, scene.flip(0))
    assert not torch.equal(a, b)
    torch.testing.assert_close(a[:, :128], c[:, :128])
    assert not torch.equal(a[:, 128:], c[:, 128:])
    a.square().sum().backward()
    assert step.grad is None and scene.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", K_INPUTS)
def test_online_fast_sampling_and_packed_replay_match_through_reset(mode):
    torch.manual_seed(11)
    model = spatial_actor.install(student(), 3.2, mode, motion_k=True)
    assert model.actor.module[0].in_features == 256
    with torch.no_grad():
        model.future_risk.leg_refine.out[-1].weight.normal_(0., .015)
    batch, mean, windows = _collect(model)
    batch["teacher"] = torch.full_like(mean, float("nan"))
    out = packed_replay(model, model.initial(3), batch)
    torch.testing.assert_close(out["mean"], mean, atol=5e-6, rtol=1e-4)
    torch.testing.assert_close(out["risk_windows"], windows, atol=5e-6, rtol=1e-4)
    assert not out["risk_delta"].any() and not out["foot_delta"].any()
    assert model.candidates is None and model.plan_action is None
    out["mean"].square().sum().backward()
    motion = model.spatial_actor.motion
    for block in (motion.fast[0], motion.scene[0], motion.gate):
        assert block.weight.grad.isfinite().all() and block.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["pure", "full", "map-concat"])
def test_motion_cold_start_resume_deploy(tmp_path, monkeypatch, mode):
    teacher = _joint_fixture(monkeypatch, tmp_path)
    _record_issued_means(monkeypatch)
    out = tmp_path / mode
    out.mkdir()
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard",
            "--profile", "small", "--num-envs", "3", "--batch-envs", "2"]
    args = distill.options([*base, "--teacher", str(teacher), "--fresh-k", mode, "--motion-k",
                            "--out", str(out), "--until", "501", "--stop-after", "1"])
    distill.train(args, tmp_path)
    latest = out / "latest.pt"
    ck = torch.load(latest, weights_only=True)
    cfg = ck["config"]
    assert cfg["motion_k"] == k_motion.VERSION and "initial_student" not in cfg
    assert cfg["lr"] == 3.e-5 and cfg["dr_profile"] == "deploy" and cfg["vision_dr"] == "v25"
    # Advance only this synthetic fixture's schedule to the first exploratory layout.
    course = MotionCourse(cfg["seed"], 25, 501)
    for i in range(1, 501):
        course.advance(i, {}, {})
    ck.update(iteration=500, mix_g=course.state_dict(), steps_collected=500*cfg["num_envs"]*cfg["steps"])
    torch.save(ck, latest)
    distill.train(distill.options([*base, "--preset", distill.SYNC_PRESET, "--fast-distill",
                                   "--resume", str(latest)]), tmp_path)
    rows = [json.loads(row) for row in (out / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["learning_rate"] == pytest.approx(1.e-4) and rows[0]["ppo_samples"] == 0
    row = rows[-1]
    assert row["motion_k"] == k_motion.VERSION and row["imitation_scale"] == 1.
    assert row["learning_rate"] == row["actor_lr_effective"] <= row["actor_lr_proposed"]
    assert row["ppo_exact_kl_before"] < 1.e-4 and row["ppo_exact_kl_after"] <= .02
    assert row["ppo_samples"] and row["odo_lr_effective"] > 0
    assert row["lead80_rank_loss"] >= 0.
    ck = torch.load(latest, weights_only=True)
    assert ck["config"] == cfg
    with pytest.raises(ValueError, match="K-Motion"):
        JointStudent.from_payload(dict(ck, config=dict(cfg, motion_k="bad")))
    playback = _play(ck)
    assert playback.toys == ck["mix_g"]["last"]["toys"]
    assert playback.seed == cfg["seed"] + 20
    assert (playback.full_share, playback.heavy_probability) == (1., 1.)
    robot = JointController.from_checkpoint(latest)
    assert robot.policy.spatial_actor.motion is not None
    if mode == "pure":
        _compare_pure_to_unpruned(robot, ck)


@pytest.mark.parametrize("mode,width", [("pure", 320), ("full", 480), ("wheel-risk", 352)])
def test_paper_actor_command_sensitivity_and_gradients(mode, width):
    torch.manual_seed(92)
    model = JointStudent("paper", sync_read=True, foot_memory=True, future_risk=True,
                         adaptive_distill=True)
    model.enable_risk_windows()
    model.enable_risk_field("future")
    spatial_actor.install(model, 3.2, mode, motion_k=True)
    head = model.spatial_actor.motion
    assert head.scene[0].in_features == width and head.fast[0].in_features == 52
    sensors = torch.zeros(2, 49)
    sensors[:, 45] = torch.tensor([-.1, .1])
    sensors.requires_grad_()
    context = torch.zeros(2, width)
    command = model._motor(context, sensors, torch.zeros(2, 3))
    assert command.shape == (2, 12) and not torch.equal(*command.unbind())
    command.square().sum().backward()
    assert sensors.grad[:, 44:49].abs().sum() > 0
