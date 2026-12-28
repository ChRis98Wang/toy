"""Local CPU response and gradient tests. No claim of a physical intervention."""
import hashlib
import json
from copy import deepcopy

import pytest
import torch

from tools import mix_k_six as six
from . import action_risk as ar, distill
from .distill_policy import JointController, JointStudent
from .future_risk import future_labels
from .k_motion_course import MotionCourse
from .test_action_risk_validation import records as records
from .test_k_six import study as study
from .test_k_stable_config import _record_issued_means
from .test_mix_i import _joint_fixture


def _example():
    torch.manual_seed(17)
    model = JointStudent()
    shape = (10, 4)
    valid = torch.ones(shape, dtype=torch.bool)
    done = torch.zeros_like(valid)
    demo = torch.zeros_like(valid)
    demo[:, 0] = True
    demo[5, 3] = True
    valid[7, 3] = False
    done[2, 1] = True
    explore = torch.ones_like(valid)
    explore[:, 2] = False
    peaks = torch.zeros(10, 4, 4)
    peaks[2, 1, 2], peaks[3, 1, 0] = 60., 61.
    y, ok = future_labels(peaks, valid & ~demo, done)
    def x(size):
        return (torch.randn(*shape, size) * .04).requires_grad_()
    batch = dict(issued_mean=x(12), action=x(12), proprio=x(44), command=x(5),
                 valid=valid, done=done, takeover=demo, ppo_lane=explore, future_y=y, future_valid=ok)
    out = dict(memory=x(model.actor.memory_dim), mean=x(12))
    return model, batch, out


def test_response_masks_truncation_teacher_reset_and_current_command_only():
    model, batch, out = _example()
    assert not batch["future_y"][:3, 1, :, 1].any()
    assert batch["future_y"][3, 1, 0, 1]
    assert not batch["future_valid"][:, 3].any()  # crossed teacher, invalid or unfinished
    assert not batch["future_valid"][5:, 1].any()
    rng = torch.get_rng_state()
    trainer = ar.ActionRiskTrainer(model)
    assert torch.equal(rng, torch.get_rng_state())
    trainer.begin(1, 24, 1., 1.)
    with torch.no_grad():
        batch["action"][:, (0, 2, 3)] = torch.nan
        batch["issued_mean"][:, 0] = torch.nan
        trainer.head.net[-1].bias[1] = .5
    loss, metrics = trainer.loss_sums(model, batch, out, .03, .2, 0.)
    assert loss.isfinite() and metrics["action_risk_rate"] == pytest.approx(.2)
    loss.backward()
    assert all(t.grad is None for t in [*batch.values(), *out.values(), *model.parameters()])
    assert trainer.head.net[-1].weight.grad[1:].abs().sum() > 0.
    assert trainer.step() > 0 and trainer.updates == 1


def test_interventions_order_matches_only_allowed_policy_gradient():
    model, batch, out = _example()
    trainer = ar.ActionRiskTrainer(model)
    z = batch["issued_mean"]
    with torch.no_grad():
        trainer.head.net[-1].bias[1:] = .25
        z[..., 1] = 100.
        out["mean"].copy_(z)
    trainer.guide = deepcopy(trainer.head).eval().requires_grad_(False)
    trainer.active = True
    lo, hi, ok, p, q = ar.intervention(trainer.guide, model, out["memory"], batch["proprio"],
                                      batch["command"], z, .03)
    assert ok.all() and (p < q).all() and torch.equal(lo[..., 1], hi[..., 1])
    torch.testing.assert_close((hi - lo).norm(dim=-1), torch.full_like(p, .06))
    loss, _ = trainer.loss_sums(model, batch, out, .03, .2, .1)
    loss.backward()
    grad = out["mean"].grad
    assert grad[:, [0, 1, 3]].count_nonzero() == 0 and grad[..., 1].count_nonzero() == 0
    assert ((grad * (hi - lo)).sum(-1)[:, 2] > 0.).all()
    assert out["memory"].grad is None and all(t.grad is None for t in batch.values())
    assert all(t.grad is None for t in trainer.guide.parameters())
    assert trainer.step() > 0 and not torch.equal(trainer.head.net[-1].bias, trainer.guide.net[-1].bias)


def test_zero_slope_cannot_produce_or_certify_a_pair():
    model, batch, out = _example()
    trainer = ar.ActionRiskTrainer(model)
    lo, hi, ok, p, q = ar.intervention(trainer.head, model, out["memory"], batch["proprio"],
                                      batch["command"], batch["issued_mean"], .03)
    assert not ok.any() and torch.equal(lo, hi) and torch.equal(p, q)


def test_only_fitted_frozen_matching_version_can_guide(records):
    rows, write = records
    pairs, path = write(rows)
    model, batch, out = _example()
    trainer = ar.ActionRiskTrainer(model)
    ck = dict(config=dict(motion_k="motion_v1", action_risk=ar.VERSION, seed=31517,
                          mixed_schedule={"end": 50000}, layout_iters=25), iteration=1100,
              sha256=hashlib.sha256(path.read_bytes()).hexdigest(), action_risk=trainer.state_dict())
    with pytest.raises(ValueError, match="fitted"):
        ar.ActionRiskTrainer(model, ck, pairs=pairs, path=path)
    trainer.loss_sums(model, batch, out, .03, .2, 0.)[0].backward()
    trainer.step()
    ck["action_risk"] = trainer.state_dict()
    with pytest.raises(ValueError, match="changed"):
        ar.ActionRiskTrainer(model, dict(ck, sha256="0"*64), pairs=pairs, path=path)
    with pytest.raises(ValueError, match="held-out"):
        bad = dict(ck, config=dict(ck["config"], seed=rows[0]["layout"]))
        ar.ActionRiskTrainer(model, bad, pairs=pairs, path=path)
    guided = ar.ActionRiskTrainer(model, ck, pairs=pairs, path=path)
    for i, toys, heavy, expected in [(1101, 48, 1., False), (1102, 80, .7, False),
                                     (1103, 80, 1., True), (1100 + ar.LIFETIME, 80, 1., True)]:
        guided.begin(i, toys, 1., heavy)
        assert guided.active == expected
    ck.update(iteration=1100 + ar.LIFETIME, action_risk=guided.state_dict())
    restored = ar.ActionRiskTrainer(model, ck)
    restored.begin(ck["iteration"] + 1, 80, 1., 1.)
    assert not restored.active and "guide" not in restored.state_dict()


def test_fresh_one_card_cli_preserves_dr_and_does_not_touch_baselines(study):
    argv, out, calls = study
    flags = [*argv[:-1], "3", "--variants", "full", "--action-risk", "--run"]
    with pytest.raises(SystemExit):
        six.main(flags)
    six.main([*flags, "--motion-k"])
    assert len(calls) == 1
    opt = distill.options(calls[0][0][3:])
    assert opt.fresh_k == "full" and opt.action_risk and opt.motion_k and opt.stable_k
    assert opt.progressive_dr and opt.vision_dr == "v25"
    assert six.batch.read(out / "full/manifest.json")["action_risk"]
    with pytest.raises(SystemExit):
        distill.options(["--toy-root", ".", "--fresh-k", "full", "--teacher", "x", "--action-risk"])
    with pytest.raises(SystemExit):
        distill.options(["--toy-root", ".", "--fresh-k", "full", "--teacher", "x", "--motion-k",
                         "--action-risk-pairs", "y"])


def test_action_risk_cold_resume_and_exact_observer_parity(tmp_path, monkeypatch):
    teacher = _joint_fixture(monkeypatch, tmp_path)
    _record_issued_means(monkeypatch)
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard", "--profile", "small",
            "--num-envs", "3", "--batch-envs", "2"]
    states = []
    for option in ([], ["--action-risk"]):
        out = tmp_path / ("observer" if option else "baseline")
        out.mkdir()
        args = distill.options([*base, "--teacher", str(teacher), "--fresh-k", "full", "--motion-k",
                                "--out", str(out), "--until", "601", "--stop-after", "1", *option])
        distill.train(args, tmp_path)
        latest = out / "latest.pt"
        ck = torch.load(latest, weights_only=True)
        if option:
            assert ck["action_risk"]["updates"] == 0 and not ck["action_risk"]["optimizer"]["state"]
        # Simulate the entire course warmup on the tiny CPU fixture only.
        course = MotionCourse(ck["config"]["seed"], 25, 601)
        stable = dict(episodes=20, goals=18, falls=1, outside=1, faults=0)
        for i in range(1, 601):
            course.advance(i, {"domain": {"mix_i_greedy_" + k: v for k, v in stable.items()}}, {})
        ck.update(iteration=600, mix_g=course.state_dict(), steps_collected=600*3*128)
        torch.save(ck, latest)
        distill.train(distill.options([*base, "--preset", distill.SYNC_PRESET, "--fast-distill",
                                       "--resume", str(latest)]), tmp_path)
        ck = torch.load(latest, weights_only=True)
        states.append(ck["student"])
        if option:
            assert ar.load_head(ck, "cpu").memory_dim == JointController.from_checkpoint(latest).policy.actor.memory_dim
            assert ck["action_risk"]["updates"] == 1
            assert "action_risk" not in torch.load(out / "student.pt", weights_only=True)
            row = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
            assert row["action_risk_samples"] > 0 and row["action_risk_guided_samples"] == 0
            assert row["action_risk_grad_norm"] > 0 and row["ppo_exact_kl_after"] <= .02
    assert states[0].keys() == states[1].keys()
    for key, expected in states[0].items():
        assert torch.equal(expected, states[1][key]), key


def test_guided_joint_step_checks_both_masks_and_saves_frozen_head(tmp_path, monkeypatch, records):
    from .k_motion_course import _pack
    # Synthetic counts advance just the test scheduler. First middle-density
    # layout in the sixth pack, which uses unmodified full DR.
    seed = next(i for i in range(31517, 31617) if _pack(i, 5, 1)[0] == 24)
    teacher = _joint_fixture(monkeypatch, tmp_path)
    _record_issued_means(monkeypatch)
    out = tmp_path / "trial"
    out.mkdir()
    base = ["--toy-root", str(tmp_path), "--device", "cpu", "--no-tensorboard", "--profile", "small",
            "--num-envs", "3", "--batch-envs", "2", "--seed", str(seed)]
    args = distill.options([*base, "--teacher", str(teacher), "--fresh-k", "full", "--motion-k",
                            "--out", str(out), "--until", "1501", "--stop-after", "1", "--action-risk"])
    distill.train(args, tmp_path)
    latest = out / "latest.pt"
    ck = torch.load(latest, weights_only=True)
    course = MotionCourse(seed, 25, 1501)
    stable = dict(episodes=20, goals=18, falls=1, outside=1, faults=0)
    for i in range(1, 1501):
        course.advance(i, {"domain": {"mix_i_greedy_" + k: v for k, v in stable.items()}}, {})
    assert course.current(1501).toys == 24
    ck.update(iteration=1500, mix_g=course.state_dict(), steps_collected=1500*3*128)
    ck["action_risk"]["updates"] = 1
    ck["action_risk"]["head"]["net.3.bias"][1:] = .25
    torch.save(ck, latest)
    rows, write = records
    sha = distill.digest(latest)
    pairs, _ = write([dict(row, toys=24, checkpoint_sha256=sha) for row in rows])
    distill.train(distill.options([*base, "--preset", distill.SYNC_PRESET, "--fast-distill",
                                   "--action-risk-pairs", str(pairs), "--resume", str(latest)]), tmp_path)
    row = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
    assert row["action_risk_guided_samples"] > 0 and row["action_risk_samples"] > 0
    assert row["action_risk_greedy_kl_before"] < 1.e-4
    assert 0. < row["action_risk_actor_probability"] < 1.
    assert max(row["action_risk_greedy_kl_after"], row["ppo_exact_kl_after"],
               row["ppo_rebuilt_kl_after"]) == row["ppo_guard_kl_after"] <= .02
    saved = torch.load(latest, weights_only=True)["action_risk"]
    assert saved["evidence"]["checkpoint_sha256"] == sha and saved["updates"] == 2
    for k, tensor in saved["guide"].items():
        assert torch.equal(tensor, ck["action_risk"]["head"][k])


@pytest.mark.parametrize("scenario", ["pass", "mismatch", "weak"])
def test_frozen_forks_are_created_only_after_pair_validation(records, tmp_path, monkeypatch, scenario):
    from tools import k_action_trial as trial

    root = tmp_path / "trained"
    root.mkdir()
    src = root / "latest.pt"
    teacher = root / "frozen_teacher.pt"
    teacher.write_bytes(b"x")
    cfg = dict(action_risk=ar.VERSION, motion_k="motion_v1", teacher_sha256=distill.digest(teacher),
               vision_geometry={"renderer": "warp_toy_mesh"}, layout_iters=25, num_envs=2560,
               steps=128, seed=31517, mixed_schedule={"end": 50000})
    torch.save(dict(config=cfg, iteration=6000, mix_g={"stage": 2}, action_risk={"updates": 37}), src)
    rows, write = records
    out = tmp_path / "trial"

    def simulate(argv, **kwargs):
        probe = out / "probe"
        assert argv[argv.index("--out") + 1] == str(probe)
        assert argv[argv.index("--checkpoint") + 1] == str(out / "snapshot.pt")
        probe.mkdir()
        sha = "0"*64 if scenario == "mismatch" else distill.digest(src)
        if scenario == "weak":
            for row in rows:
                row["half_plus_peak"] = 10.
        pairs, _ = write([dict(row, checkpoint_sha256=sha) for row in rows])
        pairs.rename(probe / "pairs.jsonl")

    monkeypatch.setattr(trial.subprocess, "run", simulate)
    flags = ["--checkpoint", str(src), "--out", str(out)]
    if scenario != "pass":
        with pytest.raises(SystemExit):
            trial.main(flags)
        assert (out / "rejected.json").exists() == (scenario == "weak")
        assert not (out / "gate.json").exists()
        assert not (out / "control").exists() and not (out / "guided.sh").exists()
        return
    trial.main(flags)
    assert (out / "gate.json").is_file()
    for name in ("control", "guided"):
        script = (out / (name + ".sh")).read_text()
        assert ("--action-risk-pairs" in script) == (name == "guided")
        assert "--stop-after 6600" in script
        assert distill.digest(out / name / "latest.pt") == distill.digest(src)
        assert distill.digest(out / name / teacher.name) == distill.digest(teacher)


def test_tracking_gap_is_pre_action_in_radians_and_ignores_invalid_histories():
    model, batch, _ = _example()
    o = batch["proprio"]
    with torch.no_grad():
        o.zero_()
        o[..., 30:42] = .04 / model.joint_scale
        o[..., 6:18] = .06
        o[2, 2, 6:18] = .12
        o[8, 1, 6] = torch.nan
    mask = batch["valid"] & ~batch["takeover"]
    def compute():
        return ar.tracking_masks(model, batch, mask & batch["ppo_lane"], mask & ~batch["ppo_lane"], .05)
    x = compute()
    assert not x["action_gap"].requires_grad
    assert x["action_gap"][1, 2] == pytest.approx(.02)
    assert not x["action_fit"][0].any() and not x["action_guide"][0].any()
    assert not x["action_fit"][3, 1] and not x["action_fit"][8, 1]
    assert not x["action_fit"][6, 3] and not x["action_fit"][8, 3]
    assert x["action_guide"][1, 2] and not x["action_guide"][2, 2]
    batch["action"] = torch.randn_like(batch["action"])
    batch["future_y"].logical_not_()
    for name, value in compute().items():
        torch.testing.assert_close(x[name], value, equal_nan=True)


def test_high_gap_emphasis_does_not_amplify_total_loss_or_touch_invalid_rows():
    gap = torch.tensor([[0., .10, .20, .30], [.45, .50, .65, .70], [float("nan")] * 4])
    valid = gap.isfinite()
    high, weights = ar.tail_weights(gap, valid, 8)
    assert torch.equal(high, gap > .5)
    assert weights[high].mean() == pytest.approx(2 * weights[valid & ~high].mean())
    assert weights.sum() == pytest.approx(8.) and not weights[~valid].any()
    high, weights = ar.tail_weights(torch.zeros_like(gap), valid, 8)
    assert not high.any() and torch.equal(weights, valid.float())


def test_half_radius_uses_same_noise_unit_and_same_free_joints():
    model, batch, out = _example()
    head = ar.ActionRisk(model.actor.memory_dim)
    with torch.no_grad():
        head.net[-1].bias[1:] = .5
    args = head, model, out["memory"], batch["proprio"], batch["command"], batch["issued_mean"], .03
    lo, hi, ok, p, q = ar.intervention(*args)
    a, b, valid, x, y = ar.intervention(*args, radius=.5)
    torch.testing.assert_close(b-a, (hi-lo)*.5)
    assert ok.all() and valid.all() and ((x > p) & (y < q) & (x < y)).all()
    with pytest.raises(ValueError, match="radius"):
        ar.intervention(*args, radius=2.)
