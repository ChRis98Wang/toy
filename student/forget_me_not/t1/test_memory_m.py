"""Check M geometry, reset-safe memory, action parity and joint timing labels."""
import csv
import json
import sys
from types import SimpleNamespace

import pytest
import torch

from . import distill, distill_m, test_distill_d_replay, test_mix_g_train
from .distill_fk import command_feet
from .distill_policy import JointController, JointStudent
from .distill_protocol import prepare_actions, protocol_config
from .future_risk import future_labels, probabilities
from .packed import packed_replay
from .sole_memory import LONG, RECENT, SoleKinematics
from .sole_risk import NEAR, impact_masses, near_probabilities, timing_sums


def _model():
    model = JointStudent("m", sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
    prepare_actions(model, protocol_config("H", {}, False), 3.2)
    with torch.no_grad():
        model.future_risk.correct[-1].weight.normal_(0., .3)
        model.candidates.mapper[-1].weight.normal_(0., .1)
    return model.eval()


def test_soles_match_robot_and_velocity_jacobian():
    fk = SoleKinematics().double()
    sensors = torch.randn(5, 9, 49, dtype=torch.float64) * .15
    sensors[..., 3:6] = torch.tensor([0., 0., -1.])
    actual = fk(sensors)
    xyz, v = torch.autograd.functional.jvp(command_feet, sensors[..., 6:18] + fk.home, sensors[..., 18:30]*20)
    torch.testing.assert_close(actual[..., :3] / 4., xyz, atol=1.e-7, rtol=1.e-6)
    torch.testing.assert_close(actual[..., 3:], v, atol=1.e-6, rtol=1.e-6)


def test_nested_impact_timing_and_masks():
    logits = torch.randn(10, 3, 4, 5, requires_grad=True)
    near = near_probabilities(logits)
    masses = impact_masses(logits)
    far = probabilities(logits[..., :2])
    torch.testing.assert_close(masses.sum(-1), far[..., 0])
    torch.testing.assert_close(masses[..., [1, 2, 4]].sum(-1), far[..., 1])
    assert torch.all(near <= far + 2.e-7)
    assert torch.all(near[..., 1] <= near[..., 0])
    peaks = torch.zeros(10, 3, 4)
    peaks[1, 0, 0] = 1.
    peaks[3, 0, 0] = 80.
    peaks[3, 1] = 65.
    peaks[0, 2] = 70.
    student = torch.ones(10, 3, dtype=torch.bool)
    student[2, 2] = False
    done = torch.zeros_like(student)
    done[1, 1] = True
    target, valid = future_labels(peaks, student, done)
    early, _ = future_labels(peaks, student, done, horizon=NEAR)
    assert early[0, 0, 0].tolist() == [True, False] and target[0, 0, 0].all()
    assert not target[0, 1].any() and not valid[0, 2] and not valid[-1].any()
    loss, _ = timing_sums(logits, target, early, valid, 1.)
    loss.backward()
    assert not logits.grad[~valid].any()
    assert logits.grad[0, 0, 0, 3] < 0 < logits.grad[0, 0, 0, 4]


def test_rollout_and_replay_match_over_long_evictions_resets_and_truncation():
    fixture = test_distill_d_replay.FootMemoryReplayTest()
    fixture.setUp()
    model = _model()
    a = model.actor
    assert (a.num_layers, a.layers[0].num_heads, a.d_model) == (4, 6, 192)
    assert (a.recent_length, a.long_term_length) == (16, 16)
    n = 69
    batch = {k: v[torch.arange(n) % len(v)].clone() for k, v in fixture.batch.items()}
    batch["fresh"][:] = True
    batch["fresh"][1::3, 1] = False
    batch["fresh"][::2, 2] = False
    batch["fresh"][40:43, 2] = False
    batch["depth_age_s"].fill_(.06)
    batch["done"].zero_()
    batch["done"][39, 2] = True
    batch["depth"] += torch.rand_like(batch["depth"]) * .02
    initial = model.initial(3)
    state, fast = initial.clone(), initial.clone()
    choices, evidence, outputs, risks, nears, attention = [], [], [], [], [], []
    with torch.no_grad():
        for t, end in enumerate(batch["done"]):
            if t == 36:
                boundary = state.clone()
            obs = {k: v[t] for k, v in batch.items() if k != "done"}
            mean, state, aux = model.act(**obs, state=state)
            sample, fast, selected = model.sample_inplace(obs, fast, obs["fresh"].nonzero().flatten())
            torch.testing.assert_close(mean, sample, atol=2.e-6, rtol=2.e-5)
            torch.testing.assert_close(selected, aux["choice"])
            torch.testing.assert_close(model.risk_probabilities(fast), aux["future_prob"])
            torch.testing.assert_close(model.near_probabilities(fast), aux["near_prob"])
            choices.append(selected)
            evidence.append(model.foot_memory.cached(fast).clone())
            outputs.append(mean)
            attention.append(aux["sole_attention"])
            risks.append(aux["future_prob"])
            nears.append(aux["near_prob"])
            fast[end] = state[end] = 0.
    batch.update(choice=torch.stack(choices), foot_read=torch.stack(evidence))
    assert batch["choice"][:, 0].sum() > LONG
    assert not attention[40][2].any()
    assert not attention[RECENT-1][0, :, :LONG].any()
    assert attention[RECENT][0, :, :LONG].sum() > 0
    for start, memory in ((0, initial), (36, boundary)):
        data = {k: v[start:] for k, v in batch.items()}
        out = packed_replay(model, memory, data)
        for actual, expected in ((out["mean"], outputs), (out["sole_attention"], attention),
                                 (probabilities(out["future_logits"]), risks),
                                 (near_probabilities(out["timing_logits"]), nears)):
            torch.testing.assert_close(actual, torch.stack(expected[start:]), atol=1.e-5, rtol=1.e-4)
    out["mean"].sum().backward()
    assert model.sync_reader.local.weight.grad.abs().max() > 0.
    assert model.future_risk.predict[-1].weight.grad is None


@pytest.mark.parametrize("probe,limit", [("full", 32), ("recent", 16), ("latest", 1),
                                         ("no-query", 32), ("no-sole", 32)])
@torch.no_grad()
def test_no_hidden_slot_survives_probe(probe, limit):
    fixture = test_distill_d_replay.FootMemoryReplayTest()
    fixture.setUp()
    model = _model()
    model.sync_reader.probe = probe
    obs = {k: v[0] for k, v in fixture.batch.items() if k != "done"}
    state = model.initial(3)
    for _ in range(33):
        _, state, _ = model.sample_inplace(obs, state, [0, 1, 2])
    end = model.actor.cache_state_dim
    assert (state[:, end-32:end].sum(-1) == limit).all()
    sensors = torch.randn(3, 49) * .1
    _, sole, context, _ = model.sync_reader.online(model.actor, state, torch.zeros(3, model.actor.memory_dim),
                                                  sensors, torch.zeros(3))
    assert bool(sole.any()) == (probe != "no-sole")
    assert bool(context.any()) == (probe != "no-query")


def test_m_training_and_resume(monkeypatch, tmp_path):
    source, out, base = test_mix_g_train._training_fixture(monkeypatch, tmp_path)
    args = distill.options(base + ["--fresh-mix", "--variant", "H", "--profile", "m", "--perception-warmup",
                                   "--out", str(out), "--teacher", str(source), "--until", "18", "--stop-after", "13"])
    distill.train(args, tmp_path)
    resume = distill.options(base + ["--resume", str(out / "latest.pt"), "--preset", distill.SYNC_PRESET])
    distill.train(resume, tmp_path)
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 18 and rows[-1]["profile"] == "m"
    assert "near_hard_pred" not in rows[0] and "near_hard_pred" in rows[-1]
    assert rows[-1]["m_prior_attention"] > 0
    JointController.from_checkpoint(out / "student.pt")
    ck = torch.load(out / "student.pt", map_location="cpu", weights_only=True)
    ck["config"]["near_risk_steps"] = 3
    with pytest.raises(ValueError):
        JointStudent.from_payload(ck)


def test_single_gpu_plan_and_probe_guards(tmp_path):
    cli = ["--toy-root", str(tmp_path), "--teacher", "frozen.pt", "--out", str(tmp_path / "new")]
    schedule = list(distill_m.commands(distill_m.options(cli)))
    assert len(schedule) == 1 + 2 * len(distill_m.PROBES)
    args = distill.options(schedule[0][2])
    assert args.profile == "m" and args.perception_warmup and args.variant == "H"
    assert (args.num_envs, args.steps, args.batch_envs) == (1024, 128, 32)
    assert args.teacher_iteration == 22408 and args.stop_after == 2000
    for _, toys, cmd in schedule[1:]:
        test = distill.options(cmd)
        assert test.eval_student == args.out / "probe-002000.pt"
        assert test.eval_full_dr and not test.teacher and test.toys == toys
    with pytest.raises(SystemExit):
        distill.options(schedule[0][2] + ["--memory-probe", "no-sole"])
    with pytest.raises(SystemExit):
        distill.options(cli + ["--fresh-mix", "--variant", "E", "--profile", "m"])


def test_paired_eval_and_csv(monkeypatch, tmp_path):
    """Real evaluator and CSV runner. Only the physics and student file are stubbed."""
    from .test_distill_landings import _isolated
    monkeypatch.setitem(sys.modules, __package__ + ".distill_camera", SimpleNamespace(ToyCamera=object))
    report = _isolated("distill_rollout").report
    from .future_risk import forecast_report

    (tmp_path / "assets").mkdir()
    robot = tmp_path / "assets/t1.xml"
    robot.write_text("fixture")
    meta = dict(profile="m", sha256="same", iteration=800, frequency=3.2,
                config=dict(sync_read=True, vision_seed_mode="layout", robot_sha256=distill.digest(robot),
                            vision_geometry={"renderer": "warp_toy_mesh"}, teacher_speed=1., toy_shapes="rich",
                            gait="trot-precision", adaptive_speed=True, mixed_variant="H", candidate_lock="lock"))
    z = torch.zeros
    count = distill_m.LANES
    model = _model()

    def scene(args, seed, toys, teacher):
        assert teacher is None and args.packet_dr and args.full_share == 1.
        legs = SimpleNamespace(lo=model.lo, hi=model.hi, dynamics=SimpleNamespace(intensity=torch.ones(count)))
        return SimpleNamespace(legs=legs, begin_rollout=lambda _: None, fault_stats=dict)

    class Stream:
        def __init__(self, env, teacher, policy, *args, **kwargs):
            self.model = policy
            assert kwargs["heavy_probability"] == 1.
            assert teacher is None
            self.student_only = False

        def require_student_only(self):
            self.student_only = True

        def control_audit(self):
            assert self.student_only
            return dict(control_ticks=9, student_commands=9 * count, teacher_commands=0)

        def evaluate(self, check_camera):
            assert self.student_only
            check_camera(SimpleNamespace(visual=SimpleNamespace(enhanced=True, steps=torch.ones(count),
                                                               params={"strength": torch.ones(count)})))
            done = z(9, count, dtype=torch.bool)
            done[-1] = True
            obs = z(9, count, 4)
            obs[4, :, 2] = 70.
            data = z(9, count, 4, 2), obs, torch.ones_like(done), done, torch.zeros_like(done)
            self.near_forecast = forecast_report(*data, horizon=2)
            self.forecast = forecast_report(*data)
            self.landing = dict(landing_expected_count=4, landing_observed_count=3,
                                landing_observed_error_cm=3., landing_unsafe_count=1)
            gentle = 32 if self.model.sync_reader.probe == "no-sole" else 64
            return torch.tensor([count, count, 30, gentle, 0, 0, 0, 0, 100, 50.])

    def run(cmd):
        args = distill.options(cmd + ["--device", "cpu"])
        args.out.mkdir(parents=True)
        distill.evaluate(args)

    out = tmp_path / "test"
    monkeypatch.setitem(sys.modules, __package__ + ".distill_env", SimpleNamespace(scene=scene))
    monkeypatch.setitem(sys.modules, __package__ + ".distill_rollout", SimpleNamespace(Stream=Stream, report=report))
    monkeypatch.setattr(distill, "_close", lambda env: None)
    monkeypatch.setattr(distill, "read_student", lambda path: (_model(), meta))
    monkeypatch.setattr(distill, "main", run)
    distill_m.main(["--toy-root", str(tmp_path), "--checkpoint", "m.pt", "--out", str(out), "--densities", "4"])
    with (out / "memory.csv").open() as f:
        rows = {r["probe"]: r for r in csv.DictReader(f)}
    assert rows.keys() == distill_m.PROBES.keys()
    assert float(rows["no-sole"]["full_minus_probe_gentle_pp"]) == 25.
    assert float(rows["full"]["landing_coverage"]) == .75
    assert float(rows["full"]["hard_40_brier"]) < float(rows["full"]["hard_120_brier"])
    bad = json.loads((out / "probes/4/full/evaluation.json").read_text())
    legs = bad["results"][0]["layouts"][0]["forecast_40ms"]["previously_clear"]["hard_by_leg"]
    assert legs["RL"]["actual"] > 0 and legs["FL"]["actual"] == 0
    bad["results"][0]["layouts"][0]["seed"] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        distill_m.summarize(bad, 4, "full", 3, "same")


def test_sensor_only_controller_writes_history_and_clears_both_forecasts():
    from . import gait

    controller = JointController(_model(), frequency=3.2)
    packet = dict(omega=[0., .01, 0.], gravity=[0., 0., -1.], q=gait.HOME,
                  qd=[.1] * 12, command=[1., .1, 0., 1., 12.])
    depth = torch.full((190, 288), 1.5)
    for step in range(86):
        t = step * gait.DT
        frame = dict(depth_m=depth, depth_time_s=t - .04) if step % 5 == 0 else {}
        assert controller.step(time_s=t, **packet, **frame).shape == (12,)
    end = controller.policy.actor.cache_state_dim
    assert controller.memory[0, end - LONG - RECENT:end - RECENT].sum() == 2
    near = controller.near_probabilities()
    assert near.shape == (4, 2) and (near <= controller.risk_probabilities() + 1.e-6).all()
    controller.reset()
    assert not controller.memory.any()
    assert controller.near_probabilities() is None and controller.risk_probabilities() is None
