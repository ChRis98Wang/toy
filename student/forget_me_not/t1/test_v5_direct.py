"""CPU checks for the independent compact policy, rollout and two schedules."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from . import distill_ppo, mix_i, rl_clock, rl_finetune, rl_gait_init, v5_course
from .trajectory_guard import Guard, WINDOW


def _args(*extra):
    return rl_finetune.options(["--toy-root", str(Path(__file__).resolve().parents[3]),
                                "--v5-direct", "--plan", *extra])


def test_scratch_has_no_source_and_both_student_roles(monkeypatch):
    def no_load(*args, **kwargs):
        raise AssertionError("Fresh construction must not read any weights")
    monkeypatch.setattr(torch, "load", no_load)
    args = _args()
    m, ck = rl_gait_init.fresh(args)
    spec, _ = rl_finetune.configure(args, m, ck)
    assert spec["experiment"] == "V5-Direct" and spec["initialization"] == "random"
    assert ck["profile"] == "compact" and ck["iteration"] == 0 and spec["source_sha256"] is None
    assert args.num_envs == 1024 and args.iters == 50000 and spec["steps"] == 128
    assert m.risk_field.trajectory_footholds and m.risk_field.v5_foot_rank
    assert m.spatial_actor.motion.risk_grad_mode == "isolated" and spec["risk_field_detach_memory"]
    reader = m.spatial_actor.landing_reader
    assert reader.points == 10 and reader.frequency == m.foot_memory.frequency == 1.65
    assert reader.v4_beta == 0 and m.ik_alpha == 1.
    demo, sampled = mix_i.roles(args.num_envs, "late", args.seed, "cpu")
    assert not demo.any() and int(sampled.sum()) == 614
    assert torch.equal(distill_ppo.policy_mask(dict(takeover=demo, ppo_lane=sampled, valid=~demo)), sampled)


@pytest.mark.parametrize("illegal", [["old.pt"], ["--source-sha256", "old"], ["--direct-gait"],
                                      ["--trajectory-mode", "guided"], ["--gpus", "0,1", "--resume", "--out", "existing"]])
def test_reject_other_training_protocols(illegal):
    with pytest.raises(SystemExit):
        _args(*illegal)


def test_packed_replay_and_actor_boundary():
    from .packed import packed_replay
    from .test_k_actor import _collect
    model, _ = rl_gait_init.fresh(_args())
    batch, issued, _ = _collect(model)
    out = packed_replay(model, model.initial(3), batch)
    torch.testing.assert_close(out["mean"], issued, atol=5.e-6, rtol=1.e-4)
    out["mean"].square().sum().backward()
    assert model.actor.module[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.risk_field.parameters())
    assert all(p.grad is None for p in model.future_risk.parameters())


def test_fade_only_changes_actuators_and_zero_bypasses_nominal(monkeypatch):
    from . import nominal_gait
    from .test_nominal_gait import _obs, _FORWARD
    model, _ = rl_gait_init.fresh(_args())
    mean = torch.linspace(-1., 1., 60).reshape(5, 12)
    z, logp = distill_ppo.sample_action(mean, .18, torch.Generator().manual_seed(41))
    obs, cmd = _obs(torch.arange(5)*.1), _FORWARD.expand(5, 5)
    def decode():
        return model.decode(z, proprio=obs, command=cmd)
    before = decode()
    direct = (model.home + model.joint_scale*z).clamp(model.lo, model.hi)
    assert (before - direct).abs().max() > .1
    model.ik_fade = rl_clock.Fade(42500, 2500)
    torch.testing.assert_close(decode(), (before + direct)*.5)
    monkeypatch.setattr(nominal_gait, "nominal_action", lambda *args: pytest.fail("IK called at zero"))
    model.ik_fade = rl_clock.Fade(45000, 5000, 45000)
    assert torch.equal(model.decode(z), direct) and torch.equal(decode(), direct)
    assert torch.equal(logp, distill_ppo._log_prob(mean, z, .18))


def test_gated_fade_and_strict_pure_tail():
    f = rl_clock.Fade()
    for i in range(1, 50001):
        record = f.advance(i, False)
        if i <= 40000:
            assert f.alpha == 1.
        if i == 45000:
            assert record["ik_alpha"] == .0002 and f.alpha == 0.
        if i > 45000:
            assert record["ik_alpha"] == f.alpha == 0.
    assert f.pure_updates == 5000
    assert rl_clock.Fade.restore(dict(iteration=50000, ik_fade=f.dump())) == f
    with pytest.raises(ValueError):
        rl_clock.Fade.restore(dict(iteration=45000, ik_fade=rl_clock.Fade(45000, 4999).dump()))
    f = rl_clock.Fade(200)
    f.advance(201, True)
    assert f.alpha == .9998
    f.advance(202, False)
    assert f.alpha == .9998


def test_density_window_confidence_and_hysteresis():
    course = v5_course.Course(77)
    def window(n=16, goals=12, gentle=11, falls=0, consistent=.8, faults=0):
        row = dict(episodes=n, goals=goals, gentle_goals=gentle, falls=falls, outside=0, faults=faults)
        for _ in range(v5_course.WINDOW):
            layout = course.layout()
            assert layout.full == layout.heavy == 1. and layout.beta == 0.
            report = course.advance(course.iteration+1, row, 1024, consistent)
        return report["gait_decision"]
    assert course.layout().toys == 0 and not course.fading
    assert window(10, 10, 10) == "insufficient"
    assert window() == "pass"
    for kw in (dict(goals=10, gentle=10), dict(gentle=5), dict(falls=2), dict(consistent=.69), dict(faults=1)):
        assert window(**kw) == "hold" and not course.fading
    for count in (1, 2, 4, 8, 16, 24, 48, 80):
        assert window() == "pass" and not course.fading
        assert window() == "promote" and course.fading and course.layout().toys == count
        assert course.previous().toys < count
    assert window(falls=2) == "hold" and course.layout().toys == 80
    assert window(falls=2) == "demote" and course.layout().toys == 48
    ck = dict(iteration=course.iteration, gait_course=course.dump(),
              config=dict(rl_finetune=dict(gait_schedule=v5_course.VERSION, seed=77)))
    assert v5_course.Course.restore(ck) == course


def test_per_leg_readiness_and_partial_restore():
    reader = SimpleNamespace(v4_beta=torch.tensor(0.))
    guard = Guard("normal")
    guard.rows = [[8., 7., 2., 2., 2., 0., 2., 2., 2., 0.] for _ in range(WINDOW)]
    guard.activate(reader, False)
    assert not guard.stats["v4_ready"] and not reader.v4_beta
    for row in guard.rows:
        row[5], row[9] = 2., 2.
    guard.activate(reader, False)
    assert guard.stats["v4_ready"] and reader.v4_beta.item() == pytest.approx(2./WINDOW)
    guard.pending = torch.tensor(guard.rows[0], dtype=torch.double)
    restored = Guard("normal")
    restored.restore(guard.dump(), reader, "cpu")
    assert restored.dump() == guard.dump()
    with pytest.raises(ValueError):
        restored.restore(dict(guard.dump(), beta=2.), reader, "cpu")
    with pytest.raises(ValueError, match="per-foot"):
        restored.restore(dict(guard.dump(), stats=dict(guard.stats, v5_rr_prior_groups=0)), reader, "cpu")
    restored.activate(reader, True)
    assert reader.v4_beta == 0.


def test_direct_clock_swing_latch_zero_equivalence_and_isolation():
    from .test_trajectory_bias import _sample
    hz = rl_clock.HZ
    assert rl_clock.path_phase(torch.tensor([.0, .102, .104, .20, .21])).tolist() == [False, False, True, True, False]
    m, _ = rl_gait_init.fresh(_args())
    reader = m.spatial_actor.landing_reader
    _, _, f, valid, sensors = _sample(10, hz=hz, start=.135)
    read = f.masked_fill(~valid, -1.).reshape(10, 1, 4, 10, 16)
    read[1:] = -1
    head = torch.zeros(10, 1, reader.query.in_features-49, requires_grad=True)
    read.requires_grad_()
    off, _ = reader(head, sensors, read, bias_mode="off")
    zero, tail = reader(head, sensors, read)
    assert torch.equal(off, zero) and not tail.any()
    reader.v4_beta.fill_(2.)
    guided, tail = reader(head, sensors, read)
    delta = (guided - off)[:, 0, 0].abs().sum(-1)
    assert (delta[1:9] > 0.).all() and (delta[1:9].diff() < 0.).all()
    assert not delta[-1] and not tail[0, 0].any()
    guided.square().sum().backward()
    assert read.grad is None and reader.kv.weight.grad.abs().sum() > 0.


def test_clear_fan_is_locked_and_independent_of_toys():
    from t1.course import FAN_HALF_WIDTH, FINISH, SQUARE_START, layout
    from t1.task import ToyFootprint
    from t1.waypoints import FanSampler
    from .distill_env import clear_waypoint
    n = 2048
    p = torch.zeros(n, 3)
    p[:, 0] = torch.linspace(-.95, FINISH+.2, n)
    p[:, 1] = .82 * torch.arange(n).sin()
    rays = FanSampler(6613, False, "cpu").initial((p, torch.eye(3).expand(n, -1, -1)))
    target = clear_waypoint(rays)
    assert torch.equal(target[:, 2:], rays[:, 2:])
    assert torch.equal(clear_waypoint(target), target)
    assert (target[:, 0] > p[:, 0]).all()
    final = rays[:, 0] > FINISH
    assert torch.equal(target[final], rays[final])
    assert (target[:, 0] >= SQUARE_START).sum() > n // 2
    for seed in range(10):
        toys = layout(seed, 80, "deploy", FAN_HALF_WIDTH, "rich", front_square=True)
        assert not ToyFootprint(toys, "cpu").contains(target[:, :2]).any()


def test_production_anchor_rotation_intersects_commanded_foot_queries():
    from .fork_supervision import Collector
    from .vision_dr import V25_RAMP_STEPS
    from .trajectory_bias import _phase
    from .test_nominal_gait import _obs
    from . import nominal_gait
    from .fork_actions import early_swing
    model, _ = rl_gait_init.fresh(_args())
    curve = nominal_gait._geometry(torch.device("cpu"))[0]
    task = SimpleNamespace(gait=curve, advance=lambda phase: (phase + rl_clock.HZ*.02) % 1.)
    audit = Collector.__new__(Collector)
    audit.v5_direct = True
    seen = torch.zeros(4, dtype=torch.long)
    for i in range(v5_course.LAYOUT):
        initial = (torch.tensor([0., .5, .25, .25, .25]) + 128*i*rl_clock.HZ*.02) % 1.
        audit.schedule(128, V25_RAMP_STEPS + i*128, phase=initial,
                       sampled=torch.tensor([False, False, True, True, True]))
        assert 6 <= audit.start <= 118
        phase = (initial[:2] + audit.start*rl_clock.HZ*.02) % 1.
        legs = SimpleNamespace(phase=phase, task=task)
        can_fork = early_swing(legs, torch.zeros(2, 4))
        sensors = torch.cat((_obs(phase), torch.zeros(2, 5)), -1)
        upcoming, _ = _phase(sensors, rl_clock.HZ)
        _, _, active = model.risk_field.paths.features(
            sensors, torch.zeros(2, 3), torch.zeros(2, 12), torch.zeros(2, 160), model.home, rl_clock.HZ)
        assert torch.equal(can_fork, active) and torch.equal(active, rl_clock.path_phase(upcoming))
        seen += can_fork.sum(0)
    assert (seen == v5_course.LAYOUT).all()
