"""No physical evidence is produced by these CPU tests."""
from types import SimpleNamespace
import hashlib
import json

import pytest
import torch

from . import action_risk, action_risk_validation as validation
from . import k_action_pairs as pairs


def test_horizon_includes_terminal_and_sixth_tick_but_no_reset_samples():
    window = []
    for t in range(6):
        done = torch.tensor([t == 1, t == 0, False])
        failed = torch.tensor([t == 1, t == 1, False])
        peak = torch.tensor([t * 80., t * 100., t * 15.])
        window.append((done, failed, torch.ones(3), peak))
    assert pairs._outcome(window) == dict(peak=[80., 0., 75.], failed=[True, False, False],
                                          progress=[2., 1., 6.])
    with pytest.raises(ValueError, match="Incomplete"):
        pairs._outcome(window[:-1])
    window[-1][-1][1] = torch.nan
    with pytest.raises(RuntimeError, match="Invalid"):
        pairs._outcome(window)


def test_disjoint_from_entire_training_schedule():
    cfg = dict(seed=90, layout_iters=25, mixed_schedule=dict(end=51))
    for first, count in [(89, 2), (90, 1), (92, 1)]:
        with pytest.raises(ValueError, match="overlap"):
            pairs._check_seeds(cfg, first, count)
    pairs._check_seeds(cfg, 93, 1)
    pairs._check_seeds(cfg, 89, 1)


def test_gate_reads_only_exactly_matched_complete_exports(tmp_path):
    anchor = dict(usable=torch.tensor([True, False, True]), tracking_gap_rad=torch.tensor([.025, .055, .095]),
                  minus_prob=torch.tensor([.2, .2, .2]), plus_prob=torch.tensor([.3, .2, .3]),
                  half_minus_prob=torch.tensor([.22, .2, .22]), half_plus_prob=torch.tensor([.28, .2, .28]))
    outcome = dict(peak=[1., 60., 120.], progress=[.01, .02, .03], failed=[False, False, True])
    outcomes = dict(minus=outcome, plus=outcome, half_minus=dict(outcome, peak=[1., 2., 46.]), half_plus=outcome)
    args = SimpleNamespace(layouts=1, num_envs=3, toys=80)
    sha = hashlib.sha256(b"test").hexdigest()
    seed = 891730

    def rows(other):
        return list(pairs._rows(args, sha, seed, validation.anchor_tick(seed), other, outcomes))

    records = rows(anchor)
    assert [r["lane"] for r in records] == [0, 2]
    assert records[1]["minus_failed"] is True
    assert records[1]["tracking_gap_rad"] == pytest.approx(.095)
    assert records[1]["half_minus_peak"] == 46.
    assert records[1]["half_plus_prob"] == pytest.approx(.28)
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    assert validation._read(path, sha)[0][seed][2]["minus_peak"] == 120.
    anchor["usable"].zero_()
    with pytest.raises(RuntimeError, match="No distinct"):
        rows(anchor)


@torch.no_grad()
def test_intervention_uses_actual_motion_full_memory_before_delay_then_releases(monkeypatch):
    from . import spatial_actor
    from .test_distill_d_replay import FootMemoryReplayTest
    from .test_foot_action_ablation import student
    from .train import _sample_action

    fixture = FootMemoryReplayTest()
    fixture.setUp()
    obs = {key: value[0] for key, value in fixture.batch.items() if key != "done"}
    model = spatial_actor.install(student(), 3.2, "full", motion_k=True).eval()
    head = action_risk.ActionRisk(model.actor.memory_dim).eval()
    head.net[-1].bias[1:].fill_(.1)

    class SyntheticSensors:
        def _student(self, legs, measured, steps, *, state=None):
            # Deliberately split so a tap that retains only the last chunk fails.
            mean, _, _ = _sample_action(model, obs, model.initial(3), [0, 1, 2], width=2)
            return model.decode(mean), obs

    legs = SimpleNamespace(student_only=False, policy_state=lambda: None)
    probe = SyntheticSensors()
    probe.env = SimpleNamespace(legs=legs)
    probe.teacher = probe.ppo = probe._student_commands = None
    probe.model = model
    restored, _ = probe._student(legs, None, 0)
    probe.reset = torch.tensor([False, True, False])
    stats, targets = pairs._proposals(probe, head, .02, 0)
    assert stats["usable"].tolist() == [True, False, True]
    q = obs["proprio"]
    torch.testing.assert_close(stats["tracking_gap_rad"], (q[:, 6:18] - q[:, 30:42] * model.joint_scale).abs().mean(-1))
    for prefix in ("", "half_"):
        low, high = targets[prefix + "minus"], targets[prefix + "plus"]
        assert (stats[prefix + "minus_prob"] < stats[prefix + "plus_prob"]).all()
        torch.testing.assert_close((low + high) / 2., restored)
        assert torch.equal(low[1], restored[1]) and torch.equal(high[1], restored[1])
        assert not torch.equal(low, high)
    torch.testing.assert_close(targets["half_plus"] - targets["half_minus"], (targets["plus"] - targets["minus"]) * .5)

    intervention = action_risk.intervention

    def one_invalid(*args, radius):
        minus, plus, usable, lo, hi = intervention(*args, radius=radius)
        if radius == .5:
            usable[2] = False
        return minus, plus, usable, lo, hi

    monkeypatch.setattr(action_risk, "intervention", one_invalid)
    stats, targets = pairs._proposals(probe, head, .02, 0)
    assert stats["usable"].tolist() == [True, False, False]
    assert all(torch.equal(v[2], restored[2]) for v in targets.values())
    assert not model.future_risk._forward_pre_hooks and not model.actor.module._forward_hooks

    # A strictly increasing synthetic hazard for the last innovation. The
    # initial raw actions coincide, so a first-tick eligibility test is wrong.
    seq = pairs.multi_action.SequenceRisk(model.actor.memory_dim).eval().requires_grad_(False)
    seq.effect.weight.zero_()
    seq.effect.weight[0, -1] = 1.
    seq.hazard[0].weight.zero_()
    seq.hazard[0].weight[0, 0] = 1.
    seq.hazard[-1].weight.zero_()
    seq.hazard[-1].weight[0, 0] = 1.
    stats, targets = pairs._proposals(probe, seq, .02, 0)
    assert stats["usable"].tolist() == [True, False, True]
    assert set(targets) == set(pairs.multi_validation.ARMS)
    assert all(t.noise.shape == (3, 10, 12) and not t.noise[1].any() for t in targets.values())
    assert not targets["nominal"].noise.any()
    torch.testing.assert_close(targets["plus"].noise, -targets["minus"].noise)
    torch.testing.assert_close(targets["plus"].noise, 2 * targets["half_plus"].noise)
    assert not model.future_risk._forward_pre_hooks and not model.actor.module._forward_hooks

    args = SimpleNamespace(layouts=1, num_envs=3, toys=48)
    outcome = dict(leg_peak=[[1., 0., 70., 2.]] * 3, peak=[70.] * 3, limb_peak=[150.] * 3,
                   landed=[[False, True, True, False]] * 3, landed_toy=[[False, False, True, False]] * 3,
                   failed=[False] * 3, progress=[.05] * 3)
    rows = list(pairs._rows(args, "a" * 64, 891730, validation.anchor_tick(891730),
                            stats, dict.fromkeys(targets, outcome)))
    assert [r["lane"] for r in rows] == [0, 2]
    for row in rows:
        pairs.multi_validation._check(row, "a" * 64)
        assert row["horizon_ticks"] == 10 and row["unusable"] == 1
        assert row["nominal_leg_peak"] == [1., 0., 70., 2.]
        assert row["nominal_limb_peak"] == 150. and row["nominal_landed_toy"][2] is True
        assert row["minus_prob"] < row["nominal_prob"] < row["plus_prob"]
    legs.student_only = True
    with pytest.raises(RuntimeError, match="separate frozen"):
        pairs._proposals(probe, head, .02, 0)


def test_fork_rewinds_live_mjwarp_integration_and_mutable_sensor_clocks():
    import numpy as np
    mjw = pytest.importorskip("mujoco_warp")
    mujoco = pytest.importorskip("mujoco")
    wp = pytest.importorskip("warp")

    def fields(*names, **kwargs):
        return SimpleNamespace(**{name: torch.ones(2) for name in names}, **kwargs)

    wp.init()
    with wp.ScopedDevice("cpu"):
        native = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><joint type="hinge"/><geom type="box" size=".1 .2 .1"/>'
            '</body></worldbody></mujoco>')
        data = mjw.make_data(native, nworld=2)
        sim = fields(wp_data=data, wp_model=mjw.put_model(native), mj_model=native,
                     num_envs=2, model=fields("body_mass"))
        fb = fields("previous_target", "age", "cmd_ticks", "obs_ticks",
                    previous=(torch.ones(2),), sensed=None, _noise_rng=torch.Generator())
        legs = fields("phase", "route", _observed=(torch.ones(2),), did_reset=False,
                      dynamics=fields("tick", "start", "period", "pulse"), feedback=fb,
                      sensor_history=fields("history", "valid", pending=None, rng=torch.Generator()),
                      episodes=fields("active_peak", "steps"))
        env = fields("episode_length_buf", sim=sim, legs=legs, tick=55)
        cam = fields("image", "poses", "_speeds", "depth_age_s", ticks=np.ones(2), _stamp=np.ones(2),
                     stress=fields("holes", noise=torch.Generator()), visual=fields("steps", "previous"))
        nav = fields("tick", "stamp", "history", "held", preview=None, rng=torch.Generator())
        stream = fields("state", "previous_pose", "previous_q", "reset", env=env, camera=cam, navigation=nav)
        fork = pairs._Fork(stream)
        expected = torch.rand(4, generator=nav.rng)
        for x in (wp.to_torch(data.qpos), wp.to_torch(data.qacc_warmstart), wp.to_torch(data.xfrc_applied),
                  stream.state, legs.feedback.previous_target, legs.dynamics.start, legs._observed[0],
                  cam.poses, cam.visual.previous, cam.stress.holes):
            x.add_(3.)
        cam.ticks += 5
        env.tick += 6
        fork.rewind()
        assert wp.to_torch(data.qpos).eq(0.).all()
        assert wp.to_torch(data.qacc_warmstart).eq(0.).all()
        assert wp.to_torch(data.xfrc_applied).eq(0.).all()
        for x in (stream.state, legs.feedback.previous_target, legs.dynamics.start, legs._observed[0],
                  cam.poses, cam.visual.previous, cam.stress.holes):
            assert x.eq(1.).all()
        assert (cam.ticks == 1).all() and env.tick == 55
        assert torch.equal(torch.rand(4, generator=nav.rng), expected)
        sim.model.body_mass.add_(1.)
        with pytest.raises(RuntimeError, match="Physical DR changed"):
            fork.rewind()


def test_only_first_command_is_intervened_and_last_tick_is_scored():
    ticks = []
    legs = SimpleNamespace(did_reset=False)
    env = SimpleNamespace(legs=legs, numeric_resets=0)

    def step(target):
        ticks.append(target)
        legs.target = target
        env.legs.transition = {"done": torch.tensor([False])}
        legs.info = dict(fall=torch.tensor([False]), outside=torch.tensor([False]), timeout=torch.tensor([False]),
                         step_dx_m=torch.tensor([.1]), leg_toy_peak_n=torch.tensor([[1., 2., 3., 11. * len(ticks)]]))

    env.step = step
    stream = SimpleNamespace(env=env, _step=lambda tick, beta: step(tick))
    outcome = pairs._measure(stream, 99, 0)
    assert ticks == [99, 1, 2, 3, 4, 5]
    assert outcome["peak"] == [66.] and outcome["progress"] == pytest.approx([.6])


def test_repeat_control_cannot_change_label_failure_or_progress():
    sample = dict(peak=[60.], progress=[.032], failed=[False])
    pairs._check_repeat(sample, dict(sample, progress=[.03201]))
    for difference in (dict(peak=[60.001]), dict(progress=[.0322]), dict(failed=[True])):
        with pytest.raises(RuntimeError, match="Identical command"):
            pairs._check_repeat(sample, {**sample, **difference})


def test_both_radii_and_repeat_use_same_start(monkeypatch):
    stream = SimpleNamespace(state=17)
    seen = []

    class Fork:
        def __init__(self, stream):
            self.stream, self.saved = stream, stream.state

        def rewind(self):
            self.stream.state = self.saved

    def measure(stream, target, tick, *, initial):
        assert initial is None
        assert stream.state == 17 and tick == 122
        seen.append(target)
        stream.state += 6
        return dict(peak=[target], failed=[False], progress=[.1])

    monkeypatch.setattr(pairs, "_Fork", Fork)
    monkeypatch.setattr(pairs, "_measure", measure)
    targets = dict(minus=10., plus=20., half_minus=12.5, half_plus=17.5)
    results = pairs._measure_pairs(stream, targets, 122)
    assert seen == [10., 10., 20., 12.5, 17.5]
    assert {k: result["peak"][0] for k, result in results.items()} == targets


def test_reactive_tapes_rewind_nominal_and_score_each_leg_through_terminal(monkeypatch):
    initial = torch.tensor([[300., 0., 0., 0.], [0., 0., 0., 300.]])
    legs = SimpleNamespace(did_reset=False, info=dict(sole_surface_peak_n=initial))
    env = SimpleNamespace(legs=legs, numeric_resets=0)
    stream = SimpleNamespace(env=env, model=SimpleNamespace(decode=lambda x: x),
                             previous_q=torch.zeros(2, 12))
    records = []

    class Fork:
        def __init__(self, stream):
            assert not stream.previous_q.any()
            records.append([])

        def rewind(self):
            stream.previous_q.zero_()

    def read(stream, tick):
        assert tick == 122 + len(records[-1])
        return None, stream.previous_q + .01, None, None

    def step(command):
        records[-1].append(command.clone())
        i = len(records[-1])
        legs.target = command
        legs.transition = dict(done=torch.tensor([i == 2, False]))
        initial.zero_()  # a reused graph buffer must not change the anchor
        # Lane 0: continuing FL stance, FR first lands at termination. Discard
        # later arrivals. Lane 1: RL first lands on floor, then on a toy.
        toy = torch.tensor([[0., i * 50. if i >= 2 else 0., 400. if i >= 3 else 0., 0.],
                            [0., 0., i * 7. if i >= 3 else 0., i * 11. if i >= 2 else 0.]])
        surface = toy.clone()
        if i <= 2:
            surface[0, 0] = 300.
        if i == 1:
            surface[1, 2] = 300.
        limb = toy.clone()
        limb[1, 0] = 150.  # shank hits a toy without any sole contact
        legs.info = dict(fall=legs.transition["done"], outside=torch.zeros(2, dtype=torch.bool),
                         timeout=torch.zeros(2, dtype=torch.bool), step_dx_m=torch.ones(2),
                         sole_toy_peak_n=toy, sole_surface_peak_n=surface, leg_toy_peak_n=limb)

    env.step = step
    monkeypatch.setattr(pairs, "_Fork", Fork)
    monkeypatch.setattr(pairs, "_read_student", read)
    radii = [0., -1., 1., -.5, .5]
    targets = {arm: pairs._Tape(torch.zeros(2, 12), torch.full((2, 10, 12), r), .2)
               for arm, r in zip(pairs.multi_validation.ARMS, radii, strict=True)}
    outcomes = pairs._measure_pairs(stream, targets, 122)
    assert set(outcomes) == set(targets)
    for trajectory, radius in zip(records, [0., *radii], strict=True):
        assert len(trajectory) == 10
        torch.testing.assert_close(trajectory[-1], torch.full((2, 12), .09 + 2. * radius))
    for result in outcomes.values():
        assert result == dict(leg_peak=[[0., 100., 0., 0.], [0., 0., 70., 110.]],
                              limb_peak=[100., 150.],
                              landed=[[False, True, False, False], [False, False, True, True]],
                              landed_toy=[[False, True, False, False], [False, False, False, True]],
                              peak=[100., 110.], progress=[2., 10.], failed=[True, False])
    # A changed leg must invalidate A/A, even when the union stays positive.
    altered = [[0., 100., 0., 0.], [0., 0., 60., 110.]]
    with pytest.raises(RuntimeError, match="leg verdict"):
        pairs._check_repeat(result, dict(result, leg_peak=altered))
    for key in ("landed", "landed_toy"):
        with pytest.raises(RuntimeError, match="landing"):
            pairs._check_repeat(result, dict(result, **{key: [[False] * 4] * 2}))
    with pytest.raises(RuntimeError, match="limb verdict"):
        pairs._check_repeat(result, dict(result, limb_peak=[60., 150.]))
    light = [[.5001, 100., 0., 0.], result["leg_peak"][1]]
    with pytest.raises(RuntimeError, match="leg verdict"):
        pairs._check_repeat(result, dict(result, leg_peak=light))


@pytest.mark.parametrize("channel", ("initial", "surface", "limb", "toy"))
def test_invalid_sole_measurement_is_rejected(channel):
    done = torch.zeros(1, dtype=torch.bool)
    forces = {key: torch.zeros(1, 4) for key in ("initial", "surface", "limb", "toy")}
    forces[channel][0, 1] = torch.nan
    step = (done, done, torch.zeros(1), forces["toy"], forces["surface"], forces["limb"])
    with pytest.raises(RuntimeError, match="Invalid physical"):
        pairs._outcome([step] * 10, multistep=True, initial=forces["initial"])
