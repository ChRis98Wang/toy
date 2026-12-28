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
    anchor = dict(queued=torch.zeros(3, 12), usable=torch.tensor([True, False, True]),
                  low=torch.tensor([.2, .2, .2]), high=torch.tensor([.3, .2, .3]))
    outcome = dict(peak=[1., 60., 120.], progress=[.01, .02, .03], failed=[False, False, True])
    args = SimpleNamespace(layouts=1, num_envs=3, toys=80)
    sha = hashlib.sha256(b"test").hexdigest()
    seed = 891730

    def rows(other):
        return list(pairs._rows(args, sha, seed, validation.anchor_tick(seed), other, outcome, outcome))

    records = rows(anchor)
    assert [r["lane"] for r in records] == [0, 2]
    assert records[1]["minus_failed"] is True
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    assert validation._read(path, sha)[0][seed][2]["minus_peak"] == 120.
    anchor["usable"].zero_()
    with pytest.raises(RuntimeError, match="No distinct"):
        rows(anchor)


@torch.no_grad()
def test_intervention_uses_actual_motion_full_memory_before_delay_then_releases():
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
    stats, (low, high) = pairs._proposals(probe, head, .02, 0)
    assert stats["usable"].all() and (stats["low"] < stats["high"]).all()
    torch.testing.assert_close((low + high) / 2., restored)
    assert not torch.equal(low, high)
    assert not model.future_risk._forward_pre_hooks and not model.actor.module._forward_hooks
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
