"""Soft Trot shaping on real tensor paths, including the Warp contact reducer."""
from types import SimpleNamespace
import sys

import pytest
import torch

from t1.gait import PrecisionTrot
from t1.gait_cost import GaitEnvelope
from . import distill_rollout
from .rl_gait_reward import apply_guidance, snapshot
from .test_distill_starts import reset_controller  # noqa: F401


def _task():
    gait = PrecisionTrot("cpu")
    xy = torch.tensor([[.18, .16], [.18, -.16], [-.18, .14], [-.18, -.14]])
    envelope = GaitEnvelope(gait, xy + torch.tensor([gait.stride / 2, 0.]), xy[:, 1])
    return SimpleNamespace(gait=gait, envelope=envelope)


def _batch(phase):
    task = _task()
    shape = phase.shape
    support = task.gait.contact_clock(phase)[0] > .5
    feet = torch.cat((task.envelope.center.expand(*shape, 4, 2), .04 * ~support[..., None]), -1)
    sample = snapshot(phase, 40. * support, feet, torch.tensor([0., 0., .38]).expand(*shape, 3),
                      torch.eye(3).expand(*shape, 3, 3), torch.zeros(*shape, 12), torch.full(shape, .01))
    return dict(gait_sample=sample, reward=torch.zeros_like(phase), valid=torch.ones_like(phase).bool(),
                ppo_lane=torch.zeros_like(phase).bool(), takeover=torch.zeros_like(phase).bool(),
                sole_toy_peak_n=torch.zeros(*shape, 4))


def test_soft_clock_and_deadlock():
    task = _task()
    phase = (torch.arange(125)[:, None] * .064) % 1.
    perfect = _batch(phase)
    planted = _batch(phase)
    planted["gait_sample"][..., 1:5] = 45.
    planted["gait_sample"][..., 7:17:3] = 0.
    planted["gait_sample"][..., -1] = 0.
    a = apply_guidance(task, perfect, 1.)
    b = apply_guidance(task, planted, 1.)
    assert .91 < a["gait_consistency"] < .94
    assert b["gait_consistency"].item() == pytest.approx(.60, abs=.001)
    assert a["gait_swing_unloaded"] == a["gait_stance_support"] == b["gait_stance_support"] == 1.
    assert b["gait_swing_unloaded"] == 0.
    assert a["gait_swing_clearance_m"].item() == pytest.approx(.04)
    assert 0. <= a["gait_cost"] < b["gait_cost"] < .017


def test_toy_load_mask_role_and_fade():
    # FL / RR at mid-swing. Only the first two lanes may affect the gate.
    phase = torch.full((1, 6), .31)
    for weight in (.05, 1.):
        b = _batch(phase)
        b["valid"][0, 4] = False
        b["takeover"][0, 5] = True
        b["gait_sample"][0, 4] = float("nan")
        b["ppo_lane"][0, 2:5] = True
        b["sole_toy_peak_n"][0, [1, 3, 5]] = 30.
        b["gait_sample"].requires_grad_()
        scores = apply_guidance(_task(), b, weight)
        assert scores["gait_leg_ticks"] == 8
        assert scores["gait_consistency"] == scores["gait_stance_support"] == scores["gait_swing_unloaded"] == .5
        assert "gait_sample" not in b and not b["reward"].requires_grad
        assert b["reward"].nonzero().tolist() == [[0, 3]]
        assert b["reward"][0, 3].item() == pytest.approx(-weight * .0105)
        assert scores["gait_ppo_cost"] == scores["gait_cost"]
    with pytest.raises(ValueError, match="weight"):
        apply_guidance(_task(), _batch(phase), float("nan"))


def test_cost_responds_to_motion_and_is_heading_invariant():
    task = _task()
    b = _batch(torch.full((1, 8), .31))
    b["ppo_lane"].fill_(True)
    data = b["gait_sample"][0]
    delta = torch.tensor([2., 3., 0.])
    rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    data[1, 5:17] = (data[1, 5:17].view(4, 3) @ rotation.T + delta).flatten()
    data[1, 17:20] += delta
    data[1, 20:29] = rotation.flatten()
    data[2, 7] = .005   # dragging FL
    data[3, 6] += .2    # excessive splay
    data[4, 19] = .23   # very low base
    data[5, 29:41] = .5  # rapid actual joint motion
    data[6, -1] = 0.    # no waypoint progress
    data[7, 2] = 2.     # FR below required support
    faded = {key: value.clone() for key, value in b.items()}
    apply_guidance(task, b, 1.)
    apply_guidance(task, faded, .05)
    assert not b["reward"][0, :2].any()
    assert (b["reward"][0, 2:] < 0.).all()
    assert (b["reward"] >= -.017).all()
    assert torch.equal(faded["reward"][0, 3:7], b["reward"][0, 3:7])
    assert torch.allclose(faded["reward"][0, [2, 7]], .05 * b["reward"][0, [2, 7]])


def test_real_t1_batched_clock_and_sole_height():
    from t1.task import Task

    task = Task("cpu", toys=4, dr_profile="deploy", waypoint_mode="fan", toy_shapes="rich",
                gait="trot-precision", frequency=3.2, duty=.6, speed=1., adaptive_speed=True)
    phase = task.advance(torch.arange(6).view(2, 3) * .064)
    p = torch.tensor([0., 0., .40]).expand(2, 3, 3)
    R = torch.eye(3).expand(2, 3, 3, 3)
    q = task.home.expand(2, 3, 14)
    feet = task.feet((p, R, None, None, q, None))
    assert feet.shape == (2, 3, 4, 3)
    assert feet[..., 2].abs().max() < 1.e-4
    expected, _ = task.gait.contact_clock(phase)
    assert expected.shape == (2, 3, 4)
    b = _batch(phase)
    b["gait_sample"] = snapshot(phase, 40. * (expected > .5), feet, p, R,
                                torch.zeros(2, 3, 12), torch.zeros(2, 3))
    stats = apply_guidance(task, b, 1.)
    assert torch.allclose(stats["gait_consistency"], torch.maximum(expected, 1. - expected).mean())
    assert stats["gait_leg_ticks"] == 24 and torch.isfinite(stats["gait_cost"])


def test_collect_excludes_rejected_lanes_and_drops_snapshot(monkeypatch):
    s = distill_rollout.Stream.__new__(distill_rollout.Stream)
    s.rl_only = s.motion_k = s.fast = s.spatial_actor = True
    s.dagger_mse = s.fade_distill = s.adaptive = s.sample_lock = False
    s.gait_weight = .5
    s.teacher = None
    s.ppo = True
    s.ppo_lanes = torch.tensor([False, False, True])
    s.model = SimpleNamespace(value=lambda *args: torch.zeros(3))
    s.state = torch.zeros(3, 1)
    s.reset = torch.zeros(3, dtype=torch.bool)
    legs = SimpleNamespace(task=_task(), did_reset=False, info={}, policy_state=lambda: None,
                           dynamics=SimpleNamespace(intensity=torch.ones(3)))
    s.env = SimpleNamespace(legs=legs, device="cpu", rejected={1})
    s.camera = SimpleNamespace(fresh_device_ids=torch.arange(3), fresh_ids=[0, 1, 2], visual=None)
    s._sensors = lambda *a, **k: dict(proprio=torch.zeros(3, 44), command=torch.zeros(3, 5))
    monkeypatch.setattr(distill_rollout, "_physical_dr", lambda legs: {})

    def fake_step(tick, beta):
        row = _batch(torch.full((3,), .31))
        row["sole_toy_peak_n"][1:] = 50.
        row.update(ppo_lane=s.ppo_lanes, depth=torch.zeros(3, 4, 5),
                   body_peak_n=torch.zeros(3), wheel_peak_n=torch.zeros(3, 2))
        return row

    s._step = fake_step
    _, batch, stats = s.collect(2, 0, 0.)
    assert stats["gait_leg_ticks"] == 8 and stats["gait_consistency"] == 1.
    assert stats["gait_cost"] == 0 and stats["gait_ppo_cost"] == pytest.approx(.00525)
    assert "gait_sample" not in batch and "gait_consistency" not in stats["domain"]
    assert batch["reward"].nonzero().tolist() == [[0, 2], [1, 2]]


@pytest.fixture
def warp_modules():
    return pytest.importorskip("warp"), pytest.importorskip("mujoco_warp")


def test_solved_floor_load_pre_reset(warp_modules, reset_controller, monkeypatch):
    # The reset fixture intentionally substitutes a stub during Lab import.
    wp, mjw = warp_modules
    monkeypatch.setitem(sys.modules, "warp", wp)
    from qyro_t1.lab_contacts import FastContacts
    from qyro_t1.contacts import ToyEpisodes

    wp.init()
    legs = reset_controller
    n = legs.n
    legs.labels = legs.foothold_labels = legs.terrain_labels = legs.contact_labels = False
    legs.lo, legs.hi = -1., 1.
    legs.actuated = torch.tensor([*range(9), 10, 11, 12])
    legs.task = _task()
    legs.task.advance = lambda phase: (phase + .064) % 1.
    legs.task.feet = lambda state: torch.zeros(n, 4, 3)
    legs.task.half_width, legs.task.finish_lead_m, legs.task.fan_fov_deg = 1., .15, 112
    legs.motion_k = True
    legs._env = SimpleNamespace(episode_length_buf=torch.zeros(n), max_episode_length=10)
    legs.dynamics.apply = lambda rotation: None
    legs.episodes = ToyEpisodes(n, "cpu", 1, .004)
    legs.wheel_labels = SimpleNamespace(begin_step=lambda: None, sample=lambda *_: None)
    legs.cfg = SimpleNamespace(limit_n=.5)
    # Floor, toy, four feet, inboard housing.
    legs.groups = torch.tensor([-1, -2, 0, 1, 2, 3, 6])
    legs.toy_indices = torch.tensor([-1, 0, -1, -1, -1, -1, -1])
    pairs = torch.tensor([[0, 2], [1, 2], [3, 1], [4, 0], [0, 5], [0, 6]], dtype=torch.int32)
    frames = torch.zeros(len(pairs), 3, 3)
    frames[:, 0, 2] = torch.tensor([1., 1., -1., -1., 0., 1.])
    frames[4, 0, 0] = 1.  # RR side friction is not support
    contact = SimpleNamespace(geom=wp.from_torch(pairs, dtype=wp.vec2i),
                              frame=wp.from_torch(frames, dtype=wp.mat33),
                              worldid=wp.zeros(len(pairs), dtype=int, device="cpu"))
    count = torch.tensor([len(pairs)], dtype=torch.int32)
    legs.sim = SimpleNamespace(wp_model=None, wp_data=SimpleNamespace(nacon=wp.from_torch(count),
                                                                     contact=contact))
    legs.wp_ids = None
    legs.raw = wp.zeros(len(pairs), dtype=wp.spatial_vector, device="cpu")
    monkeypatch.setattr(mjw, "contact_force", lambda *_: None)
    legs.fast_contacts = fast = FastContacts(legs)
    legs._sole_peaks = fast.enable_sole_peaks(ground_load=True)
    with pytest.raises(ValueError, match="channels"):
        fast.enable_sole_peaks()
    ticks = torch.zeros(5, len(pairs), 6)
    ticks[0, :, 2] = torch.tensor([10., 400., -120., -70., 120., 250.])
    ticks[-1, 0, 2] = 15.
    legs.reset()
    legs.phase[:] = .246
    legs.process_actions(torch.zeros(n, 12))
    for tick in ticks:
        legs.apply_actions()
        wp.to_torch(legs.raw).copy_(tick)
        fast.sample()
    legs.qpos[0, [16, 20]] += 1.   # passive wheel motion
    legs.qpos[0, 7] += .08
    legs.finish_step()
    legs.reset(torch.tensor([0]))
    sample = legs.info["gait_sample"][0]
    legs._sole_peaks.zero_()
    assert sample[0].item() == pytest.approx(.31)
    assert sample[1:5].tolist() == [5., 0., 14., 0.]
    assert sample[29:41].tolist() == pytest.approx([.08] + [0.] * 11)
    assert legs.info["sole_toy_peak_n"][0].tolist() == [400., 120., 0., 0.]
