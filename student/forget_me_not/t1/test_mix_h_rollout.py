"""ToF probes and whole-episode handoff tests without simulator dependencies."""
from types import SimpleNamespace
import sys

import pytest
import torch

from .distill_depth_probe import DepthProbe
from .test_distill_landings import _isolated
from .tof_reduce import FAR


def _input(values, fresh, age):
    return dict(depth=torch.tensor(values, dtype=torch.float32)[:, None, None],
                fresh=torch.tensor(fresh), depth_age_s=torch.tensor(age, dtype=torch.float32))


def test_blank_preserves_delivery_metadata_and_camera_storage():
    obs = _input([1., 2.], [True, False], [.04, .12])
    camera = obs.copy()
    assert DepthProbe("blank", .02).apply(obs, torch.tensor([True, False]), [0]) == [0]
    assert obs["depth"].eq(FAR).all()
    assert camera["depth"].flatten().tolist() == [1., 2.]
    assert obs["fresh"] is camera["fresh"] and obs["depth_age_s"] is camera["depth_age_s"]


def test_lag_delays_deliveries_not_ticks_and_resets_each_lane():
    probe = DepthProbe("lagged", .02)

    def step(depth, stamps, ids, resets=()):
        obs = _input(depth, [i in ids for i in range(2)], stamps)
        fresh_ids = probe.apply(obs, torch.tensor([i in resets for i in range(2)]), ids)
        assert fresh_ids == obs["fresh"].nonzero().flatten().tolist()
        return obs["depth"].flatten().tolist(), obs["depth_age_s"].tolist(), fresh_ids

    depth, age, ids = step([1., 2.], [.04, .06], [0, 1], [0, 1])
    assert depth == [1., 2.] and age == pytest.approx([.04, .06]) and ids == [0, 1]
    depth, age, ids = step([3., 2.], [.02, .08], [0])
    assert depth == [1., 2.] and age == pytest.approx([.06, .08]) and ids == []
    depth, age, ids = step([3., 4.], [.04, .04], [1])
    assert depth == [1., 2.] and age == pytest.approx([.08, .10]) and ids == []
    depth, age, ids = step([3., 4.], [.06, .06], [])
    assert depth == [1., 2.] and age == pytest.approx([.10, .12]) and ids == []
    depth, age, ids = step([2., 5.], [.04, .02], [0, 1])
    assert depth == [3., 4.] and age == pytest.approx([.08, .08]) and ids == [0, 1]
    depth, age, ids = step([1., 5.], [.10, .04], [0], [0, 1])
    assert depth == [1., FAR] and age == pytest.approx([.10, 0.]) and ids == [0]
    depth, age, ids = step([2., 3.], [.02, .06], [0, 1])
    assert depth == [1., 3.] and age == pytest.approx([.12, .06]) and ids == [1]


@pytest.mark.parametrize("profile, focused, bonus", [
    ("conditioned", False, False), ("legacy", False, True), ("history", False, True),
    ("history", True, False), ("latest", True, False),
])
def test_h_uses_scheduled_beta_even_after_student_failure(monkeypatch, profile, focused, bonus):
    camera = SimpleNamespace(ToyCamera=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, __package__ + ".distill_camera", camera)
    rollout = _isolated("distill_rollout")
    yes = torch.ones(1, dtype=torch.bool)
    info = dict(goal=~yes, numeric_reset=~yes, episode_toy_events=yes.long(), episode_peak_toy_force_n=yes.float())
    task = SimpleNamespace(toys=4, gait=SimpleNamespace(clock=lambda p: (yes, None, None)), advance=lambda p: p)
    legs = SimpleNamespace(task=task, transition=dict(done=yes), info=info, did_reset=True, policy_state=lambda: None,
                           phase=None, feedback=SimpleNamespace(cmd_ticks=yes.long()), external_block=~yes,
                           target=torch.zeros(1, 12))
    env = SimpleNamespace(legs=legs, num_envs=1, device="cpu", step=lambda command: None)
    student = SimpleNamespace(home=torch.zeros(12), initial=lambda n: torch.zeros(n, 3),
                              adaptive_distill=True, action_profile=profile)
    teacher = SimpleNamespace(angles=lambda *a: torch.ones(1, 12))
    stream = rollout.Stream(env, teacher, student, 1, None, focused_handoff=focused)
    stream.extra_demos = torch.tensor(0)
    stream._student = lambda *a, **kw: (torch.zeros(1, 12), {})
    monkeypatch.setattr(torch, "rand", lambda *a, **kw: torch.tensor([.7]))
    assert not stream._step(0, .60)["takeover"].item()
    assert (stream.failed_student is not None) == bonus
    assert stream._step(1, .60)["takeover"].item() == bonus
    assert stream.extra_demos.item() == int(bonus)
    stream.depth_probe = "blank"
    with pytest.raises(ValueError, match="standalone student evaluation"):
        stream.collect(1, 0, .60)
    with pytest.raises(ValueError, match="standalone student evaluation"):
        stream.evaluate()


@pytest.mark.parametrize("mode", ["normal", "blank", "lagged"])
def test_evaluator_filters_images_before_memory_and_actor(monkeypatch, mode):
    camera = SimpleNamespace(ToyCamera=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, __package__ + ".distill_camera", camera)
    rollout = _isolated("distill_rollout")
    stream = rollout.Stream.__new__(rollout.Stream)
    stream.model = SimpleNamespace(sync_read=True, decode=lambda x: x)
    stream.teacher = stream.ppo = stream.clock = stream.robot_mesh = stream.previous_pose = None
    stream.fast = False
    stream.state = torch.zeros(1, 3)
    stream.env = SimpleNamespace(step_dt=.02)
    stream.depth_probe = mode
    stream._sensors = lambda *a: {}
    stream.reset = torch.ones(1, dtype=torch.bool)
    stream.no_reset = ~stream.reset
    legs = SimpleNamespace(did_reset=True)
    state = (torch.zeros(1, 3), torch.eye(3)[None], torch.zeros(1, 3))
    camera = SimpleNamespace(fresh_ids=[0], depth_age_s=torch.zeros(1))
    camera.capture = lambda p, r, v, reset, t, joints: (torch.full((1, 1, 1), float(t)), torch.tensor([True]))
    stream.camera = camera
    seen = []

    def sample(model, obs, recurrent, ids):
        seen.append((obs["depth"].item(), obs["fresh"].item(), ids))
        return recurrent, recurrent, None

    def score(*a):
        for tick in range(1, 4):
            stream._student(legs, None, tick, state=state)
            stream.reset.zero_()
            legs.did_reset = False

    stream._evaluate = score
    monkeypatch.setattr(rollout, "_sample_action", sample)
    stream.evaluate()
    assert seen == {
        "normal": [(1., True, [0]), (2., True, [0]), (3., True, [0])],
        "blank": [(FAR, True, [0])] * 3,
        "lagged": [(1., True, [0]), (1., False, []), (2., True, [0])],
    }[mode]
