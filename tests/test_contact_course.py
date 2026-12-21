"""Progress gates, contact-cost gradients, resume metadata and publishing."""

from dataclasses import asdict
from types import SimpleNamespace
import zipfile

import pytest
import torch

from qyro_t1.curriculum import ContactCurriculum, LEVELS, penalty_scale
from t1.contact_cost import body_gaps, collision_cost, imagined_cost
from t1.gait import gait_settings
from t1.learner import Learner
from t1.task import Task
from tools.strict_timed import init_from
from tools.timed_train import Publisher


def episode(goal=True, events=1, peak=40.0):
    return dict(goal=goal, clean_goal=goal and not events, toy_events=events, peak_toy_force_n=peak,
                dx_m=3.12 if goal else 0.0)


def test_contact_promotion_needs_repeated_progress_count_and_force():
    c = ContactCurriculum()
    assert c.stage(0, 600) == ("continue-16", 16, 2000)
    # Time and zero collisions while standing still buy no progress.
    c.observe([episode(False, 0, 0)] * 31)
    assert c.stage(700, 600)[2] == 2000
    c.observe([episode(False, 0, 0)])
    assert c.metrics()["block_events_per_net_m"] is None
    assert c.stage(700, 600) == ("continue-16", 16, 2001)
    for t, row in [(1300, episode(peak=61)), (1900, episode(events=3)), (2500, episode())]:
        c.observe([row] * 32)
        assert c.stage(t, 600)[1] == 16
    assert c.streak == 1
    c.observe([episode()] * 32)
    # Resume across a stage transition without losing a layout or streak.
    c = ContactCurriculum(**asdict(c))
    assert c.stage(3099, 600)[1] == 16
    assert c.stage(3100, 600) == ("continue-32", 32, 2005)
    assert c.metrics()["block_episodes"] == 0
    for t in (3700, 4300):
        c.observe([episode(False, 0, 0)] * 32)
        c.stage(t, 600)
    assert c.level == 0
    c.level = len(LEVELS) - 1
    for t in (4900, 5500):
        c.observe([episode()] * 32)
        assert c.stage(t, 600)[1] == 112
    assert penalty_scale(0, 100) == .35
    assert penalty_scale(10, 100) == pytest.approx(.675)
    assert penalty_scale(20, 100) == penalty_scale(100, 100) == 1.0


def test_real_cost_and_imagined_per_body_force_gate():
    # Reward favors fewer and softer hits, even for equal total contact time.
    assert collision_cost(1, 0.5, .02, .2) < collision_cost(2, 0.5, .02, .2)
    assert collision_cost(1, 0.5, .02, .2) < collision_cost(1, 1.5, .02, .2)
    assert collision_cost(1, 0.5, .02, .2) < collision_cost(1, .5, .2, 2)
    assert collision_cost(0, 0, 0, 0) == 0
    probes = torch.full((1, 25), .3)
    probes[0, 1] = .002
    probes.requires_grad_()
    gaps = body_gaps(probes)
    assert gaps.shape == (1, 13) and gaps.argmin().item() == 1
    forces = torch.zeros(1, 13, 3)
    forces[0, 1, 2] = 25
    forces.requires_grad_()
    cost, occupancy = imagined_cost(gaps, forces, 0., .02)
    repeated, _ = imagined_cost(gaps, forces, occupancy, .02)
    assert 0 < repeated < cost and not occupancy.requires_grad
    cost.sum().backward()
    assert forces.grad[0, 1, 2] > 0 and probes.grad[0, 1] < 0
    # Support under a different foot should not be classified as a toy strike.
    loaded = forces.detach().clone()
    loaded[0, 0, 2] = 350
    torch.testing.assert_close(imagined_cost(gaps, loaded, 0., .02)[0], cost)
    assert body_gaps(torch.arange(25.0)).tolist() == [0, 1, 8, 13, 2, 3, 6, 7, 20, 21, 22, 23, 24]


def test_warm_start_transfers_shared_features_only():
    task = Task("cpu", toys=0, **gait_settings("cat"))
    agent = Learner(task, "cpu")
    settings = gait_settings("cat")
    legs = SimpleNamespace(kd=.5, settings=settings)
    ck = dict(task=settings, learner=agent.state_dict(), hidden=1024, wheel_kd=.5)
    new = Learner(task, "cpu")
    critic_initial = new.critic.net[0].weight.detach().clone()
    assert init_from(new, legs, ck)
    for k in ("policy", "wm", "fpm"):
        torch.testing.assert_close(agent.models[k].net[0].weight, new.models[k].net[0].weight)
    torch.testing.assert_close(new.critic.net[0].weight, critic_initial)
    assert all(not opt.state for opt in new.optimizers.values())
    # An old 396D checkpoint has obsolete contact heads and WM optimizer.
    old = dict(ck["learner"])
    old.pop("wheel_wm_version")
    old.pop("fpm_active")
    old["wm"] = {"net.0.weight": torch.zeros(1)}
    fresh = Learner(task, "cpu")
    initial = fresh.wm.net[0].weight.detach().clone()
    assert not init_from(fresh, legs, {**ck, "learner": old})
    torch.testing.assert_close(fresh.wm.net[0].weight, initial)
    for k in ("policy", "fpm"):
        torch.testing.assert_close(agent.models[k].net[0].weight, fresh.models[k].net[0].weight)
    fresh.load_state_dict(old)
    assert not fresh.wm_available and fresh.fpm_active
    with pytest.raises(ValueError, match="evaluation-only"):
        fresh.update({})
    with pytest.raises(ValueError, match="uninitialized"):
        fresh.state_dict()
    for wrong in [gait_settings("trot"), {**settings, "frequency": 0.5}]:
        with pytest.raises(ValueError):
            init_from(new, legs, {**ck, "task": wrong})


def test_publisher_sends_only_new_completed_episodes(tmp_path):
    pub = Publisher(tmp_path, 0)
    (tmp_path / "latest.pt").write_bytes(b"test")
    (tmp_path / "metrics.jsonl").touch()
    for i in range(3):
        if i:
            with (tmp_path / "episodes.jsonl").open("a") as stream:
                stream.write(str(i) + "\n")
        pub.publish({"iteration": i + 1})
        with zipfile.ZipFile(tmp_path / f"part-{i:04d}.zip") as z:
            if not i:
                assert "episodes.jsonl" not in z.namelist()
            else:
                assert z.read("episodes.jsonl").decode() == str(i) + "\n"


def test_event_weight_changes_onset_not_sustained_drag_or_force_penalties():
    assert collision_cost(2, 1., .02, .4, event_weight=3.75) - collision_cost(2, 1., .02, .4) == pytest.approx(2.5)
    gaps = torch.tensor([[.002, -.004]], requires_grad=True)
    forces = torch.full((1, 2, 3), 10.)
    normal, occupancy = imagined_cost(gaps, forces, 0., .02)
    strong, _ = imagined_cost(gaps, forces, 0., .02, event_weight=3.75)
    torch.testing.assert_close(strong - normal, 1.25 * occupancy.sum(-1))
    assert (torch.autograd.grad((strong - normal).sum(), gaps)[0] < 0).all()
    normal, _ = imagined_cost(gaps, forces, occupancy, .02)
    strong, _ = imagined_cost(gaps, forces, occupancy, .02, event_weight=3.75)
    torch.testing.assert_close(strong, normal)
