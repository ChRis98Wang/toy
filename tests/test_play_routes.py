"""Regressions for interactive waypoint streams, paired replay and contact handling."""

import pytest
import torch

from t1.sim import Simulator, replay_task_config, replay_waypoint_mode
from t1.waypoints import FanSampler
from tools import sim_play
from tools.probes import PlaySimulator


def test_adaptive_teacher_replay_protocol():
    record = dict(adaptive_speed=True, finish_lead_m=.15, fan_fov_deg=112, toy_shapes="rich")
    ck = dict(task={"waypoint_mode": "fan"}, record=dict(record, iteration=12))
    assert replay_task_config(ck) == dict(record, waypoint_mode="fan")
    assert replay_waypoint_mode(ck) == "fan"
    with pytest.raises(ValueError, match="Adaptive"):
        replay_waypoint_mode(ck, "straight")


def test_play_seed_selection(monkeypatch):
    ck = {"waypoint_mode": "fan"}
    monkeypatch.setattr(sim_play.secrets, "randbelow", lambda _: 105)

    def resolve(*args, checkpoint=ck):
        return sim_play.route_options(sim_play.options(args), checkpoint, 101)

    assert resolve() == ("fan", 105, True)
    assert resolve("--headless") == ("fan", 101, False)
    assert resolve("--waypoint-seed", "layout") == ("fan", 101, False)
    assert resolve("--headless", "--waypoint-seed", "random") == ("fan", 105, True)
    assert resolve("--waypoint-seed", "0", checkpoint={}) == ("fan", 0, False)
    assert resolve("--waypoint-mode", "straight") == ("straight", None, False)
    assert resolve(checkpoint={}) == ("straight", None, False)
    with pytest.raises(SystemExit):
        resolve("--waypoint-mode", "straight", "--waypoint-seed", "101")
    with pytest.raises(SystemExit):
        resolve("--waypoint-seed", "-1")


def test_new_and_replay_preserve_start_and_rng(monkeypatch):
    class Play:
        device = "cpu"
        sampler = FanSampler(105, paired=True, device="cpu")

        def reset(self):
            self.pos = torch.rand(1, 3) * .1
            self.route = self.sampler.initial((self.pos, torch.eye(3)[None]))

    env = Play()
    spawn_rng = torch.Generator().manual_seed(22).get_state()
    before = torch.get_rng_state()
    monkeypatch.setattr(sim_play.secrets, "randbelow", lambda _: 111)
    seed = sim_play.reset_play(env, 105, resample=False, spawn_rng=spawn_rng)
    start, right = env.pos, env.route
    assert seed == 105 and right[0, 1] < 0
    seed = sim_play.reset_play(env, seed, resample=True, spawn_rng=spawn_rng)
    left = env.route
    assert seed == 111 and left[0, 1] > 0
    torch.testing.assert_close(start, env.pos)
    assert sim_play.reset_play(env, seed, resample=False, spawn_rng=spawn_rng) == 111
    torch.testing.assert_close(left, env.route)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("continuing", [True, False])
def test_play_contact_does_not_cut_continuing_route(monkeypatch, continuing):
    def hit(self, action):
        self.toy_contacts.first.fill_(2)
        self.toy_contacts.body.fill_(3)
        self.toy_contacts.first_force.fill_(12.)
        return (dict(done=torch.tensor([False]), reward=torch.ones(1)),
                {key: torch.tensor([False]) for key in ("goal", "outside", "fall")})

    monkeypatch.setattr(Simulator, "step", hit)
    env = PlaySimulator.__new__(PlaySimulator)
    env.weighted, env.device = torch.zeros(13, 4), "cpu"
    env.limit_n, env.continue_on_contact = .5, continuing
    resets = []
    env.reset = lambda: resets.append(True)
    row, info = env.step(None)
    assert info["first_toy_force_n"].item() == 12.
    assert bool(info["toy_termination"]) == bool(row["done"]) == bool(resets) == (not continuing)
