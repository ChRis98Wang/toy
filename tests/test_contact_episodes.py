"""Toy event counts and force accounting across physics and manager boundaries."""

import math

import pytest
import torch

from qyro_t1.contacts import ToyContacts, ToyEpisodes


def sample(guard, episodes, tick, rows):
    # Each row is (world, geom groups, toy index, three force components, valid).
    guard.sample(
        tick,
        torch.tensor([r[1] for r in rows], dtype=torch.long).reshape(-1, 2),
        torch.tensor([r[0] for r in rows], dtype=torch.int32),
        torch.tensor([r[4] for r in rows], dtype=torch.bool),
        torch.tensor([r[3] for r in rows], dtype=torch.float32).reshape(-1, 3),
        episodes=episodes,
        toy_ids=torch.tensor([r[2] for r in rows], dtype=torch.long),
    )


def test_simultaneous_toys_duplicate_points_and_partial_reset():
    episodes = ToyEpisodes(2, "cpu", 3, dt=0.004)
    guard = ToyContacts(2, "cpu", 0.5)
    episodes.begin_step()
    sample(guard, episodes, 1, [
        (0, (0, -2), 0, (3, 4, 0), True),
        (0, (-2, 1), 0, (0, 0, 3), True),  # Same toy, different foot.
        (0, (-2, 6), 2, (0, 12, 0), True),
        (1, (-2, 3), 0, (0, 0, 0.5), True),  # Threshold is exclusive.
        (1, (-1, 3), -1, (0, 0, 200), True),
        (1, (-2, -1), 0, (0, 0, 200), True),
        (1, (1, 3), 2, (0, 0, 200), True),
        (1, (-2, 3), 1, (0, 0, 200), False),
    ])
    sample(guard, episodes, 2, [
        (0, (-2, 0), 0, (4, 0, 0), True),
        (1, (2, -2), 0, (0.4, 0.4, 0), True),
    ])
    first = episodes.finish_step(torch.tensor([0.01, 0.02]))
    assert guard.first.tolist() == [1, 2]
    assert guard.body.tolist() == [6, 2]
    assert guard.foot_hits.tolist() == [[True, True, False, False], [False, False, True, False]]
    assert first["toy_events"].tolist() == [2, 1]
    assert first["episode_unique_toys"].tolist() == [2, 1]
    assert first["toy_contact_s"].tolist() == pytest.approx([0.008, 0.004])
    assert first["toy_impulse_ns"][0].item() == pytest.approx((5 + 12 + 4) * 0.004)
    assert first["toy_event_peak_delta_n"][0].item() == 17
    assert first["episode_mean_event_peak_n"][0].item() == 8.5

    # World 0 continues across a control boundary, world 1 auto-resets.
    episodes.reset(torch.tensor([1]))
    episodes.begin_step()
    guard = ToyContacts(2, "cpu", 0.5)
    sample(guard, episodes, 1, [
        (0, (4, -2), 0, (0, 0, 10), True),  # Increased peak on the same toy.
        (0, (4, -2), 2, (0, 0, 1), True),   # Short dropout, same event.
        (1, (2, -2), 0, (0, 0, 8), True),
    ])
    sample(guard, episodes, 2, [])
    sample(guard, episodes, 3, [(0, (4, -2), 2, (0, 0, 2), True)])
    last = episodes.finish_step(torch.tensor([0.01, -0.01]))
    assert last["toy_events"].tolist() == [0, 1]
    assert last["episode_steps"].tolist() == [2, 1]
    assert last["episode_dx_m"].tolist() == pytest.approx([0.02, -0.01])
    assert last["episode_toy_events"].tolist() == [2, 1]
    assert last["episode_unique_toys"].tolist() == [2, 1]
    assert last["episode_peak_toy_force_n"].tolist() == [12, 8]
    assert last["episode_mean_event_peak_n"].tolist() == [(10 + 12) / 2, 8]
    assert last["episode_toy_contact_s"].tolist() == pytest.approx([0.016, 0.004])
    assert last["episode_toy_impulse_ns"].tolist() == pytest.approx([34 * 0.004, 8 * 0.004])
    assert last["toy_event_peak_delta_n"].tolist() == [5, 8]
    total = first["toy_event_severity_delta"] + last["toy_event_severity_delta"]
    assert total[0].item() == pytest.approx(sum(math.log1p(n / 20) for n in (10, 12)))

    # Neither a later step nor reset can modify an already published transition.
    episodes.reset()
    assert first["episode_toy_events"].tolist() == [2, 1]
    assert first["episode_toy_mask"].tolist() == [[True, False, True], [True, False, False]]
    assert first["episode_dx_m"].tolist() == pytest.approx([0.01, 0.02])
    assert last["episode_peak_toy_force_n"].tolist() == [12, 8]


def test_release_requires_five_consecutive_clear_ticks_even_across_control_steps():
    episodes = ToyEpisodes(1, "cpu", 1, dt=0.004)

    def control_step(forces):
        episodes.begin_step()
        guard = ToyContacts(1, "cpu", 0.5)
        for tick, force in enumerate(forces, 1):
            sample(guard, episodes, tick, [(0, (0, -2), 0, (0, 0, force), True)])
        return episodes.finish_step(torch.zeros(1))

    first = control_step([20, 0, 0, 0, 0])
    # Four clear ticks (16 ms) retain the previous event and its peak.
    second = control_step([40, 0, 0.5, 0, 0])
    assert first["toy_events"].item() == 1 and second["toy_events"].item() == 0
    assert second["toy_event_peak_delta_n"].item() == 20
    assert second["toy_event_severity_delta"].item() == pytest.approx(math.log(3 / 2))
    # Five clear ticks (20 ms) close that event. Exact threshold is clear.
    third = control_step([0, 10, 8, 0, 0])
    assert third["toy_events"].item() == 1
    assert third["toy_event_severity_delta"].item() == pytest.approx(math.log1p(10 / 20))
    assert third["episode_toy_events"].item() == 2
    assert third["episode_unique_toys"].item() == 1
    assert third["episode_peak_toy_force_n"].item() == 40
    assert third["episode_mean_event_peak_n"].item() == 25
    assert third["episode_toy_contact_s"].item() == pytest.approx(4 * 0.004)
    assert third["episode_toy_impulse_ns"].item() == pytest.approx((20 + 40 + 10 + 8) * 0.004)


@pytest.mark.parametrize("num_toys", [0, 16])
def test_clean_episode_and_custom_limit(num_toys):
    episodes = ToyEpisodes(2, "cpu", num_toys, dt=0.004)
    episodes.begin_step()
    guard = ToyContacts(2, "cpu", 2.0)
    for tick in range(1, 6):
        sample(guard, episodes, tick, [
            (0, (0, -1), -1, (0, 0, 40), True),
            (1, (-2, 1), 0, (0, 0, 2), bool(num_toys)),
        ])
    assert not guard.foot_hits.any()
    clean = episodes.finish_step(torch.zeros(2))
    assert clean["episode_steps"].tolist() == [1, 1]
    assert clean["episode_toy_mask"].shape == (2, num_toys)
    assert not clean.pop("episode_toy_mask").any()
    assert all(x.shape == (2,) and not x.any() for k, x in clean.items() if k != "episode_steps")


def test_physics_contact_continues_but_exit_and_fall_still_reset():
    from mjlab.envs import ManagerBasedRlEnv

    from qyro_t1.registry import env_cfg

    cfg = env_cfg(play=True, seed=7, toys=16, continue_on_contact=True, limit_n=0.5, gait="cat")
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        legs = env.action_manager.get_term("legs")
        assert legs.task.gait.name == "cat"
        legs.phase.zero_()
        # Lane 0 touches a central toy. Lane 1 is clear. For the same physical
        # impact test, lane 2 is outside the bounds and lane 3 pitched forward.
        legs.qpos[3, 3:7] = torch.tensor([math.cos(0.6), 0, math.sin(0.6), 0])
        feet = legs.task.feet(legs.state())[:, 0]
        for lane, toy_idx in ((0, 3), (2, 5), (3, 3)):
            toy = legs.task.toys[toy_idx]
            legs.qpos[lane, :3] += torch.tensor([toy.x, toy.y, toy.h - 0.008]) - feet[lane]
        env.sim.forward()
        actions = torch.zeros(4, 12)
        _, reward, terminated, timeout, _ = env.step(actions)
        info, row = legs.info, legs.transition
        assert not timeout.any() and not info["toy_termination"].any()
        assert info["toy_hit"].tolist() == [True, False, True, True]
        assert info["foot_toy"][0, 0] and info["first_toy_force_n"][0] > 0.5
        assert info["episode_unique_toys"].tolist() == [1, 0, 1, 1]
        assert info["episode_toy_mask"].nonzero().tolist() == [[0, 3], [2, 5], [3, 3]]
        assert info["outside"][2] and info["fall"][3]
        assert terminated.tolist() == [False, False, True, True]
        assert torch.equal(row["done"], terminated)
        assert env.episode_length_buf.tolist() == [1, 1, 0, 0]
        assert info["toy_collision_cost"][0] > 0 and info["toy_collision_cost"][1] == 0
        base, *_ = legs.task.reward(
            row["s"], row["next_s"], row["action"], row["prev_action"],
            row["phase"], row["contact"], row["next_contact"],
        )
        assert torch.equal(row["toy_hit"], info["toy_hit"])
        assert row["toy_gaps"].shape == (4, 3)
        torch.testing.assert_close(info["contact_risk_cost"], torch.tensor([1.2, 0., 1.2, 1.2]))
        torch.testing.assert_close(reward, base - info["toy_collision_cost"] - info["contact_risk_cost"])
        assert info["progress_reward"][0] > 0 and info["survival_reward"][0] > 0

        # Continuing the same physical contact incurs drag but no second onset.
        env.step(actions)
        assert legs.info["episode_steps"].tolist() == [2, 2, 1, 1]
        assert legs.info["episode_toy_events"].tolist() == [1, 0, 0, 0]
        assert legs.info["toy_hit"][0] and legs.info["toy_events"][0] == 0
        assert legs.transition["toy_hit"].tolist() == [True, False, False, False]
        assert legs.info["contact_risk_cost"][0].item() == pytest.approx(1.2)
        assert legs.info["toy_collision_cost"][0] > 0
        assert legs.info["episode_dx_m"][0] > info["episode_dx_m"][0]
    finally:
        env.close()
