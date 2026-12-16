import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from qyro_t1.guidance import Guidance
from qyro_t1.registry import env_cfg, make_spec
from t1.course import Toy
from t1.task import Task, ToyFootprint


@pytest.mark.parametrize("profile", ["off", "pilot", "holdout"])
def test_exact_box_cylinder_and_sphere_boundaries_match_collision_model(profile):
    task = Task(toys=16, seed=321, dr_profile=profile)
    model = make_spec(321, 16, profile).compile()
    assert {t.kind for t in task.toys} == {"box", "cylinder", "sphere"}
    for i, toy in enumerate(task.toys):
        geom = model.geom(f"toy_{i:03d}")
        x, y = geom.pos[:2]
        assert np.allclose([x, y], [toy.x, toy.y])
        dx = geom.size[0]
        dy = geom.size[1] if toy.kind == "box" else dx
        points = [[x, y], [x + dx, y], [x + dx - 0.0001, y], [x + dx + 0.0001, y],
                  [x, y + dy], [x, y + dy + 0.0001], [x + dx * 0.95, y + dy * 0.95]]
        actual = ToyFootprint([toy], "cpu").contains(torch.tensor(points, dtype=torch.float64))
        assert actual.tolist() == [True, True, True, False, True, False, toy.kind == "box"]


def test_ranking_masks_illegal_and_reports_no_target(monkeypatch):
    # Put a box at each real leg's nominal landing. A centre just outside
    # the box is still blocked. A lateral 60 mm move clears the full sole.
    nominal = Task(toys=0).nominal
    boxes = [Toy("box", float(x), float(y), .04, .03, .03, "") for x, y in nominal]
    monkeypatch.setattr("t1.task.layout", lambda *a: boxes)
    task = Task(toys=4)
    task.candidates = torch.tensor([[0., 0.], [.0401, 0.], [0., .060]])
    p, r = torch.tensor([[0., 0., .38]]), torch.eye(3).expand(1, 3, 3)
    goal, valid = task.safe_target(p, r)
    assert valid.all() and torch.isfinite(goal).all()
    torch.testing.assert_close(goal[0], task.nominal + task.candidates[-1])
    task.candidates = task.candidates[:-1]
    goal, valid = task.safe_target(p, r)
    assert not valid.any()
    assert torch.isnan(goal).all()


def test_guidance_unavailable_holds_ends_lane_and_no_fake_collision():
    cfg = env_cfg(play=True, limit_n=0.5, toys=0)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        leg = env.action_manager.get_term("legs")
        guide = Guidance(leg.task, 1)
        leg.task.toy_footprint = ToyFootprint([Toy("box", 0.0, 0.0, 1.0, 1.0, 0.05, "")], "cpu")
        state = tuple(s[:1] for s in leg.state())
        # Force one diagonal into its first swing while the other lane stays reference.
        phase = torch.tensor([0.05])
        action = torch.zeros_like(leg.prev)
        action[:1] = guide.act(state, phase)
        assert guide.blocked.any() and torch.isnan(guide.target_xy).all()
        leg.external_block[:1] = guide.blocked.any(-1)
        _, _, term, _, _ = env.step(action)
        assert term.tolist() == [True, False]
        assert leg.info["target_blocked"].tolist() == [True, False]
        assert leg.info["toy_termination"].tolist() == [False, False]
        assert leg.info["progress_reward"][0] == leg.info["survival_reward"][0] == 0
        assert leg.info["survival_reward"][1] > 0
        assert not leg.info["goal"].any()
        assert torch.isfinite(leg.transition["reward"]).all()
    finally:
        env.close()


def test_blocked_goal_loses_the_bonus_and_gets_one_failure_cost():
    cfg = env_cfg(play=True, limit_n=0.5, toys=0)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        leg = env.action_manager.get_term("legs")
        leg.qpos[:, 0] = 3.2
        leg.external_block[:] = True
        env.sim.forward()
        env.step(torch.zeros(1, 12))
        b = leg.transition
        raw, _, _, info = leg.task.reward(
            b["s"], b["next_s"], b["action"], b["prev_action"], b["phase"],
            b["contact"], b["next_contact"], external_failure=leg.target_blocked,
        )
        assert info["goal"].item() and not leg.info["goal"].item()
        assert leg.info["target_blocked"].item()
        torch.testing.assert_close(b["reward"], raw - 10.0 - 8.0)
    finally:
        env.close()
