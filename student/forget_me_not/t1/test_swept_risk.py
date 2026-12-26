"""Tests for the student-led transfer, actual impact cost and 49-way field."""
import pytest
import torch

from .candidate_risk import CandidateRisk
from .distill_fk import command_feet
from .distill_rollout import traversal_reward
from .mix_adaptive_v2 import MixAdaptiveV2
from .mix_g import reset_assist
from .risk_field import grid_centres
from .swept_risk import SweptRisk
from .test_candidate_lock import _observations
from .test_mix_adaptive_v2 import _step


def test_student_led_and_legacy_resume():
    s = MixAdaptiveV2(101, 1, 120, student_led=True, dr_floor_stage=4)
    for _ in range(50):
        a = s.current(s.iteration+1)
        assert a.full >= .75 and a.heavy >= .7
        if s.iteration >= 3:
            assert a.beta <= .50
        _step(s, fail=(80,))
        clone = MixAdaptiveV2(101, 1, 120, s.state_dict())
        assert clone.current(s.iteration+1) == s.current(s.iteration+1)
    assert s.levels[80].stage == 1
    assert s.levels[4].stage > 1
    draw = torch.tensor([.39, .45, .51])
    for beta in (.40, .50):
        assert reset_assist(draw, beta, draw > 0, student_led=True).tolist() == [True, True, False]
    legacy = MixAdaptiveV2(101, 1, 120).state_dict()
    del legacy["student_led"]
    assert MixAdaptiveV2(101, 1, 120, legacy).authority[1] == .60


def test_collision_reward_uses_real_transition():
    z = torch.zeros(3)
    goal = z.bool()
    info = dict(step_dx_m=z, goal=goal, fall=goal, outside=goal, timeout=goal, toy_events=z,
                toy_event_severity_delta=z, toy_contact_s=z, episode_toy_events=z,
                episode_peak_toy_force_n=z, leg_toy_peak_n=torch.tensor([0., 60., 70.])[:, None].repeat(1, 4))
    torch.testing.assert_close(traversal_reward(info) - traversal_reward(info, impact=True),
                               torch.tensor([0., 0., .1]))


def test_hub_and_path_interior():
    sweep = SweptRisk()
    q = torch.randn(2, 12)
    hubs = sweep.hubs(q, torch.tensor([[0., 0., -1.]]).expand(2, 3))
    torch.testing.assert_close(hubs, command_feet(q)[:, 2:, :2])
    grid = grid_centres("cpu")
    prob = torch.zeros(1, 32, 24)
    prob[:, 10, 10] = 1.
    targets = grid[17, 10].expand(1, 4, 49, 2)
    start = grid[3, 10].expand(1, 2, 2)
    risk = sweep(prob, prob >= 0, targets, start)
    assert risk.shape == (1, 4, 49) and risk.dtype == torch.uint8
    assert (risk[:, 2:] > 150).all() and not risk[:, :2].any()
    assert (sweep(prob, prob < 0, targets, start) == 128).all()


@torch.no_grad()
def test_field_changes_argmax_only_on_supported_cells():
    c = CandidateRisk(8, 3.2)
    c.set_lock()
    c.predict.weight.zero_()
    c.predict.bias.zero_()
    c.predict.bias.view(4, 2, 49)[:, 1, 24] = .2
    step = torch.zeros(1, 3)
    p, centres, slots = _observations(torch.zeros(1), step)
    slots[:, 0, :, 1, :2] = centres + c.xy[38]
    slots[:, 0, :, 1, 2] = 1.
    inputs = (torch.zeros(1, 8), torch.cat((p, torch.zeros(1, 5)), -1),
              slots.flatten(1), step, torch.zeros(1, 12))
    cost = torch.zeros(1, 4, 49, dtype=torch.uint8)
    cost[..., 24] = 255
    assert (c.locked(*inputs)[2] == 24).all()
    assert (c.locked(*inputs, field_cost=cost)[2] == 38).all()
    slots.zero_()
    assert not c.locked(*inputs, field_cost=cost)[4].any()


@pytest.mark.parametrize("single", [False, True])
@torch.no_grad()
def test_online_field_and_packed_actions_match_through_resets(single):
    from . import test_distill_d_replay as fixture
    from .distill_policy import JointStudent
    from .packed import packed_replay

    replay = fixture.FootMemoryReplayTest()
    replay.setUp()
    b = replay.batch
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
    model.enable_candidates(3.2, locked=True, conditioned=True)
    model.enable_risk_windows()
    model.enable_risk_field("future")
    model.enable_sweep()
    model.eval()
    model.candidates.mapper[-1].weight.normal_(0., .1)
    model.future_risk.correct[-1].weight.normal_(0., .1)
    model.future_risk.field_correct.weight.normal_(0., .1)
    model.future_risk.windows.reaction.weight.normal_(0., .1)
    model.foot_memory.mapper[-1].weight.normal_(0., .1)
    if single:
        from .test_foot_action_ablation import single_payload
        model = JointStudent.from_payload(single_payload(model)).eval()
    state = model.initial(3)
    fast = state.clone()
    values = {k: [] for k in ("choice", "field_features", "field_cost", "foot_read")}
    means, grids = [], []
    for t, done in enumerate(b["done"]):
        obs = {k: v[t] for k, v in b.items() if k != "done"}
        mean, state, aux = model.act(**obs, state=state)
        actual, fast, _ = model.sample_inplace(obs, fast, obs["fresh"].nonzero(as_tuple=True)[0])
        torch.testing.assert_close(actual, mean, atol=5e-6, rtol=1e-4)
        torch.testing.assert_close(fast, state, atol=5e-6, rtol=1e-4)
        means.append(mean)
        grids.append(model.risk_field_grid(state).clone())
        aux["foot_read"] = model.foot_memory.cached(state)
        for key, items in values.items():
            items.append(aux[key].clone())
        state[done] = 0.
        fast[done] = 0.
    b.update({k: torch.stack(v) for k, v in values.items()})
    ids = torch.where(b["fresh"], torch.arange(9)[:, None], 9).T.sort(1).values[:, :3].T
    b["field_grid_frames"] = torch.stack(grids)[ids.clamp_max(8), torch.arange(3)]
    assert b["field_grid_frames"][:, :, 3].any()
    out = packed_replay(model, model.initial(3), b)
    torch.testing.assert_close(out["mean"], torch.stack(means), atol=5e-6, rtol=1e-4)
