"""Check label alignment, detached selection and the sensor-only actor path."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from . import candidate_labels, test_distill_d_replay
from .candidate_labels import candidate_sums, candidate_weights, label_rollout
from .candidate_risk import CandidateRisk, MAX_DELTA_RAD, offsets
from .distill_policy import ADAPTIVE_V2, JointStudent
from .foot_memory import touchdown_centres
from .packed import packed_replay
from .test_foot_local import _clock
from .test_mix_g_deploy import _payload


@pytest.fixture
def geometry(monkeypatch):
    # Use the real Toy disk and rectangle overlap tests. Stub the course asset
    # loader only (no Warp in CPU CI). The test places disk toys directly.
    path = Path(__file__).resolve().parents[3] / "t1/foothold_safety.py"
    name = "t1.foothold_safety"
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "t1.course", SimpleNamespace(footprint_parts=lambda toys: toys))
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(candidate_labels, "QUERY_CHUNK", 1)
    return SimpleNamespace(patch=torch.zeros(81, 2), candidates=offsets(),
                           hm=SimpleNamespace(query=lambda xy: xy[..., 0]))


def test_lift_queries_rotate_world_targets_and_distinguish_wheels(geometry):
    phase = torch.tensor([[0.], [.12], [.25], [.5]])
    proprio = _clock(phase)
    pose = torch.tensor([1., .5, 0., 1., .01, 0., 0.]).repeat(4, 1, 1)
    centres = touchdown_centres(proprio, pose[..., -3:], 3.2)
    rot = torch.tensor([[0., 1.], [-1., 0.]])
    world = centres @ rot + pose[..., None, :2]
    # A toy 5 cm forward of each centre clears the front disk only.
    geometry.toys = [SimpleNamespace(kind="cylinder", a=.01, b=.01, x=x, y=y+.05)
                     for x, y in world[0, 0].tolist()]
    batch = dict(valid=torch.tensor([[1], [1], [1], [0]], dtype=torch.bool),
                 fresh=torch.tensor([[0], [1], [0], [1]], dtype=torch.bool),
                 swing=torch.tensor([1, 0, 0, 1], dtype=torch.bool).repeat(4, 1, 1),
                 candidate_world=world + torch.tensor([-.025, .03]), proprio=proprio, query_pose=pose)
    label_rollout(batch, geometry, 3.2)
    assert "candidate_world" not in batch and "query_pose" not in batch
    assert batch["liftoff"].sum() == 2
    assert batch["candidate_clear"][0, 0, :, 24].tolist() == [True, True, False, False]
    assert not batch["candidate_clear"][2:].any()
    torch.testing.assert_close(batch["candidate_goal"][0, 0], torch.tensor([.03, .025]).expand(4, 2))
    torch.testing.assert_close(batch["terrain_target"][1, 0].reshape(4, 81)[:, 40], world[1, 0, :, 0])


def test_risk_changes_choice_with_bounded_swing_only_control():
    head = CandidateRisk(8, 3.2)
    sensors = torch.cat((_clock(torch.tensor([.19])), torch.zeros(1, 5)), -1)
    inputs = torch.zeros(1, 8), sensors, torch.zeros(1, 128), torch.zeros(1, 3)
    with torch.no_grad():
        head.predict.weight.zero_()
        bias = head.predict.bias.view(4, 2, 49)
        bias.zero_()
        bias[:, 1, 0] = 1.
        bias[:, 1, -1] = .8
        assert head(*inputs)[-1].abs().max() == 0.
        head.mapper.bias.fill_(1.)
        assert not head(*inputs)[-1].any()  # no local evidence yet
        inputs[2][..., 2::4] = 1.
        _, _, index, first = head(*inputs)
        assert index.eq(0).all()
        bias[:, 0, 0] = 8.
        _, _, index, second = head(*inputs)
        assert index.eq(48).all()
        assert first[0, 0] < 0. < second[0, 0] <= MAX_DELTA_RAD
        assert not second[0, 3:9].any()
        head.ablate = True
        assert not head(*inputs)[-1].any()


def test_rank_masks_blocked_invalid_and_empty_windows():
    # Only leg zero has a clear cell. It remains the target even when
    # another, blocked cell exactly matches the reference position.
    clear = torch.zeros(2, 1, 4, 49, dtype=torch.bool)
    clear[0, 0, 0, 48] = True
    goal = torch.zeros(2, 1, 4, 2)
    goal[1] = torch.nan
    batch = dict(candidate_clear=clear, candidate_goal=goal, valid=torch.tensor([[True], [False]]),
                 liftoff=torch.ones(2, 1, 4, dtype=torch.bool), fresh=torch.zeros(2, 1, dtype=torch.bool),
                 foothold_valid=torch.ones(2, 1, 4, dtype=torch.bool), foot_read=torch.zeros(2, 1, 128))
    assert not candidate_weights(batch, 1)["launch_weight"].any()
    batch["foot_read"][..., 2] = 1.
    batch.update(candidate_weights(batch, 1))
    out = dict(candidate_logits=torch.zeros_like(clear, dtype=torch.float, requires_grad=True),
               candidate_scores=torch.zeros_like(clear, dtype=torch.float, requires_grad=True),
               candidate_index=torch.full((2, 1, 4), 24))
    cost, stats = candidate_sums(out, batch, offsets())
    cost.backward()
    assert torch.isfinite(cost) and stats["candidate_plan_count"] == 1
    assert out["candidate_scores"].grad[0, 0, 0, 48] < 0.
    assert not out["candidate_scores"].grad[0, 0, 1:].any()
    assert not out["candidate_logits"].grad[1].any()
    assert out["candidate_logits"].grad[0, 0, 0, 48] > 0.
    assert out["candidate_logits"].grad[0, 0, 2, 48] < 0.


@pytest.mark.parametrize("variant", list("ABCDEF"))
def test_replay_and_deployment_ignore_labels(variant):
    data = test_distill_d_replay.FootMemoryReplayTest()
    data.setUp()
    plan = variant in ("B", "E")
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True,
                         plan_frequency=3.2 if plan else None, locked_plan=variant == "E").eval()
    model.enable_candidates(3.2)
    with torch.no_grad():
        model.candidates.mapper.weight.normal_(0., .08)
        model.foot_memory.mapper[-1].weight.normal_(0., .08)
        model.actor.odo_head.bias[0] = 2.
    ck = _payload(model, variant)
    ck["config"]["adaptive_distill"] = ADAPTIVE_V2
    loaded = JointStudent.from_payload(ck).eval()
    initial = model.initial(3)
    b = data.batch
    # A nonempty memory on entry, then a lane reset inside this rollout.
    points = model.foothold_points(initial)[:, :16]
    points[..., :3] = model.foot_memory.sensor(b["depth"][0], b["proprio"][0, :, 3:6])
    points[..., 0] -= .56
    points[..., 3] = .56
    state = initial.clone()
    actions, choices, reads = [], [], []
    with torch.no_grad():
        for t, done in enumerate(b["done"]):
            obs = {k: x[t] for k, x in b.items() if k != "done"}
            mean, state, choice = model.sample_inplace(obs, state, obs["fresh"].nonzero().flatten())
            actions.append(mean)
            choices.append(choice)
            reads.append(model.foot_memory.cached(state).clone())
            state[done] = 0.
    b.update(choice=torch.stack(choices), foot_read=torch.stack(reads),
             terrain_target=torch.full((9, 3, 324), torch.nan),
             candidate_goal=torch.full((9, 3, 4, 2), torch.nan))
    replay = packed_replay(loaded, initial, b)
    torch.testing.assert_close(replay["mean"], torch.stack(actions), atol=5e-6, rtol=1.e-4)
    replay["mean"].sum().backward()
    assert loaded.candidates.mapper.weight.grad.abs().max() > 0.
    assert loaded.candidates.predict.weight.grad is None
