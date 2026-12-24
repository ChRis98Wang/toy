"""Sensor-only Mix H lock conditioning and rollout / training parity."""
import pytest
import torch

from . import test_distill_d_replay
from .candidate_risk import CandidateRisk, CONDITIONED_LIMIT_RAD
from .distill_policy import ADAPTIVE_V2, JointStudent
from .distill_protocol import prepare_actions, protocol_config
from .packed import packed_replay
from .test_foot_local import _clock
from .test_mix_g_deploy import _payload


@torch.no_grad()
def test_held_xy_controls_only_its_leg_and_blind_swings_fall_back():
    head = CandidateRisk(8, 3.2, conditioned=True)
    head.set_lock()
    sensors = torch.cat((_clock(torch.full((4,), .23)), torch.zeros(4, 5)), -1)
    args = torch.zeros(4, 8), sensors, torch.zeros(4, 128), torch.zeros(4, 3)
    held = torch.zeros(4, 4, 3)
    held[:3, 0] = torch.tensor([.22, .16, 1.])
    held[1, 0, 0] += .04
    held[2, 0, 2] = .5
    assert not head.locked(*args, held.flatten(1))[3].any()  # zero-init
    # All observations and hidden features match. Decode just the held X.
    first, _, output = head.mapper
    first.weight.zero_()
    first.bias.zero_()
    first.weight[0, -5] = 1.
    output.weight[0, 0] = 1.
    output.bias[1] = 30.
    action = head.locked(*args, held.flatten(1))[3]
    assert 0 < action[0, 0] < action[1, 0]
    assert action.abs().max() <= CONDITIONED_LIMIT_RAD
    torch.testing.assert_close(action[2], action[0] * .5)
    assert not action[3].any() and not action[:, 3:].any()
    head.ablate = True
    assert not head.locked(*args, held.flatten(1))[3].any()


def test_conditioned_actor_matches_collection_and_packed_replay():
    fixture = test_distill_d_replay.FootMemoryReplayTest()
    fixture.setUp()
    batch = fixture.batch
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True).eval()
    ck = _payload(model, "H")
    cfg = ck["config"]
    cfg.update(adaptive_distill=ADAPTIVE_V2, **protocol_config("H", {}, False))
    prepare_actions(model, cfg, 3.2)
    with torch.no_grad():
        model.candidates.mapper[-1].weight.normal_(0., .1)
        model.candidates.predict.weight.zero_()
        model.candidates.predict.bias.zero_()
        initial = model.initial(3)
        model.foothold_points(initial)[:, 0] = torch.tensor([.3425, .16615, 1., .25])
        online = initial.clone()
        state = initial.clone()
        means, reads, choices = [], [], []
        for tick, done in enumerate(batch["done"]):
            obs = {k: x[tick] for k, x in batch.items() if k != "done"}
            action, online, _ = model.act(**obs, state=online)
            mean, state, choice = model.sample_inplace(obs, state, obs["fresh"].nonzero().flatten())
            torch.testing.assert_close(action, mean, rtol=1.e-4, atol=5.e-6)
            torch.testing.assert_close(online, state, rtol=1.e-4, atol=5.e-6)
            if tick == 0:
                assert model._candidate_state(state)[:, 2].gt(0).all()
            means.append(mean)
            reads.append(model.foot_memory.cached(state).clone())
            choices.append(choice)
            state[done] = 0.
            online[done] = 0.
    batch.update(foot_read=torch.stack(reads), choice=torch.stack(choices),
                 candidate_goal=torch.full((9, 3, 4, 2), torch.nan),
                 terrain_target=torch.full((9, 3, 324), torch.nan))
    ck["student"] = model.state_dict()
    loaded = JointStudent.from_payload(ck).eval()
    assert loaded.candidates.conditioned and loaded.candidates.use_risk and loaded.future_risk.enabled
    predicted = packed_replay(loaded, initial, batch)["mean"]
    torch.testing.assert_close(predicted, torch.stack(means), rtol=1.e-4, atol=5.e-6)
    predicted.sum().backward()
    assert loaded.candidates.mapper[-1].weight.grad.abs().max() > 0.
    assert loaded.candidates.predict.weight.grad is None
    for mismatch in (dict(mixed_variant="F"), dict(action_profile="full"), dict(candidate_use_risk=False)):
        with pytest.raises(ValueError):
            JointStudent.from_payload(dict(ck, config=dict(cfg, **mismatch)))
