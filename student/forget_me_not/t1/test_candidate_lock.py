"""The candidate controller never receives scene coordinates or a teacher plan."""
import pytest
import torch

from .candidate_labels import candidate_sums, candidate_weights, label_rollout
from .candidate_lock import cell_evidence
from .candidate_risk import CandidateRisk, offsets
from .distill_policy import ADAPTIVE_V2, JointStudent
from .distill_protocol import protocol_config, prepare_actions
from .foot_memory import TTL, touchdown_centres
from .packed import integrated_steps, packed_replay
from .test_candidate_risk import geometry
from .test_distill_d_replay import FootMemoryReplayTest
from .test_foot_local import _clock
from .test_footprint_tof import _scene
from .test_mix_g_deploy import _payload


def _observations(phase, increment):
    p = _clock(phase)
    centres = touchdown_centres(p, increment, 3.2)
    slots = p.new_zeros(*phase.shape, 2, 4, 4, 4)
    slots[..., 0, :, 0, :2] = centres
    slots[..., 0, :, 0, 2] = 1.
    return p, centres, slots


def test_signed_visibility_and_wheel_extent():
    _, centres, read = _observations(torch.zeros(2), torch.zeros(2, 3))
    read[0, 0, 1, 0, 3] = TTL
    read[0, 0, 2, 0, 3] = TTL * .5
    read[1, 1, :, 0, :2] = centres[1] + torch.tensor([.06, .0])
    read[1, 1, :, 0, 2] = -.6
    visible = cell_evidence(read.flatten(1), centres, offsets())
    assert visible[0, :, 24].tolist() == [1., 0., .5, 1.]
    assert visible[0].count_nonzero() == 3
    assert visible[1, :, 24].tolist() == [1., 1., -1., -1.]


def test_lift_supervision_excludes_blind_legs_and_conflicting_plans(geometry):
    p, centres, read = _observations(torch.zeros(1, 3), torch.zeros(1, 3, 3))
    read[:, :, 0, 0, 1, :2] = centres[:, :, 0] + torch.tensor([.06, .0])
    read[:, :, 0, 0, 1, 2] = 1.
    read[:, :, 0, 3].zero_()
    # Lane 1 has a teacher target far outside supported cells. Lane 2 has
    # an inconsistent measured-vs-reference plan despite good coverage.
    held = centres.clone()
    held[0, 1] -= .10
    valid = torch.ones(1, 3, dtype=torch.bool)
    swing = torch.tensor([True, False, False, True]).expand(1, 3, 4)
    consistent = swing.clone()
    consistent[0, 2] = False
    b = dict(proprio=p, valid=valid, swing=swing, fresh=~valid, candidate_world=held,
             foot_read=read.flatten(2), foothold_valid=swing, plan_consistent=consistent,
             query_pose=torch.tensor([0., 0., 1., 0., 0., 0., 0.]).repeat(1, 3, 1))
    label_rollout(b, geometry, 3.2, locked=True)
    b.update(candidate_weights(b, 3))
    assert b["launch_weight"].nonzero().tolist() == [[0, 0, 0]]
    logits = torch.zeros(1, 3, 4, 49, requires_grad=True)
    scores = torch.zeros_like(logits, requires_grad=True)
    out = dict(candidate_logits=logits, candidate_scores=scores,
               candidate_index=torch.full((1, 3, 4), 24))
    loss, stats = candidate_sums(out, b, offsets())
    loss.backward()
    assert stats["candidate_lift_count"] == 6 and stats["candidate_available_count"] == 3
    assert scores.grad[0, 0, 0, 24] < 0. and scores.grad[0, 0, 0, 38] > 0.
    assert scores.grad.count_nonzero() == 2
    assert not logits.grad.masked_select(b["candidate_visible"] == 0).any()
    assert torch.isfinite(loss) and torch.isfinite(scores.grad).all()


@torch.no_grad()
def test_locked_replay_motion_and_blind_reset():
    # Two lanes, one with a reset in mid-swing. Move and turn on every tick.
    head = CandidateRisk(8, 3.2)
    head.set_lock()
    inc = torch.tensor([.01, .002, .03]).repeat(12, 2, 1)
    phase = .064 * torch.arange(12)[:, None].expand(-1, 2)
    p, centres, slots = _observations(phase, inc)
    inputs = (torch.zeros(12, 2, 8), torch.cat((p, torch.zeros(12, 2, 5)), -1),
              slots.flatten(2), inc)
    done = torch.zeros(12, 2, dtype=torch.bool)
    done[2, 1] = True
    # Change support after lift. This must not move a committed point.
    slots[1:, :, 0, :, 0, 0] += .06
    initial = torch.zeros(2, 12)
    head.mapper.bias.fill_(1.)
    state, locks, actions = initial, [], []
    for tick, end in enumerate(done):
        *_, delta, state = head.locked(*(x[tick] for x in inputs), state)
        actions.append(delta)
        locks.append(state)
        state = state.masked_fill(end[:, None], 0.)
    xy = torch.stack(locks).unflatten(-1, (4, 3))
    torch.testing.assert_close(xy[0, :, 0, :2], centres[0, :, 0])
    assert xy[1, 0, 0, 0] < xy[0, 0, 0, 0]
    assert not xy[3:, 1, 0].any()
    assert not xy[-1, 0, 0].any() and xy[8, 0, 0, 2] > 0.
    for start in (0, 2, 4):
        # A packed rollout can start inside a swing or right after a reset.
        carry = initial if not start else locks[start-1].masked_fill(done[start-1, :, None], 0.)
        motion = integrated_steps(inc[start:], done[start:])
        *_, correction, held = head.locked(*(x[start:] for x in inputs), carry, motion=motion, done=done[start:])
        torch.testing.assert_close(held, torch.stack(locks[start:]), rtol=1.e-5, atol=1.e-6)
        torch.testing.assert_close(correction, torch.stack(actions[start:]), rtol=1.e-5, atol=1.e-6)


@pytest.mark.parametrize("variant", ["D", "E"])
def test_checkpoint_full_policy_rollout_and_replay_with_nonempty_lock(variant):
    fixture = FootMemoryReplayTest()
    fixture.setUp()
    b = fixture.batch
    plan = variant == "E"
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True,
                         plan_frequency=3.2 if plan else None, locked_plan=plan).eval()
    ck = _payload(model, variant)
    ck["config"].update(adaptive_distill=ADAPTIVE_V2, **protocol_config(variant, {}, False))
    prepare_actions(model, ck["config"], ck["frequency"])
    with torch.no_grad():
        model.candidates.mapper.bias.fill_(1.)
        model.candidates.mapper.weight.normal_(0., .1)
        model.candidates.predict.weight.zero_()
        model.candidates.predict.bias.zero_()
        initial = model.initial(3)
        # Historical observation enters the FL quarter of the candidate grid.
        model.foothold_points(initial)[:, 0] = torch.tensor([.3425, .16615, 1., .25])
        online = initial.clone()
        state = initial.clone()
        means, reads, choices = [], [], []
        for t, done in enumerate(b["done"]):
            obs = {k: x[t] for k, x in b.items() if k != "done"}
            action, online, _ = model.act(**obs, state=online)
            mean, state, choice = model.sample_inplace(obs, state, obs["fresh"].nonzero().flatten())
            torch.testing.assert_close(action, mean, rtol=1.e-4, atol=5.e-6)
            torch.testing.assert_close(online, state, rtol=1.e-4, atol=5.e-6)
            if t == 0:
                assert model._candidate_state(state)[:, 2].gt(0).all()
            means.append(mean)
            reads.append(model.foot_memory.cached(state).clone())
            choices.append(choice)
            state[done] = 0.
            online[done] = 0.
        b.update(foot_read=torch.stack(reads), choice=torch.stack(choices))
    ck["student"] = model.state_dict()
    loaded = JointStudent.from_payload(ck).eval()
    out = packed_replay(loaded, initial, b)
    torch.testing.assert_close(out["mean"], torch.stack(means), rtol=1.e-4, atol=5.e-6)
    out["mean"].sum().backward()
    assert loaded.candidates.mapper.weight.grad.abs().max() > 0.
    assert loaded.candidates.predict.weight.grad is None


@torch.no_grad()
def test_aged_first_frame_with_stationary_imu():
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True)
    model.enable_candidates(3.2, locked=True)
    image, gravity, _ = _scene()
    clock = torch.tensor([0., .04, .08, .12])
    obs = dict(proprio=_clock(torch.zeros(4)), depth=image.repeat(4, 1, 1),
               command=torch.zeros(4, 5), fresh=torch.ones(4, dtype=torch.bool), depth_age_s=clock)
    obs["proprio"][:, 3:6] = gravity
    _, state, _ = model.act(**obs, state=model.initial(4))
    points = model.foothold_points(state)
    assert (points[..., 2] > 0.).any(-1).all()
    torch.testing.assert_close(points[:, 0, 3], clock)


@torch.no_grad()
def test_confidence_ranking_veto_and_risk_ablation():
    head = CandidateRisk(8, 3.2)
    head.set_lock()
    head.predict.weight.zero_()
    bias = head.predict.bias.view(4, 2, 49)
    bias.zero_()
    # A blind candidate gets the best raw preference but must never win.
    bias[:, 1, 0] = 30.
    increment = torch.zeros(1, 3)
    p, centres, slots = _observations(torch.zeros(1), increment)
    slots[:, 0, :, 0, 3] = TTL / 2
    slots[:, 0, :, 1, :2] = centres + torch.tensor([.06, .0])
    slots[:, 0, :, 1, 2] = 1.
    inputs = (torch.zeros(1, 8), torch.cat((p, torch.zeros(1, 5)), -1),
              slots.flatten(1), increment, torch.zeros(1, 12))
    assert head.locked(*inputs)[2].eq(38).all()
    bias[:, 0, 38] = 4.
    assert head.locked(*inputs)[2].eq(24).all()
    head.use_risk = False
    assert head.locked(*inputs)[2].eq(38).all()
    slots[:, 0].zero_()
    # No support anywhere. Any retained lock would be hallucinated.
    assert not head.locked(*inputs)[-1].any()
