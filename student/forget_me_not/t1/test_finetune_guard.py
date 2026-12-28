"""Guard the sampled joint command and the categorical choice that preceded it."""
import math

import pytest
import torch

from . import distill_ppo, k_guard
from .mix_i import PointPolicy
from .packed import packed_replay


def test_guard_sees_changes_to_unselected_candidates():
    cfg = distill_ppo.PPOConfig()
    lanes = torch.tensor([True, True, False])
    mask = torch.tensor([[True, False, False]])  # the second lane is quarantined
    draw = PointPolicy(lanes=lanes, rng=torch.Generator().manual_seed(5), record_distribution=True)
    scores = torch.zeros(3, 4, 49, requires_grad=True)
    support = torch.zeros_like(scores)
    support[:, 0, :3] = 1.
    lift = torch.ones(3, 4, dtype=torch.bool)
    index = draw.choose(scores, support, lift, torch.zeros(3, 3))
    draw.lock = torch.zeros(3, 12)
    row = {}
    draw.record(row)
    assert not row["issued_point_logprobs"].requires_grad
    data = {key: val[None] for key, val in row.items()}
    mean = torch.zeros(1, 3, 12)
    data.update(issued_mean=mean, action=mean, ppo_mask=mask,
                logp=distill_ppo._log_prob(mean, mean, cfg.std) + draw.logp.detach()[None])

    # Leave the selected cell at 1/3. Change the other two to 1/6 and 1/2.
    # An audit of sampled log probabilities alone would report zero drift.
    shifted = scores.detach().clone()
    chosen = int(index[0, 0])
    shifted[0, 0, (chosen + 1) % 3] = math.log(.5)
    shifted[0, 0, (chosen + 2) % 3] = math.log(1.5)
    shifted[1:, :, 0] = 50.
    replay = PointPolicy(replay=data)
    replay.choose(shifted[None], support[None], None, None)
    proposal = dict(mean=mean, point_logprobs=replay.logprobs, point_logp=replay.logp)
    kl, approx, clip = k_guard.measure(None, mean[0], data, [(slice(None), 0, None)], 1, cfg,
                                        lambda *args: proposal)
    assert kl == pytest.approx(math.log(4. / 3.) / 3., abs=1.e-6)
    assert abs(approx) < 1.e-6 and clip == 0.
    del data["issued_point_logprobs"]
    with pytest.raises(ValueError, match="point distributions"):
        k_guard.measure(None, mean[0], data, [(slice(None), 0, None)], 1, cfg, lambda *args: proposal)


@torch.no_grad()
def test_locked_guard_packed_replay_matches_issued_distribution():
    from .distill_policy import JointStudent
    from .test_distill_d_replay import FootMemoryReplayTest

    fixture = FootMemoryReplayTest()
    fixture.setUp()
    batch = fixture.batch
    model = JointStudent(sync_read=True, foot_memory=True, future_risk=True, adaptive_distill=True).eval()
    model.enable_candidates(3.2, locked=True)
    initial = model.initial(3)
    model.foothold_points(initial)[:, 0] = torch.tensor([.3425, .16615, 1., .25])
    state = initial.clone()
    lanes, rng = torch.tensor([True, False, True]), torch.Generator().manual_seed(13)
    rows = []
    for t, done in enumerate(batch["done"]):
        obs = {key: value[t] for key, value in batch.items() if key != "done"}
        selection = PointPolicy(lanes=lanes, rng=rng, record_distribution=True)
        mean, state, choice = model.sample_inplace(obs, state, obs["fresh"].nonzero().flatten(), selection=selection)
        row = dict(issued_mean=mean, choice=choice, foot_read=model.foot_memory.cached(state).clone())
        selection.record(row)
        rows.append(row)
        state[done] = 0.
    batch.update({key: torch.stack([row[key] for row in rows]) for key in rows[0]})
    assert batch["point_active"].any()
    out = packed_replay(model, initial, batch, action_only=True)
    assert k_guard.point_exact_sum(out, batch, batch["ppo_lane"]) < 1.e-5
    torch.testing.assert_close(out["mean"], batch["issued_mean"], rtol=1.e-4, atol=5.e-6)
