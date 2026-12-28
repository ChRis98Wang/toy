"""The periodic guard must see parameter changes hidden by cached PPO replay."""
import pytest
import torch

from .distill_frames import DepthFrames
from .distill_loss import _check_mean
from .distill_protocol import K_INPUTS
from .k_guard import exact_sum
from .k_motion_replay import prepare_audit
from .spatial_actor import install
from .test_foot_action_ablation import student
from .test_k_actor import _collect


@pytest.mark.parametrize("mode", K_INPUTS)
@torch.no_grad()
def test_online_audit_rebuilds_packed_stream_across_reset(mode):
    torch.manual_seed(11)
    model = install(student(), 3.2, mode, motion_k=True)
    if model.risk_writer is not None:
        model.risk_writer.weight.normal_(0., .1)
    b, issued, _ = _collect(model)
    # Start in a live episode with populated memory, a held frame, and a
    # reset at the end of the first replayed tick in only the middle lane.
    keys = ("proprio", "command", "fresh", "depth_age_s", "depth")
    state = model.initial(3)
    for t in range(2):
        obs = {k: b[k][t] for k in keys}
        _, state, _ = model.sample_inplace(obs, state, obs["fresh"].nonzero(as_tuple=True)[0])
    old = state.clone()
    data = {k: b[k][2:] for k in keys + ("done",)}
    frames = DepthFrames()
    for image, fresh in zip(data.pop("depth"), data["fresh"], strict=True):
        ids = fresh.nonzero(as_tuple=True)[0]
        frames.append(image, ids, ids.tolist())
    data["depth_frames"] = frames.pack()
    data["ppo_mask"] = torch.ones_like(data["done"])
    data["ppo_mask"][1:3] = False
    data["issued_mean"] = issued[2:].masked_fill(~data["ppo_mask"][..., None], float("nan"))
    model.train()
    model.critic.eval()
    telemetry = model.risk_field._last_features
    probe = prepare_audit(model, state, data, .02)
    assert probe() < 1.e-9 and probe() < 1.e-9
    assert torch.equal(state, old)
    assert model.training and not model.critic.training
    assert model.risk_field._last_features is telemetry


@pytest.mark.parametrize("mode", ("concat", "wheel-risk"))
@torch.no_grad()
def test_online_probe_catches_perturbed_head_with_unchanged_cached_kl(mode):
    torch.manual_seed(47)
    model = install(student(), 3.2, mode, motion_k=True)
    b, mean, _ = _collect(model)
    state = model.initial(3)
    mask = torch.ones_like(b["fresh"])
    b.update(issued_mean=mean, ppo_mask=mask)
    probe = prepare_audit(model, state, b, .02)
    assert probe() < 1.e-9
    head = model.risk_field.out if mode == "wheel-risk" else model.future_risk.predict[-1]
    head.bias.add_(4.)
    cached = _check_mean(model, state, b, 3, [3])
    assert exact_sum(cached, mean, mask, .02) / mask.sum() < 1.e-9
    actual = probe()
    _, refreshed, _ = _collect(model)
    expected = float(exact_sum(refreshed, mean, mask, .02) / mask.sum())
    assert actual > 1.e-9
    assert actual == pytest.approx(expected, rel=1.e-3, abs=1.e-10)


@torch.no_grad()
def test_audit_scores_only_selected_valid_ppo_rows():
    model = install(student(), 3.2, "pure", motion_k=True)
    b, mean, _ = _collect(model)
    state = model.initial(3)
    b["ppo_mask"] = torch.zeros_like(b["fresh"])
    with pytest.raises(ValueError, match="valid PPO"):
        prepare_audit(model, state, b, .02)
    b["ppo_mask"][4:] = True
    b["issued_mean"] = mean.clone()
    b["issued_mean"][:, 1] = float("nan")
    b["issued_mean"][:4] = float("nan")
    b["issued_mean"][4:, 2, 0] += .02
    # First and last eligible lane, identical weights for both. Increasing a
    # single joint by one std gives KL .5 on the last lane and 0 on the first.
    assert prepare_audit(model, state, b, .02, lanes=2)() == pytest.approx(.25, abs=1.e-5)
