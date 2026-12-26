"""K uses one joint head and the same sensor evidence in all three paths."""
import pytest
import torch

from . import test_distill_d_replay as fixture
from .distill_frames import DepthFrames
from .distill_policy import JointStudent
from .foot_memory import TTL
from .packed import packed_replay
from .spatial_actor import MARKER, NEW_COLUMNS, SpatialReadout, install
from .test_foot_action_ablation import student


@torch.no_grad()
@pytest.mark.parametrize("profile,width", [("small", 320), ("paper", 480)])
def test_migrate_base_motor_head_and_remove_correction_parameters(profile, width):
    model = JointStudent(profile, sync_read=True, foot_memory=True, future_risk=True,
                         adaptive_distill=True)
    model.enable_candidates(3.2, locked=True, conditioned=True)
    model.enable_risk_windows()
    model.enable_risk_field("future")
    model.enable_sweep(restore=True)
    model.risk_field.map_mode = "legacy"
    actor = model.actor
    shared = torch.randn(4, width - NEW_COLUMNS)
    baseline = actor.module(torch.cat((shared, torch.zeros(4, actor.odometer_width)), -1))
    before = torch.random.get_rng_state()
    install(model, 3.2)
    assert torch.equal(before, torch.random.get_rng_state())
    assert actor.module[0].in_features == width
    assert not actor.module[0].weight[:, -NEW_COLUMNS:].any()
    assert model.candidates is None and model.plan_action is None and model.risk_field.sweep is None
    assert model.risk_field.map_mode == "anchored"
    assert model.foot_memory.stationary_bootstrap and model.foot_memory.local_read
    assert model.state_dict()[MARKER] == 1
    assert not any(k.startswith(("candidates.", "foot_memory.mapper.", "future_risk.correct.",
                                 "future_risk.field_correct.", "future_risk.windows.reaction."))
                   for k in model.state_dict())
    output = actor.module(torch.cat((shared, torch.randn(4, NEW_COLUMNS)), -1))
    torch.testing.assert_close(output, baseline)
    with pytest.raises(ValueError):
        install(model, 3.2)


@torch.no_grad()
def test_sparse_signs_and_field_values_match_the_same_leg():
    layer = SpatialReadout()
    layer.weight.zero_()
    layer.bias.zero_()
    layer.weight[:4, [0, 16, 19, 32]] = torch.eye(4)
    evidence = torch.zeros(2, 4, 4, 4)
    legs = torch.arange(1., 5.)
    evidence[0, :, 0, 0] = legs
    evidence[1, :, 0, 0] = legs + 4.
    evidence[1, :, 0, 3] = legs * .2 * TTL
    field = torch.zeros(4, 3)
    field[:, 0] = legs * .1
    local = layer(evidence.flatten(), field.flatten()).view(4, 32)
    expected = torch.stack((legs, legs + 4., legs * .2, legs * .1), -1)
    torch.testing.assert_close(local[:, :4], expected)


@torch.no_grad()
def _collect(model):
    seed = fixture.FootMemoryReplayTest()
    seed.setUp()
    batch = seed.batch
    initial = model.initial(3)
    state, fast = initial.clone(), initial.clone()
    outputs, forecasts, reads, choices, fields = [], [], [], [], []
    grids = DepthFrames()
    calls = []
    risk_hook = model.future_risk.register_forward_pre_hook(lambda module, args: calls.append(args[3]))
    motor_hook = model.actor.module.register_forward_pre_hook(lambda module, args: calls.append(args[0]))
    try:
        for tick, done in enumerate(batch["done"]):
            obs = {k: v[tick] for k, v in batch.items() if k != "done"}
            ids = obs["fresh"].nonzero(as_tuple=True)[0]
            mean, state, aux = model.act(**obs, state=state)
            assert len(calls) == 2
            torch.testing.assert_close(calls[0], obs["proprio"][:, 30:42])
            torch.testing.assert_close(calls[1][:, -160:-128], aux["risk_windows"].flatten(1))
            actual, fast, choice = model.sample_inplace(obs, fast, ids)
            assert len(calls) == 4
            calls.clear()
            torch.testing.assert_close(actual, mean, atol=5e-6, rtol=1e-4)
            torch.testing.assert_close(fast, state, atol=5e-6, rtol=1e-4)
            torch.testing.assert_close(model.window_probabilities(state), aux["risk_windows"])
            outputs.append(mean)
            forecasts.append(aux["risk_windows"])
            reads.append(model.foot_memory.cached(fast).clone())
            fields.append(model.risk_field._last_features.clone())
            choices.append(choice)
            grids.append(model.risk_field_grid(fast).clone(), ids, ids.tolist())
            state[done] = 0.
            fast[done] = 0.
    finally:
        motor_hook.remove()
        risk_hook.remove()
    batch.update(foot_read=torch.stack(reads), field_grid_frames=grids.pack(),
                 field_features=torch.stack(fields), choice=torch.stack(choices))
    return batch, torch.stack(outputs), torch.stack(forecasts)


def test_packed_matches_deploy_and_sampling_with_active_inputs_through_reset():
    torch.manual_seed(47)
    model = install(student(), 3.2)
    # Exercise nonzero actor columns after the transfer identity.
    with torch.no_grad():
        model.actor.module[0].weight[:, -NEW_COLUMNS:].normal_(0., .05)
        model.future_risk.field_predict.weight.normal_(0., .01)
    batch, expected, forecasts = _collect(model)
    batch["teacher"] = torch.full_like(expected, float("nan"))
    batch["field_features"].requires_grad_()
    batch["foot_read"].requires_grad_()
    out = packed_replay(model, model.initial(3), batch)
    assert "point_logp" not in out and "candidate_scores" not in out
    assert not out["risk_delta"].any() and not out["foot_delta"].any()
    torch.testing.assert_close(out["mean"], expected, atol=5e-6, rtol=1e-4)
    torch.testing.assert_close(out["risk_windows"], forecasts, atol=5e-6, rtol=1e-4)
    out["mean"].square().sum().backward(retain_graph=True)
    assert model.spatial_actor.weight.grad.abs().sum() > 0.
    assert model.actor.module[0].weight.grad[:, -160:-128].abs().sum() > 0.
    assert batch["foot_read"].grad is None and batch["field_features"].grad is None
    assert all(p.grad is None for p in model.future_risk.parameters())
    assert all(p.grad is None for p in model.risk_field.parameters())
    # Calibration gradients remain available for the independent objectives.
    (out["risk_windows"].sum() + out["field_logits"].sum()).backward()
    assert model.future_risk.predict[-1].weight.grad.abs().sum() > 0.
    assert model.future_risk.windows.timing.weight.grad.abs().sum() > 0.
    assert model.risk_field.out.weight.grad.abs().sum() > 0.


@torch.no_grad()
@pytest.mark.parametrize("mask", ["space", "time"])
def test_eval_mask_ablates_only_the_selected_actor_input(mask):
    from . import distill
    from .foot_memory import READ_SIZE

    flags = ["--toy-root", ".", "--eval-student", "k.pt", "--mask-k-input", mask]
    with pytest.raises(SystemExit):
        distill.options(flags)
    args = distill.options(flags + ["--eval-full-dr", "--eval-mix-i-dr"])
    model = student()
    with pytest.raises(ValueError, match="K spatial actor"):
        distill._apply_spatial_options(model, args)
    install(model, 3.2)
    first = model.actor.module[0]
    first.weight[:, -NEW_COLUMNS:].normal_(0., .05)
    inputs = [torch.randn(3, width) for width in (
        first.in_features - NEW_COLUMNS, model.actor.memory_dim, 49, READ_SIZE, 12)]
    hook_inputs = []
    handle = first.register_forward_pre_hook(lambda module, args: hook_inputs.append(args[0]))
    try:
        _, initial = model._risk_action(None, *inputs)
        distill._apply_spatial_options(model, args)
        _, masked = model._risk_action(None, *inputs)
    finally:
        handle.remove()
    torch.testing.assert_close(initial, masked)
    original, changed = hook_inputs
    removed = slice(-160, -128) if mask == "time" else slice(-128, None)
    assert original[:, removed].abs().sum() > 0.
    original[:, removed].zero_()
    torch.testing.assert_close(changed, original)
