"""K uses one joint head and the same sensor evidence in all three paths."""
import pytest
import torch

from . import test_distill_d_replay as fixture
from .distill_frames import DepthFrames
from .distill_policy import JointStudent
from .distill_protocol import K_INPUTS, K_MODES
from .foot_memory import TTL
from .packed import packed_replay
from .spatial_actor import MARKER, NEW_COLUMNS, WINDOW_WIDTH, SpatialReadout, install
from .test_foot_action_ablation import student


@torch.no_grad()
@pytest.mark.parametrize("profile,width", [("small", 320), ("paper", 480)])
@pytest.mark.parametrize("mode,extra", [("full", NEW_COLUMNS), ("lite", WINDOW_WIDTH), ("concat", WINDOW_WIDTH),
                                        ("map-concat", 32), ("wheel-risk", 32), ("pure", 0), ("memory", 0),
                                        ("space", 128), ("lead", 24), ("lead-space", 152)])
def test_migrate_base_motor_head_and_remove_correction_parameters(profile, width, mode, extra):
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
    install(model, 3.2, inputs=mode)
    assert torch.equal(before, torch.random.get_rng_state())
    assert actor.module[0].in_features == shared.shape[-1] + extra
    assert not actor.module[0].weight[:, shared.shape[-1]:].any()
    assert model.candidates is None and model.plan_action is None and model.risk_field.sweep is None
    assert model.risk_field.map_mode == "anchored"
    assert model.foot_memory.stationary_bootstrap and model.foot_memory.local_read
    assert model.state_dict()[MARKER] == 1
    assert not any(k.startswith(("candidates.", "foot_memory.mapper.", "future_risk.correct.",
                                 "future_risk.field_correct.", "future_risk.windows.reaction."))
                   for k in model.state_dict())
    output = actor.module(torch.cat((shared, torch.randn(4, extra)), -1))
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
def _collect(model, initial=None):
    seed = fixture.FootMemoryReplayTest()
    seed.setUp()
    batch = seed.batch
    if initial is None:
        initial = model.initial(3)
    state, fast = initial.clone(), initial.clone()
    outputs, forecasts, reads, choices, fields, maps = [], [], [], [], [], []
    grids, writes = DepthFrames(), DepthFrames()
    calls = []
    risk_hook = model.future_risk.register_forward_pre_hook(lambda module, args: calls.append(args[3]))
    # Compare the original K context before optional motion fusion.
    context_input = getattr(model.spatial_actor, "motion", model.actor.module)
    motor_hook = context_input.register_forward_pre_hook(lambda module, args: calls.append(args[-1]))
    try:
        for tick, done in enumerate(batch["done"]):
            obs = {k: v[tick] for k, v in batch.items() if k != "done"}
            ids = obs["fresh"].nonzero(as_tuple=True)[0]
            if model.replay_forecasts:
                writes.append(model.window_probabilities(state).flatten(1), ids, ids.tolist())
            mean, state, aux = model.act(**obs, state=state)
            assert len(calls) == 2
            torch.testing.assert_close(calls[0], obs["proprio"][:, 30:42])
            shared = model.actor.residual_encoder[0].out_features + model.actor.memory_dim
            mode = model.spatial_actor.inputs
            if mode in ("pure", "memory"):
                assert calls[1].shape[-1] == shared
            elif mode == "concat":
                assert calls[1].shape[-1] == shared + WINDOW_WIDTH
            elif K_MODES[mode].map_history:
                expected = model.spatial_actor.map_encoder(aux["map_read"].float())
                torch.testing.assert_close(calls[1][:, shared:], expected)
            elif mode in ("full", "lite"):
                torch.testing.assert_close(calls[1][:, shared:shared+WINDOW_WIDTH], aux["risk_windows"].flatten(1))
            elif mode in ("lead", "lead-space"):
                expected = torch.diff(aux["risk_windows"], dim=1).flatten(1)
                torch.testing.assert_close(calls[1][:, shared:shared+24], expected)
            else:
                assert calls[1].shape[-1] == shared + 128
            actual, fast, choice = model.sample_inplace(obs, fast, ids)
            if model.spatial_actor.map_history:
                maps.append(model.risk_field._last_map_read.clone())
                torch.testing.assert_close(maps[-1], aux["map_read"], atol=5e-6, rtol=1e-4)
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
    if model.replay_forecasts:
        batch["risk_write_frames"] = writes.pack()
    if maps:
        batch["map_read"] = torch.stack(maps)
    batch.update(foot_read=torch.stack(reads), field_grid_frames=grids.pack(),
                 field_features=torch.stack(fields), choice=torch.stack(choices))
    return batch, torch.stack(outputs), torch.stack(forecasts)


@pytest.mark.parametrize("mode", K_INPUTS)
def test_packed_matches_deploy_and_sampling_with_active_inputs_through_reset(mode):
    torch.manual_seed(47)
    model = install(student(), 3.2, inputs=mode)
    shared = model.actor.residual_encoder[0].out_features + model.actor.memory_dim
    # Exercise nonzero actor columns after the transfer identity.
    with torch.no_grad():
        model.actor.module[0].weight[:, shared:].normal_(0., .05)
        model.future_risk.field_predict.weight.normal_(0., .01)
        if model.risk_writer is not None:
            model.risk_writer.weight.normal_(0., .1)
    batch, expected, forecasts = _collect(model)
    batch["teacher"] = torch.full_like(expected, float("nan"))
    batch["field_features"].requires_grad_()
    batch["foot_read"].requires_grad_()
    if "risk_write_frames" in batch:
        batch["risk_write_frames"].requires_grad_()
    if K_MODES[mode].map_history:
        assert "risk_write_frames" not in batch
        batch["map_read"].requires_grad_()
    out = packed_replay(model, model.initial(3), batch)
    assert "point_logp" not in out and "candidate_scores" not in out
    assert not out["risk_delta"].any() and not out["foot_delta"].any()
    torch.testing.assert_close(out["mean"], expected, atol=5e-6, rtol=1e-4)
    torch.testing.assert_close(out["risk_windows"], forecasts, atol=5e-6, rtol=1e-4)
    out["mean"].square().sum().backward(retain_graph=True)
    if K_MODES[mode].spatial:
        assert model.spatial_actor.weight.grad.abs().sum() > 0.
    elif K_MODES[mode].map_history:
        projection = model.spatial_actor.map_encoder[0]
        assert projection.bias is None and projection.weight.shape == (32, 768 if mode == "wheel-risk" else 384)
        assert projection.weight.grad.abs().sum() > 0.
        assert batch["map_read"].grad is None
    else:
        assert not list(model.spatial_actor.parameters())
    grad = model.actor.module[0].weight.grad
    assert grad[:, :shared].abs().sum() > 0.
    if K_MODES[mode].temporal != "off" or K_MODES[mode].side_history or K_MODES[mode].map_history:
        width = 24 if mode.startswith("lead") else WINDOW_WIDTH
        assert grad[:, shared:shared+width].abs().sum() > 0.
    if model.risk_writer is not None:
        assert model.risk_writer.weight.grad.abs().sum() > 0.
    if "risk_write_frames" in batch:
        assert batch["risk_write_frames"].grad is None
    assert batch["foot_read"].grad is None and batch["field_features"].grad is None
    assert all(p.grad is None for p in model.future_risk.parameters())
    assert all(p.grad is None for p in model.risk_field.parameters())
    # Calibration gradients remain available for the independent objectives.
    (out["risk_windows"].sum() + out["field_logits"].sum()).backward()
    assert model.future_risk.predict[-1].weight.grad.abs().sum() > 0.
    assert model.future_risk.windows.timing.weight.grad.abs().sum() > 0.
    assert model.risk_field.out.weight.grad.abs().sum() > 0.


@torch.no_grad()
def test_lead_uses_only_increments_and_space_ignores_forecasts():
    from . import distill

    head = torch.ones(2, 160)
    windows = torch.tensor([.15, .20, .28, .48]).view(1, 4, 1, 1).expand(2, 4, 4, 2)
    lead = install(student(), 3.2, inputs="lead").spatial_actor
    expected = torch.tensor([.05, .08, .20]).repeat_interleave(8).expand(2, -1)
    for w in (windows, windows + .1):
        torch.testing.assert_close(lead.actor_input(head, w, None, None)[:, 160:], expected)
    space = install(student(), 3.2, inputs="space")
    readout = space.spatial_actor
    args = (torch.randn(2, 128), torch.randn(2, 12))
    direct = readout.actor_input(head, None, *args)
    torch.testing.assert_close(direct, torch.cat((head, readout(*args)), dim=-1))
    with pytest.raises(ValueError, match="no time input"):
        distill._apply_spatial_options(space, distill.options([
            "--toy-root", ".", "--eval-student", "k.pt", "--eval-full-dr", "--eval-mix-i-dr",
            "--mask-k-input", "time"]))


@torch.no_grad()
@pytest.mark.parametrize("mode", ["lite", "pure"])
def test_reduced_head_observes_only_its_own_inputs(mode):
    from . import distill

    model = install(student(), 3.2, inputs=mode)
    readout = model.spatial_actor
    head = torch.randn(2, 160)
    forecasts = torch.rand(2, 4, 4, 2)
    # Poison both spatial arguments. Neither is an input column of a reduced motor head.
    bad = torch.tensor(float("nan"))
    features = readout.actor_input(head, forecasts, bad, bad)
    expected = torch.cat((head, forecasts.flatten(1)), -1) if mode == "lite" else head
    torch.testing.assert_close(features, expected)
    flags = ["--toy-root", ".", "--eval-student", "k.pt", "--eval-full-dr", "--eval-mix-i-dr", "--mask-k-input"]
    with pytest.raises(ValueError, match="no space input"):
        distill._apply_spatial_options(model, distill.options([*flags, "space"]))
    if mode == "pure":
        torch.testing.assert_close(readout.actor_input(head, forecasts * bad, bad, bad), head)
        with pytest.raises(ValueError, match="no time input"):
            distill._apply_spatial_options(model, distill.options([*flags, "time"]))
    else:
        distill._apply_spatial_options(model, distill.options([*flags, "time"]))
        masked = readout.actor_input(head, forecasts, bad, bad)
        assert not masked[:, -WINDOW_WIDTH:].any()
        torch.testing.assert_close(masked[:, :-WINDOW_WIDTH], head)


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
