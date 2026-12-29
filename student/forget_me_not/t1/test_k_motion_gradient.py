"""K-Motion ablations change the risk-to-memory gradient only."""
import pytest
import torch

from . import toy_anticipation
from .distill_protocol import K_INPUTS
from .future_risk import future_labels, risk_sums
from .packed import packed_replay
from .risk_field import field_sums
from .risk_windows import STEPS, window_sums
from .spatial_actor import install
from .test_foot_action_ablation import student
from .test_k_actor import _collect


def _losses(out, batch):
    peaks = torch.zeros(*batch["done"].shape, 4)
    peaks[7, 0, 2] = 90.
    labels, valid = future_labels(peaks, torch.ones_like(batch["done"]), batch["done"], steps=STEPS)
    temporal, _ = risk_sums(out["future_logits"], labels[:, :, 2], valid[:, :, 2], 1.)
    windows, _ = window_sums(out["risk_windows"], labels, valid, torch.ones(4))
    weight = toy_anticipation.weights(labels, valid, 1)
    windows = windows + toy_anticipation.loss_sum(out["risk_windows"], labels, weight)
    maps = out["field_logits"]
    observed = torch.ones(maps.shape[:2], dtype=torch.bool)
    field, _ = field_sums(maps, torch.zeros_like(maps), batch["field_grid_frames"], observed, 1.)
    return dict(time=temporal + windows, field=field, action=out["mean"].square().sum(),
                auxiliary=out["memory"].square().sum())


@pytest.mark.parametrize("variant", K_INPUTS)
def test_only_risk_gradients_into_shared_memory_are_scaled(variant):
    torch.manual_seed(47)
    model = install(student(), 3.2, inputs=variant, motion_k=True)
    # Exercise the paths which have zero-initialized output layers at step one.
    with torch.no_grad():
        model.risk_field.film.weight.normal_(0., .03)
        model.future_risk.leg_refine.out[-1].weight.normal_(0., .03)
    batch, issued, _ = _collect(model)
    fusion = model.spatial_actor.motion
    assert fusion.risk_grad_mode == "shared"
    trunk = dict(cnn=next(model.actor.observation_encoders.parameters()),
                 fmn=model.actor.memory_encoder[0].weight,
                 reader=next(model.sync_reader.query.parameters()))
    if model.risk_writer is not None:
        trunk["writer"] = model.risk_writer.weight
    heads = dict(time=model.future_risk.predict[0].weight, field=model.risk_field.film.weight,
                 action=fusion.scene[0].weight)
    params = {**trunk, **heads, "odo": model.actor.odo_head.weight}
    reference = {}
    for mode, scale in (("shared", 1.), ("partial", .1), ("isolated", 0.)):
        fusion.risk_grad_mode = mode
        out = packed_replay(model, model.initial(3), batch, return_memory=True)
        if mode == "shared":
            torch.testing.assert_close(out["mean"], issued, atol=5e-6, rtol=1e-4)
            forward = {k: out[k].detach() for k in ("mean", "memory", "future_logits", "risk_windows", "field_logits")}
        else:
            for key, expected in forward.items():
                assert torch.equal(out[key], expected)
        for loss_name, loss in _losses(out, batch).items():
            grads = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True, retain_graph=True)
            for name, grad in zip(params, grads, strict=True):
                factor = scale if loss_name in ("time", "field") and name in trunk else 1.
                if not factor or (name not in trunk and name != loss_name):
                    assert grad is None, (variant, mode, loss_name, name)
                elif mode == "shared":
                    assert grad is not None and grad.norm() > 0., (variant, loss_name, name)
                    reference[loss_name, name] = grad
                else:
                    expected = reference[loss_name, name] * factor
                    torch.testing.assert_close(grad, expected, atol=1.e-6, rtol=1.e-4)


def test_passive_gradient_measurement_sums_chunks_before_cosine_and_preserves_grad():
    from .k_motion import RiskGradientProbe

    model = torch.nn.Module()
    model.actor = torch.nn.Linear(2, 1, bias=False)
    w = model.actor.weight[0]
    probe = RiskGradientProbe(model)
    model.actor.weight.grad = torch.ones_like(model.actor.weight)
    for c, t, f in (([1., 2.], [-2., 1.], [1., 3.]), ([1., -2.], [1., 1.], [0., -3.])):
        probe.accumulate(*(w @ torch.tensor(x) for x in (c, t, f)))
    # Control (2,0), temporal (-1,2), field (1,0), combined risk (0,2).
    assert torch.equal(model.actor.weight.grad, torch.ones_like(model.actor.weight))
    metrics = probe.report()
    assert metrics["risk_control_norm_ratio"] == 1.
    assert metrics["risk_control_cosine"] == metrics["risk_control_projection"] == 0.
    assert metrics["temporal_control_projection"] == -.5
    assert metrics["field_control_projection"] == .5
    w.sum().backward()
    assert torch.equal(model.actor.weight.grad, torch.full_like(model.actor.weight, 2.))
