"""Isolate the direct foot-memory output without discarding landing evidence."""
import pytest
import torch

from . import distill
from .distill_policy import JointStudent
from .foot_memory import SLOTS, touchdown_centres
from .test_foot_local import _clock


EVAL = ["--eval-student", "i.pt", "--eval-full-dr", "--eval-mix-i-dr"]


def options(*flags):
    return distill.options(["--toy-root", ".", "--device", "cpu", "--ablate-foot-action", *flags])


@pytest.mark.parametrize("flags", [
    [], ["--eval-teacher", "teacher.pt"], EVAL[:-1], [*EVAL[:2], EVAL[-1]],
    [*EVAL, "--foot-read", "off"], [*EVAL, "--ablate-candidate"],
    [*EVAL, "--ablate-plan"], [*EVAL, "--eval-risk-map", "anchored"],
])
def test_conflicting_controls_rejected(flags):
    with pytest.raises(SystemExit):
        options(*flags)


def student():
    model = JointStudent("small", sync_read=True, foot_memory=True, future_risk=True,
                         adaptive_distill=True).eval()
    model.enable_candidates(3.2, locked=True, conditioned=True)
    model.enable_risk_windows()
    model.enable_risk_field("future")
    model.enable_sweep(restore=True)
    return model


def test_reject_another_decoder():
    model = student()
    model.candidates.conditioned = False
    with pytest.raises(ValueError, match="conditioned point lock"):
        distill._apply_spatial_options(model, options(*EVAL))


@torch.no_grad()
@pytest.mark.parametrize("risk_off", [False, True])
def test_evidence_and_lock_survive_at_fixed_state(risk_off):
    args = options(*EVAL, *(["--ablate-risk"] if risk_off else []))
    model = student()
    mem = model.foot_memory
    # Exercise nonzero learned residuals, not just the zero-init identity.
    mem.mapper[-1].weight.normal_(0., .1)
    model.candidates.mapper[-1].bias.fill_(.3)
    model.future_risk.correct[-1].bias.fill_(.5)
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    p = _clock(torch.tensor([.035, .535]))
    step = torch.zeros(2, 3)
    step[:, 0] = .01
    centres = touchdown_centres(p, step, 3.2)
    bank = torch.zeros(2, SLOTS, 4)
    bank[:, 16:20, :2] = centres + .003
    bank[:, 16:20, 2:] = torch.tensor([.92, .1])
    sensors = torch.cat((p, torch.zeros(2, 5)), -1)
    m = torch.zeros(2, model.actor.memory_dim)
    read = mem.read(bank, p, step)
    assert read.any() and mem(read, sensors).any()

    def locked(evidence):
        return model.candidates.locked(m, sensors, evidence, step, torch.zeros(2, 12), centres=centres)

    def forecasts():
        return model.future_risk(m, sensors, read, torch.zeros(2, 12), field_features=torch.zeros(2, 12))

    prior = locked(read)
    logits, residual, windows = forecasts()
    assert prior[3].any() and prior[4].any() and residual.any()
    distill._apply_spatial_options(model, args)
    after = mem.read(bank, p, step)
    torch.testing.assert_close(after, read)
    assert not mem(after, sensors).any()
    torch.testing.assert_close(locked(after), prior)
    if args.ablate_risk:
        model.future_risk.enabled = False
    prediction, delta, extra = forecasts()
    torch.testing.assert_close(prediction, logits)
    torch.testing.assert_close(extra, windows)
    torch.testing.assert_close(delta, torch.zeros_like(delta) if risk_off else residual)
    torch.testing.assert_close(model.state_dict(), weights)


def test_forecast_only_skips_action_layers_and_keeps_predictor_gradients(monkeypatch):
    from .foot_memory import READ_SIZE
    from .future_risk import risk_sums
    from .risk_windows import window_sums

    model = student()
    head = model.future_risk
    memory, sensors, evidence, proposal, field = (
        torch.randn(5, 2, width, requires_grad=True)
        for width in (model.actor.memory_dim, 49, READ_SIZE, 12, 12)
    )
    inputs = memory, sensors, evidence, proposal
    with torch.no_grad():
        head.correct[-1].bias.fill_(.3)
        head.windows.reaction.bias.fill_(.2)
        old_logits, old_delta, old_windows = head(*inputs, field_features=field)
        assert old_delta.any()

    def forbidden(*args, **kwargs):
        pytest.fail("Forecast-only mode executed an action layer")

    for layer in (head.correct[0], head.correct[-1], head.field_correct, head.windows.reaction):
        monkeypatch.setattr(layer, "forward", forbidden)
    head.enabled = False
    logits, delta, windows = head(*inputs, field_features=field)
    assert not delta.any() and not delta.requires_grad
    torch.testing.assert_close(logits, old_logits, rtol=0, atol=0)
    torch.testing.assert_close(windows, old_windows, rtol=0, atol=0)
    target = torch.zeros_like(windows, dtype=torch.bool)
    valid = torch.ones(windows.shape[:3], dtype=torch.bool)
    primary, _ = risk_sums(logits, target[:, :, 2], valid[:, :, 2], 1.)
    auxiliary, _ = window_sums(windows, target, valid, torch.ones(4))
    (primary + auxiliary).backward()
    for layer in (head.predict[-1], head.field_predict, head.windows.timing):
        assert layer.weight.grad.abs().sum() > 0.
    assert memory.grad.abs().sum() > 0.
    assert proposal.grad is None and field.grad is None and evidence.grad is None


def single_payload(model):
    from . import mix_i, risk_field, risk_windows
    from .distill_policy import ADAPTIVE_V2
    from .distill_protocol import migrate_single_lock, protocol_config
    from .test_mix_g_deploy import _payload

    ck = _payload(model, "F")
    ck["config"].update(adaptive_distill=ADAPTIVE_V2, mix_i=mix_i.VERSION, ppo_reward="impact_v3",
                        risk_windows=risk_windows.VERSION, field_rank="swept_v1", risk_field_mode="future",
                        risk_field=risk_field.MAP_VERSIONS[model.risk_field.map_mode],
                        risk_map_mode=model.risk_field.map_mode,
                        **protocol_config("F", {"action_profile": "conditioned"}, False))
    migrate_single_lock(ck)
    return ck


def test_single_contract_cannot_silently_change_on_load():
    from .distill_protocol import MARKER

    ck = single_payload(student())
    model = JointStudent.from_payload(ck)
    distill._eval_risk_map(model, "anchored")
    assert model.candidates.use_risk and model.risk_field.sweep is not None
    assert not model.foot_memory.action_enabled and not model.future_risk.enabled
    assert model.plan_action is None and model.foot_memory.read_mode == "all"
    ck["config"]["action_profile"] = "conditioned"
    with pytest.raises(RuntimeError, match=MARKER):
        JointStudent.from_payload(ck)
    ck["config"]["action_profile"] = "single_lock"
    del ck["student"][MARKER]
    with pytest.raises(ValueError, match="marker"):
        JointStudent.from_payload(ck)


@torch.no_grad()
def test_fork_matches_the_two_ablation_flags_for_identical_observations():
    from .test_distill_d_replay import FootMemoryReplayTest

    fixture = FootMemoryReplayTest()
    fixture.setUp()
    batch = fixture.batch
    baseline = student()
    baseline.candidates.mapper[-1].bias.fill_(.22)
    baseline.foot_memory.mapper[-1].weight.normal_(0., .1)
    baseline.future_risk.correct[-1].bias.fill_(.4)
    fork = JointStudent.from_payload(single_payload(baseline)).eval()
    distill._apply_spatial_options(baseline, options(*EVAL, "--ablate-risk"))
    baseline.future_risk.enabled = False
    state = baseline.initial(3)
    fork_state = fork.initial(3)
    for t, done in enumerate(batch["done"]):
        obs = {k: v[t] for k, v in batch.items() if k != "done"}
        expected, state, aux = baseline.act(**obs, state=state)
        actual, fork_state, new_aux = fork.act(**obs, state=fork_state)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(fork_state, state)
        for key in ("field_cost", "risk_windows"):
            torch.testing.assert_close(new_aux[key], aux[key])
        state[done] = 0.
        fork_state[done] = 0.


def test_stress_evaluation_accepts_96_toys():
    args = distill.options(["--toy-root", ".", *EVAL, "--toys", "96", "--layouts", "10",
                            "--num-envs", "128", "--seed", "990101", "--vision-seed-mode", "layout",
                            "--start-mode", "standard"])
    assert args.eval_full_dr and args.eval_mix_i_dr and args.toys == 96
    assert not args.eval_teacher and not args.teacher
