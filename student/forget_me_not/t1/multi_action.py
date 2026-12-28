"""Experimental causal-prefix action response. Training and matched probes only.

Inputs after t are interventions in standard-normal PPO coordinates, NEVER
future observations, terrain, tracking labels or future policy means. A time
prefix, not the complete perturbation tape, determines each prediction.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .action_risk import WEIGHT, _bounded
from .future_risk import future_labels
from .k_guard import exact_sum
from .risk_windows import STEPS

TICKS = STEPS[-1]  # 10 * 20 ms
LEGS = ("fl", "fr", "rl", "rr")
COMMAND_WEIGHT = .2
GAP_WEIGHT = .2


def windows(x):
    """[T,B,...] -> [T,B,10,...], right padding only."""
    padded = torch.cat((x, x.new_zeros(TICKS - 1, *x.shape[1:])))
    return padded.unfold(0, TICKS, 1).movedim(-1, 2)


def prefix(valid, done):
    """Keep the terminal tick, stop at holes and never cross a reset."""
    allowed = windows(valid & ~done)
    prior = torch.cat((torch.ones_like(allowed[..., :1]), allowed[..., :-1]), -1)
    return prior.long().cumprod(-1).bool() & windows(valid)


@torch.no_grad()
def complete_fit(batch, autonomous):
    peak = batch["sole_toy_peak_n"]
    ok = (autonomous & torch.isfinite(peak).all(-1) & (peak >= 0.).all(-1) & torch.isfinite(batch["measured_q"]).all(-1)
          & torch.isfinite(batch["action"]).all(-1) & torch.isfinite(batch["issued_mean"]).all(-1))
    seen = prefix(ok, batch["done"])
    return batch["wide_valid"][..., -1] & (seen[..., -1] | (seen & windows(batch["done"])).any(-1))


class SequenceRisk(nn.Module):
    """One response surface anchored at the pre-action observation.

    Time embeddings and a lower-triangular mask allow all steps to run in
    parallel. Each command is the predicted closed-loop mean plus that tick's
    exploration perturbation. The first mean is known exactly.
    """
    def __init__(self, memory_dim):
        super().__init__()
        self.memory_dim = memory_dim
        self.encode = nn.Sequential(nn.Linear(memory_dim + 44 + 5 + 12, 128),
                                    nn.LayerNorm(128), nn.ELU(), nn.Linear(128, 64))
        self.time = nn.Parameter(torch.randn(TICKS, 64) * .05)
        self.effect = nn.Linear(TICKS * 12, 64, bias=False)
        # No random response to perturbations during deterministic warmup.
        # The command pathway still includes the known actuator transformation.
        nn.init.zeros_(self.effect.weight)
        self.plan = nn.Linear(64, 12)
        self.error = nn.Linear(64, 12)
        self.hazard = nn.Sequential(nn.Linear(64 + 12 + 12, 48), nn.ELU(), nn.Linear(48, 4))
        self.impact = nn.Linear(48, 4)
        self.union = nn.Linear(64, 1)
        nn.init.constant_(self.hazard[-1].bias, -5.)
        self.register_buffer("causal", torch.ones(TICKS, TICKS).tril().repeat_interleave(12, -1))
        self.register_buffer("ends", torch.tensor(STEPS) - 1)

    def forward(self, model, memory, proprio, command, centre, noise, std):
        if noise.shape != (*centre.shape[:-1], TICKS, 12) or not 0. < std < float("inf"):
            raise ValueError("Expected 10x12 normalized innovations and positive std")
        centre = centre.detach().float()
        state = torch.cat((memory, proprio * model.scale, model.encode_command(command),
                           _bounded(model, centre)), -1).detach().float()
        latent = self.encode(state)
        base = latent.unsqueeze(-2) + self.time
        changes = self.effect(noise.float().flatten(-2).unsqueeze(-2) * self.causal)
        hidden = F.elu(base + changes)
        # No access to this or a later perturbation in the predicted policy mean.
        before = F.elu(base[..., 1:, :] + changes[..., :-1, :])
        shift = F.pad(self.plan(before), (0, 0, 1, 0))
        target = model.decode(centre.unsqueeze(-2) + shift + std * noise)
        # Signed post-step tracking error in radians, including latency.
        error = .1 * self.error(hidden)
        risk_inputs = torch.cat((hidden, (target - model.home) / model.joint_scale,
                                 error.detach() * 10.), -1)
        features = self.hazard[1](self.hazard[0](risk_inputs))
        rate = F.softplus(self.hazard[2](features).float())

        def cumulative(intensity):
            return -torch.expm1(-intensity.cumsum(-2).index_select(-2, self.ends))

        # Severity is a subset of pressing a toy. Neither target includes
        # any component of the floor reaction or the rest of the leg.
        legs = cumulative(rate)
        hard = cumulative(rate * self.impact(features).float().sigmoid())
        # No independence assumption. One mixing coefficient per anchor
        # keeps the union monotone and within the Frechet bounds at all times.
        low = legs.amax(-1)
        high = legs.sum(-1).clamp_max(1.)
        any_leg = low + self.union(latent).sigmoid() * (high - low)
        return dict(legs=legs, hard=hard, any=any_leg, target=target, error=error)


def _bce(p, y):
    p = p.clamp(1.e-7, 1.-1.e-7)
    return -torch.where(y, p.log(), torch.log1p(-p))


def losses(trainer, model, batch, out, std, fit_scale, guide_scale):
    """Warm up on nominal students, then fit exploration. Never use teacher actions."""
    mask = batch["action_fit"]
    greedy = batch["action_guide"]
    use = mask | greedy if trainer.active else mask

    def clean(x, selected=use):
        return torch.where(selected[..., None], x.detach(), 0.)

    state = (model, clean(out["memory"]), clean(batch["proprio"]),
             clean(batch["command"]), clean(batch["issued_mean"]))
    role = ~batch["ppo_lane"] if trainer.pretrain else batch["ppo_lane"]
    valid = batch["valid"] & ~batch["takeover"] & role
    alive = prefix(valid, batch["done"]) & mask[..., None]
    # PPO adds IID noise BEFORE actuator clipping. Subtract the recorded
    # behaviour mean, never the updated policy. Beyond a terminal fill with
    # independent innovations, so the input cannot reveal termination time.
    if trainer.pretrain:
        tape = state[-1].new_zeros((*mask.shape, TICKS, 12))
    else:
        draws = (clean(batch["action"], valid) - clean(batch["issued_mean"], valid)) / std
        tape = windows(draws)
        filler = torch.randn(tape.shape, device=tape.device, dtype=tape.dtype, generator=trainer.padding_rng)
        tape = torch.where(alive[..., None], tape, filler)
    pred = trainer.head(*state, tape, std)
    sole_y, _ = future_labels(batch["sole_toy_peak_n"], valid, batch["done"], steps=STEPS)
    y, hard = sole_y.unbind(-1)
    any_y = y.any(-1)
    leg_loss = _bce(pred["legs"], y).mean((-1, -2))
    any_loss = _bce(pred["any"], any_y).mean(-1)
    issued = model.decode(clean(batch["action"], valid))
    q_ref = torch.where(alive[..., None], windows(issued), 0.)
    gap_ref = torch.where(alive[..., None], windows(clean(batch["measured_q"], valid)) - q_ref, 0.)

    def sequence_mean(x):
        return x.mean(-1).masked_fill(~alive, 0.).sum(-1) / alive.sum(-1).clamp_min(1)

    def regress(x, ref):
        return sequence_mean(F.smooth_l1_loss(x, ref, beta=.05, reduction="none"))

    command_loss = regress(pred["target"], q_ref)
    gap_loss = regress(pred["error"], gap_ref)
    hard_loss = _bce(pred["hard"], hard).mean((-1, -2))
    bce = .5 * (leg_loss + any_loss) + .25 * hard_loss
    obj = bce + COMMAND_WEIGHT * command_loss + GAP_WEIGHT * gap_loss
    fit = (obj * batch["action_fit_weights"]).sum() * fit_scale
    with torch.no_grad():
        def avg(v):
            return v.masked_fill(~mask, 0.).sum() * fit_scale

        p, label = pred["any"][..., -1], any_y[..., -1].float()
        brier = (p-label).square()
        stats = dict(action_risk_bce=avg(bce), action_risk_weighted_bce=(
            bce * batch["action_fit_weights"]).sum() * fit_scale,
            action_risk_brier=avg(brier), action_risk_pred=avg(p), action_risk_rate=avg(label),
            multi_plan_mae_rad=avg(sequence_mean((pred["target"]-q_ref).abs())),
            multi_error_mae_rad=avg(sequence_mean((pred["error"]-gap_ref).abs())),
            multi_measured_mae_rad=avg(sequence_mean((pred["target"]+pred["error"]-q_ref-gap_ref).abs())))
        hp = pred["hard"][..., -1, :]
        hy = hard[..., -1, :].float()
        stats.update(multi_sole_hard_brier=avg((hp-hy).square().mean(-1)),
                     multi_sole_hard_pred=avg(hp.mean(-1)), multi_sole_hard_rate=avg(hy.mean(-1)))
        if not trainer.pretrain:
            # One in eight time indices, scored before the optimizer step.
            # Same realised labels throughout. This is a predictive control,
            # never a substitute for re-running physics with a changed tape.
            short = (model, *(x[1::8] for x in state[1:]))
            e, selected = tape[1::8], mask[1::8]
            blind = trainer.head(*short, torch.zeros_like(e), std)
            reverse = trainer.head(*short, -e, std)

            def contrast(v):
                return v.masked_fill(~selected, 0.).sum()

            def gain(test):
                return contrast((test["any"][..., -1]-label[1::8]).square() - brier[1::8])

            actual = pred["legs"][1::8, ..., -1, :]
            rev = reverse["legs"][..., -1, :]
            observed = y[1::8, ..., -1, :].float()
            stats.update(multi_contrast_count=selected.float().sum(),
                         multi_contrast_base_gain=gain(blind),
                         multi_contrast_mirror_gain=gain(reverse),
                         multi_contrast_response_abs=contrast((rev - actual).abs().mean(-1)),
                         multi_contrast_leg_mirror_gain=contrast(
                             ((rev - observed).square() - (actual - observed).square()).mean(-1)))
        high = batch["action_high_gap"]
        stats["action_high_n"] = high.float().sum()
        for key, value in (("brier", brier), ("rate", label), ("pred", p)):
            stats["action_high_" + key] = value.masked_fill(~high, 0.).sum()
        for j, tick in enumerate(STEPS):
            err = (pred["legs"][..., j, :] - y[..., j, :].float()).square()
            stats[f"multi_{tick*20}ms_leg_brier"] = avg(err.mean(-1))
            for k, leg in enumerate(LEGS):
                key = f"multi_{tick*20}ms_{leg}_"
                stats[key + "brier"] = avg(err[..., k])
                stats[key + "rate"] = avg(y[..., j, k].float())
                stats[key + "pred"] = avg(pred["legs"][..., j, k])

    if trainer.active and guide_scale:
        # Fixed recorded states. Differentiate only the action displacement
        # on eligible ticks. A terminal, takeover, gap or invalid tick cuts
        # that window; no gradient to an old mean or a future observation.
        stats["action_risk_greedy_kl_before"] = exact_sum(out["mean"], state[-1], greedy, std) * guide_scale
        raw = model.decode(state[-1], clamp=False)
        margin = model.joint_scale.abs() * std
        free = (raw > model.lo + margin) & (raw < model.hi - margin)
        delta = torch.where(greedy[..., None] & free, out["mean"] - state[-1], 0.) / std
        live = prefix(greedy, batch["done"])
        proposal = torch.where(live[..., None], windows(delta), 0.)
        score = trainer.guide(*state, proposal, std)["any"][..., -1]
        guided = score.masked_fill(~greedy, 0.).sum() * guide_scale
        stats["action_risk_actor_probability"] = guided.detach()
        fit = fit + WEIGHT * guided
    return fit, stats


def intervention(head, model, memory, proprio, command, mean, std):
    """Compute one common 120-dimensional direction before forking physics."""
    state = (model, memory.detach(), proprio.detach(), command.detach(), mean.detach())
    with torch.enable_grad():
        zero = mean.new_zeros((*mean.shape[:-1], TICKS, 12), requires_grad=True)
        nominal = head(*state, zero, std)
        slope, = torch.autograd.grad(nominal["any"][..., -1].sum(), zero)
    raw = model.decode(mean, clamp=False)
    margin = model.joint_scale.abs() * std
    free = (raw > model.lo + margin) & (raw < model.hi - margin)
    slope[..., 0, :] *= free
    norm = slope.flatten(-2).norm(dim=-1)
    direction = slope / norm.clamp_min(1.e-8)[..., None, None]
    usable = torch.isfinite(norm) & (norm > 1.e-8)
    tapes, scores = {}, {}
    for arm, radius in (("nominal", 0.), ("minus", -1.), ("plus", 1.),
                        ("half_minus", -.5), ("half_plus", .5)):
        tape = direction * radius
        with torch.no_grad():
            pred = head(*state, tape, std)
        tapes[arm] = tape
        scores[arm + "_prob"] = pred["any"][..., -1]
        scores[arm + "_leg_prob"] = pred["legs"][..., -1, :]
    centre = scores["nominal_prob"]
    for prefix_key in ("", "half_"):
        usable &= (scores[prefix_key+"minus_prob"] < centre) & (centre < scores[prefix_key+"plus_prob"])
    return tapes, scores, usable
