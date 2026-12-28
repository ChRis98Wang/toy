"""Training-only local action response for K-Motion. No new policy state.

The original head covers six control transitions starting with the issued
command. The optional multistep head covers ten. The intervention is upstream of simulated delay. A predictor on
these observations alone cannot certify the effect of changing the command.
"""
from copy import deepcopy
import math

import torch
from torch import nn
import torch.nn.functional as F

VERSION = "action_risk_v1"
MULTI = "action_risk_multistep_sole_v1"


def validation(version):
    if version == MULTI:
        from . import multi_validation
        return multi_validation
    if version == VERSION:
        from . import action_risk_validation
        return action_risk_validation
    raise ValueError("Unknown action response model")

WEIGHT = 1.e-3
# Cover at most one pair of 12-layout DR cycles (25 updates per layout).
LIFETIME = 600
LR = 3.e-4


@torch.no_grad()
def tracking_gap(model, proprio):
    """Observed pre-command tracking proxy in radians, including sensor lag.

    student_observation encodes measured angles relative to home, while the
    previous target is relative to home AND divided by the joint scale.
    Both terms are available before issuing the action. Avoid using a future
    measured error for selection: it can itself be caused by the intervention.
    """
    return (proprio[..., 6:18] - proprio[..., 30:42] * model.joint_scale).abs().mean(-1)


@torch.no_grad()
def tracking_masks(model, batch, fit, greedy, limit=None):
    # The first recorded tick has no preceding ownership/terminal marker.
    history = torch.zeros_like(fit)
    history[1:] = (batch["valid"] & ~batch["done"] & ~batch["takeover"])[:-1]
    gap = tracking_gap(model, batch["proprio"])
    observed = history & torch.isfinite(gap)
    support = observed if limit is None else observed & (gap <= limit)
    return dict(action_fit=fit & observed, action_guide=greedy & support, action_gap=gap)


@torch.no_grad()
def tail_weights(gap, mask, count):
    """Prioritize high tracking gaps without using the event or new action."""
    if count < 1:
        raise ValueError("No eligible tracking samples")
    p75 = gap.masked_fill(~mask, torch.inf).flatten().kthvalue((3 * count + 3) // 4).values
    high = mask & (gap > p75)
    # Compute once for the whole rollout, before recurrent minibatch splits.
    weights = mask.float() + high.float()
    return high, weights * (count / weights.sum().clamp_min(1.))


def _bounded(model, action):
    return (model.decode(action) - model.home) / model.joint_scale


class ActionRisk(nn.Module):
    """A scalar baseline logit and a local slope for each normalized joint.

    Centre on the pre-noise, pre-delay behaviour command. The random component
    is observed, not inferred from the state or a future teacher command.
    """
    def __init__(self, memory_dim):
        super().__init__()
        self.memory_dim = memory_dim
        self.net = nn.Sequential(nn.Linear(memory_dim + 44 + 5 + 12, 128),
                                 nn.LayerNorm(128), nn.ELU(), nn.Linear(128, 13))
        with torch.no_grad():
            self.net[-1].weight[1:].zero_()
            self.net[-1].bias[1:].zero_()
            self.net[-1].bias[0] = -2.

    def coefficients(self, model, memory, proprio, command, centre):
        state = torch.cat((memory, proprio * model.scale, model.encode_command(command),
                           _bounded(model, centre)), -1)
        coeff = self.net(state.detach().float())
        return coeff[..., 0], coeff[..., 1:].tanh() / math.sqrt(12)

    def response(self, model, memory, proprio, command, centre, action, std):
        base, slope = self.coefficients(model, memory, proprio, command, centre)
        delta = (_bounded(model, action) - _bounded(model, centre.detach())) / std
        return base, (slope * delta).sum(-1)


@torch.no_grad()
def intervention(head, model, memory, proprio, command, mean, std, *, radius=1.):
    """Opposite one-tick perturbations, at half or one exploration std in L2.

    The gradient of this local logit at the mean is analytic. Avoid asymmetric
    clipping, including for already-saturated policy outputs. Do not filter on
    any outcome. Unusable rows get identical commands and cannot vote.
    """
    if not math.isfinite(std) or std <= 0:
        raise ValueError("Expected positive finite exploration std")
    if radius not in (.5, 1.):
        raise ValueError("Expected a half or full intervention radius")
    base, slope = head.coefficients(model, memory, proprio, command, mean)
    raw = model.decode(mean, clamp=False)
    margin = model.joint_scale.abs() * std
    free = (raw > model.lo + margin) & (raw < model.hi - margin)
    direction = torch.where(free, slope, 0.)
    norm = direction.norm(dim=-1, keepdim=True)
    change = direction * ((radius * std) / norm.clamp_min(1.e-8))
    minus, plus = mean - change, mean + change
    low = (base + (slope * ((_bounded(model, minus) - _bounded(model, mean)) / std)).sum(-1)).sigmoid()
    high = (base + (slope * ((_bounded(model, plus) - _bounded(model, mean)) / std)).sum(-1)).sigmoid()
    usable = (norm.squeeze(-1) > 1.e-8) & (high > low) & torch.isfinite(mean).all(-1)
    return torch.where(usable[..., None], minus, mean), torch.where(usable[..., None], plus, mean), usable, low, high


def _new(width, device, version=VERSION):
    # Head initialization must not change actor initialization or rollout RNG.
    with torch.random.fork_rng(devices=[]):
        if version == MULTI:
            from .multi_action import SequenceRisk
            return SequenceRisk(width).to(device)
        if version != VERSION:
            raise ValueError("Unknown action response model")
        return ActionRisk(width).to(device)


def load_head(checkpoint, device):
    """Load only a fitted training head for paired simulation, never deployment."""
    state = checkpoint.get("action_risk", {})
    if (checkpoint["config"].get("action_risk") not in (VERSION, MULTI) or state.get("updates", 0) < 1
            or not checkpoint["config"].get("motion_k")):
        raise ValueError("Need a fitted K-Motion action-risk latest.pt after exploration starts")
    head = _new(state["memory_dim"], device, checkpoint["config"]["action_risk"])
    head.load_state_dict(state["head"], strict=True)
    return head.requires_grad_(False).eval()


class ActionRiskTrainer:
    """Separate optimizer and clipping. Only a validated frozen copy can guide."""
    def __init__(self, model, checkpoint=None, *, pairs=None, path=None, version=VERSION):
        self.version = version
        self.multistep = version == MULTI
        if self.multistep:
            # Off-policy padding uses its own RNG, never the actor's stream.
            self.padding_rng = torch.Generator(device=model.home.device)
        self.head = _new(model.actor.memory_dim, model.home.device, version)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=LR)
        self.updates = self.pretrain_updates = 0
        self.pretrain = False
        self.guide = self.evidence = None
        self.stop = 0
        self.active = False
        if checkpoint is not None:
            state = checkpoint.get("action_risk")
            if (checkpoint["config"].get("action_risk") != version or not state
                    or state["memory_dim"] != self.head.memory_dim):
                raise ValueError("Incompatible action risk training state")
            self.head.load_state_dict(state["head"], strict=True)
            self.optimizer.load_state_dict(state["optimizer"])
            self.updates = state["updates"]
            self.pretrain_updates = state.get("pretrain_updates", 0)
            if pairs is not None:
                validate_pairs = validation(version).validate_pairs
                self.guide = load_head(checkpoint, model.home.device)
                self.evidence = validate_pairs(pairs, path)
                if self.evidence["checkpoint_sha256"] != checkpoint["sha256"]:
                    raise ValueError("Checkpoint changed during action-risk verification")
                cfg = checkpoint["config"]
                start = cfg["seed"]
                end = start + math.ceil(cfg["mixed_schedule"]["end"] / cfg["layout_iters"])
                seed = self.evidence["first_seed"]
                if seed < end and seed + self.evidence["layouts"] > start:
                    raise ValueError("Paired guidance requires held-out layouts")
                self.stop = checkpoint["iteration"] + LIFETIME
            elif "guide" in state:
                self.evidence, self.stop = state["evidence"], state["stop"]
                PROTOCOL = validation(version).PROTOCOL
                if (self.evidence.get("protocol") != PROTOCOL
                        or not 0. <= self.evidence.get("tracking_p99_rad", -1.) < math.inf):
                    raise ValueError("Expected a robust paired tracking receipt")
                if not checkpoint["iteration"] <= self.stop <= checkpoint["iteration"] + LIFETIME:
                    raise ValueError("Invalid action-risk guide lifetime")
                self.guide = deepcopy(self.head).requires_grad_(False).eval()
                self.guide.load_state_dict(state["guide"], strict=True)
        elif pairs is not None:
            raise ValueError("Only a resumed fitted head can guide the actor")

    def state_dict(self):
        state = dict(head=self.head.state_dict(), optimizer=self.optimizer.state_dict(),
                     updates=self.updates, memory_dim=self.head.memory_dim)
        if self.multistep:
            state["pretrain_updates"] = self.pretrain_updates
        if self.guide is not None:
            state.update(guide=self.guide.state_dict(), evidence=self.evidence, stop=self.stop)
        return state

    def begin(self, iteration, toys, full, heavy, *, warmup=False):
        self.pretrain = self.multistep and warmup
        if self.multistep:
            self.padding_rng.manual_seed(741021 + iteration)
        if iteration > self.stop:
            self.guide = self.evidence = None
        self.active = (not self.pretrain and self.guide is not None and self.evidence["toys"] == toys
                       and full == 1. and heavy == 1.)
        self.optimizer.zero_grad(set_to_none=True)

    def loss_sums(self, model, batch, out, std, fit_scale, guide_scale):
        if self.multistep:
            from .multi_action import losses
            return losses(self, model, batch, out, std, fit_scale, guide_scale)
        # No context gradients, including through the anchor. Training uses
        # the actual sampled joint target, bounded exactly as in the stream.
        mask = batch["future_valid"] & batch["ppo_lane"] & ~batch["takeover"] & batch["valid"]
        greedy = batch["valid"] & ~batch["takeover"] & ~batch["ppo_lane"]
        if "action_fit" in batch:
            mask = mask & batch["action_fit"]
            greedy = greedy & batch["action_guide"]
        use = mask | greedy if self.active else mask

        def clean(x, selected=use):
            return torch.where(selected[..., None], x.detach(), 0.)

        state = (model, clean(out["memory"]), clean(batch["proprio"]), clean(batch["command"]),
                 clean(batch["issued_mean"]))
        base, response = self.head.response(*state, clean(batch["action"], mask), std)
        target = batch["future_y"][..., 1].any(-1).float()
        logits = base + response
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        fit = (bce * batch.get("action_fit_weights", mask)).sum() * fit_scale
        with torch.no_grad():
            def average(x):
                return (x * mask).sum() * fit_scale
            prediction = logits.sigmoid()
            brier = average((prediction - target).square())
            # Paired local controls at the same state. Diagnostics only, not
            # evidence that a hypothetical alternative would have succeeded.
            blind = average((base.sigmoid() - target).square())
            mirrored = average(((base - response).sigmoid() - target).square())
            stats = dict(action_risk_bce=average(bce), action_risk_weighted_bce=fit.detach(),
                         action_risk_brier=brier,
                         action_risk_base_gain=blind - brier, action_risk_mirror_gain=mirrored - brier,
                         action_risk_pred=average(prediction), action_risk_rate=average(target))
            if "action_high_gap" in batch:
                high = batch["action_high_gap"]
                stats.update(action_high_n=high.float().sum(),
                             action_high_brier=((prediction - target).square() * high).sum(),
                             action_high_rate=(target * high).sum(),
                             action_high_pred=(prediction * high).sum())
        if self.active and guide_scale:
            # Validated on deterministic closed-loop continuations. Only this
            # path has actor gradients. Use the same two-sided joint margins
            # as the intervention, with fixed coefficients from the receipt.
            from .k_guard import exact_sum
            stats["action_risk_greedy_kl_before"] = exact_sum(out["mean"], state[-1], greedy, std) * guide_scale
            raw = model.decode(state[-1], clamp=False)
            margin = model.joint_scale.abs() * std
            free = (raw > model.lo + margin) & (raw < model.hi - margin)
            candidate = torch.where(free & greedy[..., None], out["mean"], state[-1])
            prior, change = self.guide.response(*state, candidate, std)
            score = ((prior + change).sigmoid() * greedy).sum() * guide_scale
            stats["action_risk_actor_probability"] = score.detach()
            fit = fit + WEIGHT * score
        return fit, stats

    def step(self):
        norm = nn.utils.clip_grad_norm_(self.head.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        if self.pretrain:
            self.pretrain_updates += 1
        else:
            self.updates += 1
        return float(norm)
