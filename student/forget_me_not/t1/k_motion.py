"""K-Motion. Fuse fast local control and visual context once, before the motor MLP."""
import torch
from torch import nn

VERSION = "motion_v1"
WIDTH = 128
BASE_LR = 3.e-5
RISK_GRAD_SCALES = {"shared": 1., "isolated": 0., "partial": .1}


class RiskGradientProbe:
    """Compare time and map gradients to control on one rollout before clipping.

    Sum each gradient over the lane chunks *before* taking dot products.
    autograd.grad never accumulates into the optimizer's .grad buffers.
    """

    def __init__(self, model):
        self.params = [p for name, p in model.named_parameters()
                       if p.requires_grad and name.startswith(("actor.", "sync_reader.", "risk_writer."))
                       and not name.startswith(("actor.odo_", "actor.module.", "actor.residual_encoder."))]
        self.totals = {}

    def accumulate(self, control, temporal, field):
        for name, loss in (("control", control), ("temporal", temporal), ("field", field)):
            if loss is None or not loss.requires_grad:
                continue
            gradients = torch.autograd.grad(loss, self.params, retain_graph=True, allow_unused=True)
            if name not in self.totals:
                self.totals[name] = [torch.zeros_like(p) for p in self.params]
            active = [(a, g) for a, g in zip(self.totals[name], gradients, strict=True) if g is not None]
            if active:
                torch._foreach_add_(*zip(*active, strict=True))

    @torch.no_grad()
    def report(self):
        if "control" not in self.totals:
            return {}
        vectors = {k: torch.cat([g.flatten() for g in v]).float() for k, v in self.totals.items()}
        control = vectors.pop("control")
        if not vectors:
            return {}
        vectors["risk"] = sum(vectors.values())
        dots = [control.norm()]
        for v in vectors.values():
            dots.extend((v.norm(), v.dot(control)))
        c, *pairs = torch.stack(dots).tolist()
        if not c > 0.:
            return {}
        result = {}
        for name, norm, cross in zip(vectors, pairs[::2], pairs[1::2], strict=True):
            result[name + "_control_norm_ratio"] = norm / c
            result[name + "_control_projection"] = cross / (c * c)
            if norm > 0.:
                result[name + "_control_cosine"] = cross / (c * norm)
        return result


def proposal_lr(iteration, base_lr):
    """500 imitation steps, then joint updates. Explicit smaller rates scale the whole ramp."""
    if iteration < 1 or base_lr <= 0:
        raise ValueError("Invalid K-Motion training step or rate")
    return base_lr * (1. + (1.e-4 / BASE_LR - 1.) * max(0, 500 - iteration) / 499.)


class MotionFusion(nn.Module):
    """One motor head. No reference action, absolute position or simulation inputs.

    Inputs are either [B,D] at inference or [T,B,D] during packed training.
    The GRU estimates causal per-tick displacement in the robot heading frame.
    Supervise that GRU separately, without a policy shortcut to its parameters.
    """

    def __init__(self, context_width):
        super().__init__()
        self.risk_grad_mode = "shared"  # Training only. No new policy weights.
        self.fast = nn.Sequential(nn.Linear(52, WIDTH), nn.LayerNorm(WIDTH), nn.ELU())
        self.gate = nn.Linear(WIDTH, WIDTH)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.)  # ~27% initially. Keep gradients to depth on day one.
        self.scene = nn.Sequential(nn.Linear(context_width, WIDTH), nn.LayerNorm(WIDTH), nn.ELU())

    def risk_memory(self, memory):
        """Scale only the gradient from both risk heads into the shared memory."""
        scale = RISK_GRAD_SCALES[self.risk_grad_mode]
        if scale == 1. or not torch.is_grad_enabled():
            return memory
        if scale == 0.:
            return memory.detach()
        # Identical endpoints preserve the forward value. Only the second
        # endpoint has a gradient, so the risk heads retain their full update.
        return torch.lerp(memory.detach(), memory, scale)

    def forward(self, sensors, step, context):
        # The existing waypoint packet uses x/5, y/5, sin, cos, remaining/50.
        # Return the local offset to metres for sub-metre fan targets.
        local = (sensors[..., 44:46] * 5.).clamp(-2., 2.)
        # The FMN odometer returns dx, dy and dyaw per 20 ms, zero at reset.
        velocity = (step.detach() * 50.).clamp(-3., 3.)
        fast = self.fast(torch.cat((sensors[..., :44], local, sensors[..., 46:49], velocity), -1))
        return torch.cat((fast, self.gate(fast).sigmoid() * self.scene(context)), -1)
