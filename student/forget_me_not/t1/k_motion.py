"""K-Motion. Fuse fast local control and visual context once, before the motor MLP."""
import torch
from torch import nn

VERSION = "motion_v1"
WIDTH = 128
BASE_LR = 3.e-5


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
        self.fast = nn.Sequential(nn.Linear(52, WIDTH), nn.LayerNorm(WIDTH), nn.ELU())
        self.gate = nn.Linear(WIDTH, WIDTH)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.)  # ~27% initially. Keep gradients to depth on day one.
        self.scene = nn.Sequential(nn.Linear(context_width, WIDTH), nn.LayerNorm(WIDTH), nn.ELU())

    def forward(self, sensors, step, context):
        # The existing waypoint packet uses x/5, y/5, sin, cos, remaining/50.
        # Return the local offset to metres for sub-metre fan targets.
        local = (sensors[..., 44:46] * 5.).clamp(-2., 2.)
        # The FMN odometer returns dx, dy and dyaw per 20 ms, zero at reset.
        velocity = (step.detach() * 50.).clamp(-3., 3.)
        fast = self.fast(torch.cat((sensors[..., :44], local, sensors[..., 46:49], velocity), -1))
        return torch.cat((fast, self.gate(fast).sigmoid() * self.scene(context)), -1)
