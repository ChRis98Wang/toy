"""V2 marginalizes over profiles. V3 explicitly queries each XY at both swing heights.

All inputs exist before the command. No chosen intervention, teacher signal,
future command, actual touchdown, or simulator pose is available here.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .foot_memory import TTL, touchdown_centres
from .gait import DT
from .landing_geometry import OFFSET_M, candidate_xy
from .rl_clock import HZ, path_phase


def mask_read(read, mask):
    """Fixed-policy ablations, including both direct and path-mediated dependence."""
    if mask not in ("latest", "shuffle", "neutral"):
        return read
    tokens = read.unflatten(-1, (4, 5, 8)).clone()
    if mask == "latest":
        tokens.masked_fill_(tokens[..., 7:] < .5, -1.)
    else:
        # Shuffle only among known points. Keep position, age and visibility.
        valid = tokens[..., 0] >= 0.
        for part in (tokens[..., :1], tokens[..., 4:6]):
            if mask == "neutral":
                part.masked_fill_(valid[..., None], .5)
            else:
                index = torch.arange(5, device=read.device)
                order = (index + 5 * (~valid)).argsort(-1)
                rank = (valid.long().cumsum(-1) % valid.sum(-1, keepdim=True).clamp_min(1))
                src = order.gather(-1, rank)[..., None].expand_as(part)
                part.copy_(torch.where(valid[..., None], part.gather(-2, src), part))
    return tokens.flatten(-3)


def mask_tokens(tokens, mask):
    """Intervene on one set of probabilities after conditioning the path model."""
    if mask == "v5-foot":
        if tokens.size(-1) != 16:
            raise ValueError("Expected a trajectory token for a foot-only ablation")
        out = tokens.clone()
        out[..., 12].masked_fill_(out[..., 15] > .5, .5)
        return out
    if mask not in ("sole", "limb"):
        return tokens
    out = tokens.clone()
    if mask == "sole":
        for part in (out[..., :1], out[..., 4:6]):
            part.masked_fill_(part >= 0., .5)
    else:
        channels = 3 if out.shape[-1] == 16 else 1
        out[..., -(channels + 1):-1].masked_fill_(out[..., -1:] > 0., .5)
    return out


class PathRisk(nn.Module):
    """Shared sensor context per leg. V3 predicts sole, limb and hard toy events per arc."""

    def __init__(self, *, restore=False, trajectory=False):
        super().__init__()
        # These are fixed link dimensions. Student inference requires neither
        # the training robot package nor the solver when loading an export.
        links = torch.zeros(3, 4, 3)
        if not restore:
            from t1.robot import _geometry
            g = _geometry(torch.device("cpu"), torch.float32)
            links = torch.stack((g.hip, g.knee, g.center))
        self.register_buffer("links", links)
        self.register_buffer("leg", torch.tensor([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]]),
                             persistent=False)
        # Shared context per leg, not repeated in a large per-pixel hidden layer.
        self.state = nn.Linear(9 + 2 + 2 + 6 + 3 + 3 + 5, 32)
        self.trajectory = trajectory
        if trajectory:
            # Match PATH_ARMS[2:] (XY major, then base / +30 mm). This is
            # an intervention query, never the realized outcome or future tape.
            self.register_buffer("lift", torch.tensor([0., 1.]), persistent=False)
        self.point = nn.Linear(12 if trajectory else 11, 32, bias=False)
        self.decode = nn.Sequential(nn.ELU(), nn.Linear(32, 16), nn.ELU(), nn.Linear(16, 3 if trajectory else 1))

    def foot_xy(self, angles, gravity):
        """Forward kinematics of the four centres, in the estimated heading."""
        hip, knee, centre = self.links.unbind()
        roll, pitch, bend = angles.unflatten(-1, (4, 3)).unbind(-1)

        def rotate(angle, link):
            x, y, z = link.unbind(-1)
            c, s = angle.cos(), angle.sin()
            return torch.stack((c*x + s*z, y.expand_as(c), c*z - s*x), -1)

        x, y, z = (rotate(pitch, knee) + rotate(pitch + bend, centre)).unbind(-1)
        c, s = roll.cos(), roll.sin()
        feet = hip + torch.stack((x, c*y - s*z, s*y + c*z), -1)
        up = F.normalize(-gravity, dim=-1)
        left = F.normalize(torch.stack((torch.zeros_like(up[..., 0]), up[..., 2], -up[..., 1]), -1), dim=-1)
        axes = torch.stack((torch.linalg.cross(left, up), left), -1)
        return feet @ axes

    @torch.no_grad()
    def features(self, sensors, step, relief, read, home, frequency):
        latest = read.detach().unflatten(-1, (4, 5, 8)).float()
        centres = touchdown_centres(sensors[..., :44], step, frequency)
        xy = candidate_xy(centres)
        feet = self.foot_xy(sensors[..., 6:18] + home, sensors[..., 3:6])
        offset = (xy - centres.unsqueeze(-2)) / OFFSET_M
        relative = (xy - feet.unsqueeze(-2)) / .2
        point = torch.cat((latest[..., :3], latest[..., 3:4] / TTL, latest[..., 4:7], offset, relative), -1)
        joints = sensors[..., 6:42].unflatten(-1, (3, 4, 3)).transpose(-3, -2).flatten(-2)
        shape = joints.shape[:-1]
        phase = sensors[..., 42:44]
        motion = torch.cat((phase, sensors[..., :6], (step / DT).clamp(-3., 3.)), -1)
        context = torch.cat((joints, self.leg.expand(*shape, 2), motion.unsqueeze(-2).expand(*shape, 11),
                             relief.unflatten(-1, (4, 3)), latest[..., 0]), -1)
        # Restrict the dynamic evidence to the same early-swing clock as the
        # physical trials. An unavailable prediction must not mean "safe".
        cycle = torch.atan2(phase[..., 0], phase[..., 1]) / math.tau
        shift = torch.where(self.leg.prod(-1) > 0, -.05, .45)
        upcoming = (cycle[..., None] + frequency * DT + shift).remainder(1.)
        early = path_phase(upcoming) if frequency == HZ else upcoming <= .20
        if self.trajectory:
            profiles = point.unsqueeze(-2).expand(*point.shape[:-1], 2, point.size(-1))
            lift = self.lift[:, None].expand(*profiles.shape[:-1], 1)
            point = torch.cat((profiles, lift), -1).flatten(-3, -2)
        return context, point, early

    def forward(self, sensors, step, relief, read, home, frequency):
        context, point, early = self.features(sensors, step, relief, read, home, frequency)
        logits = self.decode(self.state(context).unsqueeze(-2) + self.point(point))
        probability = logits.detach().float().sigmoid()
        active = early[..., None, None].expand_as(probability[..., :1])
        tokens = torch.cat((point, probability.masked_fill(~active, 0.), active.float()), -1)
        if self.trajectory:
            return logits, tokens
        return logits.squeeze(-1), tokens
