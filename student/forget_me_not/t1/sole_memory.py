"""Profile M. Four control-rate queries over the actual retained FMN entries."""
import torch
from torch import nn

from . import gait
from .sync_read import relative_pose

RECENT = 16
LONG = 16
WIDTH = 24
VERSION = "sole_read_16_16_v1"


class SoleKinematics(nn.Module):
    """Nominal T1 support geometry. No simulator, passive wheel angle or contact sensor."""

    def __init__(self):
        super().__init__()
        # Same public offsets as t1.robot. The rear support is under the wheel
        # centre, not the outer end of the axle. Keep inference self-contained.
        constants = dict(
            home=gait.HOME, hip_x=[.1734, .1734, -.1732, -.1732],
            hip_y=[.06, -.06, .057, -.057], lateral=[.10615, -.10615, .077065, -.077365],
            upper=[.215, .215, .235, .235], lower=[.21228, .21228, .245, .245],
            ankle=[-.021555, -.021555, 0., 0.], radius=[.022, .022, .07, .07],
        )
        for name, values in constants.items():
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32), persistent=False)

    def forward(self, sensors):
        """Body-frame sole XYZ and joint-induced velocity, not world velocity.

        Input is the existing scaled FMN observation. Gravity translates hub
        to sole. The velocity holds body attitude fixed (J(q) qdot).
        """
        roll, pitch, knee = (sensors[..., 6:18] + self.home).unflatten(-1, (4, 3)).unbind(-1)
        dr, dp, dk = (sensors[..., 18:30] * 20.).unflatten(-1, (4, 3)).unbind(-1)
        shin, ds = pitch + knee, dp + dk
        sr, cr = roll.sin(), roll.cos()
        x1, z1 = -self.upper * pitch.sin(), -self.upper * pitch.cos()
        ss, cs = shin.sin(), shin.cos()
        x2 = self.ankle * cs - self.lower * ss
        z2 = -self.ankle * ss - self.lower * cs
        y = cr * self.lateral - sr * (z1 + z2)
        z = sr * self.lateral + cr * (z1 + z2)
        position = torch.stack((self.hip_x + x1 + x2, self.hip_y + y, z), -1)
        position = position + self.radius[:, None] * sensors[..., None, 3:6]
        vx, vz = z1 * dp + z2 * ds, -x1 * dp - x2 * ds
        velocity = torch.stack((vx, -dr * z - sr * vz, dr * y + cr * vz), -1)
        return torch.cat((position * 4., velocity), -1)


class SoleReader(nn.Module):
    """Control-rate queries for FL/FR/RL/RR, sharing one key/value projection."""

    def __init__(self, actor):
        super().__init__()
        if (actor.recent_length, actor.long_term_length) != (RECENT, LONG):
            raise ValueError("Expected M's 16 recent and 16 long-term entries")
        self.fk = SoleKinematics()
        self.query = nn.Linear(50, 4 * WIDTH)
        self.local = nn.Linear(6, WIDTH, bias=False)
        self.content = nn.Sequential(nn.LayerNorm(actor.d_model), nn.Linear(actor.d_model, 2 * WIDTH))
        self.position = nn.Linear(5, 2 * WIDTH, bias=False)
        self.out = nn.Linear(4 * WIDTH, actor.memory_dim, bias=False)
        nn.init.normal_(self.out.weight, std=.01)
        self.probe = "full"  # Evaluation only. Never persisted in a checkpoint.

    def forward(self, held, sensors, age_s, projected, pose, valid, lag):
        sole = self.fk(sensors)
        if self.probe == "no-sole":
            sole = torch.zeros_like(sole)
        q = self.query(torch.cat((sensors, age_s[..., None] * 10.), -1)).unflatten(-1, (4, WIDTH))
        q = q + self.local(sole)
        x, y, yaw = pose.unbind(-1)
        # Frame lag is a count, not elapsed seconds. The pose is exposure-aligned.
        geometry = torch.stack((x * 4., y * 4., yaw.sin(), yaw.cos() - 1., lag.log1p()), -1)
        key, value = (projected + self.position(geometry)).chunk(2, -1)
        scores = (q @ key.transpose(-1, -2)) * WIDTH**-.5
        mask = valid.unsqueeze(-2)
        weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(-1) * mask
        context = weights @ value
        if self.probe == "no-query":
            context = torch.zeros_like(context)
        return held + self.out(context.flatten(-2)), sole, context, weights.detach()

    def online(self, actor, state, held, sensors, age_s):
        end = actor.cache_state_dim - actor.memory_length
        tokens = state[:, end - actor.memory_length * actor.d_model:end].unflatten(-1, (-1, actor.d_model))
        valid = state[:, end:actor.cache_state_dim] > .5
        _, number, written, _ = actor._split_selection(state)
        pose = actor._split_pose(state).transpose(-1, -2)
        return self(held, sensors, age_s, self.content(tokens), pose, valid,
                    (number[:, None] - written).clamp_min(0.))

    def replay(self, held, sensors, age_s, cache, flags, tags, new_tokens, optical, valid,
               frame_ep, index, episode, motion, choices, number, written):
        """Recreate the *post-write* bank per tick using collection's slot choices.

        Project each input once per lane, before gathering. No time loop, no
        ragged GPU indexing, no attention to a future frame or previous episode.
        """
        if self.probe != "full":
            raise ValueError("Memory probes are for standalone evaluation")
        keys = self.content(torch.cat((cache[:, -1], new_tokens), 1))
        poses = torch.cat((tags, optical), 1)
        ok = torch.cat((flags > .5, valid), 1)
        ep = torch.cat((frame_ep.new_zeros(len(keys), LONG + RECENT), frame_ep), 1)
        lane = torch.arange(len(keys), device=index.device)[:, None]
        # On arrival i (1-based), the departing FIFO entry is LONG+i-1.
        writes = torch.where(choices, LONG + index[..., None] - 1, -1)
        long_ids = writes.cummax(0).values.maximum(torch.arange(LONG, device=index.device))
        recent_ids = LONG + index[..., None] + torch.arange(RECENT, device=index.device)
        slots = torch.cat((long_ids, recent_ids), -1)
        mask = ok[lane, slots] & (ep[lane, slots] == episode[..., None])
        pose = relative_pose(poses[lane, slots], motion)
        # A common offset in frame numbering cancels across each reset.
        added = torch.arange(1, new_tokens.shape[1] + 1, device=index.device)
        stamp = torch.cat((written - number[:, None], added.expand(len(keys), -1)), 1)
        lag = (index[..., None] - stamp[lane, slots]).clamp_min(0.)
        return self(held, sensors, age_s, keys[lane, slots], pose, mask, lag)
