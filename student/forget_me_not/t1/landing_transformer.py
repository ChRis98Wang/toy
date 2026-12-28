"""One causal Transformer decoder block over the eight latest safety maps.

Slots are immutable measurements to the controller. Learn the read, query,
output projection and FFN with the motor loss. Do not optimize the probability
head, the selection of raster cells or the odometer via that loss.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .sync_read import RECENT
from .foot_memory import TTL

DIM = 32
HEADS = 4
OUTPUT = 16


class LandingTransformer(nn.Module):
    """Four leg queries attend independently to their own 8 aligned 3x3 patches."""
    def __init__(self, shared):
        super().__init__()
        self.query = nn.Linear(shared + 49, 4 * DIM)
        # Nine probabilities, nine validity bits, subcell XY and map age.
        self.embed = nn.Sequential(nn.Linear(21, DIM), nn.LayerNorm(DIM), nn.ELU())
        self.kv = nn.Linear(DIM, 2 * DIM, bias=False)
        self.mix = nn.Linear(DIM, DIM, bias=False)
        self.norm = nn.LayerNorm(DIM)
        self.ff = nn.Sequential(nn.Linear(DIM, 64), nn.ELU(), nn.Linear(64, DIM))
        self.output = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, OUTPUT))

    def forward(self, head, sensors, read):
        shape = head.shape[:-1]
        if read is None or read.shape != (*shape, 4 * RECENT * 12):
            raise ValueError("Missing or malformed causal landing bank read")
        # Always train from exactly the issued, quantized input. The FMN
        # query remains live, but there is no raw map path to the actor.
        tokens = read.detach().float().reshape(-1, RECENT, 12)
        safety = tokens[..., :9]
        known = (safety >= 0.) & (safety <= 1.)
        valid = known.any(-1, keepdim=True)
        meta = torch.cat((tokens[..., 9:11], tokens[..., 11:] / TTL), -1)
        features = torch.cat((safety.masked_fill(~known, 0.), known.float(),
                              meta.masked_fill(~valid, 0.)), -1)
        keys, values = self.kv(self.embed(features)).chunk(2, dim=-1)
        query = self.query(torch.cat((head, sensors), -1)).reshape(-1, DIM)
        d = DIM // HEADS
        q = query.reshape(-1, HEADS, d)
        keys = keys.reshape(-1, RECENT, HEADS, d)
        values = values.reshape(-1, RECENT, HEADS, d)
        logits = (keys * q[:, None]).sum(-1) * (d ** -.5)
        # Empty history yields an exact zero, including biases and gradients.
        w = F.softmax(logits.float().masked_fill(~valid, -1.e9), dim=1).masked_fill(~valid, 0.)
        ctx = (w.to(values)[:, :, :, None] * values).sum(1).flatten(1)
        x = self.norm(query + self.mix(ctx))
        result = self.output(x + self.ff(x)).masked_fill(~valid.any(1), 0.)
        return result.reshape(*shape, 4, OUTPUT)
