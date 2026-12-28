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
    def __init__(self, shared, *, parallel_footholds=False):
        super().__init__()
        self.points = 18 if parallel_footholds else 9
        self.token_width = self.points + 3
        self.read_width = 4 * RECENT * self.token_width
        self.query = nn.Linear(shared + 49, 4 * DIM)
        # Per-plane probabilities and validity bits, shared subcell XY and age.
        embed = nn.Linear(21, DIM)
        if parallel_footholds:
            # Keep every shared column and downstream initialization identical
            # to the single-plane control for a fixed seed.
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                paired = nn.Linear(39, DIM)
                paired.weight[:, :9].copy_(embed.weight[:, :9])
                paired.weight[:, 18:27].copy_(embed.weight[:, 9:18])
                paired.weight[:, -3:].copy_(embed.weight[:, -3:])
                paired.bias.copy_(embed.bias)
                embed = paired
        self.embed = nn.Sequential(embed, nn.LayerNorm(DIM), nn.ELU())
        self.kv = nn.Linear(DIM, 2 * DIM, bias=False)
        self.mix = nn.Linear(DIM, DIM, bias=False)
        self.norm = nn.LayerNorm(DIM)
        self.ff = nn.Sequential(nn.Linear(DIM, 64), nn.ELU(), nn.Linear(64, DIM))
        self.output = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, OUTPUT))

    def forward(self, head, sensors, read):
        shape = head.shape[:-1]
        if read is None or read.shape != (*shape, self.read_width):
            raise ValueError("Missing or malformed causal landing bank read")
        # Always train from exactly the issued, quantized input. The FMN
        # query remains live, but there is no raw map path to the actor.
        tokens = read.detach().float().reshape(-1, RECENT, self.token_width)
        safety = tokens[..., :self.points]
        known = (safety >= 0.) & (safety <= 1.)
        valid = known.any(-1, keepdim=True)
        meta = torch.cat((tokens[..., -3:-1], tokens[..., -1:] / TTL), -1)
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
