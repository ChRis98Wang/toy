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
    """One query per leg over aligned candidates (V2) or historical patches (V1)."""
    def __init__(self, shared, *, parallel_footholds=False, path=False, trajectory=False):
        super().__init__()
        self.path = path
        if trajectory and not path:
            raise ValueError("Trajectory attention requires the aligned path reader")
        self.points = (10 if trajectory else 5) if path else (18 if parallel_footholds else 9)
        self.token_width = (16 if trajectory else 13) if path else self.points + 3
        from .landing_bank import PATH_READ_WIDTH
        self.read_width = PATH_READ_WIDTH if path else 4 * RECENT * self.token_width
        self.query = nn.Linear(shared + 49, 4 * DIM)
        # Per-plane probabilities and validity bits, shared subcell XY and age.
        embed = nn.Linear(self.token_width if path else 21, DIM)
        if parallel_footholds and not path:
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

    def enable_bias(self, mode, frequency):
        """V4 changes two read heads only. Keep the issued strength in the checkpoint."""
        from .rl_clock import HZ
        if (mode not in ("normal", "off") or not self.path or self.points != 10
                or self.token_width != 16 or frequency not in (HZ, 3.2)):
            raise ValueError("V4 requires the ten-query Trot Precision reader")
        self.frequency = frequency
        self.bias_mode = mode
        self.register_buffer("v4_beta", self.query.weight.new_zeros(()))

    def forward(self, head, sensors, read, *, cache=None, done=None, bias_mode=None):
        shape = head.shape[:-1]
        if self.path:
            # Compare actual alternatives along the attention axis. The first
            # value is safety, with -1 reserved for missing evidence.
            if read.shape != (*shape, 4, self.points, self.token_width):
                raise ValueError(f"Expected {self.points} aligned candidate tokens per leg")
            tokens = read.detach().reshape(-1, self.points, self.token_width)
            valid = (tokens[..., :1] >= 0.) & (tokens[..., :1] <= 1.)
            return self.attend(head, sensors, tokens.masked_fill(~valid, 0.), valid, cache, done, bias_mode)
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
        return self.attend(head, sensors, features, valid)

    def attend(self, head, sensors, features, valid, cache=None, done=None, bias_mode=None):
        shape, count = head.shape[:-1], features.shape[1]
        keys, values = self.kv(self.embed(features)).chunk(2, dim=-1)
        query = self.query(torch.cat((head, sensors), -1)).reshape(-1, DIM)
        d = DIM // HEADS
        q = query.reshape(-1, HEADS, d)
        keys = keys.reshape(-1, count, HEADS, d)
        values = values.reshape(-1, count, HEADS, d)
        logits = (keys * q[:, None]).sum(-1) * (d ** -.5)
        # Empty history yields an exact zero, including biases and gradients.
        w = F.softmax(logits.float().masked_fill(~valid, -1.e9), dim=1).masked_fill(~valid, 0.)
        ctx = (w.to(values)[:, :, :, None] * values).sum(1).flatten(1)
        if hasattr(self, "bias_mode"):
            from .trajectory_bias import biased_read
            extra, updated = biased_read(logits, values, features, valid, w, sensors, cache, done,
                                         self.v4_beta, mode=bias_mode or self.bias_mode,
                                         frequency=self.frequency)
            ctx = ctx + extra.to(ctx)
        x = self.norm(query + self.mix(ctx))
        result = self.output(x + self.ff(x))
        if hasattr(self, "bias_mode"):
            # No current key during an occlusion: project only the remaining
            # advice. Do not turn on a query-only baseline or add a motor bias.
            residual = F.linear(self.mix(extra.to(ctx)), self.output[-1].weight)
            result = torch.where(valid.any(1), result, residual)
        else:
            result = result.masked_fill(~valid.any(1), 0.)
        result = result.reshape(*shape, 4, OUTPUT)
        return (result, updated) if hasattr(self, "bias_mode") else result
