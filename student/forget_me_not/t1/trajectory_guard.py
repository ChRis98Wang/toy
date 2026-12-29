"""V4 experimental attention schedule. No outcome from a rollout can change its policy.

Use predictions captured before the ten physical trials. This is an online
readiness check on training layouts, not the independent trajectory holdout.
"""
import torch

from .trajectory_bias import BETA_MAX
from .trajectory_guide import _visible, _score

WINDOW = 12
MIN_GROUPS = 64


@torch.no_grad()
def scores(batch):
    """One vote per source state, irrespective of the number of discordant pairs."""
    p, ok = _visible(batch)
    cost = _score(p)
    target = _score(batch["traj_target"].float())
    # Restrict to complete outcomes, active queries and useful predicted contrasts.
    pairs = ok[:, None] & ok[None, :] & (target[:, None] > target[None, :])
    if "v5_allowed" in batch:
        pairs &= batch["v5_allowed"].transpose(1, 2)
    diff = cost[:, None] - cost[None, :]
    pairs &= diff.abs() > .02
    counts = pairs.sum((0, 1))
    wins = ((diff > 0) & pairs).sum((0, 1)) / counts.clamp_min(1)
    aggregate = torch.stack(((counts > 0).sum(), wins.sum())).double()
    if "v5_allowed" not in batch:
        return aggregate
    # Require evidence on the FOOT event for each leg in addition to the
    # V4 aggregate. Count once per state, not once per arm in its fanout.
    from .foot_rank import leg_ids, pair_mask
    foot = pair_mask(batch)[..., 0] & ok[:, None] & ok[None, :]
    delta = p[:, None, :, 0] - p[None, :, :, 0]
    n = foot.sum((0, 1))
    correct = ((delta.sign() + 1.) * .5 * foot).sum((0, 1)) / n.clamp_min(1)
    active = (leg_ids(batch)[:, None] == torch.arange(4, device=n.device)) & (n > 0)[:, None]
    return torch.cat((aggregate, active.sum(0), (active * correct[:, None]).sum(0)))


class Guard:
    """Update strength only at layout boundaries, never inside a PPO update."""
    def __init__(self, mode):
        self.mode = mode
        self.rows = []
        self.pending = None
        self.beta = 0.
        self.stats = {}

    def observe(self, batch, end, team=None):
        v = scores(batch)
        self.pending = v if self.pending is None else self.pending + v
        if end:
            total = team.summed(self.pending) if team else self.pending
            self.rows = (self.rows + [total.tolist()])[-WINDOW:]
            self.pending = None

    def activate(self, reader, warmup):
        # One row per completed layout (team-wide when using synchronized training).
        rates = [wins/n for n, wins, *_ in self.rows if n]
        n = int(sum(x[0] for x in self.rows))
        mean = sum(rates)/max(1, len(rates))
        ready = (not warmup and len(self.rows) == WINDOW and len(rates) >= 8
                 and n >= MIN_GROUPS and mean >= .55 and sum(r > .5 for r in rates) >= .75*len(rates))
        per_foot = {}
        if self.rows and len(self.rows[-1]) > 2:
            from .foot_rank import FEET
            for i, foot in enumerate(FEET):
                groups = int(sum(row[2+i] for row in self.rows))
                order = sum(row[6+i] for row in self.rows) / max(groups, 1)
                per_foot[f"v5_{foot}_prior_groups"] = groups
                per_foot[f"v5_{foot}_prior_order"] = order if groups else None
                ready = ready and groups >= 8 and order > .5
        self.beta = min(BETA_MAX, self.beta + BETA_MAX/WINDOW) if ready and self.mode == "normal" else 0.
        reader.v4_beta.fill_(self.beta)
        self.stats = dict(v4_bias=self.mode, v4_beta=self.beta, v4_ready=ready,
                          v4_prior_layouts=len(rates), v4_prior_groups=n,
                          v4_prior_order=mean if rates else None, **per_foot)
