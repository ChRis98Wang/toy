"""Small CPU positive and null controls. No simulation or deployment claim.

The observation is constant. Every target can only be explained by one
earlier, randomly drawn perturbation, or by chance in the shuffled case.
"""
import json
from pathlib import Path
import sys

import torch

if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "student")]
from forget_me_not.t1 import multi_action as ma, action_risk as ar
from forget_me_not.t1.distill_policy import JointStudent


def run(shuffle, *, seed=31517, iterations=400):
    torch.manual_seed(seed)
    student = JointStudent().requires_grad_(False)
    head = ma.SequenceRisk(64)
    opt = torch.optim.Adam(head.parameters(), lr=ar.LR)
    std = .03

    def samples(n):
        context = (student, torch.zeros(n, 64), torch.zeros(n, 44), torch.zeros(n, 5), torch.zeros(n, 12))
        noise = torch.randn(n, 10, 12)
        # One toy impact on the rear left at t+5, controlled by t+2.
        impact = noise[:, 2, 8] > .9
        if shuffle:
            impact = impact.roll(1)
        legs = torch.zeros(n, 4, 4, dtype=torch.bool)
        legs[:, 2:, 2] = impact[:, None]
        return context, noise, legs

    for _ in range(iterations):
        ctx, eps, y = samples(192)
        pred = head(*ctx, eps, std)
        # Isolate the same probability objective. No motor labels or guide.
        loss = .5 * (ma._bce(pred["legs"], y).mean() + ma._bce(pred["any"], y.any(-1)).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        ctx, eps, y = samples(4096)
        actual = y[:, 2, 2].float()
        score = head(*ctx, eps, std)["legs"]
        r = score[:, 2, 2]
        mirror = head(*ctx, -eps, std)["legs"][:, 2, 2]
        mse = (r - actual).square().mean()
        return dict(shuffled=shuffle, iterations=iterations, seed=seed, n=len(r),
                    prevalence=actual.mean().item(), brier=mse.item(),
                    bss=(1. - mse / actual.var(unbiased=False)).item(),
                    mirror_gain=((mirror-actual).square().mean()-mse).item(),
                    response=(r-mirror).abs().mean().item(),
                    early_mean=score[:, 1, 2].mean().item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([run(False), run(True)], indent=2))
