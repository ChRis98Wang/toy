"""Controlled T1 toy-contact probe. No policy training, teacher or deployment.

At the repository root with private T1 MJCF, PyTorch, pytest and MJWarp, run
PYTHONPATH=$PWD/student:$PWD python tools/probe_foothold_paths.py

One box, synthetic perfect visibility, two fixed poses and a smoothed box occupancy
map. Contact targets come only from the physics trials. All ten trials of a source
state stay together. This diagnoses the head and cannot establish closed-loop gains.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from t1 import leg_ik, robot
from forget_me_not.t1.test_fork_physics import _scene, wp, ParallelPhysics
from forget_me_not.t1 import fork_actions, landing_bank as b
from forget_me_not.t1.landing_geometry import PATH_ARMS
from forget_me_not.t1.foot_memory import touchdown_centres
from forget_me_not.t1.risk_field import X_MIN, Y_MIN, RES
from forget_me_not.t1.path_risk import PathRisk

HOME = torch.tensor(robot.HOME)
SEEDS = (0, 1, 2)
EPOCHS = 300


class TwoArcProbe(PathRisk):
    """Diagnostic replica of the two-output prototype. No change to production code."""

    def __init__(self):
        # Keep the original initialization by replaying the identical module order
        # from before the scalar layer was introduced.
        rng = torch.get_rng_state()
        super().__init__()
        self.decode[-1] = nn.Linear(16, 2)
        torch.set_rng_state(rng)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()

    def forward(self, sensors, step, relief, read, home, frequency):
        context, point, early = self.features(sensors, step, relief, read, home, frequency)
        logits = self.decode(self.state(context).unsqueeze(-2) + self.point(point))
        probability = logits.detach().float().sigmoid()
        active = early[..., None, None].expand_as(probability[..., :1])
        tokens = torch.cat((point, probability.masked_fill(~active, 0.0), active.float()), -1)
        return logits, tokens


@torch.no_grad()
def cases(leg):
    env = _scene()
    ss = wp.to_torch(env.sim.wp_data.qpos)[0]
    axis = torch.arange(-48, 49, 12) / 1000.0
    shifts = torch.cartesian_prod(axis, axis)
    n = len(shifts)
    sensors = torch.zeros(n, 49)
    sensors[:, 5] = -1.0
    phase = 0.035 if leg == 0 else 0.535
    sensors[:, 42:44] = torch.tensor([math.sin(phase * math.tau), math.cos(phase * math.tau)])
    step = torch.zeros(n, 3)
    centres = touchdown_centres(sensors[:, :44], step, 3.2)
    box = torch.tensor([-0.18, 0.07565])
    ss[:2] = box - centres[0, leg]
    base = ss[:3].clone().expand(10, 1, 3)
    R = torch.eye(3).expand(10, 1, 3, 3)
    xyz = robot.feet(base, R, ss[7:])
    xyz[:, 0, leg, 2] += torch.tensor([80, 80, 70, 55, 35, 15, 0, 0, 0, 0]) / 1000.0
    q, valid, _ = leg_ik.solve(base, R, xyz)
    assert valid.all()
    tape = q.flatten(-2)
    ss[7:][list(robot.ACTUATED_INDICES)] = tape[0, 0]
    sensors[:, 6:18] = tape[0, 0] - HOME
    sensors[:, 30:42] = tape[0, 0] - HOME
    # Deliberately idealized synthetic map. Smooth box XY occupancy on 20 mm grid,
    # no measured contact, support, FK outcomes, leg or path labels.
    ref = box - base[0, :, :2] - shifts
    xs = X_MIN + (torch.arange(b.FINE_H) + 0.5) * RES / 2
    ys = Y_MIN + (torch.arange(b.FINE_W) + 0.5) * RES / 2
    dx = (xs[None, :, None] - ref[:, 0, None, None]).abs() - 0.015
    dy = (ys[None, None, :] - ref[:, 1, None, None]).abs() - 0.015
    occupancy = torch.sigmoid(-torch.maximum(dx, dy) / 0.012)
    seen = torch.ones(n, b.H, b.W)
    memory = b.update(torch.zeros(n, b.RECENT, b.PATH_SLOT), step, occupancy, seen, torch.arange(n))
    read = b.read_candidates(memory, centres, seen)[0]
    ctrl, feasible, goal = fork_actions.create(
        tape,
        base,
        R,
        torch.tensor([leg]),
        *leg_ik.limits(base),
        torch.tensor([1]),
        tape[0],
        touchdown=torch.tensor([6]),
        centres=centres[:1, leg],
    )
    assert torch.equal(goal[:, 2::2], goal[:, 3::2])
    solver = ParallelPhysics(env, n, len(PATH_ARMS))
    solver.snapshot(torch.zeros(n, dtype=torch.long))
    solver._qpos[:, :, :2].add_(shifts[:, None])
    out = solver.run(
        ctrl.expand(-1, -1, n, -1, -1).contiguous(), torch.zeros(10, 5, n, env.sim.mj_model.nbody, 6)
    )
    assert (
        not out["fault"].any() and (out["upright"] >= 0.62).all() and (out["base"][..., 2] >= 0.205).all()
    )
    for x in out.values():
        torch.testing.assert_close(x[:, :, 0], x[:, :, 1])
    hit = (torch.maximum(out["leg_toy_peak_n"], out["sole_toy_peak_n"])[:, :, 2:, leg] > 0.5).any(0)
    landed = (out["sole_surface_peak_n"][:, :, 2:, leg] > 0.5).any(0)
    valid = (feasible[:, 2:] & (hit | landed)).view(n, 5, 2).all(-1)
    target = hit.view(n, 5, 2).float()
    different = (target[..., 0] != target[..., 1]) & valid
    print(f"leg={leg} eligible_pairs={int(valid.sum())} discordant={int(different.sum())}", flush=True)
    checkerboard = torch.arange(n) % 2 == 0
    return sensors, step, read, torch.full((n,), leg), target, valid, checkerboard, shifts[:, 0] < 0


def fit(name, seed, inputs, legs, train, y):
    """Every valid pair contributes both real labels to the same unweighted BCE."""
    torch.manual_seed(seed)
    module = PathRisk() if name == "scalar" else TwoArcProbe()
    optimizer = torch.optim.Adam(module.parameters(), lr=0.004)
    row = torch.arange(len(legs))
    # Cache only the fixed, detached geometry for this full-batch diagnostic.
    with torch.no_grad():
        context, point, early = module.features(*inputs)
        assert early[row, legs].all()

    def predict():
        return module.decode(module.state(context).unsqueeze(-2) + module.point(point))[row, legs]

    def project(z):
        if name == "scalar":
            assert z.shape == (*y.shape[:-1], 1)
            return z.expand_as(y)
        if name == "tied":
            return z.mean(-1, keepdim=True).expand_as(y)
        return z

    for _ in range(EPOCHS):
        optimizer.zero_grad()
        F.binary_cross_entropy_with_logits(project(predict())[train], y[train]).backward()
        optimizer.step()
    with torch.no_grad():
        # Always score the actual forward path and verify cache parity.
        raw, _ = module(*inputs)
        z = raw[row, legs]
        if name == "scalar":
            assert z.shape == y.shape[:-1]
            z = z.unsqueeze(-1)
        torch.testing.assert_close(z, predict())
        return project(z).sigmoid()


def score_models(data):
    sensors, step, read, legs, y, known, checkerboard, strip = [
        torch.cat(a, 0) for a in zip(*data, strict=True)
    ]
    inputs = sensors, step, torch.zeros(len(legs), 12), read, HOME, 3.2
    for protocol, partition in (("checkerboard", checkerboard), ("dx < 0 vs dx >= 0", strip)):
        print(protocol, flush=True)
        for name in ("constant", "by_leg", "tied", "arc", "scalar"):
            briers = []
            wins = []
            ties = []
            for seed in SEEDS:
                predicted = torch.empty_like(y)
                for held in (partition, ~partition):
                    train = (~held)[:, None] & known
                    if name == "constant":
                        predicted[held] = y[train].mean()
                    elif name == "by_leg":
                        for leg in (0, 2):
                            k = legs == leg
                            predicted[held & k] = y[train & k[:, None]].mean()
                    else:
                        predicted[held] = fit(name, seed, inputs, legs, train, y)[held]
                briers.append(float((predicted[known] - y[known]).square().mean()))
                sign = y[..., 1] - y[..., 0]
                delta = (predicted[..., 1] - predicted[..., 0]) * sign
                diff = delta[known & (sign != 0)]
                wins.append(int((diff > 0).sum()))
                ties.append(int((diff == 0).sum()))
            print(
                f"{name:10} Brier {sum(briers)/len(briers):.6f}  "
                f"per seed {[round(v, 6) for v in briers]}  "
                f"wins {wins} ties {ties} / {len(diff)}",
                flush=True,
            )


if __name__ == "__main__":
    wp.config.quiet = True
    torch.set_num_threads(1)
    with wp.ScopedDevice("cpu"):
        data = [cases(leg) for leg in (0, 2)]
    score_models(data)
