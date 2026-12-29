"""Path interventions share the student's pre-action queries and a physics start."""
import pytest
import torch

from t1 import leg_ik, robot
from . import fork_actions
from .landing_geometry import EXTRA_LIFT_M, PATH_ARMS, candidate_xy
from .test_fork_actions import _tape


def _queries(inp):
    # A small offset from the nominal endpoint ensures we detect an accidental
    # fallback to V1 centres, even under a rotating body and nonzero translation.
    q = torch.zeros(10, 4, 14)
    q[..., robot.ACTUATED_INDICES] = inp["targets"]
    feet = robot.feet(inp["base"], inp["rotation"], q)
    goal = feet[inp["touchdown"], torch.arange(4), inp["leg"], :2]
    delta = goal - inp["base"][0, :, :2]
    return (delta[:, None] @ inp["rotation"][0, :, :2, :2]).squeeze(1) + .008


def test_query_pairs_change_only_the_swing_height():
    inp = _tape()
    centres = _queries(inp).requires_grad_()
    ctrl, valid, goal = fork_actions.create(**inp, centres=centres)
    assert not any(v.requires_grad for v in (ctrl, valid, goal))
    assert len(PATH_ARMS) == 12 and ctrl.shape == (10, 5, 4, 12, 12)
    assert valid.all()
    assert torch.equal(ctrl[:, :, :, 0], ctrl[:, :, :, 1])
    assert torch.equal(ctrl[:, 0, :, 0], inp["targets"])
    assert torch.equal(goal[:, 2::2], goal[:, 3::2])
    for g, touchdown in enumerate(inp["touchdown"]):
        td = int(touchdown)
        other = torch.arange(12) // 3 != g
        assert torch.equal(ctrl[:, 0, g, :, other], ctrl[:, 0, g, :1, other].expand(-1, 12, -1))
        assert torch.equal(ctrl[td-1:, :, g, 2::2], ctrl[td-1:, :, g, 3::2])
        q = torch.zeros(td + 1, 10, 14)
        q[..., robot.ACTUATED_INDICES] = ctrl[:td+1, 0, g, 2:]
        xyz = robot.feet(inp["base"][:td+1, g, None], inp["rotation"][:td+1, g, None], q)[..., g, :]
        heading_xy = (xyz[-1, ::2, :2] - inp["base"][0, g, :2]) @ inp["rotation"][0, g, :2, :2]
        torch.testing.assert_close(heading_xy, candidate_xy(centres[g]), atol=1e-5, rtol=0.)
        torch.testing.assert_close(xyz[-1, :, :2], goal[g, 2:], atol=1e-5, rtol=0.)
        torch.testing.assert_close(xyz[:, ::2, :2], xyz[:, 1::2, :2], atol=1e-5, rtol=0.)
        u = (torch.arange(1, td+2) / td).clamp_max(1.)
        delta = EXTRA_LIFT_M * (4 * u * (1-u)).square()
        torch.testing.assert_close(xyz[:, 1::2, 2] - xyz[:, ::2, 2], delta[:, None].expand(-1, 5),
                                   atol=1e-5, rtol=0.)


def test_invalid_centres_and_delay_are_isolated():
    inp = _tape()
    centres = _queries(inp)
    with pytest.raises(ValueError, match="centres"):
        fork_actions.create(**inp, centres=centres[0])
    centres[0] = torch.nan
    centres[1] = 3.
    expected = fork_actions.create(**inp, centres=centres)[0][:, 0]
    inp["cmd_ticks"] = torch.tensor([0, 5, 2, 4])
    ctrl, valid, goal = fork_actions.create(**inp, centres=centres)
    assert not valid[:2, 2:].any() and valid[2:].all()
    assert torch.isfinite(ctrl).all() and torch.isfinite(goal).all()
    assert torch.equal(ctrl[:, :, :2], ctrl[:, :, :2, :1].expand(-1, -1, -1, 12, -1))
    for g, count in enumerate(inp["cmd_ticks"]):
        delayed = torch.cat((inp["previous"][g].expand(1, 12, 12), expected[:-1, g]))
        for j in range(5):
            assert torch.equal(ctrl[:, j, g], delayed if j < count else expected[:, g])


@pytest.mark.parametrize("leg,xy", [(0, (-.36, -.1355)), (1, (-.36, .2868)), (2, (0., -.030)), (3, (0., .1813))])
def test_paired_t1_physics_cpu(leg, xy):
    """A controlled positive/negative test of the path hypothesis, not a policy score."""
    from .test_fork_physics import _scene, wp, ParallelPhysics

    with wp.ScopedDevice("cpu"):
        env = _scene()
        ss = wp.to_torch(env.sim.wp_data.qpos)[0]
        ss[:2] = torch.tensor(xy)
        base = ss[:3].clone().expand(10, 1, 3)
        R = torch.eye(3).expand(10, 1, 3, 3)
        xyz = robot.feet(base, R, ss[7:])
        xyz[:, 0, leg, 2] += torch.tensor([80, 80, 70, 55, 35, 15, 0, 0, 0, 0]) / 1000.
        q, valid, _ = leg_ik.solve(base, R, xyz)
        assert valid.all()
        tape = q.flatten(-2)
        ss[7:][list(robot.ACTUATED_INDICES)] = tape[0, 0]
        centres = xyz[6, :, leg, :2] - base[0, :, :2]
        ctrl, feasible, goal, first = fork_actions.create(
            tape, base, R, torch.tensor([leg]), *leg_ik.limits(base), torch.tensor([1]),
            tape[0], touchdown=torch.tensor([6]), centres=centres, return_first=True)
        assert feasible.all() and torch.equal(goal[:, 2::2], goal[:, 3::2])
        axis = torch.arange(-32, 33, 8) / 1000.
        shifts = torch.cartesian_prod(axis, axis)
        n = len(shifts)
        solver = ParallelPhysics(env, n, len(PATH_ARMS))
        solver.snapshot(torch.zeros(n, dtype=torch.long))
        solver._qpos[:, :, :2].add_(shifts[:, None])
        out = solver.run(ctrl.expand(-1, -1, n, -1, -1).contiguous(),
                         torch.zeros(10, 5, n, env.sim.mj_model.nbody, 6))

    assert not out["fault"].any() and (out["upright"] >= .62).all() and (out["base"][..., 2] >= .205).all()
    for x in out.values():
        torch.testing.assert_close(x[:, :, 0], x[:, :, 1])
    # Compare through 200 ms, even if a different height changes actual landing time.
    limb = out["leg_toy_peak_n"][:, :, 2:, leg]
    sole = out["sole_toy_peak_n"][:, :, 2:, leg]
    hit = torch.maximum(limb, sole) > .5
    support = out["sole_surface_peak_n"][:, :, 2:, leg] > .5
    landed = support.any(0)
    paired = landed[:, ::2] & landed[:, 1::2]
    tick = support.int().argmax(0)
    through = torch.arange(10)[:, None, None] <= tick
    early = (hit & through).any(0)
    full = hit.any(0)
    normal, high = full[:, ::2][paired], full[:, 1::2][paired]
    late = ~early & full & landed
    missed = ~landed
    print(dict(leg=leg, states=n, pairs=normal.numel(), changed=int((normal != high).sum()),
               avoided=int((normal & ~high).sum()), added=int((~normal & high).sum()),
               landed=int(landed.sum()), late=int(late.sum()),
               late_hard=int((late & (limb.amax(0) > 60.)).sum()),
               nonsole_only=int((full & ~(sole > .5).any(0)).sum()),
               missed_with_contact=int((missed & full).sum()),
               changed_through_support=int(((early[:, ::2] != early[:, 1::2]) & paired).sum())))
    assert (normal != high).any() and late.any()

    # Feed measured T1 outcomes through the same sparse V3 packer and
    # loss as training. All labels are from physics, never from geometry.
    from .fork_supervision import pack
    from .trajectory_risk import trajectory_sums
    valid = torch.ones(11, n, dtype=torch.bool)
    b = dict(valid=valid, done=~valid, fresh=valid, takeover=~valid, ppo_lane=~valid)
    for key in ("sole_toy_peak_n", "leg_toy_peak_n", "sole_xy", "sole_surface_peak_n"):
        b[key] = torch.cat((out[key][:1, :, 0], out[key][:, :, 0]))
    pose = torch.zeros(11, n, 4)
    pose[..., :2] = base[0, :, :2] + shifts
    pose[..., 2] = 1.
    labels, stats = pack(b, pose, 1, torch.arange(n), torch.full((n,), leg), valid[0],
                         feasible.expand(n, -1), goal + shifts[:, None], out, torch.zeros_like(out["fault"]),
                         forecast=torch.ones(n, 10, 4), first=first.expand(n, -1, -1))
    assert stats["fork_groups"] == n
    assert torch.equal(labels["traj_target"][..., 1].T, full)
    assert torch.equal(labels["traj_target"][..., 2].T, torch.maximum(limb, sole).amax(0) > 60.)
    logits = torch.zeros(11, n, 4, 10, 3, requires_grad=True)
    loss, metrics = trajectory_sums(logits, labels)
    assert metrics["traj_leg_height_pairs"] == (normal != high).sum()
    loss.backward()
    grad = logits.grad[1, :, leg, :, 1]
    discordant = (normal != high)
    assert (grad[:, ::2][paired][discordant] * grad[:, 1::2][paired][discordant] < 0).all()

    # V5 reuses the solver. First-load labels stay fixed, but the dynamic
    # first channel now sees FOOT geometries throughout the physical trial.
    b["foot_toy_peak_n"] = torch.cat((out["foot_toy_peak_n"][:1, :, 0], out["foot_toy_peak_n"][:, :, 0]))
    v5, info = pack(b, pose, 1, torch.arange(n), torch.full((n,), leg), valid[0],
                    feasible.expand(n, -1), goal + shifts[:, None], out, torch.zeros_like(out["fault"]),
                    forecast=torch.ones(n, 10, 4), first=first.expand(n, -1, -1), foot_rank=True)
    assert info["fork_groups"] == n
    toe = (out["foot_toy_peak_n"][:, :, 2:, leg] > .5).any(0)
    assert torch.equal(v5["traj_target"][..., 0].T, toe)
    assert torch.equal(v5["fork_sole_target"], labels["fork_sole_target"])
    cost, report = trajectory_sums(logits, v5)
    v5grad = torch.autograd.grad(cost, logits)[0][1, :, leg, :, 0]
    assert toe.any() and (v5grad[toe] < 0.).all()
    print(dict(v5_leg=leg, foot_hits=int(toe.sum()), filtered=int(report["v5_veto_pairs"]),
               ranked_pairs=int(report["traj_sole_pairs"])))
    # Does the finer output actually separate contradictory first loads?
    # Quantify the trade-off against tracking error with perfect visibility.
    from . import landing_bank as bank
    from .sole_field import _landing_cell
    measured = out["sole_xy"][:, :, 2:, leg].gather(
        0, tick[None, ..., None].expand(1, -1, -1, 2))[0]
    start = base[0, :, :2] + shifts
    source = torch.cat((start, torch.tensor([1., 0.]).expand(n, 2)), -1)
    achieved = measured - start[:, None]
    requested = candidate_xy(centres)
    deviation = (achieved - requested.repeat_interleave(2, 1)).norm(dim=-1)
    print(dict(leg=leg, tracking_mm=1000 * deviation[landed].mean().item()))
    first_hit = sole.gather(0, tick[None])[0] > .5
    for fine in (False, True):
        cells, inside = _landing_cell(measured, source, fine=fine)
        assert inside[landed].all()
        shared = cells[:, :, None] == cells[:, None]
        different = first_hit[:, :, None] != first_hit[:, None]
        conflict = shared & different & landed[:, :, None] & landed[:, None]
        print(dict(leg=leg, fine=fine, conflicts=int(conflict.any((1, 2)).sum())))

    # Same-frame, all-known control. Compare actual addresses exposed by the
    # bank with measured touchdown cells. Distances are in 20 mm grid cells.
    history = torch.zeros(n, bank.RECENT, bank.PATH_SLOT)
    seen = torch.ones(n, bank.H, bank.W)
    prob = torch.zeros(n, bank.FINE_H, bank.FINE_W)
    targets = centres[:, None].expand(n, 4, 2)
    history = bank.update(history, torch.zeros(n, 3), prob, seen, torch.arange(n))
    _, addresses, patches = bank.read_candidates(history, targets, seen)
    assert torch.equal(addresses, patches[..., 12]) and (patches[:, leg] >= 0).all()
    fine_cells, _ = _landing_cell(measured, source, fine=True)
    match = fine_cells[:, :, None, None] == patches[:, None, leg]
    match = match.unflatten(-1, (5, 5))
    counts = []
    for radius in range(3):
        area = slice(2 - radius, 3 + radius)
        covered = match[..., area, area].any((-1, -2, -3))
        counts.append(int((covered & landed).sum()))
    own = patches[:, leg].repeat_interleave(2, 1)
    own_count = ((fine_cells[..., None] == own).any(-1) & landed).sum()
    print(dict(leg=leg, exact=counts[0], patch3=counts[1], patch5=counts[2], own5=int(own_count)))
    assert counts[0] < counts[1] <= counts[2]
