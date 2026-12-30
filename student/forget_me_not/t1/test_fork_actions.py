"""CPU tests of fork timing, command transport and exact T1 sole geometry."""

from types import SimpleNamespace

import torch

from t1 import leg_ik, robot
from t1.gait import PrecisionTrot
from t1.task import Task
from . import fork_actions


def _clock(phases):
    task = object.__new__(Task)
    task.gait = PrecisionTrot("cpu")
    return SimpleNamespace(task=task, phase=torch.tensor(phases))


def _tape():
    # Include an ascending leg of each type at staggered swing fractions.
    legs = _clock([.035, .599, .666, .173])
    phase = legs.phase
    targets = []
    for _ in range(10):
        phase = legs.task.advance(phase)
        targets.append(legs.task.gait.reference(phase))
    targets = torch.stack(targets)
    base = torch.zeros(10, 4, 3)
    base[..., 2] = .4
    base[..., 0] = torch.arange(10)[:, None] * .01
    R = torch.eye(3).repeat(10, 4, 1, 1)
    # Rotate two groups by +90 degrees and yaw back a bit over the tape.
    yaw = torch.tensor([0., 1.5707963, 0., 1.5707963]) - .015 * torch.arange(10)[:, None]
    R[..., 0, 0], R[..., 0, 1] = yaw.cos(), -yaw.sin()
    R[..., 1, 0], R[..., 1, 1] = yaw.sin(), yaw.cos()
    lo, hi = leg_ik.limits(targets)
    return dict(targets=targets, base=base, rotation=R, leg=torch.arange(4), lo=lo.reshape(1, 12),
                hi=hi.flatten().clone(), previous=legs.task.gait.reference(legs.phase),
                cmd_ticks=torch.zeros(4, dtype=torch.long), touchdown=fork_actions.touchdown_tick(legs).diag())


def test_clock_needs_rising_swing_and_unloaded_sole():
    legs = _clock([.035, .599, .666, .173, .25, .999])
    prior = torch.zeros(6, 4)
    prior[0, 0], prior[0, 3] = .501, .5
    prior[1, 2], prior[2, 1] = -1., torch.nan
    chosen = fork_actions.early_swing(legs, prior)
    assert chosen.nonzero().tolist() == [[0, 3], [1, 1], [2, 2], [3, 0], [3, 3], [5, 0], [5, 3]]
    tick = fork_actions.touchdown_tick(legs)
    assert tick[:4].diag().tolist() == [6, 5, 4, 4]
    assert tick[0, 1] == 0  # Already in support.
    assert fork_actions.touchdown_tick(legs, steps=3)[0, 0] == 3


def test_selected_leg_moves_to_five_targets_with_no_training_gradient():
    inp = _tape()
    for key in ("targets", "base", "rotation", "previous"):
        inp[key].requires_grad_()
    ctrl, keep, xy = fork_actions.create(**inp)
    assert ctrl.shape == (10, 5, 4, 6, 12)
    assert keep.shape == (4, 6) and keep.all()
    assert not any(x.requires_grad for x in (ctrl, keep, xy))
    assert torch.equal(ctrl[:, :, :, 0], inp["targets"][:, None].expand(-1, 5, -1, -1))
    assert torch.equal(ctrl[:, :, :, 0], ctrl[:, :, :, 1])
    assert ((ctrl >= inp["lo"]) & (ctrl <= inp["hi"])).all()
    for g in range(4):
        other = torch.arange(12) // 3 != g
        assert torch.equal(ctrl[:, :, g, :, other], ctrl[:, :, g, :1, other].expand(-1, -1, 6, -1))
        td = int(inp["touchdown"][g])
        q = torch.zeros(td + 1, 6, 14)
        q[..., robot.ACTUATED_INDICES] = ctrl[:td+1, -1, g]
        soles = robot.feet(inp["base"][:td+1, g, None], inp["rotation"][:td+1, g, None], q)[..., g, :]
        torch.testing.assert_close(soles[-1, :, :2], xy[g], atol=1e-5, rtol=0)
        directions = torch.tensor([[0., 0.], [0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        delta = .045 * directions @ inp["rotation"][0, g, :2, :2].T
        f = torch.arange(1, td + 2).div(td).clamp_max(1.)
        expected = (f.square() * (3. - 2.*f))[:, None, None] * delta
        torch.testing.assert_close(soles[..., :2] - soles[:, :1, :2], expected, atol=1e-5, rtol=0)
        torch.testing.assert_close(soles[..., 2], soles[:, :1, 2].expand(-1, 6), atol=1e-5, rtol=0)


def test_all_delays_share_initial_history_then_follow_each_arm():
    inp = _tape()
    sequence = fork_actions.create(**inp)[0][:, 0]
    inp["cmd_ticks"] = torch.tensor([2, 3, 4, 5])
    ctrl, keep, _ = fork_actions.create(**inp)
    assert keep.all()
    for g, count in enumerate(inp["cmd_ticks"]):
        old = torch.cat((inp["previous"][g].expand(1, 6, 12), sequence[:-1, g]))
        for substep in range(5):
            assert torch.equal(ctrl[:, substep, g], old if substep < count else sequence[:, g])


def test_invalid_arm_falls_back_to_nominal_without_cross_group_contamination():
    inp = _tape()
    # A tight front roll bound rejects only the +left trial of the first leg.
    inp["hi"][0] = .06
    inp["targets"][1, 1, 0] = torch.nan
    inp["touchdown"][2] = 10
    ctrl, keep, xy = fork_actions.create(**inp)
    assert keep[0].tolist() == [True, True, True, True, False, True]
    assert not keep[1:3].any() and keep[3].all()
    assert torch.isfinite(ctrl).all() and torch.isfinite(xy).all()
    assert torch.equal(ctrl[:, :, 0, 4], ctrl[:, :, 0, 0])
    assert torch.equal(ctrl[:, :, 1:3], ctrl[:, :, 1:3, :1].expand(-1, -1, -1, 6, -1))


def test_support_pose_does_not_gate_a_feasible_swing():
    inp = _tape()
    expected = fork_actions.create(**inp)
    # Only the recorded swing and first stance pose enter the intervention.
    # A later missing pose must not invalidate prior achievable commands.
    inp["base"][-1] = torch.nan
    observed = fork_actions.create(**inp)
    for result, reference in zip(observed, expected):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


def test_live_references_certify_both_applied_tapes_and_exclude_reset_tail():
    inp = _tape()
    inp["cmd_ticks"] = torch.tensor([0, 2, 4, 5])
    ctrl, _, _ = fork_actions.create(**inp)
    applied = ctrl[:, :, :, 0].clone()
    keep = torch.ones(10, 4, dtype=torch.bool)
    keep[7:, 3] = False
    applied[7:, :, 3] = torch.nan
    unchanged = ctrl.clone()
    ok, error = fork_actions.live_controls(ctrl, applied, keep)
    assert ok.all() and not error.any()
    assert torch.equal(ctrl, unchanged)
    ctrl[2, 1, 2, 1, 3] += .1
    ok, error = fork_actions.live_controls(ctrl, applied, keep)
    assert ok.tolist() == [True, True, False, True]
    assert not error[:, 0].any() and error[2, 1] > .09
    assert torch.equal(ctrl[:, :, :, 2:], unchanged[:, :, :, 2:])


def test_slow_trot_source_has_touchdown_in_the_live_control_window():
    from t1.gait import Trot
    from .rl_clock import FORK_TICKS, SLOW

    task = object.__new__(Task)
    task.gait = Trot("cpu", **{key: val for key, val in SLOW.items() if key != "gait"})
    legs = SimpleNamespace(task=task, phase=torch.arange(50) / 50)
    eligible = fork_actions.early_swing(legs, torch.zeros(50, 4))
    touchdown = fork_actions.touchdown_tick(legs, FORK_TICKS)
    assert eligible.any(0).all()
    assert (touchdown[eligible] < FORK_TICKS).all()
    assert (touchdown[eligible] >= 2).all()
    assert not (eligible & task.gait.clock(task.advance(legs.phase))[0]).any()
