"""Holdout checks and fixed, physical preference gradients for V3."""
from types import SimpleNamespace

import pytest
import torch

from . import fork_actions, fork_supervision as fs, trajectory_guide as guide
from .test_fork_actions import _tape
from .test_path_actions import _queries
from .test_trajectory_risk import _data


def _case():
    d = _data()
    # Two same-XY discordances with opposite outcomes.
    for g, leg in enumerate(d["leg"]):
        d["first"][g, 2:4, leg*3] = torch.tensor([.04, -.04])
    d["forecast"][:, 0, :3] = torch.tensor([.95, .95, .05])
    d["forecast"][:, 3, :3] = torch.tensor([.05, .95, .90])
    labels, _ = fs.pack(**d)
    return dict(d["batch"], **labels)


def test_no_permission_from_priors_inversion_or_sparse_evidence():
    b = _case()
    seeds = list(range(guide.LAYOUTS))
    run = lambda: guide.verify(seeds, None, lambda *args: b)
    assert run()["passed"]
    assert not guide.verify(seeds[:1], None, lambda *args: b)["passed"]
    with pytest.raises(ValueError, match="independent"):
        guide.verify([12]*guide.LAYOUTS, None, lambda *args: b)
    p = b["traj_forecast"][..., :3]
    p[:] = 1. - p
    assert not run()["passed"]
    p[::2] = .9
    p[1::2] = .1
    assert "base_safer" in run()["failed"]
    p.fill_(.1)
    assert "combined" in run()["failed"]
    b["traj_forecast"][..., 3] = 0.
    report = run()
    assert not report["passed"] and report["summary"]["trials"] == 0


def test_audit_seed_blocks_avoid_all_training_workers():
    args = SimpleNamespace(seed=82517, iters=5000)
    cfg = dict(seed=31517, mixed_schedule=dict(end=50000))
    seeds = guide.holdout_seeds(cfg, args, 0, 4)
    assert len(seeds) == 8
    args.seed = seeds[0] - 3*1000003
    with pytest.raises(ValueError, match="overlaps"):
        guide.holdout_seeds(cfg, args, 0, 4)


def test_only_stable_safe_first_command_is_reinforced_and_labels_are_cut():
    b = _case()
    b["traj_first"].requires_grad_()
    b["traj_forecast"].requires_grad_()
    b["ppo_lane"][12, 1] = True
    b["takeover"][12, 4] = True
    b["traj_other_peak"][1:, 2] = 500.
    # Eliminate the second, even higher scoring hit. With no penalty
    # transfer possible this lane must not contribute to guidance.
    b["traj_complete"][3, 2] = False
    g = guide.preferences(b)
    assert g["action_guide"].nonzero().tolist() == [[12, 5]]
    assert not any(x.requires_grad for x in g.values())
    cmd = torch.zeros(22, 7, 12, requires_grad=True)
    loss = guide.preference_sum(cmd, g)
    loss.backward()
    assert cmd.grad.nonzero().tolist() == [[12, 5, 9]]
    assert cmd.grad[12, 5, 9] > 0 and guide.preference_sum(cmd - .0001*cmd.grad, g) < loss
    assert b["traj_first"].grad is b["traj_forecast"].grad is None
    b["traj_complete"].zero_()
    assert guide.preference_sum(cmd, guide.preferences(b)) == 0.


def test_actor_target_is_before_latency_not_the_common_delay_history():
    inp = _tape()
    xy = _queries(inp)
    inp["cmd_ticks"].fill_(5)
    commands, ok, _, first = fork_actions.create(**inp, centres=xy, return_first=True)
    assert ok.all()
    assert torch.equal(commands[0, 0, :, 2], commands[0, 0, :, 3])
    torch.testing.assert_close(first, commands[1, 0])
    assert (first[:, 2] - first[:, 3]).abs().sum(-1).gt(0).all()
