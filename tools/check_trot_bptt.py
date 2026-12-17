"""Read-only 32-step gradient probe for a trot checkpoint.

Translate flat-ground reference poses near a toy to test the path from the last
load-weighted landing cost to earlier actions. This is a sensitivity probe only.
"""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from t1.eth.returns import event_return
from t1.eth.rotations import quat_to_mat
from t1.learner import Learner
from t1.task import Task
from t1.train import load


def probe(ck, trace):
    torch.set_num_threads(2)
    torch.manual_seed(37)
    if ck["task"].get("gait", "trot") != "trot" or ck["learner"]["policy"]["extra_norm.mean"].numel() != 340:
        raise ValueError("Use a trot checkpoint with the 9x9 scanner")
    task = Task("cpu", **dict(ck["task"], seed=101, toys=16),
                reward_profile=ck["record"].get("reward_profile", "stable-progress"))
    agent = Learner(task, "cpu", hidden=ck["hidden"])
    agent.load_state_dict(ck['learner'])
    for module in (agent.wm, agent.critic, agent.fpm):
        module.requires_grad_(False)
    agent.policy_batch = 32
    toy = task.toys[3]  # first cylinder on layout 101
    with np.load(trace) as data:
        if str(data["gait"]) != "trot" or len(data["control_phase"]) < 146:
            raise ValueError("Use at least 146 frames of a trot reference trace")
        ids = np.linspace(10, 145, agent.policy_batch, dtype=int)

        def tensor(key, decimation=1):
            return torch.tensor(data[key][decimation * ids], dtype=torch.float32)[None]
        p = tensor('root_pos_world_m', 5)
        R = quat_to_mat(tensor('base_quat_wxyz', 5))
        w = (R @ tensor('gyro', 5).unsqueeze(-1)).squeeze(-1)
        state = (p, R, tensor('root_vel_world_m_s', 5), w,
                 tensor('control_state_q_rad'), tensor('control_state_qd_rad_s'))
        # Sole centre starts 30 mm outside the actual toy edge; alternate sides.
        p[..., :2] += p.new_tensor([toy.x, toy.y]) - task.feet(state)[..., 0, :2]
        p[..., 1] += (toy.a + .030) * (torch.arange(agent.policy_batch) % 2 * 2 - 1)
        batch = dict(s=state, prev_action=tensor('action_previous'), phase=tensor('control_phase'),
                     contact=tensor('contact_before'), done=torch.zeros(1, agent.policy_batch, dtype=torch.bool))

    costs, acts = [], []
    original = task.reward

    def read_reward(*args, **kwargs):
        ret = original(*args, **kwargs)
        costs.append(ret[-1]['landing_toy_cost'])
        return ret

    task.reward = read_reward
    hook = agent.policy.register_forward_hook(lambda module, inputs, out: acts.append(out))
    try:
        # The learner adds rolling-wheel impacts after computing task rewards.
        # Read the masks actually applied to the objective, including these cuts.
        with patch("t1.learner.event_return", wraps=event_return) as objective:
            loss = agent._imagine(batch)[0]
            d, e = objective.call_args.args[1:3]
    finally:
        task.reward = original
        hook.remove()
    n = agent.policy_batch
    assert len(costs) == len(acts) == 32
    # Obtain the true derivatives of the full loss, including its own event cuts.
    coeff = torch.stack(torch.autograd.grad(loss, costs, retain_graph=True))
    alive = torch.cat((torch.ones(1, n), (~(d | e))[:-1].float().cumprod(0)))
    expected = (agent.gamma**torch.arange(32))[:, None] * alive / n
    torch.testing.assert_close(coeff, expected)
    print("iter", ck['iteration'], "hidden", ck['hidden'], "loss", loss.detach().item(),
          "profile", task.reward_profile)
    print("n", n, "events-before-last", int(e[:-1].any(0).sum()),
          "done-before-last", int(d[:-1].any(0).sum()), "uncut", int(alive[-1].sum()),
          "max-coeff-error", (coeff - expected).abs().max().item())
    print("step32 mean landing cost", costs[-1].detach().mean().item(),
          "uncut coefficient", agent.gamma**31 / n)
    # Vector-Jacobian product of the final landing cost only, with true objective weights.
    steps = [0, 7, 15, 23, 31]
    g = torch.autograd.grad(costs[-1], [acts[i] for i in steps], grad_outputs=coeff[-1], retain_graph=True)
    for i, dx in zip(steps, g):
        norm = dx.norm(dim=-1)
        assert torch.isfinite(dx).all() and not dx[~alive[-1].bool()].any()
        print('step', i+1, 'VJP norm', dx.norm().item(), 'nonzero lanes', int((norm>0).sum()),
              'max lane norm', norm.amax().item())
    first_actor, = torch.autograd.grad(acts[0], agent.policy.net[-1].weight,
                                       grad_outputs=g[0], retain_graph=True)
    first_all, = torch.autograd.grad(loss, acts[0])
    assert torch.isfinite(first_actor).all() and torch.isfinite(first_all).all()
    print('last landing cost via first action to final actor layer', first_actor.norm().item())
    print('full objective to first action', first_all.norm().item())
    if not alive[-1].any():
        print("No uncut trajectories. Final-step propagation cannot be assessed.")
    elif not g[0].any() or not first_actor.any():
        raise RuntimeError("No gradient from the last landing cost through the first action to the actor")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    probe(load(args.checkpoint), args.trace)
