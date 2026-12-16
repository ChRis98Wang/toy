"""Standalone IK controller used for the strict evaluation ablations."""

import torch

from t1 import leg_ik, robot, world_reference as reference


class Guidance:
    """Explicit diagnostic controller, isolated from the learned policy."""

    def __init__(self, task, count):
        self.task = task
        self.held = task.nominal.new_zeros((count, 4, reference.WIDTH))
        self.blocked = self.held[..., 2].bool()
        self.target_xy = torch.full_like(self.held[..., :2], float("nan"))

    def reset(self, ids):
        self.held[ids] = 0.
        self.blocked[ids] = False
        self.target_xy[ids] = float("nan")

    @torch.no_grad()
    def act(self, state, phase, placement=True, clearance=True):
        if not placement and not clearance:
            return self.task.reference_action(self.task.advance(phase))
        self.held = reference.prepare(self.task, state, phase, self.held,
                                      placement=placement, clearance=clearance)
        if placement:
            action, valid = reference.compose(self.task, state, phase, self.held)
        else:
            # Isolate the vertical clearance ablation. The nominal gait owns XY.
            nominal = self.task.gait.reference(self.task.advance(phase))
            q = state[4].clone()
            q[..., list(robot.ACTUATED_INDICES)] = nominal
            targets = robot.feet(*state[:2], q)
            u, swing, _, _ = reference.timing(self.task, phase)
            t = (u / swing).clamp(0., 1.)
            lift = self.held[..., 6].clamp_min(0.) * (4. * t * (1. - t)).square()
            targets[..., 2] += lift
            ik, valid, _ = leg_ik.solve(*state[:2], targets)
            valid |= lift == 0
            correction = torch.where((lift > 0)[..., None], ik - nominal.unflatten(-1, (4, 3)), 0.)
            action = self.task.encode_targets(nominal + correction.flatten(-2))
        self.blocked = ~valid
        self.target_xy = self.held[..., :2].clone()
        self.target_xy.masked_fill_((self.held[..., 6] < 0.)[..., None], float("nan"))
        if not placement:
            self.target_xy.fill_(float("nan"))
        else:
            self.target_xy.masked_fill_((self.held[..., 2] <= 0)[..., None], float("nan"))
        return action.masked_fill(self.blocked.any(-1, keepdim=True), 0.)
