"""Training-only matching of the foot positions implied by two joint commands."""
from functools import lru_cache

import torch
from torch.nn import functional as F


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _base(device, dtype):
    from t1 import robot

    return (torch.zeros(3, device=device, dtype=dtype),
            torch.eye(3, device=device, dtype=dtype),
            torch.tensor(robot.ACTUATED_INDICES, device=device, dtype=torch.long))


def command_feet(q):
    """Nominal sole points in the base frame. Wheel spin does not move either hub."""
    from t1 import robot

    if q.shape[-1] != 12:
        raise ValueError("Expected twelve commanded angles in FL, FR, RL, RR order")
    p, rotation, actuated = _base(q.device, q.dtype)
    joints = q.new_zeros(*q.shape[:-1], len(robot.JOINT_NAMES))
    joints.index_copy_(-1, actuated, q)
    return robot.feet(p, rotation, joints)


class LandingObserver:
    """Isolated evaluation of measured support edges against the world plan."""

    def __init__(self, legs):
        self.held = torch.zeros_like(legs.held)
        self.contact = legs.contact.bool().clone()
        self.totals = legs.phase.new_zeros(2)

    @torch.no_grad()
    def __call__(self, legs, after, forces, foot_hits):
        from t1 import world_reference
        from .distill_aux import foothold_label

        # The student runs without a teacher. Reconstruct the same geometric
        # lock from the pre-step snapshot, leaving all command buffers alone.
        self.held = world_reference.prepare(legs.task, legs.before, legs.phase, self.held, route=legs.route)
        _, valid = foothold_label(self.held, legs.before[1])
        support = legs.foot_support(forces)
        miss = (legs.task.feet(after)[..., :2] - self.held[..., :2]).norm(dim=-1)
        landed = support & ~self.contact & valid & torch.isfinite(miss)
        self.contact = support
        return dict(landing_count=landed.sum(-1), landing_sum_cm=torch.where(landed, miss, 0.).sum(-1) * 100.)

    def record(self, info, pending):
        # Wait for Lab's fault check, but include the terminal transition.
        usable = pending & ~info["numeric_reset"]
        self.totals += torch.stack(((info["landing_count"] * usable).sum(),
                                    (info["landing_sum_cm"] * usable).sum()))

    def report(self):
        count, total = self.totals.tolist()
        result = dict(landing_observed_count=int(count))
        if count:
            result["landing_observed_error_cm"] = total / count
        return result


def landing_carry(batch):
    """Keep just one device-side air mask for a continuous autonomous episode."""
    last = batch["valid"][-1:] & ~batch["takeover"][-1:] & ~batch["done"][-1:]
    last &= torch.isfinite(batch["measured_q"][-1:]).all(-1)
    last &= torch.isfinite(batch["landing_rotation"][-1:]).all((-2, -1))
    return last[..., None] & ~batch["foot_contact"][-1:]


@torch.no_grad()
def trajectory_weights(batch, pair, samples):
    """Normalize each trajectory term once per rollout, before lane splits."""
    valid = batch["valid"] & batch["adaptive_distill"]
    swing = batch["swing"] & valid[..., None]
    # The teacher labels the phase of the *issued* target. The first stance
    # sample and its preceding swing sample bracket a scheduled touchdown.
    edge = swing[:-1] & ~swing[1:] & (pair & valid[1:])[..., None]
    focus = batch.get("precision_focus")
    if focus is None:
        focus = valid.float()

    # Cache detached teacher FK once. Unlike the command proxy, post-step
    # joint angles reflect actuator lag and physical interactions. Measure the
    # horizontal discrepancy only on autonomous transitions, in base coordinates.
    reference = command_feet(torch.where(batch["valid"][..., None], batch["teacher"], 0.))
    q = batch["measured_q"][1:]
    measured = edge & ~batch["takeover"][1:, :, None] & torch.isfinite(q).all(-1, keepdim=True)
    actual = command_feet(torch.where(valid[1:, :, None] & torch.isfinite(q), q, 0.))
    miss = (actual - reference[1:])[..., :2].norm(dim=-1)
    # Boost a 5 cm miss by at most 2x. Do not backpropagate through the
    # simulator, or use post-step measurements to change the current action.
    boost = 1. + torch.where(measured, (miss / .05).clamp_max(1.), 0.)

    def normalize(mask, weight):
        w = torch.where(mask, weight, 0.)
        return w * (samples / w.sum().clamp_min(1.e-6))

    # The final swing tick can be marked pre-impact even if the first stance
    # tick already has contact. Give the edge the larger of the two weights.
    edge_focus = torch.maximum(focus[:-1], focus[1:])[..., None] * boost
    result = dict(fk_swing_weight=normalize(swing, focus[..., None]),
                  fk_edge_weight=normalize(edge, edge_focus), fk_reference=reference,
                  fk_measured_miss=torch.where(measured, miss, -1.))
    if "landing_error_world" in batch:
        # Project the *command* through FK at the measured post-step base pose.
        # The constant sole radius cancels between commanded and measured FK.
        world = batch["landing_error_world"]
        rot = batch["landing_rotation"]
        ok = valid & torch.isfinite(batch["measured_q"]).all(-1) & torch.isfinite(rot).all((-2, -1))
        goal = ok[..., None] & batch["foothold_valid"] & torch.isfinite(world).all(-1)
        # The support edge can span rollouts. A fresh layout or a legacy
        # batch has no trusted predecessor, so skip its first tick.
        student = ok & ~batch["takeover"]
        contact = batch["foot_contact"]
        initial = batch.get("landing_initial_air")
        if initial is None:
            initial = torch.zeros_like(contact[:1])
        air = torch.cat((initial, (pair & student[:-1])[..., None] & ~contact[:-1]))
        observed = goal & contact & air & student[..., None]
        # The differentiable command pair still lives inside this replay.
        goal = goal[1:] & pair[..., None]
        rot = torch.where((pair & ok[1:])[..., None, None], rot[1:], 0.)
        result.update(landing_weight=normalize(edge & goal, edge_focus),
                      landing_offset=torch.where(goal[..., None], world[1:], 0.) - actual @ rot.transpose(-1, -2),
                      landing_rot=rot, landing_observed=observed)
    return result


def landing_loss(predicted, batch):
    """Scheduled command-to-plan loss and a separate physical contact metric."""
    error = predicted[1:] @ batch["landing_rot"].transpose(-1, -2) + batch["landing_offset"]
    xy = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.01, reduction="none").mean(-1)
    loss = (xy * batch["landing_weight"]).sum()
    hit = batch["landing_observed"]
    miss = batch["landing_error_world"].norm(dim=-1)
    return loss, dict(landing_plan_loss=loss.detach(), landing_observed_count=hit.sum(),
                      landing_observed_sum_cm=torch.where(hit, miss, 0.).sum() * 100.)


def _trajectory_loss(predicted, reference, per_foot, swing_weight, edge_weight, measured_miss):
    """Command-space proxies only. No measured base motion, lag or contact force."""
    from .gait import DT

    swing_loss = (per_foot * swing_weight).sum()
    error = predicted - reference
    xy = error[1:, ..., :2]
    vz = error[..., 2].diff(dim=0) / DT
    position = F.smooth_l1_loss(xy, torch.zeros_like(xy), beta=.01, reduction="none").mean(-1)
    # Convert vertical speed error to a one-tick displacement before combining
    # with horizontal error. Both ends of the bounded command get gradients.
    speed = F.smooth_l1_loss(vz, torch.zeros_like(vz), beta=.1, reduction="none")
    edge_loss = ((position + DT * speed) * edge_weight).sum()
    with torch.no_grad():
        active, edge = swing_weight > 0., edge_weight > 0.
        metrics = dict(fk_swing_loss=swing_loss.detach(), fk_touchdown_loss=edge_loss.detach(),
                       fk_swing_xyz_sum_cm=(error.norm(dim=-1) * active).sum() * 100.,
                       fk_swing_xyz_count=active.sum(), fk_touchdown_count=edge.sum(),
                       fk_touchdown_xy_sum_cm=(xy.norm(dim=-1) * edge).sum() * 100.,
                       fk_touchdown_vz_sum_mps=(vz.abs() * edge).sum(),
                       fk_measured_count=(measured_miss >= 0.).sum(),
                       fk_measured_sum_cm=measured_miss.clamp_min(0.).sum() * 100.)
    return swing_loss + edge_loss, metrics


def foot_loss(command, target, valid, swing, focus, *, precontact=None, trajectory=None, reference=None, landing=None):
    """Sum swing-weighted XYZ losses in metres. Diagnostics count valid feet.

    Both commands share one nominal base pose. This compares kinematic targets,
    not the simulated touchdown after actuator lag, contact and body motion.
    """
    if (command.shape != (*valid.shape, 12) or target.shape != command.shape
            or swing.shape != (*valid.shape, 4) or (focus is not None and focus.shape != valid.shape)
            or valid.dtype != torch.bool or swing.dtype != torch.bool):
        raise ValueError("Expected commands and labels per tick, four swing flags and scalar focus")
    if precontact is not None and (precontact.shape != valid.shape or precontact.dtype != torch.bool):
        raise ValueError("Expected one boolean autonomous precontact flag per tick and lane")
    # Mask before trigonometry to also keep invalid rows out of the backward pass.
    if reference is None:
        commands = torch.stack((command, target.detach()))
        predicted, reference = command_feet(torch.where(valid[..., None], commands, 0.)).unbind(0)
    else:
        predicted = command_feet(torch.where(valid[..., None], command, 0.))
        reference = reference.detach()
    per_foot = F.smooth_l1_loss(predicted, reference, beta=.01, reduction="none").mean(-1)
    if focus is None and trajectory is None:
        raise ValueError("Expected precision focus or trajectory weights")
    # PPO disables pre-contact reweighting but retains both trajectory and
    # landing supervision, including the separate measured landing metrics.
    loss, stats = per_foot.new_zeros(()), {}
    if focus is not None:
        weights = 1. + swing.to(per_foot.dtype)
        tick = (per_foot * weights).sum(-1) / weights.sum(-1)
        loss = (tick * torch.where(valid, focus.detach(), 0.)).sum()
        with torch.no_grad():
            error = predicted - reference
            xy_cm = error[..., :2].norm(dim=-1) * 100.
            stats = dict(fk_xy_sum_cm=xy_cm.sum(), fk_z_sum_cm=error[..., 2].abs().sum() * 100.,
                         fk_count=valid.sum() * 4, fk_swing_xy_sum_cm=(xy_cm * swing).sum(),
                         fk_swing_count=(valid[..., None] & swing).sum())
            if precontact is not None:
                mask = valid & precontact
                stats.update(fk_pre_xy_sum_cm=(xy_cm * mask[..., None]).sum(), fk_pre_count=mask.sum() * 4)
        stats["fk_loss"] = loss.detach()
    if trajectory is not None:
        extra, metrics = _trajectory_loss(predicted, reference, per_foot, *trajectory)
        loss = loss + extra
        stats.update(metrics)
        if landing is not None:
            plan, diagnostics = landing_loss(predicted, landing)
            loss = loss + .5 * plan
            stats.update(diagnostics)
    return loss, stats
