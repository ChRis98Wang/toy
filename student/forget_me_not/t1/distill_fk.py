"""Training-only matching of the foot positions implied by two joint commands."""
import torch
from torch.nn import functional as F

from .distill_touchdown import (RESIDUAL_WEIGHT, UNSAFE_M, LandingObserver, credit_targets,
                                landing_carry, residual_loss)

__all__ = ["LandingObserver", "command_feet", "foot_loss", "landing_carry", "landing_loss", "trajectory_weights"]


def command_feet(q):
    """Nominal sole points in the base frame. Wheel spin does not move either hub."""
    from t1 import robot

    if q.shape[-1] != 12:
        raise ValueError("Expected twelve commanded angles in FL, FR, RL, RR order")
    # The input already has actuated order, and the base pose is identity.
    # Reuse robot.feet's rotations and site offsets without allocating,
    # scattering and re-gathering wheel joints or applying an identity matmul.
    g = robot._geometry(q.device, q.dtype)
    roll, pitch, knee = q.unflatten(-1, (4, 3)).unbind(-1)
    shin = pitch + knee
    offset = robot._rotate_pitch(pitch, g.knee) + robot._rotate_pitch(shin, g.center)
    return g.hip + robot._rotate_roll(roll, offset) - g.down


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
        if "landing_observed" not in batch:
            landing_carry(batch)
        own = "student_landing_valid" in batch
        world = batch["student_landing_error_world" if own else "landing_error_world"]
        rot = batch["landing_rotation"]
        ok = valid & torch.isfinite(batch["measured_q"]).all(-1) & torch.isfinite(rot).all((-2, -1))
        goal = ok[..., None] & torch.isfinite(world).all(-1)
        if own:
            # Never boost a student's safe alternative because it differs from
            # the teacher. No plan-validity gate or fallback to that plan.
            goal &= batch["student_landing_valid"] & ~batch["takeover"][..., None]
            edge_focus = torch.maximum(focus[:-1], focus[1:])[..., None]
        else:
            goal &= batch["foothold_valid"]
            if "plan_consistent" in batch:
                goal &= batch["plan_consistent"]
        if "landing_credit_tick" in batch:
            gain, weight, target = credit_targets(batch, command_feet)
            result["fk_swing_weight"] = normalize(swing, focus[..., None] * gain)
            result.update(landing_target=target, landing_credit_weight=weight * (
                samples / weight.sum().clamp_min(1.)))
        # The differentiable command pair still lives inside this replay.
        goal = goal[1:] & pair[..., None]
        rot = torch.where((pair & ok[1:])[..., None, None], rot[1:], 0.)
        result.update(landing_weight=normalize(edge & goal, edge_focus),
                      landing_offset=torch.where(goal[..., None], world[1:], 0.) - actual @ rot.transpose(-1, -2),
                      landing_rot=rot, landing_observed=batch["landing_observed"],
                      landing_expected=batch["landing_expected"])
    return result


def landing_loss(predicted, batch):
    """Scheduled command proxy and delayed credit from the first physical support."""
    error = predicted[1:] @ batch["landing_rot"].transpose(-1, -2) + batch["landing_offset"]
    xy = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.01, reduction="none").mean(-1)
    loss = (xy * batch["landing_weight"]).sum()
    hit = batch["landing_observed"]
    miss = batch["landing_error_world"].norm(dim=-1)
    stats = dict(landing_plan_loss=loss.detach(), landing_observed_count=hit.sum(),
                 landing_expected_count=batch["landing_expected"].sum(),
                 landing_unsafe_count=(hit & (miss > UNSAFE_M)).sum(),
                 landing_observed_sum_cm=torch.where(hit, miss, 0.).sum() * 100.)
    if "landing_credit_weight" in batch:
        correction = residual_loss(predicted, batch)
        stats["landing_correction_loss"] = correction.detach()
        loss = loss + RESIDUAL_WEIGHT * correction
    return loss, stats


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


def foot_loss(command, target, valid, swing, focus, *, precontact=None, trajectory=None, reference=None,
              landing=None, imitation_scale=1.):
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
    # The self-selected target has no teacher multiplier, including at zero.
    loss = loss * imitation_scale if imitation_scale else loss.new_zeros(())
    if trajectory is not None and landing is not None:
        plan, diagnostics = landing_loss(predicted, landing)
        # Only a student's own locked target outlives imitation. K retains
        # teacher touchdown error as telemetry after the final fade knot.
        scale = 1. if "student_landing_valid" in landing else imitation_scale
        if scale:
            loss = loss + (.5 * scale) * plan
        stats.update(diagnostics)
    return loss, stats
