"""Training-only world-frame supervision of the point issued by the student."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def anchor(batch, pose, initial):
    """Freeze a visible, footprint-clear point at lift, before the physics step.

    The same pre-step heading and selected cell as candidate_labels.label_rollout
    are used. A later body-local lock may drift with estimated motion. Only its
    continued existence, never its updated coordinates, can affect this target.
    """
    actual = batch.pop("measured_world_xy")
    lock = batch["point_lock"].unflatten(-1, (4, 3))
    issued = batch.pop("point_lift")
    valid = batch["valid"] & ~batch["takeover"] & ~batch["done"]
    valid &= torch.isfinite(batch["measured_q"]).all(-1)
    valid &= torch.isfinite(batch["landing_rotation"]).all((-2, -1))
    valid &= torch.isfinite(pose[..., :4]).all(-1) & (pose[..., 2:4].norm(dim=-1) > 1.e-6)
    live = valid[..., None] & (lock[..., 2] > 0) & torch.isfinite(lock).all(-1)
    live &= torch.isfinite(actual).all(-1)

    # Reuse the batched footprint_safe query (front disk or oriented wheel).
    # No extra geometry queries or actor inputs, even for stochastic choices.
    index = batch["point_index"].long().unsqueeze(-1)
    visible = batch["candidate_visible"].gather(-1, index).squeeze(-1) > 0
    clear = batch["candidate_clear"].gather(-1, index).squeeze(-1)
    lift = issued & valid[..., None]
    known = lift & batch["liftoff"] & live & visible
    safe = known & clear
    unsafe = known & ~clear
    c, s = F.normalize(pose[..., 2:4], dim=-1).unsqueeze(-2).unbind(-1)
    x, y = lock[..., :2].unbind(-1)
    world = pose[..., None, :2] + torch.stack((c * x - s * y, s * x + c * y), -1)

    # Prefix scan includes erasures. A reset, hidden new choice, invalid row
    # or expired confidence cannot resurrect the preceding swing's point.
    tick = torch.arange(1, len(valid) + 1, device=valid.device)[:, None, None]
    mark = issued | batch["liftoff"] | ~live
    source = torch.where(mark, tick, 0).cummax(0).values
    writes = torch.cat((torch.where(safe[..., None], world, 0.), safe[..., None]), -1)
    if initial is None:
        initial = torch.zeros_like(writes[:1])
    held = torch.cat((initial, writes)).gather(0, source[..., None].expand_as(writes))
    eligible = held[..., 2] > 0.
    error = torch.where(eligible[..., None], actual - held[..., :2], 0.)
    batch.update(student_landing_error_world=error, student_landing_valid=eligible,
                 student_landing_unsafe=unsafe)
    stats = dict(student_landing_lift_count=lift.sum(), student_landing_safe_count=safe.sum(),
                 student_landing_unsafe_count=unsafe.sum(), student_landing_unseen_count=(lift & ~known).sum())
    # Own one row rather than retaining the entire rollout across truncations.
    return held[-1:].clone(), stats


@torch.no_grad()
def metrics(batch):
    """Compare actual A, student's fixed S and teacher T on matched first supports."""
    autonomous = batch["student_landing_observed"]
    paired = autonomous & batch["landing_observed"]
    if "plan_consistent" in batch:
        paired &= batch["plan_consistent"]
    a_s, a_t = batch["student_landing_error_world"], batch["landing_error_world"]
    distance = a_s.norm(dim=-1)
    return dict(student_landing_observed_count=autonomous.sum(),
                student_landing_error_cm=torch.where(autonomous, distance, 0.).sum() * 100.,
                landing_paired_count=paired.sum(),
                landing_paired_as_cm=torch.where(paired, distance, 0.).sum() * 100.,
                landing_paired_at_cm=torch.where(paired, a_t.norm(dim=-1), 0.).sum() * 100.,
                landing_paired_st_cm=torch.where(paired, (a_t - a_s).norm(dim=-1), 0.).sum() * 100.)


def normalize_metrics(stats):
    """Use the existing host snapshot. Missing observations are never zero error."""
    count = stats["student_landing_observed_count"]
    stats["student_landing_error_cm"] = stats["student_landing_error_cm"] / count if count else None
    paired = stats["landing_paired_count"]
    for key in ("landing_paired_as_cm", "landing_paired_at_cm", "landing_paired_st_cm"):
        stats[key] = stats[key] / paired if paired else None


def discard(batch):
    """Leave no self labels on the legacy optimizer and reward paths."""
    for key in ("student_landing_error_world", "student_landing_valid", "student_landing_observed",
                "student_landing_unsafe"):
        del batch[key]
