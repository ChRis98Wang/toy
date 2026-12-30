"""Teacher-labelled recurrent replay, optionally combined with on-policy PPO."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import distill_ppo
from .distill_protocol import SPATIAL_ACTOR
from .packed import integrated_steps, make_replay_plan, packed_replay


PRECONTACT_TICKS = 6  # 120 ms of 50 Hz supervision, local to this rollout


@torch.no_grad()
def _precision_batch(batch, samples):
    """Prioritize decisions that preceded a student's mistake, never actor inputs."""
    valid = batch["valid"]
    for key in ("toy_events", "toy_contact_s", "episode_peak_toy_force_n", "takeover"):
        if key not in batch or batch[key].shape != valid.shape:
            raise ValueError(f"Precision distillation requires {key}[T,N]")
    student = valid & ~batch["takeover"]
    link = student[:-1] & student[1:] & ~batch["done"][:-1]
    peak = batch["episode_peak_toy_force_n"]
    # This counter is cumulative. Only the first threshold crossing per
    # episode is a new hard hit. Never treat every later tick as another hit.
    event = (batch["toy_events"] > 0).float()
    hard = (peak[1:] > 60.) & (peak[:-1] <= 60.) & link
    event[1:] = torch.where(hard, 2., event[1:])
    if "adaptive_distill" in batch and "leg_toy_peak_n" in batch:
        # Each leg peak covers only this transition. Catch subsequent hard
        # strikes even after the cumulative episode peak crossed 60 N.
        peaks = batch["leg_toy_peak_n"]
        if peaks.shape != (*valid.shape, 4):
            raise ValueError("Expected four per-leg toy peaks per transition")
        strike = ((peaks > 60.) & torch.isfinite(peaks)).any(-1)
        event = torch.where(strike & student, 2., event)
    upcoming = torch.zeros_like(event)
    for _ in range(min(PRECONTACT_TICKS, len(valid) - 1)):
        ahead = torch.maximum(event[1:], upcoming[1:])
        upcoming[:-1] = torch.where(link, ahead, 0.)
    # No bonus on the actual impact, persistent contact or teacher demos.
    # Overlaps take the highest severity. Normalize once before chunking.
    severity = torch.where(student & (batch["toy_contact_s"] == 0), upcoming, 0.)
    # In joint training double the extra imitation weight before impacts.
    weight = (1. + (2. if "ppo_lane" in batch else 1.) * severity) * valid
    focus = weight * (samples / weight.sum().clamp_min(1.))
    return dict(batch, precision_focus=focus, precontact=severity > 0., prehard=severity > 1.)


def _replay_inputs(model, batch):
    # Keep privileged tensors outside the actor, including during replay.
    depth = "depth_frames" if "depth_frames" in batch else "depth"
    inputs = {k: batch[k] for k in ("proprio", "command", depth, "fresh", "done", "choice")}
    if getattr(model, "sync_read", False):
        inputs["depth_age_s"] = batch["depth_age_s"]
    if getattr(model, "foot_memory", None) is not None:
        inputs["foot_read"] = batch["foot_read"]
    if getattr(model, "replay_forecasts", False):
        inputs["risk_write_frames"] = batch["risk_write_frames"]
    if getattr(model, "risk_field", None) is not None:
        inputs["field_grid_frames"] = batch["field_grid_frames"]
        if model.risk_field.sweep is not None:
            inputs["field_cost"] = batch["field_cost"]
        if "field_features" in batch:
            inputs["field_features"] = batch["field_features"]
        if "map_read" in batch:
            inputs["map_read"] = batch["map_read"]
    if "ppo_lane" in batch and getattr(model, "action_profile", None) != SPATIAL_ACTOR:
        from .mix_i import REPLAY
        inputs.update((key, batch[key]) for key in REPLAY)
        if "issued_point_logprobs" in batch:
            inputs["issued_point_logprobs"] = batch["issued_point_logprobs"]
    return inputs


def _check_mean(model, initial, batch, frames, cuts):
    inputs = _replay_inputs(model, batch)
    out = packed_replay(model, initial, inputs, frames=frames, cuts=cuts, action_only=True)
    return out if "issued_point_logprobs" in batch else out["mean"]


def _imitation_sums(model, inputs, out, batch, valid, odometer, swing_weight, delta_weight,
                    delta_scale, dagger_mse, imitation_scale):
    # Regress *before* joint limits so an overshooting prediction still gets a
    # corrective gradient. Report the errors of the command sent to the robot.
    raw = model.decode(out["mean"], clamp=False)
    target = torch.where(valid, batch["teacher"], 0.)
    prediction = torch.where(valid, raw, 0.)
    if dagger_mse:
        joint = F.mse_loss(prediction, target, reduction="none")
    else:
        joint = F.smooth_l1_loss(prediction, target, beta=.05, reduction="none")
    focus = batch.get("precision_focus")
    if focus is not None:
        joint = joint * focus[..., None]
    if swing_weight != 1.:
        # Normalize per tick so a short swing cannot change the total weight
        # of that tick. Do not change the scale of the side losses.
        weights = 1. + (swing_weight - 1.) * batch["swing"].to(joint.dtype)
        joint = (joint.unflatten(-1, (4, 3)).mean(-1) * weights).sum(-1) / weights.sum(-1)
        joint = joint.sum()
    else:
        joint = joint.mean(-1).sum()
    # Compare adjacent bounded commands. Each pair uses two predictions from
    # this replay, so both ends get gradients, including on demonstration lanes.
    trajectory = None
    if "adaptive_distill" in batch:
        trajectory = (batch["fk_swing_weight"], batch["fk_edge_weight"], batch["fk_measured_miss"])
    track = delta_weight or focus is not None or trajectory is not None
    mean = out["mean"] if track else out["mean"].detach()
    command = torch.where(valid, model.decode(mean), 0.)
    with torch.no_grad():
        error = command - target
        absolute = error.abs()
        tick_mae = absolute.mean(-1)
        mae = tick_mae.sum()
        mse = error.square().mean(-1).sum()
        diagnostics = {}
        if "foot_delta" in out:
            delta = torch.where(valid, out["foot_delta"], 0.)
            slots = inputs["foot_read"].unflatten(-1, (-1, 4))
            support = (slots[..., 2] > 0.) & valid
            veto = (slots[..., 2] < 0.) & valid
            # Age > 150 ms is older than the latest admissible fresh input.
            old = support & (slots[..., 3] > .15)
            diagnostics.update(foot_read_support_cells=support.sum(), foot_read_veto_cells=veto.sum(),
                               foot_support_share=support.any(-1).sum(), foot_history_share=old.any(-1).sum(),
                               foot_rear_history_share=(old & (slots[..., 0] < 0.)).any(-1).sum(),
                               foot_correction_abs_rad=delta.abs().mean(-1).sum())
        if "plan_residual_rad" in out:
            correction = torch.where(valid, out["plan_residual_rad"], 0.)
            diagnostics["plan_residual_abs_rad"] = correction.abs().mean(-1).sum()
            # Compare actual clamped commands with and without the branch on
            # the same states. This measures immediate change, not task success.
            base = model.decode(out["mean"] - correction / model.joint_scale)
            base_error = (torch.where(valid, base, 0.) - target).abs().mean(-1)
            diagnostics["plan_joint_mae_gain_rad"] = base_error.sum() - mae
        if "plan_lock_xy" in out and "foothold_delta" in batch:
            mask = valid & batch["swing"] & batch["foothold_valid"] & out["plan_holding"]
            if "plan_consistent" in batch:
                mask &= batch["plan_consistent"]
            diff = torch.where(mask[..., None], out["plan_lock_xy"] - batch["foothold_delta"], 0.)
            diagnostics["plan_locked_error_cm"] = 100. * diff.norm(dim=-1).sum()
            diagnostics["plan_locked_count"] = mask.sum()
        if "swing" in batch:
            angles = absolute.unflatten(-1, (4, 3)).mean(-1)
            swing = batch["swing"]
            for name, mask in (("swing", swing), ("stance", ~swing)):
                diagnostics[name + "_error"] = (angles * mask).sum()
                diagnostics[name + "_count"] = (mask & valid).sum()
            # A trivial last-action predictor is a useful reference on slow gait.
            last = model.decode(batch["proprio"][..., 30:42])
            diagnostics["copy_mae_rad"] = (torch.where(valid, last, 0.) - target).abs().mean(-1).sum()
        if "takeover" in batch:
            for name, mask in (("teacher", batch["takeover"]), ("student", ~batch["takeover"])):
                diagnostics[name + "_error"] = (tick_mae * mask).sum()
                diagnostics[name + "_count"] = (mask & batch["valid"]).sum()

    total = imitation_scale * joint + odometer if imitation_scale else odometer
    stats = dict(joint_loss=joint.detach(), odometer_loss=odometer.detach(), joint_mae_rad=mae, mse=mse, **diagnostics)
    if focus is not None or trajectory is not None:
        from .distill_fk import foot_loss

        before = batch.get("precontact")
        feet, metrics = foot_loss(command, target, batch["valid"], batch["swing"], focus,
                                  precontact=before, trajectory=trajectory, reference=batch.get("fk_reference"),
                                  landing=batch if "landing_weight" in batch else None,
                                  imitation_scale=imitation_scale)
        total = total + feet
        stats.update(metrics)
        if before is not None:
            stats.update(precontact_count=before.sum(), prehard_count=batch["prehard"].sum(),
                         precontact_error=(tick_mae * before).sum())
    if delta_weight:
        diff = command.diff(dim=0) - target.diff(dim=0)
        diff = torch.where(batch["delta_pair"][..., None], diff, 0.)
        delta = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=.05, reduction="none")
        delta = delta.mean(-1).sum() * delta_scale
        if imitation_scale:
            total = total + imitation_scale * delta_weight * delta
        stats.update(delta_loss=delta.detach(), delta_mae_rad=diff.detach().abs().mean(-1).sum() * delta_scale)
    return total, stats


def _loss_sums(model, initial, batch, frames, cuts, heads, frame_scale, swing_weight=1.,
               *, delta_weight=0., delta_scale=1., ppo=None, ppo_scale=1., ppo_factor=1., dagger_mse=False,
               future_scale=1., window_scale=None, imitation_scale=1., early_warning=False, probe=None,
               action_risk=None, fit_scale=0., guide_scale=0.):
    inputs = _replay_inputs(model, batch)
    out = packed_replay(model, initial, inputs, frames=frames, cuts=cuts, return_memory=heads is not None)
    valid = batch["valid"][..., None]
    # The actor detaches pose tags. Train its side GRU using the same local
    # increments and integrated SE(2) objective as train.odometer_loss. A
    # missing label must not propagate drift through the next valid segment.
    prediction = torch.where(valid, out["step"], 0.)
    motion = torch.where(valid, batch["motion"], 0.)
    ends = batch["done"] | ~batch["valid"]
    residual = integrated_steps(prediction, ends) - integrated_steps(motion, ends)
    odometer = ((prediction - motion) / .01).square() + 10 * residual.square()
    odometer = torch.where(valid, odometer, 0.).mean(-1).sum()
    if "teacher" in batch:
        total, stats = _imitation_sums(model, inputs, out, batch, valid, odometer, swing_weight,
                                       delta_weight, delta_scale, dagger_mse, imitation_scale)
    else:
        total, stats = odometer, dict(odometer_loss=odometer.detach())
    if "risk_write_power" in out:
        stats.update(risk_write_power=out["risk_write_power"], risk_write_count=out["risk_write_count"])
    # Odometer and critic have no route into the shared parameters. Exclude
    # terrain, support and plan auxiliaries from the control comparison.
    control = total
    if heads is not None:
        predictions = heads(out["memory"], inputs["proprio"] * model.scale)
        cost, metrics = heads.loss_sums(predictions, batch, frame_scale, imitation_scale=imitation_scale)
        total = total + cost
        stats.update(metrics)
    if ppo is not None:
        cost, metrics = distill_ppo.loss_sums(model, out["mean"], batch, ppo, out.get("point_logp"))
        if "issued_mean" in batch:
            from .k_guard import exact_sum
            metrics["ppo_exact_kl_before"] = exact_sum(
                out["mean"], batch["issued_mean"], batch["ppo_mask"], ppo.std)
            if "issued_point_logprobs" in batch:
                from .k_guard import point_exact_sum
                metrics["ppo_exact_kl_before"] += point_exact_sum(out, batch, batch["ppo_mask"])
        total = total + cost * ppo_scale * ppo_factor
        if probe is not None:
            control = control + cost * ppo_scale * ppo_factor
        stats.update({k: v * ppo_scale for k, v in metrics.items()})
    if "pref_gap" in batch:
        from .k_guard import exact_sum
        from .trajectory_guide import GUIDE_WEIGHT, preference_sum
        pref = preference_sum(model.decode(out["mean"]), batch) * guide_scale
        total = total + GUIDE_WEIGHT * pref
        if probe is not None:
            control = control + GUIDE_WEIGHT * pref
        stats["trajectory_preference_loss"] = pref.detach()
        stats["action_risk_greedy_kl_before"] = exact_sum(
            out["mean"], batch["issued_mean"], batch["action_guide"], ppo.std) * guide_scale
    if action_risk is not None and fit_scale:
        # Independent head and Adam. The optional validated term alone can
        # touch the controller. Its update still passes the usual KL guard.
        # On deterministic-only warmup the tape is identically zero.
        std = 1. if action_risk.pretrain else ppo.std
        risk_cost, metrics = action_risk.loss_sums(model, batch, out, std, fit_scale, guide_scale)
        total = total + risk_cost
        if probe is not None:
            control = control + risk_cost
        stats.update(metrics)
    if "candidate_logits" in out and "teacher" not in batch:
        # Geometry supervision at camera ticks, with no teacher ranking or point reference.
        from .candidate_labels import BCE_WEIGHT
        mask = (batch["valid"] & batch["fresh"])[..., None, None]
        if "candidate_visible" in batch:
            mask = mask & batch["candidate_visible"].ne(0)
        logits = torch.where(mask, out["candidate_logits"], 0.)
        bce = F.binary_cross_entropy_with_logits(logits, (~batch["candidate_clear"]).float(), reduction="none")
        per_leg = (mask * bce).sum(-1) / mask.expand_as(bce).sum(-1).clamp_min(1)
        bce = per_leg.mean(-1).sum() * frame_scale
        total = total + BCE_WEIGHT * bce
        stats["candidate_bce"] = bce.detach()
    elif "candidate_logits" in out:
        from .candidate_labels import candidate_sums
        cost, metrics = candidate_sums(out, batch, model.candidates.xy, imitation_scale=imitation_scale)
        total = total + cost
        stats.update(metrics)
    risk_terms = []
    if "future_logits" in out:
        if future_scale:
            # Leave the predictor gradient unset throughout teacher-only warmup.
            # Even an all-zero gradient advances Adam moments and its bias clock.
            from .future_risk import WEIGHT, risk_sums
            forecast, metrics = risk_sums(out["future_logits"], batch["future_y"], batch["future_valid"], future_scale)
            if "timing_logits" in out:
                from .legacy_m import timing_sums
                timing, extra = timing_sums(out["timing_logits"], batch["future_y"], batch["near_y"],
                                            batch["future_valid"], future_scale)
                forecast = forecast + timing
                metrics.update(extra)
            risk_terms.append(WEIGHT * forecast)
            stats.update(metrics)
        if window_scale is not None:
            from .risk_windows import AUX_WEIGHT, window_sums
            extra_loss, metrics = window_sums(out["risk_windows"], batch["wide_y"],
                                              batch["wide_valid"], window_scale)
            risk_terms.append(AUX_WEIGHT * extra_loss)
            stats.update(metrics)
            if "anticipation_weights" in batch:
                from .toy_anticipation import WEIGHT as ONSET_WEIGHT, loss_sum
                onset = loss_sum(out["risk_windows"], batch["wide_y"], batch["anticipation_weights"])
                risk_terms.append(ONSET_WEIGHT * onset)
                stats["toy_anticipation_loss"] = onset.detach()
            if early_warning:
                from .lead_warning import WEIGHT as LEAD_WEIGHT, timing_sum
                timing = timing_sum(out["risk_windows"], batch["wide_y"], batch["wide_valid"], window_scale,
                                    clean=batch.get("lead80_clean"), motion_k="lead80_rank" in batch)
                risk_terms.append(LEAD_WEIGHT * timing)
                stats["lead80_loss"] = timing.detach()
                if "lead80_rank" in batch:
                    from .k_motion_forecast import RANK_WEIGHT, rank_sum
                    rank = rank_sum(out["risk_windows"], batch["wide_y"],
                                    batch["lead80_clean"], batch["lead80_rank"], batch["done"])
                    risk_terms.append(RANK_WEIGHT * rank)
                    stats["lead80_rank_loss"] = rank.detach()
        stats["risk_correction_abs_rad"] = torch.where(valid, out["risk_delta"], 0.).abs().mean(-1).sum()
    field_term = None
    if "field_logits" in out and "empty_course" not in batch:
        from .risk_field import FIELD_WEIGHT, field_sums
        if model.risk_field.sole:
            from .sole_field import sole_sums
            logits = out["field_logits"]
            if logits.ndim == 5:
                logits = logits[:, :, 0]
            f_loss, f_metrics = sole_sums(logits, batch)
        else:
            f_loss, f_metrics = field_sums(
                out["field_logits"],
                batch["field_target_frames"][:frames],
                batch["field_grid_frames"][:frames],
                batch["field_valid_frames"][:frames],
                frame_scale,
            )
        field_term = FIELD_WEIGHT * f_loss
        if getattr(model.risk_field, "parallel_footholds", False):
            from .fork_supervision import fork_sums
            auxiliary, scores = fork_sums(out["field_logits"], batch, out.get("path_logits"))
            field_term = field_term + auxiliary
            f_metrics.update(scores)
        stats.update(f_metrics)
    if probe is not None:
        probe.accumulate(control, sum(risk_terms) if risk_terms else None, field_term)
    for term in risk_terms:
        total = total + term
    if field_term is not None:
        total = total + field_term
    return total, dict(stats, loss=total.detach())


@torch.no_grad()
def _pack_metrics(metrics):
    """Pack each dtype separately so GPU concatenation needs no per-item casts.

    Hundreds of scalar metrics otherwise launch a scalar add per key, chunk
    and epoch. Keep the original order of additions over replay chunks (KL
    drives early stopping), and never retain a diagnostic's autograd graph.
    """
    groups = {}
    for key, value in metrics.items():
        groups.setdefault(value.dtype, []).append(key)
    keys = tuple(key for group in groups.values() for key in group)
    parts = []
    for group in groups.values():
        values = torch.stack([metrics[key] for key in group])
        # The previous scalar accumulator started with 0. for integer counts.
        parts.append(values if values.is_floating_point() else values.float())
    return keys, torch.cat(parts)


def update_student(model, optimizer, initial, batch, batch_envs=16, *, heads=None, swing_weight=1.,
                   delta_weight=0., ppo=None, precision_distill=False, dagger_mse=False, imitation_scale=1.,
                   packed_odometry=False, early_warning=False, stable_k=False, motion_k=False,
                   audit_history=False, action_risk=None, rl_only=False, team=None):
    """Preserve each lane's history. Accumulate one optimizer step per full epoch.

    motion[t] describes the displacement *into* observation t in the previous
    yaw frame, zero at episode start. done[t] resets memory after action t.
    PPO uses only autonomous samples. With none, keep one supervised update.
    Mix C, D and F use uniform action MSE (rad²) on student rollouts. The FMN pose
    tags remain detached and the odometer has its own optimizer group.
    """
    sync_distill = team is not None and not rl_only
    if sync_distill and not (motion_k and stable_k and ppo is not None and ppo.weight and action_risk is None
                             and not dagger_mse and getattr(getattr(model, "risk_field", None),
                                                           "trajectory_footholds", False)):
        raise ValueError("Synchronized training needs trajectory distillation or teacher-free PPO")
    if batch_envs < 1:
        raise ValueError("batch_envs must be positive")
    shape = batch["valid"].shape
    if not math.isfinite(swing_weight) or swing_weight <= 0:
        raise ValueError("swing_weight must be positive and finite")
    if not math.isfinite(delta_weight) or delta_weight < 0:
        raise ValueError("delta_weight must be non-negative and finite")
    if not 0. <= imitation_scale <= 1.:
        raise ValueError("Expected imitation scale in [0, 1]")
    spatial = getattr(model, "action_profile", None) == SPATIAL_ACTOR
    if spatial and any(key.startswith(("point_", "student_landing_")) for key in batch):
        raise ValueError("Spatial actor cannot replay discrete actions or locked landing targets")
    if rl_only:
        forbidden = {"teacher", "teacher_risk", "adaptive_distill", "precision_focus", "foothold_delta",
                     "landing_error_world", "candidate_goal"}
        if (not ppo or not ppo.weight or ppo.epochs != 1 or not ppo.target_kl or "issued_mean" not in batch
                or delta_weight or precision_distill or dagger_mse or imitation_scale or forbidden & batch.keys()
                or not ({"ppo_lane", "explore_lane"} & batch.keys())):
            raise ValueError("Standalone RL requires guarded PPO without any teacher targets")
        locked = bool(getattr(getattr(model, "candidates", None), "state_size", 0))
        locked = locked and not getattr(model.candidates, "ablate", False)
        if locked != ("issued_point_logprobs" in batch) or (spatial or locked) != ("ppo_lane" in batch):
            raise ValueError("RL likelihood does not match this student's action space")
    elif imitation_scale < 1.:
        joint_ppo = (ppo is not None and ppo.weight and precision_distill and "ppo_lane" in batch
                     and "adaptive_distill" in batch)
        own = "student_landing_valid" in batch and "student_landing_error_world" in batch
        if not joint_ppo or not (spatial or own):
            raise ValueError("Fading imitation requires joint PPO and the matching landing objective")
    adaptive = "adaptive_distill" in batch
    if adaptive and (batch["adaptive_distill"].shape != shape or batch["adaptive_distill"].dtype != torch.bool):
        raise ValueError("Expected a boolean adaptive_distill mask per time and lane")
    if adaptive and ("measured_q" not in batch or batch["measured_q"].shape != (*shape, 12)):
        raise ValueError("Expected measured_q[T,N,12] post-step angles for adaptive distillation")
    if dagger_mse and (adaptive or heads is not None or ppo is not None or delta_weight or swing_weight != 1.
                       or precision_distill or "precision_focus" in batch or getattr(model, "plan_action", None) is not None):
        raise ValueError("Student-only Mix requires uniform action MSE without extra actor objectives or plan correction")
    if precision_distill and ppo is not None and "ppo_lane" not in batch:
        raise ValueError("Precision distillation is supervised only")
    if "swing" in batch or swing_weight != 1. or precision_distill or adaptive:
        if ("swing" not in batch or batch["swing"].dtype != torch.bool
                or batch["swing"].shape != (*shape, 4)):
            raise ValueError("Expected a boolean swing mask per time, lane and leg")
    if (len(shape) != 2 or shape[1] != len(initial) or batch["valid"].dtype != torch.bool
            or batch["done"].shape != shape or batch["done"].dtype != torch.bool
            or (not rl_only and batch["teacher"].shape != (*shape, 12)) or batch["motion"].shape != (*shape, 3)):
        raise ValueError("Expected valid[T,N] bool, teacher[T,N,12] and motion[T,N,3]")
    if ppo is not None and not ppo.weight:
        ppo = None
    predict = getattr(model, "future_risk", None) is not None
    if early_warning and (getattr(model, "action_profile", None) != SPATIAL_ACTOR
                          or not predict or model.future_risk.windows is None):
        raise ValueError("Early warning requires K and its nested risk forecasts")
    if "takeover" in batch or ppo is not None or dagger_mse or adaptive or predict:
        if "takeover" not in batch or batch["takeover"].shape != shape or batch["takeover"].dtype != torch.bool:
            raise ValueError("Expected a boolean takeover mask per time and lane")
    optimizer.zero_grad(set_to_none=True)
    # One device-to-host copy for all recurrent boundaries and frame counts.
    flags = {key: batch[key] for key in ("fresh", "done", "valid")}
    if delta_weight or adaptive:
        pair = batch["valid"][1:] & batch["valid"][:-1] & ~batch["done"][:-1]
        if "takeover" in batch:
            pair &= batch["takeover"][1:] == batch["takeover"][:-1]
        if delta_weight:
            batch = dict(batch, delta_pair=pair)
            flags["pair"] = F.pad(pair, (0, 0, 1, 0))
    if ppo is not None or predict:
        student = batch["valid"] & ~batch["takeover"]
        if ppo is not None:
            flags["autonomous"] = distill_ppo.policy_mask(batch)
    if "empty_course" in batch:
        if not rl_only or "v5_allowed" in batch or "traj_target" in batch:
            raise ValueError("Conflicting empty-course risk supervision")
        student_risk = torch.zeros_like(student)
    else:
        student_risk = student if predict else None
    if predict:
        from .future_risk import future_labels
        if "leg_toy_peak_n" not in batch:
            raise ValueError("Risk forecast needs per-leg toy peaks")
        # A mixed lane can contain teacher demonstrations. Discard all windows
        # touching one, even if the student already struck a toy earlier.
        if model.future_risk.windows is not None:
            from .risk_windows import STEPS
            targets, masks = future_labels(batch["leg_toy_peak_n"], student_risk, batch["done"], steps=STEPS)
            batch = dict(batch, wide_y=targets, wide_valid=masks)
            for tick, mask in zip(STEPS, masks.unbind(-1)):
                flags[f"windows_{tick}"] = mask
            labels, complete = targets[:, :, 2], masks[:, :, 2]
        else:
            labels, complete = future_labels(batch["leg_toy_peak_n"], student, batch["done"])
        batch = dict(batch, future_y=labels, future_valid=complete)
        if getattr(model, "profile", None) == "m":
            from .legacy_m import NEAR
            # Match the original conditional timing loss: both targets must have
            # a complete six-tick window, clipped at true episode boundaries.
            batch["near_y"], _ = future_labels(batch["leg_toy_peak_n"], student, batch["done"], steps=(NEAR,))
        flags["windows"] = complete
    if action_risk is not None:
        if not (motion_k and stable_k and predict and ppo and heads is not None):
            raise ValueError("Action Risk requires a guarded K-Motion rollout with memory readout")
        from .action_risk import tracking_masks
        fit_role = student & ~batch["ppo_lane"] if action_risk.pretrain else flags["autonomous"]
        if action_risk.multistep:
            from .multi_action import complete_fit
            complete = complete_fit(batch, fit_role)
        ceiling = action_risk.evidence["tracking_p99_rad"] if action_risk.active else None
        batch = dict(batch, **tracking_masks(model, batch, complete & fit_role,
                                             student & ~batch["ppo_lane"], ceiling))
        flags.update(action_fit=batch["action_fit"], action_guide=batch["action_guide"])
    preferences = "pref_gap" in batch
    if preferences:
        if (not rl_only or action_risk is not None or not motion_k or not model.risk_field.trajectory_footholds
                or any(p.requires_grad for p in model.risk_field.parameters())):
            raise ValueError("Preferences require a frozen trajectory predictor in standalone RL")
        flags["action_guide"] = batch["action_guide"]
    if dagger_mse or rl_only:
        flags["takeover"] = batch["takeover"]
    host_flags = dict(zip(flags, torch.stack(list(flags.values())).cpu().numpy()))
    fresh, done, valid = (host_flags[k] for k in ("fresh", "done", "valid"))
    if (dagger_mse or rl_only) and (host_flags["takeover"] & valid).any():
        raise ValueError("Student-only Mix cannot train on teacher-controlled samples")
    samples = int(valid.sum())
    windows = int(host_flags["windows"].sum()) if predict else 0
    normalizer = samples
    frame_count = int((fresh & valid).sum())
    frame_scale = samples / max(frame_count, 1)
    sync_v5 = team is not None and rl_only and ("empty_course" in batch or "v5_allowed" in batch)
    if sync_distill or sync_v5:
        # Local losses are means over each shard. Weight them by valid rows
        # before averaging gradients. PPO has its own exploration denominator.
        packet = [samples, int(host_flags["autonomous"].sum())]
        if sync_v5:
            packet.extend([frame_count, *(int(host_flags[f"windows_{tick}"].sum()) for tick in STEPS)])
        workers = team.gather(packet)
        if any(not row[0] for row in workers):
            raise ValueError("A worker has no valid data")
        if len({row[1] > 0 for row in workers}) != 1:
            raise ValueError("Workers disagree on PPO sample availability")
        total_valid = sum(row[0] for row in workers)
        normalizer = total_valid / team.size
        if sync_v5:
            frame_scale = total_valid / max(1, sum(row[2] for row in workers))
    if team is not None and not samples:
        raise ValueError("An RL worker has no valid data")
    if not samples:
        return dict(valid_samples=0, student_updates=0)
    if "v5_allowed" in batch and team is not None and not sync_v5:
        from .foot_rank import rank_scales
        batch = dict(batch, traj_rank_scale=rank_scales(batch, normalizer, team))
    future_scale = samples / windows if windows else 0.
    window_scale = None
    window_counts = {}
    if predict and model.future_risk.windows is not None:
        counts = [int(host_flags[f"windows_{tick}"].sum()) for tick in STEPS]
        window_counts = {f"future_{tick * 20}ms_samples": 4 * n for tick, n in zip(STEPS, counts)}
        base = samples
        if sync_v5:
            base = total_valid
            counts = [sum(col) for col in zip(*(row[3:] for row in workers))]
            complete_count = counts[STEPS.index(6)]
            future_scale = base / complete_count if complete_count else 0.
        if any(counts):
            window_scale = initial.new_tensor([base / n if n else 0. for n in counts], dtype=torch.float32)
    if motion_k and (not stable_k or not hasattr(model.spatial_actor, "motion")):
        raise ValueError("K-Motion update requires the motion actor and KL guard")
    if stable_k:
        from .lead_warning import clean_weights
        if (not predict or not early_warning or getattr(model, "action_profile", None) != SPATIAL_ACTOR
                or not ppo or ppo.epochs != 1 or ppo.target_kl <= 0. or "issued_mean" not in batch):
            raise ValueError("Stable K requires saved joint means, one PPO epoch and clean warning windows")
        deterministic = student & ~batch["ppo_lane"]
        batch = dict(batch, lead80_clean=clean_weights(batch["leg_toy_peak_n"], deterministic,
                                                     batch["done"], samples))
        if motion_k:
            from .k_motion_forecast import rank_weights
            batch["lead80_rank"] = rank_weights(batch["wide_y"], batch["lead80_clean"], samples, batch["done"])
    if sync_v5 and "v5_allowed" in batch:
        from .v5_parallel import risk_weights
        batch.update(risk_weights(batch, normalizer, team))
    anticipation = {}
    if "issued_onsets" in batch:
        if not (rl_only and early_warning and "ppo_lane" in batch):
            raise ValueError("Extra toy forecasts require teacher-free K with deterministic lanes")
        from . import toy_anticipation
        # Exclude even a partial overlap with sampled control, including across a role change.
        labels, completed = future_labels(batch["leg_toy_peak_n"], student & ~batch["ppo_lane"],
                                          batch["done"], steps=STEPS)
        batch = dict(batch, anticipation_weights=toy_anticipation.weights(labels, completed, samples, team))
        anticipation = toy_anticipation.report(batch["issued_onsets"], labels, completed, batch["done"], team)
    if precision_distill:
        batch = _precision_batch(batch, samples)
    if adaptive:
        from .distill_fk import trajectory_weights
        batch = dict(batch, **trajectory_weights(batch, pair, samples))
    if not rl_only and getattr(model, "candidates", None) is not None:
        from .candidate_labels import candidate_weights
        batch = dict(batch, **candidate_weights(batch, samples))
    pairs = int(host_flags["pair"].sum()) if delta_weight else 0
    autonomous = int(host_flags["autonomous"].sum()) if ppo is not None else 0
    fit_count = int(host_flags["action_fit"].sum()) if action_risk is not None else 0
    guide_count = int(host_flags["action_guide"].sum()) if preferences or (fit_count and action_risk.active) else 0
    guide_scale = samples / guide_count if guide_count else 0.
    guard_count = guide_count
    if preferences and team is not None:
        # Count sparse pairs across ranks. All workers must submit the same
        # number of KL probes, even when one worker has no usable pairs.
        global_count = team.summed(batch["action_guide"].sum()).item()
        guide_scale = team.size * samples / max(global_count, 1)
        guard_count = max(1, guide_count) if global_count else 0
    if fit_count:
        from .action_risk import tail_weights
        high, weights = tail_weights(batch["action_gap"], batch["action_fit"], fit_count)
        batch.update(action_high_gap=high, action_fit_weights=weights)
    if rl_only and not autonomous:
        raise ValueError("RL batch contains no on-policy student actions")
    if autonomous:
        batch = dict(batch, **distill_ppo.prepare(model, batch, autonomous, ppo, team=team))
    ppo_factor = team.ppo_factor if team is not None and autonomous else 1.
    if (sync_distill or sync_v5) and autonomous:
        ppo_factor = ppo_factor * (normalizer / samples)
    # Validation and preference construction consume these before replay.
    consumed = {"bootstrap", "issued_lead80", "issued_alarms", "issued_onsets",
                "traj_forecast", "traj_first", "traj_other_peak"}
    data = {k: v.detach() for k, v in batch.items() if k not in consumed}
    arrivals = fresh.sum(0)
    if "depth_frames" in batch and len(batch["depth_frames"]) < max(1, int(arrivals.max())):
        raise ValueError("ToF buffer does not contain every fresh frame")
    # Normalize each loss over the whole rollout, independently of splits
    # and of asynchronous camera arrival counts.
    chunks = []
    usable = valid.any(axis=0)
    for start in range(0, len(initial), batch_envs):
        rows = slice(start, start + batch_envs)
        if not usable[rows].any():
            continue
        # A quarantined lane may have corrupt sensor or memory tensors.
        # Drop it before the network: zero times NaN can poison a weight gradient.
        host = rows
        if not usable[rows].all():
            host = start + np.flatnonzero(usable[rows])
            rows = torch.as_tensor(host, device=initial.device)
        frames = max(1, int(arrivals[host].max()))
        if initial.is_cuda and packed_odometry:
            cuts = make_replay_plan(done[:, host], initial.device)
        else:
            cuts = (np.flatnonzero(done[:-1, host].any(axis=1)) + 1).tolist()
        chunks.append((rows, frames, cuts))

    # Alarms and observed peaks are frozen rollout data. Count once across
    # all lanes. Quarantined lanes cannot contribute because valid is false.
    warnings = {}
    if window_scale is not None and "issued_alarms" in batch:
        from .risk_windows import warning_counts
        counts = warning_counts(batch["issued_alarms"], batch["leg_toy_peak_n"],
                                student, batch["done"], batch["wide_y"], batch["wide_valid"]).sum(-1)
        for ms, row in zip((120, 200), counts):
            for key, count in zip(("onsets", "detected", "quiet", "false"), row):
                warnings[f"warn80_{ms}_{key}"] = count

    guard = {}
    probe, diagnostics = None, {}
    if audit_history and getattr(model, "action_profile", None) == SPATIAL_ACTOR and "ppo_lane" in data:
        from .k_motion_effect import action_effects
        # Before stable K, only the deterministic lanes stored an unperturbed action.
        reference = data["issued_mean"] if "issued_mean" in data else data["action"]
        diagnostics = action_effects(model, initial, _replay_inputs(model, data), student & ~data["ppo_lane"],
                                     data["leg_toy_peak_n"], reference, field_targets=None if model.risk_field.sole else data.get("field_target_frames"))
    if motion_k and audit_history:
        from .k_motion import RiskGradientProbe
        probe = RiskGradientProbe(model)
    applied = 0
    stopped = False
    for _ in range(ppo.epochs if autonomous else 1):
        optimizer.zero_grad(set_to_none=True)
        totals = None
        for rows, frames, cuts in chunks:
            chunk = {key: value[:, rows] for key, value in data.items()}
            loss, metrics = _loss_sums(
                model, initial[rows], chunk, frames, cuts, heads, frame_scale, swing_weight,
                delta_weight=delta_weight, delta_scale=samples / max(pairs, 1),
                ppo=ppo if autonomous else None, ppo_scale=samples / max(autonomous, 1),
                ppo_factor=ppo_factor,
                dagger_mse=dagger_mse, future_scale=future_scale,
                window_scale=window_scale, imitation_scale=imitation_scale, early_warning=early_warning,
                probe=probe, action_risk=action_risk, fit_scale=samples / fit_count if fit_count else 0.,
                guide_scale=guide_scale)
            (loss / normalizer).backward()
            names, values = _pack_metrics(metrics)
            if totals is None:
                keys, totals = names, values
            else:
                if names != keys:
                    raise RuntimeError("Replay chunks returned inconsistent metric keys")
                totals.add_(values)
        if probe is not None:
            diagnostics.update(probe.report())
            probe = None  # release gradient buffers before cloning Adam state
        stats = dict(zip(keys, totals.unbind()))
        stats.update(warnings)
        if team is not None:
            team.gradients(optimizer)
        result = _checked_gradients(optimizer, stats, ppo.max_grad_norm if autonomous else 1.)
        if (stable_k or rl_only) and autonomous:
            from .k_guard import guarded_step, measure
            # The rollout policy must reproduce itself *before* learning.
            before = max(result["ppo_exact_kl_before"], result.get("action_risk_greedy_kl_before", 0.)) / samples
            approx = result["ppo_approx_kl"] / samples
            if sync_distill or sync_v5:
                before, approx = team.maximum(before, approx)
            if before > min(1.e-4, .01 * ppo.target_kl) or approx > 1.e-4:
                raise RuntimeError(f"K rollout/replay mismatch before Adam (exact KL {before:g})")
            audit = None
            if motion_k and audit_history:
                from .k_motion_replay import prepare_audit
                audit = prepare_audit(model, initial, data, ppo.std)
                if guide_count:
                    greedy = batch["action_guide"]
                    rebuilt = prepare_audit(model, initial, dict(data, ppo_mask=greedy), ppo.std)
                    ppo_audit = audit

                    def audit():
                        first, second = ppo_audit(), rebuilt()
                        return max(first, second) if math.isfinite(second) else second

            def measure_proposal():
                proposal = measure(model, initial, data, chunks, autonomous, ppo, _check_mean, guided=guard_count)
                if sync_v5:
                    diagnostics["local_ppo_exact_kl_after"] = proposal[0]
                    diagnostics["local_ppo_approx_kl"] = proposal[1]
                return team.maximum(*proposal) if team is not None else proposal

            if team is not None and audit is not None:
                local_audit = audit

                def audit():
                    return team.maximum(local_audit())[0]

            guard = guarded_step(optimizer, measure_proposal, ppo.target_kl, retries=6 if motion_k else 3,
                                 motion_k=motion_k, audit=audit)
            result["ppo_approx_kl_before"] = result.pop("ppo_approx_kl")
            result["ppo_clip_fraction_before"] = result.pop("ppo_clip_fraction")
        elif autonomous and ppo.target_kl and result["ppo_approx_kl"] / samples > ppo.target_kl:
            optimizer.zero_grad(set_to_none=True)
            stopped = True
            break
        else:
            optimizer.step()
        applied += 1

    norm = result.pop("grad_norm")
    extra = dict(guard, **diagnostics)
    if sync_v5 and "v5_allowed" in batch:
        from .v5_parallel import risk_report
        extra["global_risk"] = risk_report(result, team, samples, total_valid, window_counts)
    if preferences:
        extra.update(trajectory_guided_samples=guide_count,
                     trajectory_global_guided_samples=global_count if team is not None else guide_count)
    if action_risk is not None:
        extra.update(action_risk_samples=fit_count, action_risk_guided_samples=guide_count)
        any_fit = fit_count
        if team is not None:
            any_fit = team.maximum(fit_count)[0]
            if any_fit:
                team.gradients(action_risk.optimizer)
        if any_fit:
            extra["action_risk_grad_norm"] = action_risk.step()
        if fit_count:
            n = extra["action_risk_high_gap_samples"] = int(result.pop("action_high_n"))
            for metric in ("brier", "rate", "pred"):
                value = result.pop("action_high_" + metric)
                if n:
                    extra["action_risk_high_gap_" + metric] = value / n
        if action_risk.multistep:
            extra["multi_pretrain_samples"] = fit_count if action_risk.pretrain else 0
            if action_risk.pretrain:
                extra["action_risk_samples"] = 0
            elif fit_count:
                n = extra["multi_contrast_samples"] = int(result.pop("multi_contrast_count"))
                for key in ("base_gain", "mirror_gain", "response_abs", "leg_mirror_gain"):
                    total = result.pop("multi_contrast_" + key)
                    if n:
                        extra["multi_" + key] = total / n
        if action_risk.active:
            extra["action_risk_tracking_p99_rad"] = action_risk.evidence["tracking_p99_rad"]
    if motion_k:
        from .lead_warning import MOTION_QUIET_WEIGHT
        extra.update(lead80_quiet_weight=MOTION_QUIET_WEIGHT, lead80_rank_version=2)
        extra["ppo_history_audited"] = "ppo_rebuilt_kl_after" in guard
        if "risk_head_grad_norm" in result:
            extra["risk_head_grad_norm"] = result.pop("risk_head_grad_norm")
    extra.update(anticipation)
    if predict and "issued_lead80" in batch and "empty_course" not in batch:
        from .lead_warning import report
        deterministic = student & ~batch["ppo_lane"] if "ppo_lane" in batch else student
        extra.update(report(batch["issued_lead80"], batch["leg_toy_peak_n"], deterministic, batch["done"]))
    from .trajectory_risk import HEADS as TRAJECTORY_HEADS
    trajectory_keys = ["traj_" + head + "_" for head in TRAJECTORY_HEADS]
    for prefix in ("sole_field_", "fork_sole_", "fork_leg_", *trajectory_keys,
                   *(k + "height_" for k in trajectory_keys)):
        if prefix + "pairs" in result:
            fork_pairs = extra[prefix + "pairs"] = int(result.pop(prefix + "pairs"))
            correct = result.pop(prefix + "correct")
            if fork_pairs:
                extra[prefix + "concordance"] = correct / fork_pairs
        if prefix + "count" in result:
            n = extra[prefix + "count"] = int(result.pop(prefix + "count"))
            if not n:
                for name in ("loss", "brier", "actual", "pred"):
                    result.pop(prefix + name)
    if "v5_veto_pairs" in result:
        from .foot_rank import FEET
        extra["v5_veto_pairs"] = int(result.pop("v5_veto_pairs"))
        for foot in FEET:
            prefix = f"v5_{foot}_"
            count = extra[prefix + "pairs"] = int(result.pop(prefix + "pairs"))
            wins = extra[prefix + "correct"] = result.pop(prefix + "correct")
            if count:
                extra[prefix + "concordance"] = wins / count
    if "risk_write_count" in result:
        n = extra["risk_write_count"] = int(result.pop("risk_write_count"))
        extra["risk_write_rms"] = math.sqrt(result.pop("risk_write_power") / max(1, n))
    if precision_distill:
        extra["precontact_steps"] = int(result.pop("precontact_count"))
        extra["prehard_steps"] = int(result.pop("prehard_count"))
        count = int(result.pop("fk_count"))
        extra["fk_xy_error_cm"] = result.pop("fk_xy_sum_cm") / count
        extra["fk_z_error_cm"] = result.pop("fk_z_sum_cm") / count
        for key, n, metric in (
            ("fk_swing_xy_sum_cm", result.pop("fk_swing_count"), "fk_swing_xy_error_cm"),
            ("fk_pre_xy_sum_cm", result.pop("fk_pre_count"), "fk_pre_xy_error_cm"),
            ("precontact_error", extra["precontact_steps"], "precontact_joint_mae_rad"),
        ):
            value = result.pop(key)
            if n:
                extra[metric] = value / n
    if adaptive:
        if "landing_observed_count" in result:
            count = extra["landing_observed_count"] = int(result.pop("landing_observed_count"))
            expected = extra["landing_expected_count"] = int(result.pop("landing_expected_count"))
            extra["landing_unsafe_count"] = int(result.pop("landing_unsafe_count"))
            if expected:
                extra["landing_coverage"] = count / expected
            miss = result.pop("landing_observed_sum_cm")
            if count:
                extra["landing_observed_error_cm"] = miss / count
        swing = int(result.pop("fk_swing_xyz_count"))
        edges = extra["fk_touchdown_count"] = int(result.pop("fk_touchdown_count"))
        measured = extra["fk_measured_count"] = int(result.pop("fk_measured_count"))
        for key, n, metric in (
            ("fk_swing_xyz_sum_cm", swing, "fk_swing_xyz_error_cm"),
            ("fk_measured_sum_cm", measured, "fk_measured_xy_error_cm"),
            ("fk_touchdown_xy_sum_cm", edges, "fk_touchdown_xy_error_cm"),
            ("fk_touchdown_vz_sum_mps", edges, "fk_touchdown_vz_mae_mps"),
        ):
            value = result.pop(key)
            if n:
                extra[metric] = value / n
    if delta_weight:
        extra["delta_pairs"] = pairs
    if ppo is not None:
        extra.update(ppo_samples=autonomous, ppo_epochs=applied if autonomous else 0, ppo_kl_stop=stopped)
    for name in ("swing", "stance", "teacher", "student"):
        if name + "_count" in result:
            count = int(result.pop(name + "_count"))
            error = result.pop(name + "_error")
            if count:
                extra[name + "_mae_rad"] = error / count
    if "plan_locked_count" in result:
        count = int(result.pop("plan_locked_count"))
        error = result.pop("plan_locked_error_cm")
        extra["plan_locked_labels"] = count
        if count:
            extra["plan_locked_error_cm"] = error / count
    for key, metrics in (
        ("candidate_count", (("candidate_safe_count", "candidate_top1_safe_rate"),
                             ("foot_query_count", "foot_query_coverage"))),
        ("candidate_plan_count", (("candidate_error_cm", "candidate_plan_error_cm"),)),
        ("candidate_lift_count", (("candidate_available_count", "candidate_lift_coverage"),)),
        ("liftoff_count", (("liftoff_plan_sum_cm", "liftoff_plan_error_cm"),)),
    ):
        if key in result:
            count = extra[key] = int(result.pop(key))
            for name, metric in metrics:
                value = result.pop(name)
                if count:
                    extra[metric] = value / count
    if "candidate_lift_coverage" in extra:
        extra["foot_query_coverage"] = extra["candidate_lift_coverage"]
    if "foothold_count" in result:
        count = int(result.pop("foothold_count"))
        error = result.pop("foothold_error_cm")
        extra["foothold_labels"] = count
        if count:
            extra["foothold_plan_error_cm"] = error / count
    if "raised_cells" in result:
        cells = int(result.pop("raised_cells"))
        error = result.pop("raised_error_cm")
        extra.update(terrain_frames=frame_count, terrain_raised_cells=cells)
        if cells:
            extra["terrain_raised_mae_cm"] = error / cells
    if "empty_course" in batch:
        extra.update(traj_sole_count=0, traj_leg_count=0, traj_hard_count=0, sole_field_count=0,
                     v5_veto_pairs=0, **{f"v5_{foot}_pairs": 0 for foot in ("fl", "fr", "rl", "rr")})
    if predict:
        extra["future_risk_samples"] = 4 * windows
        extra.update(window_counts)
        for ms in (120, 200):
            prefix = f"warn80_{ms}_"
            if prefix + "onsets" in result:
                for key in ("onsets", "detected", "quiet", "false"):
                    extra[prefix + key] = int(result.pop(prefix + key))
                for metric, num, den in (("recall", "detected", "onsets"), ("fpr", "false", "quiet")):
                    if extra[prefix + den]:
                        extra[prefix + metric] = extra[prefix + num] / extra[prefix + den]
    result = {name: value / samples for name, value in result.items()}
    hard_rate = result.get("future_hard_rate", 0.)
    if 0. < hard_rate < 1.:
        result["future_hard_bss"] = 1. - result["future_hard_brier"] / (hard_rate * (1. - hard_rate))
    if "risk_bce" in result:
        result["risk_teacher_fraction"] = heads.teacher_fraction if "teacher_risk" in batch else 0.
    if "mse" in result:
        extra["joint_rmse_rad"] = math.sqrt(result.pop("mse"))
    return dict(result, **extra, grad_norm=norm,
                valid_samples=samples, student_updates=applied)


def _checked_gradients(optimizer, stats, max_norm):
    # Separate optimizer groups keep supervised odometry from rescaling the
    # action gradient. Check all groups and metrics before advancing Adam.
    norms = []
    for group in optimizer.param_groups:
        params = [p for p in group["params"] if p.grad is not None]
        if params:
            norms.append(torch.nn.utils.clip_grad_norm_(params, max_norm))
            if group.get("k_role") == "risk":
                stats["risk_head_grad_norm"] = norms[-1]
    stats["grad_norm"] = torch.stack(norms).norm()
    values = torch.stack(list(stats.values())).cpu().tolist()
    if not all(math.isfinite(x) for x in values):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Non-finite student loss, angle error or gradient")
    return dict(zip(stats, values))
