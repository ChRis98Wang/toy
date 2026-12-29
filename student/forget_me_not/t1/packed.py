"""Batched recurrent replay for T1, following the upstream JAX _sequence_selection.

The rollout still uses the online actor and records slot replacements. During
PPO those choices are frozen. This permits a causal, parallel attention pass
over new camera frames, projecting each old key/value just once per layer.
"""
from typing import NamedTuple

import numpy as np
import torch

from .spatial_actor import WINDOW_WIDTH
from .sync_read import HISTORY, exposure_poses

from forget_me_not.algorithms.modules.memory_backbones.forget_me_not_memory import (
    age_rel_features_torch, pose_features_torch,
)


class OdometryPlan(NamedTuple):
    """A permutation of all ticks, never padding or joining across episode boundaries."""
    order: torch.Tensor
    inverse: torch.Tensor
    initial: torch.Tensor
    sizes: torch.Tensor


def make_replay_plan(done, device):
    """Plan one packed GRU call per lane chunk from the host flags already available.

    A stop in lane A should not force the GRU to restart all unrelated lanes.
    Only a fragment beginning at t=0 inherits the incoming hidden state. Every
    fragment has two parallel views (normal, mirrored) with equal length.
    """
    ticks, lanes = done.shape
    lane_ids, end_ticks = np.nonzero(done[:-1].T)
    cuts = np.unique(end_ticks) + 1
    if len(cuts) < 4:
        return cuts.tolist()  # few resets: avoid permutations and use the dense fast path

    # Flat lane-major fragment boundaries. Last-tick terminals have no successor.
    bounds = np.sort(np.concatenate((np.arange(lanes + 1) * ticks, lane_ids * ticks + end_ticks + 1)))
    lengths = np.diff(bounds)
    perm = np.argsort(-lengths, kind="stable")
    col, start = np.divmod(bounds[perm], ticks)
    elapsed = np.arange(lengths.max())[:, None]
    alive = elapsed < lengths[perm]
    rows = ((start + elapsed) * (2 * lanes) + col)[alive]
    order = np.stack((rows, rows + lanes), axis=-1).ravel()
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    # Final index points to the zero initial state, including for both mirrored views.
    initial = np.stack((col, col + lanes), axis=-1)
    initial[start > 0] = 2 * lanes
    # Upload the three index arrays together. torch.gru requires CPU batch_sizes.
    indices = np.concatenate((order, inverse, initial.ravel())).astype(np.int64, copy=False)
    args = torch.from_numpy(indices).to(device, non_blocking=True).split((order.size, order.size, initial.size))
    return OdometryPlan(*args, torch.from_numpy(2 * alive.sum(axis=1, dtype=np.int64)))


def _odometry_gru(x, h, weights, plan, training):
    zeros = h.new_zeros(1, h.size(-1))
    hx = torch.cat((h, zeros)).index_select(0, plan.initial)[None]
    packed = x.flatten(0, 1).index_select(0, plan.order)
    output, _ = torch.gru(packed, plan.sizes, hx, weights, True, 1, 0., training, False)
    return output.index_select(0, plan.inverse).view(*x.shape[:2], -1)


def odometer_steps(a, p, init_odo, done, cuts=None):
    """Return predicted local [dx, dy, dyaw] for [time, env, 44] scaled observations.

    The T1 action head masks the integrated pose. Replay needs only increments,
    with the first increment after each reset zero. Keep gradients within each
    episode, sharing the actor's existing GRU weights between the two views.
    """
    width = a.odometer_hidden_dim
    h = torch.cat(init_odo[:, :2*width].chunk(2, -1), dim=0)
    # Batch both reflections and all control ticks for the input projections.
    x = a.odo_encoder(torch.cat((p, a.mirror_observation(p)), dim=1))
    keep = (~done[:-1]).unsqueeze(-1)
    # The upstream gate order is PyTorch's reset/update/candidate. Share the
    # original parameters so checkpoints and optimizer state are unchanged.
    # Only the candidate has a recurrent bias. Fused GRU calls span all ticks
    # between resets. At a boundary reset only the environments that ended.
    recurrent_bias = torch.nn.functional.pad(a.odo_gru_candidate_bias, (2 * width, 0))
    weights = [a.odo_gru_input.weight, a.odo_gru_recurrent.weight,
               a.odo_gru_input.bias, recurrent_bias]
    if cuts is None:
        cuts = (np.flatnonzero(done[:-1].cpu().numpy().any(axis=1)) + 1).tolist()
    if isinstance(cuts, OdometryPlan):
        hidden = _odometry_gru(x, h, weights, cuts, a.training)
    else:
        keep_both = torch.cat((keep, keep), dim=1)
        h = h[None]
        trajectory = []
        start = 0
        for stop in (*cuts, len(p)):
            if start:
                h = h * keep_both[start - 1]
            output, h = torch.gru(x[start:stop], h, weights, True, 1, 0., a.training, False, False)
            trajectory.append(output)
            start = stop

        hidden = trajectory[0] if len(trajectory) == 1 else torch.cat(trajectory)
    raw = a.odometer_increment_scale * a.odo_head(hidden)[..., :3]
    # Scalars avoid Python-tuple-to-device transfers inside the recurrent loop.
    dx, dy, yaw = (b * torch.tanh(v / b) for v, b in zip(raw.unbind(-1), a.odometer_step_bounds[:3]))
    x, mx = dx.chunk(2, 1)
    y, my = dy.chunk(2, 1)
    z, mz = yaw.chunk(2, 1)
    started = torch.cat((init_odo[None, :, -1:], keep), dim=0)
    return started * (0.5 * torch.stack((x + mx, y - my, z - mz), dim=-1))


def integrated_steps(step, done):
    """Exclusive reset at done, matching a running SE(2) sum inclusive of this tick."""
    t = torch.arange(len(done), device=done.device)[:, None]
    # For tick i subtract the prefix ending at the most recent done strictly before i.
    stop = torch.where(done, t + 1, 0).cummax(0).values
    origin = torch.cat((torch.zeros_like(stop[:1]), stop[:-1]))

    def segmented_sum(x):
        prefix = x.cumsum(0)
        baseline = torch.cat((torch.zeros_like(prefix[:1]), prefix))
        return prefix - baseline.gather(0, origin)

    dx, dy, yaw = step.unbind(-1)
    heading = segmented_sum(yaw)
    c, s = (heading - yaw).cos(), (heading - yaw).sin()
    return torch.stack((segmented_sum(c*dx - s*dy), segmented_sum(s*dx + c*dy), heading), -1)


def _metadata(a, mem, flags, frame_t, valid, episode, choices, motion, optical=None):
    """All camera queries see exactly the keys retained before their own update."""
    count, frames = frame_t.shape
    size, long = a.memory_length, a.long_term_length
    dev = mem.device
    j = torch.arange(frames, device=dev)[None, :]
    keys = torch.arange(size + frames, device=dev)
    rows = torch.arange(count, device=dev)[:, None]
    ep = episode[frame_t, rows]
    key_ep = torch.cat((ep.new_zeros((count, size)), ep), 1)
    key_ok = torch.cat((flags > .5, valid), 1)
    # Query j sees the preceding 40 plus itself. Its selection can replace
    # a long-term slot with key long+j, but only *after* this query.
    recent = (keys >= long + j[..., None]) & (keys <= size + j[..., None])
    initial = keys[:long].expand(count, 1, long)
    replace = choices[frame_t, rows] & valid[..., None]
    writes = torch.where(replace, long + j[..., None], -1)
    slots = torch.cat((initial, writes[:, :-1]), 1).cummax(1).values
    visible = recent.expand(count, -1, -1).scatter(2, slots, True)
    visible = visible & (ep[..., None] == key_ep[:, None]) & key_ok[:, None]

    # All keys left over from previous episodes are masked. A shared clock
    # offset per new episode cancels in pairwise ages, including after reset.
    _, n, tau, _ = a._split_selection(mem)
    query_number = n.round().long()[:, None] + 1 + j
    key_number = torch.cat((tau.round().long(), query_number), 1)
    age = (query_number[..., None] - key_number[:, None]).clamp_min(0)

    query_pose = motion[frame_t, rows]
    key_pose = torch.cat((a._split_pose(mem).transpose(1, 2),
                          query_pose if optical is None else optical), 1)
    x, y, yaw = (key_pose[:, None] - query_pose[:, :, None]).unbind(-1)
    angle = query_pose[..., 2:3]
    c, s = angle.cos(), angle.sin()
    poses = pose_features_torch(c*x + s*y, c*y - s*x, yaw, a.pose_tag)
    return age, visible, poses


def packed_replay(model, initial, batch, frames=None, cuts=None, *, return_memory=False, action_only=False, motor_trace=None):
    """Replay all new tokens and optional control-rate reads without future keys."""
    a = model.actor
    if not (a.odometer_policy_input and a.odometer_mirror and a.odometer_head_mask and a.age_rel and
            a.selection == "attention_score" and a.pose_code == "logit+read" and not a.age_head):
        raise ValueError("Packed T1 replay requires the T1 actor with pose tags and attention-score selection")
    bias_cache = model._bias_state(initial)
    candidate_lock = model._candidate_state(initial)
    risk_history = model._risk_history(initial)
    initial, lock = model._split_action_state(initial)
    foot = getattr(model, "foot_memory", None)
    if foot is not None and "foot_read" not in batch:
        raise ValueError("ToF memory replay requires the causal read saved during rollout")
    reader = getattr(model, "sync_reader", None)
    if reader is not None:
        initial, history = initial.detach().split((a.state_dim + model.depth_dim, HISTORY * 3), -1)
        history = history.view(-1, HISTORY, 3)
    memory, odo, vision = initial.detach().split(
        (a.state_dim - a.odometer_side_state_dim, a.odometer_side_state_dim, model.depth_dim), -1)
    cache, flags, held, _ = a._unpack(memory[None])
    fresh, done = batch["fresh"], batch["done"]
    steps, count = fresh.shape
    p = batch["proprio"] * model.scale
    increment = odometer_steps(a, p, odo, done, cuts)

    # Use real arrivals. Resets may give extra frames midway through a rollout.
    index = fresh.long().cumsum(0)
    if frames is None:
        frames = len(batch["depth_frames"]) if "depth_frames" in batch else max(1, int(index[-1].max()))
    times = torch.arange(steps, device=p.device)[:, None]
    ordered = torch.where(fresh, times, steps).T.sort(1).values[:, :frames]
    valid = ordered < steps
    frame_t = ordered.clamp_max(steps - 1)
    b = torch.arange(count, device=p.device)
    episode = done.long().cumsum(0) - done.long()
    frame_ep = episode[frame_t, b[:, None]]
    last_ep = torch.cat((frame_ep.new_zeros(count, 1), frame_ep), 1)[b, index]
    reuse = (episode == last_ep)[..., None]

    def hold(start, values):
        return torch.cat((start[:, None], values), 1)[b, index] * reuse

    if "depth_frames" in batch:
        image = batch["depth_frames"][:frames].transpose(0, 1)
    else:
        image = batch["depth"][frame_t, b[:, None]]
    image = image.flatten(2)
    latent = a.observation_encoders["actor_obs_camera_depth"](model.encode_depth(image))
    # Keep the sensor packet independent of the CNN graph. Slicing it out of
    # features for the risk decoder would materialize zero CNN gradients even
    # when the temporal forecast is isolated completely.
    sensors = torch.cat((p, model.encode_command(batch["command"])), -1)
    features = torch.cat((sensors, hold(vision, latent)), -1)
    tokens = a.memory_encoder(features[frame_t, b[:, None]])
    write = None
    if model.replay_forecasts:
        # Reuse the issued forecast, never a prediction from updated weights.
        prior = batch.get("risk_write_frames")
        if (prior is None or prior.ndim != 3 or prior.shape[0] < frames
                or prior.shape[1:] != (count, WINDOW_WIDTH)):
            raise ValueError("Delayed K actors need recorded risk_write_frames [frames, lanes, 32]")
        prior = prior[:frames].detach().transpose(0, 1).masked_fill(~valid[..., None], 0.)
        if risk_history is not None:
            # SyncReader indexes this stream with the exact same lane, slot
            # and episode mask as the last-layer keys. Never touch the token.
            risk_history = torch.cat((risk_history, prior), 1)
        else:
            write = model.risk_token_delta(prior)
            tokens = tokens + write
    h = a.embedding(tokens)
    motion = integrated_steps(increment.detach(), done)
    optical = None
    if reader is not None:
        optical = exposure_poses(history, increment.detach(), batch["depth_age_s"], episode, motion)
        optical = optical[frame_t, b[:, None]]
    age, mask, poses = _metadata(a, memory, flags, frame_t, valid, episode,
                                 batch["choice"], motion, optical)
    codes = a.age_codes(age)
    lifetime = a.learned_age_offset(torch.cat((cache[:, 0], h), 1))
    rel = age_rel_features_torch(age, lifetime[:, None], a.age_rel_seconds, a.recent_length)
    relative = a.relative_table
    for layer, block in enumerate(a.layers):
        if reader is not None and layer == a.num_layers - 1:
            # The online TXL cache contains inputs, not outputs, of this layer.
            new_tokens = h
        h, _ = a._selection_block(
            block, h, cache[:, layer], relative, codes, mask, None,
            pose=(poses, a.pose_proj[layer], a.pose_bias[layer], a.pose_read[layer]),
            rel=(rel, a.age_rel_map[layer]),
        )
    readout = hold(held, a.down_projection(a.final_norm(h)))
    risk_read = None
    if reader is not None:
        read_history = risk_history
        if model.profile == "m":
            _, number, written, _ = a._split_selection(memory)
            read_history = (batch["choice"], number, written)
        readout = reader.replay(readout, sensors, batch["depth_age_s"],
                                cache, flags, a._split_pose(memory).transpose(1, 2), new_tokens,
                                optical, valid, frame_ep, index, episode, motion, read_history)
        if model.profile == "m":
            readout, sole, context, _ = readout
            risk_read = (sole, context)
        elif risk_history is not None:
            readout, risk_read = readout
    if getattr(model.spatial_actor, "map_history", False):
        # Reuse the exact issued sensor summary. Only the map encoder and
        # action layers are replayed on this path, never the past warps.
        risk_read = batch.get("map_read")
        width = model.spatial_actor.map_width
        if risk_read is None or risk_read.shape != (steps, count, width):
            raise ValueError(f"K map memory needs the recorded map_read [steps, lanes, {width}]")
    hidden = a._head_input(readout, a.residual_encoder(features))
    # The T1 head explicitly masks the integrated odometry estimate.
    mean = None
    if model.spatial_actor is None:
        head = torch.cat((hidden, hidden.new_zeros(steps, count, a.odometer_width)), -1)
        mean = a.module(head)
    out = dict(mean=mean, height=a.aux_terrain_prediction,
               velocity=a.aux_odometry_prediction, stationary=a.aux_stationary_logit,
               step=increment, choice=batch["choice"])
    if write is not None:
        power = write.detach().float().square().mean(-1)
        out["risk_write_power"] = power.masked_fill(~valid, 0.).sum()
        out["risk_write_count"] = valid.sum()
    if return_memory or model.plan_action is not None or model.future_risk is not None:
        # K's validated concat suffix already contains normalized FMN.
        memory_features = (hidden[..., -a.memory_dim:] if model.spatial_actor is not None
                           else a._memory_features(readout))
        if return_memory:
            out["memory"] = memory_features
        if model.plan_action is not None:
            if lock is not None:
                delta, xy, held = model.plan_action.replay(
                    memory_features, p, features[..., 44:49], motion[..., 2], lock, done)
                out.update(plan_lock_xy=xy, plan_holding=held)
            else:
                delta = model.plan_action(memory_features, p, features[..., 44:49])
            out["mean"] = out["mean"] + delta / model.joint_scale
            out["plan_residual_rad"] = delta.detach()
    if foot is not None:
        # The spatial cache is analytic and the odometer detached. Replay
        # only the trainable fusion from the sensor-only snapshot at tick t.
        if model.spatial_actor is None:
            delta = foot(batch["foot_read"].detach(), features[..., :49])
            out["mean"] = out["mean"] + delta / model.joint_scale
            out["foot_delta"] = delta.detach()
        if getattr(model, "candidates", None) is not None:
            inputs = (a._memory_features(readout), features[..., :49], batch["foot_read"], increment)
            if candidate_lock is not None:
                selection = centres = None
                if "point_index" in batch:
                    from .foot_memory import touchdown_centres
                    from .mix_i import PointPolicy
                    selection = PointPolicy(replay=batch)
                    # Preserve the rollout's feasible set at the support radius boundary.
                    step = batch["point_step"]
                    centres = touchdown_centres(batch["proprio"], step, model.candidates.frequency)
                    inputs = (*inputs[:3], step)
                logits, scores, index, correction, _ = model.candidates.locked(
                    *inputs, candidate_lock, motion=motion, done=done, field_cost=batch.get("field_cost"),
                    selection=selection, centres=centres)
                if selection is not None:
                    out["point_logp"] = selection.logp
                    if selection.record_distribution:
                        out["point_logprobs"] = selection.logprobs
            else:
                logits, scores, index, correction = model.candidates(*inputs)
            out.update(candidate_logits=logits, candidate_scores=scores, candidate_index=index)
            out["mean"] = out["mean"] + correction / model.joint_scale
        # A single gradient boundary for temporal and spatial risk. The actor
        # keeps its original hidden state, as do the non-risk auxiliary heads.
        fusion = getattr(model.spatial_actor, "motion", None)
        if fusion is not None:
            memory_features = fusion.risk_memory(memory_features)
        if not action_only and getattr(model, "risk_field", None) is not None:
            if "field_grid_frames" not in batch:
                raise ValueError("Risk field replay requires cached fresh field_grid_frames")
            mem_frames = memory_features[frame_t, b[:, None]]
            grid_frames = batch["field_grid_frames"][:frames].transpose(0, 1)
            out["field_logits"] = model.risk_field(grid_frames, mem_frames).transpose(0, 1)
        if model.future_risk is not None:
            out["mean"], result = model._risk_action(
                out["mean"], hidden, memory_features, sensors,
                batch["foot_read"], batch.get("field_features"), risk_read=risk_read, step=increment,
                auxiliary=out if not action_only else None, bias_cache=bias_cache, done=done)
            logits, correction = result[:2]
            if len(result) == 3:
                out["risk_windows"] = result[2]
            out["future_logits"] = logits
            out["risk_delta"] = correction.detach()
            if model.spatial_actor is not None:
                if motor_trace is not None:
                    motor_trace.update(head=hidden, sensors=sensors, step=increment, windows=result[2],
                                       evidence=batch["foot_read"], field=batch.get("field_features"),
                                       risk_read=risk_read, bias_cache=bias_cache, done=done)
                # The shared support diagnostic also reports correction size.
                out["foot_delta"] = out["risk_delta"]
    return out
