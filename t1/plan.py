"""B: one committed floor target per swing, shared by the simulator and TGI.

A plan is a dict of tensors. Leading dimensions are batch or (time, batch).
Functions here are functional: store a snapshot before a step, settle it after
contact measurement, and only then prepare the next decision. Units are m, s.
Discrete planning never joins the actor's autograd graph.
"""

import torch

from .eth.rotations import yaw_mat

SUPPORT, PENDING, SWING, WAITING, BLOCKED = range(5)
DT = 0.020
LATE_LIMIT = 0.060


def initial(task, count, layout_id=0):
    """Both standard start phases (0 and 0.5) begin in double support."""
    base = task.nominal
    long = torch.long
    plan = {
        "episode_id": base.new_zeros(count, dtype=long),
        "layout_id": torch.as_tensor(layout_id, device=base.device, dtype=long).expand(count).clone(),
        "step": base.new_zeros(count, dtype=long),
        "plan_id": base.new_zeros((count, 4), dtype=long),
        "mode": base.new_zeros((count, 4), dtype=torch.int8),
        "start_w": base.new_zeros((count, 4, 3)),
        "goal_w": base.new_zeros((count, 4, 3)),
        # The teacher carries the last *local* offset through support. In
        # particular, a rolling wheel is not pinned in the world after landing.
        "start_offset": base.new_zeros((count, 4, 2)),
        "offset": base.new_zeros((count, 4, 2)),
    }
    for key in ("valid", "blocked", "was_airborne", "scored", "has_history"):
        plan[key] = base.new_zeros((count, 4), dtype=torch.bool)
    for key in ("t_start", "t_td", "arc_height", "lateral_offset", "v_prev"):
        plan[key] = base.new_zeros((count, 4))
    return plan


def snapshot(plan):
    return {key: value.detach().clone() for key, value in plan.items()}


def index(plan, *indices):
    """Use the same time and environment indices as the sampled WM state."""
    return {key: value[indices] for key, value in plan.items()}


@torch.no_grad()
def reset(plan, mask, layout_id=None):
    """Clear selected environments only. Accept a boolean mask or environment ids."""
    ids = plan["episode_id"]
    mask = torch.as_tensor(mask, device=ids.device)
    if mask.dtype != torch.bool:
        mask = torch.zeros_like(ids, dtype=torch.bool).index_fill_(0, mask.long().flatten(), True)
    mask = mask.reshape_as(ids)
    out = {}
    for key, value in plan.items():
        broad = mask.reshape(*mask.shape, *([1] * (value.ndim - mask.ndim)))
        if key == "episode_id":
            out[key] = value + mask.long()
        elif key == "layout_id":
            new = value if layout_id is None else torch.as_tensor(layout_id, device=value.device, dtype=value.dtype)
            out[key] = torch.where(mask, new, value)
        else:
            out[key] = value.masked_fill(broad, 0)
    return out


@torch.no_grad()
def prepare(task, S, phase, plan, *, dt=DT):
    """Commit at the last decision before lift. Repeated calls are idempotent.

    The scheduled landing includes the fractional interval to the lift boundary.
    Advance time only in settle(), so querying the critic cannot advance a plan.
    """
    gait = task.gait
    next_phase = task.advance(phase)
    stance = gait._leg_phase(phase) >= 1.0 - gait.duty
    u = gait._leg_phase(next_phase)
    lift = stance & (u < 1.0 - gait.duty) & ~plan["valid"] & ~plan["blocked"]
    # Compress event rows before the 7x7 search. Dynamic nonzero can synchronize
    # CUDA, so this is the B reference implementation, not a CUDA-graph path.
    rows = lift.any(-1).flatten().nonzero(as_tuple=True)[0]
    if rows.numel() == 0:
        return plan

    def take(x):
        return x.reshape(-1, *x.shape[phase.ndim:]).index_select(0, rows)

    active = take(lift)
    state = tuple(take(x) for x in S)
    p, R = state[:2]
    heading = yaw_mat(R)[..., :2, :2]
    until = dt + (1.0 - gait.duty - take(u)) / gait.hz
    # At most one diagonal lifts in 20 ms at the permitted clock rates.
    lead = torch.where(active, until, 0.0).amax(-1)
    landing = p.clone()
    landing[..., :2] += (lead * gait.speed).unsqueeze(-1) * heading[..., :, 0]
    xy, legal = task.safe_target(landing, R)
    legal = legal & torch.isfinite(xy).all(-1)
    # FL/RR and FR/RL are mirror indices in this array. A partial pair
    # never commits, and the owner terminates the blocked environment.
    commit = active & legal & legal.flip(-1)
    blocked = active & ~commit
    now = take(plan["step"]).to(p.dtype).unsqueeze(-1) * dt
    goal = torch.cat((xy, torch.zeros_like(xy[..., :1])), dim=-1)
    offset = (xy - landing[..., None, :2]) @ heading - task.nominal
    out = dict(plan)

    def write(key, value, mask=commit):
        old = plan[key]
        selected = take(old)
        if selected.ndim == mask.ndim + 1:
            mask = mask.unsqueeze(-1)
        updated = torch.where(mask, value, selected)
        out[key] = old.reshape(-1, *old.shape[phase.ndim:]).index_copy(0, rows, updated).reshape_as(old)

    write("plan_id", take(plan["plan_id"]) + 1)
    write("mode", torch.where(blocked, BLOCKED, PENDING).to(plan["mode"].dtype), active)
    write("blocked", blocked, active)
    write("valid", commit, active)
    write("start_w", task.feet(state))
    write("goal_w", goal)
    write("t_td", now + until)
    write("t_start", now + until - (1.0 - gait.duty) / gait.hz)
    write("start_offset", take(plan["offset"]))
    write("offset", offset)
    write("arc_height", gait.lift)
    for key in ("was_airborne", "scored", "has_history"):
        write(key, False, active)
    for key in ("v_prev", "lateral_offset"):
        write(key, 0.0, active)
    return out


@torch.no_grad()
def settle(plan, next_contact, toy_contact=None, *, dt=DT):
    """Close at most one valid plan per leg on the first post-flight ground hit.

    Pass per-foot toy flags separately from solver contacts. Imagined transitions
    can pass the WM probabilities directly. A missed step is never a 0 m error.
    """
    active = plan["valid"] & ~plan["scored"]
    loaded = next_contact >= 0.5
    toy = torch.zeros_like(loaded) if toy_contact is None else toy_contact.bool()
    airborne = plan["was_airborne"] | (active & ~loaded & ~toy)
    step = plan["step"] + 1
    error = step[..., None].to(plan["t_td"].dtype) * dt - plan["t_td"]
    eps = 2e-6
    touch = active & airborne & loaded & ~toy & (error <= LATE_LIMIT + eps)
    missed = active & ~touch & (error >= LATE_LIMIT - eps)
    remaining = active & ~(touch | missed)
    mode = torch.where(airborne, SWING, PENDING)
    mode = torch.where(error >= -eps, WAITING, mode)
    mode = torch.where(remaining, mode, SUPPORT)
    mode = torch.where(plan["blocked"], BLOCKED, mode).to(plan["mode"].dtype)
    after = dict(
        plan, step=step, mode=mode, valid=remaining, was_airborne=airborne,
        scored=plan["scored"] | touch, has_history=plan["has_history"] & remaining,
    )
    events = {
        "touchdown": touch, "missed": missed,
        "early": touch & (error < -eps), "late": touch & (error > eps),
        "time_error": error.masked_fill(~touch, 0.0),
    }
    return after, events


@torch.no_grad()
def teacher(task, S, phase, plan, *, dt=DT):
    """Track the committed target with the baseline Trot IK and residual scale.

    The offset for an active leg is re-expressed from the world goal every
    decision using the *current* heading. No second terrain query is made.
    """
    gait = task.gait
    p, R = S[:2]
    heading = yaw_mat(R)[..., :2, :2]
    next_phase = task.advance(phase)
    stance, wave, progress = gait.clock(next_phase)
    active = plan["valid"]
    # After early touchdown, avoid asking that leg to lift again. While
    # waiting for a late touchdown hold the endpoint, not the support sweep.
    endpoint = (stance & active) | (~stance & plan["scored"])
    progress = torch.where(endpoint, 1.0, progress)
    wave = torch.where(endpoint, 0.0, wave)
    remaining = (plan["t_td"] - plan["step"][..., None] * dt).clamp_min(0.0)
    local = (plan["goal_w"][..., :2] - p[..., None, :2]) @ heading
    offset = local - task.nominal
    offset[..., 0] -= remaining * gait.speed
    delta = torch.lerp(plan["start_offset"], offset, progress[..., None])
    delta = torch.where(active[..., None], delta, plan["offset"])
    dx = gait.x + (progress - 0.5) * gait.stride + delta[..., 0]
    dz = gait.z - gait.lift * wave - 0.035 * wave.sqrt()
    roll = torch.atan2(delta[..., 1], dz)
    a, b = gait.l1, gait.l2
    cosine = (dx.square() + dz.square() - a * a - b * b) / (2 * a * b)
    knee = -torch.acos(cosine.clamp(-0.999, 0.999))
    pitch = torch.atan2(-dx, dz) - torch.atan2(b * knee.sin(), a + b * knee.cos())
    target = torch.stack((roll, pitch, knee - gait.bias), -1).flatten(-2)
    raw = (target - gait.reference(next_phase)) / task.scale
    valid = ~plan["blocked"] & (cosine.abs() <= 1.0) & torch.isfinite(raw.unflatten(-1, (4, 3))).all(-1)
    return raw.clamp(-1, 1).masked_fill(~valid.repeat_interleave(3, -1), 0.0), valid
