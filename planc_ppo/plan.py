"""World-frame, event-triggered T1 swing plans. No old learner or model import."""
from contextlib import nullcontext
import math

import torch

from .foothold import pairs
from .force_planner import plan_forces
from .reference import axes, kinematics, rotate, swing
from .rom import MASS


def _stance_wheels(state, yaw, geometry, elapsed, limits):
    """Predict stance hub and carrier speeds at elapsed times [H].

    The current joint motion is a transient, particularly at first contact.
    Use a local rear-knee damping approximation, I*qdd = -Kd*qd. Approximate
    locked distal inertia from shank and wheel via the parallel-axis theorem.
    Limit planned recovery by motor torque and a diagonal-load friction budget.
    The actual allocation still checks every node with its own force and slip.
    At elapsed=0 return measured tangential and carrier velocities exactly.
    """
    inertia = .01605 + .905976*.13944**2 + .00084 + .29488*.245**2
    alpha = limits.get("torque", 32.) / inertia
    acc = min(.245*alpha, limits.get("mu", .7)*MASS*9.81/(2*(.905976+.29488)))
    axle = geometry.get("axle", axes(yaw)[:,None].expand(-1,2,-1))
    tangent = torch.linalg.cross(axle, state.new_tensor([0.,0.,1.]).expand_as(axle))
    tangent = torch.nn.functional.normalize(tangent, dim=-1)
    target = (state[:,None,3:6] * tangent).sum(-1,keepdim=True) * tangent
    v0 = geometry.get("hub_velocity", target)
    omega0 = geometry.get("carrier_omega", torch.zeros_like(v0))
    delta = v0 - target
    delta = delta * delta.new_tensor((1.,1.,0.))
    t = elapsed[None,None,:,None,None]
    decay = torch.exp(-4.*t/inertia)
    def damp(x, bound):
        initial = x[:,None,None]
        fraction = 1. - (bound*t)/initial.norm(dim=-1,keepdim=True).clamp_min(1.e-8)
        return initial * torch.maximum(decay, fraction)
    return target[:,None,None]+damp(delta,acc), damp(omega0,alpha)


def allocate(base, yaw, feet, goals, active, velocity, until, state, geometry,
             allowed, times, dt, duty, frequency, limits):
    """Make a three-mode horizon. Both groups have load after touchdown.

    Candidate IK is linearized with a level, yaw-aligned base. Current stance
    wheels use the measured initial velocity, future wheels use the commanded
    rolling speed. No state after the current solver snapshot is read.
    """
    lifted = times[None] >= until[:,None] - (1.-duty)/frequency
    post = times[None] >= until[:,None]
    overlap = (duty-.50) / frequency
    opposite_lift = until + overlap
    support = torch.where(active[:,None], (~lifted | post)[...,None],
                          (times[None] < opposite_lift[:,None])[..., None])
    committed = active[:, None, None, :, None] & post[:, None, :, None, None]
    points = torch.where(committed, goals[:, :, None], feet[:, None, None])
    points[..., 2] = 0.
    wheel = committed[...,2:,:]
    # Quintic swing ends at rest. Ramp the incoming wheel's speed up and
    # the outgoing wheel's down during double support, integrating both.
    t = times[None,None,:,None,None]
    delta = (t - until[:,None,None,None,None]).relu()
    ramp = (delta/overlap).clamp_max(1.)
    distance = ramp*(delta - .5*overlap*ramp)
    rolling = velocity[:,None,None,None]
    # The implicit wheel solver compares speeds *after* each interval.
    outgoing, omega = _stance_wheels(state, yaw, geometry, times+dt, limits)
    outgoing = outgoing*(1.-ramp)
    hv = torch.where(wheel, rolling*ramp, outgoing)
    displacement = outgoing*dt
    outgoing_travel = displacement.cumsum(2)-displacement
    points[..., 2:, :] += torch.where(wheel, rolling*distance, outgoing_travel)
    body = base[:,None,None] + times[None,None,:,None] * velocity[:,None,None]
    reachable, axis, J = kinematics(body, yaw, points, jacobian=True)
    valid = allowed & (reachable | ~support[:,None]).all((-2,-1))
    axle = axis[...,2:,:]
    if "axle" in geometry:
        axle = torch.where(wheel, axle, geometry["axle"][:,None,None])
    hub = points[...,2:,:] + points.new_tensor([0.,0.,.07])
    geo = dict(geometry, axle=axle, hub=hub, hub_velocity=hv, jacobian=J, reachable=valid)
    if "carrier_omega" in geo:
        geo["carrier_omega"] = omega.masked_fill(wheel, 0.)
        initial = geometry["carrier_omega"][:,None,None]
        domega = geo["carrier_omega"].diff(dim=2,prepend=initial)
        geo["carrier_acc"] = (domega*axle).sum(-1)/dt
    ref = dict(acc=((velocity - state[:,3:6]) / .30).clamp(-1.5, 1.5),
               moment=(-state[:,6:9]/.25).clamp(-8.,8.))
    return plan_forces(state, geo, points, support, ref, dict(limits, dt=dt))


class Planner:
    """Batched plans. Calls per decision: prepare, references, step.

    Feet are the cylinder centres minus nominal radius. Positions include no
    scene origin. The 500 Hz floor and per-foot toy traces are [B,10,4].
    All four leg-wise arrays follow FL, FR, RL, RR ordering.
    """
    dt = .020
    substeps = 10

    def __init__(self, count, device, frequency=1.65, duty=.60, *, lift=.079,
                 margin=.006, limits=None, dtype=torch.float32):
        if not 0.50 < duty < .80 or not .5 <= frequency <= 3.0 or lift <= 0. or margin < 0:
            raise ValueError("Invalid trot schedule or geometry margin")
        self.frequency, self.duty, self.lift = frequency, duty, lift
        self.margin, self.limits = margin, dict(limits or {})
        self.profiler = None
        self.preview_initial_lift = False
        self.duration = (1.-duty) / frequency
        self.ids = torch.arange(count, device=device)
        self.tick = torch.zeros_like(self.ids)
        self.epoch = torch.zeros_like(self.ids)
        self.episode_id = torch.zeros_like(self.ids)
        self.phase = torch.zeros(count, device=device, dtype=dtype)
        self.blocked = self.phase.bool()
        self.tracking = self.phase.bool()
        self.shift = self.phase.new_tensor([0.,.5,.5,0.]) - .5*(duty-.5)
        self.horizon = math.ceil((.5/frequency + .135) / self.dt)
        self.times = torch.arange(self.horizon, device=device, dtype=dtype)*self.dt
        self.sub = torch.arange(1, self.substeps+1, device=device)
        self.plan_id = self.tick.new_zeros((count,4))
        self.valid = self.plan_id.bool()
        self.scored = self.valid.clone()
        self.was_airborne = self.valid.clone()
        self.air_ticks = self.plan_id.clone()
        self.t_lift = self.phase.new_zeros((count,4))
        self.t_td = self.t_lift.clone()
        self.height = self.t_lift.clone()
        self.start_w = self.phase.new_zeros((count,4,3))
        self.goal_w = self.start_w.clone()
        self.stance_w = self.start_w.clone()
        self.com = self.phase.new_zeros((count,self.horizon+1,6))
        self.forces = self.phase.new_zeros((count,self.horizon,4,3))
        self.reason = self.tick.new_zeros((count,4))

    @property
    def time(self):
        return self.tick.to(self.phase.dtype)*self.dt

    @property
    def remaining(self):
        return (self.t_td - self.time[:,None]).clamp_min(0).masked_fill(~self.valid, 0.)

    @torch.no_grad()
    def reset(self, ids, phase=0.):
        self.episode_id[ids] += 1
        self.phase[ids] = phase
        for x in (self.tick,self.epoch,self.plan_id,self.blocked,self.tracking,self.valid,self.scored,
                  self.was_airborne,self.air_ticks,self.t_lift,self.t_td,self.height,
                  self.start_w,self.goal_w,self.stance_w,self.com,self.forces,self.reason):
            x[ids] = 0

    def _timer(self, name):
        return self.profiler.section(name) if self.profiler else nullcontext()

    @torch.no_grad()
    def prepare(self, base, yaw, feet, toys, speed, state, geometry=None):
        """Plan only on phase crossings. A failed diagonal never partially commits."""
        speed = speed.reshape(-1)
        self.stance_w.copy_(feet)
        moving = speed.abs() > 1.e-4
        # Random starting phases can wait several ticks for the first lift.
        # Stop commands finish swings in progress without launching new ones.
        self.tracking &= (moving | self.valid.any(-1)) & (self.tick-self.epoch < self.horizon)
        hold = ~self.tracking
        self.epoch = torch.where(hold, self.tick, self.epoch)
        self.com[:, 0] = torch.where(hold[:,None], state[:,:6], self.com[:,0])
        self.com[:, 1] = torch.where(hold[:,None], torch.cat(
            (state[:,:3]+state[:,3:6]*self.dt, state[:,3:6]),-1), self.com[:,1])
        u = (self.phase[:,None] + self.shift) % 1.
        crossed = u + self.frequency*self.dt >= 1.
        if self.preview_initial_lift:
            # On the single-opening fixture, commit before the first exploratory
            # action can move the foot into a barrier. Keep the actual lift and
            # touchdown clocks unchanged. The valid mask prevents re-commit.
            crossed |= (self.tick[:, None] == 0) & (u + 2*self.frequency*self.dt >= 1.)
        launch = moving & crossed.any(-1) & ~self.blocked & ~(crossed & self.valid).any(-1)
        ids = launch.nonzero(as_tuple=True)[0]
        if not ids.numel():
            return
        # Bound the largest toy/arc tensor. One batch per synchronized group or
        # chunk, never a Python loop over individual environments or candidates.
        chunk = max(64,min(1024,2_500_000 // (max(1,toys.shape[1])*252)))
        for group in ids.split(chunk):
            new = crossed[group]
            delay = ((1-u[group])/self.frequency).masked_fill(~new, torch.inf).amin(-1)
            until = self.duration + delay
            v = torch.zeros_like(base[group])
            v[:,0] = speed[group]
            v = rotate(v, yaw[group])
            geo = {k:x[group] for k,x in (geometry or {}).items() if x is not None}
            with self._timer("candidate"):
                goals, allowed, score, heights = pairs(
                    base[group],yaw[group],feet[group],new,toys[group],speed[group],until,
                    frequency=self.frequency,duty=self.duty,lift=self.lift,margin=self.margin)
            with self._timer("force"):
                plan = allocate(base[group],yaw[group],feet[group],goals,new,v,until,
                                state[group],geo,allowed,self.times,self.dt,self.duty,
                                self.frequency,self.limits)
            self.reason[group] = plan.reason
            cost = (score + plan.cost).masked_fill(~allowed | ~plan.feasible, torch.inf)
            value, index = cost.min(-1)
            ok = value.isfinite()
            row = torch.arange(len(group),device=index.device)
            self.blocked[group] = ~ok
            self.tracking[group] = ok
            active = new & ok[:,None]
            self.plan_id[group] += active.long()
            self.valid[group] |= active
            self.scored[group] &= ~active
            self.was_airborne[group] &= ~active
            self.air_ticks[group] = self.air_ticks[group].masked_fill(active, 0)
            start = self.time[group] + delay
            self.t_lift[group] = torch.where(active, start[:,None], self.t_lift[group])
            self.t_td[group] = torch.where(active, start[:,None]+self.duration, self.t_td[group])
            self.start_w[group] = torch.where(active[...,None], feet[group], self.start_w[group])
            self.goal_w[group] = torch.where(active[...,None], goals[row,index], self.goal_w[group])
            self.height[group] = torch.where(active, heights[row,index], self.height[group])
            self.epoch[group] = torch.where(ok,self.tick[group],self.epoch[group])
            self.com[group] = torch.where(ok[:,None,None],plan.rom_state[row,index,:,:6],self.com[group])
            self.forces[group] = torch.where(ok[:,None,None,None],plan.forces[row,index],self.forces[group])

    def references(self, after=False):
        """Query the planned positions and velocities before settling this tick."""
        offset = int(after)
        t = self.time[:,None] + self.dt*offset
        p, v = swing(self.start_w, self.goal_w, t-self.t_lift,
                     torch.full_like(self.height,self.duration), self.height)
        idx = (self.tick - self.epoch + offset).clamp(0,self.horizon)
        com = self.com[self.ids, idx]
        return (torch.where(self.valid[...,None],p,self.stance_w),
                v.masked_fill(~self.valid[...,None],0.), com[:,:3], com[:,3:])

    @torch.no_grad()
    def step(self, floor_n, toy):
        """First floor load >=1 N after ten consecutive airborne substeps.

        Accepted contact indices are zero based. A toy strike invalidates the
        plan even if the same foot subsequently finds the floor in this tick.
        """
        if floor_n.shape != (len(self.ids),self.substeps,4) or toy.shape != floor_n.shape:
            raise ValueError("Expected [B,10,4] floor loads and foot-toy indicators")
        now = self.time[:,None,None] + self.sub[None,:,None].to(self.phase.dtype)*(self.dt/self.substeps)
        within = ((now >= self.t_lift[:,None]-1e-6) &
                  (now <= self.t_td[:,None]+.060+1e-6) & self.valid[:,None])
        loaded = floor_n >= 1.
        hit = self.valid[:,None] & toy.bool()
        off = within & (floor_n < 1.) & ~hit
        # Count runs of low load even if the 20 ms boundary bisects flight.
        sub = self.sub[None,:,None]
        last = torch.where(off,-self.air_ticks[:,None],sub).cummax(1).values
        count = sub-last
        confirmed = count >= self.substeps
        flight = self.was_airborne[:,None] | (confirmed.long().cumsum(1) > 0)
        contact = within & flight & loaded & (hit.long().cumsum(1) == 0)
        td = contact.any(1)
        at = contact.long().argmax(1).masked_fill(~td,-1)
        timing = self.time[:,None] + (at+1)*(self.dt/self.substeps) - self.t_td
        self.tick += 1
        self.phase = (self.phase + self.frequency*self.dt) % 1.
        struck = hit.any(1) & ~td
        late = self.time[:,None] >= self.t_td + .060 - 1e-6
        missed = self.valid & ~td & (struck | late)
        self.scored |= td
        self.valid &= ~(td | missed)
        self.was_airborne |= flight[:,-1]
        self.air_ticks = count[:,-1].masked_fill(~self.valid, 0)
        return dict(touchdown=td, missed=missed, early=td & (timing < -1e-6),
                    late=td & (timing > 1e-6), hit=struck, touchdown_substep=at,
                    time_error=timing.masked_fill(~td, 0.))
