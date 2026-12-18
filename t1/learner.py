"""Train a QYRO T1 policy by differentiating through ETH ANYmal imagination."""

from __future__ import annotations

import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .actor_graph import ActorGraph, count
from .precision_mode import configure as configure_precision
from . import robot, wheel_dynamics, world_reference
from .foot_scan import scan_metrics
from .feedback import delay_state, noisy_state
from .sim import DT
from .waypoints import advance as advance_route
from .eth.foothold import FootholdPredictor, foothold_labels
from .eth.networks import NUM_FEET, NUM_JOINTS, Critic, ImpulseWorldModel, Policy
from .eth.returns import event_return, lambda_returns
from .eth.rotations import yaw_mat
from .task import TROT_CLEARANCE
from .toy_risk import RISK_MODES, ToyRisk, expected_reward


WHEEL_WM_VERSION = 1
PROPRIO_DIM = 56
OLD_PROPRIO_DIM = 54
HORIZON = 32
HEIGHT_DIM = 100
POLICY_SCAN_DIM = 4 * 9 * 9 + 2 * 8  # patch heights, predicted XY, safe minus predicted XY
CRITIC_SCAN_DIM = 50
ERR_FLOOR = (0.003,) * 3 + (0.005,) * 3 + (0.02,) * 3 + (0.05,) * 3 + (0.003,) * NUM_JOINTS + (0.05,) * NUM_JOINTS


class SmoothPolicy(Policy):
    """Old policies applied their own extra lift. New ones only predict corrections."""

    def __init__(self, task, obs_dim, extra_dim, hidden):
        super().__init__(obs_dim, extra_dim, hidden)
        self.gait = task.gait
        self.register_buffer("scale", task.scale.clone(), persistent=False)
        self.register_buffer("patch", task.patch.clone(), persistent=False)

    def forward(self, obs, extra):
        residual = super().forward(obs, extra)
        if obs.shape[-1] == PROPRIO_DIM:
            return residual
        phase = torch.atan2(obs[..., -5], obs[..., -4]) / (2 * torch.pi)
        phase = (phase + DT * self.gait.hz) % 1.0
        _, wave, progress = self.gait.clock(phase)
        # Heights share the same base-z offset. Subtract the local ground
        # baseline and inspect only the corridor leading to the selected XY.
        heights = extra[..., :-16].unflatten(-1, (4, len(self.patch)))
        above = heights.amax(dim=(-2, -1), keepdim=True) - heights
        dy = extra[..., -8:].unflatten(-1, (4, 2))[..., 1]
        lateral = (self.patch[:, 1] - dy[..., None]).abs()
        weight = ((0.06 - lateral) / 0.03).clamp(0., 1.)
        lift = (above * weight).amax(-1).clamp_max(self.gait.extra_lift)
        base = self.gait.joint_targets(phase, wave, progress)
        raised = self.gait.joint_targets(phase, wave, progress, clearance=lift)
        # Evaluation only for models predating the world-frame reference.
        return (residual + (raised - base) / self.scale).clamp(-1., 1.)


def _observed(state, dr, previous=None):
    """Delay and perturb only the Actor/FPM inputs. Preserve the full BPTT graph."""
    if "dr_bias" not in dr:
        return state
    if previous is None:
        # At a sampled start the prior frame may precede the rollout, or
        # belong to a different episode. The collector captures the valid one.
        p, R, v, w, q, qd = dr["dr_previous"].split((3, 9, 3, 3, 14, 14), -1)
        previous = p, R.unflatten(-1, (3, 3)), v, w, q, qd
    sensed = delay_state(state, previous, dr["dr_obs_delay"])
    return noisy_state(sensed, dr["dr_bias"], dr["dr_intensity"])


def _wm_action(task, batch, step, env):
    action = batch["action"][step, env]
    if "dr_delay" not in batch:
        return action
    return wheel_dynamics.effective_action(
        task, action, batch["phase"][step, env], batch["dr_prev_target"][step, env], batch["dr_delay"][step, env],
    )


class Learner:
    """Fit the world model, foothold predictor and critic, then update the policy with BPTT."""

    def __init__(self, task, device, hidden: int = 1024, horizon: int = HORIZON, lr: float = 3e-4):
        if horizon != HORIZON:
            raise ValueError("T1 requires exactly 32 imagination steps")
        self.task = task
        self.device = torch.device(device)
        self.timing = None
        self.horizon = HORIZON
        self.gamma, self.lam = 0.99, 0.95
        self.wm_window = 8
        self.wm_batch = count("WM_BATCH", 256)
        self.policy_batch = count("IMAGINATION_BATCH", 2048)
        default_chunk = 512 if self.device.type == "cpu" else self.policy_batch
        self.imagination_microbatch = count("IMAGINATION_MICROBATCH", default_chunk)
        self.actor_graph = ActorGraph(self.device)
        self._build(hidden, lr, legacy=False)
        self.error_floor = torch.tensor(ERR_FLOOR, device=self.device)

    def _build(self, hidden, lr, *, legacy, old_command=False):
        self.wheel_wm_available = True
        self.fpm_active = True
        self.world_ik = not (legacy or old_command)
        self.proprio_dim = PROPRIO_DIM if self.world_ik else OLD_PROPRIO_DIM
        self.legacy = legacy
        task = self.task
        self.wm = ImpulseWorldModel(task.wm_dim, (hidden,) * 3, task.joint_mask).to(self.device)
        fpm_hidden = hidden if legacy else 128
        self.fpm = FootholdPredictor(self.proprio_dim, (fpm_hidden,) * 2).to(self.device)
        extra = HEIGHT_DIM if legacy else NUM_FEET * len(task.patch) + 16
        if not legacy:
            self.policy = SmoothPolicy(task, self.proprio_dim, extra, (512, 256, 128)).to(self.device)
        else:
            self.policy = Policy(self.proprio_dim, extra, (hidden,) * 2).to(self.device)
        critic_dim = self.proprio_dim + CRITIC_SCAN_DIM + NUM_FEET
        if not legacy:
            critic_dim += extra + 3
        self.critic = Critic(critic_dim, (hidden,) * 2 if legacy else (512, 256)).to(self.device)
        self.models = {"wm": self.wm, "fpm": self.fpm, "policy": self.policy, "critic": self.critic}
        self.net_precision = configure_precision(self.models, self.device)
        self.optimizers = {name: torch.optim.Adam(model.parameters(), lr=lr) for name, model in self.models.items()}

        self.toy_risk_mode = "off"

    def _add_risk_head(self):
        if "toy_risk" not in self.models:
            head = ToyRisk().to(self.device)
            self.models["toy_risk"] = head
            self.optimizers["toy_risk"] = torch.optim.Adam(head.parameters(), lr=0.01)

    def configure_toy_risk(self, mode):
        if mode not in RISK_MODES:
            raise ValueError(f"Unknown toy risk mode: {mode}")
        if mode != "off":
            if self.task.reward_profile != TROT_CLEARANCE:
                raise ValueError("Toy risk requires trot-clearance")
            self._add_risk_head()
        else:
            self.models.pop("toy_risk", None)
            self.optimizers.pop("toy_risk", None)
        self.toy_risk_mode = mode

    def _step(self, name, loss):
        opt = self.optimizers[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        return self._apply_gradients(name)

    def _apply_gradients(self, name):
        opt = self.optimizers[name]
        grad = nn.utils.clip_grad_norm_(self.models[name].parameters(), 1.0)
        if torch.isfinite(grad):
            opt.step()
        return grad.detach()

    def proprio(self, S, prev, phase, remaining=None, *, route=None):
        return self.task.proprio(S, prev, phase, remaining, route=route, legacy=not self.world_ik)

    def _scan(self, S, obs, held=None, *, decision=None, phase=None):
        if not self.world_ik and obs.shape[-1] == PROPRIO_DIM:
            obs = self.proprio(S, obs[..., 37:49], torch.atan2(obs[..., 49], obs[..., 50]) / (2 * torch.pi))
        p, R = S[:2]
        heading = yaw_mat(R)[..., :2, :2]
        if self.fpm_active:
            local = self.fpm(obs).detach()
            world = self.task.feet(S)[..., :2] + local @ heading.transpose(-1, -2)
            predicted = (world - p[..., None, :2]) @ heading
        else:
            # Only the scan centres change. The world IK action and target
            # deltas still use the branch's own committed foothold plan.
            predicted = self.task.envelope.center.expand(*p.shape[:-1], -1, -1)
            world = p[..., None, :2] + predicted @ heading.transpose(-1, -2)
        heights = self.task.scan_at(S, world, legacy=self.legacy)
        if self.legacy:
            return heights
        if decision is not None:
            target, valid = decision[..., :2], decision[..., 2] > 0
        else:
            # Bound candidate search memory for time-major real rollouts.
            positions = p.reshape(-1, 3).split(2048)
            rotations = R.reshape(-1, 3, 3).split(2048)
            if phase is None:
                phase = torch.atan2(obs[..., 49], obs[..., 50]) / (2 * torch.pi)
            phases = phase.reshape(-1).split(2048)
            locks = held[..., :3].reshape(-1, 4, 3).split(2048) if held is not None else [None] * len(phases)
            plans = [self.task.aim(*args) for args in zip(positions, rotations, phases, locks)]
            plan = torch.cat(plans).reshape(*world.shape[:-1], 3)
            target, valid = plan[..., :2], plan[..., 2] > 0
        delta = (torch.where(valid[..., None], target, world) - world) @ heading
        return torch.cat((heights, predicted.flatten(-2), delta.flatten(-2)), -1)

    def _critic_features(self, S, previous, phase, contact, scan=None, held=None, remaining=None, *,
                         route=None, endpoint_gaps=None):
        obs = self.proprio(S, previous, phase, remaining, route=route)
        parts = [obs, self.task.critic_scan(S), contact]
        if not self.legacy:
            parts.append(self._scan(S, obs, held, phase=phase) if scan is None else scan)
            # Closest forefoot, front shank and other body clearances (metres).
            if self.task.toy_field is None:
                gaps = obs.new_full((*obs.shape[:-1], 3), 0.2)
            else:
                gap = endpoint_gaps
                if gap is None:
                    _, probes, radii = robot.toy_probes(S[0], S[1], S[4], whole_body=True)
                    # A query inspects 121 columns per probe. Avoid materializing
                    # every neighbourhood in a 512 x 40 rollout at the same time.
                    chunks = probes.reshape(-1, probes.shape[-2], 3).split(1024)
                    gap = torch.cat([self.task.toy_field.query(x) for x in chunks])
                    gap = gap.reshape(probes.shape[:-1]) - radii
                gaps = torch.stack([x.amin(-1) for x in (gap[..., :2], gap[..., 2:6], gap[..., 6:])], -1)
            parts.append(gaps.clamp(-0.2, 0.2))
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def act(self, S, prev_action, phase, held=None, *, remaining=None, route=None, noise_std=0.):
        obs = self.proprio(S, prev_action, phase, remaining, route=route)
        if not self.world_ik:
            return self.policy(obs, self._scan(S, obs, held))
        plan = world_reference.prepare(self.task, S, phase, held)
        residual = self.policy(obs, self._scan(S, obs, decision=plan))
        if noise_std:
            residual = residual + noise_std * torch.randn_like(residual)
        return world_reference.compose(self.task, S, phase, plan, residual)[0]

    def _update_world_model(self, batch):
        wm = self.wm
        T, N = batch["done"].shape
        shuffled = torch.randperm(T * N, device=self.device)
        idx = shuffled[:self.wm_batch]
        time, env = idx // N, idx % N
        S = tuple(x[time, env] for x in batch["s"])
        terrain, geo = self.task.wm_inputs(S)
        with torch.no_grad():
            successors = tuple(x[time, env] for x in batch["next_s"])
            a = _wm_action(self.task, batch, time, env)
            wm.in_norm.update(wm.inputs(S, terrain, a, batch["prev_action"][time, env], batch["phase"][time, env]))
            wm.out_norm.update(wm.targets(S, successors))
        # Keep normalization on uniform transitions. Reserve up to a quarter
        # of WM starts for rare wheel hits from this same layout, without
        # duplicate starts or routing those labels to the policy.
        if T * N > self.wm_batch and self.wm_batch >= 4:
            idx = wheel_dynamics.contact_starts(shuffled, batch["wheel_toy_hit"], self.wm_batch)
            time, env = idx // N, idx % N
            S = tuple(x[time, env] for x in batch["s"])
            terrain, geo = self.task.wm_inputs(S)
        scale = torch.maximum(wm.out_norm.std(), self.error_floor)
        valid = torch.ones_like(time, dtype=torch.bool)
        stats = []
        count = torch.zeros((), device=self.device)
        for offset in range(min(self.wm_window, T)):
            step = (time + offset).clamp(max=T - 1)
            valid = valid & (time + offset < T)
            a = _wm_action(self.task, batch, step, env)
            prev, phase = (batch[key][step, env] for key in ("prev_action", "phase"))
            if offset:
                terrain, geo = self.task.wm_inputs(S)
            if "wheel_params" in batch:
                geo = wheel_dynamics.with_episode(geo, batch["wheel_params"][step, env])
            S, logits, force, load, wheel = wm.step_full(S, terrain, a, prev, phase, geo, True)
            successors = tuple(x[step, env] for x in batch["next_s"])
            target_force = batch["forces"][step, env]
            # Preserve the eleven original single-contact targets. RL/RR
            # have five physical force labels each, never a summed-force loss.
            reference = torch.cat((target_force[..., :2, :], target_force[..., 4:, :]), -2)
            predicted = torch.cat((force[..., :2, :], force[..., 4:, :]), -2)
            prob = torch.cat((load[..., :2], load[..., 4:]), -1)
            target_load = (reference.norm(dim=-1) > 1.0).float()
            dyn = (wm.targets(successors, S) / scale).square().mean(-1)
            body_force = ((predicted - reference) / wm.F0).square().sum(-1).mean(-1)
            body_load = F.binary_cross_entropy(prob.clamp(1e-5, 1.0 - 1e-5), target_load, reduction="none").mean(-1)
            toy_hit = batch["wheel_toy_hit"][step, env]
            wf, wl, wh, we = wheel_dynamics.wheel_supervision(
                wheel, batch["wheel_forces"][step, env], batch["wheel_toy_forces"][step, env], toy_hit, wm.F0,
            )
            if offset == 0:
                # Fit the measured contact response before state drift can change
                # the active face. Sparse toy impacts must not be diluted by
                # averaging over all bodies and all eight predicted states.
                measured = batch["wheel_toy_forces"][step, env]
                error = (wheel["force"][..., 1:, :] - measured).norm(dim=-1)
                robust = F.smooth_l1_loss(error / 20., torch.zeros_like(error), reduction="none")
                impulse_fit = (robust * toy_hit).sum() / toy_hit.sum().clamp_min(8)
            force_loss = (11. * body_force + 10. * wf) / 21.
            # Match the solver's combined Fz > 2 N support, including a
            # transfer between floor and toy that does not unload the wheel.
            support = F.binary_cross_entropy_with_logits(
                logits[..., 2:4], batch["next_contact"][step, env, 2:4].float(), reduction="none"
            ).mean(-1)
            load_loss = (11. * body_load + 10. * wl + 2. * support) / 23.
            brier = (wheel["hit"] - toy_hit.float()).square().mean((-2, -1))
            contact_acc = ((logits > 0) == (batch["next_contact"][step, env] > 0.5)).float().mean(-1)
            force_err = (force - target_force).norm(dim=-1).mean(-1)
            torque_error = wheel["torque"] - batch["wheel_torque"][step, env]
            torque_loss = (torque_error / (.07 * wm.F0)).square().mean(-1)
            speed_error = (wheel["speed"] - successors[5][..., (9, 13)]).abs().mean(-1)
            values = (dyn, force_loss, load_loss, contact_acc, force_err, wf, wl, wh, we, brier,
                      torque_loss, torque_error.abs().mean(-1), speed_error)
            stats.append((torch.stack(values) * valid).sum(-1))
            count += valid.sum()
            valid = valid & ~batch["done"][step, env]
            # Keep invalid windows at the recorded state, preventing unbounded extrapolation across a reset.
            S = tuple(torch.where(valid.view(-1, *([1] * (x.ndim - 1))), x, y) for x, y in zip(S, successors))
        (dyn, force_loss, load_loss, contact_acc, force_err, wf, wl, wh, we, brier,
         torque_loss, torque_mae, speed_mae) = torch.stack(stats).sum(0) / count
        loss = dyn + force_loss + load_loss + wh + torque_loss + .5 * impulse_fit
        grad = self._step("wm", loss)
        return dict(wm_loss=loss.detach(), wm_dyn=dyn.detach(), wm_force=force_loss.detach(), wm_load=load_loss.detach(),
                    wm_grad=grad, wm_wheel_impact_fit=impulse_fit.detach(), wm_wheel_torque=torque_loss.detach(), wheel_torque_mae_nm=torque_mae.detach(),
                    wheel_speed_mae_rad_s=speed_mae.detach(), wm_wheel_force=wf.detach(), wm_wheel_load=wl.detach(), wm_wheel_hit=wh.detach(),
                    wheel_force_error_n=we.detach(), wheel_hit_brier=brier.detach(),
                    contact_accuracy=contact_acc.detach(), force_error_n=force_err.detach())

    def _update_footholds(self, batch, steps=1):
        with torch.no_grad():
            # Invert _scan: measure the offset from the sensed foot in
            # the sensed heading frame to the actual future touchdown.
            S, S1 = _observed(batch["s"], batch), batch["next_s"]
            obs = self.proprio(S, batch["prev_action"], batch["phase"], batch.get("remaining"),
                               route=batch.get("route"))
            label, valid = foothold_labels(
                self.task.feet(S), self.task.feet(S1), S[1], batch["contact"], batch["next_contact"], batch["done"],
            )
            mask = valid.any(dim=-1)
            states = obs[mask]
            self.fpm.norm.update(states)
        if states.shape[0] == 0:
            zero = obs.new_zeros(())
            return dict(fpm_loss=zero, fpm_xy_error_m=zero, fpm_label_share=zero, fpm_updates=zero)
        valid, targets = valid[mask], label[mask]
        updates = obs.new_zeros(())
        for _ in range(steps):
            # The same real labels can supervise several independently sampled
            # minibatches. Never treat an unobserved foot as a zero target.
            if steps > 1 and len(states) > 4096:
                ids = torch.randint(len(states), (4096,), device=obs.device)
                x, y, weight = states[ids], targets[ids], valid[ids]
            else:
                x, y, weight = states, targets, valid
            error = self.fpm(x) - y
            huber = F.huber_loss(error, torch.zeros_like(error), reduction="none", delta=0.01).mean(-1)
            loss = (huber * weight).sum() / weight.sum()
            updates += torch.isfinite(self._step("fpm", loss))
        return dict(fpm_loss=loss.detach(), fpm_xy_error_m=(error.detach().norm(dim=-1) * weight).sum() / weight.sum(),
                    fpm_label_share=valid.sum() / label[..., 0].numel(), fpm_updates=updates)

    def _fit_risk(self, batch):
        if "toy_gaps" not in batch or "toy_termination" not in batch:
            raise ValueError("Toy risk requires strict contact labels and swept gaps")
        head = self.models["toy_risk"]
        labels = batch["toy_termination"]
        gaps = batch["toy_gaps"]
        if labels.shape != batch["done"].shape or gaps.shape != (*labels.shape, 3):
            raise ValueError("Expected one contact label and three gaps per transition")
        # Report pre-update probabilities on the natural, unbalanced sample.
        # Empty scenes have exactly zero hazard and provide no fit data.
        if self.task.toys:
            logits = head(gaps)
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
            predicted = logits.detach().sigmoid()
            self._step("toy_risk", loss)
            hits = labels.long().sum()
            head.positives.add_(hits)
            head.negatives.add_(labels.numel() - hits)
        else:
            predicted = torch.zeros_like(labels, dtype=torch.float32)
            loss = predicted.new_zeros(())
        return dict(
            risk_bce=loss.detach(), risk_brier=(predicted - labels.float()).square().mean(),
            real_toy_rate=labels.float().mean(), predicted_toy_rate=predicted.mean(),
            risk_positives=head.positives.float(), risk_negatives=head.negatives.float(),
        )

    def _starts(self, batch):
        size = batch["done"].numel()
        if size < self.policy_batch:
            return torch.randint(size, (self.policy_batch,), device=self.device)
        return torch.randperm(size, device=self.device)[:self.policy_batch]

    def _imagine(self, batch, idx=None):
        if not self.world_ik:
            raise ValueError("Old action contracts are evaluation-only. Start a fresh world IK run.")
        N = batch["done"].shape[1]
        if idx is None:
            idx = self._starts(batch)
        time, env = idx // N, idx % N
        S = tuple(x[time, env] for x in batch["s"])
        prev, phase, contact = (batch[key][time, env] for key in ("prev_action", "phase", "contact"))
        # Bind each imagined trajectory to its sampled episode, including
        # contact-prioritized replay and split policy batches. No future labels.
        dr = {k: v[time, env] for k, v in batch.items() if k.startswith("dr_") or k == "wheel_params"}
        previous_state, previous_target = None, dr.get("dr_prev_target")
        route = batch["route"][time, env] if "route" in batch else None
        held = batch["held"][time, env] if "held" in batch else None
        remaining = batch["remaining"][time, env] if "remaining" in batch else torch.full_like(phase, 18.)
        last = batch["prev_residual"][time, env] if "prev_residual" in batch else torch.zeros_like(prev)
        decision = world_reference.prepare(self.task, S, phase, held)
        obs = self.proprio(S, prev, phase, remaining, route=route)
        scan = self._scan(S, obs, decision=decision)
        features = [self._critic_features(S, prev, phase, contact, scan, remaining=remaining, route=route)]
        rewards, dones, events, hazards = [], [], [], []
        # A replay seed may start midway through a scrape. Read only past labels.
        previous_hit = torch.zeros((*phase.shape, 2, 4), device=phase.device, dtype=torch.bool)
        if "wheel_toy_hit" in batch:
            prior = (time - 1).clamp_min(0)
            valid = (time > 0) & ~batch["done"][prior, env].bool()
            previous_hit = batch["wheel_toy_hit"][prior, env] & valid[..., None, None]
        wheel_events = []
        use_risk = self.toy_risk_mode == "expected" and bool(self.task.toys)
        if use_risk:
            head = self.models["toy_risk"]
            mix = head.mix()
        for _ in range(self.horizon):
            measured = _observed(S, dr, previous_state)
            if measured is S:
                plan = decision
            else:
                plan = world_reference.prepare(self.task, measured, phase, held)
                obs = self.proprio(measured, prev, phase, remaining, route=route)
                scan = self._scan(measured, obs, decision=plan)
            residual = self.policy(obs, scan)
            action, valid, base = world_reference.compose(
                self.task, measured, phase, plan, residual, return_base=True,
            )
            if measured is not S:
                # As in simulation, score the sent command against the
                # reference at the true state, without sensor corruption.
                base, valid = world_reference.compose(self.task, S, phase, decision, torch.zeros_like(action))
            terrain, geo = self.task.wm_inputs(S)
            geo = wheel_dynamics.with_episode(geo, dr.get("wheel_params"))
            applied = wheel_dynamics.effective_action(self.task, action, phase, previous_target, dr.get("dr_delay"))
            previous_state = S
            if "dr_delay" in dr:
                previous_target = self.task.targets(self.task.advance(phase), action)
            S1, logits, _, _, wheel = self.wm.step_full(S, terrain, applied, prev, phase, geo, True)
            next_contact = logits.sigmoid()
            reward, done, event, info = self.task.reward(
                S, S1, action, prev, phase, contact, next_contact, return_toy_gaps=use_risk, held=held, return_endpoint=True,
                decision=decision, reference_action=base, ik_valid=valid, prev_residual=last, remaining=remaining, route=route,
            )
            done = done | (remaining <= DT + 1e-6)
            wheel_event, previous_hit = wheel_dynamics.rolling_impact(wheel["hit"], previous_hit)
            wheel_events.append(wheel_event)
            event = event | wheel_event
            if use_risk:
                # Freeze head weights, not the path through geometry to the action.
                h = mix * head(info["toy_gaps"]).sigmoid()
                reward = expected_reward(reward, info, h)
                hazards.append(h)
            S, prev, phase, contact = S1, action, self.task.advance(phase), next_contact
            held, last = decision, info["residual"]
            remaining = (remaining - DT).clamp_min(0.)
            # Use the predicted pose. Recorded arrivals would leak future outcomes.
            route = advance_route(route, S1)
            decision = world_reference.prepare(self.task, S, phase, held)
            obs = self.proprio(S, prev, phase, remaining, route=route)
            scan = self._scan(S, obs, decision=decision)
            features.append(self._critic_features(
                S, prev, phase, contact, scan, remaining=remaining, route=route,
                endpoint_gaps=info.get("endpoint_gaps"),
            ))
            rewards.append(reward)
            dones.append(done)
            events.append(event)
        X = torch.stack(features)
        rewards, dones, events = torch.stack(rewards), torch.stack(dones), torch.stack(events)
        values = self.critic(X[1:])
        hazard = torch.stack(hazards) if use_risk else None
        objective = event_return(rewards, dones, events, values, self.gamma, hazard=hazard)
        target = lambda_returns(rewards, dones, values, self.gamma, self.lam, hazard=hazard)
        alive = torch.cat((torch.ones_like(dones[:1]), (~dones[:-1]).cumprod(0).bool()), dim=0)
        metrics = dict(bptt_steps=rewards.new_full((), len(dones)),
                       imagination_batch=rewards.new_full((), len(idx)),
                       wm_window=rewards.new_full((), self.wm_window),
                       imagined_return=objective.mean().detach(),
                       imagined_reward=(rewards.detach() * alive).sum() / alive.sum(),
                       imagined_done_share=(dones & alive).sum() / alive.sum(),
                       imagined_event_share=(events & alive).sum() / alive.sum())
        metrics["imagined_alive_steps"] = alive.sum()
        metrics["imagined_wheel_cut_share"] = (torch.stack(wheel_events) & alive).sum() / alive.sum()
        if hazard is not None:
            # Weight the imagined critic by survival to the START of each step.
            h = hazard.detach()
            alive = alive * torch.cat((torch.ones_like(h[:1]), (1.0 - h[:-1]).cumprod(0)))
            metrics.update(risk_mix=mix, imagined_hazard=(h * alive).sum() / alive.sum())
        elif self.toy_risk_mode == "expected":
            metrics.update(risk_mix=rewards.new_zeros(()), imagined_hazard=rewards.new_zeros(()))
        return -objective.mean(), X[:-1].detach(), target, alive, metrics

    def _actor_backward(self, batch):
        """Split only the start dimension. Normalize and clip once per update."""
        starts = self._starts(batch)
        while True:
            try:
                return self._actor_chunks(batch, starts)
            except torch.cuda.OutOfMemoryError:
                if self.device.type != "cuda" or self.imagination_microbatch <= 1:
                    raise
            # Outside the exception handler the failed autograd tape can be
            # freed. No optimizer has stepped. Retry all starts, never truncate.
            self.actor_graph.reset()
            self.optimizers["policy"].zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            self.imagination_microbatch = min(self.imagination_microbatch, len(starts)) // 2 or 1
            warnings.warn(f"Actor OOM, retrying all {len(starts)} starts in chunks of "
                          f"{self.imagination_microbatch}", RuntimeWarning)

    def _actor_chunks(self, batch, starts):
        self.optimizers["policy"].zero_grad(set_to_none=True)
        if self.imagination_microbatch >= len(starts):
            x, target, mask, metrics = self.actor_graph.run(self, batch, starts)
            metrics.pop("imagined_alive_steps", None)
            metrics["imagination_microbatch"] = metrics["imagination_batch"]
            return x, target, mask, metrics
        # The requested batch may be split or have a short final group.
        # Keep sample weighting and one global clip, never reuse static outputs.
        if self.actor_graph.enabled:
            self.actor_graph.reset()
            self.actor_graph.status = "split_eager"
        chunks = []
        for ids in starts.split(self.imagination_microbatch):
            loss, x, target, alive, metrics = self._imagine(batch, ids)
            (loss * (len(ids) / len(starts))).backward()
            chunks.append((x, target, alive, metrics))
        features, targets, masks, reports = zip(*chunks)
        # Only the hazard metric and critic loss use soft survival weights.
        # Other rates use the unweighted count of live transitions.
        n = torch.stack([r.pop("imagined_alive_steps") for r in reports])
        sizes = torch.stack([r["imagination_batch"] for r in reports])
        stats = {}
        for k in reports[0]:
            weights = sizes if k in ("imagined_return", "bptt_steps", "wm_window") else n
            if k == "imagined_hazard":
                weights = torch.stack([m.sum() for m in masks])
            stats[k] = (torch.stack([r[k] for r in reports]) * weights).sum() / weights.sum()
        stats["imagination_batch"] = sizes.sum().float()
        stats["imagination_microbatch"] = sizes.max().float()
        return torch.cat(features, 1), torch.cat(targets, 1), torch.cat(masks, 1), stats

    def _update_policy_and_critic(self, batch, scan=None):
        task, critic = self.task, self.critic
        with torch.no_grad():
            remaining = batch.get("remaining")
            next_remaining = None if remaining is None else (remaining - DT).clamp_min(0.)
            X = self._critic_features(
                batch["s"], batch["prev_action"], batch["phase"], batch["contact"],
                scan=scan, held=batch.get("held"), remaining=remaining, route=batch.get("route"),
            )
            X1 = self._critic_features(
                batch["next_s"], batch["action"], task.advance(batch["phase"]), batch["next_contact"],
                held=batch.get("next_held"), remaining=next_remaining, route=batch.get("next_route"),
            )
            critic.norm.update(X)
            if not self.fpm_active:
                # The scan ends with centre XY and the safe-target deltas,
                # followed in the critic by three body-clearance features.
                critic.norm.var[-19:-11].clamp_min_(.05**2)
            values = critic(X1)
            real_target = lambda_returns(batch["reward"], batch["done"], values, self.gamma, self.lam)
        frozen = (self.wm, critic, self.fpm)
        if self.toy_risk_mode == "expected":
            frozen += (self.models["toy_risk"],)
        for module in frozen:
            module.requires_grad_(False)
        try:
            if self.timing:
                self.timing.mark("features")
            imag_X, imag_target, alive, stats = self._actor_backward(batch)
            policy_loss = -stats["imagined_return"]
            stats["policy_grad"] = self._apply_gradients("policy")
        finally:
            for module in frozen:
                module.requires_grad_(True)

        if self.timing:
            self.timing.mark("actor")
        real_loss = F.mse_loss(critic(X), real_target)
        imag_error = (critic(imag_X) - imag_target).square()
        imag_loss = (imag_error * alive).sum() / alive.sum()
        critic_loss = 0.5 * (real_loss + imag_loss)
        self._step("critic", critic_loss)
        if self.timing:
            self.timing.mark("critic")
        return dict(**stats, policy_loss=policy_loss.detach(), critic_loss=critic_loss.detach())

    def update(self, batch, *, model_only=False, replay=None, wm_batches=1, fpm_steps=1):
        """Update from time-major real transitions whose successors precede simulator resets."""
        if not self.world_ik:
            raise ValueError("Old action contracts are evaluation-only. Start a fresh world IK run.")
        if self.toy_risk_mode == "off" and "toy_risk" in self.models:
            # A risk checkpoint may have been loaded for inference by a legacy runner.
            raise ValueError("Resume a toy-risk checkpoint with its original strict --toy-risk mode")
        if not self.wheel_wm_available:
            raise ValueError("Legacy WM is inference-only. Use --init-from to train a fresh wheel WM.")
        scan = scan_metrics(self, training=True)
        if batch["done"].numel() == 0 or min(wm_batches, fpm_steps) < 1:
            raise ValueError("The learner requires real transitions and positive update counts")
        batch = {key: tuple(x.detach() for x in value) if isinstance(value, tuple) else value.detach()
                 for key, value in batch.items()}
        batch["contact"] = batch["contact"].float()
        batch["next_contact"] = batch["next_contact"].float()
        data = batch if replay is None else replay
        wm_updates = batch["phase"].new_zeros(())
        for _ in range(wm_batches):
            stats = self._update_world_model(data)
            wm_updates += torch.isfinite(stats["wm_grad"])
        stats["wm_updates"] = wm_updates
        if self.timing:
            self.timing.mark("wm")
        # The auxiliary hazard consumes fresh solver labels only. Replaying
        # old positives here would invalidate its calibration and mix count.
        if self.toy_risk_mode != "off":
            stats.update(self._fit_risk(batch))
        zero = wm_updates.new_zeros(())
        if model_only and replay is not None and len(data["done"]) <= 100:
            stats.update(fpm_loss=zero, fpm_xy_error_m=zero, fpm_label_share=zero, fpm_updates=zero)
        else:
            stats.update(self._update_footholds(data, fpm_steps))
        if self.timing:
            self.timing.mark("fpm_risk")
        if model_only:
            # Neither optimizer nor running statistics of Actor/Critic change.
            stats.update(bptt_steps=zero, imagination_batch=zero,
                         wm_window=zero.new_tensor(min(self.wm_window, len(data["done"]))))
        else:
            with torch.no_grad():
                measured = _observed(batch["s"], batch)
                obs = self.proprio(measured, batch["prev_action"], batch["phase"], batch.get("remaining"), route=batch.get("route"))
                self.policy.obs_norm.update(obs)
                # Share the scan with the critic only on clean feedback.
                real_scan = self._scan(measured, obs, batch.get("held"), phase=batch["phase"],
                                       decision=batch.get("next_held") if measured is batch["s"] else None)
                self.policy.extra_norm.update(real_scan)
                if measured is not batch["s"]:
                    real_scan = None
                if not self.fpm_active:
                    # Stabilize the change from constant to learned centres.
                    self.policy.extra_norm.var[-16:-8].clamp_min_(.05**2)
            stats.update(self._update_policy_and_critic(batch, real_scan))
        return dict(zip(stats, torch.stack(tuple(stats.values())).tolist()), **scan, wheel_wm_version=WHEEL_WM_VERSION)

    def state_dict(self):
        state = {name: model.state_dict() for name, model in self.models.items()}
        if self.world_ik:
            state["action_contract"] = world_reference.CONTRACT
        if not self.wheel_wm_available:
            raise ValueError("Cannot save a legacy policy as a wheel WM checkpoint")
        state["wheel_wm_version"] = WHEEL_WM_VERSION
        state["fpm_active"] = self.fpm_active
        state["optimizers"] = {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()}
        return state

    def load_state_dict(self, state):
        width = state["policy"]["extra_norm.mean"].numel()
        legacy = width == HEIGHT_DIM
        if not legacy and width != POLICY_SCAN_DIM:
            raise ValueError("Checkpoint scan size differs from this gait. Use a matching checkpoint.")
        dim = state["policy"]["obs_norm.mean"].numel()
        contract = state.get("action_contract")
        if (dim, contract) not in ((OLD_PROPRIO_DIM, None), (PROPRIO_DIM, world_reference.CONTRACT)):
            raise ValueError("Unrecognized waypoint or action contract")
        if legacy != self.legacy or dim != self.proprio_dim:
            self._build(state["wm"]["net.0.weight"].shape[0], 3e-4, legacy=legacy,
                        old_command=dim == OLD_PROPRIO_DIM)
        # Evaluation can inspect a trained head without turning on training logic.
        if "toy_risk" in state:
            self._add_risk_head()
        elif self.toy_risk_mode != "off":
            raise ValueError("Active toy risk requires a matching risk checkpoint")
        else:
            self.configure_toy_risk("off")
        if state.get("wheel_wm_version") not in (None, WHEEL_WM_VERSION):
            raise ValueError("Unknown wheel WM version")
        self.wheel_wm_available = state.get("wheel_wm_version") == WHEEL_WM_VERSION
        self.fpm_active = state.get("fpm_active", True)
        for name, model in self.models.items():
            if name == "wm" and not self.wheel_wm_available:
                continue
            model.load_state_dict(state[name])
            self.optimizers[name].load_state_dict(state["optimizers"][name])
