"""Train a QYRO T1 policy by differentiating through ETH ANYmal imagination."""

from __future__ import annotations

import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .actor_graph import ActorGraph, count
from .precision_mode import configure as configure_precision
from . import robot, wheel_dynamics
from .task import ACTION_CONTRACT, TROT_CLEARANCE
from .toy_risk import RISK_MODES, ToyRisk, expected_reward
from .contact_cost import body_gaps, imagined_cost
from .feedback import delay_state, noisy_state
from .sim import DT
from .waypoints import advance as advance_route
from .forward_history import advance_history, empty_history
from .eth.foothold import FootholdPredictor, foothold_labels
from .eth.networks import NUM_FEET, NUM_JOINTS, Critic, ImpulseWorldModel, Policy
from .eth.returns import event_return, lambda_returns
from .eth.rotations import yaw_mat


WHEEL_WM_VERSION = 1
PROPRIO_DIM = 56
HORIZON = 32
CRITIC_SCAN_DIM = 50
ERR_FLOOR = (0.003,) * 3 + (0.005,) * 3 + (0.02,) * 3 + (0.05,) * 3 + (0.003,) * NUM_JOINTS + (0.05,) * NUM_JOINTS


def build_actor_fpm(task):
    """The only learned modules used at deployment."""
    device = task.action_home.device
    extra = NUM_FEET * (len(task.patch) + 2)
    return (Policy(PROPRIO_DIM, extra, (512, 256, 128)).to(device),
            FootholdPredictor(PROPRIO_DIM, (128, 128)).to(device))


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
    """Fit WM and FPM, optimize the policy through imagination, then fit the critic."""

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
        self.error_floor = torch.tensor(ERR_FLOOR, device=self.device)
        self.proprio_dim = PROPRIO_DIM
        self.wm = ImpulseWorldModel(task.wm_dim, (hidden,) * 3, task.joint_mask).to(self.device)
        self.policy, self.fpm = build_actor_fpm(task)
        # Controls perception only. Supervised FPM training is independent.
        self.fpm_active = True
        extra = self.policy.extra_norm.mean.numel()
        critic_dim = PROPRIO_DIM + CRITIC_SCAN_DIM + NUM_FEET + extra + 2 * NUM_FEET + 3
        self.critic = Critic(critic_dim, (512, 256)).to(self.device)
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
        return self.task.proprio(S, prev, phase, remaining, route=route)

    def _scan(self, S, obs, held=None, *, phase=None):
        """Terrain patches and predicted landing XY. No privileged targets."""
        p, R = S[:2]
        heading = yaw_mat(R)[..., :2, :2]
        if self.fpm_active:
            # ETH detaches the FPM output while retaining terrain lookup gradients.
            local = self.fpm(obs).detach()
            world = self.task.feet(S)[..., :2] + local @ heading.transpose(-1, -2)
            predicted = (world - p[..., None, :2]) @ heading
        else:
            # T1's neutral stance in the yaw frame. Keep XY exactly constant,
            # independent of the current feet, phase, toy layout and reward plan.
            predicted = self.task.envelope.center.expand(*p.shape[:-1], -1, -1)
            world = p[..., None, :2] + predicted @ heading.transpose(-1, -2)
        heights = self.task.scan_at(S, world)
        return torch.cat((heights, predicted.flatten(-2)), -1)

    def _critic_features(self, S, previous, phase, contact, scan=None, held=None, remaining=None, *,
                         route=None, decision=None, endpoint_gaps=None):
        obs = self.proprio(S, previous, phase, remaining, route=route)
        if scan is None:
            scan = self._scan(S, obs)
        p, R = S[:2]
        if decision is None:
            # Bound the temporary candidate search for time-major real rollouts.
            positions = p.reshape(-1, 3).split(2048)
            rotations = R.reshape(-1, 3, 3).split(2048)
            phases = phase.reshape(-1).split(2048)
            locks = held[..., :3].reshape(-1, 4, 3).split(2048) if held is not None else [None] * len(phases)
            plans = [self.task.aim(*args) for args in zip(positions, rotations, phases, locks)]
            decision = torch.cat(plans).reshape(*p.shape[:-1], 4, 3)
        heading = yaw_mat(R)[..., :2, :2]
        predicted = scan[..., -8:].unflatten(-1, (4, 2))
        target = (decision[..., :2] - p[..., None, :2]) @ heading
        delta = torch.where(decision[..., 2:3] > 0, target - predicted, 0.)
        parts = [obs, self.task.critic_scan(S), contact, scan, delta.flatten(-2)]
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

    def _action(self, obs, scan, noise_std=0., *, noise=None):
        action = self.policy(obs, scan)
        if noise is not None:
            if noise_std:
                raise ValueError("Choose either external action noise or noise_std")
            action = action + noise
        elif noise_std:
            action = action + noise_std * torch.randn_like(action)
        return self.task.clip_action(action)

    @torch.no_grad()
    def act(self, S, prev_action, phase, held=None, *, remaining=None, route=None, noise_std=0., noise=None):
        # Ignore a scorer's snapshot even when supplied by an older caller.
        obs = self.proprio(S, prev_action, phase, remaining, route=route)
        scan = self._scan(S, obs)
        if noise is not None:
            return self._action(obs, scan, noise_std, noise=noise)
        return self._action(obs, scan, noise_std)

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
        if idx is None:
            idx = self._starts(batch)
        N = batch["done"].shape[1]
        time, env = idx // N, idx % N
        S = tuple(x[time, env] for x in batch["s"])
        prev, phase, contact = (batch[key][time, env] for key in ("prev_action", "phase", "contact"))
        # Bind each imagined trajectory to its sampled episode, including
        # contact-prioritized replay and split policy batches. No future labels.
        dr = {k: v[time, env] for k, v in batch.items() if k.startswith("dr_") or k == "wheel_params"}
        previous_state, previous_target = None, dr.get("dr_prev_target")
        route = batch["route"][time, env] if "route" in batch else None
        held = batch["held"][time, env] if "held" in batch else None
        if self.task.forward_start:
            # Only the observations preceding the sampled action are available.
            history = (batch["forward_history"][time, env] if "forward_history" in batch
                       else empty_history(phase))
        remaining = batch["remaining"][time, env] if "remaining" in batch else torch.full_like(phase, 18.)
        decision = self.task.aim(S[0], S[1], phase, held)
        obs = self.proprio(S, prev, phase, remaining, route=route)
        scan = self._scan(S, obs)
        features = [self._critic_features(S, prev, phase, contact, scan, remaining=remaining, route=route, decision=decision)]
        rewards, dones, events, hazards = [], [], [], []
        use_cost = self.task.contact_cost_scale > 0 and self.task.toy_field is not None
        schedule = getattr(self.task, "_reward_schedule", None) or self.task.schedule
        contact_scale = getattr(schedule, "contact", self.task.contact_cost_scale)
        previous_occupancy = 0.0
        # A replay seed may start midway through a scrape. Read only past labels.
        previous_hit = torch.zeros((*phase.shape, 2, 4), device=phase.device, dtype=torch.bool)
        if "wheel_toy_hit" in batch:
            prior = (time - 1).clamp_min(0)
            valid = (time > 0) & ~batch["done"][prior, env].bool()
            previous_hit = batch["wheel_toy_hit"][prior, env] & valid[..., None, None]
        wheel_events, stumbles = [], []
        costs = []
        use_risk = self.toy_risk_mode == "expected" and bool(self.task.toys)
        if use_risk:
            head = self.models["toy_risk"]
            mix = head.mix()
        window = {}
        for _ in range(self.horizon):
            measured = _observed(S, dr, previous_state)
            if measured is not S:
                obs = self.proprio(measured, prev, phase, remaining, route=route)
                scan = self._scan(measured, obs)
            action = self._action(obs, scan)
            terrain, geo = self.task.wm_inputs(S)
            geo = wheel_dynamics.with_episode(geo, dr.get("wheel_params"))
            applied = wheel_dynamics.effective_action(self.task, action, phase, previous_target, dr.get("dr_delay"))
            previous_state = S
            if "dr_delay" in dr:
                previous_target = self.task.targets(self.task.advance(phase), action)
            S1, logits, force, _, wheel = self.wm.step_full(S, terrain, applied, prev, phase, geo, True)
            next_contact = logits.sigmoid()
            if self.task.forward_start:
                window["net_vx"], history = advance_history(history, S1[0][..., 0] - S[0][..., 0])
            reward, done, event, info = self.task.reward(
                S, S1, action, prev, phase, contact, next_contact, sweep=use_cost, held=held, return_endpoint=True,
                decision=decision, remaining=remaining, route=route, return_toy_gaps=use_risk, **window,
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
            if use_cost:
                cost, previous_occupancy = imagined_cost(
                    body_gaps(info["probe_gaps"]), force, previous_occupancy, DT, wheel=wheel,
                )
                stumble = schedule.wheel * wheel_dynamics.stumble_cost(wheel["hit"])
                stumbles.append(stumble.detach())
                cost = contact_scale * cost + stumble
                reward = reward - cost
                costs.append(cost.detach())
            S, prev, phase, contact = S1, action, self.task.advance(phase), next_contact
            held = decision
            remaining = (remaining - DT).clamp_min(0.)
            # Use the predicted pose. Recorded arrivals would leak future outcomes.
            route = advance_route(route, S1)
            decision = self.task.aim(S[0], S[1], phase, held)
            obs = self.proprio(S, prev, phase, remaining, route=route)
            scan = self._scan(S, obs)
            features.append(self._critic_features(
                S, prev, phase, contact, scan, remaining=remaining, route=route, decision=decision,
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
        metrics["imagined_wheel_cut_share"] = (torch.stack(wheel_events) & alive).sum() / alive.sum()
        if self.task.contact_cost_scale > 0:
            metrics["imagined_wheel_stumble_cost"] = (
                (torch.stack(stumbles) * alive).sum() / alive.sum() if stumbles else rewards.new_zeros(())
            )
            metrics["imagined_toy_cost"] = (
                (torch.stack(costs) * alive).sum() / alive.sum() if costs else rewards.new_zeros(())
            )
        metrics["imagined_alive_steps"] = alive.sum()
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
                if self.actor_graph.required or self.device.type != "cuda" or self.imagination_microbatch <= 1:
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
        if self.actor_graph.required:
            raise RuntimeError("Cannot split a required Actor CUDA graph into eager microbatches")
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

    def _update_policy_and_critic(self, batch):
        task, critic = self.task, self.critic
        with torch.no_grad():
            remaining = batch.get("remaining")
            next_remaining = None if remaining is None else (remaining - DT).clamp_min(0.)
            # Reuse exactly the current-state target scored by the collector.
            X = self._critic_features(
                batch["s"], batch["prev_action"], batch["phase"], batch["contact"],
                held=batch.get("held"), remaining=remaining, route=batch.get("route"), decision=batch.get("next_held"),
            )
            X1 = self._critic_features(
                batch["next_s"], batch["action"], task.advance(batch["phase"]), batch["next_contact"],
                held=batch.get("next_held"), remaining=next_remaining, route=batch.get("next_route"),
            )
            critic.norm.update(X)
            if not self.fpm_active:
                # The last 8 scan coordinates are constant during bootstrap.
                # Keep a 5 cm scale for the first predicted centres at handover.
                end = PROPRIO_DIM + CRITIC_SCAN_DIM + NUM_FEET + self.policy.extra_norm.mean.numel()
                critic.norm.var[end - 8:end].clamp_min_(.05**2)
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
        """Fit models from real transitions. Keep policy starts on the live rollout."""
        if self.toy_risk_mode == "off" and "toy_risk" in self.models:
            # A risk checkpoint may have been loaded for inference by a legacy runner.
            raise ValueError("Resume a toy-risk checkpoint with its original strict --toy-risk mode")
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
                self.policy.extra_norm.update(self._scan(measured, obs))
                if not self.fpm_active:
                    self.policy.extra_norm.var[-8:].clamp_min_(.05**2)
            stats.update(self._update_policy_and_critic(batch))
        return dict(zip(stats, torch.stack(tuple(stats.values())).tolist()), wheel_wm_version=WHEEL_WM_VERSION)

    def state_dict(self):
        state = {name: model.state_dict() for name, model in self.models.items()}
        state["action_contract"] = ACTION_CONTRACT
        state["gait"] = self.task.gait.name
        state["wheel_wm_version"] = WHEEL_WM_VERSION
        state["fpm_active"] = self.fpm_active
        state["optimizers"] = {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()}
        return state

    def load_state_dict(self, state):
        if state.get("action_contract") != ACTION_CONTRACT:
            raise ValueError(f"Incompatible action contract. Start fresh or load a {ACTION_CONTRACT} checkpoint.")
        if state.get("gait") != self.task.gait.name:
            raise ValueError(f"Incompatible gait. Expected {self.task.gait.name}.")
        if state["policy"]["obs_norm.mean"].numel() != PROPRIO_DIM:
            raise ValueError("Checkpoint waypoint observation size differs from this policy")
        if state["policy"]["extra_norm.mean"].numel() != self.policy.extra_norm.mean.numel():
            raise ValueError("Checkpoint scan size differs from this policy")
        if state.get("wheel_wm_version") != WHEEL_WM_VERSION:
            raise ValueError("Wheel WM revision differs. Use --init-from for an older direct Trot policy.")
        # Evaluation can inspect a trained head without turning on training logic.
        if "toy_risk" in state:
            self._add_risk_head()
        elif self.toy_risk_mode != "off":
            raise ValueError("Active toy risk requires a matching risk checkpoint")
        else:
            self.configure_toy_risk("off")
        self.fpm_active = state.get("fpm_active", True)
        for name, model in self.models.items():
            model.load_state_dict(state[name])
            self.optimizers[name].load_state_dict(state["optimizers"][name])
