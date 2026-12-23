"""Train a QYRO T1 policy by differentiating through ETH ANYmal imagination."""

from __future__ import annotations

import warnings

import torch
from torch import nn
from torch.nn import functional as F

from .actor_graph import ActorGraph, count
from .physics_context import PHYSICS_DIM
from .physics_wm import MODES, VERSION as PHYSICS_VERSION
from .precision_mode import configure as configure_precision
from . import robot, wheel_dynamics, world_reference
from .contact_cost import body_gaps, imagined_cost
from .contact_geometry import grouped_gaps
from .contact_risk import ClosingRisk, ContactRisk, hit_cost
from .feedback import delay_state, noisy_state
from .sim import DT
from .waypoints import advance as advance_route
from .eth.foothold import FootholdPredictor, foothold_labels
from .eth.networks import NUM_FEET, NUM_JOINTS, Critic, ImpulseWorldModel, Policy
from .eth.returns import event_return, lambda_returns
from .eth.rotations import yaw_mat
from .foot_scan import FOOT_SCAN_DIM, LEGACY_AXIS, scan_metrics


WHEEL_WM_VERSION = 1
PROPRIO_DIM = 56
OLD_PROPRIO_DIM = 54
HORIZON = 32
LEGACY_HEIGHT_DIM = NUM_FEET * LEGACY_AXIS[2] ** 2
POLICY_SCAN_DIM = FOOT_SCAN_DIM + 2 * 8  # patch heights, predicted XY, safe minus predicted XY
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

    def __init__(self, task, device, hidden: int = 1024, horizon: int = HORIZON, lr: float = 3e-4,
                 *, physics_mode="baseline"):
        if physics_mode not in MODES:
            raise ValueError(f"Unknown physics mode {physics_mode}")
        self.physics_mode = physics_mode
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

    @property
    def scan_patch(self):
        # Different checkpoints can share one evaluation task and keep their own scan sizes.
        return self.task.legacy_patch if self.coarse_scan else self.task.patch

    def _build(self, hidden, lr, *, legacy, old_command=False, coarse_scan=False):
        self.world_ik = not (legacy or old_command)
        self.proprio_dim = PROPRIO_DIM if self.world_ik else OLD_PROPRIO_DIM
        self.legacy = legacy
        self.fpm_active = True
        self.wm_available = True
        self.coarse_scan = legacy or coarse_scan
        task = self.task
        self.wm = ImpulseWorldModel(task.wm_dim, (hidden,) * 3, task.joint_mask)
        self.physics_dim = 0 if self.physics_mode == "baseline" else PHYSICS_DIM
        if self.physics_dim:
            self.wm.enable_drive(self.physics_mode)
        self.wm.to(self.device)
        fpm_hidden = hidden if legacy else 128
        self.fpm = FootholdPredictor(self.proprio_dim, (fpm_hidden,) * 2).to(self.device)
        extra = NUM_FEET * len(self.scan_patch) + (0 if legacy else 16)
        if task.smooth:
            self.policy = SmoothPolicy(task, self.proprio_dim, extra, (512, 256, 128)).to(self.device)
        else:
            self.policy = Policy(self.proprio_dim, extra, (hidden,) * 2 if legacy else (512, 256, 128)).to(self.device)
        critic_dim = self.proprio_dim + CRITIC_SCAN_DIM + NUM_FEET
        if not legacy:
            critic_dim += extra + 3
        self.critic = Critic(critic_dim, (hidden,) * 2 if legacy else (512, 256)).to(self.device)
        self.models = {"wm": self.wm, "fpm": self.fpm, "policy": self.policy, "critic": self.critic}
        self.net_precision = configure_precision(self.models, self.device)
        self.optimizers = {name: torch.optim.Adam(model.parameters(), lr=lr) for name, model in self.models.items()}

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
        # Keep world-IK planning. Only the centre of the four height patches
        # and the matching target deltas follow ETH's FPM bootstrap.
        p, R = S[:2]
        heading = yaw_mat(R)[..., :2, :2]
        feet = self.task.feet(S)[..., :2]
        if self.fpm_active:
            offsets = self.fpm(obs).detach() @ heading.transpose(-1, -2)
            world = feet + offsets
            predicted = (world - p[..., None, :2]) @ heading
        else:
            predicted = self.task.envelope.center.expand(*p.shape[:-1], -1, -1)
            world = p[..., None, :2] + predicted @ heading.transpose(-1, -2)
            offsets = world - feet
        heights = self.task.scan(S, offsets, patch=self.scan_patch)
        if self.legacy:
            return heights
        if decision is not None:
            target, valid = decision[..., :2], decision[..., 2] > 0
        else:
            # Bound candidate search memory for time-major real rollouts.
            positions = p.reshape(-1, 3).split(2048)
            rotations = R.reshape(-1, 3, 3).split(2048)
            if self.world_ik or self.task.smooth:
                if phase is None:
                    phase = torch.atan2(obs[..., 49], obs[..., 50]) / (2 * torch.pi)
                phases = phase.reshape(-1).split(2048)
                locks = held[..., :3].reshape(-1, 4, 3).split(2048) if held is not None else [None] * len(phases)
                chunks = zip(positions, rotations, phases, locks)
                if self.task.adaptive_speed:
                    # The five waypoint channels end in sin, cos, time.
                    cosines = obs[..., -2].reshape(-1).split(2048)
                    plans = [self.task.aim(*a, pace=self.task.pace(a[0], a[1], co))
                             for a, co in zip(chunks, cosines)]
                else:
                    plans = [self.task.aim(*a) for a in chunks]
                plan = torch.cat(plans).reshape(*world.shape[:-1], 3)
                target, valid = plan[..., :2], plan[..., 2] > 0
            else:
                targets, masks = zip(*(self.task.safe_target(pos, rot) for pos, rot in zip(positions, rotations)))
                target = torch.cat(targets).reshape_as(world)
                valid = torch.cat(masks).reshape(world.shape[:-1])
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
                gaps = grouped_gaps(gap)
            parts.append(gaps.clamp(-0.2, 0.2))
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def act(self, S, prev_action, phase, held=None, *, remaining=None, route=None, noise_std=0.):
        obs = self.proprio(S, prev_action, phase, remaining, route=route)
        if not self.world_ik:
            return self.policy(obs, self._scan(S, obs, held))
        plan = world_reference.prepare(self.task, S, phase, held, route=route)
        residual = self.policy(obs, self._scan(S, obs, decision=plan))
        if noise_std:
            residual = residual + noise_std * torch.randn_like(residual)
        return world_reference.compose(self.task, S, phase, plan, residual)[0]

    def _physics_latent(self, dr):
        if not self.physics_dim:
            return None
        if not all(k in dr for k in ("dr_physics", "dr_delay", "dr_prev_target", "wheel_params")):
            raise ValueError("Physics WM requires per-episode deploy parameters and command history")
        return self.wm.drive.encode(dr["dr_physics"])

    def _transition(self, state, action, previous, phase, dr, previous_target, latent, *, inputs=None):
        """Same delayed command and physics for supervised fits, BPTT and probes."""
        terrain, geo = self.task.wm_inputs(state) if inputs is None else inputs
        geo = wheel_dynamics.with_episode(geo, dr.get("wheel_params"))
        delay = dr.get("dr_delay")
        if self.physics_dim:
            target = self.task.targets(self.task.advance(phase), action)
            applied, features = self.wm.drive(state, target, previous_target, delay, dr["dr_physics"], latent)
            geo = dict(geo, drive_features=features)
        else:
            target = self.task.targets(self.task.advance(phase), action) if delay is not None else None
            applied = wheel_dynamics.effective_action(self.task, action, phase, previous_target, delay)
        return self.wm.step_full(state, terrain, applied, previous, phase, geo, True), target

    def predict_transition(self, state, action, prev_action, phase, dr, previous_target):
        """Open-loop diagnostic with the same differentiable actuator path as training."""
        prediction, _ = self._transition(state, action, prev_action, phase, dr, previous_target,
                                         self._physics_latent(dr))
        return prediction[0]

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
            if self.physics_dim:
                if "dr_physics" not in batch:
                    raise ValueError("Missing dr_physics in WM replay")
                target = self.task.targets(self.task.advance(batch["phase"][time, env]), batch["action"][time, env])
                a = wm.drive.torques(S[4], S[5], target, batch["dr_prev_target"][time, env],
                                      batch["dr_delay"][time, env], batch["dr_physics"][time, env]).mean(-2)
            else:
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
        # Gather after contact balancing. The physical context is fixed
        # until done and subsequent losses are masked. Share one code across
        # the window while reading command history from the individual rows.
        context = batch["dr_physics"][time, env] if self.physics_dim else None
        latent, diagnostics = None, {}
        for offset in range(min(self.wm_window, T)):
            step = (time + offset).clamp(max=T - 1)
            valid = valid & (time + offset < T)
            action, prev, phase = (batch[key][step, env] for key in ("action", "prev_action", "phase"))
            dr = {k: batch[k][step, env] for k in ("wheel_params", "dr_prev_target", "dr_delay") if k in batch}
            if context is not None:
                dr["dr_physics"] = context
                if offset == 0:
                    latent = self._physics_latent(dr)
                    if latent is not None:
                        diagnostics["wm_dr_latent_std"] = latent.detach().std(dim=0, correction=0).mean()
            prediction, _ = self._transition(
                S, action, prev, phase, dr, dr.get("dr_prev_target"), latent,
                inputs=None if offset else (terrain, geo),
            )
            S, logits, force, load, wheel = prediction
            successors = tuple(x[step, env] for x in batch["next_s"])
            target_force = batch["forces"][step, env]
            # Preserve the eleven original single-contact targets. RL/RR
            # have five physical force labels each, never a summed-force loss.
            reference = torch.cat((target_force[..., :2, :], target_force[..., 4:, :]), -2)
            predicted = torch.cat((force[..., :2, :], force[..., 4:, :]), -2)
            prob = torch.cat((load[..., :2], load[..., 4:]), -1)
            target_load = (reference.norm(dim=-1) > 1.0).float()
            dyn = (wm.targets(successors, S) / scale).square().mean(-1)
            if offset == 0 and latent is not None and "dr_intensity" in batch:
                # Sums + counts aggregate correctly even with no weak starts.
                full = batch["dr_intensity"][time, env].reshape(-1) > .5
                for name, mask in (("full", full), ("weak", ~full)):
                    diagnostics[f"wm_{name}_starts"] = mask.float().sum()
                    diagnostics[f"wm_{name}_dyn1_sum"] = (dyn.detach() * mask).sum()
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
        if latent is not None:
            # After global clipping, before any Actor work. No host sync.
            grads = [p.grad.norm() for p in wm.drive.encoder.parameters() if p.grad is not None]
            diagnostics["wm_dr_encoder_grad"] = torch.stack(grads).norm() if grads else grad.new_zeros(())
        return dict(wm_loss=loss.detach(), wm_dyn=dyn.detach(), wm_force=force_loss.detach(), wm_load=load_loss.detach(),
                    wm_grad=grad, wm_wheel_impact_fit=impulse_fit.detach(), wm_wheel_torque=torque_loss.detach(), wheel_torque_mae_nm=torque_mae.detach(),
                    wheel_speed_mae_rad_s=speed_mae.detach(), wm_wheel_force=wf.detach(), wm_wheel_load=wl.detach(), wm_wheel_hit=wh.detach(),
                    wheel_force_error_n=we.detach(), wheel_hit_brier=brier.detach(),
                    contact_accuracy=contact_acc.detach(), force_error_n=force_err.detach(), **diagnostics)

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

    def _add_risk(self, name):
        # Strict and old evaluation checkpoints retain their four-network state.
        closing = name == "hard_risk" and self.task.hard_hit_model == "closing"
        kind = ClosingRisk if closing else ContactRisk
        if name in self.models and not isinstance(self.models[name], kind):
            self.actor_graph.reset()
            del self.models[name], self.optimizers[name]
        if name not in self.models:
            head = kind().to(self.device)
            self.models[name] = head
            self.optimizers[name] = torch.optim.Adam(head.parameters(), lr=.01)
        return self.models[name]

    def _add_contact_risk(self):
        return self._add_risk("contact_risk")

    def _add_hard_risk(self):
        return self._add_risk("hard_risk")

    def _fit_contact_risk(self, batch):
        """Fit every real interval, with its original frequency and no resampling."""
        labels = batch["toy_hit"].float()
        gaps = batch["toy_gaps"]
        if labels.shape != batch["done"].shape or gaps.shape != (*labels.shape, 3):
            raise ValueError("Expected one hit label and three swept gaps per interval")
        if self.task.hard_hit_weight > 0 and ("hard_hit" not in batch or batch["hard_hit"].shape != labels.shape):
            raise ValueError("Expected one hard_hit toy peak label per interval")
        closing = self.task.hard_hit_weight > 0 and self.task.hard_hit_model == "closing"
        if closing and any(k not in batch or batch[k].shape != (*labels.shape, width)
                           for k, width in (("hard_gaps", 25), ("hard_closing", 25), ("dr_physics", PHYSICS_DIM))):
            raise ValueError("Expected paired hard_gaps, hard_closing and dr_physics for each interval")
        head = self._add_contact_risk()
        logits = head(gaps)
        # Pre-update probabilities avoid scoring the fit on its own update.
        predicted = logits.detach().sigmoid()
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        self._step("contact_risk", loss)
        hits = batch["toy_hit"].long().sum()
        head.positives.add_(hits)
        head.negatives.add_(labels.numel() - hits)
        stats = dict(
            risk_bce=loss.detach(), risk_brier=(predicted - labels).square().mean(),
            real_toy_rate=labels.mean(), predicted_toy_rate=predicted.mean(),
            risk_positives=head.positives.float(), risk_negatives=head.negatives.float(),
            risk_mix=head.mix(), contact_risk_cost=hit_cost(labels.mean(), self.task.contact_cost_scale),
        )
        if self.task.hard_hit_weight > 0:
            # P(hard) = P(contact) * P(hard | contact). A clear step is not
            # evidence of a light impact. Score both factors before fitting.
            hard = batch["hard_hit"].float()
            severity = self._add_hard_risk()
            if closing:
                logits = severity(batch["hard_gaps"], batch["hard_closing"], severity.condition(batch["dr_physics"]))
            else:
                logits = severity(gaps)
            conditional = logits.detach().sigmoid()
            joint = predicted * conditional
            n = hits.clamp_min(1)
            errors = F.binary_cross_entropy_with_logits(logits, hard, reduction="none")
            loss = (labels * errors).sum() / n
            if hits > 0:  # Don't move Adam momentum on a rollout with no supervision.
                self._step("hard_risk", loss)
            positives = (labels * hard).long().sum()
            fraction = positives.float() / n
            severity.positives.add_(positives)
            severity.negatives.add_(hits - positives)
            stats.update(
                hard_risk_samples=hits.float(), hard_risk_bce=loss.detach(),
                hard_risk_cond_base_brier=fraction * (1. - fraction),
                hard_risk_cond_brier=(labels * (conditional - hard).square()).sum() / n,
                hard_risk_brier=(joint - hard).square().mean(), predicted_hard_hit_rate=joint.mean(),
                hard_risk_positives=severity.positives.float(), hard_risk_negatives=severity.negatives.float(),
                hard_risk_mix=severity.mix(),
            )
        return stats

    def _starts(self, batch):
        size = batch["done"].numel()
        if size < self.policy_batch:
            return torch.randint(size, (self.policy_batch,), device=self.device)
        return torch.randperm(size, device=self.device)[:self.policy_batch]

    def _imagine(self, batch, idx=None):
        if not self.world_ik:
            raise ValueError("Old action contracts are evaluation-only. Start a fresh world IK run.")
        if not self.wm_available:
            raise ValueError("Legacy WM is evaluation-only. Use --init-from to retrain wheel dynamics.")
        if idx is None:
            idx = self._starts(batch)
        N = batch["done"].shape[1]
        time, env = idx // N, idx % N
        S = tuple(x[time, env] for x in batch["s"])
        prev, phase, contact = (batch[key][time, env] for key in ("prev_action", "phase", "contact"))
        # Bind each imagined trajectory to its sampled episode, including
        # contact-prioritized replay and split policy batches. No future labels.
        dr = {k: v[time, env] for k, v in batch.items() if k.startswith("dr_") or k == "wheel_params"}
        # Same lane and episode for all 32 steps. No future solver labels.
        latent = self._physics_latent(dr)
        previous_state, previous_target = None, dr.get("dr_prev_target")
        route = batch["route"][time, env] if "route" in batch else None
        held = batch["held"][time, env] if "held" in batch else None
        remaining = batch["remaining"][time, env] if "remaining" in batch else torch.full_like(phase, 18.)
        last = batch["prev_residual"][time, env] if "prev_residual" in batch else torch.zeros_like(prev)
        decision = world_reference.prepare(self.task, S, phase, held, route=route)
        obs = self.proprio(S, prev, phase, remaining, route=route)
        scan = self._scan(S, obs, decision=decision)
        features = [self._critic_features(S, prev, phase, contact, scan, remaining=remaining, route=route)]
        rewards, dones, events = [], [], []
        use_cost = self.task.contact_cost_scale > 0 and self.task.toy_field is not None
        risk = self.models.get("contact_risk") if use_cost else None
        severity = self.models.get("hard_risk") if risk is not None and self.task.hard_hit_weight > 0 else None
        if risk is not None:
            # Keep the same risk fitting and forward path in both trials.
            # Only its contribution to the differentiable return is switched.
            mix = risk.mix() * float(self.task.risk_feedback)
        schedule = getattr(self.task, "_reward_schedule", None) or self.task.schedule
        contact_scale = getattr(schedule, "contact", self.task.contact_cost_scale)
        if severity is not None:
            hard_scale = self.task.hard_hit_weight * contact_scale * mix * severity.mix()
            condition = severity.condition(dr["dr_physics"]) if isinstance(severity, ClosingRisk) else None
        previous_occupancy = 0.0
        # A replay seed may start midway through a scrape. Read only past labels.
        previous_hit = torch.zeros((*phase.shape, 2, 4), device=phase.device, dtype=torch.bool)
        if "wheel_toy_hit" in batch:
            prior = (time - 1).clamp_min(0)
            valid = (time > 0) & ~batch["done"][prior, env].bool()
            previous_hit = batch["wheel_toy_hit"][prior, env] & valid[..., None, None]
        wheel_events, stumbles, precision_rewards = [], [], []
        costs, risk_costs, hard_costs, deadline_rewards = [], [], [], []
        for _ in range(self.horizon):
            measured = _observed(S, dr, previous_state)
            if measured is S:
                plan = decision
            else:
                plan = world_reference.prepare(self.task, measured, phase, held, route=route)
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
            prediction, previous_target = self._transition(S, action, prev, phase, dr, previous_target, latent)
            previous_state = S
            S1, logits, force, _, wheel = prediction
            next_contact = logits.sigmoid()
            reward, done, event, info = self.task.reward(
                S, S1, action, prev, phase, contact, next_contact, sweep=use_cost, held=held, return_endpoint=True,
                decision=decision, reference_action=base, ik_valid=valid, prev_residual=last, remaining=remaining, route=route,
            )
            done = done | (remaining <= DT + 1e-6)
            if "precision_reward" in info:
                precision_rewards.append(info["precision_reward"].detach())
            if "route_deadline_reward" in info:
                deadline_rewards.append(info["route_deadline_reward"].detach())
            wheel_event, previous_hit = wheel_dynamics.rolling_impact(wheel["hit"], previous_hit)
            wheel_events.append(wheel_event)
            event = event | wheel_event
            if use_cost:
                cost, previous_occupancy = imagined_cost(
                    body_gaps(info["probe_gaps"]), force, previous_occupancy, DT, wheel=wheel,
                    event_weight=self.task.event_weight,
                )
                stumble = schedule.wheel * wheel_dynamics.stumble_cost(wheel["hit"])
                stumbles.append(stumble.detach())
                cost = contact_scale * cost + stumble
                reward = reward - cost
                costs.append(cost.detach())
                if risk is not None:
                    # Keep the action -> swept geometry derivative. A hit has
                    # no effect on survival, event cuts or the bootstrap discount.
                    gaps = grouped_gaps(info["probe_gaps"])
                    probability = risk(gaps).sigmoid()
                    risk_cost = hit_cost(mix * probability, contact_scale)
                    reward = reward - risk_cost
                    risk_costs.append(risk_cost.detach())
                    if severity is not None:
                        logit = (severity(info["probe_gaps"], info["probe_closing"], condition)
                                 if condition is not None else severity(gaps))
                        hard_cost = hard_scale * probability * logit.sigmoid()
                        reward = reward - hard_cost
                        hard_costs.append(hard_cost.detach())
            S, prev, phase, contact = S1, action, self.task.advance(phase), next_contact
            held, last = decision, info["residual"]
            remaining = (remaining - DT).clamp_min(0.)
            # Use the predicted pose. Recorded arrivals would leak future outcomes.
            route = advance_route(route, S1, finish_lead_m=self.task.finish_lead_m,
                                  fan_fov_deg=self.task.fan_fov_deg)
            decision = world_reference.prepare(self.task, S, phase, held, route=route)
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
        objective = event_return(rewards, dones, events, values, self.gamma)
        target = lambda_returns(rewards, dones, values, self.gamma, self.lam)
        alive = torch.cat((torch.ones_like(dones[:1]), (~dones[:-1]).cumprod(0).bool()), dim=0)
        metrics = dict(bptt_steps=rewards.new_full((), len(dones)),
                       imagination_batch=rewards.new_full((), len(idx)),
                       wm_window=rewards.new_full((), self.wm_window),
                       imagined_return=objective.mean().detach(),
                       imagined_reward=(rewards.detach() * alive).sum() / alive.sum(),
                       imagined_done_share=(dones & alive).sum() / alive.sum(),
                       imagined_event_share=(events & alive).sum() / alive.sum())
        metrics["imagined_wheel_cut_share"] = (torch.stack(wheel_events) & alive).sum() / alive.sum()
        if precision_rewards:
            metrics["imagined_precision_reward"] = (torch.stack(precision_rewards) * alive).sum() / alive.sum()
        if deadline_rewards:
            metrics["imagined_deadline_reward"] = (torch.stack(deadline_rewards) * alive).sum() / alive.sum()
        if hard_costs:
            metrics["imagined_hard_hit_cost"] = (torch.stack(hard_costs) * alive).sum() / alive.sum()
        if self.task.contact_cost_scale > 0:
            metrics["imagined_wheel_stumble_cost"] = (
                (torch.stack(stumbles) * alive).sum() / alive.sum() if stumbles else rewards.new_zeros(())
            )
            metrics["imagined_toy_cost"] = (
                (torch.stack(costs) * alive).sum() / alive.sum() if costs else rewards.new_zeros(())
            )
            metrics["imagined_contact_risk_cost"] = (
                (torch.stack(risk_costs) * alive).sum() / alive.sum() if risk_costs else rewards.new_zeros(())
            )
        return -objective.mean(), X[:-1].detach(), target, alive, metrics

    def _actor_backward(self, batch):
        """Split only the start dimension. Normalize and clip once per update."""
        starts = self._starts(batch)
        while True:
            try:
                return self._actor_chunks(batch, starts)
            except torch.cuda.OutOfMemoryError:
                if self.device.type != "cuda" or min(self.imagination_microbatch, len(starts)) <= 1:
                    raise
                # The eager priming pass can safely be discarded. Never retry a
                # failed capture/replay, or turn off a required Lab graph.
                if self.actor_graph.required and self.actor_graph.status != "warming":
                    raise
            # Outside the exception handler the failed autograd tape can be
            # freed. No optimizer has stepped. Retry all starts, never truncate.
            self.actor_graph.reset()
            self.optimizers["policy"].zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            size = min(self.imagination_microbatch, len(starts)) // 2
            if self.actor_graph.required:
                while len(starts) % size:
                    size -= 1
            self.imagination_microbatch = size
            warnings.warn(f"Actor OOM, retrying all {len(starts)} starts in chunks of "
                          f"{self.imagination_microbatch}", RuntimeWarning)

    def _actor_chunks(self, batch, starts):
        self.optimizers["policy"].zero_grad(set_to_none=True)
        if self.imagination_microbatch >= len(starts):
            x, target, mask, metrics = self.actor_graph.run(self, batch, starts)
            metrics.pop("imagined_alive_steps", None)
            metrics["imagination_microbatch"] = metrics["imagination_batch"]
            return x, target, mask, metrics
        graph = self.actor_graph
        if graph.required and len(starts) % self.imagination_microbatch:
            raise ValueError("A required Actor graph needs equally sized start groups")
        if graph.enabled and not graph.required:
            self.actor_graph.reset()
            self.actor_graph.status = "split_eager"
        outputs, reports, counts = None, [], []
        grads = {}
        groups = starts.split(self.imagination_microbatch)
        for i, ids in enumerate(groups):
            weight = len(ids) / len(starts)
            if graph.required:
                # Every replay overwrites the same gradient and output storage.
                # Accumulate into independent buffers before queuing the next one.
                self.optimizers["policy"].zero_grad(set_to_none=True)
                x, target, alive, metrics = graph.run(
                    self, batch, ids, first_chunk=i == 0, last_chunk=i == len(groups) - 1,
                )
                for p in self.policy.parameters():
                    if p.grad is not None:
                        if p not in grads:
                            grads[p] = p.grad.detach().mul(weight)
                        else:
                            grads[p].add_(p.grad.detach(), alpha=weight)
                metrics = {k: v.detach().clone() for k, v in metrics.items()}
            else:
                loss, x, target, alive, metrics = self._imagine(batch, ids)
                (loss * weight).backward()
                del loss
            if outputs is None:
                outputs = tuple(t.new_empty((t.size(0), len(starts), *t.shape[2:]))
                                for t in (x, target, alive))
            for dest, src in zip(outputs, (x, target, alive), strict=True):
                dest.narrow(1, i * self.imagination_microbatch, len(ids)).copy_(src.detach())
            reports.append(metrics)
            counts.append(alive.sum())
            del x, target, alive, src
        for p, grad in grads.items():
            p.grad = grad
        n = torch.stack(counts)
        sizes = torch.stack([r["imagination_batch"] for r in reports])
        stats = {}
        for k in reports[0]:
            weights = sizes if k in ("imagined_return", "bptt_steps", "wm_window") else n
            stats[k] = (torch.stack([r[k] for r in reports]) * weights).sum() / weights.sum()
        stats["imagination_batch"] = sizes.sum().float()
        stats["imagination_microbatch"] = sizes.max().float()
        return *outputs, stats

    def _update_policy_and_critic(self, batch):
        task, critic = self.task, self.critic
        with torch.no_grad():
            remaining = batch.get("remaining")
            next_remaining = None if remaining is None else (remaining - DT).clamp_min(0.)
            X = self._critic_features(
                batch["s"], batch["prev_action"], batch["phase"], batch["contact"],
                held=batch.get("held"), remaining=remaining, route=batch.get("route"),
            )
            X1 = self._critic_features(
                batch["next_s"], batch["action"], task.advance(batch["phase"]), batch["next_contact"],
                held=batch.get("next_held"), remaining=next_remaining, route=batch.get("next_route"),
            )
            critic.norm.update(X)
            if not self.fpm_active:
                # Account for the 8 waypoint deltas and 3 clearances after XY.
                critic.norm.var[-19:-11].clamp_min_(.05**2)
            values = critic(X1)
            real_target = lambda_returns(batch["reward"], batch["done"], values, self.gamma, self.lam)
            del X1, values
        frozen = (self.wm, critic, self.fpm)
        frozen += tuple(self.models[k] for k in ("contact_risk", "hard_risk") if k in self.models)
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
        if not self.world_ik or not self.wm_available:
            raise ValueError("Old action contracts or WM versions are evaluation-only. Use --init-from.")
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
        zero = wm_updates.new_zeros(())
        if model_only and replay is not None and len(data["done"]) <= 100:
            stats.update(fpm_loss=zero, fpm_xy_error_m=zero, fpm_label_share=zero, fpm_updates=zero)
        else:
            stats.update(self._update_footholds(data, fpm_steps))
        if not model_only and self.task.contact_cost_scale > 0 and self.task.toy_field is not None:
            stats.update(self._fit_contact_risk(batch))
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
                self.policy.extra_norm.update(self._scan(measured, obs, batch.get("held"), phase=batch["phase"]))
                if not self.fpm_active:
                    # The last 8 values are IK target deltas. Only the
                    # preceding FPM centres stay fixed throughout bootstrap.
                    self.policy.extra_norm.var[-16:-8].clamp_min_(.05**2)
                del measured, obs
            stats.update(self._update_policy_and_critic(batch))
        return dict(zip(stats, torch.stack(tuple(stats.values())).tolist()), **scan,
                    wheel_wm_version=WHEEL_WM_VERSION)

    def state_dict(self):
        state = {name: model.state_dict() for name, model in self.models.items()}
        if self.world_ik:
            state["action_contract"] = world_reference.CONTRACT
        if not self.wm_available:
            raise ValueError("Cannot save a model with uninitialized wheel dynamics")
        state["wheel_wm_version"] = WHEEL_WM_VERSION
        if self.physics_dim:
            state.update(physics_mode=self.physics_mode, physics_dim=self.physics_dim,
                         physics_version=PHYSICS_VERSION)
        state["fpm_active"] = self.fpm_active
        state["optimizers"] = {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()}
        return state

    def load_state_dict(self, state):
        width = state["policy"]["extra_norm.mean"].numel()
        legacy = width == LEGACY_HEIGHT_DIM
        coarse = width in (LEGACY_HEIGHT_DIM, LEGACY_HEIGHT_DIM + 16)
        if width != POLICY_SCAN_DIM and (not coarse or self.task.smooth):
            raise ValueError("Checkpoint scan size differs from this gait. Use a matching checkpoint.")
        dim = state["policy"]["obs_norm.mean"].numel()
        contract = state.get("action_contract")
        if (dim, contract) not in ((OLD_PROPRIO_DIM, None), (PROPRIO_DIM, world_reference.CONTRACT)):
            raise ValueError("Unrecognized waypoint or action contract")
        if legacy and dim != OLD_PROPRIO_DIM:
            raise ValueError("A heights-only policy requires the old command")
        mode = state.get("physics_mode", "baseline")
        if mode not in MODES or (mode != "baseline" and
                (state.get("physics_version") != PHYSICS_VERSION or state.get("physics_dim") != PHYSICS_DIM
                 or contract != world_reference.CONTRACT or state.get("wheel_wm_version") != WHEEL_WM_VERSION)):
            raise ValueError("Incompatible physics WM checkpoint")
        if (legacy != self.legacy or dim != self.proprio_dim or coarse != self.coarse_scan
                or mode != self.physics_mode):
            self.actor_graph.reset()
            self.physics_mode = mode
            self._build(state["wm"]["net.0.weight"].shape[0], 3e-4, legacy=legacy,
                        old_command=dim == OLD_PROPRIO_DIM, coarse_scan=coarse)
        if "hard_risk" in state:
            # Eval and student loaders construct a default Task before reading weights.
            self.task.hard_hit_model = "closing" if "raw_speed" in state["hard_risk"] else "gap"
        for name in ("contact_risk", "hard_risk"):
            if name in state:
                self._add_risk(name)
            else:
                self.models.pop(name, None)
                self.optimizers.pop(name, None)
        version = state.get("wheel_wm_version")
        if version not in (None, WHEEL_WM_VERSION):
            raise ValueError("Unknown wheel WM version")
        self.wm_available = version == WHEEL_WM_VERSION
        self.fpm_active = state.get("fpm_active", True)
        for name, model in self.models.items():
            if name == "wm" and not self.wm_available:
                continue
            model.load_state_dict(state[name])
            self.optimizers[name].load_state_dict(state["optimizers"][name])
