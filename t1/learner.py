"""Train a QYRO T1 policy by differentiating through ETH ANYmal imagination."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from . import robot, world_reference
from .foot_scan import scan_metrics
from .sim import DT
from .eth.foothold import FootholdPredictor, foothold_labels
from .eth.networks import NUM_FEET, NUM_JOINTS, Critic, ImpulseWorldModel, Policy
from .eth.returns import event_return, lambda_returns
from .eth.rotations import yaw_mat
from .task import TROT_CLEARANCE
from .toy_risk import RISK_MODES, ToyRisk, expected_reward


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


class Learner:
    """Fit the world model, foothold predictor and critic, then update the policy with BPTT."""

    def __init__(self, task, device, hidden: int = 1024, horizon: int = HORIZON, lr: float = 3e-4):
        if horizon != HORIZON:
            raise ValueError("T1 requires exactly 32 imagination steps")
        self.task = task
        self.device = torch.device(device)
        self.horizon = HORIZON
        self.gamma, self.lam = 0.99, 0.95
        self.wm_window = 8
        self.wm_batch = 256
        self.policy_batch = 2048
        self._build(hidden, lr, legacy=False)
        self.error_floor = torch.tensor(ERR_FLOOR, device=self.device)

    def _build(self, hidden, lr, *, legacy, old_command=False):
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
        grad = nn.utils.clip_grad_norm_(self.models[name].parameters(), 1.0)
        if torch.isfinite(grad):
            opt.step()
        return grad.detach()

    def proprio(self, S, prev, phase, remaining=None):
        return self.task.proprio(S, prev, phase, remaining, legacy=not self.world_ik)

    def _scan(self, S, obs, held=None, *, decision=None, phase=None):
        if not self.world_ik and obs.shape[-1] == PROPRIO_DIM:
            obs = self.proprio(S, obs[..., 37:49], torch.atan2(obs[..., 49], obs[..., 50]) / (2 * torch.pi))
        # ETH detaches the predicted scan centers while retaining the terrain lookup gradients.
        local = self.fpm(obs).detach()
        heading = yaw_mat(S[1])[..., :2, :2]
        offsets = local @ heading.transpose(-1, -2)
        if self.legacy:
            return self.task.scan(S, offsets, legacy=True)
        heights = self.task.scan(S, offsets)
        # FPM predicts displacement from each sole. Express both sets of XY
        # in the same yaw-local base frame, keeping the patch centers unchanged.
        p, R = S[:2]
        world = self.task.feet(S)[..., :2] + offsets
        predicted = (world - p[..., None, :2]) @ heading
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

    def _critic_features(self, S, previous, phase, contact, scan=None, held=None, remaining=None):
        obs = self.proprio(S, previous, phase, remaining)
        parts = [obs, self.task.critic_scan(S), contact]
        if not self.legacy:
            parts.append(self._scan(S, obs, held, phase=phase) if scan is None else scan)
            # Closest forefoot, front shank and other body clearances (metres).
            if self.task.toy_field is None:
                gaps = obs.new_full((*obs.shape[:-1], 3), 0.2)
            else:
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
    def act(self, S, prev_action, phase, held=None, *, remaining=None, noise_std=0.):
        obs = self.proprio(S, prev_action, phase, remaining)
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
        idx = torch.randperm(T * N, device=self.device)[:self.wm_batch]
        time, env = idx // N, idx % N
        S = tuple(x[time, env] for x in batch["s"])
        terrain, geo = self.task.wm_inputs(S)
        with torch.no_grad():
            successors = tuple(x[time, env] for x in batch["next_s"])
            wm.in_norm.update(wm.inputs(S, terrain, batch["action"][time, env], batch["prev_action"][time, env], batch["phase"][time, env]))
            wm.out_norm.update(wm.targets(S, successors))
        scale = torch.maximum(wm.out_norm.std(), self.error_floor)
        valid = torch.ones_like(time, dtype=torch.bool)
        stats = []
        count = torch.zeros((), device=self.device)
        for offset in range(min(self.wm_window, T)):
            step = (time + offset).clamp(max=T - 1)
            valid = valid & (time + offset < T)
            a, prev, phase = (batch[key][step, env] for key in ("action", "prev_action", "phase"))
            if offset:
                terrain, geo = self.task.wm_inputs(S)
            S, logits, force, load = wm.step_full(S, terrain, a, prev, phase, geo)
            successors = tuple(x[step, env] for x in batch["next_s"])
            target_force = batch["forces"][step, env]
            target_load = (target_force.norm(dim=-1) > 1.0).to(force.dtype)
            dyn = (wm.targets(successors, S) / scale).square().mean(-1)
            force_loss = ((force - target_force) / wm.F0).square().sum(-1).mean(-1)
            load_loss = F.binary_cross_entropy(load.clamp(1e-5, 1.0 - 1e-5), target_load, reduction="none").mean(-1)
            contact_acc = ((logits > 0) == (batch["next_contact"][step, env] > 0.5)).float().mean(-1)
            force_err = (force - target_force).norm(dim=-1).mean(-1)
            stats.append((torch.stack((dyn, force_loss, load_loss, contact_acc, force_err)) * valid).sum(-1))
            count += valid.sum()
            valid = valid & ~batch["done"][step, env]
            # Keep invalid windows at the recorded state, preventing unbounded extrapolation across a reset.
            S = tuple(torch.where(valid.view(-1, *([1] * (x.ndim - 1))), x, y) for x, y in zip(S, successors))
        dyn, force_loss, load_loss, contact_acc, force_err = torch.stack(stats).sum(0) / count
        loss = dyn + force_loss + load_loss
        self._step("wm", loss)
        return dict(wm_loss=loss.detach(), wm_dyn=dyn.detach(), wm_force=force_loss.detach(), wm_load=load_loss.detach(),
                    contact_accuracy=contact_acc.detach(), force_error_n=force_err.detach())

    def _update_footholds(self, batch, obs):
        with torch.no_grad():
            S, S1 = batch["s"], batch["next_s"]
            label, valid = foothold_labels(
                self.task.feet(S), self.task.feet(S1), S[1], batch["contact"], batch["next_contact"], batch["done"],
            )
            mask = valid.any(dim=-1)
            states = obs[mask]
            self.fpm.norm.update(states)
        if states.shape[0] == 0:
            zero = obs.new_zeros(())
            return dict(fpm_loss=zero, fpm_xy_error_m=zero, fpm_label_share=zero)
        valid = valid[mask]
        error = self.fpm(states) - label[mask]
        huber = F.huber_loss(error, torch.zeros_like(error), reduction="none", delta=0.01).mean(-1)
        loss = (huber * valid).sum() / valid.sum()
        self._step("fpm", loss)
        return dict(fpm_loss=loss.detach(), fpm_xy_error_m=(error.detach().norm(dim=-1) * valid).sum() / valid.sum(),
                    fpm_label_share=valid.sum() / label[..., 0].numel())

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

    def _imagine(self, batch):
        if not self.world_ik:
            raise ValueError("Old action contracts are evaluation-only. Start a fresh world IK run.")
        T, N = batch["done"].shape
        # Keep the imagination batch fixed even on small pilot rollouts.
        if T * N < self.policy_batch:
            idx = torch.randint(T * N, (self.policy_batch,), device=self.device)
        else:
            idx = torch.randperm(T * N, device=self.device)[:self.policy_batch]
        time, env = idx // N, idx % N
        S = tuple(x[time, env] for x in batch["s"])
        prev, phase, contact = (batch[key][time, env] for key in ("prev_action", "phase", "contact"))
        held = batch["held"][time, env] if "held" in batch else None
        remaining = batch["remaining"][time, env] if "remaining" in batch else torch.full_like(phase, 18.)
        last = batch["prev_residual"][time, env] if "prev_residual" in batch else torch.zeros_like(prev)
        decision = world_reference.prepare(self.task, S, phase, held)
        obs = self.proprio(S, prev, phase, remaining)
        scan = self._scan(S, obs, decision=decision)
        features = [self._critic_features(S, prev, phase, contact, scan, remaining=remaining)]
        rewards, dones, events, hazards = [], [], [], []
        use_risk = self.toy_risk_mode == "expected" and bool(self.task.toys)
        if use_risk:
            head = self.models["toy_risk"]
            mix = head.mix()
        for _ in range(self.horizon):
            residual = self.policy(obs, scan)
            action, valid, base = world_reference.compose(
                self.task, S, phase, decision, residual, return_base=True,
            )
            terrain, geo = self.task.wm_inputs(S)
            S1, logits, _, _ = self.wm.step_full(S, terrain, action, prev, phase, geo)
            next_contact = logits.sigmoid()
            reward, done, event, info = self.task.reward(
                S, S1, action, prev, phase, contact, next_contact, return_toy_gaps=use_risk, held=held,
                decision=decision, reference_action=base, ik_valid=valid, prev_residual=last, remaining=remaining,
            )
            done = done | (remaining <= DT + 1e-6)
            if use_risk:
                # Freeze head weights, not the path through geometry to the action.
                h = mix * head(info["toy_gaps"]).sigmoid()
                reward = expected_reward(reward, info, h)
                hazards.append(h)
            S, prev, phase, contact = S1, action, self.task.advance(phase), next_contact
            held, last = decision, info["residual"]
            remaining = (remaining - DT).clamp_min(0.)
            decision = world_reference.prepare(self.task, S, phase, held)
            obs = self.proprio(S, prev, phase, remaining)
            scan = self._scan(S, obs, decision=decision)
            features.append(self._critic_features(S, prev, phase, contact, scan, remaining=remaining))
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
        metrics = dict(bptt_steps=rewards.new_tensor(len(dones)),
                       imagination_batch=rewards.new_tensor(len(idx)),
                       wm_window=rewards.new_tensor(self.wm_window),
                       imagined_return=objective.mean().detach(),
                       imagined_reward=(rewards.detach() * alive).sum() / alive.sum(),
                       imagined_done_share=(dones & alive).sum() / alive.sum(),
                       imagined_event_share=(events & alive).sum() / alive.sum())
        if hazard is not None:
            # Weight the imagined critic by survival to the START of each step.
            h = hazard.detach()
            alive = alive * torch.cat((torch.ones_like(h[:1]), (1.0 - h[:-1]).cumprod(0)))
            metrics.update(risk_mix=mix, imagined_hazard=(h * alive).sum() / alive.sum())
        elif self.toy_risk_mode == "expected":
            metrics.update(risk_mix=rewards.new_zeros(()), imagined_hazard=rewards.new_zeros(()))
        return -objective.mean(), X[:-1].detach(), target, alive, metrics

    def _update_policy_and_critic(self, batch):
        task, critic = self.task, self.critic
        with torch.no_grad():
            remaining = batch.get("remaining")
            next_remaining = None if remaining is None else (remaining - DT).clamp_min(0.)
            X = self._critic_features(
                batch["s"], batch["prev_action"], batch["phase"], batch["contact"],
                held=batch.get("held"), remaining=remaining,
            )
            X1 = self._critic_features(
                batch["next_s"], batch["action"], task.advance(batch["phase"]), batch["next_contact"],
                held=batch.get("next_held"), remaining=next_remaining,
            )
            critic.norm.update(X)
            values = critic(X1)
            real_target = lambda_returns(batch["reward"], batch["done"], values, self.gamma, self.lam)
        frozen = (self.wm, critic, self.fpm)
        if self.toy_risk_mode == "expected":
            frozen += (self.models["toy_risk"],)
        for module in frozen:
            module.requires_grad_(False)
        try:
            policy_loss, imag_X, imag_target, alive, stats = self._imagine(batch)
            stats["policy_grad"] = self._step("policy", policy_loss)
        finally:
            for module in frozen:
                module.requires_grad_(True)

        real_loss = F.mse_loss(critic(X), real_target)
        imag_error = (critic(imag_X) - imag_target).square()
        imag_loss = (imag_error * alive).sum() / alive.sum()
        critic_loss = 0.5 * (real_loss + imag_loss)
        self._step("critic", critic_loss)
        return dict(**stats, policy_loss=policy_loss.detach(), critic_loss=critic_loss.detach())

    def update(self, batch) -> dict[str, float]:
        """Update from time-major real transitions whose successors precede simulator resets."""
        if not self.world_ik:
            raise ValueError("Old action contracts are evaluation-only. Start a fresh world IK run.")
        if self.toy_risk_mode == "off" and "toy_risk" in self.models:
            # A risk checkpoint may have been loaded for inference by a legacy runner.
            raise ValueError("Resume a toy-risk checkpoint with its original strict --toy-risk mode")
        scan = scan_metrics(self, training=True)
        if batch["done"].numel() == 0:
            raise ValueError("The learner requires at least one transition")
        batch = {key: tuple(x.detach() for x in value) if isinstance(value, tuple) else value.detach()
                 for key, value in batch.items()}
        # Contacts arrive either as boolean flags or floating-point indicators.
        batch["contact"] = batch["contact"].float()
        batch["next_contact"] = batch["next_contact"].float()
        stats = self._fit_risk(batch) if self.toy_risk_mode != "off" else {}
        stats.update(self._update_world_model(batch))
        with torch.no_grad():
            obs = self.proprio(batch["s"], batch["prev_action"], batch["phase"], batch.get("remaining"))
        stats.update(self._update_footholds(batch, obs))
        with torch.no_grad():
            self.policy.obs_norm.update(obs)
            self.policy.extra_norm.update(self._scan(batch["s"], obs, batch.get("held"), phase=batch["phase"]))
        stats.update(self._update_policy_and_critic(batch))
        return dict(zip(stats, torch.stack(tuple(stats.values())).tolist()), **scan)

    def state_dict(self):
        state = {name: model.state_dict() for name, model in self.models.items()}
        if self.world_ik:
            state["action_contract"] = world_reference.CONTRACT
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
        for name, model in self.models.items():
            model.load_state_dict(state[name])
            self.optimizers[name].load_state_dict(state["optimizers"][name])
