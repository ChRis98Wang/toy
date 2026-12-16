"""Train a QYRO T1 policy by differentiating through ETH ANYmal imagination."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from . import robot
from .task import ACTION_CONTRACT
from .contact_cost import body_gaps, imagined_cost
from .sim import DT
from .forward_history import advance_history, empty_history
from .eth.foothold import FootholdPredictor, foothold_labels
from .eth.networks import NUM_FEET, NUM_JOINTS, Critic, ImpulseWorldModel, Policy
from .eth.returns import event_return, lambda_returns
from .eth.rotations import yaw_mat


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


class Learner:
    """Fit WM and FPM, optimize the policy through imagination, then fit the critic."""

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
        self.error_floor = torch.tensor(ERR_FLOOR, device=self.device)
        self.proprio_dim = PROPRIO_DIM
        self.wm = ImpulseWorldModel(task.wm_dim, (hidden,) * 3, task.joint_mask).to(self.device)
        self.policy, self.fpm = build_actor_fpm(task)
        extra = self.policy.extra_norm.mean.numel()
        critic_dim = PROPRIO_DIM + CRITIC_SCAN_DIM + NUM_FEET + extra + 2 * NUM_FEET + 3
        self.critic = Critic(critic_dim, (512, 256)).to(self.device)
        self.models = {"wm": self.wm, "fpm": self.fpm, "policy": self.policy, "critic": self.critic}
        self.optimizers = {name: torch.optim.Adam(model.parameters(), lr=lr) for name, model in self.models.items()}

    def _step(self, name, loss):
        opt = self.optimizers[name]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.models[name].parameters(), 1.0)
        if torch.isfinite(grad):
            opt.step()
        return grad.detach()

    def proprio(self, S, prev, phase, remaining=None):
        return self.task.proprio(S, prev, phase, remaining)

    def _scan(self, S, obs, held=None, *, phase=None):
        """Terrain patches and predicted landing XY. No privileged targets."""
        # ETH detaches the predicted scan centers while retaining the terrain lookup gradients.
        local = self.fpm(obs).detach()
        heading = yaw_mat(S[1])[..., :2, :2]
        offsets = local @ heading.transpose(-1, -2)
        heights = self.task.scan(S, offsets)
        p = S[0]
        world = self.task.feet(S)[..., :2] + offsets
        predicted = (world - p[..., None, :2]) @ heading
        return torch.cat((heights, predicted.flatten(-2)), -1)

    def _critic_features(self, S, previous, phase, contact, scan=None, held=None, remaining=None, *, decision=None):
        obs = self.proprio(S, previous, phase, remaining)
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
    def act(self, S, prev_action, phase, held=None, *, remaining=None, noise_std=0., noise=None):
        # Ignore a scorer's snapshot even when supplied by an older caller.
        obs = self.proprio(S, prev_action, phase, remaining)
        scan = self._scan(S, obs)
        if noise is not None:
            return self._action(obs, scan, noise_std, noise=noise)
        return self._action(obs, scan, noise_std)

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

    def _imagine(self, batch):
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
        if self.task.forward_start:
            # Only the observations preceding the sampled action are available.
            history = (batch["forward_history"][time, env] if "forward_history" in batch
                       else empty_history(phase))
        remaining = batch["remaining"][time, env] if "remaining" in batch else torch.full_like(phase, 18.)
        decision = self.task.aim(S[0], S[1], phase, held)
        obs = self.proprio(S, prev, phase, remaining)
        scan = self._scan(S, obs)
        features = [self._critic_features(S, prev, phase, contact, scan, remaining=remaining, decision=decision)]
        rewards, dones, events = [], [], []
        use_cost = self.task.contact_cost_scale > 0 and self.task.toy_field is not None
        previous_occupancy = 0.0
        costs = []
        window = {}
        for _ in range(self.horizon):
            action = self._action(obs, scan)
            terrain, geo = self.task.wm_inputs(S)
            S1, logits, force, _ = self.wm.step_full(S, terrain, action, prev, phase, geo)
            next_contact = logits.sigmoid()
            if self.task.forward_start:
                window["net_vx"], history = advance_history(history, S1[0][..., 0] - S[0][..., 0])
            reward, done, event, info = self.task.reward(
                S, S1, action, prev, phase, contact, next_contact, sweep=use_cost, held=held,
                decision=decision, remaining=remaining, **window,
            )
            done = done | (remaining <= DT + 1e-6)
            if use_cost:
                cost, previous_occupancy = imagined_cost(
                    body_gaps(info["probe_gaps"]), force, previous_occupancy, DT,
                )
                cost = self.task.contact_cost_scale * cost
                reward = reward - cost
                costs.append(cost.detach())
            S, prev, phase, contact = S1, action, self.task.advance(phase), next_contact
            held = decision
            remaining = (remaining - DT).clamp_min(0.)
            decision = self.task.aim(S[0], S[1], phase, held)
            obs = self.proprio(S, prev, phase, remaining)
            scan = self._scan(S, obs)
            features.append(self._critic_features(S, prev, phase, contact, scan, remaining=remaining, decision=decision))
            rewards.append(reward)
            dones.append(done)
            events.append(event)
        X = torch.stack(features)
        rewards, dones, events = torch.stack(rewards), torch.stack(dones), torch.stack(events)
        values = self.critic(X[1:])
        objective = event_return(rewards, dones, events, values, self.gamma)
        target = lambda_returns(rewards, dones, values, self.gamma, self.lam)
        alive = torch.cat((torch.ones_like(dones[:1]), (~dones[:-1]).cumprod(0).bool()), dim=0)
        metrics = dict(bptt_steps=rewards.new_tensor(len(dones)),
                       imagination_batch=rewards.new_tensor(len(idx)),
                       wm_window=rewards.new_tensor(self.wm_window),
                       imagined_return=objective.mean().detach(),
                       imagined_reward=(rewards.detach() * alive).sum() / alive.sum(),
                       imagined_done_share=(dones & alive).sum() / alive.sum(),
                       imagined_event_share=(events & alive).sum() / alive.sum())
        if self.task.contact_cost_scale > 0:
            metrics["imagined_toy_cost"] = (
                (torch.stack(costs) * alive).sum() / alive.sum() if costs else rewards.new_zeros(())
            )
        return -objective.mean(), X[:-1].detach(), target, alive, metrics

    def _update_policy_and_critic(self, batch):
        task, critic = self.task, self.critic
        with torch.no_grad():
            remaining = batch.get("remaining")
            next_remaining = None if remaining is None else (remaining - DT).clamp_min(0.)
            # Reuse exactly the current-state target scored by the collector.
            X = self._critic_features(
                batch["s"], batch["prev_action"], batch["phase"], batch["contact"],
                held=batch.get("held"), remaining=remaining, decision=batch.get("next_held"),
            )
            X1 = self._critic_features(
                batch["next_s"], batch["action"], task.advance(batch["phase"]), batch["next_contact"],
                held=batch.get("next_held"), remaining=next_remaining,
            )
            critic.norm.update(X)
            values = critic(X1)
            real_target = lambda_returns(batch["reward"], batch["done"], values, self.gamma, self.lam)
        frozen = (self.wm, critic, self.fpm)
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
        if batch["done"].numel() == 0:
            raise ValueError("The learner requires at least one transition")
        batch = {key: tuple(x.detach() for x in value) if isinstance(value, tuple) else value.detach()
                 for key, value in batch.items()}
        # Contacts arrive either as boolean flags or floating-point indicators.
        batch["contact"] = batch["contact"].float()
        batch["next_contact"] = batch["next_contact"].float()
        stats = self._update_world_model(batch)
        with torch.no_grad():
            obs = self.proprio(batch["s"], batch["prev_action"], batch["phase"], batch.get("remaining"))
        stats.update(self._update_footholds(batch, obs))
        with torch.no_grad():
            self.policy.obs_norm.update(obs)
            self.policy.extra_norm.update(self._scan(batch["s"], obs))
        stats.update(self._update_policy_and_critic(batch))
        return dict(zip(stats, torch.stack(tuple(stats.values())).tolist()))

    def state_dict(self):
        state = {name: model.state_dict() for name, model in self.models.items()}
        state["action_contract"] = ACTION_CONTRACT
        state["gait"] = self.task.gait.name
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
        for name, model in self.models.items():
            model.load_state_dict(state[name])
            self.optimizers[name].load_state_dict(state["optimizers"][name])
