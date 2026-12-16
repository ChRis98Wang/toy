"""On-policy RSL-RL PPO and online, student-driven imitation for T1.

The actor has exactly one named view. No training policy accepts concatenated
privileged features outside that view. The critic is discarded at export.
"""
from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from tensordict import TensorDict
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules.normalization import EmpiricalNormalization
from rsl_rl.storage import RolloutStorage

FORMAT = "qyro.t1.planc-ppo.500hz.v1"
HIDDEN = (512, 256, 128)
STEPS = {"teacher": 24, "distill": 120, "finetune": 24}
LR = {"teacher": 1e-3, "distill": 5e-4, "finetune": 1e-4}
OBS_CLIP = 10.


class ObservationNormalizer(EmpiricalNormalization):
    """Bound normalized features when a previously constant channel becomes active."""

    def __init__(self, width):
        super().__init__(width)
        self.limit = OBS_CLIP

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self._mean) / (self._std + self.eps)).clamp(-self.limit, self.limit)


def actor_key(stage, student):
    if stage not in STEPS or student not in ("A", "B"):
        raise ValueError("Expected teacher/distill/finetune and student A or B")
    return "teacher" if stage == "teacher" else "student_" + student.lower()


def model(key, width, device, critic=False):
    sample = TensorDict({key: torch.zeros(1, width, device=device)}, batch_size=[1])
    distribution = None if critic else {
        "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
        "init_std": 0.35 if key == "teacher" else 0.20, "std_type": "log",
        "std_range": (0.02, 1.0),
    }
    net = MLPModel(sample, {"input": [key]}, "input", 1 if critic else 12, hidden_dims=HIDDEN,
                   activation="elu", obs_normalization=True, distribution_cfg=distribution)
    net.obs_normalizer = ObservationNormalizer(width)
    return net.to(device)


def checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise ValueError("Expected a T1 PLANC PPO latest.pt checkpoint")
    if state["key"] != actor_key(state["stage"], state["student"]):
        raise ValueError("Inconsistent checkpoint stage and actor observation key")
    return state


def load_policy(path, device="cpu"):
    """Return a frozen tensor-only mean policy and its mandatory observation key."""
    state = checkpoint(path)
    key = state["key"]
    actor = model(key, state["dims"][key], device)
    actor.load_state_dict(state["actor"])
    return actor.as_jit().to(device).requires_grad_(False).eval(), key


class Learner:
    """One stage, with explicit transfer gates and no implicit cross-task loading."""

    def __init__(self, obs, *, stage, student="A", teacher=None, init_from=None, resume=None,
                 domain="isaaclab", asset_sha256=None):
        self.stage, self.student, self.domain = stage, student, domain
        self.asset_sha256 = asset_sha256
        self.key = actor_key(stage, student)
        self.steps, self.lr = STEPS[stage], LR[stage]
        self.n, self.device = len(obs[self.key]), obs[self.key].device
        self.iteration, self.elapsed = 0, 0.
        if self.n < 1:
            raise ValueError("Empty rollout")
        required = [self.key, "teacher" if stage == "distill" else "critic"]
        self.dims = {key: obs[key].shape[1] for key in required}
        if any(obs[key].shape != (self.n, width) for key, width in self.dims.items()):
            raise ValueError("Expected flat observation groups [environment, features]")
        if resume and (teacher or init_from):
            raise ValueError("Use either a stage transfer or a same-stage resume")
        source = resume or teacher or init_from
        if not resume and (bool(teacher) != (stage == "distill") or bool(init_from) != (stage == "finetune")):
            raise ValueError("Distillation needs --teacher. Fine-tuning needs --init-from.")
        state = checkpoint(source) if source else None
        self.prior_wall_s = state.get("chain_wall_s", 0.) if state else 0.
        self.chain_wall_s = self.prior_wall_s
        if state:
            wanted = stage if resume else ("teacher" if teacher else "distill")
            if state["stage"] != wanted or (not teacher and self.key != state["key"]):
                raise ValueError(f"Checkpoint must be from {wanted} with the matching actor view")
            if state["domain"] != domain or state["asset_sha256"] != asset_sha256:
                raise ValueError("Checkpoint environment or asset mismatch")
            if state["dims"][state["key"]] != self.dims[state["key"]] or (resume and state["dims"] != self.dims):
                raise ValueError("Checkpoint observation dimensions changed")

        self.actor = model(self.key, self.dims[self.key], self.device)
        if init_from or resume:
            self.actor.load_state_dict(state["actor"])
        self.teacher = self.algo = self.critic = None
        if stage == "distill":
            t = model("teacher", self.dims["teacher"], self.device)
            t.load_state_dict(state["frozen_teacher"] if resume else state["actor"])
            self.teacher = t.requires_grad_(False).eval()
            self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
            self.inputs = obs[self.key].new_empty(self.steps, self.n, self.dims[self.key])
            self.labels = self.inputs.new_empty(self.steps, self.n, 12)
        else:
            self.critic = model("critic", self.dims["critic"], self.device, critic=True)
            store = RolloutStorage("rl", self.n, self.steps, self.ppo_views(obs), [12], str(self.device))
            self.algo = PPO(self.actor, self.critic, store, learning_rate=self.lr, schedule="fixed",
                            num_learning_epochs=5, num_mini_batches=4, device=str(self.device))
            self.optimizer = self.algo.optimizer
            if resume:
                self.critic.load_state_dict(state["critic"])
        if resume:
            self.optimizer.load_state_dict(state["optimizer"])
            self.iteration = state["iteration"]
            self.elapsed = state["elapsed_s"]
            torch.set_rng_state(state["cpu_rng"])
            if self.device.type == "cuda" and state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"], self.device)

    def ppo_views(self, obs):
        # Keep a stable pre-step snapshot even for envs recycling their buffers.
        return TensorDict({k: obs[k].detach().clone() for k in (self.key, "critic")}, batch_size=[self.n])

    def save(self, out):
        out = Path(out)
        state = dict(format=FORMAT, stage=self.stage, student=self.student, key=self.key, domain=self.domain,
                     asset_sha256=self.asset_sha256, dims=self.dims, iteration=self.iteration,
                     elapsed_s=self.elapsed, chain_wall_s=self.chain_wall_s,
                     actor=self.actor.state_dict(), optimizer=self.optimizer.state_dict(),
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(self.device)
                     if self.device.type == "cuda" else None)
        if self.teacher is not None:
            state["frozen_teacher"] = self.teacher.state_dict()
        else:
            state["critic"] = self.critic.state_dict()
        tmp = out / ".latest.tmp"
        torch.save(state, tmp)
        tmp.replace(out / "latest.pt")
        policy = torch.jit.script(self.actor.as_jit().cpu().eval())
        policy.save(str(out / ".policy.tmp"))
        (out / ".policy.tmp").replace(out / "policy.pt")

    def _imitate(self):
        # Feedforward observations can be shuffled and batched across all time
        # steps. Every sample was labeled on a state visited by this student.
        x = self.inputs.flatten(0, 1)
        y = self.labels.flatten(0, 1)
        self.actor.obs_normalizer.update(x)
        losses = []
        for idx in torch.randperm(len(x), device=self.device).split(min(8192, len(x) // 4)):
            pred = self.actor({self.key: x[idx]})
            loss = F.huber_loss(pred, y[idx], delta=1.)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.)
            self.optimizer.step()
            losses.append(loss.detach() * len(idx))
        return {"huber_loss": float(torch.stack(losses).sum() / len(x))}

    def update(self, env, obs, *, profile=False):
        """Collect one rollout from the current policy, then optimize on device."""
        dev = self.device
        cuda = dev.type == "cuda"
        if cuda:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        start = perf_counter()
        timers = []
        profiler = getattr(getattr(env, "planc_runtime", None), "profiler", None) if profile else None
        if profiler is not None:
            profiler.enabled = True
        # Retain counters on the simulation device until the end of the rollout.
        totals = obs[self.key].new_zeros(13)
        has_goal = has_steps = False
        with torch.no_grad():
            views = self.ppo_views(obs) if self.algo else None
            for i in range(self.steps):
                if self.algo:
                    action = self.algo.act(views)
                else:
                    self.inputs[i].copy_(obs[self.key])
                    self.labels[i].copy_(self.teacher({"teacher": obs["teacher"]}))
                    action = self.actor({self.key: self.inputs[i]})
                if profile:
                    if cuda:
                        before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        before.record(torch.cuda.current_stream(dev))
                    else:
                        before = perf_counter()
                obs, reward, terminal, timeout, info = env.step(action.clamp(-1, 1))
                if profile:
                    if cuda:
                        after.record(torch.cuda.current_stream(dev))
                        timers.append((before, after))
                    else:
                        timers.append((perf_counter() - before) * 1000)
                done = (terminal | timeout).bool().flatten()
                totals[12] += (timeout & ~terminal).sum()
                if self.algo:
                    views = self.ppo_views(obs)
                    extras = {}
                    if not getattr(getattr(env, "cfg", None), "is_finite_horizon", True):
                        extras["time_outs"] = (timeout & ~terminal).flatten()
                    self.algo.process_env_step(views, reward.flatten(), done.long(), extras)
                totals[0] += reward.sum()
                totals[1] += done.sum()
                stats = info.get("planc", getattr(env, "planc_info", {}))
                if "goal" in stats:
                    has_goal = True
                    arrived = done & stats["goal"].bool()
                    totals[2] += arrived.sum()
                    if "events" in stats:
                        totals[3] += (arrived & (stats["events"] == 0)).sum()
                    if "fall" in stats:
                        totals[4] += (done & stats["fall"]).sum()
                    for j, name in enumerate(("blocked", "outside", "collision"), start=9):
                        if name in stats:
                            totals[j] += (done & stats[name].bool()).sum()
                if "measured" in stats and "error_m" in stats:
                    has_steps = True
                    valid = stats["measured"].bool()
                    totals[5] += valid.sum()
                    totals[6] += stats["error_m"].masked_fill(~valid, 0).sum()
                    totals[7] += stats["missed"].sum()
                    totals[8] += (stats["safe"].bool() & valid).sum()
            if self.algo:
                self.algo.compute_returns(views)
        if cuda:
            torch.cuda.synchronize(dev)
        midway = perf_counter()
        # A PPO minibatch can be fully clipped even after a valid update. Measure
        # RMS over all optimizer steps, excluding critic and exploration scale.
        gradients = []

        def record_gradients(optimizer, args, kwargs):
            grads = [p.grad for p in self.actor.mlp.parameters() if p.grad is not None]
            gradients.append(torch.nn.utils.get_total_norm(grads))

        handle = self.optimizer.register_step_pre_hook(record_gradients)
        try:
            losses = self.algo.update() if self.algo else self._imitate()
        finally:
            handle.remove()
        batches = torch.stack(gradients)
        norm = batches.square().mean().sqrt()
        if not torch.isfinite(norm) or (not self.iteration and norm <= 0):
            raise FloatingPointError(f"Invalid action-mean gradient {float(norm)}")
        if cuda:
            torch.cuda.synchronize(dev)
        end = perf_counter()
        self.iteration += 1
        self.elapsed += end - start
        ret, n, goals, clean, falls, m, err, missed, safe, blocked, outside, collisions, timeouts = totals.tolist()
        row = dict(stage=self.stage, domain=self.domain, actor_view=self.key, iteration=self.iteration,
                   num_envs=self.n, steps_per_env=self.steps, lr=self.lr, grad_norm=float(norm),
                   grad_last=float(batches[-1]), grad_active_batches=int((batches > 0).sum()),
                   grad_batches=len(batches),
                   reward=ret / (self.n * self.steps), episodes=int(n), elapsed_s=self.elapsed,
                   goal_rate=goals / n if n and has_goal else None,
                   clean_goal_rate=clean / n if n and has_goal else None,
                   blocked=int(blocked) if has_goal else None, outside=int(outside) if has_goal else None,
                   collision_ends=int(collisions) if has_goal else None, timeouts=int(timeouts),
                   falls=int(falls) if has_goal else None, measured=int(m) if has_steps else None,
                   mean_landing_error_m=err / m if m else None, missed=int(missed) if has_steps else None,
                   safe_fraction=safe / m if m else None,
                   collect_ms=(midway - start) * 1e3, update_ms=(end - midway) * 1e3,
                   iter_ms=(end - start) * 1e3, real_steps_per_s=self.n * self.steps / (end - start),
                   peak_cuda_mib=torch.cuda.max_memory_allocated(dev) / 2**20 if cuda else None,
                   **losses)
        if profile:
            row["env_step_ms"] = sum(a.elapsed_time(b) for a, b in timers) if cuda else sum(timers)
            if profiler is not None:
                row.update(profiler.flush())
        return obs, row


def fit(env, *, stage, out, iters, seed=7, student="A", teacher=None, init_from=None, resume=None,
        domain="isaaclab", asset_sha256=None, profile=False, save_every=100, metadata=None):
    """Train for additional updates. Resumes restart episodes in fresh environments."""
    run_start = perf_counter() - (metadata or {}).get("startup_s", 0.)
    if iters <= 0 or save_every <= 0:
        raise ValueError("Expected positive iteration count and save interval")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("metrics.jsonl", "latest.pt", "policy.pt", "experiment.json")):
        raise FileExistsError(f"Choose a fresh training directory: {out}")
    torch.manual_seed(seed)
    obs, _ = env.reset()
    learner = Learner(obs, stage=stage, student=student, teacher=teacher, init_from=init_from,
                      resume=resume, domain=domain, asset_sha256=asset_sha256)
    config = dict(stage=stage, domain=domain, student=student, actor_view=learner.key, asset_sha256=asset_sha256,
                  observation_dims=learner.dims, steps_per_env=learner.steps, learning_rate=learner.lr,
                  hidden=HIDDEN, obs_clip=OBS_CLIP, seed=seed, num_envs=learner.n,
                  device=str(learner.device), control_hz=50,
                  physics_hz=500, rsl_rl=version("rsl-rl-lib"), torch=str(torch.__version__),
                  experiment=metadata or {}, target_source="simulator" if learner.key != "student_a" else None)
    (out / "experiment.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    with (out / "metrics.jsonl").open("x") as log:
        for i in range(iters):
            obs, row = learner.update(env, obs, profile=profile)
            row["run_wall_s"] = perf_counter() - run_start
            row["chain_wall_s"] = learner.chain_wall_s = learner.prior_wall_s + row["run_wall_s"]
            line = json.dumps(row, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            if i == 0 or (i + 1) % save_every == 0 or i == iters - 1:
                learner.save(out)
    return row
