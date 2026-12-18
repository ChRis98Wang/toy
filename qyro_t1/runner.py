"""mjlab train/play interface for direct-joint TGI and optional collision risk."""

import json
import math
from dataclasses import asdict
from pathlib import Path
import time

import torch

from t1.gait_cost import TrainingSchedule
from t1.warmup import TrainingPhases, Warmup
from t1.domain import pack_checkpoint, write_manifest


def add_toy_risk_option(parser):
    from t1.toy_risk import RISK_MODES

    parser.add_argument(
        "--toy-risk", choices=RISK_MODES, default="off",
        help="Strict trot-clearance only. Shadow fits collision risk. Expected also adjusts imagined returns.",
    )


def check_toy_risk(mode, reward_profile, limit_n, checkpoint, *, continuing=False):
    """Check the training contract without requiring a risk head for inference."""
    from t1.task import TROT_CLEARANCE

    active = mode != "off"
    if active and (continuing or limit_n is None):
        raise ValueError("--toy-risk requires strict training without --continue-on-contact")
    if active and (not math.isfinite(limit_n) or limit_n < 0):
        raise ValueError("--toy-risk requires a finite nonnegative --limit-n")
    if active and reward_profile != TROT_CLEARANCE:
        raise ValueError(f"--toy-risk {mode} requires --reward-profile {TROT_CLEARANCE}")
    if checkpoint is None:
        return
    if checkpoint.get("record", {}).get("toy_risk", "off") != mode:
        raise ValueError("Resume requires the original --toy-risk mode")
    if ("toy_risk" in checkpoint.get("learner", {})) != active:
        raise ValueError("Checkpoint risk head does not match --toy-risk")
    if active and checkpoint.get("toy_limit_n") != limit_n:
        raise ValueError("The risk model requires the original --limit-n for its collision labels")


class TgiRunner:
    def __init__(self, env, agent_cfg, log_dir=None, device="cpu"):
        self.env, self.cfg = env, agent_cfg
        self.legs = env.unwrapped.action_manager.get_term("legs")
        self.agent = self.legs.agent
        self.out = Path(log_dir) if log_dir is not None else None
        self.iteration = 0
        self._pending_resume = None
        self.warmup = Warmup(**self.cfg.get("warmup", {}))
        if torch.device(device).type != self.agent.device.type:
            raise ValueError("Runner and simulation must share a device")

    def add_git_repo_to_log(self, path):
        # mjlab calls this even for a source ZIP. Checkpoints use t1.train.source_hash.
        pass

    def load(self, path, **kwargs):
        from t1.train import load

        self.load_checkpoint(load(path))

    def load_checkpoint(self, ck):
        """Apply the same snapshot that was validated before creating the environment."""
        if ck.get("waypoint_mode", "straight") != self.legs.cfg.waypoint_mode:
            print("Waypoint mode differs from checkpoint. Using the configured evaluation mode.")
        if ck.get("continue_on_contact", False) != self.legs.cfg.continue_on_contact:
            raise ValueError("Checkpoint contact mode differs from the training task")
        if ck["wheel_kd"] != self.legs.kd or ck["hidden"] not in (128, 1024):
            raise ValueError("Registered task requires kd=0.5 and a supported WM width")
        for key in ("frequency", "duty", "speed", "lift"):
            if ck["task"][key] != self.legs.settings[key]:
                raise ValueError(f"Incompatible gait setting: {key}")
        self._resume_waypoint_mode = ck.get("waypoint_mode", "straight")
        self.agent.load_state_dict(ck["learner"])
        # mjlab also calls load() for play. Defer training-only checks to learn()
        # and avoid retaining optimizer or model tensors.
        self._pending_resume = dict(
            record=ck.get("record", {}), learner=set(ck["learner"]), toy_limit_n=ck.get("toy_limit_n"),
        )
        self.iteration = ck["iteration"]
        self.warmup = Warmup.resolve(None, ck)
        print(
            f"TGI iteration {self.iteration}, trained with {ck['task']['toys']} toys, "
            f"active course {self.legs.settings['toys']} toys"
        )

    def get_inference_policy(self, device=None):
        # Retain only the actor and static bounds, never the environment or critic.
        actor = self.agent.policy
        size = self.agent.proprio_dim
        expected = size + actor.extra_norm.mean.numel()
        low, high = self.agent.task.action_low, self.agent.task.action_high

        @torch.no_grad()
        def policy(obs):
            if not isinstance(obs, torch.Tensor):
                obs = obs["actor"] if "actor" in obs else obs["policy"]
            if obs.shape[-1] != expected:
                raise ValueError(f"Expected {expected} actor features")
            return actor(obs[..., :size], obs[..., size:]).clamp(low, high)

        return policy

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        from t1.exploration import EXPLORATION_RHO, EXPLORATION_STD, advance_exploration
        from t1.train import save, source_hash, stack, statistics

        active = self.legs.cfg.waypoint_mode
        if getattr(self, "_resume_waypoint_mode", active) != active:
            raise ValueError("Resume requires the original waypoint mode")
        if self.out is None:
            raise ValueError("Training requires a log directory")
        term = self.legs
        check_toy_risk(
            self.agent.toy_risk_mode, term.task.reward_profile, term.cfg.limit_n,
            self._pending_resume, continuing=term.cfg.continue_on_contact,
        )
        self.out.mkdir(parents=True, exist_ok=True)
        self.env.reset()
        noise = EXPLORATION_STD * torch.randn_like(term.prev) if term.cfg.continue_on_contact else None
        write_manifest(self.out, self.env.unwrapped, term.cfg.dr_profile, term.settings["seed"], term.settings["toys"])
        digest = source_hash()
        device = self.agent.device
        phases = TrainingPhases(self.warmup)
        for index in range(num_learning_iterations):
            begin = time.monotonic()
            rows, infos = [], []
            release = index > 0 and self.iteration == self.warmup.wm_only_iters
            prefill = phases.begin(self.agent, self.iteration + 1, reset=release)
            warming = phases.warming
            term.task.schedule = TrainingSchedule.for_update(max(1, self.warmup.policy_iteration(self.iteration + 1)))
            if release:
                self.env.reset()
                if noise is not None:
                    noise = EXPLORATION_STD * torch.randn_like(term.prev)
            for _ in range(self.cfg["num_steps_per_env"] + prefill):
                if noise is None or warming:
                    action = self.agent.act(
                        term.policy_state(), term.prev, term.phase, route=term.route, remaining=term.remaining, noise_std=.10 if warming else .075,
                    )
                else:
                    action = self.agent.act(term.policy_state(), term.prev, term.phase, route=term.route, remaining=term.remaining, noise=noise)
                self.env.step(action)
                if noise is not None and not warming:
                    noise = advance_exploration(noise, term.transition["done"])
                rows.append(term.transition)
                infos.append(term.info)
            batch = stack(rows)
            info = stack(infos)
            metrics = statistics(term.task, batch, info)
            if term.cfg.limit_n is not None:
                metrics.update(
                    toy_limit_n=term.cfg.limit_n,
                    toy_terminations=int(info["toy_termination"].sum()),
                    max_toy_force_n=float(info["peak_toy_force_n"].max()),
                )
            if term.cfg.continue_on_contact:
                from .episode_log import record_episodes

                summary, _ = ({}, []) if warming else record_episodes(
                    self.out, batch, info, iteration=self.iteration + 1, seed=term.settings["seed"],
                    toys=term.settings["toys"], stage="fixed", limit_n=term.cfg.limit_n,
                )
                metrics.update(
                    summary, continue_on_contact=True, contact_cost_scale=term.task.contact_cost_scale,
                    forward_start=term.task.forward_start, exploration_rho=0. if warming else EXPLORATION_RHO,
                    exploration_std=.10 if warming else EXPLORATION_STD,
                )
            losses = phases.update(self.agent, batch)
            self.iteration += 1
            record = dict(
                iteration=self.iteration,
                steps=term.n * len(rows),
                source=digest,
                elapsed_s=round(time.monotonic() - begin, 3),
                runner="mjlab-manager",
                dr_profile=term.cfg.dr_profile, waypoint_mode=term.cfg.waypoint_mode,
                reward_profile=term.task.reward_profile,
                toy_risk=self.agent.toy_risk_mode,
                **metrics,
                **losses,
            )
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            with (self.out / "metrics.jsonl").open("a") as f:
                f.write(line + "\n")
            if (
                self.iteration % self.cfg["save_interval"] == 0
                or index + 1 == num_learning_iterations
            ):
                save(
                    self.out,
                    dict(
                        **pack_checkpoint(term.cfg.dr_profile),
                        waypoint_mode=term.cfg.waypoint_mode,
                        format="qyro_t1_tgi_v1",
                        task=term.settings,
                        toy_limit_n=term.cfg.limit_n,
                        continue_on_contact=term.cfg.continue_on_contact,
                        learner=self.agent.state_dict(), warmup=asdict(self.warmup),
                        hidden=1024,
                        iteration=self.iteration,
                        wheel_kd=term.kd,
                        rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else None,
                        source=digest,
                        record=record,
                    ),
                )
