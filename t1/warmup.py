"""ETH ANYmal training phases, indexed by completed rollout updates, not layout."""

from dataclasses import dataclass, fields

import torch


@dataclass(frozen=True)
class Warmup:
    # ETH tgi_anymal/training/config.py. Toy collects 40 consecutive rows per
    # iteration instead of 2-3, so refresh labels on every new rollout.
    wm_only_iters: int = 300
    fpm_bootstrap: int = 1500
    warmup_steps: int = 64
    warmup_wm_batches: int = 8
    warmup_fpm_steps: int = 8

    def __post_init__(self):
        if min(self.wm_only_iters, self.fpm_bootstrap, self.warmup_steps) < 0:
            raise ValueError("Warm-up durations must be nonnegative")
        if min(self.warmup_wm_batches, self.warmup_fpm_steps) < 1:
            raise ValueError("Warm-up update counts must be positive")

    @classmethod
    def add_options(cls, parser):
        group = parser.add_argument_group("TGI warm-up (resume inherits saved values)")
        for field in fields(cls):
            group.add_argument("--" + field.name.replace("_", "-"), type=int,
                               help=f"Default for new runs: {field.default}")

    @classmethod
    def resolve(cls, args, ck):
        saved = ck.get("warmup") if ck else None
        opts = {f.name: getattr(args, f.name, None) for f in fields(cls)}
        explicit = {k: v for k, v in opts.items() if v is not None}
        if saved is not None:
            if any(saved.get(k) != v for k, v in explicit.items()):
                raise ValueError("Warm-up settings must match the checkpoint on --resume")
            return cls(**saved)
        if ck:
            # Legacy fixed-course runs already trained their policy with FPM.
            if explicit:
                raise ValueError("Cannot change legacy training phases on --resume")
            return cls(0, 0, 0)
        return cls(**explicit)

    def phase(self, iteration):
        """One-based iteration, including the update about to run."""
        if iteration <= self.wm_only_iters:
            return "model_warmup"
        if iteration <= self.fpm_bootstrap:
            return "fixed_scan"
        return "learned_scan"

    def policy_iteration(self, iteration):
        return max(0, iteration - self.wm_only_iters)


# Only supervised inputs. Never mix rewards, replayed plans or previous
# layouts into the current policy or its 32-step imagination starts.
_KEYS = ("s", "next_s", "action", "prev_action", "phase", "contact", "next_contact", "remaining",
         "done", "forces", "wheel_toy_hit", "wheel_forces", "wheel_toy_forces", "wheel_torque",
         "route", "next_route", "wheel_params", "dr_delay", "dr_prev_target", "dr_previous", "dr_obs_delay", "dr_bias", "dr_intensity",
         "dr_physics")


def clean_lanes(batch, rejected):
    """Keep complete, chronological lanes and exclude every faulty training label."""
    if not rejected:
        return batch
    done = batch["done"]
    keep = [i for i in range(done.shape[1]) if i not in rejected]
    if not keep:
        raise FloatingPointError("No valid TGI lanes left after solver faults")
    ids = torch.tensor(keep, device=done.device)

    def take(x):
        return tuple(map(take, x)) if isinstance(x, tuple) else x.index_select(1, ids)

    return {key: take(value) for key, value in batch.items()}


class ModelReplay:
    """Last 200 time rows for one uninterrupted set of simulator lanes."""

    def __init__(self):
        self.data = {}
        self.quarantine = {}

    def append(self, batch, rejected=()):
        def extend(old, new):
            if isinstance(new, tuple):
                return tuple(extend(old[i] if old else None, x) for i, x in enumerate(new))
            if old is None or len(new) >= 200:
                return new[-200:].detach()
            return torch.cat((old[len(new) - 200:], new.detach()))

        self.data = {k: extend(self.data.get(k), batch[k]) for k in _KEYS if k in batch}
        # Never splice trajectories of different robots. A bad lane stays
        # out of supervised training until all its affected rows aged out.
        if not rejected and not self.quarantine:
            return self.data
        steps = len(batch["done"])
        self.quarantine = {k: v - steps for k, v in self.quarantine.items() if v > steps}
        self.quarantine.update(dict.fromkeys(rejected, 200))
        return clean_lanes(self.data, self.quarantine)


class TrainingPhases:
    """Bind collection and optimization to the same scan mode for each update."""

    def __init__(self, config):
        self.config = config
        self.replay = None

    def begin(self, agent, iteration, *, reset=False):
        cfg = self.config
        self.iteration = iteration
        self.warming = iteration <= cfg.wm_only_iters
        agent.fpm_active = iteration > cfg.fpm_bootstrap
        if reset or (agent.fpm_active and not self.warming):
            self.replay = None
        # Refill a cold replay after a restart, never after each episode reset.
        prefill = self.replay is None and self.warming
        if self.replay is None and (self.warming or not agent.fpm_active):
            self.replay = ModelReplay()
        self.prefill = max(cfg.warmup_steps, agent.wm_window + 1) if prefill else 0
        return self.prefill

    def update(self, agent, batch, *, rejected=()):
        cfg = self.config
        replay = self.replay.append(batch, rejected) if self.replay is not None else None
        stats = agent.update(
            clean_lanes(batch, rejected), model_only=self.warming, replay=replay,
            wm_batches=cfg.warmup_wm_batches if self.warming else 1,
            fpm_steps=cfg.warmup_fpm_steps if replay is not None else 1,
        )
        stats.update(
            training_phase=cfg.phase(self.iteration), policy_iteration=cfg.policy_iteration(self.iteration),
            fpm_active=agent.fpm_active, prefill_steps=self.prefill,
            replay_steps=len(replay["done"]) if replay is not None else 0,
            wm_only_iters=cfg.wm_only_iters, fpm_bootstrap=cfg.fpm_bootstrap,
        )
        return stats
