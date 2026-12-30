"""Only a finite, measured policy rejection can discard an entire update."""
import math


class KLRejected(RuntimeError):
    def __init__(self, message, reason, **details):
        super().__init__(message)
        self.reason = reason
        self.details = details


def history_probe(model, initial, data, std, guided_mask, team, target, diagnostics):
    """Retry an ambiguous pre-Adam replay with the collection batch shape.

    All workers choose the same mode from the global maximum. Once selected,
    the mode stays fixed through every displacement, even if KL increases.
    """
    from .k_motion_replay import prepare_audit

    def build(full):
        probes = [prepare_audit(model, initial, data, std, full_width=full)]
        if guided_mask is not None:
            probes.append(prepare_audit(model, initial, dict(data, ppo_mask=guided_mask),
                                        std, full_width=full))
        return probes

    def worst():
        values = [probe() for probe in probes]
        peak = max(values) if all(math.isfinite(v) and v >= 0. for v in values) else math.inf
        return team.maximum(peak)[0] if team is not None else peak

    first = True
    probes = build(False)

    def check():
        nonlocal probes, first
        value = worst()
        if first:
            first = False
            if math.isfinite(value) and value > min(1.e-4, .01 * target):
                diagnostics.update(ppo_history_full_width=True, ppo_rebuilt_kl_small=value)
                probes = build(True)
                value = worst()
        return value

    return check


def record_rejection(metrics, previous, iteration):
    """Re-audit the very next rollout. Never run indefinitely on frozen weights."""
    if not metrics.get("ppo_update_rejected"):
        return 0
    if metrics["student_updates"]:
        raise RuntimeError("A rejected policy cannot have a committed student update")
    streak = previous + 1
    metrics["ppo_reject_streak"] = streak
    message = (f"Rejected PPO update #{iteration} ({metrics['ppo_reject_reason']}, "
               f"KL {metrics['ppo_rejected_kl']:g}, consecutive {streak}/3)")
    if streak >= 3:
        raise RuntimeError(message + ". Repeated failures require checking rollout and replay.")
    print(message + ". Parameters and Adam unchanged. Rechecking next rollout.", flush=True)
    return streak
