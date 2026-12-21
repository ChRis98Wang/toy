"""Passive checks for the combined Cat run. Never update networks or the curriculum."""

import math

import torch

from qyro_t1.curriculum import gentle_goal


def arrival_counts(episodes):
    """Disjoint buckets on completed goals, using the actual per-episode toy peak."""
    counts = dict(gentle=0, events_only=0, peak_only=0, both=0)
    for ep in episodes:
        if not ep["goal"]:
            continue
        n, peak = ep["toy_events"], ep["peak_toy_force_n"]
        bad_count = not gentle_goal(True, n, 0.)
        bad_peak = not gentle_goal(True, 0, peak)
        if bad_count:
            counts["both" if bad_peak else "events_only"] += 1
        else:
            counts["peak_only" if bad_peak else "gentle"] += 1
    return {"arrival_" + key: value for key, value in counts.items()}


def risk_readout(losses):
    """Same imagined actions and states, with just the explicit Risk charge added back."""
    if "imagined_contact_risk_cost" not in losses:
        return {}
    p = losses["real_toy_rate"]
    variance = p * (1 - p)
    return dict(
        imagined_shadow_reward=losses["imagined_reward"] + losses["imagined_contact_risk_cost"],
        risk_brier_skill=1 - losses["risk_brier"] / variance if variance > 0 else None,
    )


@torch.no_grad()
def dr_probe(agent, batch, iteration):
    """Pre-fit one-step error under paired physical inputs on the same real transitions.

    Sample one row per lane without touching the training RNG. Keep the recorded
    previous command and state in place even when the physical domain changes.
    """
    t, n = batch["done"].shape
    size = min(n, agent.wm_batch)
    if size < 2:
        return {"wm_probe_n": 0}
    idx = torch.arange(size, device=batch["done"].device)
    lane = (idx * n // size + iteration) % n
    step = (idx + iteration) % t
    state = tuple(x[step, lane] for x in batch["s"])
    truth = tuple(x[step, lane] for x in batch["next_s"])
    action, prev, phase = (batch[k][step, lane] for k in ("action", "prev_action", "phase"))
    dr = {k: batch[k][step, lane] for k in ("dr_physics", "dr_delay", "wheel_params", "dr_prev_target")}
    shift = 1 + iteration % (size - 1)
    swapped = {k: v.roll(shift, 0) if k != "dr_prev_target" else v for k, v in dr.items()}
    latent = agent._physics_latent(dr)
    inputs = agent.task.wm_inputs(state)
    scale = torch.maximum(agent.wm.out_norm.std(), agent.error_floor)

    def error(domain, code):
        prediction, _ = agent._transition(state, action, prev, phase, domain, dr["dr_prev_target"],
                                          code, inputs=inputs)
        return (agent.wm.targets(truth, prediction[0]) / scale).square().mean()

    # Distinguish the extra encoder signal from explicit PD and wheel mechanics.
    shuffled = latent.roll(shift, 0)
    values = torch.stack((error(dr, latent), error(dr, shuffled), error(swapped, shuffled)))
    values = values.tolist()
    if not all(map(math.isfinite, values)):
        return {"wm_probe_n": 0, "wm_probe_nonfinite": True}
    aligned, wrong_code, wrong_domain = values
    return dict(wm_probe_n=size, wm_probe_dyn1=aligned, wm_probe_swapped_code_dyn1=wrong_code,
                wm_probe_swapped_dr_dyn1=wrong_domain)
