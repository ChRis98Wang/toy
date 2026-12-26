"""Diagnostics for the first traversal in each evaluation lane.

A hit exceeds 0.5 N, a hard hit exceeds 60 N. Rates by group count each
episode at most once. Rear includes the wheels; wheel excludes the rest of
the rear legs. Swing uses the commanded gait clock, not measured support.
"""
import math


_GROUPS = ("front", "rear", "wheel", "swing")
_CONTACTS = tuple(f"{group}_{kind}" for group in _GROUPS for kind in ("hit", "hard"))
_ARRIVAL = ("arrival_events_only", "arrival_peak_only", "arrival_both")
_FAILURES = {"fall": "falls", "outside": "outside", "timeout": "timeouts", "fault": "faults"}
CSV_FIELDS = tuple(f"{name}_rate" for name in (*_CONTACTS, *_ARRIVAL, *_FAILURES)) + (
    "swing_hit_leg_tick_rate", "swing_hard_leg_tick_rate", "events_per_net_m",
    "swing_leg_ticks", "net_episodes", "net_toy_events", "net_dx_m",
)


class TraversalMetrics:
    """Snapshot the live signals on device. Reduce after the rollout, never per step."""

    def __init__(self):
        self.samples = []

    @staticmethod
    def swing_mask(legs):
        """Capture before env.step can auto-reset phase on a terminal transition."""
        task = getattr(legs, "task", None)
        clock = getattr(getattr(task, "gait", None), "clock", None)
        if clock is None or not hasattr(task, "advance") or getattr(legs, "phase", None) is None:
            return None
        stance = clock(task.advance(legs.phase))[0]
        return ~stance

    def record(self, info, pending, reset, *, wheel=None, swing=None):
        valid = pending & ~info["numeric_reset"]
        row = dict(valid=valid, terminal=valid & reset)
        # The solver may reuse the same buffers on the very next step.
        for name, value in (("leg", info.get("leg_toy_peak_n")), ("wheel", wheel),
                            ("swing", swing), ("dx", info.get("step_dx_m")),
                            ("events", info.get("episode_toy_events"))):
            if value is not None:
                row[name] = value.clone()
        self.samples.append(row)

    def report(self):
        import torch

        if not self.samples:
            return {}
        # Missing channels never mean zero impacts. A partially observed
        # channel must not produce a rate for only the observed time window.
        data = {key: torch.stack([row[key] for row in self.samples]) for key in self.samples[0]
                if all(key in row for row in self.samples)}
        valid = data["valid"]
        counts = {}

        def observe(name, peak, mask):
            # Report other groups independently if one sensor was invalid.
            if ((~torch.isfinite(peak) | (peak < 0)) & mask).any():
                return
            for kind, threshold in (("hit", .5), ("hard", 60.)):
                hit = (peak > threshold) & mask
                counts[f"{name}_{kind}_episodes"] = hit.any(-1).any(0).sum()
                if name == "swing":
                    counts[f"swing_{kind}_leg_ticks"] = hit.sum()
            if name == "swing":
                counts["swing_leg_ticks"] = mask.sum()

        if "leg" in data:
            legs = data["leg"]
            observe("front", legs[..., :2], valid[..., None])
            observe("rear", legs[..., 2:], valid[..., None])
            if "swing" in data:
                observe("swing", legs, valid[..., None] & data["swing"])
        if "wheel" in data:
            observe("wheel", data["wheel"], valid[..., None])

        # Exclude the *whole* faulty lane from both distance and event totals.
        # Keep signed backwards motion, and count debounced events only at done.
        result = {}
        if "dx" in data and "events" in data:
            terminal = data["terminal"]
            completed = terminal.any(0)
            dx = data["dx"].masked_fill(~(valid & completed), 0.).double().sum()
            events = data["events"].masked_fill(~terminal, 0)
            if torch.isfinite(dx) & torch.isfinite(events).all() & (events >= 0).all():
                result["net_dx_m"] = dx.item()
                counts.update(net_episodes=completed.sum(), net_toy_events=events.long().sum())
        if counts:
            result.update(zip(counts, torch.stack(list(counts.values())).tolist()))
        return result


def add_metrics(metrics, rows):
    """Add rates to report(totals) from one raw report or multiple layout rows."""
    def sum_fields(*keys):
        if not rows or any(row.get(k) is None or not math.isfinite(row[k]) for row in rows for k in keys):
            return False
        for key in keys:
            metrics[key] = sum(row[key] for row in rows)
        return True

    def ratio(name, numerator, denominator):
        metrics[name] = numerator / denominator if denominator > 0 else None

    episodes = metrics["episodes"]
    for name in _CONTACTS:
        key = f"{name}_episodes"
        if sum_fields(key):
            ratio(f"{name}_rate", metrics[key], episodes)
    for name, key in _FAILURES.items():
        if key in metrics:
            ratio(f"{name}_rate", metrics[key], episodes)
    # These three disjoint reasons for failing the gentle criterion are
    # conditional on arrival, unlike the unconditional gentle_goal_rate.
    for key in _ARRIVAL:
        if key in metrics:
            ratio(f"{key}_rate", metrics[key], metrics["goals"])

    if sum_fields("swing_leg_ticks", "swing_hit_leg_ticks", "swing_hard_leg_ticks"):
        for kind in ("hit", "hard"):
            ratio(f"swing_{kind}_leg_tick_rate", metrics[f"swing_{kind}_leg_ticks"], metrics["swing_leg_ticks"])
    if sum_fields("net_episodes", "net_toy_events", "net_dx_m"):
        ratio("events_per_net_m", metrics["net_toy_events"], metrics["net_dx_m"])
