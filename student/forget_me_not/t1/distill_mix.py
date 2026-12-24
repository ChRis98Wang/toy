# Toy Trot mixed distillation, adapted from ChRis98Wang/forget-me-not eac8f39.
"""Time-based Toy layout and control schedule shared by mixed Trot students."""
from bisect import bisect_right
from dataclasses import dataclass
from random import Random


VERSION = "mixed_v1"
_TOYS = ((4, 8), (12, 16), (24, 32), (48, 64), (80,))
# Full physics share, heavy ToF share and layout probabilities in percent.
_MIX = {
    "early": (.25, .30, (30, 35, 20, 10, 5)),
    "middle": (.50, .50, (15, 25, 30, 20, 10)),
    "late": (.75, .70, (5, 15, 25, 35, 20)),
}
_STAGES = ((.25, "early"), (.15, "early"), (.08, "middle"), (.03, "late"), (0., "late"))


@dataclass(frozen=True)
class MixedLayout:
    layout: int
    layout_steps: int
    toys: int
    full: float
    heavy: float
    beta: float
    phase: str
    progress: float


def schedule(spec, seed, layout_iters, iteration):
    """Derive the active layout from one immutable fork and an absolute iteration.

    Every change of teacher probability starts a new scene. Spread the layouts
    evenly across each finite stage to avoid a very short final scene. After
    teacher withdrawal, continue at the ordinary cadence even past the original
    end iteration. No mutable RNG or scene history is needed for resume.
    """
    base = {"start", "end", "layout0"}
    cold = base | {"warmup", "anneal"}
    if (not isinstance(spec, dict) or spec.keys() not in (base, cold, cold | {"student_only"})
            or spec.get("student_only", 1) != 1):
        raise ValueError("Invalid mixed layout schedule")
    if any(type(x) is not int or x < 0 for x in (*spec.values(), seed, layout_iters, iteration)):
        raise ValueError("Mixed schedule arguments must be nonnegative integers")
    start, end = spec["start"], spec["end"]
    if end <= start or iteration <= start or layout_iters < 1:
        raise ValueError("Expected a positive layout length and iterations after the fork")

    tick = iteration - start - 1
    span = max(1, end - start - 1)
    cuts = [0] + [(span * pct + 99) // 100 for pct in (10, 30, 60, 85)]
    stages = _STAGES
    if "warmup" in spec:
        # A random actor first observes complete teacher episodes on mixed
        # layouts. Decay once per map to 25%, retaining the original 10/30/60/85%
        # hand-off points. Cap the prefix for short tests. Never change the
        # map sequence or beta of an existing student fork.
        if start or spec["anneal"] < 1:
            raise ValueError("Teacher warm-up applies only to a new mixed student")
        warm = min(spec["warmup"], cuts[1])
        fade_end = min(warm + spec["anneal"], cuts[1])
        cuts[1:1] = [warm, fade_end]
        stages = ((1., "early"), (1., "early")) + stages
    stage = bisect_right(cuts, tick) - 1
    # Equal cuts can occur in a short smoke run. Empty stages consume no seeds.
    counts = [(hi - lo + layout_iters - 1) // layout_iters for lo, hi in zip(cuts, cuts[1:])]
    offset = tick - cuts[stage]
    if stage < len(counts):
        length, count = cuts[stage + 1] - cuts[stage], counts[stage]
        index = offset * count // length
        steps = offset - (index * length + count - 1) // count
    else:
        index, steps = divmod(offset, layout_iters)
    layout = spec["layout0"] + sum(counts[:stage]) + index

    beta, phase = stages[stage]
    if "warmup" in spec and stage == 1:
        beta = 1. - .75 * (index + 1) / (count + 1)
    # Keep A/B's map boundaries and seed sequence even without any demonstrations.
    if spec.get("student_only"):
        beta = 0.
    full, heavy, weights = _MIX[phase]
    # A dedicated generator leaves teacher decisions, map geometry and DR
    # untouched. Each count in a sampled difficulty band is equally likely.
    rng = Random(f"{VERSION}:{seed}:{layout}")
    band = rng.choices(_TOYS, weights=weights)[0]
    return MixedLayout(layout, steps, rng.choice(band), full, heavy, beta, phase, min(1., tick / span))
