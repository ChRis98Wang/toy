"""H: separate who acts, which layout is drawn and which skill has passed.

Replay of the same closed-layout ledger reconstructs both the frontier and
the audit pass. No sampler state or teacher information goes to the actor.
"""
from .distill_mix import MixedLayout
from .mix_adaptive_v2 import LEVELS, MixAdaptiveV2
from .mix_g import GATES, IMPACT_LIMITS, STAGES, STREAK

PERCEPTION = 12
DEMONSTRATION = 16
IMITATION_END = 32
FADE_END = 80
MIN_MAPS = 4


def phase(layout, *, warmup):
    if warmup and layout < PERCEPTION:
        return "perception"
    return "imitation" if layout < IMITATION_END else "handoff"


def teacher_share(layout):
    """Whole episodes, constant within a map, independent of collision counts."""
    if layout < DEMONSTRATION:
        return 1.
    if layout < IMITATION_END:
        # First teach the motor decoder on demonstrations after vision pretraining.
        return 1. - .70 * (layout - DEMONSTRATION + 1) / (IMITATION_END - DEMONSTRATION)
    if layout < FADE_END:
        return .10 + .20 * (FADE_END - 1 - layout) / (FADE_END - IMITATION_END)
    return .10


class MixH(MixAdaptiveV2):
    """One stable practice count. Student evidence unlocks the next count."""

    version = "focused_mix_h_v1"
    warm_layouts = IMITATION_END

    def __init__(self, *args, perception_warmup=True, **kwargs):
        self.perception_warmup = perception_warmup
        self.focus = 0
        self.clean_maps = 0
        self.maps_at_focus = 0
        self.review = False
        super().__init__(*args, **kwargs)

    def objective(self, layout):
        if self.autonomous_only:
            return "ppo"
        return phase(layout, warmup=self.perception_warmup)

    def current(self, iteration):
        if type(iteration) is not int or iteration != self.iteration + 1:
            raise ValueError("H sampler and optimizer iteration disagree")
        layout, step = divmod(self.iteration, self.layout_iters)
        # Qualified PPO students cover all densities without an imitation prefix.
        index = (layout // MIN_MAPS) % len(LEVELS) if self.autonomous_only else self.focus
        toys = LEVELS[index]
        level = self.levels[toys]
        _, full, heavy, _, name = STAGES[self.dr_stage]
        if level.exam():
            full = heavy = 1.
        beta = 0. if level.stage == 4 else teacher_share(layout)
        return MixedLayout(layout, step, toys, full, heavy, beta, name,
                           min(1., self.iteration / max(1, self.until - 1)))

    def _close(self, active):
        decision = super()._close(active)
        if self.autonomous_only or active.layout < self.warm_layouts:
            return decision
        self.maps_at_focus += 1
        # Never unlock on missing observations or a failed map. Once 80 has
        # passed, revisit every level in blocks so no old level is forgotten.
        passed = decision in ("promote", "pass", "autonomous")
        self.clean_maps = self.clean_maps + 1 if passed else 0
        ready = self.levels[active.toys].stage >= 2 and self.clean_maps >= STREAK
        if self.maps_at_focus >= MIN_MAPS and (self.review or ready):
            self.maps_at_focus = self.clean_maps = 0
            self.focus = (self.focus + 1) % len(LEVELS)
            self.review |= self.focus == 0
        return decision

    def advance(self, iteration, scores, demos):
        active = self.current(iteration)
        block_map, review = self.maps_at_focus + 1, self.review
        row = super().advance(iteration, scores, demos)
        following = self.current(iteration + 1)
        row.update(mix_g_base_beta=active.beta, mix_g_assist=0.,
                   mix_h_phase=self.objective(active.layout),
                   mix_h_perception_warmup=self.perception_warmup and not self.autonomous_only,
                   mix_h_gate_failures=_gate_failures(row),
                   mix_h_practice_maps=block_map if not self.autonomous_only and active.layout >= self.warm_layouts else 0,
                   mix_h_review=review, mix_h_next_beta=following.beta,
                   mix_h_count_changed=following.toys != active.toys)
        return row

    def _restore(self, state):
        if "landing_protocol" not in state or state.get("history_origin") is not None:
            raise ValueError("H requires its entire first-touch history")
        super()._restore(state)


def _gate_failures(row):
    """Report which paired thresholds failed, only after a scored map."""
    if row["mix_g_decision"] != "hold":
        return []
    stage = min(3, max(1, row["mix_g_stage"]))
    goal, gentle, gap, _ = GATES[stage]
    ratio, peak = IMPACT_LIMITS[stage]
    failed = (("arrival", row["mix_g_goal_rate"] < goal),
              ("gentle", row["mix_g_gentle_rate"] < gentle),
              ("gentle_gap", row["mix_v2_reference_gentle_gap"] > gap),
              ("event_ratio", row["mix_v2_reference_event_ratio"] > ratio),
              ("peak_gap", row["mix_v2_reference_peak_gap_n"] > peak),
              ("landing", not row["mix_v2_landing_pass"]))
    return [key for key, bad in failed if bad]
