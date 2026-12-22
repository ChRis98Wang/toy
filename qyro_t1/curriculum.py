"""Promote only on completed traversals, with separate progress and impact gates."""

from dataclasses import dataclass

LEVELS = (16, 32, 64, 96, 112)
GENTLE_PEAK_N = 60.


@dataclass(frozen=True)
class Gate:
    gentle_percent: int
    mean_events: float | None = None
    mean_peak_n: float | None = None


# The definition of a gentle goal never changes. While fewer such goals are
# required, guard against frequent or hard impacts in the rest of the block.
FINAL = Gate(50)
PROGRESSIVE = {
    8: Gate(25, 2.0, 160),  # Recovery only. Require two good layouts before returning.
    16: Gate(12, 3.5, 200),
    24: Gate(18, 3.5, 200),
    32: Gate(25, 3.0, 180),
    48: Gate(32, 3.0, 180),
    64: Gate(40, 2.5, 160),
    80: Gate(45, 2.5, 160),
    96: FINAL,
    112: FINAL,
}


def gentle_goal(goal, events, peak_n):
    """Use one episode definition in training, paired evaluation and all levels."""
    return goal and events <= 2 and peak_n <= GENTLE_PEAK_N


@dataclass
class ContactCurriculum:
    level: int | None = None
    layout: int = 0
    started_s: float = 0.0
    streak: int = 0
    completed: int = 0
    goals: int = 0
    clean: int = 0
    gentle: int = 0
    events: int = 0
    peak_sum: float = 0.0
    dx_m: float = 0.0
    mode: str = "classic"
    impact_streak: int = 0

    def __post_init__(self):
        if self.mode not in ("classic", "progressive"):
            raise ValueError("Unknown contact curriculum")
        if self.level is None:
            self.level = self.levels.index(16)
        if not 0 <= self.level < len(self.levels):
            raise ValueError("Invalid contact curriculum level")

    @classmethod
    def restore(cls, state, mode):
        if state is None:
            return cls(mode=mode or "progressive")
        course = cls(**state)
        if mode is not None and mode != course.mode:
            raise ValueError("--contact-course must match the checkpoint")
        return course

    @property
    def levels(self):
        return tuple(PROGRESSIVE) if self.mode == "progressive" else LEVELS

    @property
    def gate(self):
        return PROGRESSIVE[self.levels[self.level]] if self.mode == "progressive" else FINAL

    def observe(self, episodes):
        for row in episodes:
            count = row["toy_events"]
            peak = row["peak_toy_force_n"]
            self.completed += 1
            self.goals += int(row["goal"])
            self.clean += int(row["clean_goal"])
            self.gentle += int(gentle_goal(row["goal"], count, peak))
            self.events += count
            self.peak_sum += peak
            self.dx_m += row["dx_m"]

    def gate_result(self):
        n, gate = self.completed, self.gate
        if not n:
            return "no_episodes"
        if 100 * self.goals < 65 * n:
            return "goal_rate"
        if 100 * self.gentle >= FINAL.gentle_percent * n:
            return "pass"
        if 100 * self.gentle < gate.gentle_percent * n:
            return "gentle_rate"
        if gate.mean_events is not None and self.events > gate.mean_events * n:
            return "mean_events"
        if gate.mean_peak_n is not None and self.peak_sum > gate.mean_peak_n * n:
            return "mean_peak"
        return "pass"

    def metrics(self):
        n = self.completed
        return dict(
            block_episodes=n, block_goal_rate=self.goals / n if n else None,
            block_clean_goal_rate=self.clean / n if n else None,
            block_gentle_goal_rate=self.gentle / n if n else None,
            block_mean_toy_events=self.events / n if n else None,
            block_mean_peak_force_n=self.peak_sum / n if n else None,
            block_events_per_net_m=self.events / self.dx_m if self.dx_m > 0 else None,
            contact_course=self.mode, block_gate_result=self.gate_result(),
            block_required_gentle_rate=self.gate.gentle_percent / 100,
            block_mean_events_limit=self.gate.mean_events,
            block_mean_peak_limit_n=self.gate.mean_peak_n,
        )

    def current(self):
        toys = self.levels[self.level]
        return f"continue-{toys}", toys, 2000 + self.layout

    def _demotion_reason(self):
        """Classify the signal before the guard, streak test and level floor."""
        n = self.completed
        if self.goals < .25 * n:
            return "low_goal"
        # Escape a persistent 16-toy plateau. A recovery layout cannot
        # itself trigger this rule.
        if (
            self.mode == "progressive" and self.levels[self.level] == 16
            and 100 * self.goals >= 65 * n and 100 * self.gentle < 10 * n
            and (self.events > 6 * n or (self.events > 4 * n and self.peak_sum > 210 * n))
        ):
            return "high_impact"
        return None

    def stage(self, elapsed, block_seconds, *, allow_demote=True):
        if not allow_demote:
            # Never carry adverse votes across warm-up, even after restore.
            self.streak = max(0, self.streak)
            self.impact_streak = 0
        # A slow machine or a small batch may need more time to finish 32 runs.
        if elapsed >= self.started_s + block_seconds and self.completed >= 32:
            reason = self._demotion_reason() if allow_demote else None
            if self.gate_result() == "pass":
                self.streak = max(0, self.streak) + 1
            elif reason == "low_goal":
                self.streak = min(0, self.streak) - 1
            else:
                self.streak = 0
            self.impact_streak = self.impact_streak + 1 if reason == "high_impact" else 0
            if self.impact_streak == 3:
                self.level = self.levels.index(8)
                self.impact_streak = 0
            elif abs(self.streak) == 2:
                self.level = min(len(self.levels) - 1, max(0, self.level + self.streak // 2))
                self.streak = 0
            self.layout += 1
            self.started_s = elapsed
            self.completed = self.goals = self.clean = self.gentle = self.events = 0
            self.peak_sum = self.dx_m = 0.0
        return self.current()

    def finish_rollout(self, elapsed, block_seconds, *, allow_demote=True):
        """Log the measured block before resetting it. Save the next layout on resume."""
        metrics = self.metrics()
        metrics.update(block_elapsed_s=round(elapsed - self.started_s, 3), block_min_seconds=block_seconds)
        old_level, old_layout = self.level, self.layout
        reason = self._demotion_reason()
        _, toys, _ = self.stage(elapsed, block_seconds, allow_demote=allow_demote)
        decision = "collect"
        if self.layout != old_layout:
            decision = "hold"
            if self.level != old_level:
                decision = "promote" if self.level > old_level else "demote"
        metrics.update(block_decision=decision, block_next_toys=toys,
                       block_demote_guard=not allow_demote,
                       block_demotion_reason=reason if decision != "collect" else None,
                       block_streak=self.streak, block_impact_streak=self.impact_streak)
        return metrics


def penalty_scale(elapsed, budget):
    """Start with inexpensive exploration, then charge full cost after 20%."""
    return 0.35 + 0.65 * min(1.0, elapsed / (0.2 * budget))
