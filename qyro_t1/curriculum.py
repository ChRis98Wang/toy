"""Promote only on completed traversals, with separate progress and impact gates."""

from dataclasses import dataclass

LEVELS = (16, 32, 64, 96, 112)


@dataclass
class ContactCurriculum:
    level: int = 0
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

    def observe(self, episodes):
        for row in episodes:
            count = row["toy_events"]
            peak = row["peak_toy_force_n"]
            self.completed += 1
            self.goals += int(row["goal"])
            self.clean += int(row["clean_goal"])
            self.gentle += int(row["goal"] and count <= 2 and peak <= 60.0)
            self.events += count
            self.peak_sum += peak
            self.dx_m += row["dx_m"]

    def metrics(self):
        n = self.completed
        return dict(
            block_episodes=n, block_goal_rate=self.goals / n if n else None,
            block_clean_goal_rate=self.clean / n if n else None,
            block_gentle_goal_rate=self.gentle / n if n else None,
            block_mean_toy_events=self.events / n if n else None,
            block_mean_peak_force_n=self.peak_sum / n if n else None,
            block_events_per_net_m=self.events / self.dx_m if self.dx_m > 0 else None,
        )

    def stage(self, elapsed, block_seconds):
        # A slow machine or a small batch may need more time to finish 32 runs.
        if elapsed >= self.started_s + block_seconds and self.completed >= 32:
            if self.goals >= 0.65 * self.completed and self.gentle >= 0.50 * self.completed:
                self.streak = max(0, self.streak) + 1
            elif self.goals < 0.25 * self.completed:
                self.streak = min(0, self.streak) - 1
            else:
                self.streak = 0
            if abs(self.streak) == 2:
                self.level = min(len(LEVELS) - 1, max(0, self.level + self.streak // 2))
                self.streak = 0
            self.layout += 1
            self.started_s = elapsed
            self.completed = self.goals = self.clean = self.gentle = self.events = 0
            self.peak_sum = self.dx_m = 0.0
        toys = LEVELS[self.level]
        return f"continue-{toys}", toys, 2000 + self.layout


def penalty_scale(elapsed, budget):
    """Start with inexpensive exploration, then charge full cost after 20%."""
    return 0.35 + 0.65 * min(1.0, elapsed / (0.2 * budget))
