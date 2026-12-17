"""Success-based curriculum for strict (terminate-on-contact) training only."""

from dataclasses import dataclass

import torch


LEVELS = {
    "classic": (4, 8, 16, 32, 64, 96, 112),
    "progressive": (2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 112),
}
MIXED = (96, 112, 128, 112)


@dataclass
class StrictCourse:
    window: int
    level: int | None = None
    layout: int = 0
    streak: int = 0
    completed: int = 0
    goals: int = 0
    # Pre-mode snapshots numbered their levels using the classic schedule.
    mode: str = "classic"

    def __post_init__(self):
        if self.mode not in LEVELS:
            raise ValueError("Unknown strict course")
        if self.level is None:
            self.level = self.levels.index(16)
        if not (0 <= self.level <= len(self.levels) and self.layout >= 0 and abs(self.streak) <= 1
                and 0 <= self.goals <= self.completed < self.window):
            raise ValueError("Invalid strict curriculum state")
        self._reset_lanes()

    @property
    def levels(self):
        return LEVELS[self.mode]

    def _reset_lanes(self):
        # The simulator is rebuilt on resume. Only completed episodes are persisted.
        self._pending = self._next_reset = None
        self._active = 0

    @classmethod
    def restore(cls, ck, window, num_envs, mode=None):
        if ck is None:
            return cls(window if window is not None else max(128, 2 * num_envs), mode=mode or "classic")
        if "strict_course" not in ck:
            raise ValueError("Start a fresh strict run for the success-based curriculum")
        course = cls(**ck["strict_course"])
        if mode is not None and mode != course.mode:
            raise ValueError("--strict-course must match the checkpoint")
        if window is not None and window != course.window:
            raise ValueError("--success-episodes must match the checkpoint")
        return course

    def stage(self):
        if self.level == len(self.levels):
            toys = MIXED[self.layout % len(MIXED)]
        else:
            toys = self.levels[self.level]
        return f"strict-{toys}", toys, 2000 + self.layout

    def actor_lr(self):
        return 3e-5 if self.level < self.levels.index(112) else 1e-5

    @property
    def _low_goal(self):
        return 100 * self.goals < 25 * self.window

    def _advance(self, *, allow_demote=True):
        if 100 * self.goals >= 65 * self.window:
            self.streak = max(0, self.streak) + 1
        elif allow_demote and self._low_goal:
            self.streak = min(0, self.streak) - 1
        else:
            self.streak = 0
        old = self.level
        if abs(self.streak) == 2:
            self.level = min(len(self.levels), max(0, old + self.streak // 2))
            self.streak = 0
        self.layout += 1
        self.completed = self.goals = 0
        self._reset_lanes()
        if self.level == old:
            return "hold"
        return "promote" if self.level > old else "demote"

    @torch.no_grad()
    def observe(self, batch, info, *, allow_demote=True):
        """Admit the first W start-line episodes, then wait for every admitted lane."""
        done = batch["done"].bool()
        if self._pending is None:
            self._pending = torch.zeros_like(done[0])
            self._next_reset = torch.ones_like(done[0])
        # Mixed resets use x >= 0.38 m. Check x only at a real episode start.
        starts = torch.cat((self._next_reset[None], done[:-1]))
        eligible = starts & (batch["s"][0][..., 0].abs() < 1e-5)
        remaining = self.window - self.completed - self._active
        admitted = eligible & (eligible.flatten().cumsum(0).view_as(done) <= remaining)

        # Index 0 carries the previous rollout's membership. Each reset replaces it.
        t = torch.arange(1, len(done) + 1, device=done.device)[:, None]
        last_start = torch.where(starts, t, 0).cummax(0).values
        member = torch.cat((self._pending[None], admitted)).gather(0, last_start)
        ended = done & member
        successes = ended & info["goal"] & ~info["toy_termination"]
        self._pending = member[-1] & ~done[-1]
        self._next_reset = done[-1].clone()
        n, g, self._active = torch.stack((ended.sum(), successes.sum(), self._pending.sum())).tolist()
        self.completed += n
        self.goals += g
        complete = self.completed == self.window
        stats = dict(
            strict_demote_guard=not allow_demote,
            # Report a low window even when the guard cancels its negative vote.
            strict_demotion_reason="low_goal" if complete and self._low_goal else None,
            strict_window=self.window, strict_episodes=self.completed,
            strict_successes=self.goals, strict_pending=self._active,
            strict_success_rate=self.goals / self.completed if self.completed else None,
            strict_course=self.mode, strict_level=self.level,
        )
        decision = self._advance(allow_demote=allow_demote) if complete else "collect"
        stats.update(strict_decision=decision, strict_streak=self.streak,
                     strict_next_toys=self.stage()[1])
        return stats
