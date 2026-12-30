"""V5-Direct. One density per stage, four independent layouts per vote."""
from dataclasses import asdict, dataclass, field
from math import isfinite

from .distill_mix import MixedLayout
from .rl_gait_course import REQUESTS, _valid

VERSION = "v5_direct_front_v1"
DENSITIES = (0, 1, 2, 4, 8, 16, 24, 48, 80)
LAYOUT, MAPS, MIN_EPISODES = 25, 4, 256
WINDOW = MAPS * LAYOUT


def _layout(iteration, stage):
    index, tick = divmod(iteration - 1, LAYOUT)
    # Late is a role split (40% deterministic, 60% PPO), not a DR ramp.
    return MixedLayout(index, tick, DENSITIES[stage], 1., 1., 0., "late", 1.)


@dataclass
class Course:
    seed: int
    iteration: int = 0
    stage: int = 0
    last_stage: int = 0
    passed: int = 0
    failed: int = 0
    fading: bool = False
    pending: list = field(default_factory=list)

    @property
    def weight(self):
        # The reward clock is independent of the IK actuator fade.
        return max(.05, 1. - self.stage * .12)

    def std(self, initial):
        return .035 + (initial - .035) * ((self.weight - .05) / .95)

    def layout(self):
        return _layout(self.iteration + 1, self.stage)

    def previous(self):
        return _layout(self.iteration, self.last_stage)

    def dump(self):
        return asdict(self)

    @classmethod
    def restore(cls, ck):
        spec = ck["config"]["rl_finetune"]
        data = ck.get("gait_course")
        if not isinstance(data, dict) or spec.get("gait_schedule") != VERSION:
            raise ValueError("Missing V5-Direct curriculum")
        state = cls(**data)
        if (state.dump() != data or state.iteration != ck["iteration"] or state.seed != spec["seed"]
                or state.iteration < 1 or state.stage not in range(len(DENSITIES))
                or state.last_stage not in range(len(DENSITIES)) or abs(state.stage - state.last_stage) > 1
                or state.passed not in range(3) or state.failed not in range(3)
                or (state.passed and state.failed) or type(state.fading) is not bool
                or (state.fading and (not state.stage or state.iteration < 2 * WINDOW or state.failed))
                or (state.passed == 2 and not state.fading)
                or (state.stage != state.last_stage and (state.iteration % WINDOW or state.passed or state.failed))
                or len(state.pending) != (state.iteration % WINDOW + LAYOUT - 1) // LAYOUT
                or any(not _valid(row) for row in state.pending)):
            raise ValueError("V5-Direct checkpoint and curriculum disagree")
        return state

    def advance(self, iteration, greedy, ticks, consistency):
        if iteration != self.iteration + 1 or not isfinite(consistency):
            raise ValueError("Invalid V5-Direct update")
        row = [greedy[k] for k in REQUESTS] + [ticks, ticks * consistency]
        if not _valid(row):
            raise ValueError("Invalid deterministic episodes")
        self.iteration = iteration
        self.last_stage = self.stage
        if iteration % LAYOUT == 1:
            self.pending.append(row)
        else:
            self.pending[-1] = [x + y for x, y in zip(row, self.pending[-1], strict=True)]
        report = dict(gait_stage=self.stage + 1, gait_weight=self.weight, gait_decision="collect")
        if iteration % WINDOW == 0:
            report["gait_decision"] = self._vote(report)
            self.pending.clear()
        report.update(gait_next_stage=self.stage + 1, gait_next_weight=self.weight,
                      gait_streak=self.passed, gait_bad_streak=self.failed,
                      next_toys=DENSITIES[self.stage])
        return report

    def _vote(self, report):
        report["gait_window_episodes"] = [r[0] for r in self.pending]
        if any(r[0] < MIN_EPISODES or not r[6] for r in self.pending):
            self.passed = self.failed = 0
            self.fading = False
            return "insufficient"

        def rate(i, denom=0):
            return sum(row[i] / row[denom] for row in self.pending) / MAPS

        goal, fall, outside, gentle, agreement = rate(1), rate(2), rate(3), rate(5), rate(7, 6)
        report.update(gait_window_goal_rate=goal, gait_window_fall_rate=fall,
                      gait_window_outside_rate=outside, gait_window_agreement=agreement,
                      gait_window_gentle_rate=gentle)
        safe = (goal >= .65 and fall <= .10 and outside <= .20 and agreement >= .70
                and gentle >= .50 and not any(r[4] for r in self.pending))
        self.passed = min(2, self.passed + 1) if safe else 0
        self.failed = 0 if safe else min(2, self.failed + 1)
        self.fading = self.passed == 2
        step = int(self.passed == 2 and self.stage < len(DENSITIES)-1) - int(self.failed == 2 and self.stage > 0)
        if step:
            self.stage += step
            self.passed = self.failed = 0
            return "promote" if step > 0 else "demote"
        return ("stable" if self.passed == 2 else "pass") if safe else "hold"
