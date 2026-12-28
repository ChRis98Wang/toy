"""Performance-gated soft trot. Only completed deterministic student episodes vote."""
from dataclasses import asdict, dataclass, field
import math
from random import Random

from .distill_mix import MixedLayout

VERSION = "direct_trot_v1"
LAYOUT = 25
# Four maps per window. Keep earlier densities represented after a promotion.
# At high density locomotion can improve long before the first gentle success.
DENSITIES = ((4, 4, 8, 8), (4, 8, 16, 24), (8, 16, 32, 48),
             (16, 32, 48, 80), (16, 48, 80, 96))
WINDOW = LAYOUT * len(DENSITIES[0])
EARLIEST = (3000, 8000, 15000, 30000)
TARGET = (1., .8, .5, .2, .05)
# Arrival, max falls, max outside, min soft contact agreement
GATES = ((.65, .12, .23, .70), (.68, .10, .22, .74), (.70, .10, .20, .77),
         (.70, .09, .20, .80), (.70, .09, .20, .80))
REQUESTS = ("episodes", "goals", "falls", "outside", "faults", "gentle_goals")


def _layout(seed, iteration, stage):
    index, step = divmod(iteration - 1, LAYOUT)
    window, slot = divmod(index, len(DENSITIES[stage]))
    pack = list(DENSITIES[stage])
    Random((seed << 32) + window).shuffle(pack)
    return MixedLayout(index, step, pack[slot], 1., 1., 0., "late", min(1., (iteration-1)/50000.))


@dataclass
class Course:
    seed: int
    iteration: int = 0
    stage: int = 0
    passed: int = 0
    fade: int = 0
    pending: list = field(default_factory=list)
    last_stage: int = 0

    @property
    def weight(self):
        if not self.stage:
            return 1.
        hi, lo = TARGET[self.stage - 1:self.stage + 1]
        return max(lo, hi + (lo - hi) * (self.fade / 15.))

    def std(self, initial):
        # Alter exploration only between batches. Guard and likelihood use
        # the very same std that generated each batch.
        return .035 + (initial - .035) * ((self.weight - .05) / .95)

    def layout(self):
        return _layout(self.seed, self.iteration + 1, self.stage)

    def previous(self):
        if not self.iteration:
            raise ValueError("No previous RL gait layout")
        return _layout(self.seed, self.iteration, self.last_stage)

    def dump(self):
        return asdict(self)

    @classmethod
    def restore(cls, ck):
        spec = ck["config"]["rl_finetune"]
        data = ck.get("gait_course")
        if not isinstance(data, dict) or spec.get("gait_schedule") != VERSION:
            raise ValueError("Missing or incompatible RL gait course")
        state = cls(**data)
        if (state.dump() != data or state.iteration != ck["iteration"] or state.seed != spec["seed"]
                or not 1 <= state.iteration or state.stage not in range(len(TARGET))
                or state.last_stage not in (state.stage, state.stage-1) or state.last_stage < 0
                or state.passed not in range(3) or state.fade not in range(16)
                or (state.stage == 0 and state.fade)
                or (state.stage and state.iteration < EARLIEST[state.stage-1])
                or (state.last_stage != state.stage and (state.iteration % WINDOW or state.fade or state.passed))
                or len(state.pending) != (state.iteration % WINDOW + LAYOUT - 1) // LAYOUT
                or any(not _valid(row) for row in state.pending)):
            raise ValueError("RL gait checkpoint and course disagree")
        return state

    def advance(self, iteration, greedy, ticks, consistency):
        if iteration != self.iteration + 1:
            raise ValueError("Nonsequential RL gait update")
        sample = [greedy[k] for k in REQUESTS] + [ticks, ticks * consistency]
        if not _valid(sample):
            raise ValueError("Invalid deterministic gait statistics")
        self.last_stage = self.stage
        self.iteration = iteration
        if iteration % LAYOUT == 1:
            self.pending.append(sample)
        else:
            self.pending[-1] = [a + b for a, b in zip(self.pending[-1], sample)]
        report = {"gait_stage": self.stage + 1, "gait_weight": self.weight, "gait_decision": "collect"}
        if iteration % WINDOW == 0:
            report["gait_decision"] = self._gate(report)
            self.pending.clear()
        report.update(gait_next_stage=self.stage + 1, gait_next_weight=self.weight, gait_streak=self.passed)
        return report

    def _gate(self, report):
        # Equal layout weight, not a pooled statistic dominated by early falls.
        if any(n < 256 or faults or not ticks for n, _, _, _, faults, _, ticks, _ in self.pending):
            self.passed = 0
            return "invalid"
        def rate(i, denom=0):
            return sum(row[i] / row[denom] for row in self.pending) / len(self.pending)
        goal, fall, outside, contact = rate(1), rate(2), rate(3), rate(7, 6)
        report.update(gait_window_goal_rate=goal, gait_window_fall_rate=fall,
                      gait_window_outside_rate=outside, gait_window_agreement=contact,
                      gait_window_gentle_rate=rate(5))
        g, f, o, c = GATES[self.stage]
        if goal < g or fall > f or outside > o or contact < c:
            self.passed = 0
            return "hold"
        self.passed = min(2, self.passed + 1)
        if self.passed < 2:
            return "pass"
        if self.stage and self.fade < 15:
            self.fade += 1
            return "fade"
        if self.stage < len(EARLIEST) and self.iteration >= EARLIEST[self.stage]:
            self.stage += 1
            self.passed = self.fade = 0
            return "promote"
        return "stable"


def _valid(row):
    return (len(row) == 8 and all(type(x) is int and x >= 0 for x in row[:7])
            and row[1] + max(row[2:4]) + row[4] <= row[0] and row[5] <= row[1]
            and math.isfinite(row[7]) and 0 <= row[7] <= row[6])
