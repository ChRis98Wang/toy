"""Closed-loop K curriculum. Only completed, deterministic student episodes vote."""
from dataclasses import asdict, replace
from random import Random

from .k_motion import VERSION
from .mix_i import LEVELS, SHARES, MixI

# One shuffled pack per original DR window. Half the final pack is dense.
_PACKS = (LEVELS[:3] * 4, LEVELS[:6] * 2, LEVELS + LEVELS[-3:])
_PHASE = ("early", "middle", "late")
_FIRST_PROMOTION = (1500, 3000)
_KEYS = ("episodes", "goals", "falls", "outside", "faults")
_ZERO = (0,) * len(_KEYS)
_MIN_EPISODES = 256
_MIN_WARMUP = 500
_WINDOW = 12


def _valid(counts):
    return (isinstance(counts, tuple) and len(counts) == len(_KEYS)
            and all(type(v) is int and v >= 0 for v in counts)
            # A fall and an exit can share one terminal tick. Goals and numeric faults cannot.
            and counts[1] + max(counts[2:4]) + counts[4] <= counts[0])


def _pack(seed, cycle, stage):
    toys = list(_PACKS[stage])
    Random((seed << 32) + cycle).shuffle(toys)
    return toys


class MotionCourse(MixI):
    """Keep the original DR, seeds and lane protocol. Shift difficulty only between packs."""

    def __init__(self, seed, layout_iters, until, state=None):
        super().__init__(seed, layout_iters, until, k_scratch=True, stable_k=True)
        self.stage, self.streak, self.scale = 0, 0, 1.
        # Last demonstration-only (no PPO) iteration. None keeps 80/20/0 active.
        self.warmup_end = None
        self.counts, self.pack, self.last = _ZERO, [], None
        if state is not None:
            self._restore(state)

    def reset_layout_evidence(self):
        """Do not carry a pass, failure or partial batch across scene geometries."""
        self.streak = 0
        self.pack = [_ZERO] * len(self.pack)
        self.counts = None if self.iteration % self.layout_iters else _ZERO

    def state_dict(self):
        return dict(**super().state_dict(), motion_k=VERSION, stage=self.stage,
                    streak=self.streak, scale=self.scale, warmup_end=self.warmup_end, counts=self.counts,
                    pack=list(self.pack), last=asdict(self.last) if self.last else None)

    def _restore(self, state):
        # Never guess missing measurements or silently restart a partly accumulated pack.
        if not isinstance(state, dict):
            raise ValueError("Expected K-Motion curriculum state")
        self.iteration = state.get("iteration")
        if type(self.iteration) is not int or not 0 <= self.iteration <= self.until:
            raise ValueError("Invalid K-Motion iteration")
        # Pre-gate checkpoints never saved the results of the first two packs.
        # Carry partial counts, never invent a pass. Keep already active PPO runs joint.
        if "warmup_end" not in state:
            state = dict(state, warmup_end=_MIN_WARMUP if self.iteration > _MIN_WARMUP else None)
        self.warmup_end = state["warmup_end"]
        self.stage, self.streak, self.scale = (state.get(k) for k in ("stage", "streak", "scale"))
        self.counts, self.pack = state.get("counts"), state.get("pack")
        width = _WINDOW * self.layout_iters
        end = self.warmup_end
        if end is None:
            if (self.stage != 0 or self.scale != 1. or self.streak not in (0, 1)
                    or (self.streak and self.iteration < width)):
                raise ValueError("Invalid K-Motion warmup state")
        elif (type(end) is not int or end > self.iteration
              or (end == _MIN_WARMUP and self.iteration <= _MIN_WARMUP)
              or (end != _MIN_WARMUP and (end < max(_MIN_WARMUP, 2 * width) or end % width))
              or (end == self.iteration and (self.stage or self.streak or self.scale != 1.))):
            raise ValueError("Invalid K-Motion warmup boundary")
        if (type(self.stage) is not int or self.stage not in range(3)
                or (self.stage and self.iteration < _FIRST_PROMOTION[self.stage - 1])
                or type(self.streak) is not int or self.streak not in (-1, 0, 1, 2)
                or type(self.scale) is not float or not .1 <= self.scale <= 1.
                or (self.counts is not None and not _valid(self.counts)) or not isinstance(self.pack, list)
                or len(self.pack) != self.iteration // self.layout_iters % _WINDOW
                or not all(_valid(x) for x in self.pack)
                or (self.iteration % self.layout_iters == 0 and self.counts != _ZERO)):
            raise ValueError("Invalid K-Motion curriculum state")
        self.pack = list(self.pack)
        if self.iteration:
            # A decision at this exact boundary may have changed the *next* stage.
            previous = state.get("last")
            if not isinstance(previous, dict):
                raise ValueError("Missing K-Motion previous layout")
            phase = previous.get("phase")
            last_stage = _PHASE.index(phase) if phase in _PHASE else 0
            if (abs(last_stage - self.stage) > 1
                    or (last_stage != self.stage and self.iteration % width)):
                raise ValueError("Invalid K-Motion previous stage")
            self.iteration -= 1
            self.last = self._layout(self.iteration + 1, last_stage)
            self.iteration += 1
        if state != self.state_dict():
            raise ValueError("K-Motion checkpoint and schedule disagree")

    def _layout(self, iteration, stage):
        base = super().current(iteration)
        cycle, slot = divmod(base.layout, _WINDOW)
        phase = "warmup" if self.warmup_end is None or iteration <= self.warmup_end else _PHASE[stage]
        return replace(base, toys=_pack(self.seed, cycle, stage)[slot], phase=phase, beta=SHARES[phase][0])

    def current(self, iteration):
        return self._layout(iteration, self.stage)

    def imitation_scale(self, iteration):
        if iteration != self.iteration + 1:
            raise ValueError("Expected the next K-Motion iteration")
        return self.scale

    def _gate(self, cycle, log):
        # Equal layout weights. Dense encounters cannot veto locomotion competence.
        # Check low and medium bands separately to prevent easy maps masking drift.
        passed, weak = True, False
        toys = _pack(self.seed, cycle, self.stage)
        for label, lo, hi, goal_min, fall_max, outside_max in (
                ("low", 4, 12, .70, .10, .20), ("mid", 16, 32, .65, .12, .22)):
            rows = [row for t, row in zip(toys, self.pack) if lo <= t <= hi]
            if not rows:
                continue
            log[f"motion_{label}_min_episodes"] = min(row[0] for row in rows)
            log[f"motion_{label}_faults"] = sum(row[4] for row in rows)
            if any(row[0] < _MIN_EPISODES or row[4] for row in rows):
                self.streak = 0
                return "invalid"
            rates = [round(sum(row[k] / row[0] for row in rows) / len(rows), 12) for k in (1, 2, 3)]
            goal, fall, outside = rates
            log.update({f"motion_{label}_{key}_rate": value for key, value in
                        zip(("goal", "fall", "outside"), rates)})
            passed &= goal >= goal_min and fall <= fall_max and outside <= outside_max
            # If only the newly introduced band is hard, keep practicing it.
            if label == "low" or self.stage == 2:
                weak |= goal < goal_min - .10 or fall > fall_max + .06 or outside > outside_max + .08

        if passed and self.stage < 2:
            self.streak = min(2, max(0, self.streak) + 1)
            if self.warmup_end is None:
                if self.streak == 2 and self.iteration >= _MIN_WARMUP:
                    self.warmup_end = self.iteration
                    self.streak = 0  # 30% -> 10% requires two new windows.
                    return "handoff"
                return "passed"
            if (self.streak == 2 and self.iteration >= _FIRST_PROMOTION[self.stage]
                    and (self.stage == 0 or self.scale <= .601)):
                self.stage += 1
                self.streak = 0
                return "promote"
            return "passed"
        if weak and self.stage > 0:
            if self.streak == -1:
                self.stage -= 1
                self.streak = 0
                return "recover"
            self.streak = -1
            return "weak"
        self.streak = 0
        return "hold"

    def advance(self, iteration, evidence, demos):
        active = self.current(iteration)
        domain = evidence.get("domain", {})
        # A missing stream (e.g. a smoke run) invalidates this layout's gate.
        row = tuple(domain.get("mix_i_greedy_" + key) for key in _KEYS)
        if None in row:
            self.counts = None
        elif not _valid(row):
            raise ValueError("Invalid deterministic student counts")
        log = super().advance(iteration, evidence, demos)
        self.last = active
        if self.counts is not None:
            self.counts = tuple(a + b for a, b in zip(self.counts, row))
        decision = "collect"
        if active.layout_steps == self.layout_iters - 1:
            self.pack.append(self.counts or _ZERO)
            self.counts = _ZERO
            if len(self.pack) == _WINDOW:
                cycle = active.layout // _WINDOW
                # Only old runs that already unlocked at 500 have a split pack.
                if self.warmup_end == _MIN_WARMUP and cycle == _MIN_WARMUP // (_WINDOW * self.layout_iters):
                    decision = "legacy_split"
                else:
                    decision = self._gate(cycle, log)
                self.pack = []

        # Retain a small label anchor, never a teacher action in deterministic lanes.
        # A weak pack pauses decay. On demotion regain supervision within 250 ticks.
        target = (1., .6, .1)[self.stage]
        if decision == "promote" and self.stage == 2:
            self.scale = .6
        elif self.scale < target:
            self.scale = min(target, self.scale + .002)
        elif self.streak >= 0 and decision not in ("promote", "invalid"):
            self.scale = max(target, self.scale - (.4 / 1500 if self.stage == 1 else .5 / 6000))
        log.update(motion_stage=0 if active.phase == "warmup" else _PHASE.index(active.phase) + 1,
                   motion_next_stage=0 if self.warmup_end is None else self.stage + 1,
                   motion_warmup_end=self.warmup_end or 0, motion_streak=self.streak,
                   motion_window_layouts=(active.layout % _WINDOW) + 1,
                   motion_decision=decision, motion_next_imitation=self.scale)
        return log
