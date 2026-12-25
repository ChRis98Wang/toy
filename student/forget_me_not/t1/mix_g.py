"""Outcome-gated Toy mixed layouts. Training sampler only, never actor input."""
from dataclasses import asdict
from math import isfinite
from random import Random

from .distill_mix import MixedLayout


VERSION = "adaptive_mix_v1"
BANDS = ((4, 8, 12, 16), (24, 32), (48, 64), (80,))
# Whole-episode teacher probability, full physics share, heavy ToF share,
# probabilities of the four bands and the legacy monitor's phase name.
STAGES = (
    (1., .25, .30, (50, 30, 15, 5), "early"),
    (.60, .25, .30, (50, 30, 15, 5), "early"),
    (.30, .50, .50, (30, 35, 25, 10), "middle"),
    (.10, .65, .60, (15, 25, 35, 25), "late"),
    (0., .75, .70, (10, 20, 40, 30), "late"),
)
# Floors for student arrival and gentle arrival, maximum teacher advantage
# on gentle arrivals, and minimum difficulty represented in each decision.
GATES = {1: (.75, .15, .50, 4), 2: (.80, .20, .35, 24), 3: (.85, .25, .20, 48)}
# Compare event counts with one pseudo-event on each side to remain defined
# when a sparse teacher layout has no collisions. Peak force gap is in N.
IMPACT_LIMITS = {1: (4., 120.), 2: (2.5, 90.), 3: (1.8, 60.)}
WARM_LAYOUTS = 3
WINDOW = 4
STREAK = 2
MIN_STUDENT = 256
MIN_TEACHER = 64
BOOST = .15
STUDENT_LED = (1., .40, .20, .05, 0.)
RECOVERY = .10
_EMPTY = (0, 0, 0, 0, 0., 0.)


def reset_assist(draw, beta, failed_student, *, student_led=False):
    """Add demonstrations on reset only, never during an autonomous episode.

    Do not stack this with the layout-level boost. The learner's policy never
    sees the reason for a reset or any teacher authority flag.
    """
    if student_led:
        if beta not in STUDENT_LED[1:4]:
            return draw < beta
        return (draw < beta) | (failed_student & (draw < beta + RECOVERY))
    if beta not in (STAGES[i][0] for i in GATES):
        return draw < beta
    return (draw < beta) | (failed_student & (draw < beta + BOOST))


def _valid(counts):
    n, g, q, f, events, peak = counts
    return (all(type(v) is int for v in counts[:4]) and 0 <= q <= g <= n and 0 <= f <= n
            and all(v is None or (isfinite(v) and v >= 0.) for v in (events, peak)))


def _add(counts, scores):
    new = tuple(scores[k] for k in ("episodes", "goals", "gentle_goals", "faults"))
    if not _valid((*new, 0., 0.)):
        raise ValueError("Invalid autonomous or teacher episode counts")
    if not new[0]:
        return counts
    # Totals weight iterations by complete episodes. Missing optional fields
    # keep the entire layout unknown rather than substituting zero impacts.
    for key in ("events_per_episode", "mean_peak_n"):
        value = scores.get(key)
        new += (None if value is None else value * new[0],)
    if not _valid(new):
        raise ValueError("Invalid per-episode contact statistics")
    return tuple(None if a is None or b is None else a + b for a, b in zip(counts, new))


def _rates(counts):
    n, g, q = counts[:3]
    return (g/n, q/n) if n else (None, None)


def _impact(student, teacher):
    if not student[0] or not teacher[0]:
        return None, None
    s, t = student[0], teacher[0]
    ratio = gap = None
    if student[4] is not None and teacher[4] is not None:
        ratio = (1 + student[4]/s) / (1 + teacher[4]/t)
    if student[5] is not None and teacher[5] is not None:
        gap = student[5]/s - teacher[5]/t
    return ratio, gap


def _impact_ok(stage, ratio, gap):
    events_max, peak_max = IMPACT_LIMITS[stage]
    return (ratio is None or ratio <= events_max) and (gap is None or gap <= peak_max)


def _mean(rows):
    # Equal weight per map for both actors. Faster episodes (including falls)
    # must not change the difficulty mix on one side of the comparison.
    means = []
    for col in zip(*(r[1:] for r in rows)):
        values = [x for x in col if x is not None]
        means.append(sum(values) / len(values) if values else None)
    return means


class MixG:
    """One decision after an entire layout, independent of the planned end time.

    current() is read-only. Call advance() exactly once after each update,
    with disjoint whole-episode reports from Stream.collect. Resume with the
    sampler state from the same iteration as the optimizer and policy.
    """

    def __init__(self, seed, layout_iters, until, state=None, *, autonomous_only=False):
        if any(type(x) is not int for x in (seed, layout_iters, until)) or min(seed, layout_iters-1, until-1) < 0:
            raise ValueError("Expected a nonnegative seed and positive layout length and budget")
        self.seed, self.layout_iters, self.until = seed, layout_iters, until
        if type(autonomous_only) is not bool:
            raise ValueError("Expected a boolean autonomous_only flag")
        self.autonomous_only = autonomous_only
        self.stage = 4 if autonomous_only else 0
        self.iteration = self.streak = 0
        self.student = self.teacher = _EMPTY
        self.window = []
        self.hard = set()
        self.last = None
        if state is not None:
            self._restore(state)

    def state_dict(self):
        return dict(version=VERSION, seed=self.seed, layout_iters=self.layout_iters, until=self.until,
                    iteration=self.iteration, stage=self.stage, streak=self.streak, autonomous_only=self.autonomous_only,
                    student=self.student, teacher=self.teacher, window=list(self.window), hard=sorted(self.hard),
                    last=asdict(self.last) if self.last else None,
                    last_layout=self.last.layout if self.last else None,
                    last_toys=self.last.toys if self.last else None)

    def _restore(self, state):
        try:
            if (any(state[k] != getattr(self, k) for k in ("seed", "layout_iters", "until"))
                    or state["autonomous_only"] is not self.autonomous_only or state["version"] != VERSION):
                raise ValueError("Wrong mixed schedule")
            self.iteration, self.stage, self.streak = (state[k] for k in ("iteration", "stage", "streak"))
            self.student, self.teacher = tuple(state["student"]), tuple(state["teacher"])
            self.window, self.hard = list(map(tuple, state["window"])), set(state["hard"])
            self.last = MixedLayout(**state["last"]) if state["last"] else None
            levels = set(sum(BANDS, ()))
            completed = self.iteration // self.layout_iters
            if (not all(type(i) is int for i in (self.iteration, self.stage, self.streak))
                    or self.iteration < 0 or self.stage not in range(len(STAGES)) or self.streak not in range(STREAK)
                    or not _valid(self.student) or not _valid(self.teacher)
                    or (self.iteration % self.layout_iters == 0 and (self.student != _EMPTY or self.teacher != _EMPTY))
                    or not self.hard <= levels or len(self.window) >= WINDOW
                    or any(n not in levels or not (0 <= q <= g <= 1 and 0 <= tq <= tg <= 1)
                           or (ratio is not None and not (isfinite(ratio) and ratio > 0.))
                           or (gap is not None and not isfinite(gap))
                           for n, g, q, tg, tq, ratio, gap in self.window)
                    or (self.autonomous_only and self.stage != 4)
                    or ((self.stage == 0) != (not self.autonomous_only and completed < WARM_LAYOUTS))
                    or (self.stage not in GATES and (self.window or self.hard or self.streak))
                    or bool(self.iteration) != bool(self.last)
                    or (self.last and (self.last.layout, self.last.layout_steps) !=
                        divmod(self.iteration - 1, self.layout_iters))):
                raise ValueError("Invalid mixed state")
            if self.stage and not self.autonomous_only:
                required = WARM_LAYOUTS + ((self.stage-1) * STREAK + self.streak) * WINDOW + len(self.window)
                if completed < required:
                    raise ValueError("Insufficient layouts for the saved stage")
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError("Invalid or incompatible Mix G sampler checkpoint") from exc

    def current(self, iteration):
        if type(iteration) is not int or iteration != self.iteration + 1:
            raise ValueError("Mix G schedule and student iteration disagree")
        layout, step = divmod(self.iteration, self.layout_iters)
        beta, full, heavy, weights, phase = STAGES[self.stage]
        rng = Random(f"{VERSION}:{self.seed}:{layout}")
        toys = rng.choice(rng.choices(BANDS, weights=weights)[0])
        if self.stage in GATES and toys in self.hard:
            beta += BOOST
        return MixedLayout(layout, step, toys, full, heavy, beta, phase,
                           min(1., self.iteration / max(1, self.until - 1)))

    def _close(self, active, rates):
        if self.stage == 0:
            if active.layout + 1 == WARM_LAYOUTS:
                self.stage = 1
                return "handoff"
            return "warmup"
        if self.stage not in GATES:
            return "autonomous"
        if self.student[3] or self.teacher[3]:
            self.window.clear()
            self.streak = 0
            return "fault"
        if (self.student[0] < MIN_STUDENT or self.teacher[0] < MIN_TEACHER
                or rates[-1] is None or rates[-2] is None):
            return "insufficient"
        goal_min, gentle_min, gap_max, hard_min = GATES[self.stage]
        g, q, tg, tq, ratio, peak_gap = rates
        # Only future visits to this exact count get extra demonstrations.
        if ((g < goal_min and tg - g >= .10)
                or ((q < gentle_min or tq - q > gap_max) and tq - q >= .10)
                or not _impact_ok(self.stage, ratio, peak_gap)):
            self.hard.add(active.toys)
        else:
            self.hard.discard(active.toys)
        self.window.append((active.toys, *rates))
        if len(self.window) < WINDOW:
            return "collect"
        hard = [r for r in self.window if r[0] >= hard_min]
        if not hard:
            self.window.pop(0)
            return "coverage"
        # A good score on sparse layouts cannot mask zero gentle arrivals on
        # the dense layouts. Passed windows do not overlap.
        passed = True
        for rows in (self.window, hard):
            goal, gentle, _, teacher_gentle, ratio, peak_gap = _mean(rows)
            passed &= (goal >= goal_min and gentle >= gentle_min and teacher_gentle - gentle <= gap_max
                       and _impact_ok(self.stage, ratio, peak_gap))
        self.window.clear()
        self.streak = self.streak + 1 if passed else 0
        if self.streak < STREAK:
            return "pass" if passed else "hold"
        self.stage += 1
        self.hard.clear()
        self.streak = 0
        return "promote"

    def advance(self, iteration, scores, demos):
        active = self.current(iteration)
        self.student, self.teacher = _add(self.student, scores), _add(self.teacher, demos)
        rates = (*_rates(self.student), *_rates(self.teacher), *_impact(self.student, self.teacher))
        stage = self.stage
        beta = STAGES[stage][0]
        stats = dict(mix_g_stage=stage, mix_g_base_beta=beta, mix_g_assist=BOOST if active.beta > beta else 0.,
                     mix_g_student_episodes=self.student[0], mix_g_teacher_episodes=self.teacher[0],
                     mix_g_goal_rate=rates[0], mix_g_gentle_rate=rates[1],
                     mix_g_teacher_goal_rate=rates[2], mix_g_teacher_gentle_rate=rates[3],
                     mix_g_event_ratio=rates[4], mix_g_peak_gap_n=rates[5],
                     mix_g_gentle_gap=rates[3] - rates[1] if self.student[0] and self.teacher[0] else None)
        decision = "collect"
        if iteration % self.layout_iters == 0:
            decision = self._close(active, rates)
            self.student = self.teacher = _EMPTY
        self.iteration, self.last = iteration, active
        stats.update(mix_g_next_stage=self.stage, mix_g_streak=self.streak, mix_g_decision=decision)
        return stats
