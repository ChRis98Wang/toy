"""Balanced mixed layouts with independent, reversible handoff per toy count."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import isfinite
from random import Random

from .distill_mix import MixedLayout
from .mix_g import (BANDS, BOOST, GATES, MIN_STUDENT, MIN_TEACHER, STAGES, STREAK,
                    WARM_LAYOUTS, MixG, _EMPTY, _add, _impact, _impact_ok, _rates, _valid)

VERSION = "adaptive_mix_v2"
LEVELS = sum(BANDS, ())
BLOCK = len(LEVELS) + 3
MIN_LANDINGS = 256
LANDING_PROTOCOL = "first_touch_v1"
# Max mean XY error (cm), minimum observed coverage, max share over 5 cm.
# The final stage must retain the precision required to withdraw its teacher.
LANDING_GATES = {1: (5., .80, .40), 2: (3.5, .85, .25), 3: (2.5, .90, .10)}
_NO_LANDINGS = (0, 0., 0, 0)  # observed, sum cm, completed swings, over 5 cm


@lru_cache(maxsize=64)
def _block(seed, index):
    """Cover every exact count once, plus three medium/dense layouts per block."""
    rng = Random(f"{VERSION}:{seed}:{index}")
    toys = [*LEVELS, *(rng.choice(band) for band in BANDS[1:])]
    rng.shuffle(toys)
    return tuple(toys)


def _full_dr(scores):
    # Stream samples physical intensity before any reset and V25 after capture.
    # Require full settings throughout the layout, including ticks with no ends.
    domain = scores.get("domain") or {}
    readings = ("dr_vision_ramp", "dr_vision_heavy_share", "dr_vision_strength_mean", "dr_physics_full_share")
    return (all(type(domain.get(k)) in (int, float) and domain[k] == 1. for k in readings)
            and type(domain.get("dr_full_episodes")) is int and domain["dr_full_episodes"] == scores["episodes"]
            and type(domain.get("dr_weak_episodes")) is int and domain["dr_weak_episodes"] == 0)


def _add_landings(previous, scores):
    # An explicitly empty rollout contributes no contacts. Missing data
    # invalidates the map, even if another rollout has enough observations.
    count, error = scores.get("landing_observed_count"), scores.get("landing_observed_error_cm")
    expected = scores.get("landing_expected_count")
    unsafe = scores.get("landing_unsafe_count")
    if (previous is None or any(type(x) is not int for x in (count, expected, unsafe))
            or not 0 <= unsafe <= count <= expected):
        return None
    if not count:
        error = 0.
    if type(error) not in (int, float) or not isfinite(error) or error < 0:
        return None
    total = previous[1] + count * error
    if not isfinite(total):
        return None
    return previous[0] + count, total, previous[2] + expected, previous[3] + unsafe


def _landing_decision(stage, landing):
    """A real miss can trigger recovery even if there were no measured strikes."""
    if landing is None or landing[2] < MIN_LANDINGS:
        return "insufficient"
    count, total, expected, unsafe = landing
    max_error, min_coverage, max_unsafe = LANDING_GATES[stage]
    if count < min_coverage * expected:
        return "hold"
    if count < MIN_LANDINGS:
        return "insufficient"
    return "pass" if total <= max_error * count and unsafe <= max_unsafe * count else "hold"


def _passes(stage, student, reference):
    goal, gentle = _rates(student)
    teacher_gentle = _rates(reference)[1]
    arrival_min, gentle_min, gap_max, _ = GATES[stage]
    return (goal >= arrival_min and gentle >= gentle_min and teacher_gentle - gentle <= gap_max
            and _impact_ok(stage, *_impact(student, reference)))


def passes_final_level(student, teacher):
    """Apply the last handoff criteria to two frozen evaluation summaries.

    The evaluator checks matching simulator configuration, full DR, holdout
    identities and checkpoint provenance before calling this pure function.
    """
    try:
        if any(type(row[k]) not in (int, float) for row in (student, teacher)
               for k in ("events_per_episode", "mean_peak_n")):
            return False
        a, b = _add(_EMPTY, student), _add(_EMPTY, teacher)
        landing = _add_landings(_NO_LANDINGS, student)
        return (a[0] >= MIN_STUDENT and b[0] >= MIN_TEACHER and not a[3] and not b[3]
                and _passes(3, a, b) and _landing_decision(3, landing) == "pass")
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


@dataclass
class _Level:
    stage: int = 1
    streak: int = 0
    failures: int = 0
    # The last full-DR teacher baseline stays frozen during autonomous checks.
    reference: tuple = _EMPTY
    verified: bool = False
    audited: bool = False
    full_next: bool = False

    def exam(self):
        return (self.stage == 3 and self.streak > 0) or self.full_next

    def close(self, student, teacher, verified_dr, interrupted, landing):
        exam = self.exam()
        # Full-strength probes continue every other visit even after a
        # demotion. A promotion from 3 to 4 always requires a full probe.
        self.audited |= exam
        self.full_next = self.audited and not exam
        if interrupted or student[3] or teacher[3]:
            self.streak = self.failures = 0
            self.verified = False
            return "fault" if student[3] or teacher[3] else "insufficient"
        stage = min(self.stage, 3)
        placement = _landing_decision(stage, landing)
        reference = teacher if self.stage < 4 else self.reference
        if (student[0] < MIN_STUDENT or reference[0] < MIN_TEACHER
                or None in _impact(student, reference) or (exam and not verified_dr)
                or placement == "insufficient"):
            # Missing measurements cannot count as wins or as policy failures.
            self.streak = self.failures = 0
            self.verified = False
            return "insufficient"
        if placement != "pass" or not _passes(stage, student, reference):
            self.verified = False
            self.streak = 0
            self.failures = min(self.failures + 1, STREAK)
            if self.stage > 1 and self.failures == STREAK:
                self.stage -= 1
                self.failures = 0
                self.reference = _EMPTY
            return "hold"
        self.failures = 0
        if self.stage == 4:
            # Any miss above invalidates even an earlier full-DR exam.
            # Every count is re-examined at least once every two visits.
            self.verified |= exam
            return "autonomous"
        self.streak += 1
        if self.streak < STREAK:
            return "pass"
        if self.stage == 3:
            self.reference = teacher
            self.full_next = True
        self.stage += 1
        self.streak = 0
        return "promote"


class MixAdaptiveV2:
    """Advance once per optimizer update. Only complete layouts change control."""

    def __init__(self, seed, layout_iters, until, state=None, *, autonomous_only=False, dr_floor_stage=None,
                 student_led=False):
        from .mix_g import STUDENT_LED, RECOVERY
        if isinstance(state, dict):
            student_led = state.get("student_led", False)
        if type(student_led) is not bool:
            raise ValueError("Invalid student-led schedule")
        self.student_led = student_led
        self.authority = STUDENT_LED if student_led else tuple(row[0] for row in STAGES)
        self.boost = RECOVERY if student_led else BOOST
        # Retain v1's warmup maps (including the paired sizing probe).
        warmup = MixG(seed, layout_iters, until, autonomous_only=autonomous_only)
        self._warmup = []
        for layout in range(WARM_LAYOUTS):
            warmup.iteration = layout * layout_iters
            self._warmup.append(warmup.current(warmup.iteration + 1))
        self.seed, self.layout_iters, self.until = seed, layout_iters, until
        self.autonomous_only = autonomous_only
        if dr_floor_stage is None:
            dr_floor_stage = state.get("dr_floor_stage") if isinstance(state, dict) else 1
        if type(dr_floor_stage) is not int or dr_floor_stage not in range(5):
            raise ValueError("Expected a DR floor stage between zero and four")
        self.dr_floor_stage = dr_floor_stage
        self.dr_stage = max(dr_floor_stage, 4 if autonomous_only else 1)
        self.levels = {n: _Level(stage=4 if autonomous_only else 1, full_next=self.dr_stage == 4)
                       for n in LEVELS}
        self.iteration = 0
        self.last = None
        self.student = self.teacher = _EMPTY
        self._landing = _NO_LANDINGS
        self._verified_dr = True
        self._interrupted = False
        self._history = []
        self._origin = None
        if state is not None:
            self._restore(state)

    @property
    def stage(self):
        if not self.autonomous_only and self.iteration < WARM_LAYOUTS * self.layout_iters:
            return 0
        return min(entry.stage for entry in self.levels.values())

    @property
    def ppo_ready(self):
        return (not self.autonomous_only and self.iteration % self.layout_iters == 0
                and self.stage == 4 and all(entry.verified for entry in self.levels.values()))

    @classmethod
    def require_ppo_ready(cls, state, iteration):
        try:
            sampler = cls(state["seed"], state["layout_iters"], state["until"], state)
            if sampler.iteration == iteration and sampler.ppo_ready:
                return
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError("Invalid adaptive v2 graduation record") from exc
        raise ValueError("PPO requires a graduated student and full-DR autonomous passes at every toy count "
                         "with at least 256 first contacts, 90% coverage, mean error at most 2.5 cm "
                         "and at most 10% over 5 cm")

    def current(self, iteration):
        if type(iteration) is not int or iteration != self.iteration + 1:
            raise ValueError("Adaptive v2 schedule and student iteration disagree")
        layout, step = divmod(self.iteration, self.layout_iters)
        # All counts share the highest regular DR mix ever reached. A weak
        # count recovers with additional demonstrations at the same strength.
        _, full, heavy, _, phase = STAGES[self.dr_stage]
        if self.stage == 0:
            return replace(self._warmup[layout], layout_steps=step, full=full, heavy=heavy, phase=phase,
                           progress=min(1., self.iteration / max(1, self.until - 1)))
        index, slot = divmod(layout - (0 if self.autonomous_only else WARM_LAYOUTS), BLOCK)
        toys = _block(self.seed, index)[slot]
        level = self.levels[toys]
        beta = self.authority[level.stage]
        if level.failures and level.stage < 4:
            beta += self.boost
        if level.exam():
            full = heavy = 1.
        return MixedLayout(layout, step, toys, full, heavy, beta, phase,
                           min(1., self.iteration / max(1, self.until - 1)))

    def invalidate_partial_layout(self):
        """A cold restart can repeat initial draws. Keep diagnostics, exclude the map."""
        if self.iteration % self.layout_iters:
            self._interrupted = True

    def _close(self, active):
        self._history.append((self.student, self.teacher, self._verified_dr, self._interrupted, self._landing))
        level = self.levels[active.toys]
        if self.autonomous_only:
            # Fine-tuning must remain strictly on-policy, even on failed maps.
            level.full_next = not level.full_next
            decision = "autonomous"
        elif active.layout < WARM_LAYOUTS:
            decision = "handoff" if active.layout + 1 == WARM_LAYOUTS else "warmup"
        else:
            decision = level.close(self.student, self.teacher, self._verified_dr, self._interrupted, self._landing)
            self.dr_stage = max(self.dr_stage, level.stage)
            if decision == "promote" and level.stage == 4 and self.stage == 4:
                # Require every verification to be collected after the final
                # withdrawal. Earlier checks may predate a difficult recovery.
                for entry in self.levels.values():
                    entry.verified, entry.full_next = False, True
        self.student = self.teacher = _EMPTY
        self._landing = _NO_LANDINGS
        self._verified_dr, self._interrupted = True, False
        return decision

    def advance(self, iteration, scores, demos):
        active = self.current(iteration)
        level = self.levels[active.toys]
        stage = level.stage if self.stage else 0
        beta = self.authority[stage]
        exam = active.full == active.heavy == 1.
        dr_stage = self.dr_stage
        student, teacher = _add(self.student, scores), _add(self.teacher, demos)
        _check_totals(active, student, teacher)
        if exam:
            self._verified_dr &= _full_dr(scores)
        self._landing = landing = _add_landings(self._landing, scores)
        count, total, expected, unsafe = landing if landing is not None else (None,) * 4
        gate = min(3, max(1, stage))
        max_error, min_coverage, max_unsafe = LANDING_GATES[gate]
        self.student, self.teacher = student, teacher
        g, q = _rates(student)
        tg, tq = _rates(teacher)
        ratio, peak = _impact(student, teacher)
        ref = level.reference if stage == 4 else teacher
        ref_ratio, ref_peak = _impact(student, ref)
        ref_gap = _rates(ref)[1] - q if student[0] and ref[0] else None
        checked = exam and self._verified_dr and not self._interrupted
        decision = self._close(active) if iteration % self.layout_iters == 0 else "collect"
        self.iteration, self.last = iteration, active
        following = level.stage if self.stage else 0
        return dict(mix_g_stage=stage, mix_g_next_stage=following, mix_g_base_beta=beta,
                    mix_v2_student_led=self.student_led, mix_g_assist=self.boost if active.beta > beta else 0.,
                    mix_g_student_episodes=student[0], mix_g_teacher_episodes=teacher[0],
                    mix_g_goal_rate=g, mix_g_gentle_rate=q, mix_g_teacher_goal_rate=tg,
                    mix_g_teacher_gentle_rate=tq, mix_g_event_ratio=ratio, mix_g_peak_gap_n=peak,
                    mix_g_gentle_gap=tq - q if student[0] and teacher[0] else None,
                    mix_g_streak=level.streak, mix_g_decision=decision,
                    mix_v2_global_stage=self.stage, mix_v2_full_exam=exam, mix_v2_dr_verified=checked,
                    mix_v2_landing_count=count, mix_v2_landing_error_cm=total/count if count else None,
                    mix_v2_landing_expected=expected, mix_v2_landing_unsafe=unsafe,
                    mix_v2_landing_coverage=count/expected if expected else None,
                    mix_v2_landing_unsafe_rate=unsafe/count if count else None,
                    mix_v2_landing_max_cm=max_error, mix_v2_landing_min_coverage=min_coverage,
                    mix_v2_landing_max_unsafe_rate=max_unsafe,
                    mix_v2_landing_pass=_landing_decision(gate, landing) == "pass",
                    mix_v2_dr_stage=dr_stage, mix_v2_next_dr_stage=self.dr_stage,
                    mix_v2_reference_event_ratio=ref_ratio, mix_v2_reference_peak_gap_n=ref_peak,
                    mix_v2_reference_gentle_gap=ref_gap,
                    mix_v2_demoted=following < stage, mix_v2_failures=level.failures,
                    mix_v2_graduated=sum(e.stage == 4 for e in self.levels.values()),
                    mix_v2_verified=sum(e.verified for e in self.levels.values()),
                    mix_v2_ppo_ready=self.ppo_ready,
                    **{f"mix_v2_stage_{n}": e.stage if self.stage else 0 for n, e in self.levels.items()})

    def state_dict(self):
        # A compact ledger of layout totals lets restore re-derive all passes,
        # reversions and frozen baselines, instead of trusting a stage flag.
        return dict(version=VERSION, seed=self.seed, layout_iters=self.layout_iters, until=self.until,
                    student_led=self.student_led, landing_protocol=LANDING_PROTOCOL, history_origin=self._origin,
                    dr_floor_stage=self.dr_floor_stage, dr_stage=self.dr_stage,
                    autonomous_only=self.autonomous_only, iteration=self.iteration, stage=self.stage,
                    history=list(self._history), student=self.student, teacher=self.teacher,
                    verified_dr=self._verified_dr, interrupted=self._interrupted, landing=self._landing,
                    last=asdict(self.last) if self.last else None,
                    last_layout=self.last.layout if self.last else None,
                    last_toys=self.last.toys if self.last else None, ppo_ready=self.ppo_ready)

    def _restore(self, state):
        try:
            expected = self.state_dict()
            if (any(type(state[k]) is not type(expected[k]) or state[k] != expected[k]
                    for k in ("version", "seed", "layout_iters", "until", "autonomous_only", "dr_floor_stage"))
                    or type(state["iteration"]) is not int or state["iteration"] < 0):
                raise ValueError("Wrong sampler specification")
            complete, step = divmod(state["iteration"], self.layout_iters)
            if "landing_protocol" not in state:
                # Old support-edge counts cannot certify per-swing accuracy.
                # Preserve the iteration, shuffled map order and highest DR.
                # Relearn authority with first-contact evidence; never import
                # old streaks, verification bits or a partial layout as wins.
                if ("history_origin" in state or len(state["history"]) != complete
                        or any(item is not None and len(item) != 2 for item in
                               [state["landing"], *(row[4] for row in state["history"])])):
                    raise ValueError("Invalid pre-first-touch checkpoint")
                self._start_history(complete, state["dr_stage"])
                if step:
                    self.iteration += step - 1
                    self.last = self.current(self.iteration + 1)
                    self.iteration += 1
                    self._interrupted = True
                return
            if state["landing_protocol"] != LANDING_PROTOCOL:
                raise ValueError("Unknown first-contact protocol")
            if state["history_origin"] is not None:
                self._start_history(*state["history_origin"])
            if len(state["history"]) != complete - self.iteration // self.layout_iters:
                raise ValueError("Missing completed layouts")
            for student, teacher, dr, interrupted, landing in state["history"]:
                self.iteration += self.layout_iters - 1
                active = self.current(self.iteration + 1)
                self._load_counts(active, student, teacher, dr, interrupted, landing)
                self._close(active)
                self.iteration += 1
                self.last = active
            if step:
                self.iteration += step - 1
                self.last = self.current(self.iteration + 1)
                self._load_counts(self.last, state["student"], state["teacher"],
                                  state["verified_dr"], state["interrupted"], state["landing"])
                self.iteration += 1
            elif (tuple(state["student"]) != _EMPTY or tuple(state["teacher"]) != _EMPTY
                  or tuple(state["landing"]) != _NO_LANDINGS
                  or state["verified_dr"] is not True or state["interrupted"] is not False):
                raise ValueError("Unexpected partial layout")
            actual = self.state_dict()
            if any(state[k] != actual[k] or type(state[k]) is not type(actual[k])
                   for k in ("stage", "dr_stage", "last", "last_layout", "last_toys", "ppo_ready")):
                raise ValueError("Inconsistent reconstructed state")
        except (TypeError, KeyError, IndexError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid or incompatible adaptive v2 sampler checkpoint") from exc

    def _start_history(self, complete, dr_stage):
        """Rebase the ledger without relaxing DR or trusting previous awards."""
        if (type(complete) is not int or complete < 0 or type(dr_stage) is not int
                or not self.dr_stage <= dr_stage < len(STAGES)):
            raise ValueError("Invalid first-contact history origin")
        self._origin = (complete, dr_stage)
        self.dr_stage = dr_stage
        for entry in self.levels.values():
            entry.full_next = True
        if complete:
            self.iteration = complete * self.layout_iters - 1
            self.last = self.current(self.iteration + 1)
            self.iteration += 1

    def _load_counts(self, active, student, teacher, dr, interrupted, landing):
        if type(dr) is not bool or type(interrupted) is not bool or (not dr and active.full != 1.):
            raise ValueError("Invalid DR or restart flags")
        if landing is not None:
            count, total, expected, unsafe = landing
            if (any(type(x) is not int for x in (count, expected, unsafe))
                    or not 0 <= unsafe <= count <= expected or type(total) not in (int, float)
                    or not isfinite(total) or total < 0 or (not count and total)):
                raise ValueError("Invalid landing observations")
            landing = count, total, expected, unsafe
        self._landing = landing
        self.student, self.teacher = tuple(student), tuple(teacher)
        _check_totals(active, self.student, self.teacher)
        self._verified_dr, self._interrupted = dr, interrupted


def _check_totals(active, student, teacher):
    for totals in (student, teacher):
        if (not _valid(totals) or (not totals[0] and totals != _EMPTY)
                or any(x is not None and type(x) not in (int, float) for x in totals[4:])):
            raise ValueError("Invalid mixed episode totals")
    if (active.beta == 0. and teacher[0]) or (active.beta == 1. and student[0]):
        raise ValueError("Episode counts disagree with control authority")
