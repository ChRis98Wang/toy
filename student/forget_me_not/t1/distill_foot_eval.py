"""Read-only, first-traversal diagnostics for the student's chosen footholds.

Geometry is the same static footprint test as the candidate labels. It does
not certify IK reachability, swing clearance or collision-free execution.
"""
import math

import torch

from .candidate_labels import QUERY_CHUNK, _rotation
from .candidate_lock import cell_evidence, timing
from .foot_memory import touchdown_centres

LEGS = ("FL", "FR", "RL", "RR")


class CandidateObserver:
    """Follow the actual positive-confidence lock, frozen in world XY at lift."""

    def __init__(self, legs, head):
        self.task, self.head = legs.task, head
        self.waiting = torch.zeros_like(legs.contact, dtype=torch.bool)
        self.target = torch.zeros_like(legs.held[..., :2])
        self.totals = legs.phase.new_zeros(4, 7)
        self.rows = []

    @torch.no_grad()
    def capture(self, model, state, proprio):
        # Snapshot the issued lock and ToF read before terminal autoresets
        # can clear in-place state. The synchronized history ends in step t.
        core, _ = model._split_action_state(state)
        centres = touchdown_centres(proprio, core[:, -3:], self.head.frequency)
        lift, _, _ = timing(proprio, self.head.phase, self.head.frequency)
        lock = model._candidate_state(state).unflatten(-1, (4, 3)).clone()
        self.issued = lift, centres, model.foot_memory.cached(state).clone(), lock

    def measure(self, before, feet, rise, terminal):
        lift, centres, read, lock = self.issued
        xy, heading = before[0][:, :2], before[1][:, :2, 0]
        yaw = _rotation(heading)[:, :2, :2]
        world = xy[:, None] + lock[..., :2] @ yaw.mT
        selected = lift & (lock[..., 2] > 0.) & torch.isfinite(world).all(-1)
        self.target = torch.where(selected[..., None], world, self.target)
        hit = self.waiting & rise & ~lift
        self.waiting = ((self.waiting & ~lift & ~hit) | selected) & ~terminal
        error = (feet - self.target).norm(dim=-1)
        self.hit = hit & torch.isfinite(error)
        self.error = torch.where(self.hit, error * 100., 0.)
        self.query = (lift, selected, xy, heading, centres, read, world)

    def record(self, usable):
        valid = usable[:, None]
        self.totals[:, 5] += (self.hit & valid).sum(0)
        self.totals[:, 6] += (self.error * valid).sum(0)
        lift, *query = self.query
        self.rows.append((lift & valid, *query))
        # Compact only at block boundaries, never synchronize the GPU per leg.
        if len(self.rows) >= 32 or len(self.rows) * len(usable) >= 16384:
            self.flush()

    @torch.no_grad()
    def flush(self):
        if not self.rows:
            return
        from t1.foothold_safety import footprint_safe

        lift, *values = (torch.cat(v) for v in zip(*self.rows))
        self.rows.clear()
        ids = lift.any(-1).nonzero().flatten()
        for offset in range(0, len(ids), QUERY_CHUNK):
            ix = ids[offset:offset + QUERY_CHUNK]
            selected, xy, heading, centres, read, world = (v[ix] for v in values)
            rotation = _rotation(heading)
            yaw = rotation[:, :2, :2]
            nominal = xy[:, None] + centres @ yaw.mT
            grid = nominal[:, :, None] + (self.head.xy @ yaw.mT)[:, None]
            # Test the actual lock itself as well as the 49 queried cells.
            points = torch.cat((grid, world[:, :, None]), 2)
            clear = footprint_safe(self.task, points, rotation)
            safe = clear[..., :-1]
            supported = cell_evidence(read, centres, self.head.xy) > 0.
            active = lift[ix]
            counts = (active, active & safe.any(-1), active & (safe & supported).any(-1),
                      active & selected, active & selected & clear[..., -1])
            self.totals[:, :5] += torch.stack(counts, -1).sum(0)


def _landing(observed, cm, expected, unsafe):
    row = dict(landing_observed_count=int(observed), landing_expected_count=int(expected),
               landing_unsafe_count=int(unsafe))
    if expected:
        row["landing_coverage"] = observed / expected
    if observed:
        row["landing_observed_error_cm"] = cm / observed
    return row


def _candidate(lifts, available, supported, selected, safe, hits, cm):
    return dict(candidate_lift_count=int(lifts), candidate_safe_available_count=int(available),
                candidate_supported_safe_count=int(supported), candidate_selected_count=int(selected),
                candidate_safe_selected_count=int(safe), candidate_touchdown_count=int(hits),
                candidate_safe_available_rate=available / lifts if lifts else None,
                candidate_supported_safe_rate=supported / lifts if lifts else None,
                candidate_selected_rate=selected / lifts if lifts else None,
                candidate_safe_selected_rate=safe / selected if selected else None,
                candidate_touchdown_coverage=hits / selected if selected else None,
                candidate_touchdown_error_cm=cm / hits if hits else None)


def landing_report(totals, candidates):
    legs = {leg: _landing(*v) for leg, v in zip(LEGS, totals.tolist(), strict=True)}
    row = dict(landing_by_leg=legs, **_landing(*totals.sum(0).tolist()))
    if candidates is not None:
        candidates.flush()
        row.update(_candidate(*candidates.totals.sum(0).tolist()))
        for leg, v in zip(LEGS, candidates.totals.tolist(), strict=True):
            legs[leg].update(_candidate(*v))
    return row


def _combine(rows, *, by_leg=False):
    def count(key):
        return sum(row[key] for row in rows)

    def total(key, n):
        return math.fsum(row[key] * row[n] for row in rows if row[n])

    out = {}
    if by_leg:
        out.update(_landing(count("landing_observed_count"),
                            total("landing_observed_error_cm", "landing_observed_count"),
                            count("landing_expected_count"), count("landing_unsafe_count")))
    if all("candidate_lift_count" in row for row in rows):
        out.update(_candidate(count("candidate_lift_count"), count("candidate_safe_available_count"),
                              count("candidate_supported_safe_count"), count("candidate_selected_count"),
                              count("candidate_safe_selected_count"), count("candidate_touchdown_count"),
                              total("candidate_touchdown_error_cm", "candidate_touchdown_count")))
    return out


def diagnostic_summary(rows):
    """Pool counts across layouts. Do not silently treat missing probes as zeros."""
    if not rows:
        return {}
    result = _combine(rows)
    if all("landing_by_leg" in row for row in rows):
        result["landing_by_leg"] = {leg: _combine([row["landing_by_leg"][leg] for row in rows], by_leg=True)
                                    for leg in LEGS}
    return result
