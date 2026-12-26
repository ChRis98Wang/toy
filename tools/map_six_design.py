"""Shared, simulator-free definitions for launch, recovery and reporting."""
from typing import NamedTuple


MAP_SLOTS = {1: ("E", "legacy"), 3: ("E", "anchored-no-rank"), 4: ("E", "anchored"),
             5: ("I", "legacy"), 6: ("I", "anchored"), 7: ("I", "anchored-no-rank")}
FADE_SLOTS = {1: ("E", "anchored"), 3: ("I", "single-lock"), 4: ("I", "single-lock-fade"),
              5: ("I", "legacy"), 6: ("I", "anchored"), 7: ("I", "anchored-fade")}
SUITES = {"map": MAP_SLOTS, "fade": FADE_SLOTS}


class Treatment(NamedTuple):
    map_mode: str
    single_lock: bool = False
    fade_distill: bool = False

    @property
    def field_rank(self):
        return self.map_mode != "anchored-no-rank"

    @property
    def fade_version(self):
        return "student_lock_v1" if self.fade_distill else None

    def profile(self, trial):
        if trial == "E":
            return "full"
        return "single_lock" if self.single_lock else "conditioned"


ARMS = {
    "legacy": Treatment("legacy"),
    "anchored": Treatment("anchored"),
    "anchored-no-rank": Treatment("anchored-no-rank"),
    "single-lock": Treatment("legacy", single_lock=True),
    "single-lock-fade": Treatment("legacy", single_lock=True, fade_distill=True),
    "anchored-fade": Treatment("anchored", fade_distill=True),
}


def treatment(arm, iteration):
    """The source evaluation precedes any migration, even on a treatment GPU."""
    return ARMS["legacy" if iteration == 1800 else arm]
