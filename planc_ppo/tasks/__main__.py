"""List launchable PLANC stages even on hosts with no simulation packages."""
from . import TASKS

for name, (stage, student) in TASKS.items():
    print(name, stage, "teacher" if stage == "teacher" else f"student_{student.lower()}", sep="\t")
