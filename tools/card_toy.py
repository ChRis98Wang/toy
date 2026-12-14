"""Load a local Toy strict evaluation trace for the comparison card."""

from pathlib import Path

import numpy as np


def load_trace(trace_dir: Path, row: dict) -> dict | None:
    name = row.get("trace_file")
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or Path(name).suffix != ".npz"
    ):
        return None
    path = trace_dir / name
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as trace:
        result = {
            key: trace[key] if key in trace else None
            for key in (
                "cmd_t",
                "q_cmd",
                "joint_t",
                "q",
                "qd",
                "limited",
                "saturated",
                "torque",
                "imu_t",
                "rpy",
                "gyro",
                "accel",
            )
        }
        result.update(
            {
                key: trace[key].item() if key in trace else None
                for key in (
                    "torque_kind",
                    "imu_kind",
                    "gyro_frame",
                    "accel_frame",
                    "gravity_removed",
                )
            }
        )
        time = (
            trace["event_t"].item() if "event_t" in trace else row.get("first_time_s")
        )
        leg = (
            trace["contact_leg"].item()
            if "contact_leg" in trace
            else row.get("contact_leg")
        )
        result["event_t"] = (
            float(time) if time is not None and np.isfinite(time) else None
        )
        result["contact_leg"] = leg or None
    return result
