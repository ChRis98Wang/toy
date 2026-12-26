"""Offline check of the actual robot API. Never opens a device or sends torque."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from . import gait
from .distill_policy import JointController


def check(controller, ticks):
    """Use raw optical-Z frames, then reuse the cached exposure on four ticks."""
    if ticks < 5 or not controller.policy.sync_read:
        raise ValueError("Expected synchronized Toy student and at least five ticks")
    depth = np.full((190, 288), 1.25, dtype=np.float32)
    depth[120:142, 131:166] = 1.1
    low, high = (x.detach().cpu().numpy() for x in (controller.policy.lo, controller.policy.hi))
    inputs = dict(omega=np.zeros(3), gravity=[0., 0., -1.], q=gait.HOME.copy(), qd=np.zeros(12),
                  command=[1., 0., 0., 1., 12.])

    def step(i):
        now = 1. + i * gait.DT
        frame = dict(depth_m=depth, depth_time_s=now - .08) if i % 5 == 0 else {}
        out = controller.step(time_s=now, **inputs, **frame)
        if (out.shape != (12,) or not np.isfinite(out).all() or (out < low).any()
                or (out > high).any()):
            raise RuntimeError("Invalid joint targets")
        return out

    controller.reset()
    reference = np.stack([step(i) for i in range(10)])
    controller.reset()
    ms = []
    for i in range(ticks):
        start = time.perf_counter()
        angles = step(i)  # includes the transfer back to the CPU
        ms.append((time.perf_counter() - start) * 1000)
        if i < len(reference):
            np.testing.assert_allclose(reference[i], angles, atol=1e-5, rtol=1e-5)
    controller.reset()
    try:
        controller.step(time_s=1., **inputs)
    except ValueError:
        pass
    else:
        raise RuntimeError("Missing first exposure did not block inference")
    controller.reset()
    step(0)
    try:
        # Simulate a stopped depth stream, with uninterrupted joint and IMU ticks.
        for i in range(1, int(controller.timeout_s / gait.DT) + 3):
            controller.step(time_s=1. + i * gait.DT, **inputs)
    except TimeoutError:
        pass
    else:
        raise RuntimeError("Stale ToF did not block inference")
    controller.reset()
    return dict(outputs=12, stale_tof_rejected=True, synthetic_ticks=ticks, fresh_p99_ms=float(np.percentile(ms[::5], 99)),
                p99_ms=float(np.percentile(ms, 99)), max_ms=max(ms),
                over_20ms=sum(t > 20. for t in ms), deterministic_reset=True, actuator_io=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ticks", type=int, default=250)
    args = parser.parse_args()
    controller = JointController.from_checkpoint(args.checkpoint, device=args.device)
    report = check(controller, args.ticks)
    print(json.dumps(report, allow_nan=False))
    if report["over_20ms"]:
        raise SystemExit("50 Hz timing budget missed. Check device, warmup and end-to-end latency.")


if __name__ == "__main__":
    main()
