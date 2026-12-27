"""CPU diagnostic for V25 exposure alignment with delayed projected gravity.

From the checkout root run `python -m tools.audit_tof_imu_alignment`.
The synthetic camera is level at exposure. The robot pitches about the base
origin with zero translation and yaw. Only the generated IMU samples are
delayed. No lag value is passed to the student. The output measures additional
projection error relative to the same rays with synchronous IMU, before grid
quantization. It does not predict episode or hardware performance.
"""
import json

import torch

from student.forget_me_not.t1 import foot_memory, risk_field
from student.forget_me_not.t1.gait import DT
from student.forget_me_not.t1.test_footprint_tof import _scene


@torch.inference_mode()
def audit():
    camera_age = .080
    block = (.84, .16, .05)
    # The existing geometry test casts optical-Z rays independently of the
    # footprint projector. All lanes receive exactly this frame once.
    depth = _scene(block=block)[0]
    lag_ms = (0, 4, 8, 20)
    lags = torch.tensor(lag_ms) / 1000.
    n = len(lags)
    depth = depth.expand(n, -1, -1)
    age = torch.full((n,), camera_age)
    lanes = torch.arange(n)
    length = foot_memory.GRAVITY_TICKS
    motion = torch.zeros(n, length, 3)
    ticks = torch.arange(-length, 1) * DT
    module = foot_memory.FootMemory().eval()
    rows = []
    for rate in (0., 2.):
        # At exposure t = -camera_age the true pitch is zero.
        theta = rate * (ticks[None, :] - lags[:, None] + camera_age)
        gravity = torch.stack((theta.sin(), torch.zeros_like(theta), -theta.cos()), -1)
        state = torch.zeros(n, module.state_size)
        for i in range(length + 1):
            fresh = lanes if i == length else lanes[:0]
            state, history, projection = module.observe(
                state, gravity[:, i], motion, depth, age, fresh, with_dense=True,
            )
        if projection is None:
            raise AssertionError("Missing shared projection for a fresh FP32 frame")
        args = (module.sensor, depth, history, motion, age, lanes)
        reused = risk_field._returns(*args, projection=projection)
        torch.testing.assert_close(reused, risk_field._returns(*args))
        x, _, relief, _, valid, _ = reused
        raised = valid[0] & (relief[0] > 0)
        if not raised.any():
            raise AssertionError("The synchronous reference did not see the block")
        for k, delay in enumerate(lag_ms):
            mask = raised & valid[k]
            if not mask.any():
                raise AssertionError("No visible reference rays for this IMU delay")
            dx_mm = 1000. * (x[k, mask] - x[0, mask]).abs().median().item()
            if not rate or not delay:
                torch.testing.assert_close(x[k, mask], x[0, mask], atol=1e-6, rtol=0)
            rows.append(dict(pitch_rad_s=rate, imu_delay_ms=delay,
                             common_pixels=int(mask.sum()), median_abs_dx_mm=round(dx_mm, 3)))
    return dict(frame_age_ms=round(camera_age * 1000), block_x_y_height_m=block, rows=rows)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
