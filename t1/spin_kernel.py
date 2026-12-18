"""One Warp thread per passive axle for the detached bisection only."""

from functools import lru_cache

import torch
import warp as wp


# Five contact slots, plus the optional rolling-resistance disk.
_Disks = wp.types.vector(length=6, dtype=wp.float32)


@wp.kernel(enable_backward=False)
def _bisect(
    free: wp.array(dtype=float),
    lever: wp.array2d(dtype=float),
    roll: wp.array2d(dtype=float),
    spin: wp.array2d(dtype=float),
    cross_sq: wp.array2d(dtype=float),
    slots: int,
    result: wp.array(dtype=float),
):
    i = wp.tid()
    a, b, c, d = _Disks(), _Disks(), _Disks(), _Disks()
    bound = float(0.)
    for j in range(6):
        if j < slots:
            a[j] = lever[i, j]
            b[j] = roll[i, j]
            c[j] = spin[i, j]
            d[j] = cross_sq[i, j]
            bound += a[j]
    target = free[i]
    lo, hi = target - bound, target + bound
    for _ in range(18):
        x = (lo + hi) * 0.5
        resistance = float(0.)
        for j in range(6):
            u = b[j] + c[j] * x
            scale = 1.0 / wp.sqrt(wp.max(u * u + d[j], 1.0))
            resistance += a[j] * u * scale
        if x + resistance < target:
            lo = x
        else:
            hi = x
    result[i] = (lo + hi) * 0.5


# Cache the external stream wrapper, never the current stream selection.
_as_warp_stream = lru_cache(maxsize=8)(wp.stream_from_torch)


def bisect(free, lever, roll, spin, cross_sq):
    """Inputs have one row of 5 or 6 disks per axle. Keep work on Torch's stream."""
    wp.init()
    slots = lever.shape[-1]
    if slots not in (5, 6) or not free.numel() or free.dtype != torch.float32 or any(
        t.shape != (*free.shape, slots) or t.dtype != free.dtype or t.device != free.device
        for t in (lever, roll, spin, cross_sq)
    ):
        raise ValueError("Expected five or six float32 friction disks per axle on the same device")
    result = free.new_empty(free.numel())
    stream = _as_warp_stream(torch.cuda.current_stream(free.device)) if free.is_cuda else None

    def view(t):
        return wp.from_torch(t, requires_grad=False, return_ctype=True)

    disks = [view(t.reshape(-1, slots)) for t in (lever, roll, spin, cross_sq)]
    wp.launch(
        _bisect, dim=free.numel(), inputs=[view(free.reshape(-1)), *disks, slots],
        outputs=[view(result)], device=wp.device_from_torch(free.device), stream=stream,
    )
    return result.view_as(free)
