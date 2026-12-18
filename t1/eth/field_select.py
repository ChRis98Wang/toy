"""Fused nearest-column search. Only discrete cell selection runs in Warp."""

from functools import lru_cache

import torch
import warp as wp

wp.init()
_as_warp_stream = lru_cache(maxsize=8)(wp.stream_from_torch)

# Match the eager PyTorch coordinate arithmetic near edges and equidistant cells.
wp.set_module_options({"fuse_fp": False, "fast_math": False})


@wp.kernel(enable_backward=False)
def _select(
    xyz: wp.array2d(dtype=float),
    ii: wp.array(dtype=wp.int64),
    jj: wp.array(dtype=wp.int64),
    h: wp.array2d(dtype=float),
    ox: float, oy: float, res: float, width: int,
    best_i: wp.array(dtype=wp.int64),
    best_j: wp.array(dtype=wp.int64),
):
    k = wp.tid()
    x, y, z = xyz[k, 0], xyz[k, 1], xyz[k, 2]
    start_i = ii[k] - wp.int64(width)
    start_j = jj[k] - wp.int64(width)
    half = 0.5 * res
    a, b = wp.int64(0), wp.int64(0)
    best = float(3.402823e38)
    # i-major enumeration and strict comparison reproduce first-index tie breaks.
    # Clamp only the lookup indices. Unclamped centres define boundary distances.
    for r in range(2 * width + 1):
        i = start_i + wp.int64(r)
        dx = wp.max(wp.abs(x - (ox + float(i) * res)) - half, 0.0)
        row = int(wp.clamp(i, wp.int64(0), wp.int64(h.shape[0] - 1)))
        for c in range(2 * width + 1):
            j = start_j + wp.int64(c)
            dy = wp.max(wp.abs(y - (oy + float(j) * res)) - half, 0.0)
            col = int(wp.clamp(j, wp.int64(0), wp.int64(h.shape[1] - 1)))
            dz = z - h[row, col]
            lat = dx * dx + dy * dy
            up = wp.max(0.0, dz)
            d = wp.sqrt(lat + up * up + 1.e-12)
            if dz <= 0.0 and lat == 0.0:
                d = dz
            if d < best:
                a, b, best = wp.int64(r), wp.int64(c), d
    best_i[k] = start_i + a
    best_j[k] = start_j + b


def nearest(x, i0, j0, h, ox, oy, res, width):
    """Torch owns all memory. Run on its current stream with no device barrier."""
    pts = x.reshape(-1, 3).contiguous()
    i, j = i0.reshape(-1).contiguous(), j0.reshape(-1).contiguous()
    out_i, out_j = torch.empty_like(i), torch.empty_like(j)
    stream = _as_warp_stream(torch.cuda.current_stream(x.device)) if x.is_cuda else None

    def view(t):
        return wp.from_torch(t, requires_grad=False, return_ctype=True)

    wp.launch(
        _select, dim=i.numel(), device=wp.device_from_torch(x.device), stream=stream,
        inputs=[view(pts), view(i), view(j), view(h),
                float(ox), float(oy), float(res), width],
        outputs=[view(out_i), view(out_j)],
    )
    return out_i.view(i0.shape), out_j.view(j0.shape)
