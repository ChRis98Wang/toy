"""FMN eac8f39 helpers selected for Toy Trot distillation only."""
import math

import warp as wp

from . import depth

_X = wp.constant(math.tan(math.radians(depth.V25_HFOV / 2)))
_Y = wp.constant(math.tan(math.radians(depth.V25_VFOV / 2)))
_RAW_W, _RAW_H = wp.constant(depth.V25_WIDTH), wp.constant(depth.V25_HEIGHT)
_NEAR, _FAR = wp.constant(depth.NEAR), wp.constant(depth.FAR)


@wp.func
def _box_hit(layout: wp.array3d[float], n: int, i: int, o: wp.vec3,
             inv: wp.vec3, base: float, best: float, face: wp.vec3, hit_id: int):
    x, y = layout[n, i, 0] - o[0], layout[n, i, 1] - o[1]
    rx, ry = layout[n, i, 2], layout[n, i, 3]
    a = wp.cw_mul(wp.vec3(x - rx, y - ry, base - o[2]), inv)
    b = wp.cw_mul(wp.vec3(x + rx, y + ry, layout[n, i, 4] - o[2]), inv)
    lo, hi = wp.min(a, b), wp.max(a, b)
    near, far = wp.max(lo), wp.min(hi)
    t = near if near > 0.0 else far
    if far >= near and t > 0.0 and (t < best or (t == best and i < hit_id)):
        axis = wp.argmax(lo) if near > 0.0 else wp.argmin(hi)
        normal = wp.vec3(0.0)
        normal[axis] = wp.sign(inv[axis]) * (-1.0 if near > 0.0 else 1.0)
        return t, normal, i
    return best, face, hit_id
