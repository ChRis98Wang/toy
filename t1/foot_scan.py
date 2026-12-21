"""Policy terrain samples around four FPM predictions in the base heading frame."""

from math import isqrt

FOOT_SCAN_AXIS = (-.10, .10, 9)
FOOT_SCAN_DIM = 4 * FOOT_SCAN_AXIS[2] ** 2
LEGACY_AXIS = (-.10, .10, 5)


def scan_metrics(agent, *, training=False):
    """Report the active network's grid, including old actors during paired replay."""
    n = agent.policy.extra_norm.mean.numel() - (0 if agent.legacy else 16)
    side = isqrt(n // 4)
    width = agent.policy.net[0].in_features
    if training and (n != FOOT_SCAN_DIM or width != 56 + FOOT_SCAN_DIM + 16
                     or agent.task.patch.shape != (FOOT_SCAN_DIM // 4, 2)):
        raise ValueError("Training requires four 9x9 FPM height grids and a 396D actor")
    if n != 4 * side**2 or side not in (LEGACY_AXIS[2], FOOT_SCAN_AXIS[2]):
        raise ValueError("Unrecognized per-foot height grid")
    return dict(actor_input_dim=width, foot_scan_side=side, foot_scan_dim=n,
                foot_scan_spacing_m=(FOOT_SCAN_AXIS[1] - FOOT_SCAN_AXIS[0]) / (side - 1))
