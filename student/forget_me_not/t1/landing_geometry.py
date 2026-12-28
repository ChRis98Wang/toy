"""One heading-frame convention for the student reader and training-only trials."""
import torch

OFFSET_M = .045
EXTRA_LIFT_M = .030
POINTS = ("centre", "forward", "back", "left", "right")
PATH_ARMS = ("nominal", "repeat", *(f"{point}_{path}" for point in POINTS for path in ("base", "raised")))


def candidate_xy(centres):
    """Expand [...,2] sensor estimates to [...,5,2], metres in the current heading."""
    x, y = centres.unbind(-1)
    return torch.stack((torch.stack((x, x + OFFSET_M, x - OFFSET_M, x, x), -1),
                        torch.stack((y, y, y, y + OFFSET_M, y - OFFSET_M), -1)), -1)
