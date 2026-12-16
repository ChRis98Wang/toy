"""Exact centre-point tests for static T1 layouts. No dynamics or robot assets required."""

import math

import torch


class ToyFootprint:
    """Exact XY projections of the same axis-aligned collision geoms used by MJCF."""

    def __init__(self, toys, device):
        self.center = torch.tensor([(t.x, t.y) for t in toys], device=device).reshape(-1, 2)
        self.size = torch.tensor([(t.a, t.b) for t in toys], device=device).reshape(-1, 2)
        self.box = torch.tensor([t.kind == "box" for t in toys], device=device, dtype=torch.bool)

    def contains(self, xy):
        occupied = ~torch.isfinite(xy).all(-1)
        # One micrometre avoids misclassifying a boundary after float32 transforms.
        # This is only numerical tolerance, not a foot-radius buffer.
        tolerance = 1e-6
        for start in range(0, len(self.center), 16):
            i = slice(start, start + 16)
            delta = (xy.unsqueeze(-2) - self.center[i]).abs()
            box = (delta <= self.size[i] + tolerance).all(-1)
            circle = delta.square().sum(-1) <= (self.size[i, 0] + tolerance).square()
            occupied = occupied | torch.where(self.box[i], box, circle).any(-1)
        return occupied


class IndexedToyFootprint(ToyFootprint):
    """Static broad phase followed by exactly the baseline XY test.

    Insert each toy in EVERY overlapping cell, including boundary cells for
    geometry extending outside the nominal course. Keep only as many slots as
    this layout needs. On overflow the entire layout uses the reference test.
    """

    def __init__(self, toys, device, *, capacity=8):
        super().__init__(toys, device)
        self.fallback_calls = 0
        cells = [[] for _ in range(16 * 8)]

        def cell(x, y):
            i = min(15, max(0, math.floor((x - 0.30) * (16 / 2.60))))
            j = min(7, max(0, math.floor((y + 0.55) * (8 / 1.10))))
            return i, j

        for t in toys:
            # Broad phase only: 10 micrometres includes the 1 µm narrow-phase
            # tolerance and FP32 roundoff at T1 course/grid boundaries.
            dx = t.a + 1e-5
            dy = (t.b if t.kind == "box" else t.a) + 1e-5
            lo, hi = cell(t.x - dx, t.y - dy), cell(t.x + dx, t.y + dy)
            item = (t.x, t.y, t.a, t.b, 1 if t.kind == "box" else 2)
            for i in range(lo[0], hi[0] + 1):
                for j in range(lo[1], hi[1] + 1):
                    cells[i * 8 + j].append(item)

        self.slots = max(map(len, cells))
        self.overflow = self.slots > capacity
        if self.slots and not self.overflow:
            padded = [row + [(0.0,) * 5] * (self.slots - len(row)) for row in cells]
            dtype = torch.promote_types(self.center.dtype, self.size.dtype)
            self.table = torch.tensor(padded, device=device, dtype=dtype)

    def contains(self, xy):
        if self.overflow:
            self.fallback_calls += 1
            return super().contains(xy)
        invalid = ~torch.isfinite(xy).all(-1)
        if not self.slots:
            return invalid
        # Saturate outside the 16x8 domain BEFORE indexing, including NaNs.
        # Clamping only changes the candidate list, never the exact test point.
        i = ((xy[..., 0] - 0.30) * (16 / 2.60)).long().clamp(0, 15)
        j = ((xy[..., 1] + 0.55) * (8 / 1.10)).long().clamp(0, 7)
        rows = self.table[i * 8 + j]
        delta = (xy.unsqueeze(-2) - rows[..., :2]).abs()
        box = (delta <= rows[..., 2:4] + 1e-6).all(-1)
        circle = delta.square().sum(-1) <= (rows[..., 2] + 1e-6).square()
        hit = ((rows[..., 4] == 1) & box) | ((rows[..., 4] == 2) & circle)
        return invalid | hit.any(-1)
