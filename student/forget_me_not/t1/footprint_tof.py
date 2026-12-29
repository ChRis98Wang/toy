"""Sparse geometric foot support and veto cues, computed once per fresh V25 frame.

The Toy course has a predominantly flat floor. Estimate that plane from the
returns themselves, allowing small camera mounting errors. Unknown patches
contribute nothing. This is evidence at exposure time, not a step command or
a collision certificate.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .depth import FAR, HEIGHT, NEAR, WIDTH, _rays, camera_pose


# At the nominal stance this crop sees the floor ~0.62–1.27 m ahead.
# Keep a two-pixel border for testing the area around support candidates.
_ROWS = slice(HEIGHT - 16, HEIGHT)
_COLS = slice(WIDTH // 2 - 22, WIDTH // 2 + 22)


def _plane(x, y, z, weights):
    """Batched weighted regression of height on forward and lateral position."""
    count = weights.sum(-1, keepdim=True)
    w = weights / count.clamp_min(1.)
    xyz = torch.stack((x, y, z), 1)
    centre = (xyz * w[:, None]).sum(-1, keepdim=True)
    dx, dy, dz = (xyz - centre).unbind(1)
    wx, wy = dx * w, dy * w
    xx, xy, yy, xz, yz = (t.sum(-1, keepdim=True) for t in
                           (wx * dx, wx * dy, wy * dy, wx * dz, wy * dz))
    det = xx * yy - xy.square()
    a = (xz * yy - yz * xy) / det.clamp_min(1.e-8)
    b = (yz * xx - xz * xy) / det.clamp_min(1.e-8)
    # Require a broad, approximately horizontal floor. Sparse lines, a
    # vertical wall and frames dominated by invalid returns cannot vote.
    ok = (count > .35 * x.shape[1]) & (det > 1.e-5) & (a.square() + b.square() < .12**2)
    return dz - a * dx - b * dy, ok


def _select(x, y, confidence, rows, cols, preference=None):
    """One strongest observation per image region, including empty regions."""
    n, h, w = confidence.shape
    data = torch.stack((x, y, confidence), -1)
    blocks = data.reshape(n, rows, h // rows, cols, w // cols, 3).transpose(2, 3)
    blocks = blocks.reshape(n, rows * cols, (h // rows) * (w // cols), 3)
    score = blocks[..., 2].abs()
    if preference is not None:
        score = score * preference
    index = score.argmax(-1, keepdim=True)
    best = blocks.gather(2, index[..., None].expand(-1, -1, -1, 3)).squeeze(2)
    return torch.where(best[..., 2:] != 0., best, 0.)


class ToFFootprints(nn.Module):
    """[N,42,72] optical Z in metres, [N,3] projected unit gravity (down).

    Output [N,16,3] is FP32 (forward m, left m, signed confidence) in the
    exposure's yaw-only BASELINK frame. Slots 0:12 support, 12:16 veto.
    Empty slots are all zero. Neither simulator pose nor a height map is used.
    """
    def __init__(self):
        super().__init__()
        mount, pitch = camera_pose("tof_v25")
        rays, lengths = _rays(pitch, "tof_v25")
        # Restore optical-Z rays. Multiplying a unit ray by Z shortens
        # off-axis ranges and makes an actually flat floor appear curved.
        rays = (rays * lengths[:, None]).reshape(HEIGHT, WIDTH, 3)[_ROWS, _COLS]
        self.register_buffer("rays", torch.tensor(rays.reshape(-1, 3), dtype=torch.float32),
                             persistent=False)
        self.register_buffer("mount", torch.tensor(mount, dtype=torch.float32), persistent=False)
        # On a flat floor avoid preferentially returning the leftmost point
        # and jumping between near-tied pixels due to tiny roundoff changes.
        r = (torch.arange(4) - 1.4) / 2
        c = (torch.arange(10) - 4.4) / 5
        preference = 1. - .1 * (r[:, None].square() + c.square())
        self.register_buffer("preference", preference.flatten(), persistent=False)

    @torch.no_grad()
    def _project(self, depth, gravity):
        if depth.ndim != 3 or depth.shape[1:] != (HEIGHT, WIDTH) or gravity.shape != (len(depth), 3):
            raise ValueError("Expected V25 depth [N,42,72] and projected gravity [N,3]")
        image = depth[:, _ROWS, _COLS]
        optical = image.flatten(1).float()
        valid = (optical >= NEAR) & (optical < FAR)
        optical = torch.where(valid, optical, 0.)
        # Preserve the projected forward heading. In body coordinates the
        # horizontal left axis is up cross [1,0,0].
        g = gravity.float()
        norm = g.norm(dim=-1, keepdim=True)
        upright = ((norm - 1.).abs() < .1) & (g[:, 2:] < -.65)
        up = -torch.where(upright, g, 0.) / torch.where(upright, norm, 1.)
        left = F.normalize(torch.stack((torch.zeros_like(up[:, 0]), up[:, 2], -up[:, 1]), 1), dim=1)
        forward = torch.linalg.cross(left, up)
        points = self.mount.float() + optical[..., None] * self.rays.float()
        x, y, z = ((points * axis[:, None]).sum(-1) for axis in (forward, left, up))

        # A second pass trims raised returns without requiring known base
        # height or per-episode camera calibration. Keep all coordinates in
        # the gravity frame, only using the fitted plane to test relief.
        floor = valid & upright & (z > -.60) & (z < -.19) & (x > .35) & (x < 1.5)
        residual, _ = _plane(x, y, z, floor.float())
        inliers = floor & (residual > -.035) & (residual < .012)
        relief, reliable = _plane(x, y, z, inliers.float())
        visible = valid & reliable & (x > .40) & (x < 1.22) & (y.abs() < .48)
        # The distance to a ray plane k pixels away is Z*k*du/sqrt(1+u_edge²).
        # Here du,dv >= .041 and |u_edge|,|v_edge| < .89. For a 22 mm
        # front sole require two observed pixels each way at Z >= .36 m,
        # or a single row each way above .70 m (|v_edge| < .81). Any
        # missing return or >=12 mm relief blocks the entire patch.
        error = torch.where(floor, relief.abs(), 1.).reshape_as(image)
        near = F.max_pool2d(error[:, None], 5, stride=1).squeeze(1)
        far = F.max_pool2d(error[:, None, 1:-1], (3, 5), stride=1).squeeze(1)
        core = (slice(None), slice(2, -2), slice(2, -2))
        distance = optical.reshape_as(image)[core]
        worst = torch.where(distance < .70, near, far)
        supported = visible.reshape_as(image)[core] & (distance >= .36) & (distance < .90)
        confidence = torch.where(supported, (1. - worst / .012).clamp_min(0.), 0.)
        x_img, y_img = x.reshape_as(image), y.reshape_as(image)

        # Vetoes may occur on the image edge. Require a second elevated
        # return nearby to avoid converting isolated range noise to a toy.
        raised = (visible & (relief > .012)).reshape_as(image)
        if torch.jit.is_tracing():
            # ONNX AveragePool ignores divisor_override. Keep this an exact 3x3 count.
            mask = raised[:, None].float()
            count = F.conv2d(mask, mask.new_ones(1, 1, 3, 3), padding=1).squeeze(1)
        else:
            count = F.avg_pool2d(raised[:, None].float(), 3, stride=1, padding=1,
                                 divisor_override=1).squeeze(1)
        return x_img, y_img, relief.reshape_as(image), visible.reshape_as(image), confidence, raised, count, core

    @torch.no_grad()
    def dense_projection(self, depth, gravity):
        """Return dense crop [N,16,44] (x, y, relief_norm, support_conf, visible) for 2D grids."""
        return self._dense(self._project(depth, gravity))

    @staticmethod
    def _dense(projection):
        x_img, y_img, relief, visible, confidence, raised, count, core = projection
        relief_norm = torch.where(raised & (count >= 2.), (relief / .05).clamp(0., 1.), 0.)
        support_full = torch.zeros_like(relief_norm)
        support_full[core] = confidence
        return x_img, y_img, relief_norm, support_full, visible

    @torch.no_grad()
    def forward(self, depth, gravity, *, with_dense=False):
        """Fit one floor plane per exposure for both sparse and dense consumers."""
        projection = self._project(depth, gravity)
        x_img, y_img, relief, _, confidence, raised, count, core = projection
        good = _select(x_img[core], y_img[core], confidence, 3, 4, self.preference)
        risk = (relief / .035).clamp(0., 1.)
        bad = _select(x_img, y_img, torch.where(raised & (count >= 2.), -risk, 0.), 2, 2)
        sparse = torch.cat((good, bad), 1)
        return (sparse, self._dense(projection)) if with_dense else sparse
