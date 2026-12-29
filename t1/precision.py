"""Planar toy clearance for precision gaits, in metres."""

import torch
from torch.nn import functional as F

from .eth.heightmap import HeightMap
from .eth.rotations import yaw_mat
from .foothold_safety import HUB_HALF_WIDTH, HUB_OFFSET, HUB_RADIUS, PAD, TIRE_RADIUS


class LandingClearance:
    """Measure the loaded footprint at the end of a step, never the airborne path."""

    def __init__(self, task):
        device = task.home.device
        self.field = None
        self.hub_field = None
        if not task.toys:
            return
        # Cache exact projected signed distances at 1 cm nodes once per layout.
        # Each query interpolates only four nodes, independent of toy count.
        # Cover feet and wheel rims outside the lateral guide inset on wide turns.
        # Keep the legacy 60 degree evaluation grid unchanged.
        wide = getattr(task, "waypoint_mode", None) == "fan" and getattr(task, "fan_fov_deg", 60) == 112
        half_cells = 180 if wide else 100
        extra = 140 if getattr(task, "front_square", False) else 0
        ox, oy, res = -0.5 - extra * .01, -half_cells * 0.01, 0.01
        x = torch.arange(451 + extra, device=device)[:, None] * res + ox
        y = torch.arange(2 * half_cells + 1, device=device)[None, :] * res + oy
        sdf = torch.full((x.shape[0], y.shape[1]), 1., device=device)
        hub_sdf = None
        hub_floor = TIRE_RADIUS - HUB_RADIUS - PAD
        if getattr(task, "teacher_v2", False) and any(t.h >= hub_floor for t in task.toys):
            hub_sdf = torch.ones_like(sdf)
        for toy in task.toys:
            dx, dy = (x - toy.x).abs(), (y - toy.y).abs()
            if toy.kind == "box":
                dx, dy = dx - toy.a, dy - toy.b
                distance = (dx.relu().square() + dy.relu().square()).sqrt()
                distance += torch.maximum(dx, dy).clamp_max(0.)
            elif toy.kind.startswith("capsule_"):
                r = min(toy.a, toy.b)
                dx, dy = (dx - (toy.a - r)).relu(), (dy - (toy.b - r)).relu()
                distance = (dx.square() + dy.square()).sqrt() - r
            else:
                distance = (dx.square() + dy.square()).sqrt() - toy.a
            torch.minimum(sdf, distance, out=sdf)
            if hub_sdf is not None and toy.h >= hub_floor:
                torch.minimum(hub_sdf, distance, out=hub_sdf)
        self.field = HeightMap(sdf, (ox, oy), res)
        if hub_sdf is not None:
            self.hub_field = HeightMap(hub_sdf, (ox, oy), res)
            self.hub_rim = torch.linspace(-.025, .025, 3, device=device)
        self.rim = torch.linspace(-0.055, 0.055, 5, device=device)
        self.along = torch.linspace(0., 1., 13, device=device)[:, None]
        self.lateral = torch.tensor([-0.03, -0.015, 0., 0.015, 0.03], device=device)[:, None]

    def refresh(self, task):
        """Refresh both fields in place. Re-capture if a hub field appears or disappears."""
        new = LandingClearance(task)
        self.field.h.copy_(new.field.h)
        if (self.hub_field is None) != (new.hub_field is None):
            self.hub_field = new.hub_field
            self.hub_rim = getattr(new, "hub_rim", None)
            return False
        if self.hub_field is not None:
            self.hub_field.h.copy_(new.hub_field.h)
        return True

    def outline(self, feet, R):
        # The two 22 mm forefeet and five samples per passive wheel, yaw-aligned.
        forward = yaw_mat(R)[..., None, None, :2, 0]
        rims = feet[..., 2:, None, :2] + self.rim[:, None] * forward
        return torch.cat((feet[..., :2, :2], rims.flatten(-3, -2)), -2)

    def hub_gap(self, rear, axes):
        """Soft margin for [..., RL/RR, K, XY], axes are forward and left rows.

        Include only objects tall enough for the housing. Three discs per hub
        provide smooth ranking and reward. The hard mask uses the projected
        cylinder at each obstacle height instead of these approximate samples.
        """
        left = axes[..., 1, :] * HUB_OFFSET
        centres = rear + torch.stack((-left, left), -2).unsqueeze(-2)
        offsets = self.hub_rim[:, None] * axes[..., None, None, None, 0, :]
        return self.hub_field.query(centres.unsqueeze(-2) + offsets).amin(-1) - HUB_HALF_WIDTH

    def gap(self, feet, R):
        """Signed XY margin per foot. Positive means the outline clears the toys."""
        if self.field is None:
            return torch.ones_like(feet[..., 0])
        distances = self.field.query(self.outline(feet, R))
        front = distances[..., :2] - 0.022
        rear = distances[..., 2:].unflatten(-1, (2, 5)).amin(-1) - 0.018
        if self.hub_field is not None:
            axes = yaw_mat(R)[..., :2, :2].transpose(-1, -2)
            hub = self.hub_gap(feet[..., 2:, None, :2], axes).squeeze(-1)
            rear = torch.minimum(rear, hub)
        return torch.cat((front, rear), -1)

    def cost(self, gap, contact, next_contact):
        """Charge once at load onset plus a smaller cost while bearing weight.

        Measured contacts are binary. Imagined contacts are continuous WM
        probabilities, so an uncertain touchdown can still provide gradients.
        """
        # The WM clamps probabilities before taking logits. Ignore its noise floor.
        c = torch.where(next_contact <= 1.01e-5, 0., next_contact)
        prev = torch.where(contact <= 1.01e-5, 0., contact)
        onset = (c - prev).relu()
        margin = F.softplus((0.012 - gap) / 0.014)
        return ((onset + 0.10 * c) * margin).sum(-1)

    @torch.no_grad()
    def lift(self, task, start, target, R):
        """Raise a swing over obstacles between takeoff and the chosen landing."""
        if self.field is None:
            return torch.zeros_like(start[..., 0])
        path = torch.lerp(start[..., None, :], target[..., None, :], self.along)
        sideways = yaw_mat(R)[..., None, None, None, :2, 1]
        strip = path.unsqueeze(-2) + self.lateral * sideways
        peak = task.hm.query(strip).amax(dim=(-1, -2))
        # A wheel can clip the near or far edge even with a clear centre line.
        # Sample both edges along the motion, respecting the base heading.
        ends = .055 * yaw_mat(R)[..., None, None, :2, 0]
        wheel = path[..., 2:, :, :]
        edges = torch.cat((wheel - ends, wheel + ends), -2)
        rim_height = task.hm.query(edges).amax(-1)
        peak[..., 2:] = torch.maximum(peak[..., 2:], rim_height)
        return peak.clamp(0., task.gait.extra_lift)
