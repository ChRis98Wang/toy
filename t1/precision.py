"""Planar toy clearance for loaded feet and rear wheels, in metres."""

import torch
from torch.nn import functional as F

from .eth.heightmap import HeightMap
from .eth.rotations import yaw_mat


class LandingClearance:
    """Measure the loaded footprint at the end of a step, never the airborne path."""

    def __init__(self, task):
        device = task.home.device
        self.field = None
        if not task.toys:
            return
        # Cache exact box/disk signed distances at 1 cm nodes once per layout.
        # Each query interpolates only four nodes, independent of toy count.
        ox, oy, res = -0.5, -1.0, 0.01
        x = torch.arange(451, device=device)[:, None] * res + ox
        y = torch.arange(201, device=device)[None, :] * res + oy
        sdf = torch.full((451, 201), 1., device=device)
        for toy in task.toys:
            dx, dy = (x - toy.x).abs(), (y - toy.y).abs()
            if toy.kind == "box":
                dx, dy = dx - toy.a, dy - toy.b
                distance = (dx.relu().square() + dy.relu().square()).sqrt()
                distance += torch.maximum(dx, dy).clamp_max(0.)
            else:
                distance = (dx.square() + dy.square()).sqrt() - toy.a
            torch.minimum(sdf, distance, out=sdf)
        self.field = HeightMap(sdf, (ox, oy), res)
        self.rim = torch.linspace(-0.055, 0.055, 5, device=device)

    def outline(self, feet, R):
        # The two 22 mm forefeet and five samples per passive wheel, yaw-aligned.
        forward = yaw_mat(R)[..., None, None, :2, 0]
        rims = feet[..., 2:, None, :2] + self.rim[:, None] * forward
        return torch.cat((feet[..., :2, :2], rims.flatten(-3, -2)), -2)

    def gap(self, feet, R):
        """Signed XY margin per foot. Positive means the outline clears the toys."""
        if self.field is None:
            return torch.ones_like(feet[..., 0])
        distances = self.field.query(self.outline(feet, R))
        front = distances[..., :2] - 0.022
        rear = distances[..., 2:].unflatten(-1, (2, 5)).amin(-1) - 0.018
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
