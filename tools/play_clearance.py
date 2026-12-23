"""Read-only floor diagnostics for the MuJoCo display copy."""

import mujoco
import numpy as np


def ground_clearance_mm(model, data):
    """Signed FL, FR, RL, RR gaps after mj_forward. Negative means penetration.

    Measure against the floor plane, independently of the active contacts,
    target markers, and any decorative meshes in the viewer.
    """
    names = ("floor", "foot_FL", "foot_FR", "foot_RL", "foot_RR")
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names]
    if min(ids) < 0:
        return None
    floor, *feet = ids
    g = mujoco.mjtGeom
    expected = [g.mjGEOM_PLANE, g.mjGEOM_SPHERE, g.mjGEOM_SPHERE, g.mjGEOM_CYLINDER, g.mjGEOM_CYLINDER]
    if not np.array_equal(model.geom_type[ids], expected):
        raise ValueError("Expected a floor plane, two spherical front feet and two cylindrical wheels")

    normal = data.geom_xmat[floor].reshape(3, 3)[:, 2]
    distance = (data.geom_xpos[feet] - data.geom_xpos[floor]) @ normal
    size = model.geom_size[feet]
    distance[:2] -= size[:2, 0]
    # A tilted wheel touches at a rim. Project the radius and half-width
    # separately onto the floor normal, using the cylinder's local Z axis.
    axes = data.geom_xmat[feet[2:]].reshape(2, 3, 3)[:, :, 2]
    radial = np.linalg.norm(np.cross(axes, normal), axis=1)
    distance[2:] -= size[2:, 0] * radial + size[2:, 1] * np.abs(axes @ normal)
    return distance * 1000.
