"""Split solved rear wheel forces by surface normal before adding contacts."""

import torch
import warp as wp

from .joint_layout import WHEEL_INDICES


# Free-base velocity precedes the fourteen scalar joint velocities.
_RL_DOF = wp.constant(6 + WHEEL_INDICES[0])
_RR_DOF = wp.constant(6 + WHEEL_INDICES[1])


@wp.kernel
def _base_matrix(quat: wp.array2d(dtype=wp.quat), base: int, out: wp.array2d(dtype=wp.mat33)):
    # MJWarp 4.1 stores the solver-tick quaternion as wxyz, Warp expects xyzw.
    i = wp.tid()
    q = quat[i, base]
    out[i, 0] = wp.quat_to_matrix(wp.quat(q[1], q[2], q[3], q[0]))


@wp.kernel
def _accumulate(
    count: wp.array(dtype=int),
    world: wp.array(dtype=int),
    geoms: wp.array(dtype=wp.vec2i),
    frame: wp.array(dtype=wp.mat33),
    wrench: wp.array(dtype=wp.spatial_vector),
    xmat: wp.array2d(dtype=wp.mat33),
    qfrc_constraint: wp.array2d(dtype=float),
    groups: wp.array(dtype=wp.int64),
    base: int,
    limit_sq: float,
    sums: wp.array2d(dtype=float),
    torque: wp.array2d(dtype=float),
):
    i = wp.tid()
    # One writer per world in the same launch. These passive hinges have no
    # active limits or friction loss. Solver torque includes all contact arms
    # and excludes viscous damping, which is modelled separately in the WM.
    if i < torque.shape[0]:
        torque[i, 0] += qfrc_constraint[i, _RL_DOF]
        torque[i, 1] += qfrc_constraint[i, _RR_DOF]
    if i >= count[0] or i >= wrench.shape[0]:
        return
    lane = world[i]
    pair = geoms[i]
    if lane < 0 or lane >= xmat.shape[0] or wp.min(pair[0], pair[1]) < 0 or wp.max(pair[0], pair[1]) >= groups.shape[0]:
        return
    a = int(groups[pair[0]])
    b = int(groups[pair[1]])
    wheel = wp.max(a, b) - 2
    surface = wp.min(a, b)
    if wheel < 0 or wheel > 1 or (surface != -1 and surface != -2):
        return

    # MuJoCo frame row 0 points from geom 0 to geom 1. Decode both the
    # world-space force and normal on the robot, regardless of geom order.
    sign = float(1.0)
    if a >= 0:
        sign = -1.0
    f = wp.spatial_top(wrench[i]) * sign
    n = frame[i][0] * sign
    sector = int(0)  # bottom
    if n[2] * n[2] >= n[0] * n[0] + n[1] * n[1]:
        if n[2] < 0.0:
            sector = 1  # top
    else:
        # Use the base pose at the solver tick. Forward motion into a riser
        # produces a backward-facing normal on the front of the wheel.
        R = xmat[lane, base]
        sector = 2  # front
        if n[0] * R[0, 0] + n[1] * R[1, 0] > 0.0:
            sector = 3  # back

    row = 8 * lane + 4 * wheel + sector
    offset = int(0)
    if surface == -2:
        offset = 3
        if wp.dot(f, f) > limit_sq:
            wp.atomic_add(sums, row, 6, 1.0)
    for k in range(3):
        wp.atomic_add(sums, row, offset + k, f[k])


class WheelLabels:
    """One accumulation buffer per collector. Sector order is bottom, top, front, back."""

    def __init__(self, groups, base, n):
        self.groups = wp.from_torch(groups)
        self.base = int(base)
        self.sums = torch.zeros((n * 8, 7), dtype=torch.float32, device=groups.device)
        self.buffer = wp.from_torch(self.sums)
        self.torque = self.sums.new_zeros((n, 2))
        self.torque_buffer = wp.from_torch(self.torque)

    def begin_step(self):
        self.sums.zero_()
        self.torque.zero_()

    def sample(self, data, wrench, limit_n):
        # Read the same solver buffer as the 13-body force decoder. No host
        # read of the contact count, and no dense per-contact one-hot tensors.
        c = data.contact
        if hasattr(data, "xmat"):
            xmat, base = data.xmat, self.base
        else:
            if not hasattr(self, "base_rotation"):
                self.base_rotation = wp.empty((self.torque.shape[0], 1), dtype=wp.mat33, device=self.buffer.device)
            xmat, base = self.base_rotation, 0
            wp.launch(_base_matrix, dim=self.torque.shape[0], inputs=[data.xquat, self.base],
                      outputs=[xmat], device=self.buffer.device)
        wp.launch(
            _accumulate, dim=max(wrench.size, self.torque.shape[0]),
            inputs=[data.nacon, c.worldid, c.geom, c.frame, wrench, xmat,
                    data.qfrc_constraint, self.groups, base, limit_n * limit_n],
            outputs=[self.buffer, self.torque_buffer], device=self.buffer.device,
        )

    def finish_step(self, forces, substeps):
        # Materialize snapshots because the buffer is reused across rollouts.
        totals = self.sums.view(-1, 2, 4, 7)
        ground, toy = (totals[..., :6] / substeps).split(3, -1)
        wheel = ground + toy
        # An upward friction force against a vertical obstacle is not support.
        support_z = torch.cat((forces[:, :2, 2], wheel[:, :, 0, 2]), -1)
        labels = dict(
            wheel_forces=wheel, wheel_toy_forces=toy, wheel_toy_hit=totals[..., 6] > 0,
            wheel_torque=self.torque / substeps,
        )
        return (support_z > 2.0).float(), labels
